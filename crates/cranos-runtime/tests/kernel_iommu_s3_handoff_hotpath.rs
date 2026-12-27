use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::iommu_domain::{
    DmarDeviceScope, DmarDrhd, DmarTable, PciFuncInfo, PciMmioBarInfo, VtdRegSnapshot,
};
use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{
    IommuAmdDirect, IvrsIvhdHeader, IvrsParseError, decode_pci_bar_raw, fill_bgra_chunk,
    fnv1a_two_band_bgra, gop_overlaps_ram_range, is_dma_capable_pci_class, parse_ivrs_first_ivhd,
    parse_pci_bridge_bus_range, parse_s3_update_json, write_iommu_direct_status_json_into,
};
use cranos_runtime::s3_device_policy::{
    S3TargetProfile, WakePolicy, WakeSource, run_selftest as s3_run_selftest,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    IommuAmdViView, IommuGpuFuncView, IommuStatusHeaderView, IommuVtdScopeView, IommuVtdUnitView,
    IommuVtdView, write_iommu_status_json_into,
};
use cranos_runtime::warm_handoff_quiesce::run_selftest as quiesce_run_selftest;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_REALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    (
        res,
        THREAD_ALLOCS.with(|c| c.get()),
        THREAD_REALLOCS.with(|c| c.get()),
        THREAD_ALLOC_BYTES.with(|b| b.get()),
    )
}

fn build_sample_ivrs(
    oem: &[u8; 6],
    leading_type: Option<u8>,
    ivhd_type: u8,
    devid: u16,
    mmio: u64,
) -> Vec<u8> {
    let lead_len = if leading_type.is_some() {
        24usize
    } else {
        0usize
    };
    let total_len = 48 + lead_len + 32;
    let mut tbl = vec![0u8; total_len];
    tbl[0..4].copy_from_slice(b"IVRS");
    tbl[4..8].copy_from_slice(&(total_len as u32).to_le_bytes());
    tbl[10..16].copy_from_slice(oem);
    // efr_supported=1, pa_bits=48, va_bits=48
    let ivinfo: u32 = 1 | (48u32 << 8) | (48u32 << 15);
    tbl[36..40].copy_from_slice(&ivinfo.to_le_bytes());

    let mut off = 48usize;
    if let Some(lt) = leading_type {
        tbl[off] = lt;
        tbl[off + 2..off + 4].copy_from_slice(&24u16.to_le_bytes());
        off += 24;
    }
    tbl[off] = ivhd_type;
    tbl[off + 2..off + 4].copy_from_slice(&32u16.to_le_bytes());
    tbl[off + 4..off + 6].copy_from_slice(&devid.to_le_bytes());
    tbl[off + 6..off + 8].copy_from_slice(&0x40u16.to_le_bytes());
    tbl[off + 8..off + 16].copy_from_slice(&mmio.to_le_bytes());
    tbl
}

fn ref_parse_ivrs(tbl: &[u8]) -> Result<IvrsIvhdHeader, String> {
    let rd16 = |o: usize| u16::from_le_bytes([tbl[o], tbl[o + 1]]);
    let rd32 = |o: usize| u32::from_le_bytes([tbl[o], tbl[o + 1], tbl[o + 2], tbl[o + 3]]);
    let rd64 = |o: usize| {
        u64::from_le_bytes([
            tbl[o],
            tbl[o + 1],
            tbl[o + 2],
            tbl[o + 3],
            tbl[o + 4],
            tbl[o + 5],
            tbl[o + 6],
            tbl[o + 7],
        ])
    };
    if tbl.len() < 48 + 24 {
        return Err(format!("ACPI IVRS table truncated ({} B)", tbl.len()));
    }
    let ivinfo = rd32(36);
    let efr_supported = (ivinfo & 1) != 0;
    let pa_bits = ((ivinfo >> 8) & 0x7F) as u8;
    let va_bits = ((ivinfo >> 15) & 0x7F) as u8;
    let qemu_ivrs_oem = &tbl[10..16] == b"BOCHS " || &tbl[10..16] == b"QEMU  ";

    let mut off = 48usize;
    while off + 24 <= tbl.len() {
        let ivhd_type = tbl[off];
        let entry_len = rd16(off + 2) as usize;
        if entry_len < 24 || off + entry_len > tbl.len() {
            break;
        }
        if matches!(ivhd_type, 0x10 | 0x11 | 0x40) {
            let devid = rd16(off + 4);
            let cap_off = rd16(off + 6) as u8;
            let mmio_base = rd64(off + 8);
            if mmio_base == 0 || (mmio_base & 0x3FFF) != 0 {
                return Err(format!("invalid AMD-Vi IVHD MMIO base {mmio_base:#x}"));
            }
            return Ok(IvrsIvhdHeader {
                ivrs_len: tbl.len(),
                ivhd_type,
                devid,
                cap_off,
                mmio_base,
                va_bits,
                pa_bits,
                efr_supported,
                qemu_ivrs_oem,
                iommu_bdf: (
                    (devid >> 8) as u8,
                    ((devid >> 3) & 0x1F) as u8,
                    (devid & 7) as u8,
                ),
            });
        }
        off += entry_len;
    }
    Err(String::from("ACPI IVRS contains no supported IVHD entry"))
}

fn ref_is_dma_capable_pci_class(class: u8, subclass: u8, prog_if: u8) -> bool {
    matches!(
        (class, subclass, prog_if),
        (0x01, 0x08, 0x02)
            | (0x01, 0x06, _)
            | (0x02, 0x00, _)
            | (0x02, 0x80, _)
            | (0x03, 0x00, _)
            | (0x03, 0x02, _)
            | (0x04, 0x03, _)
            | (0x0C, 0x03, 0x30)
    )
}

fn ref_iommu_status_json(
    hdr: &IommuStatusHeaderView,
    amd: Result<&IommuAmdDirect<'_>, &str>,
    vtd: Result<(&DmarTable, &[VtdRegSnapshot]), &str>,
) -> String {
    let gpu_views: Vec<IommuGpuFuncView> = match amd {
        Ok(a) => a
            .gpu_funcs
            .iter()
            .map(|&f| IommuGpuFuncView {
                bus: f.bus,
                dev: f.dev,
                func: f.func,
                devid: f.devid(),
                vendor: f.vendor,
                device: f.device,
                flr_supported: f.flr_supported,
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    let amd_view = match amd {
        Ok(a) => Ok(IommuAmdViView {
            ivrs_len: a.ivrs_len,
            ivhd_type: a.ivhd_type,
            devid: a.devid,
            cap_off: a.cap_off,
            mmio_base: a.mmio_base,
            va_bits: a.va_bits,
            pa_bits: a.pa_bits,
            efr_supported: a.efr_supported,
            ctrl: a.ctrl,
            status: a.status,
            efr: a.efr,
            gpu_funcs: &gpu_views,
        }),
        Err(e) => Err(e),
    };

    let mut scope_views: Vec<IommuVtdScopeView<'_>> = Vec::new();
    let mut scope_ranges: Vec<(usize, usize)> = Vec::new();
    let mut unit_views: Vec<IommuVtdUnitView<'_>> = Vec::new();
    let vtd_view = match vtd {
        Ok((table, regs)) => {
            let unit_count = table.drhds.len().min(regs.len());
            for drhd in table.drhds.iter().take(unit_count) {
                let start = scope_views.len();
                for s in &drhd.scopes {
                    scope_views.push(IommuVtdScopeView {
                        scope_type: s.scope_type,
                        enum_id: s.enum_id,
                        start_bus: s.start_bus,
                        path: &s.path,
                    });
                }
                scope_ranges.push((start, scope_views.len()));
            }
            for ((drhd, reg), &(start, end)) in
                table.drhds.iter().zip(regs.iter()).zip(scope_ranges.iter())
            {
                unit_views.push(IommuVtdUnitView {
                    segment: drhd.segment,
                    register_base: drhd.register_base,
                    size_bytes: drhd.size_bytes,
                    include_pci_all: drhd.include_pci_all,
                    ver_major: reg.ver_major(),
                    ver_minor: reg.ver_minor(),
                    cap: reg.cap,
                    ecap: reg.ecap,
                    gsts: reg.gsts,
                    ndoms: reg.ndoms(),
                    sagaw: reg.sagaw(),
                    mgaw: reg.mgaw(),
                    qi_sup: reg.qi_supported(),
                    ir_sup: reg.ir_supported(),
                    pt_sup: reg.pt_supported(),
                    translation_enabled: reg.translation_enabled(),
                    scopes: &scope_views[start..end],
                });
            }
            Ok(IommuVtdView {
                dmar_len: table.len,
                host_addr_width: table.host_addr_width,
                flags: table.flags,
                intr_remap: table.intr_remap,
                x2apic_opt_out: table.x2apic_opt_out,
                rmrr_count: table.rmrrs.len(),
                other_structures: table.other_structures,
                units: &unit_views,
            })
        }
        Err(e) => Err(e),
    };

    let mut out = String::new();
    write_iommu_status_json_into(
        hdr,
        amd_view.as_ref().map_err(|e| *e),
        vtd_view.as_ref().map_err(|e| *e),
        &mut out,
    );
    out
}

fn ref_vgpu_bands_naive(top_rgb: [u8; 3], bot_rgb: [u8; 3], half_pixels: usize) -> (Vec<u8>, u64) {
    let total_bytes = half_pixels * 2 * 4;
    let mut fb = vec![0u8; total_bytes];
    let top_bgra = [top_rgb[2], top_rgb[1], top_rgb[0], 0xFF];
    let bot_bgra = [bot_rgb[2], bot_rgb[1], bot_rgb[0], 0xFF];
    let (px_chunks, _) = fb.as_chunks_mut::<4>();
    for (idx, px) in px_chunks.iter_mut().enumerate() {
        *px = if idx < half_pixels {
            top_bgra
        } else {
            bot_bgra
        };
    }
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &fb {
        fnv ^= u64::from(b);
        fnv = fnv.wrapping_mul(0x0000_0100_0000_01B3);
    }
    (fb, fnv)
}

#[derive(Clone, Debug)]
enum RefVal {
    Null,
    Bool(bool),
    Num,
    Str(String),
    Arr(Vec<RefVal>),
    Obj(BTreeMap<String, RefVal>),
}

struct RefParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> RefParser<'a> {
    fn ws(&mut self) {
        while self
            .b
            .get(self.i)
            .is_some_and(|c| matches!(c, b' ' | b'\t' | b'\r' | b'\n'))
        {
            self.i += 1;
        }
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let mut v = 0u16;
        for _ in 0..4 {
            let c = *self.b.get(self.i).ok_or_else(|| String::from("eof"))?;
            self.i += 1;
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => return Err(String::from("hex")),
            };
            v = (v << 4) | u16::from(d);
        }
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err(String::from("str"));
        }
        self.i += 1;
        let mut out = String::new();
        while let Some(&c) = self.b.get(self.i) {
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or_else(|| String::from("eof"))?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let h = self.hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&h) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err(String::from("surr"));
                                }
                                self.i += 2;
                                let l = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&l) {
                                    return Err(String::from("surr"));
                                }
                                let cp = 0x1_0000
                                    + (((u32::from(h) - 0xD800) << 10) | (u32::from(l) - 0xDC00));
                                char::from_u32(cp).ok_or_else(|| String::from("cp"))?
                            } else if (0xDC00..=0xDFFF).contains(&h) {
                                return Err(String::from("surr"));
                            } else {
                                char::from_u32(u32::from(h)).ok_or_else(|| String::from("cp"))?
                            };
                            out.push(ch);
                        }
                        _ => return Err(String::from("esc")),
                    }
                }
                c if c < 0x20 => return Err(String::from("ctrl")),
                _ => {
                    let start = self.i - 1;
                    let s = core::str::from_utf8(&self.b[start..])
                        .ok()
                        .and_then(|rest| rest.chars().next())
                        .ok_or_else(|| String::from("utf8"))?;
                    out.push(s);
                    self.i = start + s.len_utf8();
                }
            }
        }
        Err(String::from("eof"))
    }

    fn parse_val(&mut self, depth: usize) -> Result<RefVal, String> {
        if depth > 32 {
            return Err(String::from("depth"));
        }
        self.ws();
        match self.b.get(self.i).copied() {
            Some(b'"') => Ok(RefVal::Str(self.parse_string()?)),
            Some(b't') if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(RefVal::Bool(true))
            }
            Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(RefVal::Bool(false))
            }
            Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(RefVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => {
                if self.b[self.i] == b'-' {
                    self.i += 1;
                }
                match self.b.get(self.i).copied() {
                    Some(b'0') => self.i += 1,
                    Some(b'1'..=b'9') => {
                        self.i += 1;
                        while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                            self.i += 1;
                        }
                    }
                    _ => return Err(String::from("num")),
                }
                if self.b.get(self.i) == Some(&b'.') {
                    self.i += 1;
                    if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                        return Err(String::from("frac"));
                    }
                    while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                        self.i += 1;
                    }
                }
                if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                    self.i += 1;
                    if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                        self.i += 1;
                    }
                    if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                        return Err(String::from("exp"));
                    }
                    while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                        self.i += 1;
                    }
                }
                Ok(RefVal::Num)
            }
            Some(b'[') => {
                self.i += 1;
                self.ws();
                let mut arr = Vec::new();
                if self.b.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(RefVal::Arr(arr));
                }
                loop {
                    arr.push(self.parse_val(depth + 1)?);
                    self.ws();
                    match self.b.get(self.i).copied() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(RefVal::Arr(arr));
                        }
                        _ => return Err(String::from("arr")),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                self.ws();
                let mut obj = BTreeMap::new();
                if self.b.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(RefVal::Obj(obj));
                }
                loop {
                    self.ws();
                    let k = self.parse_string()?;
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err(String::from("colon"));
                    }
                    self.i += 1;
                    let v = self.parse_val(depth + 1)?;
                    obj.insert(k, v);
                    self.ws();
                    match self.b.get(self.i).copied() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(RefVal::Obj(obj));
                        }
                        _ => return Err(String::from("obj")),
                    }
                }
            }
            _ => Err(String::from("tok")),
        }
    }
}

fn ref_parse_and_apply_s3(
    body: &str,
    base: WakePolicy,
    target_override: Option<&str>,
) -> Result<(Option<S3TargetProfile>, bool, WakePolicy), String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(String::from(
            "empty body; expected JSON object updating S3 wake policy",
        ));
    }
    let mut p = RefParser {
        b: trimmed.as_bytes(),
        i: 0,
    };
    let root = p
        .parse_val(0)
        .map_err(|e| format!("invalid JSON request: {e}"))?;
    p.ws();
    if p.i != p.b.len() {
        return Err(String::from("invalid JSON request: trailing"));
    }
    let RefVal::Obj(obj) = root else {
        return Err(String::from("JSON body must be an object"));
    };
    let mut target = None;
    let mut persist = false;
    let mut reset_default = false;
    let mut enable_list = None;
    let mut disable_list = None;
    let mut explicit = [None; 8];
    for (k, v) in &obj {
        match k.as_str() {
            "target" => {
                if target_override.is_none() {
                    let RefVal::Str(s) = v else {
                        return Err(String::from("'target' must be a string"));
                    };
                    target = Some(S3TargetProfile::parse(s).map_err(String::from)?);
                }
            }
            "persist" => {
                let RefVal::Bool(b) = v else {
                    return Err(String::from("'persist' must be a boolean"));
                };
                persist = *b;
            }
            "reset_default" => {
                let RefVal::Bool(b) = v else {
                    return Err(String::from("'reset_default' must be a boolean"));
                };
                reset_default = *b;
            }
            "enable" => enable_list = Some(v),
            "disable" => disable_list = Some(v),
            other => {
                let src = WakeSource::parse(other)
                    .map_err(|_| format!("unknown S3 wake policy field '{other}'"))?;
                let RefVal::Bool(b) = v else {
                    return Err(format!("'{other}' must be a boolean"));
                };
                explicit[src as usize] = Some(*b);
            }
        }
    }
    let mut next = if reset_default {
        WakePolicy::safe_default()
    } else {
        base
    };
    for (list, val, fname) in [
        (enable_list, true, "enable"),
        (disable_list, false, "disable"),
    ] {
        if let Some(rv) = list {
            let RefVal::Arr(arr) = rv else {
                return Err(format!("'{fname}' must be an array of wake source names"));
            };
            for item in arr {
                let RefVal::Str(name) = item else {
                    return Err(format!("entries in '{fname}' must be strings"));
                };
                let src =
                    WakeSource::parse(name).map_err(|_| format!("unknown wake source '{name}'"))?;
                next.set_enabled(src, val);
            }
        }
    }
    for (idx, src) in WakeSource::ALL.iter().enumerate() {
        if let Some(b) = explicit[idx] {
            next.set_enabled(*src, b);
        }
    }
    Ok((target, persist, next))
}

fn sample_dmar(unit_count: usize, scopes_per_unit: usize) -> (DmarTable, Vec<VtdRegSnapshot>) {
    let mut drhds = Vec::with_capacity(unit_count);
    let mut regs = Vec::with_capacity(unit_count);
    for ui in 0..unit_count {
        let mut scopes = Vec::with_capacity(scopes_per_unit);
        for si in 0..scopes_per_unit {
            scopes.push(DmarDeviceScope {
                scope_type: 1 + ((si as u8) % 4),
                enum_id: si as u8,
                start_bus: (ui as u8).wrapping_mul(16),
                path: vec![((si as u8) & 0x1F, (si as u8) & 7)],
            });
        }
        drhds.push(DmarDrhd {
            flags: u8::from(ui == 0),
            include_pci_all: ui == 0,
            size_bytes: 4096,
            segment: 0,
            register_base: 0xfed9_0000 + (ui as u64) * 0x1000,
            scopes,
        });
        regs.push(VtdRegSnapshot {
            ver: 0x10,
            cap: 0x01c0_00c6_6f04_6622,
            ecap: 0x0000_0000_00f0_50da,
            gsts: 0x8000_0000,
        });
    }
    (
        DmarTable {
            len: 256,
            host_addr_width: 48,
            flags: 3,
            intr_remap: true,
            x2apic_opt_out: false,
            drhds,
            rmrrs: Vec::new(),
            other_structures: 2,
        },
        regs,
    )
}

#[test]
fn alloc_canary_sees_real_heap_alloc() {
    let (s, allocs, _reallocs, bytes) = measure_allocs(|| {
        let mut s = String::with_capacity(128);
        s.push_str("canary");
        s
    });
    assert_eq!(s, "canary");
    assert!(allocs >= 1 && bytes >= 128);
}

#[test]
fn ivrs_parser_bit_exact_parity_and_errors() {
    let cases = [
        build_sample_ivrs(b"BOCHS ", None, 0x10, 0x0002, 0xfebd_0000),
        build_sample_ivrs(b"QEMU  ", Some(0x20), 0x11, 0x07fa, 0xfeb0_4000),
        build_sample_ivrs(b"AMD   ", Some(0x21), 0x40, 0x0002, 0xfed8_0000),
        build_sample_ivrs(b"CORP  ", Some(0x20), 0x22, 0x0000, 0),
        build_sample_ivrs(b"CORP  ", None, 0x10, 0x0002, 0),
        build_sample_ivrs(b"CORP  ", None, 0x10, 0x0002, 0xfebd_1000),
    ];
    for tbl in &cases {
        let mut fast_msg = String::new();
        let fast = parse_ivrs_first_ivhd(tbl).map_err(|e| {
            e.write_message_into(&mut fast_msg);
            fast_msg.clone()
        });
        assert_eq!(fast, ref_parse_ivrs(tbl));
    }
    for trunc_len in [0usize, 1, 24, 48, 71] {
        let short = vec![0u8; trunc_len];
        let mut msg = String::new();
        let err = parse_ivrs_first_ivhd(&short).unwrap_err();
        err.write_message_into(&mut msg);
        assert_eq!(Err(msg), ref_parse_ivrs(&short));
    }
    let bad_len_tbl = {
        let mut t = build_sample_ivrs(b"AMD   ", None, 0x10, 0x0002, 0xfed8_0000);
        t[50..52].copy_from_slice(&12u16.to_le_bytes());
        t
    };
    let mut msg = String::new();
    let err = parse_ivrs_first_ivhd(&bad_len_tbl).unwrap_err();
    err.write_message_into(&mut msg);
    assert_eq!(Err(msg), ref_parse_ivrs(&bad_len_tbl));
    assert_eq!(err, IvrsParseError::NoSupportedIvhd);
}

#[test]
fn pci_class_bridge_gop_and_bar_bit_exact_parity() {
    for class in [0x00u8, 0x01, 0x02, 0x03, 0x04, 0x06, 0x0C, 0xFF] {
        for subclass in [0x00u8, 0x02, 0x03, 0x04, 0x06, 0x08, 0x80, 0xFF] {
            for prog_if in [0x00u8, 0x01, 0x02, 0x20, 0x30, 0xFF] {
                assert_eq!(
                    is_dma_capable_pci_class(class, subclass, prog_if),
                    ref_is_dma_capable_pci_class(class, subclass, prog_if)
                );
            }
        }
    }

    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_8086, 0x0001_0000, 0x00_05_01_00, 0),
        Some((1, 5))
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_8086, 0x0081_0000, 0x00_07_02_01, 1),
        Some((2, 7))
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x0000_FFFF, 0x0001_0000, 0x00_05_01_00, 0),
        None
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_0000, 0x0001_0000, 0x00_05_01_00, 0),
        None
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_8086, 0x0000_0000, 0x00_05_01_00, 0),
        None
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_8086, 0x0001_0000, 0x00_05_01_02, 0),
        None
    );
    assert_eq!(
        parse_pci_bridge_bus_range(0x1234_8086, 0x0001_0000, 0x00_01_02_00, 0),
        None
    );

    let map = [
        (0x10_0000u64, 0x10_0000u64, 1u32),   // reserved, ignored
        (0x20_0000, 0x10_0000, 7),            // conventional RAM, ignored
        (0x40_0000, 0x10_0000, 2),            // loader code -> conflict
        (0x80_0000, 0, 5),                    // zero-len, ignored
        (0xffff_ffff_ffff_0000, 0x1_0000, 4), // saturating end
    ];
    assert!(!gop_overlaps_ram_range(0, 4096, &map));
    assert!(!gop_overlaps_ram_range(0x40_0000, 0, &map));
    assert!(!gop_overlaps_ram_range(0x10_0000, 0x10_0000, &map));
    assert!(!gop_overlaps_ram_range(0x20_0000, 0x10_0000, &map));
    assert!(!gop_overlaps_ram_range(0x3f_f000, 0x1000, &map));
    assert!(!gop_overlaps_ram_range(0x50_0000, 0x1000, &map));
    assert!(gop_overlaps_ram_range(0x40_0000, 1, &map));
    assert!(gop_overlaps_ram_range(0x4f_ffff, 0x2000, &map));
    assert!(gop_overlaps_ram_range(0xffff_ffff_ffff_8000, 0x2000, &map));

    let mut bars = Vec::with_capacity(16);
    assert_eq!(
        decode_pci_bar_raw(0, 2, 0, 0, None, true, true, true, &mut bars),
        1
    );
    assert_eq!(
        decode_pci_bar_raw(0, 2, 0, 0xFFFF_FFFF, None, true, true, true, &mut bars),
        1
    );
    assert_eq!(
        decode_pci_bar_raw(0, 2, 0, 0x3001, None, true, true, true, &mut bars),
        1
    );
    assert_eq!(
        decode_pci_bar_raw(
            0,
            2,
            0,
            0xf000_000c,
            Some(0x0000_0010),
            true,
            true,
            true,
            &mut bars
        ),
        2
    );
    assert_eq!(
        decode_pci_bar_raw(
            0,
            2,
            0,
            0xf000_000c,
            Some(0xFFFF_FFFF),
            true,
            false,
            true,
            &mut bars
        ),
        2
    );
    assert_eq!(
        decode_pci_bar_raw(0, 2, 0, 0x0000_000c, Some(0), true, false, false, &mut bars),
        2
    );
    assert_eq!(
        decode_pci_bar_raw(0, 3, 1, 0xfe00_0000, None, false, false, true, &mut bars),
        1
    );
    assert_eq!(
        bars,
        vec![
            PciMmioBarInfo {
                bus: 0,
                dev: 2,
                func: 0,
                is_display: true,
                mem_enabled: true,
                is_64: true,
                bar_base: 0x0000_0010_f000_0000,
                bar_size: None,
            },
            PciMmioBarInfo {
                bus: 0,
                dev: 3,
                func: 1,
                is_display: false,
                mem_enabled: true,
                is_64: false,
                bar_base: 0xfe00_0000,
                bar_size: None,
            },
        ]
    );
}

#[test]
fn iommu_direct_status_json_matches_reference_within_and_beyond_stack() {
    let hdr = IommuStatusHeaderView {
        busy: true,
        active_driver_bdf: Some((0, 4, 0)),
        quarantined: false,
        driver_msi_active_slots: 2,
        driver_msi_quarantined_slots: 0,
    };
    let gpus_small = [
        PciFuncInfo {
            bus: 1,
            dev: 0,
            func: 0,
            vendor: 0x10de,
            device: 0x2684,
            flr_supported: true,
        },
        PciFuncInfo {
            bus: 1,
            dev: 0,
            func: 1,
            vendor: 0x10de,
            device: 0x22ba,
            flr_supported: false,
        },
    ];
    let amd_small = IommuAmdDirect {
        ivrs_len: 112,
        ivhd_type: 0x10,
        devid: 0x0002,
        cap_off: 0x40,
        mmio_base: 0xfebd_0000,
        va_bits: 48,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 0x123,
        status: 0x456,
        efr: 0x789,
        gpu_funcs: &gpus_small,
    };
    let (dmar_small, regs_small) = sample_dmar(2, 3);
    let (dmar_large, regs_large) = sample_dmar(10, 5); // exceeds 8 units and 32 scopes
    let gpus_large = vec![gpus_small[0]; 10]; // exceeds 8 GPUs
    let amd_large = IommuAmdDirect {
        gpu_funcs: &gpus_large,
        ..amd_small
    };

    type StatusPair<'a> = (
        Result<&'a IommuAmdDirect<'a>, &'a str>,
        Result<(&'a DmarTable, &'a [VtdRegSnapshot]), &'a str>,
    );
    let configs: [StatusPair<'_>; 4] = [
        (Ok(&amd_small), Err("DMAR absent")),
        (Err("IVRS absent"), Ok((&dmar_small, regs_small.as_slice()))),
        (Ok(&amd_large), Ok((&dmar_large, regs_large.as_slice()))),
        (Ok(&amd_small), Ok((&dmar_large, &regs_large[..3]))), // mismatched len clamped safely
    ];
    let mut direct_out = String::with_capacity(4096);
    for (amd, vtd) in configs {
        direct_out.clear();
        write_iommu_direct_status_json_into(&hdr, amd, vtd, &mut direct_out);
        let expected = ref_iommu_status_json(&hdr, amd, vtd);
        assert_eq!(direct_out, expected);
    }
}

#[test]
fn s3_update_json_bit_exact_parity_and_precedence() {
    let base = WakePolicy::safe_default();
    let valids: &[(&str, Option<&str>)] = &[
        ("{}", None),
        (
            r#"{"target":"qemu_kvm_target","persist":true,"enable":["usb_mouse","wol"],"disable":["lid_open"],"ps2_keyboard":false}"#,
            None,
        ),
        (
            r#"{"target":"bare_metal_target","reset_default":true,"usb_keyboard":false}"#,
            None,
        ),
        (
            r#"{"target":{"ignored":[1,2,true,false,null,-3.14e+2,"nested"]},"WakeOnLan":true}"#,
            Some("qemu_kvm_target"),
        ),
        (
            r#"{"\u0070\u006fwer_button":false,"enable":["UsbMouse","RtcAlarm"],"enable":["PciePme"]}"#,
            None,
        ),
        (
            r#"{"reset_default":false,"enable":["power_button"],"disable":["power_button"],"power_button":true}"#,
            None,
        ),
        (
            r#"{"reset_default":false,"enable":["usb_mouse"],"disable":["usb_mouse"]}"#,
            None,
        ),
        (
            r#"{"target":"qemu","persist":false,"power_button":true,"lid_open":true,"ps2_keyboard":true,"usb_keyboard":true,"usb_mouse":true,"wake_on_lan":true,"rtc_alarm":true,"pcie_pme":true}"#,
            None,
        ),
    ];
    for &(json, ovr) in valids {
        let spec = parse_s3_update_json(json, ovr)
            .unwrap_or_else(|e| panic!("unexpected err on {json}: {e}"));
        let next = spec.apply(base);
        let ref_res = ref_parse_and_apply_s3(json, base, ovr).unwrap();
        assert_eq!(
            (spec.target, spec.persist, next),
            ref_res,
            "mismatch for {json}"
        );
    }

    let invalids: &[(&str, Option<&str>)] = &[
        ("", None),
        ("   \n\t ", None),
        ("[]", None),
        ("123", None),
        ("true", None),
        ("{} trailing", None),
        (r#"{"target": 42}"#, None),
        (r#"{"target": "unknown_profile"}"#, None),
        (r#"{"target": tru}"#, Some("desktop")),
        (r#"{"persist": "true"}"#, None),
        (r#"{"persist": tru}"#, None),
        (r#"{"reset_default": 1}"#, None),
        (r#"{"enable": "usb_mouse"}"#, None),
        (r#"{"enable": tru}"#, None),
        (r#"{"disable": [123]}"#, None),
        (r#"{"enable": ["not_a_source"]}"#, None),
        (r#"{"unknown_field": true}"#, None),
        (r#"{"power_button": 1}"#, None),
        (r#"{"power_button": true,}"#, None),
        (r#"{"enable": ["power_button",]}"#, None),
        (r#"{"power_button": true"#, None),
        ("{\"usb_mouse\": true, \"bad\x01\": false}", None),
        (r#"{"\uD800": true}"#, None),
        (r#"{"\uDC00": true}"#, None),
        (r#"{"\uZZZZ": true}"#, None),
        (r#"{"target": 01}"#, Some("desktop")),
        (r#"{"target": 1.}"#, Some("desktop")),
        (r#"{"target": 1e}"#, Some("desktop")),
    ];
    for &(json, ovr) in invalids {
        assert!(
            parse_s3_update_json(json, ovr).is_err(),
            "streaming parser must reject invalid input: {json}"
        );
        assert!(
            ref_parse_and_apply_s3(json, base, ovr).is_err(),
            "ref parser must reject invalid input: {json}"
        );
    }

    assert!(s3_run_selftest().passed);
    assert!(quiesce_run_selftest().passed);
}

#[test]
fn vgpu_fill_and_fnv1a_bit_exact_parity() {
    for &(top, bot, half_px) in &[
        ([0x20, 0xA0, 0xE0], [0xF0, 0x78, 0x28], 2048usize),
        ([0x00, 0x00, 0x00], [0xFF, 0xFF, 0xFF], 1024),
        ([0x55, 0xAA, 0x11], [0x55, 0xAA, 0x11], 512),
        ([0x12, 0x34, 0x56], [0xAB, 0xCD, 0xEF], 16),
    ] {
        let (expected_fb, expected_hash) = ref_vgpu_bands_naive(top, bot, half_px);
        let top_bgra = [top[2], top[1], top[0], 0xFF];
        let bot_bgra = [bot[2], bot[1], bot[0], 0xFF];
        let actual_hash = fnv1a_two_band_bgra(top_bgra, bot_bgra, half_px);
        assert_eq!(actual_hash, expected_hash);

        let mut top_chunk = vec![0u8; half_px * 4];
        let mut bot_chunk = vec![0u8; half_px * 4];
        fill_bgra_chunk(&mut top_chunk, top_bgra);
        fill_bgra_chunk(&mut bot_chunk, bot_bgra);
        assert_eq!(top_chunk, expected_fb[..half_px * 4]);
        assert_eq!(bot_chunk, expected_fb[half_px * 4..]);
    }
}

#[test]
fn steady_state_zero_alloc_canaries_over_10k_ops() {
    // 1. ACPI IVRS parser
    let ivrs = build_sample_ivrs(b"AMD   ", Some(0x20), 0x10, 0x0002, 0xfed8_0000);
    let (_, a, r, b) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            if let Ok(hdr) = parse_ivrs_first_ivhd(black_box(&ivrs)) {
                acc ^= hdr.mmio_base;
            }
        }
        acc
    });
    assert_eq!((a, r, b), (0, 0, 0), "parse_ivrs_first_ivhd allocated");

    // 2. PCI class + bridge + GOP + BAR decoder (reusing pre-sized Vec)
    let map = [
        (0x10_0000u64, 0x10_0000u64, 1u32),
        (0x40_0000, 0x10_0000, 2),
    ];
    let mut bars = Vec::with_capacity(16);
    let (_, a, r, b) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            bars.clear();
            let stride = decode_pci_bar_raw(
                0,
                2,
                0,
                0xf000_000c,
                Some(0x10),
                true,
                true,
                true,
                &mut bars,
            );
            let br = parse_pci_bridge_bus_range(0x1234_8086, 0x0001_0000, 0x00_05_01_00, 0);
            let overlap = gop_overlaps_ram_range(0x41_0000, 0x1000, &map);
            let dma_ok = is_dma_capable_pci_class(0x02, 0x00, 0x00);
            acc = acc.wrapping_add(u64::from(stride) + u64::from(overlap) + u64::from(dma_ok));
            if let Some((s, sub)) = br {
                acc = acc.wrapping_add(u64::from(s) + u64::from(sub) + bars[0].bar_base);
            }
        }
        acc
    });
    assert_eq!((a, r, b), (0, 0, 0), "pci/gop hotpath allocated");

    // 3. Direct IOMMU status JSON streamer (common <= 8 GPU / <= 8 DRHD / <= 32 scopes)
    let hdr = IommuStatusHeaderView {
        busy: true,
        active_driver_bdf: Some((0, 4, 0)),
        quarantined: false,
        driver_msi_active_slots: 1,
        driver_msi_quarantined_slots: 0,
    };
    let gpus = [PciFuncInfo {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x10de,
        device: 0x2684,
        flr_supported: true,
    }];
    let amd = IommuAmdDirect {
        ivrs_len: 112,
        ivhd_type: 0x10,
        devid: 0x0002,
        cap_off: 0x40,
        mmio_base: 0xfebd_0000,
        va_bits: 48,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 1,
        status: 2,
        efr: 3,
        gpu_funcs: &gpus,
    };
    let (dmar, regs) = sample_dmar(2, 4);
    let mut json_buf = String::with_capacity(4096);
    let (_, a, r, b) = measure_allocs(|| {
        let mut len_acc = 0usize;
        for _ in 0..10_000 {
            json_buf.clear();
            write_iommu_direct_status_json_into(
                &hdr,
                Ok(&amd),
                Ok((&dmar, regs.as_slice())),
                &mut json_buf,
            );
            len_acc ^= json_buf.len();
        }
        len_acc
    });
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "write_iommu_direct_status_json_into allocated"
    );

    // 4. Zero-DOM S3 update JSON parser (including escaped stack string <= 64B)
    let s3_payload = r#"{"target":"qemu_kvm_target","persist":true,"enable":["usb_mouse"],"disable":["lid_open"],"\u0070s2_keyboard":false}"#;
    let base = WakePolicy::safe_default();
    let (_, a, r, b) = measure_allocs(|| {
        let mut bits = 0u64;
        for _ in 0..10_000 {
            let spec = parse_s3_update_json(black_box(s3_payload), None).unwrap();
            let applied = spec.apply(base);
            bits = bits.wrapping_add(u64::from(applied.is_enabled(WakeSource::UsbMouse)));
        }
        bits
    });
    assert_eq!((a, r, b), (0, 0, 0), "parse_s3_update_json allocated");

    // 5. VirtIO-GPU BGRA fill + FNV-1a
    let mut chunk_buf = [0u8; 4096];
    let (_, a, r, b) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            let top = [0x20, (i & 0xFF) as u8, 0xE0, 0xFF];
            let bot = [0xF0, 0x78, (i & 0x7F) as u8, 0xFF];
            fill_bgra_chunk(&mut chunk_buf, top);
            fill_bgra_chunk(&mut chunk_buf, bot);
            acc ^= fnv1a_two_band_bgra(top, bot, 2048);
        }
        acc
    });
    assert_eq!((a, r, b), (0, 0, 0), "vgpu fill+fnv1a allocated");
}

#[test]
fn fail_closed_adversarial_probes_640_zero_panics() {
    let mut probes = 0usize;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // 220 mutated/truncated IVRS probes
    let base_ivrs = build_sample_ivrs(b"AMD   ", Some(0x20), 0x10, 0x0002, 0xfed8_0000);
    for idx in 0..220 {
        let mut buf = base_ivrs[..((idx * 7) % (base_ivrs.len() + 1))].to_vec();
        for b in &mut buf {
            if (next_u64() & 7) == 0 {
                *b = (next_u64() & 0xFF) as u8;
            }
        }
        let mut err_buf = String::new();
        if let Err(e) = parse_ivrs_first_ivhd(&buf) {
            e.write_message_into(&mut err_buf);
        }
        probes += 1;
    }

    // 260 mutated/nested/escaped S3 JSON probes
    let json_seeds = [
        r#"{"target":"bare_metal_target","enable":["usb_mouse"],"persist":true}"#,
        r#"{"reset_default":true,"disable":["power_button"],"ps2_keyboard":false}"#,
        r#"{"\uD83D\uDE00":1,"arr":[1,2,3],"nested":{"a":{"b":{"c":true}}}}"#,
    ];
    for idx in 0..260 {
        let base_str = json_seeds[idx % json_seeds.len()];
        let bytes = base_str.as_bytes();
        let mut mut_bytes = bytes[..(idx % (bytes.len() + 1))].to_vec();
        if !mut_bytes.is_empty() && (idx % 3 == 0) {
            let pos = (next_u64() as usize) % mut_bytes.len();
            mut_bytes[pos] = (next_u64() & 0x7F) as u8;
        }
        if idx % 20 == 0 {
            // Deeply nested JSON > MAX_JSON_SKIP_DEPTH
            let mut deep = String::from("{\"target\":");
            for _ in 0..40 {
                deep.push('[');
            }
            deep.push('1');
            for _ in 0..40 {
                deep.push(']');
            }
            deep.push('}');
            assert!(parse_s3_update_json(&deep, Some("desktop")).is_err());
        } else if let Ok(s) = core::str::from_utf8(&mut_bytes) {
            let _ = parse_s3_update_json(s, if idx % 2 == 0 { None } else { Some("desktop") });
        }
        probes += 1;
    }

    // 160 PCI bridge/GOP/BAR adversarial probes
    let mut bars = Vec::with_capacity(16);
    for idx in 0..160 {
        let a = next_u64();
        let b = next_u64();
        let _ = is_dma_capable_pci_class(
            (a & 0xFF) as u8,
            ((a >> 8) & 0xFF) as u8,
            ((a >> 16) & 0xFF) as u8,
        );
        let _ =
            parse_pci_bridge_bus_range(a as u32, b as u32, (a >> 32) as u32, (idx & 0xFF) as u8);
        let map = [(a, b, (idx % 12) as u32), (u64::MAX - 10, 100, 2)];
        let _ = gop_overlaps_ram_range(b, a, &map);
        bars.clear();
        let _ = decode_pci_bar_raw(
            0,
            1,
            0,
            a as u32,
            Some(b as u32),
            idx % 2 == 0,
            true,
            false,
            &mut bars,
        );
        probes += 1;
    }
    assert!(probes >= 600);
}

#[test]
fn paired_abab_release_benchmarks() {
    fn run_paired<F, G>(name: &str, iters: u64, mut baseline: F, mut fast: G)
    where
        F: FnMut(u64) -> u64,
        G: FnMut(u64) -> u64,
    {
        let iters = if cfg!(debug_assertions) {
            iters.min(64)
        } else {
            iters
        };
        for i in 0..64 {
            let _ = black_box(baseline(i));
            let _ = black_box(fast(i));
        }
        let measure = |f: &mut dyn FnMut(u64) -> u64| -> (u128, u64) {
            let t0 = Instant::now();
            let mut sum = 0u64;
            for i in 0..iters {
                sum = sum.wrapping_add(f(i));
            }
            let elapsed = t0.elapsed().as_nanos().max(1);
            (elapsed, sum)
        };
        let (a1, s_a1) = measure(&mut baseline);
        let (b1, s_b1) = measure(&mut fast);
        let (a2, s_a2) = measure(&mut baseline);
        let (b2, s_b2) = measure(&mut fast);
        assert_eq!(s_a1, s_a2);
        assert_eq!(s_b1, s_b2);
        assert_eq!(s_a1, s_b1, "checksum mismatch in {name}");
        assert_ne!(s_b1, 0);
        let base_ns = (a1 + a2) as f64 / (2.0 * iters as f64);
        let fast_ns = (b1 + b2) as f64 / (2.0 * iters as f64);
        let speedup = base_ns / fast_ns;
        println!(
            "BENCH {name}: baseline={base_ns:.2}ns/op fast={fast_ns:.2}ns/op speedup={speedup:.2}x checksum={s_b1:#x}"
        );
    }

    let ivrs = build_sample_ivrs(b"AMD   ", Some(0x20), 0x10, 0x0002, 0xfed8_0000);
    run_paired(
        "iommu_ivrs_parse",
        200_000,
        |_| ref_parse_ivrs(black_box(&ivrs)).map_or(1, |h| h.mmio_base),
        |_| parse_ivrs_first_ivhd(black_box(&ivrs)).map_or(1, |h| h.mmio_base),
    );

    let hdr = IommuStatusHeaderView {
        busy: true,
        active_driver_bdf: Some((0, 4, 0)),
        quarantined: false,
        driver_msi_active_slots: 1,
        driver_msi_quarantined_slots: 0,
    };
    let gpus = [PciFuncInfo {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x10de,
        device: 0x2684,
        flr_supported: true,
    }];
    let amd = IommuAmdDirect {
        ivrs_len: 112,
        ivhd_type: 0x10,
        devid: 0x0002,
        cap_off: 0x40,
        mmio_base: 0xfebd_0000,
        va_bits: 48,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 1,
        status: 2,
        efr: 3,
        gpu_funcs: &gpus,
    };
    let (dmar, regs) = sample_dmar(2, 4);
    let mut json_scratch = String::with_capacity(4096);
    run_paired(
        "iommu_status_json_direct",
        20_000,
        |_| {
            let s = ref_iommu_status_json(black_box(&hdr), Ok(&amd), Ok((&dmar, regs.as_slice())));
            s.len() as u64
        },
        |_| {
            json_scratch.clear();
            write_iommu_direct_status_json_into(
                black_box(&hdr),
                Ok(&amd),
                Ok((&dmar, regs.as_slice())),
                &mut json_scratch,
            );
            json_scratch.len() as u64
        },
    );

    let s3_payload = r#"{"target":"qemu_kvm_target","persist":true,"enable":["usb_mouse","wol"],"disable":["lid_open"],"ps2_keyboard":false}"#;
    let base_policy = WakePolicy::safe_default();
    run_paired(
        "s3_update_json_parse_apply",
        50_000,
        |_| {
            let (t, p, w) =
                ref_parse_and_apply_s3(black_box(s3_payload), base_policy, None).unwrap();
            u64::from(p)
                + t.map_or(0, |x| x as u64)
                + u64::from(w.is_enabled(WakeSource::UsbMouse))
                + u64::from(w.is_enabled(WakeSource::PowerButton))
        },
        |_| {
            let spec = parse_s3_update_json(black_box(s3_payload), None).unwrap();
            let w = spec.apply(base_policy);
            u64::from(spec.persist)
                + spec.target.map_or(0, |x| x as u64)
                + u64::from(w.is_enabled(WakeSource::UsbMouse))
                + u64::from(w.is_enabled(WakeSource::PowerButton))
        },
    );

    let mut chunk_buf_base = [0u8; 4096];
    let mut chunk_buf_fast = [0u8; 4096];
    run_paired(
        "vgpu_render_bgra_fnv",
        10_000,
        |i| {
            let top_rgb = [0x20, (i & 0xFF) as u8, 0xE0];
            let bot_rgb = [0xF0, 0x78, (i & 0x7F) as u8];
            let top_bgra = [top_rgb[2], top_rgb[1], top_rgb[0], 0xFF];
            let bot_bgra = [bot_rgb[2], bot_rgb[1], bot_rgb[0], 0xFF];
            let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
            for chunk_idx in 0..4usize {
                let px = if chunk_idx < 2 { top_bgra } else { bot_bgra };
                let (pixels, _) = chunk_buf_base.as_chunks_mut::<4>();
                for dst in pixels {
                    *dst = px;
                }
                for &b in &chunk_buf_base {
                    fnv ^= u64::from(b);
                    fnv = fnv.wrapping_mul(0x0000_0100_0000_01B3);
                }
                black_box(&chunk_buf_base);
            }
            fnv
        },
        |i| {
            let top_rgb = [0x20, (i & 0xFF) as u8, 0xE0];
            let bot_rgb = [0xF0, 0x78, (i & 0x7F) as u8];
            let top_bgra = [top_rgb[2], top_rgb[1], top_rgb[0], 0xFF];
            let bot_bgra = [bot_rgb[2], bot_rgb[1], bot_rgb[0], 0xFF];
            let fnv = fnv1a_two_band_bgra(top_bgra, bot_bgra, 2048);
            fill_bgra_chunk(&mut chunk_buf_fast, top_bgra);
            for chunk_idx in 0..4usize {
                if chunk_idx == 2 && bot_bgra != top_bgra {
                    fill_bgra_chunk(&mut chunk_buf_fast, bot_bgra);
                }
                black_box(&chunk_buf_fast);
            }
            fnv
        },
    );

    let gop_map = [
        (0x10_0000u64, 0x10_0000u64, 1u32),
        (0x20_0000, 0x10_0000, 7),
        (0x40_0000, 0x10_0000, 2),
        (0x80_0000, 0x20_0000, 5),
    ];
    let mut bars_reused = Vec::with_capacity(16);
    run_paired(
        "pci_bars_gop_dma_class",
        100_000,
        |i| {
            let mut bars = Vec::new();
            let lo = 0xe000_000c | (((i as u32) & 0xF) << 20);
            let _ = decode_pci_bar_raw(0, 2, 0, lo, Some(0x10), true, true, true, &mut bars);
            let _ = decode_pci_bar_raw(0, 3, 0, 0xfe00_0000, None, false, false, true, &mut bars);
            let ov = gop_overlaps_ram_range(0x40_1000, 0x1000, &gop_map);
            let dma = is_dma_capable_pci_class(0x02, 0x00, 0x00);
            bars.iter().map(|b| b.bar_base).sum::<u64>() + u64::from(ov) + u64::from(dma)
        },
        |i| {
            bars_reused.clear();
            let lo = 0xe000_000c | (((i as u32) & 0xF) << 20);
            let _ = decode_pci_bar_raw(0, 2, 0, lo, Some(0x10), true, true, true, &mut bars_reused);
            let _ = decode_pci_bar_raw(
                0,
                3,
                0,
                0xfe00_0000,
                None,
                false,
                false,
                true,
                &mut bars_reused,
            );
            let ov = gop_overlaps_ram_range(0x40_1000, 0x1000, &gop_map);
            let dma = is_dma_capable_pci_class(0x02, 0x00, 0x00);
            bars_reused.iter().map(|b| b.bar_base).sum::<u64>() + u64::from(ov) + u64::from(dma)
        },
    );
}
