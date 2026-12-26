#![forbid(unsafe_code)]
//! Zero-allocation hot-path helpers, ACPI `IVRS` / S3 JSON streaming parsers, and
//! direct stack-backed IOMMU status / Ring-3 VirtIO/NIC helpers for `cranos-kernel`
//! and `cranos-user`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::iommu_domain::{DmarTable, PciFuncInfo, PciMmioBarInfo, VtdRegSnapshot};
use crate::s3_device_policy::{S3TargetProfile, WakePolicy, WakeSource};
use crate::stbridge_vfs_iommu_hotpath::{
    IommuAmdViView, IommuGpuFuncView, IommuStatusHeaderView, IommuVtdScopeView, IommuVtdUnitView,
    IommuVtdView, write_iommu_status_json_into, write_u64_framed_err_into,
};

const MAX_STACK_GPU_FUNCS: usize = 8;
const MAX_STACK_VTD_UNITS: usize = 8;
const MAX_STACK_VTD_SCOPES: usize = 32;
const MAX_JSON_SKIP_DEPTH: usize = 32;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Parsed primary `IVHD` header extracted from an ACPI `IVRS` table without allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IvrsIvhdHeader {
    pub ivrs_len: usize,
    pub ivhd_type: u8,
    pub devid: u16,
    pub cap_off: u8,
    pub mmio_base: u64,
    pub va_bits: u8,
    pub pa_bits: u8,
    pub efr_supported: bool,
    pub qemu_ivrs_oem: bool,
    pub iommu_bdf: (u8, u8, u8),
}

/// Structured failure returned when parsing an ACPI `IVRS` table without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvrsParseError {
    /// Table is shorter than the minimum `IVRS` + `IVHD` header length.
    Truncated(usize),
    /// First matching `IVHD` advertised zero or non-16 KiB-aligned MMIO base.
    InvalidMmioBase(u64),
    /// No type `0x10`, `0x11`, or `0x40` `IVHD` entry was present.
    NoSupportedIvhd,
}

impl IvrsParseError {
    /// Formats the canonical kernel error string directly into `out`.
    pub fn write_message_into(self, out: &mut String) {
        match self {
            Self::Truncated(len) => {
                write_u64_framed_err_into("ACPI IVRS table truncated (", len as u64, " B)", out);
            }
            Self::InvalidMmioBase(base) => {
                out.clear();
                let _ = write!(out, "invalid AMD-Vi IVHD MMIO base {base:#x}");
            }
            Self::NoSupportedIvhd => {
                out.clear();
                out.push_str("ACPI IVRS contains no supported IVHD entry");
            }
        }
    }
}

#[inline]
fn rd_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Parses the first supported `IVHD` descriptor (`0x10 | 0x11 | 0x40`) from raw `IVRS` bytes
/// with zero heap allocations.
pub fn parse_ivrs_first_ivhd(tbl: &[u8]) -> Result<IvrsIvhdHeader, IvrsParseError> {
    if tbl.len() < 48 + 24 {
        return Err(IvrsParseError::Truncated(tbl.len()));
    }
    let ivinfo = rd_u32_le(tbl, 36);
    let efr_supported = (ivinfo & 1) != 0;
    let pa_bits = ((ivinfo >> 8) & 0x7F) as u8;
    let va_bits = ((ivinfo >> 15) & 0x7F) as u8;
    let qemu_ivrs_oem = &tbl[10..16] == b"BOCHS " || &tbl[10..16] == b"QEMU  ";

    let mut off = 48usize;
    while off + 24 <= tbl.len() {
        let ivhd_type = tbl[off];
        let entry_len = rd_u16_le(tbl, off + 2) as usize;
        if entry_len < 24 || off + entry_len > tbl.len() {
            break;
        }
        if matches!(ivhd_type, 0x10 | 0x11 | 0x40) {
            let devid = rd_u16_le(tbl, off + 4);
            let cap_off = rd_u16_le(tbl, off + 6) as u8;
            let mmio_base = rd_u64_le(tbl, off + 8);
            if mmio_base == 0 || (mmio_base & 0x3FFF) != 0 {
                return Err(IvrsParseError::InvalidMmioBase(mmio_base));
            }
            let bus = (devid >> 8) as u8;
            let dev = ((devid >> 3) & 0x1F) as u8;
            let func = (devid & 7) as u8;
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
                iommu_bdf: (bus, dev, func),
            });
        }
        off += entry_len;
    }
    Err(IvrsParseError::NoSupportedIvhd)
}

/// Returns `true` when `(class, subclass, prog_if)` belongs to a PCI DMA-capable controller.
#[inline]
pub const fn is_dma_capable_pci_class(class: u8, subclass: u8, prog_if: u8) -> bool {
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

/// Validates and decodes PCI-to-PCI bridge secondary/subordinate bus range from config dwords.
#[inline]
pub const fn parse_pci_bridge_bus_range(
    id: u32,
    hdr_reg: u32,
    bus_reg: u32,
    bus: u8,
) -> Option<(u8, u8)> {
    let vendor = (id & 0xFFFF) as u16;
    if vendor == 0 || vendor == 0xFFFF {
        return None;
    }
    let header_type = ((hdr_reg >> 16) & 0x7F) as u8;
    if header_type != 1 {
        return None;
    }
    let [primary, secondary, subordinate, _] = bus_reg.to_le_bytes();
    if primary != bus || secondary <= bus || subordinate < secondary {
        return None;
    }
    Some((secondary, subordinate))
}

/// Returns `true` when the UEFI GOP framebuffer overlaps any firmware RAM memory-map region.
#[inline]
pub fn gop_overlaps_ram_range(fb_phys: u64, fb_size: u64, map: &[(u64, u64, u32)]) -> bool {
    if fb_phys == 0 || fb_size == 0 {
        return false;
    }
    let fb_end = fb_phys.saturating_add(fb_size);
    map.iter().any(|&(start, len, kind)| {
        matches!(kind, 0 | 2 | 4 | 5 | 6)
            && len != 0
            && fb_phys < start.saturating_add(len)
            && start < fb_end
    })
}

/// Decodes one 32-bit or 64-bit MMIO BAR slot and appends valid entries to `out`, returning the
/// register slot stride (`1` or `2`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn decode_pci_bar_raw(
    bus: u8,
    dev: u8,
    func: u8,
    bar_lo: u32,
    bar_hi: Option<u32>,
    can_64: bool,
    is_display: bool,
    mem_enabled: bool,
    out: &mut Vec<PciMmioBarInfo>,
) -> u8 {
    if bar_lo == 0 || bar_lo == 0xFFFF_FFFF || (bar_lo & 1) != 0 {
        return 1;
    }
    let is_64 = ((bar_lo >> 1) & 0x3) == 2;
    let base_lo = u64::from(bar_lo & !0xFu32);
    if is_64 && can_64 {
        if let Some(hi_raw) = bar_hi
            && hi_raw != 0xFFFF_FFFF
        {
            let addr = base_lo | (u64::from(hi_raw) << 32);
            if addr != 0 {
                out.push(PciMmioBarInfo {
                    bus,
                    dev,
                    func,
                    is_display,
                    mem_enabled,
                    is_64: true,
                    bar_base: addr,
                    bar_size: None,
                });
            }
        }
        2
    } else {
        if base_lo != 0 {
            out.push(PciMmioBarInfo {
                bus,
                dev,
                func,
                is_display,
                mem_enabled,
                is_64: false,
                bar_base: base_lo,
                bar_size: None,
            });
        }
        1
    }
}

/// Direct AMD-Vi status snapshot passed into [`write_iommu_direct_status_json_into`].
#[derive(Clone, Copy, Debug)]
pub struct IommuAmdDirect<'a> {
    pub ivrs_len: usize,
    pub ivhd_type: u8,
    pub devid: u16,
    pub cap_off: u8,
    pub mmio_base: u64,
    pub va_bits: u8,
    pub pa_bits: u8,
    pub efr_supported: bool,
    pub ctrl: u64,
    pub status: u64,
    pub efr: u64,
    pub gpu_funcs: &'a [PciFuncInfo],
}

#[inline]
const fn gpu_view_of(f: PciFuncInfo) -> IommuGpuFuncView {
    IommuGpuFuncView {
        bus: f.bus,
        dev: f.dev,
        func: f.func,
        devid: f.devid(),
        vendor: f.vendor,
        device: f.device,
        flr_supported: f.flr_supported,
    }
}

/// Streams complete `iommu::status_json()` output directly from `DmarTable`, `VtdRegSnapshot`
/// slice, and `PciFuncInfo` slice with zero intermediate view `Vec` allocations in common cases.
pub fn write_iommu_direct_status_json_into(
    hdr: &IommuStatusHeaderView,
    amd: Result<&IommuAmdDirect<'_>, &str>,
    vtd: Result<(&DmarTable, &[VtdRegSnapshot]), &str>,
    out: &mut String,
) {
    const DUMMY_GPU: IommuGpuFuncView = IommuGpuFuncView {
        bus: 0,
        dev: 0,
        func: 0,
        devid: 0,
        vendor: 0,
        device: 0,
        flr_supported: false,
    };
    const DUMMY_SCOPE: IommuVtdScopeView<'static> = IommuVtdScopeView {
        scope_type: 0,
        enum_id: 0,
        start_bus: 0,
        path: &[],
    };
    const DUMMY_UNIT: IommuVtdUnitView<'static> = IommuVtdUnitView {
        segment: 0,
        register_base: 0,
        size_bytes: 0,
        include_pci_all: false,
        ver_major: 0,
        ver_minor: 0,
        cap: 0,
        ecap: 0,
        gsts: 0,
        ndoms: 0,
        sagaw: 0,
        mgaw: 0,
        qi_sup: false,
        ir_sup: false,
        pt_sup: false,
        translation_enabled: false,
        scopes: &[],
    };

    let mut gpu_stack = [DUMMY_GPU; MAX_STACK_GPU_FUNCS];
    let mut gpu_heap: Vec<IommuGpuFuncView> = Vec::new();
    let amd_view = match amd {
        Ok(info) => {
            let gpu_slice = if info.gpu_funcs.len() <= gpu_stack.len() {
                for (dst, &f) in gpu_stack.iter_mut().zip(info.gpu_funcs.iter()) {
                    *dst = gpu_view_of(f);
                }
                &gpu_stack[..info.gpu_funcs.len()]
            } else {
                gpu_heap.reserve_exact(info.gpu_funcs.len());
                for &f in info.gpu_funcs {
                    gpu_heap.push(gpu_view_of(f));
                }
                &gpu_heap[..]
            };
            Ok(IommuAmdViView {
                ivrs_len: info.ivrs_len,
                ivhd_type: info.ivhd_type,
                devid: info.devid,
                cap_off: info.cap_off,
                mmio_base: info.mmio_base,
                va_bits: info.va_bits,
                pa_bits: info.pa_bits,
                efr_supported: info.efr_supported,
                ctrl: info.ctrl,
                status: info.status,
                efr: info.efr,
                gpu_funcs: gpu_slice,
            })
        }
        Err(e) => Err(e),
    };

    let mut scope_stack = [DUMMY_SCOPE; MAX_STACK_VTD_SCOPES];
    let mut scope_heap: Vec<IommuVtdScopeView<'_>> = Vec::new();
    let mut scope_ranges_heap: Vec<(usize, usize)> = Vec::new();
    let mut unit_stack = [DUMMY_UNIT; MAX_STACK_VTD_UNITS];
    let mut unit_heap: Vec<IommuVtdUnitView<'_>> = Vec::new();

    let vtd_view = match vtd {
        Ok((table, regs)) => {
            let total_scopes: usize = table.drhds.iter().map(|u| u.scopes.len()).sum();
            let unit_count = table.drhds.len().min(regs.len());
            let use_stack = unit_count <= unit_stack.len() && total_scopes <= scope_stack.len();
            let units_slice: &[IommuVtdUnitView<'_>] = if use_stack {
                let mut scope_off = 0usize;
                let mut scope_ranges = [(0usize, 0usize); MAX_STACK_VTD_UNITS];
                for (ui, drhd) in table.drhds.iter().take(unit_count).enumerate() {
                    let start = scope_off;
                    for s in &drhd.scopes {
                        scope_stack[scope_off] = IommuVtdScopeView {
                            scope_type: s.scope_type,
                            enum_id: s.enum_id,
                            start_bus: s.start_bus,
                            path: &s.path,
                        };
                        scope_off += 1;
                    }
                    scope_ranges[ui] = (start, scope_off);
                }
                for (ui, (drhd, reg)) in table.drhds.iter().zip(regs.iter()).enumerate() {
                    let (start, end) = scope_ranges[ui];
                    unit_stack[ui] = IommuVtdUnitView {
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
                        scopes: &scope_stack[start..end],
                    };
                }
                &unit_stack[..unit_count]
            } else {
                scope_heap.reserve_exact(total_scopes);
                scope_ranges_heap.reserve_exact(unit_count);
                for drhd in table.drhds.iter().take(unit_count) {
                    let start = scope_heap.len();
                    for s in &drhd.scopes {
                        scope_heap.push(IommuVtdScopeView {
                            scope_type: s.scope_type,
                            enum_id: s.enum_id,
                            start_bus: s.start_bus,
                            path: &s.path,
                        });
                    }
                    scope_ranges_heap.push((start, scope_heap.len()));
                }
                unit_heap.reserve_exact(unit_count);
                for ((drhd, reg), &(start, end)) in table
                    .drhds
                    .iter()
                    .zip(regs.iter())
                    .zip(scope_ranges_heap.iter())
                {
                    unit_heap.push(IommuVtdUnitView {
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
                        scopes: &scope_heap[start..end],
                    });
                }
                &unit_heap[..]
            };
            Ok(IommuVtdView {
                dmar_len: table.len,
                host_addr_width: table.host_addr_width,
                flags: table.flags,
                intr_remap: table.intr_remap,
                x2apic_opt_out: table.x2apic_opt_out,
                rmrr_count: table.rmrrs.len(),
                other_structures: table.other_structures,
                units: units_slice,
            })
        }
        Err(e) => Err(e),
    };

    write_iommu_status_json_into(
        hdr,
        amd_view.as_ref().map_err(|e| *e),
        vtd_view.as_ref().map_err(|e| *e),
        out,
    );
}

// ============================================================================
// S3 Zero-DOM Streaming Update-JSON Parser
// ============================================================================

/// Zero-allocation representation of a `POST /power/sleep/policy` JSON payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct S3UpdateSpec {
    pub target: Option<S3TargetProfile>,
    pub persist: bool,
    pub reset_default: bool,
    pub enable_mask: u8,
    pub disable_mask: u8,
    pub explicit_mask: u8,
    pub explicit_vals: u8,
}

impl S3UpdateSpec {
    /// Applies the parsed update deterministically to `base` in canonical field precedence order:
    /// `reset_default` -> `enable` -> `disable` -> explicit wake-source booleans.
    #[inline]
    pub fn apply(self, base: WakePolicy) -> WakePolicy {
        let mut next = if self.reset_default {
            WakePolicy::safe_default()
        } else {
            base
        };
        for (idx, &src) in WakeSource::ALL.iter().enumerate() {
            let bit = 1u8 << idx;
            if (self.enable_mask & bit) != 0 {
                next.set_enabled(src, true);
            }
            if (self.disable_mask & bit) != 0 {
                next.set_enabled(src, false);
            }
            if (self.explicit_mask & bit) != 0 {
                next.set_enabled(src, (self.explicit_vals & bit) != 0);
            }
        }
        next
    }
}

#[derive(Clone)]
enum JsonText<'a> {
    Borrowed(&'a str),
    Stack { buf: [u8; 64], len: usize },
    Heap(String),
}

impl<'a> JsonText<'a> {
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Stack { buf, len } => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
            Self::Heap(s) => s.as_str(),
        }
    }
}

struct JsonCursor<'a> {
    raw: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(raw: &'a str) -> Self {
        Self {
            raw,
            bytes: raw.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next().ok_or_else(|| {
                String::from("invalid JSON request: EOF while parsing unicode escape")
            })?;
            let nibble = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => {
                    return Err(String::from(
                        "invalid JSON request: invalid hex digit in unicode escape",
                    ));
                }
            };
            val = (val << 4) | u16::from(nibble);
        }
        Ok(val)
    }

    fn parse_str(&mut self) -> Result<JsonText<'a>, String> {
        if self.next() != Some(b'"') {
            return Err(String::from("invalid JSON request: expected string"));
        }
        let fast_start = self.pos;
        let mut scan = fast_start;
        while let Some(&b) = self.bytes.get(scan) {
            if b == b'"' {
                self.pos = scan + 1;
                return Ok(JsonText::Borrowed(&self.raw[fast_start..scan]));
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err(String::from(
                    "invalid JSON request: unescaped control character in string",
                ));
            }
            scan += 1;
        }
        if self.bytes.get(scan) != Some(&b'\\') {
            return Err(String::from(
                "invalid JSON request: EOF while parsing string",
            ));
        }

        let mut stack_buf = [0u8; 64];
        let mut stack_len = 0usize;
        let mut heap: Option<String> = None;

        let push_bytes = |s: &[u8],
                          stack_buf: &mut [u8; 64],
                          stack_len: &mut usize,
                          heap: &mut Option<String>| {
            if let Some(h) = heap.as_mut() {
                if let Ok(part) = core::str::from_utf8(s) {
                    h.push_str(part);
                }
            } else if *stack_len + s.len() <= stack_buf.len() {
                stack_buf[*stack_len..*stack_len + s.len()].copy_from_slice(s);
                *stack_len += s.len();
            } else {
                let mut h = String::with_capacity(*stack_len + s.len() + 32);
                if let Ok(prev) = core::str::from_utf8(&stack_buf[..*stack_len]) {
                    h.push_str(prev);
                }
                if let Ok(part) = core::str::from_utf8(s) {
                    h.push_str(part);
                }
                *heap = Some(h);
            }
        };

        if scan > fast_start {
            push_bytes(
                &self.bytes[fast_start..scan],
                &mut stack_buf,
                &mut stack_len,
                &mut heap,
            );
        }
        self.pos = scan;
        loop {
            let chunk_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' {
                    break;
                }
                if b < 0x20 {
                    return Err(String::from(
                        "invalid JSON request: unescaped control character in string",
                    ));
                }
                self.pos += 1;
            }
            if self.pos > chunk_start {
                push_bytes(
                    &self.bytes[chunk_start..self.pos],
                    &mut stack_buf,
                    &mut stack_len,
                    &mut heap,
                );
            }
            match self.next() {
                Some(b'"') => {
                    return Ok(match heap {
                        Some(h) => JsonText::Heap(h),
                        None => JsonText::Stack {
                            buf: stack_buf,
                            len: stack_len,
                        },
                    });
                }
                Some(b'\\') => {
                    let esc = self.next().ok_or_else(|| {
                        String::from("invalid JSON request: EOF while parsing escape")
                    })?;
                    let ch = match esc {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(String::from(
                                        "invalid JSON request: lone leading surrogate",
                                    ));
                                }
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(String::from(
                                        "invalid JSON request: invalid trailing surrogate",
                                    ));
                                }
                                let cp = 0x1_0000u32
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(lo) - 0xDC00));
                                char::from_u32(cp).ok_or_else(|| {
                                    String::from("invalid JSON request: invalid unicode codepoint")
                                })?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(String::from(
                                    "invalid JSON request: lone trailing surrogate",
                                ));
                            } else {
                                char::from_u32(u32::from(code)).ok_or_else(|| {
                                    String::from("invalid JSON request: invalid unicode codepoint")
                                })?
                            };
                            let mut enc = [0u8; 4];
                            let s = ch.encode_utf8(&mut enc);
                            push_bytes(s.as_bytes(), &mut stack_buf, &mut stack_len, &mut heap);
                            continue;
                        }
                        _ => {
                            return Err(String::from("invalid JSON request: unknown escape"));
                        }
                    };
                    push_bytes(&[ch], &mut stack_buf, &mut stack_len, &mut heap);
                }
                _ => {
                    return Err(String::from(
                        "invalid JSON request: EOF while parsing string",
                    ));
                }
            }
        }
    }

    fn parse_bool_strict(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(String::from("not_bool"))
        }
    }

    fn skip_number(&mut self) -> Result<(), String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.next() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(String::from("invalid JSON request: invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(String::from("invalid JSON request: invalid fraction"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(String::from("invalid JSON request: invalid exponent"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if self.pos == start {
            return Err(String::from("invalid JSON request: empty number"));
        }
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_JSON_SKIP_DEPTH {
            return Err(String::from("invalid JSON request: nesting limit exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_str()?;
                Ok(())
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(()),
                        _ => return Err(String::from("invalid JSON request: expected ',' or ']'")),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_str()?;
                    self.skip_ws();
                    if self.next() != Some(b':') {
                        return Err(String::from("invalid JSON request: expected ':'"));
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(()),
                        _ => return Err(String::from("invalid JSON request: expected ',' or '}'")),
                    }
                }
            }
            _ => Err(String::from("invalid JSON request: unexpected token")),
        }
    }
}

fn format_quoted_err(prefix: &str, field: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + field.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(field);
    out.push_str(suffix);
    out
}

fn parse_wake_array(cursor: &mut JsonCursor<'_>, field_name: &str) -> Result<u8, String> {
    cursor.skip_ws();
    if cursor.peek() != Some(b'[') {
        cursor.skip_value(0)?;
        return Err(format_quoted_err(
            "'",
            field_name,
            "' must be an array of wake source names",
        ));
    }
    cursor.pos += 1;
    cursor.skip_ws();
    let mut mask = 0u8;
    if cursor.peek() == Some(b']') {
        cursor.pos += 1;
        return Ok(mask);
    }
    loop {
        cursor.skip_ws();
        if cursor.peek() != Some(b'"') {
            cursor.skip_value(0)?;
            return Err(format_quoted_err(
                "entries in '",
                field_name,
                "' must be strings",
            ));
        }
        let name = cursor.parse_str()?;
        let src = WakeSource::parse(name.as_str())
            .map_err(|_| format_quoted_err("unknown wake source '", name.as_str(), "'"))?;
        mask |= 1u8 << (src as usize);
        cursor.skip_ws();
        match cursor.next() {
            Some(b',') => continue,
            Some(b']') => return Ok(mask),
            _ => return Err(String::from("invalid JSON request: expected ',' or ']'")),
        }
    }
}

/// Parses a `POST /power/sleep/policy` JSON body into [`S3UpdateSpec`] with zero DOM heap
/// allocations on valid inputs while matching `serde_json::Value` syntax and error invariants.
pub fn parse_s3_update_json(
    body: &str,
    target_override: Option<&str>,
) -> Result<S3UpdateSpec, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(String::from(
            "empty body; expected JSON object updating S3 wake policy",
        ));
    }
    let mut cursor = JsonCursor::new(trimmed);
    cursor.skip_ws();
    if cursor.peek() != Some(b'{') {
        cursor.skip_value(0)?;
        cursor.skip_ws();
        if cursor.pos != cursor.bytes.len() {
            return Err(String::from("invalid JSON request: trailing characters"));
        }
        return Err(String::from("JSON body must be an object"));
    }
    cursor.pos += 1;
    cursor.skip_ws();

    let mut spec = S3UpdateSpec::default();
    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
        cursor.skip_ws();
        if cursor.pos != cursor.bytes.len() {
            return Err(String::from("invalid JSON request: trailing characters"));
        }
        return Ok(spec);
    }

    loop {
        cursor.skip_ws();
        if cursor.peek() != Some(b'"') {
            return Err(String::from("invalid JSON request: expected object key"));
        }
        let key = cursor.parse_str()?;
        cursor.skip_ws();
        if cursor.next() != Some(b':') {
            return Err(String::from("invalid JSON request: expected ':'"));
        }
        cursor.skip_ws();
        match key.as_str() {
            "target" => {
                if target_override.is_none() {
                    if cursor.peek() != Some(b'"') {
                        cursor.skip_value(0)?;
                        return Err(String::from("'target' must be a string"));
                    }
                    let val = cursor.parse_str()?;
                    let profile = S3TargetProfile::parse(val.as_str()).map_err(String::from)?;
                    spec.target = Some(profile);
                } else {
                    cursor.skip_value(0)?;
                }
            }
            "persist" => match cursor.parse_bool_strict() {
                Ok(v) => spec.persist = v,
                Err(_) => {
                    cursor.skip_value(0)?;
                    return Err(String::from("'persist' must be a boolean"));
                }
            },
            "reset_default" => match cursor.parse_bool_strict() {
                Ok(v) => spec.reset_default = v,
                Err(_) => {
                    cursor.skip_value(0)?;
                    return Err(String::from("'reset_default' must be a boolean"));
                }
            },
            "enable" => {
                spec.enable_mask = parse_wake_array(&mut cursor, "enable")?;
            }
            "disable" => {
                spec.disable_mask = parse_wake_array(&mut cursor, "disable")?;
            }
            other => {
                let src = WakeSource::parse(other)
                    .map_err(|_| format_quoted_err("unknown S3 wake policy field '", other, "'"))?;
                match cursor.parse_bool_strict() {
                    Ok(flag) => {
                        let bit = 1u8 << (src as usize);
                        spec.explicit_mask |= bit;
                        if flag {
                            spec.explicit_vals |= bit;
                        } else {
                            spec.explicit_vals &= !bit;
                        }
                    }
                    Err(_) => {
                        cursor.skip_value(0)?;
                        return Err(format_quoted_err("'", other, "' must be a boolean"));
                    }
                }
            }
        }
        cursor.skip_ws();
        match cursor.next() {
            Some(b',') => continue,
            Some(b'}') => break,
            _ => return Err(String::from("invalid JSON request: expected ',' or '}'")),
        }
    }
    cursor.skip_ws();
    if cursor.pos != cursor.bytes.len() {
        return Err(String::from("invalid JSON request: trailing characters"));
    }
    Ok(spec)
}

// ============================================================================
// Ring-3 VirtIO-GPU Fast BGRA8 Frame Fill + Exact FNV-1a Helpers
// ============================================================================

/// Fills a 4-byte-aligned BGRA chunk buffer with repeated `pixel` using chunked word copies.
#[inline]
pub fn fill_bgra_chunk(chunk: &mut [u8], pixel: [u8; 4]) {
    let (pixels, _) = chunk.as_chunks_mut::<4>();
    for dst in pixels {
        *dst = pixel;
    }
}

#[inline]
fn fnv1a_repeat_pixel4(mut hash: u64, px: [u8; 4], pixels: usize) -> u64 {
    let b0 = u64::from(px[0]);
    let b1 = u64::from(px[1]);
    let b2 = u64::from(px[2]);
    let b3 = u64::from(px[3]);
    for _ in 0..pixels {
        hash = (hash ^ b0).wrapping_mul(FNV1A_PRIME);
        hash = (hash ^ b1).wrapping_mul(FNV1A_PRIME);
        hash = (hash ^ b2).wrapping_mul(FNV1A_PRIME);
        hash = (hash ^ b3).wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Computes the exact 64-bit FNV-1a hash of `half_pixels` repetitions of `top_bgra` followed by
/// `half_pixels` repetitions of `bot_bgra` without scanning temporary framebuffer memory.
#[inline]
pub fn fnv1a_two_band_bgra(top_bgra: [u8; 4], bot_bgra: [u8; 4], half_pixels: usize) -> u64 {
    let h = fnv1a_repeat_pixel4(FNV1A_OFFSET_BASIS, top_bgra, half_pixels);
    fnv1a_repeat_pixel4(h, bot_bgra, half_pixels)
}
