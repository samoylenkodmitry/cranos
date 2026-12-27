use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::gpu_protocol::{
    AllocHostSlotResp, AllocHostSlotRespRef, FenceSubmissionLedger, Frame, FrameDecoder,
    FrameHeader, GrantedBlobPageTable, HEADER_BYTES, NvencInitReq, Opcode, PfnRun,
    ServiceBackingRegions, WireStatus, validate_host_slot_pfn_chunks, validate_host_slot_pfn_runs,
};
use cranos_runtime::gpu_service::{ClientGrant, HOST_NVENC_GEN_MIN, host_nvenc_channel_gen};
use cranos_runtime::host_nvenc::{HostNvencEvent, HostNvencPool, write_scatter_gather_rows};
use cranos_runtime::iommu_domain::{
    BootDisplayEvidence, DMAR_TYPE_DRHD, DMAR_TYPE_RMRR, DriverMsiSlotTable, FlrResult,
    IommuEventLog, IommuHardware, IsolationSession, MSI_CTRL_64BIT, MSI_CTRL_ENABLE, MSI_CTRL_PVM,
    MSIX_CTRL_ENABLE, MsiAttachError, PAGE_SIZE_2M, PAGE_SIZE_4K, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX,
    PciDeviceTarget, PciFuncInfo, PciFunctionReservationTable, PciMsiConfigIo, PciMsixTableIo,
    QuarantineReason, VtdRegSnapshot, attach_and_verify_pci_msi, attach_and_verify_pci_msix,
    build_pci_msi_program, parse_dmar, parse_pci_interrupt_capability,
    primary_flr_passthrough_func, select_vtd_drhd_from_raw_dmar,
    select_vtd_drhd_index_for_bdf_with_bridges, validate_driver_dma_span,
    validate_driver_pci_target, validate_driver_pci_target_with_boot_display,
    validate_driver_zero_dma_span, validate_guest_span, validate_vtd_driver_dma_hpa_width,
    validate_vtd_unit_for_driver_isolation,
};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, MAX_MANIFEST_ENTRIES, PackBuildCapture, ReproducibilityMismatch,
    ShaderPackInput, ShaderPackManifest, ShaderPackStore, ShaderPackStoreError, ShaderSmArch,
    ShaderStoreIo, ShaderStorePersistError, build_provenance_manifest, install_recovery_tx,
    promote_candidate_tx, restore_store_from, sha256_bytes, stage_candidate_tx,
};
use cranos_runtime::wgsl_pipeline::ShaderStage;

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(size: usize) {
    let _ = TRACK_ACTIVE.try_with(|active| {
        if active.get() {
            let _ = TRACK_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = TRACK_BYTES.try_with(|b| b.set(b.get().saturating_add(size)));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn touch_tls() {
    TRACK_ACTIVE.with(|a| a.set(false));
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    touch_tls();
    TRACK_ACTIVE.with(|a| a.set(true));
    let out = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    (
        out,
        TRACK_ALLOCS.with(Cell::get),
        TRACK_BYTES.with(Cell::get),
    )
}

fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x1000_0000_01B3)
}

fn checksum_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01B3);
    }
    h
}

fn encode_alloc_slot_payload(
    slot_gen: u64,
    mapped_size: u64,
    map_info: u32,
    runs: &[PfnRun],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + runs.len() * 16);
    out.extend_from_slice(&slot_gen.to_le_bytes());
    out.extend_from_slice(&mapped_size.to_le_bytes());
    out.extend_from_slice(&map_info.to_le_bytes());
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    for r in runs {
        out.extend_from_slice(&r.guest_pfn.to_le_bytes());
        out.extend_from_slice(&r.page_count.to_le_bytes());
    }
    out
}

fn encode_nvenc_reply(
    client_generation: u32,
    seq: u64,
    frame_index: u64,
    chunk: &[u8],
    out: &mut Vec<u8>,
) {
    let payload_len = 24 + chunk.len();
    let hdr = FrameHeader::new_request(
        Opcode::NvencEncodeHostSlot,
        client_generation,
        seq,
        payload_len,
    )
    .unwrap()
    .with_flags(WireStatus::Ok as u32);
    out.clear();
    out.reserve(HEADER_BYTES + payload_len);
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(&frame_index.to_le_bytes());
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&280u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(chunk);
}

fn build_scope(scope_type: u8, start_bus: u8, path: &[(u8, u8)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + path.len() * 2);
    out.push(scope_type);
    out.push((6 + path.len() * 2) as u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(0);
    out.push(start_bus);
    for &(d, f) in path {
        out.push(d);
        out.push(f);
    }
    out
}

fn build_dmar_bytes(structs: Vec<Vec<u8>>) -> Vec<u8> {
    let mut tbl = vec![0u8; 48];
    tbl[0..4].copy_from_slice(b"DMAR");
    tbl[36] = 47;
    tbl[37] = 1;
    for s in structs {
        tbl.extend_from_slice(&s);
    }
    let total_len = tbl.len() as u32;
    tbl[4..8].copy_from_slice(&total_len.to_le_bytes());
    let sum = tbl.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    tbl[9] = 0u8.wrapping_sub(sum);
    tbl
}

fn build_drhd(flags: u8, segment: u16, reg_base: u64, scopes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0u8; 16];
    out[0..2].copy_from_slice(&DMAR_TYPE_DRHD.to_le_bytes());
    out[4] = flags;
    out[5] = 0;
    out[6..8].copy_from_slice(&segment.to_le_bytes());
    out[8..16].copy_from_slice(&reg_base.to_le_bytes());
    for sc in scopes {
        out.extend_from_slice(sc);
    }
    let len = out.len() as u16;
    out[2..4].copy_from_slice(&len.to_le_bytes());
    out
}

fn build_rmrr(segment: u16, base: u64, limit: u64, scopes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0u8; 24];
    out[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
    out[6..8].copy_from_slice(&segment.to_le_bytes());
    out[8..16].copy_from_slice(&base.to_le_bytes());
    out[16..24].copy_from_slice(&limit.to_le_bytes());
    for sc in scopes {
        out.extend_from_slice(sc);
    }
    let len = out.len() as u16;
    out[2..4].copy_from_slice(&len.to_le_bytes());
    out
}

fn build_manifest_and_pack(
    sm: ShaderSmArch,
    entry_count: usize,
    tag: u8,
) -> (ShaderPackManifest, Vec<u8>) {
    let cid = 0xA11C_E001_5700_0001;
    let tc = sha256_bytes(b"cranos-nak-570.144-stream289");
    let mut entries_src = Vec::with_capacity(entry_count);
    let mut blobs = Vec::with_capacity(entry_count);
    for idx in 0..entry_count {
        let name = format!("shader_ep_{idx}");
        let wgsl = format!(
            "@fragment fn {name}() -> @location(0) vec4<f32> {{ return vec4<f32>({idx}.0); }}"
        );
        let stage = match idx % 3 {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let stage_code = match stage {
            ShaderStage::Vertex => 0,
            ShaderStage::Fragment => 4,
            ShaderStage::Compute => 5,
        };
        let mut hdr = [0u32; 32];
        hdr[0] = sm.as_u32();
        hdr[1] = stage_code;
        let code = vec![(idx as u8).wrapping_add(tag); 48];
        let crnv = encode_crnv_bytes_for_sm(sm.as_u32(), stage_code, 16, &hdr, &code);
        entries_src.push((
            name,
            sha256_bytes(wgsl.as_bytes()),
            sha256_bytes(b"NAGA_IR"),
            fnv1a64(wgsl.as_bytes()),
            idx as u64,
            stage,
        ));
        blobs.push(crnv);
    }
    let archive_entries: Vec<(CrnpStageKey, &[u8])> = entries_src
        .iter()
        .zip(&blobs)
        .map(|((name, _, _, sh, oh, _), b)| {
            (
                CrnpStageKey {
                    source_hash: *sh,
                    overrides_hash: *oh,
                    entry_hash: fnv1a64(name.as_bytes()),
                },
                b.as_slice(),
            )
        })
        .collect();
    let pack = encode_crnp_v2_pack(sm.as_u32(), cid, &archive_entries);
    let inputs: Vec<ShaderPackInput<'_>> = entries_src
        .iter()
        .map(|(name, w, n, sh, oh, stage)| ShaderPackInput {
            wgsl_sha256: *w,
            naga_ir_sha256: *n,
            source_hash: *sh,
            overrides_hash: *oh,
            stage: *stage,
            entry_point: name.as_str(),
        })
        .collect();
    let man = build_provenance_manifest(sm, cid, tc, true, &inputs, &pack).unwrap();
    (man, pack)
}

#[derive(Default)]
struct MemEspIo {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl ShaderStoreIo for MemEspIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow().get(path).cloned())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        self.banks
            .borrow_mut()
            .insert(String::from(path), data.to_vec());
        Ok(())
    }
}

struct FakeCfgIo {
    cfg: [u8; 256],
    table: [[u32; 4]; 16],
    fail_verify_enable: bool,
    fail_disable: bool,
    vanish_during_readback: bool,
}

impl FakeCfgIo {
    fn new_msi(cap_off: u8, is_64: bool, pvm: bool) -> Self {
        let mut cfg = [0u8; 256];
        cfg[0] = 0xDE;
        cfg[1] = 0x10;
        cfg[6] = 0x10;
        cfg[0x34] = cap_off;
        cfg[cap_off as usize] = PCI_CAP_ID_MSI;
        cfg[cap_off as usize + 1] = 0;
        let mut ctrl = 0u16;
        if is_64 {
            ctrl |= MSI_CTRL_64BIT;
        }
        if pvm {
            ctrl |= MSI_CTRL_PVM;
        }
        cfg[cap_off as usize + 2..cap_off as usize + 4].copy_from_slice(&ctrl.to_le_bytes());
        Self {
            cfg,
            table: [[0; 4]; 16],
            fail_verify_enable: false,
            fail_disable: false,
            vanish_during_readback: false,
        }
    }

    fn new_msix(cap_off: u8, entries: u16) -> Self {
        let mut cfg = [0u8; 256];
        cfg[0] = 0xDE;
        cfg[1] = 0x10;
        cfg[6] = 0x10;
        cfg[0x34] = cap_off;
        cfg[cap_off as usize] = PCI_CAP_ID_MSIX;
        cfg[cap_off as usize + 1] = 0;
        let ctrl = (entries - 1) & 0x07FF;
        cfg[cap_off as usize + 2..cap_off as usize + 4].copy_from_slice(&ctrl.to_le_bytes());
        cfg[cap_off as usize + 4..cap_off as usize + 8].copy_from_slice(&0x1000u32.to_le_bytes());
        cfg[cap_off as usize + 8..cap_off as usize + 12].copy_from_slice(&0x2000u32.to_le_bytes());
        Self {
            cfg,
            table: [[0; 4]; 16],
            fail_verify_enable: false,
            fail_disable: false,
            vanish_during_readback: false,
        }
    }
}

impl PciMsiConfigIo for FakeCfgIo {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        if self.vanish_during_readback && offset == 0 {
            return 0xFFFF;
        }
        let off = usize::from(offset);
        u16::from_le_bytes([self.cfg[off], self.cfg[off + 1]])
    }

    fn read_cfg32(&mut self, offset: u8) -> u32 {
        let off = usize::from(offset);
        u32::from_le_bytes([
            self.cfg[off],
            self.cfg[off + 1],
            self.cfg[off + 2],
            self.cfg[off + 3],
        ])
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        let off = usize::from(offset);
        let mut stored = val;
        if self.fail_verify_enable && (val & MSI_CTRL_ENABLE) != 0 {
            stored &= !MSI_CTRL_ENABLE;
        }
        if self.fail_disable && (val & MSI_CTRL_ENABLE) == 0 && (val & MSIX_CTRL_ENABLE) == 0 {
            stored |= MSI_CTRL_ENABLE | MSIX_CTRL_ENABLE;
        }
        self.cfg[off..off + 2].copy_from_slice(&stored.to_le_bytes());
    }

    fn write_cfg32(&mut self, offset: u8, val: u32) {
        let off = usize::from(offset);
        self.cfg[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn clear_slot_counter(&mut self, _slot: usize) {}
}

impl PciMsixTableIo for FakeCfgIo {
    fn read_table32(&mut self, entry: u16, dword_index: u8) -> u32 {
        self.table[usize::from(entry)][usize::from(dword_index)]
    }

    fn write_table32(&mut self, entry: u16, dword_index: u8, val: u32) {
        let mut stored = val;
        if self.fail_disable && entry == 0 && dword_index == 3 {
            stored = 0;
        }
        if self.fail_verify_enable && entry == 0 && dword_index == 3 && val == 0 {
            stored = 1;
        }
        self.table[usize::from(entry)][usize::from(dword_index)] = stored;
    }
}

struct QuiesceFailHw(Rc<RefCell<bool>>);

impl IommuHardware for QuiesceFailHw {
    fn is_enabled(&self) -> bool {
        false
    }

    fn read_pci_command(&mut self, _func: PciFuncInfo) -> u16 {
        0x0007
    }

    fn write_pci_command(&mut self, _func: PciFuncInfo, _cmd: u16) {}

    fn quiesce_dma(&mut self, _func: PciFuncInfo) -> bool {
        false
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        Ok(FlrResult {
            vendor: func.vendor,
            device: func.device,
            elapsed_ms: 1,
            trans_pending_cleared: true,
        })
    }

    fn program_and_enable(&mut self, _: &[PciFuncInfo], _: u64, _: usize) -> Result<(), String> {
        Ok(())
    }

    fn flush_devids_sync(&mut self, _: &[u16]) -> bool {
        true
    }

    fn write_passthrough_dtes(&mut self, _: &[u16]) {}

    fn read_event_log(&self) -> IommuEventLog {
        IommuEventLog::default()
    }

    fn write_read_window(
        &mut self,
        _: Option<cranos_runtime::iommu_domain::ReadWindow>,
    ) -> Result<(), String> {
        Ok(())
    }

    fn clear_io_page_tables(&mut self) {}

    fn restore_iommu_registers(&mut self) {}

    fn quarantine_ram(&mut self, _: u64, _: usize, _: QuarantineReason) {}

    fn release_busy_lock(&mut self) {
        *self.0.borrow_mut() = false;
    }
}

fn ref_shader_status_json(
    store: &ShaderPackStore,
    active_bank: Option<usize>,
    unreadable_banks: usize,
    corrupt_banks: usize,
    store_unavailable: Option<&str>,
    warnings: &[String],
) -> String {
    use core::fmt::Write as _;

    fn hex32(b: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for &v in b {
            let _ = write!(s, "{v:02x}");
        }
        s
    }

    fn esc(s: &str) -> String {
        let mut out = String::new();
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_control() => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out
    }

    fn man_json(m: Option<&ShaderPackManifest>) -> String {
        match m {
            None => String::from("null"),
            Some(man) => format!(
                "{{\"pack_sha256\":\"{}\",\"toolchain_sha256\":\"{}\",\"compiler_id\":\"{:#018x}\",\"format_version\":{},\"entries\":{},\"offline_linux_free\":{}}}",
                hex32(&man.pack_sha256),
                hex32(&man.toolchain_sha256),
                man.compiler_id,
                man.format_version,
                man.entry_count,
                man.offline_linux_free
            ),
        }
    }

    let mut out = format!(
        "{{\"magic\":\"CRNSHD01\",\"version\":1,\"generation\":{},\"pinned_compiler_id\":\"{:#018x}\",\"promotions\":{},\"rollbacks\":{},\"total_provenance_entries\":{},\"active_bank\":{},\"unreadable_banks\":{unreadable_banks},\"corrupt_banks\":{corrupt_banks},\"store_unavailable\":{},\"warnings\":[",
        store.generation,
        store.pinned_compiler_id,
        store.promotions,
        store.rollbacks,
        store.total_provenance_entries(),
        active_bank.map_or_else(|| String::from("null"), |b| format!("{b}")),
        store_unavailable.map_or_else(|| String::from("null"), |m| format!("\"{}\"", esc(m))),
    );
    for (i, w) in warnings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", esc(w));
    }
    out.push_str("],\"matrix\":[");
    for (i, slot) in store.slots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"sm\":{},\"arch\":\"{}\",\"active_slot\":\"{}\",\"recovery\":{},\"stable\":{},\"candidate\":{}}}",
            slot.sm.as_u32(),
            slot.sm.name(),
            slot.active_slot.as_str(),
            man_json(slot.recovery.as_ref()),
            man_json(slot.stable.as_ref()),
            man_json(slot.candidate.as_ref()),
        );
    }
    out.push_str("]}\n");
    out
}

#[test]
fn bit_exact_parity_across_all_four_modules() {
    // 1. gpu_protocol: stack-sorted out-of-order spans (<=16 AND >16), error messages, FenceSubmissionLedger
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 16 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let mut ooo_runs_12 = Vec::new();
    for i in (0..12u64).rev() {
        ooo_runs_12.push(PfnRun {
            guest_pfn: i * 4,
            page_count: 2,
        });
    }
    let payload_12 = encode_alloc_slot_payload(11, 24 * PAGE_4K, 1, &ooo_runs_12);
    let ref_12 = AllocHostSlotRespRef::decode(&payload_12).unwrap();
    let own_12 = AllocHostSlotResp::decode(&payload_12).unwrap();
    let ranges_chunk_12 = validate_host_slot_pfn_chunks(&regions, 24 * PAGE_4K, &ref_12).unwrap();
    let ranges_run_12 = validate_host_slot_pfn_runs(&regions, 24 * PAGE_4K, &own_12).unwrap();
    assert_eq!(ranges_chunk_12, ranges_run_12);

    let mut ooo_runs_20 = Vec::new();
    for i in (0..20u64).rev() {
        ooo_runs_20.push(PfnRun {
            guest_pfn: i * 4,
            page_count: 2,
        });
    }
    let payload_20 = encode_alloc_slot_payload(12, 40 * PAGE_4K, 1, &ooo_runs_20);
    let ref_20 = AllocHostSlotRespRef::decode(&payload_20).unwrap();
    let own_20 = AllocHostSlotResp::decode(&payload_20).unwrap();
    let ranges_chunk_20 = validate_host_slot_pfn_chunks(&regions, 40 * PAGE_4K, &ref_20).unwrap();
    let ranges_run_20 = validate_host_slot_pfn_runs(&regions, 40 * PAGE_4K, &own_20).unwrap();
    assert_eq!(ranges_chunk_20, ranges_run_20);

    let alias_ooo = [
        PfnRun {
            guest_pfn: 40,
            page_count: 2,
        },
        PfnRun {
            guest_pfn: 10,
            page_count: 2,
        },
        PfnRun {
            guest_pfn: 41,
            page_count: 2,
        },
    ];
    let alias_payload = encode_alloc_slot_payload(13, 6 * PAGE_4K, 1, &alias_ooo);
    let alias_ref = AllocHostSlotRespRef::decode(&alias_payload).unwrap();
    let alias_own = AllocHostSlotResp::decode(&alias_payload).unwrap();
    let alias_err = validate_host_slot_pfn_chunks(&regions, 6 * PAGE_4K, &alias_ref).unwrap_err();
    assert_eq!(
        alias_err,
        validate_host_slot_pfn_runs(&regions, 6 * PAGE_4K, &alias_own).unwrap_err()
    );
    assert!(alias_err.contains("aliases"));

    let mut table = GrantedBlobPageTable::new();
    let host_grant = ClientGrant {
        service_generation: 1,
        client_generation: u64::from(HOST_NVENC_GEN_MIN),
    };
    table
        .reserve_host_spans(host_grant, 0, 1, &ranges_chunk_12)
        .unwrap();
    assert_eq!(table.host_span_count(), 12);
    assert!(
        table
            .reserve_host_spans(host_grant, 1, 2, &ranges_chunk_20)
            .is_err()
    );
    table.release_host_spans(host_grant, 0, 1);
    assert_eq!(table.host_span_count(), 0);
    table
        .reserve_host_spans(host_grant, 0, 3, &ranges_chunk_20)
        .unwrap();
    assert_eq!(table.host_span_count(), 20);

    let mut bad_magic = FrameHeader::new_request(Opcode::Hello, 1, 1, 0)
        .unwrap()
        .encode();
    bad_magic[0] ^= 1;
    let magic_err = FrameHeader::decode(&bad_magic).unwrap_err();
    assert_eq!(magic_err, "invalid GPU wire magic 0x43475054");

    let mut ledger = FenceSubmissionLedger::new();
    let user_grant = ClientGrant {
        service_generation: 1,
        client_generation: 7,
    };
    let svc_id = ledger.record_submit(user_grant, 1, 0, 10, 1, 1).unwrap();
    assert_eq!(svc_id, 1);
    assert_eq!(
        ledger
            .record_submit(user_grant, 1, 0, 10, 1, 1)
            .unwrap_err(),
        "non-monotonic fence 10 <= 10 on ctx=1 ring=0"
    );
    assert_eq!(ledger.retire_fence(user_grant, 1, 0, 99), 0);

    // 2. host_nvenc: Opcode/WireStatus names + error formatting + full 2-slot flow
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);
    assert_eq!(
        pool.init_channel(
            99,
            NvencInitReq {
                width: 1280,
                height: 720,
                fps_num: 60,
                fps_den: 1,
                bitrate_bps: 10_000_000,
                max_bitrate_bps: 15_000_000,
                codec: 0,
                format: 0,
            }
        )
        .unwrap_err(),
        "invalid host NVENC channel 99"
    );
    let init_req = NvencInitReq {
        width: 1280,
        height: 720,
        fps_num: 60,
        fps_den: 1,
        bitrate_bps: 10_000_000,
        max_bitrate_bps: 15_000_000,
        codec: 0,
        format: 0,
    };
    pool.init_channel(0, init_req).unwrap();
    let init_tx = pool.pop_service_tx_frame().unwrap();
    let unknown_reply = Frame {
        header: FrameHeader {
            opcode: Opcode::NvencInit,
            status_or_flags: 0x1234,
            payload_len: 0,
            client_generation: init_tx.header.client_generation,
            seq: init_tx.header.seq,
        },
        payload: Vec::new(),
    };
    pool.handle_service_frame(unknown_reply, |_| Ok(()))
        .unwrap();
    match pool.pop_event().unwrap() {
        HostNvencEvent::Initialized {
            channel: 0,
            result: Err(msg),
        } => {
            assert_eq!(msg, "NVENC_INIT failed with unknown GPU-service status");
        }
        other => panic!("unexpected event {other:?}"),
    }
    pool.init_channel(0, init_req).unwrap();
    let init_tx2 = pool.pop_service_tx_frame().unwrap();
    let io_reply = Frame {
        header: FrameHeader {
            opcode: Opcode::NvencInit,
            status_or_flags: WireStatus::Unsupported as u32,
            payload_len: 0,
            client_generation: init_tx2.header.client_generation,
            seq: init_tx2.header.seq,
        },
        payload: Vec::new(),
    };
    pool.handle_service_frame(io_reply, |_| Ok(())).unwrap();
    match pool.pop_event().unwrap() {
        HostNvencEvent::Initialized {
            channel: 0,
            result: Err(msg),
        } => {
            assert_eq!(msg, "NVENC_INIT failed with GPU-service status Unsupported");
        }
        other => panic!("unexpected event {other:?}"),
    }

    // 3. shader_pack_store: JSON parity, all Error Display formatting, promote_candidate_tx
    let (m75, p75) = build_manifest_and_pack(ShaderSmArch::Sm75, 4, 1);
    let (m86, _) = build_manifest_and_pack(ShaderSmArch::Sm86, 4, 2);
    let mut store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    store.generation = 42;
    store.promotions = 9;
    store.rollbacks = 2;
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).stable = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Stable;
    store.slot_mut(ShaderSmArch::Sm86).recovery = Some(m86.clone());
    store.slot_mut(ShaderSmArch::Sm86).active_slot = ActivePackSlot::Recovery;
    let warns = vec![String::from("bank 1 \"quoted\"\nline"), String::from("ok")];
    let got_json = store.to_status_json(Some(1), 0, 1, Some("err\t\"x\""), &warns);
    let ref_json = ref_shader_status_json(&store, Some(1), 0, 1, Some("err\t\"x\""), &warns);
    assert_eq!(got_json, ref_json);
    let got_json_none = store.to_status_json(None, 2, 0, None, &[]);
    let ref_json_none = ref_shader_status_json(&store, None, 2, 0, None, &[]);
    assert_eq!(got_json_none, ref_json_none);

    let err_cases: Vec<ShaderPackStoreError> = vec![
        ShaderPackStoreError::UnsupportedSm(70),
        ShaderPackStoreError::SmMismatch {
            expected: 75,
            got: 86,
        },
        ShaderPackStoreError::CompilerIdUnpinnedOrZero,
        ShaderPackStoreError::CompilerIdMismatch {
            expected: 1,
            got: 0xDEAD_BEEF_0000_0002,
        },
        ShaderPackStoreError::InvalidFormatVersion {
            expected: 2,
            got: 1,
        },
        ShaderPackStoreError::LinuxDependencyPresent,
        ShaderPackStoreError::InvalidManifest(String::from("bad count")),
        ShaderPackStoreError::ArchiveDigestMismatch,
        ShaderPackStoreError::InvalidCrnpArchive(String::from("truncated")),
        ShaderPackStoreError::MissingArchiveEntry {
            entry_point: String::from("vs_main"),
            source_hash: 0x1234,
        },
        ShaderPackStoreError::SassDigestMismatch {
            entry_point: String::from("fs_main"),
        },
        ShaderPackStoreError::RecoveryAlreadyPinned(ShaderSmArch::Sm89),
        ShaderPackStoreError::NoCandidateStaged(ShaderSmArch::Sm86),
        ShaderPackStoreError::NoRollbackTarget(ShaderSmArch::Sm75),
        ShaderPackStoreError::Reproducibility(ReproducibilityMismatch::ArchiveByteDrift {
            build_index: 2,
            first_diff_offset: 77,
            expected_byte: 0x0A,
            got_byte: 0xFF,
        }),
        ShaderPackStoreError::Reproducibility(ReproducibilityMismatch::CompilerIdDrift {
            build_index: 1,
            expected: 0x11,
            got: 0x22,
        }),
        ShaderPackStoreError::Persist(ShaderStorePersistError::AbortedClean(String::from(
            "io fail",
        ))),
    ];
    for e in &err_cases {
        let displayed = e.to_string();
        assert!(!displayed.is_empty());
        assert_eq!(format!("{e}"), displayed);
    }

    let io = MemEspIo::default();
    let mut active_bank = None;
    let mut tx_store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    install_recovery_tx(
        &io,
        &mut tx_store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m75.clone(),
        &p75,
    )
    .unwrap();
    let (cand_m, cand_p) = build_manifest_and_pack(ShaderSmArch::Sm75, 4, 99);
    stage_candidate_tx(
        &io,
        &mut tx_store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        cand_m.clone(),
        &cand_p,
        true,
    )
    .unwrap();
    let captures = [
        PackBuildCapture {
            manifest: &cand_m,
            pack_bytes: &cand_p,
        },
        PackBuildCapture {
            manifest: &cand_m,
            pack_bytes: &cand_p,
        },
        PackBuildCapture {
            manifest: &cand_m,
            pack_bytes: &cand_p,
        },
    ];
    promote_candidate_tx(
        &io,
        &mut tx_store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &cand_p,
        Some(&captures),
    )
    .unwrap();
    assert_eq!(
        tx_store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Stable
    );
    let restored = restore_store_from(&io, 0xA11C_E001_5700_0001);
    assert_eq!(restored.store.generation, tx_store.generation);

    // 4. iommu_domain: BDF formatting, {:#04x}, {:#x}, MSI/MSI-X, DMAR raw vs parsed error parity
    assert_eq!(
        primary_flr_passthrough_func(&[PciFuncInfo {
            bus: 0x0A,
            dev: 0x1F,
            func: 3,
            vendor: 0x10DE,
            device: 0x1F14,
            flr_supported: false,
        }])
        .unwrap_err(),
        "host GPU slot has no primary function 0 for bare-metal passthrough"
    );
    assert_eq!(
        primary_flr_passthrough_func(&[PciFuncInfo {
            bus: 0x0A,
            dev: 0x1F,
            func: 0,
            vendor: 0x10DE,
            device: 0x1F14,
            flr_supported: false,
        }])
        .unwrap_err(),
        "primary GPU 0a:1f.0 does not advertise PCIe FLReset+"
    );
    assert_eq!(
        validate_driver_dma_span(0x1001, PAGE_SIZE_4K).unwrap_err(),
        "driver DMA span 0x1001 (0x1000 B) must be 4 KiB aligned"
    );
    assert_eq!(
        validate_driver_zero_dma_span(0, 4096).unwrap_err(),
        "zero-DMA driver domain requires dma_hpa=0 and dma_bytes=0 (got 0x0, 0x1000)"
    );
    assert_eq!(
        validate_guest_span(0x10_0000, PAGE_SIZE_2M).unwrap_err(),
        "guest RAM 0x100000 (0x200000 B) must be 2 MiB aligned"
    );
    assert_eq!(
        validate_driver_pci_target(
            PciDeviceTarget {
                bus: 0,
                dev: 2,
                func: 0,
                vendor: 0x8086,
                device: 0x25AB,
                class_code: 0x08,
                subclass: 0x80,
                prog_if: 0,
                flr_supported: false,
            },
            &[]
        )
        .unwrap_err(),
        "refusing driver PCI isolation on 00:02.0 (8086:25ab): hardware watchdog controller"
    );
    assert_eq!(
        build_pci_msi_program(
            parse_pci_interrupt_capability(&FakeCfgIo::new_msi(0x50, true, true).cfg)
                .map(|c| match c {
                    cranos_runtime::iommu_domain::PciInterruptCap::Msi(m) => m,
                    _ => unreachable!(),
                })
                .unwrap(),
            0x01,
            0x0F
        )
        .unwrap_err(),
        "invalid host MSI IDT vector 0x0f"
    );
    let mut msi_io = FakeCfgIo::new_msi(0x50, true, true);
    msi_io.fail_verify_enable = true;
    msi_io.fail_disable = true;
    let mut msi_slots = DriverMsiSlotTable::new();
    let cfg_copy = msi_io.cfg;
    let msi_err =
        attach_and_verify_pci_msi(&mut msi_io, &mut msi_slots, (3, 4, 5), &cfg_copy, 0, 0x40)
            .unwrap_err();
    match msi_err {
        MsiAttachError::FailedQuarantined(msg) => {
            assert!(msg.starts_with("PCI 03:04.5 MSI readback verification failed"));
            assert!(msg.ends_with("MSI disable readback failed, vector slot quarantined"));
        }
        other => panic!("expected FailedQuarantined, got {other:?}"),
    }

    let mut msix_io = FakeCfgIo::new_msix(0x60, 4);
    msix_io.fail_verify_enable = true;
    let msix_cap = match parse_pci_interrupt_capability(&msix_io.cfg).unwrap() {
        cranos_runtime::iommu_domain::PciInterruptCap::Msix(c) => c,
        _ => unreachable!(),
    };
    let mut msix_slots = DriverMsiSlotTable::new();
    let msix_err =
        attach_and_verify_pci_msix(&mut msix_io, &mut msix_slots, (4, 5, 6), msix_cap, 0, 0x50)
            .unwrap_err();
    match msix_err {
        MsiAttachError::FailedClean(msg) => {
            assert!(msg.starts_with("PCI 04:05.6 MSI-X readback verification failed"));
        }
        other => panic!("expected FailedClean, got {other:?}"),
    }

    let dmar_raw = build_dmar_bytes(vec![
        build_drhd(0, 0, 0xFED9_0000, &[build_scope(1, 0, &[(0x1F, 0)])]),
        build_rmrr(0, 0x1000, 0x2000, &[build_scope(1, 0, &[(0x1D, 0)])]),
    ]);
    let parsed = parse_dmar(&dmar_raw).unwrap();
    assert_eq!(
        select_vtd_drhd_from_raw_dmar(&dmar_raw, 0, 0x1D, 0, |_, _, _| None).unwrap_err(),
        select_vtd_drhd_index_for_bdf_with_bridges(&parsed, 0, 0x1D, 0, |_, _, _| None)
            .unwrap_err()
    );
    assert_eq!(
        select_vtd_drhd_from_raw_dmar(&dmar_raw, 0, 0x1E, 0, |_, _, _| None).unwrap_err(),
        select_vtd_drhd_index_for_bdf_with_bridges(&parsed, 0, 0x1E, 0, |_, _, _| None)
            .unwrap_err()
    );

    let locked = Rc::new(RefCell::new(true));
    let attach_err = IsolationSession::attach(
        QuiesceFailHw(locked.clone()),
        vec![PciFuncInfo {
            bus: 7,
            dev: 0,
            func: 0,
            vendor: 0x10DE,
            device: 0x1F14,
            flr_supported: true,
        }],
        0x2000_0000,
        PAGE_SIZE_2M,
    )
    .err()
    .unwrap();
    assert_eq!(
        attach_err,
        "PCI 07:00.0 did not drain DMA transactions before IOMMU attach"
    );
    assert!(!*locked.borrow());
}

#[test]
fn zero_alloc_steady_state_canary() {
    // Prepare warmed state for all 4 modules BEFORE enabling counting allocator.
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 64 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let mut ooo_ranges_8 = Vec::with_capacity(8);
    for i in (0..8u64).rev() {
        let base = 0x2_0001_0000 + i * 0x1_0000;
        ooo_ranges_8.push(base..(base + 0x2000));
    }
    let host_grant = ClientGrant {
        service_generation: 1,
        client_generation: u64::from(HOST_NVENC_GEN_MIN),
    };
    let mut page_table = GrantedBlobPageTable::new();
    // Anchor 1 permanent span so the 11-slot BTreeMap root node stays allocated (1 + 8 <= 11).
    let anchor = 0x2_0000_0000..0x2_0000_2000;
    page_table
        .reserve_host_spans(host_grant, 1, 999_999, core::slice::from_ref(&anchor))
        .unwrap();
    let hdr_bytes = FrameHeader::new_request(Opcode::PollFences, 9, 42, 0)
        .unwrap()
        .encode();

    // HostNvencPool ready channel + slot with pooled bitstream
    let mut pool = HostNvencPool::new();
    let svc_ram_hpa = regions.service_ram_hpa;
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);
    let cgen = host_nvenc_channel_gen(0).unwrap();
    pool.init_channel(
        0,
        NvencInitReq {
            width: 640,
            height: 360,
            fps_num: 60,
            fps_den: 1,
            bitrate_bps: 5_000_000,
            max_bitrate_bps: 8_000_000,
            codec: 0,
            format: 0,
        },
    )
    .unwrap();
    let init_req = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame_ref(
        cranos_runtime::gpu_protocol::FrameRef {
            header: FrameHeader::new_request(Opcode::NvencInit, cgen, init_req.header.seq, 0)
                .unwrap()
                .with_flags(WireStatus::Ok as u32),
            payload: &[],
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();

    let slot_runs = [PfnRun {
        guest_pfn: 100,
        page_count: 225, // 640*4*360 = 921,600 bytes = 225 * 4 KiB
    }];
    let slot_payload = encode_alloc_slot_payload(1, 225 * PAGE_4K, 1, &slot_runs);
    pool.alloc_slot(0, 0, 640 * 4).unwrap();
    let alloc_tx = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame_ref(
        cranos_runtime::gpu_protocol::FrameRef {
            header: FrameHeader::new_request(
                Opcode::NvencAllocHostSlot,
                cgen,
                alloc_tx.header.seq,
                slot_payload.len(),
            )
            .unwrap()
            .with_flags(WireStatus::Ok as u32),
            payload: &slot_payload,
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();

    // Warm up bitstream pool + FrameDecoder + VecDeque
    let chunk = [0xABu8; 64];
    let mut svc_ram = vec![0u8; 64 << 20];
    let src_pixels = vec![0x55u8; 640 * 4 * 360];
    let mut rx_wire = Vec::with_capacity(256);
    let mut tx_wire = vec![0u8; 256];
    let mut dec = FrameDecoder::new();
    encode_nvenc_reply(cgen, 999_999, 0, &chunk, &mut rx_wire);
    dec.push_bytes(&rx_wire).unwrap();
    let _ = dec.next_frame().unwrap();
    pool.recycle_encoded_bitstream(0, Vec::with_capacity(1024));
    let mut pfn_spans_buf = Vec::with_capacity(16);
    let mut pfn_scratch_buf = Vec::with_capacity(16);
    let map_payload = {
        let mut out = Vec::with_capacity(16 + 12 * 16);
        out.extend_from_slice(&(12 * PAGE_4K).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&12u32.to_le_bytes());
        for idx in (0..12u64).rev() {
            out.extend_from_slice(&(idx * 4).to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
        }
        out
    };
    let map_ref = cranos_runtime::gpu_protocol::MapBlobRespRef::decode(&map_payload).unwrap();
    let map_regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 64 << 20,
        gpu_bar1: None,
    };

    // ShaderPackStore warmed status JSON + encoded CRNSHD01 blob
    let (m75, p75) = build_manifest_and_pack(ShaderSmArch::Sm75, 8, 5);
    let mut store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).stable = Some(m75);
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Stable;
    let raw_store = store.encode().unwrap();
    let warnings = vec![String::from("steady")];
    let mut json_buf = String::with_capacity(4096);
    store.write_status_json(Some(0), 0, 0, None, &warnings, &mut json_buf);

    // IOMMU warmed raw DMAR + BDF table
    let dmar_raw = build_dmar_bytes(vec![build_drhd(
        1,
        0,
        0xFED9_0000,
        &[build_scope(1, 0, &[(0x1F, 0)])],
    )]);
    let drhd_struct = &parse_dmar(&dmar_raw).unwrap().drhds[0].clone();
    let vtd_regs = VtdRegSnapshot {
        ver: 0x10,
        cap: 2u64 | (0x04 << 8) | (0x10 << 24) | (0x01 << 40),
        ecap: (1 << 0) | (1 << 6) | (0x20 << 8),
        gsts: 0,
    };
    let mut bdf_tbl = PciFunctionReservationTable::new();
    bdf_tbl.try_reserve((1, 0, 0), false).unwrap();
    bdf_tbl.release((1, 0, 0));

    let (check_sum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..2_500u64 {
            // 1. gpu_protocol: FrameHeader::decode + validate_pfn_chunks_into + out-of-order 8-span reserve/release (stack fast path)
            let h = FrameHeader::decode(&hdr_bytes).unwrap();
            cranos_runtime::gpu_protocol::validate_pfn_chunks_into(
                &map_regions,
                0x4_0000_0000,
                12 * PAGE_4K,
                &map_ref,
                &mut pfn_spans_buf,
                &mut pfn_scratch_buf,
            )
            .unwrap();
            page_table
                .reserve_host_spans(host_grant, 0, i + 1, &ooo_ranges_8)
                .unwrap();
            let released = page_table.release_host_spans(host_grant, 0, i + 1);
            acc = acc.wrapping_add(usize::from(h.opcode as u16) + released + pfn_spans_buf.len());

            // 2. host_nvenc: begin_slot_write_ref -> write_scatter_gather_rows -> encode -> decode reply -> recycle
            let mapping = pool.begin_slot_write_ref(0, 0).unwrap();
            let mut written_bytes = 0usize;
            let row_bytes = (mapping.width * 4) as usize;
            write_scatter_gather_rows(
                mapping.host_ranges,
                mapping.pitch_bytes,
                mapping.height,
                row_bytes,
                row_bytes,
                &src_pixels,
                |hpa, chunk| {
                    let off = (hpa - svc_ram_hpa) as usize;
                    svc_ram[off..off + chunk.len()].copy_from_slice(chunk);
                    written_bytes += chunk.len();
                },
            )
            .unwrap();
            let sgen = mapping.slot_generation;
            pool.end_slot_write(0, 0, sgen);
            pool.encode_slot(0, 0, i + 1, false).unwrap();
            let n = pool.drain_service_tx_into(&mut tx_wire);
            let tx_hdr = FrameHeader::decode(&tx_wire[..HEADER_BYTES]).unwrap();
            encode_nvenc_reply(cgen, tx_hdr.seq, i + 1, &chunk, &mut rx_wire);
            dec.push_bytes(&rx_wire).unwrap();
            dec.try_next_frame(|f| pool.handle_service_frame_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            if let Some(HostNvencEvent::Encoded {
                result: Ok(frame), ..
            }) = pool.pop_event()
            {
                acc = acc.wrapping_add(frame.bitstream.len() + n + written_bytes);
                pool.recycle_encoded_bitstream(0, frame.bitstream);
            }

            // 3. shader_pack_store: write_status_json + decode_ref + verify_against_archive
            store.write_status_json(Some(0), 0, 0, None, &warnings, &mut json_buf);
            let sref = ShaderPackStore::decode_ref(&raw_store).unwrap();
            sref.slot(ShaderSmArch::Sm75)
                .active_manifest()
                .unwrap()
                .verify_against_archive(&p75)
                .unwrap();
            acc = acc.wrapping_add(json_buf.len());

            // 4. iommu_domain: select_vtd_drhd_from_raw_dmar + validate_vtd_unit + reserve/release
            let d = select_vtd_drhd_from_raw_dmar(&dmar_raw, 1, 0, 0, |_, _, _| None).unwrap();
            let u = validate_vtd_unit_for_driver_isolation(drhd_struct, vtd_regs, 48).unwrap();
            validate_vtd_driver_dma_hpa_width(0x1_0000_0000, PAGE_SIZE_4K, 48).unwrap();
            bdf_tbl.try_reserve((1, 0, 0), false).unwrap();
            bdf_tbl.release((1, 0, 0));
            acc = acc.wrapping_add(d.index + usize::from(u.slpt_levels));
        }
        acc
    });
    assert!(check_sum > 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths allocated {allocs} blocks / {bytes} bytes"
    );
}

#[test]
fn adversarial_800_plus_fail_closed_probes_zero_panics() {
    let mut probe_count = 0usize;
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 16 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };

    // 1. gpu_protocol (220 probes): headers, PFN runs, out-of-order overlapping ranges
    for len in 0..80usize {
        let mut buf = vec![0xA5u8; len];
        let _ = FrameHeader::decode(&buf);
        let _ = AllocHostSlotRespRef::decode(&buf);
        if len >= HEADER_BYTES {
            buf[0..4].copy_from_slice(&0x4347_5055u32.to_le_bytes());
            buf[4..6].copy_from_slice(&1u16.to_le_bytes());
            buf[6..8].copy_from_slice(&(len as u16).to_le_bytes());
            let _ = FrameHeader::decode(&buf);
        }
        probe_count += 1;
    }
    let mut table = GrantedBlobPageTable::new();
    let hg = ClientGrant {
        service_generation: 1,
        client_generation: u64::from(HOST_NVENC_GEN_MIN),
    };
    for i in 0..140u64 {
        let overlap = [
            0x2_0002_0000 + i * 0x1000..0x2_0002_3000 + i * 0x1000,
            0x2_0001_0000..0x2_0001_1000,
            0x2_0002_1000 + i * 0x1000..0x2_0002_2000 + i * 0x1000,
        ];
        assert!(table.reserve_host_spans(hg, 0, 1 + i, &overlap).is_err());
        let bad_run = [PfnRun {
            guest_pfn: i,
            page_count: 0,
        }];
        let p = encode_alloc_slot_payload(i + 1, PAGE_4K, 1, &bad_run);
        if let Ok(r) = AllocHostSlotRespRef::decode(&p) {
            assert!(validate_host_slot_pfn_chunks(&regions, PAGE_4K, &r).is_err());
        }
        probe_count += 1;
    }

    // 2. host_nvenc (200 probes): bad channels, unaligned/huge pitches, invalid reply seq/op/gen
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);
    for ch in 4..64usize {
        assert!(pool.free_slot(ch, 0).is_err());
        assert!(pool.shutdown_channel(ch).is_err());
        assert!(pool.begin_slot_write_ref(ch, 0).is_err());
        probe_count += 1;
    }
    for i in 0..140u32 {
        let _ = pool.handle_service_frame_ref(
            cranos_runtime::gpu_protocol::FrameRef {
                header: FrameHeader {
                    opcode: Opcode::NvencEncodeHostSlot,
                    status_or_flags: i,
                    payload_len: 0,
                    client_generation: i.wrapping_mul(17),
                    seq: u64::from(i),
                },
                payload: &[],
            },
            |_| Ok(()),
        );
        probe_count += 1;
    }

    // 3. shader_pack_store (220 probes): bit-flip fuzzing CRNSHD01 & truncated blobs & invalid manifests
    let (mut bad_man, pack) = build_manifest_and_pack(ShaderSmArch::Sm75, 4, 3);
    let mut store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(bad_man.clone());
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Recovery;
    let raw_store = store.encode().unwrap();
    for i in 0..120usize {
        let mut corrupt = raw_store.clone();
        corrupt[i % raw_store.len()] ^= 0x5A;
        assert!(ShaderPackStore::decode_ref(&corrupt).is_err());
        probe_count += 1;
    }
    bad_man.entry_count = (MAX_MANIFEST_ENTRIES as u32) + 5;
    assert!(bad_man.validate_invariants().is_err());
    bad_man.entry_count = 4;
    for idx in 0..100usize {
        let mut sliced = &pack[..(idx % pack.len()).max(1)];
        if idx % 2 == 0 {
            sliced = &raw_store[..(idx % raw_store.len()).max(1)];
        }
        let _ = ShaderPackStore::decode_ref(sliced);
        let mut cm = bad_man.clone();
        cm.entries[0].entry_hash ^= (idx as u64) + 1;
        assert!(cm.validate_invariants().is_err());
        probe_count += 1;
    }

    // 4. iommu_domain (240 probes): corrupted DMAR, out-of-range PCI BDF, DMA overflows, bad MSI caps
    let dmar = build_dmar_bytes(vec![build_drhd(1, 0, 0xFED9_0000, &[])]);
    for i in 0..dmar.len() {
        let mut c = dmar.clone();
        c[i] ^= 0x33;
        let _ = parse_dmar(&c);
        let _ = select_vtd_drhd_from_raw_dmar(&c, 0, 2, 0, |_, _, _| None);
        probe_count += 1;
    }
    for v in 0..190u16 {
        let tgt = PciDeviceTarget {
            bus: (v & 0xFF) as u8,
            dev: 32 + ((v % 8) as u8),
            func: 8 + ((v % 4) as u8),
            vendor: if v % 2 == 0 { 0 } else { 0x1AF4 },
            device: 0x1050,
            class_code: 0x03,
            subclass: 0x80,
            prog_if: 0,
            flr_supported: false,
        };
        assert!(
            validate_driver_pci_target_with_boot_display(
                tgt,
                &[],
                BootDisplayEvidence {
                    gop_fb_phys: 0xE000_0000,
                    gop_fb_bytes: 0x100_0000,
                    gop_in_ram: false,
                },
                &[],
            )
            .is_err()
        );
        assert!(
            validate_driver_dma_span(u64::MAX - (u64::from(v) * 4096), PAGE_SIZE_4K * 2).is_err()
        );
        let mut bad_cfg = [0xFFu8; 256];
        bad_cfg[0] = 0x86;
        bad_cfg[1] = 0x80;
        bad_cfg[6] = 0x10;
        bad_cfg[0x34] = ((v % 60) as u8) & 0xFC;
        let _ = parse_pci_interrupt_capability(&bad_cfg);
        probe_count += 1;
    }

    assert!(
        probe_count >= 800,
        "expected >=800 probes, ran {probe_count}"
    );
}

fn run_abab<F1: FnMut(usize) -> u64, F2: FnMut(usize) -> u64>(
    label: &str,
    iters: usize,
    mut a_fn: F1,
    mut b_fn: F2,
) {
    let mut a_ns = [0.0f64; 4];
    let mut b_ns = [0.0f64; 4];
    let mut ca = 0u64;
    let mut cb = 0u64;
    for round in 0..4 {
        if round % 2 == 0 {
            let (_, aa, _) = measure_allocs(|| {
                let t0 = Instant::now();
                for i in 0..iters {
                    ca = fnv_mix(ca, black_box(a_fn(i)));
                }
                a_ns[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            });
            let (_, ba, _) = measure_allocs(|| {
                let t1 = Instant::now();
                for i in 0..iters {
                    cb = fnv_mix(cb, black_box(b_fn(i)));
                }
                b_ns[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            });
            if round == 0 {
                println!("  {label} round0 allocs: A={aa}, B={ba}");
            }
        } else {
            let _ = measure_allocs(|| {
                let t1 = Instant::now();
                for i in 0..iters {
                    cb = fnv_mix(cb, black_box(b_fn(i)));
                }
                b_ns[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            });
            let _ = measure_allocs(|| {
                let t0 = Instant::now();
                for i in 0..iters {
                    ca = fnv_mix(ca, black_box(a_fn(i)));
                }
                a_ns[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            });
        }
    }
    assert_ne!(ca, 0);
    assert_eq!(ca, cb, "ABAB checksum mismatch for {label}");
    a_ns.sort_by(f64::total_cmp);
    b_ns.sort_by(f64::total_cmp);
    let a_med = (a_ns[1] + a_ns[2]) * 0.5;
    let b_med = (b_ns[1] + b_ns[2]) * 0.5;
    println!(
        "BENCH {label}: baseline={a_med:.1} ns/op | zero_alloc={b_med:.1} ns/op | speedup={:.2}x | checksum={ca:#018x}",
        a_med / b_med.max(0.01)
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    let scale = if cfg!(debug_assertions) { 10 } else { 1 };

    // 1. shader_pack_store: ref format-based status JSON vs zero-alloc write_status_json
    let (m75, _) = build_manifest_and_pack(ShaderSmArch::Sm75, 16, 1);
    let (m86, _) = build_manifest_and_pack(ShaderSmArch::Sm86, 16, 2);
    let (m89, _) = build_manifest_and_pack(ShaderSmArch::Sm89, 16, 3);
    let mut store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    store.generation = 128;
    store.promotions = 14;
    store.rollbacks = 3;
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).stable = Some(m75);
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Stable;
    store.slot_mut(ShaderSmArch::Sm86).recovery = Some(m86);
    store.slot_mut(ShaderSmArch::Sm86).active_slot = ActivePackSlot::Recovery;
    store.slot_mut(ShaderSmArch::Sm89).recovery = Some(m89);
    store.slot_mut(ShaderSmArch::Sm89).active_slot = ActivePackSlot::Recovery;
    let warns = vec![String::from("bank 1 stale checksum")];
    let mut json_buf = String::with_capacity(4096);
    run_abab(
        "shader_pack_store::status_json",
        4_000 / scale,
        |_| {
            let s = ref_shader_status_json(&store, Some(0), 0, 1, Some("degraded"), &warns);
            checksum_bytes(s.as_bytes())
        },
        |_| {
            store.write_status_json(Some(0), 0, 1, Some("degraded"), &warns, &mut json_buf);
            checksum_bytes(json_buf.as_bytes())
        },
    );

    // 2. gpu_protocol: baseline Vec sort+dedup check vs stack-sorted out-of-order reserve_host_spans
    let mut ooo_ranges_12 = Vec::with_capacity(12);
    for i in (0..12u64).rev() {
        let base = 0x2_0000_0000 + i * 0x1_0000;
        ooo_ranges_12.push(base..(base + 0x2000));
    }
    let mut tbl_a = GrantedBlobPageTable::new();
    let mut tbl_b = GrantedBlobPageTable::new();
    let hg = ClientGrant {
        service_generation: 1,
        client_generation: u64::from(HOST_NVENC_GEN_MIN),
    };
    run_abab(
        "gpu_protocol::out_of_order_12_host_spans",
        5_000 / scale,
        |i| {
            let mut copy = Vec::with_capacity(ooo_ranges_12.len());
            for r in &ooo_ranges_12 {
                copy.push((r.start, r.end));
            }
            copy.sort_unstable_by_key(|&(s, _)| s);
            assert!(copy.windows(2).all(|w| w[1].0 >= w[0].1));
            tbl_a
                .reserve_host_spans(hg, 0, i as u64 + 1, &ooo_ranges_12)
                .unwrap();
            let rel = tbl_a.release_host_spans(hg, 0, i as u64 + 1);
            rel as u64 + copy.len() as u64
        },
        |i| {
            tbl_b
                .reserve_host_spans(hg, 0, i as u64 + 1, &ooo_ranges_12)
                .unwrap();
            let rel = tbl_b.release_host_spans(hg, 0, i as u64 + 1);
            rel as u64 + 12
        },
    );

    // 3. iommu_domain: parse_dmar + index vs raw zero-alloc select_vtd_drhd_from_raw_dmar
    let dmar_raw = build_dmar_bytes(vec![
        build_drhd(0, 0, 0xFED9_0000, &[build_scope(1, 0, &[(0x1F, 0)])]),
        build_drhd(1, 0, 0xFED9_1000, &[]),
    ]);
    run_abab(
        "iommu_domain::raw_dmar_select",
        10_000 / scale,
        |_| {
            let t = parse_dmar(&dmar_raw).unwrap();
            let idx =
                select_vtd_drhd_index_for_bdf_with_bridges(&t, 1, 0, 0, |_, _, _| None).unwrap();
            idx as u64 + t.drhds[idx].register_base
        },
        |_| {
            let info = select_vtd_drhd_from_raw_dmar(&dmar_raw, 1, 0, 0, |_, _, _| None).unwrap();
            info.index as u64 + info.register_base
        },
    );

    // 4. host_nvenc: owned frame + mapping copy vs zero-alloc borrowed ref + recycled bitstream
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 64 << 20,
        gpu_bar1: None,
    };
    let cgen = host_nvenc_channel_gen(0).unwrap();
    let mut pool_a = HostNvencPool::new();
    let mut pool_b = HostNvencPool::new();
    for p in [&mut pool_a, &mut pool_b] {
        p.attach_backing(regions.clone(), 1);
        p.set_nvenc_available(true);
        p.init_channel(
            0,
            NvencInitReq {
                width: 640,
                height: 360,
                fps_num: 60,
                fps_den: 1,
                bitrate_bps: 5_000_000,
                max_bitrate_bps: 8_000_000,
                codec: 0,
                format: 0,
            },
        )
        .unwrap();
        let req = p.pop_service_tx_frame().unwrap();
        p.handle_service_frame_ref(
            cranos_runtime::gpu_protocol::FrameRef {
                header: FrameHeader::new_request(Opcode::NvencInit, cgen, req.header.seq, 0)
                    .unwrap()
                    .with_flags(WireStatus::Ok as u32),
                payload: &[],
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = p.pop_event();
        p.alloc_slot(0, 0, 640 * 4).unwrap();
        let ar = p.pop_service_tx_frame().unwrap();
        let sp = encode_alloc_slot_payload(
            1,
            225 * PAGE_4K,
            1,
            &[PfnRun {
                guest_pfn: 100,
                page_count: 225,
            }],
        );
        p.handle_service_frame_ref(
            cranos_runtime::gpu_protocol::FrameRef {
                header: FrameHeader::new_request(
                    Opcode::NvencAllocHostSlot,
                    cgen,
                    ar.header.seq,
                    sp.len(),
                )
                .unwrap()
                .with_flags(WireStatus::Ok as u32),
                payload: &sp,
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = p.pop_event();
    }
    let chunk = [0xCDu8; 256];
    let mut rx_a = Vec::with_capacity(512);
    let mut rx_b = Vec::with_capacity(512);
    let mut tx_b = vec![0u8; 128];
    let mut dec_a = FrameDecoder::new();
    let mut dec_b = FrameDecoder::new();
    encode_nvenc_reply(cgen, 999_999, 0, &chunk, &mut rx_a);
    for d in [&mut dec_a, &mut dec_b] {
        d.push_bytes(&rx_a).unwrap();
        let _ = d.next_frame().unwrap();
    }
    pool_b.recycle_encoded_bitstream(0, Vec::with_capacity(512));

    run_abab(
        "host_nvenc::slot_encode_roundtrip",
        4_000 / scale,
        |i| {
            let map = pool_a.begin_slot_write(0, 0).unwrap();
            let sgen = map.slot_generation;
            let n_ranges = map.host_ranges.len();
            pool_a.end_slot_write(0, 0, sgen);
            pool_a.encode_slot(0, 0, i as u64 + 1, false).unwrap();
            let req = pool_a.pop_service_tx_frame().unwrap();
            encode_nvenc_reply(cgen, req.header.seq, i as u64 + 1, &chunk, &mut rx_a);
            dec_a.push_bytes(&rx_a).unwrap();
            let frame = dec_a.next_frame().unwrap().unwrap();
            pool_a.handle_service_frame(frame, |_| Ok(())).unwrap();
            let Some(HostNvencEvent::Encoded {
                result: Ok(enc), ..
            }) = pool_a.pop_event()
            else {
                panic!("missing Encoded");
            };
            checksum_bytes(&enc.bitstream) ^ (n_ranges as u64)
        },
        |i| {
            let map = pool_b.begin_slot_write_ref(0, 0).unwrap();
            let sgen = map.slot_generation;
            let n_ranges = map.host_ranges.len();
            pool_b.end_slot_write(0, 0, sgen);
            pool_b.encode_slot(0, 0, i as u64 + 1, false).unwrap();
            let _ = pool_b.drain_service_tx_into(&mut tx_b);
            let hdr = FrameHeader::decode(&tx_b[..HEADER_BYTES]).unwrap();
            encode_nvenc_reply(cgen, hdr.seq, i as u64 + 1, &chunk, &mut rx_b);
            dec_b.push_bytes(&rx_b).unwrap();
            dec_b
                .try_next_frame(|f| pool_b.handle_service_frame_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            let Some(HostNvencEvent::Encoded {
                result: Ok(enc), ..
            }) = pool_b.pop_event()
            else {
                panic!("missing Encoded");
            };
            let cs = checksum_bytes(&enc.bitstream) ^ (n_ranges as u64);
            pool_b.recycle_encoded_bitstream(0, enc.bitstream);
            cs
        },
    );
}
