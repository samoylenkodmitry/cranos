use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::hint::black_box;
use std::alloc::System;
use std::time::Instant;

use cranos_runtime::flight_recorder::{
    BootHistoryLedger, BootOutcome, FLIGHT_RING_CAPACITY, FlightEventKind, FlightRecorder,
    FlightSnapshot, MAX_RETAINED_BOOT_RECORDS, MAX_UNCLEAN_TIMESTAMPS, SafeModePolicy,
    SanitizedPostMortem, sanitize_diagnostic_tag, sanitize_diagnostic_tag_into,
};
use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan,
    GpuVasConfig, GpuVasManager, GpuVasSummary,
};
use cranos_runtime::npt_plan::{
    NptDiff, NptMemoryType, NptPageSize, NptPlan, NptSpan, PAGE_2M, PAGE_4K,
};
use cranos_runtime::pci_passthrough::{BarMapping, PciAddress};
use cranos_runtime::virtual_nvme::{
    COW_PAGE_BYTES, CowBudget, CowOverlay, CowRejectReason, CowRun, FrozenCowLayer, NvmeBackend,
    NvmeGuestMem, VirtualNvme,
};
use cranos_runtime::vulkan::{
    ClippedPresentRect, CompositeRectCall, DisplayRect, ImageDesc, PresentSubrectCall,
    SurfacePresentPlan, SwapchainSurfaceTarget, VK_IMAGE_USAGE_COLOR_ATTACHMENT, VkFormat, VkImage,
    VkResult, compute_clipped_present_rects, compute_clipped_present_rects_into,
    decode_venus_replies, decode_venus_replies_ref_into, encode_venus_reply, plan_composite_rects,
    plan_composite_rects_into, plan_present_subrects, plan_present_subrects_into,
    plan_surface_present, plan_surface_present_into,
};
use cranos_runtime::wgsl_pipeline::{
    ParsedWgslHttpInput, ShaderCompilePolicy, ShaderStage, WgslPipelineError, json_escape,
    json_escape_into, parse_compile_wgsl_http_input, parse_compile_wgsl_http_input_into,
};

struct CountingAlloc;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ACTIVE.try_with(|a| {
            if a.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ACTIVE.try_with(|a| {
            if a.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ACTIVE.try_with(|a| {
            if a.get() {
                let _ = REALLOCS.try_with(|r| r.set(r.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    ACTIVE.with(|a| a.set(true));
    let out = f();
    ACTIVE.with(|a| a.set(false));
    (
        out,
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    )
}

struct TestGuestMem(Vec<u8>);

impl NvmeGuestMem for TestGuestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let off = gpa as usize;
        if off
            .checked_add(dst.len())
            .is_none_or(|end| end > self.0.len())
        {
            return false;
        }
        dst.copy_from_slice(&self.0[off..off + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let off = gpa as usize;
        if off
            .checked_add(src.len())
            .is_none_or(|end| end > self.0.len())
        {
            return false;
        }
        self.0[off..off + src.len()].copy_from_slice(src);
        true
    }
}

struct TestDisk(Vec<u8>);

impl NvmeBackend for TestDisk {
    fn total_sectors(&self) -> u64 {
        (self.0.len() as u64) / 512
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        let off = (lba as usize) * 512;
        if off
            .checked_add(dst.len())
            .is_none_or(|end| end > self.0.len())
        {
            return false;
        }
        dst.copy_from_slice(&self.0[off..off + dst.len()]);
        true
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        let off = (lba as usize) * 512;
        if off
            .checked_add(src.len())
            .is_none_or(|end| end > self.0.len())
        {
            return false;
        }
        self.0[off..off + src.len()].copy_from_slice(src);
        true
    }
}

#[test]
fn bit_exact_parity_across_all_six_modules() {
    // 1. vulkan: occluded present clipping + direct/composite/NoOp plans + heap spill (>32 bands)
    let img_desc = ImageDesc {
        handle: VkImage(1),
        width: 1280,
        height: 720,
        format: VkFormat::B8G8R8A8Unorm,
        usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        pitch_bytes: 1280 * 4,
        layout: cranos_runtime::vulkan::VkImageLayout::PresentSrcKhr,
        bound_memory: None,
    };
    let direct_target = SwapchainSurfaceTarget::direct(40, 20, 1920, 1080).with_occluders(vec![
        DisplayRect {
            x: 100,
            y: 80,
            width: 300,
            height: 200,
        },
        DisplayRect {
            x: 500,
            y: 120,
            width: 240,
            height: 180,
        },
    ]);
    let mut clipped_into: Vec<ClippedPresentRect> = Vec::new();
    compute_clipped_present_rects_into(1280, 720, &direct_target, &mut clipped_into);
    assert_eq!(
        clipped_into,
        compute_clipped_present_rects(1280, 720, &direct_target)
    );

    let mut sub_into: Vec<PresentSubrectCall> = Vec::new();
    plan_present_subrects_into(0x2_0000_0000, img_desc, &direct_target, &mut sub_into).unwrap();
    assert_eq!(
        sub_into,
        plan_present_subrects(0x2_0000_0000, img_desc, &direct_target).unwrap()
    );

    let mut comp_target = direct_target.clone();
    comp_target.blend = true;
    comp_target.opacity = 200;
    let mut comp_into: Vec<CompositeRectCall> = Vec::new();
    plan_composite_rects_into(0x2_0000_0000, img_desc, &comp_target, &mut comp_into).unwrap();
    assert_eq!(
        comp_into,
        plan_composite_rects(0x2_0000_0000, img_desc, &comp_target).unwrap()
    );

    // Unsupported direct DMA fails even through _into, unless fully occluded (NoOp).
    assert_eq!(
        plan_present_subrects_into(0x2_0000_0000, img_desc, &comp_target, &mut sub_into),
        Err(VkResult::ErrorFormatNotSupported)
    );
    let mut hidden_comp = comp_target.clone();
    hidden_comp.visible = false;
    plan_present_subrects_into(0x2_0000_0000, img_desc, &hidden_comp, &mut sub_into).unwrap();
    assert!(sub_into.is_empty());

    let mut plan_reused = SurfacePresentPlan::NoOp;
    plan_surface_present_into(0x2_0000_0000, img_desc, &direct_target, &mut plan_reused).unwrap();
    assert_eq!(
        plan_reused,
        plan_surface_present(0x2_0000_0000, img_desc, &direct_target).unwrap()
    );
    plan_surface_present_into(0x2_0000_0000, img_desc, &comp_target, &mut plan_reused).unwrap();
    assert_eq!(
        plan_reused,
        plan_surface_present(0x2_0000_0000, img_desc, &comp_target).unwrap()
    );

    // Occluder grid creating >32 bands exercises Stack -> Heap spill cleanly.
    let mut many_occluders = Vec::new();
    for row in 0..8 {
        for col in 0..8 {
            many_occluders.push(DisplayRect {
                x: col * 80 + 10,
                y: row * 60 + 10,
                width: 24,
                height: 24,
            });
        }
    }
    let grid_target =
        SwapchainSurfaceTarget::direct(0, 0, 1920, 1080).with_occluders(many_occluders);
    let rects = compute_clipped_present_rects(1280, 720, &grid_target);
    assert!(
        rects.len() > 32,
        "expected >32 visible bands, got {}",
        rects.len()
    );

    // Venus replies ref decoding parity.
    let mut replies_wire = Vec::new();
    encode_venus_reply(&mut replies_wire, 14, VkResult::Success, &[10, 20, 30]);
    encode_venus_reply(&mut replies_wire, 140, VkResult::NotReady, &[99]);
    let owned_rep = decode_venus_replies(&replies_wire).unwrap();
    let mut ref_rep = Vec::new();
    let rep_cnt = decode_venus_replies_ref_into(&replies_wire, &mut ref_rep).unwrap();
    assert_eq!(rep_cnt, owned_rep.len());
    for (o, r) in owned_rep.iter().zip(ref_rep.iter()) {
        assert_eq!(o.0, r.cmd_type);
        assert_eq!(o.1, r.result);
        assert_eq!(o.2, r.words().collect::<Vec<_>>());
    }

    // 2. virtual_nvme: CowOverlay partial edge rollback/alloc parity, runs/places_into, PRP batch, encode_snapshot_into
    let backing = vec![0x3Cu8; 64 * COW_PAGE_BYTES];
    let mut overlay = CowOverlay::new(16);
    // Seed 1 dirty page so slabs are preallocated (`free_slots() > 0`).
    assert!(overlay.write_range(0, &[0x11u8; COW_PAGE_BYTES], |_, _| true));
    // Backing read failure on partial edge must roll back cleanly without mutating overlay.
    let mut budget = CowBudget::new(16, 0);
    assert_eq!(
        overlay.write_range_budgeted(
            2 * COW_PAGE_BYTES as u64 + 512,
            &[0x55u8; 512],
            &mut budget,
            || usize::MAX,
            |off, dst| {
                let s = off as usize;
                if s == 2 * COW_PAGE_BYTES {
                    return false;
                }
                dst.copy_from_slice(&backing[s..s + dst.len()]);
                true
            }
        ),
        Err(CowRejectReason::BackingReadFailed)
    );
    // Host memory low after partial edge stage must also roll back slot & cursor cleanly.
    assert_eq!(
        overlay.write_range_budgeted(
            2 * COW_PAGE_BYTES as u64 + 512,
            &[0x55u8; 512],
            &mut budget,
            || 0,
            |off, dst| {
                let s = off as usize;
                dst.copy_from_slice(&backing[s..s + dst.len()]);
                true
            }
        ),
        Err(CowRejectReason::HostMemoryLow)
    );
    // Clean readback should still match backing byte-for-byte after both aborts!
    let mut check_buf = vec![0u8; COW_PAGE_BYTES];
    assert!(
        overlay.read_range(2 * COW_PAGE_BYTES as u64, &mut check_buf, |off, dst| {
            let s = off as usize;
            dst.copy_from_slice(&backing[s..s + dst.len()]);
            true
        })
    );
    assert_eq!(check_buf, backing[2 * COW_PAGE_BYTES..3 * COW_PAGE_BYTES]);

    // Unaligned partial write inside preallocated slab slots + drop + COW_DROPPED re-write!
    assert_eq!(
        overlay.write_range_budgeted(
            3 * COW_PAGE_BYTES as u64 + 512,
            &[0x77u8; COW_PAGE_BYTES],
            &mut budget,
            || usize::MAX,
            |off, dst| {
                let s = off as usize;
                dst.copy_from_slice(&backing[s..s + dst.len()]);
                true
            }
        ),
        Ok(())
    );
    let mut verify_2p = vec![0u8; 2 * COW_PAGE_BYTES];
    assert!(overlay.read_range(3 * COW_PAGE_BYTES as u64, &mut verify_2p, |_, _| false));
    assert!(verify_2p[..512].iter().all(|&b| b == 0x3C));
    assert!(
        verify_2p[512..512 + COW_PAGE_BYTES]
            .iter()
            .all(|&b| b == 0x77)
    );
    assert!(verify_2p[512 + COW_PAGE_BYTES..].iter().all(|&b| b == 0x3C));

    let mut runs_into: Vec<CowRun> = Vec::new();
    overlay.runs_into(&mut runs_into);
    let frozen: FrozenCowLayer = overlay.into_frozen();
    assert_eq!(runs_into, frozen.runs());
    let mut frozen_runs_into = Vec::new();
    frozen.runs_into(&mut frozen_runs_into);
    assert_eq!(frozen_runs_into, frozen.runs());
    let mut places_into = Vec::new();
    frozen.places_into(&mut places_into);
    assert_eq!(places_into, frozen.places());

    // Chained 2-page PRP-list test (transfer 64 pages = 256 KiB? Wait NVME max is 128 KiB, test 32 pages starting at entry 500 in page so chain hop hits at 511!).
    let mut gmem = TestGuestMem(vec![0u8; 512 << 10]);
    let mut disk = TestDisk(vec![0x9Au8; 1 << 20]);
    let mut nvme = VirtualNvme::new_namespaces(vec![disk.total_sectors(), 2048]);
    let mut snap_buf = Vec::new();
    nvme.encode_snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, nvme.encode_snapshot());
    // Enable controller and chained PRP list starting at offset 500*8 in page 0x5000.
    nvme.write32(0x24, (31 << 16) | 31, &mut gmem, &mut disk);
    nvme.write32(0x28, 0x1000, &mut gmem, &mut disk);
    nvme.write32(0x30, 0x2000, &mut gmem, &mut disk);
    nvme.write32(0x14, 1, &mut gmem, &mut disk);
    let mut cq_cmd = [0u8; 64];
    cq_cmd[0] = 0x05;
    cq_cmd[2..4].copy_from_slice(&1u16.to_le_bytes());
    cq_cmd[24..32].copy_from_slice(&0x3000u64.to_le_bytes());
    cq_cmd[40..44].copy_from_slice(&((63u32 << 16) | 1).to_le_bytes());
    cq_cmd[44..48].copy_from_slice(&3u32.to_le_bytes());
    gmem.write_gpa(0x1000, &cq_cmd);
    let mut sq_cmd = [0u8; 64];
    sq_cmd[0] = 0x01;
    sq_cmd[2..4].copy_from_slice(&2u16.to_le_bytes());
    sq_cmd[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
    sq_cmd[40..44].copy_from_slice(&((63u32 << 16) | 1).to_le_bytes());
    sq_cmd[44..48].copy_from_slice(&((1u32 << 16) | 1).to_le_bytes());
    gmem.write_gpa(0x1040, &sq_cmd);
    nvme.write32(0x1000, 2, &mut gmem, &mut disk);
    nvme.write32(0x1004, 2, &mut gmem, &mut disk);
    // PRP1 = 0x10000; entries 500..511 at 0x5FA0..0x5FF8 map pages 1..12; slot 511 at 0x5FF8 chains to 0x6000 for pages 12..32!
    let list_p0 = 0x5000u64 + 500 * 8;
    for k in 0..11u64 {
        let addr = 0x1_0000 + (k + 1) * 4096;
        gmem.write_gpa(list_p0 + k * 8, &addr.to_le_bytes());
    }
    gmem.write_gpa(0x5000 + 511 * 8, &0x6000u64.to_le_bytes());
    for k in 0..20u64 {
        let addr = 0x1_0000 + (k + 12) * 4096;
        gmem.write_gpa(0x6000 + k * 8, &addr.to_le_bytes());
    }
    let mut read_sqe = [0u8; 64];
    read_sqe[0] = 0x02;
    read_sqe[2..4].copy_from_slice(&77u16.to_le_bytes());
    read_sqe[4..8].copy_from_slice(&1u32.to_le_bytes());
    read_sqe[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
    read_sqe[32..40].copy_from_slice(&list_p0.to_le_bytes());
    read_sqe[48..50].copy_from_slice(&255u16.to_le_bytes()); // 256 sectors = 128 KiB = 32 pages
    gmem.write_gpa(0x4000, &read_sqe);
    nvme.write32(0x1008, 1, &mut gmem, &mut disk);
    let mut cqe = [0u8; 16];
    gmem.read_gpa(0x3000, &mut cqe);
    assert_eq!(u16::from_le_bytes([cqe[14], cqe[15]]) >> 1, 0);
    assert!(gmem.0[0x1_0000..0x3_0000].iter().all(|&b| b == 0x9A));
    nvme.encode_snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, nvme.encode_snapshot());

    // 3. gpu_vas: validate_submission batch vs individual counters + summary_into + status_json_into
    let mut vas_a = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let mut vas_b = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let cid = cranos_runtime::gpu_vas::GpuClientId(7);
    let id_a = vas_a
        .create_vas(cid, 0x2_0000_0000, "vk-\"app\"\nline")
        .unwrap();
    let id_b = vas_b
        .create_vas(cid, 0x2_0000_0000, "vk-\"app\"\nline")
        .unwrap();
    let h_a = vas_a
        .map_auto(&GpuMapRequest {
            vas_id: id_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 16 * PAGE_4K).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let h_b = vas_b
        .map_auto(&GpuMapRequest {
            vas_id: id_b,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 16 * PAGE_4K).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let mixed_batch = [
        (h_a.gpu_va, 4096, GpuAccessKind::Read),
        (h_a.gpu_va + 4096, 4096, GpuAccessKind::Write),
        (h_a.gpu_va + h_a.size, 4096, GpuAccessKind::Read), // fails mid-batch
    ];
    let mut ref_ok = 0u64;
    let mut ref_err = None;
    for &(va, l, k) in &mixed_batch {
        match vas_a.validate_va_access(id_a, va, l, k) {
            Ok(_) => ref_ok += 1,
            Err(e) => {
                ref_err = Some(e);
                break;
            }
        }
    }
    assert_eq!(ref_ok, 2);
    assert_eq!(
        vas_b.validate_submission(id_b, &mixed_batch),
        Err(ref_err.unwrap())
    );
    assert_eq!(vas_a.summary(), vas_b.summary());
    assert_eq!(h_a.gpu_va, h_b.gpu_va);

    let mut sum_buf: GpuVasSummary = vas_b.summary();
    let _ = vas_b
        .create_vas(
            cranos_runtime::gpu_vas::GpuClientId(8),
            0x2_0001_0000,
            "second",
        )
        .unwrap();
    vas_b.summary_into(&mut sum_buf);
    assert_eq!(sum_buf, vas_b.summary());
    let mut json_buf = String::with_capacity(2048);
    vas_b.status_json_into(true, false, &mut json_buf);
    assert_eq!(json_buf, vas_b.status_json(true, false));

    // 4. wgsl_pipeline: SWAR json_escape_into + escaped keys/values + write_http_422_json_into
    let mut all_bytes_str = String::new();
    for b in 0u8..128 {
        all_bytes_str.push(b as char);
    }
    all_bytes_str.push_str("alphaβγ🚀\"\\end");
    for start in 0..15 {
        let sub = &all_bytes_str[start..];
        let mut esc_buf = String::new();
        json_escape_into(sub, &mut esc_buf);
        assert_eq!(esc_buf, json_escape(sub));
    }
    let esc_json = r#"{"sur\u0066ace_id":"0x2\u0041","st\u0061ge":"fragment","entry":"fs_main","sm":"75","policy":"re\u0073tricted","wgsl":"@fragment\nfn fs_main() { // \"ok\"\\ }"}"#;
    let mut parsed_into = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::new(),
        stage: String::new(),
        entry: String::new(),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", esc_json, &mut parsed_into).unwrap();
    assert_eq!(
        parsed_into,
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", esc_json).unwrap()
    );
    assert_eq!(parsed_into.surface_id, 0x2A);
    assert_eq!(parsed_into.policy, ShaderCompilePolicy::Restricted);

    let errs = [
        WgslPipelineError::SurfaceIdRequired,
        WgslPipelineError::EmptyWgslSource,
        WgslPipelineError::WgslContainsNulByte,
        WgslPipelineError::InvalidSpirvBound,
        WgslPipelineError::DisallowedStageForPolicy {
            stage: ShaderStage::Compute,
            policy: ShaderCompilePolicy::Restricted,
        },
    ];
    let mut err_buf = String::new();
    for err in errs {
        err.write_http_422_json_into(&mut err_buf);
        assert_eq!(err_buf, err.to_http_422_json());
    }

    // 5. npt_plan: sorted/unsorted/traps parity + encode_leaves_into vs leaf_entry + diff
    let bars = [
        BarMapping {
            guest_addr: PciAddress::new(0, 1, 0).unwrap(),
            bar_index: Some(0),
            guest_base: 0xF300_0000,
            host_base: 0xF300_0000,
            size: 16 << 20,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: Some(0xF300_2000..0xF300_3000),
        },
        BarMapping {
            guest_addr: PciAddress::new(0, 1, 0).unwrap(),
            bar_index: Some(1),
            guest_base: 0x4_0000_0000,
            host_base: 0xE000_0000,
            size: 64 << 20,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
    ];
    let plan = NptPlan::from_bar_mappings(&bars).unwrap();
    let mut plan_into = NptPlan::default();
    NptPlan::from_bar_mappings_into(&bars, &mut plan_into).unwrap();
    assert_eq!(plan, plan_into);
    let mut leaves_fast = Vec::new();
    let mut leaves_slow = Vec::new();
    for &sp in plan.spans() {
        let trimmed_sp = NptSpan {
            page_count: sp.page_count.min(32),
            ..sp
        };
        trimmed_sp.encode_leaves_into(&mut leaves_fast);
        for idx in 0..trimmed_sp.page_count {
            leaves_slow.push(trimmed_sp.leaf_entry(idx).unwrap());
        }
    }
    assert_eq!(leaves_fast, leaves_slow);
    let mut diff = NptDiff::default();
    NptPlan::diff_into(&plan, &plan_into, &mut diff);
    assert!(diff.is_empty());
    let span = NptSpan {
        guest_gpa: PAGE_2M,
        host_hpa: PAGE_2M,
        page_size: NptPageSize::Page2M,
        page_count: 1,
        memory_type: NptMemoryType::WriteCombining,
        writable: true,
    };
    let _ = (span, PAGE_4K);

    // 6. flight_recorder: >32 boot wrap parity + sanitize_into + encode/decode_into + summary_into
    let policy = SafeModePolicy::default();
    let mut ledger = BootHistoryLedger::new();
    let mut rec = FlightRecorder::new(1);
    for b in 0..40u64 {
        let _ = ledger
            .begin_boot(1_000 + b * 2, &rec.ordered_events(), policy)
            .unwrap();
        rec.reset(b + 2);
        rec.record(5_000, 0, FlightEventKind::KernelPanic, b as u32, 0x1234, 0);
        ledger.record_boot_termination(
            BootOutcome::KernelPanic {
                code: b as u32,
                pc_hash: 0x1234,
            },
            5_000,
            if b % 3 == 0 {
                "/var/secret/token"
            } else {
                "gpu_reset"
            },
        );
    }
    assert_eq!(ledger.history().len(), MAX_RETAINED_BOOT_RECORDS);
    let snap = FlightSnapshot::capture(9, policy, &ledger, &rec);
    let enc = snap.encode().unwrap();
    let dec = FlightSnapshot::decode(&enc).unwrap();
    let mut dec_into = FlightSnapshot::empty();
    FlightSnapshot::decode_into(&enc, &mut dec_into).unwrap();
    assert_eq!(dec_into, dec);
    let mut tag_into = String::new();
    sanitize_diagnostic_tag_into("/secret/key", &mut tag_into);
    assert_eq!(tag_into, sanitize_diagnostic_tag("/secret/key"));
    let mut sum_into = SanitizedPostMortem::default();
    dec_into.export_sanitized_summary_into(&mut sum_into);
    assert_eq!(sum_into, dec.export_sanitized_summary());
}

#[test]
fn steady_state_zero_allocations_across_all_six_modules() {
    // 1. vulkan: occlusion clip, present planning (direct + composite), reply ref decode (0 allocs!)
    let img_desc = ImageDesc {
        handle: VkImage(1),
        width: 1920,
        height: 1080,
        format: VkFormat::B8G8R8A8Unorm,
        usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        pitch_bytes: 1920 * 4,
        layout: cranos_runtime::vulkan::VkImageLayout::PresentSrcKhr,
        bound_memory: None,
    };
    let target = SwapchainSurfaceTarget::direct(20, 20, 2560, 1440).with_occluders(vec![
        DisplayRect {
            x: 100,
            y: 100,
            width: 400,
            height: 300,
        },
        DisplayRect {
            x: 700,
            y: 200,
            width: 320,
            height: 240,
        },
        DisplayRect {
            x: 1200,
            y: 400,
            width: 300,
            height: 250,
        },
    ]);
    let mut comp_target = target.clone();
    comp_target.blend = true;
    let mut rects_buf = Vec::with_capacity(32);
    let mut sub_buf = Vec::with_capacity(32);
    let mut comp_buf = Vec::with_capacity(32);
    let mut plan_dir = SurfacePresentPlan::DirectDma(Vec::with_capacity(32));
    let mut plan_comp = SurfacePresentPlan::Composite(Vec::with_capacity(32));
    let mut replies_wire = Vec::new();
    for i in 0..8u32 {
        encode_venus_reply(&mut replies_wire, 140, VkResult::Success, &[i, i + 1]);
    }
    let mut rep_refs = Vec::with_capacity(16);
    let (_, a1, r1, b1) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            compute_clipped_present_rects_into(1920, 1080, &target, &mut rects_buf);
            plan_present_subrects_into(0x2_0000_0000, img_desc, &target, &mut sub_buf).unwrap();
            plan_composite_rects_into(0x2_0000_0000, img_desc, &comp_target, &mut comp_buf)
                .unwrap();
            plan_surface_present_into(0x2_0000_0000, img_desc, &target, &mut plan_dir).unwrap();
            plan_surface_present_into(0x2_0000_0000, img_desc, &comp_target, &mut plan_comp)
                .unwrap();
            let n = decode_venus_replies_ref_into(&replies_wire, &mut rep_refs).unwrap();
            acc += rects_buf.len() + sub_buf.len() + comp_buf.len() + n + rep_refs.len();
        }
        acc
    });
    assert_eq!((a1, r1, b1), (0, 0, 0), "vulkan allocated {a1}/{r1}/{b1}");

    // 2. virtual_nvme: CowOverlay partial-edge overwrites on dropped/dirty pages + runs/places_into + snapshot_into
    let backing = vec![0x42u8; 64 * COW_PAGE_BYTES];
    let mut overlay = CowOverlay::new(128);
    let mut budget = CowBudget::new(128, 0);
    let warm_32 = vec![0x11u8; 32 * COW_PAGE_BYTES];
    overlay
        .write_range_budgeted(0, &warm_32, &mut budget, || usize::MAX, |_, _| true)
        .unwrap();
    overlay.drop_range(
        COW_PAGE_BYTES as u64,
        30 * COW_PAGE_BYTES as u64,
        &mut budget,
    );
    let mut runs_buf = Vec::with_capacity(64);
    let frozen_warm = CowOverlay::new(16).into_frozen();
    let mut places_buf = Vec::with_capacity(64);
    let mut nvme = VirtualNvme::new(4096);
    let mut snap_out = Vec::with_capacity(1024);
    nvme.encode_snapshot_into(&mut snap_out);
    let mut gmem = TestGuestMem(vec![0u8; 256 << 10]);
    let mut disk = TestDisk(vec![0x5Au8; 1 << 20]);
    nvme.write32(0x24, (31 << 16) | 31, &mut gmem, &mut disk);
    nvme.write32(0x28, 0x1000, &mut gmem, &mut disk);
    nvme.write32(0x30, 0x2000, &mut gmem, &mut disk);
    nvme.write32(0x14, 1, &mut gmem, &mut disk);
    let mut cq_cmd = [0u8; 64];
    cq_cmd[0] = 0x05;
    cq_cmd[2..4].copy_from_slice(&1u16.to_le_bytes());
    cq_cmd[24..32].copy_from_slice(&0x3000u64.to_le_bytes());
    cq_cmd[40..44].copy_from_slice(&((63u32 << 16) | 1).to_le_bytes());
    cq_cmd[44..48].copy_from_slice(&3u32.to_le_bytes());
    gmem.write_gpa(0x1000, &cq_cmd);
    let mut sq_cmd = [0u8; 64];
    sq_cmd[0] = 0x01;
    sq_cmd[2..4].copy_from_slice(&2u16.to_le_bytes());
    sq_cmd[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
    sq_cmd[40..44].copy_from_slice(&((63u32 << 16) | 1).to_le_bytes());
    sq_cmd[44..48].copy_from_slice(&((1u32 << 16) | 1).to_le_bytes());
    gmem.write_gpa(0x1040, &sq_cmd);
    nvme.write32(0x1000, 2, &mut gmem, &mut disk);
    nvme.write32(0x1004, 2, &mut gmem, &mut disk);
    for p in 1..32u64 {
        let addr = 0x1_0000 + p * 4096;
        gmem.write_gpa(0x5000 + (p - 1) * 8, &addr.to_le_bytes());
    }
    let mut io_sqe = [0u8; 64];
    io_sqe[0] = 0x02;
    io_sqe[4..8].copy_from_slice(&1u32.to_le_bytes());
    io_sqe[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
    io_sqe[32..40].copy_from_slice(&0x5000u64.to_le_bytes());
    io_sqe[48..50].copy_from_slice(&255u16.to_le_bytes());
    gmem.write_gpa(0x4000, &io_sqe);
    nvme.write32(0x1008, 1, &mut gmem, &mut disk);
    nvme.write32(0x100C, 1, &mut gmem, &mut disk);

    let payload_512 = [0x88u8; 512];
    let mut sq_t = 1u16;
    let mut cq_h = 1u16;
    let (_, a2, r2, b2) = measure_allocs(|| {
        let mut acc = 0usize;
        // Write 30 distinct unaligned partial pages inside the preallocated 256-page slab -> 0 allocs!
        for p in 1..=30u64 {
            overlay
                .write_range_budgeted(
                    p * COW_PAGE_BYTES as u64 + 512,
                    &payload_512,
                    &mut budget,
                    || usize::MAX,
                    |off, dst| {
                        let s = off as usize;
                        dst.copy_from_slice(&backing[s..s + dst.len()]);
                        true
                    },
                )
                .unwrap();
        }
        overlay.runs_into(&mut runs_buf);
        frozen_warm.places_into(&mut places_buf);
        for _ in 0..200 {
            nvme.encode_snapshot_into(&mut snap_out);
            gmem.write_gpa(0x4000 + u64::from(sq_t) * 64, &io_sqe);
            sq_t = (sq_t + 1) % 64;
            nvme.write32(0x1008, u32::from(sq_t), &mut gmem, &mut disk);
            cq_h = (cq_h + 1) % 64;
            nvme.write32(0x100C, u32::from(cq_h), &mut gmem, &mut disk);
            acc += snap_out.len();
        }
        acc
    });
    assert_eq!(
        (a2, r2, b2),
        (0, 0, 0),
        "virtual_nvme allocated {a2}/{r2}/{b2}"
    );

    // 3. gpu_vas: validate_submission + summary_into + status_json_into (0 allocs!)
    let mut vas = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_id = vas
        .create_vas(
            cranos_runtime::gpu_vas::GpuClientId(1),
            0x2_0000_0000,
            "compute",
        )
        .unwrap();
    let h = vas
        .map_auto(&GpuMapRequest {
            vas_id,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 64 * PAGE_4K).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let batch = [
        (h.gpu_va, 4096, GpuAccessKind::Read),
        (h.gpu_va + 8192, 4096, GpuAccessKind::Write),
        (h.gpu_va + 16384, 8192, GpuAccessKind::DmaRead),
        (h.gpu_va + 32768, 4096, GpuAccessKind::Execute),
    ];
    let mut sum = vas.summary();
    let mut vas_json = String::with_capacity(2048);
    let (_, a3, r3, b3) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            let pdb = vas.validate_submission(vas_id, &batch).unwrap();
            vas.summary_into(&mut sum);
            vas.status_json_into(true, true, &mut vas_json);
            acc += (pdb as usize) + sum.clients.len() + vas_json.len();
        }
        acc
    });
    assert_eq!((a3, r3, b3), (0, 0, 0), "gpu_vas allocated {a3}/{r3}/{b3}");

    // 4. wgsl_pipeline: escaped JSON key & value parse_compile_wgsl_http_input_into + json_escape_into + 422 JSON
    let json_body = r#"{"sur\u0066ace_id":"0x2\u0041","stage":"fragment","entry":"fs_main","sm":"75","policy":"re\u0073tricted","wgsl":"@fragment fn fs_main() -> @location(0) vec4<f32> {\n  return vec4<f32>(1.0);\n}"}"#;
    let mut wgsl_in = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::with_capacity(256),
        stage: String::with_capacity(32),
        entry: String::with_capacity(32),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    let mut esc_out = String::with_capacity(512);
    let mut err_out = String::with_capacity(256);
    let err_sample = WgslPipelineError::SurfaceIdRequired;
    let (_, a4, r4, b4) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", json_body, &mut wgsl_in)
                .unwrap();
            esc_out.clear();
            json_escape_into(&wgsl_in.wgsl, &mut esc_out);
            err_sample.write_http_422_json_into(&mut err_out);
            acc += wgsl_in.wgsl.len() + esc_out.len() + err_out.len();
        }
        acc
    });
    assert_eq!(
        (a4, r4, b4),
        (0, 0, 0),
        "wgsl_pipeline allocated {a4}/{r4}/{b4}"
    );

    // 5. npt_plan: from_bar_mappings_into + diff_into + encode_leaves_into (0 allocs!)
    let bars = [
        BarMapping {
            guest_addr: PciAddress::new(0, 1, 0).unwrap(),
            bar_index: Some(0),
            guest_base: 0xF300_0000,
            host_base: 0xF300_0000,
            size: 16 << 20,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: Some(0xF300_2000..0xF300_3000),
        },
        BarMapping {
            guest_addr: PciAddress::new(0, 1, 0).unwrap(),
            bar_index: Some(1),
            guest_base: 0x4_0000_0000,
            host_base: 0xE000_0000,
            size: 64 << 20,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
    ];
    let prev_plan = NptPlan::from_bar_mappings(&bars[..1]).unwrap();
    let mut plan_buf = NptPlan::from_bar_mappings(&bars).unwrap();
    let mut diff_buf = NptDiff::default();
    NptPlan::diff_into(&prev_plan, &plan_buf, &mut diff_buf);
    let mut leaves_buf = Vec::with_capacity(64);
    let (_, a5, r5, b5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            NptPlan::from_bar_mappings_into(&bars, &mut plan_buf).unwrap();
            NptPlan::diff_into(&prev_plan, &plan_buf, &mut diff_buf);
            leaves_buf.clear();
            plan_buf.spans()[0].encode_leaves_into(&mut leaves_buf);
            acc += plan_buf.spans().len() + diff_buf.map_spans.len() + leaves_buf.len();
        }
        acc
    });
    assert_eq!((a5, r5, b5), (0, 0, 0), "npt_plan allocated {a5}/{r5}/{b5}");

    // 6. flight_recorder: reset + record + ledger wrap (>32 boots!) + encode_into + decode_into + summary_into (0 allocs!)
    let mut frec = FlightRecorder::new(1);
    let fpol = SafeModePolicy::default();
    let mut fled = BootHistoryLedger::new();
    // Fill ledger cleanly past MAX_RETAINED_BOOT_RECORDS & MAX_UNCLEAN_TIMESTAMPS so capacity stabilizes.
    for i in 0..40u64 {
        frec.reset(i + 1);
        frec.record(1000, 0, FlightEventKind::KernelPanic, 1, 0, 0);
        let ev = frec.ordered_events();
        let _ = fled.begin_boot(1000 + i * 2, &ev, fpol).unwrap();
        fled.record_boot_termination(
            BootOutcome::KernelPanic {
                code: 1,
                pc_hash: 0,
            },
            1000,
            "warm_panic_tag_with_capacity_32",
        );
    }
    let mut fsnap = FlightSnapshot::capture(1, fpol, &fled, &frec);
    let mut fsnap_dec = FlightSnapshot::empty();
    let mut fenc = Vec::with_capacity(16384);
    fsnap.encode_into(&mut fenc).unwrap();
    FlightSnapshot::decode_into(&fenc, &mut fsnap_dec).unwrap();
    let mut fsum = SanitizedPostMortem::default();
    fsnap_dec.export_sanitized_summary_into(&mut fsum);
    let mut fevents_scratch = Vec::with_capacity(FLIGHT_RING_CAPACITY);
    let mut ftag_scratch = String::with_capacity(32);

    let (_, a6, r6, b6) = measure_allocs(|| {
        let mut acc = 0usize;
        for cycle in 0..500u64 {
            frec.reset(100 + cycle);
            frec.record(500 + cycle, 0, FlightEventKind::KernelPanic, 0xA, 99, 0);
            frec.ordered_events_into(&mut fevents_scratch);
            let _ = fled
                .begin_boot(2_000 + cycle, &fevents_scratch, fpol)
                .unwrap();
            fled.record_boot_termination(
                BootOutcome::KernelPanic {
                    code: 0xA,
                    pc_hash: 99,
                },
                500 + cycle,
                "boot_fault_ok",
            );
            fsnap.capture_into(cycle + 1, fpol, &fled, &frec);
            fsnap.encode_into(&mut fenc).unwrap();
            FlightSnapshot::decode_into(&fenc, &mut fsnap_dec).unwrap();
            fsnap_dec.export_sanitized_summary_into(&mut fsum);
            sanitize_diagnostic_tag_into("/var/secret", &mut ftag_scratch);
            acc += fenc.len() + fsum.retained_event_count as usize + ftag_scratch.len();
        }
        acc
    });
    assert_eq!(
        (a6, r6, b6),
        (0, 0, 0),
        "flight_recorder allocated {a6}/{r6}/{b6}"
    );
}

#[test]
fn adversarial_malformed_inputs_never_panic_500_plus() {
    // 1. vulkan (120 probes)
    for len in 0..120usize {
        let mut wire = vec![0xFFu8; len];
        let mut rep_buf = Vec::new();
        let _ = decode_venus_replies_ref_into(&wire, &mut rep_buf);
        drop(rep_buf);
        if len >= 12 {
            wire[8..12].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
            let mut rep_buf2 = Vec::new();
            let _ = decode_venus_replies_ref_into(&wire, &mut rep_buf2);
        }
    }

    // 2. virtual_nvme (120 probes)
    let mut gmem = TestGuestMem(vec![0u8; 4096]);
    let mut disk = TestDisk(vec![0u8; 4096]);
    let mut nvme = VirtualNvme::new(8);
    for i in 0..120usize {
        let buf = vec![0x5Au8; i];
        let _ = VirtualNvme::decode_snapshot(&buf);
        nvme.write32(0x1008 + (i as u64 % 32), 0xFFFF_FFFF, &mut gmem, &mut disk);
    }

    // 3. gpu_vas (100 probes)
    let mut vas = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_id = vas
        .create_vas(cranos_runtime::gpu_vas::GpuClientId(1), 0x2_0000_0000, "p")
        .unwrap();
    for i in 0..100u64 {
        let probe = [
            (u64::MAX - i * 4096, 8192, GpuAccessKind::Read),
            (0, 0, GpuAccessKind::Write),
            (0x4000_0000_0000 + i, 4096, GpuAccessKind::Execute),
        ];
        let _ = vas.validate_submission(vas_id, &probe);
    }

    // 4. wgsl_pipeline (120 probes)
    let mut parsed = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::new(),
        stage: String::new(),
        entry: String::new(),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    let mut esc = String::new();
    for i in 0..120usize {
        let s = format!(
            "{{\"surface_id\":\"bad\\u{:04}\",\"wgsl\":\"\\uD800",
            i % 100
        );
        let _ = parse_compile_wgsl_http_input_into("/gpu/compile_wgsl?sm=%ZZ", &s, &mut parsed);
        esc.clear();
        json_escape_into(&s, &mut esc);
    }

    // 5. npt_plan (80 probes)
    let mut plan = NptPlan::default();
    for i in 0..80u64 {
        let bars = [
            BarMapping {
                guest_addr: PciAddress::new(0, 0, 0).unwrap(),
                bar_index: Some(0),
                guest_base: 0x1000 * (i + 1),
                host_base: 0x1000 * (i + 1),
                size: 0x2000,
                prefetchable: false,
                is_rom: false,
                msix_trap_range: Some(0x1000..0x2000),
            },
            BarMapping {
                guest_addr: PciAddress::new(0, 0, 1).unwrap(),
                bar_index: Some(0),
                guest_base: 0x1000,
                host_base: 0x1000,
                size: 0x4000,
                prefetchable: false,
                is_rom: false,
                msix_trap_range: None,
            },
        ];
        let _ = NptPlan::from_bar_mappings_into(&bars, &mut plan);
    }

    // 6. flight_recorder (100 probes)
    let mut snap = FlightSnapshot::empty();
    for len in 0..100usize {
        let mut raw = vec![0xE5u8; len];
        if len >= 8 {
            raw[..8].copy_from_slice(b"CRNFLT01");
        }
        let _ = FlightSnapshot::decode_into(&raw, &mut snap);
    }
    assert!(snap.events.is_empty());
}

#[test]
fn paired_abab_release_suite() {
    let iters = if cfg!(debug_assertions) { 50 } else { 2_000 };
    let img_desc = ImageDesc {
        handle: VkImage(1),
        width: 1920,
        height: 1080,
        format: VkFormat::B8G8R8A8Unorm,
        usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        pitch_bytes: 1920 * 4,
        layout: cranos_runtime::vulkan::VkImageLayout::PresentSrcKhr,
        bound_memory: None,
    };
    let target = SwapchainSurfaceTarget::direct(20, 20, 2560, 1440).with_occluders(vec![
        DisplayRect {
            x: 100,
            y: 100,
            width: 400,
            height: 300,
        },
        DisplayRect {
            x: 700,
            y: 200,
            width: 320,
            height: 240,
        },
    ]);
    let mut plan_buf = SurfacePresentPlan::DirectDma(Vec::with_capacity(16));
    let mut b_ms = [0.0f64; 4];
    let mut o_ms = [0.0f64; 4];
    let mut sink = 0usize;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                let p = plan_surface_present(0x2_0000_0000, img_desc, &target).unwrap();
                sink ^= black_box(match p {
                    SurfacePresentPlan::DirectDma(v) => v.len(),
                    _ => 0,
                });
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for _ in 0..iters {
                plan_surface_present_into(0x2_0000_0000, img_desc, &target, &mut plan_buf).unwrap();
                sink ^= black_box(match &plan_buf {
                    SurfacePresentPlan::DirectDma(v) => v.len(),
                    _ => 0,
                });
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                plan_surface_present_into(0x2_0000_0000, img_desc, &target, &mut plan_buf).unwrap();
                sink ^= black_box(match &plan_buf {
                    SurfacePresentPlan::DirectDma(v) => v.len(),
                    _ => 0,
                });
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for _ in 0..iters {
                let p = plan_surface_present(0x2_0000_0000, img_desc, &target).unwrap();
                sink ^= black_box(match p {
                    SurfacePresentPlan::DirectDma(v) => v.len(),
                    _ => 0,
                });
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    black_box(sink);
    b_ms.sort_by(f64::total_cmp);
    o_ms.sort_by(f64::total_cmp);
    println!(
        "BENCH vulkan::plan_surface_present_into iters={iters}: alloc={:.3} ms -> into={:.3} ms",
        (b_ms[1] + b_ms[2]) * 0.5,
        (o_ms[1] + o_ms[2]) * 0.5,
    );
    let _ = MAX_UNCLEAN_TIMESTAMPS;
}
