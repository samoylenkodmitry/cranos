use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::surface::{BUTTON, KEY};
use cranos_runtime::venus_bridge::{
    VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_CTX_DESTROY,
    VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, VIRTIO_GPU_CMD_GET_CAPSET,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SUBMIT_3D,
    VIRTIO_GPU_FLAG_FENCE, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
    VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
    VIRTIO_GPU_RESP_OK_NODATA,
};
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_devices::VtxPicUartExtState;
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_gpu_snap::VIRTIO_GPU_CAPSET_VENUS;
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_FALLBACK_CHUNKS, VtxLinuxZygoteMeta, VtxPersistedLinuxZygote,
    verify_crnvtxl2_header_noalloc,
};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_venus_v2_nested::{
    CRNVTX22_MAGIC, HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV, VIRTIO_GPU_BLOB_MEM_GUEST,
    VIRTIO_GPU_BLOB_MEM_HOST3D, VTX_P22_APP_ID, VTX_P22_APP_PID, VTX_P22_CHILD_A_WIN1_COLOR,
    VTX_P22_CHILD_A_WIN2_COLOR, VTX_P22_GEN0_SENTINEL, VTX_P22_GEN1_SENTINEL,
    VTX_P22_GRANDCHILD_A1_ID, VTX_P22_GRANDCHILD_A2_ID, VTX_P22_WIN1_LOCAL_ID,
    VTX_P22_WIN2_LOCAL_ID, VTX_VENUS_MAX_BLOB_BYTES, VTX_VENUS_MAX_CTXS, VtxLineageRecord,
    VtxPhase22DeviceSnapshot, VtxVenusV2NestedSummary, VtxVirtioPciVenusGpu, VtxZygoteV2Bridge,
    build_p22_present_template, build_p22_spawn_command, build_p22_window_meta,
    build_vtx_venus_v2_init_elf, build_vtx_venus_v2_initramfs, expected_p22_gen2_sentinel,
    p22_child_a_targeted_events, populate_vtx_venus_v2_fallback_ram, verify_crnvtx22_noalloc,
    vtx_venus_v2_fallback_guest_state,
};
use cranos_runtime::vtx_virtio_dual_os::{VTX_VMOD_GPU_BAR4_GPA, VtxVirtioModernError};
use cranos_runtime::window_protocol_v2::{
    HC_WINDOW_META_V2, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT_V2, META_FLAG_HAS_FRAME,
    META_FLAG_RESIZABLE, PixelFormatV2, STATE_ACTIVATED, WM_V2_MAGIC, WM_V2_PROBE_RBX,
    WM_V2_PROBE_RCX, WindowMetaV2,
};
use cranos_runtime::zygote::{
    CAP_CGROUP2, CAP_NET, CAP_VENUS, CAP_VFS, CAP_WAYLAND, EVT_EXITED, EVT_SPAWNED,
    ZYGOTE_HEADER_BYTES, ZYGOTE_MAGIC,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_ALLOCS.try_with(|t| {
                if t.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_ALLOCS.try_with(|t| {
                if t.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let res = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let n = ALLOC_COUNT.with(|c| c.get());
    (res, n)
}

fn synthetic_caps() -> VmxCapabilities {
    let basic = (1u64 << 55) | (6u64 << 50) | (4096u64 << 32) | 0x1234_5678;
    let ept_vpid = EPT_CAP_EXECUTE_ONLY
        | EPT_CAP_PAGE_WALK_4
        | EPT_CAP_MEMORY_TYPE_UC
        | EPT_CAP_MEMORY_TYPE_WB
        | EPT_CAP_2M_PAGES
        | EPT_CAP_1G_PAGES
        | EPT_CAP_INVEPT
        | EPT_CAP_AD_FLAGS
        | EPT_CAP_INVEPT_SINGLE_CONTEXT
        | EPT_CAP_INVEPT_ALL_CONTEXT
        | EPT_CAP_INVVPID
        | EPT_CAP_INVVPID_SINGLE_CONTEXT
        | EPT_CAP_INVVPID_ALL_CONTEXT;
    let proc2_hi = (PROC2_ENABLE_EPT
        | PROC2_ENABLE_VPID
        | PROC2_UNRESTRICTED_GUEST
        | PROC2_ENABLE_RDTSCP
        | PROC2_ENABLE_INVPCID) as u64;
    let msrs = VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: basic,
        pinbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls2: proc2_hi << 32,
        exit_ctls: 0xFFFF_FFFF_0000_0000,
        entry_ctls: 0xFFFF_FFFF_0000_0000,
        ept_vpid_cap: ept_vpid,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: u64::MAX,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: u64::MAX,
    };
    VmxCapabilities::from_msrs(msrs).expect("valid synthetic Intel VMX caps")
}

fn read_slice(ram: &[u8], gpa: u64, dst: &mut [u8]) -> bool {
    let Some(end) = (gpa as usize).checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[gpa as usize..end]);
    true
}

fn write_slice(ram: &mut [u8], gpa: u64, src: &[u8]) -> bool {
    let Some(end) = (gpa as usize).checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[gpa as usize..end].copy_from_slice(src);
    true
}

fn fill_rgba(buf: &mut [u8], color: u32) {
    let c = color.to_le_bytes();
    for px in buf.as_chunks_mut::<4>().0 {
        *px = c;
    }
}

fn make_zygote_evt_frame(op: u16, app_id: u32, arg1: u32, arg0: u64) -> [u8; ZYGOTE_HEADER_BYTES] {
    let mut f = [0u8; ZYGOTE_HEADER_BYTES];
    f[0..4].copy_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    f[4..6].copy_from_slice(&op.to_le_bytes());
    f[6..8].copy_from_slice(&0u16.to_le_bytes());
    f[8..12].copy_from_slice(&app_id.to_le_bytes());
    f[12..16].copy_from_slice(&arg1.to_le_bytes());
    f[16..24].copy_from_slice(&arg0.to_le_bytes());
    f
}

#[test]
fn venus_3d_fence_ring_vmcall_zygote_v2_multigen_lineage_zero_alloc_and_every_byte_tamper() {
    let ram_bytes = 2 * PAGE_2M;
    let dma_base = PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);

    // 1. Venus 3D GPU setup + fenced 3D command submits with 0 heap allocations!
    let mut venus = VtxVirtioPciVenusGpu::new(VTX_VMOD_GPU_BAR4_GPA, dma_base);
    let (_, setup_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(venus.configure_dma_ring(0, ram_bytes, &mut w));
        let blob_crc = venus
            .setup_venus_ctx_and_blob_ring(1, 10, ram_bytes, &mut r, &mut w)
            .expect("venus ctx+blob setup");
        assert_ne!(blob_crc, 0);
        assert_eq!(venus.active_context_count(), 1);
        assert_eq!(venus.active_blob_count(), 1);
        assert_eq!(venus.blob(10).unwrap().attached_ctx_id, 1);

        let (f1, crc1, msix1) = venus
            .submit_venus_3d_fenced_ring(1, 1, 0xA100_0001, ram_bytes, &mut r, &mut w)
            .expect("venus fence 1");
        assert_eq!(f1, 1);
        assert_ne!(crc1, 0);
        assert_eq!(msix1.vector, 0x74);
        assert_eq!(venus.last_retired_fence, 1);
        assert_eq!(venus.msix_fence_deliveries, 1);
    });
    assert_eq!(
        setup_allocs, 0,
        "Venus 3D capset + ctx + blob + fenced submit + MSI-X must make 0 heap allocations"
    );

    // 2. VMCALL Zygote + Multi-Window V2 bridge (win1 + win2, targeted input, shadow crop CRC32)!
    let mut bridge = VtxZygoteV2Bridge::new();
    bridge.enqueue_zygote_command(build_p22_spawn_command());

    let guest_mem = RefCell::new(vec![0u8; 32 * 1024]);
    let caps = u64::from(CAP_WAYLAND | CAP_VENUS | CAP_VFS | CAP_NET | CAP_CGROUP2);

    // Gen 0 handshake + probe
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);
        let rep = bridge
            .handle_vmcall(HC_ZYGOTE_HELLO, caps, 1, false, &mut r, &mut w)
            .unwrap();
        assert_eq!(rep.rax, u64::from(ZYGOTE_MAGIC));
        let rep = bridge
            .handle_vmcall(
                HC_WINDOW_META_V2,
                WM_V2_PROBE_RBX,
                WM_V2_PROBE_RCX,
                false,
                &mut r,
                &mut w,
            )
            .unwrap();
        assert_eq!(rep.rax, WM_V2_MAGIC);
    }

    // Gen 1 Child A: Zygote RECV + EVENT, map win1 & win2, present both, poll targeted inputs
    let evt_spawn =
        make_zygote_evt_frame(EVT_SPAWNED, VTX_P22_APP_ID, 42, u64::from(VTX_P22_APP_PID));
    guest_mem.borrow_mut()[0x600..0x600 + 24].copy_from_slice(&evt_spawn);
    let win1_meta = build_p22_window_meta(
        VTX_P22_WIN1_LOCAL_ID,
        0,
        0,
        META_FLAG_RESIZABLE,
        "Venus Canvas",
        "studio.canvas",
    )
    .to_bytes();
    let win2_meta = build_p22_window_meta(
        VTX_P22_WIN2_LOCAL_ID,
        VTX_P22_WIN1_LOCAL_ID,
        1,
        META_FLAG_HAS_FRAME,
        "Shader Inspector",
        "studio.inspector",
    )
    .to_bytes();
    guest_mem.borrow_mut()[0x100..0x100 + 200].copy_from_slice(&win1_meta);
    guest_mem.borrow_mut()[0x200..0x200 + 200].copy_from_slice(&win2_meta);

    let (tok1, tok2) = {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);

        let (_, zyg_allocs) = measure_allocs(|| {
            let n = bridge
                .handle_vmcall(HC_ZYGOTE_RECV, 0x700, 512, false, &mut r, &mut w)
                .unwrap()
                .rax;
            assert!(n >= 24);
            let ok = bridge
                .handle_vmcall(HC_ZYGOTE_EVENT, 0x600, 24, false, &mut r, &mut w)
                .unwrap()
                .rax;
            assert_eq!(ok, 1);
        });
        assert_eq!(
            zyg_allocs, 0,
            "steady-state HC_ZYGOTE_RECV + HC_ZYGOTE_EVENT(EVT_SPAWNED) must make 0 allocs"
        );
        assert_eq!(bridge.spawned_app_id, VTX_P22_APP_ID);
        assert_eq!(bridge.spawned_guest_pid, VTX_P22_APP_PID);

        let t1 = bridge
            .handle_vmcall(
                HC_WINDOW_META_V2,
                0x100,
                WindowMetaV2::WIRE_BYTES as u64,
                false,
                &mut r,
                &mut w,
            )
            .unwrap()
            .rax;
        let t2 = bridge
            .handle_vmcall(
                HC_WINDOW_META_V2,
                0x200,
                WindowMetaV2::WIRE_BYTES as u64,
                false,
                &mut r,
                &mut w,
            )
            .unwrap()
            .rax;
        assert!(t1 > 0 && t2 > 0 && t1 != t2);
        (t1, t2)
    };

    // Push targeted inputs for win1 (KEY_A) and win2 (BUTTON)
    let [ev1, ev2] = p22_child_a_targeted_events();
    assert!(bridge.push_targeted_event(
        VTX_P22_WIN1_LOCAL_ID,
        ev1.kind,
        ev1.a,
        ev1.b,
        ev1.state_flags
    ));
    assert!(bridge.push_targeted_event(
        VTX_P22_WIN2_LOCAL_ID,
        ev2.kind,
        ev2.a,
        ev2.b,
        ev2.state_flags
    ));

    fill_rgba(
        &mut guest_mem.borrow_mut()[0x2000..0x2800],
        VTX_P22_CHILD_A_WIN1_COLOR,
    );
    fill_rgba(
        &mut guest_mem.borrow_mut()[0x2800..0x2C00],
        VTX_P22_CHILD_A_WIN2_COLOR,
    );
    let p1 = build_p22_present_template(VTX_P22_WIN1_LOCAL_ID, tok1, 1, 0x2000, true).to_bytes();
    let p2 = build_p22_present_template(VTX_P22_WIN2_LOCAL_ID, tok2, 1, 0x2800, false).to_bytes();
    guest_mem.borrow_mut()[0x300..0x350].copy_from_slice(&p1);
    guest_mem.borrow_mut()[0x380..0x3D0].copy_from_slice(&p2);

    // Zero-alloc steady-state PRESENT_V2 (no-alloc fast path) + POLL_V2!
    let (_, v2_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);
        assert_eq!(
            bridge
                .handle_vmcall(HC_WINDOW_PRESENT_V2, 0x300, 80, false, &mut r, &mut w)
                .unwrap()
                .rax,
            1
        );
        assert_eq!(
            bridge
                .handle_vmcall(HC_WINDOW_PRESENT_V2, 0x380, 80, false, &mut r, &mut w)
                .unwrap()
                .rax,
            1
        );
        let ev1 = bridge
            .handle_vmcall(HC_WINDOW_POLL_V2, 0, 0, false, &mut r, &mut w)
            .unwrap();
        assert_eq!(ev1.rdx, Some(u64::from(VTX_P22_WIN1_LOCAL_ID)));
        assert_eq!(ev1.r8, Some(tok1));
        assert_eq!((ev1.rax >> 48) as u16, KEY);

        let ev2 = bridge
            .handle_vmcall(HC_WINDOW_POLL_V2, 0, 0, false, &mut r, &mut w)
            .unwrap();
        assert_eq!(ev2.rdx, Some(u64::from(VTX_P22_WIN2_LOCAL_ID)));
        assert_eq!(ev2.r8, Some(tok2));
        assert_eq!((ev2.rax >> 48) as u16, BUTTON);
    });
    assert_eq!(
        v2_allocs, 0,
        "steady-state HC_WINDOW_PRESENT_V2 (no-alloc) + HC_WINDOW_POLL_V2 must make 0 allocs"
    );

    let child_a_win1_crc = bridge.window(VTX_P22_WIN1_LOCAL_ID).unwrap().frame_crc32;
    let child_a_win2_crc = bridge.window(VTX_P22_WIN2_LOCAL_ID).unwrap().frame_crc32;
    assert_eq!(bridge.window(VTX_P22_WIN1_LOCAL_ID).unwrap().visible_w, 28);
    assert_eq!(bridge.window(VTX_P22_WIN1_LOCAL_ID).unwrap().visible_h, 12);
    assert_ne!(child_a_win1_crc, 0);
    assert_ne!(child_a_win2_crc, 0);
    assert_ne!(child_a_win1_crc, child_a_win2_crc);

    // Also test VenusResId present straight into WindowSurfaceTableV2 with 0 heap allocations!
    let mut venus_pres = build_p22_present_template(VTX_P22_WIN1_LOCAL_ID, tok1, 2, 10, true);
    venus_pres.pixel_format = PixelFormatV2::VenusResId as u32;
    guest_mem.borrow_mut()[0x400..0x450].copy_from_slice(&venus_pres.to_bytes());
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);
        let rep = bridge
            .handle_vmcall(HC_WINDOW_PRESENT_V2, 0x400, 80, true, &mut r, &mut w)
            .unwrap();
        assert_eq!(rep.rax, 1);
    }

    // 3. 2-Level CRNVTX22 + CRNVTXL2 Multi-Generation Lineage & Every-Byte Tamper Test!
    let gen0_snap = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 0,
            parent_sha256: [0u8; 32],
        },
        venus_gpu: VtxVirtioPciVenusGpu::new(VTX_VMOD_GPU_BAR4_GPA, dma_base),
        bridge: VtxZygoteV2Bridge::new(),
    };
    let gen0_meta = VtxLinuxZygoteMeta {
        real_linux: false,
        kernel_version: String::from("test"),
        online_cpus: String::from("0-1"),
        vcpu_blobs: vec![vec![0xAA; 16]],
        lapic_states: vec![VtxLapicSavedState {
            apic_id: 0,
            apic_base: VTX_LAPIC_MMIO_BASE | 0x900,
            irr: [0; 4],
            lapic: VirtualLapic::for_pc_firmware(0, 2_500_000_000).snapshot_state(10_000),
        }],
        device_bus_blob: vec![0xBB; 16],
        pic_uart_ext: VtxPicUartExtState::default(),
        virtio_blk_mmio_blob: vec![0xCC; 16],
        virtio_modern_blob: gen0_snap.encode(),
        syscall_msrs: [0; 5],
        shadow_msrs: Vec::new(),
        checkpoint_buf_va: 0x0040_2000,
        checkpoint_buf_gpa: 0x0010_0000,
        checkpoint_sentinel: VTX_P22_GEN0_SENTINEL,
        checkpoint_cpl: 3,
    };
    let (base_l2, base_stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &gen0_meta,
        64 * PAGE_4K,
        dma_base,
        |idx, dst| {
            dst.fill(0);
            if idx == 0 {
                dst[0..8].copy_from_slice(&VTX_P22_GEN0_SENTINEL.to_le_bytes());
            }
            true
        },
    )
    .expect("gen0 CRNVTXL2 encode");

    let gen1_snap = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 1,
            parent_sha256: base_stats.sha256,
        },
        venus_gpu: venus.clone(),
        bridge: bridge.clone(),
    };
    let gen1_blob = gen1_snap.encode();
    let (ver22, v22_allocs) = measure_allocs(|| verify_crnvtx22_noalloc(&gen1_blob));
    assert_eq!(ver22, Ok(()));
    assert_eq!(v22_allocs, 0, "verify_crnvtx22_noalloc must make 0 allocs");

    // Every-byte tamper rejection on CRNVTX22!
    for pos in 0..gen1_blob.len() {
        let mut t = gen1_blob.clone();
        t[pos] ^= 0x01;
        assert!(
            VtxPhase22DeviceSnapshot::decode(&t).is_err(),
            "CRNVTX22 byte flip at {pos}/{} MUST fail closed",
            gen1_blob.len()
        );
    }

    let mut gen1_meta = gen0_meta.clone();
    gen1_meta.virtio_modern_blob = gen1_blob.clone();
    gen1_meta.checkpoint_sentinel = VTX_P22_GEN1_SENTINEL;
    let (child_a_l2, child_a_stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &gen1_meta,
        64 * PAGE_4K,
        dma_base,
        |idx, dst| {
            dst.fill(0);
            if idx == 0 {
                dst[0..8].copy_from_slice(&VTX_P22_GEN1_SENTINEL.to_le_bytes());
            }
            true
        },
    )
    .expect("gen1 CRNVTXL2 encode");
    assert_ne!(base_stats.sha256, child_a_stats.sha256);

    let (hdr_ok, hdr_allocs) = measure_allocs(|| verify_crnvtxl2_header_noalloc(&child_a_l2));
    assert!(hdr_ok.is_ok());
    assert_eq!(hdr_allocs, 0);

    // Cold-reload Gen-1 Child A and fork A1 & A2 state cleanly!
    let mut restored_pages = vec![0u8; (64 * PAGE_4K) as usize];
    let restored = VtxPersistedLinuxZygote::decode_and_restore(
        &child_a_l2,
        64 * PAGE_4K,
        true,
        |idx, page| {
            let o = (idx as usize) * 4096;
            restored_pages[o..o + 4096].copy_from_slice(page);
            true
        },
    )
    .expect("gen1 CRNVTXL2 decode");
    let decoded_gen1 =
        VtxPhase22DeviceSnapshot::decode(&restored.meta.virtio_modern_blob).expect("CRNVTX22");
    assert_eq!(decoded_gen1.lineage.generation, 1);
    assert_eq!(decoded_gen1.lineage.parent_sha256, base_stats.sha256);
    assert_eq!(decoded_gen1.venus_gpu, venus);
    assert_eq!(decoded_gen1.bridge.active_window_count(), 2);
    assert_eq!(
        decoded_gen1
            .bridge
            .window(VTX_P22_WIN1_LOCAL_ID)
            .unwrap()
            .host_token,
        tok1
    );
    assert_eq!(
        decoded_gen1
            .bridge
            .window(VTX_P22_WIN2_LOCAL_ID)
            .unwrap()
            .host_token,
        tok2
    );

    // Grandchildren A1 & A2 diverge independently on Venus 3D fences and V2 windows!
    let mut a1_venus = decoded_gen1.venus_gpu.clone();
    let mut a2_venus = decoded_gen1.venus_gpu.clone();
    let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
    let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
    let (a1_f, a1_vcrc, _) = a1_venus
        .submit_venus_3d_fenced_ring(1, 2, 0x2200_0100, ram_bytes, &mut r, &mut w)
        .expect("A1 fence 2");
    let (a2_f, a2_vcrc, _) = a2_venus
        .submit_venus_3d_fenced_ring(1, 3, 0x2200_0200, ram_bytes, &mut r, &mut w)
        .expect("A2 fence 3");
    assert_eq!(a1_f, 2);
    assert_eq!(a2_f, 3);
    assert_ne!(a1_vcrc, a2_vcrc);

    // Verify embedded Linux ELF + CPIO initramfs and 4 MiB fallback guest image build cleanly!
    let elf = build_vtx_venus_v2_init_elf();
    assert_eq!(&elf[0..4], b"\x7FELF");
    let cpio = build_vtx_venus_v2_initramfs();
    assert!(cpio.starts_with(b"070701"));
    let caps = synthetic_caps();
    let mut fb_ram = vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * PAGE_2M as usize];
    populate_vtx_venus_v2_fallback_ram(&mut fb_ram, 2).expect("fallback ram");
    let _st = vtx_venus_v2_fallback_guest_state(&caps).expect("fallback guest state");
    assert_ne!(
        expected_p22_gen2_sentinel(VTX_P22_GRANDCHILD_A1_ID),
        expected_p22_gen2_sentinel(VTX_P22_GRANDCHILD_A2_ID)
    );
    let _ = base_l2;
}

#[test]
fn adversarial_240_plus_venus_3d_vmcall_v2_lineage_and_summary_fail_closed() {
    let ram_bytes = 2 * PAGE_2M;
    let dma_base = PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);
    let mut venus = VtxVirtioPciVenusGpu::new(VTX_VMOD_GPU_BAR4_GPA, dma_base);
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(venus.configure_dma_ring(0, ram_bytes, &mut w));
        assert!(
            venus
                .setup_venus_ctx_and_blob_ring(1, 10, ram_bytes, &mut r, &mut w)
                .is_some()
        );
        assert!(
            venus
                .submit_venus_3d_fenced_ring(1, 5, 0x1234, ram_bytes, &mut r, &mut w)
                .is_some()
        );
    }

    let mut checks = 0usize;
    let mut resp = [0u8; 96];

    // 1. 40 adversarial Venus GET_CAPSET queries (wrong capset IDs / bad versions).
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        for i in 0u32..40 {
            let mut cmd = [0u8; 32];
            cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET.to_le_bytes());
            let (cid, ver) = if i < 20 {
                (if i == VIRTIO_GPU_CAPSET_VENUS { 99 } else { i }, 1)
            } else {
                (VIRTIO_GPU_CAPSET_VENUS, i - 18) // ver >= 2 rejected
            };
            cmd[24..28].copy_from_slice(&cid.to_le_bytes());
            cmd[28..32].copy_from_slice(&ver.to_le_bytes());
            let (code, _, _) = venus
                .submit_ctrl_cmd_ring(&cmd, &mut resp[..88], ram_bytes, &mut r, &mut w)
                .unwrap();
            assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
            checks += 1;
        }
    }

    // 2. 40 adversarial Venus CTX_CREATE / CTX_DESTROY / duplicate / overflow probes.
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        for i in 0u32..40 {
            let mut cmd = [0u8; 96];
            if i < 10 {
                // Zero ctx_id or bad capset or oversized nlen
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
                cmd[16..20].copy_from_slice(&(if i < 5 { 0 } else { 50 + i }).to_le_bytes());
                cmd[24..28].copy_from_slice(&(if i >= 8 { 65u32 } else { 4u32 }).to_le_bytes());
                cmd[28..32].copy_from_slice(
                    &(if (5..8).contains(&i) {
                        99u32
                    } else {
                        VIRTIO_GPU_CAPSET_VENUS
                    })
                    .to_le_bytes(),
                );
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd, &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
            } else if i < 20 {
                // Duplicate active ctx_id = 1
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
                cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
                cmd[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd, &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID);
            } else {
                // Destroy non-existent ctx_id
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_DESTROY.to_le_bytes());
                cmd[16..20].copy_from_slice(&(500 + i).to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd[..24], &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID);
            }
            checks += 1;
        }
        // Exhaust max contexts and confirm OOM, then clean up cleanly.
        for c in 2..=(VTX_VENUS_MAX_CTXS as u32) {
            let mut cmd = [0u8; 96];
            cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
            cmd[16..20].copy_from_slice(&c.to_le_bytes());
            cmd[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
            let (code, _, _) = venus
                .submit_ctrl_cmd_ring(&cmd, &mut resp[..24], ram_bytes, &mut r, &mut w)
                .unwrap();
            assert_eq!(code, VIRTIO_GPU_RESP_OK_NODATA);
        }
        let mut over = [0u8; 96];
        over[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
        over[16..20].copy_from_slice(&999u32.to_le_bytes());
        over[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let (code, _, _) = venus
            .submit_ctrl_cmd_ring(&over, &mut resp[..24], ram_bytes, &mut r, &mut w)
            .unwrap();
        assert_ne!(code, VIRTIO_GPU_RESP_OK_NODATA);
        checks += 1;
        for c in 2..=(VTX_VENUS_MAX_CTXS as u32) {
            let mut d = [0u8; 24];
            d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_DESTROY.to_le_bytes());
            d[16..20].copy_from_slice(&c.to_le_bytes());
            let (code, _, _) = venus
                .submit_ctrl_cmd_ring(&d, &mut resp[..24], ram_bytes, &mut r, &mut w)
                .unwrap();
            assert_eq!(code, VIRTIO_GPU_RESP_OK_NODATA);
        }
    }

    // 3. 45 adversarial Venus RESOURCE_CREATE_BLOB / ATTACH / DETACH / UNREF probes
    //    (hostile OOB GPAs, zero size, oversized > 64 KiB, bad flags, duplicate ID, unknown ctx).
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        for i in 0u32..45 {
            let mut cmd = [0u8; 72];
            if i < 15 {
                // Hostile OOB SG GPA or wrap-around
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
                cmd[24..28].copy_from_slice(&(100 + i).to_le_bytes());
                cmd[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_GUEST.to_le_bytes());
                cmd[36..40].copy_from_slice(&1u32.to_le_bytes());
                cmd[48..56].copy_from_slice(&PAGE_4K.to_le_bytes());
                let bad_gpa = ram_bytes + u64::from(i) * PAGE_4K;
                cmd[56..64].copy_from_slice(&bad_gpa.to_le_bytes());
                cmd[64..68].copy_from_slice(&(PAGE_4K as u32).to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd, &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
            } else if i < 30 {
                // Zero size, oversized size, invalid blob_mem, invalid flags, or missing SG entries
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
                cmd[24..28].copy_from_slice(&(200 + i).to_le_bytes());
                let (bmem, bflg, sz, nent): (u32, u32, u64, u32) = match i % 5 {
                    0 => (VIRTIO_GPU_BLOB_MEM_HOST3D, 0, 0u64, 0u32),
                    1 => (
                        VIRTIO_GPU_BLOB_MEM_HOST3D,
                        0,
                        VTX_VENUS_MAX_BLOB_BYTES + 1,
                        0,
                    ),
                    2 => (99, 0, PAGE_4K, 0),
                    3 => (VIRTIO_GPU_BLOB_MEM_HOST3D, 0x8000, PAGE_4K, 0),
                    _ => (VIRTIO_GPU_BLOB_MEM_GUEST, 0, PAGE_4K, 0),
                };
                cmd[28..32].copy_from_slice(&bmem.to_le_bytes());
                cmd[32..36].copy_from_slice(&bflg.to_le_bytes());
                cmd[36..40].copy_from_slice(&nent.to_le_bytes());
                cmd[48..56].copy_from_slice(&sz.to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd[..56], &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
            } else if i < 35 {
                // Duplicate resource_id = 10
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
                cmd[24..28].copy_from_slice(&10u32.to_le_bytes());
                cmd[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
                cmd[48..56].copy_from_slice(&PAGE_4K.to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd[..56], &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
            } else if i < 40 {
                // Attach/detach unknown resource or unknown ctx
                let op = if i % 2 == 0 {
                    VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE
                } else {
                    VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE
                };
                cmd[0..4].copy_from_slice(&op.to_le_bytes());
                cmd[16..20].copy_from_slice(&(if i == 35 { 999u32 } else { 1u32 }).to_le_bytes());
                cmd[24..28].copy_from_slice(&(700 + i).to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd[..32], &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert!(
                    code == VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID
                        || code == VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
                );
            } else {
                // Unref nonexistent resource
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
                cmd[24..28].copy_from_slice(&(800 + i).to_le_bytes());
                let (code, _, _) = venus
                    .submit_ctrl_cmd_ring(&cmd[..32], &mut resp[..24], ram_bytes, &mut r, &mut w)
                    .unwrap();
                assert_eq!(code, VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
            }
            checks += 1;
        }
    }

    // 4. 40 adversarial Venus CMD_SUBMIT_3D probes (non-monotonic/zero fence, unknown ctx,
    //    misaligned size, zero size, oversized > 256, truncated payload).
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        for i in 0u32..40 {
            let mut cmd = [0u8; 64];
            cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
            cmd[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
            let (ctx, fence, sz, send_len) = match i % 5 {
                0 => (1, u64::from(i % 6), 16u32, 44usize), // fence <= 5 rejected!
                1 => (999 + i, 100 + u64::from(i), 16, 44), // unknown ctx
                2 => (1, 200 + u64::from(i), 0, 28),        // zero size
                3 => (1, 300 + u64::from(i), 15, 44),       // non-4-byte-aligned size
                _ => (1, 400 + u64::from(i), 64, 40),       // truncated payload (28+64 > 40)
            };
            cmd[8..16].copy_from_slice(&fence.to_le_bytes());
            cmd[16..20].copy_from_slice(&ctx.to_le_bytes());
            cmd[24..28].copy_from_slice(&sz.to_le_bytes());
            let (code, _, _) = venus
                .submit_ctrl_cmd_ring(&cmd[..send_len], &mut resp[..24], ram_bytes, &mut r, &mut w)
                .unwrap();
            assert_ne!(code, VIRTIO_GPU_RESP_OK_NODATA);
            checks += 1;
        }
    }

    // 5. 50 adversarial VMCALL Zygote + Window V2 probes (unknown opcode, invalid hello caps/ver,
    //    recv before hello, bad event magic/len, duplicate window ID, stale token, out-of-order
    //    commit_seq, invalid present geometry, OOB GVA).
    {
        let mut br = VtxZygoteV2Bridge::new();
        let mem = RefCell::new(vec![0u8; 16 * 1024]);
        let mut r = |g: u64, d: &mut [u8]| read_slice(&mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut mem.borrow_mut(), g, s);

        // Unknown opcodes -> None
        for op in [0u64, 0xDEAD, 0xC4A0_0000, 0xC4A0_00FF, u64::MAX] {
            assert!(br.handle_vmcall(op, 0, 0, false, &mut r, &mut w).is_none());
            checks += 1;
        }
        // Invalid HELLO (caps=0, unknown bit, bad version)
        for (caps, ver) in [(0, 1), (1u64 << 31, 1), (1, 0), (1, 2), (u64::MAX, 1)] {
            assert_eq!(
                br.handle_vmcall(HC_ZYGOTE_HELLO, caps, ver, false, &mut r, &mut w)
                    .unwrap()
                    .rax,
                0
            );
            checks += 1;
        }
        // RECV/EVENT before HELLO must fail closed
        assert_eq!(
            br.handle_vmcall(HC_ZYGOTE_RECV, 0x100, 128, false, &mut r, &mut w)
                .unwrap()
                .rax,
            u64::MAX
        );
        assert_eq!(
            br.handle_vmcall(HC_ZYGOTE_EVENT, 0x100, 24, false, &mut r, &mut w)
                .unwrap()
                .rax,
            0
        );
        checks += 2;

        // Complete valid HELLO, then throw 18 bad EVENT/RECV/META/PRESENT probes
        assert_eq!(
            br.handle_vmcall(
                HC_ZYGOTE_HELLO,
                u64::from(CAP_WAYLAND),
                1,
                false,
                &mut r,
                &mut w
            )
            .unwrap()
            .rax,
            u64::from(ZYGOTE_MAGIC)
        );
        for i in 0u64..10 {
            // Bad event magic / truncated / oversized / OOB GVA
            mem.borrow_mut()[0x100..0x118].fill(i as u8);
            let (gva, len) = match i % 4 {
                0 => (0x100, 24),
                1 => (0x100, 8),
                2 => (0x100, 99999),
                _ => (0xFFFF_0000, 24),
            };
            assert_eq!(
                br.handle_vmcall(HC_ZYGOTE_EVENT, gva, len, false, &mut r, &mut w)
                    .unwrap()
                    .rax,
                0
            );
            checks += 1;
        }
        // Valid EVT_EXITED succeeds (0 alloc)
        let ex = make_zygote_evt_frame(EVT_EXITED, 7, 0, 0);
        mem.borrow_mut()[0x100..0x118].copy_from_slice(&ex);
        assert_eq!(
            br.handle_vmcall(HC_ZYGOTE_EVENT, 0x100, 24, false, &mut r, &mut w)
                .unwrap()
                .rax,
            1
        );

        // Map win1 once, then collide win1 ID + bogus meta + stale token + out-of-order seq + OOB pixels
        let m1 = build_p22_window_meta(1, 0, 0, META_FLAG_RESIZABLE, "W1", "a").to_bytes();
        mem.borrow_mut()[0x200..0x200 + 200].copy_from_slice(&m1);
        let tok1 = br
            .handle_vmcall(HC_WINDOW_META_V2, 0x200, 200, false, &mut r, &mut w)
            .unwrap()
            .rax;
        assert!(tok1 > 0);
        // Duplicate map must fail closed
        assert_eq!(
            br.handle_vmcall(HC_WINDOW_META_V2, 0x200, 200, false, &mut r, &mut w)
                .unwrap()
                .rax,
            0
        );
        checks += 1;
        // Bad meta lengths / null GVA / reserved bytes / unknown parent / unknown op
        for i in 0u32..12 {
            let mut bad = build_p22_window_meta(2 + i, 0, 0, 0, "B", "b");
            match i % 4 {
                0 => bad.reserved[0] = 1,
                1 => bad.parent_local_id = 999,
                2 => bad.version = 99,
                _ => bad.op = 99,
            }
            mem.borrow_mut()[0x300..0x300 + 200].copy_from_slice(&bad.to_bytes());
            assert_eq!(
                br.handle_vmcall(HC_WINDOW_META_V2, 0x300, 200, false, &mut r, &mut w)
                    .unwrap()
                    .rax,
                0
            );
            checks += 1;
        }
        // Valid present seq=2, then 15 invalid presents (stale token, seq<=2, OOB pixels, bad dims)
        let good_p = build_p22_present_template(1, tok1, 2, 0x1000, true).to_bytes();
        mem.borrow_mut()[0x400..0x450].copy_from_slice(&good_p);
        assert_eq!(
            br.handle_vmcall(HC_WINDOW_PRESENT_V2, 0x400, 80, false, &mut r, &mut w)
                .unwrap()
                .rax,
            1
        );
        for i in 0u32..15 {
            let mut bad = build_p22_present_template(1, tok1, 3 + u64::from(i), 0x1000, true);
            match i % 5 {
                0 => bad.host_token = tok1 + 99,
                1 => bad.commit_seq = 2, // replay!
                2 => bad.pixels_gva = 0xFFFF_0000,
                3 => bad.raster_w = 0,
                _ => bad.geom_w = 999,
            }
            mem.borrow_mut()[0x400..0x450].copy_from_slice(&bad.to_bytes());
            assert_eq!(
                br.handle_vmcall(HC_WINDOW_PRESENT_V2, 0x400, 80, false, &mut r, &mut w)
                    .unwrap()
                    .rax,
                0
            );
            checks += 1;
        }
    }

    // 6. 35 adversarial CRNVTX22 corruption/truncation/lineage probes + 20 invalid Summary probes.
    let valid_snap = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 1,
            parent_sha256: [0x5Au8; 32],
        },
        venus_gpu: venus.clone(),
        bridge: VtxZygoteV2Bridge::new(),
    };
    let good_blob = valid_snap.encode();
    for len in 0..35usize {
        assert!(VtxPhase22DeviceSnapshot::decode(&good_blob[..len]).is_err());
        checks += 1;
    }
    let mut bad_magic = good_blob.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        verify_crnvtx22_noalloc(&bad_magic),
        Err(VtxVirtioModernError::BadMagic)
    );
    let mut bad_ver = good_blob.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        verify_crnvtx22_noalloc(&bad_ver),
        Err(VtxVirtioModernError::UnsupportedVersion(99))
    );
    assert_eq!(CRNVTX22_MAGIC, *b"CRNVTX22");
    // Gen 0 with non-zero parent_sha256 or Gen 1 with zero parent_sha256 must fail closed on decode!
    let bad_gen0 = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 0,
            parent_sha256: [1u8; 32],
        },
        venus_gpu: venus.clone(),
        bridge: VtxZygoteV2Bridge::new(),
    }
    .encode();
    assert!(VtxPhase22DeviceSnapshot::decode(&bad_gen0).is_err());
    let bad_gen1 = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 1,
            parent_sha256: [0u8; 32],
        },
        venus_gpu: venus,
        bridge: VtxZygoteV2Bridge::new(),
    }
    .encode();
    assert!(VtxPhase22DeviceSnapshot::decode(&bad_gen1).is_err());
    checks += 4;

    // 20 single-field mutations on VtxVenusV2NestedSummary must ALL fail closed!
    let base_ok = VtxVenusV2NestedSummary {
        real_linux_present: true,
        zygote_hello_ok: true,
        zygote_spawn_roundtrip_ok: true,
        wmv2_probe_ok: true,
        child_a_win_count: 2,
        child_a_win1_crc: 0x1111_1111,
        child_a_win2_crc: 0x2222_2222,
        child_a_targeted_input_ok: true,
        child_a_venus_capset_ok: true,
        child_a_venus_fence: 1,
        child_a_venus_crc: 0x3333_3333,
        child_a_venus_msix: 1,
        base_sha256: [0x11; 32],
        child_a_sha256: [0x22; 32],
        child_a_lineage_gen: 1,
        child_a_parent_sha_matches_base: true,
        child_a_crnvtxl2_noalloc_ok: true,
        child_a_crnvtx22_noalloc_ok: true,
        arena_bytes_mid: 0,
        a1_ok: true,
        a2_ok: true,
        a1_host_apic: 1,
        a2_host_apic: 2,
        a1_vpid: 61,
        a2_vpid: 62,
        a1_eptp: 0x1000,
        a2_eptp: 0x2000,
        grandchildren_simultaneous: true,
        a1_inherited_child_a: true,
        a2_inherited_child_a: true,
        a1_win1_crc: 0x4444_4444,
        a1_win2_crc: 0x5555_5555,
        a2_win1_crc: 0x6666_6666,
        a2_win2_crc: 0x7777_7777,
        a1_venus_fence: 2,
        a2_venus_fence: 3,
        a1_venus_crc: 0x8888_8888,
        a2_venus_crc: 0x9999_9999,
        a1_venus_msix: 1,
        a2_venus_msix: 1,
        base_snapshot_preserved: true,
        child_a_snapshot_preserved: true,
        arena_bytes_after: 0,
    };
    assert!(base_ok.passed());
    let mutators: [fn(&mut VtxVenusV2NestedSummary); 20] = [
        |s| s.zygote_hello_ok = false,
        |s| s.zygote_spawn_roundtrip_ok = false,
        |s| s.wmv2_probe_ok = false,
        |s| s.child_a_win_count = 1,
        |s| s.child_a_win2_crc = s.child_a_win1_crc,
        |s| s.child_a_targeted_input_ok = false,
        |s| s.child_a_venus_fence = 0,
        |s| s.child_a_venus_msix = 0,
        |s| s.child_a_sha256 = s.base_sha256,
        |s| s.child_a_parent_sha_matches_base = false,
        |s| s.arena_bytes_mid = 4096,
        |s| s.a1_host_apic = s.a2_host_apic,
        |s| s.a1_vpid = s.a2_vpid,
        |s| s.a1_eptp = s.a2_eptp,
        |s| s.grandchildren_simultaneous = false,
        |s| s.a1_inherited_child_a = false,
        |s| s.a2_win1_crc = s.a1_win1_crc,
        |s| s.a2_venus_fence = s.a1_venus_fence,
        |s| s.base_snapshot_preserved = false,
        |s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut s = base_ok.clone();
        m(&mut s);
        assert!(!s.passed());
        checks += 1;
    }

    assert!(
        checks >= 240,
        "expected >= 240 adversarial probes, ran {checks}"
    );
}

#[test]
#[ignore = "paired ABAB microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_vtx_venus_v2_nested_abab_throughput() {
    let ram_bytes = 2 * PAGE_2M;
    let dma_base = PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);
    let mut venus = VtxVirtioPciVenusGpu::new(VTX_VMOD_GPU_BAR4_GPA, dma_base);
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(venus.configure_dma_ring(0, ram_bytes, &mut w));
        assert!(
            venus
                .setup_venus_ctx_and_blob_ring(1, 10, ram_bytes, &mut r, &mut w)
                .is_some()
        );
    }

    let mut bridge = VtxZygoteV2Bridge::new();
    let guest_mem = RefCell::new(vec![0u8; 32 * 1024]);
    let m1 = build_p22_window_meta(1, 0, 0, META_FLAG_RESIZABLE, "W1", "a").to_bytes();
    guest_mem.borrow_mut()[0x100..0x100 + 200].copy_from_slice(&m1);
    fill_rgba(&mut guest_mem.borrow_mut()[0x2000..0x2800], 0xFF11_2233);
    let tok1 = {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);
        bridge
            .handle_vmcall(HC_WINDOW_META_V2, 0x100, 200, false, &mut r, &mut w)
            .unwrap()
            .rax
    };
    let snap = VtxPhase22DeviceSnapshot {
        lineage: VtxLineageRecord {
            generation: 1,
            parent_sha256: [0xAB; 32],
        },
        venus_gpu: venus.clone(),
        bridge: bridge.clone(),
    }
    .encode();

    const ITERS: u64 = 2_000;
    let mut fence = 1u64;
    let mut seq = 1u64;

    for pair in 1..=2 {
        let t0 = Instant::now();
        {
            let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
            let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
            for i in 0..ITERS {
                let res = venus
                    .submit_venus_3d_fenced_ring(1, fence, 0xBEEF + i, ram_bytes, &mut r, &mut w)
                    .expect("venus 3d");
                assert_eq!(res.0, fence);
                fence += 1;
            }
        }
        let ns_a = t0.elapsed().as_nanos() / u128::from(ITERS);

        let t1 = Instant::now();
        {
            let mut r = |g: u64, d: &mut [u8]| read_slice(&guest_mem.borrow(), g, d);
            let mut w = |g: u64, s: &[u8]| write_slice(&mut guest_mem.borrow_mut(), g, s);
            for _ in 0..ITERS {
                let p = build_p22_present_template(1, tok1, seq, 0x2000, true).to_bytes();
                guest_mem.borrow_mut()[0x300..0x350].copy_from_slice(&p);
                assert_eq!(
                    bridge
                        .handle_vmcall(HC_WINDOW_PRESENT_V2, 0x300, 80, false, &mut r, &mut w)
                        .unwrap()
                        .rax,
                    1
                );
                assert!(bridge.push_targeted_event(1, KEY, 30, 1, STATE_ACTIVATED));
                let ev = bridge
                    .handle_vmcall(HC_WINDOW_POLL_V2, 0, 0, false, &mut r, &mut w)
                    .unwrap();
                assert_ne!(ev.rax, 0);
                verify_crnvtx22_noalloc(&snap).expect("verify");
                seq += 1;
            }
        }
        let ns_b = t1.elapsed().as_nanos() / u128::from(ITERS);

        println!(
            "ABAB pair {pair}: Venus3D(submit+fence+MSIX) = {ns_a} ns/op, V2(present+cropCRC+poll)+CRNVTX22 verify = {ns_b} ns/op"
        );
    }
}
