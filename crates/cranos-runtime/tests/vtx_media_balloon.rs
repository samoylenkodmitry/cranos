use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_input::{
    ABS_X, ABS_Y, EV_ABS, EV_KEY, EV_SYN, KEY_A, KEY_ENTER, VIRTIO_INPUT_CFG_ABS_INFO,
    VIRTIO_INPUT_CFG_EV_BITS, VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME,
    VIRTIO_INPUT_CFG_ID_SERIAL,
};
use cranos_runtime::vtx_media_balloon::{
    BTN_LEFT, CRNVTXB1_MAGIC, RogueCrashMode, SYN_REPORT, VIRTIO_PCI_DEV_BALLOON,
    VIRTIO_PCI_DEV_INPUT, VIRTIO_PCI_DEV_SOUND, VTX_PCI_INPUT_ABS_MAX, VTX_PCI_INPUT_QUEUE_CAP,
    VTX_VMOD_BALLOON_DEV, VTX_VMOD_INPUT_BAR4_GPA, VTX_VMOD_INPUT_DEV, VTX_VMOD_SOUND_BAR4_GPA,
    VTX_VMOD_SOUND_DEV, VtxFullVirtioBus, VtxMediaBalloonSummary, VtxPciInputEvent, VtxPciPcmState,
    VtxVirtioPciInput, populate_vtx_rogue_crash_guest_ram, verify_crnvtxb1_noalloc,
    vtx_rogue_crash_guest_state,
};
use cranos_runtime::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use cranos_runtime::vtx_snd_mp::{
    VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000, VIRTIO_SND_R_PCM_PREPARE,
    VIRTIO_SND_R_PCM_RELEASE, VIRTIO_SND_R_PCM_SET_PARAMS, VIRTIO_SND_R_PCM_START,
    VIRTIO_SND_R_PCM_STOP, VIRTIO_SND_S_BAD_MSG, VIRTIO_SND_S_OK,
};
use cranos_runtime::vtx_virtio::{VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};
use cranos_runtime::vtx_virtio_dual_os::{
    VTX_BAR4_DEVICE_OFF, VTX_BAR4_NOTIFY_OFF, VtxVirtioModernError,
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

#[test]
fn virtio_pci_8dev_input_sound_balloon_zero_alloc_and_crnvtxb1_every_byte_tamper() {
    let caps = synthetic_caps();

    // 12 MiB RAM: [0..2M) protected, [2M..10M) reclaimable balloon, [10M..12M) DMA rings.
    let ram_bytes = 6 * PAGE_2M;
    let dma_base = 5 * PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);

    let mut bus = VtxFullVirtioBus::new(
        ram_bytes,
        PAGE_2M,
        dma_base,
        [0x52, 0x54, 0x00, 0x21, 0x00, 0x01],
    );

    // 1. Verify PCIe ECAM IDs & BAR4 config space for Input, Sound, Balloon.
    assert_eq!(
        bus.mmio_read(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_INPUT_DEV) << 15)),
        0x1AF4 | (u32::from(VIRTIO_PCI_DEV_INPUT) << 16)
    );
    assert_eq!(
        bus.mmio_read(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_SOUND_DEV) << 15)),
        0x1AF4 | (u32::from(VIRTIO_PCI_DEV_SOUND) << 16)
    );
    assert_eq!(
        bus.mmio_read(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_BALLOON_DEV) << 15)),
        0x1AF4 | (u32::from(VIRTIO_PCI_DEV_BALLOON) << 16)
    );
    assert_eq!(
        bus.mmio_read(VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_DEVICE_OFF),
        1
    );

    // Query Input config (ID_NAME, ID_SERIAL, ID_DEVIDS, EV_BITS, ABS_INFO) with 0 allocs!
    let (_, cfg_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(bus.configure_all_8_devices_dma(0, &mut r, &mut w));

        for (sel, sub, expected_min_sz) in [
            (VIRTIO_INPUT_CFG_ID_NAME, 0u8, 10u8),
            (VIRTIO_INPUT_CFG_ID_SERIAL, 0, 8),
            (VIRTIO_INPUT_CFG_ID_DEVIDS, 0, 8),
            (VIRTIO_INPUT_CFG_EV_BITS, EV_KEY as u8, 4),
            (VIRTIO_INPUT_CFG_EV_BITS, EV_ABS as u8, 1),
            (VIRTIO_INPUT_CFG_ABS_INFO, ABS_X as u8, 20),
            (VIRTIO_INPUT_CFG_ABS_INFO, ABS_Y as u8, 20),
        ] {
            let val = u32::from(sel) | (u32::from(sub) << 8);
            bus.mmio_write(
                VTX_VMOD_INPUT_BAR4_GPA + VTX_BAR4_DEVICE_OFF,
                2,
                val,
                false,
                &mut r,
                &mut w,
            );
            let hdr = bus.mmio_read(VTX_VMOD_INPUT_BAR4_GPA + VTX_BAR4_DEVICE_OFF);
            let sz = ((hdr >> 16) & 0xFF) as u8;
            assert!(sz >= expected_min_sz, "sel={sel} sub={sub} sz={sz}");
        }
    });
    assert_eq!(cfg_allocs, 0, "8-device ECAM/DMA config must make 0 allocs");

    // 2. Zero-alloc steady-state Input + Sound + Balloon Inflate/Stats/Deflate!
    let mut unmapped_count = 0u32;
    let mut freed_chunks = 0u32;
    let mut restored_chunks = 0u32;
    let mut remapped_count = 0u32;
    let mut pfns_2049 = [0u32; 2049];
    for (i, slot) in pfns_2049[..2048].iter_mut().enumerate() {
        *slot = 512 + (i as u32); // [2 MiB..10 MiB) = 4 full 2 MiB chunks
    }
    pfns_2049[2048] = (dma_base / 4096) as u32 + 256; // 1 partial 4 KiB page inside chunk 5

    let (_, steady_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);

        // Input: key + absolute pointer -> flush via ring -> verify exact 6 events + MSI-X
        assert!(bus.input.enqueue_key_sync(KEY_ENTER, true));
        assert!(bus.input.enqueue_abs_pointer_sync(16384, 8192, true));
        let mut ev_out = [VtxPciInputEvent::default(); 8];
        let (delivered, imsix) = bus
            .submit_input_events_ring(6, &mut ev_out, &mut r, &mut w)
            .expect("input events ring");
        assert_eq!(delivered, 6);
        assert_eq!(imsix.expect("input MSI-X").device_id, VIRTIO_PCI_DEV_INPUT);
        assert_eq!(
            ev_out[0],
            VtxPciInputEvent {
                ev_type: EV_KEY,
                code: KEY_ENTER,
                value: 1
            }
        );
        assert_eq!(
            ev_out[1],
            VtxPciInputEvent {
                ev_type: EV_SYN,
                code: SYN_REPORT,
                value: 0
            }
        );
        assert_eq!(
            ev_out[2],
            VtxPciInputEvent {
                ev_type: EV_ABS,
                code: ABS_X,
                value: 16384
            }
        );
        assert_eq!(
            ev_out[3],
            VtxPciInputEvent {
                ev_type: EV_ABS,
                code: ABS_Y,
                value: 8192
            }
        );
        assert_eq!(
            ev_out[4],
            VtxPciInputEvent {
                ev_type: EV_KEY,
                code: BTN_LEFT,
                value: 1
            }
        );
        assert_eq!(
            ev_out[5],
            VtxPciInputEvent {
                ev_type: EV_SYN,
                code: SYN_REPORT,
                value: 0
            }
        );

        // Sound: INFO -> SET_PARAMS -> PREPARE -> START -> TX 48 kHz stereo PCM -> CRC32 + MSI-X
        let (crc1, smsix) = bus
            .submit_sound_setup_and_pcm_ring(311, &mut r, &mut w)
            .expect("sound setup + pcm");
        assert_ne!(crc1, 0);
        assert_eq!(smsix, 5);
        assert_eq!(bus.sound.pcm_state, VtxPciPcmState::Running);
        assert_eq!(bus.sound.underruns, 0);
        assert!(bus.sound.pcm_nonzero_samples > 200);

        // Different tone produces distinct PCM CRC32
        let (crc2, smsix2) = bus
            .submit_sound_setup_and_pcm_ring(623, &mut r, &mut w)
            .expect("second pcm");
        assert_ne!(crc2, crc1);
        assert_eq!(smsix2, 1);

        // Balloon: hostile PFNs rejected, valid 2,049 PFNs inflate 4 full 2M chunks + 1 partial 4K!
        let hostile = [0u32, 511, 0xA0000, 0xFFFFF];
        assert!(bus.post_balloon_pfn_ring(true, &hostile, &mut w));
        let hres = bus.balloon.process_inflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |_| panic!("hostile PFN must never unmap"),
            |_| panic!("hostile PFN must never free 2M chunk"),
        );
        assert_eq!(hres.pages_changed, 0);
        assert_eq!(hres.rejected_pfns, 4);

        bus.balloon.set_target_pages(2049);
        assert!(bus.post_balloon_pfn_ring(true, &pfns_2049, &mut w));
        let ires = bus.balloon.process_inflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |_| unmapped_count += 1,
            |_| freed_chunks += 1,
        );
        assert_eq!(ires.pages_changed, 2049);
        assert_eq!(ires.chunks_2m_changed, 4);
        assert_eq!(
            ires.msix.expect("balloon inflate MSI-X").device_id,
            VIRTIO_PCI_DEV_BALLOON
        );
        assert_eq!(unmapped_count, 2049);
        assert_eq!(freed_chunks, 4);
        assert_eq!(bus.balloon.current_reclaimed_pages, 2049);
        assert_eq!(bus.balloon.current_reclaimed_2m_chunks, 4);

        // StatsQ (Q2)
        let st_msix = bus
            .submit_balloon_stats_ring(4 * 1024 * 1024, 6 * 1024 * 1024, &mut r, &mut w)
            .expect("balloon stats MSI-X");
        assert_eq!(st_msix.vector, 0x7F);
        assert_eq!(bus.balloon.last_free_mem_bytes, 4 * 1024 * 1024);
        assert_eq!(bus.balloon.last_avail_mem_bytes, 6 * 1024 * 1024);
    });
    assert_eq!(
        steady_allocs, 0,
        "steady-state Input + Sound + Balloon I/O must make 0 heap allocations"
    );

    // 3. CRNVTXB1 snapshot round-trip + zero-alloc verify + EVERY-BYTE tamper test!
    let snap_blob = bus.encode_crnvtxb1();
    let (v_res, v_allocs) = measure_allocs(|| verify_crnvtxb1_noalloc(&snap_blob));
    assert_eq!(v_res, Ok(()));
    assert_eq!(v_allocs, 0, "verify_crnvtxb1_noalloc must allocate 0 bytes");
    let decoded = VtxFullVirtioBus::decode_crnvtxb1(&snap_blob).expect("CRNVTXB1 decode");
    assert_eq!(decoded.input, bus.input);
    assert_eq!(decoded.sound, bus.sound);
    assert_eq!(decoded.balloon, bus.balloon);

    for pos in 0..snap_blob.len() {
        let mut tampered = snap_blob.clone();
        tampered[pos] ^= 0x01;
        assert!(
            VtxFullVirtioBus::decode_crnvtxb1(&tampered).is_err(),
            "CRNVTXB1 byte flip at {pos}/{} MUST fail closed",
            snap_blob.len()
        );
    }

    // 4. Deflate all 2,049 pages back cleanly with 0 allocs!
    let (_, def_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(bus.post_balloon_pfn_ring(false, &pfns_2049, &mut w));
        let dres = bus.balloon.process_deflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |_| restored_chunks += 1,
            |_| remapped_count += 1,
        );
        assert_eq!(dres.pages_changed, 2049);
        assert_eq!(dres.chunks_2m_changed, 4);
        assert_eq!(restored_chunks, 4);
        assert_eq!(remapped_count, 2049);
        assert_eq!(bus.balloon.current_reclaimed_pages, 0);
        assert_eq!(bus.balloon.current_reclaimed_2m_chunks, 0);
    });
    assert_eq!(def_allocs, 0, "balloon deflate must allocate 0 bytes");

    // 5. Verify all 3 Rogue Clone C crash guest images build & validate cleanly!
    let mut rogue_ram = vec![0u8; PAGE_2M as usize];
    for mode in [
        RogueCrashMode::TripleFault,
        RogueCrashMode::UnmappedEptViolation,
        RogueCrashMode::RogueDmaAttack,
    ] {
        assert!(populate_vtx_rogue_crash_guest_ram(&mut rogue_ram, mode));
        let st = vtx_rogue_crash_guest_state(&caps).expect("rogue VMCS valid");
        st.validate(&caps).expect("rogue VMCS checks pass");
    }
}

#[test]
fn adversarial_240_plus_input_sound_balloon_crnvtxb1_and_summary_fail_closed() {
    let mut probes = 0usize;
    let ram_bytes = 6 * PAGE_2M;
    let dma_base = 5 * PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);
    let mut bus = VtxFullVirtioBus::new(
        ram_bytes,
        PAGE_2M,
        dma_base,
        [0x52, 0x54, 0x00, 0x21, 0xAD, 0x01],
    );
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(bus.configure_all_8_devices_dma(0, &mut r, &mut w));
    }
    let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
    let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);

    // Group A (50 probes): Input queue overflow backpressure & out-of-range absolute coords.
    let mut inp = VtxVirtioPciInput::new(VTX_VMOD_INPUT_BAR4_GPA);
    for bad_xy in [
        (-1, 0),
        (0, -1),
        (VTX_PCI_INPUT_ABS_MAX + 1, 0),
        (0, VTX_PCI_INPUT_ABS_MAX + 1),
        (i32::MIN, i32::MAX),
        (i32::MAX, 0),
    ] {
        assert!(!inp.enqueue_abs_pointer_sync(bad_xy.0, bad_xy.1, true));
        probes += 1;
    }
    for i in 0..VTX_PCI_INPUT_QUEUE_CAP {
        assert!(inp.enqueue_event(VtxPciInputEvent {
            ev_type: EV_KEY,
            code: KEY_A,
            value: (i & 1) as i32,
        }));
    }
    // 44 overflow attempts must fail closed and never panic or wrap.
    for _ in 0..44 {
        assert!(!inp.enqueue_event(VtxPciInputEvent {
            ev_type: EV_KEY,
            code: KEY_A,
            value: 1,
        }));
        probes += 1;
    }
    assert_eq!(inp.pending_len(), VTX_PCI_INPUT_QUEUE_CAP);
    assert!(inp.events_dropped >= 50);

    // Group B (60 probes): Hostile balloon PFN inflation (protected low RAM, MMIO hole, OOB, u32::MAX, dupes).
    for i in 0..60u32 {
        let bad_pfn = match i % 6 {
            0 => i,                             // protected [0..2M)
            1 => 511 - (i % 64),                // top of protected 2M
            2 => 0xA0000 + i,                   // PCI MMIO hole
            3 => (ram_bytes / 4096) as u32 + i, // past guest RAM
            4 => 0xFFFF_FFF0 + (i % 16),        // overflow near u32::MAX
            _ => 0xD0000 + i,                   // VirtIO BAR4 MMIO range
        };
        assert!(!bus.balloon.is_pfn_valid_for_balloon(bad_pfn));
        probes += 1;
    }

    // Group C (35 probes): Malformed/out-of-state Sound control & PCM TX frames!
    let ctl_ring = dma_base + 0x1_3000;
    let tx_ring = dma_base + 0x1_4000;
    let cmd_gpa = dma_base + 0x1_6000;
    let pcm_gpa = dma_base + 0x1_7000;
    let st_gpa = dma_base + 0x1_8000;

    // 10 invalid Sound state-machine commands (START before PREPARE, STOP before START, bad fmt/rate/channels/stream_id)
    let bad_ctl_cmds: [[u8; 24]; 10] = [
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_START.to_le_bytes());
            c
        },
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_PREPARE.to_le_bytes());
            c
        },
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_STOP.to_le_bytes());
            c
        },
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_RELEASE.to_le_bytes());
            c
        },
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&0x9999u32.to_le_bytes());
            c
        },
        // Bad stream_id = 7
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            c[4..8].copy_from_slice(&7u32.to_le_bytes());
            c[20] = 2;
            c[21] = VIRTIO_SND_PCM_FMT_S16;
            c[22] = VIRTIO_SND_PCM_RATE_48000;
            c
        },
        // Bad channels = 1 (mono)
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            c[20] = 1;
            c[21] = VIRTIO_SND_PCM_FMT_S16;
            c[22] = VIRTIO_SND_PCM_RATE_48000;
            c
        },
        // Bad format = 99
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            c[20] = 2;
            c[21] = 99;
            c[22] = VIRTIO_SND_PCM_RATE_48000;
            c
        },
        // Bad rate = 1
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            c[20] = 2;
            c[21] = VIRTIO_SND_PCM_FMT_S16;
            c[22] = 1;
            c
        },
        // Bad channels = 8
        {
            let mut c = [0u8; 24];
            c[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            c[20] = 8;
            c[21] = VIRTIO_SND_PCM_FMT_S16;
            c[22] = VIRTIO_SND_PCM_RATE_48000;
            c
        },
    ];
    for cmd in &bad_ctl_cmds {
        let idx = bus.sound.transport.queues[0].last_avail_idx;
        let d0 = (idx * 2) & 15;
        let d1 = (d0 + 1) & 15;
        let mut raw0 = [0u8; 16];
        raw0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
        raw0[8..12].copy_from_slice(&24u32.to_le_bytes());
        raw0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
        raw0[14..16].copy_from_slice(&d1.to_le_bytes());
        let mut raw1 = [0u8; 16];
        raw1[0..8].copy_from_slice(&st_gpa.to_le_bytes());
        raw1[8..12].copy_from_slice(&4u32.to_le_bytes());
        raw1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
        assert!(w(cmd_gpa, cmd));
        assert!(w(ctl_ring + u64::from(d0) * 16, &raw0));
        assert!(w(ctl_ring + u64::from(d1) * 16, &raw1));
        assert!(w(
            ctl_ring + 0x404 + u64::from(idx & 15) * 2,
            &d0.to_le_bytes()
        ));
        assert!(w(ctl_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
        bus.mmio_write(
            VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            2,
            0,
            false,
            &mut r,
            &mut w,
        );
        let mut st = [0u8; 4];
        assert!(r(st_gpa, &mut st));
        assert_eq!(u32::from_le_bytes(st), VIRTIO_SND_S_BAD_MSG);
        probes += 1;
    }

    // 25 malformed Sound TX / Balloon / Input virtqueue chains (cycles, indirect, OOB, unaligned PCM)
    for case in 0..25u16 {
        let before = bus.sound.transport.malformed_chains + bus.sound.ctrl_cmds_rejected;
        let idx = bus.sound.transport.queues[1].last_avail_idx;
        let d0 = (idx * 3) & 15;
        let d1 = (d0 + 1) & 15;
        let d2 = (d0 + 2) & 15;
        let mut r0 = [0u8; 16];
        let mut r1 = [0u8; 16];
        let mut r2 = [0u8; 16];
        match case % 5 {
            0 => {
                // Self-cycle
                r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
                r0[8..12].copy_from_slice(&8u32.to_le_bytes());
                r0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                r0[14..16].copy_from_slice(&d0.to_le_bytes());
            }
            1 => {
                // Indirect rejected
                r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
                r0[8..12].copy_from_slice(&8u32.to_le_bytes());
                r0[12..14].copy_from_slice(&VIRTQ_DESC_F_INDIRECT.to_le_bytes());
            }
            2 => {
                // OOB PCM GPA past guest RAM
                r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
                r0[8..12].copy_from_slice(&8u32.to_le_bytes());
                r0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                r0[14..16].copy_from_slice(&d1.to_le_bytes());
                r1[0..8].copy_from_slice(&0xFFFF_F000u64.to_le_bytes());
                r1[8..12].copy_from_slice(&128u32.to_le_bytes());
                r1[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                r1[14..16].copy_from_slice(&d2.to_le_bytes());
                r2[0..8].copy_from_slice(&st_gpa.to_le_bytes());
                r2[8..12].copy_from_slice(&8u32.to_le_bytes());
                r2[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            3 => {
                // Unaligned PCM length (13 bytes, not a multiple of 4)
                r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
                r0[8..12].copy_from_slice(&8u32.to_le_bytes());
                r0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                r0[14..16].copy_from_slice(&d1.to_le_bytes());
                r1[0..8].copy_from_slice(&pcm_gpa.to_le_bytes());
                r1[8..12].copy_from_slice(&13u32.to_le_bytes());
                r1[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                r1[14..16].copy_from_slice(&d2.to_le_bytes());
                r2[0..8].copy_from_slice(&st_gpa.to_le_bytes());
                r2[8..12].copy_from_slice(&8u32.to_le_bytes());
                r2[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            _ => {
                // Missing status descriptor (only 1 desc)
                r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
                r0[8..12].copy_from_slice(&8u32.to_le_bytes());
            }
        }
        assert!(w(tx_ring + u64::from(d0) * 16, &r0));
        assert!(w(tx_ring + u64::from(d1) * 16, &r1));
        assert!(w(tx_ring + u64::from(d2) * 16, &r2));
        assert!(w(
            tx_ring + 0x404 + u64::from(idx & 15) * 2,
            &d0.to_le_bytes()
        ));
        assert!(w(tx_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
        bus.mmio_write(
            VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            &mut r,
            &mut w,
        );
        assert!(bus.sound.transport.malformed_chains + bus.sound.ctrl_cmds_rejected > before);
        probes += 1;
    }

    // 25 malformed Balloon inflate & stats chains (cyclic, OOB, non-10B stats, >64K PFN len, WRITE flag)
    let inf_ring = dma_base + 0x1_9000;
    for case in 0..25u16 {
        let before = bus.balloon.transport.malformed_chains;
        let idx = bus.balloon.transport.queues[0].last_avail_idx;
        let head = idx & 15;
        let mut d = [0u8; 16];
        match case % 5 {
            0 => {
                // Self-cycle
                d[0..8].copy_from_slice(&(dma_base + 0x1_C000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                d[14..16].copy_from_slice(&head.to_le_bytes());
            }
            1 => {
                // OOB GPA
                d[0..8].copy_from_slice(&0xFFFF_F000u64.to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
            }
            2 => {
                // Unaligned PFN array length (5 bytes)
                d[0..8].copy_from_slice(&(dma_base + 0x1_C000).to_le_bytes());
                d[8..12].copy_from_slice(&5u32.to_le_bytes());
            }
            3 => {
                // WRITE flag set on inflateq OUT desc
                d[0..8].copy_from_slice(&(dma_base + 0x1_C000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            _ => {
                // Indirect rejected
                d[0..8].copy_from_slice(&(dma_base + 0x1_C000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_INDIRECT.to_le_bytes());
            }
        }
        assert!(w(inf_ring + u64::from(head) * 16, &d));
        assert!(w(
            inf_ring + 0x404 + u64::from(idx & 15) * 2,
            &head.to_le_bytes()
        ));
        assert!(w(inf_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
        let _ = bus
            .balloon
            .process_inflate_queue(ram_bytes, &mut r, &mut w, |_| {}, |_| {});
        assert!(bus.balloon.transport.malformed_chains > before);
        probes += 1;
    }

    // Group D (30 probes): Malformed CRNVTXB1 envelopes + Sound RX capture verification.
    let valid_b1 = bus.encode_crnvtxb1();
    for len in [0usize, 1, 7, 11, 39, valid_b1.len() - 1] {
        assert!(VtxFullVirtioBus::decode_crnvtxb1(&valid_b1[..len]).is_err());
        probes += 1;
    }
    {
        let mut b = valid_b1.clone();
        b[0..8].copy_from_slice(b"BADMAGIC");
        assert_eq!(
            verify_crnvtxb1_noalloc(&b),
            Err(VtxVirtioModernError::BadMagic)
        );
        probes += 1;
    }
    {
        let mut b = valid_b1.clone();
        b[0..8].copy_from_slice(&CRNVTXB1_MAGIC);
        b[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            verify_crnvtxb1_noalloc(&b),
            Err(VtxVirtioModernError::UnsupportedVersion(99))
        );
        probes += 1;
    }
    for i in 0..22usize {
        let mut b = valid_b1.clone();
        let off = (i * 73) % b.len();
        b[off] ^= 0x55;
        assert!(verify_crnvtxb1_noalloc(&b).is_err());
        probes += 1;
    }

    // Group E (45 probes): VtxMediaBalloonSummary fail-closed single-field mutation tests!
    let ok_sum = VtxMediaBalloonSummary {
        ecam_8dev_discovered: true,
        input_events_delivered: 6,
        input_msix_deliveries: 1,
        sound_pcm_frames_played: 2,
        sound_pcm_crc32: 0x1234_5678,
        sound_underruns: 0,
        sound_msix_deliveries: 6,
        balloon_inflated_pages: 2049,
        balloon_reclaimed_2m_chunks: 4,
        balloon_arena_reclaimed_bytes: 8 * 1024 * 1024,
        balloon_arena_restored_ok: true,
        balloon_deflate_writeback_ok: true,
        balloon_stats_ok: true,
        balloon_hostile_pfns_rejected: 4,
        crnvtxb1_verify_noalloc_ok: true,
        crnvtxb1_roundtrip_ok: true,
        real_linux_present: true,
        linux_kernel_version: String::from("Linux version 6.18.65-cranos-app"),
        ovmf_present: true,
        arena_bytes_mid: 0,
        linux_crnvtxl2_reloaded: true,
        ovmf_crnvtxw2_reloaded: true,
        dual_reloaded_simultaneous: true,
        linux_host_apic: 1,
        ovmf_host_apic: 2,
        linux_vpid: 60,
        ovmf_vpid: 61,
        linux_eptp: 0x1_0000_001E,
        ovmf_eptp: 0x2_0000_001E,
        linux_cow_fork_us: 130,
        ovmf_cow_fork_us: 120,
        linux_clone_ok: true,
        ovmf_clone_ok: true,
        linux_base_preserved: true,
        ovmf_base_preserved: true,
        rogue_triple_fault_trapped: true,
        rogue_ept_violation_trapped: true,
        rogue_dma_attack_blocked: true,
        rogue_arena_peak_delta: PAGE_2M as usize,
        rogue_arena_reclaimed_bytes: PAGE_2M as usize,
        survivor_linux_healthy_after_crash: true,
        survivor_ovmf_healthy_after_crash: true,
        arena_bytes_after: 0,
    };
    assert!(ok_sum.all_passed());
    probes += 1;

    type SumMut = fn(&mut VtxMediaBalloonSummary);
    let mutators: [SumMut; 41] = [
        |s| s.ecam_8dev_discovered = false,
        |s| s.input_events_delivered = 3,
        |s| s.input_msix_deliveries = 0,
        |s| s.sound_pcm_frames_played = 0,
        |s| s.sound_pcm_crc32 = 0,
        |s| s.sound_underruns = 1,
        |s| s.sound_msix_deliveries = 4,
        |s| s.balloon_inflated_pages = 1024,
        |s| s.balloon_reclaimed_2m_chunks = 3,
        |s| s.balloon_arena_reclaimed_bytes = 4 * 1024 * 1024,
        |s| s.balloon_arena_restored_ok = false,
        |s| s.balloon_deflate_writeback_ok = false,
        |s| s.balloon_stats_ok = false,
        |s| s.balloon_hostile_pfns_rejected = 2,
        |s| s.crnvtxb1_verify_noalloc_ok = false,
        |s| s.crnvtxb1_roundtrip_ok = false,
        |s| s.linux_kernel_version = String::from("Linux version 5.10"),
        |s| s.arena_bytes_mid = 4096,
        |s| s.linux_crnvtxl2_reloaded = false,
        |s| s.ovmf_crnvtxw2_reloaded = false,
        |s| s.dual_reloaded_simultaneous = false,
        |s| s.ovmf_host_apic = s.linux_host_apic,
        |s| s.ovmf_vpid = s.linux_vpid,
        |s| s.linux_vpid = 0,
        |s| s.ovmf_eptp = s.linux_eptp,
        |s| s.linux_cow_fork_us = 1000,
        |s| s.ovmf_cow_fork_us = 1200,
        |s| s.linux_clone_ok = false,
        |s| s.ovmf_clone_ok = false,
        |s| s.linux_base_preserved = false,
        |s| s.ovmf_base_preserved = false,
        |s| s.rogue_triple_fault_trapped = false,
        |s| s.rogue_ept_violation_trapped = false,
        |s| s.rogue_dma_attack_blocked = false,
        |s| s.rogue_arena_peak_delta = 0,
        |s| s.rogue_arena_reclaimed_bytes = 4096,
        |s| s.survivor_linux_healthy_after_crash = false,
        |s| s.survivor_ovmf_healthy_after_crash = false,
        |s| s.arena_bytes_after = 4096,
        |s| s.linux_eptp = 0,
        |s| s.ovmf_eptp = 0,
    ];
    for m in mutators {
        let mut bad = ok_sum.clone();
        m(&mut bad);
        assert!(
            !bad.all_passed(),
            "mutated Phase 21 summary MUST fail closed"
        );
        probes += 1;
    }

    // Extra sanity check: Sound RX capture cleanly fills IN descriptor when Running.
    let (_, _) = bus
        .submit_sound_setup_and_pcm_ring(257, &mut r, &mut w)
        .expect("start sound");
    let rx_ring = dma_base + 0x1_5000;
    let idx = bus.sound.transport.queues[2].last_avail_idx;
    let mut r0 = [0u8; 16];
    r0[0..8].copy_from_slice(&cmd_gpa.to_le_bytes());
    r0[8..12].copy_from_slice(&8u32.to_le_bytes());
    r0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    r0[14..16].copy_from_slice(&1u16.to_le_bytes());
    let mut r1 = [0u8; 16];
    r1[0..8].copy_from_slice(&pcm_gpa.to_le_bytes());
    r1[8..12].copy_from_slice(&256u32.to_le_bytes());
    r1[12..14].copy_from_slice(&(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE).to_le_bytes());
    r1[14..16].copy_from_slice(&2u16.to_le_bytes());
    let mut r2 = [0u8; 16];
    r2[0..8].copy_from_slice(&st_gpa.to_le_bytes());
    r2[8..12].copy_from_slice(&8u32.to_le_bytes());
    r2[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    assert!(w(cmd_gpa, &[0u8; 8]));
    assert!(w(rx_ring, &r0));
    assert!(w(rx_ring + 16, &r1));
    assert!(w(rx_ring + 32, &r2));
    assert!(w(rx_ring + 0x404, &0u16.to_le_bytes()));
    assert!(w(rx_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
    let rx_msix = bus.mmio_write(
        VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 8,
        2,
        2,
        false,
        &mut r,
        &mut w,
    )[0];
    assert!(rx_msix.is_some());
    let mut st = [0u8; 8];
    assert!(r(st_gpa, &mut st));
    assert_eq!(
        u32::from_le_bytes(st[0..4].try_into().unwrap()),
        VIRTIO_SND_S_OK
    );
    assert_eq!(bus.sound.pcm_rx_frames, 1);
    probes += 3;

    assert!(
        probes >= 240,
        "expected >= 240 adversarial probes, got {probes}"
    );
}

#[test]
#[ignore = "paired ABAB microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_vtx_media_balloon_abab_throughput() {
    let ram_bytes = 6 * PAGE_2M;
    let dma_base = 5 * PAGE_2M;
    let ram = RefCell::new(vec![0u8; ram_bytes as usize]);
    let mut bus = VtxFullVirtioBus::new(
        ram_bytes,
        PAGE_2M,
        dma_base,
        [0x52, 0x54, 0x00, 0x21, 0xAB, 0xAB],
    );
    {
        let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
        assert!(bus.configure_all_8_devices_dma(0, &mut r, &mut w));
        let _ = bus
            .submit_sound_setup_and_pcm_ring(311, &mut r, &mut w)
            .expect("prime sound");
    }
    let snap = bus.encode_crnvtxb1();
    let mut ev_out = [VtxPciInputEvent::default(); 4];
    let pfn_batch = [512u32, 513, 514, 515];
    let iters_a = 3_000usize;
    let iters_b = 4_000usize;

    for pair in 1..=2 {
        let t_a = Instant::now();
        let mut acc_a = 0u64;
        for i in 0..iters_a {
            let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
            let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
            let _ = bus
                .input
                .enqueue_abs_pointer_sync((i as i32) & 0x7FFF, 4096, true);
            if let Some((n, _)) = bus.submit_input_events_ring(4, &mut ev_out, &mut r, &mut w) {
                acc_a = acc_a.wrapping_add(n as u64);
            }
            if let Some((crc, _)) = bus.submit_sound_setup_and_pcm_ring(311, &mut r, &mut w) {
                acc_a = acc_a.wrapping_add(u64::from(crc));
            }
        }
        let ns_a = t_a.elapsed().as_nanos() / (iters_a as u128);

        let t_b = Instant::now();
        let mut acc_b = 0u64;
        for _ in 0..iters_b {
            let mut r = |g: u64, d: &mut [u8]| read_slice(&ram.borrow(), g, d);
            let mut w = |g: u64, s: &[u8]| write_slice(&mut ram.borrow_mut(), g, s);
            let _ = bus.post_balloon_pfn_ring(true, &pfn_batch, &mut w);
            let ir = bus
                .balloon
                .process_inflate_queue(ram_bytes, &mut r, &mut w, |_| {}, |_| {});
            let _ = bus.post_balloon_pfn_ring(false, &pfn_batch, &mut w);
            let dr = bus
                .balloon
                .process_deflate_queue(ram_bytes, &mut r, &mut w, |_| {}, |_| {});
            if verify_crnvtxb1_noalloc(&snap).is_ok() {
                acc_b = acc_b.wrapping_add(u64::from(ir.pages_changed + dr.pages_changed));
            }
        }
        let ns_b = t_b.elapsed().as_nanos() / (iters_b as u128);

        assert!(acc_a > 0 && acc_b > 0);
        println!(
            "ABAB pair {pair}: Input(4ev)+Sound(1KiB PCM)+MSIX = {ns_a} ns/op, Balloon(4p inf/def)+CRNVTXB1 verify = {ns_b} ns/op"
        );
    }
}
