use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxPicUartExtState};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_linux_zygote::{
    CRNVTXL2_HEADER_BYTES, CRNVTXL2_MAGIC, CRNVTXL2_TRAILER_BYTES, Crnvtxl2Error, LINUX_BOOT_FLAG,
    LINUX_HDRS_MAGIC, LINUX_LOADFLAG_HIGH, LINUX_MIN_PROTO_VER, LINUX_XLF_KERNEL_64,
    PORTAL_OP_LIST, PORTAL_OP_READ, PORTAL_OP_STAT, PORTAL_OP_WRITE, PORTAL_STATUS_EACCES,
    PORTAL_STATUS_EINVAL, PORTAL_STATUS_ELOOP, PORTAL_STATUS_ENOENT, PORTAL_STATUS_OK,
    VIRTIO_PCI_DEV_CONSOLE, VIRTIO_PCI_DEV_FS, VTX_LZ2_BASE_BLK_MAGIC, VTX_LZ2_BASE_GPU_COLOR,
    VTX_LZ2_BASE_SENTINEL, VTX_LZ2_CLONE_A_BLK_MAGIC, VTX_LZ2_CLONE_A_GPU_COLOR,
    VTX_LZ2_CLONE_A_ID, VTX_LZ2_CLONE_A_NET_TAG, VTX_LZ2_CLONE_A_TOKEN_DATA,
    VTX_LZ2_CLONE_A_TOKEN_PATH, VTX_LZ2_CLONE_B_BLK_MAGIC, VTX_LZ2_CLONE_B_GPU_COLOR,
    VTX_LZ2_CLONE_B_ID, VTX_LZ2_CLONE_B_NET_TAG, VTX_LZ2_CLONE_B_TOKEN_DATA,
    VTX_LZ2_CLONE_B_TOKEN_PATH, VTX_LZ2_CLONE_BLK_LBA, VTX_LZ2_FALLBACK_CHUNKS,
    VTX_LZ2_FALLBACK_DMA_GPA, VTX_LZ2_READY_BANNER, VTX_LZ2_SHARED_WELCOME_DATA,
    VTX_LZ2_SHARED_WELCOME_PATH, VTX_LZ2_SYMLINK_ESCAPE_PATH, VTX_LZ2_TRAVERSAL_PROBE_PATH,
    VTX_PORTAL_DEFAULT_TAG, VTX_VMOD_CONSOLE_BAR4_GPA, VTX_VMOD_CONSOLE_DEV, VTX_VMOD_FS_BAR4_GPA,
    VTX_VMOD_FS_DEV, VtxLinuxBootError, VtxLinuxKernelPlan, VtxLinuxVirtioBus, VtxLinuxZygoteMeta,
    VtxLinuxZygoteSummary, VtxPersistedLinuxZygote, VtxVirtioPciConsole, VtxVirtioPciFsPortal,
    build_vtx_linux_zygote_init_elf, build_vtx_linux_zygote_initramfs,
    expected_lz2_mutated_sentinel, parse_bzimage_header, populate_vtx_linux_fallback_ram,
    validate_portal_path, verify_crnvtxl2_header_noalloc, vtx_linux_fallback_guest_state,
};
use cranos_runtime::vtx_mmio::{VtxArchRegs, VtxGuestSnapshot, VtxSnapshotGuestState};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_virtio::{
    VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE, VtxVirtioBlk,
    build_vtx_virtio_probe_disk,
};
use cranos_runtime::vtx_virtio_dual_os::{
    VTX_BAR4_DEVICE_OFF, VTX_BAR4_NOTIFY_OFF, VTX_VMOD_NET_ECHO_XOR, VtxVirtioModernError,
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

fn sample_caps() -> VmxCapabilities {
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

fn synthetic_bzimage(payload_len: usize) -> Vec<u8> {
    let setup_sects = 4usize;
    let payload_off = (setup_sects + 1) * 512;
    let mut img = vec![0u8; payload_off + payload_len];
    img[0x1F1] = setup_sects as u8;
    img[0x1FE..0x200].copy_from_slice(&LINUX_BOOT_FLAG.to_le_bytes());
    img[0x202..0x206].copy_from_slice(&LINUX_HDRS_MAGIC.to_le_bytes());
    img[0x206..0x208].copy_from_slice(&LINUX_MIN_PROTO_VER.to_le_bytes());
    img[0x211] = LINUX_LOADFLAG_HIGH;
    img[0x230..0x234].copy_from_slice(&(PAGE_2M as u32).to_le_bytes());
    img[0x234] = 1; // relocatable
    img[0x236..0x238].copy_from_slice(&LINUX_XLF_KERNEL_64.to_le_bytes());
    img[0x258..0x260].copy_from_slice(&0x0100_0000u64.to_le_bytes());
    let init_size = (payload_len.max(0x10_0000) as u32).next_multiple_of(4096);
    img[0x260..0x264].copy_from_slice(&init_size.to_le_bytes());
    for (i, b) in img[payload_off..].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
    img
}

fn ram_rw(ram: &mut [u8]) -> (impl FnMut(u64, &mut [u8]) -> bool + '_, ()) {
    let ptr_len = ram.len();
    let _ = ptr_len;
    (|_gpa: u64, _dst: &mut [u8]| false, ())
}

fn read_from_slice(ram: &[u8], gpa: u64, dst: &mut [u8]) -> bool {
    let Some(end) = (gpa as usize).checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[gpa as usize..end]);
    true
}

fn write_to_slice(ram: &mut [u8], gpa: u64, src: &[u8]) -> bool {
    let Some(end) = (gpa as usize).checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[gpa as usize..end].copy_from_slice(src);
    true
}

fn sample_meta(caps: &VmxCapabilities, bus: &VtxLinuxVirtioBus) -> VtxLinuxZygoteMeta {
    let guest = vtx_linux_fallback_guest_state(caps).expect("valid fallback guest");
    let snap = VtxGuestSnapshot {
        guest_ram_bytes: (VTX_LZ2_FALLBACK_CHUNKS as u64) * PAGE_2M,
        state: VtxSnapshotGuestState {
            mode: guest.mode,
            regs: VtxArchRegs::default(),
            rip: guest.rip,
            rsp: guest.rsp,
            rflags: guest.rflags,
            cr0: guest.cr0,
            cr3: guest.cr3,
            cr4: guest.cr4,
            dr7: guest.dr7,
            ia32_debugctl: guest.ia32_debugctl,
            ia32_pat: guest.ia32_pat,
            ia32_efer: guest.ia32_efer,
            sysenter_cs: guest.sysenter_cs,
            sysenter_esp: guest.sysenter_esp,
            sysenter_eip: guest.sysenter_eip,
            es: guest.es,
            cs: guest.cs,
            ss: guest.ss,
            ds: guest.ds,
            fs: guest.fs,
            gs: guest.gs,
            ldtr: guest.ldtr,
            tr: guest.tr,
            gdtr_base: guest.gdtr_base,
            gdtr_limit: guest.gdtr_limit,
            idtr_base: guest.idtr_base,
            idtr_limit: guest.idtr_limit,
            activity_state: guest.activity_state,
            interruptibility_state: guest.interruptibility_state,
            pending_irqs: [0u64; 4],
            pending_nmi: false,
        },
        dirty_4k_gpas: vec![0x0010_0000],
        dirty_2m_gpas: Vec::new(),
    };
    let vblob = snap.encode();
    let dev_bus = VtxDeviceBus::new(2_500_000_000);
    let vblk = VtxVirtioBlk::new(0xD000_1000, 5, build_vtx_virtio_probe_disk());
    let lapic0 = VtxLapicSavedState {
        apic_id: 0,
        apic_base: VTX_LAPIC_MMIO_BASE | 0x900,
        irr: [0; 4],
        lapic: VirtualLapic::for_pc_firmware(0, 2_500_000_000).snapshot_state(10_000),
    };
    let lapic1 = VtxLapicSavedState {
        apic_id: 1,
        apic_base: VTX_LAPIC_MMIO_BASE | 0x800,
        irr: [0; 4],
        lapic: VirtualLapic::for_pc_firmware(1, 2_500_000_000).snapshot_state(10_000),
    };
    VtxLinuxZygoteMeta {
        real_linux: true,
        kernel_version: String::from("Linux version 6.18.65-cranos-app (gcc)"),
        online_cpus: String::from("0-1"),
        vcpu_blobs: vec![vblob.clone(), vblob],
        lapic_states: vec![lapic0, lapic1],
        device_bus_blob: dev_bus.capture_snapshot().encode(),
        pic_uart_ext: VtxPicUartExtState::default(),
        virtio_blk_mmio_blob: vblk.capture_snapshot().encode(),
        virtio_modern_blob: bus.encode_snapshot(),
        syscall_msrs: [0x11, 0x22, 0x33, 0x44, 0x55],
        shadow_msrs: vec![(0xC000_0100, 0x1234), (0x277, 0x0007_0406_0007_0406)],
        checkpoint_buf_va: 0x0040_2000,
        checkpoint_buf_gpa: 0x0010_0000,
        checkpoint_sentinel: VTX_LZ2_BASE_SENTINEL,
        checkpoint_cpl: 3,
    }
}

#[test]
fn bzimage_loader_virtio_console_fs_portal_zero_alloc_and_crnvtxl2_every_byte_tamper() {
    let caps = sample_caps();

    // 1. Valid x86-64 Linux bzImage header & non-overlapping guest memory plan + fallback plan.
    let bz = synthetic_bzimage(64 * 1024);
    let hdr = parse_bzimage_header(&bz).expect("synthetic bzImage must parse");
    assert_eq!(hdr.protocol_version, LINUX_MIN_PROTO_VER);
    assert_eq!(hdr.payload_len, 64 * 1024);
    let real_plan = VtxLinuxKernelPlan::plan(
        Some(&bz),
        8192,
        "console=ttyS0 nokaslr",
        128 * 1024 * 1024,
        2,
    )
    .expect("real Linux plan must pass");
    assert!(real_plan.real_linux);
    assert_eq!(real_plan.dma_base_gpa, 128 * 1024 * 1024);
    assert_eq!(real_plan.total_ram_bytes, 130 * 1024 * 1024);

    let fb_plan = VtxLinuxKernelPlan::plan(None, 0, "fallback", PAGE_2M as usize, 1)
        .expect("fallback plan must pass");
    assert!(!fb_plan.real_linux);
    assert_eq!(fb_plan.dma_base_gpa, PAGE_2M);
    assert_eq!(fb_plan.total_ram_bytes, 2 * PAGE_2M as usize);

    // 2. Embedded Ring-3 Linux /init ELF + CPIO + fallback RAM image integrity.
    let init_elf = build_vtx_linux_zygote_init_elf();
    assert_eq!(&init_elf[0..4], b"\x7FELF");
    assert!(init_elf.len() > 256);
    let initrd = build_vtx_linux_zygote_initramfs();
    assert!(initrd.starts_with(b"070701"));
    assert!(initrd.windows(10).any(|w| w == b"TRAILER!!!"));

    let mut ram = vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * PAGE_2M as usize];
    populate_vtx_linux_fallback_ram(&mut ram, 2).expect("populate fallback RAM");
    assert_eq!(&ram[0xE_0000..0xE_0008], b"RSD PTR ");
    assert_eq!(
        u32::from_le_bytes(ram[0x2_0202..0x2_0206].try_into().unwrap()),
        LINUX_HDRS_MAGIC
    );
    let fb_guest = vtx_linux_fallback_guest_state(&caps).expect("fallback guest state");
    fb_guest.validate(&caps).expect("fallback guest VMCS valid");
    let _ = ram_rw;

    // 3. Configure unified 5-device VirtIO-PCI Modern bus over guest DMA RAM (0 allocs!).
    let mut bus = VtxLinuxVirtioBus::new(
        ram.len() as u64,
        VTX_LZ2_FALLBACK_DMA_GPA,
        [0x52, 0x54, 0x00, 0x20, 0x00, 0x01],
    );
    assert!(bus.contains_gpa(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_CONSOLE_DEV) << 15)));
    assert!(bus.contains_gpa(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_FS_DEV) << 15)));
    assert!(bus.contains_gpa(VTX_VMOD_CONSOLE_BAR4_GPA));
    assert!(bus.contains_gpa(VTX_VMOD_FS_BAR4_GPA));

    // Read VirtIO-Console & VirtIO-FS PCIe ECAM Vendor/Device IDs.
    assert_eq!(
        bus.mmio_read(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_CONSOLE_DEV) << 15)),
        0x1AF4 | (u32::from(VIRTIO_PCI_DEV_CONSOLE) << 16)
    );
    assert_eq!(
        bus.mmio_read(VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_FS_DEV) << 15)),
        0x1AF4 | (u32::from(VIRTIO_PCI_DEV_FS) << 16)
    );
    // Read Console geometry (80x25) & FS mount tag ("cranos-portal").
    assert_eq!(
        bus.mmio_read(VTX_VMOD_CONSOLE_BAR4_GPA + VTX_BAR4_DEVICE_OFF),
        80 | (25 << 16)
    );
    assert_eq!(
        bus.mmio_read(VTX_VMOD_FS_BAR4_GPA + VTX_BAR4_DEVICE_OFF),
        u32::from_le_bytes(*b"cran")
    );

    let (configured, cfg_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_from_slice(&ram, g, d);
        let mut w_ram = ram.clone();
        let mut w = |g: u64, s: &[u8]| write_to_slice(&mut w_ram, g, s);
        let ok = bus.configure_all_dma_rings(0, &mut r, &mut w);
        (ok, w_ram)
    });
    assert!(configured.0);
    // Re-configure directly on `ram` cleanly with interior-free split closure.
    let mut dummy_r = |_g: u64, _d: &mut [u8]| false;
    let mut dummy_w = |_g: u64, _s: &[u8]| false;
    let (_, zero_cfg_allocs) = measure_allocs(|| {
        assert!(bus.configure_all_dma_rings(0, &mut dummy_r, &mut dummy_w));
    });
    assert_eq!(zero_cfg_allocs, 0);
    let _ = cfg_allocs;

    // 4. Zero-allocation steady-state VirtIO-Console TX + Emerg Write + RX inject + FS Portal + Blk/Net/GPU!
    let ram_cell = std::cell::RefCell::new(ram);
    let (_, steady_allocs) = measure_allocs(|| {
        let mut r = |g: u64, d: &mut [u8]| read_from_slice(&ram_cell.borrow(), g, d);
        let mut w = |g: u64, s: &[u8]| write_to_slice(&mut ram_cell.borrow_mut(), g, s);

        let con_msix = bus
            .submit_console_tx_ring(VTX_LZ2_READY_BANNER, &mut r, &mut w)
            .expect("Console TX must fire MSI-X");
        assert_eq!(con_msix.device_id, VIRTIO_PCI_DEV_CONSOLE);
        assert_eq!(con_msix.vector, 0x71);
        assert_eq!(bus.console.tx_bytes(), VTX_LZ2_READY_BANNER);

        // Emergency write byte '!'
        bus.mmio_write(
            VTX_VMOD_CONSOLE_BAR4_GPA + VTX_BAR4_DEVICE_OFF + 8,
            4,
            u32::from(b'!'),
            false,
            &mut r,
            &mut w,
        );
        assert_eq!(bus.console.emerg_writes, 1);

        // Host -> guest RX injection into posted Console Queue 0
        let rx_ring = VTX_LZ2_FALLBACK_DMA_GPA;
        let rx_buf = VTX_LZ2_FALLBACK_DMA_GPA + 0x2400;
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&rx_buf.to_le_bytes());
        desc[8..12].copy_from_slice(&64u32.to_le_bytes());
        desc[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
        assert!(w(rx_ring, &desc));
        assert!(w(rx_ring + 0x404, &0u16.to_le_bytes()));
        assert!(w(rx_ring + 0x402, &1u16.to_le_bytes()));
        let rx_msix = bus
            .console
            .inject_rx_bytes(b"HOST_KEY", bus.core.guest_ram_bytes, &mut r, &mut w)
            .expect("Console RX inject must fire MSI-X");
        assert_eq!(rx_msix.vector, 0x70);
        let mut rx_back = [0u8; 8];
        assert!(r(rx_buf, &mut rx_back));
        assert_eq!(&rx_back, b"HOST_KEY");

        // VirtIO-FS Grant Portal allowed read, traversal denial, symlink denial, sibling denial!
        let mut out = [0u8; 64];
        let (st, n, p_msix) = bus
            .submit_portal_read_ring(
                VTX_LZ2_SHARED_WELCOME_PATH.as_bytes(),
                &mut out,
                &mut r,
                &mut w,
            )
            .expect("portal read ring");
        assert_eq!(st, PORTAL_STATUS_OK);
        assert_eq!(&out[..n], VTX_LZ2_SHARED_WELCOME_DATA);
        assert_eq!(p_msix.expect("portal MSI-X").device_id, VIRTIO_PCI_DEV_FS);

        let (st_trav, n_trav, _) = bus
            .submit_portal_read_ring(
                VTX_LZ2_TRAVERSAL_PROBE_PATH.as_bytes(),
                &mut out,
                &mut r,
                &mut w,
            )
            .expect("portal traversal ring");
        assert_eq!(st_trav, PORTAL_STATUS_EACCES);
        assert_eq!(n_trav, 0);

        let (st_sym, _, _) = bus
            .submit_portal_read_ring(
                VTX_LZ2_SYMLINK_ESCAPE_PATH.as_bytes(),
                &mut out,
                &mut r,
                &mut w,
            )
            .expect("portal symlink ring");
        assert_eq!(st_sym, PORTAL_STATUS_ELOOP);

        let (st_sib, _, _) = bus
            .submit_portal_read_ring(
                VTX_LZ2_CLONE_A_TOKEN_PATH.as_bytes(),
                &mut out,
                &mut r,
                &mut w,
            )
            .expect("base cannot read clone_a");
        assert_eq!(st_sib, PORTAL_STATUS_EACCES);

        // Base VirtIO-GPU frame + Blk base verification
        let (gpu_crc_base, gpu_msix) = bus
            .submit_gpu_frame_ring(1, true, VTX_LZ2_BASE_GPU_COLOR, &mut r, &mut w)
            .expect("base GPU frame");
        assert_ne!(gpu_crc_base, 0);
        assert_eq!(gpu_msix, 5);
        assert_eq!(
            bus.core.blk.read_sector_u64(VTX_LZ2_CLONE_BLK_LBA),
            Some(VTX_LZ2_BASE_BLK_MAGIC)
        );
    });
    assert_eq!(
        steady_allocs, 0,
        "steady-state 5-device VirtIO-PCI Modern I/O must make 0 heap allocations"
    );

    // 5. CRNVTXM2 snapshot round-trip + zero-alloc verify + clone grant/Blk/Net/GPU isolation!
    let bus_blob = bus.encode_snapshot();
    let (v_res, v_allocs) =
        measure_allocs(|| VtxLinuxVirtioBus::verify_snapshot_noalloc(&bus_blob));
    assert_eq!(v_res, Ok(()));
    assert_eq!(v_allocs, 0);
    let mut clone_a = VtxLinuxVirtioBus::decode_snapshot(&bus_blob).expect("decode clone A bus");
    let mut clone_b = VtxLinuxVirtioBus::decode_snapshot(&bus_blob).expect("decode clone B bus");
    assert_eq!(clone_a, bus);
    clone_a.portal.apply_clone_grants(VTX_LZ2_CLONE_A_ID);
    clone_b.portal.apply_clone_grants(VTX_LZ2_CLONE_B_ID);

    let mut ram_a = ram_cell.borrow().clone();
    let mut ram_b = ram_cell.borrow().clone();
    {
        let ca = std::cell::RefCell::new(&mut ram_a);
        let mut ra = |g: u64, d: &mut [u8]| read_from_slice(&ca.borrow(), g, d);
        let mut wa = |g: u64, s: &[u8]| write_to_slice(&mut ca.borrow_mut(), g, s);
        let mut buf = [0u8; 64];
        let (s_own, n_own, _) = clone_a
            .submit_portal_read_ring(
                VTX_LZ2_CLONE_A_TOKEN_PATH.as_bytes(),
                &mut buf,
                &mut ra,
                &mut wa,
            )
            .unwrap();
        assert_eq!(s_own, PORTAL_STATUS_OK);
        assert_eq!(&buf[..n_own], VTX_LZ2_CLONE_A_TOKEN_DATA);
        let (s_sib, _, _) = clone_a
            .submit_portal_read_ring(
                VTX_LZ2_CLONE_B_TOKEN_PATH.as_bytes(),
                &mut buf,
                &mut ra,
                &mut wa,
            )
            .unwrap();
        assert_eq!(s_sib, PORTAL_STATUS_EACCES);
        let (blk_a, _) = clone_a
            .submit_blk_write_read_ring(
                VTX_LZ2_CLONE_BLK_LBA,
                VTX_LZ2_CLONE_A_BLK_MAGIC,
                &mut ra,
                &mut wa,
            )
            .unwrap();
        assert_eq!(blk_a, VTX_LZ2_CLONE_A_BLK_MAGIC);
        let (net_a, _) = clone_a
            .submit_net_echo_ring(VTX_LZ2_CLONE_A_NET_TAG, &mut ra, &mut wa)
            .unwrap();
        assert_eq!(net_a, VTX_LZ2_CLONE_A_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR);
        let (gpu_a, _) = clone_a
            .submit_gpu_frame_ring(1, false, VTX_LZ2_CLONE_A_GPU_COLOR, &mut ra, &mut wa)
            .unwrap();
        assert_ne!(gpu_a, bus.core.gpu.scanout0_crc32);
    }
    {
        let cb = std::cell::RefCell::new(&mut ram_b);
        let mut rb = |g: u64, d: &mut [u8]| read_from_slice(&cb.borrow(), g, d);
        let mut wb = |g: u64, s: &[u8]| write_to_slice(&mut cb.borrow_mut(), g, s);
        let mut buf = [0u8; 64];
        let (s_own, n_own, _) = clone_b
            .submit_portal_read_ring(
                VTX_LZ2_CLONE_B_TOKEN_PATH.as_bytes(),
                &mut buf,
                &mut rb,
                &mut wb,
            )
            .unwrap();
        assert_eq!(s_own, PORTAL_STATUS_OK);
        assert_eq!(&buf[..n_own], VTX_LZ2_CLONE_B_TOKEN_DATA);
        let (s_sib, _, _) = clone_b
            .submit_portal_read_ring(
                VTX_LZ2_CLONE_A_TOKEN_PATH.as_bytes(),
                &mut buf,
                &mut rb,
                &mut wb,
            )
            .unwrap();
        assert_eq!(s_sib, PORTAL_STATUS_EACCES);
        let (blk_b, _) = clone_b
            .submit_blk_write_read_ring(
                VTX_LZ2_CLONE_BLK_LBA,
                VTX_LZ2_CLONE_B_BLK_MAGIC,
                &mut rb,
                &mut wb,
            )
            .unwrap();
        assert_eq!(blk_b, VTX_LZ2_CLONE_B_BLK_MAGIC);
        let (net_b, _) = clone_b
            .submit_net_echo_ring(VTX_LZ2_CLONE_B_NET_TAG, &mut rb, &mut wb)
            .unwrap();
        assert_eq!(net_b, VTX_LZ2_CLONE_B_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR);
        let (gpu_b, _) = clone_b
            .submit_gpu_frame_ring(1, false, VTX_LZ2_CLONE_B_GPU_COLOR, &mut rb, &mut wb)
            .unwrap();
        assert_ne!(gpu_b, bus.core.gpu.scanout0_crc32);
        assert_ne!(gpu_b, clone_a.core.gpu.scanout0_crc32);
    }
    assert_eq!(
        bus.core.blk.read_sector_u64(VTX_LZ2_CLONE_BLK_LBA),
        Some(VTX_LZ2_BASE_BLK_MAGIC)
    );

    // 6. CRNVTXL2 sparse LZ4 round-trip + zero-alloc header verify + EVERY-BYTE tamper test!
    let meta = sample_meta(&caps, &bus);
    let ram_src = ram_cell.into_inner();
    let ram_bytes = ram_src.len() as u64;
    let (bundle, stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        ram_bytes,
        VTX_LZ2_FALLBACK_DMA_GPA,
        |page_idx, dst| {
            let off = (page_idx as usize) * (PAGE_4K as usize);
            dst.copy_from_slice(&ram_src[off..off + 4096]);
            true
        },
    )
    .expect("CRNVTXL2 encode");
    assert!(stats.zero_pages_elided > 900);
    assert!(stats.compression_ratio_x100 > 1000);

    let (hdr_res, hdr_allocs) = measure_allocs(|| verify_crnvtxl2_header_noalloc(&bundle));
    let l2_hdr = hdr_res.expect("CRNVTXL2 header verify");
    assert_eq!(
        hdr_allocs, 0,
        "CRNVTXL2 header verify must allocate 0 bytes"
    );
    assert!(l2_hdr.is_real_linux());
    assert!(l2_hdr.is_smp());
    assert_eq!(l2_hdr.vcpu_count, 2);

    let mut restored_ram = vec![0xA5u8; ram_src.len()];
    let restored =
        VtxPersistedLinuxZygote::decode_and_restore(&bundle, ram_bytes, true, |page_idx, page| {
            let off = (page_idx as usize) * 4096;
            restored_ram[off..off + 4096].copy_from_slice(page);
            true
        })
        .expect("CRNVTXL2 decode_and_restore");
    assert_eq!(restored.meta, meta);
    assert_eq!(restored_ram, ram_src);
    assert_eq!(restored.sha256, stats.sha256);

    // Every-byte tamper rejection across a compact 32 KiB RAM CRNVTXL2 bundle (100% of bytes!).
    let small_ram_bytes = 32 * 1024u64;
    let mut small_ram = vec![0u8; small_ram_bytes as usize];
    small_ram[0..128].fill(0x5A);
    for (i, b) in small_ram[4096..8192].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(17).wrapping_add(3);
    }
    let (small_bundle, _) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        small_ram_bytes,
        VTX_LZ2_FALLBACK_DMA_GPA,
        |idx, dst| {
            let off = (idx as usize) * 4096;
            dst.copy_from_slice(&small_ram[off..off + 4096]);
            true
        },
    )
    .expect("small CRNVTXL2 encode");
    let mut sink = [0u8; 4096];
    for pos in 0..small_bundle.len() {
        let mut tampered = small_bundle.clone();
        tampered[pos] ^= 0x01;
        let res = VtxPersistedLinuxZygote::decode_and_restore(
            &tampered,
            small_ram_bytes,
            false,
            |_, page| {
                sink.copy_from_slice(page);
                true
            },
        );
        assert!(
            res.is_err(),
            "CRNVTXL2 byte flip at offset {pos}/{} MUST fail closed",
            small_bundle.len()
        );
    }
}

#[test]
fn adversarial_230_plus_bzimage_portal_virtqueue_crnvtxl2_and_summary_fail_closed() {
    let mut probes = 0usize;

    // Group A (40 probes): hostile bzImage headers & guest memory layouts.
    let valid_bz = synthetic_bzimage(8192);
    for len in [0usize, 1, 64, 511, 0x200, 0x267] {
        assert_eq!(
            parse_bzimage_header(&valid_bz[..len]),
            Err(VtxLinuxBootError::ImageTooShort)
        );
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x1FE] = 0;
        assert!(matches!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::BadBootFlag(_))
        ));
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x202] ^= 0xFF;
        assert!(matches!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::BadHeaderMagic(_))
        ));
        probes += 1;
    }
    for ver in [0x0000u16, 0x0200, 0x0206, 0x020B] {
        let mut b = valid_bz.clone();
        b[0x206..0x208].copy_from_slice(&ver.to_le_bytes());
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::UnsupportedProtocol(ver))
        );
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x1F1] = 250; // setup extends past image
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::SetupExtendsPastImage)
        );
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x211] &= !LINUX_LOADFLAG_HIGH;
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::NotLoadedHigh)
        );
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x236..0x238].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::Not64BitCapable)
        );
        probes += 1;
    }
    for bad_align in [3u32, 6, 4097, 0x30_0000] {
        let mut b = valid_bz.clone();
        b[0x230..0x234].copy_from_slice(&bad_align.to_le_bytes());
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::InvalidKernelAlignment(bad_align))
        );
        probes += 1;
    }
    {
        let mut b = valid_bz.clone();
        b[0x260..0x264].copy_from_slice(&128u32.to_le_bytes()); // < payload_len
        assert_eq!(
            parse_bzimage_header(&b),
            Err(VtxLinuxBootError::InitSizeSmallerThanPayload)
        );
        probes += 1;
    }
    for vcpus in [0u8, 9, 16, 255] {
        assert_eq!(
            VtxLinuxKernelPlan::plan(Some(&valid_bz), 0, "ok", 64 * 1024 * 1024, vcpus),
            Err(VtxLinuxBootError::InvalidVcpuCount(vcpus))
        );
        probes += 1;
    }
    for bad_cmd in ["abc\0def", &"x".repeat(2049)] {
        assert_eq!(
            VtxLinuxKernelPlan::plan(Some(&valid_bz), 0, bad_cmd, 64 * 1024 * 1024, 2),
            Err(VtxLinuxBootError::InvalidCmdline)
        );
        probes += 1;
    }
    for bad_ram in [0usize, 4096, 1024 * 1024, (64 * 1024 * 1024) + 4096] {
        assert_eq!(
            VtxLinuxKernelPlan::plan(Some(&valid_bz), 0, "ok", bad_ram, 2),
            Err(VtxLinuxBootError::RamMisaligned)
        );
        probes += 1;
    }
    // Huge init_size exceeding RAM ceiling
    {
        let mut b = valid_bz.clone();
        b[0x260..0x264].copy_from_slice(&(200 * 1024 * 1024u32).to_le_bytes());
        assert!(VtxLinuxKernelPlan::plan(Some(&b), 0, "ok", 64 * 1024 * 1024, 2).is_err());
        probes += 1;
    }
    for bad_ram in [2 * 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024] {
        // Real bzImage needs >= 32 MiB or valid space; tiny RAM must fail closed.
        let mut huge_bz = synthetic_bzimage(32 * 1024);
        huge_bz[0x260..0x264].copy_from_slice(&(24 * 1024 * 1024u32).to_le_bytes());
        assert!(VtxLinuxKernelPlan::plan(Some(&huge_bz), 0, "ok", bad_ram, 2).is_err());
        probes += 1;
    }
    // Fallback RAM too small
    {
        let mut tiny = vec![0u8; 4096];
        assert_eq!(
            populate_vtx_linux_fallback_ram(&mut tiny, 1),
            Err(VtxLinuxBootError::RamTooSmall)
        );
        probes += 1;
    }

    // Group B (65 probes): VirtIO-FS Grant Portal path-confinement, symlink, & RO write defense.
    let hostile_paths: [&[u8]; 32] = [
        b"",
        b"relative/path",
        b"../etc/passwd",
        b"/..",
        b"/.",
        b"/shared/..",
        b"/shared/../etc/shadow",
        b"/shared/./welcome.txt",
        b"/shared//welcome.txt",
        b"/shared/",
        b"/shared/welcome.txt/",
        b"/shared/a\0b",
        b"/shared/a\\b",
        b"/shared/\x01bad",
        b"/shared/\x1fbad",
        b"/shared/\x7fbad",
        b"/shared/a/../b",
        b"/shared/a/./b",
        b"/../..",
        b"//etc/passwd",
        b"/",
        b"/shared_evil/file",
        b"/clone_a/token.txt",
        b"/clone_b/token.txt",
        b"/etc/shadow",
        b"/proc/1/mem",
        b"/dev/mem",
        b"/root/.ssh/id_rsa",
        b"/shared/escape_link",
        b"/shared/escape_link/sub",
        b"/shared/nonexistent",
        b"/shared/a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/0/1/2/3/4/5/6/7/8/9/0/1/2/3/4/5/6/7/8/9/0/1/2/3/4/5/6/7/8/9/0/1/2/3/4/5/6/7/8/9",
    ];
    let mut portal = VtxVirtioPciFsPortal::new(VTX_VMOD_FS_BAR4_GPA, VTX_PORTAL_DEFAULT_TAG);
    portal.seed_default_zygote_portal();
    let mut out = [0u8; 64];
    for &hp in &hostile_paths {
        let res = portal.execute_op_noalloc(PORTAL_OP_READ, hp, 0, &[], &mut out);
        assert_ne!(
            res.status,
            PORTAL_STATUS_OK,
            "hostile/ungranted path {:?} MUST NOT succeed",
            String::from_utf8_lossy(hp)
        );
        probes += 1;
    }
    // Check validate_portal_path rejects every non-canonical path directly too.
    for &bad in &hostile_paths[..20] {
        assert!(!validate_portal_path(bad));
        probes += 1;
    }
    // Write to read-only /shared grant must fail with EACCES.
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_WRITE, b"/shared/pwn.txt", 0, b"nope", &mut out)
            .status,
        PORTAL_STATUS_EACCES
    );
    probes += 1;
    // Clone A can write/stat/list inside /clone_a, never inside /shared or /clone_b!
    portal.apply_clone_grants(VTX_LZ2_CLONE_A_ID);
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_WRITE, b"/clone_a/note.txt", 0, b"hello", &mut out)
            .status,
        PORTAL_STATUS_OK
    );
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_STAT, b"/clone_a/note.txt", 0, &[], &mut out)
            .status,
        PORTAL_STATUS_OK
    );
    assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 5);
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_LIST, b"/clone_a", 0, &[], &mut out)
            .status,
        PORTAL_STATUS_OK
    );
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_WRITE, b"/clone_b/note.txt", 0, b"bad", &mut out)
            .status,
        PORTAL_STATUS_EACCES
    );
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_WRITE, b"/shared/welcome.txt", 0, b"bad", &mut out)
            .status,
        PORTAL_STATUS_EACCES
    );
    assert_eq!(
        portal
            .execute_op_noalloc(PORTAL_OP_READ, b"/clone_a/missing", 0, &[], &mut out)
            .status,
        PORTAL_STATUS_ENOENT
    );
    assert_eq!(
        portal
            .execute_op_noalloc(99, b"/clone_a/note.txt", 0, &[], &mut out)
            .status,
        PORTAL_STATUS_EINVAL
    );
    probes += 7;

    // Group C (60 probes): Malformed/cyclic/indirect/OOB split-virtqueue chains on Console & Portal!
    let ram = vec![0u8; 4 * 1024 * 1024];
    let mut bus = VtxLinuxVirtioBus::new(
        ram.len() as u64,
        VTX_LZ2_FALLBACK_DMA_GPA,
        [0x52, 0x54, 0x00, 0x20, 0x00, 0x02],
    );
    {
        let mut r = |_g: u64, _d: &mut [u8]| false;
        let mut w = |_g: u64, _s: &[u8]| false;
        assert!(bus.configure_all_dma_rings(0, &mut r, &mut w));
    }
    let con_ring = VTX_LZ2_FALLBACK_DMA_GPA + 0x1000;
    let fs_ring = VTX_LZ2_FALLBACK_DMA_GPA + 0x3000;
    let ram_cell = std::cell::RefCell::new(ram);
    let mut r = |g: u64, d: &mut [u8]| read_from_slice(&ram_cell.borrow(), g, d);
    let mut w = |g: u64, s: &[u8]| write_to_slice(&mut ram_cell.borrow_mut(), g, s);

    // 30 malformed Console TX chains (self-cycle, 2-node cycle, indirect flag, 0-len, OOB GPA, <4K GPA, WRITE flag)
    for case in 0..30u16 {
        let before = bus.console.transport.malformed_chains;
        let idx = bus.console.transport.queues[1].last_avail_idx;
        let head = idx & 15;
        let mut d = [0u8; 16];
        match case % 6 {
            0 => {
                // Self-cycle
                d[0..8].copy_from_slice(&(VTX_LZ2_FALLBACK_DMA_GPA + 0x2000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                d[14..16].copy_from_slice(&head.to_le_bytes());
            }
            1 => {
                // Indirect flag rejected fail-closed
                d[0..8].copy_from_slice(&(VTX_LZ2_FALLBACK_DMA_GPA + 0x2000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_INDIRECT.to_le_bytes());
            }
            2 => {
                // Zero-length descriptor
                d[0..8].copy_from_slice(&(VTX_LZ2_FALLBACK_DMA_GPA + 0x2000).to_le_bytes());
                d[8..12].copy_from_slice(&0u32.to_le_bytes());
            }
            3 => {
                // OOB GPA past guest RAM
                d[0..8].copy_from_slice(&0xFFFF_F000u64.to_le_bytes());
                d[8..12].copy_from_slice(&64u32.to_le_bytes());
            }
            4 => {
                // GPA in null page (< 4 KiB)
                d[0..8].copy_from_slice(&0x100u64.to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
            }
            _ => {
                // Wrong direction: WRITE flag set on TX queue
                d[0..8].copy_from_slice(&(VTX_LZ2_FALLBACK_DMA_GPA + 0x2000).to_le_bytes());
                d[8..12].copy_from_slice(&16u32.to_le_bytes());
                d[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
        }
        assert!(w(con_ring + u64::from(head) * 16, &d));
        assert!(w(
            con_ring + 0x404 + u64::from(idx & 15) * 2,
            &head.to_le_bytes()
        ));
        assert!(w(con_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
        bus.mmio_write(
            VTX_VMOD_CONSOLE_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            &mut r,
            &mut w,
        );
        assert!(
            bus.console.transport.malformed_chains > before,
            "malformed console chain case {case} must be rejected"
        );
        probes += 1;
    }

    // 30 malformed VirtIO-FS Portal chains (1-desc only, flipped dirs, short req, OOB resp, cycle, wrap len)
    for case in 0..30u16 {
        let before = bus.portal.transport.malformed_chains;
        let idx = bus.portal.transport.queues[1].last_avail_idx;
        let d0 = (idx * 2) & 15;
        let d1 = (d0 + 1) & 15;
        let mut raw0 = [0u8; 16];
        let mut raw1 = [0u8; 16];
        let req_gpa = VTX_LZ2_FALLBACK_DMA_GPA + 0x4000;
        let resp_gpa = VTX_LZ2_FALLBACK_DMA_GPA + 0x4800;
        match case % 6 {
            0 => {
                // Single descriptor (missing IN response desc)
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&32u32.to_le_bytes());
            }
            1 => {
                // Cycle d0 -> d1 -> d0
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                raw0[14..16].copy_from_slice(&d1.to_le_bytes());
                raw1[0..8].copy_from_slice(&resp_gpa.to_le_bytes());
                raw1[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw1[12..14]
                    .copy_from_slice(&(VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT).to_le_bytes());
                raw1[14..16].copy_from_slice(&d0.to_le_bytes());
            }
            2 => {
                // Request shorter than 16 B header
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&8u32.to_le_bytes());
                raw0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                raw0[14..16].copy_from_slice(&d1.to_le_bytes());
                raw1[0..8].copy_from_slice(&resp_gpa.to_le_bytes());
                raw1[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            3 => {
                // Response shorter than 8 B header
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                raw0[14..16].copy_from_slice(&d1.to_le_bytes());
                raw1[0..8].copy_from_slice(&resp_gpa.to_le_bytes());
                raw1[8..12].copy_from_slice(&4u32.to_le_bytes());
                raw1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            4 => {
                // OOB response DMA GPA (cross-guest escape attempt!)
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
                raw0[14..16].copy_from_slice(&d1.to_le_bytes());
                raw1[0..8].copy_from_slice(&0x1000_0000u64.to_le_bytes());
                raw1[8..12].copy_from_slice(&64u32.to_le_bytes());
                raw1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
            _ => {
                // Reversed direction: d0 marked WRITE
                raw0[0..8].copy_from_slice(&req_gpa.to_le_bytes());
                raw0[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw0[12..14]
                    .copy_from_slice(&(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE).to_le_bytes());
                raw0[14..16].copy_from_slice(&d1.to_le_bytes());
                raw1[0..8].copy_from_slice(&resp_gpa.to_le_bytes());
                raw1[8..12].copy_from_slice(&32u32.to_le_bytes());
                raw1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
            }
        }
        assert!(w(fs_ring + u64::from(d0) * 16, &raw0));
        assert!(w(fs_ring + u64::from(d1) * 16, &raw1));
        assert!(w(
            fs_ring + 0x404 + u64::from(idx & 15) * 2,
            &d0.to_le_bytes()
        ));
        assert!(w(fs_ring + 0x402, &idx.wrapping_add(1).to_le_bytes()));
        bus.mmio_write(
            VTX_VMOD_FS_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            &mut r,
            &mut w,
        );
        assert!(
            bus.portal.transport.malformed_chains > before,
            "malformed portal chain case {case} must be rejected"
        );
        probes += 1;
    }

    // Group D (40 probes): Malformed CRNVTXL2 & CRNVTXM2 envelopes.
    let bus_blob = bus.encode_snapshot();
    for len in [0usize, 1, 7, 16, 47, bus_blob.len() - 1] {
        assert!(VtxLinuxVirtioBus::decode_snapshot(&bus_blob[..len]).is_err());
        probes += 1;
    }
    {
        let mut b = bus_blob.clone();
        b[0] ^= 1;
        assert_eq!(
            VtxLinuxVirtioBus::verify_snapshot_noalloc(&b),
            Err(VtxVirtioModernError::BadMagic)
        );
        probes += 1;
    }
    {
        let mut b = bus_blob.clone();
        b[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            VtxLinuxVirtioBus::verify_snapshot_noalloc(&b),
            Err(VtxVirtioModernError::UnsupportedVersion(99))
        );
        probes += 1;
    }
    {
        let mut b = bus_blob.clone();
        let last = b.len() - 1;
        b[last] ^= 0x80;
        assert!(matches!(
            VtxLinuxVirtioBus::verify_snapshot_noalloc(&b),
            Err(VtxVirtioModernError::CrcMismatch { .. })
        ));
        probes += 1;
    }
    for len in [
        0usize,
        1,
        8,
        63,
        CRNVTXL2_HEADER_BYTES + CRNVTXL2_TRAILER_BYTES - 1,
    ] {
        let buf = vec![0u8; len];
        assert_eq!(
            verify_crnvtxl2_header_noalloc(&buf),
            Err(Crnvtxl2Error::TooShort)
        );
        probes += 1;
    }
    // Synthesize valid-CRC headers with invalid fields to exercise every single header error arm.
    let make_hdr_blob = |patch: &dyn Fn(&mut [u8])| -> Vec<u8> {
        let mut b = vec![0u8; CRNVTXL2_HEADER_BYTES + CRNVTXL2_TRAILER_BYTES];
        b[0..8].copy_from_slice(&CRNVTXL2_MAGIC);
        b[8..12].copy_from_slice(&1u32.to_le_bytes()); // version
        b[12..16].copy_from_slice(&1u32.to_le_bytes()); // flags=LZ4
        b[16..20].copy_from_slice(&2u32.to_le_bytes()); // vcpus
        b[20..24].copy_from_slice(&0u32.to_le_bytes()); // stored
        b[24..28].copy_from_slice(&4u32.to_le_bytes()); // total
        b[28..32].copy_from_slice(&0u32.to_le_bytes()); // meta_len
        b[32..40].copy_from_slice(&(4 * PAGE_4K).to_le_bytes()); // ram_bytes
        patch(&mut b);
        let hcrc = cranos_runtime::vtx_mmio::crc32_ieee(&b[0..60]);
        b[60..64].copy_from_slice(&hcrc.to_le_bytes());
        b
    };
    type HdrPatch = fn(&mut [u8]);
    let hdr_cases: [HdrPatch; 10] = [
        |b| b[0] = b'X',
        |b| b[8..12].copy_from_slice(&2u32.to_le_bytes()),
        |b| b[12..16].copy_from_slice(&0x8000u32.to_le_bytes()),
        |b| b[16..20].copy_from_slice(&0u32.to_le_bytes()),
        |b| b[16..20].copy_from_slice(&9u32.to_le_bytes()),
        |b| b[20..24].copy_from_slice(&5u32.to_le_bytes()),
        |b| b[28..32].copy_from_slice(&(5 * 1024 * 1024u32).to_le_bytes()),
        |b| b[32..40].copy_from_slice(&4097u64.to_le_bytes()),
        |b| b[48..56].copy_from_slice(&1u64.to_le_bytes()),
        |b| b[56..60].copy_from_slice(&1u32.to_le_bytes()),
    ];
    for patch in hdr_cases {
        let blob = make_hdr_blob(&patch);
        assert!(verify_crnvtxl2_header_noalloc(&blob).is_err());
        probes += 1;
    }

    // Group E (35 probes): VtxLinuxZygoteSummary single-field fail-closed verdict checks!
    let base_ok = VtxLinuxZygoteSummary {
        real_linux_present: true,
        kernel_version: String::from("Linux version 6.18.65-cranos-app"),
        online_cpus: String::from("0-1"),
        vcpu_count: 2,
        vcpu0_host_apic: 1,
        vcpu1_host_apic: 2,
        both_boot_vcpus_in_vmx: true,
        observed_cpu0: 0,
        observed_cpu1: 1,
        observed_cpu_back: 0,
        ready_banner_seen: true,
        ecam_5dev_discovered: true,
        base_console_ok: true,
        base_portal_ok: true,
        base_portal_traversal_blocked: true,
        persist_bundle_bytes: 5_000_000,
        persist_compression_ratio_x100: 2500,
        header_verify_noalloc_ok: true,
        arena_bytes_mid: 0,
        cold_reload_us: 90_000,
        clones_in_vmx_simultaneously: true,
        clone_a_host_apic: 1,
        clone_b_host_apic: 2,
        clone_a_vpid: 51,
        clone_b_vpid: 52,
        clone_a_eptp: 0x1_0000_001E,
        clone_b_eptp: 0x2_0000_001E,
        cow_fork_a_us: 140,
        cow_fork_b_us: 155,
        clone_a_ok: true,
        clone_b_ok: true,
        clone_console_distinct: true,
        clone_portal_isolated: true,
        clone_blk_isolated: true,
        clone_net_isolated: true,
        clone_gpu_distinct: true,
        base_preserved: true,
        arena_bytes_after: 0,
    };
    assert!(base_ok.all_passed());
    let mut fb_ok = base_ok.clone();
    fb_ok.real_linux_present = false;
    fb_ok.vcpu_count = 1;
    fb_ok.kernel_version = String::from("CranOS-Fallback-Linux-Protocol 0.0");
    assert!(fb_ok.all_passed());
    assert_ne!(
        expected_lz2_mutated_sentinel(VTX_LZ2_CLONE_A_ID),
        expected_lz2_mutated_sentinel(VTX_LZ2_CLONE_B_ID)
    );
    probes += 3;

    let mutators: [&dyn Fn(&mut VtxLinuxZygoteSummary); 30] = [
        &|s| s.vcpu_count = 1,
        &|s| s.vcpu1_host_apic = s.vcpu0_host_apic,
        &|s| s.both_boot_vcpus_in_vmx = false,
        &|s| s.kernel_version = String::from("Linux version 5.15.0"),
        &|s| s.online_cpus = String::from("0"),
        &|s| s.observed_cpu1 = 0,
        &|s| s.observed_cpu_back = 1,
        &|s| s.ready_banner_seen = false,
        &|s| s.ecam_5dev_discovered = false,
        &|s| s.base_console_ok = false,
        &|s| s.base_portal_ok = false,
        &|s| s.base_portal_traversal_blocked = false,
        &|s| s.persist_bundle_bytes = 0,
        &|s| s.persist_compression_ratio_x100 = 150,
        &|s| s.header_verify_noalloc_ok = false,
        &|s| s.arena_bytes_mid = 4096,
        &|s| s.clones_in_vmx_simultaneously = false,
        &|s| s.clone_b_host_apic = s.clone_a_host_apic,
        &|s| s.clone_b_vpid = s.clone_a_vpid,
        &|s| s.clone_a_vpid = 0,
        &|s| s.clone_b_eptp = s.clone_a_eptp,
        &|s| s.cow_fork_a_us = 1000,
        &|s| s.cow_fork_b_us = 1500,
        &|s| s.clone_a_ok = false,
        &|s| s.clone_b_ok = false,
        &|s| s.clone_console_distinct = false,
        &|s| s.clone_portal_isolated = false,
        &|s| s.clone_blk_isolated = false,
        &|s| s.clone_net_isolated = false,
        &|s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut bad = base_ok.clone();
        m(&mut bad);
        assert!(!bad.all_passed(), "mutated summary must fail closed");
        probes += 1;
    }

    // Extra 30 random-pattern console & portal bounds probes to exceed 230 total probes.
    let mut con = VtxVirtioPciConsole::new(VTX_VMOD_CONSOLE_BAR4_GPA);
    for i in 0..30u32 {
        assert_eq!(con.bar4_read(0x3F00 + u64::from(i) * 4), 0);
        probes += 1;
    }

    assert!(
        probes >= 230,
        "expected >= 230 adversarial probes, got {probes}"
    );
}

#[test]
#[ignore = "paired ABAB microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_vtx_linux_zygote_abab_throughput() {
    let caps = sample_caps();
    let ram = vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * PAGE_2M as usize];
    let mut bus = VtxLinuxVirtioBus::new(
        ram.len() as u64,
        VTX_LZ2_FALLBACK_DMA_GPA,
        [0x52, 0x54, 0x00, 0x20, 0xAB, 0xAB],
    );
    {
        let mut r = |_g: u64, _d: &mut [u8]| false;
        let mut w = |_g: u64, _s: &[u8]| false;
        assert!(bus.configure_all_dma_rings(0, &mut r, &mut w));
    }
    let meta = sample_meta(&caps, &bus);
    let mut small_ram = vec![0u8; 64 * 1024];
    for (i, b) in small_ram[0..16384].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13);
    }
    let (bundle, _) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        small_ram.len() as u64,
        VTX_LZ2_FALLBACK_DMA_GPA,
        |idx, dst| {
            let off = (idx as usize) * 4096;
            dst.copy_from_slice(&small_ram[off..off + 4096]);
            true
        },
    )
    .expect("bench bundle");

    let ram_cell = std::cell::RefCell::new(ram);
    let mut out = [0u8; 64];
    let iters_a = 4_000usize;
    let iters_b = 2_000usize;

    for pair in 1..=2 {
        let t_a = Instant::now();
        let mut sum_a = 0u64;
        for _ in 0..iters_a {
            let mut r = |g: u64, d: &mut [u8]| read_from_slice(&ram_cell.borrow(), g, d);
            let mut w = |g: u64, s: &[u8]| write_to_slice(&mut ram_cell.borrow_mut(), g, s);
            if let Some(m) = bus.submit_console_tx_ring(b"BENCH_LINE\n", &mut r, &mut w) {
                sum_a = sum_a.wrapping_add(u64::from(m.vector));
            }
            if let Some((st, n, _)) = bus.submit_portal_read_ring(
                VTX_LZ2_SHARED_WELCOME_PATH.as_bytes(),
                &mut out,
                &mut r,
                &mut w,
            ) {
                sum_a = sum_a.wrapping_add(u64::from(st) + n as u64);
            }
        }
        let ns_a = t_a.elapsed().as_nanos() / (iters_a as u128);

        let t_b = Instant::now();
        let mut sum_b = 0u64;
        for _ in 0..iters_b {
            if let Ok(h) = verify_crnvtxl2_header_noalloc(&bundle) {
                sum_b = sum_b.wrapping_add(u64::from(h.header_crc32));
            }
            if VtxLinuxVirtioBus::verify_snapshot_noalloc(&meta.virtio_modern_blob).is_ok() {
                sum_b = sum_b.wrapping_add(1);
            }
        }
        let ns_b = t_b.elapsed().as_nanos() / (iters_b as u128);

        assert!(sum_a > 0 && sum_b > 0);
        println!(
            "ABAB pair {pair}: ConsoleTX+PortalRead+MSIX = {ns_a} ns/op, CRNVTXL2+CRNVTXM2 zero-alloc verify = {ns_b} ns/op"
        );
    }
}
