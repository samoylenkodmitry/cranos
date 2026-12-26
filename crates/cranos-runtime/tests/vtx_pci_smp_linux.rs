use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_pci_smp_linux::{
    IOAPIC_IDX_ID, IOAPIC_IDX_REDTBL_BASE, IOAPIC_IDX_VER, IOAPIC_REG_IOREGSEL, IOAPIC_REG_IOWIN,
    PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, VIRTIO_DEVICE_ID_BALLOON, VTX_ACPI_RSDP_GPA, VTX_BALLOON_GSI,
    VTX_BALLOON_MMIO_GPA, VTX_BALLOON_QUEUE_DEFLATE, VTX_BALLOON_QUEUE_INFLATE,
    VTX_IOAPIC_MMIO_BASE, VTX_PCI_MSI_CAP_OFF, VTX_PCI_MSIX_CAP_OFF, VTX_PCIE_ECAM_BASE,
    VTX_PSB_BANNER, VtxAcpiTables, VtxPciEcam, VtxPciSmpBalloonSummary, VtxVirtioBalloon,
    VtxVirtioBalloonSnapshot, VtxVirtioBalloonSnapshotError, VtxVirtualIoapic,
    build_vtx_pci_smp_init_elf, build_vtx_pci_smp_initramfs, verify_vtx_acpi_tables,
};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_ID, REG_INTERRUPT_ACK, REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW, REG_QUEUE_NUM, REG_QUEUE_READY, REG_QUEUE_SEL,
    REG_STATUS, REG_VERSION, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    f();
    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn ioapic_24pin_routing_pcie_ecam_bar_msi_msix_and_acpi_20_tables_with_zero_alloc_hotpath() {
    // 1. Virtual IOAPIC: ID/VER/24-pin routing, edge/level/mask/EOI, direct SMP delivery (0 alloc).
    let mut ioapic = VtxVirtualIoapic::new(3);
    assert!(VtxVirtualIoapic::contains_gpa(VTX_IOAPIC_MMIO_BASE));
    assert!(!VtxVirtualIoapic::contains_gpa(
        VTX_IOAPIC_MMIO_BASE + PAGE_4K
    ));

    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_ID);
    assert_eq!(ioapic.mmio_read(IOAPIC_REG_IOWIN), 3 << 24);
    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_VER);
    assert_eq!(ioapic.mmio_read(IOAPIC_REG_IOWIN), (23 << 16) | 0x11);

    // Program Pin 5 -> Edge-triggered Fixed vector 0x55 to APIC 1.
    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 5 * 2);
    ioapic.mmio_write(IOAPIC_REG_IOWIN, 0x0000_0055);
    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 5 * 2 + 1);
    ioapic.mmio_write(IOAPIC_REG_IOWIN, 1 << 24);

    // Program Pin 11 -> Level-triggered Fixed vector 0x5B to APIC 0.
    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 11 * 2);
    ioapic.mmio_write(IOAPIC_REG_IOWIN, (1 << 15) | 0x5B);
    ioapic.mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 11 * 2 + 1);
    ioapic.mmio_write(IOAPIC_REG_IOWIN, 0);

    let mut smp = VtxSmpGuest::new(2).unwrap();
    let ioapic_allocs = measure_allocs(|| {
        assert!(ioapic.deliver_to_smp(5, true, &mut smp));
        assert!(!ioapic.deliver_to_smp(5, true, &mut smp)); // edge already high
        assert!(!ioapic.deliver_to_smp(5, false, &mut smp));
        assert_eq!(smp.pop_pending_irq(1), Some(0x55));

        // Level-triggered pin sets remote_irr until EOI; re-triggers if still high!
        assert!(ioapic.deliver_to_smp(11, true, &mut smp));
        assert!(!ioapic.deliver_to_smp(11, true, &mut smp)); // blocked by remote_irr
        assert_eq!(smp.pop_pending_irq(0), Some(0x5B));
        let retrigger = ioapic.eoi(0x5B);
        assert!(retrigger.is_some());
        ioapic.deliver_to_smp(11, false, &mut smp);
        assert!(ioapic.eoi(0x5B).is_none());
    });
    assert_eq!(ioapic_allocs, 0, "IOAPIC routing + EOI must do 0 allocs");
    assert_eq!(ioapic.deliveries(), 3);

    // Masked pin 23 must never fire.
    assert!(ioapic.set_irq_line(23, true).is_none());

    // 2. Virtual PCIe ECAM: Host Bridge 00:00.0, BAR sizing, MSI & MSI-X capabilities (0 alloc).
    let mut ecam = VtxPciEcam::new_default();
    assert!(ecam.contains_gpa(VTX_PCIE_ECAM_BASE));
    let ecam_allocs = measure_allocs(|| {
        // Host Bridge 00:00.0 vendor=0x8086, device=0x29C0.
        assert_eq!(
            ecam.mmio_read(VtxPciEcam::ecam_offset(0, 0, 0, 0x00), 4),
            0x29C0_8086
        );
        // Unpopulated slot returns all 1s.
        assert_eq!(
            ecam.mmio_read(VtxPciEcam::ecam_offset(0, 7, 0, 0x00), 4),
            0xFFFF_FFFF
        );
        // Modern VirtIO-PCI endpoint 00:01.0: BAR0 sizing (64 KiB -> 0xFFFF_0000).
        let bar0_off = VtxPciEcam::ecam_offset(0, 1, 0, 0x10);
        ecam.mmio_write(bar0_off, 4, 0xFFFF_FFFF);
        assert_eq!(ecam.mmio_read(bar0_off, 4), 0xFFFF_0000);
        ecam.mmio_write(bar0_off, 4, 0xC210_0000);
        assert_eq!(ecam.mmio_read(bar0_off, 4), 0xC210_0000);

        // Walk capability chain: 0x34 -> MSI (0x50, id=0x05) -> MSI-X (0x70, id=0x11) -> 0.
        assert_eq!(
            ecam.mmio_read(VtxPciEcam::ecam_offset(0, 1, 0, 0x34), 1),
            VTX_PCI_MSI_CAP_OFF as u32
        );
        let msi_hdr = ecam.mmio_read(
            VtxPciEcam::ecam_offset(0, 1, 0, VTX_PCI_MSI_CAP_OFF as u16),
            4,
        );
        assert_eq!(msi_hdr & 0xFF, u32::from(PCI_CAP_ID_MSI));
        assert_eq!((msi_hdr >> 8) & 0xFF, VTX_PCI_MSIX_CAP_OFF as u32);

        // Program MSI targeting APIC 1 vector 0x68 and enable MSI!
        ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 4) as u16),
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (1 << 12),
        );
        ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 12) as u16),
            2,
            0x0068,
        );
        ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 2) as u16),
            2,
            0x0081,
        );
        let msi = ecam.find_func(0, 1, 0).unwrap().msi_target().unwrap();
        assert_eq!(msi.dest_apic_id, 1);
        assert_eq!(msi.vector, 0x68);

        // Enable MSI-X (bit 15) on 00:01.0 and verify 4 table entries.
        let msix_hdr = ecam.mmio_read(
            VtxPciEcam::ecam_offset(0, 1, 0, VTX_PCI_MSIX_CAP_OFF as u16),
            4,
        );
        assert_eq!(msix_hdr & 0xFF, u32::from(PCI_CAP_ID_MSIX));
        ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSIX_CAP_OFF + 2) as u16),
            2,
            0x8003,
        );
        let msix = ecam.find_func(0, 1, 0).unwrap().msix_state().unwrap();
        assert!(msix.enabled);
        assert!(!msix.function_masked);
        assert_eq!(msix.table_entries, 4);
    });
    assert_eq!(ecam_allocs, 0, "PCIe ECAM hot path must do 0 allocs");

    // 3. ACPI 2.0 RSDP/XSDT/FADT/MADT/MCFG placement & full checksum verification + tamper reject.
    let acpi = VtxAcpiTables::build(2, VTX_PCIE_ECAM_BASE).expect("ACPI 2.0 build");
    let mut ram = vec![0u8; 2 * 1024 * 1024];
    assert!(acpi.write_to_guest(|gpa, src| {
        let off = gpa as usize;
        ram[off..off + src.len()].copy_from_slice(src);
        true
    }));
    let info = verify_vtx_acpi_tables(|gpa, dst| {
        let off = gpa as usize;
        dst.copy_from_slice(&ram[off..off + dst.len()]);
        true
    })
    .expect("ACPI 2.0 tables valid");
    assert_eq!(info.vcpu_count, 2);
    assert_eq!(info.lapic_addr, VTX_LAPIC_MMIO_BASE as u32);
    assert_eq!(info.ioapic_addr, VTX_IOAPIC_MMIO_BASE as u32);
    assert_eq!(info.ecam_base, VTX_PCIE_ECAM_BASE);
    assert!(info.fadt_hw_reduced);
    assert_eq!(info.iso_count, 2);

    // Flipping a byte in RSDP breaks checksum validation fail-closed.
    ram[VTX_ACPI_RSDP_GPA as usize + 10] ^= 0x01;
    assert!(
        verify_vtx_acpi_tables(|gpa, dst| {
            let off = gpa as usize;
            dst.copy_from_slice(&ram[off..off + dst.len()]);
            true
        })
        .is_none()
    );
}

fn setup_balloon_queue(
    balloon: &mut VtxVirtioBalloon,
    q_idx: u32,
    desc: u64,
    avail: u64,
    used: u64,
) {
    balloon.mmio_write(REG_QUEUE_SEL, 4, q_idx);
    balloon.mmio_write(REG_QUEUE_NUM, 4, 16);
    balloon.mmio_write(REG_QUEUE_DESC_LOW, 4, desc as u32);
    balloon.mmio_write(REG_QUEUE_DRIVER_LOW, 4, avail as u32);
    balloon.mmio_write(REG_QUEUE_DEVICE_LOW, 4, used as u32);
    balloon.mmio_write(REG_QUEUE_READY, 4, 1);
}

#[test]
fn virtio_balloon_zero_alloc_inflate_reclaim_deflate_crnvtxb1_tamper_and_initramfs() {
    let ram_bytes = 32 * PAGE_2M; // 64 MiB
    let protected_low = 16 * PAGE_2M; // pin low 32 MiB
    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        ram_bytes,
        protected_low,
    );
    assert_eq!(balloon.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(
        balloon.mmio_read(REG_VERSION, 4),
        VIRTIO_MMIO_VERSION_MODERN
    );
    assert_eq!(
        balloon.mmio_read(REG_DEVICE_ID, 4),
        VIRTIO_DEVICE_ID_BALLOON
    );

    balloon.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_DRIVER_OK);
    setup_balloon_queue(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        0x1000,
        0x2000,
        0x3000,
    );
    setup_balloon_queue(
        &mut balloon,
        VTX_BALLOON_QUEUE_DEFLATE,
        0x4000,
        0x5000,
        0x6000,
    );
    balloon.set_target_pages(1024);
    assert_eq!(balloon.mmio_read(REG_CONFIG_BASE, 4), 1024);
    balloon.mmio_write(REG_INTERRUPT_ACK, 4, 3);

    // Stage 2 MiB worth of PFNs (512 PFNs covering chunk #16 -> GPA 32..34 MiB) + 1 partial PFN
    // in chunk #17 in guest scratch RAM.
    let mut scratch = vec![0u8; 64 * 1024];
    let pfn_gpa = 0x8000u64;
    let start_pfn = (16 * PAGE_2M / PAGE_4K) as u32;
    for i in 0u32..513 {
        let off = pfn_gpa as usize + (i as usize) * 4;
        scratch[off..off + 4].copy_from_slice(&(start_pfn + i).to_le_bytes());
    }
    let write_desc =
        |mem: &mut [u8], base: u64, idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
            let off = base as usize + usize::from(idx) * 16;
            mem[off..off + 8].copy_from_slice(&addr.to_le_bytes());
            mem[off + 8..off + 12].copy_from_slice(&len.to_le_bytes());
            mem[off + 12..off + 14].copy_from_slice(&flags.to_le_bytes());
            mem[off + 14..off + 16].copy_from_slice(&next.to_le_bytes());
        };
    write_desc(&mut scratch, 0x1000, 0, pfn_gpa, 513 * 4, 0, 0);
    scratch[0x2002..0x2004].copy_from_slice(&1u16.to_le_bytes());
    scratch[0x2004..0x2006].copy_from_slice(&0u16.to_le_bytes());

    let scratch = RefCell::new(scratch);
    let mut unmapped_4k = 0u32;
    let mut reclaimed_2m = 0u32;
    let mut remapped_4k = 0u32;
    let mut restored_2m = 0u32;

    // Steady-state inflate MUST perform ZERO heap allocations!
    let inflate_allocs = measure_allocs(|| {
        let res = balloon.process_inflate_queue(
            |g, d| {
                let s = scratch.borrow();
                let off = g as usize;
                if off + d.len() > s.len() {
                    return false;
                }
                d.copy_from_slice(&s[off..off + d.len()]);
                true
            },
            |g, src| {
                let mut s = scratch.borrow_mut();
                let off = g as usize;
                if off + src.len() > s.len() {
                    return false;
                }
                s[off..off + src.len()].copy_from_slice(src);
                true
            },
            |_| unmapped_4k += 1,
            |_| reclaimed_2m += 1,
        );
        assert_eq!(res.descriptors_processed, 1);
        assert_eq!(res.pages_changed, 513);
        assert_eq!(res.chunks_2m_changed, 1);
        assert_eq!(res.rejected_pfns, 0);
        assert!(res.irq_level);
    });
    assert_eq!(
        inflate_allocs, 0,
        "balloon inflate hot path must do 0 allocs"
    );
    assert_eq!(unmapped_4k, 513);
    assert_eq!(reclaimed_2m, 1);
    assert!(balloon.is_chunk_reclaimed(16));
    assert!(!balloon.is_chunk_reclaimed(17));
    assert!(balloon.is_pfn_inflated(start_pfn + 512));
    assert_eq!(balloon.actual_pages(), 513);

    // CRNVTXB1 snapshot round-trip + every-byte tamper rejection!
    let snap = balloon.capture_snapshot();
    let blob = snap.encode();
    let dec = VtxVirtioBalloonSnapshot::decode(&blob).expect("CRNVTXB1 decode");
    assert_eq!(dec, snap);
    let mut restored_dev = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        ram_bytes,
        protected_low,
    );
    restored_dev
        .restore_snapshot(&dec)
        .expect("restore CRNVTXB1");
    assert_eq!(restored_dev, balloon);
    for idx in 0..blob.len() {
        let mut bad = blob.clone();
        bad[idx] ^= 0x01;
        assert!(
            VtxVirtioBalloonSnapshot::decode(&bad).is_err(),
            "CRNVTXB1 flip at {idx} not rejected"
        );
    }
    assert_eq!(
        VtxVirtioBalloonSnapshot::decode(&blob[..8]),
        Err(VtxVirtioBalloonSnapshotError::TooShort)
    );

    // Deflate all 513 PFNs with ZERO heap allocations!
    {
        let mut s = scratch.borrow_mut();
        write_desc(&mut s, 0x4000, 0, pfn_gpa, 513 * 4, 0, 0);
        s[0x5002..0x5004].copy_from_slice(&1u16.to_le_bytes());
        s[0x5004..0x5006].copy_from_slice(&0u16.to_le_bytes());
    }

    let deflate_allocs = measure_allocs(|| {
        let res = balloon.process_deflate_queue(
            |g, d| {
                let s = scratch.borrow();
                let off = g as usize;
                if off + d.len() > s.len() {
                    return false;
                }
                d.copy_from_slice(&s[off..off + d.len()]);
                true
            },
            |g, src| {
                let mut s = scratch.borrow_mut();
                let off = g as usize;
                if off + src.len() > s.len() {
                    return false;
                }
                s[off..off + src.len()].copy_from_slice(src);
                true
            },
            |_| remapped_4k += 1,
            |_| restored_2m += 1,
        );
        assert_eq!(res.descriptors_processed, 1);
        assert_eq!(res.pages_changed, 513);
        assert_eq!(res.chunks_2m_changed, 1);
    });
    assert_eq!(
        deflate_allocs, 0,
        "balloon deflate hot path must do 0 allocs"
    );
    assert_eq!(remapped_4k, 513);
    assert_eq!(restored_2m, 1);
    assert!(!balloon.is_chunk_reclaimed(16));
    assert_eq!(balloon.actual_pages(), 0);

    // Verify Ring-3 Linux 2-vCPU SMP ELF + CPIO initramfs.
    let elf = build_vtx_pci_smp_init_elf();
    assert_eq!(&elf[0..4], b"\x7FELF");
    assert!(
        elf.windows(VTX_PSB_BANNER.len())
            .any(|w| w == VTX_PSB_BANNER.as_bytes())
    );
    let cpio = build_vtx_pci_smp_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
}

#[test]
fn adversarial_balloon_probes_rejected_and_summary_verdict_enforced() {
    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        32 * PAGE_2M,
        16 * PAGE_2M,
    );
    balloon.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_DRIVER_OK);
    setup_balloon_queue(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        0x1000,
        0x2000,
        0x3000,
    );

    let mem = RefCell::new(vec![0u8; 32 * 1024]);
    let mut avail = 0u16;
    let write_desc = |buf: &mut [u8], idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
        let off = 0x1000 + usize::from(idx) * 16;
        buf[off..off + 8].copy_from_slice(&addr.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&len.to_le_bytes());
        buf[off + 12..off + 14].copy_from_slice(&flags.to_le_bytes());
        buf[off + 14..off + 16].copy_from_slice(&next.to_le_bytes());
    };

    // 132 adversarial chains: cyclic, indirect, write-flagged, unaligned length, OOB, protected PFNs.
    for case in 0u32..132 {
        {
            let mut m = mem.borrow_mut();
            match case % 6 {
                0 => write_desc(&mut m, 0, 0x4000, 4, VIRTQ_DESC_F_NEXT, 0), // self-cycle
                1 => write_desc(&mut m, 0, 0x4000, 4, VIRTQ_DESC_F_INDIRECT, 0), // indirect
                2 => write_desc(&mut m, 0, 0x4000, 4, VIRTQ_DESC_F_WRITE, 0), // wrong dir
                3 => write_desc(&mut m, 0, 0x4000, 6, 0, 0),                 // non-multiple of 4
                4 => write_desc(&mut m, 0, 0x9999_0000, 4, 0, 0),            // OOB GPA
                _ => {
                    // Valid descriptor containing protected-low PFN (0) + OOB PFN (u32::MAX)!
                    m[0x4000..0x4004].copy_from_slice(&0u32.to_le_bytes());
                    m[0x4004..0x4008].copy_from_slice(&u32::MAX.to_le_bytes());
                    write_desc(&mut m, 0, 0x4000, 8, 0, 0);
                }
            }
            let slot = usize::from(avail % 16);
            m[0x2004 + slot * 2..0x2006 + slot * 2].copy_from_slice(&0u16.to_le_bytes());
            avail = avail.wrapping_add(1);
            m[0x2002..0x2004].copy_from_slice(&avail.to_le_bytes());
        }
        let _ = balloon.process_inflate_queue(
            |g, d| {
                let m = mem.borrow();
                let off = g as usize;
                if off + d.len() > m.len() {
                    return false;
                }
                d.copy_from_slice(&m[off..off + d.len()]);
                true
            },
            |g, s| {
                let mut m = mem.borrow_mut();
                let off = g as usize;
                if off + s.len() > m.len() {
                    return false;
                }
                m[off..off + s.len()].copy_from_slice(s);
                true
            },
            |_| panic!("protected/malformed PFN must never unmap"),
            |_| panic!("protected/malformed PFN must never reclaim"),
        );
    }
    assert_eq!(balloon.actual_pages(), 0);
    assert!(balloon.stats().malformed_chains >= 100);
    assert!(balloon.stats().rejected_pfns >= 44);

    // Summary verdict strictly checks every Phase 15 requirement.
    let good = VtxPciSmpBalloonSummary {
        vcpu0_host_apic: 1,
        vcpu1_host_apic: 2,
        both_in_vmx_simultaneously: true,
        online_cpus_text: String::from("0-1\n"),
        observed_cpu0: 0,
        observed_cpu1: 1,
        observed_cpu_back: 0,
        smp_banner_seen: true,
        acpi_verified: true,
        ioapic_verified: true,
        pcie_ecam_verified: true,
        balloon_mmio_probed: true,
        balloon_snapshot_crc_ok: true,
        reclaimed_pages: 4097,
        reclaimed_2m_chunks: 8,
        lazy_unmap_splits: 1,
        arena_bytes_before_inflate: 146 * 1024 * 1024,
        arena_bytes_after_inflate: 130 * 1024 * 1024,
        arena_bytes_after_deflate: 146 * 1024 * 1024,
        deflate_writeback_ok: true,
        arena_bytes_after: 0,
    };
    assert!(good.all_passed());

    let mut bad_cpu = good.clone();
    bad_cpu.observed_cpu1 = 0;
    assert!(!bad_cpu.all_passed());

    let mut bad_reclaim = good.clone();
    bad_reclaim.arena_bytes_after_inflate = bad_reclaim.arena_bytes_before_inflate;
    assert!(!bad_reclaim.all_passed());

    let mut leaked = good.clone();
    leaked.arena_bytes_after = 2 * 1024 * 1024;
    assert!(!leaked.all_passed());
}
