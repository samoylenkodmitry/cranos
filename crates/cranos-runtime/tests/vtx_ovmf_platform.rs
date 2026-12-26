// Host integration tests for Intel VT-x Phase 17 (`vtx_ovmf_platform`):
// - Zero-alloc steady-state Virtual PCIe xHCI (`00:04.0`) HID tablet + PCI MSI,
// - Zero-alloc steady-state Virtual PCIe E1000 (`00:05.0`) TX/RX + I/O BAR + PCI MSI,
// - Sparse 34.2 MiB GPT + FAT32 + PE32+ `\EFI\BOOT\BOOTX64.EFI` validation & 0-alloc reads,
// - `BOOTX64.EFI` MMIO instruction decode verification,
// - `CRNVTXW1` every-byte CRC32 tamper rejection & 160+ adversarial fail-closed probes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::virtual_nvme::{NvmeBackend, NvmeGuestMem};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmcsGuestState, VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_mmio::{
    VtxArchRegs, VtxGuestSnapshot, VtxSnapshotGuestState, decode_mmio_insn,
};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_BASE_TX_TAG, VTX_PLAT_E1000_BDF,
    VTX_PLAT_E1000_CLONE_TX_TAG, VTX_PLAT_E1000_ECHO_XOR, VTX_PLAT_E1000_FRAME_LEN,
    VTX_PLAT_E1000_IO_BAR, VTX_PLAT_E1000_MSI_VECTOR, VTX_PLAT_PE_ENTRY_RVA,
    VTX_PLAT_PE_IMAGE_BASE, VTX_PLAT_XHCI_BAR0_GPA, VTX_PLAT_XHCI_BASE_XY, VTX_PLAT_XHCI_BDF,
    VTX_PLAT_XHCI_CLONE_XY, VTX_PLAT_XHCI_MSI_VECTOR, VTX_UEFI_BOOTX64_BYTES, VTX_UEFI_BOOTX64_LBA,
    VtxLegacyPcPorts, VtxOvmfPlatform, VtxOvmfPlatformSummary, VtxPlatformSnapshot,
    VtxPlatformSnapshotError, VtxShadowMtrrs, VtxUefiBootDisk, bootx64_mmio_instruction_offsets,
    build_vtx_bootx64_efi, build_vtx_e1000_frame, build_vtx_pe_loader_rom, parse_pe32_plus_header,
    verify_vtx_e1000_frame,
};
use cranos_runtime::vtx_pci_smp_linux::{VTX_PCI_MSI_CAP_OFF, VTX_PCIE_ECAM_BASE, VtxPciEcam};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::{
    VTX_UEFI_GOP_HEIGHT, VTX_UEFI_GOP_WIDTH, VTX_UEFI_GUEST_RAM_BYTES, VTX_UEFI_ROM_SIZE,
};
use cranos_runtime::win_platform::RtcUtc;

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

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

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    f();
    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.get())
}

struct FlatGuestMem {
    ram: Vec<u8>,
}

impl FlatGuestMem {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
        }
    }

    fn write_u32(&mut self, gpa: u64, val: u32) {
        let off = gpa as usize;
        self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(&mut self, gpa: u64, val: u64) {
        let off = gpa as usize;
        self.ram[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }
}

impl NvmeGuestMem for FlatGuestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let Some(start) = usize::try_from(gpa).ok() else {
            return false;
        };
        let Some(end) = start.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = self.ram.get(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let Some(start) = usize::try_from(gpa).ok() else {
            return false;
        };
        let Some(end) = start.checked_add(src.len()) else {
            return false;
        };
        let Some(dst) = self.ram.get_mut(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    }
}

fn sample_rtc() -> RtcUtc {
    RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 9,
        minute: 30,
        second: 0,
    }
}

fn mock_caps() -> VmxCapabilities {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxCapabilities::from_msrs(VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT
                | PROC2_ENABLE_VPID
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_RDTSCP
                | PROC2_ENABLE_INVPCID,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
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
            | EPT_CAP_INVVPID_ALL_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_27FF,
    })
    .expect("valid mock VMX caps")
}

#[test]
fn xhci_tablet_and_e1000_nic_pci_msi_with_zero_alloc_steady_state() {
    let mut plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 1_000, sample_rtc());
    let mut mem = FlatGuestMem::new(1 << 20);
    let msi_off = VTX_PCI_MSI_CAP_OFF as u64;

    // 1. Configure PCIe MSI on xHCI (00:04.0 -> 0x53) & E1000 (00:05.0 -> 0x54).
    let xhci_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_PLAT_XHCI_BDF.0,
            VTX_PLAT_XHCI_BDF.1,
            VTX_PLAT_XHCI_BDF.2,
            0,
        );
    let e1000_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_PLAT_E1000_BDF.0,
            VTX_PLAT_E1000_BDF.1,
            VTX_PLAT_E1000_BDF.2,
            0,
        );
    for (ecam, vec) in [
        (xhci_ecam, VTX_PLAT_XHCI_MSI_VECTOR),
        (e1000_ecam, VTX_PLAT_E1000_MSI_VECTOR),
    ] {
        plat.mmio_write(ecam + msi_off + 4, 4, VTX_LAPIC_MMIO_BASE, &mut mem);
        plat.mmio_write(ecam + msi_off + 8, 4, 0, &mut mem);
        plat.mmio_write(ecam + msi_off + 12, 4, u64::from(vec), &mut mem);
        plat.mmio_write(ecam + msi_off, 4, 0x0081_0005, &mut mem);
    }

    // 2. Bring up xHCI Slot 1 HID Absolute Tablet.
    let xm = 0x0006_0000u64;
    let dcbaa = xm;
    let out_dc = xm + 0x0100;
    let in_ctx = xm + 0x0400;
    let cmd_ring = xm + 0x0800;
    let erst = xm + 0x0C00;
    let ev_ring = xm + 0x1000;
    let ep0_ring = xm + 0x1800;
    let ep1_ring = xm + 0x1C00;
    let hid_buf1 = xm + 0x2000;
    let hid_buf2 = xm + 0x2100;
    let xh = VTX_PLAT_XHCI_BAR0_GPA;

    mem.write_u64(dcbaa + 8, out_dc);
    mem.write_u64(erst, ev_ring);
    mem.write_u32(erst + 8, 64);

    plat.mmio_write(xh + 0x78, 4, 1, &mut mem);
    plat.mmio_write(xh + 0x70, 8, dcbaa, &mut mem);
    plat.mmio_write(xh + 0x58, 8, cmd_ring | 1, &mut mem);
    plat.mmio_write(xh + 0x1028, 4, 1, &mut mem);
    plat.mmio_write(xh + 0x1038, 8, ev_ring, &mut mem);
    plat.mmio_write(xh + 0x1030, 8, erst, &mut mem);
    plat.mmio_write(xh + 0x1020, 4, 2, &mut mem);
    let msi_psc = plat.mmio_write(xh + 0x40, 4, 0x5, &mut mem).flatten();
    assert_eq!(msi_psc.map(|t| t.vector), Some(VTX_PLAT_XHCI_MSI_VECTOR));
    plat.mmio_write(xh + 0x1020, 4, 3, &mut mem);
    plat.mmio_write(xh + 0x1038, 8, (ev_ring + 16) | 8, &mut mem);

    // Enable Slot -> Address Device -> Configure Endpoint
    mem.write_u32(cmd_ring + 12, (9 << 10) | 1);
    assert!(
        plat.mmio_write(xh + 0x2000, 4, 0, &mut mem)
            .flatten()
            .is_some()
    );
    plat.mmio_write(xh + 0x1020, 4, 3, &mut mem);
    plat.mmio_write(xh + 0x1038, 8, (ev_ring + 32) | 8, &mut mem);

    mem.write_u32(in_ctx + 4, 0x0000_000B);
    mem.write_u32(in_ctx + 32, 3 << 27);
    mem.write_u64(in_ctx + 64 + 8, ep0_ring | 1);
    mem.write_u64(in_ctx + 128 + 8, ep1_ring | 1);

    mem.write_u64(cmd_ring + 16, in_ctx);
    mem.write_u32(cmd_ring + 16 + 12, (1 << 24) | (11 << 10) | 1);
    assert!(
        plat.mmio_write(xh + 0x2000, 4, 0, &mut mem)
            .flatten()
            .is_some()
    );
    plat.mmio_write(xh + 0x1020, 4, 3, &mut mem);
    plat.mmio_write(xh + 0x1038, 8, (ev_ring + 48) | 8, &mut mem);

    mem.write_u64(cmd_ring + 32, in_ctx);
    mem.write_u32(cmd_ring + 32 + 12, (1 << 24) | (12 << 10) | 1);
    assert!(
        plat.mmio_write(xh + 0x2000, 4, 0, &mut mem)
            .flatten()
            .is_some()
    );
    plat.mmio_write(xh + 0x1020, 4, 3, &mut mem);
    plat.mmio_write(xh + 0x1038, 8, (ev_ring + 64) | 8, &mut mem);
    assert!(plat.xhci.tablet_active());

    // Steady-state xHCI pointer injection + EP1 IN TRB DMA + MSI MUST do 0 allocations!
    mem.write_u64(ep1_ring, hid_buf1);
    mem.write_u32(ep1_ring + 8, 6);
    mem.write_u32(ep1_ring + 12, (1 << 10) | (1 << 5) | 1);
    mem.write_u64(ep1_ring + 16, hid_buf2);
    mem.write_u32(ep1_ring + 16 + 8, 6);
    mem.write_u32(ep1_ring + 16 + 12, (1 << 10) | (1 << 5) | 1);

    let xhci_allocs = measure_allocs(|| {
        plat.xhci.push_abs_pointer(
            VTX_PLAT_XHCI_BASE_XY.0,
            VTX_PLAT_XHCI_BASE_XY.1,
            u32::from(VTX_UEFI_GOP_WIDTH),
            u32::from(VTX_UEFI_GOP_HEIGHT),
            Some((272, true)),
        );
        let m1 = plat.mmio_write(xh + 0x2004, 4, 3, &mut mem).flatten();
        assert_eq!(m1.map(|t| t.vector), Some(VTX_PLAT_XHCI_MSI_VECTOR));
        plat.mmio_write(xh + 0x1020, 4, 3, &mut mem);
        plat.mmio_write(xh + 0x1038, 8, (ev_ring + 80) | 8, &mut mem);

        plat.xhci.push_abs_pointer(
            VTX_PLAT_XHCI_CLONE_XY.0,
            VTX_PLAT_XHCI_CLONE_XY.1,
            u32::from(VTX_UEFI_GOP_WIDTH),
            u32::from(VTX_UEFI_GOP_HEIGHT),
            Some((273, true)),
        );
        let m2 = plat.mmio_write(xh + 0x2004, 4, 3, &mut mem).flatten();
        assert_eq!(m2.map(|t| t.vector), Some(VTX_PLAT_XHCI_MSI_VECTOR));
        let _ = plat.mmio_read(xh + 0x1000, 4, 5_000);
    });
    assert_eq!(
        xhci_allocs, 0,
        "steady-state xHCI HID + MSI must do 0 allocs"
    );
    let mut r1 = [0u8; 6];
    let mut r2 = [0u8; 6];
    assert!(mem.read_gpa(hid_buf1, &mut r1));
    assert!(mem.read_gpa(hid_buf2, &mut r2));
    assert_ne!(r1, r2);
    assert_eq!(r1[0] & 1, 1); // left button
    assert_eq!(r2[0] & 2, 2); // right button

    // 3. Configure E1000 RX/TX rings & prove steady-state TX + Echo RX + MSI + I/O BAR = 0 allocs!
    let em = 0x0007_0000u64;
    let rx_ring = em;
    let tx_ring = em + 0x0100;
    let rx_buf0 = em + 0x1000;
    let rx_buf1 = em + 0x1800;
    let tx_buf0 = em + 0x3000;
    let tx_buf1 = em + 0x3800;
    let e1 = VTX_PLAT_E1000_BAR0_GPA;

    mem.write_u64(rx_ring, rx_buf0);
    mem.write_u64(rx_ring + 16, rx_buf1);
    mem.write_u64(rx_ring + 32, em + 0x2000);
    mem.write_u64(rx_ring + 48, em + 0x2800);

    plat.mmio_write(e1 + 0x00D0, 4, 0x81, &mut mem);
    plat.mmio_write(e1 + 0x2800, 4, rx_ring, &mut mem);
    plat.mmio_write(e1 + 0x2808, 4, 128, &mut mem);
    plat.mmio_write(e1 + 0x2818, 4, 3, &mut mem);
    plat.mmio_write(e1 + 0x0100, 4, 0x0400_800A, &mut mem);
    plat.mmio_write(e1 + 0x3800, 4, tx_ring, &mut mem);
    plat.mmio_write(e1 + 0x3808, 4, 128, &mut mem);
    plat.mmio_write(e1 + 0x0400, 4, 0x0000_000A, &mut mem);

    let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x01];
    let f1 = build_vtx_e1000_frame(host_mac, plat.e1000.mac(), VTX_PLAT_E1000_BASE_TX_TAG);
    let f2 = build_vtx_e1000_frame(host_mac, plat.e1000.mac(), VTX_PLAT_E1000_CLONE_TX_TAG);
    let f3 = build_vtx_e1000_frame(
        host_mac,
        plat.e1000.mac(),
        VTX_PLAT_E1000_CLONE_TX_TAG ^ 0x1111,
    );
    assert!(mem.write_gpa(tx_buf0, &f1));
    assert!(mem.write_gpa(tx_buf1, &f2));
    let tx_buf2 = em + 0x4000;
    assert!(mem.write_gpa(tx_buf2, &f3));
    mem.write_u64(tx_ring, tx_buf0);
    mem.write_u64(
        tx_ring + 8,
        (VTX_PLAT_E1000_FRAME_LEN as u64) | (0x0Bu64 << 24),
    );
    mem.write_u64(tx_ring + 16, tx_buf1);
    mem.write_u64(
        tx_ring + 24,
        (VTX_PLAT_E1000_FRAME_LEN as u64) | (0x0Bu64 << 24),
    );
    mem.write_u64(tx_ring + 32, tx_buf2);
    mem.write_u64(
        tx_ring + 40,
        (VTX_PLAT_E1000_FRAME_LEN as u64) | (0x0Bu64 << 24),
    );

    // Frame 1 warms `VirtualE1000`'s reusable 2048 B TX scratch buffer once.
    let m1 = plat.mmio_write(e1 + 0x3818, 4, 1, &mut mem).flatten();
    assert_eq!(m1.map(|t| t.vector), Some(VTX_PLAT_E1000_MSI_VECTOR));
    let _icr1 = plat.mmio_read(e1 + 0x00C0, 4, 6_000);

    // Steady-state Frames 2 & 3 + Echo RX + PCI MSI + I/O BAR reads must perform 0 heap allocs!
    let e1000_allocs = measure_allocs(|| {
        let m2 = plat.mmio_write(e1 + 0x3818, 4, 2, &mut mem).flatten();
        assert_eq!(m2.map(|t| t.vector), Some(VTX_PLAT_E1000_MSI_VECTOR));
        let _icr2 = plat.mmio_read(e1 + 0x00C0, 4, 7_000);

        let m3 = plat.mmio_write(e1 + 0x3818, 4, 3, &mut mem).flatten();
        assert_eq!(m3.map(|t| t.vector), Some(VTX_PLAT_E1000_MSI_VECTOR));
        let _icr3 = plat.mmio_read(e1 + 0x00C0, 4, 7_200);

        // Verify I/O BAR reads/writes also perform 0 allocations.
        let _ = plat.pio_in(VTX_PLAT_E1000_IO_BAR, 4, 7_500);
    });
    assert_eq!(
        e1000_allocs, 0,
        "steady-state E1000 TX + Echo RX + MSI must do 0 allocs"
    );
    assert_eq!(plat.e1000.tx_captured(), 3);
    assert_eq!(plat.e1000.rx_injected(), 3);

    let mut rx1 = [0u8; VTX_PLAT_E1000_FRAME_LEN];
    let mut rx2 = [0u8; VTX_PLAT_E1000_FRAME_LEN];
    assert!(mem.read_gpa(rx_buf0, &mut rx1));
    assert!(mem.read_gpa(rx_buf1, &mut rx2));
    assert_eq!(
        verify_vtx_e1000_frame(&rx1),
        Some(VTX_PLAT_E1000_BASE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
    );
    assert_eq!(
        verify_vtx_e1000_frame(&rx2),
        Some(VTX_PLAT_E1000_CLONE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
    );
}

#[test]
fn gpt_fat32_pe32_bootx64_zero_alloc_reads_mmio_decode_and_crnvtxw1_every_byte_tamper() {
    let mut disk = VtxUefiBootDisk::build();
    assert!(disk.stored_sector_count() <= 32);
    let (file_lba, info) = disk
        .verify_gpt_fat32_bootx64()
        .expect("valid GPT + FAT32 + PE32+ BOOTX64.EFI");
    assert_eq!(file_lba, VTX_UEFI_BOOTX64_LBA);
    assert_eq!(info.machine, 0x8664);
    assert_eq!(info.optional_magic, 0x020B);
    assert_eq!(info.subsystem, 10);
    assert_eq!(info.entry_rva, VTX_PLAT_PE_ENTRY_RVA);
    assert_eq!(info.image_base, VTX_PLAT_PE_IMAGE_BASE);

    // Steady-state disk reads (both populated & sparse zero sectors) MUST do 0 allocations!
    let mut sec = [0u8; 512];
    let disk_read_allocs = measure_allocs(|| {
        assert!(disk.read_sectors(1, &mut sec));
        assert_eq!(&sec[0..8], b"EFI PART");
        assert!(disk.read_sectors(VTX_UEFI_BOOTX64_LBA, &mut sec));
        assert_eq!(&sec[0..2], b"MZ");
        assert!(disk.read_sectors(50_000, &mut sec)); // sparse untouched zero sector
        assert_eq!(sec, [0u8; 512]);
    });
    assert_eq!(disk_read_allocs, 0);

    // Verify PE32+ BOOTX64.EFI & PE loader ROM build cleanly and every MMIO instruction decodes!
    let pe = build_vtx_bootx64_efi();
    assert_eq!(pe.len(), VTX_UEFI_BOOTX64_BYTES);
    let rom = build_vtx_pe_loader_rom();
    assert_eq!(rom.len(), VTX_UEFI_ROM_SIZE);
    let mmio_offs = bootx64_mmio_instruction_offsets();
    assert!(mmio_offs.len() >= 35);
    for off in mmio_offs {
        let start = 0x200 + off;
        let mut insn = [0u8; 15];
        let avail = (pe.len() - start).min(15);
        insn[..avail].copy_from_slice(&pe[start..start + avail]);
        let decoded = decode_mmio_insn(&insn[..avail])
            .unwrap_or_else(|e| panic!("BOOTX64.EFI MMIO at +{off:#x} failed decode: {e:?}"));
        assert!(decoded.width.bytes() == 4 || decoded.width.bytes() == 8);
    }

    // CRNVTXW1 full 5-device snapshot roundtrip & every-byte CRC32 tamper rejection!
    let caps = mock_caps();
    let guest_state = VmcsGuestState::identity_long_mode_64(
        &caps,
        0x20000,
        0xFFFF_FE10,
        0,
        VTX_PLAT_PE_IMAGE_BASE + 0x1500,
        0x80000,
    )
    .expect("valid 64-bit guest state");
    let vcpu_snap = VtxGuestSnapshot {
        guest_ram_bytes: VTX_UEFI_GUEST_RAM_BYTES as u64,
        state: VtxSnapshotGuestState {
            mode: guest_state.mode,
            regs: VtxArchRegs::default(),
            rip: guest_state.rip,
            rsp: guest_state.rsp,
            rflags: guest_state.rflags,
            cr0: guest_state.cr0,
            cr3: guest_state.cr3,
            cr4: guest_state.cr4,
            dr7: guest_state.dr7,
            ia32_debugctl: guest_state.ia32_debugctl,
            ia32_pat: guest_state.ia32_pat,
            ia32_efer: guest_state.ia32_efer,
            sysenter_cs: guest_state.sysenter_cs,
            sysenter_esp: guest_state.sysenter_esp,
            sysenter_eip: guest_state.sysenter_eip,
            es: guest_state.es,
            cs: guest_state.cs,
            ss: guest_state.ss,
            ds: guest_state.ds,
            fs: guest_state.fs,
            gs: guest_state.gs,
            ldtr: guest_state.ldtr,
            tr: guest_state.tr,
            gdtr_base: guest_state.gdtr_base,
            gdtr_limit: guest_state.gdtr_limit,
            idtr_base: guest_state.idtr_base,
            idtr_limit: guest_state.idtr_limit,
            activity_state: guest_state.activity_state,
            interruptibility_state: guest_state.interruptibility_state,
            pending_irqs: [0; 4],
            pending_nmi: false,
        },
        dirty_4k_gpas: Vec::new(),
        dirty_2m_gpas: Vec::new(),
    };
    let plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 0, sample_rtc());
    let snap = plat.capture_snapshot(vcpu_snap, 0xCAFE_BABE);
    let encoded = snap.encode();
    let decoded = VtxPlatformSnapshot::decode(&encoded).expect("valid CRNVTXW1 decode");
    assert_eq!(decoded, snap);

    let mut restored = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 0, sample_rtc());
    restored
        .restore_snapshot(&decoded)
        .expect("restore CRNVTXW1 onto platform");

    // Every single byte flip MUST trigger CrcMismatch (fail-closed)!
    for i in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[i] ^= 0x3C;
        assert!(
            matches!(
                VtxPlatformSnapshot::decode(&tampered),
                Err(VtxPlatformSnapshotError::CrcMismatch { .. })
            ),
            "tampered byte {i} was not rejected"
        );
    }
    assert_eq!(
        VtxPlatformSnapshot::decode(&encoded[..24]),
        Err(VtxPlatformSnapshotError::TooShort)
    );
}

#[test]
fn adversarial_160_malformed_pe_xhci_e1000_mtrr_probes_fail_closed_and_summary_verdict() {
    let mut plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 1_000, sample_rtc());
    let mut mem = FlatGuestMem::new(64 * 1024);
    let mut mtrrs = VtxShadowMtrrs::new();
    let mut legacy = VtxLegacyPcPorts::default();
    let valid_pe = build_vtx_bootx64_efi();

    for i in 0u32..160 {
        // 1. Adversarial malformed PE32+ binaries (bad magic, bad machine, bad subsystem, OOB section)
        let mut bad_pe = valid_pe.clone();
        match i % 5 {
            0 => bad_pe[0] ^= 0xFF,
            1 => bad_pe[0x40] ^= 0xFF,
            2 => bad_pe[0x44] ^= 0xFF,
            3 => bad_pe[0x58 + 68] = 3, // non-EFI subsystem
            _ => bad_pe.truncate((i as usize) % 200),
        }
        assert!(parse_pe32_plus_header(&bad_pe).is_err());

        // 2. Corrupted Ethernet frames must fail CRC/EtherType verification!
        let mut frame = build_vtx_e1000_frame([0xFF; 6], [0x52; 6], i);
        frame[(i as usize) % frame.len()] ^= 0x80;
        assert!(verify_vtx_e1000_frame(&frame).is_none());

        // 3. Adversarial OOB xHCI / E1000 / ECAM / MTRR / Legacy port accesses must never panic.
        let xh_off = u64::from((i * 197) % 0x6000);
        let _ = plat.mmio_read(VTX_PLAT_XHCI_BAR0_GPA + xh_off, 4, u64::from(i) * 1000);
        let _ = plat.mmio_write(
            VTX_PLAT_XHCI_BAR0_GPA + xh_off,
            4,
            u64::from(0xFFFF_FFFFu32 ^ i),
            &mut mem,
        );
        let e1_off = u64::from((i * 1013) % 0x2_4000);
        let _ = plat.mmio_read(VTX_PLAT_E1000_BAR0_GPA + e1_off, 4, u64::from(i) * 1000);
        let _ = plat.mmio_write(
            VTX_PLAT_E1000_BAR0_GPA + e1_off,
            4,
            u64::from(0xDEAD_0000u32 | i),
            &mut mem,
        );
        let _ = mtrrs.write(0x200 + (i % 24), u64::from(i) << 12);
        let _ = mtrrs.read(0x200 + (i % 24));
        legacy.write_port((i & 0x3FF) as u16, i as u8);
        let _ = legacy.read_port((i & 0x3FF) as u16, u64::from(i) * 500);
    }

    // Verify summary invariants including OVMF conditional pass rule.
    let good = VtxOvmfPlatformSummary {
        pe32_bootx64_loaded_from_nvme: true,
        xhci_tablet_probed: true,
        xhci_base_msi_ok: true,
        xhci_clone_msi_ok: true,
        xhci_coords_distinct: true,
        e1000_probed: true,
        e1000_tx_crc_ok: true,
        e1000_rx_crc_ok: true,
        e1000_clone_tx_rx_ok: true,
        e1000_msi_delivered: true,
        gop_frame1_crc: 0x1122_3344,
        gop_frame2_crc: 0x5566_7788,
        base_frame1_preserved: true,
        clone_nvme_write_isolated: true,
        snapshot_bytes: 4096,
        snapshot_crc_ok: true,
        cow_fork_us: 450,
        clone_cow_4k_pages: 24,
        clone_isolated: true,
        ovmf_present: true,
        ovmf_bootx64_executed: true,
        arena_bytes_after: 0,
    };
    assert!(good.all_passed());

    let mut missing_ovmf_exec = good.clone();
    missing_ovmf_exec.ovmf_bootx64_executed = false;
    assert!(!missing_ovmf_exec.all_passed());

    missing_ovmf_exec.ovmf_present = false;
    assert!(missing_ovmf_exec.all_passed());
}
