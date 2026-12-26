// Host integration tests for Intel VT-x Phase 16 (`vtx_uefi_ovmf`):
// - Zero-alloc steady-state QEMU `fw_cfg` (`0x510`/`0x511`/`0x514`/`0x518`),
// - CMOS/RTC (`0x70`/`0x71`) & 3.579545 MHz 24-bit ACPI PM Timer (`0x608`),
// - Virtual PCIe NVMe (`00:02.0`, Class `01:08:02`, BAR0 `0xD002_0000`, PCI MSI `0x05`),
// - Virtual PCIe Bochs VBE GOP (`00:03.0`, `1234:1111`, BAR0 LFB `0xC000_0000`),
// - Unrestricted-Guest 16-bit reset vector (`0xFFFF_FFF0`) VMCS & ROM MMIO decode validation,
// - `CRNVTXU1` every-byte CRC tamper rejection & 128+ adversarial fail-closed probes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, GuestMode,
    PROC2_ENABLE_EPT, PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID,
    PROC2_UNRESTRICTED_GUEST, VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_mmio::{
    VtxArchRegs, VtxGuestSnapshot, VtxSnapshotGuestState, crc32_ieee, decode_mmio_insn,
};
use cranos_runtime::vtx_pci_smp_linux::{VTX_PCI_MSI_CAP_OFF, VTX_PCIE_ECAM_BASE, VtxPciEcam};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::{
    FW_CFG_SEL_FILE_DIR, FW_CFG_SEL_FILE_FIRST, FW_CFG_SEL_ID, FW_CFG_SEL_NB_CPUS,
    FW_CFG_SEL_SIGNATURE, VBE_DISPI_ID5, VBE_ENABLE_LFB, VBE_REG_BPP, VBE_REG_ENABLE, VBE_REG_ID,
    VBE_REG_XRES, VBE_REG_YRES, VTX_ACPI_PM_TMR_PORT, VTX_CMOS_DATA_PORT, VTX_CMOS_INDEX_PORT,
    VTX_UEFI_BOCHS_BDF, VTX_UEFI_BOCHS_DEVICE_ID, VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE,
    VTX_UEFI_BOCHS_VENDOR_ID, VTX_UEFI_BOOT_LBA, VTX_UEFI_BOOT_SECTOR_MAGIC, VTX_UEFI_CLONE_LBA,
    VTX_UEFI_CLONE_SECTOR_MAGIC, VTX_UEFI_FW_CFG_DESC_GPA, VTX_UEFI_FW_CFG_E820_GPA,
    VTX_UEFI_GOP_BPP, VTX_UEFI_GOP_HEIGHT, VTX_UEFI_GOP_WIDTH, VTX_UEFI_GUEST_RAM_BYTES,
    VTX_UEFI_NVME_ACQ_GPA, VTX_UEFI_NVME_ASQ_GPA, VTX_UEFI_NVME_BAR0_GPA, VTX_UEFI_NVME_BDF,
    VTX_UEFI_NVME_CLASS_REV, VTX_UEFI_NVME_IDENT_GPA, VTX_UEFI_NVME_IOCQ1_GPA,
    VTX_UEFI_NVME_IOSQ1_GPA, VTX_UEFI_NVME_LBA2_GPA, VTX_UEFI_NVME_LBA4_GPA,
    VTX_UEFI_NVME_MSI_VECTOR, VTX_UEFI_NVME_VENDOR_ID, VTX_UEFI_RESET_CS_BASE,
    VTX_UEFI_RESET_CS_SEL, VTX_UEFI_RESET_RIP, VTX_UEFI_ROM_SIZE, VtxUefiPlatform,
    VtxUefiProbeSummary, VtxUefiSnapshot, VtxUefiSnapshotError, build_vtx_uefi_rom,
    uefi_reset_vector_guest_state, uefi_rom_mmio_instruction_offsets,
};
use cranos_runtime::win_platform::{
    FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, RtcUtc,
    VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT,
};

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

fn mock_intel_caps() -> VmxCapabilities {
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
    .expect("valid mock Intel VMX capabilities")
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
        hour: 8,
        minute: 15,
        second: 42,
    }
}

#[test]
fn fw_cfg_cmos_pm_timer_bochs_gop_and_nvme_msi_with_zero_alloc_hotpath() {
    let mut plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 1_000_000, sample_rtc());
    assert_eq!(plat.fw_cfg.file_count(), 4);
    assert_eq!(
        plat.fw_cfg.find_file_selector("etc/e820"),
        Some(FW_CFG_SEL_FILE_FIRST)
    );
    assert!(plat.fw_cfg.find_file_selector("etc/acpi/rsdp").is_some());
    assert!(plat.fw_cfg.find_file_selector("etc/acpi/tables").is_some());
    assert!(plat.fw_cfg.find_file_selector("etc/table-loader").is_some());

    let guest_ram = RefCell::new(FlatGuestMem::new(2 << 20));
    let mut lfb = vec![0u8; VTX_UEFI_BOCHS_LFB_SIZE];

    // 1. Verify fw_cfg signature, ID, NB_CPUS, FILE_DIR & DMA with ZERO allocations!
    let fw_allocs = measure_allocs(|| {
        let read_ram = |gpa: u64, dst: &mut [u8]| guest_ram.borrow().read_gpa(gpa, dst);
        let write_ram = |gpa: u64, src: &[u8]| guest_ram.borrow_mut().write_gpa(gpa, src);

        plat.pio_out(
            FW_CFG_SEL_PORT,
            u32::from(FW_CFG_SEL_SIGNATURE),
            &read_ram,
            &write_ram,
        );
        let mut sig = [0u8; 4];
        for b in &mut sig {
            *b = plat.pio_in(FW_CFG_DATA_PORT, 1, 1_000_000) as u8;
        }
        assert_eq!(&sig, b"QEMU");

        plat.pio_out(
            FW_CFG_SEL_PORT,
            u32::from(FW_CFG_SEL_ID),
            &read_ram,
            &write_ram,
        );
        let mut id = [0u8; 4];
        for b in &mut id {
            *b = plat.pio_in(FW_CFG_DATA_PORT, 1, 1_000_000) as u8;
        }
        assert_eq!(u32::from_le_bytes(id), 0x03);

        plat.pio_out(
            FW_CFG_SEL_PORT,
            u32::from(FW_CFG_SEL_NB_CPUS),
            &read_ram,
            &write_ram,
        );
        let c0 = plat.pio_in(FW_CFG_DATA_PORT, 1, 1_000_000) as u8;
        let c1 = plat.pio_in(FW_CFG_DATA_PORT, 1, 1_000_000) as u8;
        assert_eq!(u16::from_le_bytes([c0, c1]), 1);

        plat.pio_out(
            FW_CFG_SEL_PORT,
            u32::from(FW_CFG_SEL_FILE_DIR),
            &read_ram,
            &write_ram,
        );
        let mut cnt = [0u8; 4];
        for b in &mut cnt {
            *b = plat.pio_in(FW_CFG_DATA_PORT, 1, 1_000_000) as u8;
        }
        assert_eq!(u32::from_be_bytes(cnt), 4);

        assert_eq!(
            plat.pio_in(FW_CFG_DMA_HI_PORT, 4, 1_000_000),
            u32::from_le_bytes(*b"QEMU")
        );
        assert_eq!(
            plat.pio_in(FW_CFG_DMA_LO_PORT, 4, 1_000_000),
            u32::from_le_bytes(*b" CFG")
        );

        // Execute real fw_cfg DMA read of `etc/e820` (20 bytes -> VTX_UEFI_FW_CFG_E820_GPA).
        {
            let mut m = guest_ram.borrow_mut();
            let ctl = ((u32::from(FW_CFG_SEL_FILE_FIRST) << 16) | 0x0A).to_be();
            m.write_u32(VTX_UEFI_FW_CFG_DESC_GPA, ctl);
            m.write_u32(VTX_UEFI_FW_CFG_DESC_GPA + 4, 20u32.to_be());
            m.write_u64(
                VTX_UEFI_FW_CFG_DESC_GPA + 8,
                VTX_UEFI_FW_CFG_E820_GPA.to_be(),
            );
        }
        plat.pio_out(FW_CFG_DMA_HI_PORT, 0, &read_ram, &write_ram);
        plat.pio_out(
            FW_CFG_DMA_LO_PORT,
            (VTX_UEFI_FW_CFG_DESC_GPA as u32).swap_bytes(),
            &read_ram,
            &write_ram,
        );
    });
    assert_eq!(
        fw_allocs, 0,
        "fw_cfg steady-state I/O + DMA must do 0 allocs"
    );
    assert_eq!(plat.fw_cfg.dma_ops(), 1);
    {
        let m = guest_ram.borrow();
        let mut status = [0u8; 4];
        assert!(m.read_gpa(VTX_UEFI_FW_CFG_DESC_GPA, &mut status));
        assert_eq!(u32::from_be_bytes(status), 0);
        let mut e820 = [0u8; 20];
        assert!(m.read_gpa(VTX_UEFI_FW_CFG_E820_GPA, &mut e820));
        let e820_len = u64::from_le_bytes(e820[8..16].try_into().unwrap());
        assert_eq!(e820_len, VTX_UEFI_GUEST_RAM_BYTES as u64);
    }

    // 2. Verify CMOS/RTC & ACPI PM Timer with ZERO allocations!
    let cmos_pm_allocs = measure_allocs(|| {
        let no_r = |_: u64, _: &mut [u8]| false;
        let no_w = |_: u64, _: &[u8]| false;
        plat.pio_out(VTX_CMOS_INDEX_PORT, 0x0D, no_r, no_w);
        assert_eq!(plat.pio_in(VTX_CMOS_DATA_PORT, 1, 2_000_000), 0x80);
        plat.pio_out(VTX_CMOS_INDEX_PORT, 0x09, no_r, no_w);
        assert_eq!(plat.pio_in(VTX_CMOS_DATA_PORT, 1, 2_000_000), 0x26);
        plat.pio_out(VTX_CMOS_INDEX_PORT, 0x34, no_r, no_w);
        let m34 = plat.pio_in(VTX_CMOS_DATA_PORT, 1, 2_000_000);
        plat.pio_out(VTX_CMOS_INDEX_PORT, 0x35, no_r, no_w);
        let m35 = plat.pio_in(VTX_CMOS_DATA_PORT, 1, 2_000_000);
        assert_eq!(m34 | (m35 << 8), 256); // (32 MiB - 16 MiB) / 64 KiB

        let t0 = plat.pio_in(VTX_ACPI_PM_TMR_PORT, 4, 2_000_000);
        let t1 = plat.pio_in(VTX_ACPI_PM_TMR_PORT, 4, 3_000_000);
        assert!(t1 > t0);
        assert!((t1 - t0) >= 3579 && (t1 - t0) <= 3580); // 1 ms @ 3.579545 MHz
    });
    assert_eq!(cmos_pm_allocs, 0, "CMOS/RTC & PM timer must do 0 allocs");

    // 3. Verify Bochs VBE GOP programming + streaming LFB CRC32 with ZERO allocations!
    lfb[0..4].copy_from_slice(&0x001E_3A8Au32.to_le_bytes());
    lfb[4096..4100].copy_from_slice(&0x0025_63EBu32.to_le_bytes());
    let gop_allocs = measure_allocs(|| {
        let no_r = |_: u64, _: &mut [u8]| false;
        let no_w = |_: u64, _: &[u8]| false;
        plat.pio_out(VBE_DISPI_INDEX_PORT, u32::from(VBE_REG_ID), no_r, no_w);
        assert_eq!(
            plat.pio_in(VBE_DISPI_DATA_PORT, 2, 3_000_000),
            u32::from(VBE_DISPI_ID5)
        );
        for (reg, val) in [
            (VBE_REG_ENABLE, 0u16),
            (VBE_REG_XRES, VTX_UEFI_GOP_WIDTH),
            (VBE_REG_YRES, VTX_UEFI_GOP_HEIGHT),
            (VBE_REG_BPP, VTX_UEFI_GOP_BPP),
            (VBE_REG_ENABLE, VBE_ENABLE_LFB),
        ] {
            plat.pio_out(VBE_DISPI_INDEX_PORT, u32::from(reg), no_r, no_w);
            plat.pio_out(VBE_DISPI_DATA_PORT, u32::from(val), no_r, no_w);
        }
        assert!(plat.gop.is_lfb_enabled());
        let d = plat
            .gop
            .scan_lfb_digest(|gpa, dst| {
                let off = (gpa - VTX_UEFI_BOCHS_LFB_GPA) as usize;
                dst.copy_from_slice(&lfb[off..off + dst.len()]);
                true
            })
            .expect("valid GOP LFB digest");
        assert_eq!(d.width, VTX_UEFI_GOP_WIDTH);
        assert_eq!(d.height, VTX_UEFI_GOP_HEIGHT);
        assert_eq!(d.non_zero_pixels, 2);
        assert_ne!(d.crc32, 0);
    });
    assert_eq!(
        gop_allocs, 0,
        "Bochs GOP programming + LFB CRC must do 0 allocs"
    );

    // 4. Verify PCIe ECAM NVMe (`00:02.0`) & Bochs GOP (`00:03.0`) + NVMe Admin/I/O + MSI!
    let nvme_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
            0,
        );
    let bochs_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_BOCHS_BDF.0,
            VTX_UEFI_BOCHS_BDF.1,
            VTX_UEFI_BOCHS_BDF.2,
            0,
        );
    assert_eq!(
        plat.mmio_read(nvme_ecam, 4),
        Some(u32::from(VTX_UEFI_NVME_VENDOR_ID) | (0x0010u32 << 16))
    );
    assert_eq!(
        plat.mmio_read(nvme_ecam + 0x08, 4),
        Some(VTX_UEFI_NVME_CLASS_REV)
    );
    assert_eq!(
        plat.mmio_read(nvme_ecam + 0x10, 4),
        Some(VTX_UEFI_NVME_BAR0_GPA as u32)
    );
    assert_eq!(
        plat.mmio_read(bochs_ecam, 4),
        Some(u32::from(VTX_UEFI_BOCHS_VENDOR_ID) | (u32::from(VTX_UEFI_BOCHS_DEVICE_ID) << 16))
    );

    // Program NVMe PCI MSI -> LAPIC 0 vector 0x52.
    let mut mem = guest_ram.into_inner();
    let msi_off = VTX_PCI_MSI_CAP_OFF as u64;
    plat.mmio_write(
        nvme_ecam + msi_off + 4,
        4,
        VTX_LAPIC_MMIO_BASE as u32,
        &mut mem,
    );
    plat.mmio_write(nvme_ecam + msi_off + 8, 4, 0, &mut mem);
    plat.mmio_write(
        nvme_ecam + msi_off + 12,
        4,
        u32::from(VTX_UEFI_NVME_MSI_VECTOR),
        &mut mem,
    );
    plat.mmio_write(nvme_ecam + msi_off, 4, 0x0081_0005, &mut mem);

    // Enable NVMe controller and issue Identify + Create I/O CQ/SQ + Read LBA 2 (warms ScratchBuf).
    let nv = VTX_UEFI_NVME_BAR0_GPA;
    assert_eq!(plat.mmio_read(nv + 0x08, 4), Some(0x0001_0400));
    plat.mmio_write(nv + 0x24, 4, 0x000F_000F, &mut mem);
    plat.mmio_write(nv + 0x28, 4, VTX_UEFI_NVME_ASQ_GPA as u32, &mut mem);
    plat.mmio_write(nv + 0x30, 4, VTX_UEFI_NVME_ACQ_GPA as u32, &mut mem);
    plat.mmio_write(nv + 0x14, 4, 0x0046_0001, &mut mem);
    assert_eq!(plat.mmio_read(nv + 0x1C, 4), Some(1));

    // Admin Cmd 0: Identify Controller
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA, (1 << 16) | 0x06);
    mem.write_u64(VTX_UEFI_NVME_ASQ_GPA + 24, VTX_UEFI_NVME_IDENT_GPA);
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 40, 1);
    let msi0 = plat.mmio_write(nv + 0x1000, 4, 1, &mut mem).flatten();
    assert_eq!(msi0.map(|t| t.vector), Some(VTX_UEFI_NVME_MSI_VECTOR));
    plat.mmio_write(nv + 0x1004, 4, 1, &mut mem);

    // Admin Cmd 1 & 2: Create I/O CQ 1 & SQ 1
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 64, (2 << 16) | 0x05);
    mem.write_u64(VTX_UEFI_NVME_ASQ_GPA + 64 + 24, VTX_UEFI_NVME_IOCQ1_GPA);
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 64 + 40, (15 << 16) | 1);
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 64 + 44, 0x3);
    assert!(
        plat.mmio_write(nv + 0x1000, 4, 2, &mut mem)
            .flatten()
            .is_some()
    );
    plat.mmio_write(nv + 0x1004, 4, 2, &mut mem);

    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 128, (3 << 16) | 0x01);
    mem.write_u64(VTX_UEFI_NVME_ASQ_GPA + 128 + 24, VTX_UEFI_NVME_IOSQ1_GPA);
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 128 + 40, (15 << 16) | 1);
    mem.write_u32(VTX_UEFI_NVME_ASQ_GPA + 128 + 44, (1 << 16) | 1);
    assert!(
        plat.mmio_write(nv + 0x1000, 4, 3, &mut mem)
            .flatten()
            .is_some()
    );
    plat.mmio_write(nv + 0x1004, 4, 3, &mut mem);

    // Warmup I/O Read LBA 2
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA, (10 << 16) | 0x02);
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA + 4, 1);
    mem.write_u64(VTX_UEFI_NVME_IOSQ1_GPA + 24, VTX_UEFI_NVME_LBA2_GPA);
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA + 40, VTX_UEFI_BOOT_LBA as u32);
    let msi_io0 = plat.mmio_write(nv + 0x1008, 4, 1, &mut mem).flatten();
    assert_eq!(msi_io0.map(|t| t.vector), Some(VTX_UEFI_NVME_MSI_VECTOR));
    plat.mmio_write(nv + 0x100C, 4, 1, &mut mem);

    let mut sec2 = [0u8; 512];
    assert!(mem.read_gpa(VTX_UEFI_NVME_LBA2_GPA, &mut sec2));
    assert_eq!(
        u64::from_le_bytes(sec2[0..8].try_into().unwrap()),
        VTX_UEFI_BOOT_SECTOR_MAGIC
    );
    assert_eq!(
        crc32_ieee(&sec2),
        plat.disk.sector_crc32(VTX_UEFI_BOOT_LBA).unwrap()
    );

    // Steady-state I/O Read LBA 4 MUST perform ZERO heap allocations!
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA + 64, (11 << 16) | 0x02);
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA + 64 + 4, 1);
    mem.write_u64(VTX_UEFI_NVME_IOSQ1_GPA + 64 + 24, VTX_UEFI_NVME_LBA4_GPA);
    mem.write_u32(VTX_UEFI_NVME_IOSQ1_GPA + 64 + 40, VTX_UEFI_CLONE_LBA as u32);
    let nvme_allocs = measure_allocs(|| {
        let msi = plat.mmio_write(nv + 0x1008, 4, 2, &mut mem).flatten();
        assert_eq!(msi.map(|t| t.vector), Some(VTX_UEFI_NVME_MSI_VECTOR));
        plat.mmio_write(nv + 0x100C, 4, 2, &mut mem);
        let _ = plat.mmio_read(nv + 0x1C, 4);
    });
    assert_eq!(
        nvme_allocs, 0,
        "steady-state NVMe I/O + MSI must do 0 allocs"
    );
    let mut sec4 = [0u8; 512];
    assert!(mem.read_gpa(VTX_UEFI_NVME_LBA4_GPA, &mut sec4));
    assert_eq!(
        u64::from_le_bytes(sec4[0..8].try_into().unwrap()),
        VTX_UEFI_CLONE_SECTOR_MAGIC
    );
    assert_eq!(
        crc32_ieee(&sec4),
        plat.disk.sector_crc32(VTX_UEFI_CLONE_LBA).unwrap()
    );
    assert_eq!(plat.nvme.msi_deliveries(), 5);
}

#[test]
fn reset_vector_vmcs_rom_mmio_decode_and_crnvtxu1_every_byte_tamper_rejection() {
    let caps = mock_intel_caps();
    let reset = uefi_reset_vector_guest_state(&caps).expect("valid 16-bit reset vector VMCS");
    assert_eq!(reset.mode, GuestMode::UnrestrictedBoot);
    assert_eq!(reset.cs.selector, VTX_UEFI_RESET_CS_SEL);
    assert_eq!(reset.cs.base, VTX_UEFI_RESET_CS_BASE);
    assert_eq!(reset.rip, VTX_UEFI_RESET_RIP);
    assert_eq!(reset.ia32_efer, 0);

    // Build 64 KiB UEFI ROM and verify every emitted Stage 3 + MSI ISR MMIO instruction decodes!
    let rom = build_vtx_uefi_rom();
    assert_eq!(rom.len(), VTX_UEFI_ROM_SIZE);
    assert_eq!(rom[0xFFF0], 0xFA); // cli
    assert_eq!(rom[0xFFF1], 0xFC); // cld
    assert_eq!(rom[0xFFF2], 0xE9); // jmp near rel16
    let offsets = uefi_rom_mmio_instruction_offsets();
    assert!(offsets.len() >= 25);
    for off in offsets {
        let mut insn = [0u8; 15];
        let avail = (rom.len() - off).min(15);
        insn[..avail].copy_from_slice(&rom[off..off + avail]);
        let decoded = decode_mmio_insn(&insn[..avail])
            .unwrap_or_else(|e| panic!("ROM MMIO instruction at {off:#x} failed decode: {e:?}"));
        assert_eq!(decoded.width.bytes(), 4);
    }

    // Build CRNVTXU1 snapshot, verify clean roundtrip, and reject every single byte tamper!
    let plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 0, sample_rtc());
    let guest_state = cranos_runtime::vtx_ept::VmcsGuestState::identity_long_mode_64(
        &caps,
        0x20000,
        0xFFFF_FE10,
        0,
        0xFFFF_E500,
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
    let snap = plat.capture_uefi_snapshot(vcpu_snap, 0xA1B2_C3D4, 0x1122_3344);
    let encoded = snap.encode();
    let decoded = VtxUefiSnapshot::decode(&encoded).expect("valid CRNVTXU1 decode");
    assert_eq!(decoded, snap);

    let mut restored = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 0, sample_rtc());
    restored
        .restore_uefi_snapshot(&decoded)
        .expect("restore CRNVTXU1 onto platform");

    // Flip every single byte -> MUST fail with CrcMismatch!
    for i in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[i] ^= 0x5A;
        assert!(
            matches!(
                VtxUefiSnapshot::decode(&tampered),
                Err(VtxUefiSnapshotError::CrcMismatch { .. })
            ),
            "tampering byte {i} was not rejected"
        );
    }
    assert_eq!(
        VtxUefiSnapshot::decode(&encoded[..16]),
        Err(VtxUefiSnapshotError::TooShort)
    );
}

#[test]
fn adversarial_128_malformed_fw_cfg_nvme_cmos_gop_probes_fail_closed_and_summary_verdict() {
    let mut plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, 100, sample_rtc());
    let mem = RefCell::new(FlatGuestMem::new(64 * 1024));

    // 128+ adversarial malformed fw_cfg DMA, out-of-range NVMe MMIO, bogus CMOS/VBE indices!
    for i in 0u32..140 {
        // Adversarial fw_cfg DMA: WRITE flag, oversized length, unmapped descriptor GPA, bad selector.
        let desc_gpa = if i % 4 == 0 {
            0xFFFF_FFFF_FFFF_FFF0u64
        } else {
            0x1000u64
        };
        let ctl: u32 = match i % 4 {
            0 => (0x0020 << 16) | 0x0A,
            1 => (0xFFFF << 16) | 0x1A, // illegal WRITE bit!
            2 => (0x0020 << 16) | 0x0A,
            _ => (0x9999 << 16) | 0x0E, // unknown selector + SKIP
        };
        let len = if i % 4 == 2 {
            u32::MAX // oversized DMA length!
        } else {
            64
        };
        let target = if i % 3 == 0 {
            u64::MAX - 8 // wrapping destination GPA!
        } else {
            0x2000
        };
        {
            let mut m = mem.borrow_mut();
            m.write_u32(0x1000, ctl.to_be());
            m.write_u32(0x1000 + 4, len.to_be());
            m.write_u64(0x1000 + 8, target.to_be());
        }
        plat.fw_cfg
            .write_dma_hi(((desc_gpa >> 32) as u32).swap_bytes());
        let _ = plat.fw_cfg.execute_dma(
            (desc_gpa as u32).swap_bytes(),
            |g, d| mem.borrow().read_gpa(g, d),
            |g, s| mem.borrow_mut().write_gpa(g, s),
        );

        // Bogus CMOS/VBE/NVMe MMIO offsets & values must never panic.
        plat.cmos.write_index((i as u8) | 0x80);
        plat.cmos.write_data(i as u8);
        let _ = plat.cmos.read_data();

        plat.gop.write_index(i as u16);
        plat.gop.write_data(0xFFFF);
        let _ = plat.gop.read_data();

        let bad_nvme_gpa = VTX_UEFI_NVME_BAR0_GPA + u64::from((i * 137) % 0x8000);
        let _ = plat.mmio_read(bad_nvme_gpa, 4);
        let _ = plat.mmio_write(bad_nvme_gpa, 4, 0xDEAD_BEEF ^ i, &mut *mem.borrow_mut());
    }
    assert!(plat.fw_cfg.dma_errors() >= 60);

    // Probe summary verdict checks.
    let good = VtxUefiProbeSummary {
        reset_cs_base: VTX_UEFI_RESET_CS_BASE,
        reset_rip: VTX_UEFI_RESET_RIP,
        unrestricted_guest: true,
        transitioned_16_to_32_to_64: true,
        fw_cfg_verified: true,
        cmos_rtc_verified: true,
        pm_timer_monotonic: true,
        pcie_nvme_probed: true,
        nvme_msi_delivered: true,
        nvme_msi_count_base: 4,
        nvme_msi_count_clone: 5,
        nvme_sector_crc_ok: true,
        nvme_clone_sector_crc_ok: true,
        bochs_gop_enabled: true,
        gop_frame1_crc: 0x1111_2222,
        gop_frame2_crc: 0x3333_4444,
        base_frame1_preserved: true,
        snapshot_bytes: 2048,
        snapshot_crc_ok: true,
        uefi_cow_fork_us: 350,
        clone_cow_4k_pages: 16,
        clone_isolated: true,
        arena_bytes_after: 0,
    };
    assert!(good.all_passed());

    let mut bad_fork = good.clone();
    bad_fork.uefi_cow_fork_us = 1000;
    assert!(!bad_fork.all_passed());

    let mut bad_leak = good;
    bad_leak.arena_bytes_after = 4096;
    assert!(!bad_leak.all_passed());
}
