pub(in super::super) const NVIDIA_VENDOR_ID: u16 = 0x10DE;
pub(in super::super) const TU106M_DEVICE_ID: u16 = 0x1F14;
pub(in super::super) const TU106_CHIP_ID: u32 = 0x166;

pub(in super::super) const GSP_PAGE_SHIFT: usize = 12;
pub(in super::super) const GSP_PAGE_SIZE: usize = 1 << GSP_PAGE_SHIFT;

// BAR0 MMIO bases and registers for TU106 (Turing).
pub(in super::super) const NV_PMC_BOOT_0: u32 = 0x0000_0000;
pub(in super::super) const NV_PMC_ENABLE: u32 = 0x0000_0200;
pub(in super::super) const NV_PBUS_SW_SCRATCH_BASE: u32 = 0x0000_1400;
pub(in super::super) const NV_PBUS_BAR0_WINDOW: u32 = 0x0000_1700;
pub(in super::super) const NV_PBUS_BAR1_BLOCK: u32 = 0x0000_1704;
pub(in super::super) const NV_THERM_SENSOR: u32 = 0x0002_0460;
pub(in super::super) const NV_XVE_PCI_MIRROR_BASE: u32 = 0x0008_8000;
pub(in super::super) const NV_XVE_PCI_MIRROR_SIZE: u32 = 0x0000_1000;
pub(in super::super) const NV_XVE_ROM_CTRL: u32 = 0x0008_8050;
pub(in super::super) const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE: u32 = 0x0010_0CE0;
pub(in super::super) const NV_PGSP_BASE: u32 = 0x0011_0000;
pub(in super::super) const NV_PGSP_RISCV_OFFSET: u32 = 0x0000_1000;
pub(in super::super) const NV_PGSP_RISCV_ACTIVE: u32 = 0x0000_0240; // relative to NV_PGSP_BASE + 0x1000
pub(in super::super) const NV_PGSP_QUEUE_HEAD0: u32 = 0x0011_0C00;
pub(in super::super) const NV_PGC6_BSI_SECURE_SCRATCH_14: u32 = 0x0011_80F8;
pub(in super::super) const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK: u32 = 0x0011_8128;
pub(in super::super) const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT: u32 = 0x0011_8234;
pub(in super::super) const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u32 = 0x001F_A824;
pub(in super::super) const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u32 = 0x001F_A828;
pub(in super::super) const NV_PROM_DATA: u32 = 0x0030_0000;
pub(in super::super) const NV_PROM_SIZE: usize = 0x0010_0000;
pub(in super::super) const NV_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5F04;
pub(in super::super) const NV_PRAMIN_BASE: u32 = 0x0070_0000;
pub(in super::super) const NV_PRAMIN_SIZE: usize = 0x0010_0000;
pub(in super::super) const NV_PSEC_BASE: u32 = 0x0084_0000;

// Falcon register offsets (relative to NV_PGSP_BASE / NV_PSEC_BASE).
pub(in super::super) const FLCN_IRQMCLR: u32 = 0x014;
pub(in super::super) const FLCN_MAILBOX0: u32 = 0x040;
pub(in super::super) const FLCN_MAILBOX1: u32 = 0x044;
pub(in super::super) const FLCN_ITFEN: u32 = 0x048;
pub(in super::super) const FLCN_OS: u32 = 0x080;
pub(in super::super) const FLCN_RM: u32 = 0x084;
pub(in super::super) const FLCN_CPUCTL: u32 = 0x100;
pub(in super::super) const FLCN_BOOTVEC: u32 = 0x104;
pub(in super::super) const FLCN_HWCFG: u32 = 0x108;
pub(in super::super) const FLCN_DMACTL: u32 = 0x10C;
pub(in super::super) const FLCN_CPUCTL_ALIAS: u32 = 0x130;
pub(in super::super) const FLCN_IMEMC0: u32 = 0x180;
pub(in super::super) const FLCN_IMEMD0: u32 = 0x184;
pub(in super::super) const FLCN_IMEMT0: u32 = 0x188;
pub(in super::super) const FLCN_DMEMC0: u32 = 0x1C0;
pub(in super::super) const FLCN_DMEMD0: u32 = 0x1C4;
pub(in super::super) const FLCN_SCTL: u32 = 0x240;
pub(in super::super) const FLCN_ENGCTL_RESET: u32 = 0x3C0;
pub(in super::super) const FLCN_FBIF_TRANSCFG_BASE: u32 = 0x600;
pub(in super::super) const FLCN_FBIF_CTL: u32 = 0x624;

pub(in super::super) const FALCON_DMAIDX_PHYS_SYS_NCOH: u32 = 4;

// Firmware staging paths on ext4.
pub(in super::super) const FW_DIR: &str = "/cranos/nvfw";
pub(in super::super) const FW_ACR_BL: &str = "/cranos/nvfw/acr_bl.bin";
pub(in super::super) const FW_BOOTER_LOAD: &str = "/cranos/nvfw/booter_load.bin";
pub(in super::super) const FW_BOOTER_UNLOAD: &str = "/cranos/nvfw/booter_unload.bin";
pub(in super::super) const FW_BOOTLOADER: &str = "/cranos/nvfw/bootloader.bin";
pub(in super::super) const FW_GSP: &str = "/cranos/nvfw/gsp.bin";

pub(in super::super) const FWSEC_APPID_PROD: u8 = 0x85;
pub(in super::super) const FWSEC_CMD_FRTS: u32 = 0x15;
pub(in super::super) const FWSEC_CMD_SB: u32 = 0x19;
pub(in super::super) const FWSEC_APPIF_DMEMMAPPER: u32 = 4;

// Default ceiling of usable GDDR6 below top-of-VRAM GSP WPR2 (8,000 MiB on 8 GiB TU106M).
pub const DEFAULT_VRAM_TOTAL_BYTES: u64 = 0x1_F400_0000;

#[inline]
pub(in super::super) const fn align_down_u64(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}
