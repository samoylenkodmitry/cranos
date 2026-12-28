use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::AtomicBool;

use crate::ring0::GpuDeviceInfo;

pub(super) const NVIDIA_VENDOR_ID: u16 = 0x10DE;
pub(super) const TU106M_DEVICE_ID: u16 = 0x1F14;
pub(super) const TU106_CHIP_ID: u32 = 0x166;

pub(super) const GSP_PAGE_SHIFT: usize = 12;
pub(super) const GSP_PAGE_SIZE: usize = 1 << GSP_PAGE_SHIFT;

// BAR0 MMIO bases and registers for TU106 (Turing).
pub(super) const NV_PMC_BOOT_0: u32 = 0x0000_0000;
pub(super) const NV_PMC_ENABLE: u32 = 0x0000_0200;
pub(super) const NV_PBUS_SW_SCRATCH_BASE: u32 = 0x0000_1400;
pub(super) const NV_PBUS_BAR0_WINDOW: u32 = 0x0000_1700;
pub(super) const NV_PBUS_BAR1_BLOCK: u32 = 0x0000_1704;
pub(super) const NV_THERM_SENSOR: u32 = 0x0002_0460;
pub(super) const NV_XVE_PCI_MIRROR_BASE: u32 = 0x0008_8000;
pub(super) const NV_XVE_PCI_MIRROR_SIZE: u32 = 0x0000_1000;
pub(super) const NV_XVE_ROM_CTRL: u32 = 0x0008_8050;
pub(super) const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE: u32 = 0x0010_0CE0;
pub(super) const NV_PGSP_BASE: u32 = 0x0011_0000;
pub(super) const NV_PGSP_RISCV_OFFSET: u32 = 0x0000_1000;
pub(super) const NV_PGSP_RISCV_ACTIVE: u32 = 0x0000_0240; // relative to NV_PGSP_BASE + 0x1000
pub(super) const NV_PGSP_QUEUE_HEAD0: u32 = 0x0011_0C00;
pub(super) const NV_PGC6_BSI_SECURE_SCRATCH_14: u32 = 0x0011_80F8;
pub(super) const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK: u32 = 0x0011_8128;
pub(super) const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT: u32 = 0x0011_8234;
pub(super) const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u32 = 0x001F_A824;
pub(super) const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u32 = 0x001F_A828;
pub(super) const NV_PROM_DATA: u32 = 0x0030_0000;
pub(super) const NV_PROM_SIZE: usize = 0x0010_0000;
pub(super) const NV_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5F04;
pub(super) const NV_PRAMIN_BASE: u32 = 0x0070_0000;
pub(super) const NV_PRAMIN_SIZE: usize = 0x0010_0000;
pub(super) const NV_PSEC_BASE: u32 = 0x0084_0000;

// Falcon register offsets (relative to NV_PGSP_BASE / NV_PSEC_BASE).
pub(super) const FLCN_IRQMCLR: u32 = 0x014;
pub(super) const FLCN_MAILBOX0: u32 = 0x040;
pub(super) const FLCN_MAILBOX1: u32 = 0x044;
pub(super) const FLCN_ITFEN: u32 = 0x048;
pub(super) const FLCN_OS: u32 = 0x080;
pub(super) const FLCN_RM: u32 = 0x084;
pub(super) const FLCN_CPUCTL: u32 = 0x100;
pub(super) const FLCN_BOOTVEC: u32 = 0x104;
pub(super) const FLCN_HWCFG: u32 = 0x108;
pub(super) const FLCN_DMACTL: u32 = 0x10C;
pub(super) const FLCN_CPUCTL_ALIAS: u32 = 0x130;
pub(super) const FLCN_IMEMC0: u32 = 0x180;
pub(super) const FLCN_IMEMD0: u32 = 0x184;
pub(super) const FLCN_IMEMT0: u32 = 0x188;
pub(super) const FLCN_DMEMC0: u32 = 0x1C0;
pub(super) const FLCN_DMEMD0: u32 = 0x1C4;
pub(super) const FLCN_SCTL: u32 = 0x240;
pub(super) const FLCN_ENGCTL_RESET: u32 = 0x3C0;
pub(super) const FLCN_FBIF_TRANSCFG_BASE: u32 = 0x600;
pub(super) const FLCN_FBIF_CTL: u32 = 0x624;

pub(super) const FALCON_DMAIDX_PHYS_SYS_NCOH: u32 = 4;

// GSP-RM r570.144 constants.
pub(super) const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;
pub(super) const GSP_FW_WPR_META_REVISION: u64 = 1;
pub(super) const GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2: u64 = 0;
pub(super) const GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X: u64 = 8 << 20;
pub(super) const GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB: u64 = 96 << 10;
pub(super) const GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE: u64 = (48 << 10) * 2048; // 96 MiB
pub(super) const GSP_FW_HEAP_MIN_LIBOS2: u64 = 64 << 20;

pub(super) const LIBOS_MEMORY_REGION_CONTIGUOUS: u8 = 1;
pub(super) const LIBOS_MEMORY_REGION_LOC_SYSMEM: u8 = 1;

pub(super) const QUEUE_SIZE: usize = 0x40000; // 256 KiB per queue (63 x 4 KiB slots)
pub(super) const GSP_MSG_HDR_SIZE: usize = 0x30;
pub(super) const GSP_RPC_HDR_SIZE: usize = 0x20;
pub(super) const GSP_MSG_MAX_PAGES: usize = 16;

// r570 RPC function IDs.
pub(super) const RPC_FN_FREE: u32 = 10;
pub(super) const RPC_FN_UNLOADING_GUEST_DRIVER: u32 = 47;
pub(super) const RPC_FN_SET_PAGE_DIRECTORY: u32 = 54;
pub(super) const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
pub(super) const RPC_FN_CONTINUATION_RECORD: u32 = 71;
pub(super) const RPC_FN_GSP_SET_SYSTEM_INFO: u32 = 72;
pub(super) const RPC_FN_SET_REGISTRY: u32 = 73;
pub(super) const RPC_FN_GSP_RM_CONTROL: u32 = 76;
pub(super) const RPC_FN_GSP_RM_ALLOC: u32 = 103;

// r570 RPC event IDs.
pub(super) const RPC_EV_GSP_INIT_DONE: u32 = 0x1001;
pub(super) const RPC_EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
pub(super) const RPC_EV_POST_EVENT: u32 = 0x1003;
pub(super) const RPC_EV_RC_TRIGGERED: u32 = 0x1004;
pub(super) const RPC_EV_MMU_FAULT_QUEUED: u32 = 0x1005;
pub(super) const RPC_EV_OS_ERROR_LOG: u32 = 0x1006;
pub(super) const RPC_EV_UCODE_LIBOS_PRINT: u32 = 0x100C;
pub(super) const RPC_EV_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100F;
pub(super) const RPC_EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101C;
pub(super) const RPC_EV_GSP_POST_NOCAT_RECORD: u32 = 0x1020;

// Firmware staging paths on ext4.
pub(super) const FW_DIR: &str = "/cranos/nvfw";
pub(super) const FW_ACR_BL: &str = "/cranos/nvfw/acr_bl.bin";
pub(super) const FW_BOOTER_LOAD: &str = "/cranos/nvfw/booter_load.bin";
pub(super) const FW_BOOTER_UNLOAD: &str = "/cranos/nvfw/booter_unload.bin";
pub(super) const FW_BOOTLOADER: &str = "/cranos/nvfw/bootloader.bin";
pub(super) const FW_GSP: &str = "/cranos/nvfw/gsp.bin";

pub(super) const FWSEC_APPID_PROD: u8 = 0x85;
pub(super) const FWSEC_CMD_FRTS: u32 = 0x15;
pub(super) const FWSEC_CMD_SB: u32 = 0x19;
pub(super) const FWSEC_APPIF_DMEMMAPPER: u32 = 4;

// Default ceiling of usable GDDR6 below top-of-VRAM GSP WPR2 (8,000 MiB on 8 GiB TU106M).
pub const DEFAULT_VRAM_TOTAL_BYTES: u64 = 0x1_F400_0000;

pub(super) static GPU_READY: AtomicBool = AtomicBool::new(false);
pub(super) static mut GPU_STATE: Option<NvGpuState> = None;

#[derive(Clone, Debug)]
pub(super) struct FwsecDescV2 {
    #[expect(dead_code)]
    pub(super) hdr: u32,
    pub(super) hdr_size: u16,
    pub(super) version: u8,
    pub(super) stored_size: u32,
    pub(super) interface_offset: u32,
    pub(super) imem_phys_base: u32,
    pub(super) imem_load_size: u32,
    pub(super) imem_sec_base: u32,
    pub(super) imem_sec_size: u32,
    pub(super) dmem_offset: u32,
    pub(super) dmem_phys_base: u32,
    pub(super) dmem_load_size: u32,
    pub(super) payload_offset: usize,
}

#[derive(Clone, Debug)]
pub(super) struct VbiosImage {
    pub(super) pci_rom_offset: u32,
    pub(super) base_len: usize,
    pub(super) ext_off: usize,
    pub(super) bit_offset: usize,
    pub(super) pmu_table_off: usize,
    pub(super) pmu_entries: u8,
    pub(super) desc_offset: usize,
    pub(super) fwsec: FwsecDescV2,
    pub(super) raw: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(super) struct HsBooterImage {
    pub(super) nmem_base: u32,
    pub(super) nmem_size: u32,
    pub(super) imem_base_img: u32,
    pub(super) imem_base: u32,
    pub(super) imem_size: u32,
    pub(super) dmem_base_img: u32,
    pub(super) dmem_size: u32,
    pub(super) boot_addr: u32,
    pub(super) patched: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(super) struct WprLayout {
    pub(super) fb_size: u64,
    pub(super) vga_addr: u64,
    pub(super) vga_size: u64,
    pub(super) frts_addr: u64,
    pub(super) frts_size: u64,
    pub(super) boot_addr: u64,
    pub(super) boot_size: u64,
    pub(super) elf_addr: u64,
    pub(super) elf_size: u64,
    pub(super) heap_addr: u64,
    pub(super) heap_size: u64,
    pub(super) wpr2_addr: u64,
    pub(super) wpr2_end: u64,
    pub(super) non_wpr_addr: u64,
    pub(super) non_wpr_size: u64,
}

pub(super) struct NvGpuState {
    pub(super) pci: GpuDeviceInfo,
    pub(super) bar0: u64,
    pub(super) chip_boot0: u32,
    pub(super) chip_id: u32,
    pub(super) saved_bar1_block: u32,
    pub(super) layout: WprLayout,
    pub(super) app_version: u32,
    // Coherent sysmem DMA buffers kept alive across GSP lifetime.
    pub(super) wpr_meta_phys: u64,
    pub(super) libos_args_phys: u64,
    pub(super) loginit_phys: u64,
    pub(super) logintr_phys: u64,
    pub(super) logrm_phys: u64,
    pub(super) cmdq_phys: u64,
    pub(super) msgq_phys: u64,
    pub(super) msgq_count: u32,
    pub(super) cmdq_seq: u32,
    // Saved teardown firmware images.
    pub(super) fwsec_sb_dma_phys: u64,
    pub(super) fwsec_sb_desc: FwsecDescV2,
    pub(super) acr_bl_code: Vec<u8>,
    pub(super) acr_bl_boot_addr: u32,
    pub(super) booter_unload: HsBooterImage,
    // Info filled from GET_GSP_STATIC_INFO.
    pub(super) gpu_name: String,
    pub(super) fb_bus_width: u32,
    pub(super) l2_cache_size: u32,
    pub(super) bar1_pde_base: u64,
    pub(super) bar2_pde_base: u64,
    pub(super) h_internal_client: u32,
    pub(super) h_internal_device: u32,
    pub(super) h_internal_subdevice: u32,
    pub(super) seq_count: u32,
    pub(super) init_ms: u64,
    pub(super) gsp_running: bool,
    pub(super) last_errors: Vec<String>,
    // Reusable GSP RPC transmit staging buffer (eliminates per-RPC 4-64 KiB heap allocs).
    pub(super) rpc_tx_buf: Vec<u8>,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(super) struct FlcnBlDmemDescV2 {
    pub(super) reserved: [u32; 4],
    pub(super) signature: [u32; 4],
    pub(super) ctx_dma: u32,
    pub(super) code_dma_base: u64,
    pub(super) non_sec_code_off: u32,
    pub(super) non_sec_code_size: u32,
    pub(super) sec_code_off: u32,
    pub(super) sec_code_size: u32,
    pub(super) code_entry_point: u32,
    pub(super) data_dma_base: u64,
    pub(super) data_size: u32,
    pub(super) argc: u32,
    pub(super) argv: u32,
}

const _: () = assert!(core::mem::size_of::<FlcnBlDmemDescV2>() == 84);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MsgqTxHeader {
    pub(super) version: u32,
    pub(super) size: u32,
    pub(super) msg_size: u32,
    pub(super) msg_count: u32,
    pub(super) write_ptr: u32,
    pub(super) flags: u32,
    pub(super) rx_hdr_off: u32,
    pub(super) entry_off: u32,
}

const _: () = assert!(core::mem::size_of::<MsgqTxHeader>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct LibosMemoryRegionInitArg {
    pub(super) id8: u64,
    pub(super) pa: u64,
    pub(super) size: u64,
    pub(super) kind: u8,
    pub(super) loc: u8,
    pub(super) pad: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArg>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GspArgumentsCached {
    pub(super) shared_mem_phys_addr: u64,
    pub(super) page_table_entry_count: u32,
    pub(super) _pad0: u32,
    pub(super) cmd_queue_offset: u64,
    pub(super) stat_queue_offset: u64,
    pub(super) sr_old_level: u32,
    pub(super) sr_flags: u32,
    pub(super) sr_in_pm_transition: u8,
    pub(super) _pad1: [u8; 3],
    pub(super) gpu_instance: u32,
    pub(super) b_dmem_stack: u8,
    pub(super) _pad2: [u8; 7],
    pub(super) profiler_pa: u64,
    pub(super) profiler_size: u64,
}

const _: () = assert!(core::mem::size_of::<GspArgumentsCached>() == 72);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GspFwWprMeta {
    pub(super) magic: u64,
    pub(super) revision: u64,
    pub(super) sysmem_addr_of_radix3_elf: u64,
    pub(super) size_of_radix3_elf: u64,
    pub(super) sysmem_addr_of_bootloader: u64,
    pub(super) size_of_bootloader: u64,
    pub(super) bootloader_code_offset: u64,
    pub(super) bootloader_data_offset: u64,
    pub(super) bootloader_manifest_offset: u64,
    pub(super) sysmem_addr_of_signature: u64,
    pub(super) size_of_signature: u64,
    pub(super) gsp_fw_rsvd_start: u64,
    pub(super) non_wpr_heap_offset: u64,
    pub(super) non_wpr_heap_size: u64,
    pub(super) gsp_fw_wpr_start: u64,
    pub(super) gsp_fw_heap_offset: u64,
    pub(super) gsp_fw_heap_size: u64,
    pub(super) gsp_fw_offset: u64,
    pub(super) boot_bin_offset: u64,
    pub(super) frts_offset: u64,
    pub(super) frts_size: u64,
    pub(super) gsp_fw_wpr_end: u64,
    pub(super) fb_size: u64,
    pub(super) vga_workspace_offset: u64,
    pub(super) vga_workspace_size: u64,
    pub(super) boot_count: u64,
    pub(super) partition_rpc_addr: u64,
    pub(super) partition_rpc_req_off: u16,
    pub(super) partition_rpc_rep_off: u16,
    pub(super) elf_code_offset: u32,
    pub(super) elf_data_offset: u32,
    pub(super) elf_code_size: u32,
    pub(super) elf_data_size: u32,
    pub(super) ls_ucode_version: u32,
    pub(super) gsp_fw_heap_vf_partition_count: u8,
    pub(super) flags: u8,
    pub(super) padding: [u8; 2],
    pub(super) pmu_reserved_size: u32,
    pub(super) verified: u64,
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);

#[inline]
pub(super) const fn align_down_u64(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}
