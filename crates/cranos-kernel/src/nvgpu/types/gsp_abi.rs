// GSP-RM r570.144 constants.
pub(in super::super) const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;
pub(in super::super) const GSP_FW_WPR_META_REVISION: u64 = 1;
pub(in super::super) const GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2: u64 = 0;
pub(in super::super) const GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X: u64 = 8 << 20;
pub(in super::super) const GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB: u64 = 96 << 10;
pub(in super::super) const GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE: u64 = (48 << 10) * 2048; // 96 MiB
pub(in super::super) const GSP_FW_HEAP_MIN_LIBOS2: u64 = 64 << 20;

pub(in super::super) const LIBOS_MEMORY_REGION_CONTIGUOUS: u8 = 1;
pub(in super::super) const LIBOS_MEMORY_REGION_LOC_SYSMEM: u8 = 1;

pub(in super::super) const QUEUE_SIZE: usize = 0x40000; // 256 KiB per queue (63 x 4 KiB slots)
pub(in super::super) const GSP_MSG_HDR_SIZE: usize = 0x30;
pub(in super::super) const GSP_RPC_HDR_SIZE: usize = 0x20;
pub(in super::super) const GSP_MSG_MAX_PAGES: usize = 16;

// r570 RPC function IDs.
pub(in super::super) const RPC_FN_FREE: u32 = 10;
pub(in super::super) const RPC_FN_UNLOADING_GUEST_DRIVER: u32 = 47;
pub(in super::super) const RPC_FN_SET_PAGE_DIRECTORY: u32 = 54;
pub(in super::super) const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
pub(in super::super) const RPC_FN_CONTINUATION_RECORD: u32 = 71;
pub(in super::super) const RPC_FN_GSP_SET_SYSTEM_INFO: u32 = 72;
pub(in super::super) const RPC_FN_SET_REGISTRY: u32 = 73;
pub(in super::super) const RPC_FN_GSP_RM_CONTROL: u32 = 76;
pub(in super::super) const RPC_FN_GSP_RM_ALLOC: u32 = 103;

// r570 RPC event IDs.
pub(in super::super) const RPC_EV_GSP_INIT_DONE: u32 = 0x1001;
pub(in super::super) const RPC_EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
pub(in super::super) const RPC_EV_POST_EVENT: u32 = 0x1003;
pub(in super::super) const RPC_EV_RC_TRIGGERED: u32 = 0x1004;
pub(in super::super) const RPC_EV_MMU_FAULT_QUEUED: u32 = 0x1005;
pub(in super::super) const RPC_EV_OS_ERROR_LOG: u32 = 0x1006;
pub(in super::super) const RPC_EV_UCODE_LIBOS_PRINT: u32 = 0x100C;
pub(in super::super) const RPC_EV_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100F;
pub(in super::super) const RPC_EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101C;
pub(in super::super) const RPC_EV_GSP_POST_NOCAT_RECORD: u32 = 0x1020;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(in super::super) struct FlcnBlDmemDescV2 {
    pub(in super::super) reserved: [u32; 4],
    pub(in super::super) signature: [u32; 4],
    pub(in super::super) ctx_dma: u32,
    pub(in super::super) code_dma_base: u64,
    pub(in super::super) non_sec_code_off: u32,
    pub(in super::super) non_sec_code_size: u32,
    pub(in super::super) sec_code_off: u32,
    pub(in super::super) sec_code_size: u32,
    pub(in super::super) code_entry_point: u32,
    pub(in super::super) data_dma_base: u64,
    pub(in super::super) data_size: u32,
    pub(in super::super) argc: u32,
    pub(in super::super) argv: u32,
}

const _: () = assert!(core::mem::size_of::<FlcnBlDmemDescV2>() == 84);

#[repr(C)]
#[derive(Clone, Copy)]
pub(in super::super) struct MsgqTxHeader {
    pub(in super::super) version: u32,
    pub(in super::super) size: u32,
    pub(in super::super) msg_size: u32,
    pub(in super::super) msg_count: u32,
    pub(in super::super) write_ptr: u32,
    pub(in super::super) flags: u32,
    pub(in super::super) rx_hdr_off: u32,
    pub(in super::super) entry_off: u32,
}

const _: () = assert!(core::mem::size_of::<MsgqTxHeader>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub(in super::super) struct LibosMemoryRegionInitArg {
    pub(in super::super) id8: u64,
    pub(in super::super) pa: u64,
    pub(in super::super) size: u64,
    pub(in super::super) kind: u8,
    pub(in super::super) loc: u8,
    pub(in super::super) pad: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArg>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub(in super::super) struct GspArgumentsCached {
    pub(in super::super) shared_mem_phys_addr: u64,
    pub(in super::super) page_table_entry_count: u32,
    pub(in super::super) _pad0: u32,
    pub(in super::super) cmd_queue_offset: u64,
    pub(in super::super) stat_queue_offset: u64,
    pub(in super::super) sr_old_level: u32,
    pub(in super::super) sr_flags: u32,
    pub(in super::super) sr_in_pm_transition: u8,
    pub(in super::super) _pad1: [u8; 3],
    pub(in super::super) gpu_instance: u32,
    pub(in super::super) b_dmem_stack: u8,
    pub(in super::super) _pad2: [u8; 7],
    pub(in super::super) profiler_pa: u64,
    pub(in super::super) profiler_size: u64,
}

const _: () = assert!(core::mem::size_of::<GspArgumentsCached>() == 72);

#[repr(C)]
#[derive(Clone, Copy)]
pub(in super::super) struct GspFwWprMeta {
    pub(in super::super) magic: u64,
    pub(in super::super) revision: u64,
    pub(in super::super) sysmem_addr_of_radix3_elf: u64,
    pub(in super::super) size_of_radix3_elf: u64,
    pub(in super::super) sysmem_addr_of_bootloader: u64,
    pub(in super::super) size_of_bootloader: u64,
    pub(in super::super) bootloader_code_offset: u64,
    pub(in super::super) bootloader_data_offset: u64,
    pub(in super::super) bootloader_manifest_offset: u64,
    pub(in super::super) sysmem_addr_of_signature: u64,
    pub(in super::super) size_of_signature: u64,
    pub(in super::super) gsp_fw_rsvd_start: u64,
    pub(in super::super) non_wpr_heap_offset: u64,
    pub(in super::super) non_wpr_heap_size: u64,
    pub(in super::super) gsp_fw_wpr_start: u64,
    pub(in super::super) gsp_fw_heap_offset: u64,
    pub(in super::super) gsp_fw_heap_size: u64,
    pub(in super::super) gsp_fw_offset: u64,
    pub(in super::super) boot_bin_offset: u64,
    pub(in super::super) frts_offset: u64,
    pub(in super::super) frts_size: u64,
    pub(in super::super) gsp_fw_wpr_end: u64,
    pub(in super::super) fb_size: u64,
    pub(in super::super) vga_workspace_offset: u64,
    pub(in super::super) vga_workspace_size: u64,
    pub(in super::super) boot_count: u64,
    pub(in super::super) partition_rpc_addr: u64,
    pub(in super::super) partition_rpc_req_off: u16,
    pub(in super::super) partition_rpc_rep_off: u16,
    pub(in super::super) elf_code_offset: u32,
    pub(in super::super) elf_data_offset: u32,
    pub(in super::super) elf_code_size: u32,
    pub(in super::super) elf_data_size: u32,
    pub(in super::super) ls_ucode_version: u32,
    pub(in super::super) gsp_fw_heap_vf_partition_count: u8,
    pub(in super::super) flags: u8,
    pub(in super::super) padding: [u8; 2],
    pub(in super::super) pmu_reserved_size: u32,
    pub(in super::super) verified: u64,
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);
