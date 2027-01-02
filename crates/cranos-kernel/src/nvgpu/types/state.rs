use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::AtomicBool;

use crate::ring0::GpuDeviceInfo;

pub(in super::super) static GPU_READY: AtomicBool = AtomicBool::new(false);
pub(in super::super) static mut GPU_STATE: Option<NvGpuState> = None;

#[derive(Clone, Debug)]
pub(in super::super) struct FwsecDescV2 {
    #[expect(dead_code)]
    pub(in super::super) hdr: u32,
    pub(in super::super) hdr_size: u16,
    pub(in super::super) version: u8,
    pub(in super::super) stored_size: u32,
    pub(in super::super) interface_offset: u32,
    pub(in super::super) imem_phys_base: u32,
    pub(in super::super) imem_load_size: u32,
    pub(in super::super) imem_sec_base: u32,
    pub(in super::super) imem_sec_size: u32,
    pub(in super::super) dmem_offset: u32,
    pub(in super::super) dmem_phys_base: u32,
    pub(in super::super) dmem_load_size: u32,
    pub(in super::super) payload_offset: usize,
}

#[derive(Clone, Debug)]
pub(in super::super) struct VbiosImage {
    pub(in super::super) pci_rom_offset: u32,
    pub(in super::super) base_len: usize,
    pub(in super::super) ext_off: usize,
    pub(in super::super) bit_offset: usize,
    pub(in super::super) pmu_table_off: usize,
    pub(in super::super) pmu_entries: u8,
    pub(in super::super) desc_offset: usize,
    pub(in super::super) fwsec: FwsecDescV2,
    pub(in super::super) raw: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(in super::super) struct HsBooterImage {
    pub(in super::super) nmem_base: u32,
    pub(in super::super) nmem_size: u32,
    pub(in super::super) imem_base_img: u32,
    pub(in super::super) imem_base: u32,
    pub(in super::super) imem_size: u32,
    pub(in super::super) dmem_base_img: u32,
    pub(in super::super) dmem_size: u32,
    pub(in super::super) boot_addr: u32,
    pub(in super::super) patched: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(in super::super) struct WprLayout {
    pub(in super::super) fb_size: u64,
    pub(in super::super) vga_addr: u64,
    pub(in super::super) vga_size: u64,
    pub(in super::super) frts_addr: u64,
    pub(in super::super) frts_size: u64,
    pub(in super::super) boot_addr: u64,
    pub(in super::super) boot_size: u64,
    pub(in super::super) elf_addr: u64,
    pub(in super::super) elf_size: u64,
    pub(in super::super) heap_addr: u64,
    pub(in super::super) heap_size: u64,
    pub(in super::super) wpr2_addr: u64,
    pub(in super::super) wpr2_end: u64,
    pub(in super::super) non_wpr_addr: u64,
    pub(in super::super) non_wpr_size: u64,
}

pub(in super::super) struct NvGpuState {
    pub(in super::super) pci: GpuDeviceInfo,
    pub(in super::super) bar0: u64,
    pub(in super::super) chip_boot0: u32,
    pub(in super::super) chip_id: u32,
    pub(in super::super) saved_bar1_block: u32,
    pub(in super::super) layout: WprLayout,
    pub(in super::super) app_version: u32,
    // Coherent sysmem DMA buffers kept alive across GSP lifetime.
    pub(in super::super) wpr_meta_phys: u64,
    pub(in super::super) libos_args_phys: u64,
    pub(in super::super) loginit_phys: u64,
    pub(in super::super) logintr_phys: u64,
    pub(in super::super) logrm_phys: u64,
    pub(in super::super) cmdq_phys: u64,
    pub(in super::super) msgq_phys: u64,
    pub(in super::super) msgq_count: u32,
    pub(in super::super) cmdq_seq: u32,
    // Saved teardown firmware images.
    pub(in super::super) fwsec_sb_dma_phys: u64,
    pub(in super::super) fwsec_sb_desc: FwsecDescV2,
    pub(in super::super) acr_bl_code: Vec<u8>,
    pub(in super::super) acr_bl_boot_addr: u32,
    pub(in super::super) booter_unload: HsBooterImage,
    // Info filled from GET_GSP_STATIC_INFO.
    pub(in super::super) gpu_name: String,
    pub(in super::super) fb_bus_width: u32,
    pub(in super::super) l2_cache_size: u32,
    pub(in super::super) bar1_pde_base: u64,
    pub(in super::super) bar2_pde_base: u64,
    pub(in super::super) h_internal_client: u32,
    pub(in super::super) h_internal_device: u32,
    pub(in super::super) h_internal_subdevice: u32,
    pub(in super::super) seq_count: u32,
    pub(in super::super) init_ms: u64,
    pub(in super::super) gsp_running: bool,
    pub(in super::super) last_errors: Vec<String>,
    // Reusable GSP RPC transmit staging buffer (eliminates per-RPC 4-64 KiB heap allocs).
    pub(in super::super) rpc_tx_buf: Vec<u8>,
}
