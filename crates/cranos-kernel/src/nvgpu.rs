//! Direct bare-metal NVIDIA TU106M (GeForce RTX 2070 Mobile, PCI 10DE:1F14, chip 0x166)
//! hardware driver using raw BAR0 MMIO and NVIDIA's signed `tu106` `570.144` firmware blobs.
//! Zero Linux, zero `nvidia.ko`, zero `libcuda.so`.
//!
//! Preserves VRAM `[0 .. 16 MiB)` untouched so the UEFI GOP framebuffer at BAR1 (`0xE000_0000`)
//! remains live for Cranpose UI, VNC, and KVM streaming.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::arch::asm;
use core::fmt::Write as _;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering, fence};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::mem;
use crate::ring0::{self, GpuDeviceInfo};
use cranos_runtime::nvgpu_host_hotpath::{
    NvGpuDiagSnapshot, encode_gsp_registry_table_into, write_nvgpu_diag_into,
    write_nvgpu_summary_idle_into, write_nvgpu_summary_ready_into,
};
use cranos_runtime::vram_layout::encode_gsp_rpc_record;

const NVIDIA_VENDOR_ID: u16 = 0x10DE;
const TU106M_DEVICE_ID: u16 = 0x1F14;
const TU106_CHIP_ID: u32 = 0x166;

const GSP_PAGE_SHIFT: usize = 12;
const GSP_PAGE_SIZE: usize = 1 << GSP_PAGE_SHIFT;

// BAR0 MMIO bases and registers for TU106 (Turing).
const NV_PMC_BOOT_0: u32 = 0x0000_0000;
const NV_PMC_ENABLE: u32 = 0x0000_0200;
const NV_PBUS_SW_SCRATCH_BASE: u32 = 0x0000_1400;
const NV_PBUS_BAR0_WINDOW: u32 = 0x0000_1700;
const NV_PBUS_BAR1_BLOCK: u32 = 0x0000_1704;
const NV_THERM_SENSOR: u32 = 0x0002_0460;
const NV_XVE_PCI_MIRROR_BASE: u32 = 0x0008_8000;
const NV_XVE_PCI_MIRROR_SIZE: u32 = 0x0000_1000;
const NV_XVE_ROM_CTRL: u32 = 0x0008_8050;
const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE: u32 = 0x0010_0CE0;
const NV_PGSP_BASE: u32 = 0x0011_0000;
const NV_PGSP_RISCV_OFFSET: u32 = 0x0000_1000;
const NV_PGSP_RISCV_ACTIVE: u32 = 0x0000_0240; // relative to NV_PGSP_BASE + 0x1000
const NV_PGSP_QUEUE_HEAD0: u32 = 0x0011_0C00;
const NV_PGC6_BSI_SECURE_SCRATCH_14: u32 = 0x0011_80F8;
const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK: u32 = 0x0011_8128;
const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT: u32 = 0x0011_8234;
const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u32 = 0x001F_A824;
const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u32 = 0x001F_A828;
const NV_PROM_DATA: u32 = 0x0030_0000;
const NV_PROM_SIZE: usize = 0x0010_0000;
const NV_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5F04;
const NV_PRAMIN_BASE: u32 = 0x0070_0000;
const NV_PRAMIN_SIZE: usize = 0x0010_0000;
const NV_PSEC_BASE: u32 = 0x0084_0000;

// Falcon register offsets (relative to NV_PGSP_BASE / NV_PSEC_BASE).
const FLCN_IRQMCLR: u32 = 0x014;
const FLCN_MAILBOX0: u32 = 0x040;
const FLCN_MAILBOX1: u32 = 0x044;
const FLCN_ITFEN: u32 = 0x048;
const FLCN_OS: u32 = 0x080;
const FLCN_RM: u32 = 0x084;
const FLCN_CPUCTL: u32 = 0x100;
const FLCN_BOOTVEC: u32 = 0x104;
const FLCN_HWCFG: u32 = 0x108;
const FLCN_DMACTL: u32 = 0x10C;
const FLCN_CPUCTL_ALIAS: u32 = 0x130;
const FLCN_IMEMC0: u32 = 0x180;
const FLCN_IMEMD0: u32 = 0x184;
const FLCN_IMEMT0: u32 = 0x188;
const FLCN_DMEMC0: u32 = 0x1C0;
const FLCN_DMEMD0: u32 = 0x1C4;
const FLCN_SCTL: u32 = 0x240;
const FLCN_ENGCTL_RESET: u32 = 0x3C0;
const FLCN_FBIF_TRANSCFG_BASE: u32 = 0x600;
const FLCN_FBIF_CTL: u32 = 0x624;

const FALCON_DMAIDX_PHYS_SYS_NCOH: u32 = 4;

// GSP-RM r570.144 constants.
const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;
const GSP_FW_WPR_META_REVISION: u64 = 1;
const GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2: u64 = 0;
const GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X: u64 = 8 << 20;
const GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB: u64 = 96 << 10;
const GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE: u64 = (48 << 10) * 2048; // 96 MiB
const GSP_FW_HEAP_MIN_LIBOS2: u64 = 64 << 20;

const LIBOS_MEMORY_REGION_CONTIGUOUS: u8 = 1;
const LIBOS_MEMORY_REGION_LOC_SYSMEM: u8 = 1;

const QUEUE_SIZE: usize = 0x40000; // 256 KiB per queue (63 x 4 KiB slots)
const GSP_MSG_HDR_SIZE: usize = 0x30;
const GSP_RPC_HDR_SIZE: usize = 0x20;
const GSP_MSG_MAX_PAGES: usize = 16;

// r570 RPC function IDs.
const RPC_FN_FREE: u32 = 10;
const RPC_FN_UNLOADING_GUEST_DRIVER: u32 = 47;
const RPC_FN_SET_PAGE_DIRECTORY: u32 = 54;
const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
const RPC_FN_CONTINUATION_RECORD: u32 = 71;
const RPC_FN_GSP_SET_SYSTEM_INFO: u32 = 72;
const RPC_FN_SET_REGISTRY: u32 = 73;
const RPC_FN_GSP_RM_CONTROL: u32 = 76;
const RPC_FN_GSP_RM_ALLOC: u32 = 103;

// r570 RPC event IDs.
const RPC_EV_GSP_INIT_DONE: u32 = 0x1001;
const RPC_EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
const RPC_EV_POST_EVENT: u32 = 0x1003;
const RPC_EV_RC_TRIGGERED: u32 = 0x1004;
const RPC_EV_MMU_FAULT_QUEUED: u32 = 0x1005;
const RPC_EV_OS_ERROR_LOG: u32 = 0x1006;
const RPC_EV_UCODE_LIBOS_PRINT: u32 = 0x100C;
const RPC_EV_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100F;
const RPC_EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101C;
const RPC_EV_GSP_POST_NOCAT_RECORD: u32 = 0x1020;

// Firmware staging paths on ext4.
const FW_DIR: &str = "/cranos/nvfw";
const FW_ACR_BL: &str = "/cranos/nvfw/acr_bl.bin";
const FW_BOOTER_LOAD: &str = "/cranos/nvfw/booter_load.bin";
const FW_BOOTER_UNLOAD: &str = "/cranos/nvfw/booter_unload.bin";
const FW_BOOTLOADER: &str = "/cranos/nvfw/bootloader.bin";
const FW_GSP: &str = "/cranos/nvfw/gsp.bin";

const FWSEC_APPID_PROD: u8 = 0x85;
const FWSEC_CMD_FRTS: u32 = 0x15;
const FWSEC_CMD_SB: u32 = 0x19;
const FWSEC_APPIF_DMEMMAPPER: u32 = 4;

// Default ceiling of usable GDDR6 below top-of-VRAM GSP WPR2 (8,000 MiB on 8 GiB TU106M).
pub const DEFAULT_VRAM_TOTAL_BYTES: u64 = 0x1_F400_0000;

static GPU_READY: AtomicBool = AtomicBool::new(false);
static mut GPU_STATE: Option<NvGpuState> = None;

#[derive(Clone, Debug)]
struct FwsecDescV2 {
    #[expect(dead_code)]
    hdr: u32,
    hdr_size: u16,
    version: u8,
    stored_size: u32,
    interface_offset: u32,
    imem_phys_base: u32,
    imem_load_size: u32,
    imem_sec_base: u32,
    imem_sec_size: u32,
    dmem_offset: u32,
    dmem_phys_base: u32,
    dmem_load_size: u32,
    payload_offset: usize,
}

#[derive(Clone, Debug)]
struct VbiosImage {
    pci_rom_offset: u32,
    base_len: usize,
    ext_off: usize,
    bit_offset: usize,
    pmu_table_off: usize,
    pmu_entries: u8,
    desc_offset: usize,
    fwsec: FwsecDescV2,
    raw: Vec<u8>,
}

#[derive(Clone, Debug)]
struct HsBooterImage {
    nmem_base: u32,
    nmem_size: u32,
    imem_base_img: u32,
    imem_base: u32,
    imem_size: u32,
    dmem_base_img: u32,
    dmem_size: u32,
    boot_addr: u32,
    patched: Vec<u8>,
}

#[derive(Clone, Debug)]
struct WprLayout {
    fb_size: u64,
    vga_addr: u64,
    vga_size: u64,
    frts_addr: u64,
    frts_size: u64,
    boot_addr: u64,
    boot_size: u64,
    elf_addr: u64,
    elf_size: u64,
    heap_addr: u64,
    heap_size: u64,
    wpr2_addr: u64,
    wpr2_end: u64,
    non_wpr_addr: u64,
    non_wpr_size: u64,
}

struct NvGpuState {
    pci: GpuDeviceInfo,
    bar0: u64,
    chip_boot0: u32,
    chip_id: u32,
    saved_bar1_block: u32,
    layout: WprLayout,
    app_version: u32,
    // Coherent sysmem DMA buffers kept alive across GSP lifetime.
    wpr_meta_phys: u64,
    libos_args_phys: u64,
    loginit_phys: u64,
    logintr_phys: u64,
    logrm_phys: u64,
    cmdq_phys: u64,
    msgq_phys: u64,
    msgq_count: u32,
    cmdq_seq: u32,
    // Saved teardown firmware images.
    fwsec_sb_dma_phys: u64,
    fwsec_sb_desc: FwsecDescV2,
    acr_bl_code: Vec<u8>,
    acr_bl_boot_addr: u32,
    booter_unload: HsBooterImage,
    // Info filled from GET_GSP_STATIC_INFO.
    gpu_name: String,
    fb_bus_width: u32,
    l2_cache_size: u32,
    bar1_pde_base: u64,
    bar2_pde_base: u64,
    h_internal_client: u32,
    h_internal_device: u32,
    h_internal_subdevice: u32,
    seq_count: u32,
    init_ms: u64,
    gsp_running: bool,
    last_errors: Vec<String>,
    // Reusable GSP RPC transmit staging buffer (eliminates per-RPC 4-64 KiB heap allocs).
    rpc_tx_buf: Vec<u8>,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct FlcnBlDmemDescV2 {
    reserved: [u32; 4],
    signature: [u32; 4],
    ctx_dma: u32,
    code_dma_base: u64,
    non_sec_code_off: u32,
    non_sec_code_size: u32,
    sec_code_off: u32,
    sec_code_size: u32,
    code_entry_point: u32,
    data_dma_base: u64,
    data_size: u32,
    argc: u32,
    argv: u32,
}

const _: () = assert!(core::mem::size_of::<FlcnBlDmemDescV2>() == 84);

#[repr(C)]
#[derive(Clone, Copy)]
struct MsgqTxHeader {
    version: u32,
    size: u32,
    msg_size: u32,
    msg_count: u32,
    write_ptr: u32,
    flags: u32,
    rx_hdr_off: u32,
    entry_off: u32,
}

const _: () = assert!(core::mem::size_of::<MsgqTxHeader>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct LibosMemoryRegionInitArg {
    id8: u64,
    pa: u64,
    size: u64,
    kind: u8,
    loc: u8,
    pad: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArg>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct GspArgumentsCached {
    shared_mem_phys_addr: u64,
    page_table_entry_count: u32,
    _pad0: u32,
    cmd_queue_offset: u64,
    stat_queue_offset: u64,
    sr_old_level: u32,
    sr_flags: u32,
    sr_in_pm_transition: u8,
    _pad1: [u8; 3],
    gpu_instance: u32,
    b_dmem_stack: u8,
    _pad2: [u8; 7],
    profiler_pa: u64,
    profiler_size: u64,
}

const _: () = assert!(core::mem::size_of::<GspArgumentsCached>() == 72);

#[repr(C)]
#[derive(Clone, Copy)]
struct GspFwWprMeta {
    magic: u64,
    revision: u64,
    sysmem_addr_of_radix3_elf: u64,
    size_of_radix3_elf: u64,
    sysmem_addr_of_bootloader: u64,
    size_of_bootloader: u64,
    bootloader_code_offset: u64,
    bootloader_data_offset: u64,
    bootloader_manifest_offset: u64,
    sysmem_addr_of_signature: u64,
    size_of_signature: u64,
    gsp_fw_rsvd_start: u64,
    non_wpr_heap_offset: u64,
    non_wpr_heap_size: u64,
    gsp_fw_wpr_start: u64,
    gsp_fw_heap_offset: u64,
    gsp_fw_heap_size: u64,
    gsp_fw_offset: u64,
    boot_bin_offset: u64,
    frts_offset: u64,
    frts_size: u64,
    gsp_fw_wpr_end: u64,
    fb_size: u64,
    vga_workspace_offset: u64,
    vga_workspace_size: u64,
    boot_count: u64,
    partition_rpc_addr: u64,
    partition_rpc_req_off: u16,
    partition_rpc_rep_off: u16,
    elf_code_offset: u32,
    elf_data_offset: u32,
    elf_code_size: u32,
    elf_data_size: u32,
    ls_ucode_version: u32,
    gsp_fw_heap_vf_partition_count: u8,
    flags: u8,
    padding: [u8; 2],
    pmu_reserved_size: u32,
    verified: u64,
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);

#[inline]
const fn align_down_u64(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

#[inline]
const fn align_up_usize(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

#[inline]
fn rd_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let s = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("oob u16 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn rd_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let s = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("oob u32 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn rd_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let s = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("oob u64 read at {:#x} (len={:#x})", off, buf.len()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
fn wr_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn wr_u64_le(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn rd32(bar0: u64, reg: u32) -> u32 {
    unsafe { read_volatile((bar0 + reg as u64) as *const u32) }
}

#[inline]
fn wr32(bar0: u64, reg: u32, val: u32) {
    unsafe { write_volatile((bar0 + reg as u64) as *mut u32, val) }
}

#[inline]
fn mask32(bar0: u64, reg: u32, mask: u32, val: u32) -> u32 {
    let old = rd32(bar0, reg);
    wr32(bar0, reg, (old & !mask) | (val & mask));
    old
}

fn flush_dma_range(phys: u64, len: usize) {
    if phys == 0 || len == 0 {
        return;
    }
    fence(Ordering::SeqCst);
    let start = phys & !63u64;
    let end = (phys + len as u64 + 63) & !63u64;
    let mut addr = start;
    while addr < end {
        unsafe {
            asm!("clflush [{}]", in(reg) addr, options(nostack, preserves_flags));
        }
        addr += 64;
    }
    unsafe {
        asm!("mfence", options(nostack, preserves_flags));
    }
}

fn libos_id8(name: &str) -> u64 {
    let mut id = 0u64;
    for &b in name.as_bytes().iter().take(8) {
        id = (id << 8) | (b as u64);
    }
    id
}

fn chip_id_from_boot0(boot0: u32) -> u32 {
    (boot0 >> 20) & 0x1FF
}

fn vram_size_bytes(bar0: u64) -> u64 {
    let range = rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE);
    let lower_mag = (range >> 4) & 0x3F;
    let lower_scale = range & 0x0F;
    let bytes = (lower_mag as u64) << (lower_scale + 20);
    if (range & (1 << 30)) != 0 {
        bytes * 15 / 16
    } else {
        bytes
    }
}

pub(crate) fn vram_size_mib(bar0: u64) -> u64 {
    vram_size_bytes(bar0) >> 20
}

fn vga_workspace_addr(bar0: u64, fb_size: u64) -> u64 {
    let base = fb_size - 0x10_0000;
    let reg = rd32(bar0, NV_PDISP_VGA_WORKSPACE_BASE);
    if (reg & 0x0000_0008) == 0 {
        return base;
    }
    let addr = ((reg & 0xFFFF_FF00) as u64) << 8;
    if addr < base {
        fb_size - 0x2_0000
    } else {
        addr
    }
}

pub(crate) fn sensor_c() -> Option<f32> {
    // The host has the registers of a card in the GPU service for the doorbell. A read changes nothing there.
    gpu_bar0()
        .or_else(crate::nvgpu_exec::shared_bar0)
        .and_then(|bar0| cranos_runtime::power_policy::card_sensor_c(rd32(bar0, NV_THERM_SENSOR)))
}

/// Reads an arbitrary slice from VRAM through the 1 MiB BAR0 PRAMIN window (`0x700000`).
pub fn pramin_read(bar0: u64, vram_off: u64, dst: &mut [u8]) {
    let saved = rd32(bar0, NV_PBUS_BAR0_WINDOW);
    let mut off = 0usize;
    while off < dst.len() {
        let cur = vram_off + off as u64;
        let win_base = cur & !0xFFFFu64;
        let win_off = (cur - win_base) as usize;
        let chunk = (dst.len() - off).min(NV_PRAMIN_SIZE - win_off);
        wr32(bar0, NV_PBUS_BAR0_WINDOW, (win_base >> 16) as u32);
        let _ = rd32(bar0, NV_PBUS_BAR0_WINDOW);
        let src = (bar0 + NV_PRAMIN_BASE as u64 + win_off as u64) as *const u8;
        for i in 0..chunk {
            dst[off + i] = unsafe { read_volatile(src.add(i)) };
        }
        off += chunk;
    }
    wr32(bar0, NV_PBUS_BAR0_WINDOW, saved);
}

/// Writes an arbitrary slice into VRAM through the 1 MiB BAR0 PRAMIN window (`0x700000`).
pub fn pramin_write(bar0: u64, vram_off: u64, src: &[u8]) {
    let saved = rd32(bar0, NV_PBUS_BAR0_WINDOW);
    let mut off = 0usize;
    while off < src.len() {
        let cur = vram_off + off as u64;
        let win_base = cur & !0xFFFFu64;
        let win_off = (cur - win_base) as usize;
        let chunk = (src.len() - off).min(NV_PRAMIN_SIZE - win_off);
        wr32(bar0, NV_PBUS_BAR0_WINDOW, (win_base >> 16) as u32);
        let _ = rd32(bar0, NV_PBUS_BAR0_WINDOW);
        let dst = (bar0 + NV_PRAMIN_BASE as u64 + win_off as u64) as *mut u8;
        let mut i = 0usize;
        while i + 4 <= chunk && ((win_off + i) & 3) == 0 {
            let w = u32::from_le_bytes([
                src[off + i],
                src[off + i + 1],
                src[off + i + 2],
                src[off + i + 3],
            ]);
            unsafe { write_volatile(dst.add(i) as *mut u32, w) };
            i += 4;
        }
        while i < chunk {
            unsafe { write_volatile(dst.add(i), src[off + i]) };
            i += 1;
        }
        off += chunk;
    }
    fence(Ordering::SeqCst);
    wr32(bar0, NV_PBUS_BAR0_WINDOW, saved);
}

fn find_tu106m_pci() -> Result<GpuDeviceInfo, String> {
    let devs = ring0::gpu_devices();
    for d in &devs {
        if d.vendor == NVIDIA_VENDOR_ID && d.device == TU106M_DEVICE_ID {
            if !d.bar0_mapped_uc || d.bar0 == 0 {
                return Err(format!("TU106M BAR0 not mapped UC (bar0={:#x})", d.bar0));
            }
            return Ok(d.clone());
        }
    }
    Err(format!(
        "target GPU 10DE:1F14 (TU106M) not found ({} PCI display device(s) seen)",
        devs.len()
    ))
}

pub(crate) fn find_tu106m_pci_bar0() -> Option<u64> {
    let d = find_tu106m_pci().ok()?;
    let cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
    if (cmd & 0x0002) == 0 {
        return None;
    }
    Some(d.bar0)
}

pub(crate) fn probed_nv_arch() -> cranos_nv::NvArch {
    for d in ring0::gpu_devices() {
        if d.vendor == NVIDIA_VENDOR_ID {
            let arch = cranos_nv::NvArch::from_pci_device(d.device);
            if arch != cranos_nv::NvArch::Other {
                return arch;
            }
        }
    }
    cranos_nv::NvArch::TuringSm75
}

fn find_tu106m() -> Result<GpuDeviceInfo, String> {
    let d = find_tu106m_pci()?;
    let boot0 = rd32(d.bar0, NV_PMC_BOOT_0);
    let cid = chip_id_from_boot0(boot0);
    if cid != TU106_CHIP_ID {
        let pci_cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
        return Err(format!(
            "expected chip_id {:#x}, got {:#x} (BOOT_0={:#010x} pci_cmd={:#06x})",
            TU106_CHIP_ID, cid, boot0, pci_cmd
        ));
    }
    Ok(d)
}

fn read_ext4_file_all(path: &str) -> Result<Vec<u8>, String> {
    let (first, total) = ext4::read_file_range(path, 0, 4 * 1024 * 1024)
        .map_err(|e| format!("ext4 read '{}' failed: {}", path, e))?;
    let total_usize = total as usize;
    if first.len() >= total_usize {
        return Ok(first);
    }
    let mut out = Vec::with_capacity(total_usize);
    out.extend_from_slice(&first);
    while out.len() < total_usize {
        let off = out.len() as u64;
        let (chunk, _) = ext4::read_file_range(path, off, 4 * 1024 * 1024)
            .map_err(|e| format!("ext4 read '{}' @ {:#x} failed: {}", path, off, e))?;
        if chunk.is_empty() {
            return Err(format!(
                "short read on '{}': got {} / {} bytes",
                path,
                out.len(),
                total_usize
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn find_elf64_section<'a>(elf: &'a [u8], name: &str) -> Result<&'a [u8], String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7FELF" || elf[4] != 2 || elf[5] != 1 {
        return Err(String::from("invalid ELF64 header"));
    }
    let e_shoff = rd_u64_le(elf, 40)? as usize;
    let e_shentsize = rd_u16_le(elf, 58)? as usize;
    let e_shnum = rd_u16_le(elf, 60)? as usize;
    let e_shstrndx = rd_u16_le(elf, 62)? as usize;
    if e_shstrndx >= e_shnum || e_shentsize < 64 {
        return Err(String::from("invalid ELF64 section header table"));
    }
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = rd_u64_le(elf, shstr_hdr + 24)? as usize;
    let shstr_sz = rd_u64_le(elf, shstr_hdr + 32)? as usize;
    let shstr = elf
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| String::from("ELF64 shstrtab out of bounds"))?;
    let target = name.as_bytes();
    for i in 0..e_shnum {
        let hdr = e_shoff + i * e_shentsize;
        let sh_name = rd_u32_le(elf, hdr)? as usize;
        if sh_name >= shstr.len() {
            continue;
        }
        let end = shstr[sh_name..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| sh_name + p)
            .unwrap_or(shstr.len());
        if &shstr[sh_name..end] == target {
            let off = rd_u64_le(elf, hdr + 24)? as usize;
            let sz = rd_u64_le(elf, hdr + 32)? as usize;
            return elf
                .get(off..off + sz)
                .ok_or_else(|| format!("ELF64 section '{}' out of bounds", name));
        }
    }
    Err(format!("ELF64 section '{}' not found", name))
}

fn parse_vbios_from_prom(bar0: u64) -> Result<VbiosImage, String> {
    // Temporarily disable PCI ROM shadow so BAR0+0x300000 exposes raw SPI PROM.
    let saved_rom_ctrl = rd32(bar0, NV_XVE_ROM_CTRL);
    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl & !1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);

    let res = parse_vbios_from_prom_inner(bar0);

    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl | 1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);
    res
}

fn prom_rd8(bar0: u64, off: u32) -> u8 {
    let w = rd32(bar0, NV_PROM_DATA + (off & !3));
    ((w >> ((off & 3) * 8)) & 0xFF) as u8
}

fn prom_rd16(bar0: u64, off: u32) -> u16 {
    (prom_rd8(bar0, off) as u16) | ((prom_rd8(bar0, off + 1) as u16) << 8)
}

fn prom_rd32(bar0: u64, off: u32) -> u32 {
    if (off & 3) == 0 {
        rd32(bar0, NV_PROM_DATA + off)
    } else {
        (prom_rd16(bar0, off) as u32) | ((prom_rd16(bar0, off + 2) as u32) << 16)
    }
}

fn parse_vbios_from_prom_inner(bar0: u64) -> Result<VbiosImage, String> {
    let fixed0 = rd32(bar0, NV_PROM_DATA);
    let pci_rom_offset: u32 = if fixed0 == 0x4947_564E {
        // "NVGI" IFR header before PCI expansion ROM.
        let fixed1 = rd32(bar0, NV_PROM_DATA + 4);
        let ver = (fixed1 >> 8) & 0xFF;
        match ver {
            1 | 2 => {
                let data_size = (fixed1 >> 16) & 0x7FFF;
                prom_rd32(bar0, data_size + 4)
            }
            3 => {
                let fixed2 = rd32(bar0, NV_PROM_DATA + 8);
                let data_size = fixed2 & 0x000F_FFFF;
                let dir_off = prom_rd32(bar0, data_size) + 4096;
                let dir_sig = prom_rd32(bar0, dir_off);
                if dir_sig != 0x4452_4652 {
                    return Err(format!(
                        "bad IFR v3 ROM dir sig {:#010x} @ {:#x}",
                        dir_sig, dir_off
                    ));
                }
                prom_rd32(bar0, dir_off + 8)
            }
            _ => return Err(format!("unsupported IFR version {}", ver)),
        }
    } else {
        0
    };

    if (pci_rom_offset as usize) >= NV_PROM_SIZE {
        return Err(format!("pci_rom_offset {:#x} >= 1 MiB", pci_rom_offset));
    }
    let rom_sig = prom_rd16(bar0, pci_rom_offset);
    if rom_sig != 0xAA55 {
        return Err(format!(
            "missing 0xAA55 PCI ROM sig at PROM+{:#x} (got {:#06x}, fixed0={:#010x})",
            pci_rom_offset, rom_sig, fixed0
        ));
    }

    // Walk PCI ROM images following nouveau nvbios_image / nvbios_pcirTp / nvbios_npdeTp.
    let max_len = NV_PROM_SIZE - pci_rom_offset as usize;
    let mut off = 0usize;
    let mut base_len = 0usize;
    let mut ext_off = 0usize;
    let mut total_rom_len = 0usize;
    let mut img_log = String::with_capacity(256);

    for idx in 0..16 {
        if off + 0x20 > max_len {
            break;
        }
        let base = pci_rom_offset + off as u32;
        let sig = prom_rd16(bar0, base);
        if !matches!(sig, 0xAA55 | 0xBB77 | 0x4E56) {
            let _ = write!(img_log, "[stop@{off:#x}:sig={sig:#06x}]");
            break;
        }
        let pcir_rel = prom_rd16(bar0, base + 0x18) as usize;
        if pcir_rel == 0 || off + pcir_rel + 0x18 > max_len {
            let _ = write!(img_log, "[stop@{off:#x}:pcir_rel={pcir_rel:#x}]");
            break;
        }
        let pcir = base + pcir_rel as u32;
        let pcir_sig = prom_rd32(bar0, pcir);
        if !matches!(pcir_sig, 0x5249_4350 | 0x5349_4752 | 0x5344_504E) {
            let _ = write!(img_log, "[stop@{off:#x}:pcir={pcir_sig:#010x}]");
            break;
        }
        let pcir_hdr = prom_rd16(bar0, pcir + 0x0A) as usize;
        let mut img_len = (prom_rd16(bar0, pcir + 0x10) as usize) * 512;
        let code_type = prom_rd8(bar0, pcir + 0x14);
        let mut is_last = (prom_rd8(bar0, pcir + 0x15) & 0x80) != 0;

        if code_type == 0x70 {
            is_last = true;
        } else {
            let npde = ((pcir as usize + pcir_hdr + 0x0F) & !0x0F) as u32;
            if (npde - pci_rom_offset) as usize + 0x0C <= max_len
                && prom_rd32(bar0, npde) == 0x4544_504E
            {
                let nlen = (prom_rd16(bar0, npde + 0x08) as usize) * 512;
                if nlen > 0 {
                    img_len = nlen;
                }
                is_last = (prom_rd8(bar0, npde + 0x0A) & 0x80) != 0;
            }
        }
        let _ = write!(
            img_log,
            "#{idx}:{off:#x}+{img_len:#x}(sig={sig:#x},t={code_type:#x},last={}) ",
            is_last as u8
        );
        if img_len == 0 || off + img_len > max_len {
            break;
        }
        if code_type == 0x00 && base_len == 0 {
            base_len = img_len;
        } else if code_type == 0xE0 && ext_off == 0 {
            ext_off = off;
        }
        off += img_len;
        total_rom_len = off;
        if is_last {
            break;
        }
    }
    if total_rom_len == 0 {
        total_rom_len = max_len.min(0x8_0000);
    }
    let mut raw = vec![0u8; total_rom_len];
    for i in (0..total_rom_len).step_by(4) {
        let w = prom_rd32(bar0, pci_rom_offset + i as u32);
        let rem = (total_rom_len - i).min(4);
        raw[i..i + rem].copy_from_slice(&w.to_le_bytes()[..rem]);
    }

    // Locate "\xff\xb8BIT\x00" header inside the base image.
    let bit_sig = b"\xFF\xB8BIT\x00";
    let bit_offset = raw
        .windows(bit_sig.len())
        .position(|w| w == bit_sig)
        .ok_or_else(|| String::from("BIT header signature not found in VBIOS"))?;

    let bit_hdr_size = raw[bit_offset + 8] as usize;
    let bit_tok_size = raw[bit_offset + 9] as usize;
    let bit_tok_cnt = raw[bit_offset + 10] as usize;

    let mut falcon_table_ptr: Option<u32> = None;
    for i in 0..bit_tok_cnt {
        let e = bit_offset + bit_hdr_size + i * bit_tok_size;
        if e + 6 > raw.len() {
            break;
        }
        let tok_id = raw[e];
        let tok_ver = raw[e + 1];
        let tok_len = rd_u16_le(&raw, e + 2)?;
        let tok_ptr = rd_u16_le(&raw, e + 4)? as usize;
        if tok_id == 0x70 && tok_ver == 2 && tok_len >= 4 {
            falcon_table_ptr = Some(rd_u32_le(&raw, tok_ptr)?);
            break;
        }
    }
    let table_ptr = falcon_table_ptr
        .ok_or_else(|| String::from("BIT token 0x70 (FALCON_DATA v2) not found"))?
        as usize;

    // Candidate shift: when GOP (codeType 0x03) sits between base (0x00) and ext (0xE0),
    // expansion_rom_off = ext_off - base_len adjusts pointers referencing the concatenated image.
    let mut shifts = [0usize; 3];
    let mut nshifts = 0usize;
    if ext_off >= base_len && base_len > 0 {
        shifts[nshifts] = ext_off - base_len;
        nshifts += 1;
    }
    if nshifts == 0 || shifts[0] != 0 {
        shifts[nshifts] = 0;
        nshifts += 1;
    }
    if ext_off > 0 && shifts[..nshifts].iter().all(|&s| s != ext_off) {
        shifts[nshifts] = ext_off;
        nshifts += 1;
    }

    for &shift in &shifts[..nshifts] {
        let tbl = match table_ptr.checked_add(shift) {
            Some(v) if v + 4 <= raw.len() => v,
            _ => continue,
        };
        let t_ver = raw[tbl];
        let t_hdr = raw[tbl + 1] as usize;
        let t_len = raw[tbl + 2] as usize;
        let t_cnt = raw[tbl + 3] as usize;
        if t_ver != 1 || t_hdr < 4 || t_len < 6 || t_cnt == 0 || t_cnt > 64 {
            continue;
        }
        for j in 0..t_cnt {
            let ent = tbl + t_hdr + j * t_len;
            if ent + 6 > raw.len() {
                break;
            }
            let app_id = raw[ent];
            let desc_ptr = rd_u32_le(&raw, ent + 2)? as usize;
            if app_id != FWSEC_APPID_PROD {
                continue;
            }
            let doff = match desc_ptr.checked_add(shift) {
                Some(v) if v + 60 <= raw.len() => v,
                _ => continue,
            };
            let hdr = rd_u32_le(&raw, doff)?;
            if (hdr & 1) == 0 {
                continue;
            }
            let version = ((hdr >> 8) & 0xFF) as u8;
            let hdr_size = ((hdr >> 16) & 0xFFFF) as u16;
            if version != 2 || hdr_size < 52 || doff + hdr_size as usize > raw.len() {
                return Err(format!(
                    "FWSEC desc unexpected version={} hdr_size={} (hdr={:#010x}) @ {:#x}",
                    version, hdr_size, hdr, doff
                ));
            }
            let fwsec = FwsecDescV2 {
                hdr,
                hdr_size,
                version,
                stored_size: rd_u32_le(&raw, doff + 0x04)?,
                interface_offset: rd_u32_le(&raw, doff + 0x10)?,
                imem_phys_base: rd_u32_le(&raw, doff + 0x14)?,
                imem_load_size: rd_u32_le(&raw, doff + 0x18)?,
                imem_sec_base: rd_u32_le(&raw, doff + 0x20)?,
                imem_sec_size: rd_u32_le(&raw, doff + 0x24)?,
                dmem_offset: rd_u32_le(&raw, doff + 0x28)?,
                dmem_phys_base: rd_u32_le(&raw, doff + 0x2C)?,
                dmem_load_size: rd_u32_le(&raw, doff + 0x30)?,
                payload_offset: doff + hdr_size as usize,
            };
            let img_len = (fwsec.imem_load_size as usize + fwsec.dmem_load_size as usize)
                .max(fwsec.dmem_offset as usize + fwsec.dmem_load_size as usize);
            if fwsec.payload_offset + img_len > raw.len() {
                return Err(format!(
                    "FWSEC payload truncated: off={:#x} len={:#x} rom={:#x}",
                    fwsec.payload_offset,
                    img_len,
                    raw.len()
                ));
            }
            return Ok(VbiosImage {
                pci_rom_offset,
                base_len,
                ext_off,
                bit_offset,
                pmu_table_off: tbl,
                pmu_entries: t_cnt as u8,
                desc_offset: doff,
                fwsec,
                raw,
            });
        }
    }

    Err(format!(
        "FWSEC_PROD (0x85) not found in VBIOS (rom_off={:#x} rom_len={:#x} base_len={:#x} ext_off={:#x} bit={:#x} tbl_ptr={:#x} imgs={})",
        pci_rom_offset,
        raw.len(),
        base_len,
        ext_off,
        bit_offset,
        table_ptr,
        img_log
    ))
}

fn build_patched_fwsec_dma(
    vbios: &VbiosImage,
    init_cmd: u32,
    frts_addr: u64,
    frts_size: u64,
) -> Result<u64, String> {
    let d = &vbios.fwsec;
    let raw_len = (d.imem_load_size as usize + d.dmem_load_size as usize)
        .max(d.dmem_offset as usize + d.dmem_load_size as usize);
    let dma_len = align_up_usize(raw_len, GSP_PAGE_SIZE);
    let phys = mem::alloc_dma_zeroed(dma_len, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("failed to alloc DMA for FWSEC image"))?;
    let dst = unsafe { core::slice::from_raw_parts_mut(phys as *mut u8, dma_len) };
    dst[..raw_len].copy_from_slice(&vbios.raw[d.payload_offset..d.payload_offset + raw_len]);

    let dmem_base = d.dmem_offset as usize;
    let if_off = dmem_base + d.interface_offset as usize;
    if if_off + 4 > raw_len {
        return Err(format!("FWSEC appif out of range: {:#x}", if_off));
    }
    let ver = dst[if_off];
    let hdr_sz = dst[if_off + 1] as usize;
    let ent_len = dst[if_off + 2] as usize;
    let ent_cnt = dst[if_off + 3] as usize;
    if ver != 1 {
        return Err(format!("FWSEC appif version {} != 1", ver));
    }

    let mut patched = false;
    for i in 0..ent_cnt {
        let e = if_off + hdr_sz + i * ent_len;
        let id = rd_u32_le(dst, e)?;
        if id != FWSEC_APPIF_DMEMMAPPER {
            continue;
        }
        let mapper_dmem = rd_u32_le(dst, e + 4)? as usize;
        let m = dmem_base + mapper_dmem;
        if m + 0x38 > raw_len {
            return Err(format!("FWSEC dmemmapper out of range: {:#x}", m));
        }
        let sig = rd_u32_le(dst, m)?;
        let cmd_in_off = rd_u32_le(dst, m + 0x08)? as usize;
        kprintln!(
            "[nvgpu] fwsec dmemmapper sig={:#010x} @ {:#x} cmd_in={:#x} cmd={:#x}",
            sig,
            mapper_dmem,
            cmd_in_off,
            init_cmd
        );
        // Patch init_cmd at offset 0x2C inside nvfw_falcon_appif_dmemmapper.v3.
        wr_u32_le(dst, m + 0x2C, init_cmd);

        let c = dmem_base + cmd_in_off;
        if c + 44 > raw_len {
            return Err(format!("FWSEC cmd_in_buffer out of range: {:#x}", c));
        }
        // read_vbios (24 bytes): ver=1, hdr=24, addr=0, size=0, flags=2
        wr_u32_le(dst, c, 1);
        wr_u32_le(dst, c + 4, 24);
        wr_u64_le(dst, c + 8, 0);
        wr_u32_le(dst, c + 16, 0);
        wr_u32_le(dst, c + 20, 2);
        if init_cmd == FWSEC_CMD_FRTS {
            // frts_region (20 bytes): ver=1, hdr=20, addr=frts>>12, size=size>>12, type=2 (FB)
            wr_u32_le(dst, c + 24, 1);
            wr_u32_le(dst, c + 28, 20);
            wr_u32_le(dst, c + 32, (frts_addr >> 12) as u32);
            wr_u32_le(dst, c + 36, (frts_size >> 12) as u32);
            wr_u32_le(dst, c + 40, 2);
        }
        patched = true;
        break;
    }
    if !patched {
        return Err(String::from("FWSEC DMEMMAPPER app interface not found"));
    }
    flush_dma_range(phys, dma_len);
    Ok(phys)
}

fn parse_acr_bl(blob: &[u8]) -> Result<(Vec<u8>, u32), String> {
    let magic = rd_u32_le(blob, 0)?;
    if magic != 0x10DE {
        return Err(format!("bad acr_bl magic {:#x}", magic));
    }
    let hdr_off = rd_u32_le(blob, 12)? as usize;
    let data_off = rd_u32_le(blob, 16)? as usize;
    let start_tag = rd_u32_le(blob, hdr_off)?;
    let code_off = rd_u32_le(blob, hdr_off + 8)? as usize;
    let code_size = rd_u32_le(blob, hdr_off + 12)? as usize;
    let code = blob
        .get(data_off + code_off..data_off + code_off + code_size)
        .ok_or_else(|| String::from("acr_bl code slice out of bounds"))?;
    Ok((code.to_vec(), start_tag << 8))
}

fn parse_hs_booter(name: &str, blob: &[u8]) -> Result<HsBooterImage, String> {
    let magic = rd_u32_le(blob, 0)?;
    if magic != 0x10DE {
        return Err(format!("bad {} magic {:#x}", name, magic));
    }
    let hdr_off = rd_u32_le(blob, 12)? as usize;
    let data_off = rd_u32_le(blob, 16)? as usize;
    let data_sz = rd_u32_le(blob, 20)? as usize;

    let sig_prod_off = rd_u32_le(blob, hdr_off)? as usize;
    let sig_prod_sz = rd_u32_le(blob, hdr_off + 4)? as usize;
    let patch_loc_ptr = rd_u32_le(blob, hdr_off + 8)? as usize;
    let patch_sig_ptr = rd_u32_le(blob, hdr_off + 12)? as usize;
    let num_sig_ptr = rd_u32_le(blob, hdr_off + 24)? as usize;
    let lhdr_off = rd_u32_le(blob, hdr_off + 28)? as usize;

    let loc = rd_u32_le(blob, patch_loc_ptr)? as usize;
    let sig_idx_off = rd_u32_le(blob, patch_sig_ptr)? as usize;
    let cnt = rd_u32_le(blob, num_sig_ptr)? as usize;
    if cnt == 0 || sig_prod_sz == 0 {
        return Err(format!("{} invalid sig count/size", name));
    }
    let sig_len = sig_prod_sz / cnt;
    let sig_src = sig_prod_off + sig_idx_off;

    let mut patched = blob
        .get(data_off..data_off + data_sz)
        .ok_or_else(|| format!("{} data slice out of bounds", name))?
        .to_vec();
    let sig_bytes = blob
        .get(sig_src..sig_src + sig_len)
        .ok_or_else(|| format!("{} sig slice out of bounds", name))?;
    if loc + sig_len > patched.len() {
        return Err(format!(
            "{} sig patch loc {:#x}+{} > {:#x}",
            name,
            loc,
            sig_len,
            patched.len()
        ));
    }
    patched[loc..loc + sig_len].copy_from_slice(sig_bytes);

    let os_code_off = rd_u32_le(blob, lhdr_off)?;
    let os_code_sz = rd_u32_le(blob, lhdr_off + 4)?;
    let os_data_off = rd_u32_le(blob, lhdr_off + 8)?;
    let os_data_sz = rd_u32_le(blob, lhdr_off + 12)?;
    let app0_off = rd_u32_le(blob, lhdr_off + 20)?;
    let app0_sz = rd_u32_le(blob, lhdr_off + 24)?;

    Ok(HsBooterImage {
        nmem_base: os_code_off,
        nmem_size: os_code_sz,
        imem_base_img: os_code_sz,
        imem_base: app0_off,
        imem_size: app0_sz,
        dmem_base_img: os_data_off,
        dmem_size: os_data_sz,
        boot_addr: os_code_off,
        patched,
    })
}

fn falcon_wait_scrub(bar0: u64, base: u32) -> Result<(), String> {
    let _ = mask32(bar0, base + FLCN_MAILBOX0, 0, 0);
    let start = cpu::now_nanos();
    while (rd32(bar0, base + FLCN_DMACTL) & 0x6) != 0 {
        if cpu::now_nanos().saturating_sub(start) > 100_000_000 {
            return Err(format!(
                "falcon {:#x} mem scrub timeout (DMACTL={:#010x})",
                base,
                rd32(bar0, base + FLCN_DMACTL)
            ));
        }
        cpu::busy_wait_us(5);
    }
    Ok(())
}

fn falcon_reset_eng(bar0: u64, base: u32) -> Result<(), String> {
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 1);
    cpu::busy_wait_us(20);
    mask32(bar0, base + FLCN_ENGCTL_RESET, 1, 0);
    falcon_wait_scrub(bar0, base)
}

fn falcon_full_reset(bar0: u64, base: u32, chip_boot0: u32) -> Result<(), String> {
    mask32(bar0, base + FLCN_ITFEN, 0x3, 0);
    wr32(bar0, base + FLCN_IRQMCLR, 0xFFFF_FFFF);
    falcon_reset_eng(bar0, base)?;
    falcon_reset_eng(bar0, base)?;
    wr32(bar0, base + FLCN_RM, chip_boot0);
    Ok(())
}

fn falcon_pio_wr_imem(bar0: u64, base: u32, dst: u32, src: &[u8], mut tag: u16, sec: bool) {
    let sec_bit = if sec { 1u32 << 28 } else { 0 };
    wr32(bar0, base + FLCN_IMEMC0, sec_bit | (1u32 << 24) | dst);
    for chunk in src.chunks(256) {
        wr32(bar0, base + FLCN_IMEMT0, tag as u32);
        tag = tag.wrapping_add(1);
        for w in chunk.as_chunks::<4>().0 {
            wr32(bar0, base + FLCN_IMEMD0, u32::from_le_bytes(*w));
        }
    }
}

fn falcon_pio_wr_dmem(bar0: u64, base: u32, dst: u32, src: &[u8]) {
    wr32(bar0, base + FLCN_DMEMC0, (1u32 << 24) | dst);
    for w in src.as_chunks::<4>().0 {
        wr32(bar0, base + FLCN_DMEMD0, u32::from_le_bytes(*w));
    }
}

fn falcon_start_cpu(bar0: u64, base: u32) {
    if (rd32(bar0, base + FLCN_CPUCTL) & 0x40) != 0 {
        wr32(bar0, base + FLCN_CPUCTL_ALIAS, 0x2);
    } else {
        wr32(bar0, base + FLCN_CPUCTL, 0x2);
    }
}

fn falcon_wait_halt(bar0: u64, base: u32, timeout_ms: u64) -> Result<(), String> {
    let start = cpu::now_nanos();
    let limit = timeout_ms * 1_000_000;
    while (rd32(bar0, base + FLCN_CPUCTL) & 0x10) == 0 {
        if cpu::now_nanos().saturating_sub(start) > limit {
            return Err(format!(
                "falcon {:#x} halt timeout (CPUCTL={:#010x} SCTL={:#010x} MB0={:#010x} MB1={:#010x})",
                base,
                rd32(bar0, base + FLCN_CPUCTL),
                rd32(bar0, base + FLCN_SCTL),
                rd32(bar0, base + FLCN_MAILBOX0),
                rd32(bar0, base + FLCN_MAILBOX1),
            ));
        }
        cpu::busy_wait_us(50);
    }
    Ok(())
}

fn gsp_riscv_active(bar0: u64) -> bool {
    (rd32(
        bar0,
        NV_PGSP_BASE + NV_PGSP_RISCV_OFFSET + NV_PGSP_RISCV_ACTIVE,
    ) & 1)
        != 0
}

fn run_fwsec_on_gsp(
    bar0: u64,
    chip_boot0: u32,
    fw_phys: u64,
    desc: &FwsecDescV2,
    acr_code: &[u8],
    acr_boot_addr: u32,
    label: &str,
) -> Result<(), String> {
    falcon_full_reset(bar0, NV_PGSP_BASE, chip_boot0)?;
    mask32(bar0, NV_PGSP_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
    wr32(bar0, NV_PGSP_BASE + FLCN_DMACTL, 0);

    let hwcfg = rd32(bar0, NV_PGSP_BASE + FLCN_HWCFG);
    let code_limit = (hwcfg & 0x1FF) << 8;
    let boot_sz = acr_code.len() as u32;
    if boot_sz == 0 || boot_sz > code_limit || (boot_sz & 0xFF) != 0 {
        return Err(format!(
            "{}: invalid acr_bl size {:#x} vs IMEM {:#x}",
            label, boot_sz, code_limit
        ));
    }

    // Load acr/bl at top of GSP IMEM with virtual start_tag.
    falcon_pio_wr_imem(
        bar0,
        NV_PGSP_BASE,
        code_limit - boot_sz,
        acr_code,
        (acr_boot_addr >> 8) as u16,
        false,
    );

    let bl_desc = FlcnBlDmemDescV2 {
        reserved: [0; 4],
        signature: [0; 4],
        ctx_dma: FALCON_DMAIDX_PHYS_SYS_NCOH,
        code_dma_base: fw_phys,
        non_sec_code_off: desc.imem_phys_base,
        non_sec_code_size: desc.imem_load_size.saturating_sub(desc.imem_sec_size),
        sec_code_off: desc.imem_sec_base,
        sec_code_size: desc.imem_sec_size,
        code_entry_point: 0,
        data_dma_base: fw_phys + desc.dmem_offset as u64,
        data_size: desc.dmem_load_size,
        argc: 0,
        argv: 0,
    };
    mask32(
        bar0,
        NV_PGSP_BASE + FLCN_FBIF_TRANSCFG_BASE + FALCON_DMAIDX_PHYS_SYS_NCOH * 4,
        0x7,
        0x5,
    );
    let bl_bytes = unsafe {
        core::slice::from_raw_parts(
            &bl_desc as *const FlcnBlDmemDescV2 as *const u8,
            core::mem::size_of::<FlcnBlDmemDescV2>(),
        )
    };
    falcon_pio_wr_dmem(bar0, NV_PGSP_BASE, 0, bl_bytes);

    fence(Ordering::SeqCst);
    wr32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0, 0);
    wr32(bar0, NV_PGSP_BASE + FLCN_BOOTVEC, acr_boot_addr);
    wr32(bar0, NV_PGSP_BASE + FLCN_CPUCTL, 0x2);

    falcon_wait_halt(bar0, NV_PGSP_BASE, 2000)?;
    let mb0 = rd32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0);
    let mb1 = rd32(bar0, NV_PGSP_BASE + FLCN_MAILBOX1);
    if mb0 != 0 {
        return Err(format!(
            "{}: mailbox error MB0={:#010x} MB1={:#010x} SCTL={:#010x}",
            label,
            mb0,
            mb1,
            rd32(bar0, NV_PGSP_BASE + FLCN_SCTL)
        ));
    }
    Ok(())
}

fn run_hs_booter_on_sec2(
    bar0: u64,
    chip_boot0: u32,
    fw: &HsBooterImage,
    mbox0: u32,
    mbox1: u32,
    label: &str,
) -> Result<(), String> {
    falcon_full_reset(bar0, NV_PSEC_BASE, chip_boot0)?;
    mask32(bar0, NV_PSEC_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
    wr32(bar0, NV_PSEC_BASE + FLCN_DMACTL, 0);

    if fw.nmem_size > 0 {
        let s = &fw.patched[0..fw.nmem_size as usize];
        falcon_pio_wr_imem(
            bar0,
            NV_PSEC_BASE,
            fw.nmem_base,
            s,
            (fw.nmem_base >> 8) as u16,
            false,
        );
    }
    if fw.imem_size > 0 {
        let s = &fw.patched[fw.imem_base_img as usize..(fw.imem_base_img + fw.imem_size) as usize];
        falcon_pio_wr_imem(
            bar0,
            NV_PSEC_BASE,
            fw.imem_base,
            s,
            (fw.imem_base >> 8) as u16,
            true,
        );
    }
    if fw.dmem_size > 0 {
        let s = &fw.patched[fw.dmem_base_img as usize..(fw.dmem_base_img + fw.dmem_size) as usize];
        falcon_pio_wr_dmem(bar0, NV_PSEC_BASE, 0, s);
    }

    fence(Ordering::SeqCst);
    wr32(bar0, NV_PSEC_BASE + FLCN_MAILBOX0, mbox0);
    wr32(bar0, NV_PSEC_BASE + FLCN_MAILBOX1, mbox1);
    wr32(bar0, NV_PSEC_BASE + FLCN_BOOTVEC, fw.boot_addr);
    wr32(bar0, NV_PSEC_BASE + FLCN_CPUCTL, 0x2);

    falcon_wait_halt(bar0, NV_PSEC_BASE, 4000)?;
    let out0 = rd32(bar0, NV_PSEC_BASE + FLCN_MAILBOX0);
    let out1 = rd32(bar0, NV_PSEC_BASE + FLCN_MAILBOX1);
    if out0 != 0 {
        return Err(format!(
            "{}: SEC2 error MB0={:#010x} MB1={:#010x} SCTL={:#010x} DBG={:#010x}",
            label,
            out0,
            out1,
            rd32(bar0, NV_PSEC_BASE + FLCN_SCTL),
            rd32(bar0, NV_PSEC_BASE + 0x408),
        ));
    }
    Ok(())
}

fn build_radix3_for_image(img: &[u8]) -> Result<u64, String> {
    let img_pages = img.len().div_ceil(GSP_PAGE_SIZE);
    let lvl2_pages = (img_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let lvl1_pages = 1usize;
    let lvl0_pages = 1usize;
    if lvl2_pages > 512 {
        return Err(format!(
            "GSP image too large for radix3 ({} pages)",
            img_pages
        ));
    }

    let total_pages = lvl0_pages + lvl1_pages + lvl2_pages + img_pages;
    let total_bytes = total_pages * GSP_PAGE_SIZE;
    let base_phys = mem::alloc_dma_zeroed(total_bytes, GSP_PAGE_SIZE).ok_or_else(|| {
        format!(
            "failed to alloc {} MiB DMA for GSP radix3",
            total_bytes >> 20
        )
    })?;

    let lvl0_phys = base_phys;
    let lvl1_phys = base_phys + GSP_PAGE_SIZE as u64;
    let lvl2_phys = base_phys + 2 * GSP_PAGE_SIZE as u64;
    let img_phys = base_phys + (2 + lvl2_pages) as u64 * GSP_PAGE_SIZE as u64;

    unsafe {
        *(lvl0_phys as *mut u64) = lvl1_phys;
        let l1 = core::slice::from_raw_parts_mut(lvl1_phys as *mut u64, lvl2_pages);
        for (i, slot) in l1.iter_mut().enumerate() {
            *slot = lvl2_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        let l2 = core::slice::from_raw_parts_mut(lvl2_phys as *mut u64, img_pages);
        for (i, slot) in l2.iter_mut().enumerate() {
            *slot = img_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        core::ptr::copy_nonoverlapping(img.as_ptr(), img_phys as *mut u8, img.len());
    }
    flush_dma_range(base_phys, total_bytes);
    Ok(lvl0_phys)
}

fn compute_wpr_layout(bar0: u64, fb_size: u64, boot_sz: u64, elf_sz: u64) -> WprLayout {
    let vga_addr = vga_workspace_addr(bar0, fb_size);
    let vga_size = fb_size - vga_addr;
    let wpr2_end = align_down_u64(vga_addr, 0x2_0000);
    let frts_size = 0x10_0000u64;
    let frts_addr = wpr2_end - frts_size;
    let boot_addr = align_down_u64(frts_addr - boot_sz, 0x1000);
    let elf_addr = align_down_u64(boot_addr - elf_sz, 0x1_0000);

    let fb_gb = fb_size.div_ceil(1u64 << 30);
    let raw_heap = GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2
        + GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X
        + align_up_u64(GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB * fb_gb, 1 << 20)
        + align_up_u64(GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE, 1 << 20);
    let want_heap = raw_heap.max(GSP_FW_HEAP_MIN_LIBOS2);
    let heap_addr = align_down_u64(elf_addr - want_heap, 0x10_0000);
    let heap_size = align_down_u64(elf_addr - heap_addr, 0x10_0000);

    let wpr2_addr = align_down_u64(
        heap_addr - core::mem::size_of::<GspFwWprMeta>() as u64,
        0x10_0000,
    );
    let non_wpr_size = 0x10_0000u64;
    let non_wpr_addr = wpr2_addr - non_wpr_size;

    WprLayout {
        fb_size,
        vga_addr,
        vga_size,
        frts_addr,
        frts_size,
        boot_addr,
        boot_size: boot_sz,
        elf_addr,
        elf_size: elf_sz,
        heap_addr,
        heap_size,
        wpr2_addr,
        wpr2_end,
        non_wpr_addr,
        non_wpr_size,
    }
}

fn fill_libos_log_ptes(phys: u64, size: usize) {
    let pages = size / GSP_PAGE_SIZE;
    unsafe {
        write_volatile(phys as *mut u64, 0);
        let ptes = core::slice::from_raw_parts_mut((phys + 8) as *mut u64, pages);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    flush_dma_range(phys, GSP_PAGE_SIZE);
}

impl NvGpuState {
    fn cmdq_wptr(&self) -> u32 {
        unsafe { read_volatile((self.cmdq_phys + 16) as *const u32) }
    }

    fn set_cmdq_wptr(&self, v: u32) {
        unsafe { write_volatile((self.cmdq_phys + 16) as *mut u32, v) }
    }

    fn cmdq_rptr(&self) -> u32 {
        // RX read pointer for host->GSP cmdq lives inside msgq page 0 at rxHdrOff (32).
        unsafe { read_volatile((self.msgq_phys + 32) as *const u32) }
    }

    fn msgq_wptr(&self) -> u32 {
        unsafe { read_volatile((self.msgq_phys + 16) as *const u32) }
    }

    fn msgq_rptr(&self) -> u32 {
        // RX read pointer for GSP->host msgq lives inside cmdq page 0 at rxHdrOff (32).
        unsafe { read_volatile((self.cmdq_phys + 32) as *const u32) }
    }

    fn set_msgq_rptr(&self, v: u32) {
        unsafe { write_volatile((self.cmdq_phys + 32) as *mut u32, v) }
    }

    fn send_rpc_record_parts(
        &mut self,
        func: u32,
        prefix: &[u8],
        body: &[u8],
    ) -> Result<(), String> {
        let total_len =
            encode_gsp_rpc_record(&mut self.rpc_tx_buf, self.cmdq_seq, func, prefix, body)
                .ok_or_else(|| {
                    format!(
                        "RPC record too large: payload={} bytes",
                        prefix.len() + body.len()
                    )
                })?;

        self.cmdq_seq = self.cmdq_seq.wrapping_add(1);

        let mut wptr = self.cmdq_wptr();
        let cnt = self.msgq_count;
        let mut src_off = 0usize;
        while src_off < total_len {
            let wait_start = cpu::now_nanos();
            let free = loop {
                let rptr = self.cmdq_rptr();
                let mut f = rptr + cnt - wptr - 1;
                if f >= cnt {
                    f -= cnt;
                }
                if f >= 1 {
                    break f;
                }
                if cpu::now_nanos().saturating_sub(wait_start) > 4_000_000_000 {
                    return Err(format!("cmdq full timeout (func={})", func));
                }
                cpu::busy_wait_us(10);
            };
            let step = free.min(cnt - wptr) as usize;
            let bytes = (total_len - src_off).min(step * GSP_PAGE_SIZE);
            let dst_phys =
                self.cmdq_phys + GSP_PAGE_SIZE as u64 + (wptr as u64) * GSP_PAGE_SIZE as u64;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.rpc_tx_buf.as_ptr().add(src_off),
                    dst_phys as *mut u8,
                    bytes,
                );
            }
            flush_dma_range(dst_phys, bytes);
            wptr = (wptr + (bytes / GSP_PAGE_SIZE) as u32) % cnt;
            src_off += bytes;
        }

        fence(Ordering::SeqCst);
        self.set_cmdq_wptr(wptr);
        flush_dma_range(self.cmdq_phys, 64);
        wr32(self.bar0, NV_PGSP_QUEUE_HEAD0, 0);
        Ok(())
    }

    fn send_rpc_with_prefix(
        &mut self,
        func: u32,
        prefix: &[u8],
        body: &[u8],
    ) -> Result<(), String> {
        let max_chunk = GSP_MSG_MAX_PAGES * GSP_PAGE_SIZE - GSP_MSG_HDR_SIZE - GSP_RPC_HDR_SIZE;
        let first_prefix = prefix.len().min(max_chunk);
        let first_body = body.len().min(max_chunk - first_prefix);
        self.send_rpc_record_parts(func, &prefix[..first_prefix], &body[..first_body])?;
        let mut p_off = first_prefix;
        let mut b_off = first_body;
        while p_off < prefix.len() || b_off < body.len() {
            let p_take = (prefix.len() - p_off).min(max_chunk);
            let b_take = (body.len() - b_off).min(max_chunk - p_take);
            self.send_rpc_record_parts(
                RPC_FN_CONTINUATION_RECORD,
                &prefix[p_off..p_off + p_take],
                &body[b_off..b_off + b_take],
            )?;
            p_off += p_take;
            b_off += b_take;
        }
        Ok(())
    }

    fn send_rpc(&mut self, func: u32, payload: &[u8]) -> Result<(), String> {
        self.send_rpc_with_prefix(func, &[], payload)
    }

    fn recv_one_elem(&self, timeout_ms: u64) -> Result<(u32, u32, Vec<u8>), String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;
        let cnt = self.msgq_count;
        let rptr = self.msgq_rptr();

        // Wait for at least 1 page.
        loop {
            fence(Ordering::SeqCst);
            let wptr = self.msgq_wptr();
            if wptr != rptr {
                break;
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                return Err(String::from("timeout waiting for GSP msgq entry"));
            }
            cpu::busy_wait_us(20);
        }

        let first_phys =
            self.msgq_phys + GSP_PAGE_SIZE as u64 + (rptr as u64) * GSP_PAGE_SIZE as u64;
        let elem_count = unsafe { read_volatile((first_phys + 40) as *const u32) };
        let rpc_len = unsafe { read_volatile((first_phys + 0x30 + 8) as *const u32) } as usize;
        let rpc_fn = unsafe { read_volatile((first_phys + 0x30 + 12) as *const u32) };
        let rpc_res = unsafe { read_volatile((first_phys + 0x30 + 16) as *const u32) };

        let pages = align_up_usize(GSP_MSG_HDR_SIZE + rpc_len, GSP_PAGE_SIZE) / GSP_PAGE_SIZE;
        let advance = if elem_count > 0 && (elem_count as usize) < cnt as usize {
            elem_count.max(pages as u32)
        } else {
            pages as u32
        };
        if rpc_len < GSP_RPC_HDR_SIZE || advance == 0 || advance >= cnt {
            return Err(format!(
                "corrupt msgq element: fn={:#x} len={:#x} elem={} rptr={} wptr={}",
                rpc_fn,
                rpc_len,
                elem_count,
                rptr,
                self.msgq_wptr()
            ));
        }

        // Wait until all pages of this element are published.
        loop {
            fence(Ordering::SeqCst);
            let wptr = self.msgq_wptr();
            let mut used = wptr + cnt - rptr;
            if used >= cnt {
                used -= cnt;
            }
            if used >= advance {
                break;
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                return Err(format!(
                    "timeout waiting for multi-page RPC fn={:#x} ({}/{})",
                    rpc_fn, used, advance
                ));
            }
            cpu::busy_wait_us(20);
        }

        let payload_len = rpc_len - GSP_RPC_HDR_SIZE;
        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            let hdr_total = GSP_MSG_HDR_SIZE + GSP_RPC_HDR_SIZE;
            let tail_avail = ((cnt - rptr) as usize) * GSP_PAGE_SIZE - hdr_total;
            let first_copy = payload_len.min(tail_avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (first_phys + hdr_total as u64) as *const u8,
                    payload.as_mut_ptr(),
                    first_copy,
                );
                if first_copy < payload_len {
                    let wrap_phys = self.msgq_phys + GSP_PAGE_SIZE as u64;
                    core::ptr::copy_nonoverlapping(
                        wrap_phys as *const u8,
                        payload.as_mut_ptr().add(first_copy),
                        payload_len - first_copy,
                    );
                }
            }
        }

        let next_rptr = (rptr + advance) % cnt;
        fence(Ordering::SeqCst);
        self.set_msgq_rptr(next_rptr);
        flush_dma_range(self.cmdq_phys, 64);

        Ok((rpc_fn, rpc_res, payload))
    }

    fn wait_rpc(
        &mut self,
        want_fn: u32,
        expected_payload_min: usize,
        timeout_ms: u64,
    ) -> Result<Vec<u8>, String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;

        loop {
            let elapsed = cpu::now_nanos().saturating_sub(start);
            if elapsed >= limit {
                return Err(format!(
                    "timeout waiting for RPC/event {:#x} | {}",
                    want_fn,
                    self.diag_string()
                ));
            }
            let rem_ms = ((limit - elapsed) / 1_000_000).max(1);
            let (func, res, mut payload) = self.recv_one_elem(rem_ms)?;

            // Assemble continuation records if the expected payload exceeds 16 pages.
            while func == want_fn && payload.len() < expected_payload_min {
                let (cfn, cres, cdata) = self.recv_one_elem(2000)?;
                if cfn != RPC_FN_CONTINUATION_RECORD {
                    return Err(format!(
                        "expected CONTINUATION_RECORD for {:#x}, got {:#x}",
                        want_fn, cfn
                    ));
                }
                if cres != 0 {
                    return Err(format!(
                        "continuation RPC {:#x} failed: {:#x}",
                        want_fn, cres
                    ));
                }
                payload.extend_from_slice(&cdata);
            }

            if res != 0 {
                return Err(format!(
                    "RPC {:#x} returned error status {:#x} | {}",
                    func,
                    res,
                    self.diag_string()
                ));
            }

            if func == want_fn {
                return Ok(payload);
            }

            match func {
                RPC_EV_GSP_RUN_CPU_SEQUENCER => {
                    self.seq_count += 1;
                    self.run_cpu_sequencer(&payload)?;
                }
                RPC_EV_OS_ERROR_LOG => {
                    let msg_bytes = payload.get(12..).unwrap_or(&[]);
                    let end = msg_bytes
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(msg_bytes.len());
                    let s = core::str::from_utf8(&msg_bytes[..end]).unwrap_or("<non-utf8>");
                    kprintln!("[nvgpu] GSP OS_ERROR_LOG: {}", s);
                    if self.last_errors.len() < 8 {
                        self.last_errors.push(String::from(s));
                    }
                }
                RPC_EV_MMU_FAULT_QUEUED | RPC_EV_RC_TRIGGERED => {
                    kprintln!(
                        "[nvgpu] GSP fault/RC event {:#x} (len={})",
                        func,
                        payload.len()
                    );
                    if self.last_errors.len() < 8 {
                        self.last_errors.push(format!("event {:#x}", func));
                    }
                }
                RPC_EV_POST_EVENT
                | RPC_EV_UCODE_LIBOS_PRINT
                | RPC_EV_PERF_BRIDGELESS_INFO_UPDATE
                | RPC_EV_GSP_LOCKDOWN_NOTICE
                | RPC_EV_GSP_POST_NOCAT_RECORD => {}
                _ => {
                    kprintln!(
                        "[nvgpu] unhandled GSP event {:#x} len={}",
                        func,
                        payload.len()
                    );
                }
            }
        }
    }

    fn run_cpu_sequencer(&self, payload: &[u8]) -> Result<(), String> {
        if payload.len() < 40 {
            return Err(format!("short cpu_sequencer payload: {}", payload.len()));
        }
        let buf_dwords = rd_u32_le(payload, 0)? as usize;
        let cmd_index = rd_u32_le(payload, 4)? as usize;
        let cmds_bytes = &payload[40..];
        let avail_dwords = cmds_bytes.len() / 4;
        let count = cmd_index.min(avail_dwords);
        kprintln!(
            "[nvgpu] RUN_CPU_SEQUENCER #{} (buf_dw={} cmd_index={} avail_dw={})",
            self.seq_count,
            buf_dwords,
            cmd_index,
            avail_dwords
        );

        let dw = |i: usize| -> Result<u32, String> { rd_u32_le(cmds_bytes, i * 4) };
        let mut ptr = 0usize;
        while ptr < count {
            let op = dw(ptr)?;
            ptr += 1;
            match op {
                0 => {
                    // REG_WRITE: addr, val
                    let addr = dw(ptr)?;
                    let val = dw(ptr + 1)?;
                    ptr += 2;
                    wr32(self.bar0, addr, val);
                }
                1 => {
                    // REG_MODIFY: addr, mask, val (matches r535_nvrm_gsp.h & r535_gsp.c!)
                    let addr = dw(ptr)?;
                    let mask = dw(ptr + 1)?;
                    let val = dw(ptr + 2)?;
                    ptr += 3;
                    let old = rd32(self.bar0, addr);
                    wr32(self.bar0, addr, (old & !mask) | (val & mask));
                }
                2 => {
                    // REG_POLL: addr, mask, val, timeout_us, error
                    let addr = dw(ptr)?;
                    let mask = dw(ptr + 1)?;
                    let val = dw(ptr + 2)?;
                    let timeout_us = dw(ptr + 3)?;
                    let _err = dw(ptr + 4)?;
                    ptr += 5;
                    let limit_us = if timeout_us == 0 {
                        4_000_000u64
                    } else {
                        timeout_us as u64
                    };
                    let _ = rd32(self.bar0, addr);
                    let start = cpu::now_nanos();
                    while (rd32(self.bar0, addr) & mask) != val {
                        if cpu::now_nanos().saturating_sub(start) > limit_us * 1000 {
                            kprintln!(
                                "[nvgpu] seq poll warn: reg={:#x} mask={:#x} want={:#x} got={:#x}",
                                addr,
                                mask,
                                val,
                                rd32(self.bar0, addr)
                            );
                            break;
                        }
                        cpu::busy_wait_us(5);
                    }
                }
                3 => {
                    // DELAY_US: val
                    let us = dw(ptr)?;
                    ptr += 1;
                    cpu::busy_wait_us(us as u64);
                }
                4 => {
                    // REG_STORE: addr, index
                    let addr = dw(ptr)?;
                    let _idx = dw(ptr + 1)?;
                    ptr += 2;
                    let _ = rd32(self.bar0, addr);
                }
                5 => {
                    // CORE_RESET
                    falcon_full_reset(self.bar0, NV_PGSP_BASE, self.chip_boot0)?;
                    mask32(self.bar0, NV_PGSP_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
                    wr32(self.bar0, NV_PGSP_BASE + FLCN_DMACTL, 0);
                }
                6 => {
                    // CORE_START
                    falcon_start_cpu(self.bar0, NV_PGSP_BASE);
                }
                7 => {
                    // CORE_WAIT_FOR_HALT
                    falcon_wait_halt(self.bar0, NV_PGSP_BASE, 2000)?;
                }
                8 => {
                    // CORE_RESUME (Turing sequence per r535_gsp.c lines 1094-1126)
                    falcon_reset_eng(self.bar0, NV_PGSP_BASE)?;
                    wr32(
                        self.bar0,
                        NV_PGSP_BASE + FLCN_MAILBOX0,
                        self.libos_args_phys as u32,
                    );
                    wr32(
                        self.bar0,
                        NV_PGSP_BASE + FLCN_MAILBOX1,
                        (self.libos_args_phys >> 32) as u32,
                    );
                    falcon_start_cpu(self.bar0, NV_PSEC_BASE);

                    let start = cpu::now_nanos();
                    while (rd32(self.bar0, NV_PGC6_BSI_SECURE_SCRATCH_14) & 0x0400_0000) == 0 {
                        if cpu::now_nanos().saturating_sub(start) > 2_000_000_000 {
                            return Err(format!(
                                "seq CORE_RESUME timeout waiting scratch14 (got {:#010x} sec2_mb0={:#010x})",
                                rd32(self.bar0, NV_PGC6_BSI_SECURE_SCRATCH_14),
                                rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0)
                            ));
                        }
                        cpu::busy_wait_us(50);
                    }
                    let sec_mb0 = rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0);
                    if sec_mb0 != 0 {
                        return Err(format!("seq CORE_RESUME SEC2 error MB0={:#010x}", sec_mb0));
                    }
                    wr32(self.bar0, NV_PGSP_BASE + FLCN_OS, self.app_version);
                    if !gsp_riscv_active(self.bar0) {
                        return Err(String::from("seq CORE_RESUME: GSP RISC-V not active"));
                    }
                }
                _ => {
                    return Err(format!(
                        "unknown GSP sequencer opcode {:#x} at dw {}",
                        op,
                        ptr - 1
                    ));
                }
            }
        }
        Ok(())
    }

    fn enqueue_system_info(&mut self) -> Result<(), String> {
        let mut buf = [0u8; 928]; // sizeof(GspSystemInfo) for r570
        let d = &self.pci;
        let bdf = ((d.bus as u64) << 8) | ((d.dev as u64) << 3) | (d.func as u64);
        let pci_dev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x00);
        let pci_sub_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
        let pci_rev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x08) & 0xFF;

        wr_u64_le(&mut buf, 0, d.bar0);
        wr_u64_le(&mut buf, 8, d.bar1);
        wr_u64_le(&mut buf, 16, d.bar3);
        wr_u64_le(&mut buf, 32, bdf);
        wr_u64_le(&mut buf, 72, 0x0000_7FFF_FFFF_F000); // maxUserVa
        wr_u32_le(&mut buf, 80, NV_XVE_PCI_MIRROR_BASE);
        wr_u32_le(&mut buf, 84, NV_XVE_PCI_MIRROR_SIZE);
        wr_u32_le(&mut buf, 88, pci_dev_id);
        wr_u32_le(&mut buf, 92, pci_sub_id);
        wr_u32_le(&mut buf, 96, pci_rev_id);
        buf[896] = 1; // bIsPrimary
        buf[908] = 0; // bPreserveVideoMemoryAllocations
        self.send_rpc(RPC_FN_GSP_SET_SYSTEM_INFO, &buf)
    }

    fn enqueue_registry_table(&mut self) -> Result<(), String> {
        let kvs: [(&str, u32); 3] = [
            ("RMSecBusResetEnable", 1),
            ("RMForcePcieConfigSave", 1),
            ("RMDevidCheckIgnore", 1),
        ];
        let mut buf = [0u8; 256];
        let total = encode_gsp_registry_table_into(&kvs, &mut buf)
            .ok_or_else(|| String::from("GSP registry table encode overflow"))?;
        self.send_rpc(RPC_FN_SET_REGISTRY, &buf[..total])
    }

    fn fetch_static_info(&mut self) -> Result<(), String> {
        let req = [0u8; 1656];
        self.send_rpc(RPC_FN_GET_GSP_STATIC_INFO, &req)?;
        let resp = self.wait_rpc(RPC_FN_GET_GSP_STATIC_INFO, 1612, 5000)?;
        self.fb_bus_width = rd_u32_le(&resp, 1240).unwrap_or(0);
        self.l2_cache_size = rd_u32_le(&resp, 1256).unwrap_or(0);
        if let Some(ns) = resp.get(1260..1324) {
            let end = ns.iter().position(|&b| b == 0).unwrap_or(ns.len());
            self.gpu_name = String::from(core::str::from_utf8(&ns[..end]).unwrap_or("TU106M"));
        }
        self.bar1_pde_base = rd_u64_le(&resp, 1536).unwrap_or(0);
        self.bar2_pde_base = rd_u64_le(&resp, 1544).unwrap_or(0);
        self.h_internal_client = rd_u32_le(&resp, 1600).unwrap_or(0);
        self.h_internal_device = rd_u32_le(&resp, 1604).unwrap_or(0);
        self.h_internal_subdevice = rd_u32_le(&resp, 1608).unwrap_or(0);
        Ok(())
    }

    fn diag_string(&self) -> String {
        let snap = NvGpuDiagSnapshot {
            riscv_active: gsp_riscv_active(self.bar0),
            gsp_cpuctl: rd32(self.bar0, NV_PGSP_BASE + FLCN_CPUCTL),
            gsp_mb0: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX0),
            gsp_mb1: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX1),
            sec2_mb0: rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0),
            wpr2_lo: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            wpr2_hi: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
            meta_verified: unsafe { read_volatile((self.wpr_meta_phys + 248) as *const u64) },
            cmdq_wptr: self.cmdq_wptr(),
            cmdq_rptr: self.cmdq_rptr(),
            msgq_wptr: self.msgq_wptr(),
            msgq_rptr: self.msgq_rptr(),
            msgq_entry_off: unsafe { read_volatile((self.msgq_phys + 28) as *const u32) },
            loginit_pp: unsafe { read_volatile(self.loginit_phys as *const u64) },
            logintr_pp: unsafe { read_volatile(self.logintr_phys as *const u64) },
            logrm_pp: unsafe { read_volatile(self.logrm_phys as *const u64) },
            seq_count: self.seq_count,
        };
        let mut out = String::with_capacity(256);
        write_nvgpu_diag_into(&mut out, &snap);
        out
    }
}

pub(crate) fn rd32_pub(bar0: u64, reg: u32) -> u32 {
    rd32(bar0, reg)
}

pub(crate) fn wr32_pub(bar0: u64, reg: u32, val: u32) {
    wr32(bar0, reg, val);
}

pub(crate) fn flush_dma_pub(phys: u64, len: usize) {
    flush_dma_range(phys, len);
}

pub(crate) fn gpu_bar0() -> Option<u64> {
    unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref().map(|s| s.bar0) }
}

pub(crate) fn pci_gpu_bar0() -> Option<u64> {
    find_tu106m_pci().ok().map(|p| p.bar0)
}

pub(crate) fn gpu_bar1_phys() -> Option<u64> {
    unsafe {
        (*core::ptr::addr_of!(GPU_STATE))
            .as_ref()
            .map(|s| s.pci.bar1)
    }
}

pub(crate) fn gpu_temp_c() -> i32 {
    if let Some(gt) = crate::power::snapshot().gpu_temp_c {
        return gt as i32;
    }
    sensor_c().map_or(0, |c| c as i32)
}

fn rpc_rm_alloc_inner(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
    keep_resp: bool,
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 32];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, parent);
    wr_u32_le(&mut hdr, 8, obj);
    wr_u32_le(&mut hdr, 12, h_class);
    wr_u32_le(&mut hdr, 16, 0); // status
    wr_u32_le(&mut hdr, 20, params.len() as u32);
    wr_u32_le(&mut hdr, 24, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_ALLOC, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_ALLOC, 32, 8000)?;
    let status = rd_u32_le(&resp, 16)?;
    if status != 0 {
        return Err(format!(
            "RM_ALLOC(client={:#x} parent={:#x} obj={:#x} class={:#x}) status={:#x}",
            client, parent, obj, h_class, status
        ));
    }
    if keep_resp && resp.len() > 32 {
        let keep = resp.len() - 32;
        resp.copy_within(32.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_rm_alloc_resp(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, true)
}

pub(crate) fn rpc_rm_alloc(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<(), String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, false).map(|_| ())
}

pub(crate) fn rpc_rm_control(
    client: u32,
    obj: u32,
    cmd: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 24];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, obj);
    wr_u32_le(&mut hdr, 8, cmd);
    wr_u32_le(&mut hdr, 12, 0); // status
    wr_u32_le(&mut hdr, 16, params.len() as u32);
    wr_u32_le(&mut hdr, 20, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_CONTROL, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_CONTROL, 24 + params.len(), 8000)?;
    let status = rd_u32_le(&resp, 12)?;
    if status != 0 {
        return Err(format!(
            "RM_CONTROL(client={:#x} obj={:#x} cmd={:#x}) status={:#x}",
            client, obj, cmd, status
        ));
    }
    if resp.len() > 24 {
        let keep = resp.len() - 24;
        resp.copy_within(24.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_set_page_directory(
    client: u32,
    device: u32,
    h_vaspace: u32,
    pdir_paddr: u64,
    num_entries: u32,
) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    // rpc_set_page_directory_v1E_05 (48 bytes)
    let mut payload = [0u8; 48];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, device);
    wr_u32_le(&mut payload, 8, 0xFFFF_FFFF); // pasid
    // params at +16: NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05 (32 bytes)
    wr_u64_le(&mut payload, 16, pdir_paddr);
    wr_u32_le(&mut payload, 16 + 8, num_entries);
    wr_u32_le(&mut payload, 16 + 12, 0x8); // ALL_CHANNELS
    wr_u32_le(&mut payload, 16 + 16, h_vaspace);
    wr_u32_le(&mut payload, 16 + 20, 0); // chId
    wr_u32_le(&mut payload, 16 + 24, 1); // subDeviceId
    wr_u32_le(&mut payload, 16 + 28, 0xFFFF_FFFF); // pasid
    st.send_rpc(RPC_FN_SET_PAGE_DIRECTORY, &payload)?;
    let _ = st.wait_rpc(RPC_FN_SET_PAGE_DIRECTORY, 0, 5000)?;
    Ok(())
}

pub(crate) fn rpc_free_client(client: u32) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut payload = [0u8; 16];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, client);
    wr_u32_le(&mut payload, 8, client);
    st.send_rpc(RPC_FN_FREE, &payload)?;
    let _ = st.wait_rpc(RPC_FN_FREE, 0, 5000)?;
    Ok(())
}

pub(crate) fn drain_gsp_events() -> Vec<String> {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }) else {
        return Vec::new();
    };
    while st.msgq_rptr() != st.msgq_wptr() {
        let Ok((func, _res, payload)) = st.recv_one_elem(50) else {
            break;
        };
        if func == RPC_EV_OS_ERROR_LOG {
            let mb = payload.get(12..).unwrap_or(&[]);
            let end = mb.iter().position(|&b| b == 0).unwrap_or(mb.len());
            let s = core::str::from_utf8(&mb[..end]).unwrap_or("<non-utf8>");
            kprintln!("[nvgpu] GSP OS_ERROR_LOG: {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(String::from(s));
            }
        } else if func == RPC_EV_MMU_FAULT_QUEUED || func == RPC_EV_RC_TRIGGERED {
            let s = format!("event {:#x} len={}", func, payload.len());
            kprintln!("[nvgpu] GSP {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(s);
            }
        } else if func == RPC_EV_UCODE_LIBOS_PRINT {
            let text = core::str::from_utf8(&payload).unwrap_or("<bin>").trim();
            if !text.is_empty() && st.last_errors.len() < 16 {
                st.last_errors.push(format!("libos:{text}"));
            }
        } else if func != RPC_EV_PERF_BRIDGELESS_INFO_UPDATE && st.last_errors.len() < 16 {
            st.last_errors
                .push(format!("ev {:#x} len={}", func, payload.len()));
        }
    }
    st.last_errors.clone()
}

pub fn is_ready() -> bool {
    GPU_READY.load(Ordering::Acquire)
}

pub fn summary_line() -> String {
    if is_ready()
        && let Some(st) = unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref() }
    {
        let mut out = String::with_capacity(st.gpu_name.len() + 48);
        write_nvgpu_summary_ready_into(
            &mut out,
            &st.gpu_name,
            st.layout.fb_size >> 20,
            gpu_temp_c(),
        );
        return out;
    }
    match find_tu106m() {
        Ok(d) => {
            let mut out = String::with_capacity(64);
            write_nvgpu_summary_idle_into(&mut out, d.bus, d.dev, d.func);
            out
        }
        Err(_) => String::from("none (CPU mode)"),
    }
}

/// Safe read-only hardware, firmware staging, and VBIOS FWSEC probe (`GET /gpu/probe`).
pub fn probe_report() -> String {
    let d = match find_tu106m() {
        Ok(d) => d,
        Err(e) => {
            let mut out = String::with_capacity(20 + e.len());
            out.push_str("ok=false\nerror=");
            out.push_str(&e);
            out.push('\n');
            return out;
        }
    };
    let mut out = String::with_capacity(2048);
    let bar0 = d.bar0;
    let boot0 = rd32(bar0, NV_PMC_BOOT_0);
    let pmc_en = rd32(bar0, NV_PMC_ENABLE);
    let pci_cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
    let pci_sub = ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
    let fb_size = vram_size_bytes(bar0);
    let vga_reg = rd32(bar0, NV_PDISP_VGA_WORKSPACE_BASE);
    let vga_addr = vga_workspace_addr(bar0, fb_size);
    let wpr2_lo = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    let bar1_blk = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    let gsp_hwcfg = rd32(bar0, NV_PGSP_BASE + FLCN_HWCFG);
    let sec_hwcfg = rd32(bar0, NV_PSEC_BASE + FLCN_HWCFG);
    let gsp_cpuctl = rd32(bar0, NV_PGSP_BASE + FLCN_CPUCTL);
    let sec_cpuctl = rd32(bar0, NV_PSEC_BASE + FLCN_CPUCTL);
    let scratch_e = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x0E * 4);
    let scratch_14 = rd32(bar0, NV_PGC6_BSI_SECURE_SCRATCH_14);
    let temp_c = gpu_temp_c();

    out.push_str("ok=true\n");
    let _ = writeln!(out, "ready={}", is_ready());
    if let Some(pstate) = crate::nvgpu_exec::native_pstate() {
        let _ = writeln!(
            out,
            "pstate={:#x} boost={}",
            pstate,
            crate::nvgpu_exec::is_compute_boost_active()
        );
    }
    let _ = writeln!(
        out,
        "pci={:02x}:{:02x}.{} id={:04x}:{:04x} sub={:#010x} cmd={:#06x}",
        d.bus, d.dev, d.func, d.vendor, d.device, pci_sub, pci_cmd
    );
    let _ = writeln!(
        out,
        "bars=BAR0:{:#x} BAR1:{:#x} BAR3:{:#x}",
        d.bar0, d.bar1, d.bar3
    );
    let _ = writeln!(
        out,
        "boot0={:#010x} chip_id={:#x} pmc_enable={:#010x} temp_c={}",
        boot0,
        chip_id_from_boot0(boot0),
        pmc_en,
        temp_c
    );
    let _ = writeln!(
        out,
        "vram_mib={} (reg={:#010x}) vga_reg={:#010x} vga_addr={:#x} bar1_block={:#010x}",
        fb_size >> 20,
        rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE),
        vga_reg,
        vga_addr,
        bar1_blk
    );
    let _ = writeln!(
        out,
        "wpr2_lo={:#010x} wpr2_hi={:#010x} frts_scratch={:#010x} bsi_scratch14={:#010x}",
        wpr2_lo, wpr2_hi, scratch_e, scratch_14
    );
    let _ = writeln!(
        out,
        "gsp_imem={:#x} gsp_dmem={:#x} gsp_cpuctl={:#010x} gsp_riscv={}",
        (gsp_hwcfg & 0x1FF) << 8,
        (gsp_hwcfg & 0x3_FE00) >> 1,
        gsp_cpuctl,
        gsp_riscv_active(bar0)
    );
    let _ = writeln!(
        out,
        "sec2_imem={:#x} sec2_dmem={:#x} sec2_cpuctl={:#010x} sec2_dbg={:#010x}",
        (sec_hwcfg & 0x1FF) << 8,
        (sec_hwcfg & 0x3_FE00) >> 1,
        sec_cpuctl,
        rd32(bar0, NV_PSEC_BASE + 0x408)
    );

    match parse_vbios_from_prom(bar0) {
        Ok(vb) => {
            let f = &vb.fwsec;
            let _ = writeln!(
                out,
                "vbios=ok rom_off={:#x} rom_len={:#x} base_len={:#x} ext_off={:#x} bit={:#x} pmu_tbl={:#x} pmu_cnt={}",
                vb.pci_rom_offset,
                vb.raw.len(),
                vb.base_len,
                vb.ext_off,
                vb.bit_offset,
                vb.pmu_table_off,
                vb.pmu_entries
            );
            let _ = writeln!(
                out,
                "fwsec_v{}=off:{:#x} hdr_sz:{:#x} stored:{:#x} if_off:{:#x} imem:{:#x}+{:#x} sec:{:#x}+{:#x} dmem_off:{:#x} dmem:{:#x}+{:#x}",
                f.version,
                vb.desc_offset,
                f.hdr_size,
                f.stored_size,
                f.interface_offset,
                f.imem_phys_base,
                f.imem_load_size,
                f.imem_sec_base,
                f.imem_sec_size,
                f.dmem_offset,
                f.dmem_phys_base,
                f.dmem_load_size
            );
        }
        Err(e) => {
            let _ = writeln!(out, "vbios=err ({e})");
        }
    }

    match ext4::list_dir(FW_DIR) {
        Ok(entries) => {
            out.push_str("nvfw=");
            for (i, e) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", e.name, e.size);
            }
            out.push('\n');
        }
        Err(e) => {
            let _ = writeln!(out, "nvfw=err ({e})");
        }
    }

    if let Some(st) = unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref() } {
        let _ = writeln!(
            out,
            "state=name:'{}' bus_w={} l2={}KiB wpr2={:#x}..{:#x} rsvd_start={:#x} init_ms={} seq={}",
            st.gpu_name,
            st.fb_bus_width,
            st.l2_cache_size >> 10,
            st.layout.wpr2_addr,
            st.layout.wpr2_end,
            st.layout.non_wpr_addr,
            st.init_ms,
            st.seq_count
        );
        let _ = writeln!(
            out,
            "handles=client:{:#x} dev:{:#x} subdev:{:#x} bar1_pdb:{:#x} bar2_pdb:{:#x}",
            st.h_internal_client,
            st.h_internal_device,
            st.h_internal_subdevice,
            st.bar1_pde_base,
            st.bar2_pde_base
        );
        let _ = writeln!(out, "diag={}", st.diag_string());
    }
    let svc_lines = crate::gpu_bridge::recent_service_serial_lines();
    let skip = svc_lines.len().saturating_sub(12);
    for line in &svc_lines[skip..] {
        out.push_str("svc_dmesg=");
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub(crate) fn wait_gfw_boot_ok(bar0: u64) -> (bool, u64, u32, u32) {
    let t0 = cpu::now_nanos();
    let mut plm = 0u32;
    let mut prog = 0u32;
    for _ in 0..2050u32 {
        plm = rd32(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK);
        if (plm & 1) != 0 {
            prog = rd32(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT);
            if (prog & 0xFF) == 0xFF {
                return (
                    true,
                    cpu::now_nanos().saturating_sub(t0) / 1_000_000,
                    plm,
                    prog,
                );
            }
        }
        cpu::busy_wait_us(1_000);
    }
    (
        false,
        cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        plm,
        prog,
    )
}

/// Returns `true` when a supported Turing PCIe GPU is present on the bus.
pub fn has_supported_gpu() -> bool {
    find_tu106m().is_ok()
}

/// Pre-read NVIDIA TU106 GSP firmware blobs loaded asynchronously before hardware init.
pub struct GspFirmwareBlobs {
    acr_blob: Vec<u8>,
    bl_blob: Vec<u8>,
    booter_load_blob: Vec<u8>,
    booter_unload_blob: Vec<u8>,
    gsp_elf: Vec<u8>,
}

static GSP_INITIALIZING: AtomicBool = AtomicBool::new(false);

/// Returns `true` while an asynchronous native GSP bring-up is active on an AP core.
pub fn is_initializing() -> bool {
    GSP_INITIALIZING.load(Ordering::Acquire)
}

async fn read_gsp_firmware_later() -> Result<GspFirmwareBlobs, String> {
    const FW_LIMIT: usize = 128 * 1024 * 1024;
    let load = |path: &'static str| async move {
        crate::read_later::ext4_file(path, FW_LIMIT)
            .await
            .map_err(|e| format!("ext4 read '{path}' failed: {e}"))
    };
    let acr_blob = load(FW_ACR_BL).await?;
    let bl_blob = load(FW_BOOTLOADER).await?;
    let booter_load_blob = load(FW_BOOTER_LOAD).await?;
    let booter_unload_blob = load(FW_BOOTER_UNLOAD).await?;
    let gsp_elf = load(FW_GSP).await?;
    Ok(GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    })
}

fn read_gsp_firmware_sync() -> Result<GspFirmwareBlobs, String> {
    Ok(GspFirmwareBlobs {
        acr_blob: read_ext4_file_all(FW_ACR_BL)?,
        bl_blob: read_ext4_file_all(FW_BOOTLOADER)?,
        booter_load_blob: read_ext4_file_all(FW_BOOTER_LOAD)?,
        booter_unload_blob: read_ext4_file_all(FW_BOOTER_UNLOAD)?,
        gsp_elf: read_ext4_file_all(FW_GSP)?,
    })
}

struct GspHwInitPayload {
    pci: GpuDeviceInfo,
    blobs: Option<GspFirmwareBlobs>,
    result: Option<Result<String, String>>,
    finished: AtomicBool,
}

unsafe impl Send for GspHwInitPayload {}
unsafe impl Sync for GspHwInitPayload {}

extern "C" fn gsp_hw_init_ap_entry(ctx: *mut ()) {
    // Reload CR3 so this AP observes any UC MMIO mappings installed after SMP bring-up.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }
    let payload = unsafe { &mut *(ctx as *mut GspHwInitPayload) };
    let res = match payload.blobs.take() {
        Some(blobs) => init_gsp_hw_from_blobs(payload.pci.clone(), blobs),
        None => Err(String::from("missing GSP firmware blobs")),
    };
    payload.result = Some(res);
    payload.finished.store(true, Ordering::Release);
    crate::smp::wake_bsp();
}

/// Non-blocking native GSP initialization job: reads the 5 firmware blobs via `read_later` and
/// executes GSP + Turing compute channel bring-up on a dedicated AP core when one is free.
pub struct GspInitJob {
    phase: GspInitPhase,
}

enum GspInitPhase {
    Done(Option<Result<String, String>>),
    LoadingFirmware {
        pci: GpuDeviceInfo,
        look: crate::read_later::Look<Result<GspFirmwareBlobs, String>>,
    },
    ReclaimingAp {
        pci: GpuDeviceInfo,
        blobs: Option<GspFirmwareBlobs>,
        ap_look: crate::read_later::Look<Option<crate::smp::ApHandle>>,
    },
    RunningOnAp {
        handle: crate::smp::ApHandle,
        payload: Box<GspHwInitPayload>,
    },
}

fn start_reclaim_one_ap() -> crate::read_later::Look<Option<crate::smp::ApHandle>> {
    let mut look = crate::read_later::Look::new();
    look.start(async {
        let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(1).await;
        crate::smp::alloc_dedicated_ap()
    });
    look
}

impl GspInitJob {
    /// Starts non-blocking native GSP initialization on BSP.
    pub fn start() -> Self {
        if is_ready() {
            return Self {
                phase: GspInitPhase::Done(Some(Ok(format!(
                    "already initialized: {}",
                    summary_line()
                )))),
            };
        }
        if is_initializing() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "GPU initialization already in progress",
                )))),
            };
        }
        if crate::iommu::is_quarantined() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "AMD-Vi GPU domain is quarantined after prior DMA failure; reboot required",
                )))),
            };
        }
        if crate::iommu::is_gpu_assigned() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "RTX GPU is currently assigned to the active GPU-service micro-VM",
                )))),
            };
        }
        let pci = match find_tu106m_pci() {
            Ok(p) => p,
            Err(e) => {
                return Self {
                    phase: GspInitPhase::Done(Some(Err(e))),
                };
            }
        };
        // Enable PCI Memory Space + Bus Master on BSP before reading BAR0 or launching an AP.
        ring0::pci_enable_bus_master(pci.bus, pci.dev, pci.func);
        GSP_INITIALIZING.store(true, Ordering::Release);
        let mut look = crate::read_later::Look::new();
        look.start(read_gsp_firmware_later());
        Self {
            phase: GspInitPhase::LoadingFirmware { pci, look },
        }
    }

    fn launch_with_ap(
        &mut self,
        pci: GpuDeviceInfo,
        blobs: GspFirmwareBlobs,
        handle: Option<crate::smp::ApHandle>,
    ) -> Option<Result<String, String>> {
        if let Some(handle) = handle {
            let mut payload = Box::new(GspHwInitPayload {
                pci,
                blobs: Some(blobs),
                result: None,
                finished: AtomicBool::new(false),
            });
            let ptr = (&mut *payload) as *mut GspHwInitPayload as *mut ();
            unsafe { crate::smp::start_dedicated_aps(&[(handle, gsp_hw_init_ap_entry, ptr)]) };
            self.phase = GspInitPhase::RunningOnAp { handle, payload };
            None
        } else {
            kprintln!(
                "[nvgpu] warn: GspInitJob running synchronously on BSP (physical_cores={}, avail_dedicated_aps={})",
                crate::smp::physical_cores(),
                crate::smp::available_dedicated_aps(),
            );
            let res = init_gsp_hw_from_blobs(pci, blobs);
            GSP_INITIALIZING.store(false, Ordering::Release);
            let final_res = finish_gsp_ui_attach(res);
            self.phase = GspInitPhase::Done(None);
            Some(final_res)
        }
    }

    /// Cancels initialization if firmware is still being read or an AP core is still being
    /// reclaimed and GPU hardware has not been touched yet. Returns `true` if cancelled cleanly,
    /// `false` if hardware bring-up is already running on an AP core.
    pub fn cancel_if_not_touching_hw(&mut self) -> bool {
        if matches!(
            self.phase,
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. }
        ) {
            GSP_INITIALIZING.store(false, Ordering::Release);
            self.phase = GspInitPhase::Done(None);
            true
        } else {
            false
        }
    }
    /// Advances initialization by one bounded pass; returns `Some(res)` when complete.
    pub fn poll(&mut self) -> Option<Result<String, String>> {
        match &mut self.phase {
            GspInitPhase::Done(res) => res.take(),
            GspInitPhase::LoadingFirmware { pci, look } => {
                let blobs = match look.poll()? {
                    Ok(b) => b,
                    Err(e) => {
                        GSP_INITIALIZING.store(false, Ordering::Release);
                        self.phase = GspInitPhase::Done(None);
                        return Some(Err(e));
                    }
                };
                let pci = pci.clone();
                if crate::smp::physical_cores() >= 2 && crate::smp::lapic_timer_ready() {
                    let mut ap_look = start_reclaim_one_ap();
                    if let Some(handle) = ap_look.poll() {
                        self.launch_with_ap(pci, blobs, handle)
                    } else {
                        self.phase = GspInitPhase::ReclaimingAp {
                            pci,
                            blobs: Some(blobs),
                            ap_look,
                        };
                        None
                    }
                } else {
                    self.launch_with_ap(pci, blobs, None)
                }
            }
            GspInitPhase::ReclaimingAp {
                pci,
                blobs,
                ap_look,
            } => {
                let handle = ap_look.poll()?;
                let pci = pci.clone();
                let Some(blobs) = blobs.take() else {
                    GSP_INITIALIZING.store(false, Ordering::Release);
                    self.phase = GspInitPhase::Done(None);
                    return Some(Err(String::from("missing GSP firmware blobs")));
                };
                self.launch_with_ap(pci, blobs, handle)
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                if !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle) {
                    return None;
                }
                let h = *handle;
                let res = payload
                    .result
                    .take()
                    .unwrap_or_else(|| Err(String::from("GSP init AP aborted")));
                crate::smp::release_dedicated_ap_handle(h);
                GSP_INITIALIZING.store(false, Ordering::Release);
                let final_res = finish_gsp_ui_attach(res);
                self.phase = GspInitPhase::Done(None);
                Some(final_res)
            }
        }
    }
}

impl Drop for GspInitJob {
    fn drop(&mut self) {
        match &mut self.phase {
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. } => {
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                while !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle)
                {
                    core::hint::spin_loop();
                }
                crate::smp::release_dedicated_ap_handle(*handle);
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::Done(_) => {}
        }
    }
}

fn finish_gsp_ui_attach(res: Result<String, String>) -> Result<String, String> {
    match res {
        Ok(base) => {
            let ui_note = crate::nvgpu_ui::attach();
            Ok(format!("{} | ui={}", base, ui_note))
        }
        Err(e) => Err(e),
    }
}

pub fn init_gsp() -> Result<String, String> {
    if is_ready() {
        return Ok(format!("already initialized: {}", summary_line()));
    }
    if is_initializing() {
        return Err(String::from("GPU initialization already in progress"));
    }
    if crate::iommu::is_quarantined() {
        return Err(String::from(
            "AMD-Vi GPU domain is quarantined after prior DMA failure; reboot required",
        ));
    }
    if crate::iommu::is_gpu_assigned() {
        return Err(String::from(
            "RTX GPU is currently assigned to the active GPU-service micro-VM",
        ));
    }
    let pci = find_tu106m_pci()?;
    // Enable PCI Memory Space + Bus Master BEFORE reading BAR0 MMIO (BOOT_0).
    ring0::pci_enable_bus_master(pci.bus, pci.dev, pci.func);
    let blobs = read_gsp_firmware_sync()?;
    finish_gsp_ui_attach(init_gsp_hw_from_blobs(pci, blobs))
}

fn init_gsp_hw_from_blobs(pci: GpuDeviceInfo, blobs: GspFirmwareBlobs) -> Result<String, String> {
    let t0 = cpu::now_nanos();
    let bar0 = pci.bar0;
    let chip_boot0 = rd32(bar0, NV_PMC_BOOT_0);
    let chip_id = chip_id_from_boot0(chip_boot0);
    if chip_id != TU106_CHIP_ID {
        let pci_cmd = ring0::pci_read32(pci.bus, pci.dev, pci.func, 0x04) & 0xFFFF;
        return Err(format!(
            "expected chip_id {:#x}, got {:#x} (BOOT_0={:#010x} pci_cmd={:#06x})",
            TU106_CHIP_ID, chip_id, chip_boot0, pci_cmd
        ));
    }

    let (gfw_ok, gfw_ms, gfw_plm, gfw_prog) = wait_gfw_boot_ok(bar0);
    if !gfw_ok {
        return Err(format!(
            "GFW devinit timed out after {gfw_ms}ms (plm={gfw_plm:#010x} prog={gfw_prog:#010x})"
        ));
    }

    let wpr2_existing = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    if (wpr2_existing >> 4) != 0 {
        return Err(format!(
            "WPR2 already locked ({:#010x}..{:#010x} pmc={:#010x} vram_reg={:#010x} gfw={}ms/{:#04x}); reboot before re-init",
            rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            wpr2_existing,
            rd32(bar0, NV_PMC_ENABLE),
            rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE),
            gfw_ms,
            gfw_prog & 0xFF,
        ));
    }

    let saved_bar1_block = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    let fb_size = vram_size_bytes(bar0);
    if fb_size < (1u64 << 30) {
        return Err(format!("unexpected VRAM size {:#x}", fb_size));
    }

    kprintln!(
        "[nvgpu] init TU106M ({:02x}:{:02x}.{} boot0={:#x} vram={}MiB bar1_blk={:#x})",
        pci.bus,
        pci.dev,
        pci.func,
        chip_boot0,
        fb_size >> 20,
        saved_bar1_block
    );

    // 1. Read VBIOS from PROM and parse FWSEC_PROD (0x85) v2 descriptor.
    let vbios = parse_vbios_from_prom(bar0)?;
    kprintln!(
        "[nvgpu] VBIOS ok (rom={:#x} fwsec v{} imem={:#x} dmem={:#x})",
        vbios.raw.len(),
        vbios.fwsec.version,
        vbios.fwsec.imem_load_size,
        vbios.fwsec.dmem_load_size
    );

    // 2. Parse the 5 signed tu106 570.144 firmware blobs.
    let GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    } = blobs;
    let (acr_bl_code, acr_bl_boot_addr) = parse_acr_bl(&acr_blob)?;
    let booter_load = parse_hs_booter("booter_load", &booter_load_blob)?;
    let booter_unload = parse_hs_booter("booter_unload", &booter_unload_blob)?;
    let fw_ms = (cpu::now_nanos() - t0) / 1_000_000;
    kprintln!(
        "[nvgpu] parsed 5 fw blobs in {} ms (gsp.bin={} B)",
        fw_ms,
        gsp_elf.len()
    );

    // 3. Parse bootloader.bin RM_RISCV_UCODE_DESC and copy bootloader image to DMA.
    if rd_u32_le(&bl_blob, 0)? != 0x10DE {
        return Err(String::from("bad bootloader.bin magic"));
    }
    let bl_hdr_off = rd_u32_le(&bl_blob, 12)? as usize;
    let bl_data_off = rd_u32_le(&bl_blob, 16)? as usize;
    let bl_data_sz = rd_u32_le(&bl_blob, 20)? as usize;
    let app_version = rd_u32_le(&bl_blob, bl_hdr_off + 28)?;
    let manifest_off = rd_u32_le(&bl_blob, bl_hdr_off + 32)? as u64;
    let monitor_data_off = rd_u32_le(&bl_blob, bl_hdr_off + 40)? as u64;
    let monitor_code_off = rd_u32_le(&bl_blob, bl_hdr_off + 48)? as u64;

    let bl_dma_phys = mem::alloc_dma_zeroed(bl_data_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc bootloader DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(
            bl_blob.as_ptr().add(bl_data_off),
            bl_dma_phys as *mut u8,
            bl_data_sz,
        );
    }
    flush_dma_range(bl_dma_phys, bl_data_sz);

    // 4. Extract .fwimage and the architecture-matched signature section from gsp.bin ELF64.
    let gsp_sig_section = probed_nv_arch()
        .gsp_firmware_profile()
        .map_or(".fwsignature_tu10x", |p| p.gsp_sig_section);
    let fwimage = find_elf64_section(&gsp_elf, ".fwimage")?;
    let fwsig = find_elf64_section(&gsp_elf, gsp_sig_section)?;
    let fwimage_len = fwimage.len();
    let fwsig_len = fwsig.len();
    let radix3_phys = build_radix3_for_image(fwimage)?;

    let sig_alloc = align_up_usize(fwsig_len, GSP_PAGE_SIZE);
    let sig_dma_phys = mem::alloc_dma_zeroed(sig_alloc, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc signature DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(fwsig.as_ptr(), sig_dma_phys as *mut u8, fwsig_len);
    }
    flush_dma_range(sig_dma_phys, sig_alloc);
    drop(gsp_elf);
    drop(bl_blob);
    drop(acr_blob);
    drop(booter_load_blob);
    drop(booter_unload_blob);

    // 5. Compute exact TU106 LIBOS2 WPR2 layout at top of 8 GiB VRAM.
    let layout = compute_wpr_layout(bar0, fb_size, bl_data_sz as u64, fwimage_len as u64);
    kprintln!(
        "[nvgpu] WPR2 layout: rsvd={:#x} wpr2={:#x}..{:#x} heap={:#x}({}MiB) elf={:#x} boot={:#x} frts={:#x} vga={:#x}",
        layout.non_wpr_addr,
        layout.wpr2_addr,
        layout.wpr2_end,
        layout.heap_addr,
        layout.heap_size >> 20,
        layout.elf_addr,
        layout.boot_addr,
        layout.frts_addr,
        layout.vga_addr,
    );

    // 6. Allocate shared RPC queues (PTE table + 256 KiB cmdq + 256 KiB msgq).
    let q_pages = (QUEUE_SIZE * 2) / GSP_PAGE_SIZE;
    let pte_cnt = q_pages + (q_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let pt_size = align_up_usize(pte_cnt * 8, GSP_PAGE_SIZE);
    let shm_size = pt_size + QUEUE_SIZE * 2;
    let shm_phys = mem::alloc_dma_zeroed(shm_size, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc GSP shm DMA failed"))?;
    unsafe {
        let ptes = core::slice::from_raw_parts_mut(shm_phys as *mut u64, pte_cnt);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = shm_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    let cmdq_phys = shm_phys + pt_size as u64;
    let msgq_phys = cmdq_phys + QUEUE_SIZE as u64;
    let msgq_count = ((QUEUE_SIZE - GSP_PAGE_SIZE) / GSP_PAGE_SIZE) as u32;
    let cmdq_tx = MsgqTxHeader {
        version: 0,
        size: QUEUE_SIZE as u32,
        msg_size: GSP_PAGE_SIZE as u32,
        msg_count: msgq_count,
        write_ptr: 0,
        flags: 1,
        rx_hdr_off: core::mem::size_of::<MsgqTxHeader>() as u32,
        entry_off: GSP_PAGE_SIZE as u32,
    };
    unsafe {
        write_volatile(cmdq_phys as *mut MsgqTxHeader, cmdq_tx);
    }
    flush_dma_range(shm_phys, shm_size);

    // 7. Allocate RMARGS (r570 GSP_ARGUMENTS_CACHED).
    let rm_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc rm_args DMA failed"))?;
    let rm_args = GspArgumentsCached {
        shared_mem_phys_addr: shm_phys,
        page_table_entry_count: pte_cnt as u32,
        _pad0: 0,
        cmd_queue_offset: pt_size as u64,
        stat_queue_offset: (pt_size + QUEUE_SIZE) as u64,
        sr_old_level: 0,
        sr_flags: 0,
        sr_in_pm_transition: 0,
        _pad1: [0; 3],
        gpu_instance: 0,
        b_dmem_stack: 1,
        _pad2: [0; 7],
        profiler_pa: 0,
        profiler_size: 0,
    };
    unsafe {
        write_volatile(rm_args_phys as *mut GspArgumentsCached, rm_args);
    }
    flush_dma_range(rm_args_phys, GSP_PAGE_SIZE);

    // 8. Allocate LIBOS2 log buffers (with PTE arrays) and libos_args page.
    let log_sz = 0x1_0000usize;
    let loginit_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc loginit DMA failed"))?;
    let logintr_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logintr DMA failed"))?;
    let logrm_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logrm DMA failed"))?;
    fill_libos_log_ptes(loginit_phys, log_sz);
    fill_libos_log_ptes(logintr_phys, log_sz);
    fill_libos_log_ptes(logrm_phys, log_sz);

    let libos_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc libos_args DMA failed"))?;
    let entries = [
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINIT"),
            pa: loginit_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINTR"),
            pa: logintr_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGRM"),
            pa: logrm_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("RMARGS"),
            pa: rm_args_phys,
            size: GSP_PAGE_SIZE as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
    ];
    unsafe {
        core::ptr::copy_nonoverlapping(
            entries.as_ptr(),
            libos_args_phys as *mut LibosMemoryRegionInitArg,
            entries.len(),
        );
    }
    flush_dma_range(libos_args_phys, GSP_PAGE_SIZE);

    // 9. Populate GspFwWprMeta (256 bytes).
    let wpr_meta_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc wpr_meta DMA failed"))?;
    let wpr_meta = GspFwWprMeta {
        magic: GSP_FW_WPR_META_MAGIC,
        revision: GSP_FW_WPR_META_REVISION,
        sysmem_addr_of_radix3_elf: radix3_phys,
        size_of_radix3_elf: layout.elf_size,
        sysmem_addr_of_bootloader: bl_dma_phys,
        size_of_bootloader: layout.boot_size,
        bootloader_code_offset: monitor_code_off,
        bootloader_data_offset: monitor_data_off,
        bootloader_manifest_offset: manifest_off,
        sysmem_addr_of_signature: sig_dma_phys,
        size_of_signature: fwsig_len as u64,
        gsp_fw_rsvd_start: layout.non_wpr_addr,
        non_wpr_heap_offset: layout.non_wpr_addr,
        non_wpr_heap_size: layout.non_wpr_size,
        gsp_fw_wpr_start: layout.wpr2_addr,
        gsp_fw_heap_offset: layout.heap_addr,
        gsp_fw_heap_size: layout.heap_size,
        gsp_fw_offset: layout.elf_addr,
        boot_bin_offset: layout.boot_addr,
        frts_offset: layout.frts_addr,
        frts_size: layout.frts_size,
        gsp_fw_wpr_end: layout.wpr2_end,
        fb_size: layout.fb_size,
        vga_workspace_offset: layout.vga_addr,
        vga_workspace_size: layout.vga_size,
        boot_count: 0,
        partition_rpc_addr: 0,
        partition_rpc_req_off: 0,
        partition_rpc_rep_off: 0,
        elf_code_offset: 0,
        elf_data_offset: 0,
        elf_code_size: 0,
        elf_data_size: 0,
        ls_ucode_version: 0,
        gsp_fw_heap_vf_partition_count: 0,
        flags: 0,
        padding: [0; 2],
        pmu_reserved_size: 0,
        verified: 0,
    };
    unsafe {
        write_volatile(wpr_meta_phys as *mut GspFwWprMeta, wpr_meta);
    }
    flush_dma_range(wpr_meta_phys, GSP_PAGE_SIZE);

    // 10. Build patched FWSEC-FRTS (boot) and FWSEC-SB (teardown) DMA images.
    let fwsec_frts_phys =
        build_patched_fwsec_dma(&vbios, FWSEC_CMD_FRTS, layout.frts_addr, layout.frts_size)?;
    let fwsec_sb_phys = build_patched_fwsec_dma(&vbios, FWSEC_CMD_SB, 0, 0)?;
    let fwsec_desc = vbios.fwsec.clone();
    drop(vbios);

    let mut st = NvGpuState {
        pci,
        bar0,
        chip_boot0,
        chip_id,
        saved_bar1_block,
        layout,
        app_version,
        wpr_meta_phys,
        libos_args_phys,
        loginit_phys,
        logintr_phys,
        logrm_phys,
        cmdq_phys,
        msgq_phys,
        msgq_count,
        cmdq_seq: 0,
        fwsec_sb_dma_phys: fwsec_sb_phys,
        fwsec_sb_desc: fwsec_desc.clone(),
        acr_bl_code,
        acr_bl_boot_addr,
        booter_unload,
        gpu_name: String::from("TU106M"),
        fb_bus_width: 0,
        l2_cache_size: 0,
        bar1_pde_base: 0,
        bar2_pde_base: 0,
        h_internal_client: 0,
        h_internal_device: 0,
        h_internal_subdevice: 0,
        seq_count: 0,
        init_ms: 0,
        gsp_running: false,
        last_errors: Vec::new(),
        rpc_tx_buf: Vec::new(),
    };

    // 11. Pre-enqueue GSP_SET_SYSTEM_INFO and SET_REGISTRY before starting GSP.
    kprintln!(
        "[nvgpu] DMA addrs: fwsec={:#x} radix3={:#x} wpr_meta={:#x} libos={:#x} shm={:#x}",
        fwsec_frts_phys,
        radix3_phys,
        wpr_meta_phys,
        libos_args_phys,
        shm_phys
    );
    st.enqueue_system_info()?;
    st.enqueue_registry_table()?;

    // 12. Execute FWSEC-FRTS on GSP to populate power/clock tables and set WPR2.
    kprintln!("[nvgpu] executing FWSEC-FRTS on GSP...");
    run_fwsec_on_gsp(
        bar0,
        chip_boot0,
        fwsec_frts_phys,
        &fwsec_desc,
        &st.acr_bl_code,
        st.acr_bl_boot_addr,
        "fwsec-frts",
    )?;
    let frts_err = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x0E * 4) >> 16;
    let wpr2_lo = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    kprintln!(
        "[nvgpu] FWSEC-FRTS done: err={:#06x} WPR2={:#010x}..{:#010x}",
        frts_err,
        wpr2_lo,
        wpr2_hi
    );
    if frts_err != 0 || wpr2_hi == 0 {
        return Err(format!(
            "FWSEC-FRTS failed: err={:#06x} WPR2={:#010x}..{:#010x}",
            frts_err, wpr2_lo, wpr2_hi
        ));
    }

    // 13. Reset GSP engine and hand libos_args physical address via MAILBOX0/1.
    falcon_reset_eng(bar0, NV_PGSP_BASE)?;
    wr32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0, libos_args_phys as u32);
    wr32(
        bar0,
        NV_PGSP_BASE + FLCN_MAILBOX1,
        (libos_args_phys >> 32) as u32,
    );

    // 14. Execute booter_load on SEC2 (AES-128 HS ucode verifies & loads GSP-RM into WPR2).
    kprintln!(
        "[nvgpu] executing booter_load on SEC2 (wpr_meta={:#x})...",
        wpr_meta_phys
    );
    run_hs_booter_on_sec2(
        bar0,
        chip_boot0,
        &booter_load,
        wpr_meta_phys as u32,
        (wpr_meta_phys >> 32) as u32,
        "booter-load",
    )?;
    wr32(bar0, NV_PGSP_BASE + FLCN_OS, st.app_version);
    if !gsp_riscv_active(bar0) {
        return Err(format!(
            "booter_load finished but GSP RISC-V is inactive | {}",
            st.diag_string()
        ));
    }
    kprintln!("[nvgpu] booter_load ok, GSP RISC-V active, waiting for msgq init...");

    // Wait for GSP to initialize msgqTxHeader (entryOff == 0x1000).
    let mq_start = cpu::now_nanos();
    while unsafe { read_volatile((st.msgq_phys + 28) as *const u32) } != GSP_PAGE_SIZE as u32 {
        if cpu::now_nanos().saturating_sub(mq_start) > 6_000_000_000 {
            let e = format!("timeout waiting for GSP msgq init | {}", st.diag_string());
            kprintln!("[nvgpu] {}", e);
            unsafe {
                GPU_STATE = Some(st);
            }
            return Err(e);
        }
        cpu::busy_wait_us(50);
    }
    kprintln!("[nvgpu] GSP msgq initialized, waiting for GSP_INIT_DONE...");

    // 15. Wait for GSP_INIT_DONE while executing RUN_CPU_SEQUENCER events.
    if let Err(e) = st.wait_rpc(RPC_EV_GSP_INIT_DONE, 0, 12_000) {
        kprintln!("[nvgpu] GSP_INIT_DONE failed: {}", e);
        unsafe {
            GPU_STATE = Some(st);
        }
        return Err(e);
    }
    st.gsp_running = true;

    // Keep UEFI GOP linear framebuffer mapping at BAR1 intact.
    let post_bar1_blk = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    if post_bar1_blk != saved_bar1_block {
        kprintln!(
            "[nvgpu] BAR1_BLOCK changed {:#010x} -> {:#010x}; restoring {:#010x} for GOP",
            saved_bar1_block,
            post_bar1_blk,
            saved_bar1_block
        );
        wr32(bar0, NV_PBUS_BAR1_BLOCK, saved_bar1_block);
    }

    // 16. Query static config info (confirms bidirectional RPC works).
    if let Err(e) = st.fetch_static_info() {
        kprintln!("[nvgpu] GET_GSP_STATIC_INFO warn: {}", e);
    }

    st.init_ms = (cpu::now_nanos() - t0) / 1_000_000;
    let msg = format!(
        "GSP_INIT_DONE name='{}' chip={:#x} vram={}MiB bus_w={}b l2={}KiB rsvd_start={:#x} wpr2={:#x}..{:#x} seq={} temp={}C bar1_blk={:#x}->{:#x} init_ms={}",
        st.gpu_name,
        st.chip_id,
        st.layout.fb_size >> 20,
        st.fb_bus_width,
        st.l2_cache_size >> 10,
        st.layout.non_wpr_addr,
        rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
        rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
        st.seq_count,
        gpu_temp_c(),
        saved_bar1_block,
        post_bar1_blk,
        st.init_ms,
    );
    kprintln!("[nvgpu] {}", msg);
    unsafe {
        GPU_STATE = Some(st);
    }
    // 17. Bring up Turing MMU VER2 + golden GR context + user COMPUTE (0xC5C0) & COPY (0xC5B5) channels + P0 boost.
    let compute_note = match crate::nvgpu_exec::init_compute() {
        Ok(s) => s,
        Err(e) => {
            kprintln!(
                "[nvgpu] compute channel init failed ({}); unloading GSP to unlock WPR2",
                e
            );
            let _ = unload_gsp_inner();
            return Err(format!("GSP up ({}) but compute init failed: {}", msg, e));
        }
    };
    GPU_READY.store(true, Ordering::Release);
    Ok(format!("{} | {}", msg, compute_note))
}

/// Cleanly stops GSP-RM and tears down WPR2 (`POST /gpu/unload` and `cpu::reboot()`).
pub fn unload_gsp() -> Result<String, String> {
    if is_initializing() {
        return Err(String::from("GPU initialization in progress"));
    }
    crate::nvgpu_ui::detach();
    unload_gsp_inner()
}

fn unload_gsp_inner() -> Result<String, String> {
    crate::nvgpu_llm::unload_active();
    crate::nvgpu_qwen4::unload_active();
    crate::nvgpu_exec::teardown();
    let st = match unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() } {
        Some(s) => s,
        None => return Ok(String::from("not initialized")),
    };
    let bar0 = st.bar0;
    let mut notes = String::with_capacity(128);

    if st.gsp_running {
        // rpc_unloading_guest_driver_v1F_07: bInPMTransition=0, bGc6Entering=0, newLevel=0
        let req = [0u8; 8];
        if let Err(e) = st.send_rpc(RPC_FN_UNLOADING_GUEST_DRIVER, &req) {
            let _ = write!(notes, "unload_send_err={e} ");
        } else if let Err(e) = st.wait_rpc(RPC_FN_UNLOADING_GUEST_DRIVER, 0, 3000) {
            let _ = write!(notes, "unload_wait_err={e} ");
        } else {
            notes.push_str("rpc_unload=ok ");
        }
        st.gsp_running = false;
    }

    let _ = falcon_full_reset(bar0, NV_PGSP_BASE, st.chip_boot0);

    match run_fwsec_on_gsp(
        bar0,
        st.chip_boot0,
        st.fwsec_sb_dma_phys,
        &st.fwsec_sb_desc,
        &st.acr_bl_code,
        st.acr_bl_boot_addr,
        "fwsec-sb",
    ) {
        Ok(()) => {
            let sb_err = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x15 * 4) & 0xFFFF;
            let _ = write!(notes, "fwsec_sb={sb_err:#06x} ");
        }
        Err(e) => {
            let _ = write!(notes, "fwsec_sb_err={e} ");
        }
    }

    if rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) != 0 {
        match run_hs_booter_on_sec2(
            bar0,
            st.chip_boot0,
            &st.booter_unload,
            0xFF,
            0xFF,
            "booter-unload",
        ) {
            Ok(()) => notes.push_str("booter_unload=ok "),
            Err(e) => {
                let _ = write!(notes, "booter_unload_err={e} ");
            }
        }
    }

    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    wr32(bar0, NV_PBUS_BAR1_BLOCK, st.saved_bar1_block);
    GPU_READY.store(false, Ordering::Release);
    unsafe {
        GPU_STATE = None;
    }
    let _ = write!(notes, "wpr2_hi={wpr2_hi:#010x}");
    kprintln!("[nvgpu] unload done: {}", notes);
    Ok(notes)
}

pub fn shutdown_if_active() {
    if unsafe { (*core::ptr::addr_of!(GPU_STATE)).is_some() } {
        let _ = unload_gsp();
    }
}
