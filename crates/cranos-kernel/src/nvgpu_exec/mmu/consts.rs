// All GPU VAs stay inside [64 GiB .. 512 GiB) (< 1 TiB = 1 << 40) so addr >> 8 fits in 32 bits
// for QMDV02_03, SEND_PCAS_A, GP_ENTRY, and RELEASE0_ADDRESS.
pub(in super::super) const GPU_VA_RESERVED_PDES: u64 = 0x0010_0000_0000; // 64 GiB (512 MiB window for GSP)
pub(in super::super) const GPU_VA_RESERVED_SIZE: u64 = 512 << 20;
pub(super) const GPU_VA_ALLOC_BASE: u64 = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;

pub(in super::super) const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
pub(in super::super) const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;

// Turing VFN / Usermode / Flush BAR0 registers (per nouveau tu102_vfn_new + tu102/dev_vm.h).
pub(in super::super) const NV_UFLUSH_FB_FLUSH: u32 = 0x0007_0000;
pub(in super::super) const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
pub(in super::super) const NV_PCCSR_CHANNEL_INST_BASE: u32 = 0x0080_0000;

// NVIDIA RM classes & control commands (570.144).
pub(in super::super) const NV01_ROOT: u32 = 0x0000;
pub(in super::super) const NV01_DEVICE_0: u32 = 0x0080;
pub(in super::super) const NV20_SUBDEVICE_0: u32 = 0x2080;
pub(in super::super) const FERMI_VASPACE_A: u32 = 0x90F1;

pub(in super::super) const CMD_DMA_UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;
pub(in super::super) const CMD_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
pub(in super::super) const CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
pub(in super::super) const CMD_KGR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0A32;
pub(in super::super) const CMD_GPU_PROMOTE_CTX: u32 = 0x2080_012B;
pub(in super::super) const CMD_PERF_BOOST: u32 = 0x2080_200A;
pub(in super::super) const PERF_BOOST_FLAGS_CLEAR: u32 = 1 << 4; // CUDA_YES | CMD_CLEAR
pub(in super::super) const PERF_BOOST_FLAGS_MAX: u32 = (1 << 4) | (1 << 6) | 2; // CUDA_YES | CUDA_PRIORITY_HIGH | CMD_BOOST_TO_MAX
pub(in super::super) const PERF_BOOST_DURATION_SECS: u32 = 10;
pub(in super::super) const PERF_BOOST_REFRESH_NS: u64 = 3_000_000_000;
pub(in super::super) const CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
pub(in super::super) const CMD_BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0A70;
pub(in super::super) const CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
pub(in super::super) const CMD_GPFIFO_BIND: u32 = 0xA06F_0104;
pub(in super::super) const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;
pub(in super::super) const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT: u32 = 0xC36F_0301;

// Channel / class method offsets.
pub(in super::super) const NVC46F_NON_STALL_INTERRUPT: u32 = 0x0020;
pub(in super::super) const NVC46F_SEM_ADDR_LO: u32 = 0x005C;

pub(in super::super) const NVC5B5_SET_OBJECT: u32 = 0x0000;
pub(in super::super) const NVC5B5_SET_REMAP_CONST_A: u32 = 0x0700;
pub(in super::super) const NVC5B5_SET_SEMAPHORE_A: u32 = 0x0240;
pub(in super::super) const NVC5B5_LAUNCH_DMA: u32 = 0x0300;
pub(in super::super) const NVC5B5_OFFSET_IN_UPPER: u32 = 0x0400;
pub(in super::super) const NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE: u32 = 1 << 9;

pub(in super::super) const NVC5C0_SET_OBJECT: u32 = 0x0000;
pub(in super::super) const NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
pub(in super::super) const NVC5C0_SEND_PCAS_A: u32 = 0x02B4;
pub(in super::super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
pub(in super::super) const NVC5C0_SET_SPA_VERSION: u32 = 0x0310;
pub(in super::super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
pub(in super::super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
pub(in super::super) const NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

pub(in super::super) const GPFIFO_ENTRIES: u32 = 2048; // 16 KiB ring per channel
pub(in super::super) const PUSHBUF_DWORDS: usize = 1024; // 4 KiB per submit ring slot
pub(in super::super) const PUSHBUF_SLOTS: usize = 128; // 512 KiB coherent ring (safe for deep async CE queues)

pub(in super::super) const PRIV_ROOT: u32 = 0xC1E0_0004;
pub(in super::super) const USER_ROOT: u32 = 0xC100_0000;

#[inline]
pub(in super::super) const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

#[inline]
pub(in super::super) fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(in super::super) fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(in super::super) fn wr16_le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(in super::super) fn rd32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(in super::super) fn wr_mem_desc(
    buf: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    addr_space: u32,
    cache: u32,
) {
    wr64_le(buf, off, base);
    wr64_le(buf, off + 8, size);
    wr32_le(buf, off + 16, addr_space);
    wr32_le(buf, off + 20, cache);
}

#[inline]
pub fn nvm_hdr(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}
