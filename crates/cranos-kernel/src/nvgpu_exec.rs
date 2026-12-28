//! Bare-metal Turing (TU106M, `sm_75`) 5-level `MMU VER2` page tables,
//! `TURING_CHANNEL_GPFIFO_A (0xC46F)`, `TURING_DMA_COPY_A (0xC5B5)`,
//! `TURING_COMPUTE_A (0xC5C0)` `QMDV02_03` hardware queue & P0 boost engine.

mod model_fence;
use model_fence::ModelFence;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU64, Ordering, fence};

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::mem;
use crate::nvgpu::{
    self, DEFAULT_VRAM_TOTAL_BYTES, flush_dma_pub, pramin_read, pramin_write, rd32_pub, wr32_pub,
};
use crate::nvgpu_card::{GpuSysBuf, SharedCardLeaveJob, SharedCardState};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::sync::SpinMutex;
use cranos_runtime::gpu_vas::{
    GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasId,
    GpuVasManager, TURING_MMU_INVALIDATE_ALL_PDB_CMD, TuringPte, encode_instance_block_pdb,
    encode_tlb_invalidate_pdb,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecBenchSummary, NvexecDebugVaSummary, NvexecInitNote, NvexecProbe3dJson, NvexecTimeoutDiag,
    NvexecVramLayoutErrArgs, write_nvexec_bench_summary_into,
    write_nvexec_compute_timeout_err_into, write_nvexec_debug_va_summary_into,
    write_nvexec_dma_mismatch_err_into, write_nvexec_f32_mismatch_err_into,
    write_nvexec_fence_busy_err_into, write_nvexec_fixed_range_err_into,
    write_nvexec_gsp_events_err_into, write_nvexec_init_note_into,
    write_nvexec_packet_exceeds_err_into, write_nvexec_prefixed_display_err_into,
    write_nvexec_probe_3d_json_into, write_nvexec_promote_fail_err_into,
    write_nvexec_promote_missing_err_into, write_nvexec_sysmem_alloc_err_into,
    write_nvexec_timeout_diag_into, write_nvexec_turing_3d_dual_err_into,
    write_nvexec_turing_3d_retry_err_into, write_nvexec_vram_exhausted_err_into,
    write_nvexec_vram_layout_err_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    NvexecMmuFaultBufView, nvexec_dma_bench_word, nvexec_vec_add_operands,
    write_nvexec_mmu_fault_buf_into,
};
use cranos_runtime::nvgpu_host_hotpath::{
    PteDiagKind, push_fifo_engine_entry_into, write_pte_diag_into,
};
use cranos_runtime::ring3_services::{NVGPU_MAX_BOUNDED_QMD_CHAIN, validate_nvgpu_qmd_chain_bound};
use cranos_runtime::vram_layout::{
    C5B5_MAX_COPY_CHUNK, DEFAULT_PT_VRAM_BYTES, VramLayout, VramLayoutRequest,
    encode_turing_pte_run, push_c5b5_copy_cmd, push_c5b5_sem_release, responsive_ui_vram_budget,
};

static BOUNDED_MODEL_CHUNKS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static BOUNDED_MODEL_CHUNKS_REJECTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bounded_chunk_stats() -> (u64, u64) {
    (
        BOUNDED_MODEL_CHUNKS_SUBMITTED.load(Ordering::Relaxed),
        BOUNDED_MODEL_CHUNKS_REJECTED.load(Ordering::Relaxed),
    )
}

fn compute_live_vram_layout() -> Result<VramLayout, String> {
    let (fb_off, pitch_bytes, scanout_rows, scanout_w, scanout_h) =
        match (fb::live_fb_info(), nvgpu::gpu_bar1_phys()) {
            (Some(info), Some(bar1_base)) if info.stride > 0 && info.height > 0 => {
                let off = info
                    .bar1_ptr
                    .checked_sub(bar1_base)
                    .filter(|&o| (o & 0xFFF) == 0)
                    .unwrap_or(0);
                let w = if info.width > 0 {
                    info.width
                } else {
                    info.stride
                };
                (
                    off,
                    (info.stride as u64) * 4,
                    info.height as u64,
                    w,
                    info.height,
                )
            }
            _ => (0, 1920 * 4, 1080, 1920, 1080),
        };
    let (_, _, display_count) = crate::vram_arbiter::live_scanout_geometry();
    let budget = responsive_ui_vram_budget(
        DEFAULT_VRAM_TOTAL_BYTES,
        scanout_w,
        scanout_h,
        display_count,
        crate::gpu_bridge::active_venus_client_count(),
    );
    VramLayout::compute(VramLayoutRequest {
        fb_off,
        pitch_bytes,
        scanout_rows,
        total_vram_bytes: DEFAULT_VRAM_TOTAL_BYTES,
        pt_bytes: DEFAULT_PT_VRAM_BYTES,
        min_ui_pool_bytes: budget.ui_pool_min_bytes(),
        swap_slots: budget.buffers_per_display,
        swap_include_block_linear: true,
    })
    .map_err(|e| {
        let mut msg = String::with_capacity(96);
        write_nvexec_vram_layout_err_into(
            &e,
            NvexecVramLayoutErrArgs {
                fb_off,
                pitch_bytes,
                scanout_rows,
            },
            &mut msg,
        );
        msg
    })
}

// All GPU VAs stay inside [64 GiB .. 512 GiB) (< 1 TiB = 1 << 40) so addr >> 8 fits in 32 bits
// for QMDV02_03, SEND_PCAS_A, GP_ENTRY, and RELEASE0_ADDRESS.
const GPU_VA_RESERVED_PDES: u64 = 0x0010_0000_0000; // 64 GiB (512 MiB window for GSP)
const GPU_VA_RESERVED_SIZE: u64 = 512 << 20;
const GPU_VA_ALLOC_BASE: u64 = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;

const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;

// Turing VFN / Usermode / Flush BAR0 registers (per nouveau tu102_vfn_new + tu102/dev_vm.h).
const NV_UFLUSH_FB_FLUSH: u32 = 0x0007_0000;
const NV_VFN_PRIV_MMU_INVALIDATE_PDB: u32 = 0x00B8_30A0;
const NV_VFN_PRIV_MMU_INVALIDATE_PDB_HI: u32 = 0x00B8_30A4;
const NV_VFN_PRIV_MMU_INVALIDATE: u32 = 0x00B8_30B0;
const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
const NV_PCCSR_CHANNEL_INST_BASE: u32 = 0x0080_0000;

// NVIDIA RM classes & control commands (570.144).
const NV01_ROOT: u32 = 0x0000;
const NV01_DEVICE_0: u32 = 0x0080;
const NV20_SUBDEVICE_0: u32 = 0x2080;
const FERMI_VASPACE_A: u32 = 0x90F1;

const CMD_DMA_UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;
const CMD_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
const CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
const CMD_KGR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0A32;
const CMD_GPU_PROMOTE_CTX: u32 = 0x2080_012B;
const CMD_PERF_BOOST: u32 = 0x2080_200A;
const PERF_BOOST_FLAGS_CLEAR: u32 = 1 << 4; // CUDA_YES | CMD_CLEAR
const PERF_BOOST_FLAGS_MAX: u32 = (1 << 4) | (1 << 6) | 2; // CUDA_YES | CUDA_PRIORITY_HIGH | CMD_BOOST_TO_MAX
const PERF_BOOST_DURATION_SECS: u32 = 10;
const PERF_BOOST_REFRESH_NS: u64 = 3_000_000_000;
const CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
const CMD_BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0A70;
const CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
const CMD_GPFIFO_BIND: u32 = 0xA06F_0104;
const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;
const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT: u32 = 0xC36F_0301;

// Channel / class method offsets.
const NVC46F_NON_STALL_INTERRUPT: u32 = 0x0020;
const NVC46F_SEM_ADDR_LO: u32 = 0x005C;

const NVC5B5_SET_OBJECT: u32 = 0x0000;
const NVC5B5_SET_REMAP_CONST_A: u32 = 0x0700;
const NVC5B5_SET_SEMAPHORE_A: u32 = 0x0240;
const NVC5B5_LAUNCH_DMA: u32 = 0x0300;
const NVC5B5_OFFSET_IN_UPPER: u32 = 0x0400;
const NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE: u32 = 1 << 9;

const NVC5C0_SET_OBJECT: u32 = 0x0000;
const NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
const NVC5C0_SEND_PCAS_A: u32 = 0x02B4;
const NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
const NVC5C0_SET_SPA_VERSION: u32 = 0x0310;
const NVC5C0_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
const NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
const NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

const GPFIFO_ENTRIES: u32 = 2048; // 16 KiB ring per channel
const PUSHBUF_DWORDS: usize = 1024; // 4 KiB per submit ring slot
const PUSHBUF_SLOTS: usize = 128; // 512 KiB coherent ring (safe for deep async CE queues)

const PRIV_ROOT: u32 = 0xC1E0_0004;
const USER_ROOT: u32 = 0xC100_0000;

#[inline]
const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

#[inline]
fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr16_le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn rd32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn wr_mem_desc(buf: &mut [u8], off: usize, base: u64, size: u64, addr_space: u32, cache: u32) {
    wr64_le(buf, off, base);
    wr64_le(buf, off + 8, size);
    wr32_le(buf, off + 16, addr_space);
    wr32_le(buf, off + 20, cache);
}

#[derive(Clone, Copy)]
struct PteFlags {
    sysmem: bool,
    uncached: bool,
    priv_bit: bool,
    ro_bit: bool,
}

#[derive(Clone, Copy)]
struct BlCopyGeom {
    bl_row_stride_bytes: u32,
    pitch_bytes: u32,
    line_bytes: u32,
    height: u32,
}

#[derive(Clone, Copy)]
struct PromoteChan {
    client: u32,
    subdev: u32,
    ch_obj: u32,
}

#[inline]
pub fn nvm_hdr(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}

struct PtNode {
    vram_paddr: u64,
    children: Vec<(u16, Box<PtNode>)>,
}

impl PtNode {
    fn new(vram_paddr: u64) -> Self {
        Self {
            vram_paddr,
            children: Vec::new(),
        }
    }

    fn find_mut(&mut self, idx: u16) -> Option<&mut PtNode> {
        for (k, v) in &mut self.children {
            if *k == idx {
                return Some(v.as_mut());
            }
        }
        None
    }
}

struct GpuMmu {
    bar0: u64,
    layout: VramLayout,
    pt_vram_cur: u64,
    vram_cur: u64,
    va_cur: u64,
    root: PtNode,
    // Watermark saved after engine init so LLM model unloads reclaim 100% of model data VRAM.
    // Page tables (pt_vram_cur) and virtual addresses (va_cur, 448 GiB window) stay monotonic so
    // bench/model resets can never overwrite live page tables or mix 2 MiB and 4 KiB PDE entries.
    model_vram_mark: u64,
    // Reusable 4 KiB staging buffer for PRAMIN PTE/PDE batch writes (eliminates per-map vec! allocs).
    pte_batch: [u8; 4096],
}

impl GpuMmu {
    fn new(bar0: u64, layout: VramLayout) -> Result<Self, String> {
        let mut mmu = Self {
            bar0,
            layout,
            pt_vram_cur: layout.pt_vram_base,
            vram_cur: layout.vram_alloc_base,
            va_cur: GPU_VA_ALLOC_BASE,
            root: PtNode::new(0),
            model_vram_mark: 0,
            pte_batch: [0u8; 4096],
        };
        let root_pa = mmu.alloc_pt_page()?;
        mmu.root.vram_paddr = root_pa;
        Ok(mmu)
    }

    fn alloc_pt_page(&mut self) -> Result<u64, String> {
        let pa = self.pt_vram_cur;
        let end = pa + 0x1000;
        if end > self.layout.pt_vram_limit {
            return Err(String::from("GPU page-table VRAM pool exhausted"));
        }
        self.pt_vram_cur = end;
        let zeros = [0u8; 4096];
        pramin_write(self.bar0, pa, &zeros);
        fb_flush(self.bar0);
        Ok(pa)
    }

    fn alloc_vram(&mut self, size: u64, align: u64) -> Result<u64, String> {
        let a = align.max(0x1000);
        let s = align_up(size.max(1), 0x1000);
        let pa = align_up(self.vram_cur, a);
        let end = pa
            .checked_add(s)
            .ok_or_else(|| String::from("VRAM overflow"))?;
        if end > self.layout.vram_alloc_limit {
            let mut msg = String::with_capacity(64);
            write_nvexec_vram_exhausted_err_into(
                s >> 20,
                self.layout.vram_alloc_limit.saturating_sub(pa) >> 20,
                &mut msg,
            );
            return Err(msg);
        }
        self.vram_cur = end;
        Ok(pa)
    }

    fn alloc_vram_zeroed(&mut self, size: u64, align: u64) -> Result<u64, String> {
        let pa = self.alloc_vram(size, align)?;
        let zeros = [0u8; 4096];
        let mut off = 0u64;
        let total = align_up(size.max(1), 0x1000);
        while off < total {
            let chunk = ((total - off) as usize).min(zeros.len());
            pramin_write(self.bar0, pa + off, &zeros[..chunk]);
            off += chunk as u64;
        }
        Ok(pa)
    }

    fn alloc_va(&mut self, size: u64, align: u64) -> u64 {
        let a = align.max(0x1000);
        let va = align_up(self.va_cur, a);
        self.va_cur = va + align_up(size.max(1), a);
        va
    }

    #[inline]
    fn write_u64_vram(bar0: u64, pa: u64, val: u64) {
        pramin_write(bar0, pa, &val.to_le_bytes());
    }

    #[inline]
    fn write_u128_vram(bar0: u64, pa: u64, lo: u64, hi: u64) {
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&lo.to_le_bytes());
        buf[8..].copy_from_slice(&hi.to_le_bytes());
        pramin_write(bar0, pa, &buf);
    }

    fn ensure_top3(&mut self, va: u64) -> Result<[u64; 3], String> {
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let bar0 = self.bar0;
        let r_pa = self.root.vram_paddr;

        if self.root.find_mut(i0).is_none() {
            let pa = self.alloc_pt_page()?;
            // NV_MMU_VER2_PDE: aperture=1 (VID_MEM), address = pa >> 4
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(bar0, r_pa + (i0 as u64) * 8, pde);
            self.root.children.push((i0, Box::new(PtNode::new(pa))));
        }
        let l1_pa = self.root.find_mut(i0).unwrap().vram_paddr;
        let need_l2 = self.root.find_mut(i0).unwrap().find_mut(i1).is_none();
        if need_l2 {
            let pa = self.alloc_pt_page()?;
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(bar0, l1_pa + (i1 as u64) * 8, pde);
            self.root
                .find_mut(i0)
                .unwrap()
                .children
                .push((i1, Box::new(PtNode::new(pa))));
        }
        let l2_pa = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .vram_paddr;
        let _ = i2;
        Ok([r_pa, l1_pa, l2_pa])
    }

    fn ensure_pd0(&mut self, va: u64) -> Result<u64, String> {
        let [_, _, l2_pa] = self.ensure_top3(va)?;
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let need_l3 = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .is_none();
        if need_l3 {
            let pa = self.alloc_pt_page()?;
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(self.bar0, l2_pa + (i2 as u64) * 8, pde);
            self.root
                .find_mut(i0)
                .unwrap()
                .find_mut(i1)
                .unwrap()
                .children
                .push((i2, Box::new(PtNode::new(pa))));
        }
        Ok(self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .vram_paddr)
    }

    fn ensure_spt(&mut self, va: u64) -> Result<u64, String> {
        let l3_pa = self.ensure_pd0(va)?;
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let i3 = ((va >> 21) & 0xFF) as u16;
        let need_l4 = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .find_mut(i3)
            .is_none();
        if need_l4 {
            let pa = self.alloc_pt_page()?;
            // DUAL_PDE small 4 KiB PT lives in upper 64 bits: aperture_small=1, addr=pa>>4.
            let hi = (pa >> 4) | (1u64 << 1);
            Self::write_u128_vram(self.bar0, l3_pa + (i3 as u64) * 16, 0, hi);
            self.root
                .find_mut(i0)
                .unwrap()
                .find_mut(i1)
                .unwrap()
                .find_mut(i2)
                .unwrap()
                .children
                .push((i3, Box::new(PtNode::new(pa))));
        }
        Ok(self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .find_mut(i3)
            .unwrap()
            .vram_paddr)
    }

    #[inline]
    fn make_pte_kind(
        paddr: u64,
        sysmem: bool,
        uncached: bool,
        priv_bit: bool,
        ro_bit: bool,
        kind: u8,
    ) -> u64 {
        // NV_MMU_VER2_PTE: valid=1, aper=0(VID)/2(SYS_COH), vol, priv(5), ro(6), kind(63:56).
        TuringPte {
            phys_addr: paddr & !0xFFFu64,
            aperture: if sysmem {
                GpuMemAperture::SysmemCoherent
            } else {
                GpuMemAperture::Vram
            },
            volatile: sysmem || uncached,
            privileged: priv_bit,
            read_only: ro_bit,
            atomic_disable: false,
            kind,
        }
        .encode()
        .expect("TuringPte encoding must succeed for 4 KiB-aligned GPU physical addresses")
    }

    fn map_range_kind(
        &mut self,
        va_start: u64,
        pa_start: u64,
        size: u64,
        flags: PteFlags,
        kind: u8,
    ) -> Result<(), String> {
        let len = align_up(size.max(1), 0x1000);
        let mut off = 0u64;
        const HUGE_2M: u64 = 2 << 20;
        while off < len {
            let va = va_start + off;
            let pa = pa_start + off;
            let rem = len - off;
            if rem >= HUGE_2M && (va & (HUGE_2M - 1)) == 0 && (pa & (HUGE_2M - 1)) == 0 {
                let l3_pa = self.ensure_pd0(va)?;
                let i3_start = ((va >> 21) & 0xFF) as usize;
                let max_run = (256 - i3_start).min((rem / HUGE_2M) as usize);
                let base_pte = Self::make_pte_kind(
                    pa,
                    flags.sysmem,
                    flags.uncached,
                    flags.priv_bit,
                    flags.ro_bit,
                    kind,
                );
                let batch_len =
                    encode_turing_pte_run(&mut self.pte_batch, base_pte, max_run, HUGE_2M, 16)
                        .ok_or_else(|| String::from("2 MiB Turing PTE batch overflow"))?;
                pramin_write(
                    self.bar0,
                    l3_pa + (i3_start as u64) * 16,
                    &self.pte_batch[..batch_len],
                );
                off += (max_run as u64) * HUGE_2M;
            } else {
                let spt_pa = self.ensure_spt(va)?;
                let i4_start = ((va >> 12) & 0x1FF) as usize;
                let max_run = (512 - i4_start).min((rem / 0x1000) as usize).max(1);
                let base_pte = Self::make_pte_kind(
                    pa,
                    flags.sysmem,
                    flags.uncached,
                    flags.priv_bit,
                    flags.ro_bit,
                    kind,
                );
                let batch_len =
                    encode_turing_pte_run(&mut self.pte_batch, base_pte, max_run, 0x1000, 8)
                        .ok_or_else(|| String::from("4 KiB Turing PTE batch overflow"))?;
                pramin_write(
                    self.bar0,
                    spt_pa + (i4_start as u64) * 8,
                    &self.pte_batch[..batch_len],
                );
                off += (max_run as u64) * 0x1000;
            }
        }
        Ok(())
    }

    fn map_range(
        &mut self,
        va_start: u64,
        pa_start: u64,
        size: u64,
        flags: PteFlags,
    ) -> Result<(), String> {
        self.map_range_kind(va_start, pa_start, size, flags, 0)
    }

    fn valloc_vram_flags(
        &mut self,
        size: u64,
        align: u64,
        zero: bool,
        uncached: bool,
        priv_bit: bool,
        ro_bit: bool,
    ) -> Result<(u64, u64), String> {
        let a = if size >= (2 << 20) {
            align.max(2 << 20)
        } else {
            align.max(0x1000)
        };
        let pa = if zero {
            self.alloc_vram_zeroed(size, a)?
        } else {
            self.alloc_vram(size, a)?
        };
        let va = self.alloc_va(size, a);
        self.map_range(
            va,
            pa,
            size,
            PteFlags {
                sysmem: false,
                uncached,
                priv_bit,
                ro_bit,
            },
        )?;
        Ok((va, pa))
    }

    fn valloc_vram(
        &mut self,
        size: u64,
        align: u64,
        zero: bool,
        uncached: bool,
    ) -> Result<(u64, u64), String> {
        self.valloc_vram_flags(size, align, zero, uncached, false, false)
    }

    fn valloc_sysmem(&mut self, size: u64, align: u64) -> Result<(u64, u64), String> {
        let a = align.max(0x1000);
        let sz = align_up(size.max(1), 0x1000);
        let pa = mem::alloc_dma_zeroed(sz as usize, a as usize).ok_or_else(|| {
            let mut msg = String::with_capacity(48);
            write_nvexec_sysmem_alloc_err_into(sz >> 10, &mut msg);
            msg
        })?;
        let va = self.alloc_va(sz, a);
        self.map_range(
            va,
            pa,
            sz,
            PteFlags {
                sysmem: true,
                uncached: true,
                priv_bit: false,
                ro_bit: false,
            },
        )?;
        Ok((va, pa))
    }

    fn flush_tlb(&self) {
        flush_tlb_for_pdb(self.bar0, self.root.vram_paddr, true);
    }
}

fn flush_tlb_for_pdb(bar0: u64, pdb_phys: u64, all_pdb: bool) {
    fence(Ordering::SeqCst);
    fb_flush(bar0);
    let (pdb_lo, pdb_hi, targeted_cmd) = encode_tlb_invalidate_pdb(pdb_phys).unwrap_or((
        (pdb_phys >> 8) as u32,
        (pdb_phys >> 40) as u32,
        TURING_MMU_INVALIDATE_ALL_PDB_CMD,
    ));
    // Program PDB and invalidate VA/PDB entries with sysmembar (per tu102_vmm_flush).
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE_PDB, pdb_lo);
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE_PDB_HI, pdb_hi);
    // TRIGGER | ACK_GLOBALLY (1<<7) | SYS_MEMBAR (1<<6) | [ALL_PDB] | ALL_VA (tu102/dev_vm.h)
    // so GPC/TPC uTLBs finish invalidating before the next DMA or 3D draw executes.
    let cmd = if all_pdb {
        TURING_MMU_INVALIDATE_ALL_PDB_CMD
    } else {
        targeted_cmd
    };
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE, cmd);
    let start = cpu::now_nanos();
    while (rd32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE) & 0x8000_0000) != 0 {
        if cpu::now_nanos().saturating_sub(start) > 1_000_000_000 {
            kprintln!("[nvgpu] warn: MMU_INVALIDATE timeout");
            break;
        }
        cpu::busy_wait_us(2);
    }
}

/// Official Turing `NVC5C0_QMDV02_03` 256-byte Queue Meta Data builder (`clc5c0qmd.h`).
#[derive(Clone, Copy)]
pub struct QmdV203 {
    pub bytes: [u8; 256],
}

impl QmdV203 {
    pub const fn zeroed() -> Self {
        Self { bytes: [0u8; 256] }
    }

    /// Sets multi-word bitfield `MW(hi:lo)` (inclusive bit indices in 0..2048).
    #[inline]
    pub fn set_bits(&mut self, hi: usize, lo: usize, val: u64) {
        let width = hi - lo + 1;
        let mut v = if width >= 64 {
            val
        } else {
            val & ((1u64 << width) - 1)
        };
        let mut bit = lo;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit / 8;
            let bit_off = bit % 8;
            let take = rem.min(8 - bit_off);
            let mask = (((1u16 << take) - 1) << bit_off) as u8;
            self.bytes[byte_idx] = (self.bytes[byte_idx] & !mask) | (((v as u8) << bit_off) & mask);
            v >>= take;
            bit += take;
            rem -= take;
        }
    }

    /// Initializes a Turing `sm_75` QMD pointing at `prog_va` and `cbuf0_va`.
    pub fn build_kernel(
        kern: &NvKernelBlob,
        prog_va: u64,
        cbuf0_va: u64,
        grid_x: u32,
        block_x: u32,
    ) -> Self {
        let mut q = Self::zeroed();
        let shmem_aligned = align_up(0x400 + (kern.shmem as u64), 256);
        let smem_cfg: u64 = if shmem_aligned <= 32 * 1024 {
            0x09
        } else {
            0x11
        }; // Turing 32K / 64K
        let cbuf0_sz_shifted4 = align_up((kern.cbuf0_size as u64).max(0x180), 256) >> 4;
        let prefetch_sz = (align_up(kern.code.len() as u64, 256) >> 8).min(0x1FF);

        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(287, 256, (prog_va >> 8) & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 3); // CWD_MEMBAR_TYPE = L1_MEMBAR (L2/VRAM only; tail sets L1_SYSMEMBAR)
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(415, 384, grid_x as u64); // CTA_RASTER_WIDTH
        q.set_bits(431, 416, 1); // CTA_RASTER_HEIGHT
        q.set_bits(463, 448, 1); // CTA_RASTER_DEPTH
        q.set_bits(561, 544, shmem_aligned); // SHARED_MEMORY_SIZE
        q.set_bits(568, 562, smem_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(575, 569, 0x11); // MAX_SM_CONFIG_SHARED_MEM_SIZE (64 KiB on Turing)
        q.set_bits(579, 576, 3); // QMD_VERSION = 3 (02_03)
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2
        q.set_bits(607, 592, block_x as u64); // CTA_THREAD_DIMENSION0
        q.set_bits(623, 608, 1); // CTA_THREAD_DIMENSION1
        q.set_bits(639, 624, 1); // CTA_THREAD_DIMENSION2
        q.set_bits(640, 640, 1); // CONSTANT_BUFFER_VALID(0)
        q.set_bits(656, 648, kern.nregs as u64); // REGISTER_COUNT_V
        q.set_bits(663, 657, smem_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(959, 955, 1); // BARRIER_COUNT = 1
        q.set_bits(983, 960, 0x240); // SHADER_LOCAL_MEMORY_HIGH_SIZE
        q.set_bits(991, 984, (kern.nregs as u64).min(255)); // REGISTER_COUNT
        q.set_bits(1000, 992, (prog_va >> 40) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        q.set_bits(1009, 1001, prefetch_sz); // PROGRAM_PREFETCH_SIZE
        q.set_bits(1023, 1016, 0x75); // SASS_VERSION = sm_75
        // Constant buffer 0 (i = 0)
        q.set_bits(1055, 1024, cbuf0_va & 0xFFFF_FFFF); // CONSTANT_BUFFER_ADDR_LOWER(0)
        q.set_bits(1072, 1056, (cbuf0_va >> 32) & 0x1_FFFF); // CONSTANT_BUFFER_ADDR_UPPER(0)
        q.set_bits(1074, 1074, 1); // CONSTANT_BUFFER_INVALIDATE(0)
        q.set_bits(1087, 1075, cbuf0_sz_shifted4); // CONSTANT_BUFFER_SIZE_SHIFTED4(0)
        // Program entry VA
        q.set_bits(1567, 1536, prog_va & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        q.set_bits(1584, 1568, (prog_va >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER
        q
    }

    pub fn set_dependent(&mut self, next_qmd_va: u64) {
        self.set_bits(141, 141, 1); // DEPENDENT_QMD_SCHEDULE_ENABLE
        self.set_bits(142, 142, 1); // DEPENDENT_QMD_TYPE = GRID
        self.set_bits(511, 480, (next_qmd_va >> 8) & 0xFFFF_FFFF); // DEPENDENT_QMD_POINTER
    }

    pub fn clear_dependent(&mut self) {
        self.set_bits(141, 141, 0);
        self.set_bits(511, 480, 0);
    }

    pub fn set_release0(&mut self, sem_va: u64, payload: u32) {
        self.set_bits(138, 138, 1); // SEMAPHORE_RELEASE_ENABLE0
        self.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR before host semaphore release
        self.set_bits(767, 736, sem_va & 0xFFFF_FFFF);
        self.set_bits(775, 768, (sem_va >> 32) & 0xFF);
        self.set_bits(799, 799, 1); // ONE_WORD
        self.set_bits(831, 800, payload as u64);
    }

    pub fn set_release1_timestamp(&mut self, rec_va: u64, tag: u32) {
        self.set_bits(139, 139, 1); // SEMAPHORE_RELEASE_ENABLE1
        self.set_bits(863, 832, rec_va & 0xFFFF_FFFF); // RELEASE1_ADDRESS_LOWER
        self.set_bits(871, 864, (rec_va >> 32) & 0xFF); // RELEASE1_ADDRESS_UPPER
        self.set_bits(895, 895, 0); // FOUR_WORDS: [tag: u32, 0: u32, gpu_ts_ns: u64]
        self.set_bits(927, 896, tag as u64); // RELEASE1_PAYLOAD
    }

    pub fn clear_release0(&mut self) {
        self.set_bits(138, 138, 0);
        self.set_bits(369, 368, 3); // CWD_MEMBAR_TYPE = L1_MEMBAR for interior chained QMD
    }
}

/// Initializes standard `sm_75` driver header words in `cbuf0[0..0x160]`.
pub fn init_cbuf0_header(cbuf: &mut [u8], grid_x: u32, block_x: u32) {
    cbuf.fill(0);
    wr32_le(cbuf, 0x00, block_x); // %ntid.x
    wr32_le(cbuf, 0x04, 1); // %ntid.y
    wr32_le(cbuf, 0x08, 1); // %ntid.z
    wr32_le(cbuf, 0x0C, grid_x); // %nctaid.x
    wr32_le(cbuf, 0x10, 1); // %nctaid.y
    wr32_le(cbuf, 0x14, 1); // %nctaid.z
    wr64_le(cbuf, 0x18, SHARED_MEM_WINDOW); // words 6..7
    wr64_le(cbuf, 0x20, LOCAL_MEM_WINDOW); // words 8..9
    wr64_le(cbuf, 0x28, 0x00FF_FDC0); // words 10..11
}

struct GpChannel {
    ring_vram_pa: u64,
    userd_vram_pa: u64,
    ramfc_vram_pa: u64,
    pb_va: u64,
    pb_sys_pa: u64,
    sem_va: u64,
    sem_sys_pa: u64,
    sem_seq: u32,
    put: u32,
    chid: u32,
    token: u32,
}

#[inline]
fn fb_flush(bar0: u64) {
    wr32_pub(bar0, NV_UFLUSH_FB_FLUSH, 1);
    for _ in 0..2000 {
        if (rd32_pub(bar0, NV_UFLUSH_FB_FLUSH) & 1) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

impl GpChannel {
    fn submit(&mut self, bar0: u64, words: &[u32]) {
        assert!(words.len() <= PUSHBUF_DWORDS, "GpChannel pushbuf overflow");
        let slot = (self.put as usize) & (PUSHBUF_SLOTS - 1);
        let pb_off = slot * PUSHBUF_DWORDS * 4;
        let dst = (self.pb_sys_pa + pb_off as u64) as *mut u32;
        for (i, &w) in words.iter().enumerate() {
            unsafe { write_volatile(dst.add(i), w) };
        }
        flush_dma_pub(self.pb_sys_pa + pb_off as u64, words.len() * 4);

        let cmd_va = self.pb_va + pb_off as u64;
        // NVC46F GP_ENTRY: addr[39:2] | LEVEL_MAIN(0) | len_dwords(<<42)
        let entry: u64 = (cmd_va & 0x00FF_FFFF_FFFC) | ((words.len() as u64) << 42);
        let ring_idx = (self.put % GPFIFO_ENTRIES) as u64;
        pramin_write(bar0, self.ring_vram_pa + ring_idx * 8, &entry.to_le_bytes());

        self.put = self.put.wrapping_add(1);
        let gp_put = self.put % GPFIFO_ENTRIES;
        pramin_write(bar0, self.userd_vram_pa + 0x8C, &gp_put.to_le_bytes());
        fence(Ordering::SeqCst);
        fb_flush(bar0);
        wr32_pub(bar0, NV_USERMODE_DOORBELL, self.token);
    }

    fn wait_sem(&self, bar0: u64, target: u32, timeout_ms: u64, label: &str) -> Result<(), String> {
        self.wait_sem_at(bar0, self.sem_sys_pa, target, timeout_ms, label)
    }

    fn wait_sem_at(
        &self,
        bar0: u64,
        addr: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;
        let ptr = addr as *const u32;
        loop {
            fence(Ordering::Acquire);
            let cur = unsafe { read_volatile(ptr) };
            if cur.wrapping_sub(target) < 0x8000_0000 {
                return Ok(());
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                let mut gp_get_b = [0u8; 4];
                let mut gp_put_b = [0u8; 4];
                let mut r_userd = [0u8; 8];
                let mut r_gp = [0u8; 8];
                let mut r_gpstate = [0u8; 8];
                let mut r_chid = [0u8; 4];
                pramin_read(bar0, self.userd_vram_pa + 0x88, &mut gp_get_b);
                pramin_read(bar0, self.userd_vram_pa + 0x8C, &mut gp_put_b);
                pramin_read(bar0, self.ramfc_vram_pa + 0x008, &mut r_userd);
                pramin_read(bar0, self.ramfc_vram_pa + 0x048, &mut r_gp);
                pramin_read(bar0, self.ramfc_vram_pa + 0x088, &mut r_gpstate);
                pramin_read(bar0, self.ramfc_vram_pa + 0x0E8, &mut r_chid);
                let ccsr0 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + self.chid * 8);
                let ccsr1 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + self.chid * 8 + 4);
                let pfifo_intr = rd32_pub(bar0, 0x002100);
                let pbdma0_intr = rd32_pub(bar0, 0x040100);
                let pgr_intr = rd32_pub(bar0, 0x400100);
                let pgr_exc = rd32_pub(bar0, 0x400108);
                let pgr_clserr = rd32_pub(bar0, 0x400110);
                let pgr_stat = rd32_pub(bar0, 0x400700);
                let pgr_taddr = rd32_pub(bar0, 0x400704);
                let pgr_tdata = rd32_pub(bar0, 0x400708);
                let errs = nvgpu::drain_gsp_events();
                let fb_dump = dump_mmu_fault_buffers(bar0);
                let sm_gesr = rd32_pub(bar0, 0x419E44);
                let sm_wesr = rd32_pub(bar0, 0x419E48);
                let sm_wpc = rd32_pub(bar0, 0x419E50);
                let tex_esr = rd32_pub(bar0, 0x419A04);
                let mut msg = String::with_capacity(384 + fb_dump.len() + errs.len() * 32);
                write_nvexec_timeout_diag_into(
                    &NvexecTimeoutDiag {
                        label,
                        cur,
                        target,
                        gp_get: u32::from_le_bytes(gp_get_b),
                        gp_put: u32::from_le_bytes(gp_put_b),
                        chid: self.chid,
                        token: self.token,
                        ccsr0,
                        ccsr1,
                        r_userd: u64::from_le_bytes(r_userd),
                        want_userd: self.userd_vram_pa,
                        r_gp: u64::from_le_bytes(r_gp),
                        r_gpos: u64::from_le_bytes(r_gpstate),
                        r_cid: u32::from_le_bytes(r_chid),
                        pfifo_intr,
                        pbdma0_intr,
                        pgr_intr,
                        pgr_exc,
                        pgr_clserr,
                        pgr_stat,
                        pgr_taddr,
                        pgr_tdata,
                        sm_gesr,
                        sm_wesr,
                        sm_wpc,
                        tex_esr,
                        fault0: rd32_pub(bar0, 0x0010_0E4C),
                        fault1: rd32_pub(bar0, 0x0010_0E50),
                        fault_st: rd32_pub(bar0, 0x0010_0E60),
                        fb_dump: &fb_dump,
                    },
                    &errs,
                    &mut msg,
                );
                return Err(msg);
            }
            core::hint::spin_loop();
        }
    }

    fn gp_get(&self, bar0: u64) -> u32 {
        let mut b = [0u8; 4];
        pramin_read(bar0, self.userd_vram_pa + 0x88, &mut b);
        u32::from_le_bytes(b)
    }
}

#[cold]
fn dump_mmu_fault_buffers(bar0: u64) -> String {
    let mut out = String::with_capacity(256);
    for i in 0..2u32 {
        // NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_LO/HI/GET/PUT/SIZE(i) (tu102/dev_vm.h).
        let base = 0x00B8_3000 + i * 32;
        let lo = rd32_pub(bar0, base);
        let hi = rd32_pub(bar0, base + 4);
        let get = rd32_pub(bar0, base + 8);
        let put = rd32_pub(bar0, base + 12);
        let sz = rd32_pub(bar0, base + 16);
        let addr = ((hi as u64) << 32) | ((lo as u64) & !0xFFFu64);
        let aper = (lo >> 1) & 3;
        let entries = sz & 0xF_FFFF;
        let p_idx = put & 0xF_FFFF;
        let idx = (if p_idx > 0 {
            p_idx - 1
        } else {
            entries.saturating_sub(1)
        }) as u64;
        let raw = if entries > 0
            && addr != 0
            && aper == 0
            && addr.saturating_add(entries as u64 * 32) <= 0x2_0000_0000
        {
            let mut b = [0u8; 32];
            pramin_read(bar0, addr + idx * 32, &mut b);
            Some(b)
        } else if entries > 0
            && addr != 0
            && aper >= 2
            && addr.saturating_add(entries as u64 * 32) <= 0x10_0000_0000
        {
            let mut b = [0u8; 32];
            let p = (addr + idx * 32) as *const u8;
            for (k, dst) in b.iter_mut().enumerate() {
                *dst = unsafe { read_volatile(p.add(k)) };
            }
            Some(b)
        } else {
            None
        };
        write_nvexec_mmu_fault_buf_into(
            &mut out,
            &NvexecMmuFaultBufView {
                idx: i,
                lo,
                addr,
                get,
                put,
                sz,
                entry_raw: raw.as_ref(),
            },
        );
    }
    out
}

#[derive(Clone, Copy)]
pub struct LoadedKernels {
    pub vec_add: u64,
    pub bw_read: u64,
    pub repack_q8_0: u64,
    pub embed_q8_0_f32: u64,
    pub rms_norm_quant_q8_0: u64,
    pub quant_f32_to_q8_0: u64,
    pub swiglu_quant_q8_0: u64,
    pub matvec_q8_0_dp4a: u64,
    pub rope_kv_store_f16: u64,
    pub gqa_attn_f16_hd128: u64,
    pub argmax_f32: u64,
    pub ui_aurora_1080p: u64,
    pub ui_composite_rect: u64,
    pub ui_frost_box_h: u64,
    pub ui_frost_box_v_masked: u64,
    pub ui_glass_blur_h: u64,
    pub ui_glass_blur_v_tint: u64,
}

#[derive(Clone, Copy)]
struct GrCtxDesc {
    id: u16,
    size: u64,
    global: bool,
    init: bool,
    ro: bool,
}

struct NativeComputeState {
    arch: cranos_nv::NvArch,
    classes: cranos_nv::NvClassIds,
    bar0: u64,
    mmu: GpuMmu,
    user_dev: u32,
    user_subdev: u32,
    user_vas: u32,
    priv_gr_ch: u32,
    user_gr_ch: u32,
    next_rm_handle: u32,
    turing_3d_obj: Option<u32>,
    compute_ch: GpChannel,
    // Keep the arena pinned if the session disappears between submit and poll.
    model_fence: ModelFence,
    copy_ch: GpChannel,
    // Reusable single-kernel QMD + cbuf0 slot in coherent sysmem (1 KiB).
    scratch_qmd_va: u64,
    scratch_qmd_pa: u64,
    // Reusable 16 MiB coherent sysmem staging buffer for DMA uploads/downloads.
    stage_sys_va: u64,
    stage_sys_pa: u64,
    stage_bytes: usize,
    remap_failed: bool,
    // Cached read-only 2 MiB-huge-page GPU VA mapping of the host physical Model Arena.
    arena_ro_map: Option<(u64, u64, u64)>,
    // Tracks dynamic P0 compute boost so native GSP stays at cool idle P8 at rest (#415 point 128).
    boost_active: bool,
    boost_refresh_ns: u64,
    // Isolated per-client VAS tracker registration for this bare-metal Turing PDB.
    vas_id: Option<GpuVasId>,
    // Per-client GMMU domain token for bare-metal native compute client.
    domain_token: Option<cranos_runtime::gpu_vas::GpuVasToken>,
    // Reusable pushbuffer scratch for `dma_copy_batch_async` (eliminates per-submit heap allocs).
    copy_pb_scratch: Vec<u32>,
}

enum ComputeBackend {
    Native(Box<NativeComputeState>),
    Shared(Box<SharedCardState>),
}

pub struct ComputeState {
    backend: ComputeBackend,
    pub kernels: LoadedKernels,
    pub stage_bytes: usize,
    pub(crate) guest_target_va: u64,
}

static mut COMPUTE: Option<ComputeState> = None;
static GPU_VAS: SpinMutex<Option<GpuVasManager>> = SpinMutex::new(None);

fn with_vas_manager<R>(f: impl FnOnce(&mut GpuVasManager) -> R) -> R {
    let mut guard = GPU_VAS.lock();
    let mgr = guard.get_or_insert_with(GpuVasManager::default);
    f(mgr)
}

/// Returns a read-only JSON snapshot of isolated per-client GPU Virtual Address Spaces,
/// distinct hardware PDBs, physical confinement counters, and pending TLB invalidations.
pub fn vas_status_json() -> String {
    with_vas_manager(|mgr| mgr.status_json(is_compute_ready(), is_shared_compute_ready()))
}

/// Returns a read-only JSON snapshot of the per-client 5-level Turing GMMU VAS domain.
pub fn vas_clients_json() -> String {
    crate::gpu_vas_host::clients_status_json(is_compute_ready(), is_shared_compute_ready())
}

/// Runs the isolated bare-metal per-client GPU VAS & 5-level Turing GMMU verification suite.
pub fn vas_selftest_json() -> String {
    crate::gpu_vas_host::run_selftest_json()
}

pub fn with_compute<R>(
    f: impl FnOnce(&mut ComputeState) -> Result<R, String>,
) -> Result<R, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }
        .ok_or_else(|| String::from("GPU compute engine not initialized (POST /gpu/init first)"))?;
    f(st)
}

/// Returns `true` ONLY when the bare-metal native GSP compute/3D engine owns the GPU.
/// UI/3D/Vulkan/PRAMIN consumers MUST gate on this so they never touch bare-metal registers
/// while `gpu_service` owns the card.
pub fn is_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_native)
    }
}

/// Sets or clears dynamic P0 compute boost on the native GSP driver (`#415` point 128).
/// Uses a bounded 10 s duration (refreshed every 3 s while computing) and clears explicitly to
/// idle P8 once the last step finishes. No-op when native compute is inactive or on shared card.
pub fn set_compute_boost(active: bool) {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() }) else {
        return;
    };
    st.set_perf_boost(active);
}

/// Returns `true` while dynamic P0 compute boost is asserted on native GSP.
pub fn is_compute_boost_active() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| matches!(&st.backend, ComputeBackend::Native(n) if n.boost_active))
    }
}

/// Queries the live P-state of the native GSP driver (`None` when native compute is inactive).
pub fn native_pstate() -> Option<u32> {
    let st = unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref()? };
    st.is_native().then(|| st.query_pstate())
}

/// Returns `true` when the shared GPU-service compute worker is open and healthy.
pub fn is_shared_compute_ready() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && !st.is_lost())
    }
}

pub(crate) fn shared_bar0() -> Option<u64> {
    match unsafe { (*core::ptr::addr_of!(COMPUTE)).as_ref() } {
        Some(ComputeState {
            backend: ComputeBackend::Shared(card),
            ..
        }) if !card.is_lost() => Some(card.bar0()),
        _ => None,
    }
}

/// Returns `true` when a shared compute backend is installed but its worker or service died.
pub fn is_shared_compute_lost() -> bool {
    unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(|st| st.is_shared_card() && st.is_lost())
    }
}

/// Returns `true` when either native bare-metal compute OR a healthy shared compute worker is
/// ready for LLM inference.
pub fn is_llm_compute_ready() -> bool {
    is_compute_ready() || is_shared_compute_ready()
}

pub fn is_compute_paused() -> bool {
    crate::nvgpu_card::is_compute_paused()
}

/// Pauses new LLM GPU submissions at a batch boundary and waits for active GPU work to drain,
/// preserving the channel, weights, KV cache, and expert cache (zero replay on resume).
pub fn pause_compute() -> Result<(), String> {
    crate::nvgpu_card::set_compute_paused(true);
    if is_llm_compute_ready()
        && let Err(err) = with_compute(|st| st.drain_idle(2_000))
    {
        crate::nvgpu_card::set_compute_paused(false);
        return Err(err);
    }
    Ok(())
}

/// Resumes LLM GPU submissions immediately on the preserved channel and KV state.
pub fn resume_compute() {
    crate::nvgpu_card::set_compute_paused(false);
}

/// Installs an already opened [`SharedCardState`] into the global compute slot (unless native
/// bare-metal compute took ownership in the meantime).
pub fn install_shared_compute(shared: SharedCardState) -> bool {
    if is_compute_ready() {
        shared.teardown();
        return false;
    }
    if is_shared_compute_ready() || is_shared_compute_lost() {
        teardown_shared();
    }
    let kernels = shared.kernels;
    let stage_bytes = shared.stage_bytes();
    unsafe {
        COMPUTE = Some(ComputeState {
            backend: ComputeBackend::Shared(Box::new(shared)),
            kernels,
            stage_bytes,
            guest_target_va: 0,
        });
    }
    true
}

/// Opens a hardware shared compute worker on the running `gpu_service` if native compute is not
/// active and the service is ready. Rejects `software=true` workers cleanly.
pub fn try_attach_shared_compute() -> bool {
    if is_compute_ready() || is_shared_compute_ready() {
        return true;
    }
    if is_shared_compute_lost() {
        teardown_shared();
    }
    if !crate::gpu_bridge::is_card_service_ready()
        || crate::nvgpu_card::is_shared_card_unsupported()
    {
        return false;
    }
    match SharedCardState::open_hardware() {
        Ok(shared) => install_shared_compute(shared),
        Err(err) => {
            kprintln!("[nvgpu-card] shared compute attach skipped: {}", err);
            false
        }
    }
}

/// Ensures any active shared-card weights `ReadWindow` is unmapped before releasing the model arena.
/// If normal `CardGive` cannot run (e.g. lost worker), tears down the shared compute link first so
/// the worker is reaped before closing the IOMMU window.
pub fn release_shared_weights_window() {
    let need_teardown = unsafe {
        match (*core::ptr::addr_of_mut!(COMPUTE)).as_mut() {
            Some(st) => match &mut st.backend {
                ComputeBackend::Shared(s) => s.ensure_weights_window_closed().is_err(),
                ComputeBackend::Native(_) => false,
            },
            None => false,
        }
    };
    if need_teardown {
        teardown_shared();
    }
}

/// Detaches any installed shared compute backend for non-blocking `CardClose` teardown
/// (leaving native bare-metal compute untouched). Returns `Some(job)` whenever either a shared
/// backend was detached or the underlying `CardLink` is not yet closed.
pub fn begin_teardown_shared() -> Option<SharedCardLeaveJob> {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        return Some(shared.into_leave_job());
    }
    if !crate::gpu_bridge::is_card_link_closed() {
        return Some(SharedCardLeaveJob::start_link_only());
    }
    None
}

/// Tears down only the shared compute backend (leaving native bare-metal compute untouched).
pub fn teardown_shared() {
    crate::nvgpu_card::set_compute_paused(false);
    let is_shared = unsafe {
        (*core::ptr::addr_of!(COMPUTE))
            .as_ref()
            .is_some_and(ComputeState::is_shared_card)
    };
    if is_shared
        && let Some(ComputeState {
            backend: ComputeBackend::Shared(shared),
            ..
        }) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() }
    {
        shared.teardown();
    }
}

impl ComputeState {
    #[inline]
    pub fn is_native(&self) -> bool {
        matches!(self.backend, ComputeBackend::Native(_))
    }

    #[inline]
    pub fn is_shared_card(&self) -> bool {
        matches!(self.backend, ComputeBackend::Shared(_))
    }

    #[inline]
    pub fn is_lost(&self) -> bool {
        match &self.backend {
            ComputeBackend::Native(_) => false,
            ComputeBackend::Shared(s) => s.is_lost(),
        }
    }

    fn native(&self) -> Result<&NativeComputeState, String> {
        match &self.backend {
            ComputeBackend::Native(n) => Ok(n),
            ComputeBackend::Shared(_) => Err(String::from("native bare-metal GPU required")),
        }
    }

    fn native_mut(&mut self) -> Result<&mut NativeComputeState, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => Ok(n),
            ComputeBackend::Shared(_) => Err(String::from("native bare-metal GPU required")),
        }
    }

    #[inline]
    pub fn bar0(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.bar0,
            ComputeBackend::Shared(_) => 0,
        }
    }

    #[inline]
    pub fn vram_layout(&self) -> VramLayout {
        match &self.backend {
            ComputeBackend::Native(n) => n.mmu.layout,
            ComputeBackend::Shared(_) => panic!("vram_layout requires native bare-metal GPU"),
        }
    }

    pub fn alloc_vram_mapped(&mut self, size: u64, align: u64) -> Result<(u64, u64), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.valloc_vram(size, align, false, false),
            ComputeBackend::Shared(s) => s.alloc_vram_mapped(size),
        }
    }

    pub fn alloc_vram_zeroed_mapped(
        &mut self,
        size: u64,
        align: u64,
    ) -> Result<(u64, u64), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.valloc_vram(size, align, true, false),
            ComputeBackend::Shared(s) => s.alloc_vram_zeroed_mapped(size),
        }
    }

    /// Allocates one reclaimable VRAM slab (returns `(gpu_va, card_id)` where `card_id` is `0` on native).
    pub fn alloc_vram_slab(&mut self, size: u64, align: u64) -> Result<(u64, u32), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let (va, _) = n.mmu.valloc_vram(size, align, false, false)?;
                Ok((va, 0))
            }
            ComputeBackend::Shared(s) => s.alloc_vram_slab(size),
        }
    }

    /// Returns the already-mapped read-only weights GPU VA if present, without issuing any RPC.
    #[inline]
    pub fn weights_window_va(&self, phys: u64, cap: u64) -> Option<u64> {
        match &self.backend {
            ComputeBackend::Native(n) => n
                .arena_ro_map
                .filter(|&(mp, ml, _)| mp == phys && ml >= cap)
                .map(|(_, _, va)| va),
            ComputeBackend::Shared(s) => s.weights_window_va(phys, cap),
        }
    }

    /// Starts non-blocking VRAM slab allocation (`Ok(Some(..))` immediately on native,
    /// `Ok(None)` when an async shared-card `CardTake` was queued; poll with [`poll_vram_slab`]).
    pub fn start_vram_slab(&mut self, size: u64, align: u64) -> Result<Option<(u64, u32)>, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let (va, _) = n.mmu.valloc_vram(size, align, false, false)?;
                Ok(Some((va, 0)))
            }
            ComputeBackend::Shared(s) => {
                s.start_vram_slab(size)?;
                Ok(None)
            }
        }
    }

    /// Polls an in-flight shared [`start_vram_slab`] without blocking Core 0.
    pub fn poll_vram_slab(&mut self) -> Option<Result<(u64, u32), String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_vram_slab(),
        }
    }

    /// Starts non-blocking GPU-visible sysmem allocation (`Ok(Some(..))` immediately on native,
    /// `Ok(None)` when an async shared-card `CardTake(Shared)` was queued; poll with [`poll_sys_buf`]).
    pub fn start_sys_buf(&mut self, size: u64, align: u64) -> Result<Option<GpuSysBuf>, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let sz = align_up(size.max(1), 0x1000);
                let (va, pa) = n.mmu.valloc_sysmem(sz, align)?;
                Ok(Some(GpuSysBuf::from_native(va, pa, sz as usize)))
            }
            ComputeBackend::Shared(s) => {
                s.start_sys_buf(size)?;
                Ok(None)
            }
        }
    }

    /// Polls an in-flight shared [`start_sys_buf`] without blocking Core 0.
    pub fn poll_sys_buf(&mut self) -> Option<Result<GpuSysBuf, String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_sys_buf(),
        }
    }

    /// Advances one non-blocking VRAM slab allocation (`waiting` tracks an in-flight shared RPC).
    /// Returns `Ok(Some((va, card_id)))` once allocated, or `Ok(None)` while awaiting reply.
    pub fn step_vram_slab(
        &mut self,
        waiting: &mut bool,
        size: u64,
        align: u64,
    ) -> Result<Option<(u64, u32)>, String> {
        if *waiting {
            let Some(res) = self.poll_vram_slab() else {
                return Ok(None);
            };
            *waiting = false;
            res.map(Some)
        } else {
            match self.start_vram_slab(size, align)? {
                Some(v) => Ok(Some(v)),
                None => {
                    *waiting = true;
                    Ok(None)
                }
            }
        }
    }

    /// Advances one non-blocking GPU-visible sysmem allocation (`waiting` tracks an in-flight RPC).
    /// Returns `Ok(Some(buf))` once allocated, or `Ok(None)` while awaiting reply.
    pub fn step_sys_buf(
        &mut self,
        waiting: &mut bool,
        size: u64,
        align: u64,
    ) -> Result<Option<GpuSysBuf>, String> {
        if *waiting {
            let Some(res) = self.poll_sys_buf() else {
                return Ok(None);
            };
            *waiting = false;
            res.map(Some)
        } else {
            match self.start_sys_buf(size, align)? {
                Some(buf) => Ok(Some(buf)),
                None => {
                    *waiting = true;
                    Ok(None)
                }
            }
        }
    }

    /// Returns one shared-card VRAM slab after draining in-flight copy and compute fences.
    pub fn give_vram_slab(&mut self, card_id: u32) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(()),
            ComputeBackend::Shared(s) => s.give_vram_slab(card_id),
        }
    }

    /// Allocates GPU-visible coherent sysmem abstracted behind [`GpuSysBuf`] (contiguous on native,
    /// safe `SharedMemory::enter`-guarded pages on shared GPU service).
    pub fn alloc_sys_buf(&mut self, size: u64, align: u64) -> Result<GpuSysBuf, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let sz = align_up(size.max(1), 0x1000);
                let (va, pa) = n.mmu.valloc_sysmem(sz, align)?;
                Ok(GpuSysBuf::from_native(va, pa, sz as usize))
            }
            ComputeBackend::Shared(s) => s.alloc_sys_buf(size),
        }
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    fn alloc_vram_kind_inner(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
        zero: bool,
    ) -> Result<(u64, u64), String> {
        let n = self.native_mut()?;
        let a = align.max(0x1000);
        let sz = align_up(size.max(1), 0x1000);
        let pa = if zero {
            n.mmu.alloc_vram_zeroed(sz, a)?
        } else {
            n.mmu.alloc_vram(sz, a)?
        };
        let va = n.mmu.alloc_va(sz, a);
        n.mmu.map_range_kind(
            va,
            pa,
            sz,
            PteFlags {
                sysmem: false,
                uncached: false,
                priv_bit: false,
                ro_bit: false,
            },
            kind,
        )?;
        Ok((va, pa))
    }

    /// Allocates zeroed VRAM mapped with an explicit Turing `NV_MMU_VER2_PTE_KIND` (`0x06` for `ZF32`).
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn alloc_vram_kind_mapped(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
    ) -> Result<(u64, u64), String> {
        self.alloc_vram_kind_inner(size, align, kind, true)
    }

    /// Allocates unzeroed VRAM mapped with an explicit Turing `NV_MMU_VER2_PTE_KIND`.
    #[allow(dead_code)]
    pub fn alloc_vram_kind_unzeroed_mapped(
        &mut self,
        size: u64,
        align: u64,
        kind: u8,
    ) -> Result<(u64, u64), String> {
        self.alloc_vram_kind_inner(size, align, kind, false)
    }

    /// Maps an alias of the fixed UI VRAM reservation (`[0 .. layout.pt_vram_base)`) using an
    /// explicit Turing `NV_MMU_VER2_PTE_KIND`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn map_vram_fixed_kind(&mut self, phys: u64, size: u64, kind: u8) -> Result<u64, String> {
        let n = self.native_mut()?;
        let sz = align_up(size.max(1), 0x1000);
        if !n.mmu.layout.covers_fixed_ui_range(phys, sz) {
            let mut msg = String::with_capacity(96);
            write_nvexec_fixed_range_err_into(
                "map_vram_fixed_kind",
                phys,
                sz,
                n.mmu.layout.pt_vram_base,
                &mut msg,
            );
            return Err(msg);
        }
        let va = n.mmu.alloc_va(sz, 0x1000);
        n.mmu.map_range_kind(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: false,
                uncached: false,
                priv_bit: false,
                ro_bit: false,
            },
            kind,
        )?;
        Ok(va)
    }

    /// Maps an existing fixed UI VRAM range inside `[0 .. layout.pt_vram_base)` without
    /// advancing the LLM model VRAM allocation cursor.
    pub fn map_vram_fixed(&mut self, phys: u64, size: u64, uncached: bool) -> Result<u64, String> {
        let n = self.native_mut()?;
        let sz = align_up(size.max(1), 0x1000);
        if !n.mmu.layout.covers_fixed_ui_range(phys, sz) {
            let mut msg = String::with_capacity(96);
            write_nvexec_fixed_range_err_into(
                "map_vram_fixed",
                phys,
                sz,
                n.mmu.layout.pt_vram_base,
                &mut msg,
            );
            return Err(msg);
        }
        let align = if (phys & ((2 << 20) - 1)) == 0 && sz >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: false,
                uncached,
                priv_bit: false,
                ro_bit: false,
            },
        )?;
        Ok(va)
    }

    /// Maps an existing physically contiguous RAM range (e.g. the 2 MiB-aligned GGUF Model Arena)
    /// read-only into GPU 48-bit VA using 2 MiB huge pages for zero-copy CE DMA expert streaming.
    pub fn map_sysmem_existing_ro(&mut self, phys: u64, size: u64) -> Result<u64, String> {
        let n = self.native_mut()?;
        let align = if (phys & ((2 << 20) - 1)) == 0 && size >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let sz = align_up(size.max(1), 0x1000);
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: true,
                uncached: true,
                priv_bit: false,
                ro_bit: true,
            },
        )?;
        Ok(va)
    }

    /// Returns a cached read-only GPU VA mapping covering the 2 MiB-aligned weights-only range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if phys == 0 || cap == 0 {
            return Ok(0);
        }
        let n = match &mut self.backend {
            ComputeBackend::Native(n) => n,
            ComputeBackend::Shared(s) => return s.ensure_model_arena_ro(phys, cap),
        };
        if let Some((mp, ml, mva)) = n.arena_ro_map
            && mp == phys
            && ml >= cap
        {
            return Ok(mva);
        }
        let align = if (phys & ((2 << 20) - 1)) == 0 && cap >= (2 << 20) {
            2 << 20
        } else {
            0x1000
        };
        let sz = align_up(cap.max(1), 0x1000);
        let va = n.mmu.alloc_va(sz, align);
        n.mmu.map_range(
            va,
            phys,
            sz,
            PteFlags {
                sysmem: true,
                uncached: true,
                priv_bit: false,
                ro_bit: true,
            },
        )?;
        n.mmu.flush_tlb();
        n.arena_ro_map = Some((phys, cap, va));
        Ok(va)
    }

    /// Starts non-blocking read-only model-arena mapping for shared compute (`Ok(None)` while
    /// `CardTake(Window)` is in flight; `Ok(Some(va))` when immediately ready).
    pub fn start_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<Option<u64>, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => self.ensure_model_arena_ro(phys, cap).map(Some),
            ComputeBackend::Shared(s) => s.start_model_arena_ro(phys, cap),
        }
    }

    /// Polls an in-flight shared `CardTake(Window)` started by [`start_model_arena_ro`].
    pub fn poll_model_arena_ro(&mut self) -> Option<Result<u64, String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_model_arena_ro(),
        }
    }

    /// Advances non-blocking close of any active or pending shared-card weights `ReadWindow`.
    /// Returns `Ok(true)` once closed (immediately on native).
    pub fn step_close_weights_window(&mut self) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(true),
            ComputeBackend::Shared(s) => s.step_close_weights_window(),
        }
    }

    /// Closes any active or pending shared-card weights `ReadWindow` once upload no longer reads host RAM.
    pub fn close_weights_window(&mut self) {
        if let ComputeBackend::Shared(s) = &mut self.backend {
            let _ = s.ensure_weights_window_closed();
        }
    }

    pub fn flush_tlb(&self) {
        if let ComputeBackend::Native(n) = &self.backend {
            n.mmu.flush_tlb();
        }
    }

    pub fn upload_kernel_blob(&mut self, blob: &NvKernelBlob) -> Result<u64, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => upload_kernel(&mut n.mmu, blob),
            ComputeBackend::Shared(s) => s.upload_kernel_blob(blob),
        }
    }

    pub fn zero_vram_range(&mut self, dst_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.zero_vram_range(dst_va, len),
            ComputeBackend::Native(n) => {
                let clear_len = len.min(n.stage_bytes);
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                unsafe {
                    core::ptr::write_bytes(stage_pa as *mut u8, 0, clear_len);
                }
                flush_dma_pub(stage_pa, clear_len);
                let mut off = 0usize;
                while off < len {
                    let chunk = (len - off).min(clear_len);
                    self.dma_copy_sync(dst_va + off as u64, stage_va, chunk)?;
                    off += chunk;
                }
                Ok(())
            }
        }
    }

    /// A returning model must never rewind over allocations made by the desktop.
    pub fn model_arena_empty(&self) -> bool {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.model_vram_mark != 0 && n.mmu.vram_cur == n.mmu.model_vram_mark
            }
            ComputeBackend::Shared(s) => s.model_arena_empty(),
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights `ReadWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if let ComputeBackend::Native(n) = &self.backend
            && let Some((target, deadline)) = n.model_fence.pending()
            && !self.poll_model_sem(target, deadline, "model_reclaim")?
        {
            return Ok(false);
        }
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.mmu.model_vram_mark != 0 {
                    n.mmu.vram_cur = n.mmu.model_vram_mark;
                }
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.step_reset_model_arena(keep_weights_window),
        }
    }

    pub fn reset_model_arena(&mut self) {
        match &mut self.backend {
            ComputeBackend::Native(_) => {
                // A later upload retries this step before allocating any model memory.
                let _ = self.step_reset_model_arena(false);
            }
            ComputeBackend::Shared(s) => s.reset_model_arena(),
        }
    }

    pub fn vram_cursor(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur,
            ComputeBackend::Shared(s) => s.vram_cursor(),
        }
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur = mark,
            ComputeBackend::Shared(s) => s.restore_vram_cursor(mark),
        }
    }

    fn sys_cursor(&self) -> usize {
        match &self.backend {
            ComputeBackend::Native(_) => 0,
            ComputeBackend::Shared(s) => s.sys_cursor(),
        }
    }

    fn restore_sys_cursor(&mut self, mark: usize) {
        if let ComputeBackend::Shared(s) = &mut self.backend {
            s.restore_sys_cursor(mark);
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_total_mib(),
        }
    }

    pub fn vram_budget_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_budget_mib(),
        }
    }

    pub fn vram_used_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.vram_cur.saturating_sub(n.mmu.layout.vram_alloc_base) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_used_mib(),
        }
    }

    pub fn vram_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.layout.vram_alloc_limit.saturating_sub(n.mmu.vram_cur) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_free_mib(),
        }
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(_) => self.vram_free_mib(),
            ComputeBackend::Shared(s) => s.vram_solo_free_mib(),
        }
    }

    pub fn dma_copy_sync(&mut self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_sync(dst_va, src_va, len),
            ComputeBackend::Native(n) => n,
        };
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        let mut pb = [0u32; 64];
        let mut pb_len = 0usize;
        let mut chunk_copies = 0usize;
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
            let pushed = push_c5b5_copy_cmd(
                &mut pb,
                &mut pb_len,
                dst_va + off as u64,
                src_va + off as u64,
                chunk as u32,
            );
            debug_assert!(pushed);
            chunk_copies += 1;
            off += chunk;
            if chunk_copies == 6 && off < len {
                n.copy_ch.submit(n.bar0, &pb[..pb_len]);
                pb_len = 0;
                chunk_copies = 0;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);

        n.copy_ch.submit(n.bar0, &pb[..pb_len]);
        n.copy_ch.wait_sem(n.bar0, target, 4000, "dma_copy")
    }

    /// Queues one or more `(dst_va, src_va, len)` copies on `TURING_DMA_COPY_A (0xC5B5)`
    /// asynchronously (auto-chunked to fit pushbuffer slots) with zero steady-state allocations.
    pub fn dma_copy_batch_async(&mut self, copies: &[(u64, u64, usize)]) -> Result<u32, String> {
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_batch_async(copies),
            ComputeBackend::Native(n) => n,
        };
        const MAX_PER_SUB: usize = 100; // 100 * 9 + 6 = 906 <= 1024 dwords
        const PB_CAP: usize = MAX_PER_SUB * 9 + 6;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        if n.copy_pb_scratch.len() < PB_CAP {
            n.copy_pb_scratch.resize(PB_CAP, 0);
        }
        let mut pb_len = 0usize;
        let mut batch_copies = 0usize;
        for &(dst_va, src_va, len) in copies {
            let mut off = 0usize;
            while off < len {
                if batch_copies == MAX_PER_SUB {
                    n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
                    pb_len = 0;
                    batch_copies = 0;
                }
                let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
                let pushed = push_c5b5_copy_cmd(
                    &mut n.copy_pb_scratch,
                    &mut pb_len,
                    dst_va + off as u64,
                    src_va + off as u64,
                    chunk as u32,
                );
                debug_assert!(pushed);
                batch_copies += 1;
                off += chunk;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut n.copy_pb_scratch, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);
        n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
        Ok(target)
    }

    /// Submits a batch of small `(dst_va, src_va, len)` copies with one trailing semaphore wait.
    pub fn dma_copy_batch_sync(&mut self, copies: &[(u64, u64, usize)]) -> Result<(), String> {
        if copies.is_empty() {
            return Ok(());
        }
        let target = self.dma_copy_batch_async(copies)?;
        self.wait_copy_sem(target, 4000, "dma_batch")
    }

    /// Non-blocking check whether all submitted Copy Engine transfers have finished.
    #[inline]
    pub fn is_copy_idle(&mut self) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let seq = n.copy_ch.sem_seq;
                self.poll_copy_sem(seq)
            }
            ComputeBackend::Shared(s) => s.is_copy_idle(),
        }
    }

    /// Waits for all in-flight copy and compute work to drain cleanly.
    pub fn drain_idle(&mut self, timeout_ms: u64) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if let Some((target, _)) = n.model_fence.pending() {
                    n.compute_ch.wait_sem_at(
                        n.bar0,
                        n.model_fence.cpu_pa,
                        target,
                        timeout_ms,
                        "native_model_drain",
                    )?;
                }
                let c_seq = n.compute_ch.sem_seq;
                if c_seq != 0 {
                    n.compute_ch
                        .wait_sem(n.bar0, c_seq, timeout_ms, "native_compute_drain")?;
                }
                let d_seq = n.copy_ch.sem_seq;
                if d_seq != 0 {
                    n.copy_ch
                        .wait_sem(n.bar0, d_seq, timeout_ms, "native_copy_drain")?;
                }
                Ok(())
            }
            ComputeBackend::Shared(s) => s.drain_idle(timeout_ms),
        }
    }

    /// Flushes GPU L2/write pipelines to GDDR6 framebuffer memory for display scanout visibility.
    #[inline]
    pub fn fb_flush(&self) {
        if let ComputeBackend::Native(n) = &self.backend {
            fb_flush(n.bar0);
        }
    }

    /// Convert a packed little-endian BGRX surface using the C5B5 copy engine.
    /// Both addresses belong to the driver. No guest memory is mapped for DMA.
    pub fn import_xrgb(
        &mut self,
        pixels: &mut [u8],
        width: u32,
        height: u32,
        verify: bool,
    ) -> Result<bool, String> {
        if !self.is_copy_idle() {
            return Ok(false);
        }
        let n = self.native_mut()?;
        let half = n.stage_bytes / 2;
        if n.remap_failed
            || !(1..=1920).contains(&width)
            || !(1..=1080).contains(&height)
            || pixels.len() != width as usize * height as usize * 4
            || pixels.len() > half
        {
            return Ok(false);
        }
        let src = n.stage_sys_va;
        let dst = src + half as u64;
        let out = (n.stage_sys_pa + half as u64) as *mut u8;
        // The staging area is shared with the model uploader. Never publish
        // bytes left by another use if a transfer completes short.
        unsafe {
            core::ptr::copy_nonoverlapping(
                pixels.as_ptr(),
                n.stage_sys_pa as *mut u8,
                pixels.len(),
            );
            core::ptr::write_bytes(out, 0, pixels.len());
        }
        flush_dma_pub(n.stage_sys_pa, pixels.len());
        flush_dma_pub(out as u64, pixels.len());

        // NVC5B5_SET_REMAP_COMPONENTS: four one-byte components in and out.
        // Select Z,Y,X,CONST_A. In remap mode LINE_LENGTH_IN counts pixels.
        let components = (3 << 24) | (3 << 20) | (4 << 12) | (1 << 4) | 2;
        let pitch = width * 4;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem = n.copy_ch.sem_va;
        let pb = [
            nvm_hdr(4, NVC5B5_SET_REMAP_CONST_A, 3),
            u32::MAX,
            0,
            components,
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src >> 32) as u32,
            src as u32,
            (dst >> 32) as u32,
            dst as u32,
            pitch,
            pitch,
            width,
            height,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | (1 << 7) | (1 << 8) | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE | (1 << 10),
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem >> 32) as u32,
            sem as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ];
        n.remap_failed = true;
        n.copy_ch.submit(n.bar0, &pb);
        n.copy_ch.wait_sem(n.bar0, target, 100, "xrgb")?;
        fence(Ordering::Acquire);
        let result = unsafe { core::slice::from_raw_parts(out, pixels.len()) };
        if verify && !cranos_runtime::surface::matches_xrgb(pixels, result) {
            return Err("XRGB copy engine readback mismatch".into());
        }
        pixels.copy_from_slice(result);
        n.remap_failed = false;
        Ok(true)
    }

    /// Executes a single-command 2D-pitch hardware DMA copy via `TURING_DMA_COPY_A (0xC5B5)`
    /// with zero heap allocation on the UI present path.
    pub fn dma_copy_2d_sync(
        &mut self,
        dst_va: u64,
        dst_pitch: u32,
        src_va: u64,
        src_pitch: u32,
        line_bytes: u32,
        line_count: u32,
    ) -> Result<(), String> {
        if line_bytes == 0 || line_count == 0 {
            return Ok(());
        }
        if line_count == 1 || (dst_pitch == line_bytes && src_pitch == line_bytes) {
            return self.dma_copy_sync(
                dst_va,
                src_va,
                (line_bytes as usize).saturating_mul(line_count as usize),
            );
        }
        let n = self.native_mut()?;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        // Methods 0x0400..=0x041C are 8 contiguous dwords:
        // OFFSET_IN_UPPER/LOWER, OFFSET_OUT_UPPER/LOWER, PITCH_IN, PITCH_OUT, LINE_LENGTH_IN, LINE_COUNT.
        let pb = [
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src_va >> 32) as u32,
            src_va as u32,
            (dst_va >> 32) as u32,
            dst_va as u32,
            src_pitch,
            dst_pitch,
            line_bytes,
            line_count,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | (1 << 7) | (1 << 8) | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE,
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem_va >> 32) as u32,
            sem_va as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ];
        n.copy_ch.submit(n.bar0, &pb);
        n.copy_ch.wait_sem(n.bar0, target, 2000, "dma_copy_2d")
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    #[cold]
    pub fn dump_pte(&self, va: u64) -> String {
        let mut out = String::with_capacity(48);
        let Ok(n) = self.native() else {
            write_pte_diag_into(&mut out, va, PteDiagKind::Shared);
            return out;
        };
        let rd64 = |pa: u64| {
            let mut b = [0u8; 8];
            pramin_read(n.bar0, pa, &mut b);
            u64::from_le_bytes(b)
        };
        let i0 = (va >> 47) & 0x3;
        let i1 = (va >> 38) & 0x1FF;
        let i2 = (va >> 29) & 0x1FF;
        let i3 = (va >> 21) & 0xFF;
        let i4 = (va >> 12) & 0x1FF;
        let p0 = rd64(n.mmu.root.vram_paddr + i0 * 8);
        if ((p0 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL0(p0));
            return out;
        }
        let p1 = rd64(((p0 & !0xFFu64) << 4) + i1 * 8);
        if ((p1 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL1(p1));
            return out;
        }
        let p2 = rd64(((p1 & !0xFFu64) << 4) + i2 * 8);
        if ((p2 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL2(p2));
            return out;
        }
        let d_lo = rd64(((p2 & !0xFFu64) << 4) + i3 * 16);
        let d_hi = rd64(((p2 & !0xFFu64) << 4) + i3 * 16 + 8);
        if (d_lo & 1) != 0 {
            write_pte_diag_into(&mut out, va, PteDiagKind::Leaf2M(d_lo));
            return out;
        }
        if ((d_hi >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL3(d_lo, d_hi));
            return out;
        }
        let pte = rd64(((d_hi & !0xFFu64) << 4) + i4 * 8);
        write_pte_diag_into(&mut out, va, PteDiagKind::Leaf4K(pte));
        out
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    fn dma_copy_bl_pitch_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        geom: BlCopyGeom,
        to_bl: bool,
    ) -> Result<(), String> {
        let BlCopyGeom {
            bl_row_stride_bytes,
            pitch_bytes,
            line_bytes,
            height,
        } = geom;
        const SET_DST_BLOCK_SIZE: u32 = 0x070C;
        const SET_DST_ORIGIN: u32 = 0x0720;
        const SET_SRC_BLOCK_SIZE: u32 = 0x0728;
        const SRC_ORIGIN_X: u32 = 0x0744;
        if line_bytes == 0 || height == 0 {
            return Ok(());
        }
        let n = self.native_mut()?;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        let (blk_mthd, pitch_in, pitch_out, layout_bit, tag) = if to_bl {
            (
                SET_DST_BLOCK_SIZE,
                pitch_bytes,
                bl_row_stride_bytes,
                1 << 7,
                "dma_copy_pitch_to_bl",
            )
        } else {
            (
                SET_SRC_BLOCK_SIZE,
                bl_row_stride_bytes,
                pitch_bytes,
                1 << 8,
                "dma_copy_bl_to_pitch",
            )
        };
        let mut pb = [0u32; 28];
        let mut pb_len = 0usize;
        let mut push_slice = |words: &[u32]| {
            pb[pb_len..pb_len + words.len()].copy_from_slice(words);
            pb_len += words.len();
        };
        push_slice(&[
            nvm_hdr(4, blk_mthd, 5),
            1 << 12, // ONE_GOB W/H/D | GOB_HEIGHT_FERMI_8
            bl_row_stride_bytes,
            height,
            1, // depth
            0, // layer
        ]);
        if to_bl {
            push_slice(&[nvm_hdr(4, SET_DST_ORIGIN, 1), 0]);
        } else {
            push_slice(&[nvm_hdr(4, SRC_ORIGIN_X, 2), 0, 0]);
        }
        push_slice(&[
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src_va >> 32) as u32,
            src_va as u32,
            (dst_va >> 32) as u32,
            dst_va as u32,
            pitch_in,
            pitch_out,
            line_bytes,
            height,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | layout_bit | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE,
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem_va >> 32) as u32,
            sem_va as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ]);
        n.copy_ch.submit(n.bar0, &pb[..pb_len]);
        n.copy_ch.wait_sem(n.bar0, target, 2000, tag)
    }

    /// Detiles a Turing `1x1x1` GOB (`GOB_HEIGHT_FERMI_8`) block-linear 2D VRAM surface into a
    /// pitch-linear VRAM buffer via `TURING_DMA_COPY_A` (`0xC5B5`). Width and line lengths are bytes.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn dma_copy_bl_to_pitch_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        src_row_stride_bytes: u32,
        dst_pitch_bytes: u32,
        line_bytes: u32,
        height: u32,
    ) -> Result<(), String> {
        self.dma_copy_bl_pitch_sync(
            dst_va,
            src_va,
            BlCopyGeom {
                bl_row_stride_bytes: src_row_stride_bytes,
                pitch_bytes: dst_pitch_bytes,
                line_bytes,
                height,
            },
            false,
        )
    }

    /// Tiles a pitch-linear 2D VRAM buffer into a Turing `1x1x1` GOB block-linear VRAM surface
    /// via `TURING_DMA_COPY_A` (`0xC5B5`). Width and line lengths are bytes.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn dma_copy_pitch_to_bl_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        dst_row_stride_bytes: u32,
        src_pitch_bytes: u32,
        line_bytes: u32,
        height: u32,
    ) -> Result<(), String> {
        self.dma_copy_bl_pitch_sync(
            dst_va,
            src_va,
            BlCopyGeom {
                bl_row_stride_bytes: dst_row_stride_bytes,
                pitch_bytes: src_pitch_bytes,
                line_bytes,
                height,
            },
            true,
        )
    }

    /// Non-blocking poll of an async copy-engine semaphore target.
    #[inline]
    pub fn poll_copy_sem(&mut self, target: u32) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                cur.wrapping_sub(target) < 0x8000_0000
            }
            ComputeBackend::Shared(s) => s.poll_copy_sem(target),
        }
    }

    /// Blocks until the given async copy-engine semaphore target has completed.
    pub fn wait_copy_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.copy_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_copy_sem(target, timeout_ms, label),
        }
    }

    pub fn upload_bytes_to_vram(&mut self, dst_va: u64, src: &[u8]) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.upload_bytes_to_vram(dst_va, src),
            ComputeBackend::Native(n) => {
                let stage_bytes = n.stage_bytes;
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                let mut off = 0usize;
                while off < src.len() {
                    let chunk = (src.len() - off).min(stage_bytes);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr().add(off),
                            stage_pa as *mut u8,
                            chunk,
                        );
                    }
                    flush_dma_pub(stage_pa, chunk);
                    self.dma_copy_sync(dst_va + off as u64, stage_va, chunk)?;
                    off += chunk;
                }
                Ok(())
            }
        }
    }

    pub fn download_bytes_from_vram(&mut self, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.download_bytes_from_vram(src_va, dst),
            ComputeBackend::Native(n) => {
                let stage_bytes = n.stage_bytes;
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                let mut off = 0usize;
                while off < dst.len() {
                    let chunk = (dst.len() - off).min(stage_bytes);
                    self.dma_copy_sync(stage_va, src_va + off as u64, chunk)?;
                    fence(Ordering::Acquire);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            stage_pa as *const u8,
                            dst.as_mut_ptr().add(off),
                            chunk,
                        );
                    }
                    off += chunk;
                }
                Ok(())
            }
        }
    }

    /// Launches a single compute kernel synchronously using the reusable scratch QMD slot.
    pub fn launch_single_sync(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> Result<(), String> {
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => {
                return s.launch_single_sync(kern, prog_va, grid_x, block_x, params);
            }
            ComputeBackend::Native(n) => n,
        };
        let qmd_va = n.scratch_qmd_va;
        let cbuf_va = qmd_va + 256;
        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);

        n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
        let target = n.compute_ch.sem_seq;
        let mut qmd_bytes = [0u8; 256];
        if n.classes.qmd_major >= 3 {
            let desc = cranos_nv::GpuLaunchDesc {
                kernel: kern,
                prog_va,
                cbuf0_va: cbuf_va,
                grid: [grid_x, 1, 1],
                block: [block_x, 1, 1],
            };
            crate::gpu_hal::fill_qmd_v03_00_with_release(
                n.arch,
                &desc,
                n.compute_ch.sem_va,
                target,
                &mut qmd_bytes,
            )?;
        } else {
            let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
            qmd.set_release0(n.compute_ch.sem_va, target);
            qmd_bytes.copy_from_slice(&qmd.bytes);
        }

        unsafe {
            core::ptr::copy_nonoverlapping(qmd_bytes.as_ptr(), n.scratch_qmd_pa as *mut u8, 256);
            core::ptr::copy_nonoverlapping(cbuf.as_ptr(), (n.scratch_qmd_pa + 256) as *mut u8, 512);
        }
        flush_dma_pub(n.scratch_qmd_pa, 768);

        let pcas_sig = n.classes.pcas_signaling_method();
        let pb = [
            nvm_hdr(1, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
            0x1011,
            nvm_hdr(1, NVC5C0_SEND_PCAS_A, 1),
            (qmd_va >> 8) as u32,
            nvm_hdr(1, pcas_sig, 1),
            0x3,
        ];
        n.compute_ch.submit(n.bar0, &pb);
        n.compute_ch.wait_sem(n.bar0, target, 4000, kern.name)
    }

    /// Returns the GPU VA of the compute channel's completion semaphore without advancing any sequence.
    pub fn compute_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.compute_ch.sem_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    /// Reserves the next compute completion semaphore payload for a pre-built dependent QMD chain.
    pub fn next_compute_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
                (n.compute_ch.sem_va, n.compute_ch.sem_seq)
            }
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    pub fn submit_qmd_chain_async(&mut self, first_qmd_va: u64) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let pcas_sig = n.classes.pcas_signaling_method();
                let pb = [
                    nvm_hdr(1, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
                    0x1011,
                    nvm_hdr(1, NVC5C0_SEND_PCAS_A, 1),
                    (first_qmd_va >> 8) as u32,
                    nvm_hdr(1, pcas_sig, 1),
                    0x3,
                ];
                n.compute_ch.submit(n.bar0, &pb);
                Ok(())
            }
            ComputeBackend::Shared(s) => {
                let _ = s.submit_qmd_chain_async(first_qmd_va)?;
                Ok(())
            }
        }
    }

    /// Both dense tails must release to the same dedicated word. Shared
    /// compute already has a private queue per model.
    pub fn model_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.model_fence.gpu_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    pub fn next_model_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.model_fence.next(),
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    /// The caller has already patched the final QMD with this target.
    pub fn submit_model_chain(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<(), String> {
        if validate_nvgpu_qmd_chain_bound(first_qmd_va, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN).is_err() {
            BOUNDED_MODEL_CHUNKS_REJECTED.fetch_add(1, Ordering::Relaxed);
            return Err(String::from(
                "rejected unaligned or unbounded GPU model QMD submission",
            ));
        }
        BOUNDED_MODEL_CHUNKS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if !n.model_fence.arm(target, deadline) {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_fence_busy_err_into(label, &mut msg);
                    return Err(msg);
                }
                self.submit_qmd_chain_async(first_qmd_va)
            }
            ComputeBackend::Shared(s) => s.submit_qmd_chain_checked(first_qmd_va, target, label),
        }
    }

    pub fn poll_model_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.model_fence.complete(target, |pa| {
                    // SAFETY: the channel owns the mapped semaphore page for its lifetime.
                    let value = unsafe { read_volatile(pa as *const u32) };
                    fence(Ordering::Acquire);
                    value
                }) {
                    return Ok(true);
                }
                if cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                let mut msg = String::with_capacity(label.len() + 48);
                write_nvexec_compute_timeout_err_into(label, target, &mut msg);
                Err(msg)
            }
            ComputeBackend::Shared(s) => s.poll_compute_sem(target, deadline, label),
        }
    }

    pub fn wait_compute_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.compute_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_compute_sem(target, timeout_ms, label),
        }
    }

    pub fn submit_qmd_chain_sync(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => {
                self.submit_qmd_chain_async(first_qmd_va)?;
                self.wait_compute_sem(target, timeout_ms, label)
            }
            ComputeBackend::Shared(s) => {
                s.submit_qmd_chain_sync(first_qmd_va, target, timeout_ms, label)
            }
        }
    }

    pub fn debug_va_summary(&self) -> String {
        match &self.backend {
            ComputeBackend::Native(n) => {
                let s = with_vas_manager(|mgr| mgr.summary());
                let mut out = String::with_capacity(112);
                write_nvexec_debug_va_summary_into(
                    NvexecDebugVaSummary {
                        root_pdb: n.mmu.root.vram_paddr,
                        vas_id_raw: n.vas_id.map(GpuVasId::raw),
                        active_vases: s.active_vases,
                        total_active_mappings: s.total_active_mappings,
                        pending_tlb_tickets: s.pending_tlb_tickets,
                    },
                    &mut out,
                );
                out
            }
            ComputeBackend::Shared(s) => s.debug_va_summary(),
        }
    }

    pub fn set_perf_boost(&mut self, active: bool) {
        let ComputeBackend::Native(n) = &mut self.backend else {
            return;
        };
        let now = cpu::now_nanos();
        if active {
            if n.boost_active && now.saturating_sub(n.boost_refresh_ns) < PERF_BOOST_REFRESH_NS {
                return;
            }
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_MAX);
            wr32_le(&mut boost_p, 4, PERF_BOOST_DURATION_SECS);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST set failed: {}", e);
                return;
            }
            n.boost_active = true;
            n.boost_refresh_ns = now;
        } else if n.boost_active {
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_CLEAR);
            wr32_le(&mut boost_p, 4, 0);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST clear failed: {}", e);
            }
            n.boost_active = false;
            n.boost_refresh_ns = 0;
        }
    }

    pub fn query_pstate(&self) -> u32 {
        let Ok(n) = self.native() else {
            return 0xFFFF_FFFF;
        };
        let req = [0u8; 4];
        match nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_GET_CURRENT_PSTATE, &req) {
            Ok(r) if r.len() >= 4 => rd32_le(&r, 0),
            _ => 0xFFFF_FFFF,
        }
    }
}

fn gen_h(next: &mut u32) -> u32 {
    let h = *next;
    *next = next.wrapping_add(1);
    h
}

fn promote_ctx(
    label: &str,
    mmu: &mut GpuMmu,
    chan: PromoteChan,
    golden: bool,
    descs: &[GrCtxDesc],
    golden_bufs: Option<&[(u16, u64, u64)]>,
) -> Result<Vec<(u16, u64, u64)>, String> {
    let PromoteChan {
        client,
        subdev,
        ch_obj,
    } = chan;
    // Matches nouveau r535_gr_promote_ctx (upstream TU106 r570 flow):
    // - golden=true initializes all buffers; bufferId 10 (PRIV_ACCESS_MAP) has bNonmapped=1.
    // - golden=false allocates fresh MAIN(0) and PATCH(2), skips 11 (UNRESTRICTED_PRIV_ACCESS_MAP),
    //   and promotes the already-mapped global VAs (3,4,5,6,9,10) with bInitialize=0.
    let mut params = [0u8; 560]; // NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS
    wr32_le(&mut params, 0, 1); // engineType = GRAPHICS
    wr32_le(&mut params, 12, client); // hChanClient
    wr32_le(&mut params, 16, ch_obj); // hObject
    let mut out = Vec::with_capacity(descs.len());
    let mut count = 0u32;
    for d in descs {
        if d.size == 0 {
            continue;
        }
        let alloc = golden || !d.global;
        if !alloc && d.id == 11 {
            // Skip UNRESTRICTED_PRIV_ACCESS_MAP on non-golden channels.
            continue;
        }
        let b_init = d.init && alloc;
        let b_nonmapped = alloc && d.id == 10;
        let (va, pa) = if alloc {
            let align = if d.id == 5 {
                d.size.next_power_of_two().max(2 << 20)
            } else {
                0x1000
            };
            mmu.valloc_vram_flags(d.size, align, true, false, true, d.ro)?
        } else {
            let prev = golden_bufs
                .and_then(|s| s.iter().find(|e| e.0 == d.id))
                .ok_or_else(|| {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_promote_missing_err_into(label, d.id, &mut msg);
                    msg
                })?;
            (prev.1, prev.2)
        };
        let off = 48 + (count as usize) * 32;
        wr64_le(&mut params, off, if b_init { pa } else { 0 });
        wr64_le(&mut params, off + 8, if !b_nonmapped { va } else { 0 });
        wr64_le(&mut params, off + 16, if b_init { d.size } else { 0 });
        wr32_le(&mut params, off + 24, if b_init { 0x4 } else { 0 }); // physAttr = VID_MEM
        wr16_le(&mut params, off + 28, d.id);
        params[off + 30] = if b_init { 1 } else { 0 }; // bInitialize
        params[off + 31] = if b_nonmapped { 1 } else { 0 }; // bNonmapped
        out.push((d.id, va, pa));
        count += 1;
    }
    wr32_le(&mut params, 40, count);
    mmu.flush_tlb();
    nvgpu::rpc_rm_control(client, subdev, CMD_GPU_PROMOTE_CTX, &params).map_err(|e| {
        let mut msg = String::with_capacity(label.len() + e.len() + 32);
        write_nvexec_promote_fail_err_into(label, count, &e, &mut msg);
        msg
    })?;
    Ok(out)
}

fn alloc_rm_client(client: u32) -> Result<(), String> {
    let mut p = [0u8; 120]; // NV0000_ALLOC_PARAMETERS (r570_gsp_client_ctor)
    wr32_le(&mut p, 0, client); // hClient
    wr32_le(&mut p, 4, 0xFFFF_FFFF); // processID = ~0
    nvgpu::rpc_rm_alloc(client, 0, client, NV01_ROOT, &p)
}

fn unset_page_dir(client: u32, dev: u32, vas: u32) {
    let mut p = [0u8; 8];
    wr32_le(&mut p, 0, vas);
    wr32_le(&mut p, 4, 1); // subDeviceId
    let _ = nvgpu::rpc_rm_control(client, dev, CMD_DMA_UNSET_PAGE_DIRECTORY, &p);
}

fn upload_kernel(mmu: &mut GpuMmu, k: &NvKernelBlob) -> Result<u64, String> {
    // Include 16 KiB trailing guard zeros so SM instruction prefetch never faults.
    let alloc_sz = align_up(k.code.len() as u64, 0x1000) + 0x4000;
    let (va, pa) = mmu.valloc_vram(alloc_sz, 0x1000, true, false)?;
    pramin_write(mmu.bar0, pa, k.code);
    Ok(va)
}

struct InitCleanup {
    priv_up: bool,
    user_up: bool,
    user_dev: u32,
    user_vas: u32,
    vas_bound: bool,
}

impl InitCleanup {
    fn rollback(&mut self) {
        if self.vas_bound {
            unset_page_dir(USER_ROOT, self.user_dev, self.user_vas);
            self.vas_bound = false;
        }
        if self.user_up {
            let _ = nvgpu::rpc_free_client(USER_ROOT);
            self.user_up = false;
        }
        if self.priv_up {
            let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            self.priv_up = false;
        }
    }
}

pub fn init_compute() -> Result<String, String> {
    if is_compute_ready() {
        return Ok(String::from("compute already up"));
    }
    let mut cl = InitCleanup {
        priv_up: false,
        user_up: false,
        user_dev: 0,
        user_vas: 0,
        vas_bound: false,
    };
    match init_compute_inner(&mut cl) {
        Ok(note) => Ok(note),
        Err(e) => {
            let errs = nvgpu::drain_gsp_events();
            cl.rollback();
            if errs.is_empty() {
                Err(e)
            } else {
                let mut msg = String::with_capacity(e.len() + 20 + errs.len() * 32);
                write_nvexec_gsp_events_err_into(&e, &errs, &mut msg);
                Err(msg)
            }
        }
    }
}

fn init_compute_inner(cl: &mut InitCleanup) -> Result<String, String> {
    let bar0 = nvgpu::gpu_bar0().ok_or_else(|| String::from("GSP bar0 unavailable"))?;
    let mut nh: u32 = 0xCF00_0000;
    let vram_layout = compute_live_vram_layout()?;
    kprintln!(
        "[nvgpu] vram_layout: gop=[{:#x}..{:#x}) scratch=[{:#x}..{:#x}) ui_pool=[{:#x}..{:#x}) pt=[{:#x}..{:#x}) arena=[{:#x}..{:#x})",
        vram_layout.fb_off,
        vram_layout.gop_end,
        vram_layout.gop_scratch_base,
        vram_layout.gop_scratch_end,
        vram_layout.ui_pool_base,
        vram_layout.ui_pool_end,
        vram_layout.pt_vram_base,
        vram_layout.pt_vram_limit,
        vram_layout.vram_alloc_base,
        vram_layout.vram_alloc_limit,
    );
    let mut mmu = GpuMmu::new(bar0, vram_layout)?;

    // --- 1. Private client: golden GR context image (TU106 r570) ---
    alloc_rm_client(PRIV_ROOT)?;
    cl.priv_up = true;

    let mut dev_p = [0u8; 56];
    wr32_le(&mut dev_p, 4, PRIV_ROOT); // hClientShare
    let p_dev = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, PRIV_ROOT, p_dev, NV01_DEVICE_0, &dev_p)?;

    let p_sub = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_sub, NV20_SUBDEVICE_0, &[0u8; 4])?;

    let p_vas = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_vas, FERMI_VASPACE_A, &[0u8; 48])?;

    // Fetch engine/runlist table.
    let di_req = [0u8; 3212];
    let di_resp = nvgpu::rpc_rm_control(PRIV_ROOT, p_sub, CMD_FIFO_GET_DEVICE_INFO_TABLE, &di_req)?;
    let di_cnt = rd32_le(&di_resp, 4).min(32) as usize;
    let mut gr_runlist: u32 = 0;
    let mut ce_eng: Option<(u32, u32)> = None;
    let mut ce_async: Option<(u32, u32)> = None;
    let mut di_summary = String::with_capacity(di_cnt * 6);
    for i in 0..di_cnt {
        let e = 12 + i * 100;
        let eng_type = rd32_le(&di_resp, e + 8); // engineData[2]
        let rl_id = rd32_le(&di_resp, e + 12); // engineData[3]
        push_fifo_engine_entry_into(&mut di_summary, eng_type, rl_id);
        if eng_type == 1 {
            gr_runlist = rl_id;
        } else if (9..=18).contains(&eng_type) {
            if ce_eng.is_none() {
                ce_eng = Some((eng_type, rl_id));
            }
            if ce_async.is_none() && rl_id != gr_runlist {
                ce_async = Some((eng_type, rl_id));
            }
        }
    }
    let (copy_eng, copy_runlist) = ce_async.or(ce_eng).unwrap_or((1, gr_runlist));
    kprintln!(
        "[nvgpu] FIFO table ({}): [{}] GR=1:r{} CE={}:r{}",
        di_cnt,
        di_summary,
        gr_runlist,
        copy_eng,
        copy_runlist
    );

    // Copy server-reserved top 3 PDE levels (512 MiB window at GPU_VA_RESERVED_PDES).
    let top3 = mmu.ensure_top3(GPU_VA_RESERVED_PDES)?;
    let mut copy_p = [0u8; 184];
    wr64_le(&mut copy_p, 8, GPU_VA_RESERVED_SIZE);
    wr64_le(&mut copy_p, 16, GPU_VA_RESERVED_PDES);
    wr64_le(
        &mut copy_p,
        24,
        GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE - 1,
    );
    wr32_le(&mut copy_p, 32, 3); // numLevelsToCopy
    let lvl_sizes: [u64; 3] = [32, 0x1000, 0x1000]; // PDE3=4*8B, PDE2=4K, PDE1=4K
    let lvl_shifts: [u8; 3] = [47, 38, 29];
    for i in 0..3 {
        let lo = 40 + i * 24;
        wr64_le(&mut copy_p, lo, top3[i]);
        wr64_le(&mut copy_p, lo + 8, lvl_sizes[i]);
        wr32_le(&mut copy_p, lo + 16, 1); // aperture = VID_MEM
        copy_p[lo + 20] = lvl_shifts[i];
    }
    nvgpu::rpc_rm_control(
        PRIV_ROOT,
        p_vas,
        CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
        &copy_p,
    )?;

    // Allocate golden GPFIFO channel (0xC46F Turing, 0xC56F Ampere/Ada).
    let nv_arch = nvgpu::probed_nv_arch();
    let nv_classes = nv_arch.active_classes_or_turing();
    let (gg_va, gg_pa) = mmu.valloc_vram(0x1000, 0x1000, true, false)?;
    let (_, g_ramfc_pa) = mmu.valloc_vram(0x1000, 0x1000, true, false)?;
    let g_mthd_pa = mmu.alloc_vram_zeroed(0x5000, 0x1000)?;
    let mut gg_p = [0u8; 368];
    wr64_le(&mut gg_p, 8, gg_va);
    wr32_le(&mut gg_p, 16, 32); // gpFifoEntries
    wr32_le(&mut gg_p, 20, 0x0020_0320); // flags: PRIV | USERD_IDX=3 | USERD_PAGE_FIXED
    wr32_le(&mut gg_p, 28, p_vas); // hVASpace
    wr64_le(&mut gg_p, 64, 32 * 8); // userdOffset[0]
    wr32_le(&mut gg_p, 128, 1); // engineType = GRAPHICS
    wr32_le(&mut gg_p, 132, 3); // cid
    wr_mem_desc(&mut gg_p, 144, g_ramfc_pa, 0x1000, 2, 0); // instanceMem
    wr_mem_desc(&mut gg_p, 168, gg_pa + 32 * 8, 0x20, 2, 0); // userdMem
    wr_mem_desc(&mut gg_p, 192, g_ramfc_pa, 0x200, 2, 0); // ramfcMem
    wr_mem_desc(&mut gg_p, 216, g_mthd_pa, 0x5000, 2, 0); // mthdbufMem
    wr32_le(&mut gg_p, 244, 0x1A); // internalFlags
    let p_ch = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_dev, p_ch, nv_classes.gpfifo, &gg_p)?;

    // Query GR context buffer sizes from GSP (matches nouveau r535_gr_get_ctxbuf_info).
    let ctx_req = [0u8; 1664];
    let ctx_resp =
        nvgpu::rpc_rm_control(PRIV_ROOT, p_sub, CMD_KGR_GET_CONTEXT_BUFFERS_INFO, &ctx_req)?;
    let ctx_info = |idx: usize, add: u64, force_align: Option<u64>| -> u64 {
        let sz = rd32_le(&ctx_resp, idx * 8) as u64;
        let al = rd32_le(&ctx_resp, idx * 8 + 4) as u64;
        if sz == 0 {
            return 0;
        }
        align_up(sz + add, force_align.unwrap_or(al.max(0x1000)))
    };
    let gr_sz = ctx_info(0, 0x4_0000, None);
    let patch_sz = ctx_info(16, 0, None);
    let pam_sz = ctx_info(24, 0, None);
    let grctx_descs = [
        GrCtxDesc {
            id: 0,
            size: gr_sz,
            global: false,
            init: true,
            ro: false,
        }, // MAIN
        GrCtxDesc {
            id: 2,
            size: patch_sz,
            global: false,
            init: true,
            ro: false,
        }, // PATCH
        GrCtxDesc {
            id: 3,
            size: ctx_info(17, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // BUNDLE_CB
        GrCtxDesc {
            id: 4,
            size: ctx_info(18, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // PAGEPOOL
        GrCtxDesc {
            id: 5,
            size: ctx_info(19, 0, Some(2 << 20)),
            global: true,
            init: false,
            ro: false,
        }, // ATTRIBUTE_CB
        GrCtxDesc {
            id: 6,
            size: ctx_info(20, 0, None),
            global: true,
            init: false,
            ro: false,
        }, // RTV_CB_GLOBAL
        GrCtxDesc {
            id: 9,
            size: ctx_info(23, 0, None),
            global: true,
            init: true,
            ro: false,
        }, // FECS_EVENT
        GrCtxDesc {
            id: 10,
            size: pam_sz,
            global: true,
            init: true,
            ro: true,
        }, // PRIV_ACCESS_MAP
        GrCtxDesc {
            id: 11,
            size: pam_sz,
            global: true,
            init: true,
            ro: true,
        }, // UNRESTRICTED_PRIV_ACCESS_MAP
    ];
    let golden_bufs = promote_ctx(
        "golden",
        &mut mmu,
        PromoteChan {
            client: PRIV_ROOT,
            subdev: p_sub,
            ch_obj: p_ch,
        },
        true,
        &grctx_descs,
        None,
    )?;

    let p_comp = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_comp, nv_classes.compute, &[])?;
    let p_dma = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(PRIV_ROOT, p_ch, p_dma, nv_classes.dma_copy, &[])?;
    kprintln!(
        "[nvgpu] golden GR context ready (gr_sz={}KiB patch={}KiB)",
        gr_sz >> 10,
        patch_sz >> 10
    );

    // --- 2. User client + P0 PERF_BOOST + standalone COMPUTE & COPY channels (nouveau r570 TU106) ---
    alloc_rm_client(USER_ROOT)?;
    cl.user_up = true;

    let mut udev_p = [0u8; 56];
    wr32_le(&mut udev_p, 4, USER_ROOT);
    let u_dev = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, USER_ROOT, u_dev, NV01_DEVICE_0, &udev_p)?;
    cl.user_dev = u_dev;

    let u_sub = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, u_dev, u_sub, NV20_SUBDEVICE_0, &[0u8; 4])?;

    let pstate_init =
        nvgpu::rpc_rm_control(USER_ROOT, u_sub, CMD_PERF_GET_CURRENT_PSTATE, &[0u8; 4])
            .ok()
            .filter(|r| r.len() >= 4)
            .map(|r| rd32_le(&r, 0))
            .unwrap_or(0xFFFF_FFFF);
    kprintln!(
        "[nvgpu] initial idle pstate: {:#x} (dynamic P0 boost armed on compute)",
        pstate_init
    );

    let mut vas_p = [0u8; 48];
    wr32_le(&mut vas_p, 4, 1 << 3); // IS_EXTERNALLY_OWNED (matches nouveau r535_mmu_vaspace_new)
    wr64_le(&mut vas_p, 8, 0x0001_FFFF_FB00_0000); // vaSize
    wr64_le(&mut vas_p, 40, 0x1000); // vaBase
    let u_vas = gen_h(&mut nh);
    nvgpu::rpc_rm_alloc(USER_ROOT, u_dev, u_vas, FERMI_VASPACE_A, &vas_p)?;
    cl.user_vas = u_vas;

    nvgpu::rpc_set_page_directory(USER_ROOT, u_dev, u_vas, mmu.root.vram_paddr, 4)?;
    cl.vas_bound = true;

    let mut make_channel = |is_compute: bool,
                            cid: u32,
                            eng_type: u32,
                            runlist: u32|
     -> Result<(GpChannel, u32), String> {
        let ring_bytes = (GPFIFO_ENTRIES as u64) * 8;
        let (ring_va, ring_pa) = mmu.valloc_vram(ring_bytes + 0x1000, 0x1000, true, true)?;
        let userd_pa = ring_pa + ring_bytes;
        let (_, ramfc_pa) = mmu.valloc_vram(0x1000, 0x1000, true, true)?;
        let mthd_sys_pa = mem::alloc_dma_zeroed(0x5000, 0x1000)
            .ok_or_else(|| String::from("alloc mthdbuf sysmem failed"))?;
        flush_dma_pub(mthd_sys_pa, 0x5000);
        let (pb_va, pb_sys_pa) =
            mmu.valloc_sysmem((PUSHBUF_DWORDS * 4 * PUSHBUF_SLOTS) as u64, 0x1000)?;
        let (sem_va, sem_sys_pa) = mmu.valloc_sysmem(0x1000, 0x1000)?;

        // Pre-populate instance block PDB (gp100_vmm_join + gv100_vmm_join).
        let (pdb_lo, pdb_hi) = encode_instance_block_pdb(mmu.root.vram_paddr).map_err(|e| {
            let mut msg = String::with_capacity(64);
            write_nvexec_prefixed_display_err_into("invalid root PDB: ", &e, &mut msg);
            msg
        })?;
        let mut pdb_hdr = [0u8; 8];
        wr32_le(&mut pdb_hdr, 0, pdb_lo);
        wr32_le(&mut pdb_hdr, 4, pdb_hi);
        pramin_write(bar0, ramfc_pa + 0x200, &pdb_hdr);
        let mut sc_mask = [0u8; 8];
        wr32_le(&mut sc_mask, 0, 1); // subctx 0 valid
        pramin_write(bar0, ramfc_pa + 0x298, &sc_mask);
        pramin_write(bar0, ramfc_pa + 0x2A0, &pdb_hdr);

        // Match nouveau r570_chan_alloc exactly: userdOffset=0, userdMem.size=0x200,
        // cacheAttrib=1 (UNCACHED) for VRAM inst/userd/ramfc, mthdbuf in sysmem (1, 0).
        let userd_i = cid & 7;
        let flags = (1u32 << 5) | (userd_i << 8) | (1u32 << 21); // PRIV | USERD_IDX | USERD_PAGE_FIXED
        let mut cp = [0u8; 368];
        wr64_le(&mut cp, 8, ring_va);
        wr32_le(&mut cp, 16, GPFIFO_ENTRIES);
        wr32_le(&mut cp, 20, flags);
        wr32_le(&mut cp, 28, u_vas); // hVASpace
        wr32_le(&mut cp, 128, eng_type);
        wr32_le(&mut cp, 132, cid);
        wr_mem_desc(&mut cp, 144, ramfc_pa, 0x1000, 2, 1); // instanceMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 168, userd_pa, 0x200, 2, 1); // userdMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 192, ramfc_pa, 0x200, 2, 1); // ramfcMem (FBMEM, UNCACHED)
        wr_mem_desc(&mut cp, 216, mthd_sys_pa, 0x5000, 1, 0); // mthdbufMem (SYSMEM, CACHED)
        wr32_le(&mut cp, 244, 0x1A); // internalFlags

        let ch_obj = gen_h(&mut nh);
        let ch_resp = nvgpu::rpc_rm_alloc_resp(USER_ROOT, u_dev, ch_obj, nv_classes.gpfifo, &cp)?;
        let resp_cid = if ch_resp.len() >= 136 {
            rd32_le(&ch_resp, 132)
        } else {
            cid
        };

        let cls_obj = gen_h(&mut nh);
        if is_compute {
            // Promote GR context BEFORE allocating compute class (per nouveau r535_gr_chan_new).
            promote_ctx(
                "user_gr",
                &mut mmu,
                PromoteChan {
                    client: USER_ROOT,
                    subdev: u_sub,
                    ch_obj,
                },
                false,
                &grctx_descs,
                Some(&golden_bufs),
            )?;
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.compute, &[])?;
        } else if eng_type >= 9 {
            let mut ce_p = [0u8; 8]; // NVC0B5_ALLOCATION_PARAMETERS
            wr32_le(&mut ce_p, 0, 1); // VERSION_1
            wr32_le(&mut ce_p, 4, eng_type);
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.dma_copy, &ce_p)?;
        } else {
            nvgpu::rpc_rm_alloc(USER_ROOT, ch_obj, cls_obj, nv_classes.dma_copy, &[])?;
        }

        nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_BIND, &eng_type.to_le_bytes())?;
        nvgpu::rpc_rm_control(USER_ROOT, ch_obj, CMD_GPFIFO_SCHEDULE, &[1u8, 0u8])?;

        // Locate actual hardware ChID in PFIFO channel table (0x800000) matching ramfc_pa >> 12.
        let want_pfn = (ramfc_pa >> 12) as u32;
        let mut hw_chid = if resp_cid != 0 { resp_cid } else { cid };
        for i in 0..64u32 {
            let v = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + i * 8);
            if (v & 0x8000_0000) != 0 && (v & 0x0FFF_FFFF) == want_pfn {
                hw_chid = i;
                break;
            }
        }
        let ccsr0 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8);
        let ccsr1 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + hw_chid * 8 + 4);
        let hw_rl = (ccsr1 >> 16) & 0xF;
        let mut r_userd = [0u8; 8];
        let mut r_gp = [0u8; 8];
        pramin_read(bar0, ramfc_pa + 0x008, &mut r_userd);
        pramin_read(bar0, ramfc_pa + 0x048, &mut r_gp);

        // On Turing (TU10x) doorbell handle is (runlist << 16) | hw_chid.
        let (tok_src, raw_tok) = if let Ok(r) = nvgpu::rpc_rm_control(
            USER_ROOT,
            ch_obj,
            CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT,
            &[0xFFu8; 4],
        ) {
            ("int", rd32_le(&r, 0))
        } else if let Ok(r) = nvgpu::rpc_rm_control(
            USER_ROOT,
            ch_obj,
            CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &[0xFFu8; 4],
        ) {
            ("pub", rd32_le(&r, 0))
        } else {
            ("hw", (runlist << 16) | hw_chid)
        };
        let token = if (raw_tok >> 16) != 0 {
            raw_tok
        } else {
            (runlist << 16) | (raw_tok & 0xFFFF)
        };
        // Follow RAMFC USERD base if GSP programmed a non-zero offset within VRAM.
        let r_userd_u64 = u64::from_le_bytes(r_userd) & !0xFFu64;
        let eff_userd_pa = if r_userd_u64 >= vram_layout.vram_alloc_base
            && r_userd_u64 < vram_layout.vram_alloc_limit
        {
            r_userd_u64
        } else {
            userd_pa
        };
        kprintln!(
            "[nvgpu] ch cid={}->{} hw={} eng={} rl={}(hw={}) tok={:#x}({}) ccsr=({:#x},{:#x}) userd={:#x}(ramfc={:#x}) gp={:#x}",
            cid,
            resp_cid,
            hw_chid,
            eng_type,
            runlist,
            hw_rl,
            token,
            tok_src,
            ccsr0,
            ccsr1,
            userd_pa,
            r_userd_u64,
            u64::from_le_bytes(r_gp),
        );
        Ok((
            GpChannel {
                ring_vram_pa: ring_pa,
                userd_vram_pa: eff_userd_pa,
                ramfc_vram_pa: ramfc_pa,
                pb_va,
                pb_sys_pa,
                sem_va,
                sem_sys_pa,
                sem_seq: 0,
                put: 0,
                chid: hw_chid,
                token,
            },
            ch_obj,
        ))
    };

    let (mut compute_ch, user_gr_ch) = make_channel(true, 4, 1, gr_runlist)?;
    let (mut copy_ch, _) = make_channel(false, 5, copy_eng, copy_runlist)?;

    // Flush BUS/L2 & TLB after mapping all page tables.
    let _ = nvgpu::rpc_rm_control(USER_ROOT, u_sub, CMD_BUS_FLUSH_WITH_SYSMEMBAR, &[]);
    mmu.flush_tlb();

    // Allocate shader local memory backing for 18 TPCs (36 SMs on TU106M).
    let lmem_per_tpc: u64 = 0x12_0000; // 1.125 MiB per TPC (0x240/thread * 32 * 64 warps)
    let (lmem_va, _) = mmu.valloc_vram(32 << 20, 2 << 20, false, false)?;

    // Upload all 11 precompiled sm_75 SASS kernels into VRAM.
    let kernels = LoadedKernels {
        vec_add: upload_kernel(&mut mmu, &nvgpu_kernels::K_VEC_ADD)?,
        bw_read: upload_kernel(&mut mmu, &nvgpu_kernels::K_BW_READ)?,
        repack_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_REPACK_Q8_0)?,
        embed_q8_0_f32: upload_kernel(&mut mmu, &nvgpu_kernels::K_EMBED_Q8_0_F32)?,
        rms_norm_quant_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?,
        quant_f32_to_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?,
        swiglu_quant_q8_0: upload_kernel(&mut mmu, &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?,
        matvec_q8_0_dp4a: upload_kernel(&mut mmu, &nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?,
        rope_kv_store_f16: upload_kernel(&mut mmu, &nvgpu_kernels::K_ROPE_KV_STORE_F16)?,
        gqa_attn_f16_hd128: upload_kernel(&mut mmu, &nvgpu_kernels::K_GQA_ATTN_F16_HD128)?,
        argmax_f32: upload_kernel(&mut mmu, &nvgpu_kernels::K_ARGMAX_F32)?,
        ui_aurora_1080p: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?,
        ui_composite_rect: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?,
        ui_frost_box_h: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?,
        ui_frost_box_v_masked: upload_kernel(
            &mut mmu,
            &crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED,
        )?,
        ui_glass_blur_h: upload_kernel(&mut mmu, &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?,
        ui_glass_blur_v_tint: upload_kernel(
            &mut mmu,
            &crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT,
        )?,
    };

    let (scratch_qmd_va, scratch_qmd_pa) = mmu.valloc_sysmem(0x1000, 0x1000)?;
    // The render target belongs to the driver for its whole lifetime. Keep
    // it out of guest memory, model allocations and the desktop framebuffer.
    let (guest_target_va, _) = mmu.valloc_vram(
        cranos_runtime::render::MAX_BYTES as u64,
        0x1000,
        true,
        false,
    )?;
    let stage_bytes: usize = 16 << 20; // 16 MiB coherent DMA staging buffer
    let (stage_sys_va, stage_sys_pa) = mmu.valloc_sysmem(stage_bytes as u64, 2 << 20)?;
    mmu.flush_tlb();

    // Initialize COMPUTE subchannel 1 & verify semaphore release over PCIe.
    compute_ch.sem_seq = 1;
    let c_sem = compute_ch.sem_va;
    let init_comp = [
        nvm_hdr(1, NVC5C0_SET_OBJECT, 1),
        nv_classes.compute,
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2),
        (LOCAL_MEM_WINDOW >> 32) as u32,
        LOCAL_MEM_WINDOW as u32,
        nvm_hdr(1, NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2),
        (SHARED_MEM_WINDOW >> 32) as u32,
        SHARED_MEM_WINDOW as u32,
        nvm_hdr(1, NVC5C0_SET_SPA_VERSION, 1),
        nv_classes.spa_version(),
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_A, 2),
        (lmem_va >> 32) as u32,
        lmem_va as u32,
        nvm_hdr(1, NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3),
        (lmem_per_tpc >> 32) as u32,
        lmem_per_tpc as u32,
        0xFF,
        nvm_hdr(0, NVC46F_SEM_ADDR_LO, 5),
        c_sem as u32,
        (c_sem >> 32) as u32,
        1,
        0,
        0x0110_0001, // RELEASE | WFI_EN | 64BIT
        nvm_hdr(0, NVC46F_NON_STALL_INTERRUPT, 1),
        0,
    ];
    compute_ch.submit(bar0, &init_comp);
    compute_ch.wait_sem(bar0, 1, 3000, "compute_init")?;

    // Initialize COPY subchannel 4 & verify semaphore release.
    copy_ch.sem_seq = 1;
    let d_sem = copy_ch.sem_va;
    let init_copy = [
        nvm_hdr(4, NVC5B5_SET_OBJECT, 1),
        nv_classes.dma_copy,
        nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
        (d_sem >> 32) as u32,
        d_sem as u32,
        1,
        nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
        (1 << 2) | (1 << 3),
    ];
    copy_ch.submit(bar0, &init_copy);
    copy_ch.wait_sem(bar0, 1, 3000, "copy_init")?;

    // Save watermark so LLM loads/unloads reclaim 100% of model data VRAM.
    mmu.model_vram_mark = align_up(mmu.vram_cur, 2 << 20);
    mmu.vram_cur = mmu.model_vram_mark;

    let free_mib = vram_layout.vram_alloc_limit.saturating_sub(mmu.vram_cur) >> 20;
    let mut note = String::with_capacity(128);
    write_nvexec_init_note_into(
        NvexecInitNote {
            compute_token: compute_ch.token,
            compute_gp_get: compute_ch.gp_get(bar0),
            copy_token: copy_ch.token,
            copy_gp_get: copy_ch.gp_get(bar0),
            pstate_init,
            free_mib,
        },
        &mut note,
    );
    kprintln!("[nvgpu] {}", note);

    teardown_shared();
    let native_vas_id = with_vas_manager(|mgr| {
        match mgr.create_vas(GpuClientId(1), mmu.root.vram_paddr, "native-compute") {
            Ok(vas_id) => {
                if let Ok(qmd_phys) =
                    GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, scratch_qmd_pa, 0x1000)
                {
                    let _ = mgr.map_fixed(
                        scratch_qmd_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: qmd_phys,
                            page_size: GpuPageSize::Page4K,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                if let Ok(stage_phys) = GpuPhysSpan::new(
                    GpuMemAperture::SysmemCoherent,
                    stage_sys_pa,
                    stage_bytes as u64,
                ) {
                    let _ = mgr.map_fixed(
                        stage_sys_va,
                        &GpuMapRequest {
                            vas_id,
                            phys: stage_phys,
                            page_size: GpuPageSize::Page2M,
                            flags: GpuMapFlags::read_write_uncached(0),
                            allow_shared_ro: false,
                        },
                    );
                }
                Some(vas_id)
            }
            Err(err) => {
                kprintln!("[nvgpu] warn: native VAS registration skipped: {}", err);
                None
            }
        }
    });
    let domain_token = crate::gpu_vas_host::create_client_vas(
        GpuClientId(1),
        "native-compute",
        cranos_runtime::gpu_vas::GpuClientQuota::default(),
    )
    .ok();
    unsafe {
        COMPUTE = Some(ComputeState {
            backend: ComputeBackend::Native(Box::new(NativeComputeState {
                arch: nv_arch,
                classes: nv_classes,
                bar0,
                mmu,
                user_dev: u_dev,
                user_subdev: u_sub,
                user_vas: u_vas,
                priv_gr_ch: p_ch,
                user_gr_ch,
                next_rm_handle: nh,
                turing_3d_obj: None,
                model_fence: ModelFence::new(compute_ch.sem_va, compute_ch.sem_sys_pa),
                compute_ch,
                copy_ch,
                scratch_qmd_va,
                scratch_qmd_pa,
                stage_sys_va,
                stage_sys_pa,
                stage_bytes,
                remap_failed: false,
                arena_ro_map: None,
                boost_active: false,
                boost_refresh_ns: 0,
                vas_id: native_vas_id,
                domain_token,
                copy_pb_scratch: Vec::with_capacity(100 * 9 + 6),
            })),
            kernels,
            stage_bytes,
            guest_target_va,
        });
    }
    Ok(note)
}

pub fn teardown() {
    crate::nvgpu_card::set_compute_paused(false);
    if let Some(st) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() } {
        match st.backend {
            ComputeBackend::Native(n) => {
                if let Some(tok) = n.domain_token {
                    let _ = crate::gpu_vas_host::destroy_client_vas(GpuClientId(1), tok);
                }
                if let Some(vas_id) = n.vas_id {
                    flush_tlb_for_pdb(n.bar0, n.mmu.root.vram_paddr, false);
                    with_vas_manager(|mgr| {
                        let _ = mgr.destroy_vas(vas_id);
                    });
                }
                unset_page_dir(USER_ROOT, n.user_dev, n.user_vas);
                let _ = nvgpu::rpc_free_client(USER_ROOT);
                let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            }
            ComputeBackend::Shared(s) => s.teardown(),
        }
    }
}

impl ComputeState {
    /// Ensures the active 3D graphics class (`0xC597` Turing, `0xC797` Ampere, `0xC997` Ada)
    /// is allocated on the user GR channel and bound on subchannel `0`.
    pub fn ensure_turing_3d(&mut self) -> Result<(u32, bool), String> {
        let (obj, golden_primed, class_3d) = {
            let n = self.native_mut()?;
            let class_3d = n.classes.graphics_3d;
            if let Some(existing) = n.turing_3d_obj {
                return Ok((existing, false));
            }
            let mut golden_primed = false;
            let h_user = gen_h(&mut n.next_rm_handle);
            let obj = match nvgpu::rpc_rm_alloc(USER_ROOT, n.user_gr_ch, h_user, class_3d, &[]) {
                Ok(()) => h_user,
                Err(first_err) => {
                    let h_priv = gen_h(&mut n.next_rm_handle);
                    nvgpu::rpc_rm_alloc(PRIV_ROOT, n.priv_gr_ch, h_priv, class_3d, &[]).map_err(
                        |pe| {
                            let mut msg = String::with_capacity(first_err.len() + pe.len() + 56);
                            write_nvexec_turing_3d_dual_err_into(&first_err, &pe, &mut msg);
                            msg
                        },
                    )?;
                    golden_primed = true;
                    let h_retry = gen_h(&mut n.next_rm_handle);
                    nvgpu::rpc_rm_alloc(USER_ROOT, n.user_gr_ch, h_retry, class_3d, &[]).map_err(
                        |ue| {
                            let mut msg = String::with_capacity(ue.len() + 44);
                            write_nvexec_turing_3d_retry_err_into(&ue, &mut msg);
                            msg
                        },
                    )?;
                    h_retry
                }
            };
            (obj, golden_primed, class_3d)
        };
        let bind_pb = [nvm_hdr(0, 0x0000, 1), class_3d];
        self.submit_gr_sync(&bind_pb, 1000, "turing_3d_bind")?;
        self.native_mut()?.turing_3d_obj = Some(obj);
        Ok((obj, golden_primed))
    }

    fn release_gr_sem(&mut self) -> Result<u32, String> {
        let n = self.native_mut()?;
        n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
        let seq = n.compute_ch.sem_seq;
        let c_sem = n.compute_ch.sem_va;
        let tail = [
            nvm_hdr(0, NVC46F_SEM_ADDR_LO, 5),
            c_sem as u32,
            (c_sem >> 32) as u32,
            seq,
            0,
            0x0110_0001, // RELEASE | WFI_EN | 64BIT
            nvm_hdr(0, NVC46F_NON_STALL_INTERRUPT, 1),
            0,
        ];
        n.compute_ch.submit(n.bar0, &tail);
        Ok(seq)
    }

    pub fn submit_gr_sync(
        &mut self,
        methods: &[u32],
        timeout_ms: u64,
        label: &str,
    ) -> Result<u32, String> {
        let mut off = 0usize;
        let mut submitted_slots = 0usize;
        while off < methods.len() {
            let mut end = off;
            while end < methods.len() {
                let hdr = methods[end];
                let step = if (hdr >> 29) == 4 {
                    1usize
                } else {
                    1usize + (((hdr >> 16) & 0x1FFF) as usize)
                };
                let next = (end + step).min(methods.len());
                if next - off > PUSHBUF_DWORDS {
                    if end == off {
                        let mut msg = String::with_capacity(label.len() + 56);
                        write_nvexec_packet_exceeds_err_into(label, step, PUSHBUF_DWORDS, &mut msg);
                        return Err(msg);
                    }
                    break;
                }
                end = next;
            }
            {
                let n = self.native_mut()?;
                n.compute_ch.submit(n.bar0, &methods[off..end]);
            }
            off = end;
            submitted_slots += 1;
            if submitted_slots >= (PUSHBUF_SLOTS / 2) && off < methods.len() {
                let mid = self.release_gr_sem()?;
                let n = self.native_mut()?;
                n.compute_ch.wait_sem(n.bar0, mid, timeout_ms, label)?;
                submitted_slots = 0;
            }
        }
        let seq = self.release_gr_sem()?;
        let n = self.native_mut()?;
        n.compute_ch.wait_sem(n.bar0, seq, timeout_ms, label)?;
        Ok(seq)
    }
}

/// Opt-in Phase 2 probe: allocates `TURING_A` (`0xC597`) 3D graphics engine on the
/// existing golden-promoted GR channel via GSP-RM `570.144`, binds subchannel `0`,
/// and verifies a hardware semaphore release without altering the default boot path.
pub fn probe_turing_3d() -> Result<String, String> {
    if !crate::vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch"));
    }
    with_compute(|st| {
        let (obj, golden_primed) = st.ensure_turing_3d()?;
        let seq = st.submit_gr_sync(&[], 1000, "turing_3d_init")?;
        let gp_get = st.native()?.compute_ch.gp_get(st.bar0());
        kprintln!(
            "[nvgpu] TURING_A (0xC597) 3D engine ready on subch 0 (obj={:#x}, golden_primed={}, sem={})",
            obj,
            golden_primed,
            seq
        );
        let mut body = String::with_capacity(128);
        write_nvexec_probe_3d_json_into(
            NvexecProbe3dJson {
                obj,
                golden_primed,
                sem: seq,
                gp_get,
            },
            &mut body,
        );
        Ok(body)
    })
}

/// Runs DMA Copy, `vec_add`, dependent QMD chain, and 256 MiB GDDR6 bandwidth benchmarks
/// on either native bare-metal compute or the shared GPU-service compute worker.
pub fn run_bench() -> Result<String, String> {
    if !is_llm_compute_ready() {
        let _ = try_attach_shared_compute();
    }
    with_compute(|st| {
        let saved_vram = st.vram_cursor();
        let saved_sys = st.sys_cursor();
        st.set_perf_boost(true);
        let res = run_bench_inner(st);
        st.set_perf_boost(false);
        st.restore_vram_cursor(saved_vram);
        st.restore_sys_cursor(saved_sys);
        res
    })
}

fn run_bench_inner(st: &mut ComputeState) -> Result<String, String> {
    // 1. DMA Copy Engine H2D + D2H round-trip + bandwidth.
    let dma_sz = st.stage_bytes.min(16 << 20);
    let (v_buf, _) = st.alloc_vram_mapped(dma_sz as u64, 2 << 20)?;
    let dma_sys = st.alloc_sys_buf(dma_sz as u64, 4096)?;
    st.flush_tlb();
    let mut dma_buf = vec![0u32; dma_sz / 4];
    for (i, slot) in dma_buf.iter_mut().enumerate() {
        *slot = nvexec_dma_bench_word(i);
    }
    let pat_bytes = unsafe { core::slice::from_raw_parts(dma_buf.as_ptr() as *const u8, dma_sz) };
    dma_sys.write_bytes(0, pat_bytes)?;
    dma_sys.flush(0, dma_sz);

    let t0 = cpu::now_nanos();
    for _ in 0..8 {
        st.dma_copy_sync(v_buf, dma_sys.gpu_va(), dma_sz)?;
    }
    let dt_h2d_ns = (cpu::now_nanos() - t0).max(1);
    let h2d_gbs_x10 = ((dma_sz as u128 * 8 * 10) / dt_h2d_ns as u128) as u64;

    dma_sys.zero(0, dma_sz)?;
    dma_sys.flush(0, dma_sz);
    let t1 = cpu::now_nanos();
    for _ in 0..8 {
        st.dma_copy_sync(dma_sys.gpu_va(), v_buf, dma_sz)?;
    }
    let dt_d2h_ns = (cpu::now_nanos() - t1).max(1);
    let d2h_gbs_x10 = ((dma_sz as u128 * 8 * 10) / dt_d2h_ns as u128) as u64;

    let back_bytes =
        unsafe { core::slice::from_raw_parts_mut(dma_buf.as_mut_ptr() as *mut u8, dma_sz) };
    dma_sys.read_bytes(0, back_bytes)?;
    for i in (0..dma_buf.len()).step_by(257) {
        let want = nvexec_dma_bench_word(i);
        if dma_buf[i] != want {
            let mut msg = String::with_capacity(72);
            write_nvexec_dma_mismatch_err_into(i, dma_buf[i], want, &mut msg);
            return Err(msg);
        }
    }
    drop(dma_buf);

    // 2. Native sm_75 SASS vec_add (262,144 f32 = 1 MiB).
    let n: usize = 262_144;
    let nbytes = n * 4;
    let (va_a, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    let (va_b, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    let (va_c, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    st.flush_tlb();

    let mut host_buf = vec![0f32; n];
    for (i, slot) in host_buf.iter_mut().enumerate() {
        *slot = nvexec_vec_add_operands(i).0;
    }
    st.upload_bytes_to_vram(va_a, unsafe {
        core::slice::from_raw_parts(host_buf.as_ptr() as *const u8, nbytes)
    })?;
    for (i, slot) in host_buf.iter_mut().enumerate() {
        *slot = nvexec_vec_add_operands(i).1;
    }
    st.upload_bytes_to_vram(va_b, unsafe {
        core::slice::from_raw_parts(host_buf.as_ptr() as *const u8, nbytes)
    })?;

    let mut p = [0u8; 28];
    wr64_le(&mut p, 0, va_a);
    wr64_le(&mut p, 8, va_b);
    wr64_le(&mut p, 16, va_c);
    wr32_le(&mut p, 24, n as u32);
    st.launch_single_sync(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        (n / 128) as u32,
        128,
        &p,
    )?;

    st.download_bytes_from_vram(va_c, unsafe {
        core::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, nbytes)
    })?;
    for i in (0..n).step_by(17) {
        let (a, b) = nvexec_vec_add_operands(i);
        let want = a + b;
        if (host_buf[i] - want).abs() > 1e-5 {
            let mut msg = String::with_capacity(72);
            write_nvexec_f32_mismatch_err_into("vec_add", i, host_buf[i], want, &mut msg);
            return Err(msg);
        }
    }

    // 3. Dependent QMD chain smoke test: c = a + b, then a = c + b (= a + 2*b) in ONE launch!
    let chain_sys = st.alloc_sys_buf(4096, 4096)?;
    let chain_va = chain_sys.gpu_va();
    st.flush_tlb();
    let (sem_va, target) = st.next_compute_sem();
    let q0_va = chain_va;
    let c0_va = chain_va + 256;
    let q1_va = chain_va + 768;
    let c1_va = chain_va + 1024;
    let mut cb0 = [0u8; 512];
    init_cbuf0_header(&mut cb0, (n / 128) as u32, 128);
    wr64_le(&mut cb0, 0x160, va_a);
    wr64_le(&mut cb0, 0x160 + 8, va_b);
    wr64_le(&mut cb0, 0x160 + 16, va_c);
    wr32_le(&mut cb0, 0x160 + 24, n as u32);
    let mut cb1 = [0u8; 512];
    init_cbuf0_header(&mut cb1, (n / 128) as u32, 128);
    wr64_le(&mut cb1, 0x160, va_c);
    wr64_le(&mut cb1, 0x160 + 8, va_b);
    wr64_le(&mut cb1, 0x160 + 16, va_a);
    wr32_le(&mut cb1, 0x160 + 24, n as u32);
    let mut q0 = QmdV203::build_kernel(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        c0_va,
        (n / 128) as u32,
        128,
    );
    q0.set_dependent(q1_va);
    let mut q1 = QmdV203::build_kernel(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        c1_va,
        (n / 128) as u32,
        128,
    );
    q1.set_release0(sem_va, target);
    chain_sys.write_bytes(0, &q0.bytes)?;
    chain_sys.write_bytes(256, &cb0)?;
    chain_sys.write_bytes(768, &q1.bytes)?;
    chain_sys.write_bytes(1024, &cb1)?;
    chain_sys.flush(0, 1536);
    st.submit_qmd_chain_sync(q0_va, target, 4000, "qmd_chain2")?;
    st.download_bytes_from_vram(va_a, unsafe {
        core::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, nbytes)
    })?;
    for i in (0..n).step_by(31) {
        let (a, b) = nvexec_vec_add_operands(i);
        let want = a + 2.0 * b;
        if (host_buf[i] - want).abs() > 1e-4 {
            let mut msg = String::with_capacity(72);
            write_nvexec_f32_mismatch_err_into("qmd_chain", i, host_buf[i], want, &mut msg);
            return Err(msg);
        }
    }

    // 4. 256 MiB GDDR6 streaming bandwidth test via bw_read (v4.u32).
    let bw_bytes: u64 = 256 << 20;
    let (va_bw, _) = st.alloc_vram_mapped(bw_bytes, 2 << 20)?;
    let (va_bwo, _) = st.alloc_vram_mapped(0x1000, 0x1000)?;
    st.flush_tlb();
    let mut bp = [0u8; 20];
    wr64_le(&mut bp, 0, va_bw);
    wr64_le(&mut bp, 8, va_bwo);
    wr32_le(&mut bp, 16, (bw_bytes / 16) as u32);
    // Warmup
    for _ in 0..3 {
        st.launch_single_sync(&nvgpu_kernels::K_BW_READ, st.kernels.bw_read, 144, 256, &bp)?;
    }
    let iters = 16u64;
    let tb = cpu::now_nanos();
    for _ in 0..iters {
        st.launch_single_sync(&nvgpu_kernels::K_BW_READ, st.kernels.bw_read, 144, 256, &bp)?;
    }
    let dt_bw_ns = (cpu::now_nanos() - tb).max(1);
    let gddr_gbs_x10 = ((bw_bytes as u128 * iters as u128 * 10) / dt_bw_ns as u128) as u64;

    // 5. Real ZeroApp-2B lm_head shape matvec_q8_0_dp4a (130560 x 2048 = 284.1 MB).
    let rows: u32 = 130_560;
    let dim: u32 = 2048;
    let nb: u32 = dim / 32;
    let (va_wqs, _) = st.alloc_vram_mapped((rows as u64) * (dim as u64), 2 << 20)?;
    let (va_wds, _) = st.alloc_vram_mapped((rows as u64) * (nb as u64) * 2, 2 << 20)?;
    let (va_xqs, _) = st.alloc_vram_mapped(4096, 4096)?;
    let (va_xds, _) = st.alloc_vram_mapped(4096, 4096)?;
    let (va_out, _) = st.alloc_vram_mapped((rows as u64) * 4, 4096)?;
    st.flush_tlb();
    let mut mp = [0u8; 52];
    wr64_le(&mut mp, 0, va_wqs);
    wr64_le(&mut mp, 8, va_wds);
    wr64_le(&mut mp, 16, va_xqs);
    wr64_le(&mut mp, 24, va_xds);
    wr64_le(&mut mp, 32, va_out);
    wr32_le(&mut mp, 40, rows);
    wr32_le(&mut mp, 44, nb);
    wr32_le(&mut mp, 48, 0);
    for _ in 0..3 {
        st.launch_single_sync(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            rows.div_ceil(4),
            128,
            &mp,
        )?;
    }
    let tm = cpu::now_nanos();
    for _ in 0..iters {
        st.launch_single_sync(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            rows.div_ceil(4),
            128,
            &mp,
        )?;
    }
    let dt_mv_ns = (cpu::now_nanos() - tm).max(1);
    let mv_bytes = (rows as u128) * ((dim as u128) + (nb as u128) * 2);
    let mv_gbs_x10 = (mv_bytes * iters as u128 * 10 / dt_mv_ns as u128) as u64;

    // 6. Chained 16-QMD matvec_q8_0_dp4a in VRAM (zero per-launch sync overhead).
    let mc_stride = 768usize;
    let mc_bytes = (iters as usize) * mc_stride;
    let mc_sys = st.alloc_sys_buf(mc_bytes as u64, 4096)?;
    let (mc_vram_va, _) = st.alloc_vram_mapped(mc_bytes as u64, 4096)?;
    st.flush_tlb();
    let (mc_sem_va, mc_target) = st.next_compute_sem();
    let mv_grid = rows.div_ceil(4);
    for k in 0..(iters as usize) {
        let q_va = mc_vram_va + (k * mc_stride) as u64;
        let c_va = q_va + 256;
        let mut cb = [0u8; 512];
        init_cbuf0_header(&mut cb, mv_grid, 128);
        cb[0x160..0x160 + mp.len()].copy_from_slice(&mp);
        let mut q = QmdV203::build_kernel(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            c_va,
            mv_grid,
            128,
        );
        if k + 1 < iters as usize {
            q.set_dependent(q_va + mc_stride as u64);
        } else {
            q.set_release0(mc_sem_va, mc_target);
        }
        mc_sys.write_bytes(k * mc_stride, &q.bytes)?;
        mc_sys.write_bytes(k * mc_stride + 256, &cb)?;
    }
    mc_sys.flush(0, mc_bytes);
    st.dma_copy_sync(mc_vram_va, mc_sys.gpu_va(), mc_bytes)?;
    let tmc = cpu::now_nanos();
    st.submit_qmd_chain_sync(mc_vram_va, mc_target, 4000, "matvec_chain16")?;
    let dt_mc_ns = (cpu::now_nanos() - tmc).max(1);
    let mc_gbs_x10 = (mv_bytes * iters as u128 * 10 / dt_mc_ns as u128) as u64;
    let pstate_now = st.query_pstate();
    let mode = if st.is_shared_card() {
        "shared"
    } else {
        "native"
    };

    let mut summary = String::with_capacity(192);
    write_nvexec_bench_summary_into(
        &NvexecBenchSummary {
            mode,
            h2d_gbs_x10,
            d2h_gbs_x10,
            gddr_gbs_x10,
            mv_gbs_x10,
            mc_gbs_x10,
            pstate_now,
            temp_c: nvgpu::gpu_temp_c(),
        },
        &mut summary,
    );
    kprintln!("[nvgpu-bench] {}", summary);
    Ok(summary)
}
