use crate::nvgpu::{self, DEFAULT_VRAM_TOTAL_BYTES, pramin_write, rd32_pub, wr32_pub};
use crate::{cpu, fb, kprintln, mem};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::gpu_vas::{
    GpuMemAperture, TURING_MMU_INVALIDATE_ALL_PDB_CMD, TuringPte, encode_tlb_invalidate_pdb,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecVramLayoutErrArgs, write_nvexec_sysmem_alloc_err_into,
    write_nvexec_vram_exhausted_err_into, write_nvexec_vram_layout_err_into,
};
use cranos_runtime::vram_layout::{
    DEFAULT_PT_VRAM_BYTES, VramLayout, VramLayoutRequest, encode_turing_pte_run,
    responsive_ui_vram_budget,
};

use super::channel::fb_flush;

pub(super) fn compute_live_vram_layout() -> Result<VramLayout, String> {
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
pub(super) const GPU_VA_RESERVED_PDES: u64 = 0x0010_0000_0000; // 64 GiB (512 MiB window for GSP)
pub(super) const GPU_VA_RESERVED_SIZE: u64 = 512 << 20;
const GPU_VA_ALLOC_BASE: u64 = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;

pub(super) const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
pub(super) const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;

// Turing VFN / Usermode / Flush BAR0 registers (per nouveau tu102_vfn_new + tu102/dev_vm.h).
pub(super) const NV_UFLUSH_FB_FLUSH: u32 = 0x0007_0000;
const NV_VFN_PRIV_MMU_INVALIDATE_PDB: u32 = 0x00B8_30A0;
const NV_VFN_PRIV_MMU_INVALIDATE_PDB_HI: u32 = 0x00B8_30A4;
const NV_VFN_PRIV_MMU_INVALIDATE: u32 = 0x00B8_30B0;
pub(super) const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
pub(super) const NV_PCCSR_CHANNEL_INST_BASE: u32 = 0x0080_0000;

// NVIDIA RM classes & control commands (570.144).
pub(super) const NV01_ROOT: u32 = 0x0000;
pub(super) const NV01_DEVICE_0: u32 = 0x0080;
pub(super) const NV20_SUBDEVICE_0: u32 = 0x2080;
pub(super) const FERMI_VASPACE_A: u32 = 0x90F1;

pub(super) const CMD_DMA_UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;
pub(super) const CMD_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
pub(super) const CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
pub(super) const CMD_KGR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0A32;
pub(super) const CMD_GPU_PROMOTE_CTX: u32 = 0x2080_012B;
pub(super) const CMD_PERF_BOOST: u32 = 0x2080_200A;
pub(super) const PERF_BOOST_FLAGS_CLEAR: u32 = 1 << 4; // CUDA_YES | CMD_CLEAR
pub(super) const PERF_BOOST_FLAGS_MAX: u32 = (1 << 4) | (1 << 6) | 2; // CUDA_YES | CUDA_PRIORITY_HIGH | CMD_BOOST_TO_MAX
pub(super) const PERF_BOOST_DURATION_SECS: u32 = 10;
pub(super) const PERF_BOOST_REFRESH_NS: u64 = 3_000_000_000;
pub(super) const CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
pub(super) const CMD_BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0A70;
pub(super) const CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
pub(super) const CMD_GPFIFO_BIND: u32 = 0xA06F_0104;
pub(super) const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;
pub(super) const CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_INT: u32 = 0xC36F_0301;

// Channel / class method offsets.
pub(super) const NVC46F_NON_STALL_INTERRUPT: u32 = 0x0020;
pub(super) const NVC46F_SEM_ADDR_LO: u32 = 0x005C;

pub(super) const NVC5B5_SET_OBJECT: u32 = 0x0000;
pub(super) const NVC5B5_SET_REMAP_CONST_A: u32 = 0x0700;
pub(super) const NVC5B5_SET_SEMAPHORE_A: u32 = 0x0240;
pub(super) const NVC5B5_LAUNCH_DMA: u32 = 0x0300;
pub(super) const NVC5B5_OFFSET_IN_UPPER: u32 = 0x0400;
pub(super) const NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE: u32 = 1 << 9;

pub(super) const NVC5C0_SET_OBJECT: u32 = 0x0000;
pub(super) const NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
pub(super) const NVC5C0_SEND_PCAS_A: u32 = 0x02B4;
pub(super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
pub(super) const NVC5C0_SET_SPA_VERSION: u32 = 0x0310;
pub(super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
pub(super) const NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
pub(super) const NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

pub(super) const GPFIFO_ENTRIES: u32 = 2048; // 16 KiB ring per channel
pub(super) const PUSHBUF_DWORDS: usize = 1024; // 4 KiB per submit ring slot
pub(super) const PUSHBUF_SLOTS: usize = 128; // 512 KiB coherent ring (safe for deep async CE queues)

pub(super) const PRIV_ROOT: u32 = 0xC1E0_0004;
pub(super) const USER_ROOT: u32 = 0xC100_0000;

#[inline]
pub(super) const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

#[inline]
pub(super) fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn wr16_le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn rd32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(super) fn wr_mem_desc(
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

#[derive(Clone, Copy)]
pub(super) struct PteFlags {
    pub(super) sysmem: bool,
    pub(super) uncached: bool,
    pub(super) priv_bit: bool,
    pub(super) ro_bit: bool,
}

#[inline]
pub fn nvm_hdr(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}

pub(super) struct PtNode {
    pub(super) vram_paddr: u64,
    pub(super) children: Vec<(u16, Box<PtNode>)>,
}

impl PtNode {
    pub(super) fn new(vram_paddr: u64) -> Self {
        Self {
            vram_paddr,
            children: Vec::new(),
        }
    }

    pub(super) fn find_mut(&mut self, idx: u16) -> Option<&mut PtNode> {
        for (k, v) in &mut self.children {
            if *k == idx {
                return Some(v.as_mut());
            }
        }
        None
    }
}

pub(super) struct GpuMmu {
    pub(super) bar0: u64,
    pub(super) layout: VramLayout,
    pub(super) pt_vram_cur: u64,
    pub(super) vram_cur: u64,
    pub(super) va_cur: u64,
    pub(super) root: PtNode,
    // Watermark saved after engine init so LLM model unloads reclaim 100% of model data VRAM.
    // Page tables (pt_vram_cur) and virtual addresses (va_cur, 448 GiB window) stay monotonic so
    // bench/model resets can never overwrite live page tables or mix 2 MiB and 4 KiB PDE entries.
    pub(super) model_vram_mark: u64,
    // Reusable 4 KiB staging buffer for PRAMIN PTE/PDE batch writes (eliminates per-map vec! allocs).
    pub(super) pte_batch: [u8; 4096],
}

impl GpuMmu {
    pub(super) fn new(bar0: u64, layout: VramLayout) -> Result<Self, String> {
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

    pub(super) fn alloc_pt_page(&mut self) -> Result<u64, String> {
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

    pub(super) fn alloc_vram(&mut self, size: u64, align: u64) -> Result<u64, String> {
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

    pub(super) fn alloc_vram_zeroed(&mut self, size: u64, align: u64) -> Result<u64, String> {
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

    pub(super) fn alloc_va(&mut self, size: u64, align: u64) -> u64 {
        let a = align.max(0x1000);
        let va = align_up(self.va_cur, a);
        self.va_cur = va + align_up(size.max(1), a);
        va
    }

    #[inline]
    pub(super) fn write_u64_vram(bar0: u64, pa: u64, val: u64) {
        pramin_write(bar0, pa, &val.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_u128_vram(bar0: u64, pa: u64, lo: u64, hi: u64) {
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&lo.to_le_bytes());
        buf[8..].copy_from_slice(&hi.to_le_bytes());
        pramin_write(bar0, pa, &buf);
    }

    pub(super) fn ensure_top3(&mut self, va: u64) -> Result<[u64; 3], String> {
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

    pub(super) fn ensure_pd0(&mut self, va: u64) -> Result<u64, String> {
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

    pub(super) fn ensure_spt(&mut self, va: u64) -> Result<u64, String> {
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
    pub(super) fn make_pte_kind(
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

    pub(super) fn map_range_kind(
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

    pub(super) fn map_range(
        &mut self,
        va_start: u64,
        pa_start: u64,
        size: u64,
        flags: PteFlags,
    ) -> Result<(), String> {
        self.map_range_kind(va_start, pa_start, size, flags, 0)
    }

    pub(super) fn valloc_vram_flags(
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

    pub(super) fn valloc_vram(
        &mut self,
        size: u64,
        align: u64,
        zero: bool,
        uncached: bool,
    ) -> Result<(u64, u64), String> {
        self.valloc_vram_flags(size, align, zero, uncached, false, false)
    }

    pub(super) fn valloc_sysmem(&mut self, size: u64, align: u64) -> Result<(u64, u64), String> {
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

    pub(super) fn flush_tlb(&self) {
        flush_tlb_for_pdb(self.bar0, self.root.vram_paddr, true);
    }
}

pub(super) fn flush_tlb_for_pdb(bar0: u64, pdb_phys: u64, all_pdb: bool) {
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
