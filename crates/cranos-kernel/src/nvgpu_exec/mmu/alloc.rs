use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_nvexec_sysmem_alloc_err_into, write_nvexec_vram_exhausted_err_into,
};
use cranos_runtime::vram_layout::VramLayout;

use crate::mem;
use crate::nvgpu::pramin_write;

use super::super::channel::fb_flush;
use super::consts::{GPU_VA_ALLOC_BASE, align_up};

#[derive(Clone, Copy)]
pub(in super::super) struct PteFlags {
    pub(in super::super) sysmem: bool,
    pub(in super::super) uncached: bool,
    pub(in super::super) priv_bit: bool,
    pub(in super::super) ro_bit: bool,
}

pub(in super::super) struct PtNode {
    pub(in super::super) vram_paddr: u64,
    pub(in super::super) children: Vec<(u16, Box<PtNode>)>,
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

pub(in super::super) struct GpuMmu {
    pub(in super::super) bar0: u64,
    pub(in super::super) layout: VramLayout,
    pub(in super::super) pt_vram_cur: u64,
    pub(in super::super) vram_cur: u64,
    pub(in super::super) va_cur: u64,
    pub(in super::super) root: PtNode,
    // Watermark saved after engine init so LLM model unloads reclaim 100% of model data VRAM.
    // Page tables (pt_vram_cur) and virtual addresses (va_cur, 448 GiB window) stay monotonic so
    // bench/model resets can never overwrite live page tables or mix 2 MiB and 4 KiB PDE entries.
    pub(in super::super) model_vram_mark: u64,
    // Reusable 4 KiB staging buffer for PRAMIN PTE/PDE batch writes (eliminates per-map vec! allocs).
    pub(in super::super) pte_batch: [u8; 4096],
}

impl GpuMmu {
    pub(in super::super) fn new(bar0: u64, layout: VramLayout) -> Result<Self, String> {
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

    pub(in super::super) fn alloc_pt_page(&mut self) -> Result<u64, String> {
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

    pub(in super::super) fn alloc_vram(&mut self, size: u64, align: u64) -> Result<u64, String> {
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

    pub(in super::super) fn alloc_vram_zeroed(
        &mut self,
        size: u64,
        align: u64,
    ) -> Result<u64, String> {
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

    pub(in super::super) fn alloc_va(&mut self, size: u64, align: u64) -> u64 {
        let a = align.max(0x1000);
        let va = align_up(self.va_cur, a);
        self.va_cur = va + align_up(size.max(1), a);
        va
    }

    pub(in super::super) fn valloc_vram_flags(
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

    pub(in super::super) fn valloc_vram(
        &mut self,
        size: u64,
        align: u64,
        zero: bool,
        uncached: bool,
    ) -> Result<(u64, u64), String> {
        self.valloc_vram_flags(size, align, zero, uncached, false, false)
    }

    pub(in super::super) fn valloc_sysmem(
        &mut self,
        size: u64,
        align: u64,
    ) -> Result<(u64, u64), String> {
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
}
