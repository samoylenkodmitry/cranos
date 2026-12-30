use alloc::string::String;

use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_nvexec_fixed_range_err_into;
use cranos_runtime::vram_layout::{
    VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES, fill_vram_seed_copies,
};

use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_kernels::NvKernelBlob;

use super::super::init::upload_kernel;
use super::super::mmu::{PteFlags, align_up};
use super::types::{ComputeBackend, ComputeState};

impl ComputeState {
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

    /// Polls an in-flight shared `CardTake(Window)` started by [`Self::start_model_arena_ro`].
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

    pub fn replicate_vram_seed_sync(
        &mut self,
        dst_va: u64,
        seed_va: u64,
        seed_len: usize,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 || seed_len == 0 {
            return Ok(());
        }
        if let ComputeBackend::Shared(s) = &mut self.backend {
            return s.replicate_vram_seed_sync(dst_va, seed_va, seed_len, len);
        }
        let mut copies = [(0u64, 0u64, 0usize); VRAM_ZERO_BATCH_COPIES];
        let mut off = 0usize;
        while off < len {
            let (count, advanced) = fill_vram_seed_copies(
                dst_va + off as u64,
                seed_va,
                seed_len,
                len - off,
                &mut copies,
            );
            if count == 0 {
                break;
            }
            let target = self.dma_copy_batch_async(&copies[..count])?;
            self.wait_copy_sem(target, 4_000, "vram_zero_seed")?;
            off += advanced;
        }
        Ok(())
    }

    pub fn zero_vram_range(&mut self, dst_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.zero_vram_range(dst_va, len),
            ComputeBackend::Native(n) => {
                let seed_len = len.min(VRAM_ZERO_SEED_BYTES).min(n.stage_bytes);
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                unsafe {
                    core::ptr::write_bytes(stage_pa as *mut u8, 0, seed_len);
                }
                flush_dma_pub(stage_pa, seed_len);
                self.dma_copy_sync(dst_va, stage_va, seed_len)?;
                if len > seed_len {
                    self.replicate_vram_seed_sync(
                        dst_va + seed_len as u64,
                        dst_va,
                        seed_len,
                        len - seed_len,
                    )?;
                }
                Ok(())
            }
        }
    }

    pub fn step_zero_vram_range(
        &mut self,
        dst_va: u64,
        total: usize,
        off: usize,
        step_bytes: usize,
    ) -> Result<usize, String> {
        if off >= total || total == 0 {
            return Ok(total);
        }
        if off == 0 {
            let seed_len = total.min(VRAM_ZERO_SEED_BYTES).min(self.stage_bytes.max(1));
            self.zero_vram_range(dst_va, seed_len)?;
            return Ok(seed_len);
        }
        let seed_len = off.min(VRAM_ZERO_SEED_BYTES);
        let take = (total - off).min(step_bytes.max(1));
        self.replicate_vram_seed_sync(dst_va + off as u64, dst_va, seed_len, take)?;
        Ok(off + take)
    }
}
