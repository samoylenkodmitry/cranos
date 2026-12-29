use alloc::string::String;

use crate::nvgpu_card::GpuSysBuf;

use super::super::mmu::{PteFlags, align_up};
use super::types::{ComputeBackend, ComputeState};

impl ComputeState {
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
    /// `Ok(None)` when an async shared-card `CardTake` was queued; poll with [`Self::poll_vram_slab`]).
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

    /// Polls an in-flight shared [`Self::start_vram_slab`] without blocking Core 0.
    pub fn poll_vram_slab(&mut self) -> Option<Result<(u64, u32), String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_vram_slab(),
        }
    }

    /// Starts non-blocking GPU-visible sysmem allocation (`Ok(Some(..))` immediately on native,
    /// `Ok(None)` when an async shared-card `CardTake(Shared)` was queued; poll with [`Self::poll_sys_buf`]).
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

    /// Polls an in-flight shared [`Self::start_sys_buf`] without blocking Core 0.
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

    /// Non-blocking check whether all submitted copy and compute work has completed.
    pub fn is_gpu_idle(&mut self) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let c_seq = n.compute_ch.sem_seq;
                let d_seq = n.copy_ch.sem_seq;
                let c_done = c_seq == 0 || {
                    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
                    let cur =
                        unsafe { core::ptr::read_volatile(n.compute_ch.sem_sys_pa as *const u32) };
                    cur.wrapping_sub(c_seq) < 0x8000_0000
                };
                let d_done = d_seq == 0 || {
                    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
                    let cur =
                        unsafe { core::ptr::read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                    cur.wrapping_sub(d_seq) < 0x8000_0000
                };
                Ok(c_done && d_done)
            }
            ComputeBackend::Shared(s) => s.is_gpu_idle(),
        }
    }

    /// Starts an asynchronous shared-card `CardGive` for one VRAM slab without blocking Core 0.
    /// Returns `Ok(true)` immediately on native or if already released, `Ok(false)` while in flight.
    pub fn start_give_vram_slab(&mut self, card_id: u32) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => Ok(true),
            ComputeBackend::Shared(s) => s.start_give_vram_slab(card_id),
        }
    }

    /// Polls an in-flight shared [`Self::start_give_vram_slab`] without blocking Core 0.
    pub fn poll_give_vram_slab(&mut self) -> Option<Result<(), String>> {
        match &mut self.backend {
            ComputeBackend::Native(_) => None,
            ComputeBackend::Shared(s) => s.poll_give_vram_slab(),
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
}
