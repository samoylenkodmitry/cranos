use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::{
    CardAnswer, CardError, MemoryKind, window_give_timeout_ms, window_timeout_ms,
};
use cranos_runtime::vram_layout::shared_llm_budget_mib;

use crate::cpu;
use crate::gpu_bridge;

use super::state::{CARD_RPC_TIMEOUT_MS, PendingGive, SharedCardState, pump_wait_tick};
use super::sys_buf::GpuSysBuf;

impl SharedCardState {
    pub fn alloc_vram_mapped(&mut self, size: u64) -> Result<(u64, u64), String> {
        let (va, _) = self.alloc_vram_slab(size)?;
        Ok((va, 0))
    }

    pub fn alloc_vram_slab(&mut self, size: u64) -> Result<(u64, u32), String> {
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        let mem =
            gpu_bridge::card_take(MemoryKind::Card, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
                if e == CardError::Lost {
                    self.lost = true;
                }
                format!("shared card_take VRAM ({sz} B) failed: {e:?}")
            })?;
        let va = mem.address;
        let id = mem.id;
        self.vram_bytes_used = self.vram_bytes_used.saturating_add(mem.bytes);
        self.vram_allocs.push(mem);
        Ok((va, id))
    }

    /// True while any asynchronous `CardTake` or `CardGive` RPC is awaiting a GPU-service reply.
    #[inline]
    pub fn has_pending_card_rpc(&self) -> bool {
        self.pending_window.is_some()
            || self.pending_vram_take.is_some()
            || self.pending_sys_take.is_some()
            || self.pending_give.is_some()
    }

    /// Returns the already-mapped shared weights [`cranos_runtime::iommu_domain::ReadWindow`] GPU
    /// VA without issuing any RPC.
    #[inline]
    pub fn weights_window_va(&self, phys: u64, cap: u64) -> Option<u64> {
        self.weights_window
            .filter(|(_, w, _)| w.hpa() == phys && w.bytes() == cap)
            .map(|(_, _, va)| va)
    }

    /// Starts an asynchronous `CardTake(Card)` VRAM slab allocation without blocking Core 0.
    pub fn start_vram_slab(&mut self, size: u64) -> Result<(), String> {
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        gpu_bridge::card_take_start(MemoryKind::Card, sz).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_take VRAM ({sz} B) start failed: {e:?}")
        })?;
        self.pending_vram_take =
            Some(cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000));
        Ok(())
    }

    /// Polls an in-flight [`Self::start_vram_slab`] without blocking Core 0.
    pub fn poll_vram_slab(&mut self) -> Option<Result<(u64, u32), String>> {
        let deadline_ns = self.pending_vram_take?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_vram_take = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let va = mem.address;
                let id = mem.id;
                self.vram_bytes_used = self.vram_bytes_used.saturating_add(mem.bytes);
                self.vram_allocs.push(mem);
                Some(Ok((va, id)))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_take VRAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared card_take VRAM failed: {err:?}")))
            }
        }
    }

    /// Starts an asynchronous `CardTake(Shared)` sysmem allocation without blocking Core 0.
    pub fn start_sys_buf(&mut self, size: u64) -> Result<(), String> {
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        gpu_bridge::card_take_start(MemoryKind::Shared, sz).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_take RAM ({sz} B) start failed: {e:?}")
        })?;
        self.pending_sys_take = Some((
            sz,
            cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000),
        ));
        Ok(())
    }

    /// Polls an in-flight [`Self::start_sys_buf`] without blocking Core 0.
    pub fn poll_sys_buf(&mut self) -> Option<Result<GpuSysBuf, String>> {
        let (sz, deadline_ns) = self.pending_sys_take?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_sys_take = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let Some(shared) = mem.shared.clone() else {
                    self.lost = true;
                    return Some(Err(String::from(
                        "card_take Shared returned no SharedMemory",
                    )));
                };
                let buf = GpuSysBuf::from_shared(mem.address, shared, 0, sz as usize);
                if let Err(err) = buf.zero(0, sz as usize) {
                    self.sys_allocs.push(mem);
                    return Some(Err(err));
                }
                self.sys_allocs.push(mem);
                Some(Ok(buf))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_take RAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!(
                    "shared card_take RAM ({sz} B) failed: {err:?}"
                )))
            }
        }
    }

    /// Returns one VRAM slab to the compute worker after draining all copy and compute fences.
    /// Keeps the allocation entry intact if drain or `CardGive` fails so teardown releases it safely.
    pub fn give_vram_slab(&mut self, card_id: u32) -> Result<(), String> {
        self.drain_idle(2_000)?;
        let Some(pos) = self.vram_allocs.iter().position(|m| m.id == card_id) else {
            return Ok(());
        };
        gpu_bridge::card_give(card_id, CARD_RPC_TIMEOUT_MS).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_give VRAM ({card_id}) failed: {e:?}")
        })?;
        let mem = self.vram_allocs.remove(pos);
        self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
        Ok(())
    }

    /// Starts an asynchronous `CardGive` for one VRAM slab without blocking Core 0.
    /// Caller must ensure `is_gpu_idle()? == true` before starting.
    /// Returns `Ok(true)` if the slab was already released, `Ok(false)` once the async RPC is in flight.
    pub fn start_give_vram_slab(&mut self, card_id: u32) -> Result<bool, String> {
        if !self.vram_allocs.iter().any(|m| m.id == card_id) {
            return Ok(true);
        }
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        if let Err(e) = gpu_bridge::card_give_start(card_id) {
            if e == CardError::Lost {
                self.lost = true;
            }
            return Err(format!(
                "shared card_give VRAM ({card_id}) start failed: {e:?}"
            ));
        }
        self.pending_give = Some(PendingGive::Vram {
            id: card_id,
            deadline_ns: cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000),
        });
        Ok(false)
    }

    /// Polls an in-flight [`Self::start_give_vram_slab`] without blocking Core 0.
    pub fn poll_give_vram_slab(&mut self) -> Option<Result<(), String>> {
        let &PendingGive::Vram { id, deadline_ns } = self.pending_give.as_ref()? else {
            return None;
        };
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_give = None;
        match ans {
            Ok(CardAnswer::Given) => {
                if let Some(pos) = self.vram_allocs.iter().position(|m| m.id == id) {
                    let mem = self.vram_allocs.remove(pos);
                    self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
                }
                Some(Ok(()))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_give VRAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared card_give VRAM ({id}) failed: {err:?}")))
            }
        }
    }

    pub fn alloc_vram_zeroed_mapped(&mut self, size: u64) -> Result<(u64, u64), String> {
        let (va, pa) = self.alloc_vram_mapped(size)?;
        self.zero_vram_range(va, size as usize)?;
        Ok((va, pa))
    }

    pub fn alloc_sys_buf(&mut self, size: u64) -> Result<GpuSysBuf, String> {
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        let mem =
            gpu_bridge::card_take(MemoryKind::Shared, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
                if e == CardError::Lost {
                    self.lost = true;
                }
                format!("shared card_take RAM ({sz} B) failed: {e:?}")
            })?;
        let Some(shared) = mem.shared.clone() else {
            return Err(String::from("card_take Shared returned no SharedMemory"));
        };
        let buf = GpuSysBuf::from_shared(mem.address, shared, 0, sz as usize);
        buf.zero(0, sz as usize)?;
        self.sys_allocs.push(mem);
        Ok(buf)
    }

    pub fn model_arena_empty(&self) -> bool {
        self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.weights_window.is_none()
            && !self.has_pending_card_rpc()
    }

    /// Starts non-blocking IOMMU + `CardTake(Window)` mapping for the read-only model weights
    /// range. Returns `Ok(Some(va))` if already mapped, or `Ok(None)` when an async RPC was
    /// started (poll via [`Self::poll_model_arena_ro`]).
    pub fn start_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<Option<u64>, String> {
        if let Some(va) = self.weights_window_va(phys, cap) {
            return Ok(Some(va));
        }
        if let Some((win, _)) = self.pending_window {
            if win.hpa() == phys && win.bytes() == cap {
                return Ok(None);
            }
            return Err(String::from(
                "another shared weights window map is in flight",
            ));
        }
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is in flight"));
        }
        self.close_weights_window()?;
        let expected = crate::mem::model_weights_window().ok_or_else(|| {
            String::from("no weights-only physical range available for ReadWindow")
        })?;
        if expected.hpa() != phys || expected.bytes() != cap {
            return Err(format!(
                "weights window mismatch: requested {phys:#x}+{cap:#x}, active {:#x}+{:#x}",
                expected.hpa(),
                expected.bytes()
            ));
        }
        crate::iommu::open_gpu_read_window(expected)?;
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Window, expected.bytes()) {
            if !crate::iommu::close_gpu_read_window() {
                crate::mem::quarantine_model_weights(expected);
            }
            if err == CardError::Lost {
                self.lost = true;
            }
            return Err(format!("shared weights window map start failed: {err:?}"));
        }
        let timeout_ms = window_timeout_ms(expected.bytes());
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        self.pending_window = Some((expected, deadline_ns));
        Ok(None)
    }

    /// Polls an in-flight [`Self::start_model_arena_ro`] without blocking Core 0.
    pub fn poll_model_arena_ro(&mut self) -> Option<Result<u64, String>> {
        let (expected, deadline_ns) = self.pending_window?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_window = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let va = mem.address;
                self.weights_window = Some((mem.id, expected, va));
                Some(Ok(va))
            }
            Ok(_) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                self.lost = true;
                Some(Err(String::from("shared weights window unexpected reply")))
            }
            Err(err) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared weights window map failed: {err:?}")))
            }
        }
    }

    /// Maps the 2 MiB-aligned weights-only [`cranos_runtime::iommu_domain::ReadWindow`] through
    /// AMD-Vi (`IR=1, IW=0`) and NVIDIA RM (`dma_buf` `DMA_TO_DEVICE`) into a single contiguous
    /// read-only GPU VA range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if let Some(va) = self.start_model_arena_ro(phys, cap)? {
            return Ok(va);
        }
        let mut last_pump = cpu::now_nanos();
        loop {
            if let Some(res) = self.poll_model_arena_ro() {
                return res;
            }
            pump_wait_tick(&mut last_pump);
        }
    }

    pub fn ensure_weights_window_closed(&mut self) -> Result<(), String> {
        self.close_weights_window()
    }

    /// Advances non-blocking teardown of any active or pending shared weights
    /// [`cranos_runtime::iommu_domain::ReadWindow`]. Returns `Ok(true)` once closed, `Ok(false)`
    /// while waiting for GPU fences or `CardGive`.
    pub fn step_close_weights_window(&mut self) -> Result<bool, String> {
        if self.pending_window.is_some() && self.poll_model_arena_ro().is_none() {
            return Ok(false);
        }
        if let Some(PendingGive::Window {
            window,
            deadline_ns,
        }) = self.pending_give
        {
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            self.pending_give = None;
            match ans {
                Ok(CardAnswer::Given) => {
                    self.weights_window = None;
                    if !crate::iommu::close_gpu_read_window() {
                        crate::mem::quarantine_model_weights(window);
                    }
                    return Ok(true);
                }
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared weights window give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared weights window give failed: {err:?}"));
                }
            }
        }
        if self.pending_give.is_some() {
            return Err(String::from(
                "another shared card_give is already in flight",
            ));
        }
        let Some((id, window, _)) = self.weights_window else {
            return Ok(true);
        };
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Err(err) = gpu_bridge::card_give_start(id) {
            self.lost = true;
            return Err(format!("shared weights window give start failed: {err:?}"));
        }
        let timeout_ms = window_give_timeout_ms(window.bytes());
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        self.pending_give = Some(PendingGive::Window {
            window,
            deadline_ns,
        });
        Ok(false)
    }

    fn close_weights_window(&mut self) -> Result<(), String> {
        let mut last_pump = cpu::now_nanos();
        loop {
            if self.step_close_weights_window()? {
                return Ok(());
            }
            pump_wait_tick(&mut last_pump);
        }
    }

    pub fn vram_cursor(&self) -> u64 {
        self.vram_allocs.len() as u64
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        let keep = mark as usize;
        if keep >= self.vram_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            // Never return VRAM while fences may still run; teardown/CardClose will release it.
            return;
        }
        while self.vram_allocs.len() > keep {
            let Some(id) = self.vram_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            if let Some(mem) = self.vram_allocs.pop() {
                self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
            }
        }
    }

    pub fn sys_cursor(&self) -> usize {
        self.sys_allocs.len()
    }

    pub fn restore_sys_cursor(&mut self, mark: usize) {
        if mark >= self.sys_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            return;
        }
        while self.sys_allocs.len() > mark {
            let Some(id) = self.sys_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            let _ = self.sys_allocs.pop();
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights
    /// [`cranos_runtime::iommu_domain::ReadWindow`] so upload jobs do not discard and re-map the
    /// window prepared by `MappingWeightsWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.pending_give.is_none()
            && (keep_weights_window
                || (self.weights_window.is_none() && self.pending_window.is_none()))
        {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !keep_weights_window
            && (self.weights_window.is_some()
                || self.pending_window.is_some()
                || matches!(self.pending_give, Some(PendingGive::Window { .. })))
            && !self.step_close_weights_window()?
        {
            return Ok(false);
        }
        if let Some(pg) = &self.pending_give {
            let deadline_ns = match *pg {
                PendingGive::Window { deadline_ns, .. }
                | PendingGive::Vram { deadline_ns, .. }
                | PendingGive::Sys { deadline_ns, .. } => deadline_ns,
            };
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            let finished = self.pending_give.take().expect("pending_give checked");
            match ans {
                Ok(CardAnswer::Given) => match finished {
                    PendingGive::Window { window, .. } => {
                        self.weights_window = None;
                        if !crate::iommu::close_gpu_read_window() {
                            crate::mem::quarantine_model_weights(window);
                        }
                    }
                    PendingGive::Vram { id, .. } => {
                        if let Some(pos) = self.vram_allocs.iter().position(|m| m.id == id) {
                            let mem = self.vram_allocs.remove(pos);
                            self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
                        }
                    }
                    PendingGive::Sys { id, .. } => {
                        if let Some(pos) = self.sys_allocs.iter().position(|m| m.id == id) {
                            let _ = self.sys_allocs.remove(pos);
                        }
                    }
                },
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared card_give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared card_give failed: {err:?}"));
                }
            }
        }
        if self.vram_allocs.is_empty() && self.sys_allocs.is_empty() {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Some(id) = self.vram_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!(
                    "shared card_give VRAM ({id}) start failed: {err:?}"
                ));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Vram { id, deadline_ns });
            return Ok(false);
        }
        if let Some(id) = self.sys_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!("shared card_give RAM ({id}) start failed: {err:?}"));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Sys { id, deadline_ns });
            return Ok(false);
        }
        self.code_cur = self.code_base_mark;
        self.planned_compute_sem = self.last_compute_sem;
        Ok(true)
    }

    pub fn reset_model_arena(&mut self) {
        let mut last_pump = cpu::now_nanos();
        loop {
            match self.step_reset_model_arena(false) {
                Ok(true) | Err(_) => return,
                Ok(false) => pump_wait_tick(&mut last_pump),
            }
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        self.vram_total_mib
    }

    pub fn vram_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, gpu_bridge::active_venus_client_count())
    }

    pub fn vram_solo_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, 0)
    }

    pub fn vram_used_mib(&self) -> u64 {
        self.vram_bytes_used >> 20
    }

    pub fn vram_free_mib(&self) -> u64 {
        self.vram_budget_mib().saturating_sub(self.vram_used_mib())
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        self.vram_solo_budget_mib()
            .saturating_sub(self.vram_used_mib())
    }
}
