use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::{CardAnswer, CardError, MemoryKind};

use crate::cpu;
use crate::gpu_bridge;

use super::super::state::{CARD_RPC_TIMEOUT_MS, PendingGive, SharedCardState};
use super::super::sys_buf::GpuSysBuf;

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
}
