use alloc::string::String;

use cranos_runtime::expert_cache::{
    ExpertCacheDirectory, ExpertCacheResizePlan, ExpertResizeAction, ExpertSlabBackend,
};
use cranos_runtime::vram_layout::CacheLimit;

use crate::kprintln;
use crate::nvgpu_exec::ComputeState;

use super::state::ExpertVramCache;

impl ExpertVramCache {
    /// Limits active expert-cache memory (`CacheLimit::MaxMib(0)` evicts all cached slots,
    /// `CacheLimit::All` uses all allocated slots). On shared-card mode, call
    /// [`Self::set_limit_reclaim`] to also return unused 256 MiB slabs via `CardGive` after
    /// copy and compute fences complete.
    pub fn set_limit(&mut self, limit: CacheLimit) {
        let (total_slots, total_mib) = self.dir.set_limit_in_place(limit);
        self.stats.total_slots = total_slots;
        self.stats.total_mib = total_mib;
    }

    /// Adjusts the expert cache limit and, on a shared card, drains copy & compute fences before
    /// returning unused trailing slabs via `CardGive` (or re-acquiring slabs when growing back).
    pub fn set_limit_reclaim(&mut self, st: &mut ComputeState, limit: CacheLimit) {
        if !st.is_shared_card() {
            self.set_limit(limit);
            return;
        }
        struct ComputeSlabBackend<'a> {
            st: &'a mut ComputeState,
            last_ce_sem: &'a mut u32,
            inflight_len: &'a mut usize,
        }
        impl ExpertSlabBackend for ComputeSlabBackend<'_> {
            fn flush_and_drain(&mut self, dir: &mut ExpertCacheDirectory) -> bool {
                if *self.last_ce_sem != 0
                    && self
                        .st
                        .wait_copy_sem(*self.last_ce_sem, 2000, "q4_cache_flush")
                        .is_ok()
                {
                    for b in &mut dir.buckets {
                        for ent in &mut b.slots {
                            ent.ready_sem = 0;
                        }
                    }
                    *self.last_ce_sem = 0;
                    *self.inflight_len = 0;
                }
                if let Err(err) = self.st.drain_idle(2_000) {
                    kprintln!(
                        "[q4-cache] drain before reclaim failed ({err}); holding slabs until teardown"
                    );
                    false
                } else {
                    true
                }
            }

            fn give_slab(&mut self, card_id: u32) -> bool {
                match self.st.give_vram_slab(card_id) {
                    Ok(()) => true,
                    Err(err) => {
                        kprintln!(
                            "[q4-cache] CardGive slab {} failed ({err}); holding remaining slabs",
                            card_id
                        );
                        false
                    }
                }
            }

            fn alloc_slab(&mut self, slab_bytes: u64) -> Option<(u64, u32)> {
                self.st.alloc_vram_slab(slab_bytes, 2 << 20).ok()
            }
        }
        let mut backend = ComputeSlabBackend {
            st,
            last_ce_sem: &mut self.last_ce_sem,
            inflight_len: &mut self.inflight_len,
        };
        let (total_slots, total_mib) = self.dir.set_limit_reclaim(limit, &mut backend);
        self.stats.total_slots = total_slots;
        self.stats.total_mib = total_mib;
    }

    /// Starts a non-blocking shared-VRAM resize toward `limit`.
    /// On native GSP, applies the limit immediately and returns `None`.
    pub fn begin_resize_reclaim(
        &mut self,
        st: &ComputeState,
        limit: CacheLimit,
    ) -> Option<ExpertCacheResizeJob> {
        if !st.is_shared_card() {
            self.set_limit(limit);
            return None;
        }
        let plan = self.dir.begin_resize(limit);
        let (total_slots, total_mib) = self.dir.active_totals();
        self.stats.total_slots = total_slots;
        self.stats.total_mib = total_mib;
        if plan.is_done() {
            None
        } else {
            Some(ExpertCacheResizeJob {
                plan,
                waiting_give: None,
                waiting_alloc: None,
            })
        }
    }

    /// Advances an active [`ExpertCacheResizeJob`] by one non-blocking GPU idle check or
    /// asynchronous `CardGive`/`CardTake` RPC step. Returns `Ok(true)` once finished.
    pub fn step_resize_reclaim(
        &mut self,
        st: &mut ComputeState,
        job: &mut ExpertCacheResizeJob,
    ) -> Result<bool, String> {
        if let Some(bucket) = job.waiting_give {
            let Some(res) = st.poll_give_vram_slab() else {
                return Ok(false);
            };
            job.waiting_give = None;
            match res {
                Ok(()) => self.dir.finish_resize_give(&mut job.plan, bucket, true),
                Err(err) => {
                    kprintln!("[q4-cache] async CardGive failed ({err}); holding remaining slabs");
                    self.dir.finish_resize_give(&mut job.plan, bucket, false);
                }
            }
            let (total_slots, total_mib) = self.dir.active_totals();
            self.stats.total_slots = total_slots;
            self.stats.total_mib = total_mib;
            return Ok(job.plan.is_done());
        }
        if let Some((bucket, chunk_slots)) = job.waiting_alloc {
            let Some(res) = st.poll_vram_slab() else {
                return Ok(false);
            };
            job.waiting_alloc = None;
            let alloc = res.ok();
            self.dir
                .finish_resize_alloc(&mut job.plan, bucket, chunk_slots, alloc);
            let (total_slots, total_mib) = self.dir.active_totals();
            self.stats.total_slots = total_slots;
            self.stats.total_mib = total_mib;
            return Ok(job.plan.is_done());
        }

        match self.dir.next_resize_action(&mut job.plan) {
            ExpertResizeAction::DrainGpu => {
                if self.last_ce_sem != 0 && !st.poll_copy_sem(self.last_ce_sem) {
                    if st.is_lost() {
                        self.dir.finish_resize_drain(&mut job.plan, false);
                        return Ok(true);
                    }
                    return Ok(false);
                }
                match st.is_gpu_idle() {
                    Ok(true) => {
                        self.last_ce_sem = 0;
                        self.inflight_len = 0;
                        self.dir.finish_resize_drain(&mut job.plan, true);
                        Ok(job.plan.is_done())
                    }
                    Ok(false) => Ok(false),
                    Err(err) => {
                        kprintln!(
                            "[q4-cache] non-blocking drain failed ({err}); holding slabs until teardown"
                        );
                        self.dir.finish_resize_drain(&mut job.plan, false);
                        Ok(true)
                    }
                }
            }
            ExpertResizeAction::GiveSlab { bucket, card_id } => {
                match st.start_give_vram_slab(card_id) {
                    Ok(true) => {
                        self.dir.finish_resize_give(&mut job.plan, bucket, true);
                        let (total_slots, total_mib) = self.dir.active_totals();
                        self.stats.total_slots = total_slots;
                        self.stats.total_mib = total_mib;
                        Ok(job.plan.is_done())
                    }
                    Ok(false) => {
                        job.waiting_give = Some(bucket);
                        Ok(false)
                    }
                    Err(err) => {
                        kprintln!(
                            "[q4-cache] async CardGive slab {card_id} start failed ({err}); holding remaining slabs"
                        );
                        self.dir.finish_resize_give(&mut job.plan, bucket, false);
                        Ok(true)
                    }
                }
            }
            ExpertResizeAction::AllocSlab {
                bucket,
                slab_bytes,
                chunk_slots,
            } => match st.start_vram_slab(slab_bytes, 2 << 20) {
                Ok(Some(pair)) => {
                    self.dir
                        .finish_resize_alloc(&mut job.plan, bucket, chunk_slots, Some(pair));
                    let (total_slots, total_mib) = self.dir.active_totals();
                    self.stats.total_slots = total_slots;
                    self.stats.total_mib = total_mib;
                    Ok(job.plan.is_done())
                }
                Ok(None) => {
                    job.waiting_alloc = Some((bucket, chunk_slots));
                    Ok(false)
                }
                Err(_) => {
                    self.dir
                        .finish_resize_alloc(&mut job.plan, bucket, chunk_slots, None);
                    let (total_slots, total_mib) = self.dir.active_totals();
                    self.stats.total_slots = total_slots;
                    self.stats.total_mib = total_mib;
                    Ok(job.plan.is_done())
                }
            },
            ExpertResizeAction::Done => Ok(true),
        }
    }
}

/// Non-blocking in-flight shared-VRAM expert cache resize job stepped across Core 0 desktop passes.
pub struct ExpertCacheResizeJob {
    plan: ExpertCacheResizePlan,
    waiting_give: Option<usize>,
    waiting_alloc: Option<(usize, usize)>,
}

impl ExpertCacheResizeJob {
    /// True while awaiting an asynchronous `CardGive` or `CardTake` RPC reply.
    pub fn is_waiting_card_rpc(&self) -> bool {
        self.waiting_give.is_some() || self.waiting_alloc.is_some()
    }
}
