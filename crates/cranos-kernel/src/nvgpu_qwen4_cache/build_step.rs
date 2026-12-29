use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;

use cranos_llm::Qwen4ExpModel;
use cranos_runtime::expert_cache::CacheSlotEntry;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;

use super::build_plan::{CacheBuildPhase, ExpertCacheBuildJob};
use super::state::ExpertVramCache;

impl ExpertCacheBuildJob {
    /// Advances slab allocation or non-blocking CE pre-warming within `budget_ns`.
    /// Returns `Ok(Some(cache))` once all slots are resident and CE DMA has completed.
    #[inline(never)]
    pub fn step(
        &mut self,
        st: &mut ComputeState,
        model: &Qwen4ExpModel<'_>,
        budget_ns: u64,
    ) -> Result<Option<Box<ExpertVramCache>>, String> {
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        loop {
            match self.phase {
                CacheBuildPhase::Done => return Ok(self.cache.take()),
                CacheBuildPhase::AllocShared {
                    mut bi,
                    mut allocated,
                    mut total_slots,
                    mut total_bytes,
                    waiting,
                    pending_chunk_slots,
                    pending_slab_bytes,
                } => {
                    let cache = self.cache.as_mut().expect("cache missing in AllocShared");
                    if bi >= cache.dir.buckets.len() {
                        cache.stats.total_slots = total_slots;
                        cache.stats.total_mib = total_bytes >> 20;
                        self.phase = CacheBuildPhase::Prewarm {
                            bi: 0,
                            si: 0,
                            eid: 0,
                            li: 0,
                            pending_sem: None,
                        };
                        continue;
                    }
                    let want = self.slot_counts.get(bi).copied().unwrap_or(0);
                    let b = &mut cache.dir.buckets[bi];
                    if !waiting && want == 0 {
                        self.phase = CacheBuildPhase::AllocShared {
                            bi: bi + 1,
                            allocated: 0,
                            total_slots,
                            total_bytes,
                            waiting: false,
                            pending_chunk_slots: 0,
                            pending_slab_bytes: 0,
                        };
                        continue;
                    }
                    let (chunk_slots, slab_bytes, alloc_res) = if waiting {
                        let Some(res) = st.poll_vram_slab() else {
                            return Ok(None);
                        };
                        (pending_chunk_slots, pending_slab_bytes, res)
                    } else {
                        let per_slab = b.slots_per_slab.max(1);
                        let chunk_slots = (want - allocated).min(per_slab);
                        let raw_bytes = (chunk_slots as u64) * (b.stride as u64);
                        let slab_bytes = (raw_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                        match st.start_vram_slab(slab_bytes, 2 << 20) {
                            Ok(Some(res)) => (chunk_slots, slab_bytes, Ok(res)),
                            Ok(None) => {
                                self.phase = CacheBuildPhase::AllocShared {
                                    bi,
                                    allocated,
                                    total_slots,
                                    total_bytes,
                                    waiting: true,
                                    pending_chunk_slots: chunk_slots,
                                    pending_slab_bytes: slab_bytes,
                                };
                                return Ok(None);
                            }
                            Err(e) => (chunk_slots, slab_bytes, Err(e)),
                        }
                    };
                    match alloc_res {
                        Ok((va, card_id)) => {
                            b.push_slab(va, card_id, allocated, chunk_slots);
                            allocated += chunk_slots;
                            total_bytes += slab_bytes;
                            if allocated >= want {
                                b.slots = vec![CacheSlotEntry::EMPTY; allocated];
                                b.in_use = allocated;
                                total_slots += allocated;
                                bi += 1;
                                allocated = 0;
                            }
                        }
                        Err(e) => {
                            if st.is_lost() {
                                return Err(e);
                            }
                            b.slots = vec![CacheSlotEntry::EMPTY; allocated];
                            b.in_use = allocated;
                            total_slots += allocated;
                            bi += 1;
                            allocated = 0;
                        }
                    }
                    self.phase = CacheBuildPhase::AllocShared {
                        bi,
                        allocated,
                        total_slots,
                        total_bytes,
                        waiting: false,
                        pending_chunk_slots: 0,
                        pending_slab_bytes: 0,
                    };
                    if cpu::now_nanos() >= deadline {
                        return Ok(None);
                    }
                }
                CacheBuildPhase::Prewarm {
                    mut bi,
                    mut si,
                    mut eid,
                    mut li,
                    mut pending_sem,
                } => {
                    if let Some(sem) = pending_sem {
                        if !st.poll_copy_sem(sem) {
                            if st.is_lost() {
                                return Err(String::from(
                                    "compute worker lost during q4_cache_warm",
                                ));
                            }
                            return Ok(None);
                        }
                        pending_sem = None;
                    }
                    let cache = self.cache.as_mut().expect("cache missing in Prewarm");
                    if bi >= cache.dir.buckets.len() {
                        if !self.init_copies.is_empty() {
                            let sem = st.dma_copy_batch_async(&self.init_copies)?;
                            cache.last_ce_sem = sem;
                            self.init_copies.clear();
                            self.phase = CacheBuildPhase::WaitTail { sem };
                            return Ok(None);
                        }
                        self.log_summary();
                        self.phase = CacheBuildPhase::Done;
                        return Ok(self.cache.take());
                    }
                    let n_slots = cache.dir.buckets[bi].slots.len();
                    let n_lay = cache.dir.buckets[bi].layers.len();
                    if n_slots == 0 || n_lay == 0 || si >= n_slots || eid >= self.n_exp {
                        bi += 1;
                        si = 0;
                        eid = 0;
                        li = 0;
                        self.phase = CacheBuildPhase::Prewarm {
                            bi,
                            si,
                            eid,
                            li,
                            pending_sem: None,
                        };
                        continue;
                    }
                    let m = cache.meta[bi];
                    let mut submitted_async = false;
                    while si < n_slots && eid < self.n_exp {
                        let il = cache.dir.buckets[bi].layers[li];
                        let dst = cache.dir.buckets[bi].slot_va(si);
                        let sg = cache.ram_gate_va[il];
                        let su = cache.ram_up_va[il];
                        let sd = cache.ram_down_va[il];
                        if sg != 0 && su != 0 && sd != 0 {
                            self.init_copies.push((
                                dst,
                                sg + (eid as u64) * (m.g_bytes as u64),
                                m.g_bytes,
                            ));
                            self.init_copies.push((
                                dst + m.u_off as u64,
                                su + (eid as u64) * (m.u_bytes as u64),
                                m.u_bytes,
                            ));
                            self.init_copies.push((
                                dst + m.d_off as u64,
                                sd + (eid as u64) * (m.d_bytes as u64),
                                m.d_bytes,
                            ));
                        } else {
                            let l = &model.layers[il];
                            st.upload_bytes_to_vram(dst, l.ffn_gate_exps.expert_slice(eid))?;
                            st.upload_bytes_to_vram(
                                dst + m.u_off as u64,
                                l.ffn_up_exps.expert_slice(eid),
                            )?;
                            st.upload_bytes_to_vram(
                                dst + m.d_off as u64,
                                l.ffn_down_exps.expert_slice(eid),
                            )?;
                        }
                        cache.dir.bind_prewarmed(bi, si, il, eid);
                        si += 1;
                        li += 1;
                        if li >= n_lay {
                            li = 0;
                            eid += 1;
                        }
                        if self.init_copies.len() >= 48 {
                            let sem = st.dma_copy_batch_async(&self.init_copies)?;
                            cache.last_ce_sem = sem;
                            self.init_copies.clear();
                            pending_sem = Some(sem);
                            submitted_async = true;
                            break;
                        }
                        if cpu::now_nanos() >= deadline {
                            break;
                        }
                    }
                    self.phase = CacheBuildPhase::Prewarm {
                        bi,
                        si,
                        eid,
                        li,
                        pending_sem,
                    };
                    if submitted_async || cpu::now_nanos() >= deadline {
                        return Ok(None);
                    }
                }
                CacheBuildPhase::WaitTail { sem } => {
                    if !st.poll_copy_sem(sem) {
                        if st.is_lost() {
                            return Err(String::from(
                                "compute worker lost during q4_cache_warm_tail",
                            ));
                        }
                        return Ok(None);
                    }
                    self.log_summary();
                    self.phase = CacheBuildPhase::Done;
                    return Ok(self.cache.take());
                }
            }
        }
    }
}
