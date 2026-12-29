use cranos_runtime::expert_cache::{CacheLookup, CacheSlotEntry, INVALID_CACHE_SLOT};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::select_expert_clock_victim;
use cranos_runtime::nvgpu_host_hotpath::select_top_missed_experts_by_freq;

use crate::nvgpu_exec::ComputeState;

use super::state::{ExpertVramCache, MAX_LAYERS};

impl ExpertVramCache {
    #[inline]
    pub fn has_layer(&self, il: usize) -> bool {
        il < MAX_LAYERS && self.dir.layer_bucket[il] != u8::MAX
    }

    #[inline]
    pub fn begin_step(&mut self) {
        self.dir.begin_step();
    }

    /// Looks up `(layer, eid)`. Updates LFU frequency and `last_step`.
    /// Returns `Some((gate_va, up_va, down_va))` if resident AND its CE DMA has finished.
    #[inline]
    pub fn lookup(
        &mut self,
        st: &mut ComputeState,
        layer: usize,
        eid: usize,
        hit_weight: u16,
    ) -> Option<(u64, u64, u64)> {
        match self
            .dir
            .lookup_va(layer, eid, hit_weight, |sem| st.poll_copy_sem(sem))
        {
            CacheLookup::Hit { bucket, base_va } => {
                self.stats.hits += 1;
                let m = self.meta[bucket];
                Some((base_va, base_va + m.u_off as u64, base_va + m.d_off as u64))
            }
            CacheLookup::Miss => {
                self.stats.misses += 1;
                None
            }
            CacheLookup::InFlightMiss => {
                self.stats.misses += 1;
                self.stats.inflight_misses += 1;
                None
            }
        }
    }

    /// Paced zero-copy async CE DMA promotion of up to `max_promote_per_layer` hot missed experts.
    /// Completely non-blocking; runs on `TURING_DMA_COPY_A` while CPU/GPU continue computing.
    pub fn maybe_promote_missed(
        &mut self,
        st: &mut ComputeState,
        layer: usize,
        miss_eids: &[usize],
        b_tok: usize,
    ) {
        let bi = self.dir.layer_bucket[layer];
        if bi == u8::MAX || self.max_promote_per_layer == 0 || miss_eids.is_empty() {
            return;
        }
        let sg = self.ram_gate_va[layer];
        let su = self.ram_up_va[layer];
        let sd = self.ram_down_va[layer];
        if sg == 0 || su == 0 || sd == 0 {
            return;
        }
        let bi_u = bi as usize;
        let n_slots = self.dir.buckets[bi_u].in_use;
        if n_slots == 0 {
            return;
        }
        let cur_step = self.dir.step;
        let mut keep = 0usize;
        for i in 0..self.inflight_len {
            let s = self.inflight_sems[i];
            if !st.poll_copy_sem(s) {
                self.inflight_sems[keep] = s;
                keep += 1;
            }
        }
        self.inflight_len = keep;
        let warm_cap = self.max_promote_per_layer;
        let cold_cap = if b_tok > 1 {
            (warm_cap * b_tok.div_ceil(2)).clamp(warm_cap, 6)
        } else {
            warm_cap
        };
        let max_if_warm = self.max_inflight_ce.min(self.inflight_sems.len());
        let max_if_cold = max_if_warm
            .max(if b_tok > 1 { 6 } else { max_if_warm })
            .min(self.inflight_sems.len());
        let mut order = [0usize; 64];
        let n_cand = select_top_missed_experts_by_freq(
            miss_eids,
            &self.dir.freq[layer],
            cold_cap,
            &mut order,
        );
        let m = self.meta[bi_u];
        let mut promoted = 0usize;
        let mut warm_promoted = 0usize;
        for &eid in &order[..n_cand] {
            if promoted >= cold_cap || self.inflight_len >= max_if_cold {
                break;
            }
            if self.dir.slot_of[layer][eid] >= 0 {
                continue;
            }
            let cand_f = self.dir.freq[layer][eid];
            let b = &mut self.dir.buckets[bi_u];
            let victim = select_expert_clock_victim(
                &mut b.slots,
                n_slots,
                b.clock_hand,
                cur_step,
                &self.dir.freq,
                |sem| st.poll_copy_sem(sem),
            );
            b.clock_hand = victim.next_hand;
            let Some(vsi) = victim.victim_slot else {
                continue;
            };
            let best_f = victim.victim_freq;
            let is_cold_victim = best_f == 0;
            if !is_cold_victim {
                if warm_promoted >= warm_cap
                    || self.inflight_len >= max_if_warm
                    || cand_f < self.promote_min_freq
                    || cand_f <= best_f
                {
                    continue;
                }
            } else if cand_f == 0 {
                continue;
            }
            let old = b.slots[vsi];
            if old.layer != u8::MAX {
                self.dir.slot_of[old.layer as usize][old.eid as usize] = INVALID_CACHE_SLOT;
            }
            let dst = b.slot_va(vsi);
            let copies = [
                (dst, sg + (eid as u64) * (m.g_bytes as u64), m.g_bytes),
                (
                    dst + m.u_off as u64,
                    su + (eid as u64) * (m.u_bytes as u64),
                    m.u_bytes,
                ),
                (
                    dst + m.d_off as u64,
                    sd + (eid as u64) * (m.d_bytes as u64),
                    m.d_bytes,
                ),
            ];
            let Ok(sem) = st.dma_copy_batch_async(&copies) else {
                b.slots[vsi].layer = u8::MAX;
                break;
            };
            self.last_ce_sem = sem;
            if self.inflight_len < self.inflight_sems.len() {
                self.inflight_sems[self.inflight_len] = sem;
                self.inflight_len += 1;
            }
            b.slots[vsi] = CacheSlotEntry {
                layer: layer as u8,
                eid: eid as u16,
                ready_sem: sem,
                last_step: cur_step,
            };
            self.dir.slot_of[layer][eid] = vsi as i16;
            self.stats.promotions += 1;
            promoted += 1;
            if !is_cold_victim {
                warm_promoted += 1;
            }
        }
    }

    pub fn flush_pending(&mut self, st: &mut ComputeState) {
        if self.last_ce_sem != 0
            && st
                .wait_copy_sem(self.last_ce_sem, 2000, "q4_cache_flush")
                .is_ok()
        {
            for b in &mut self.dir.buckets {
                for ent in &mut b.slots {
                    ent.ready_sem = 0;
                }
            }
            self.last_ce_sem = 0;
            self.inflight_len = 0;
        }
    }

    pub fn set_tuning(&mut self, min_freq: u16, max_promote: usize, max_inflight: usize) {
        self.promote_min_freq = min_freq.max(1);
        self.max_promote_per_layer = max_promote.min(8);
        self.max_inflight_ce = max_inflight.clamp(1, self.inflight_sems.len());
    }
}
