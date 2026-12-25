//! Zero-hash-table per-expert LFU-LRU VRAM slot cache across all 40 Qwen4-35B-A3B layers.
//!
//! Groups layers by `(gate_ty, up_ty, down_ty)` into contiguous zero-waste buckets inside a
//! single 2 MiB-aligned VRAM slab. Supports native zero-repack `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, and
//! raw `Q8_0` routed experts. Cold experts promote asynchronously over `TURING_DMA_COPY_A (0xC5B5)`
//! straight from the read-only mapped RAM Model Arena with zero CPU `memcpy` and zero stalls.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_llm::{GgmlType, Qwen4ExpModel};
use cranos_runtime::vram_layout::{
    CacheLimit, PartClass, SHARED_CACHE_HEADROOM_MIB, SlabRange, divide_parts,
    resolve_slab_slot_va,
};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;

pub const MAX_LAYERS: usize = 40;
pub const MAX_EXPERTS: usize = 256;
pub const INVALID_SLOT: i16 = -1;
/// Chunk size used in shared-card mode so VRAM pressure can return cold 256 MiB slabs via `CardGive`.
const SHARED_SLAB_BYTES: u64 = 256 << 20;

#[derive(Clone, Copy)]
pub struct CacheSlab {
    pub card_id: u32,
    pub slot_start: usize,
}

#[inline]
pub fn is_gpu_expert_ty(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q2K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::Iq4Xs
    )
}

#[inline]
fn align16(v: usize) -> usize {
    (v + 15) & !15
}

#[derive(Clone, Copy)]
pub struct SlotEntry {
    pub layer: u8,
    pub eid: u16,
    /// `0` = resident and safe for compute; non-zero = pending CE DMA semaphore target.
    pub ready_sem: u32,
    pub last_step: u32,
}

pub struct CacheBucket {
    pub g_ty: GgmlType,
    pub u_ty: GgmlType,
    pub d_ty: GgmlType,
    pub g_bytes: usize,
    pub u_bytes: usize,
    pub d_bytes: usize,
    pub u_off: usize,
    pub d_off: usize,
    pub stride: usize,
    pub base_va: u64,
    pub slots_per_slab: usize,
    pub max_slots: usize,
    pub slabs: Vec<CacheSlab>,
    pub slab_ranges: Vec<SlabRange>,
    pub slots: Vec<SlotEntry>,
    /// The slots in use. A limit leaves the slots behind them empty. See [`ExpertVramCache::set_limit`].
    pub in_use: usize,
    pub clock_hand: usize,
    pub layers: Vec<usize>,
}

impl CacheBucket {
    fn push_slab(&mut self, va: u64, card_id: u32, slot_start: usize, slot_count: usize) {
        if self.slabs.is_empty() {
            self.base_va = va;
        }
        self.slabs.push(CacheSlab { card_id, slot_start });
        self.slab_ranges.push(SlabRange { va, slot_start, slot_count });
    }

    fn pop_slab(&mut self) -> Option<CacheSlab> {
        self.slab_ranges.pop();
        let popped = self.slabs.pop();
        if self.slabs.is_empty() {
            self.base_va = 0;
        }
        popped
    }

    #[inline]
    pub fn slot_va(&self, si: usize) -> u64 {
        resolve_slab_slot_va(&self.slab_ranges, self.stride, si)
            .expect("expert cache slot index out of slab range")
    }
}

pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inflight_misses: u64,
    pub promotions: u64,
    pub total_slots: usize,
    pub total_mib: u64,
}

impl ExpertCacheStats {
    pub fn reset_counters(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.inflight_misses = 0;
        self.promotions = 0;
    }

    pub fn hit_rate_pct(&self) -> f32 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            (self.hits as f32) * 100.0 / (tot as f32)
        }
    }
}

pub struct ExpertVramCache {
    pub buckets: Vec<CacheBucket>,
    /// `layer_bucket[il]` = bucket index, or `u8::MAX` if layer has an unsupported quant type.
    pub layer_bucket: [u8; MAX_LAYERS],
    /// Flat L1-resident table: `slot_of[il][eid]` in `0..bucket.slots.len()` or `INVALID_SLOT`.
    pub slot_of: [[i16; MAX_EXPERTS]; MAX_LAYERS],
    /// Aging LFU hit counter per `(layer, eid)`. Halved every 256 steps.
    pub freq: [[u16; MAX_EXPERTS]; MAX_LAYERS],
    /// Per-layer physical-RAM base mapped into GPU 48-bit VA (`0` if unmapped).
    pub ram_gate_va: [u64; MAX_LAYERS],
    pub ram_up_va: [u64; MAX_LAYERS],
    pub ram_down_va: [u64; MAX_LAYERS],
    pub step: u32,
    pub stats: ExpertCacheStats,
    /// Minimum `freq` before promoting a cold expert (2 avoids thrashing on one-off tokens).
    pub promote_min_freq: u16,
    /// Maximum async CE promotions queued per layer per step (paces PCIe vs DDR4).
    pub max_promote_per_layer: usize,
    /// Maximum uncompleted CE promotion batches in flight simultaneously (`<= 0.26 ms` queue depth).
    pub max_inflight_ce: usize,
    inflight_sems: [u32; 8],
    inflight_len: usize,
    /// Last submitted CE promotion semaphore (for flush on shutdown/reset).
    pub last_ce_sem: u32,
}

enum CacheBuildPhase {
    AllocShared {
        bi: usize,
        allocated: usize,
        total_slots: usize,
        total_bytes: u64,
        waiting: bool,
        pending_chunk_slots: usize,
        pending_slab_bytes: u64,
    },
    Prewarm { bi: usize, si: usize, eid: usize, li: usize, pending_sem: Option<u32> },
    WaitTail { sem: u32 },
    Done,
}

/// Incremental builder for [`ExpertVramCache`]: allocates shared-card slabs one step at a time
/// and pre-warms cached expert slots with non-blocking async Copy Engine DMA batches.
pub struct ExpertCacheBuildJob {
    cache: Option<ExpertVramCache>,
    slot_counts: Vec<usize>,
    n_exp: usize,
    init_copies: Vec<(u64, u64, usize)>,
    phase: CacheBuildPhase,
}

impl ExpertCacheBuildJob {
    pub fn start(
        st: &mut ComputeState,
        model: &Qwen4ExpModel<'_>,
        headroom_mib: u64,
        arena_pa: u64,
        arena_len: u64,
        arena_gpu_va: u64,
    ) -> Result<Self, String> {
        let n_layers = model.layers.len().min(MAX_LAYERS);
        let mut layer_bucket = [u8::MAX; MAX_LAYERS];
        let mut buckets: Vec<CacheBucket> = Vec::new();
        let mut supported_layers = 0usize;

        for il in 0..n_layers {
            let l = &model.layers[il];
            let (gt, ut, dt) = (l.ffn_gate_exps.ty, l.ffn_up_exps.ty, l.ffn_down_exps.ty);
            if !is_gpu_expert_ty(gt) || !is_gpu_expert_ty(ut) || !is_gpu_expert_ty(dt) {
                kprintln!(
                    "[q4-cache] blk.{il} ({:?}/{:?}/{:?}) stays CPU-only",
                    gt,
                    ut,
                    dt
                );
                continue;
            }
            supported_layers += 1;
            let gb = l.ffn_gate_exps.expert_bytes;
            let ub = l.ffn_up_exps.expert_bytes;
            let db = l.ffn_down_exps.expert_bytes;
            if let Some(bi) = buckets.iter().position(|b| {
                b.g_ty == gt && b.u_ty == ut && b.d_ty == dt && b.g_bytes == gb && b.u_bytes == ub && b.d_bytes == db
            }) {
                buckets[bi].layers.push(il);
                layer_bucket[il] = bi as u8;
            } else {
                let bi = buckets.len();
                let u_off = align16(gb);
                let d_off = u_off + align16(ub);
                let stride = align16(d_off + db);
                buckets.push(CacheBucket {
                    g_ty: gt,
                    u_ty: ut,
                    d_ty: dt,
                    g_bytes: gb,
                    u_bytes: ub,
                    d_bytes: db,
                    u_off,
                    d_off,
                    stride,
                    base_va: 0,
                    slots_per_slab: 0,
                    max_slots: 0,
                    slabs: Vec::new(),
                    slab_ranges: Vec::new(),
                    slots: Vec::new(),
                    in_use: 0,
                    clock_hand: 0,
                    layers: vec![il],
                });
                layer_bucket[il] = bi as u8;
            }
        }

        let free_mib = st.vram_free_mib();
        let eff_headroom = if st.is_shared_card() {
            headroom_mib.max(SHARED_CACHE_HEADROOM_MIB)
        } else {
            headroom_mib
        };
        let budget_bytes = free_mib.saturating_sub(eff_headroom) << 20;
        let solo_budget_bytes = if st.is_shared_card() {
            st.vram_solo_free_mib().saturating_sub(eff_headroom) << 20
        } else {
            budget_bytes
        };
        let mut total_slots = 0usize;
        let mut total_bytes = 0u64;
        let mut slot_counts = Vec::new();
        let mut phase = CacheBuildPhase::Prewarm {
            bi: 0,
            si: 0,
            eid: 0,
            li: 0,
            pending_sem: None,
        };

        if supported_layers > 0 && solo_budget_bytes >= (8 << 20) {
            let classes: Vec<PartClass> = buckets
                .iter()
                .map(|b| PartClass { parts: b.layers.len() * model.config.n_experts, part_bytes: b.stride })
                .collect();
            let solo_slot_counts = divide_parts(solo_budget_bytes, &classes);
            slot_counts = if budget_bytes >= (8 << 20) {
                divide_parts(budget_bytes, &classes)
            } else {
                vec![0; buckets.len()]
            };
            if st.is_shared_card() {
                for (bi, b) in buckets.iter_mut().enumerate() {
                    b.slots_per_slab = ((SHARED_SLAB_BYTES as usize) / b.stride).max(1);
                    b.max_slots = solo_slot_counts[bi];
                }
                phase = CacheBuildPhase::AllocShared {
                    bi: 0,
                    allocated: 0,
                    total_slots: 0,
                    total_bytes: 0,
                    waiting: false,
                    pending_chunk_slots: 0,
                    pending_slab_bytes: 0,
                };
            } else {
                let used: u64 = slot_counts.iter().zip(&buckets).map(|(&n, b)| n as u64 * b.stride as u64).sum();
                if used > 0 {
                    let slab_bytes = (used + (2 << 20) - 1) & !((2 << 20) - 1);
                    let actual_alloc = slab_bytes.min(free_mib << 20);
                    let (slab_va, _) = st.alloc_vram_mapped(actual_alloc, 2 << 20)?;
                    st.flush_tlb();
                    let mut cur_va = slab_va;
                    let limit_va = slab_va + actual_alloc;
                    for (bi, b) in buckets.iter_mut().enumerate() {
                        let fit = ((limit_va.saturating_sub(cur_va)) as usize) / b.stride;
                        let cnt = slot_counts[bi].min(fit);
                        b.base_va = cur_va;
                        b.slots_per_slab = cnt.max(1);
                        b.max_slots = cnt;
                        if cnt > 0 {
                            b.push_slab(cur_va, 0, 0, cnt);
                        }
                        b.slots = vec![
                            SlotEntry {
                                layer: u8::MAX,
                                eid: 0,
                                ready_sem: 0,
                                last_step: 0,
                            };
                            cnt
                        ];
                        b.in_use = cnt;
                        cur_va += (cnt as u64) * (b.stride as u64);
                        total_slots += cnt;
                    }
                    total_bytes = cur_va - slab_va;
                }
            }
        }

        let mut ram_gate_va = [0u64; MAX_LAYERS];
        let mut ram_up_va = [0u64; MAX_LAYERS];
        let mut ram_down_va = [0u64; MAX_LAYERS];
        let resolve = |slice: &[u8]| -> u64 {
            let p = slice.as_ptr() as u64;
            if arena_gpu_va != 0 && p >= arena_pa && p + (slice.len() as u64) <= arena_pa + arena_len {
                arena_gpu_va + (p - arena_pa)
            } else {
                0
            }
        };
        for il in 0..n_layers {
            let l = &model.layers[il];
            ram_gate_va[il] = resolve(l.ffn_gate_exps.data);
            ram_up_va[il] = resolve(l.ffn_up_exps.data);
            ram_down_va[il] = resolve(l.ffn_down_exps.data);
        }

        let cache = ExpertVramCache {
            buckets,
            layer_bucket,
            slot_of: [[INVALID_SLOT; MAX_EXPERTS]; MAX_LAYERS],
            freq: [[0u16; MAX_EXPERTS]; MAX_LAYERS],
            ram_gate_va,
            ram_up_va,
            ram_down_va,
            step: 1,
            stats: ExpertCacheStats {
                hits: 0,
                misses: 0,
                inflight_misses: 0,
                promotions: 0,
                total_slots,
                total_mib: total_bytes >> 20,
            },
            promote_min_freq: 2,
            max_promote_per_layer: 1,
            max_inflight_ce: 2,
            inflight_sems: [0u32; 8],
            inflight_len: 0,
            last_ce_sem: 0,
        };

        Ok(Self {
            cache: Some(cache),
            slot_counts,
            n_exp: model.config.n_experts.min(MAX_EXPERTS),
            init_copies: Vec::with_capacity(64),
            phase,
        })
    }

    /// True while awaiting an asynchronous shared-card `CardTake` for a cache slab.
    pub fn is_waiting_card_rpc(&self) -> bool {
        matches!(self.phase, CacheBuildPhase::AllocShared { waiting: true, .. })
    }

    /// Advances slab allocation or non-blocking CE pre-warming within `budget_ns`.
    /// Returns `Ok(Some(cache))` once all slots are resident and CE DMA has completed.
    pub fn step(
        &mut self,
        st: &mut ComputeState,
        model: &Qwen4ExpModel<'_>,
        budget_ns: u64,
    ) -> Result<Option<ExpertVramCache>, String> {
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
                    if bi >= cache.buckets.len() {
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
                    let b = &mut cache.buckets[bi];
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
                                b.slots = vec![
                                    SlotEntry {
                                        layer: u8::MAX,
                                        eid: 0,
                                        ready_sem: 0,
                                        last_step: 0,
                                    };
                                    allocated
                                ];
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
                            b.slots = vec![
                                SlotEntry {
                                    layer: u8::MAX,
                                    eid: 0,
                                    ready_sem: 0,
                                    last_step: 0,
                                };
                                allocated
                            ];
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
                                return Err(String::from("compute worker lost during q4_cache_warm"));
                            }
                            return Ok(None);
                        }
                        pending_sem = None;
                    }
                    let cache = self.cache.as_mut().expect("cache missing in Prewarm");
                    if bi >= cache.buckets.len() {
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
                    let n_slots = cache.buckets[bi].slots.len();
                    let n_lay = cache.buckets[bi].layers.len();
                    if n_slots == 0 || n_lay == 0 || si >= n_slots || eid >= self.n_exp {
                        bi += 1;
                        si = 0;
                        eid = 0;
                        li = 0;
                        self.phase = CacheBuildPhase::Prewarm { bi, si, eid, li, pending_sem: None };
                        continue;
                    }
                    let gb = cache.buckets[bi].g_bytes;
                    let ub = cache.buckets[bi].u_bytes;
                    let db = cache.buckets[bi].d_bytes;
                    let u_off = cache.buckets[bi].u_off;
                    let d_off = cache.buckets[bi].d_off;
                    let mut submitted_async = false;
                    while si < n_slots && eid < self.n_exp {
                        let il = cache.buckets[bi].layers[li];
                        let dst = cache.buckets[bi].slot_va(si);
                        let sg = cache.ram_gate_va[il];
                        let su = cache.ram_up_va[il];
                        let sd = cache.ram_down_va[il];
                        if sg != 0 && su != 0 && sd != 0 {
                            self.init_copies.push((dst, sg + (eid as u64) * (gb as u64), gb));
                            self.init_copies.push((dst + u_off as u64, su + (eid as u64) * (ub as u64), ub));
                            self.init_copies.push((dst + d_off as u64, sd + (eid as u64) * (db as u64), db));
                        } else {
                            let l = &model.layers[il];
                            st.upload_bytes_to_vram(dst, l.ffn_gate_exps.expert_slice(eid))?;
                            st.upload_bytes_to_vram(dst + u_off as u64, l.ffn_up_exps.expert_slice(eid))?;
                            st.upload_bytes_to_vram(dst + d_off as u64, l.ffn_down_exps.expert_slice(eid))?;
                        }
                        cache.buckets[bi].slots[si] = SlotEntry {
                            layer: il as u8,
                            eid: eid as u16,
                            ready_sem: 0,
                            last_step: 0,
                        };
                        cache.slot_of[il][eid] = si as i16;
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
                    self.phase = CacheBuildPhase::Prewarm { bi, si, eid, li, pending_sem };
                    if submitted_async || cpu::now_nanos() >= deadline {
                        return Ok(None);
                    }
                }
                CacheBuildPhase::WaitTail { sem } => {
                    if !st.poll_copy_sem(sem) {
                        if st.is_lost() {
                            return Err(String::from("compute worker lost during q4_cache_warm_tail"));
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

    fn log_summary(&self) {
        if let Some(cache) = self.cache.as_ref() {
            for (bi, b) in cache.buckets.iter().enumerate() {
                kprintln!(
                    "[q4-cache] bucket[{bi}] {:?}/{:?}/{:?}: {} layers, {} slots ({} MiB, {} KiB/exp)",
                    b.g_ty,
                    b.u_ty,
                    b.d_ty,
                    b.layers.len(),
                    b.slots.len(),
                    ((b.slots.len() as u64) * (b.stride as u64)) >> 20,
                    b.stride >> 10
                );
            }
        }
    }
}

impl ExpertVramCache {
    #[inline]
    pub fn begin_step(&mut self) {
        self.step = self.step.wrapping_add(1).max(1);
        if (self.step & 0xFF) == 0 {
            // TinyLFU periodic frequency halving keeps cache nimble on topic/domain switches.
            for row in &mut self.freq {
                for f in row.iter_mut() {
                    *f >>= 1;
                }
            }
        }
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
        let f = &mut self.freq[layer][eid];
        *f = f.saturating_add(hit_weight.max(1));
        let bi = self.layer_bucket[layer];
        if bi == u8::MAX {
            self.stats.misses += 1;
            return None;
        }
        let si = self.slot_of[layer][eid];
        if si < 0 {
            self.stats.misses += 1;
            return None;
        }
        let b = &mut self.buckets[bi as usize];
        let ent = &mut b.slots[si as usize];
        if ent.ready_sem != 0 {
            if st.poll_copy_sem(ent.ready_sem) {
                ent.ready_sem = 0;
            } else {
                self.stats.misses += 1;
                self.stats.inflight_misses += 1;
                return None;
            }
        }
        ent.last_step = self.step;
        self.stats.hits += 1;
        let base = b.slot_va(si as usize);
        Some((base, base + b.u_off as u64, base + b.d_off as u64))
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
        let bi = self.layer_bucket[layer];
        if bi == u8::MAX || self.max_promote_per_layer == 0 || miss_eids.is_empty() {
            return;
        }
        let sg = self.ram_gate_va[layer];
        let su = self.ram_up_va[layer];
        let sd = self.ram_down_va[layer];
        if sg == 0 || su == 0 || sd == 0 {
            return;
        }
        let n_slots = self.buckets[bi as usize].in_use;
        if n_slots == 0 {
            return;
        }
        let cur_step = self.step;
        // Prune finished async CE promotion batches so copy_ch stays shallow (< 0.3 ms tail).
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
        let n_cand = miss_eids.len().min(64);
        let mut order = [0usize; 64];
        order[..n_cand].copy_from_slice(&miss_eids[..n_cand]);
        for i in 0..n_cand.min(cold_cap) {
            let mut best = i;
            let mut bf = self.freq[layer][order[i]];
            for j in (i + 1)..n_cand {
                let fj = self.freq[layer][order[j]];
                if fj > bf {
                    bf = fj;
                    best = j;
                }
            }
            order.swap(i, best);
        }
        let mut promoted = 0usize;
        let mut warm_promoted = 0usize;
        for &eid in &order[..n_cand] {
            if promoted >= cold_cap || self.inflight_len >= max_if_cold {
                break;
            }
            if self.slot_of[layer][eid] >= 0 {
                continue; // already in-flight
            }
            let cand_f = self.freq[layer][eid];
            // Pick lowest-frequency victim from a bounded 16-slot clock probe (O(1)!).
            let b = &mut self.buckets[bi as usize];
            let probe = n_slots.min(16);
            let mut best_si: Option<usize> = None;
            let mut best_f = u16::MAX;
            let mut hand = b.clock_hand;
            for _ in 0..probe {
                let ent = &mut b.slots[hand];
                if ent.ready_sem != 0 && st.poll_copy_sem(ent.ready_sem) {
                    ent.ready_sem = 0;
                }
                if ent.ready_sem == 0 && ent.last_step != cur_step {
                    let vf = if ent.layer == u8::MAX {
                        0
                    } else {
                        self.freq[ent.layer as usize][ent.eid as usize]
                    };
                    if vf < best_f {
                        best_f = vf;
                        best_si = Some(hand);
                        if vf == 0 {
                            hand = (hand + 1) % n_slots;
                            break;
                        }
                    }
                }
                hand = (hand + 1) % n_slots;
            }
            b.clock_hand = hand;
            let Some(vsi) = best_si else { continue };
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
                self.slot_of[old.layer as usize][old.eid as usize] = INVALID_SLOT;
            }
            let dst = b.slot_va(vsi);
            let gb = b.g_bytes;
            let ub = b.u_bytes;
            let db = b.d_bytes;
            let copies = [
                (dst, sg + (eid as u64) * (gb as u64), gb),
                (dst + b.u_off as u64, su + (eid as u64) * (ub as u64), ub),
                (dst + b.d_off as u64, sd + (eid as u64) * (db as u64), db),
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
            b.slots[vsi] = SlotEntry {
                layer: layer as u8,
                eid: eid as u16,
                ready_sem: sem,
                last_step: cur_step,
            };
            self.slot_of[layer][eid] = vsi as i16;
            self.stats.promotions += 1;
            promoted += 1;
            if !is_cold_victim {
                warm_promoted += 1;
            }
        }
    }

    pub fn flush_pending(&mut self, st: &mut ComputeState) {
        if self.last_ce_sem != 0 {
            let _ = st.wait_copy_sem(self.last_ce_sem, 2000, "q4_cache_flush");
            for b in &mut self.buckets {
                for ent in &mut b.slots {
                    ent.ready_sem = 0;
                }
            }
            self.last_ce_sem = 0;
            self.inflight_len = 0;
        }
    }

    /// Limits active expert-cache memory (`CacheLimit::MaxMib(0)` evicts all cached slots,
    /// `CacheLimit::All` uses all allocated slots). On shared-card mode, call
    /// [`Self::set_limit_reclaim`] to also return unused 256 MiB slabs via `CardGive` after
    /// copy and compute fences complete.
    pub fn set_limit(&mut self, limit: CacheLimit) {
        let classes: Vec<PartClass> =
            self.buckets.iter().map(|b| PartClass { parts: b.slots.len(), part_bytes: b.stride }).collect();
        let counts = match limit {
            CacheLimit::All => classes.iter().map(|class| class.parts).collect(),
            CacheLimit::MaxMib(0) => vec![0; classes.len()],
            CacheLimit::MaxMib(mib) => divide_parts(mib.saturating_mul(1 << 20), &classes),
        };
        let mut bytes = 0u64;
        for (b, count) in self.buckets.iter_mut().zip(counts) {
            bytes += count as u64 * b.stride as u64;
            for ent in &mut b.slots[count.min(b.in_use)..] {
                if ent.layer != u8::MAX {
                    self.slot_of[ent.layer as usize][ent.eid as usize] = INVALID_SLOT;
                    // A copy into the slot can still run. The next expert waits for it.
                    ent.layer = u8::MAX;
                }
            }
            if count < b.in_use {
                b.clock_hand = 0;
            }
            b.in_use = count;
        }
        self.stats.total_slots = self.buckets.iter().map(|b| b.in_use).sum();
        self.stats.total_mib = bytes >> 20;
    }

    /// Adjusts the expert cache limit and, on a shared card, drains copy & compute fences before
    /// returning unused trailing slabs via `CardGive` (or re-acquiring slabs when growing back).
    pub fn set_limit_reclaim(&mut self, st: &mut ComputeState, limit: CacheLimit) {
        if !st.is_shared_card() {
            self.set_limit(limit);
            return;
        }
        let classes: Vec<PartClass> = self
            .buckets
            .iter()
            .map(|b| PartClass { parts: b.max_slots, part_bytes: b.stride })
            .collect();
        let target_counts = match limit {
            CacheLimit::All => classes.iter().map(|class| class.parts).collect(),
            CacheLimit::MaxMib(0) => vec![0; classes.len()],
            CacheLimit::MaxMib(mib) => divide_parts(mib.saturating_mul(1 << 20), &classes),
        };
        // First evict any slots beyond the new target count so no future lookup touches them.
        let mut need_reclaim = false;
        for (b, &want) in self.buckets.iter_mut().zip(&target_counts) {
            let keep = want.min(b.slots.len());
            for ent in &mut b.slots[keep.min(b.in_use)..] {
                if ent.layer != u8::MAX {
                    self.slot_of[ent.layer as usize][ent.eid as usize] = INVALID_SLOT;
                    ent.layer = u8::MAX;
                }
            }
            if keep < b.in_use {
                b.clock_hand = 0;
            }
            b.in_use = keep;
            if b.slabs.iter().any(|s| s.slot_start >= keep) {
                need_reclaim = true;
            }
        }
        if need_reclaim {
            // Wait for every copy and compute fence BEFORE returning VRAM slabs to the worker!
            self.flush_pending(st);
            if let Err(err) = st.drain_idle(2_000) {
                kprintln!("[q4-cache] drain before reclaim failed ({err}); holding slabs until teardown");
                let bytes: u64 = self.buckets.iter().map(|b| (b.in_use as u64) * (b.stride as u64)).sum();
                self.stats.total_slots = self.buckets.iter().map(|b| b.in_use).sum();
                self.stats.total_mib = bytes >> 20;
                return;
            }
            'reclaim: for b in &mut self.buckets {
                while let Some(last) = b.slabs.last().copied() {
                    if last.slot_start < b.in_use {
                        break;
                    }
                    if let Err(err) = st.give_vram_slab(last.card_id) {
                        kprintln!("[q4-cache] CardGive slab {} failed ({err}); holding remaining slabs", last.card_id);
                        break 'reclaim;
                    }
                    let _ = b.pop_slab();
                    b.slots.truncate(last.slot_start);
                }
            }
        }
        // Grow back slabs via CardTake if the limit rose above currently allocated slots.
        for (b, &want) in self.buckets.iter_mut().zip(&target_counts) {
            let per_slab = b.slots_per_slab.max(1);
            while b.slots.len() < want {
                let start = b.slots.len();
                let chunk_slots = (want - start).min(per_slab);
                let raw_bytes = (chunk_slots as u64) * (b.stride as u64);
                let slab_bytes = (raw_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                let Ok((va, card_id)) = st.alloc_vram_slab(slab_bytes, 2 << 20) else {
                    break;
                };
                b.push_slab(va, card_id, start, chunk_slots);
                b.slots.resize(
                    start + chunk_slots,
                    SlotEntry {
                        layer: u8::MAX,
                        eid: 0,
                        ready_sem: 0,
                        last_step: 0,
                    },
                );
            }
            b.in_use = want.min(b.slots.len());
        }
        let bytes: u64 = self.buckets.iter().map(|b| (b.in_use as u64) * (b.stride as u64)).sum();
        self.stats.total_slots = self.buckets.iter().map(|b| b.in_use).sum();
        self.stats.total_mib = bytes >> 20;
    }

    pub fn set_tuning(&mut self, min_freq: u16, max_promote: usize, max_inflight: usize) {
        self.promote_min_freq = min_freq.max(1);
        self.max_promote_per_layer = max_promote.min(8);
        self.max_inflight_ce = max_inflight.clamp(1, self.inflight_sems.len());
    }
}
