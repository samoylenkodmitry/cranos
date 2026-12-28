//! Zero-hash-table per-expert LFU-LRU VRAM slot cache across all 40 Qwen4-35B-A3B layers.
//!
//! Groups layers by `(gate_ty, up_ty, down_ty)` into contiguous zero-waste buckets inside
//! 2 MiB-aligned VRAM slabs. Supports native zero-repack `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, and
//! raw `Q8_0` routed experts. Cold experts promote asynchronously over `TURING_DMA_COPY_A (0xC5B5)`
//! straight from the read-only mapped RAM Model Arena with zero CPU `memcpy` and zero stalls.
//!
//! All bucket/slab/slot eviction, shrink, and regrowth state lives in
//! [`cranos_runtime::expert_cache::ExpertCacheDirectory`] so host integration tests verify the
//! exact production code path.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_llm::{GgmlType, Qwen4ExpModel};
use cranos_runtime::expert_cache::{
    CacheBucketState, CacheLookup, CacheSlotEntry, ExpertCacheDirectory, ExpertCacheResizePlan,
    ExpertResizeAction, ExpertSlabBackend, INVALID_CACHE_SLOT, MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS,
    SHARED_CACHE_SLAB_BYTES,
};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    InlineCopyVec, select_expert_clock_victim,
};
use cranos_runtime::nvgpu_host_hotpath::select_top_missed_experts_by_freq;
use cranos_runtime::vram_layout::{CacheLimit, PartClass, SHARED_CACHE_HEADROOM_MIB, divide_parts};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;

pub const MAX_LAYERS: usize = MAX_CACHE_LAYERS;
pub const MAX_EXPERTS: usize = MAX_CACHE_EXPERTS;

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
struct BucketQuantMeta {
    g_ty: GgmlType,
    u_ty: GgmlType,
    d_ty: GgmlType,
    g_bytes: usize,
    u_bytes: usize,
    d_bytes: usize,
    u_off: usize,
    d_off: usize,
}

impl BucketQuantMeta {
    const EMPTY: Self = Self {
        g_ty: GgmlType::F32,
        u_ty: GgmlType::F32,
        d_ty: GgmlType::F32,
        g_bytes: 0,
        u_bytes: 0,
        d_bytes: 0,
        u_off: 0,
        d_off: 0,
    };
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
    dir: ExpertCacheDirectory,
    meta: InlineCopyVec<BucketQuantMeta, MAX_LAYERS>,
    ram_gate_va: [u64; MAX_LAYERS],
    ram_up_va: [u64; MAX_LAYERS],
    ram_down_va: [u64; MAX_LAYERS],
    pub stats: ExpertCacheStats,
    pub promote_min_freq: u16,
    pub max_promote_per_layer: usize,
    pub max_inflight_ce: usize,
    inflight_sems: [u32; 8],
    inflight_len: usize,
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
    Prewarm {
        bi: usize,
        si: usize,
        eid: usize,
        li: usize,
        pending_sem: Option<u32>,
    },
    WaitTail {
        sem: u32,
    },
    Done,
}

/// Incremental builder for [`ExpertVramCache`]: allocates shared-card slabs one step at a time
/// and pre-warms cached expert slots with non-blocking async Copy Engine DMA batches.
pub struct ExpertCacheBuildJob {
    cache: Option<Box<ExpertVramCache>>,
    slot_counts: Vec<usize>,
    n_exp: usize,
    init_copies: InlineCopyVec<(u64, u64, usize), 51>,
    phase: CacheBuildPhase,
}

impl ExpertCacheBuildJob {
    #[inline(never)]
    pub fn start(
        st: &mut ComputeState,
        model: &Qwen4ExpModel<'_>,
        headroom_mib: u64,
        arena_pa: u64,
        arena_len: u64,
        arena_gpu_va: u64,
    ) -> Result<Box<Self>, String> {
        let n_layers = model.layers.len().min(MAX_LAYERS);
        let mut layer_bucket = [u8::MAX; MAX_LAYERS];
        let mut buckets: Vec<CacheBucketState> = Vec::with_capacity(4);
        let mut meta: InlineCopyVec<BucketQuantMeta, MAX_LAYERS> =
            InlineCopyVec::new_with(BucketQuantMeta::EMPTY);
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
            if let Some(bi) = meta.iter().position(|m| {
                m.g_ty == gt
                    && m.u_ty == ut
                    && m.d_ty == dt
                    && m.g_bytes == gb
                    && m.u_bytes == ub
                    && m.d_bytes == db
            }) {
                buckets[bi].layers.push(il);
                layer_bucket[il] = bi as u8;
            } else {
                let bi = buckets.len();
                let u_off = align16(gb);
                let d_off = u_off + align16(ub);
                let stride = align16(d_off + db);
                meta.push(BucketQuantMeta {
                    g_ty: gt,
                    u_ty: ut,
                    d_ty: dt,
                    g_bytes: gb,
                    u_bytes: ub,
                    d_bytes: db,
                    u_off,
                    d_off,
                });
                let mut layers_vec = Vec::with_capacity(n_layers.saturating_sub(il));
                layers_vec.push(il);
                buckets.push(CacheBucketState::new(stride, layers_vec));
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
            let mut stack_classes = [PartClass {
                parts: 0,
                part_bytes: 0,
            }; 16];
            let heap_classes: Vec<PartClass>;
            let classes: &[PartClass] = if buckets.len() <= stack_classes.len() {
                for (dst, b) in stack_classes.iter_mut().zip(&buckets) {
                    *dst = PartClass {
                        parts: b.layers.len() * model.config.n_experts,
                        part_bytes: b.stride,
                    };
                }
                &stack_classes[..buckets.len()]
            } else {
                let mut built = Vec::with_capacity(buckets.len());
                for b in &buckets {
                    built.push(PartClass {
                        parts: b.layers.len() * model.config.n_experts,
                        part_bytes: b.stride,
                    });
                }
                heap_classes = built;
                &heap_classes
            };
            let solo_slot_counts = divide_parts(solo_budget_bytes, classes);
            slot_counts = if budget_bytes >= (8 << 20) {
                divide_parts(budget_bytes, classes)
            } else {
                vec![0; buckets.len()]
            };
            if st.is_shared_card() {
                for (bi, b) in buckets.iter_mut().enumerate() {
                    b.slots_per_slab = ((SHARED_CACHE_SLAB_BYTES as usize) / b.stride).max(1);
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
                let used: u64 = slot_counts
                    .iter()
                    .zip(&buckets)
                    .map(|(&n, b)| n as u64 * b.stride as u64)
                    .sum();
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
                        b.slots = vec![CacheSlotEntry::EMPTY; cnt];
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
            if arena_gpu_va != 0
                && p >= arena_pa
                && p + (slice.len() as u64) <= arena_pa + arena_len
            {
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
            dir: ExpertCacheDirectory::new(buckets, layer_bucket),
            meta,
            ram_gate_va,
            ram_up_va,
            ram_down_va,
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

        Ok(Box::new(Self {
            cache: Some(Box::new(cache)),
            slot_counts,
            n_exp: model.config.n_experts.min(MAX_EXPERTS),
            init_copies: InlineCopyVec::new_with((0, 0, 0)),
            phase,
        }))
    }

    /// True while awaiting an asynchronous shared-card `CardTake` for a cache slab.
    pub fn is_waiting_card_rpc(&self) -> bool {
        matches!(
            self.phase,
            CacheBuildPhase::AllocShared { waiting: true, .. }
        )
    }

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

    fn log_summary(&self) {
        if let Some(cache) = self.cache.as_ref() {
            for (bi, (b, m)) in cache
                .dir
                .buckets
                .iter()
                .zip(cache.meta.as_slice())
                .enumerate()
            {
                kprintln!(
                    "[q4-cache] bucket[{bi}] {:?}/{:?}/{:?}: {} layers, {} slots ({} MiB, {} KiB/exp)",
                    m.g_ty,
                    m.u_ty,
                    m.d_ty,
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

    pub fn set_tuning(&mut self, min_freq: u16, max_promote: usize, max_inflight: usize) {
        self.promote_min_freq = min_freq.max(1);
        self.max_promote_per_layer = max_promote.min(8);
        self.max_inflight_ce = max_inflight.clamp(1, self.inflight_sems.len());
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
