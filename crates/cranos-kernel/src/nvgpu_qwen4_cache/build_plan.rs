use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_llm::Qwen4ExpModel;
use cranos_runtime::expert_cache::{
    CacheBucketState, CacheSlotEntry, ExpertCacheDirectory, SHARED_CACHE_SLAB_BYTES,
};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineCopyVec;
use cranos_runtime::vram_layout::{PartClass, SHARED_CACHE_HEADROOM_MIB, divide_parts};

use crate::kprintln;
use crate::nvgpu_exec::ComputeState;

use super::state::{
    BucketQuantMeta, ExpertCacheStats, ExpertVramCache, MAX_EXPERTS, MAX_LAYERS, align16,
    is_gpu_expert_ty,
};

pub(super) enum CacheBuildPhase {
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
    pub(super) cache: Option<Box<ExpertVramCache>>,
    pub(super) slot_counts: Vec<usize>,
    pub(super) n_exp: usize,
    pub(super) init_copies: InlineCopyVec<(u64, u64, usize), 51>,
    pub(super) phase: CacheBuildPhase,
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

    pub(super) fn log_summary(&self) {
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
