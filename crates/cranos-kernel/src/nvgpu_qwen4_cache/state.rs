use cranos_llm::GgmlType;
use cranos_runtime::expert_cache::{ExpertCacheDirectory, MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineCopyVec;

pub(super) const MAX_LAYERS: usize = MAX_CACHE_LAYERS;
pub(super) const MAX_EXPERTS: usize = MAX_CACHE_EXPERTS;

#[inline]
pub(super) fn is_gpu_expert_ty(ty: GgmlType) -> bool {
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
pub(super) fn align16(v: usize) -> usize {
    (v + 15) & !15
}

#[derive(Clone, Copy)]
pub(super) struct BucketQuantMeta {
    pub(super) g_ty: GgmlType,
    pub(super) u_ty: GgmlType,
    pub(super) d_ty: GgmlType,
    pub(super) g_bytes: usize,
    pub(super) u_bytes: usize,
    pub(super) d_bytes: usize,
    pub(super) u_off: usize,
    pub(super) d_off: usize,
}

impl BucketQuantMeta {
    pub(super) const EMPTY: Self = Self {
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
    pub(super) dir: ExpertCacheDirectory,
    pub(super) meta: InlineCopyVec<BucketQuantMeta, MAX_LAYERS>,
    pub(super) ram_gate_va: [u64; MAX_LAYERS],
    pub(super) ram_up_va: [u64; MAX_LAYERS],
    pub(super) ram_down_va: [u64; MAX_LAYERS],
    pub stats: ExpertCacheStats,
    pub promote_min_freq: u16,
    pub max_promote_per_layer: usize,
    pub max_inflight_ce: usize,
    pub(super) inflight_sems: [u32; 8],
    pub(super) inflight_len: usize,
    pub last_ce_sem: u32,
}
