#![forbid(unsafe_code)]
//! Resolution-sized non-overlapping GPU VRAM layout and free-list persistent UI surface pool.
//!
//! Computes one single non-overlapping physical VRAM map from live scanout geometry BEFORE
//! GPU page tables (`PT_VRAM_BASE`) or the main GDDR6 compute/LLM arena are placed:
//!
//! ```text
//!   [0 .. gop_end)                UEFI GOP scanout (fb_off + pitch * rows, aligned up)
//!   [gop_scratch_base .. end)     Transient per-frame UI scratch (safe for reset_gop_scratch)
//!   [ui_pool_base .. end)         Persistent free-list UI textures & swapchain slots
//!   [pt_vram_base .. end)         GPU MMU page tables (32 MiB)
//!   [vram_alloc_base .. limit)    Main GDDR6 compute / LLM arena
//! ```
//!
//! Persistent window textures live strictly inside `ui_pool`, never inside `gop_scratch`,
//! and allocations are retired only after both the last GPU submission fence completes and
//! every capture reader pin on that slot is released.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};

static NEXT_POOL_GEN: AtomicU64 = AtomicU64::new(1);

/// Default alignment granularity for top-level VRAM regions (2 MiB huge-page boundary).
pub const VRAM_REGION_ALIGN: u64 = 2 << 20;
/// Minimum GPU page-table pool size (32 MiB = 8,192 4 KiB PT pages).
pub const DEFAULT_PT_VRAM_BYTES: u64 = 32 << 20;
/// Turing pitch-linear surface row alignment (256 bytes).
pub const TURING_PITCH_ALIGN: u64 = 256;
/// Turing block-linear (`kind=0x06`, `ZF32` / `GENERIC_MEMORY`) GOB row stride alignment (64 bytes).
pub const TURING_BL_ROW_ALIGN: u64 = 64;
/// Turing block-linear GOB height alignment (8 scanlines).
pub const TURING_BL_HEIGHT_ALIGN: u32 = 8;
/// Minimum 4 KiB page alignment for block-linear / mapped VRAM slices.
pub const VRAM_PAGE_ALIGN: u64 = 4096;
/// Fallback GPU VRAM total used when a shared card's BAR0 VRAM range cannot be queried.
pub const SHARED_LLM_FALLBACK_TOTAL_MIB: u64 = 8192;
/// Minimum shared-card LLM budget floor (clamped to total card VRAM on smaller GPUs).
pub const SHARED_LLM_MIN_BUDGET_MIB: u64 = 1024;
/// VRAM reserved for `nvidia.ko`, GOP scanout, and the GPU service when zero Venus apps run.
pub const SHARED_LLM_SOLO_RESERVE_MIB: u64 = 1280;
/// VRAM reserved for `nvidia.ko` + one active Venus graphics app.
pub const SHARED_LLM_ONE_CLIENT_RESERVE_MIB: u64 = 2560;
/// VRAM reserved for `nvidia.ko` + two or more simultaneous Venus graphics apps.
pub const SHARED_LLM_MULTI_CLIENT_RESERVE_MIB: u64 = 3072;
/// Safety headroom kept free inside the shared LLM budget below the expert cache ceiling.
pub const SHARED_CACHE_HEADROOM_MIB: u64 = 256;
/// Maximum simultaneous displays accounted for in [`responsive_ui_vram_budget`].
pub const MAX_UI_BUDGET_DISPLAYS: u32 = 8;
/// Base non-page-table driver/channel/QMD runtime overhead in bytes (32 MiB).
pub const DRIVER_RUNTIME_OVERHEAD_BYTES: u64 = 32 << 20;
/// Default interactive GPU inference chunk deadline when the compositor has active UI frames
/// (`8,000 us` = 8 ms, leaving >8 ms headroom inside a 16.6 ms / 60 Hz frame).
pub const ACTIVE_COMPOSITOR_DEADLINE_US: u64 = 8_000;
/// Default batch deadline when the desktop compositor is idle (`32,000 us` = 32 ms).
pub const IDLE_COMPOSITOR_DEADLINE_US: u64 = 32_000;
/// Conservative cold-start per-token estimate used before the first measured GPU chunk arrives
/// (`4,000 us` = 4 ms/token -> 2 tokens inside an 8 ms active-compositor deadline).
pub const DEFAULT_COLD_TOKEN_US: u64 = 4_000;
/// Maximum tokens dispatched on the very first unmeasured hybrid MoE prefill chunk before live
/// per-token timing is measured, preventing cold-cache CPU MoE stalls on Core 0.
pub const COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS: usize = 2;

/// Explicit expert-cache VRAM limit (`MaxMib(0)` evicts all slots rather than meaning unlimited).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLimit {
    /// Use all allocated expert-cache slots up to `max_slots`.
    All,
    /// Cap active expert-cache memory at most `mib` MiB (`0` evicts every cached slot).
    MaxMib(u64),
}

impl CacheLimit {
    /// Converts a config value where `0` means no manual cap (`All`) and `n > 0` means `MaxMib(n)`.
    #[inline]
    pub const fn from_config_mib(mib: u64) -> Self {
        if mib == 0 {
            Self::All
        } else {
            Self::MaxMib(mib)
        }
    }
}

/// Computes the dynamic LLM VRAM budget in MiB for the shared GPU-service compute worker.
/// Expands when zero Venus clients are open so solo 35B keeps ~1.8 GiB more expert cache, and
/// scales down smoothly as Venus clients open so apps keep dedicated GDDR6 headroom.
#[inline]
pub const fn shared_llm_budget_mib(total_vram_mib: u64, active_venus_clients: usize) -> u64 {
    let total = if total_vram_mib == 0 {
        SHARED_LLM_FALLBACK_TOTAL_MIB
    } else {
        total_vram_mib
    };
    let reserve = match active_venus_clients {
        0 => SHARED_LLM_SOLO_RESERVE_MIB,
        1 => SHARED_LLM_ONE_CLIENT_RESERVE_MIB,
        _ => SHARED_LLM_MULTI_CLIENT_RESERVE_MIB,
    };
    let floor = if total < SHARED_LLM_MIN_BUDGET_MIB {
        total
    } else {
        SHARED_LLM_MIN_BUDGET_MIB
    };
    let avail = total.saturating_sub(reserve);
    if avail < floor { floor } else { avail }
}

/// Computes the shared-card expert-cache cap in MiB from the live GPU VRAM total, active Venus
/// client count, fixed model VRAM (`base_vram_mib`), headroom, and optional stricter manual cap.
#[inline]
pub const fn shared_cache_limit_mib(
    total_vram_mib: u64,
    active_venus_clients: usize,
    base_vram_mib: u64,
    headroom_mib: u64,
    manual_cap_mib: Option<u64>,
) -> u64 {
    let budget = shared_llm_budget_mib(total_vram_mib, active_venus_clients);
    let dynamic_mib = budget.saturating_sub(base_vram_mib.saturating_add(headroom_mib));
    match manual_cap_mib {
        Some(cap) if cap < dynamic_mib => cap,
        _ => dynamic_mib,
    }
}

/// Contiguous VRAM slab backing `slot_start..slot_start + slot_count` of an expert cache bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabRange {
    pub va: u64,
    pub slot_start: usize,
    pub slot_count: usize,
}

/// Resolves the GPU virtual address of `slot_index` across variable-sized slabs so growing or
/// shrinking partial 256 MiB slabs can never address past the end of an earlier slab.
#[inline]
pub fn resolve_slab_slot_va(slabs: &[SlabRange], stride: usize, slot_index: usize) -> Option<u64> {
    if let [only] = slabs {
        return (slot_index >= only.slot_start
            && slot_index < only.slot_start.saturating_add(only.slot_count))
        .then(|| only.va + ((slot_index - only.slot_start) as u64) * (stride as u64));
    }
    for slab in slabs {
        let end = slab.slot_start.saturating_add(slab.slot_count);
        if slot_index >= slab.slot_start && slot_index < end {
            return Some(slab.va + ((slot_index - slab.slot_start) as u64) * (stride as u64));
        }
    }
    None
}

/// Overflow-safe power-of-two upward alignment.
#[inline]
pub const fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    let mask = align - 1;
    let bumped = match value.checked_add(mask) {
        Some(v) => v,
        None => return None,
    };
    Some(bumped & !mask)
}

#[inline]
const fn align_up_saturating(value: u64, align: u64) -> u64 {
    match align_up_checked(value, align) {
        Some(v) => v,
        None => !(align - 1),
    }
}

#[inline]
const fn align_down_pow2(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

#[inline]
const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

#[inline]
const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

/// Resolution-, display-count-, and GPU-tier-scaled VRAM budget partition replacing the legacy
/// fixed `8.09 MiB` spare GOP slice.
///
/// Guarantees:
/// - `ui_reserve_bytes == scanout_bytes + scratch_bytes + window_pool_bytes`
/// - `ui_reserve_bytes + runtime_overhead_bytes + model_budget_bytes == total_vram_bytes`
/// - `kv_budget_bytes <= model_budget_bytes` (never underflows or overcommits UI VRAM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiVramBudget {
    pub total_vram_bytes: u64,
    pub scanout_width: u32,
    pub scanout_height: u32,
    pub display_count: u32,
    pub active_venus_clients: usize,
    pub buffers_per_display: u32,
    /// Double- or triple-buffered 32-bit scanout surfaces across all active displays.
    pub scanout_bytes: u64,
    /// Compositor frosted-backdrop blur and per-frame staging scratch.
    pub scratch_bytes: u64,
    /// Persistent window texture, glyph atlas, and compositor import headroom.
    pub window_pool_bytes: u64,
    /// Total UI VRAM reserve (`scanout_bytes + scratch_bytes + window_pool_bytes`).
    pub ui_reserve_bytes: u64,
    /// GPU MMU page tables, driver/channel runtime overhead, and active Venus client reserve.
    pub runtime_overhead_bytes: u64,
    /// Remaining VRAM available for LLM model weights, activations, and KV/expert caches.
    pub model_budget_bytes: u64,
    /// Default KV-cache VRAM ceiling derived strictly from `model_budget_bytes`.
    pub kv_budget_bytes: u64,
}

impl UiVramBudget {
    /// Total UI reserve in MiB.
    #[inline]
    pub const fn ui_reserve_mib(&self) -> u64 {
        self.ui_reserve_bytes >> 20
    }

    /// Remaining model/KV VRAM budget in MiB.
    #[inline]
    pub const fn model_budget_mib(&self) -> u64 {
        self.model_budget_bytes >> 20
    }

    /// Default KV-cache VRAM budget in MiB.
    #[inline]
    pub const fn kv_budget_mib(&self) -> u64 {
        self.kv_budget_bytes >> 20
    }

    /// Exact remaining KV-cache VRAM budget in bytes after accounting for fixed `model_weights_bytes`
    /// and `activation_bytes`, without ever encroaching on `ui_reserve_bytes`.
    #[inline]
    pub const fn remaining_kv_budget_bytes(
        &self,
        model_weights_bytes: u64,
        activation_bytes: u64,
    ) -> u64 {
        self.model_budget_bytes
            .saturating_sub(model_weights_bytes.saturating_add(activation_bytes))
    }

    /// Persistent UI surface pool floor derived from this budget (excluding the primary live GOP
    /// scanout frame and transient `gop_scratch` region that [`VramLayout::compute`] reserves
    /// separately).
    #[inline]
    pub const fn ui_pool_min_bytes(&self) -> u64 {
        let one_frame =
            match TextureFootprint::compute(self.scanout_width, self.scanout_height, 4, false) {
                Some(fp) => align_up_saturating(fp.pitch_size, VRAM_REGION_ALIGN),
                None => VRAM_REGION_ALIGN,
            };
        let rest = self
            .ui_reserve_bytes
            .saturating_sub(one_frame.saturating_add(self.scratch_bytes));
        let floor = min_u64(16 << 20, self.ui_reserve_bytes);
        max_u64(rest, floor)
    }

    /// Computes a dynamic Vulkan UI slab size inside the scanout-sized persistent UI VRAM pool
    /// (replacing the legacy fixed `4 MiB` / `8.09 MiB GOP_VRAM_RESERVE` slice).
    ///
    /// Scales from `4 MiB` on constrained pools up to `16 MiB` on large pools while staying
    /// within half of the available persistent UI VRAM pool (rounded to 2 MiB boundaries).
    #[inline]
    pub const fn vulkan_slab_bytes(&self, available_pool_bytes: u64) -> u64 {
        let floor = 4u64 << 20;
        let cap = 16u64 << 20;
        let target = if self.window_pool_bytes >= (64 << 20) {
            cap
        } else if self.window_pool_bytes >= (32 << 20) {
            8u64 << 20
        } else {
            floor
        };
        if available_pool_bytes == 0 {
            return target;
        }
        let half_avail = align_down_pow2(available_pool_bytes / 2, VRAM_REGION_ALIGN);
        let bounded = min_u64(target, half_avail);
        if bounded < floor {
            min_u64(
                floor,
                align_down_pow2(available_pool_bytes, VRAM_PAGE_ALIGN),
            )
        } else {
            bounded
        }
    }
}

/// Errors returned by [`plan_remainder_kv_cache`] when model weights or minimum KV context cannot
/// fit inside the remaining model VRAM budget without encroaching on the responsive UI reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvBudgetError {
    /// Zero token stride, zero requested context, or arithmetic overflow in request parameters.
    InvalidParameters,
    /// Model weights + runtime scratch + headroom already exceed usable model VRAM.
    WeightsExceedModelBudget,
    /// Remaining VRAM after weights/scratch cannot hold `min_seq` tokens of KV cache.
    InsufficientKvRemainder,
}

/// Parameters describing one model's VRAM footprint for remainder-based KV-cache sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheSizingRequest {
    /// Active scanout-derived UI/model VRAM budget.
    pub budget: UiVramBudget,
    /// Currently free physical VRAM reported by the GPU allocator (`0` defaults to `budget.model_budget_bytes`).
    pub live_free_vram_bytes: u64,
    /// Model weight slab size in bytes.
    pub weights_bytes: u64,
    /// Model runtime state & activation scratch in bytes.
    pub runtime_scratch_bytes: u64,
    /// Extra safety headroom in bytes kept free above weights + KV.
    pub headroom_bytes: u64,
    /// KV-cache bytes consumed per token across all attention layers.
    pub kv_bytes_per_token: u64,
    /// Optional auxiliary index-pool bytes per `align_tokens` group (e.g., Qwen4 sparse pools).
    pub pool_bytes_per_group: u64,
    /// Fixed per-layer alignment padding overhead in bytes.
    pub layer_align_overhead_bytes: u64,
    /// Requested maximum context length in tokens.
    pub requested_max_seq: usize,
    /// Minimum acceptable context length in tokens.
    pub min_seq: usize,
    /// Token alignment granularity (`1` for arbitrary, `64` or `kpool` for aligned caches).
    pub align_tokens: usize,
}

/// Deterministic KV-cache plan sized strictly from the remainder after reserving responsive UI VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCachePlan {
    /// Effective maximum sequence length in tokens that fits inside the remainder.
    pub effective_max_seq: usize,
    /// Original requested sequence length in tokens.
    pub requested_max_seq: usize,
    /// Total KV-cache VRAM bytes required for `effective_max_seq`.
    pub kv_bytes: u64,
    /// Total remaining VRAM bytes available for KV after weights + scratch + headroom.
    pub remainder_bytes: u64,
    /// Usable LLM VRAM ceiling (`min(budget.model_budget_bytes, live_free_vram_bytes)`).
    pub usable_model_vram_bytes: u64,
    /// Protected responsive UI VRAM reservation in bytes (never encroached by LLM/KV).
    pub ui_reserve_bytes: u64,
    /// `true` when `effective_max_seq` was cleanly shrunk below `requested_max_seq` to fit remainder.
    pub shrunk_from_requested: bool,
}

/// Sizes KV cache strictly from `min(budget.model_budget_bytes, live_free_vram_bytes) - weights - scratch - headroom`,
/// deterministically shrinking `effective_max_seq` when VRAM is constrained rather than encroaching
/// on `budget.ui_reserve_bytes` or failing spuriously.
pub const fn plan_remainder_kv_cache(
    req: KvCacheSizingRequest,
) -> Result<KvCachePlan, KvBudgetError> {
    if req.kv_bytes_per_token == 0 || req.requested_max_seq == 0 {
        return Err(KvBudgetError::InvalidParameters);
    }
    let live = if req.live_free_vram_bytes == 0 {
        req.budget.model_budget_bytes
    } else {
        req.live_free_vram_bytes
    };
    let usable_model_vram_bytes = min_u64(req.budget.model_budget_bytes, live);

    let ws = match req.weights_bytes.checked_add(req.runtime_scratch_bytes) {
        Some(v) => v,
        None => return Err(KvBudgetError::InvalidParameters),
    };
    let fixed_need = match ws.checked_add(req.headroom_bytes) {
        Some(v) => v,
        None => return Err(KvBudgetError::InvalidParameters),
    };
    if fixed_need > usable_model_vram_bytes {
        return Err(KvBudgetError::WeightsExceedModelBudget);
    }
    let remainder_bytes = usable_model_vram_bytes - fixed_need;
    let usable_for_tokens = match remainder_bytes.checked_sub(req.layer_align_overhead_bytes) {
        Some(v) => v,
        None => return Err(KvBudgetError::InsufficientKvRemainder),
    };

    let align = if req.align_tokens <= 1 {
        1u64
    } else {
        req.align_tokens as u64
    };
    let req_seq_u64 = req.requested_max_seq as u64;
    let (effective_seq_u64, kv_bytes) = if align == 1 {
        let per_tok = match req.kv_bytes_per_token.checked_add(req.pool_bytes_per_group) {
            Some(v) if v > 0 => v,
            _ => return Err(KvBudgetError::InvalidParameters),
        };
        let fit = min_u64(usable_for_tokens / per_tok, req_seq_u64);
        let prod = match fit.checked_mul(per_tok) {
            Some(v) => v,
            None => return Err(KvBudgetError::InvalidParameters),
        };
        let bytes = match prod.checked_add(req.layer_align_overhead_bytes) {
            Some(v) => v,
            None => return Err(KvBudgetError::InvalidParameters),
        };
        (fit, bytes)
    } else {
        let tok_group = match align.checked_mul(req.kv_bytes_per_token) {
            Some(v) => v,
            None => return Err(KvBudgetError::InvalidParameters),
        };
        let group_bytes = match tok_group.checked_add(req.pool_bytes_per_group) {
            Some(v) if v > 0 => v,
            _ => return Err(KvBudgetError::InvalidParameters),
        };
        let req_groups = req_seq_u64 / align;
        if req_groups == 0 {
            let fit = min_u64(usable_for_tokens / req.kv_bytes_per_token, req_seq_u64);
            let p1 = match fit.checked_mul(req.kv_bytes_per_token) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            let p2 = match p1.checked_add(req.pool_bytes_per_group) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            let bytes = match p2.checked_add(req.layer_align_overhead_bytes) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            (fit, bytes)
        } else {
            let max_groups = usable_for_tokens / group_bytes;
            let fit_groups = min_u64(max_groups, req_groups);
            let fit = match fit_groups.checked_mul(align) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            let p1 = match fit_groups.checked_mul(group_bytes) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            let bytes = match p1.checked_add(req.layer_align_overhead_bytes) {
                Some(v) => v,
                None => return Err(KvBudgetError::InvalidParameters),
            };
            (fit, bytes)
        }
    };

    if effective_seq_u64 == 0 || effective_seq_u64 < req.min_seq as u64 {
        return Err(KvBudgetError::InsufficientKvRemainder);
    }
    let effective_max_seq = effective_seq_u64 as usize;
    Ok(KvCachePlan {
        effective_max_seq,
        requested_max_seq: req.requested_max_seq,
        kv_bytes,
        remainder_bytes,
        usable_model_vram_bytes,
        ui_reserve_bytes: req.budget.ui_reserve_bytes,
        shrunk_from_requested: effective_max_seq < req.requested_max_seq,
    })
}

/// Additive scanout breakdown, active remainder KV plan, and chunk-yield telemetry appended to
/// `/gpu/vram_arbiter` status JSON without allocating temporary strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudgetDetailView {
    /// Scanout buffer allocation component of `ui_reserve_mib`.
    pub ui_scanout_mib: u64,
    /// Transient compositor scratch component of `ui_reserve_mib`.
    pub ui_scratch_mib: u64,
    /// Persistent window/atlas pool component of `ui_reserve_mib`.
    pub ui_window_pool_mib: u64,
    /// GPU page table + driver + Venus client runtime overhead in MiB.
    pub runtime_overhead_mib: u64,
    /// Dynamic Vulkan UI slab size derived from the scanout-sized UI VRAM pool in MiB.
    pub vulkan_slab_mib: u64,
    /// Active remainder-sized KV cache effective context length (`0` when no GPU LLM is active).
    pub active_kv_max_seq: usize,
    /// Active remainder-sized KV cache allocation in MiB.
    pub active_kv_allocated_mib: u64,
    /// Active remaining VRAM pool available for KV after model weights/scratch in MiB.
    pub active_kv_remainder_mib: u64,
    /// `true` when the active GPU model shrank its KV context to fit inside the remainder.
    pub active_kv_shrunk: bool,
    /// Total cooperative Core 0 yields executed at GPU inference chunk boundaries.
    pub chunk_yields: u64,
}

/// Appends [`VramBudgetDetailView`] fields directly onto a `/gpu/vram_arbiter` JSON object emitted
/// by `write_vram_arbiter_status_json_into` without allocating intermediate strings.
pub fn append_vram_budget_detail_json_into(out: &mut String, d: &VramBudgetDetailView) {
    if out.ends_with("}\n") {
        out.truncate(out.len() - 2);
    } else if out.ends_with('}') {
        out.pop();
    }
    let _ = write!(
        out,
        r#","ui_scanout_mib":{},"ui_scratch_mib":{},"ui_window_pool_mib":{},"runtime_overhead_mib":{},"vulkan_slab_mib":{},"active_kv_max_seq":{},"active_kv_allocated_mib":{},"active_kv_remainder_mib":{},"active_kv_shrunk":{},"chunk_yields":{},"legacy_8mib_reserve_removed":true}}"#,
        d.ui_scanout_mib,
        d.ui_scratch_mib,
        d.ui_window_pool_mib,
        d.runtime_overhead_mib,
        d.vulkan_slab_mib,
        d.active_kv_max_seq,
        d.active_kv_allocated_mib,
        d.active_kv_remainder_mib,
        d.active_kv_shrunk,
        d.chunk_yields,
    );
    out.push('\n');
}

/// Deterministic kernel-executable selftest report proving scanout-derived UI VRAM budgets,
/// remainder-based KV-cache shrinking & fail-closed UI protection, and deadline-chunked dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudgetSelftestReport {
    /// `true` when every invariant across all scanout, KV-remainder, and chunk-deadline probes passed.
    pub ok: bool,
    /// Live boot scanout UI reserve in MiB.
    pub live_ui_reserve_mib: u64,
    /// 8 GiB 1080p single-display UI reserve in MiB.
    pub mib_8g_1080p: u64,
    /// 8 GiB 1440p single-display UI reserve in MiB (`~92 MiB`).
    pub mib_8g_1440p: u64,
    /// 8 GiB 1080p + 2 Venus clients UI reserve in MiB (`96 MiB`).
    pub mib_8g_1080p_2venus: u64,
    /// 8 GiB 4K single-display UI reserve in MiB (`160 MiB`).
    pub mib_8g_4k: u64,
    /// 8 GiB dual-4K UI reserve in MiB (`288 MiB`).
    pub mib_8g_dual_4k: u64,
    /// 2 GiB dual-4K proportionally clamped UI reserve in MiB (`<= 256 MiB`).
    pub mib_2g_dual_4k: u64,
    /// Full-room remainder KV context length verified (tokens).
    pub kv_full_seq: usize,
    /// Tight-remainder shrunk KV context length verified (tokens).
    pub kv_shrunk_seq: usize,
    /// `true` when oversized weights failed closed without encroaching on UI VRAM.
    pub kv_overflow_rejected: bool,
    /// Clamped prefill tokens planned under active compositor deadline.
    pub chunk_active_tokens: usize,
    /// Unclamped prefill tokens planned when compositor is idle.
    pub chunk_idle_tokens: usize,
    /// Worst-case per-tick duration in microseconds across a 40-layer cold resumable batch.
    pub batch_max_tick_us: u64,
    /// Cooperative yields performed during the 40-layer cold resumable batch.
    pub batch_yields: u32,
}

/// Runs the pure-safe scanout budget, remainder KV-cache, and deadline-chunk dispatch selftest.
pub fn run_vram_budget_selftest(
    live_budget: UiVramBudget,
    deadline_us: u64,
) -> VramBudgetSelftestReport {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    let b_1080 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 0);
    let b_1440 = responsive_ui_vram_budget(8 * GIB, 2560, 1440, 1, 0);
    let b_1080_v2 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 2);
    let b_4k = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 1, 0);
    let b_dual_4k = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 2, 0);
    let b_2g_dual_4k = responsive_ui_vram_budget(2 * GIB, 3840, 2160, 2, 0);

    let budgets_ok = live_budget.ui_reserve_bytes
        == live_budget.scanout_bytes + live_budget.scratch_bytes + live_budget.window_pool_bytes
        && live_budget.ui_reserve_bytes
            + live_budget.runtime_overhead_bytes
            + live_budget.model_budget_bytes
            == live_budget.total_vram_bytes
        && live_budget.ui_reserve_mib() >= 64
        && b_1080.ui_reserve_mib() == 64
        && b_1440.ui_reserve_mib() == 92
        && b_1080_v2.ui_reserve_mib() == 96
        && b_4k.ui_reserve_mib() == 160
        && b_dual_4k.ui_reserve_mib() == 286
        && b_2g_dual_4k.ui_reserve_bytes <= (2 * GIB) / 8;

    // Remainder KV sizing probes (e.g., 32 layers x 2 (K/V) x 1024 kv_dim x 2 B = 131,072 B/token = 128 KiB/tok).
    let kv_stride = 128 * 1024u64;
    let kv_full = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_1440,
        live_free_vram_bytes: b_1440.model_budget_bytes,
        weights_bytes: 4 * GIB,
        runtime_scratch_bytes: 128 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: kv_stride,
        pool_bytes_per_group: 0,
        layer_align_overhead_bytes: 16 * 1024,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    });
    let kv_tight = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_4k,
        live_free_vram_bytes: b_4k.total_vram_bytes, // deliberately > model_budget to prove UI protection!
        weights_bytes: b_4k.model_budget_bytes.saturating_sub(320 * MIB),
        runtime_scratch_bytes: 96 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: kv_stride,
        pool_bytes_per_group: 0,
        layer_align_overhead_bytes: 16 * 1024,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    });
    let kv_over = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_4k,
        live_free_vram_bytes: b_4k.total_vram_bytes,
        weights_bytes: b_4k.model_budget_bytes + 64 * MIB,
        runtime_scratch_bytes: 64 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: kv_stride,
        pool_bytes_per_group: 0,
        layer_align_overhead_bytes: 16 * 1024,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    });

    let (kv_full_seq, kv_full_ok) = match kv_full {
        Ok(p) => (
            p.effective_max_seq,
            p.effective_max_seq == 4096
                && !p.shrunk_from_requested
                && p.ui_reserve_bytes == b_1440.ui_reserve_bytes,
        ),
        Err(_) => (0, false),
    };
    let (kv_shrunk_seq, kv_tight_ok) = match kv_tight {
        Ok(p) => (
            p.effective_max_seq,
            p.shrunk_from_requested
                && p.effective_max_seq >= 256
                && p.effective_max_seq < 4096
                && p.effective_max_seq.is_multiple_of(64)
                && p.kv_bytes <= p.remainder_bytes
                && p.usable_model_vram_bytes == b_4k.model_budget_bytes
                && p.ui_reserve_bytes == b_4k.ui_reserve_bytes,
        ),
        Err(_) => (0, false),
    };
    let kv_overflow_rejected = matches!(kv_over, Err(KvBudgetError::WeightsExceedModelBudget));

    // Deadline-chunked GPU inference dispatch probe (prefill chunk clamping + 40-layer resumable stepping).
    let eff_deadline = if deadline_us == 0 {
        ACTIVE_COMPOSITOR_DEADLINE_US
    } else {
        deadline_us
    };
    let active_plan = plan_prefill_chunk_tokens(eff_deadline, 3.0, 16, true);
    let idle_plan = plan_prefill_chunk_tokens(eff_deadline, 3.0, 16, false);

    let step_budget_ns = eff_deadline.saturating_mul(1_000);
    let mut batch = ResumableBatchState::new(40, true);
    batch.finish_prepare();
    let mut max_tick_ns = 0u64;
    while batch.is_in_flight() {
        let mut tick_ns = 0u64;
        loop {
            match batch.phase() {
                ResumableBatchPhase::PrepareGraph => batch.finish_prepare(),
                ResumableBatchPhase::Layers { .. } => {
                    let win = batch.next_layer_window(step_budget_ns, 8);
                    let dur_ns = (win as u64).saturating_mul(2_500_000); // 2.5 ms/layer
                    tick_ns = tick_ns.saturating_add(dur_ns);
                    batch.record_layers_done(win, dur_ns);
                    if batch.should_yield_after_unit(tick_ns, step_budget_ns) {
                        break;
                    }
                }
                ResumableBatchPhase::Tail => {
                    tick_ns = tick_ns.saturating_add(500_000);
                    batch.finish_tail();
                    break;
                }
                ResumableBatchPhase::Done => break,
            }
        }
        if tick_ns > max_tick_ns {
            max_tick_ns = tick_ns;
        }
    }
    let batch_max_tick_us = max_tick_ns / 1_000;
    let batch_yields = batch.yields();
    let chunk_ok = active_plan.chunk_tokens >= 1
        && active_plan.chunk_tokens < 16
        && active_plan.clamped_for_compositor
        && active_plan.yield_after_chunk
        && idle_plan.chunk_tokens == 16
        && !idle_plan.clamped_for_compositor
        && batch_yields >= 1
        && batch_max_tick_us <= eff_deadline.saturating_add(5_000);

    VramBudgetSelftestReport {
        ok: budgets_ok && kv_full_ok && kv_tight_ok && kv_overflow_rejected && chunk_ok,
        live_ui_reserve_mib: live_budget.ui_reserve_mib(),
        mib_8g_1080p: b_1080.ui_reserve_mib(),
        mib_8g_1440p: b_1440.ui_reserve_mib(),
        mib_8g_1080p_2venus: b_1080_v2.ui_reserve_mib(),
        mib_8g_4k: b_4k.ui_reserve_mib(),
        mib_8g_dual_4k: b_dual_4k.ui_reserve_mib(),
        mib_2g_dual_4k: b_2g_dual_4k.ui_reserve_mib(),
        kv_full_seq,
        kv_shrunk_seq,
        kv_overflow_rejected,
        chunk_active_tokens: active_plan.chunk_tokens,
        chunk_idle_tokens: idle_plan.chunk_tokens,
        batch_max_tick_us,
        batch_yields,
    }
}

/// Serializes [`VramBudgetSelftestReport`] as JSON directly into `out`.
pub fn write_vram_budget_selftest_json_into(out: &mut String, r: &VramBudgetSelftestReport) {
    out.clear();
    let _ = write!(
        out,
        r#"{{"ok":{},"live_ui_reserve_mib":{},"mib_8g_1080p":{},"mib_8g_1440p":{},"mib_8g_1080p_2venus":{},"mib_8g_4k":{},"mib_8g_dual_4k":{},"mib_2g_dual_4k":{},"kv_full_seq":{},"kv_shrunk_seq":{},"kv_overflow_rejected":{},"chunk_active_tokens":{},"chunk_idle_tokens":{},"batch_max_tick_us":{},"batch_yields":{}}}"#,
        r.ok,
        r.live_ui_reserve_mib,
        r.mib_8g_1080p,
        r.mib_8g_1440p,
        r.mib_8g_1080p_2venus,
        r.mib_8g_4k,
        r.mib_8g_dual_4k,
        r.mib_2g_dual_4k,
        r.kv_full_seq,
        r.kv_shrunk_seq,
        r.kv_overflow_rejected,
        r.chunk_active_tokens,
        r.chunk_idle_tokens,
        r.batch_max_tick_us,
        r.batch_yields,
    );
    out.push('\n');
}

/// Computes a deterministic resolution- and display-scaled UI VRAM reservation alongside explicit
/// remaining model and KV-cache VRAM budgets.
///
/// - Scales cleanly with scanout resolution (`1080p`, `1440p`, `4K`) and display count
///   (double-buffered on `<= 2 GiB` GPUs, triple-buffered on `> 2 GiB` GPUs) plus compositor
///   frosted-backdrop scratch and window texture headroom (`64 MiB` at 1080p / `160 MiB` at 4K
///   single-display / `288 MiB` at 4K dual-display on 8 GiB cards).
/// - Proportionally bounds the UI reserve on smaller `2–4 GiB` GPUs (`<= 12.5%` of VRAM, while
///   preserving live display scanout) so small GPUs still fit LLM models cleanly.
/// - Derives `model_budget_bytes = total_vram_bytes - ui_reserve_bytes - runtime_overhead_bytes`
///   and `kv_budget_bytes <= model_budget_bytes` without ever underflowing or overcommitting UI VRAM.
pub const fn responsive_ui_vram_budget(
    total_vram_bytes: u64,
    scanout_width: u32,
    scanout_height: u32,
    display_count: u32,
    active_venus_clients: usize,
) -> UiVramBudget {
    let total = if total_vram_bytes == 0 {
        SHARED_LLM_FALLBACK_TOTAL_MIB << 20
    } else {
        total_vram_bytes
    };
    let width = if scanout_width == 0 {
        1920
    } else {
        scanout_width
    };
    let height = if scanout_height == 0 {
        1080
    } else {
        scanout_height
    };
    let displays = if display_count == 0 {
        1
    } else if display_count > MAX_UI_BUDGET_DISPLAYS {
        MAX_UI_BUDGET_DISPLAYS
    } else {
        display_count
    };

    let one_frame = match TextureFootprint::compute(width, height, 4, false) {
        Some(fp) => fp.pitch_size,
        None => (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(4),
    };
    let buffers_per_display: u32 = if total <= (2u64 << 30) { 2 } else { 3 };
    let displays_u64 = displays as u64;

    let raw_scanout = align_up_saturating(
        one_frame
            .saturating_mul(buffers_per_display as u64)
            .saturating_mul(displays_u64),
        VRAM_REGION_ALIGN,
    );
    let raw_scratch = align_up_saturating(max_u64(one_frame, 8 << 20), VRAM_REGION_ALIGN);

    let vc_capped = if active_venus_clients > 8 {
        8u64
    } else {
        active_venus_clients as u64
    };
    let (base_win, venus_win) = if total >= (6u64 << 30) {
        (
            max_u64(32 << 20, one_frame.saturating_mul(displays_u64)),
            vc_capped.saturating_mul(16 << 20),
        )
    } else if total >= (3u64 << 30) {
        (
            max_u64(16 << 20, one_frame),
            vc_capped.saturating_mul(8 << 20),
        )
    } else {
        (16 << 20, vc_capped.saturating_mul(4 << 20))
    };
    let raw_window_pool =
        align_up_saturating(base_win.saturating_add(venus_win), VRAM_REGION_ALIGN);

    // Proportional UI cap (12.5% of total VRAM) protects model capacity on small 2-4 GiB GPUs
    // while never starving live per-display scanout.
    let prop_cap = align_down_pow2(total / 8, VRAM_REGION_ALIGN);
    let one_frame_all_displays =
        align_up_saturating(one_frame.saturating_mul(displays_u64), VRAM_REGION_ALIGN);
    let half_total = align_down_pow2(total / 2, VRAM_REGION_ALIGN);
    let min_scanout = min_u64(one_frame_all_displays, half_total);
    let ui_cap = max_u64(prop_cap, min_scanout);

    let mut scanout_bytes = raw_scanout;
    let mut scratch_bytes = raw_scratch;
    let mut window_pool_bytes = raw_window_pool;

    if scanout_bytes
        .saturating_add(scratch_bytes)
        .saturating_add(window_pool_bytes)
        > ui_cap
    {
        // First keep scanout within ui_cap (never below min_scanout).
        if scanout_bytes > ui_cap {
            scanout_bytes = ui_cap;
        }
        let rem_after_scanout = ui_cap.saturating_sub(scanout_bytes);
        // Reserve scratch next (at least 8 MiB when room exists).
        let min_scratch = min_u64(8 << 20, rem_after_scanout);
        if scratch_bytes > rem_after_scanout {
            scratch_bytes = align_down_pow2(rem_after_scanout, VRAM_REGION_ALIGN);
            if scratch_bytes == 0 {
                scratch_bytes = min_scratch;
            }
        }
        let rem_after_scratch = ui_cap.saturating_sub(scanout_bytes.saturating_add(scratch_bytes));
        if window_pool_bytes > rem_after_scratch {
            window_pool_bytes = align_down_pow2(rem_after_scratch, VRAM_REGION_ALIGN);
        }
    }

    let ui_reserve_bytes = min_u64(
        scanout_bytes
            .saturating_add(scratch_bytes)
            .saturating_add(window_pool_bytes),
        total,
    );
    let rem_after_ui = total.saturating_sub(ui_reserve_bytes);

    let base_overhead = DEFAULT_PT_VRAM_BYTES.saturating_add(DRIVER_RUNTIME_OVERHEAD_BYTES);
    let venus_overhead = if active_venus_clients == 0 {
        0
    } else if total >= (6u64 << 30) {
        if active_venus_clients == 1 {
            1024 << 20
        } else {
            1536 << 20
        }
    } else if total >= (3u64 << 30) {
        if active_venus_clients == 1 {
            512 << 20
        } else {
            768 << 20
        }
    } else if active_venus_clients == 1 {
        256 << 20
    } else {
        384 << 20
    };
    let runtime_overhead_bytes =
        min_u64(base_overhead.saturating_add(venus_overhead), rem_after_ui);
    let model_budget_bytes =
        total.saturating_sub(ui_reserve_bytes.saturating_add(runtime_overhead_bytes));
    let kv_aligned = align_down_pow2(model_budget_bytes / 4, VRAM_REGION_ALIGN);
    let kv_budget_bytes = if kv_aligned == 0 {
        model_budget_bytes / 4
    } else {
        kv_aligned
    };

    UiVramBudget {
        total_vram_bytes: total,
        scanout_width: width,
        scanout_height: height,
        display_count: displays,
        active_venus_clients,
        buffers_per_display,
        scanout_bytes,
        scratch_bytes,
        window_pool_bytes,
        ui_reserve_bytes,
        runtime_overhead_bytes,
        model_budget_bytes,
        kv_budget_bytes,
    }
}

/// Result of planning one bounded GPU inference/prefill chunk against a desktop frame deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceChunkBudget {
    /// Tokens permitted in this GPU dispatch chunk (`>= 1` whenever `max_batch_tokens >= 1`).
    pub chunk_tokens: usize,
    /// Effective deadline in microseconds governing this chunk (`0` when `max_batch_tokens == 0`).
    pub effective_deadline_us: u64,
    /// Estimated wall duration of this chunk in microseconds.
    pub estimated_chunk_us: u64,
    /// `true` when `chunk_tokens` was clamped below `max_batch_tokens` to protect active UI frames.
    pub clamped_for_compositor: bool,
    /// `true` when Core 0 should cooperatively service input, thermal sampling, and cancellation
    /// right after this chunk completes.
    pub yield_after_chunk: bool,
}

/// Plans bounded prefill/inference chunk size so desktop input-to-present stays under 16 ms
/// when the compositor has active UI frames while allowing full-batch prefill when idle.
///
/// - When `max_batch_tokens == 0`, returns `chunk_tokens = 0`.
/// - When `compositor_active == false`, returns the full `max_batch_tokens` batch so idle
///   prefill runs at full throughput, still setting `yield_after_chunk = true` for cooperative
///   Core 0 input/thermal/cancellation servicing between batches.
/// - When `compositor_active == true`, clamps `chunk_tokens` to fit inside `frame_deadline_us`
///   (defaulting to [`ACTIVE_COMPOSITOR_DEADLINE_US`] = 8,000 us if `0`), guaranteeing at least
///   1 token of forward progress per chunk.
pub fn plan_prefill_chunk_tokens(
    frame_deadline_us: u64,
    measured_ms_per_token: f32,
    max_batch_tokens: usize,
    compositor_active: bool,
) -> InferenceChunkBudget {
    if max_batch_tokens == 0 {
        return InferenceChunkBudget {
            chunk_tokens: 0,
            effective_deadline_us: 0,
            estimated_chunk_us: 0,
            clamped_for_compositor: false,
            yield_after_chunk: false,
        };
    }

    let token_us: u64 = if measured_ms_per_token.is_finite() && measured_ms_per_token > 0.0 {
        let raw = (measured_ms_per_token as f64) * 1000.0;
        if raw >= (u64::MAX as f64) {
            u64::MAX
        } else {
            let floored = raw as u64;
            let rounded_up = if raw > (floored as f64) {
                floored.saturating_add(1)
            } else {
                floored
            };
            rounded_up.max(1)
        }
    } else {
        DEFAULT_COLD_TOKEN_US
    };

    if !compositor_active {
        let effective_deadline_us = if frame_deadline_us == 0 {
            IDLE_COMPOSITOR_DEADLINE_US
        } else {
            frame_deadline_us
        };
        return InferenceChunkBudget {
            chunk_tokens: max_batch_tokens,
            effective_deadline_us,
            estimated_chunk_us: (max_batch_tokens as u64).saturating_mul(token_us),
            clamped_for_compositor: false,
            yield_after_chunk: true,
        };
    }

    let effective_deadline_us = if frame_deadline_us == 0 {
        ACTIVE_COMPOSITOR_DEADLINE_US
    } else {
        frame_deadline_us
    };
    let fit = (effective_deadline_us / token_us).clamp(1, max_batch_tokens as u64) as usize;
    InferenceChunkBudget {
        chunk_tokens: fit,
        effective_deadline_us,
        estimated_chunk_us: (fit as u64).saturating_mul(token_us),
        clamped_for_compositor: fit < max_batch_tokens,
        yield_after_chunk: true,
    }
}

/// Plans bounded prefill chunk size while conservatively capping the very first unmeasured chunk
/// of a hybrid GPU+CPU MoE model (`<= COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS`) so cold expert cache
/// misses cannot spike Core 0 `/desktop/pause` before the first live timing sample is recorded.
pub fn plan_first_prompt_chunk(
    frame_deadline_us: u64,
    measured_ms_per_token: f32,
    max_batch_tokens: usize,
    compositor_active: bool,
    is_hybrid_moe: bool,
) -> InferenceChunkBudget {
    let mut plan = plan_prefill_chunk_tokens(
        frame_deadline_us,
        measured_ms_per_token,
        max_batch_tokens,
        compositor_active,
    );
    let cold_unmeasured = !(measured_ms_per_token.is_finite() && measured_ms_per_token > 0.0);
    if is_hybrid_moe && cold_unmeasured && plan.chunk_tokens > COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS {
        let capped = COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS.min(max_batch_tokens);
        plan.chunk_tokens = capped;
        plan.estimated_chunk_us = (capped as u64).saturating_mul(DEFAULT_COLD_TOKEN_US);
        plan.clamped_for_compositor = capped < max_batch_tokens;
        plan.yield_after_chunk = true;
    }
    plan
}

/// Decision for a cooperative GPU fence poll inside a Core 0 desktop pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FencePollDecision {
    /// Remaining pass budget allows continuing to poll the fence inline (zero-yield steady state).
    ContinueSpin,
    /// Pass budget is exhausted; yield back to Core 0 immediately while the GPU executes async.
    YieldPending,
}

/// Decides whether to continue polling an in-flight GPU fence inline within the current desktop
/// pass or yield immediately back to Core 0 so UI rendering, input, audio, and Venus stay smooth.
#[inline]
pub const fn decide_fence_poll(tick_elapsed_ns: u64, step_budget_ns: u64) -> FencePollDecision {
    if step_budget_ns == u64::MAX || tick_elapsed_ns < step_budget_ns {
        FencePollDecision::ContinueSpin
    } else {
        FencePollDecision::YieldPending
    }
}

/// Computes the remaining Core 0 step budget in nanoseconds after `tick_elapsed_ns`.
#[inline]
pub const fn remaining_step_budget_ns(tick_elapsed_ns: u64, step_budget_ns: u64) -> u64 {
    if step_budget_ns == u64::MAX {
        u64::MAX
    } else {
        step_budget_ns.saturating_sub(tick_elapsed_ns)
    }
}

/// Phase of an incrementally built GPU QMD pipeline that yields Core 0 between layer slices
/// and during asynchronous sysmem-to-VRAM DMA upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphBuildPhase {
    /// Emitting per-layer QMD segments `[next_layer..total_layers)`.
    Layers {
        /// Index of the next layer to emit into the QMD graph.
        next_layer: usize,
        /// Total number of transformer layers in the model.
        total_layers: usize,
    },
    /// Emitting the output-head tail and launching the asynchronous VRAM DMA copy.
    Tail,
    /// Waiting cooperatively for the asynchronous sysmem-to-VRAM QMD DMA transfer to finish.
    DmaWait,
    /// QMD graph is built and resident in VRAM.
    Done,
}

/// Pure, host-testable coordinator for frame-budgeted incremental GPU QMD graph builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumableGraphBuildState {
    phase: GraphBuildPhase,
    total_layers: usize,
    last_layer_ns: u64,
    yields: u32,
}

impl ResumableGraphBuildState {
    /// Creates a new incremental graph build coordinator covering `total_layers` layers.
    pub const fn new(total_layers: usize) -> Self {
        let phase = if total_layers == 0 {
            GraphBuildPhase::Tail
        } else {
            GraphBuildPhase::Layers {
                next_layer: 0,
                total_layers,
            }
        };
        Self {
            phase,
            total_layers,
            last_layer_ns: 0,
            yields: 0,
        }
    }

    /// Returns the current graph-build phase.
    pub const fn phase(&self) -> GraphBuildPhase {
        self.phase
    }

    /// Returns `true` once the graph is built and uploaded to VRAM.
    pub const fn is_done(&self) -> bool {
        matches!(self.phase, GraphBuildPhase::Done)
    }

    /// Returns how many times this graph build yielded back to Core 0 before completing.
    pub const fn yields(&self) -> u32 {
        self.yields
    }

    /// Chooses how many consecutive layers (`1..=remaining`) to emit within
    /// `remaining_budget_ns`, starting conservatively at `<= 4` layers on cold start.
    pub fn next_layer_chunk(&self, remaining_budget_ns: u64, max_chunk: usize) -> usize {
        let GraphBuildPhase::Layers {
            next_layer,
            total_layers,
        } = self.phase
        else {
            return 0;
        };
        let rem = total_layers.saturating_sub(next_layer);
        if rem == 0 {
            return 0;
        }
        let cap = max_chunk.max(1).min(rem);
        if remaining_budget_ns == u64::MAX {
            return cap;
        }
        if remaining_budget_ns == 0 {
            return 1;
        }
        if self.last_layer_ns == 0 {
            return cap.min(4);
        }
        (remaining_budget_ns / self.last_layer_ns.max(1)).clamp(1, cap as u64) as usize
    }

    /// Records completion of `count` emitted layers taking `chunk_elapsed_ns` total nanoseconds.
    pub fn record_layers_done(&mut self, count: usize, chunk_elapsed_ns: u64) {
        if let GraphBuildPhase::Layers {
            next_layer,
            total_layers,
        } = self.phase
        {
            let advanced = count.min(total_layers.saturating_sub(next_layer));
            if advanced > 0 {
                let per_layer = (chunk_elapsed_ns / advanced as u64).max(1);
                self.last_layer_ns = if self.last_layer_ns == 0 {
                    per_layer
                } else {
                    (self
                        .last_layer_ns
                        .saturating_mul(3)
                        .saturating_add(per_layer))
                        / 4
                };
                let next = next_layer + advanced;
                self.phase = if next >= total_layers {
                    GraphBuildPhase::Tail
                } else {
                    GraphBuildPhase::Layers {
                        next_layer: next,
                        total_layers,
                    }
                };
            }
        }
    }

    /// Transitions from `Tail` to `DmaWait` after launching async sysmem-to-VRAM DMA.
    pub fn finish_tail_submit_dma(&mut self) {
        if matches!(self.phase, GraphBuildPhase::Tail) {
            self.phase = GraphBuildPhase::DmaWait;
        }
    }

    /// Transitions from `DmaWait` (or `Tail` when zero bytes) to `Done`.
    pub fn finish_dma(&mut self) {
        self.phase = GraphBuildPhase::Done;
    }

    /// Returns `true` when `tick_elapsed_ns` has reached `step_budget_ns` (or another layer would
    /// exceed `step_budget_ns`) while still in progress, incrementing [`Self::yields`].
    pub fn should_yield(&mut self, tick_elapsed_ns: u64, step_budget_ns: u64) -> bool {
        if !self.is_done() && step_budget_ns != u64::MAX {
            let projected = match self.phase {
                GraphBuildPhase::Layers { .. } | GraphBuildPhase::Tail => {
                    tick_elapsed_ns.saturating_add(self.last_layer_ns)
                }
                _ => tick_elapsed_ns,
            };
            if tick_elapsed_ns >= step_budget_ns || projected > step_budget_ns {
                self.yields = self.yields.saturating_add(1);
                return true;
            }
        }
        false
    }
}

/// Execution phase of a resumable multi-layer GPU inference batch that yields Core 0 between
/// layer windows so desktop frames, Venus clients, thermal checks, and cancellation stay fluid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumableBatchPhase {
    /// Building or selecting the QMD pipeline slot and uploading non-semaphore parameter patches.
    PrepareGraph,
    /// Executing transformer layers `[next_layer..total_layers)` in budget-bounded windows.
    Layers {
        /// Index of the next layer to run.
        next_layer: usize,
        /// Total layers in the batch.
        total_layers: usize,
    },
    /// Executing the final output-head tail, drafter injection, and logits/argmax readout.
    Tail,
    /// Batch completed cleanly.
    Done,
}

/// Outcome of aborting an in-flight resumable GPU batch before it reached
/// [`ResumableBatchPhase::Done`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchAbortOutcome {
    /// `true` when the batch was committing (`commit == true`) and already executed at least one
    /// layer, meaning GPU recurrent/KV state must be reset before reusing the context.
    pub requires_gpu_state_reset: bool,
    /// Number of layers that had already executed before the abort.
    pub completed_layers: usize,
}

/// Pure, host-testable coordinator for step-bounded GPU inference batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumableBatchState {
    phase: ResumableBatchPhase,
    total_layers: usize,
    commit: bool,
    completed_layers: usize,
    last_layer_ns: u64,
    yields: u32,
}

impl ResumableBatchState {
    /// Creates a new resumable batch state starting in [`ResumableBatchPhase::PrepareGraph`].
    pub const fn new(total_layers: usize, commit: bool) -> Self {
        Self {
            phase: ResumableBatchPhase::PrepareGraph,
            total_layers,
            commit,
            completed_layers: 0,
            last_layer_ns: 0,
            yields: 0,
        }
    }

    /// Returns the current phase of the batch.
    pub const fn phase(&self) -> ResumableBatchPhase {
        self.phase
    }

    /// Returns `true` while the batch is in flight and has not reached
    /// [`ResumableBatchPhase::Done`].
    pub const fn is_in_flight(&self) -> bool {
        !matches!(self.phase, ResumableBatchPhase::Done)
    }

    /// Returns `false` while the batch is in flight so dynamic shared-VRAM slab resizing defers
    /// until the batch finishes or aborts.
    pub const fn can_reconcile_vram(&self) -> bool {
        matches!(self.phase, ResumableBatchPhase::Done)
    }

    /// Returns how many times this batch yielded back to Core 0 before completing.
    pub const fn yields(&self) -> u32 {
        self.yields
    }

    /// Transitions from `PrepareGraph` to `Layers { next_layer: 0 }` (or `Tail` if
    /// `total_layers == 0`).
    pub fn finish_prepare(&mut self) {
        if matches!(self.phase, ResumableBatchPhase::PrepareGraph) {
            self.phase = if self.total_layers == 0 {
                ResumableBatchPhase::Tail
            } else {
                ResumableBatchPhase::Layers {
                    next_layer: 0,
                    total_layers: self.total_layers,
                }
            };
        }
    }

    /// Chooses how many consecutive layers (`1..=remaining`) to patch and submit together in one
    /// semaphore-balanced micro-window so warm fast models avoid extra Copy Engine round-trips
    /// while cold slow models yield within `step_budget_ns` without leaving unsubmitted
    /// semaphores across `with_compute` releases.
    pub fn next_layer_window(&self, step_budget_ns: u64, max_window: usize) -> usize {
        let ResumableBatchPhase::Layers {
            next_layer,
            total_layers,
        } = self.phase
        else {
            return 0;
        };
        let rem = total_layers.saturating_sub(next_layer);
        if rem == 0 {
            return 0;
        }
        let cap = max_window.max(1).min(rem);
        if step_budget_ns == u64::MAX {
            return cap;
        }
        if self.last_layer_ns == 0 || step_budget_ns == 0 {
            return 1;
        }
        let half_budget = (step_budget_ns / 2).max(1);
        (half_budget / self.last_layer_ns.max(1)).clamp(1, cap as u64) as usize
    }

    /// Records completion of `count` consecutive layers taking `window_elapsed_ns` total nanoseconds.
    pub fn record_layers_done(&mut self, count: usize, window_elapsed_ns: u64) {
        if let ResumableBatchPhase::Layers {
            next_layer,
            total_layers,
        } = self.phase
        {
            let advanced = count.min(total_layers.saturating_sub(next_layer));
            if advanced > 0 {
                self.completed_layers = self.completed_layers.saturating_add(advanced);
                let per_layer = (window_elapsed_ns / advanced as u64).max(1);
                self.last_layer_ns = if self.last_layer_ns == 0 {
                    per_layer
                } else {
                    (self
                        .last_layer_ns
                        .saturating_mul(3)
                        .saturating_add(per_layer))
                        / 4
                };
                let next = next_layer + advanced;
                self.phase = if next >= total_layers {
                    ResumableBatchPhase::Tail
                } else {
                    ResumableBatchPhase::Layers {
                        next_layer: next,
                        total_layers,
                    }
                };
            }
        }
    }

    /// Returns `true` when `tick_elapsed_ns` has reached `step_budget_ns` and the batch should
    /// yield back to Core 0 (incrementing [`Self::yields`]).
    pub fn should_yield_after_unit(&mut self, tick_elapsed_ns: u64, step_budget_ns: u64) -> bool {
        if self.is_in_flight() && step_budget_ns != u64::MAX && tick_elapsed_ns >= step_budget_ns {
            self.yields = self.yields.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Transitions from `Tail` to `Done`.
    pub fn finish_tail(&mut self) {
        self.phase = ResumableBatchPhase::Done;
    }

    /// Aborts the batch and reports whether GPU recurrent/KV state was partially mutated and
    /// requires a full state reset before further inference.
    pub fn abort(&mut self) -> BatchAbortOutcome {
        let requires_gpu_state_reset = self.commit
            && self.completed_layers > 0
            && !matches!(self.phase, ResumableBatchPhase::Done);
        let outcome = BatchAbortOutcome {
            requires_gpu_state_reset,
            completed_layers: self.completed_layers,
        };
        self.phase = ResumableBatchPhase::Done;
        outcome
    }
}

/// Default VRAM byte chunk zeroed per cooperative Core 0 step during GPU state reset (`4 MiB`).
/// Matches a single staging DMA transfer so each chunk completes in ~1-2 ms without stalling UI.
pub const GPU_STATE_RESET_CHUNK_BYTES: usize = 4 << 20;

/// Phase of a resumable, frame-budgeted GPU state reset (flushing cache promotions + zeroing
/// primary recurrent state and optional companion drafter KV ring).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuStateResetPhase {
    /// Flush any pending async cache promotion transfers before zeroing state slabs.
    FlushPending,
    /// Zeroing the primary model state slab (`off..total`).
    ZeroPrimary { off: usize, total: usize },
    /// Zeroing the companion drafter KV slab (`off..total`).
    ZeroDrafter { off: usize, total: usize },
    /// Reset finished cleanly.
    Done,
}

/// One bounded VRAM zero slice emitted by [`GpuStateResetState::next_zero_slice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramZeroSlice {
    /// `true` for the companion drafter KV slab, `false` for the primary state slab.
    pub is_drafter: bool,
    /// Byte offset into the target VRAM slab.
    pub offset: usize,
    /// Byte length to zero in this chunk (`1..=chunk_bytes`).
    pub len: usize,
}

/// Pure, host-testable coordinator for chunked GPU state resets across Core 0 frame budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuStateResetState {
    phase: GpuStateResetPhase,
    primary_bytes: usize,
    drafter_bytes: usize,
    chunk_bytes: usize,
    yields: u32,
}

impl GpuStateResetState {
    /// Creates a new chunked GPU state reset starting in [`GpuStateResetPhase::FlushPending`].
    pub const fn new(primary_bytes: usize, drafter_bytes: usize, chunk_bytes: usize) -> Self {
        let chunk = if chunk_bytes == 0 {
            GPU_STATE_RESET_CHUNK_BYTES
        } else {
            chunk_bytes
        };
        Self {
            phase: GpuStateResetPhase::FlushPending,
            primary_bytes,
            drafter_bytes,
            chunk_bytes: chunk,
            yields: 0,
        }
    }

    /// Returns the current reset phase.
    pub const fn phase(&self) -> GpuStateResetPhase {
        self.phase
    }

    /// Returns `true` once all slabs have been zeroed.
    pub const fn is_done(&self) -> bool {
        matches!(self.phase, GpuStateResetPhase::Done)
    }

    /// Returns how many times this reset yielded back to Core 0 before completing.
    pub const fn yields(&self) -> u32 {
        self.yields
    }

    /// Transitions from [`GpuStateResetPhase::FlushPending`] to the first non-empty zeroing phase
    /// (or directly to [`GpuStateResetPhase::Done`] when both slabs are empty).
    pub fn finish_flush(&mut self) {
        if matches!(self.phase, GpuStateResetPhase::FlushPending) {
            self.phase = if self.primary_bytes > 0 {
                GpuStateResetPhase::ZeroPrimary {
                    off: 0,
                    total: self.primary_bytes,
                }
            } else if self.drafter_bytes > 0 {
                GpuStateResetPhase::ZeroDrafter {
                    off: 0,
                    total: self.drafter_bytes,
                }
            } else {
                GpuStateResetPhase::Done
            };
        }
    }

    /// Returns the next bounded VRAM zero slice (`<= chunk_bytes`), or `None` if flushing or done.
    pub const fn next_zero_slice(&self) -> Option<VramZeroSlice> {
        match self.phase {
            GpuStateResetPhase::ZeroPrimary { off, total } if off < total => {
                let rem = total - off;
                let len = if rem < self.chunk_bytes {
                    rem
                } else {
                    self.chunk_bytes
                };
                Some(VramZeroSlice {
                    is_drafter: false,
                    offset: off,
                    len,
                })
            }
            GpuStateResetPhase::ZeroDrafter { off, total } if off < total => {
                let rem = total - off;
                let len = if rem < self.chunk_bytes {
                    rem
                } else {
                    self.chunk_bytes
                };
                Some(VramZeroSlice {
                    is_drafter: true,
                    offset: off,
                    len,
                })
            }
            _ => None,
        }
    }

    /// Advances the active zeroing phase by `bytes`, transitioning to `ZeroDrafter` or `Done`.
    pub fn advance_zero(&mut self, bytes: usize) {
        match self.phase {
            GpuStateResetPhase::ZeroPrimary { off, total } => {
                let next = off.saturating_add(bytes).min(total);
                if next >= total {
                    self.phase = if self.drafter_bytes > 0 {
                        GpuStateResetPhase::ZeroDrafter {
                            off: 0,
                            total: self.drafter_bytes,
                        }
                    } else {
                        GpuStateResetPhase::Done
                    };
                } else {
                    self.phase = GpuStateResetPhase::ZeroPrimary { off: next, total };
                }
            }
            GpuStateResetPhase::ZeroDrafter { off, total } => {
                let next = off.saturating_add(bytes).min(total);
                self.phase = if next >= total {
                    GpuStateResetPhase::Done
                } else {
                    GpuStateResetPhase::ZeroDrafter { off: next, total }
                };
            }
            GpuStateResetPhase::FlushPending | GpuStateResetPhase::Done => {}
        }
    }

    /// Returns `true` when `tick_elapsed_ns` has reached `step_budget_ns` while more reset work
    /// remains (incrementing [`Self::yields`]).
    pub fn should_yield_after_chunk(&mut self, tick_elapsed_ns: u64, step_budget_ns: u64) -> bool {
        if !self.is_done() && step_budget_ns != u64::MAX && tick_elapsed_ns >= step_budget_ns {
            self.yields = self.yields.saturating_add(1);
            true
        } else {
            false
        }
    }
}

/// Exact byte budget of one 2D GPU texture including Turing pitch alignment and optional
/// secondary block-linear (`kind = 0x06`) backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureFootprint {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub pitch_bytes: u64,
    pub pitch_size: u64,
    pub bl_row_stride: u64,
    pub bl_padded_height: u32,
    pub bl_size: u64,
    pub total_bytes: u64,
}

impl TextureFootprint {
    /// Computes the exact aligned VRAM footprint for a 2D texture.
    /// Returns `None` on zero dimensions or integer overflow.
    pub const fn compute(
        width: u32,
        height: u32,
        bpp: u32,
        include_block_linear: bool,
    ) -> Option<Self> {
        if width == 0 || height == 0 || bpp == 0 {
            return None;
        }
        let raw_row = match (width as u64).checked_mul(bpp as u64) {
            Some(v) => v,
            None => return None,
        };
        let pitch_bytes = match align_up_checked(raw_row, TURING_PITCH_ALIGN) {
            Some(v) => v,
            None => return None,
        };
        let pitch_raw = match pitch_bytes.checked_mul(height as u64) {
            Some(v) => v,
            None => return None,
        };
        let pitch_size = match align_up_checked(pitch_raw, VRAM_PAGE_ALIGN) {
            Some(v) => v,
            None => return None,
        };
        let (bl_row_stride, bl_padded_height, bl_size) = if include_block_linear {
            let bl_row = match align_up_checked(raw_row, TURING_BL_ROW_ALIGN) {
                Some(v) => v,
                None => return None,
            };
            let padded_h = match height.checked_add(TURING_BL_HEIGHT_ALIGN - 1) {
                Some(v) => v & !(TURING_BL_HEIGHT_ALIGN - 1),
                None => return None,
            };
            let bl_raw = match bl_row.checked_mul(padded_h as u64) {
                Some(v) => v,
                None => return None,
            };
            let bl_aligned = match align_up_checked(bl_raw, VRAM_PAGE_ALIGN) {
                Some(v) => v,
                None => return None,
            };
            (bl_row, padded_h, bl_aligned)
        } else {
            (0, 0, 0)
        };
        let total_bytes = match pitch_size.checked_add(bl_size) {
            Some(v) => v,
            None => return None,
        };
        Some(Self {
            width,
            height,
            bpp,
            pitch_bytes,
            pitch_size,
            bl_row_stride,
            bl_padded_height,
            bl_size,
            total_bytes,
        })
    }
}

/// Parts of one size that share the memory of the card, for example the experts of some layers of a model.
#[derive(Clone, Copy, Debug)]
pub struct PartClass {
    pub parts: usize,
    pub part_bytes: usize,
}

/// Zero-allocation variant of [`divide_parts`] that writes per-class counts into `out`.
pub fn divide_parts_into(budget: u64, classes: &[PartClass], out: &mut Vec<usize>) {
    out.clear();
    if out.capacity() < classes.len() {
        out.reserve(classes.len() - out.capacity());
    }
    const INLINE_CLASSES: usize = 16;
    let mut inline_weights = [0u128; INLINE_CLASSES];
    let total = if classes.len() <= INLINE_CLASSES {
        let mut sum = 0u128;
        for (slot, class) in inline_weights.iter_mut().zip(classes) {
            let w = class.parts as u128 * class.part_bytes as u128;
            *slot = w;
            sum += w;
        }
        sum.max(1)
    } else {
        classes
            .iter()
            .map(|c| c.parts as u128 * c.part_bytes as u128)
            .sum::<u128>()
            .max(1)
    };
    let mut rest = budget;
    for (idx, class) in classes.iter().enumerate() {
        let w = if classes.len() <= INLINE_CLASSES {
            inline_weights[idx]
        } else {
            class.parts as u128 * class.part_bytes as u128
        };
        let share = u128::from(budget) * w / total;
        let pb = class.part_bytes.max(1);
        let count = (share / pb as u128).min(class.parts as u128) as usize;
        rest -= count as u64 * class.part_bytes as u64;
        out.push(count);
    }
    for (count, class) in out.iter_mut().zip(classes) {
        let more = (rest / class.part_bytes.max(1) as u64).min((class.parts - *count) as u64);
        *count += more as usize;
        rest -= more * class.part_bytes as u64;
    }
}

/// Divides `budget` bytes between the classes and returns the number of parts for each one. A class gets the
/// share that it has in the memory for all parts. The first classes get the rest.
pub fn divide_parts(budget: u64, classes: &[PartClass]) -> Vec<usize> {
    let mut counts = Vec::with_capacity(classes.len());
    divide_parts_into(budget, classes, &mut counts);
    counts
}

/// Errors returned when computing a [`VramLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramLayoutError {
    InvalidGeometry,
    Overflow,
    InsufficientVram,
}

/// Live display geometry and policy inputs used to compute one non-overlapping [`VramLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLayoutRequest {
    /// Physical offset of UEFI GOP scanout inside BAR1 VRAM (may be non-zero, e.g. 4 KiB).
    pub fb_off: u64,
    /// Scanout pitch in bytes (`stride_px * bpp`).
    pub pitch_bytes: u64,
    /// Scanout height in rows.
    pub scanout_rows: u64,
    /// Total usable GPU VRAM ceiling (e.g. `8,000 MiB` on RTX 2070 Mobile).
    pub total_vram_bytes: u64,
    /// Page-table reservation size (`DEFAULT_PT_VRAM_BYTES` = 32 MiB).
    pub pt_bytes: u64,
    /// Minimum persistent UI surface + swapchain pool size (auto-expanded to fit swapchain).
    pub min_ui_pool_bytes: u64,
    /// Number of full-frame swapchain buffers budgeted in `ui_pool` (3 supports capture pinning).
    pub swap_slots: u32,
    /// Whether each swapchain buffer also budgets a Turing block-linear (`kind=0x06`) backing.
    pub swap_include_block_linear: bool,
}

/// Non-overlapping physical VRAM partition computed once at GPU attach / mode validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLayout {
    pub fb_off: u64,
    pub fb_bytes: u64,
    pub gop_end: u64,
    pub gop_scratch_base: u64,
    pub gop_scratch_end: u64,
    pub ui_pool_base: u64,
    pub ui_pool_end: u64,
    pub pt_vram_base: u64,
    pub pt_vram_limit: u64,
    pub vram_alloc_base: u64,
    pub vram_alloc_limit: u64,
}

impl VramLayout {
    /// Computes a strictly ordered, aligned, non-overlapping VRAM layout.
    /// Guarantees every region boundary is aligned to [`VRAM_REGION_ALIGN`] even when
    /// `fb_off` is page-aligned (e.g. `4 KiB`).
    pub fn compute(req: VramLayoutRequest) -> Result<Self, VramLayoutError> {
        if req.pitch_bytes == 0
            || req.scanout_rows == 0
            || req.pt_bytes == 0
            || req.swap_slots == 0
            || (req.fb_off & (VRAM_PAGE_ALIGN - 1)) != 0
        {
            return Err(VramLayoutError::InvalidGeometry);
        }
        let fb_bytes = req
            .pitch_bytes
            .checked_mul(req.scanout_rows)
            .ok_or(VramLayoutError::Overflow)?;
        let fb_raw_end = req
            .fb_off
            .checked_add(fb_bytes)
            .ok_or(VramLayoutError::Overflow)?;
        let gop_end =
            align_up_checked(fb_raw_end, VRAM_REGION_ALIGN).ok_or(VramLayoutError::Overflow)?;

        // Transient per-frame scratch (blur/staging) sized to at least one full scanout frame
        // and aligned to 2 MiB, strictly disjoint from persistent UI window textures.
        let scratch_need = align_up_checked(fb_bytes.max(8 << 20), VRAM_REGION_ALIGN)
            .ok_or(VramLayoutError::Overflow)?;
        let gop_scratch_base = gop_end;
        let gop_scratch_end = gop_scratch_base
            .checked_add(scratch_need)
            .ok_or(VramLayoutError::Overflow)?;

        // Persistent UI surface pool: must at minimum fit `swap_slots` full-screen swap targets
        // (including optional block-linear backing) plus room for retained window textures.
        let scanout_w_est = (req.pitch_bytes / 4).max(1);
        let scanout_w_u32 = u32::try_from(scanout_w_est).map_err(|_| VramLayoutError::Overflow)?;
        let scanout_h_u32 =
            u32::try_from(req.scanout_rows).map_err(|_| VramLayoutError::Overflow)?;
        let one_swap = TextureFootprint::compute(
            scanout_w_u32,
            scanout_h_u32,
            4,
            req.swap_include_block_linear,
        )
        .ok_or(VramLayoutError::Overflow)?;
        let swap_total = one_swap
            .total_bytes
            .checked_mul(req.swap_slots as u64)
            .ok_or(VramLayoutError::Overflow)?;
        // Reserve at least 2x full-screen extra headroom for retained native/guest window textures.
        let win_headroom = one_swap
            .total_bytes
            .checked_mul(2)
            .ok_or(VramLayoutError::Overflow)?;
        let ui_min_required = swap_total
            .checked_add(win_headroom)
            .ok_or(VramLayoutError::Overflow)?;
        let ui_pool_bytes = align_up_checked(
            req.min_ui_pool_bytes.max(ui_min_required),
            VRAM_REGION_ALIGN,
        )
        .ok_or(VramLayoutError::Overflow)?;
        let ui_pool_base = gop_scratch_end;
        let ui_pool_end = ui_pool_base
            .checked_add(ui_pool_bytes)
            .ok_or(VramLayoutError::Overflow)?;

        let pt_bytes =
            align_up_checked(req.pt_bytes, VRAM_REGION_ALIGN).ok_or(VramLayoutError::Overflow)?;
        let pt_vram_base = ui_pool_end;
        let pt_vram_limit = pt_vram_base
            .checked_add(pt_bytes)
            .ok_or(VramLayoutError::Overflow)?;

        let vram_alloc_base = pt_vram_limit;
        let vram_alloc_limit = req.total_vram_bytes;
        if vram_alloc_base >= vram_alloc_limit {
            return Err(VramLayoutError::InsufficientVram);
        }

        Ok(Self {
            fb_off: req.fb_off,
            fb_bytes,
            gop_end,
            gop_scratch_base,
            gop_scratch_end,
            ui_pool_base,
            ui_pool_end,
            pt_vram_base,
            pt_vram_limit,
            vram_alloc_base,
            vram_alloc_limit,
        })
    }

    /// Returns `true` if physical range `[phys .. phys + size)` is page-aligned and lies
    /// strictly inside the fixed GOP + transient scratch + UI pool reservation below page tables.
    pub fn covers_fixed_ui_range(&self, phys: u64, size: u64) -> bool {
        if size == 0 || (phys & (VRAM_PAGE_ALIGN - 1)) != 0 {
            return false;
        }
        let Some(end) = phys.checked_add(size) else {
            return false;
        };
        end <= self.pt_vram_base
    }

    /// Size of the transient per-frame GOP scratch region in bytes.
    pub const fn gop_scratch_bytes(&self) -> u64 {
        self.gop_scratch_end - self.gop_scratch_base
    }

    /// Size of the persistent UI surface & swapchain pool in bytes.
    pub const fn ui_pool_bytes(&self) -> u64 {
        self.ui_pool_end - self.ui_pool_base
    }

    /// Size of the main compute/LLM VRAM arena in bytes.
    pub const fn arena_bytes(&self) -> u64 {
        self.vram_alloc_limit - self.vram_alloc_base
    }

    /// Streams a compact JSON summary of this layout directly into `out` with zero temporary strings.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            r#"{{"fb_off":{},"fb_bytes":{},"gop_end":{},"gop_scratch_base":{},"gop_scratch_end":{},"ui_pool_base":{},"ui_pool_end":{},"pt_vram_base":{},"pt_vram_limit":{},"vram_alloc_base":{},"vram_alloc_limit":{}}}"#,
            self.fb_off,
            self.fb_bytes,
            self.gop_end,
            self.gop_scratch_base,
            self.gop_scratch_end,
            self.ui_pool_base,
            self.ui_pool_end,
            self.pt_vram_base,
            self.pt_vram_limit,
            self.vram_alloc_base,
            self.vram_alloc_limit,
        );
    }
}

/// Generation-tagged handle uniquely identifying one [`UiVramPool`] allocation across GPU
/// detach/reattach cycles (so a late `Drop` from an older pool generation can never free or
/// retire an allocation belonging to a freshly created pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramAllocHandle {
    pub pool_gen: u64,
    pub id: u64,
}

/// Opaque handle to one persistent UI VRAM allocation inside [`UiVramPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramAllocation {
    pub id: u64,
    pub pool_gen: u64,
    pub phys_offset: u64,
    pub size: u64,
    pub backing_gen: u64,
}

impl VramAllocation {
    pub const fn handle(self) -> VramAllocHandle {
        VramAllocHandle {
            pool_gen: self.pool_gen,
            id: self.id,
        }
    }
}

/// Allocation errors returned by [`UiVramPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramAllocError {
    InvalidRequest,
    OutOfSpace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeSpan {
    start: u64,
    size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetiredSpan {
    start: u64,
    size: u64,
    retire_after_gpu_fence: u64,
    pinned_slot: Option<usize>,
}

#[inline]
fn live_hash_slot(id: u64, mask: usize) -> usize {
    ((id.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 32) as usize & mask
}

/// Snapshot of [`UiVramPool`] accounting metrics for telemetry and status JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiVramPoolStats {
    pub generation: u64,
    pub base: u64,
    pub capacity: u64,
    pub free_bytes: u64,
    pub live_bytes: u64,
    pub pending_retire_bytes: u64,
    pub live_count: usize,
    pub pending_retire_count: usize,
    pub free_fragment_count: usize,
}

impl UiVramPoolStats {
    /// Streams this pool stats snapshot as JSON into `out` with zero intermediate allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            r#"{{"generation":{},"base":{},"capacity":{},"free_bytes":{},"live_bytes":{},"pending_retire_bytes":{},"live_count":{},"pending_retire_count":{},"free_fragment_count":{}}}"#,
            self.generation,
            self.base,
            self.capacity,
            self.free_bytes,
            self.live_bytes,
            self.pending_retire_bytes,
            self.live_count,
            self.pending_retire_count,
            self.free_fragment_count,
        );
    }
}

/// Coalescing free-list VRAM allocator for persistent UI swapchain targets and window textures.
///
/// Guarantees:
/// - Atomic failure: failed allocations leave all active allocations and prior mode intact.
/// - Deferred release: retired allocations stay reserved until BOTH `gpu_completed_fence >=
///   retire_after_gpu_fence` AND any pinned capture slot has `pin_count == 0`.
/// - Zero leak across repeated resize/close cycles: adjacent free spans coalesce immediately.
pub struct UiVramPool {
    generation: u64,
    base: u64,
    capacity: u64,
    next_id: u64,
    free_bytes: u64,
    live_bytes: u64,
    pending_retire_bytes: u64,
    min_retire_fence: u64,
    free: Vec<FreeSpan>,
    live_ids: Vec<u64>,
    live_spans: Vec<FreeSpan>,
    live_hash: Vec<u32>,
    retired: Vec<RetiredSpan>,
}

impl UiVramPool {
    pub fn new(base: u64, capacity: u64) -> Self {
        let mut free = Vec::new();
        if capacity > 0 {
            free.push(FreeSpan {
                start: base,
                size: capacity,
            });
        }
        Self {
            generation: NEXT_POOL_GEN.fetch_add(1, Ordering::Relaxed),
            base,
            capacity,
            next_id: 1,
            free_bytes: capacity,
            live_bytes: 0,
            pending_retire_bytes: 0,
            min_retire_fence: u64::MAX,
            free,
            live_ids: Vec::new(),
            live_spans: Vec::new(),
            live_hash: Vec::new(),
            retired: Vec::new(),
        }
    }

    /// Creates a [`UiVramPool`] with pre-reserved tracking tables so steady-state alloc/retire/reclaim
    /// cycles perform zero heap allocations from creation onward.
    pub fn new_with_capacity(
        base: u64,
        capacity: u64,
        max_live: usize,
        max_retired: usize,
        max_free_spans: usize,
    ) -> Self {
        let mut pool = Self::new(base, capacity);
        pool.reserve_capacity(max_live, max_retired, max_free_spans);
        pool
    }

    /// Pre-allocates internal tracking vectors so steady-state alloc/retire/reclaim traffic
    /// performs zero heap allocations.
    pub fn reserve_capacity(&mut self, max_live: usize, max_retired: usize, max_free_spans: usize) {
        self.live_ids
            .reserve(max_live.saturating_sub(self.live_ids.len()));
        self.live_spans
            .reserve(max_live.saturating_sub(self.live_spans.len()));
        let want_hash = (max_live.max(16).saturating_mul(2)).next_power_of_two();
        if want_hash > self.live_hash.len() {
            self.rebuild_live_hash(want_hash);
        }
        self.retired
            .reserve(max_retired.saturating_sub(self.retired.len()));
        self.free
            .reserve(max_free_spans.saturating_sub(self.free.len()));
    }

    fn rebuild_live_hash(&mut self, table_len: usize) {
        self.live_hash.clear();
        self.live_hash.resize(table_len, 0);
        let mask = table_len - 1;
        for (pos, &id) in self.live_ids.iter().enumerate() {
            let mut slot = live_hash_slot(id, mask);
            while self.live_hash[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.live_hash[slot] = (pos + 1) as u32;
        }
    }

    fn push_live(&mut self, id: u64, span: FreeSpan) {
        let pos = self.live_ids.len();
        self.live_ids.push(id);
        self.live_spans.push(span);
        if self.live_ids.len().saturating_mul(2) >= self.live_hash.len() {
            let new_len = (self.live_ids.len().max(16).saturating_mul(2)).next_power_of_two();
            self.rebuild_live_hash(new_len);
        } else {
            let mask = self.live_hash.len() - 1;
            let mut slot = live_hash_slot(id, mask);
            while self.live_hash[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.live_hash[slot] = (pos + 1) as u32;
        }
    }

    fn remove_live(&mut self, alloc_id: u64) -> Option<FreeSpan> {
        if self.live_hash.is_empty() {
            return None;
        }
        let mask = self.live_hash.len() - 1;
        let mut slot = live_hash_slot(alloc_id, mask);
        let pos = loop {
            let entry = self.live_hash[slot];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if self.live_ids[idx] == alloc_id {
                break idx;
            }
            slot = (slot + 1) & mask;
        };

        // Backward-shift delete (tombstone-free) before mutating `live_ids`.
        let mut hole = slot;
        let mut cur = (slot + 1) & mask;
        loop {
            let entry = self.live_hash[cur];
            if entry == 0 {
                self.live_hash[hole] = 0;
                break;
            }
            let ideal = live_hash_slot(self.live_ids[(entry - 1) as usize], mask);
            if (hole.wrapping_sub(ideal) & mask) < (cur.wrapping_sub(ideal) & mask) {
                self.live_hash[hole] = entry;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }

        self.live_ids.swap_remove(pos);
        let span = self.live_spans.swap_remove(pos);
        if pos < self.live_ids.len() {
            let moved_id = self.live_ids[pos];
            let old_entry = (self.live_ids.len() + 1) as u32;
            let mut s = live_hash_slot(moved_id, mask);
            while self.live_hash[s] != old_entry {
                s = (s + 1) & mask;
            }
            self.live_hash[s] = (pos + 1) as u32;
        }
        Some(span)
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn base(&self) -> u64 {
        self.base
    }

    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Atomically reserves an aligned persistent VRAM slice.
    /// On failure, zero existing allocations or free spans are modified.
    pub fn alloc(
        &mut self,
        size: u64,
        align: u64,
        backing_gen: u64,
    ) -> Result<VramAllocation, VramAllocError> {
        let align = align.max(VRAM_PAGE_ALIGN);
        if size == 0 || !align.is_power_of_two() {
            return Err(VramAllocError::InvalidRequest);
        }
        let need = align_up_checked(size, VRAM_PAGE_ALIGN).ok_or(VramAllocError::InvalidRequest)?;
        if need > self.free_bytes {
            return Err(VramAllocError::OutOfSpace);
        }
        let mask = align - 1;

        // First-fit scan over address-sorted coalesced free spans.
        for idx in 0..self.free.len() {
            let span = self.free[idx];
            if span.size < need {
                continue;
            }
            let span_end = span.start.saturating_add(span.size);
            let aligned_start = if (span.start & mask) == 0 {
                span.start
            } else {
                let Some(bumped) = span.start.checked_add(mask) else {
                    continue;
                };
                bumped & !mask
            };
            let Some(alloc_end) = aligned_start.checked_add(need) else {
                continue;
            };
            if alloc_end <= span_end {
                let prefix = aligned_start - span.start;
                let suffix = span_end - alloc_end;
                match (prefix > 0, suffix > 0) {
                    (false, false) => {
                        self.free.remove(idx);
                    }
                    (false, true) => {
                        self.free[idx] = FreeSpan {
                            start: alloc_end,
                            size: suffix,
                        };
                    }
                    (true, false) => {
                        self.free[idx].size = prefix;
                    }
                    (true, true) => {
                        self.free[idx].size = prefix;
                        self.free.insert(
                            idx + 1,
                            FreeSpan {
                                start: alloc_end,
                                size: suffix,
                            },
                        );
                    }
                }
                let alloc = VramAllocation {
                    id: self.next_id,
                    pool_gen: self.generation,
                    phys_offset: aligned_start,
                    size: need,
                    backing_gen,
                };
                self.next_id = self.next_id.wrapping_add(1).max(1);
                self.push_live(
                    alloc.id,
                    FreeSpan {
                        start: aligned_start,
                        size: need,
                    },
                );
                self.free_bytes -= need;
                self.live_bytes += need;
                return Ok(alloc);
            }
        }
        Err(VramAllocError::OutOfSpace)
    }

    /// Zero-allocation variant of [`Self::alloc_bundle`] that reuses `out`.
    /// On failure, every earlier slice acquired in this call is rolled back and `out` is cleared.
    pub fn alloc_bundle_into(
        &mut self,
        requests: &[(u64, u64)],
        backing_gen: u64,
        out: &mut Vec<VramAllocation>,
    ) -> Result<(), VramAllocError> {
        out.clear();
        if out.capacity() < requests.len() {
            out.reserve(requests.len() - out.capacity());
        }
        for &(size, align) in requests {
            match self.alloc(size, align, backing_gen) {
                Ok(a) => out.push(a),
                Err(e) => {
                    while let Some(rollback) = out.pop() {
                        self.free_immediate_lifo(rollback.id);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Atomically allocates a full multi-slice bundle (e.g. a new display mode's swapchain or
    /// pitch + block-linear texture pair). If any slice fails, every earlier slice in this call
    /// is rolled back immediately so the active display mode/surface stays intact.
    pub fn alloc_bundle(
        &mut self,
        requests: &[(u64, u64)],
        backing_gen: u64,
    ) -> Result<Vec<VramAllocation>, VramAllocError> {
        let mut acquired = Vec::with_capacity(requests.len());
        self.alloc_bundle_into(requests, backing_gen, &mut acquired)?;
        Ok(acquired)
    }

    /// Moves a live allocation into the deferred retirement queue.
    /// It will not be returned to the free list until `reclaim` observes both
    /// `gpu_completed_fence >= retire_after_gpu_fence` and zero capture pins on `pinned_slot`.
    pub fn retire(
        &mut self,
        alloc_id: u64,
        retire_after_gpu_fence: u64,
        pinned_slot: Option<usize>,
    ) -> bool {
        let Some(span) = self.remove_live(alloc_id) else {
            return false;
        };
        self.live_bytes -= span.size;
        self.pending_retire_bytes += span.size;
        if retire_after_gpu_fence < self.min_retire_fence {
            self.min_retire_fence = retire_after_gpu_fence;
        }
        self.retired.push(RetiredSpan {
            start: span.start,
            size: span.size,
            retire_after_gpu_fence,
            pinned_slot,
        });
        true
    }

    /// Moves a live allocation into the deferred retirement queue after verifying its pool
    /// generation (protecting against late drops from an older pool after detach/reattach).
    pub fn retire_handle(
        &mut self,
        handle: VramAllocHandle,
        retire_after_gpu_fence: u64,
        pinned_slot: Option<usize>,
    ) -> bool {
        if handle.pool_gen != self.generation || handle.id == 0 {
            return false;
        }
        self.retire(handle.id, retire_after_gpu_fence, pinned_slot)
    }

    /// Immediately rolls back a single unsubmitted live allocation (e.g. after a GPU page-table
    /// mapping failure) WITHOUT touching or reclaiming any unrelated retired spans waiting on
    /// in-flight GPU fences or capture pins.
    pub fn cancel_unsubmitted(&mut self, alloc_id: u64) -> bool {
        let Some(span) = self.remove_live(alloc_id) else {
            return false;
        };
        self.live_bytes -= span.size;
        self.return_span(span.start, span.size);
        true
    }

    /// Immediately frees ONE completed live allocation identified by its generation-tagged
    /// [`VramAllocHandle`] (e.g. a synchronously-idle `wgpu` buffer/texture destructor) WITHOUT
    /// touching or reclaiming any unrelated retired spans in the shared pool, and rejecting
    /// stale handles from older pool generations after GPU detach/reattach.
    pub fn free_live_handle(&mut self, handle: VramAllocHandle) -> bool {
        if handle.pool_gen != self.generation || handle.id == 0 {
            return false;
        }
        self.cancel_unsubmitted(handle.id)
    }

    /// Reclaims every retired allocation whose GPU fence has completed and whose optional
    /// capture slot has zero active readers, coalescing adjacent free spans.
    ///
    /// Fail-closed: if `pinned_slot` is out of bounds for `slot_capture_pins`, the span
    /// remains retired rather than treating a missing slot entry as unpinned.
    pub fn reclaim(&mut self, gpu_completed_fence: u64, slot_capture_pins: &[u32]) -> usize {
        if self.retired.is_empty() || gpu_completed_fence < self.min_retire_fence {
            return 0;
        }
        let mut reclaimed = 0usize;
        let mut next_min_fence = u64::MAX;
        let mut i = 0;
        while i < self.retired.len() {
            let r = self.retired[i];
            let fence_done = gpu_completed_fence >= r.retire_after_gpu_fence;
            let unpinned = match r.pinned_slot {
                Some(slot) => slot_capture_pins.get(slot).is_some_and(|&pins| pins == 0),
                None => true,
            };
            if fence_done && unpinned {
                let removed = self.retired.swap_remove(i);
                self.pending_retire_bytes -= removed.size;
                self.return_span(removed.start, removed.size);
                reclaimed += 1;
            } else {
                if r.retire_after_gpu_fence < next_min_fence {
                    next_min_fence = r.retire_after_gpu_fence;
                }
                i += 1;
            }
        }
        self.min_retire_fence = next_min_fence;
        reclaimed
    }

    /// Clamps any retired spans waiting on an aborted (never-queued) GPU fence down to
    /// `fallback_fence` so cancelled frames never wedge VRAM reclamation.
    pub fn clamp_aborted_fence(&mut self, aborted_fence: u64, fallback_fence: u64) {
        let mut next_min = u64::MAX;
        for r in &mut self.retired {
            if r.retire_after_gpu_fence == aborted_fence {
                r.retire_after_gpu_fence = fallback_fence;
            }
            if r.retire_after_gpu_fence < next_min {
                next_min = r.retire_after_gpu_fence;
            }
        }
        self.min_retire_fence = next_min;
    }

    fn free_immediate_lifo(&mut self, alloc_id: u64) {
        let _ = self.cancel_unsubmitted(alloc_id);
    }

    fn return_span(&mut self, start: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.free_bytes += size;
        let pos = self.free.partition_point(|s| s.start < start);
        let end = start + size;
        let merge_prev = pos > 0 && self.free[pos - 1].start + self.free[pos - 1].size == start;
        let merge_next = pos < self.free.len() && end == self.free[pos].start;
        match (merge_prev, merge_next) {
            (true, true) => {
                let next_size = self.free[pos].size;
                self.free[pos - 1].size += size + next_size;
                self.free.remove(pos);
            }
            (true, false) => {
                self.free[pos - 1].size += size;
            }
            (false, true) => {
                self.free[pos].start = start;
                self.free[pos].size += size;
            }
            (false, false) => {
                self.free.insert(pos, FreeSpan { start, size });
            }
        }
    }

    #[inline]
    pub const fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    #[inline]
    pub const fn pending_retire_bytes(&self) -> u64 {
        self.pending_retire_bytes
    }

    #[inline]
    pub const fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_ids.len()
    }

    #[inline]
    pub fn pending_retire_count(&self) -> usize {
        self.retired.len()
    }

    #[inline]
    pub fn free_fragment_count(&self) -> usize {
        self.free.len()
    }

    /// Resolves `(phys_offset, size)` for a live generation-checked handle in O(1) time without
    /// modifying pool state or allocating.
    #[inline]
    pub fn query_live_span(&self, handle: VramAllocHandle) -> Option<(u64, u64)> {
        if handle.pool_gen != self.generation || handle.id == 0 || self.live_hash.is_empty() {
            return None;
        }
        let mask = self.live_hash.len() - 1;
        let mut slot = live_hash_slot(handle.id, mask);
        loop {
            let entry = self.live_hash[slot];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if self.live_ids[idx] == handle.id {
                let s = self.live_spans[idx];
                return Some((s.start, s.size));
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Returns a compact accounting snapshot of this pool.
    #[inline]
    pub fn stats(&self) -> UiVramPoolStats {
        UiVramPoolStats {
            generation: self.generation,
            base: self.base,
            capacity: self.capacity,
            free_bytes: self.free_bytes,
            live_bytes: self.live_bytes,
            pending_retire_bytes: self.pending_retire_bytes,
            live_count: self.live_ids.len(),
            pending_retire_count: self.retired.len(),
            free_fragment_count: self.free.len(),
        }
    }
}

/// Compacts a strided `stride_px * height` pixel buffer in place into contiguous `width * height`
/// pixels with zero heap allocations. Uses non-overlapping `memcpy` (`split_at_mut`) on all rows
/// where destination and source do not overlap. Returns `Some(width * height)` on success or
/// `None` when `width > stride_px`, dimensions overflow, or `buf.len() < stride_px * height`.
#[inline]
pub fn compact_strided_pixels_in_place(
    buf: &mut [u32],
    width: usize,
    height: usize,
    stride_px: usize,
) -> Option<usize> {
    if width > stride_px {
        return None;
    }
    let strided_len = stride_px.checked_mul(height)?;
    if buf.len() < strided_len {
        return None;
    }
    let packed_len = width.checked_mul(height)?;
    if stride_px == width || height <= 1 || width == 0 {
        return Some(packed_len);
    }
    for row in 1..height {
        let src_start = row * stride_px;
        let dst_start = row * width;
        if dst_start + width <= src_start {
            let (dst_half, src_half) = buf.split_at_mut(src_start);
            dst_half[dst_start..dst_start + width].copy_from_slice(&src_half[..width]);
        } else {
            buf.copy_within(src_start..src_start + width, dst_start);
        }
    }
    Some(packed_len)
}

/// Copies a strided `stride_px * height` pixel buffer directly into a packed `width * height`
/// destination slice in a single non-overlapping pass with zero heap allocations.
/// Returns `Some(width * height)` on success or `None` when geometry is invalid or slices are short.
#[inline]
pub fn copy_strided_pixels_into(
    dst: &mut [u32],
    src: &[u32],
    width: usize,
    height: usize,
    stride_px: usize,
) -> Option<usize> {
    if width > stride_px {
        return None;
    }
    let strided_len = stride_px.checked_mul(height)?;
    let packed_len = width.checked_mul(height)?;
    if src.len() < strided_len || dst.len() < packed_len {
        return None;
    }
    if packed_len == 0 {
        return Some(0);
    }
    if stride_px == width {
        dst[..packed_len].copy_from_slice(&src[..packed_len]);
        return Some(packed_len);
    }
    for (dst_row, src_row) in dst[..packed_len]
        .chunks_exact_mut(width)
        .zip(src[..strided_len].chunks_exact(stride_px))
    {
        dst_row.copy_from_slice(&src_row[..width]);
    }
    Some(packed_len)
}

/// Packs a `0x00RR_GGBB` glass tint color into framebuffer native channel order (`BGRX` or `RGBX`).
#[inline]
pub const fn pack_rgb_tint(tint_rgb: u32, is_bgrx: bool) -> u32 {
    let r = (tint_rgb >> 16) & 0xFF;
    let g = (tint_rgb >> 8) & 0xFF;
    let b = tint_rgb & 0xFF;
    if is_bgrx {
        b | (g << 8) | (r << 16)
    } else {
        r | (g << 8) | (b << 16)
    }
}

/// Tail QMD mutation required before launching one dense GPU LLM forward token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseTailPatchKind {
    /// Tail already chains into `output_norm -> lm_head -> argmax`; only write 4-byte `release0` payload.
    PatchArgmaxSemOnly,
    /// Re-arm `last_layer_down -> output_norm`, clear `down.release0`, and write `argmax` 4-byte payload.
    WireLogitsAndArgmaxSem,
    /// Clear `last_layer_down.dependent`, arm `down.release0(sem_va, target)` for prefill mode.
    WireNoLogitsDownSem,
    /// Tail already terminates at `last_layer_down`; only write 4-byte `down.release0` payload.
    PatchDownSemOnly,
}

/// Pure layout descriptor for incremental dense GPU QMD patching (`nvgpu_llm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseQmdPatchArgs<'a> {
    /// Base GPU virtual address of the QMD pipeline resident in VRAM.
    pub graph_vram_va: u64,
    /// Base GPU virtual address of the CPU-writable coherent sysmem QMD shadow.
    pub graph_sys_va: u64,
    /// Byte offset of the `tok` parameter word in the embedding QMD cbuf0.
    pub tok_patch_off: usize,
    /// Per-layer byte offsets of the `pos` parameter word in RoPE QMDs.
    pub rope_pos_offs: &'a [usize],
    /// Per-layer byte offsets of the `seq_len` parameter word in GQA attention QMDs.
    pub attn_seq_offs: &'a [usize],
    /// Byte offset of the final transformer layer's `ffn_down` QMD slot.
    pub down_off: usize,
    /// Byte offset of the `argmax` QMD slot.
    pub argmax_off: usize,
    /// Byte offset of `RELEASE0_PAYLOAD` within a 256-byte `QMDV02_03`.
    pub rel0_payload_off: usize,
}

/// Result of planning minimal dense GPU QMD DMA patches for one forward token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseTailPatchPlan {
    /// Tail QMD mutation that must be applied to the sysmem QMD shadow before DMA.
    pub kind: DenseTailPatchKind,
    /// Next value of `tail_with_logits` to commit only after patch + DMA succeed.
    pub next_tail_with_logits: bool,
    /// Next value of `down_release_armed` to commit only after patch + DMA succeed.
    pub next_down_release_armed: bool,
}

/// Populates `patch_copies` with the exact minimal `(dst_vram_va, src_sys_va, byte_len)` DMA spans
/// for one dense GPU LLM token and returns the fail-closed next tail state to commit after DMA.
pub fn plan_dense_qmd_patches(
    args: &DenseQmdPatchArgs<'_>,
    compute_logits: bool,
    tail_with_logits: bool,
    down_release_armed: bool,
    patch_copies: &mut Vec<(u64, u64, usize)>,
) -> DenseTailPatchPlan {
    patch_copies.clear();
    let gv = args.graph_vram_va;
    let sv = args.graph_sys_va;
    let mut push_span = |off: usize, len: usize| {
        let o = off as u64;
        patch_copies.push((gv + o, sv + o, len));
    };

    push_span(args.tok_patch_off, 4);
    for &off in args.rope_pos_offs {
        push_span(off, 4);
    }
    for &off in args.attn_seq_offs {
        push_span(off, 4);
    }

    if compute_logits {
        let (kind, next_tail, next_down) = if !tail_with_logits {
            push_span(args.down_off, 256);
            (DenseTailPatchKind::WireLogitsAndArgmaxSem, true, false)
        } else {
            (
                DenseTailPatchKind::PatchArgmaxSemOnly,
                tail_with_logits,
                down_release_armed,
            )
        };
        push_span(args.argmax_off + args.rel0_payload_off, 4);
        DenseTailPatchPlan {
            kind,
            next_tail_with_logits: next_tail,
            next_down_release_armed: next_down,
        }
    } else if tail_with_logits || !down_release_armed {
        push_span(args.down_off, 256);
        DenseTailPatchPlan {
            kind: DenseTailPatchKind::WireNoLogitsDownSem,
            next_tail_with_logits: false,
            next_down_release_armed: true,
        }
    } else {
        push_span(args.down_off + args.rel0_payload_off, 4);
        DenseTailPatchPlan {
            kind: DenseTailPatchKind::PatchDownSemOnly,
            next_tail_with_logits: false,
            next_down_release_armed: true,
        }
    }
}

/// Number of 32-bit pushbuffer words for one `TURING_DMA_COPY_A (0xC5B5)` linear DMA transfer.
pub const C5B5_COPY_WORDS: usize = 9;
/// Number of 32-bit pushbuffer words for one `TURING_DMA_COPY_A (0xC5B5)` semaphore release.
pub const C5B5_SEM_WORDS: usize = 6;
/// Maximum byte length of one linear `TURING_DMA_COPY_A (0xC5B5)` copy command (1 GiB).
pub const C5B5_MAX_COPY_CHUNK: usize = 1 << 30;
/// Seed slice copied once from host staging into VRAM before VRAM-to-VRAM zero replication.
/// Sized at 2 MiB to stay resident inside GPU L2 while saturating GDDR6 write bandwidth.
pub const VRAM_ZERO_SEED_BYTES: usize = 2 << 20;
/// Maximum VRAM-to-VRAM seed replication copies packed into one async copy-engine batch (`64 MiB`).
pub const VRAM_ZERO_BATCH_COPIES: usize = 32;

/// Fills `out` with up to `out.len()` disjoint `(dst_va, seed_va, chunk_len)` copies replicating
/// a pre-zeroed VRAM seed `[seed_va .. seed_va + seed_len)` across `[dst_va .. dst_va + len)`.
/// Returns `(copy_count, bytes_covered)`.
#[inline]
pub fn fill_vram_seed_copies(
    dst_va: u64,
    seed_va: u64,
    seed_len: usize,
    len: usize,
    out: &mut [(u64, u64, usize)],
) -> (usize, usize) {
    if seed_len == 0 || len == 0 || out.is_empty() {
        return (0, 0);
    }
    let mut off = 0usize;
    let mut count = 0usize;
    while off < len && count < out.len() {
        let chunk = (len - off).min(seed_len);
        out[count] = (dst_va + off as u64, seed_va, chunk);
        off += chunk;
        count += 1;
    }
    (count, off)
}
/// GSP r570 command/message queue page size in bytes.
pub const GSP_PAGE_BYTES: usize = 4096;
/// GSP r570 message envelope header size in bytes (`0x30`).
pub const GSP_MSG_HDR_BYTES: usize = 0x30;
/// GSP r570 `rpc_message_header_v03_00` size in bytes (`0x20`).
pub const GSP_RPC_HDR_BYTES: usize = 0x20;
/// Maximum page count of a single GSP r570 command queue record.
pub const GSP_MSG_MAX_PAGES_LIMIT: usize = 16;

const C5B5_HDR_OFFSET_IN_4: u32 = (2u32 << 28) | (4u32 << 16) | (4u32 << 13) | (0x0400 >> 2);
const C5B5_HDR_LINE_LEN_1: u32 = (2u32 << 28) | (1u32 << 16) | (4u32 << 13) | (0x0418 >> 2);
const C5B5_HDR_LAUNCH_1: u32 = (2u32 << 28) | (1u32 << 16) | (4u32 << 13) | (0x0300 >> 2);
const C5B5_HDR_SEM_A_3: u32 = (2u32 << 28) | (3u32 << 16) | (4u32 << 13) | (0x0240 >> 2);
const C5B5_LAUNCH_PITCH_LINEAR: u32 = 2 | (1 << 2) | (1 << 7) | (1 << 8);
const C5B5_LAUNCH_SEM_RELEASE: u32 = (1 << 2) | (1 << 3);

/// Appends one `TURING_DMA_COPY_A (0xC5B5)` linear DMA copy command (9 words) into `pb` at `*len`
/// with zero heap allocations. Returns `false` if `pb` lacks space for 9 words.
#[inline]
pub fn push_c5b5_copy_cmd(
    pb: &mut [u32],
    len: &mut usize,
    dst_va: u64,
    src_va: u64,
    bytes: u32,
) -> bool {
    let end = match len.checked_add(C5B5_COPY_WORDS) {
        Some(e) if e <= pb.len() => e,
        _ => return false,
    };
    let s = &mut pb[*len..end];
    s[0] = C5B5_HDR_OFFSET_IN_4;
    s[1] = (src_va >> 32) as u32;
    s[2] = src_va as u32;
    s[3] = (dst_va >> 32) as u32;
    s[4] = dst_va as u32;
    s[5] = C5B5_HDR_LINE_LEN_1;
    s[6] = bytes;
    s[7] = C5B5_HDR_LAUNCH_1;
    s[8] = C5B5_LAUNCH_PITCH_LINEAR;
    *len = end;
    true
}

/// Appends one `TURING_DMA_COPY_A (0xC5B5)` semaphore release command (6 words) into `pb` at
/// `*len` with zero heap allocations. Returns `false` if `pb` lacks space for 6 words.
#[inline]
pub fn push_c5b5_sem_release(pb: &mut [u32], len: &mut usize, sem_va: u64, target: u32) -> bool {
    let end = match len.checked_add(C5B5_SEM_WORDS) {
        Some(e) if e <= pb.len() => e,
        _ => return false,
    };
    let s = &mut pb[*len..end];
    s[0] = C5B5_HDR_SEM_A_3;
    s[1] = (sem_va >> 32) as u32;
    s[2] = sem_va as u32;
    s[3] = target;
    s[4] = C5B5_HDR_LAUNCH_1;
    s[5] = C5B5_LAUNCH_SEM_RELEASE;
    *len = end;
    true
}

/// Encodes a contiguous run of `count` Turing `NV_MMU_VER2_PTE` entries into `out` with zero heap
/// allocations. `base_pte` is the encoded first entry (bit 0 set), `page_step` is the 4 KiB-aligned
/// physical stride (`0x1000` for 4 KiB pages or `2 MiB` for huge pages), and `entry_stride` is `8`
/// (4 KiB SPT) or `16` (2 MiB PD0 with zeroed upper 8 bytes). Returns `Some(count * entry_stride)`
/// on success or `None` on invalid stride/alignment/buffer/PA-limit overflow.
pub fn encode_turing_pte_run(
    out: &mut [u8],
    base_pte: u64,
    count: usize,
    page_step: u64,
    entry_stride: usize,
) -> Option<usize> {
    if (entry_stride != 8 && entry_stride != 16)
        || (page_step & (VRAM_PAGE_ALIGN - 1)) != 0
        || (base_pte & 1) == 0
    {
        return None;
    }
    let byte_len = count.checked_mul(entry_stride)?;
    if out.len() < byte_len {
        return None;
    }
    if count == 0 {
        return Some(0);
    }
    // Physical address bits live at [42:8] for Turing's 47-bit PA space (`pa >> 4 < 1 << 43`).
    const PA_FIELD_MASK: u64 = 0x00FF_FFFF_FFFF_FF00;
    const TURING_PA_SHIFTED_LIMIT: u64 = 1u64 << 43;
    let base_pa_shifted = base_pte & PA_FIELD_MASK;
    let step_shifted = page_step >> 4;
    let last_delta = ((count - 1) as u64).checked_mul(step_shifted)?;
    let end_pa_shifted = base_pa_shifted.checked_add(last_delta)?;
    if end_pa_shifted >= TURING_PA_SHIFTED_LIMIT {
        return None;
    }

    let mut cur_pte = base_pte;
    if entry_stride == 16 {
        let (slots, _) = out[..byte_len].as_chunks_mut::<16>();
        for slot in slots {
            let le = cur_pte.to_le_bytes();
            slot[..8].copy_from_slice(&le);
            slot[8..16].fill(0);
            cur_pte += step_shifted;
        }
    } else {
        let (slots, _) = out[..byte_len].as_chunks_mut::<8>();
        for slot in slots {
            *slot = cur_pte.to_le_bytes();
            cur_pte += step_shifted;
        }
    }
    Some(byte_len)
}

/// Computes the folded 32-bit XOR checksum used by NVIDIA GSP r570 command/message queue records.
#[inline]
pub fn gsp_rpc_checksum(buf: &[u8]) -> u32 {
    let mut acc = 0u64;
    let (chunks, _) = buf.as_chunks::<8>();
    for &chunk in chunks {
        acc ^= u64::from_le_bytes(chunk);
    }
    ((acc >> 32) as u32) ^ (acc as u32)
}

/// Encodes one 4 KiB-aligned NVIDIA GSP r570 command queue RPC record (`prefix || body`) into `out`,
/// reusing its backing capacity across calls (zero steady-state heap allocations). Returns
/// `Some(total_len)` on success or `None` if the combined payload exceeds [`GSP_MSG_MAX_PAGES_LIMIT`].
pub fn encode_gsp_rpc_record(
    out: &mut Vec<u8>,
    seq: u32,
    func: u32,
    prefix: &[u8],
    body: &[u8],
) -> Option<usize> {
    const NV_VGPU_MSG_SIGNATURE_VALID: u32 = 0x4350_5256;
    const NV_VGPU_MSG_RESULT_RPC_PENDING: u32 = 0xFFFF_FFFF;

    let payload_len = prefix.len().checked_add(body.len())?;
    let rpc_len = GSP_RPC_HDR_BYTES.checked_add(payload_len)?;
    let raw_len = GSP_MSG_HDR_BYTES.checked_add(rpc_len)?;
    let total_len = raw_len.checked_add(GSP_PAGE_BYTES - 1)? & !(GSP_PAGE_BYTES - 1);
    let elem_count = total_len / GSP_PAGE_BYTES;
    if elem_count == 0 || elem_count > GSP_MSG_MAX_PAGES_LIMIT {
        return None;
    }

    if out.len() < total_len {
        out.resize(total_len, 0);
    }
    let msg = &mut out[..total_len];
    let hdr_end = GSP_MSG_HDR_BYTES + GSP_RPC_HDR_BYTES;
    msg[..hdr_end].fill(0);
    msg[36..40].copy_from_slice(&seq.to_le_bytes());
    msg[40..44].copy_from_slice(&(elem_count as u32).to_le_bytes());
    msg[0x30..0x34].copy_from_slice(&(3u32 << 24).to_le_bytes());
    msg[0x34..0x38].copy_from_slice(&NV_VGPU_MSG_SIGNATURE_VALID.to_le_bytes());
    msg[0x38..0x3C].copy_from_slice(&(rpc_len as u32).to_le_bytes());
    msg[0x3C..0x40].copy_from_slice(&func.to_le_bytes());
    msg[0x40..0x44].copy_from_slice(&NV_VGPU_MSG_RESULT_RPC_PENDING.to_le_bytes());
    msg[0x44..0x48].copy_from_slice(&NV_VGPU_MSG_RESULT_RPC_PENDING.to_le_bytes());

    let p_end = hdr_end + prefix.len();
    if !prefix.is_empty() {
        msg[hdr_end..p_end].copy_from_slice(prefix);
    }
    let b_end = p_end + body.len();
    if !body.is_empty() {
        msg[p_end..b_end].copy_from_slice(body);
    }
    if b_end < total_len {
        msg[b_end..total_len].fill(0);
    }
    let csum = gsp_rpc_checksum(msg);
    msg[32..36].copy_from_slice(&csum.to_le_bytes());
    Some(total_len)
}

/// Decodes streamed UTF-8 token bytes directly into `out`, preserving incomplete trailing multi-byte
/// sequences in `pending` and replacing invalid sequences with `U+FFFD`. Fast-paths valid UTF-8 when
/// `pending` is empty without copying through `pending` or allocating an intermediate `String`.
pub fn push_utf8_stream_into(pending: &mut Vec<u8>, bytes: &[u8], out: &mut String) {
    if pending.is_empty() {
        if bytes.is_empty() {
            return;
        }
        if let Ok(valid) = core::str::from_utf8(bytes) {
            out.push_str(valid);
            return;
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            match core::str::from_utf8(rest) {
                Ok(valid) => {
                    out.push_str(valid);
                    return;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(s) = core::str::from_utf8(&rest[..valid_len]) {
                            out.push_str(s);
                        }
                        rest = &rest[valid_len..];
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        rest = &rest[err_len..];
                    } else {
                        pending.extend_from_slice(rest);
                        return;
                    }
                }
            }
        }
        return;
    }

    pending.extend_from_slice(bytes);
    let mut pos = 0usize;
    while pos < pending.len() {
        match core::str::from_utf8(&pending[pos..]) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                return;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    if let Ok(s) = core::str::from_utf8(&pending[pos..pos + valid_len]) {
                        out.push_str(s);
                    }
                    pos += valid_len;
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pos += err_len;
                } else {
                    break;
                }
            }
        }
    }
    if pos >= pending.len() {
        pending.clear();
    } else if pos > 0 {
        let rem = pending.len() - pos;
        pending.copy_within(pos.., 0);
        pending.truncate(rem);
    }
}

/// Advances the streamed UTF-8 decoder state for discarded tokens (such as suppressed thinking
/// streams) with zero allocations and zero output writes.
pub fn discard_utf8_stream(pending: &mut Vec<u8>, bytes: &[u8]) {
    if pending.is_empty() {
        if bytes.is_empty() || core::str::from_utf8(bytes).is_ok() {
            return;
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            match core::str::from_utf8(rest) {
                Ok(_) => return,
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        rest = &rest[valid_len..];
                    }
                    if let Some(err_len) = e.error_len() {
                        rest = &rest[err_len..];
                    } else {
                        pending.extend_from_slice(rest);
                        return;
                    }
                }
            }
        }
        return;
    }

    pending.extend_from_slice(bytes);
    let mut pos = 0usize;
    while pos < pending.len() {
        match core::str::from_utf8(&pending[pos..]) {
            Ok(_) => {
                pending.clear();
                return;
            }
            Err(e) => {
                pos += e.valid_up_to();
                if let Some(err_len) = e.error_len() {
                    pos += err_len;
                } else {
                    break;
                }
            }
        }
    }
    if pos >= pending.len() {
        pending.clear();
    } else if pos > 0 {
        let rem = pending.len() - pos;
        pending.copy_within(pos.., 0);
        pending.truncate(rem);
    }
}

/// Appends `s` with JSON string escaping directly into `out` in contiguous safe-span chunks
/// (zero temporary `String` allocations; matches CranOS tool JSON escaping byte-for-byte).
pub fn push_json_escaped(out: &mut String, s: &str) {
    crate::live_surface_batch::write_json_escaped_printable(out, s);
}
