use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64};

use cranos_runtime::gpu_startup_policy::GpuStartupMode;
use cranos_runtime::vram_layout::{ACTIVE_COMPOSITOR_DEADLINE_US, UiVramPool};

use crate::sync::SpinMutex;

pub(super) const MAX_OPT_IN_UI_POOL_MIB: u32 = 64;
pub(super) const COMPOSITOR_ACTIVE_HOLD_NS: u64 = 250_000_000;
pub(super) const MIN_CHUNK_DEADLINE_US: u64 = 1_000;
pub(super) const MAX_CHUNK_DEADLINE_US: u64 = 64_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramPoolMode {
    /// LLM active in `[vram_alloc_base .. vram_alloc_limit)`: UI fits inside its dedicated
    /// fixed `gop_scratch` + `ui_pool` reservation (`0 MiB` LLM cost) unless `opt_in_ui_pool_mib > 0`.
    LlmLoaded,
    /// No LLM loaded: full GDDR6 arena available for offscreen/atlas/3D surfaces.
    DesktopOnly,
}

impl VramPoolMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmLoaded => "llm_loaded",
            Self::DesktopOnly => "desktop_only",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct UiVramSlice {
    pub gpu_va: u64,
    pub size: u64,
    pub from_gop_reserve: bool,
    /// Non-zero allocation ID when owned by the persistent free-list [`UiVramPool`].
    pub pool_alloc_id: u64,
    /// Generation of the [`UiVramPool`] instance that issued `pool_alloc_id` (protects
    /// against late destructors freeing a freshly reattached pool's allocation).
    pub pool_gen: u64,
}

pub(super) struct PersistentPoolState {
    pub(super) base_phys: u64,
    pub(super) base_va: u64,
    pub(super) pool: UiVramPool,
}

pub(super) static PERSISTENT_POOL: SpinMutex<Option<PersistentPoolState>> = SpinMutex::new(None);
pub(super) static LLM_MODEL_LOADED: AtomicBool = AtomicBool::new(false);
pub(super) static LLM_COMPUTE_BUSY: AtomicBool = AtomicBool::new(false);
pub(super) static OPT_IN_UI_POOL_MIB: AtomicU32 = AtomicU32::new(0);
pub(super) static GOP_BUMP_OFF: AtomicU64 = AtomicU64::new(0);
pub(super) static ARENA_UI_USED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static YIELDS_DURING_LLM: AtomicU64 = AtomicU64::new(0);
pub(super) static STARTUP_GPU_MODE: AtomicU8 = AtomicU8::new(GpuStartupMode::None.to_u8());
pub(super) static LAST_UI_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static CHUNK_DEADLINE_US: AtomicU64 = AtomicU64::new(ACTIVE_COMPOSITOR_DEADLINE_US);
pub(super) static MEASURED_US_PER_TOKEN: AtomicU64 = AtomicU64::new(0);
pub(super) static CHUNKS_PLANNED: AtomicU64 = AtomicU64::new(0);
pub(super) static CHUNKS_CLAMPED: AtomicU64 = AtomicU64::new(0);
pub(super) static CHUNK_YIELDS: AtomicU64 = AtomicU64::new(0);
pub(super) static ACTIVE_KV_MAX_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static ACTIVE_KV_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static ACTIVE_KV_REMAINDER_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static ACTIVE_KV_SHRUNK: AtomicBool = AtomicBool::new(false);
