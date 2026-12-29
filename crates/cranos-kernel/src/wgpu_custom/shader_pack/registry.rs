use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::vram_arbiter;
use cranos_runtime::shader_handles::{
    ShaderHandleAttribution, ShaderHandleRegistry, ShaderRegistryError, SurfaceId,
};

use super::super::resources::UploadedStage;
use super::super::wgsl_compiler;

const fn parse_u64_const(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut acc = 0u64;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u64;
        }
        i += 1;
    }
    acc
}

const PINNED_COMPILER_ID: u64 = parse_u64_const(env!("CRANOS_PINNED_COMPILER_ID"));

#[derive(Clone, Debug, Default)]
pub(in super::super) struct RegistryStagePayload {
    pub(in super::super) uploaded: Option<UploadedStage>,
    pub(in super::super) shadow_frag: Option<Arc<wgsl_compiler::CompiledFragmentShadow>>,
    pub(in super::super) crnv_bytes: usize,
}

pub(super) static EXPECTED_COMPILER_ID: AtomicU64 = AtomicU64::new(PINNED_COMPILER_ID);
pub(in super::super) static TRUSTED_PASSTHROUGH_NONCE: AtomicU64 = AtomicU64::new(0);
static NEXT_PROBE_NONCE: AtomicU64 = AtomicU64::new(1);
static NEXT_PROBE_SURFACE: AtomicU64 = AtomicU64::new(1);
static SHADER_REGISTRY: Mutex<Option<ShaderHandleRegistry<RegistryStagePayload>>> =
    Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum PassthroughCapability {
    Denied,
    InternalProbe(u64),
}

pub(in super::super) struct TrustedPassthroughGuard {
    pub(in super::super) nonce: u64,
}

impl TrustedPassthroughGuard {
    pub(in super::super) fn enter() -> Option<Self> {
        let nonce = NEXT_PROBE_NONCE.fetch_add(1, Ordering::Relaxed).max(1);
        TRUSTED_PASSTHROUGH_NONCE
            .compare_exchange(0, nonce, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(Self { nonce })
    }
}

impl Drop for TrustedPassthroughGuard {
    fn drop(&mut self) {
        let _ = TRUSTED_PASSTHROUGH_NONCE.compare_exchange(
            self.nonce,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

pub(in super::super) fn allocate_probe_surface_id() -> SurfaceId {
    let raw = 0x4000_0000_0000_0000u64 | NEXT_PROBE_SURFACE.fetch_add(1, Ordering::Relaxed);
    SurfaceId::new(raw).expect("non-zero probe surface id")
}

pub(in super::super) fn with_shader_registry<R>(
    f: impl FnOnce(&mut ShaderHandleRegistry<RegistryStagePayload>) -> R,
) -> Result<R, &'static str> {
    let active_sm = crate::gpu_hal::active_nvidia_sm();
    let mut guard = SHADER_REGISTRY
        .lock()
        .map_err(|_| "shader pack registry lock poisoned")?;
    let reg = guard.get_or_insert_with(|| ShaderHandleRegistry::new(active_sm, PINNED_COMPILER_ID));
    let stale_sm = reg.set_active_sm(active_sm);
    let out = f(reg);
    EXPECTED_COMPILER_ID.store(reg.expected_compiler_id(), Ordering::Release);
    drop(guard);
    if !stale_sm.is_empty() {
        reclaim_uploaded_stages(stale_sm);
    }
    Ok(out)
}

pub(in super::super) fn reclaim_uploaded_stage(stage: UploadedStage) {
    if let Some(slice) = stage.hdr_slice
        && slice.pool_alloc_id != 0
    {
        vram_arbiter::free_persistent_ui_slice(slice);
    }
    if let Some(slice) = stage.const_slice
        && slice.pool_alloc_id != 0
    {
        vram_arbiter::free_persistent_ui_slice(slice);
    }
}

pub(in super::super) fn reclaim_uploaded_stages(
    reclaimed: Vec<(ShaderHandleAttribution, RegistryStagePayload)>,
) {
    for (_, payload) in reclaimed {
        if let Some(stage) = payload.uploaded {
            reclaim_uploaded_stage(stage);
        }
    }
}

pub(in super::super) fn registry_err_msg(err: ShaderRegistryError) -> &'static str {
    match err {
        ShaderRegistryError::InvalidCrnpHeader | ShaderRegistryError::UnsupportedSm(_) => {
            "invalid CRNP header or unsupported SM"
        }
        ShaderRegistryError::SmMismatch { .. } => "CRNP SM target does not match active NVIDIA GPU",
        ShaderRegistryError::CompilerIdMismatch { .. } => {
            "CRNP compiler_id does not match active shader compiler"
        }
        ShaderRegistryError::V1PackRejectedWhenCompilerPinned { .. } => {
            "CRNP v1 wildcard pack rejected when compiler_id is pinned"
        }
        ShaderRegistryError::SessionRequiresSurfaceOwner => {
            "session shader pack/handle requires a non-zero owner surface_id"
        }
        ShaderRegistryError::InvalidCrnvBlob | ShaderRegistryError::CrnvSmMismatch { .. } => {
            "corrupt CRNV binary or SM target mismatch"
        }
        ShaderRegistryError::StageNotFound => "shader stage not found in verified CRNP packs",
        ShaderRegistryError::InvalidOrRevokedHandle => "invalid or revoked shader handle",
        ShaderRegistryError::CrossSurfaceAccessDenied { .. } => {
            "cross-surface shader access denied"
        }
    }
}

/// Returns the active pinned Mesa NAK compiler ID (`0` if unpinned).
#[allow(dead_code)]
pub fn expected_compiler_id() -> u64 {
    EXPECTED_COMPILER_ID.load(Ordering::Acquire)
}

pub(in super::super) fn clear_pack_cache() {
    if let Ok(reclaimed) = with_shader_registry(|reg| reg.clear_stage_cache()) {
        reclaim_uploaded_stages(reclaimed);
    }
}
