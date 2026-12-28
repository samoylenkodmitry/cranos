// Scoped `CRNP` shader pack registry, trusted compiler authorization, and `CRNV` stage uploads.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::nvgpu_3d;
use crate::nvgpu_exec;
use crate::vram_arbiter;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_surface_revoke_json_into;
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::SHADER_PACK_AUTO_PATHS;
use cranos_runtime::shader_handles::{
    CrnpHeader, OpaqueShaderHandle, ResolveStageError, ShaderHandleAttribution,
    ShaderHandleRegistry, ShaderPackId, ShaderPackScope, ShaderRegistryError, ShaderSourceKind,
    StageLookupResult, SurfaceId, SurfaceScope,
};

use super::encoder::PassCmd;
use super::resources::UploadedStage;
use super::state::{
    GLOBAL_STATS, LAST_RENDER_ERR, record_cross_surface_denial, record_pack_miss,
    recycle_byte_scratch, take_byte_scratch,
};
use super::wgsl_compiler;

pub(super) const MAX_SHADER_PACK_BYTES: usize = 32 * 1024 * 1024;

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
pub(super) struct RegistryStagePayload {
    pub(super) uploaded: Option<UploadedStage>,
    pub(super) shadow_frag: Option<Arc<wgsl_compiler::CompiledFragmentShadow>>,
    pub(super) crnv_bytes: usize,
}

pub(super) static EXPECTED_COMPILER_ID: AtomicU64 = AtomicU64::new(PINNED_COMPILER_ID);
pub(super) static TRUSTED_PASSTHROUGH_NONCE: AtomicU64 = AtomicU64::new(0);
pub(super) static NEXT_PROBE_NONCE: AtomicU64 = AtomicU64::new(1);
static NEXT_PROBE_SURFACE: AtomicU64 = AtomicU64::new(1);
static SHADER_REGISTRY: Mutex<Option<ShaderHandleRegistry<RegistryStagePayload>>> =
    Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassthroughCapability {
    Denied,
    InternalProbe(u64),
}

pub(super) struct TrustedPassthroughGuard {
    pub(super) nonce: u64,
}

impl TrustedPassthroughGuard {
    pub(super) fn enter() -> Option<Self> {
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

/// RAII teardown guard revoking all session shader packs and handles owned by a closing surface.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct SurfaceShaderGuard(pub u64);

impl Drop for SurfaceShaderGuard {
    fn drop(&mut self) {
        let _ = revoke_surface_shaders(self.0);
    }
}

pub(super) fn allocate_probe_surface_id() -> SurfaceId {
    let raw = 0x4000_0000_0000_0000u64 | NEXT_PROBE_SURFACE.fetch_add(1, Ordering::Relaxed);
    SurfaceId::new(raw).expect("non-zero probe surface id")
}

pub(super) fn with_shader_registry<R>(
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

pub(super) fn reclaim_uploaded_stage(stage: UploadedStage) {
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

pub(super) fn reclaim_uploaded_stages(
    reclaimed: Vec<(ShaderHandleAttribution, RegistryStagePayload)>,
) {
    for (_, payload) in reclaimed {
        if let Some(stage) = payload.uploaded {
            reclaim_uploaded_stage(stage);
        }
    }
}

pub(super) fn registry_err_msg(err: ShaderRegistryError) -> &'static str {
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

pub(super) fn clear_pack_cache() {
    if let Ok(reclaimed) = with_shader_registry(|reg| reg.clear_stage_cache()) {
        reclaim_uploaded_stages(reclaimed);
    }
}

/// Validates a `CRNP` v1/v2 pack header against the active GPU SM and pinned compiler ID.
#[allow(dead_code)]
pub fn validate_crnp_for_host(bytes: &[u8]) -> Result<CrnpHeader, &'static str> {
    let header = nvgpu_3d::crnp_header(bytes).ok_or("invalid CRNP header or unsupported SM")?;
    if let Some(active_sm) = crate::gpu_hal::active_nvidia_sm()
        && header.sm != active_sm
    {
        return Err("CRNP SM target does not match active NVIDIA GPU");
    }
    let expected = EXPECTED_COMPILER_ID.load(Ordering::Acquire);
    if expected != 0 && (header.version == 1 || header.compiler_id != expected) {
        return Err("CRNP compiler_id does not match active shader compiler");
    }
    Ok(header)
}

/// Registers a `CRNP` shader archive scoped to a specific requester surface.
pub fn register_shader_pack_for_surface(
    scope: ShaderPackScope,
    surface_id: u64,
    bytes: &[u8],
) -> Result<(ShaderPackId, usize), &'static str> {
    let owner = match scope {
        ShaderPackScope::Base => SurfaceScope::Global,
        ShaderPackScope::App | ShaderPackScope::Session => {
            let sid = SurfaceId::new(surface_id)
                .ok_or("session shader pack/handle requires a non-zero owner surface_id")?;
            SurfaceScope::Surface(sid)
        }
    };
    let (id, entries, reclaimed) =
        with_shader_registry(|reg| reg.register_pack(scope, owner, bytes))?
            .map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok((id, entries))
}

/// Registers a global `CRNP` shader archive in `scope` (`Base` or global `App`; `Session`
/// must use [`register_shader_pack_for_surface`]).
#[allow(dead_code)]
pub fn register_shader_pack(
    scope: ShaderPackScope,
    bytes: &[u8],
) -> Result<(ShaderPackId, usize), &'static str> {
    if scope == ShaderPackScope::Session {
        return Err("session shader pack/handle requires a non-zero owner surface_id");
    }
    let (id, entries, reclaimed) =
        with_shader_registry(|reg| reg.register_pack(scope, SurfaceScope::Global, bytes))?
            .map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok((id, entries))
}

/// Removes a previously registered `CRNP` shader archive and revokes handles minted from it.
pub fn unregister_shader_pack(id: ShaderPackId) -> bool {
    let Ok((removed, reclaimed)) = with_shader_registry(|reg| reg.unregister_pack(id)) else {
        return false;
    };
    reclaim_uploaded_stages(reclaimed);
    removed
}

/// Revokes all session shader packs, cache mappings, and opaque handles owned by `surface_id`,
/// reclaiming any persistent GPU VRAM slices on surface close.
pub fn revoke_surface_shaders(surface_id: u64) -> usize {
    let Some(sid) = SurfaceId::new(surface_id) else {
        return 0;
    };
    let Ok(report) = with_shader_registry(|reg| reg.revoke_surface(sid)) else {
        return 0;
    };
    let revoked = report.handles_revoked;
    reclaim_uploaded_stages(report.reclaimed);
    revoked
}

pub fn active_shader_handle_count() -> usize {
    with_shader_registry(|reg| reg.handle_count()).unwrap_or(0)
}

pub fn revoke_surface_http_request(path_or_query: &str, body: &str) -> Result<String, String> {
    let from_query = path_or_query.split_once('?').and_then(|(_, q)| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            (k == "surface_id" || k == "surface").then(|| v.trim().parse::<u64>().ok())?
        })
    });
    let surface_id = from_query
        .or_else(|| crate::tools::extract_json_u64(body, "surface_id"))
        .or_else(|| crate::tools::extract_json_u64(body, "surface"))
        .unwrap_or(0);
    if surface_id == 0 {
        return Err(String::from("missing non-zero surface_id parameter"));
    }
    let revoked = revoke_surface_shaders(surface_id);
    let active_after = active_shader_handle_count();
    let mut out = String::with_capacity(128);
    write_surface_revoke_json_into(&mut out, surface_id, revoked, active_after);
    Ok(out)
}

/// Replaces the `Base` scope `CRNP` shader archive, populating `EXPECTED_COMPILER_ID` from
/// pinned v2 metadata and rejecting mismatched packs fail-closed once pinned.
pub fn load_shader_pack(bytes: &[u8]) -> Result<usize, &'static str> {
    let (entries, reclaimed) =
        with_shader_registry(|reg| reg.load_base_pack(bytes))?.map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok(entries)
}

pub(super) fn read_volume_or_esp(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| {
            let mut msg = String::with_capacity(14 + path.len() + 16);
            msg.push_str("fat32 read ");
            msg.push_str(path);
            msg.push_str(": ");
            let _ = core::fmt::write(&mut msg, format_args!("{e}"));
            msg
        })
    }
}

/// Loads a `CRNP` v1 shader archive from an ext4 volume (`vol0:...`) or ESP FAT32 path.
pub fn load_shader_pack_from_path(path: &str) -> Result<usize, String> {
    let bytes = read_volume_or_esp(path, MAX_SHADER_PACK_BYTES)?;
    load_shader_pack(&bytes).map_err(String::from)
}

/// Ensures a `CRNP` v1/v2 shader pack is loaded, probing CranOS ESP then `/cranos/` ext4 paths when empty.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn load_shader_pack_auto() -> Result<(usize, &'static str), String> {
    if let Ok((_, entries)) = with_shader_registry(|reg| reg.pack_stats())
        && entries > 2
    {
        return Ok((entries, "cached"));
    }
    for &(src, path) in SHADER_PACK_AUTO_PATHS {
        if let Ok(count) = load_shader_pack_from_path(path) {
            return Ok((count, src));
        }
    }
    Err(String::from("no CRNP v1 shader pack found on ESP or ext4"))
}

pub(super) fn upload_crnv_blob_parsed(blob: &nvgpu_3d::CrnvBlob<'_>) -> Option<UploadedStage> {
    if !nvgpu_exec::is_compute_ready() || !vram_arbiter::can_submit_ui_gpu() {
        return None;
    }
    if !nvgpu_3d::is_supported_sm(blob.sm) {
        return None;
    }
    if let Some(active_sm) = crate::gpu_hal::active_nvidia_sm()
        && blob.sm != active_sm
    {
        return None;
    }
    // Trailing 256 B guard keeps Turing SM instruction prefetch within mapped VRAM.
    let need = (128 + ((blob.code.len() + 127) & !127) + 256) as u64;
    let slice = vram_arbiter::alloc_ui_vram(need, 128).ok()?;
    let const_slice = if !blob.const_data.is_empty() {
        let cneed = ((blob.const_data.len() + 255) & !255) as u64;
        let Ok(cslice) = vram_arbiter::alloc_ui_vram(cneed, 256) else {
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        };
        let cneed_usize = cneed as usize;
        let upload_res = if cneed_usize <= 1024 {
            let mut stack_padded = [0u8; 1024];
            stack_padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            nvgpu_exec::with_compute(|st| {
                st.upload_bytes_to_vram(cslice.gpu_va, &stack_padded[..cneed_usize])
            })
        } else {
            let mut padded = take_byte_scratch(cneed_usize, true);
            padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            let res =
                nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(cslice.gpu_va, &padded));
            recycle_byte_scratch(padded);
            res
        };
        if upload_res.is_err() {
            if cslice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(cslice);
            }
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        }
        Some(cslice)
    } else {
        None
    };
    if nvgpu_exec::with_compute(|st| {
        nvgpu_3d::upload_shader_stage(st, slice.gpu_va, &blob.hdr, blob.code)
    })
    .is_err()
    {
        if let Some(cs) = const_slice
            && cs.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(cs);
        }
        if slice.pool_alloc_id != 0 {
            vram_arbiter::free_persistent_ui_slice(slice);
        }
        return None;
    }
    Some(UploadedStage {
        hdr_va: slice.gpu_va,
        code_bytes: blob.code.len() as u32,
        num_gprs: blob.num_gprs,
        slm_size: blob.slm_size,
        const_va: const_slice.map_or(0, |s| s.gpu_va),
        const_size: const_slice.map_or(0, |s| s.size as u32),
        hdr_slice: Some(slice),
        const_slice,
    })
}

pub(super) fn upload_crnv_blob(raw: &[u8]) -> Option<UploadedStage> {
    let blob = nvgpu_3d::parse_crnv(raw)?;
    upload_crnv_blob_parsed(&blob)
}

pub(super) fn authorize_stage_handle(
    handle: OpaqueShaderHandle,
    requester: SurfaceScope,
) -> Option<Option<UploadedStage>> {
    match with_shader_registry(|reg| reg.authorize(handle, requester).map(|(_, p)| p.uploaded)) {
        Ok(Ok(stage)) => Some(stage),
        Ok(Err(err)) => {
            if matches!(
                err,
                ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                    | ShaderRegistryError::InvalidOrRevokedHandle
            ) {
                GLOBAL_STATS
                    .cross_surface_denials
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(mut slot) = LAST_RENDER_ERR.lock()
                && slot.is_none()
            {
                *slot = Some(String::from(registry_err_msg(err)));
            }
            None
        }
        Err(_) => None,
    }
}

pub(super) fn authorize_stage_pair(
    vs_handle: Option<OpaqueShaderHandle>,
    fs_handle: Option<OpaqueShaderHandle>,
    requester: SurfaceScope,
) -> (Option<UploadedStage>, Option<UploadedStage>) {
    if vs_handle.is_none() && fs_handle.is_none() {
        return (None, None);
    }
    let Ok((vs_res, fs_res)) = with_shader_registry(|reg| {
        let v = vs_handle.map(|h| reg.authorize(h, requester).map(|(_, p)| p.uploaded));
        let f = fs_handle.map(|h| reg.authorize(h, requester).map(|(_, p)| p.uploaded));
        (v, f)
    }) else {
        return (None, None);
    };
    let mut first_err = None;
    let live_vs = match vs_res {
        Some(Ok(st)) => st,
        Some(Err(err)) => {
            first_err = Some(err);
            None
        }
        None => None,
    };
    let live_fs = match fs_res {
        Some(Ok(st)) => st,
        Some(Err(err)) => {
            if first_err.is_none() {
                first_err = Some(err);
            }
            None
        }
        None => None,
    };
    if let Some(err) = first_err {
        if matches!(
            err,
            ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                | ShaderRegistryError::InvalidOrRevokedHandle
        ) {
            GLOBAL_STATS
                .cross_surface_denials
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut slot) = LAST_RENDER_ERR.lock()
            && slot.is_none()
        {
            *slot = Some(String::from(registry_err_msg(err)));
        }
    }
    (live_vs, live_fs)
}

pub(super) fn authorize_shadow_fragment(
    handle: OpaqueShaderHandle,
    requester: SurfaceScope,
) -> Option<Arc<wgsl_compiler::CompiledFragmentShadow>> {
    with_shader_registry(|reg| {
        reg.authorize(handle, requester)
            .ok()
            .and_then(|(_, p)| p.shadow_frag.clone())
    })
    .ok()
    .flatten()
}

pub(super) fn authorize_render_pass_pipelines(
    device_surface: SurfaceScope,
    cmds: &[PassCmd],
) -> bool {
    let mut authorized = true;
    for cmd in cmds {
        if let PassCmd::SetPipeline(p) = cmd {
            if p.owner_surface != device_surface {
                record_cross_surface_denial();
                authorized = false;
                continue;
            }
            if p.vs_handle.is_some() || p.fs_handle.is_some() {
                let err_before = GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed);
                let _ = authorize_stage_pair(p.vs_handle, p.fs_handle, device_surface);
                if GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed) > err_before {
                    authorized = false;
                }
            }
        }
    }
    authorized
}

pub(super) fn resolve_packed_stage_with_key_for_surface(
    requester: SurfaceScope,
    label: &str,
    source_kind: ShaderSourceKind,
    source_hash: u64,
    entry: &str,
    entry_key: &str,
    constants: &[(&str, f64)],
) -> Option<(OpaqueShaderHandle, Option<UploadedStage>)> {
    let target_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);

    let probe = with_shader_registry(|reg| {
        let res = reg.resolve_cached_stage(
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            entry_key,
            target_sm,
        );
        match res {
            Ok(StageLookupResult::Cached { handle }) => {
                let stage = reg
                    .authorize(handle, requester)
                    .map(|(_, p)| p.uploaded)
                    .ok();
                Ok(Some((Some(handle), stage, Vec::new())))
            }
            Ok(StageLookupResult::Uncached { crnv_bytes }) => Ok(Some((None, None, crnv_bytes))),
            Err(ShaderRegistryError::StageNotFound) => Ok(None),
            Err(err) => Err(err),
        }
    })
    .ok()?;

    let raw = match probe {
        Ok(Some((Some(handle), Some(stage), _))) => {
            GLOBAL_STATS.pack_hits.fetch_add(1, Ordering::Relaxed);
            return Some((handle, stage));
        }
        Ok(Some((Some(_), None, _))) => return None,
        Ok(Some((None, _, raw))) => raw,
        Ok(None) => {
            let empty_packs = with_shader_registry(|reg| reg.pack_stats().0 == 0).unwrap_or(true);
            if !empty_packs {
                record_pack_miss(label, source_hash, entry_key);
            }
            return None;
        }
        Err(err) => {
            record_pack_miss(label, source_hash, registry_err_msg(err));
            return None;
        }
    };

    let uploaded = if nvgpu_exec::is_compute_ready() {
        Some(upload_crnv_blob(&raw)?)
    } else {
        None
    };

    let mut stage_slot = Some(uploaded);
    let raw_len = raw.len();
    let minted = with_shader_registry(|reg| {
        reg.resolve_and_mint(
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            entry_key,
            target_sm,
            |_| {
                Ok::<RegistryStagePayload, ()>(RegistryStagePayload {
                    uploaded: stage_slot.take().unwrap_or(None),
                    shadow_frag: None,
                    crnv_bytes: raw_len,
                })
            },
        )
    });
    // If another thread cached this stage while we uploaded speculatively without the lock,
    // free our duplicate VRAM slice cleanly.
    if let Some(Some(unused_stage)) = stage_slot {
        reclaim_uploaded_stage(unused_stage);
    }
    match minted {
        Ok(Ok((handle, _cached))) => {
            GLOBAL_STATS.pack_hits.fetch_add(1, Ordering::Relaxed);
            let live = authorize_stage_handle(handle, requester)?;
            Some((handle, live))
        }
        Ok(Err(ResolveStageError::Registry(err))) => {
            record_pack_miss(label, source_hash, registry_err_msg(err));
            None
        }
        _ => None,
    }
}
