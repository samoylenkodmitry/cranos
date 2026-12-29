use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_exec;
use cranos_runtime::shader_handles::{
    OpaqueShaderHandle, ResolveStageError, ShaderRegistryError, ShaderSourceKind,
    StageLookupResult, SurfaceScope,
};

use super::super::encoder::PassCmd;
use super::super::resources::UploadedStage;
use super::super::state::{
    GLOBAL_STATS, LAST_RENDER_ERR, record_cross_surface_denial, record_pack_miss,
};
use super::super::wgsl_compiler;
use super::registry::{
    RegistryStagePayload, reclaim_uploaded_stage, registry_err_msg, with_shader_registry,
};
use super::upload::upload_crnv_blob;

pub(in super::super) fn authorize_stage_handle(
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

pub(in super::super) fn authorize_stage_pair(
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

pub(in super::super) fn authorize_shadow_fragment(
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

pub(in super::super) fn authorize_render_pass_pipelines(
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

pub(in super::super) fn resolve_packed_stage_with_key_for_surface(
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
