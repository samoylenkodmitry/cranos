use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_surface_revoke_json_into;
use cranos_runtime::shader_handles::{
    CrnpHeader, ShaderPackId, ShaderPackScope, SurfaceId, SurfaceScope,
};

use super::registry::{
    EXPECTED_COMPILER_ID, reclaim_uploaded_stages, registry_err_msg, with_shader_registry,
};

/// RAII teardown guard revoking all session shader packs and handles owned by a closing surface.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct SurfaceShaderGuard(pub u64);

impl Drop for SurfaceShaderGuard {
    fn drop(&mut self) {
        let _ = revoke_surface_shaders(self.0);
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
