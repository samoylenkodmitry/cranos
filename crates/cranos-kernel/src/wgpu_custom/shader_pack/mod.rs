// Scoped `CRNP` shader pack registry, trusted compiler authorization, and `CRNV` stage uploads.

mod authorize;
mod io;
mod packs;
mod registry;
mod upload;

pub(super) use authorize::{
    authorize_render_pass_pipelines, authorize_shadow_fragment, authorize_stage_handle,
    authorize_stage_pair, resolve_packed_stage_with_key_for_surface,
};
pub(super) use io::{MAX_SHADER_PACK_BYTES, read_volume_or_esp};
pub use io::{load_shader_pack, load_shader_pack_auto, load_shader_pack_from_path};
pub use packs::{
    SurfaceShaderGuard, active_shader_handle_count, register_shader_pack,
    register_shader_pack_for_surface, revoke_surface_http_request, revoke_surface_shaders,
    unregister_shader_pack, validate_crnp_for_host,
};
pub use registry::expected_compiler_id;
pub(super) use registry::{
    PassthroughCapability, RegistryStagePayload, TRUSTED_PASSTHROUGH_NONCE,
    TrustedPassthroughGuard, allocate_probe_surface_id, clear_pack_cache, reclaim_uploaded_stage,
    reclaim_uploaded_stages, registry_err_msg, with_shader_registry,
};
pub(super) use upload::upload_crnv_blob_parsed;
