// Bare-metal `wgpu::custom` external GPU backend for CranOS, decomposed into single-concept
// submodules behind a thin re-export root.

#[path = "../wgpu_naga_hash.rs"]
mod naga_hash;
#[path = "../wgpu_wgsl.rs"]
mod wgsl_compiler;

mod backdrop;
mod bench;
mod device;
mod encoder;
mod probes;
mod render_pass;
mod resources;
mod session_shader;
mod shader_pack;
mod state;

#[expect(unused_imports)]
pub use cranos_runtime::shader_handles::{ShaderPackId, ShaderPackScope};

pub use backdrop::run_wgpu_backdrop_isolation_checks;
#[expect(unused_imports)]
pub use backdrop::{WgpuBackdropIsolationReport, create_scoped_backdrop_texture};
pub use bench::{
    BenchLegStats, bench_direct_0xc597_keys, bench_raw_wgpu_keys, set_dry_run_pb_encode,
    take_dry_run_pb_words,
};
pub use device::create_gpu_context;
#[expect(unused_imports)]
pub use device::{CranosInstance, create_gpu_context_for_surface};
pub use probes::{
    run_3d_probe, run_ext_3d_probe, run_probe, run_quad_composite_probe, run_shader_security_probe,
};
pub use resources::DoubleBufferedTarget;
#[expect(unused_imports)]
pub use session_shader::{
    CompiledWgslSessionShader, SessionShaderRenderResult, compile_spirv_in_builder_guest,
    compile_wgsl_in_builder_guest, wgsl_to_spirv,
};
pub use session_shader::{
    compile_spirv_from_path, compile_wgsl_http_request, render_session_shader_for_surface,
};
#[cfg(feature = "desktop-demo")]
pub use shader_pack::load_shader_pack_auto;
pub use shader_pack::{
    SurfaceShaderGuard, load_shader_pack, load_shader_pack_from_path, revoke_surface_http_request,
    revoke_surface_shaders,
};
#[expect(unused_imports)]
pub use shader_pack::{
    active_shader_handle_count, expected_compiler_id, register_shader_pack,
    register_shader_pack_for_surface, unregister_shader_pack, validate_crnp_for_host,
};
#[cfg(feature = "desktop-demo")]
pub use state::{clear_last_render_err, clear_pack_miss_log, shader_pack_telemetry};
pub use state::{reset_gr_fault, stats_counters, status_json};
