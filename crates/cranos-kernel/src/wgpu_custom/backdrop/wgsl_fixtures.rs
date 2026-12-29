use alloc::string::String;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::wgsl_pipeline::{ShaderCompilePolicy, ShaderStage};

use super::super::wgsl_compiler;

pub(super) const VALID_PASS0_WGSL: &str = r#"
struct BackdropParams {
    tint: vec4<f32>,
    weights: vec4<f32>,
    bounds: vec4<f32>,
    extra: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: BackdropParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_tint_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy * params.bounds.xy;
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(mix(c.rgb, params.tint.rgb, params.weights.x), 1.0);
}
"#;

pub(super) const VALID_PASS1_WGSL: &str = r#"
struct OffsetParams {
    offset_uv: vec4<f32>,
    mix_coeff: vec4<f32>,
    clamp_box: vec4<f32>,
    pad: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: OffsetParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_offset_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = clamp(pos.xy * params.clamp_box.xy + params.offset_uv.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(c.rgb * params.mix_coeff.x, 1.0);
}
"#;

const BAD_STORAGE_BUF_WGSL: &str = r#"
struct LeakBuf { data: array<u32, 4> };
@group(0) @binding(0) var<storage, read_write> leak: LeakBuf;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    leak.data[0] = 42u;
    return vec4<f32>(1.0);
}
"#;

const BAD_STORAGE_TEX_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    textureStore(out_tex, vec2<i32>(0, 0), vec4<f32>(1.0));
    return vec4<f32>(1.0);
}
"#;

const BAD_ATOMIC_WGSL: &str = r#"
struct Counter { v: atomic<u32> };
@group(0) @binding(0) var<storage, read_write> ctr: Counter;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    let _old = atomicAdd(&ctr.v, 1u);
    return vec4<f32>(1.0);
}
"#;

const BAD_COMPUTE_WGSL: &str = r#"
@compute @workgroup_size(1) fn bad_cs() {}
"#;

const BAD_BIG_UNIFORM_WGSL: &str = r#"
struct TooBigUniform {
    words: array<vec4<f32>, 17>,
};
@group(0) @binding(0) var<uniform> big: TooBigUniform;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    return big.words[0];
}
"#;

pub(super) struct WgslValidationResults {
    pub(super) pass0_hash: u64,
    pub(super) pass1_hash: u64,
    pub(super) uniform_bytes: usize,
    pub(super) trusted_wgsl_passes_accepted: bool,
    pub(super) storage_write_rejected: bool,
    pub(super) atomics_rejected: bool,
    pub(super) compute_rejected: bool,
    pub(super) oversized_uniform_rejected: bool,
}

pub(super) fn run_wgsl_validation_checks() -> Result<WgslValidationResults, String> {
    let pass0 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS0_WGSL, "bd_tint_fs")
        .map_err(|e| format_display_err("backdrop pass0: ", &e))?;
    let pass1 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS1_WGSL, "bd_offset_fs")
        .map_err(|e| format_display_err("backdrop pass1: ", &e))?;
    let trusted_wgsl_passes_accepted = pass0.naga_hash != 0
        && pass1.naga_hash != 0
        && pass0.naga_hash != pass1.naga_hash
        && pass0.uniform_bytes == 64
        && pass1.uniform_bytes == 64;

    let storage_write_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_BUF_WGSL, "bad_fs").is_err()
            && wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_TEX_WGSL, "bad_fs").is_err();
    let atomics_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_ATOMIC_WGSL, "bad_fs").is_err();
    let compute_rejected = wgsl_compiler::compile_wgsl_to_spirv(
        BAD_COMPUTE_WGSL,
        ShaderStage::Compute,
        "bad_cs",
        ShaderCompilePolicy::Restricted,
    )
    .is_err();
    let oversized_uniform_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_BIG_UNIFORM_WGSL, "bad_fs").is_err();

    Ok(WgslValidationResults {
        pass0_hash: pass0.naga_hash,
        pass1_hash: pass1.naga_hash,
        uniform_bytes: pass0.uniform_bytes,
        trusted_wgsl_passes_accepted,
        storage_write_rejected,
        atomics_rejected,
        compute_rejected,
        oversized_uniform_rejected,
    })
}
