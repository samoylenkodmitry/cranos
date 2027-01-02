use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::backdrop_effect::MAX_UNIFORM_BYTES;
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, WgslPipelineError, validate_entry_identifier,
    validate_spirv_binary, validate_wgsl_source,
};
use naga::back::spv;
use naga::proc::Layouter;
use naga::valid::{ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use naga::{AddressSpace, ShaderStage as NagaStage};

use super::naga_eval::CompiledFragmentShadow;
use super::policy::{allowed_capabilities, disallowed, enforce_module_policy};

#[derive(Clone, Debug)]
pub(in super::super) struct SpirvLowering {
    pub spirv: Vec<u8>,
    pub naga_hash: u64,
    pub uniform_bytes: usize,
    pub shadow_frag: Option<CompiledFragmentShadow>,
}

const fn to_naga_stage(stage: ShaderStage) -> NagaStage {
    match stage {
        ShaderStage::Vertex => NagaStage::Vertex,
        ShaderStage::Fragment => NagaStage::Fragment,
        ShaderStage::Compute => NagaStage::Compute,
    }
}

pub(in super::super) fn compile_wgsl_to_spirv(
    source: &str,
    stage: ShaderStage,
    entry: &str,
    policy: ShaderCompilePolicy,
) -> Result<SpirvLowering, WgslPipelineError> {
    let _wgsl_hash = validate_wgsl_source(source)?;
    validate_entry_identifier(entry)?;
    if !policy.allows_stage(stage) {
        return Err(WgslPipelineError::DisallowedStageForPolicy { stage, policy });
    }

    let module = naga::front::wgsl::parse_str(source)
        .map_err(|err| WgslPipelineError::WgslParseError(err.emit_to_string(source)))?;

    let naga_stage = to_naga_stage(stage);
    if !module
        .entry_points
        .iter()
        .any(|ep| ep.stage == naga_stage && ep.name == entry)
    {
        return Err(WgslPipelineError::EntryPointNotFound {
            entry: String::from(entry),
            stage,
        });
    }

    enforce_module_policy(&module, policy)?;

    let mut validator = Validator::new(ValidationFlags::all(), allowed_capabilities(policy));
    if policy.allows_subgroups() {
        validator
            .subgroup_stages(ShaderStages::all())
            .subgroup_operations(SubgroupOperationSet::all());
    }
    let info = validator
        .validate(&module)
        .map_err(|err| WgslPipelineError::WgslValidationError(err.emit_to_string(source)))?;

    let mut layouter = Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|err| WgslPipelineError::WgslValidationError(display_to_string(&err, 64)))?;
    let mut uniform_bytes = 0usize;
    for (_, gv) in module.global_variables.iter() {
        if matches!(gv.space, AddressSpace::Uniform | AddressSpace::Immediate) {
            uniform_bytes = uniform_bytes.saturating_add(layouter[gv.ty].size as usize);
        }
    }
    if policy == ShaderCompilePolicy::Restricted && uniform_bytes > MAX_UNIFORM_BYTES {
        return Err(disallowed(
            policy,
            "uniform block exceeds 256-byte restricted backdrop cap",
        ));
    }

    let naga_hash = super::super::naga_hash::hash_naga_module(&module);

    let (eff_mod, eff_info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((naga_stage, entry)),
        &naga::back::PipelineConstants::default(),
    )
    .map_err(|err| WgslPipelineError::WgslValidationError(display_to_string(&err, 64)))?;

    let spv_opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };
    let pipe_opts = spv::PipelineOptions {
        shader_stage: naga_stage,
        entry_point: String::from(entry),
    };
    let words = spv::write_vec(&eff_mod, &eff_info, &spv_opts, Some(&pipe_opts))
        .map_err(|err| WgslPipelineError::SpirvEmitError(display_to_string(&err, 64)))?;

    let spirv = cranos_runtime::wgpu_batch::encode_spirv_words_le(&words);

    let _ = validate_spirv_binary(&spirv, Some(stage), Some(entry), policy)?;
    let shadow_frag = if stage == ShaderStage::Fragment {
        CompiledFragmentShadow::from_module(eff_mod.into_owned(), entry, source)
    } else {
        None
    };
    Ok(SpirvLowering {
        spirv,
        naga_hash,
        uniform_bytes,
        shadow_frag,
    })
}

pub(in super::super) fn validate_backdrop_wgsl_pass(
    source: &str,
    entry: &str,
) -> Result<SpirvLowering, WgslPipelineError> {
    compile_wgsl_to_spirv(
        source,
        ShaderStage::Fragment,
        entry,
        ShaderCompilePolicy::Restricted,
    )
}
