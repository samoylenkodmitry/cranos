//! In-kernel `WGSL -> Naga IR -> SPIR-V 1.3` parser, validator, capability policy filter,
//! and canonical `CRNP_NAGA_V1` key generator.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, SpirvModuleInfo, WgslPipelineError,
    validate_entry_identifier, validate_spirv_binary, validate_wgsl_source,
};
use naga::back::spv;
use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use naga::{
    AddressSpace, Block, Expression, Function, ImageClass, Module, ShaderStage as NagaStage,
    Statement, StorageAccess, TypeInner,
};

/// Result of parsing, validating, policy-checking, and lowering WGSL source to SPIR-V 1.3.
#[derive(Clone, Debug)]
pub(super) struct SpirvLowering {
    pub spirv: Vec<u8>,
    pub naga_hash: u64,
    pub info: SpirvModuleInfo,
}

const fn to_naga_stage(stage: ShaderStage) -> NagaStage {
    match stage {
        ShaderStage::Vertex => NagaStage::Vertex,
        ShaderStage::Fragment => NagaStage::Fragment,
        ShaderStage::Compute => NagaStage::Compute,
    }
}

fn allowed_capabilities(policy: ShaderCompilePolicy) -> Capabilities {
    match policy {
        ShaderCompilePolicy::Standard => Capabilities::all().difference(Capabilities::RAY_QUERY),
        ShaderCompilePolicy::Restricted => {
            Capabilities::IMMEDIATES
                | Capabilities::CLIP_DISTANCES
                | Capabilities::CULL_DISTANCE
                | Capabilities::CUBE_ARRAY_TEXTURES
                | Capabilities::MULTIVIEW
                | Capabilities::DUAL_SOURCE_BLENDING
                | Capabilities::MULTISAMPLED_SHADING
                | Capabilities::PRIMITIVE_INDEX
        }
    }
}

fn disallowed(policy: ShaderCompilePolicy, reason: &str) -> WgslPipelineError {
    WgslPipelineError::DisallowedCapability {
        policy,
        reason: String::from(reason),
    }
}

fn check_block_policy(
    block: &Block,
    policy: ShaderCompilePolicy,
) -> Result<(), WgslPipelineError> {
    for stmt in block.iter() {
        match stmt {
            Statement::Block(inner) => check_block_policy(inner, policy)?,
            Statement::If { accept, reject, .. } => {
                check_block_policy(accept, policy)?;
                check_block_policy(reject, policy)?;
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    check_block_policy(&case.body, policy)?;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                check_block_policy(body, policy)?;
                check_block_policy(continuing, policy)?;
            }
            Statement::Atomic { .. } | Statement::ImageAtomic { .. } if !policy.allows_atomics() => {
                return Err(disallowed(
                    policy,
                    "atomic memory or image operations are disallowed under restricted policy",
                ));
            }
            Statement::ImageStore { .. } if !policy.allows_storage_writes() => {
                return Err(disallowed(
                    policy,
                    "storage image writes are disallowed under restricted policy",
                ));
            }
            Statement::RayQuery { .. } | Statement::RayPipelineFunction(_) | Statement::HitObject { .. } => {
                return Err(disallowed(policy, "ray tracing instructions are disallowed"));
            }
            Statement::SubgroupBallot { .. }
            | Statement::SubgroupGather { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupBallotFindBit { .. }
                if !policy.allows_subgroups() =>
            {
                return Err(disallowed(
                    policy,
                    "subgroup operations are disallowed under restricted policy",
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_function_policy(
    func: &Function,
    policy: ShaderCompilePolicy,
) -> Result<(), WgslPipelineError> {
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::AtomicResult { .. } if !policy.allows_atomics() => {
                return Err(disallowed(
                    policy,
                    "atomic expressions are disallowed under restricted policy",
                ));
            }
            Expression::RayQueryVertexPositions { .. }
            | Expression::RayQueryProceedResult
            | Expression::RayQueryGetIntersection { .. }
            | Expression::HitObjectQuery { .. } => {
                return Err(disallowed(policy, "ray query expressions are disallowed"));
            }
            Expression::SubgroupBallotResult | Expression::SubgroupOperationResult { .. }
                if !policy.allows_subgroups() =>
            {
                return Err(disallowed(
                    policy,
                    "subgroup expressions are disallowed under restricted policy",
                ));
            }
            _ => {}
        }
    }
    check_block_policy(&func.body, policy)
}

fn enforce_module_policy(
    module: &Module,
    policy: ShaderCompilePolicy,
) -> Result<(), WgslPipelineError> {
    for (_, ty) in module.types.iter() {
        match ty.inner {
            TypeInner::Atomic(_) if !policy.allows_atomics() => {
                return Err(disallowed(
                    policy,
                    "atomic types are disallowed under restricted policy",
                ));
            }
            TypeInner::Scalar(s) if s.width > 4 && !policy.allows_64bit_types() => {
                return Err(disallowed(
                    policy,
                    "64-bit scalar types are disallowed under restricted policy",
                ));
            }
            TypeInner::Vector { scalar, .. } | TypeInner::Matrix { scalar, .. }
                if scalar.width > 4 && !policy.allows_64bit_types() =>
            {
                return Err(disallowed(
                    policy,
                    "64-bit vector/matrix types are disallowed under restricted policy",
                ));
            }
            TypeInner::Image {
                class: ImageClass::Storage { access, .. },
                ..
            } if access.intersects(StorageAccess::STORE | StorageAccess::ATOMIC)
                && !policy.allows_storage_writes() =>
            {
                return Err(disallowed(
                    policy,
                    "writable/atomic storage textures are disallowed under restricted policy",
                ));
            }
            TypeInner::AccelerationStructure { .. }
            | TypeInner::RayQuery { .. }
            | TypeInner::HitObject => {
                return Err(disallowed(policy, "ray tracing types are disallowed"));
            }
            _ => {}
        }
    }

    for (_, gv) in module.global_variables.iter() {
        if let AddressSpace::Storage { access } = gv.space {
            if access.contains(StorageAccess::ATOMIC) && !policy.allows_atomics() {
                return Err(disallowed(
                    policy,
                    "atomic storage buffers are disallowed under restricted policy",
                ));
            }
            if access.contains(StorageAccess::STORE) && !policy.allows_storage_writes() {
                return Err(disallowed(
                    policy,
                    "writable storage buffers are disallowed under restricted policy",
                ));
            }
        }
    }

    for (_, func) in module.functions.iter() {
        check_function_policy(func, policy)?;
    }
    for ep in &module.entry_points {
        if ep.stage == NagaStage::Compute && !policy.allows_stage(ShaderStage::Compute) {
            return Err(WgslPipelineError::DisallowedStageForPolicy {
                stage: ShaderStage::Compute,
                policy,
            });
        }
        check_function_policy(&ep.function, policy)?;
    }
    Ok(())
}

/// Validates WGSL source, checks capability/stage policy, computes canonical structural Naga IR
/// digest, lowers pipeline overrides, emits Vulkan SPIR-V 1.3, and runs structural SPIR-V checks.
pub(super) fn compile_wgsl_to_spirv(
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

    let naga_hash = super::naga_hash::hash_naga_module(&module);

    let (eff_mod, eff_info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((naga_stage, entry)),
        &naga::back::PipelineConstants::default(),
    )
    .map_err(|err| WgslPipelineError::WgslValidationError(format!("{err}")))?;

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
        .map_err(|err| WgslPipelineError::SpirvEmitError(format!("{err}")))?;

    let mut spirv = Vec::with_capacity(words.len() * 4);
    for w in words {
        spirv.extend_from_slice(&w.to_le_bytes());
    }

    let spv_info = validate_spirv_binary(&spirv, Some(stage), Some(entry), policy)?;
    Ok(SpirvLowering {
        spirv,
        naga_hash,
        info: spv_info,
    })
}
