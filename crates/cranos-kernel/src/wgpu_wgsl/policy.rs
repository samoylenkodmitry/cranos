use alloc::string::String;

use cranos_runtime::wgsl_pipeline::{ShaderCompilePolicy, ShaderStage, WgslPipelineError};
use naga::valid::Capabilities;
use naga::{
    AddressSpace, Block, Expression, Function, ImageClass, Module, ShaderStage as NagaStage,
    Statement, StorageAccess, TypeInner,
};

pub(super) fn allowed_capabilities(policy: ShaderCompilePolicy) -> Capabilities {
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

pub(super) fn disallowed(policy: ShaderCompilePolicy, reason: &str) -> WgslPipelineError {
    WgslPipelineError::DisallowedCapability {
        policy,
        reason: String::from(reason),
    }
}

fn check_block_policy(block: &Block, policy: ShaderCompilePolicy) -> Result<(), WgslPipelineError> {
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
            Statement::Atomic { .. } | Statement::ImageAtomic { .. }
                if !policy.allows_atomics() =>
            {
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
            Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::HitObject { .. } => {
                return Err(disallowed(
                    policy,
                    "ray tracing instructions are disallowed",
                ));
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

pub(super) fn enforce_module_policy(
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
