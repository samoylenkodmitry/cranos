use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    NagaMeshStageDigest, write_naga_constant, write_naga_local_var, write_naga_mesh_stage_info,
    write_naga_opt_resource_binding, write_naga_opt_u16, write_naga_workgroup_size,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::diagnostic_filter::{
    DiagnosticFilter, DiagnosticFilterNode, FilterableTriggeringRule,
    StandardFilterableTriggeringRule,
};
use wgpu::naga::{
    ConservativeDepth, Constant, EarlyDepthTest, EntryPoint, Function, FunctionArgument,
    FunctionResult, GlobalVariable, Handle, LocalVariable, MeshOutputTopology, MeshStageInfo,
    Module, Override, PredeclaredType, ResourceBinding, ShaderStage, SpecialTypes,
};

use super::expressions::hash_expression;
use super::statements::hash_block;
use super::types::{
    hash_address_space, hash_opt_binding, hash_opt_vector_size, hash_scalar, hash_type,
};

pub(in crate::wgpu_custom) fn hash_naga_module(module: &Module) -> u64 {
    let Module {
        types,
        special_types,
        constants,
        overrides,
        global_variables,
        global_expressions,
        functions,
        entry_points,
        diagnostic_filters,
        diagnostic_filter_leaf,
        doc_comments: _,
    } = module;

    let mut h = CanonicalHasher::naga();

    h.write_tag(0x01);
    h.write_len(types.len());
    for (handle, ty) in types.iter() {
        h.write_handle(handle.index());
        hash_type(&mut h, ty);
    }

    h.write_tag(0x02);
    hash_special_types(&mut h, special_types);

    h.write_tag(0x03);
    h.write_len(constants.len());
    for (handle, c) in constants.iter() {
        let Constant { name, ty, init } = c;
        write_naga_constant(
            &mut h,
            handle.index(),
            name.as_deref(),
            ty.index(),
            init.index(),
        );
    }

    h.write_tag(0x04);
    h.write_len(overrides.len());
    for (handle, ov) in overrides.iter() {
        let Override { name, id, ty, init } = ov;
        h.write_handle(handle.index());
        h.write_opt_str(name.as_deref());
        write_naga_opt_u16(&mut h, *id);
        h.write_handle(ty.index());
        h.write_opt_handle(init.map(Handle::index));
    }

    h.write_tag(0x05);
    h.write_len(global_variables.len());
    for (handle, gv) in global_variables.iter() {
        let GlobalVariable {
            name,
            space,
            binding,
            ty,
            init,
            memory_decorations,
        } = gv;
        h.write_handle(handle.index());
        h.write_opt_str(name.as_deref());
        hash_address_space(&mut h, *space);
        write_naga_opt_resource_binding(
            &mut h,
            binding.map(|ResourceBinding { group, binding }| (group, binding)),
        );
        h.write_handle(ty.index());
        h.write_opt_handle(init.map(Handle::index));
        h.write_u8(memory_decorations.bits());
    }

    h.write_tag(0x06);
    h.write_len(global_expressions.len());
    for (handle, expr) in global_expressions.iter() {
        h.write_handle(handle.index());
        hash_expression(&mut h, expr);
    }

    h.write_tag(0x07);
    h.write_len(functions.len());
    for (handle, func) in functions.iter() {
        h.write_handle(handle.index());
        hash_function(&mut h, func);
    }

    h.write_tag(0x08);
    h.write_len(entry_points.len());
    for ep in entry_points {
        hash_entry_point(&mut h, ep);
    }

    h.write_tag(0x09);
    h.write_opt_handle(diagnostic_filter_leaf.map(Handle::index));
    h.write_len(diagnostic_filters.len());
    for (handle, node) in diagnostic_filters.iter() {
        let DiagnosticFilterNode {
            inner:
                DiagnosticFilter {
                    new_severity,
                    triggering_rule,
                },
            parent,
        } = node;
        h.write_handle(handle.index());
        h.write_u8(*new_severity as u8);
        match triggering_rule {
            FilterableTriggeringRule::Standard(rule) => {
                h.write_tag(1);
                let StandardFilterableTriggeringRule::DerivativeUniformity = rule;
                h.write_tag(1);
            }
            FilterableTriggeringRule::Unknown(s) => {
                h.write_tag(2);
                h.write_str(s);
            }
            FilterableTriggeringRule::User(pair) => {
                h.write_tag(3);
                h.write_str(&pair[0]);
                h.write_str(&pair[1]);
            }
        }
        h.write_opt_handle(parent.map(Handle::index));
    }

    h.finish()
}

fn hash_special_types(h: &mut CanonicalHasher, st: &SpecialTypes) {
    let SpecialTypes {
        ray_desc,
        ray_intersection,
        ray_vertex_return,
        external_texture_params,
        external_texture_transfer_function,
        predeclared_types,
    } = st;
    h.write_opt_handle(ray_desc.map(Handle::index));
    h.write_opt_handle(ray_intersection.map(Handle::index));
    h.write_opt_handle(ray_vertex_return.map(Handle::index));
    h.write_opt_handle(external_texture_params.map(Handle::index));
    h.write_opt_handle(external_texture_transfer_function.map(Handle::index));
    h.write_len(predeclared_types.len());
    for (pre, ty) in predeclared_types {
        match pre {
            PredeclaredType::AtomicCompareExchangeWeakResult(s) => {
                h.write_tag(1);
                hash_scalar(h, *s);
            }
            PredeclaredType::ModfResult { size, scalar } => {
                h.write_tag(2);
                hash_opt_vector_size(h, *size);
                hash_scalar(h, *scalar);
            }
            PredeclaredType::FrexpResult { size, scalar } => {
                h.write_tag(3);
                hash_opt_vector_size(h, *size);
                hash_scalar(h, *scalar);
            }
        }
        h.write_handle(ty.index());
    }
}

fn hash_function(h: &mut CanonicalHasher, func: &Function) {
    let Function {
        name,
        arguments,
        result,
        local_variables,
        expressions,
        named_expressions,
        body,
        diagnostic_filter_leaf,
    } = func;
    h.write_opt_str(name.as_deref());
    h.write_len(arguments.len());
    for FunctionArgument { name, ty, binding } in arguments {
        h.write_opt_str(name.as_deref());
        h.write_handle(ty.index());
        hash_opt_binding(h, binding.as_ref());
    }
    match result {
        Some(FunctionResult { ty, binding }) => {
            h.write_u8(1);
            h.write_handle(ty.index());
            hash_opt_binding(h, binding.as_ref());
        }
        None => h.write_u8(0),
    }
    h.write_len(local_variables.len());
    for (handle, lv) in local_variables.iter() {
        let LocalVariable { name, ty, init } = lv;
        write_naga_local_var(
            h,
            handle.index(),
            name.as_deref(),
            ty.index(),
            init.map(Handle::index),
        );
    }
    h.write_len(expressions.len());
    for (handle, expr) in expressions.iter() {
        h.write_handle(handle.index());
        hash_expression(h, expr);
    }
    h.write_len(named_expressions.len());
    for (handle, expr_name) in named_expressions {
        h.write_handle(handle.index());
        h.write_str(expr_name);
    }
    hash_block(h, body);
    h.write_opt_handle(diagnostic_filter_leaf.map(Handle::index));
}

fn hash_entry_point(h: &mut CanonicalHasher, ep: &EntryPoint) {
    let EntryPoint {
        name,
        stage,
        early_depth_test,
        workgroup_size,
        workgroup_size_overrides,
        function,
        mesh_info,
        task_payload,
        incoming_ray_payload,
    } = ep;
    h.write_str(name);
    h.write_tag(match stage {
        ShaderStage::Vertex => 1,
        ShaderStage::Task => 2,
        ShaderStage::Mesh => 3,
        ShaderStage::Fragment => 4,
        ShaderStage::Compute => 5,
        ShaderStage::RayGeneration => 6,
        ShaderStage::Miss => 7,
        ShaderStage::AnyHit => 8,
        ShaderStage::ClosestHit => 9,
    });
    match early_depth_test {
        Some(EarlyDepthTest::Force) => h.write_tag(1),
        Some(EarlyDepthTest::Allow { conservative }) => {
            h.write_tag(2);
            h.write_tag(match conservative {
                ConservativeDepth::GreaterEqual => 1,
                ConservativeDepth::LessEqual => 2,
                ConservativeDepth::Unchanged => 3,
            });
        }
        None => h.write_tag(0),
    }
    write_naga_workgroup_size(
        h,
        *workgroup_size,
        workgroup_size_overrides.map(|arr| arr.map(|item| item.map(Handle::index))),
    );
    hash_function(h, function);
    write_naga_mesh_stage_info(
        h,
        mesh_info.as_ref().map(
            |MeshStageInfo {
                 topology,
                 max_vertices,
                 max_vertices_override,
                 max_primitives,
                 max_primitives_override,
                 vertex_output_type,
                 primitive_output_type,
                 output_variable,
             }| NagaMeshStageDigest {
                topology_tag: match topology {
                    MeshOutputTopology::Points => 1,
                    MeshOutputTopology::Lines => 2,
                    MeshOutputTopology::Triangles => 3,
                },
                max_vertices: *max_vertices,
                max_vertices_override: max_vertices_override.map(Handle::index),
                max_primitives: *max_primitives,
                max_primitives_override: max_primitives_override.map(Handle::index),
                vertex_output_type: vertex_output_type.index(),
                primitive_output_type: primitive_output_type.index(),
                output_variable: output_variable.index(),
            },
        ),
    );
    h.write_opt_handle(task_payload.map(Handle::index));
    h.write_opt_handle(incoming_ray_payload.map(Handle::index));
}
