//! Canonical domain-separated structural hash for `wgpu::naga::Module` IR.
//!
//! Ignores source `Span` offsets and `DocComments` while destructuring every semantic
//! field and enum variant so identically structured `ShaderSource::Naga` modules produce
//! deterministic `CRNP` v2 digests across whitespace, comments, and compiler spans.

use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::diagnostic_filter::{
    DiagnosticFilter, DiagnosticFilterNode, FilterableTriggeringRule,
    StandardFilterableTriggeringRule,
};
use wgpu::naga::{
    AddressSpace, ArraySize, AtomicFunction, BallotFindBitOrder, BinaryOperator, Binding, Block,
    BuiltIn, ConservativeDepth, Constant, CooperativeData, CooperativeRole, CooperativeSize,
    DerivativeAxis, DerivativeControl, EarlyDepthTest, EntryPoint, Expression, Function,
    FunctionArgument, FunctionResult, GatherMode, GlobalVariable, Handle, HitObjectFunction,
    HitObjectQuery, ImageClass, ImageDimension, ImageQuery, Interpolation, Literal, LocalVariable,
    MathFunction, MeshOutputTopology, MeshStageInfo, Module, Override, PredeclaredType, Range,
    RayPipelineFunction, RayQueryFunction, RelationalFunction, ReorderHint, ResourceBinding,
    SampleLevel, Sampling, Scalar, ScalarKind, ShaderStage, SpecialTypes, Statement, StorageFormat,
    StructMember, SwitchCase, SwitchValue, SwizzleComponent, Type, TypeInner, UnaryOperator,
    VectorSize,
};

/// Computes the deterministic canonical structural `CRNP_NAGA_V1` hash of `module`.
pub(super) fn hash_naga_module(module: &Module) -> u64 {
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
        h.write_handle(handle.index());
        h.write_opt_str(name.as_deref());
        h.write_handle(ty.index());
        h.write_handle(init.index());
    }

    h.write_tag(0x04);
    h.write_len(overrides.len());
    for (handle, ov) in overrides.iter() {
        let Override { name, id, ty, init } = ov;
        h.write_handle(handle.index());
        h.write_opt_str(name.as_deref());
        match id {
            Some(v) => {
                h.write_u8(1);
                h.write_u16(*v);
            }
            None => h.write_u8(0),
        }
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
        match binding {
            Some(ResourceBinding { group, binding }) => {
                h.write_u8(1);
                h.write_u32(*group);
                h.write_u32(*binding);
            }
            None => h.write_u8(0),
        }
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

fn hash_scalar(h: &mut CanonicalHasher, s: Scalar) {
    let Scalar { kind, width } = s;
    let kind_tag = match kind {
        ScalarKind::Sint => 1,
        ScalarKind::Uint => 2,
        ScalarKind::Float => 3,
        ScalarKind::Bool => 4,
        ScalarKind::AbstractInt => 5,
        ScalarKind::AbstractFloat => 6,
    };
    h.write_tag(kind_tag);
    h.write_u8(width);
}

fn hash_opt_vector_size(h: &mut CanonicalHasher, size: Option<VectorSize>) {
    match size {
        Some(v) => {
            h.write_u8(1);
            h.write_u8(v as u8);
        }
        None => h.write_u8(0),
    }
}

fn hash_address_space(h: &mut CanonicalHasher, space: AddressSpace) {
    match space {
        AddressSpace::Function => h.write_tag(1),
        AddressSpace::Private => h.write_tag(2),
        AddressSpace::WorkGroup => h.write_tag(3),
        AddressSpace::Uniform => h.write_tag(4),
        AddressSpace::Storage { access } => {
            h.write_tag(5);
            h.write_u32(access.bits());
        }
        AddressSpace::Handle => h.write_tag(6),
        AddressSpace::Immediate => h.write_tag(7),
        AddressSpace::TaskPayload => h.write_tag(8),
        AddressSpace::RayPayload => h.write_tag(9),
        AddressSpace::IncomingRayPayload => h.write_tag(10),
    }
}

fn hash_array_size(h: &mut CanonicalHasher, size: ArraySize) {
    match size {
        ArraySize::Constant(n) => {
            h.write_tag(1);
            h.write_u32(n.get());
        }
        ArraySize::Pending(ov) => {
            h.write_tag(2);
            h.write_handle(ov.index());
        }
        ArraySize::Dynamic => h.write_tag(3),
    }
}

fn hash_type(h: &mut CanonicalHasher, ty: &Type) {
    let Type { name, inner } = ty;
    h.write_opt_str(name.as_deref());
    match inner {
        TypeInner::Scalar(s) => {
            h.write_tag(1);
            hash_scalar(h, *s);
        }
        TypeInner::Vector { size, scalar } => {
            h.write_tag(2);
            h.write_u8(*size as u8);
            hash_scalar(h, *scalar);
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            h.write_tag(3);
            h.write_u8(*columns as u8);
            h.write_u8(*rows as u8);
            hash_scalar(h, *scalar);
        }
        TypeInner::CooperativeMatrix {
            columns,
            rows,
            scalar,
            role,
        } => {
            h.write_tag(4);
            h.write_u8(match columns {
                CooperativeSize::Eight => 8,
                CooperativeSize::Sixteen => 16,
            });
            h.write_u8(match rows {
                CooperativeSize::Eight => 8,
                CooperativeSize::Sixteen => 16,
            });
            hash_scalar(h, *scalar);
            h.write_tag(match role {
                CooperativeRole::A => 1,
                CooperativeRole::B => 2,
                CooperativeRole::C => 3,
            });
        }
        TypeInner::Atomic(s) => {
            h.write_tag(5);
            hash_scalar(h, *s);
        }
        TypeInner::Pointer { base, space } => {
            h.write_tag(6);
            h.write_handle(base.index());
            hash_address_space(h, *space);
        }
        TypeInner::ValuePointer {
            size,
            scalar,
            space,
        } => {
            h.write_tag(7);
            hash_opt_vector_size(h, *size);
            hash_scalar(h, *scalar);
            hash_address_space(h, *space);
        }
        TypeInner::Array { base, size, stride } => {
            h.write_tag(8);
            h.write_handle(base.index());
            hash_array_size(h, *size);
            h.write_u32(*stride);
        }
        TypeInner::Struct { members, span } => {
            h.write_tag(9);
            h.write_u32(*span);
            h.write_len(members.len());
            for StructMember {
                name,
                ty,
                binding,
                offset,
            } in members
            {
                h.write_opt_str(name.as_deref());
                h.write_handle(ty.index());
                hash_opt_binding(h, binding.as_ref());
                h.write_u32(*offset);
            }
        }
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => {
            h.write_tag(10);
            h.write_tag(match dim {
                ImageDimension::D1 => 1,
                ImageDimension::D2 => 2,
                ImageDimension::D3 => 3,
                ImageDimension::Cube => 4,
            });
            h.write_bool(*arrayed);
            match class {
                ImageClass::Sampled { kind, multi } => {
                    h.write_tag(1);
                    h.write_u8(*kind as u8);
                    h.write_bool(*multi);
                }
                ImageClass::Depth { multi } => {
                    h.write_tag(2);
                    h.write_bool(*multi);
                }
                ImageClass::External => h.write_tag(3),
                ImageClass::Storage { format, access } => {
                    h.write_tag(4);
                    hash_storage_format(h, *format);
                    h.write_u32(access.bits());
                }
            }
        }
        TypeInner::Sampler { comparison } => {
            h.write_tag(11);
            h.write_bool(*comparison);
        }
        TypeInner::AccelerationStructure { vertex_return } => {
            h.write_tag(12);
            h.write_bool(*vertex_return);
        }
        TypeInner::RayQuery { vertex_return } => {
            h.write_tag(13);
            h.write_bool(*vertex_return);
        }
        TypeInner::HitObject => h.write_tag(14),
        TypeInner::BindingArray { base, size } => {
            h.write_tag(15);
            h.write_handle(base.index());
            hash_array_size(h, *size);
        }
    }
}

fn hash_storage_format(h: &mut CanonicalHasher, fmt: StorageFormat) {
    let tag = match fmt {
        StorageFormat::R8Unorm => 1,
        StorageFormat::R8Snorm => 2,
        StorageFormat::R8Uint => 3,
        StorageFormat::R8Sint => 4,
        StorageFormat::R16Uint => 5,
        StorageFormat::R16Sint => 6,
        StorageFormat::R16Float => 7,
        StorageFormat::Rg8Unorm => 8,
        StorageFormat::Rg8Snorm => 9,
        StorageFormat::Rg8Uint => 10,
        StorageFormat::Rg8Sint => 11,
        StorageFormat::R32Uint => 12,
        StorageFormat::R32Sint => 13,
        StorageFormat::R32Float => 14,
        StorageFormat::Rg16Uint => 15,
        StorageFormat::Rg16Sint => 16,
        StorageFormat::Rg16Float => 17,
        StorageFormat::Rgba8Unorm => 18,
        StorageFormat::Rgba8Snorm => 19,
        StorageFormat::Rgba8Uint => 20,
        StorageFormat::Rgba8Sint => 21,
        StorageFormat::Bgra8Unorm => 22,
        StorageFormat::Rgb10a2Uint => 23,
        StorageFormat::Rgb10a2Unorm => 24,
        StorageFormat::Rg11b10Ufloat => 25,
        StorageFormat::R64Uint => 26,
        StorageFormat::Rg32Uint => 27,
        StorageFormat::Rg32Sint => 28,
        StorageFormat::Rg32Float => 29,
        StorageFormat::Rgba16Uint => 30,
        StorageFormat::Rgba16Sint => 31,
        StorageFormat::Rgba16Float => 32,
        StorageFormat::Rgba32Uint => 33,
        StorageFormat::Rgba32Sint => 34,
        StorageFormat::Rgba32Float => 35,
        StorageFormat::R16Unorm => 36,
        StorageFormat::R16Snorm => 37,
        StorageFormat::Rg16Unorm => 38,
        StorageFormat::Rg16Snorm => 39,
        StorageFormat::Rgba16Unorm => 40,
        StorageFormat::Rgba16Snorm => 41,
    };
    h.write_tag(tag);
}

fn hash_builtin(h: &mut CanonicalHasher, b: BuiltIn) {
    match b {
        BuiltIn::PrimitiveIndex => h.write_tag(1),
        BuiltIn::Position { invariant } => {
            h.write_tag(2);
            h.write_bool(invariant);
        }
        BuiltIn::ViewIndex => h.write_tag(3),
        BuiltIn::BaseInstance => h.write_tag(4),
        BuiltIn::BaseVertex => h.write_tag(5),
        BuiltIn::ClipDistances => h.write_tag(6),
        BuiltIn::CullDistance => h.write_tag(7),
        BuiltIn::InstanceIndex => h.write_tag(8),
        BuiltIn::PointSize => h.write_tag(9),
        BuiltIn::VertexIndex => h.write_tag(10),
        BuiltIn::DrawIndex => h.write_tag(11),
        BuiltIn::FragDepth => h.write_tag(12),
        BuiltIn::PointCoord => h.write_tag(13),
        BuiltIn::FrontFacing => h.write_tag(14),
        BuiltIn::Barycentric { perspective } => {
            h.write_tag(15);
            h.write_bool(perspective);
        }
        BuiltIn::SampleIndex => h.write_tag(16),
        BuiltIn::SampleMask => h.write_tag(17),
        BuiltIn::GlobalInvocationId => h.write_tag(18),
        BuiltIn::LocalInvocationId => h.write_tag(19),
        BuiltIn::LocalInvocationIndex => h.write_tag(20),
        BuiltIn::WorkGroupId => h.write_tag(21),
        BuiltIn::WorkGroupSize => h.write_tag(22),
        BuiltIn::NumWorkGroups => h.write_tag(23),
        BuiltIn::NumSubgroups => h.write_tag(24),
        BuiltIn::SubgroupId => h.write_tag(25),
        BuiltIn::SubgroupSize => h.write_tag(26),
        BuiltIn::SubgroupInvocationId => h.write_tag(27),
        BuiltIn::MeshTaskSize => h.write_tag(28),
        BuiltIn::CullPrimitive => h.write_tag(29),
        BuiltIn::PointIndex => h.write_tag(30),
        BuiltIn::LineIndices => h.write_tag(31),
        BuiltIn::TriangleIndices => h.write_tag(32),
        BuiltIn::VertexCount => h.write_tag(33),
        BuiltIn::Vertices => h.write_tag(34),
        BuiltIn::PrimitiveCount => h.write_tag(35),
        BuiltIn::Primitives => h.write_tag(36),
        BuiltIn::RayInvocationId => h.write_tag(37),
        BuiltIn::NumRayInvocations => h.write_tag(38),
        BuiltIn::InstanceCustomData => h.write_tag(39),
        BuiltIn::GeometryIndex => h.write_tag(40),
        BuiltIn::WorldRayOrigin => h.write_tag(41),
        BuiltIn::WorldRayDirection => h.write_tag(42),
        BuiltIn::ObjectRayOrigin => h.write_tag(43),
        BuiltIn::ObjectRayDirection => h.write_tag(44),
        BuiltIn::RayTmin => h.write_tag(45),
        BuiltIn::RayTCurrentMax => h.write_tag(46),
        BuiltIn::ObjectToWorld => h.write_tag(47),
        BuiltIn::WorldToObject => h.write_tag(48),
        BuiltIn::HitKind => h.write_tag(49),
        BuiltIn::HitBarycentrics => h.write_tag(50),
    }
}

fn hash_opt_binding(h: &mut CanonicalHasher, binding: Option<&Binding>) {
    match binding {
        None => h.write_u8(0),
        Some(Binding::BuiltIn(b)) => {
            h.write_u8(1);
            hash_builtin(h, *b);
        }
        Some(Binding::Location {
            location,
            interpolation,
            sampling,
            blend_src,
            per_primitive,
        }) => {
            h.write_u8(2);
            h.write_u32(*location);
            match interpolation {
                Some(i) => {
                    h.write_u8(1);
                    h.write_tag(match i {
                        Interpolation::Perspective => 1,
                        Interpolation::Linear => 2,
                        Interpolation::Flat => 3,
                        Interpolation::PerVertex => 4,
                    });
                }
                None => h.write_u8(0),
            }
            match sampling {
                Some(s) => {
                    h.write_u8(1);
                    h.write_tag(match s {
                        Sampling::Center => 1,
                        Sampling::Centroid => 2,
                        Sampling::Sample => 3,
                        Sampling::First => 4,
                        Sampling::Either => 5,
                    });
                }
                None => h.write_u8(0),
            }
            match blend_src {
                Some(v) => {
                    h.write_u8(1);
                    h.write_u32(*v);
                }
                None => h.write_u8(0),
            }
            h.write_bool(*per_primitive);
        }
    }
}

fn hash_literal(h: &mut CanonicalHasher, lit: Literal) {
    match lit {
        Literal::F64(v) => {
            h.write_tag(1);
            h.write_f64(v);
        }
        Literal::F32(v) => {
            h.write_tag(2);
            h.write_f32(v);
        }
        Literal::F16(v) => {
            h.write_tag(3);
            let bits = if v.is_nan() { 0x7E00u16 } else { v.to_bits() };
            h.write_u16(bits);
        }
        Literal::U16(v) => {
            h.write_tag(4);
            h.write_u16(v);
        }
        Literal::I16(v) => {
            h.write_tag(5);
            h.write_i16(v);
        }
        Literal::U32(v) => {
            h.write_tag(6);
            h.write_u32(v);
        }
        Literal::I32(v) => {
            h.write_tag(7);
            h.write_i32(v);
        }
        Literal::U64(v) => {
            h.write_tag(8);
            h.write_u64(v);
        }
        Literal::I64(v) => {
            h.write_tag(9);
            h.write_i64(v);
        }
        Literal::Bool(v) => {
            h.write_tag(10);
            h.write_bool(v);
        }
        Literal::AbstractInt(v) => {
            h.write_tag(11);
            h.write_i64(v);
        }
        Literal::AbstractFloat(v) => {
            h.write_tag(12);
            h.write_f64(v);
        }
    }
}

fn hash_expression(h: &mut CanonicalHasher, expr: &Expression) {
    match expr {
        Expression::Literal(lit) => {
            h.write_tag(1);
            hash_literal(h, *lit);
        }
        Expression::Constant(c) => {
            h.write_tag(2);
            h.write_handle(c.index());
        }
        Expression::Override(o) => {
            h.write_tag(3);
            h.write_handle(o.index());
        }
        Expression::ZeroValue(ty) => {
            h.write_tag(4);
            h.write_handle(ty.index());
        }
        Expression::Compose { ty, components } => {
            h.write_tag(5);
            h.write_handle(ty.index());
            h.write_len(components.len());
            for c in components {
                h.write_handle(c.index());
            }
        }
        Expression::Access { base, index } => {
            h.write_tag(6);
            h.write_handle(base.index());
            h.write_handle(index.index());
        }
        Expression::AccessIndex { base, index } => {
            h.write_tag(7);
            h.write_handle(base.index());
            h.write_u32(*index);
        }
        Expression::Splat { size, value } => {
            h.write_tag(8);
            h.write_u8(*size as u8);
            h.write_handle(value.index());
        }
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            h.write_tag(9);
            h.write_u8(*size as u8);
            h.write_handle(vector.index());
            for c in pattern {
                h.write_u8(*c as u8);
            }
        }
        Expression::FunctionArgument(idx) => {
            h.write_tag(10);
            h.write_u32(*idx);
        }
        Expression::GlobalVariable(gv) => {
            h.write_tag(11);
            h.write_handle(gv.index());
        }
        Expression::LocalVariable(lv) => {
            h.write_tag(12);
            h.write_handle(lv.index());
        }
        Expression::Load { pointer } => {
            h.write_tag(13);
            h.write_handle(pointer.index());
        }
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => {
            h.write_tag(14);
            h.write_handle(image.index());
            h.write_handle(sampler.index());
            match gather {
                Some(SwizzleComponent::X) => h.write_u8(1),
                Some(SwizzleComponent::Y) => h.write_u8(2),
                Some(SwizzleComponent::Z) => h.write_u8(3),
                Some(SwizzleComponent::W) => h.write_u8(4),
                None => h.write_u8(0),
            }
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_opt_handle(offset.map(Handle::index));
            match *level {
                SampleLevel::Auto => h.write_tag(1),
                SampleLevel::Zero => h.write_tag(2),
                SampleLevel::Exact(e) => {
                    h.write_tag(3);
                    h.write_handle(e.index());
                }
                SampleLevel::Bias(e) => {
                    h.write_tag(4);
                    h.write_handle(e.index());
                }
                SampleLevel::Gradient { x, y } => {
                    h.write_tag(5);
                    h.write_handle(x.index());
                    h.write_handle(y.index());
                }
            }
            h.write_opt_handle(depth_ref.map(Handle::index));
            h.write_bool(*clamp_to_edge);
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            h.write_tag(15);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_opt_handle(sample.map(Handle::index));
            h.write_opt_handle(level.map(Handle::index));
        }
        Expression::ImageQuery { image, query } => {
            h.write_tag(16);
            h.write_handle(image.index());
            match query {
                ImageQuery::Size { level } => {
                    h.write_tag(1);
                    h.write_opt_handle(level.map(Handle::index));
                }
                ImageQuery::NumLevels => h.write_tag(2),
                ImageQuery::NumLayers => h.write_tag(3),
                ImageQuery::NumSamples => h.write_tag(4),
            }
        }
        Expression::Unary { op, expr } => {
            h.write_tag(17);
            h.write_tag(match op {
                UnaryOperator::Negate => 1,
                UnaryOperator::LogicalNot => 2,
                UnaryOperator::BitwiseNot => 3,
            });
            h.write_handle(expr.index());
        }
        Expression::Binary { op, left, right } => {
            h.write_tag(18);
            h.write_tag(match op {
                BinaryOperator::Add => 1,
                BinaryOperator::Subtract => 2,
                BinaryOperator::Multiply => 3,
                BinaryOperator::Divide => 4,
                BinaryOperator::Modulo => 5,
                BinaryOperator::Equal => 6,
                BinaryOperator::NotEqual => 7,
                BinaryOperator::Less => 8,
                BinaryOperator::LessEqual => 9,
                BinaryOperator::Greater => 10,
                BinaryOperator::GreaterEqual => 11,
                BinaryOperator::And => 12,
                BinaryOperator::ExclusiveOr => 13,
                BinaryOperator::InclusiveOr => 14,
                BinaryOperator::LogicalAnd => 15,
                BinaryOperator::LogicalOr => 16,
                BinaryOperator::ShiftLeft => 17,
                BinaryOperator::ShiftRight => 18,
            });
            h.write_handle(left.index());
            h.write_handle(right.index());
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            h.write_tag(19);
            h.write_handle(condition.index());
            h.write_handle(accept.index());
            h.write_handle(reject.index());
        }
        Expression::Derivative { axis, ctrl, expr } => {
            h.write_tag(20);
            h.write_tag(match axis {
                DerivativeAxis::X => 1,
                DerivativeAxis::Y => 2,
                DerivativeAxis::Width => 3,
            });
            h.write_tag(match ctrl {
                DerivativeControl::Coarse => 1,
                DerivativeControl::Fine => 2,
                DerivativeControl::None => 3,
            });
            h.write_handle(expr.index());
        }
        Expression::Relational { fun, argument } => {
            h.write_tag(21);
            h.write_tag(match fun {
                RelationalFunction::All => 1,
                RelationalFunction::Any => 2,
                RelationalFunction::IsNan => 3,
                RelationalFunction::IsInf => 4,
            });
            h.write_handle(argument.index());
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            h.write_tag(22);
            h.write_tag(match fun {
                MathFunction::Abs => 1,
                MathFunction::Min => 2,
                MathFunction::Max => 3,
                MathFunction::Clamp => 4,
                MathFunction::Saturate => 5,
                MathFunction::Cos => 6,
                MathFunction::Cosh => 7,
                MathFunction::Sin => 8,
                MathFunction::Sinh => 9,
                MathFunction::Tan => 10,
                MathFunction::Tanh => 11,
                MathFunction::Acos => 12,
                MathFunction::Asin => 13,
                MathFunction::Atan => 14,
                MathFunction::Atan2 => 15,
                MathFunction::Asinh => 16,
                MathFunction::Acosh => 17,
                MathFunction::Atanh => 18,
                MathFunction::Radians => 19,
                MathFunction::Degrees => 20,
                MathFunction::Ceil => 21,
                MathFunction::Floor => 22,
                MathFunction::Round => 23,
                MathFunction::Fract => 24,
                MathFunction::Trunc => 25,
                MathFunction::Modf => 26,
                MathFunction::Frexp => 27,
                MathFunction::Ldexp => 28,
                MathFunction::Exp => 29,
                MathFunction::Exp2 => 30,
                MathFunction::Log => 31,
                MathFunction::Log2 => 32,
                MathFunction::Pow => 33,
                MathFunction::Dot => 34,
                MathFunction::Dot4I8Packed => 35,
                MathFunction::Dot4U8Packed => 36,
                MathFunction::Outer => 37,
                MathFunction::Cross => 38,
                MathFunction::Distance => 39,
                MathFunction::Length => 40,
                MathFunction::Normalize => 41,
                MathFunction::FaceForward => 42,
                MathFunction::Reflect => 43,
                MathFunction::Refract => 44,
                MathFunction::Sign => 45,
                MathFunction::Fma => 46,
                MathFunction::Mix => 47,
                MathFunction::Step => 48,
                MathFunction::SmoothStep => 49,
                MathFunction::Sqrt => 50,
                MathFunction::InverseSqrt => 51,
                MathFunction::Inverse => 52,
                MathFunction::Transpose => 53,
                MathFunction::Determinant => 54,
                MathFunction::QuantizeToF16 => 55,
                MathFunction::CountTrailingZeros => 56,
                MathFunction::CountLeadingZeros => 57,
                MathFunction::CountOneBits => 58,
                MathFunction::ReverseBits => 59,
                MathFunction::ExtractBits => 60,
                MathFunction::InsertBits => 61,
                MathFunction::FirstTrailingBit => 62,
                MathFunction::FirstLeadingBit => 63,
                MathFunction::Pack4x8snorm => 64,
                MathFunction::Pack4x8unorm => 65,
                MathFunction::Pack2x16snorm => 66,
                MathFunction::Pack2x16unorm => 67,
                MathFunction::Pack2x16float => 68,
                MathFunction::Pack4xI8 => 69,
                MathFunction::Pack4xU8 => 70,
                MathFunction::Pack4xI8Clamp => 71,
                MathFunction::Pack4xU8Clamp => 72,
                MathFunction::Unpack4x8snorm => 73,
                MathFunction::Unpack4x8unorm => 74,
                MathFunction::Unpack2x16snorm => 75,
                MathFunction::Unpack2x16unorm => 76,
                MathFunction::Unpack2x16float => 77,
                MathFunction::Unpack4xI8 => 78,
                MathFunction::Unpack4xU8 => 79,
            });
            h.write_handle(arg.index());
            h.write_opt_handle(arg1.map(Handle::index));
            h.write_opt_handle(arg2.map(Handle::index));
            h.write_opt_handle(arg3.map(Handle::index));
        }
        Expression::As { expr, target } => {
            h.write_tag(23);
            h.write_handle(expr.index());
            hash_scalar(h, *target);
        }
        Expression::Bitcast { expr, ty } => {
            h.write_tag(24);
            h.write_handle(expr.index());
            h.write_handle(ty.index());
        }
        Expression::CallResult(f) => {
            h.write_tag(25);
            h.write_handle(f.index());
        }
        Expression::AtomicResult { ty, comparison } => {
            h.write_tag(26);
            h.write_handle(ty.index());
            h.write_bool(*comparison);
        }
        Expression::WorkGroupUniformLoadResult { ty } => {
            h.write_tag(27);
            h.write_handle(ty.index());
        }
        Expression::ArrayLength(e) => {
            h.write_tag(28);
            h.write_handle(e.index());
        }
        Expression::RayQueryVertexPositions { query, committed } => {
            h.write_tag(29);
            h.write_handle(query.index());
            h.write_bool(*committed);
        }
        Expression::RayQueryProceedResult => h.write_tag(30),
        Expression::RayQueryGetIntersection { query, committed } => {
            h.write_tag(31);
            h.write_handle(query.index());
            h.write_bool(*committed);
        }
        Expression::HitObjectQuery { hit_object, query } => {
            h.write_tag(32);
            h.write_handle(hit_object.index());
            h.write_tag(match query {
                HitObjectQuery::IsEmpty => 1,
                HitObjectQuery::IsHit => 2,
                HitObjectQuery::IsMiss => 3,
                HitObjectQuery::Intersection => 4,
            });
        }
        Expression::SubgroupBallotResult => h.write_tag(33),
        Expression::SubgroupOperationResult { ty } => {
            h.write_tag(34);
            h.write_handle(ty.index());
        }
        Expression::CooperativeLoad {
            columns,
            rows,
            role,
            data: CooperativeData {
                pointer,
                stride,
                row_major,
            },
        } => {
            h.write_tag(35);
            h.write_u8(match columns {
                CooperativeSize::Eight => 8,
                CooperativeSize::Sixteen => 16,
            });
            h.write_u8(match rows {
                CooperativeSize::Eight => 8,
                CooperativeSize::Sixteen => 16,
            });
            h.write_tag(match role {
                CooperativeRole::A => 1,
                CooperativeRole::B => 2,
                CooperativeRole::C => 3,
            });
            h.write_handle(pointer.index());
            h.write_handle(stride.index());
            h.write_bool(*row_major);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            h.write_tag(36);
            h.write_handle(a.index());
            h.write_handle(b.index());
            h.write_handle(c.index());
        }
    }
}

fn hash_atomic_fun(h: &mut CanonicalHasher, fun: AtomicFunction) {
    match fun {
        AtomicFunction::Add => h.write_tag(1),
        AtomicFunction::Subtract => h.write_tag(2),
        AtomicFunction::And => h.write_tag(3),
        AtomicFunction::ExclusiveOr => h.write_tag(4),
        AtomicFunction::InclusiveOr => h.write_tag(5),
        AtomicFunction::Min => h.write_tag(6),
        AtomicFunction::Max => h.write_tag(7),
        AtomicFunction::Exchange { compare } => {
            h.write_tag(8);
            h.write_opt_handle(compare.map(Handle::index));
        }
    }
}

fn hash_block(h: &mut CanonicalHasher, block: &Block) {
    h.write_len(block.len());
    for stmt in block.iter() {
        hash_statement(h, stmt);
    }
}

fn hash_statement(h: &mut CanonicalHasher, stmt: &Statement) {
    match stmt {
        Statement::Emit(range) => {
            h.write_tag(1);
            let r = Range::index_range(range);
            h.write_u32(r.start);
            h.write_u32(r.end);
        }
        Statement::Block(block) => {
            h.write_tag(2);
            hash_block(h, block);
        }
        Statement::If {
            condition,
            accept,
            reject,
        } => {
            h.write_tag(3);
            h.write_handle(condition.index());
            hash_block(h, accept);
            hash_block(h, reject);
        }
        Statement::Switch { selector, cases } => {
            h.write_tag(4);
            h.write_handle(selector.index());
            h.write_len(cases.len());
            for SwitchCase {
                value,
                body,
                fall_through,
            } in cases
            {
                match *value {
                    SwitchValue::I32(v) => {
                        h.write_tag(1);
                        h.write_i32(v);
                    }
                    SwitchValue::U32(v) => {
                        h.write_tag(2);
                        h.write_u32(v);
                    }
                    SwitchValue::Default => h.write_tag(3),
                }
                hash_block(h, body);
                h.write_bool(*fall_through);
            }
        }
        Statement::Loop {
            body,
            continuing,
            break_if,
        } => {
            h.write_tag(5);
            hash_block(h, body);
            hash_block(h, continuing);
            h.write_opt_handle(break_if.map(Handle::index));
        }
        Statement::Break => h.write_tag(6),
        Statement::Continue => h.write_tag(7),
        Statement::Return { value } => {
            h.write_tag(8);
            h.write_opt_handle(value.map(Handle::index));
        }
        Statement::Kill => h.write_tag(9),
        Statement::ControlBarrier(b) => {
            h.write_tag(10);
            h.write_u32(b.bits());
        }
        Statement::MemoryBarrier(b) => {
            h.write_tag(11);
            h.write_u32(b.bits());
        }
        Statement::Store { pointer, value } => {
            h.write_tag(12);
            h.write_handle(pointer.index());
            h.write_handle(value.index());
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => {
            h.write_tag(13);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_handle(value.index());
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            result,
        } => {
            h.write_tag(14);
            h.write_handle(pointer.index());
            hash_atomic_fun(h, *fun);
            h.write_handle(value.index());
            h.write_opt_handle(result.map(Handle::index));
        }
        Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            fun,
            value,
        } => {
            h.write_tag(15);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            hash_atomic_fun(h, *fun);
            h.write_handle(value.index());
        }
        Statement::WorkGroupUniformLoad { pointer, result } => {
            h.write_tag(16);
            h.write_handle(pointer.index());
            h.write_handle(result.index());
        }
        Statement::Call {
            function,
            arguments,
            result,
        } => {
            h.write_tag(17);
            h.write_handle(function.index());
            h.write_len(arguments.len());
            for a in arguments {
                h.write_handle(a.index());
            }
            h.write_opt_handle(result.map(Handle::index));
        }
        Statement::RayQuery { query, fun } => {
            h.write_tag(18);
            h.write_handle(query.index());
            match fun {
                RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } => {
                    h.write_tag(1);
                    h.write_handle(acceleration_structure.index());
                    h.write_handle(descriptor.index());
                }
                RayQueryFunction::Proceed { result } => {
                    h.write_tag(2);
                    h.write_handle(result.index());
                }
                RayQueryFunction::GenerateIntersection { hit_t } => {
                    h.write_tag(3);
                    h.write_handle(hit_t.index());
                }
                RayQueryFunction::ConfirmIntersection => h.write_tag(4),
                RayQueryFunction::Terminate => h.write_tag(5),
                RayQueryFunction::Begin => h.write_tag(6),
            }
        }
        Statement::RayPipelineFunction(rf) => {
            h.write_tag(19);
            match *rf {
                RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    h.write_tag(1);
                    h.write_handle(acceleration_structure.index());
                    h.write_handle(descriptor.index());
                    h.write_handle(payload.index());
                }
                RayPipelineFunction::ReorderThread { hint, bits } => {
                    h.write_tag(2);
                    h.write_handle(hint.index());
                    h.write_handle(bits.index());
                }
            }
        }
        Statement::HitObject { hit_object, fun } => {
            h.write_tag(20);
            h.write_handle(hit_object.index());
            match *fun {
                HitObjectFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    h.write_tag(1);
                    h.write_handle(acceleration_structure.index());
                    h.write_handle(descriptor.index());
                    h.write_handle(payload.index());
                }
                HitObjectFunction::RecordMiss { descriptor } => {
                    h.write_tag(2);
                    h.write_handle(descriptor.index());
                }
                HitObjectFunction::RecordFromQuery { query } => {
                    h.write_tag(3);
                    h.write_handle(query.index());
                }
                HitObjectFunction::RecordEmpty => h.write_tag(4),
                HitObjectFunction::ExecuteShader { payload } => {
                    h.write_tag(5);
                    h.write_handle(payload.index());
                }
                HitObjectFunction::Reorder { hint } => {
                    h.write_tag(6);
                    match hint {
                        Some(ReorderHint { hint, bits }) => {
                            h.write_u8(1);
                            h.write_handle(hint.index());
                            h.write_handle(bits.index());
                        }
                        None => h.write_u8(0),
                    }
                }
            }
        }
        Statement::SubgroupBallot { result, predicate } => {
            h.write_tag(21);
            h.write_handle(result.index());
            h.write_opt_handle(predicate.map(Handle::index));
        }
        Statement::SubgroupGather {
            mode,
            argument,
            result,
        } => {
            h.write_tag(22);
            match *mode {
                GatherMode::BroadcastFirst => h.write_tag(1),
                GatherMode::Broadcast(e) => {
                    h.write_tag(2);
                    h.write_handle(e.index());
                }
                GatherMode::Shuffle(e) => {
                    h.write_tag(3);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleDown(e) => {
                    h.write_tag(4);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleUp(e) => {
                    h.write_tag(5);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleXor(e) => {
                    h.write_tag(6);
                    h.write_handle(e.index());
                }
                GatherMode::QuadBroadcast(e) => {
                    h.write_tag(7);
                    h.write_handle(e.index());
                }
                GatherMode::QuadSwap(d) => {
                    h.write_tag(8);
                    h.write_u8(d as u8);
                }
            }
            h.write_handle(argument.index());
            h.write_handle(result.index());
        }
        Statement::SubgroupCollectiveOperation {
            op,
            collective_op,
            argument,
            result,
        } => {
            h.write_tag(23);
            h.write_u8(*op as u8);
            h.write_u8(*collective_op as u8);
            h.write_handle(argument.index());
            h.write_handle(result.index());
        }
        Statement::SubgroupBallotFindBit {
            order,
            argument,
            result,
        } => {
            h.write_tag(24);
            h.write_tag(match order {
                BallotFindBitOrder::Lsb => 1,
                BallotFindBitOrder::Msb => 2,
            });
            h.write_handle(argument.index());
            h.write_handle(result.index());
        }
        Statement::CooperativeStore {
            target,
            data: CooperativeData {
                pointer,
                stride,
                row_major,
            },
        } => {
            h.write_tag(25);
            h.write_handle(target.index());
            h.write_handle(pointer.index());
            h.write_handle(stride.index());
            h.write_bool(*row_major);
        }
        Statement::DebugPrintf { format, arguments } => {
            h.write_tag(26);
            h.write_str(format);
            h.write_len(arguments.len());
            for a in arguments {
                h.write_handle(a.index());
            }
        }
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
        h.write_handle(handle.index());
        h.write_opt_str(name.as_deref());
        h.write_handle(ty.index());
        h.write_opt_handle(init.map(Handle::index));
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
    for &w in workgroup_size {
        h.write_u32(w);
    }
    match workgroup_size_overrides {
        Some(arr) => {
            h.write_u8(1);
            for item in arr {
                h.write_opt_handle(item.map(Handle::index));
            }
        }
        None => h.write_u8(0),
    }
    hash_function(h, function);
    match mesh_info {
        Some(MeshStageInfo {
            topology,
            max_vertices,
            max_vertices_override,
            max_primitives,
            max_primitives_override,
            vertex_output_type,
            primitive_output_type,
            output_variable,
        }) => {
            h.write_u8(1);
            h.write_tag(match topology {
                MeshOutputTopology::Points => 1,
                MeshOutputTopology::Lines => 2,
                MeshOutputTopology::Triangles => 3,
            });
            h.write_u32(*max_vertices);
            h.write_opt_handle(max_vertices_override.map(Handle::index));
            h.write_u32(*max_primitives);
            h.write_opt_handle(max_primitives_override.map(Handle::index));
            h.write_handle(vertex_output_type.index());
            h.write_handle(primitive_output_type.index());
            h.write_handle(output_variable.index());
        }
        None => h.write_u8(0),
    }
    h.write_opt_handle(task_payload.map(Handle::index));
    h.write_opt_handle(incoming_ray_payload.map(Handle::index));
}
