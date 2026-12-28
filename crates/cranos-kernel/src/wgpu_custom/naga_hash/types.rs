use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    write_naga_location_binding, write_naga_opt_u8, write_naga_scalar,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_coop_matrix, write_naga_tagged_handle, write_naga_tagged_tag_bool,
    write_naga_tagged_u32, write_naga_type_matrix, write_naga_type_scalar, write_naga_type_vector,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    AddressSpace, ArraySize, Binding, BuiltIn, CooperativeRole, CooperativeSize, ImageClass,
    ImageDimension, Interpolation, Sampling, Scalar, ScalarKind, StorageFormat, StructMember, Type,
    TypeInner, VectorSize,
};

#[inline]
const fn scalar_parts(s: Scalar) -> (u8, u8) {
    let kind_tag = match s.kind {
        ScalarKind::Sint => 1,
        ScalarKind::Uint => 2,
        ScalarKind::Float => 3,
        ScalarKind::Bool => 4,
        ScalarKind::AbstractInt => 5,
        ScalarKind::AbstractFloat => 6,
    };
    (kind_tag, s.width)
}

#[inline]
pub(super) const fn coop_size_u8(sz: CooperativeSize) -> u8 {
    match sz {
        CooperativeSize::Eight => 8,
        CooperativeSize::Sixteen => 16,
    }
}

#[inline]
pub(super) const fn coop_role_tag(role: CooperativeRole) -> u8 {
    match role {
        CooperativeRole::A => 1,
        CooperativeRole::B => 2,
        CooperativeRole::C => 3,
    }
}

pub(super) fn hash_scalar(h: &mut CanonicalHasher, s: Scalar) {
    let (kind_tag, width) = scalar_parts(s);
    write_naga_scalar(h, kind_tag, width);
}

pub(super) fn hash_opt_vector_size(h: &mut CanonicalHasher, size: Option<VectorSize>) {
    write_naga_opt_u8(h, size.map(|v| v as u8));
}

pub(super) fn hash_address_space(h: &mut CanonicalHasher, space: AddressSpace) {
    match space {
        AddressSpace::Function => h.write_tag(1),
        AddressSpace::Private => h.write_tag(2),
        AddressSpace::WorkGroup => h.write_tag(3),
        AddressSpace::Uniform => h.write_tag(4),
        AddressSpace::Storage { access } => write_naga_tagged_u32(h, 5, access.bits()),
        AddressSpace::Handle => h.write_tag(6),
        AddressSpace::Immediate => h.write_tag(7),
        AddressSpace::TaskPayload => h.write_tag(8),
        AddressSpace::RayPayload => h.write_tag(9),
        AddressSpace::IncomingRayPayload => h.write_tag(10),
    }
}

fn hash_array_size(h: &mut CanonicalHasher, size: ArraySize) {
    match size {
        ArraySize::Constant(n) => write_naga_tagged_u32(h, 1, n.get()),
        ArraySize::Pending(ov) => write_naga_tagged_handle(h, 2, ov.index()),
        ArraySize::Dynamic => h.write_tag(3),
    }
}

pub(super) fn hash_type(h: &mut CanonicalHasher, ty: &Type) {
    let Type { name, inner } = ty;
    h.write_opt_str(name.as_deref());
    match inner {
        TypeInner::Scalar(s) => {
            let (kind_tag, width) = scalar_parts(*s);
            write_naga_type_scalar(h, kind_tag, width);
        }
        TypeInner::Vector { size, scalar } => {
            let (kind_tag, width) = scalar_parts(*scalar);
            write_naga_type_vector(h, *size as u8, kind_tag, width);
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let (kind_tag, width) = scalar_parts(*scalar);
            write_naga_type_matrix(h, *columns as u8, *rows as u8, kind_tag, width);
        }
        TypeInner::CooperativeMatrix {
            columns,
            rows,
            scalar,
            role,
        } => {
            let (kind_tag, width) = scalar_parts(*scalar);
            write_naga_coop_matrix(
                h,
                coop_size_u8(*columns),
                coop_size_u8(*rows),
                kind_tag,
                width,
                coop_role_tag(*role),
            );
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
        TypeInner::Sampler { comparison } => write_naga_tagged_tag_bool(h, 11, *comparison),
        TypeInner::AccelerationStructure { vertex_return } => {
            write_naga_tagged_tag_bool(h, 12, *vertex_return);
        }
        TypeInner::RayQuery { vertex_return } => write_naga_tagged_tag_bool(h, 13, *vertex_return),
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
        BuiltIn::Position { invariant } => write_naga_tagged_tag_bool(h, 2, invariant),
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
        BuiltIn::Barycentric { perspective } => write_naga_tagged_tag_bool(h, 15, perspective),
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

pub(super) fn hash_opt_binding(h: &mut CanonicalHasher, binding: Option<&Binding>) {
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
            let interpolation_tag = interpolation.map(|i| match i {
                Interpolation::Perspective => 1,
                Interpolation::Linear => 2,
                Interpolation::Flat => 3,
                Interpolation::PerVertex => 4,
            });
            let sampling_tag = sampling.map(|s| match s {
                Sampling::Center => 1,
                Sampling::Centroid => 2,
                Sampling::Sample => 3,
                Sampling::First => 4,
                Sampling::Either => 5,
            });
            write_naga_location_binding(
                h,
                *location,
                interpolation_tag,
                sampling_tag,
                *blend_src,
                *per_primitive,
            );
        }
    }
}
