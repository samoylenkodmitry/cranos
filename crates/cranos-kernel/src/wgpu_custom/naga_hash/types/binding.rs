use cranos_runtime::kernel_naga_net_input_pal_hotpath::write_naga_location_binding;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::write_naga_tagged_tag_bool;
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{Binding, BuiltIn, Interpolation, Sampling};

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

pub(in super::super) fn hash_opt_binding(h: &mut CanonicalHasher, binding: Option<&Binding>) {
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
