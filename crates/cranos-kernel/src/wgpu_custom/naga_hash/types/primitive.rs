use cranos_runtime::kernel_naga_net_input_pal_hotpath::{write_naga_opt_u8, write_naga_scalar};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_tagged_handle, write_naga_tagged_u32,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    AddressSpace, ArraySize, CooperativeRole, CooperativeSize, Scalar, ScalarKind, VectorSize,
};

#[inline]
pub(super) const fn scalar_parts(s: Scalar) -> (u8, u8) {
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
pub(in super::super) const fn coop_size_u8(sz: CooperativeSize) -> u8 {
    match sz {
        CooperativeSize::Eight => 8,
        CooperativeSize::Sixteen => 16,
    }
}

#[inline]
pub(in super::super) const fn coop_role_tag(role: CooperativeRole) -> u8 {
    match role {
        CooperativeRole::A => 1,
        CooperativeRole::B => 2,
        CooperativeRole::C => 3,
    }
}

pub(in super::super) fn hash_scalar(h: &mut CanonicalHasher, s: Scalar) {
    let (kind_tag, width) = scalar_parts(s);
    write_naga_scalar(h, kind_tag, width);
}

pub(in super::super) fn hash_opt_vector_size(h: &mut CanonicalHasher, size: Option<VectorSize>) {
    write_naga_opt_u8(h, size.map(|v| v as u8));
}

pub(in super::super) fn hash_address_space(h: &mut CanonicalHasher, space: AddressSpace) {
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

pub(super) fn hash_array_size(h: &mut CanonicalHasher, size: ArraySize) {
    match size {
        ArraySize::Constant(n) => write_naga_tagged_u32(h, 1, n.get()),
        ArraySize::Pending(ov) => write_naga_tagged_handle(h, 2, ov.index()),
        ArraySize::Dynamic => h.write_tag(3),
    }
}
