use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_coop_matrix, write_naga_tagged_tag_bool, write_naga_type_matrix,
    write_naga_type_scalar, write_naga_type_vector,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{ImageClass, ImageDimension, StorageFormat, StructMember, Type, TypeInner};

use super::binding::hash_opt_binding;
use super::primitive::{
    coop_role_tag, coop_size_u8, hash_address_space, hash_array_size, hash_opt_vector_size,
    hash_scalar, scalar_parts,
};

pub(in super::super) fn hash_type(h: &mut CanonicalHasher, ty: &Type) {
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
