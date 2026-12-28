use crate::nvgpu_3d;

pub(in crate::wgpu_custom) fn map_vertex_format(fmt: wgpu::VertexFormat) -> Option<(u32, u32)> {
    // `(COMPONENT_BIT_WIDTHS, NUMERICAL_TYPE)` from official Turing `clc597.h`.
    match fmt {
        wgpu::VertexFormat::Float32 => Some((0x12, 7)),
        wgpu::VertexFormat::Float32x2 => Some((0x04, 7)),
        wgpu::VertexFormat::Float32x3 => Some((0x02, 7)),
        wgpu::VertexFormat::Float32x4 => Some((0x01, 7)),
        wgpu::VertexFormat::Float16x2 => Some((0x0F, 7)),
        wgpu::VertexFormat::Float16x4 => Some((0x03, 7)),
        wgpu::VertexFormat::Uint32 => Some((0x12, 4)),
        wgpu::VertexFormat::Uint32x2 => Some((0x04, 4)),
        wgpu::VertexFormat::Uint32x3 => Some((0x02, 4)),
        wgpu::VertexFormat::Uint32x4 => Some((0x01, 4)),
        wgpu::VertexFormat::Sint32 => Some((0x12, 3)),
        wgpu::VertexFormat::Sint32x2 => Some((0x04, 3)),
        wgpu::VertexFormat::Sint32x3 => Some((0x02, 3)),
        wgpu::VertexFormat::Sint32x4 => Some((0x01, 3)),
        wgpu::VertexFormat::Uint16x2 => Some((0x0F, 4)),
        wgpu::VertexFormat::Uint16x4 => Some((0x03, 4)),
        wgpu::VertexFormat::Unorm8x2 => Some((0x18, 2)),
        wgpu::VertexFormat::Unorm8x4 => Some((0x0A, 2)),
        wgpu::VertexFormat::Uint8x4 => Some((0x0A, 4)),
        _ => None,
    }
}

pub(in crate::wgpu_custom) fn depth_format_info(
    fmt: wgpu::TextureFormat,
) -> Option<(u32, u32, u8)> {
    // `(NVC597_SET_ZT_FORMAT, bytes_per_pixel, TU102 NV_MMU_VER2_PTE_KIND)` per Mesa `tu102/dev_mmu.h` + `nil/image.rs`.
    match fmt {
        wgpu::TextureFormat::Depth32Float => Some((nvgpu_3d::ZT_FORMAT_ZF32, 4, 0x06)),
        wgpu::TextureFormat::Depth16Unorm => Some((nvgpu_3d::ZT_FORMAT_Z16, 2, 0x01)),
        wgpu::TextureFormat::Depth24Plus => Some((nvgpu_3d::ZT_FORMAT_X8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth24PlusStencil8 => Some((nvgpu_3d::ZT_FORMAT_S8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            Some((nvgpu_3d::ZT_FORMAT_ZF32_X24S8, 8, 0x04))
        }
        _ => None,
    }
}

pub(in crate::wgpu_custom) fn map_compare(cmp: wgpu::CompareFunction) -> u32 {
    match cmp {
        wgpu::CompareFunction::Never => 0x0200,
        wgpu::CompareFunction::Less => 0x0201,
        wgpu::CompareFunction::Equal => 0x0202,
        wgpu::CompareFunction::LessEqual => 0x0203,
        wgpu::CompareFunction::Greater => 0x0204,
        wgpu::CompareFunction::NotEqual => 0x0205,
        wgpu::CompareFunction::GreaterEqual => 0x0206,
        wgpu::CompareFunction::Always => 0x0207,
    }
}

pub(in crate::wgpu_custom) fn map_blend_op(op: wgpu::BlendOperation) -> u32 {
    match op {
        wgpu::BlendOperation::Add => 0x8006,
        wgpu::BlendOperation::Min => 0x8007,
        wgpu::BlendOperation::Max => 0x8008,
        wgpu::BlendOperation::Subtract => 0x800A,
        wgpu::BlendOperation::ReverseSubtract => 0x800B,
    }
}

pub(in crate::wgpu_custom) fn map_blend_factor(f: wgpu::BlendFactor) -> u32 {
    match f {
        wgpu::BlendFactor::Zero => 0x4000,
        wgpu::BlendFactor::One => 0x4001,
        wgpu::BlendFactor::Src => 0x4300,
        wgpu::BlendFactor::OneMinusSrc => 0x4301,
        wgpu::BlendFactor::SrcAlpha => 0x4302,
        wgpu::BlendFactor::OneMinusSrcAlpha => 0x4303,
        wgpu::BlendFactor::DstAlpha => 0x4304,
        wgpu::BlendFactor::OneMinusDstAlpha => 0x4305,
        wgpu::BlendFactor::Dst => 0x4306,
        wgpu::BlendFactor::OneMinusDst => 0x4307,
        wgpu::BlendFactor::SrcAlphaSaturated => 0x4308,
        wgpu::BlendFactor::Constant => 0xC001,
        wgpu::BlendFactor::OneMinusConstant => 0xC002,
        wgpu::BlendFactor::Src1 => 0xC900,
        wgpu::BlendFactor::OneMinusSrc1 => 0xC901,
        wgpu::BlendFactor::Src1Alpha => 0xC902,
        wgpu::BlendFactor::OneMinusSrc1Alpha => 0xC903,
    }
}
