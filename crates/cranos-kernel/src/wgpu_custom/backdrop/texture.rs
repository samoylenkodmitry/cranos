use core::sync::atomic::Ordering;

use super::super::resources::CranosTexture;

/// Allocates a compositor-scoped backdrop texture that forbids `COPY_SRC`, `STORAGE_BINDING`,
/// CPU readback, cross-texture laundering copies, compute pass sampling, and GPU queries.
pub fn create_scoped_backdrop_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<wgpu::Texture, &'static str> {
    if width == 0 || height == 0 {
        return Err("scoped backdrop texture requires non-zero dimensions");
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let ct = tex
        .as_custom::<CranosTexture>()
        .ok_or("texture is not a CranosTexture")?;
    ct.inner.scoped_backdrop.store(true, Ordering::Release);
    Ok(tex)
}
