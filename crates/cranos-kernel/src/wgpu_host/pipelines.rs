use cranos_runtime::quad_compositor::{
    QUAD_COMPOSITE_SHADER_LABEL, QUAD_COMPOSITE_UBO_STRIDE, QUAD_COMPOSITE_UNIFORM_BYTES,
    QUAD_COMPOSITE_WGSL,
};

pub(super) struct QuadCompositorPipelines {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) premul_pipeline: wgpu::RenderPipeline,
    pub(super) sampler: wgpu::Sampler,
    pub(super) ubo: wgpu::Buffer,
    pub(super) ubo_capacity_slots: usize,
}

impl QuadCompositorPipelines {
    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = match naga::front::wgsl::parse_str(QUAD_COMPOSITE_WGSL) {
            Ok(module) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(QUAD_COMPOSITE_SHADER_LABEL),
                source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(module)),
            }),
            Err(_) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(QUAD_COMPOSITE_SHADER_LABEL),
                source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(QUAD_COMPOSITE_WGSL)),
            }),
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cranos_quad_comp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: core::num::NonZeroU64::new(
                            QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cranos_quad_comp_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pipe = |label, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("quad_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("quad_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque_pipeline = make_pipe("cranos_quad_comp_opaque", wgpu::BlendState::REPLACE);
        let premul_pipeline = make_pipe(
            "cranos_quad_comp_premul",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cranos_quad_comp_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let initial_slots = 16usize;
        let ubo = Self::alloc_ubo(device, initial_slots);
        Self {
            bgl,
            opaque_pipeline,
            premul_pipeline,
            sampler,
            ubo,
            ubo_capacity_slots: initial_slots,
        }
    }

    fn alloc_ubo(device: &wgpu::Device, slots: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cranos_quad_comp_ubo"),
            size: (slots.max(1) as u64) * u64::from(QUAD_COMPOSITE_UBO_STRIDE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub(super) fn ensure_ubo_slots(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.ubo_capacity_slots {
            return false;
        }
        let next = needed.next_power_of_two().max(16);
        self.ubo = Self::alloc_ubo(device, next);
        self.ubo_capacity_slots = next;
        true
    }

    pub(super) fn create_surface_bind_group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        label: &'static str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.ubo,
                        offset: 0,
                        size: core::num::NonZeroU64::new(QUAD_COMPOSITE_UNIFORM_BYTES as u64),
                    }),
                },
            ],
        })
    }
}
