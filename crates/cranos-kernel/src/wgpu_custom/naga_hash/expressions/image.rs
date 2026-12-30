use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{Expression, Handle, ImageQuery, SampleLevel, SwizzleComponent};

pub(super) struct ImageSampleFields {
    pub(super) image: Handle<Expression>,
    pub(super) sampler: Handle<Expression>,
    pub(super) gather: Option<SwizzleComponent>,
    pub(super) coordinate: Handle<Expression>,
    pub(super) array_index: Option<Handle<Expression>>,
    pub(super) offset: Option<Handle<Expression>>,
    pub(super) level: SampleLevel,
    pub(super) depth_ref: Option<Handle<Expression>>,
    pub(super) clamp_to_edge: bool,
}

pub(super) fn hash_image_sample(h: &mut CanonicalHasher, sample: ImageSampleFields) {
    h.write_tag(14);
    h.write_handle(sample.image.index());
    h.write_handle(sample.sampler.index());
    match sample.gather {
        Some(SwizzleComponent::X) => h.write_u8(1),
        Some(SwizzleComponent::Y) => h.write_u8(2),
        Some(SwizzleComponent::Z) => h.write_u8(3),
        Some(SwizzleComponent::W) => h.write_u8(4),
        None => h.write_u8(0),
    }
    h.write_handle(sample.coordinate.index());
    h.write_opt_handle(sample.array_index.map(Handle::index));
    h.write_opt_handle(sample.offset.map(Handle::index));
    match sample.level {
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
    h.write_opt_handle(sample.depth_ref.map(Handle::index));
    h.write_bool(sample.clamp_to_edge);
}

pub(super) fn hash_image_load(
    h: &mut CanonicalHasher,
    image: Handle<Expression>,
    coordinate: Handle<Expression>,
    array_index: Option<Handle<Expression>>,
    sample: Option<Handle<Expression>>,
    level: Option<Handle<Expression>>,
) {
    h.write_tag(15);
    h.write_handle(image.index());
    h.write_handle(coordinate.index());
    h.write_opt_handle(array_index.map(Handle::index));
    h.write_opt_handle(sample.map(Handle::index));
    h.write_opt_handle(level.map(Handle::index));
}

pub(super) fn hash_image_query(
    h: &mut CanonicalHasher,
    image: Handle<Expression>,
    query: &ImageQuery,
) {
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
