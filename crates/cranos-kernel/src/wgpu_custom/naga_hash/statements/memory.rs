use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{AtomicFunction, CooperativeData, Expression, Handle};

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

pub(super) fn hash_image_store(
    h: &mut CanonicalHasher,
    image: Handle<Expression>,
    coordinate: Handle<Expression>,
    array_index: Option<Handle<Expression>>,
    value: Handle<Expression>,
) {
    h.write_tag(13);
    h.write_handle(image.index());
    h.write_handle(coordinate.index());
    h.write_opt_handle(array_index.map(Handle::index));
    h.write_handle(value.index());
}

pub(super) fn hash_atomic(
    h: &mut CanonicalHasher,
    pointer: Handle<Expression>,
    fun: AtomicFunction,
    value: Handle<Expression>,
    result: Option<Handle<Expression>>,
) {
    h.write_tag(14);
    h.write_handle(pointer.index());
    hash_atomic_fun(h, fun);
    h.write_handle(value.index());
    h.write_opt_handle(result.map(Handle::index));
}

pub(super) fn hash_image_atomic(
    h: &mut CanonicalHasher,
    image: Handle<Expression>,
    coordinate: Handle<Expression>,
    array_index: Option<Handle<Expression>>,
    fun: AtomicFunction,
    value: Handle<Expression>,
) {
    h.write_tag(15);
    h.write_handle(image.index());
    h.write_handle(coordinate.index());
    h.write_opt_handle(array_index.map(Handle::index));
    hash_atomic_fun(h, fun);
    h.write_handle(value.index());
}

pub(super) fn hash_cooperative_store(
    h: &mut CanonicalHasher,
    target: Handle<Expression>,
    data: &CooperativeData,
) {
    let CooperativeData {
        pointer,
        stride,
        row_major,
    } = data;
    h.write_tag(25);
    h.write_handle(target.index());
    h.write_handle(pointer.index());
    h.write_handle(stride.index());
    h.write_bool(*row_major);
}
