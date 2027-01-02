use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    Expression, Handle, HitObjectFunction, RayPipelineFunction, RayQueryFunction, ReorderHint,
};

pub(super) fn hash_ray_query(
    h: &mut CanonicalHasher,
    query: Handle<Expression>,
    fun: &RayQueryFunction,
) {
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

pub(super) fn hash_ray_pipeline(h: &mut CanonicalHasher, rf: RayPipelineFunction) {
    h.write_tag(19);
    match rf {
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

pub(super) fn hash_hit_object(
    h: &mut CanonicalHasher,
    hit_object: Handle<Expression>,
    fun: HitObjectFunction,
) {
    h.write_tag(20);
    h.write_handle(hit_object.index());
    match fun {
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
