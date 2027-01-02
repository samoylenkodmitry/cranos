use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_emit_range, write_naga_tagged_handle2, write_naga_tagged_u32,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{Block, Handle, Range, Statement, SwitchCase, SwitchValue};

use super::memory::{hash_atomic, hash_cooperative_store, hash_image_atomic, hash_image_store};
use super::ray::{hash_hit_object, hash_ray_pipeline, hash_ray_query};
use super::subgroup::{
    hash_subgroup_ballot, hash_subgroup_ballot_find_bit, hash_subgroup_collective,
    hash_subgroup_gather,
};

pub(in super::super) fn hash_block(h: &mut CanonicalHasher, block: &Block) {
    h.write_len(block.len());
    for stmt in block.iter() {
        hash_statement(h, stmt);
    }
}

fn hash_statement(h: &mut CanonicalHasher, stmt: &Statement) {
    match stmt {
        Statement::Emit(range) => {
            let r = Range::index_range(range);
            write_naga_emit_range(h, r.start, r.end);
        }
        Statement::Block(block) => {
            h.write_tag(2);
            hash_block(h, block);
        }
        Statement::If {
            condition,
            accept,
            reject,
        } => {
            h.write_tag(3);
            h.write_handle(condition.index());
            hash_block(h, accept);
            hash_block(h, reject);
        }
        Statement::Switch { selector, cases } => {
            h.write_tag(4);
            h.write_handle(selector.index());
            h.write_len(cases.len());
            for SwitchCase {
                value,
                body,
                fall_through,
            } in cases
            {
                match *value {
                    SwitchValue::I32(v) => {
                        h.write_tag(1);
                        h.write_i32(v);
                    }
                    SwitchValue::U32(v) => {
                        h.write_tag(2);
                        h.write_u32(v);
                    }
                    SwitchValue::Default => h.write_tag(3),
                }
                hash_block(h, body);
                h.write_bool(*fall_through);
            }
        }
        Statement::Loop {
            body,
            continuing,
            break_if,
        } => {
            h.write_tag(5);
            hash_block(h, body);
            hash_block(h, continuing);
            h.write_opt_handle(break_if.map(Handle::index));
        }
        Statement::Break => h.write_tag(6),
        Statement::Continue => h.write_tag(7),
        Statement::Return { value } => {
            h.write_tag(8);
            h.write_opt_handle(value.map(Handle::index));
        }
        Statement::Kill => h.write_tag(9),
        Statement::ControlBarrier(b) => write_naga_tagged_u32(h, 10, b.bits()),
        Statement::MemoryBarrier(b) => write_naga_tagged_u32(h, 11, b.bits()),
        Statement::Store { pointer, value } => {
            write_naga_tagged_handle2(h, 12, pointer.index(), value.index());
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => hash_image_store(h, *image, *coordinate, *array_index, *value),
        Statement::Atomic {
            pointer,
            fun,
            value,
            result,
        } => hash_atomic(h, *pointer, *fun, *value, *result),
        Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            fun,
            value,
        } => hash_image_atomic(h, *image, *coordinate, *array_index, *fun, *value),
        Statement::WorkGroupUniformLoad { pointer, result } => {
            write_naga_tagged_handle2(h, 16, pointer.index(), result.index());
        }
        Statement::Call {
            function,
            arguments,
            result,
        } => {
            h.write_tag(17);
            h.write_handle(function.index());
            h.write_len(arguments.len());
            for a in arguments {
                h.write_handle(a.index());
            }
            h.write_opt_handle(result.map(Handle::index));
        }
        Statement::RayQuery { query, fun } => hash_ray_query(h, *query, fun),
        Statement::RayPipelineFunction(rf) => hash_ray_pipeline(h, *rf),
        Statement::HitObject { hit_object, fun } => hash_hit_object(h, *hit_object, *fun),
        Statement::SubgroupBallot { result, predicate } => {
            hash_subgroup_ballot(h, *result, *predicate);
        }
        Statement::SubgroupGather {
            mode,
            argument,
            result,
        } => hash_subgroup_gather(h, *mode, *argument, *result),
        Statement::SubgroupCollectiveOperation {
            op,
            collective_op,
            argument,
            result,
        } => hash_subgroup_collective(h, *op, *collective_op, *argument, *result),
        Statement::SubgroupBallotFindBit {
            order,
            argument,
            result,
        } => hash_subgroup_ballot_find_bit(h, order, *argument, *result),
        Statement::CooperativeStore { target, data } => hash_cooperative_store(h, *target, data),
        Statement::DebugPrintf { format, arguments } => {
            h.write_tag(26);
            h.write_str(format);
            h.write_len(arguments.len());
            for a in arguments {
                h.write_handle(a.index());
            }
        }
    }
}
