use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_emit_range, write_naga_subgroup_collective, write_naga_subgroup_find_bit,
    write_naga_tagged_handle2, write_naga_tagged_u32,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    AtomicFunction, BallotFindBitOrder, Block, CooperativeData, GatherMode, Handle,
    HitObjectFunction, Range, RayPipelineFunction, RayQueryFunction, ReorderHint, Statement,
    SwitchCase, SwitchValue,
};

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

pub(super) fn hash_block(h: &mut CanonicalHasher, block: &Block) {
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
        } => {
            h.write_tag(13);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_handle(value.index());
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            result,
        } => {
            h.write_tag(14);
            h.write_handle(pointer.index());
            hash_atomic_fun(h, *fun);
            h.write_handle(value.index());
            h.write_opt_handle(result.map(Handle::index));
        }
        Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            fun,
            value,
        } => {
            h.write_tag(15);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            hash_atomic_fun(h, *fun);
            h.write_handle(value.index());
        }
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
        Statement::RayQuery { query, fun } => {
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
        Statement::RayPipelineFunction(rf) => {
            h.write_tag(19);
            match *rf {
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
        Statement::HitObject { hit_object, fun } => {
            h.write_tag(20);
            h.write_handle(hit_object.index());
            match *fun {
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
        Statement::SubgroupBallot { result, predicate } => {
            h.write_tag(21);
            h.write_handle(result.index());
            h.write_opt_handle(predicate.map(Handle::index));
        }
        Statement::SubgroupGather {
            mode,
            argument,
            result,
        } => {
            h.write_tag(22);
            match *mode {
                GatherMode::BroadcastFirst => h.write_tag(1),
                GatherMode::Broadcast(e) => {
                    h.write_tag(2);
                    h.write_handle(e.index());
                }
                GatherMode::Shuffle(e) => {
                    h.write_tag(3);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleDown(e) => {
                    h.write_tag(4);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleUp(e) => {
                    h.write_tag(5);
                    h.write_handle(e.index());
                }
                GatherMode::ShuffleXor(e) => {
                    h.write_tag(6);
                    h.write_handle(e.index());
                }
                GatherMode::QuadBroadcast(e) => {
                    h.write_tag(7);
                    h.write_handle(e.index());
                }
                GatherMode::QuadSwap(d) => {
                    h.write_tag(8);
                    h.write_u8(d as u8);
                }
            }
            h.write_handle(argument.index());
            h.write_handle(result.index());
        }
        Statement::SubgroupCollectiveOperation {
            op,
            collective_op,
            argument,
            result,
        } => {
            write_naga_subgroup_collective(
                h,
                *op as u8,
                *collective_op as u8,
                argument.index(),
                result.index(),
            );
        }
        Statement::SubgroupBallotFindBit {
            order,
            argument,
            result,
        } => {
            let order_tag = match order {
                BallotFindBitOrder::Lsb => 1,
                BallotFindBitOrder::Msb => 2,
            };
            write_naga_subgroup_find_bit(h, order_tag, argument.index(), result.index());
        }
        Statement::CooperativeStore {
            target,
            data:
                CooperativeData {
                    pointer,
                    stride,
                    row_major,
                },
        } => {
            h.write_tag(25);
            h.write_handle(target.index());
            h.write_handle(pointer.index());
            h.write_handle(stride.index());
            h.write_bool(*row_major);
        }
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
