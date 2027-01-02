use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_subgroup_collective, write_naga_subgroup_find_bit,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    BallotFindBitOrder, CollectiveOperation, Expression, GatherMode, Handle, SubgroupOperation,
};

pub(super) fn hash_subgroup_ballot(
    h: &mut CanonicalHasher,
    result: Handle<Expression>,
    predicate: Option<Handle<Expression>>,
) {
    h.write_tag(21);
    h.write_handle(result.index());
    h.write_opt_handle(predicate.map(Handle::index));
}

pub(super) fn hash_subgroup_gather(
    h: &mut CanonicalHasher,
    mode: GatherMode,
    argument: Handle<Expression>,
    result: Handle<Expression>,
) {
    h.write_tag(22);
    match mode {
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

pub(super) fn hash_subgroup_collective(
    h: &mut CanonicalHasher,
    op: SubgroupOperation,
    collective_op: CollectiveOperation,
    argument: Handle<Expression>,
    result: Handle<Expression>,
) {
    write_naga_subgroup_collective(
        h,
        op as u8,
        collective_op as u8,
        argument.index(),
        result.index(),
    );
}

pub(super) fn hash_subgroup_ballot_find_bit(
    h: &mut CanonicalHasher,
    order: &BallotFindBitOrder,
    argument: Handle<Expression>,
    result: Handle<Expression>,
) {
    let order_tag = match order {
        BallotFindBitOrder::Lsb => 1,
        BallotFindBitOrder::Msb => 2,
    };
    write_naga_subgroup_find_bit(h, order_tag, argument.index(), result.index());
}
