use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory_wait::LOOK_NS;

use super::super::super::vcpu::{ApTimerFlags, VcpuSliceResult};
use super::context::{LoopAction, SliceCtx};

pub(super) fn handle_memory_wait(
    ctx: &mut SliceCtx<'_, '_>,
    now: u64,
    host_ticks_per_ms: u32,
    policy_epoch: &mut u64,
) -> LoopAction {
    if let Some(service) = ctx.shared.storage_service {
        if ctx.shared.service_has_memory(service) {
            return LoopAction::Continue;
        }
        if ctx.pool_ap_idx.is_some() {
            let look = ctx.shared.tsc_hz / 1_000_000 * (LOOK_NS / 1000);
            let deadline = now.saturating_add(look);
            return LoopAction::Break(VcpuSliceResult::Halted {
                deadline_tsc: Some(deadline),
            });
        }
    } else if ctx.pool_ap_idx.is_some() {
        ctx.shared.memory_wait_parked.mark(ctx.vcpu_id);
        if !ctx.shared.memory_wait.load(Ordering::SeqCst) {
            ctx.shared.memory_wait_parked.clear(ctx.vcpu_id);
            return LoopAction::Continue;
        }
        return LoopAction::Break(VcpuSliceResult::Halted { deadline_tsc: None });
    }
    ctx.enter_deep_idle(
        now,
        host_ticks_per_ms,
        ApTimerFlags {
            need_1ms_poll: ctx.shared.storage_service.is_some(),
            halted: true,
            pooled_preempt_cap: false,
        },
        policy_epoch,
    );
    LoopAction::Continue
}
