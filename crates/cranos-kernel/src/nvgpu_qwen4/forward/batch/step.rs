use alloc::string::String;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};

use crate::{cpu, nvgpu_exec};

use super::super::super::config::{ForwardStep, eff_cpu_runner};
use super::super::super::state::{
    ACTIVE_Q4, BatchSubStage, request_reset_state, step_reset_state_inner,
};
use super::super::fence::StepBudget;
use super::super::{layers, prepare, tail};

/// Advances the active resumable GPU forward batch for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield so Core 0 services desktop frames and Venus work.
pub fn step_forward_batch(
    model: &Qwen4ExpModel<'_>,
    mut out_logits: Option<&mut [f32]>,
    budget_ns: u64,
) -> Result<ForwardStep, String> {
    let cpu_runner = eff_cpu_runner();
    let runner: &dyn ParallelRunner = &cpu_runner;
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_batch
        .take()
        .ok_or_else(|| String::from("no active GPU qwen4exp batch"))?;
    let tick_t0 = cpu::now_nanos();
    let budget = StepBudget { tick_t0, budget_ns };

    let step_res = nvgpu_exec::with_compute(|st| {
        if !g.poll_draining_fences(st, tick_t0, budget_ns)? {
            return Ok(ForwardStep::Pending);
        }
        if let Some(mut reset) = g.pending_reset.take() {
            match step_reset_state_inner(g, st, &mut reset, tick_t0, budget_ns) {
                Ok(true) => {}
                Ok(false) => {
                    g.pending_reset = Some(reset);
                    return Ok(ForwardStep::Pending);
                }
                Err(e) => {
                    if !nvgpu_exec::is_shared_compute_lost() {
                        g.pending_reset = Some(reset);
                    }
                    return Err(e);
                }
            }
        }

        if !prepare::step_prepare_graph(g, st, &mut job, budget)? {
            return Ok(ForwardStep::Pending);
        }
        if !layers::step_layers(g, st, model, runner, &mut job, budget)? {
            return Ok(ForwardStep::Pending);
        }
        tail::step_tail(g, st, model, runner, &mut job, &mut out_logits, budget)
    });

    job.work_ns = job
        .work_ns
        .saturating_add(cpu::now_nanos().saturating_sub(tick_t0));
    match step_res {
        Ok(ForwardStep::Pending) => {
            g.active_batch = Some(job);
            Ok(ForwardStep::Pending)
        }
        Ok(ForwardStep::Done(greedy)) => {
            crate::vram_arbiter::record_inference_chunk(job.b_tok, job.work_ns / 1_000);
            Ok(ForwardStep::Done(greedy))
        }
        Err(err) => {
            if let BatchSubStage::BuildingGraph(gb) =
                core::mem::replace(&mut job.sub, BatchSubStage::Idle)
            {
                let copy = g.cancel_graph_build(*gb);
                g.record_draining_fences(None, copy);
            } else {
                let (comp, copy) = job.sub.draining_fences();
                g.record_draining_fences(comp, copy);
            }
            if job.progress.abort().requires_gpu_state_reset
                && !nvgpu_exec::is_shared_compute_lost()
            {
                request_reset_state();
            } else {
                g.token_history.truncate(job.pos0);
                if !job.commit {
                    g.pending_btok = 0;
                }
            }
            Err(err)
        }
    }
}
