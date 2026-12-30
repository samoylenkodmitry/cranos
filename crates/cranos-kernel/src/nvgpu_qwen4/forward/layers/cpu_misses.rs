use crate::nvgpu_exec::ComputeState;
use crate::{cpu, kprintln};
use alloc::string::String;
use core::sync::atomic::{AtomicUsize, Ordering};
use cranos_llm::{ParallelRunner, Qwen4ExpModel};

use crate::nvgpu_qwen4::state::{NvGpuQwen4, Qwen4BatchJob};

pub(super) fn log_pre_fault_context(
    g: &NvGpuQwen4,
    st: &ComputeState,
    job: &Qwen4BatchJob,
    layer_idx: usize,
    entry_slot: usize,
    prev_miss: bool,
) {
    let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
    let msys = job.msys.as_ref().expect("q4 batch msys missing");
    kprintln!(
        "[nvgpu-qwen4] fault context: stage=q4_pre_b layer={layer_idx}/{} b_tok={} pos0={} commit={} prev_miss={prev_miss} entry={entry_slot} gv={:#x} gsys={:#x} msys={:#x} emb_sys={:#x} res_hc={:#x} state={:#x} rope={:#x} sem={:#x} init_prog={:#x} card=({})",
        job.n_handoffs,
        job.b_tok,
        job.pos0,
        job.commit,
        job.gv,
        gsys.gpu_va(),
        msys.gpu_va(),
        g.a.emb_sys_va,
        g.a.res_hc,
        g.state_slab_va,
        g.a.rope_cos,
        g.sem_va,
        g.q4k.init_hc_b,
        st.debug_va_summary(),
    );
}

pub(super) fn run_cpu_moe_misses(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    h_layer_idx: usize,
    miss_cnt: usize,
) -> Result<(), String> {
    let b_tok = job.b_tok;
    let dim = g.embed_dim;
    g.prof.total_layers += 1;
    let t2 = cpu::now_nanos();
    if miss_cnt > 0 {
        if !g.logged_cpu_workers {
            g.logged_cpu_workers = true;
            let req = runner.worker_count();
            let snap = crate::smp::parallel_worker_snapshot();
            let pwr = crate::power::snapshot();
            let actual = AtomicUsize::new(0);
            runner.run_parallel(&|wid, total| {
                if wid == 0 {
                    actual.store(total, Ordering::Relaxed);
                }
            });
            kprintln!(
                "[nvgpu-qwen4] cpu miss worker pool: requested={} unreserved={} actual={} phys={} reserved_mask={:#x} cpu_c={} cpu_mhz={} b_tok={} miss_cnt={}",
                req,
                snap.unreserved_cores,
                actual.load(Ordering::Relaxed),
                snap.phys_cores,
                snap.reserved_mask,
                pwr.temp_c.unwrap_or(0),
                pwr.pstate_mhz,
                b_tok,
                miss_cnt,
            );
        }
        let n_elem = b_tok * dim;
        g.cur_sys.read_f32_slice(0, &mut g.cur_host[..n_elem])?;
        let miss_eids = g.moe_dispatch.miss_eids(miss_cnt);
        if b_tok == 1 {
            model.eval_routed_experts(
                h_layer_idx,
                &g.cur_host[..dim],
                miss_eids,
                g.moe_dispatch.miss_weights_b1(miss_cnt),
                &mut g.moe_host[..dim],
                runner,
                &mut g.moe_scratch,
            );
        } else {
            g.moe_host[..n_elem].fill(0.0);
            model.eval_routed_experts_grouped(
                h_layer_idx,
                &g.cur_host[..n_elem],
                b_tok,
                miss_eids,
                g.moe_dispatch.miss_masks(miss_cnt),
                g.moe_dispatch.miss_weights(miss_cnt),
                &mut g.moe_host[..n_elem],
                runner,
                &mut g.grouped_scratch,
            );
        }
        g.moe_out_sys.write_f32_slice(0, &g.moe_host[..n_elem])?;
        g.moe_out_sys.flush(0, n_elem * 4);
        g.cache
            .maybe_promote_missed(st, h_layer_idx, miss_eids, b_tok);
        job.prev_had_cpu_miss = true;
    } else {
        g.prof.gpu_only_layers += 1;
        job.prev_had_cpu_miss = false;
    }
    g.prof.overlap_cpu_ns += cpu::now_nanos().saturating_sub(t2);
    Ok(())
}
