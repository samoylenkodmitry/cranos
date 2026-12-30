use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use alloc::string::String;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::qwen4_moe_launch_grid;

use crate::nvgpu_qwen4::kernels::{MAX_BATCH, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use crate::nvgpu_qwen4::state::{BatchSubStage, NvGpuQwen4, Qwen4BatchJob};
use crate::nvgpu_qwen4::vram::set_slot_grid_x;

use super::cpu_misses::run_cpu_moe_misses;

pub(super) fn dispatch_after_pre_compute(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    layer_idx: usize,
    layer_t0: u64,
) -> Result<(), String> {
    let gv = job.gv;
    let b_tok = job.b_tok;
    let bt_u = b_tok as u32;
    let h = &g.graphs[job.g_slot].handoffs[layer_idx];
    let h_layer_idx = h.layer_idx;
    let h_has_gpu_cache = h.has_gpu_cache;
    let h_merged_gu = h.merged_gu;
    let h_g_cta = h.g_cta;
    let h_u_cta = h.u_cta;
    let h_d_cta = h.d_cta;
    let h_shexp_first = h.shexp_first;
    let h_shexp_last_nocache = h.shexp_last_nocache;

    let mut top_idx_buf = [0u32; MAX_BATCH * 8];
    let mut top_w_buf = [0.0f32; MAX_BATCH * 8];
    let idx_bytes = unsafe {
        core::slice::from_raw_parts_mut(top_idx_buf.as_mut_ptr() as *mut u8, b_tok * 8 * 4)
    };
    g.top_idx_sys.read_bytes(0, idx_bytes)?;
    g.top_w_sys.read_f32_slice(0, &mut top_w_buf[..b_tok * 8])?;

    let cache = &mut g.cache;
    let plan = g.moe_dispatch.plan_layer(
        b_tok,
        &top_idx_buf[..b_tok * 8],
        &top_w_buf[..b_tok * 8],
        job.spec_budget,
        h_has_gpu_cache,
        h_merged_gu,
        |eid, weight| {
            if h_has_gpu_cache {
                cache.lookup(st, h_layer_idx, eid, weight)
            } else {
                cache.stats.misses += 1;
                None
            }
        },
    );
    let hit_cnt = plan.hit_cnt;
    let miss_cnt = plan.miss_cnt;

    if h_has_gpu_cache {
        let desc = g.moe_dispatch.exp_desc();
        for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
            g.exp_desc_sys.write_bytes(off, &desc[off..off + len])?;
        }
        g.exp_desc_sys.flush(plan.flush_off, plan.flush_len);
        let grid = qwen4_moe_launch_grid(
            hit_cnt,
            bt_u,
            h_g_cta,
            h_u_cta,
            h_d_cta,
            g.a.moe_gate,
            h_merged_gu,
        );
        let (_, shtt) = st.next_compute_sem();
        let msys = job.msys.as_ref().expect("q4 batch msys missing");
        let moff = h_layer_idx * 4 * SLOT_STRIDE;
        if h_merged_gu {
            set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
            let silu_off = moff + SLOT_STRIDE;
            set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
            msys.write_u64(silu_off + 256 + 0x160 + 8, grid.merged_up_va)?;
            msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
            let dn_off = moff + 2 * SLOT_STRIDE;
            set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
            msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, shtt)?;
            msys.flush(moff, 3 * SLOT_STRIDE);
        } else {
            set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
            set_slot_grid_x(msys, moff + SLOT_STRIDE, grid.up_grid_x)?;
            let silu_off = moff + 2 * SLOT_STRIDE;
            set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
            msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
            let dn_off = moff + 3 * SLOT_STRIDE;
            set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
            msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, shtt)?;
            msys.flush(moff, 4 * SLOT_STRIDE);
        }
        st.submit_qmd_chain_checked(
            gv + (h_shexp_first * SLOT_STRIDE) as u64,
            shtt,
            "q4_shexp_moe_b",
        )?;
        run_cpu_moe_misses(g, st, model, runner, job, h_layer_idx, miss_cnt)?;
        let t_wait0 = cpu::now_nanos();
        job.sub = BatchSubStage::WaitMoeCompute {
            layer_idx,
            target: shtt,
            deadline: t_wait0.saturating_add(4_000_000_000),
            hit_cnt,
            miss_cnt,
            t_wait0,
            layer_t0,
        };
    } else {
        let (_, shtt) = st.peek_next_compute_sem();
        let soff = h_shexp_last_nocache * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
        gsys.write_u32(soff, shtt)?;
        gsys.flush(soff, 4);
        let copy_sem =
            st.dma_copy_batch_async(&[(gv + soff as u64, gsys.gpu_va() + soff as u64, 4)])?;
        job.sub = BatchSubStage::WaitMoePatchDma {
            layer_idx,
            shexp_first: h_shexp_first,
            soff,
            target: shtt,
            copy_sem,
            deadline: cpu::now_nanos().saturating_add(4_000_000_000),
            hit_cnt,
            miss_cnt,
            layer_t0,
        };
    }
    Ok(())
}
