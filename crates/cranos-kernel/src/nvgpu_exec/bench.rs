use crate::nvgpu;
use crate::nvgpu_kernels;
use crate::{cpu, kprintln};
use alloc::string::String;
use alloc::vec;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecBenchSummary, write_nvexec_bench_summary_into, write_nvexec_dma_mismatch_err_into,
    write_nvexec_f32_mismatch_err_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    nvexec_dma_bench_word, nvexec_vec_add_operands,
};

use super::mmu::{wr32_le, wr64_le};
use super::qmd::{QmdV203, init_cbuf0_header};
use super::state::{ComputeState, is_llm_compute_ready, try_attach_shared_compute, with_compute};

/// Runs DMA Copy, `vec_add`, dependent QMD chain, and 256 MiB GDDR6 bandwidth benchmarks
/// on either native bare-metal compute or the shared GPU-service compute worker.
pub fn run_bench() -> Result<String, String> {
    if !is_llm_compute_ready() {
        let _ = try_attach_shared_compute();
    }
    with_compute(|st| {
        let saved_vram = st.vram_cursor();
        let saved_sys = st.sys_cursor();
        st.set_perf_boost(true);
        let res = run_bench_inner(st);
        st.set_perf_boost(false);
        st.restore_vram_cursor(saved_vram);
        st.restore_sys_cursor(saved_sys);
        res
    })
}

fn run_bench_inner(st: &mut ComputeState) -> Result<String, String> {
    // 1. DMA Copy Engine H2D + D2H round-trip + bandwidth.
    let dma_sz = st.stage_bytes.min(16 << 20);
    let (v_buf, _) = st.alloc_vram_mapped(dma_sz as u64, 2 << 20)?;
    let dma_sys = st.alloc_sys_buf(dma_sz as u64, 4096)?;
    st.flush_tlb();
    let mut dma_buf = vec![0u32; dma_sz / 4];
    for (i, slot) in dma_buf.iter_mut().enumerate() {
        *slot = nvexec_dma_bench_word(i);
    }
    let pat_bytes = unsafe { core::slice::from_raw_parts(dma_buf.as_ptr() as *const u8, dma_sz) };
    dma_sys.write_bytes(0, pat_bytes)?;
    dma_sys.flush(0, dma_sz);

    let t0 = cpu::now_nanos();
    for _ in 0..8 {
        st.dma_copy_sync(v_buf, dma_sys.gpu_va(), dma_sz)?;
    }
    let dt_h2d_ns = (cpu::now_nanos() - t0).max(1);
    let h2d_gbs_x10 = ((dma_sz as u128 * 8 * 10) / dt_h2d_ns as u128) as u64;

    dma_sys.zero(0, dma_sz)?;
    dma_sys.flush(0, dma_sz);
    let t1 = cpu::now_nanos();
    for _ in 0..8 {
        st.dma_copy_sync(dma_sys.gpu_va(), v_buf, dma_sz)?;
    }
    let dt_d2h_ns = (cpu::now_nanos() - t1).max(1);
    let d2h_gbs_x10 = ((dma_sz as u128 * 8 * 10) / dt_d2h_ns as u128) as u64;

    let back_bytes =
        unsafe { core::slice::from_raw_parts_mut(dma_buf.as_mut_ptr() as *mut u8, dma_sz) };
    dma_sys.read_bytes(0, back_bytes)?;
    for i in (0..dma_buf.len()).step_by(257) {
        let want = nvexec_dma_bench_word(i);
        if dma_buf[i] != want {
            let mut msg = String::with_capacity(72);
            write_nvexec_dma_mismatch_err_into(i, dma_buf[i], want, &mut msg);
            return Err(msg);
        }
    }
    drop(dma_buf);

    // 2. Native sm_75 SASS vec_add (262,144 f32 = 1 MiB).
    let n: usize = 262_144;
    let nbytes = n * 4;
    let (va_a, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    let (va_b, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    let (va_c, _) = st.alloc_vram_mapped(nbytes as u64, 0x1000)?;
    st.flush_tlb();

    let mut host_buf = vec![0f32; n];
    for (i, slot) in host_buf.iter_mut().enumerate() {
        *slot = nvexec_vec_add_operands(i).0;
    }
    st.upload_bytes_to_vram(va_a, unsafe {
        core::slice::from_raw_parts(host_buf.as_ptr() as *const u8, nbytes)
    })?;
    for (i, slot) in host_buf.iter_mut().enumerate() {
        *slot = nvexec_vec_add_operands(i).1;
    }
    st.upload_bytes_to_vram(va_b, unsafe {
        core::slice::from_raw_parts(host_buf.as_ptr() as *const u8, nbytes)
    })?;

    let mut p = [0u8; 28];
    wr64_le(&mut p, 0, va_a);
    wr64_le(&mut p, 8, va_b);
    wr64_le(&mut p, 16, va_c);
    wr32_le(&mut p, 24, n as u32);
    st.launch_single_sync(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        (n / 128) as u32,
        128,
        &p,
    )?;

    st.download_bytes_from_vram(va_c, unsafe {
        core::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, nbytes)
    })?;
    for i in (0..n).step_by(17) {
        let (a, b) = nvexec_vec_add_operands(i);
        let want = a + b;
        if (host_buf[i] - want).abs() > 1e-5 {
            let mut msg = String::with_capacity(72);
            write_nvexec_f32_mismatch_err_into("vec_add", i, host_buf[i], want, &mut msg);
            return Err(msg);
        }
    }

    // 3. Dependent QMD chain smoke test: c = a + b, then a = c + b (= a + 2*b) in ONE launch!
    let chain_sys = st.alloc_sys_buf(4096, 4096)?;
    let chain_va = chain_sys.gpu_va();
    st.flush_tlb();
    let (sem_va, target) = st.next_compute_sem();
    let q0_va = chain_va;
    let c0_va = chain_va + 256;
    let q1_va = chain_va + 768;
    let c1_va = chain_va + 1024;
    let mut cb0 = [0u8; 512];
    init_cbuf0_header(&mut cb0, (n / 128) as u32, 128);
    wr64_le(&mut cb0, 0x160, va_a);
    wr64_le(&mut cb0, 0x160 + 8, va_b);
    wr64_le(&mut cb0, 0x160 + 16, va_c);
    wr32_le(&mut cb0, 0x160 + 24, n as u32);
    let mut cb1 = [0u8; 512];
    init_cbuf0_header(&mut cb1, (n / 128) as u32, 128);
    wr64_le(&mut cb1, 0x160, va_c);
    wr64_le(&mut cb1, 0x160 + 8, va_b);
    wr64_le(&mut cb1, 0x160 + 16, va_a);
    wr32_le(&mut cb1, 0x160 + 24, n as u32);
    let mut q0 = QmdV203::build_kernel(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        c0_va,
        (n / 128) as u32,
        128,
    );
    q0.set_dependent(q1_va);
    let mut q1 = QmdV203::build_kernel(
        &nvgpu_kernels::K_VEC_ADD,
        st.kernels.vec_add,
        c1_va,
        (n / 128) as u32,
        128,
    );
    q1.set_release0(sem_va, target);
    chain_sys.write_bytes(0, &q0.bytes)?;
    chain_sys.write_bytes(256, &cb0)?;
    chain_sys.write_bytes(768, &q1.bytes)?;
    chain_sys.write_bytes(1024, &cb1)?;
    chain_sys.flush(0, 1536);
    st.submit_qmd_chain_sync(q0_va, target, 4000, "qmd_chain2")?;
    st.download_bytes_from_vram(va_a, unsafe {
        core::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, nbytes)
    })?;
    for i in (0..n).step_by(31) {
        let (a, b) = nvexec_vec_add_operands(i);
        let want = a + 2.0 * b;
        if (host_buf[i] - want).abs() > 1e-4 {
            let mut msg = String::with_capacity(72);
            write_nvexec_f32_mismatch_err_into("qmd_chain", i, host_buf[i], want, &mut msg);
            return Err(msg);
        }
    }

    // 4. 256 MiB GDDR6 streaming bandwidth test via bw_read (v4.u32).
    let bw_bytes: u64 = 256 << 20;
    let (va_bw, _) = st.alloc_vram_mapped(bw_bytes, 2 << 20)?;
    let (va_bwo, _) = st.alloc_vram_mapped(0x1000, 0x1000)?;
    st.flush_tlb();
    let mut bp = [0u8; 20];
    wr64_le(&mut bp, 0, va_bw);
    wr64_le(&mut bp, 8, va_bwo);
    wr32_le(&mut bp, 16, (bw_bytes / 16) as u32);
    // Warmup
    for _ in 0..3 {
        st.launch_single_sync(&nvgpu_kernels::K_BW_READ, st.kernels.bw_read, 144, 256, &bp)?;
    }
    let iters = 16u64;
    let tb = cpu::now_nanos();
    for _ in 0..iters {
        st.launch_single_sync(&nvgpu_kernels::K_BW_READ, st.kernels.bw_read, 144, 256, &bp)?;
    }
    let dt_bw_ns = (cpu::now_nanos() - tb).max(1);
    let gddr_gbs_x10 = ((bw_bytes as u128 * iters as u128 * 10) / dt_bw_ns as u128) as u64;

    // 5. Real ZeroApp-2B lm_head shape matvec_q8_0_dp4a (130560 x 2048 = 284.1 MB).
    let rows: u32 = 130_560;
    let dim: u32 = 2048;
    let nb: u32 = dim / 32;
    let (va_wqs, _) = st.alloc_vram_mapped((rows as u64) * (dim as u64), 2 << 20)?;
    let (va_wds, _) = st.alloc_vram_mapped((rows as u64) * (nb as u64) * 2, 2 << 20)?;
    let (va_xqs, _) = st.alloc_vram_mapped(4096, 4096)?;
    let (va_xds, _) = st.alloc_vram_mapped(4096, 4096)?;
    let (va_out, _) = st.alloc_vram_mapped((rows as u64) * 4, 4096)?;
    st.flush_tlb();
    let mut mp = [0u8; 52];
    wr64_le(&mut mp, 0, va_wqs);
    wr64_le(&mut mp, 8, va_wds);
    wr64_le(&mut mp, 16, va_xqs);
    wr64_le(&mut mp, 24, va_xds);
    wr64_le(&mut mp, 32, va_out);
    wr32_le(&mut mp, 40, rows);
    wr32_le(&mut mp, 44, nb);
    wr32_le(&mut mp, 48, 0);
    for _ in 0..3 {
        st.launch_single_sync(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            rows.div_ceil(4),
            128,
            &mp,
        )?;
    }
    let tm = cpu::now_nanos();
    for _ in 0..iters {
        st.launch_single_sync(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            rows.div_ceil(4),
            128,
            &mp,
        )?;
    }
    let dt_mv_ns = (cpu::now_nanos() - tm).max(1);
    let mv_bytes = (rows as u128) * ((dim as u128) + (nb as u128) * 2);
    let mv_gbs_x10 = (mv_bytes * iters as u128 * 10 / dt_mv_ns as u128) as u64;

    // 6. Chained 16-QMD matvec_q8_0_dp4a in VRAM (zero per-launch sync overhead).
    let mc_stride = 768usize;
    let mc_bytes = (iters as usize) * mc_stride;
    let mc_sys = st.alloc_sys_buf(mc_bytes as u64, 4096)?;
    let (mc_vram_va, _) = st.alloc_vram_mapped(mc_bytes as u64, 4096)?;
    st.flush_tlb();
    let (mc_sem_va, mc_target) = st.next_compute_sem();
    let mv_grid = rows.div_ceil(4);
    for k in 0..(iters as usize) {
        let q_va = mc_vram_va + (k * mc_stride) as u64;
        let c_va = q_va + 256;
        let mut cb = [0u8; 512];
        init_cbuf0_header(&mut cb, mv_grid, 128);
        cb[0x160..0x160 + mp.len()].copy_from_slice(&mp);
        let mut q = QmdV203::build_kernel(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            st.kernels.matvec_q8_0_dp4a,
            c_va,
            mv_grid,
            128,
        );
        if k + 1 < iters as usize {
            q.set_dependent(q_va + mc_stride as u64);
        } else {
            q.set_release0(mc_sem_va, mc_target);
        }
        mc_sys.write_bytes(k * mc_stride, &q.bytes)?;
        mc_sys.write_bytes(k * mc_stride + 256, &cb)?;
    }
    mc_sys.flush(0, mc_bytes);
    st.dma_copy_sync(mc_vram_va, mc_sys.gpu_va(), mc_bytes)?;
    let tmc = cpu::now_nanos();
    st.submit_qmd_chain_sync(mc_vram_va, mc_target, 4000, "matvec_chain16")?;
    let dt_mc_ns = (cpu::now_nanos() - tmc).max(1);
    let mc_gbs_x10 = (mv_bytes * iters as u128 * 10 / dt_mc_ns as u128) as u64;
    let pstate_now = st.query_pstate();
    let mode = if st.is_shared_card() {
        "shared"
    } else {
        "native"
    };

    let mut summary = String::with_capacity(192);
    write_nvexec_bench_summary_into(
        &NvexecBenchSummary {
            mode,
            h2d_gbs_x10,
            d2h_gbs_x10,
            gddr_gbs_x10,
            mv_gbs_x10,
            mc_gbs_x10,
            pstate_now,
            temp_c: nvgpu::gpu_temp_c(),
        },
        &mut summary,
    );
    kprintln!("[nvgpu-bench] {}", summary);
    Ok(summary)
}
