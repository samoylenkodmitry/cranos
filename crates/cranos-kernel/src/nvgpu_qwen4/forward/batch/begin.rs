use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_llm::Qwen4ExpModel;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    qwen4_qsa_sparse_params, write_qwen4_invalid_batch_err_into,
};
use cranos_runtime::vram_layout::ResumableBatchState;

use crate::cpu;

use super::super::super::config::{BatchLogitsMode, CFG_MOE_SPEC_BUDGET};
use super::super::super::kernels::MAX_BATCH;
use super::super::super::state::{ACTIVE_Q4, BatchSubStage, Qwen4BatchJob, abort_active_batch};

/// Begins a resumable, frame-budgeted GPU forward batch (`1..=8` tokens).
///
/// Advances via [`super::step_forward_batch`] so Core 0 returns to the main desktop loop between
/// layer windows and hardware fences (keeping `/desktop/pause` within frame budget while Venus
/// clients, input, thermal checks, and cancellation stay responsive).
pub fn begin_forward_batch(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
) -> Result<(), String> {
    let b_tok = tokens.len();
    if b_tok == 0 || b_tok > MAX_BATCH {
        let mut err = String::with_capacity(32);
        write_qwen4_invalid_batch_err_into(&mut err, b_tok);
        return Err(err);
    }
    let _ = abort_active_batch();
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if pos0 + b_tok > g.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }

    let t_emb = cpu::now_nanos();
    let dim = g.embed_dim;
    let has_ple = model.config.ple_layer.is_some();
    let mut tok_buf = [0u32; MAX_BATCH];
    tok_buf[..b_tok].copy_from_slice(tokens);
    g.token_history.truncate(pos0);
    for (t, &tok) in tokens.iter().enumerate() {
        model.lookup_token_embd(tok, &mut g.cur_host[t * dim..(t + 1) * dim]);
        if has_ple {
            model.lookup_ple_embd(
                &g.token_history,
                tok,
                &mut g.moe_host[t * dim..(t + 1) * dim],
            );
        }
        g.token_history.push(tok);
    }
    g.emb_sys.write_f32_slice(0, &g.cur_host[..b_tok * dim])?;
    g.emb_sys.flush(0, b_tok * dim * 4);
    if has_ple {
        g.ple_sys.write_f32_slice(0, &g.moe_host[..b_tok * dim])?;
        g.ple_sys.flush(0, b_tok * dim * 4);
    }
    g.cache.begin_step();

    let hpos_start = g.ple_hist_pos;
    let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
    let n_pool_max = qsa.n_pool_max;
    let any_sparse = qsa.any_sparse;

    let emb_ns = cpu::now_nanos().saturating_sub(t_emb);
    g.prof.emb_ns += emb_ns;
    g.prof.tokens += b_tok as u64;
    g.prof.batches += 1;
    if any_sparse {
        g.prof.sparse_tokens += b_tok as u64;
    }

    let head = mode.head_mode();
    let spec_budget = if !commit && b_tok > 1 {
        CFG_MOE_SPEC_BUDGET.load(Ordering::Relaxed)
    } else {
        0
    };

    g.active_batch = Some(Qwen4BatchJob {
        tokens: tok_buf,
        b_tok,
        pos0,
        mode,
        commit,
        inject_skip,
        head,
        has_ple,
        hpos_start,
        any_sparse,
        n_pool_max,
        spec_budget,
        work_ns: emb_ns,
        progress: ResumableBatchState::new(g.n_layers, commit),
        sub: BatchSubStage::Idle,
        g_slot: 0,
        qmd_prof: false,
        gv: 0,
        gsys: None,
        msys: None,
        tail_first_add: 0,
        tail_first_skip: 0,
        tail_last_slot: 0,
        n_handoffs: g.n_layers,
        prev_had_cpu_miss: false,
        layer_added: [false; 48],
    });
    Ok(())
}
