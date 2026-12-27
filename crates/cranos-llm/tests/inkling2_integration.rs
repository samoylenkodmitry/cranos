use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_llm::quant::{QuantInput, matmul_batch_row_range_ptr, matvec_row_range};
use cranos_llm::routecrack::{RC2_DRAFTLESS_ARBITER, Rc2StepFeatures, predict_accept_prob};
use cranos_llm::{
    GgmlType, INKLING2_MAX_BATCH, LogitsMode, LoopCdMode, Model, ParallelRunner, RouteCrackEngine,
    Sampler, SimdCaps, Utf8StreamDecoder,
};

struct SpinPoolShared {
    epoch: AtomicU64,
    done: AtomicU32,
    shutdown: AtomicBool,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    workers: usize,
}

struct SpinPoolRunner {
    shared: Arc<SpinPoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl SpinPoolRunner {
    fn new(workers: usize) -> Self {
        let shared = Arc::new(SpinPoolShared {
            epoch: AtomicU64::new(0),
            done: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            workers: workers.max(1),
        });
        let mut handles = Vec::new();
        for wid in 1..workers {
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut last_epoch = 0u64;
                loop {
                    let cur = s.epoch.load(Ordering::Acquire);
                    if cur == last_epoch {
                        if s.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    last_epoch = cur;
                    let f: fn(usize, usize, usize) =
                        unsafe { core::mem::transmute(s.fn_ptr.load(Ordering::Relaxed)) };
                    let ctx = s.ctx_ptr.load(Ordering::Relaxed);
                    f(wid, s.workers, ctx);
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }
}

impl Drop for SpinPoolRunner {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl ParallelRunner for SpinPoolRunner {
    fn worker_count(&self) -> usize {
        self.shared.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        if self.shared.workers <= 1 {
            work(0, 1);
            return;
        }
        fn trampoline(wid: usize, total: usize, ctx: usize) {
            let w: &&(dyn Fn(usize, usize) + Sync) =
                unsafe { &*(ctx as *const &(dyn Fn(usize, usize) + Sync)) };
            w(wid, total);
        }
        let boxed_ref = &work;
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared
            .fn_ptr
            .store(trampoline as *const () as usize, Ordering::Relaxed);
        self.shared
            .ctx_ptr
            .store(boxed_ref as *const _ as usize, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        work(0, self.shared.workers);
        let expected = (self.shared.workers - 1) as u32;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }
}

#[test]
fn quant_iq4nl_mxfp4_iq4xs_f32_simd_matches_scalar() {
    let caps_simd = SimdCaps::detect();
    let caps_scalar = SimdCaps::default();
    let cols = 256usize;
    let rows = 11usize; // exercises 4-row unrolled + tail rows
    let batch = 11usize; // exercises full batch8 + batch4(3) tail

    let mut xs = Vec::new();
    let mut xqs = Vec::new();
    for t in 0..batch {
        let mut x = vec![0.0f32; cols];
        for (i, item) in x.iter_mut().enumerate().take(cols) {
            *item = (((i * 37 + t * 19 + 7) % 97) as f32 - 48.0) * 0.03;
        }
        let mut q = QuantInput::with_max_dim(cols);
        q.prepare_q8_0(&x);
        q.prepare_q8_k(&x);
        xs.push(x);
        xqs.push(q);
    }
    let xf_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
    let xq_refs: Vec<&QuantInput> = xqs.iter().collect();

    for ty in [
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Iq4Xs,
        GgmlType::F32,
    ] {
        let row_bytes = ty.row_bytes(cols);
        let mut weights = vec![0u8; rows * row_bytes];
        for (i, b) in weights.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        // Keep FP16/F32 scales well-formed and finite.
        match ty {
            GgmlType::Q8_0 => {
                for r in 0..rows {
                    for blk in 0..(cols / 32) {
                        let off = r * row_bytes + blk * 34;
                        let h = cranos_llm::math::f32_to_f16(0.02 * ((r + blk + 1) as f32));
                        weights[off..off + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            GgmlType::Iq4Nl => {
                for r in 0..rows {
                    for blk in 0..(cols / 32) {
                        let off = r * row_bytes + blk * 18;
                        let h = cranos_llm::math::f32_to_f16(0.015 * ((r + blk + 1) as f32));
                        weights[off..off + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            GgmlType::Mxfp4 => {
                for r in 0..rows {
                    for blk in 0..(cols / 32) {
                        let off = r * row_bytes + blk * 17;
                        weights[off] = (120 + ((r + blk) % 12)) as u8;
                    }
                }
            }
            GgmlType::Iq4Xs => {
                for r in 0..rows {
                    let off = r * row_bytes;
                    let h = cranos_llm::math::f32_to_f16(0.005 * ((r + 1) as f32));
                    weights[off..off + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::F32 => {
                for r in 0..rows {
                    for c in 0..cols {
                        let off = r * row_bytes + c * 4;
                        let v = (((r * 23 + c * 11) % 53) as f32 - 26.0) * 0.02;
                        weights[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            _ => {}
        }

        // Single-token matvec parity (SIMD vs scalar)
        let mut out_simd = vec![0.0f32; rows];
        let mut out_scalar = vec![0.0f32; rows];
        matvec_row_range(
            ty,
            &weights,
            cols,
            0,
            rows,
            &xs[0],
            &xqs[0],
            &mut out_simd,
            caps_simd,
        );
        matvec_row_range(
            ty,
            &weights,
            cols,
            0,
            rows,
            &xs[0],
            &xqs[0],
            &mut out_scalar,
            caps_scalar,
        );
        for r in 0..rows {
            let diff = (out_simd[r] - out_scalar[r]).abs();
            assert!(
                diff < 1e-3,
                "matvec mismatch for {:?} row {}: simd={} scalar={} diff={}",
                ty,
                r,
                out_simd[r],
                out_scalar[r],
                diff
            );
        }

        // Batched GEMM parity (SIMD vs scalar across 11 tokens: batch8 + batch4 tail, plus partial batch8=6)
        for cur_batch in [batch, 6usize] {
            let mut b_simd = vec![0.0f32; cur_batch * rows];
            let mut b_scalar = vec![0.0f32; cur_batch * rows];
            unsafe {
                matmul_batch_row_range_ptr(
                    ty,
                    &weights,
                    cols,
                    0,
                    rows,
                    &xf_refs[..cur_batch],
                    &xq_refs[..cur_batch],
                    b_simd.as_mut_ptr(),
                    rows,
                    caps_simd,
                );
                matmul_batch_row_range_ptr(
                    ty,
                    &weights,
                    cols,
                    0,
                    rows,
                    &xf_refs[..cur_batch],
                    &xq_refs[..cur_batch],
                    b_scalar.as_mut_ptr(),
                    rows,
                    caps_scalar,
                );
            }
            for t in 0..cur_batch {
                for r in 0..rows {
                    let diff = (b_simd[t * rows + r] - b_scalar[t * rows + r]).abs();
                    assert!(
                        diff < 1e-3,
                        "batch({}) matmul mismatch for {:?} t={} r={}: simd={} scalar={}",
                        cur_batch,
                        ty,
                        t,
                        r,
                        b_simd[t * rows + r],
                        b_scalar[t * rows + r]
                    );
                }
            }
        }
    }
}

#[test]
fn routecrack2_arbiter_sanitizes_nan_and_proposes_repeated_ngrams() {
    let bad = Rc2StepFeatures {
        mtp_p1: f32::NAN,
        mtp_margin: f32::INFINITY,
        suffix_match_len: f32::NEG_INFINITY,
        ..Rc2StepFeatures::default()
    };
    let p = predict_accept_prob(&bad, &RC2_DRAFTLESS_ARBITER);
    assert!(p.is_finite() && (0.0..=1.0).contains(&p));

    let mut rc = RouteCrackEngine::new(false);
    let seq = [
        10u32, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40,
    ];
    rc.observe_tokens(&seq);
    rc.record_step(&[], 0, &[50]);
    rc.record_step(&[], 0, &[60]);
    rc.record_step(&[], 0, &[70]);
    rc.observe_tokens(&[10, 20, 30, 40]);

    let mut draft = Vec::new();
    rc.propose_draft(&mut draft);
    assert!(
        !draft.is_empty() && draft[0] == 50,
        "expected RouteCrack 2.0 to draft repeated continuation 50, got {:?}",
        draft
    );
}

#[test]
fn inkling2_mini_inference_parity_and_bench() {
    let path = std::env::var("CRANOS_INKLING2_GGUF").unwrap_or_else(|_| {
        String::from("/media/data/cranos/Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf")
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("Skipping {}: file not present", path);
        return;
    }

    let t_read = Instant::now();
    let bytes = std::fs::read(&path).expect("read inkling2 gguf");
    let read_ms = t_read.elapsed().as_millis();

    let t_load = Instant::now();
    let model = Model::load(&bytes, 2048).expect("load inkling2 model");
    let load_ms = t_load.elapsed().as_millis();

    println!("\n=== {} ({}) ===", model.config.name, model.config.arch);
    println!(
        "phys={}L logical={}L dim={} ff_exp={} experts={}/{} heads={}/{} vocab={} read={}ms parse={}ms bytes/tok={}MiB SIMD={:?}",
        model.config.n_layers,
        model.config.n_logical_layers,
        model.config.embed_dim,
        model.config.ffn_dim,
        model.config.n_experts_used,
        model.config.n_experts,
        model.config.n_heads,
        model.config.n_kv_heads,
        model.config.vocab_size,
        read_ms,
        load_ms,
        model.bytes_per_token() / (1024 * 1024),
        model.caps,
    );

    let threads = 6usize;
    let runner = SpinPoolRunner::new(threads);
    let mut state = model.new_state();

    // Exact same prompt as llama-cli-modchip reference run
    let prompt_tokens = model.tokenizer.encode_chat_turns(
        "",
        &[(true, "What is 2+2? Answer in one short sentence.")],
        false,
    );
    println!(
        "Prompt tokens ({}): {:?}",
        prompt_tokens.len(),
        prompt_tokens
    );

    // 1. Batched prefill (chunks of INKLING2_MAX_BATCH = 8)
    let t_prefill = Instant::now();
    let mut cursor = 0usize;
    while cursor < prompt_tokens.len() {
        let end = (cursor + INKLING2_MAX_BATCH).min(prompt_tokens.len());
        let mode = if end == prompt_tokens.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(
                &prompt_tokens[cursor..end],
                &mut state,
                &runner,
                mode,
                false,
            )
            .expect("batched prefill");
        cursor = end;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    // 2. Baseline greedy decode (LoopCD = Off, RouteCrack = Off)
    let mut sampler = Sampler::greedy();
    let mut decoder = Utf8StreamDecoder::default();
    let mut baseline_tokens = Vec::new();
    let mut baseline_text = String::new();

    let mut next_tok = sampler.sample(&mut state.logits, &baseline_tokens);
    let t_decode = Instant::now();
    for _ in 0..24 {
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        baseline_tokens.push(next_tok);
        baseline_text.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(next_tok)));
        model
            .forward_token(next_tok, &mut state, &runner, true)
            .expect("decode");
        next_tok = sampler.sample(&mut state.logits, &baseline_tokens);
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    println!(
        "[Baseline LoopCD=OFF] tokens={:?}\nText: {:?}\nPrefill: {:.1} ms ({:.1} tok/s) | Decode: {} tok in {:.2} s = {:.2} tok/s",
        baseline_tokens,
        baseline_text,
        prefill_ms,
        prompt_tokens.len() as f64 / (prefill_ms / 1000.0),
        baseline_tokens.len(),
        decode_secs,
        baseline_tokens.len() as f64 / decode_secs.max(1e-6),
    );
    assert!(
        baseline_text.contains('4'),
        "expected Inkling-2-Mini to answer 2+2 with '4', got: {:?}",
        baseline_text
    );

    // 3. Verify RouteCrack 2.0 speculative decode produces 100% BIT-IDENTICAL tokens on a prompt with structure!
    let code_prompt = model.tokenizer.encode_chat_turns(
        "",
        &[(
            true,
            "Repeat this exact line three times: Bare-metal Rust OS CranOS runs Inkling-2-Mini.",
        )],
        false,
    );

    // 3a. Reference non-speculative greedy on code_prompt
    state.reset();
    let mut cur = 0usize;
    while cur < code_prompt.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(code_prompt.len());
        let mode = if end == code_prompt.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&code_prompt[cur..end], &mut state, &runner, mode, false)
            .expect("prefill 2");
        cur = end;
    }
    let mut ref_toks = Vec::new();
    let mut nt = sampler.sample(&mut state.logits, &ref_toks);
    let t_ref = Instant::now();
    for _ in 0..48 {
        if model.tokenizer.is_stop_token(nt) {
            break;
        }
        ref_toks.push(nt);
        model
            .forward_token(nt, &mut state, &runner, true)
            .expect("ref dec");
        nt = sampler.sample(&mut state.logits, &ref_toks);
    }
    let ref_secs = t_ref.elapsed().as_secs_f64();

    // 3b. RouteCrack 2.0 lossless speculative decode on the exact same code_prompt
    state.reset();
    let mut rc = RouteCrackEngine::new(false);
    rc.observe_tokens(&code_prompt);
    cur = 0;
    while cur < code_prompt.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(code_prompt.len());
        let mode = if end == code_prompt.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&code_prompt[cur..end], &mut state, &runner, mode, false)
            .expect("prefill rc");
        cur = end;
    }
    let mut rc_toks = Vec::new();
    let mut next_t = sampler.sample(&mut state.logits, &rc_toks);
    let mut draft = Vec::new();
    let mut verify_batch = Vec::new();
    let mut committed = Vec::new();
    let t_rc = Instant::now();
    while rc_toks.len() < 48 {
        if model.tokenizer.is_stop_token(next_t) {
            break;
        }
        rc_toks.push(next_t);
        rc.observe_tokens(&[next_t]);
        if rc_toks.len() >= 48 {
            break;
        }
        rc.propose_draft(&mut draft);
        if draft.is_empty() {
            model
                .forward_token(next_t, &mut state, &runner, true)
                .expect("rc direct");
            next_t = sampler.sample(&mut state.logits, &rc_toks);
            rc.record_step(&[], 0, &[]);
        } else {
            let max_extra = (48 - rc_toks.len()).min(draft.len());
            draft.truncate(max_extra);
            verify_batch.clear();
            verify_batch.push(next_t);
            verify_batch.extend_from_slice(&draft);
            let base_pos = state.pos();
            model
                .forward_batch(&verify_batch, &mut state, &runner, LogitsMode::All, true)
                .expect("rc verify");

            committed.clear();
            let mut accepted = 0usize;
            let mut final_next = 0u32;
            let mut hit_stop = false;
            for (i, &draft_tok) in draft.iter().enumerate() {
                let target_tok = sampler.sample(state.batch_logits_mut(i), &rc_toks);
                if target_tok == draft_tok {
                    accepted += 1;
                    if model.tokenizer.is_stop_token(target_tok) {
                        hit_stop = true;
                        final_next = target_tok;
                        break;
                    }
                    rc_toks.push(target_tok);
                    committed.push(target_tok);
                } else {
                    final_next = target_tok;
                    break;
                }
            }
            if !hit_stop && accepted == draft.len() {
                final_next = sampler.sample(state.batch_logits_mut(draft.len()), &rc_toks);
            } else {
                // Roll back KV + shortconv state to exact accepted step!
                state.rollback_to_batch_step(accepted, base_pos + accepted + 1);
            }
            rc.record_step(&draft, accepted, &committed);
            next_t = final_next;
            if hit_stop {
                break;
            }
        }
    }
    let rc_secs = t_rc.elapsed().as_secs_f64();
    println!(
        "[RouteCrack 2.0 Parity] ref={} tok ({:.2} tok/s) | rc2={} tok ({:.2} tok/s) | drafted={} accepted={} ({}%)",
        ref_toks.len(),
        ref_toks.len() as f64 / ref_secs.max(1e-6),
        rc_toks.len(),
        rc_toks.len() as f64 / rc_secs.max(1e-6),
        rc.stats.total_drafted,
        rc.stats.total_accepted,
        rc.stats.accept_pct(),
    );
    assert_eq!(
        rc_toks, ref_toks,
        "RouteCrack 2.0 must be 100% lossless bit-identical to baseline greedy!"
    );

    // 4. Verify Apple LoopCD-Hidden produces coherent output too!
    state.reset();
    state.set_loopcd_mode(LoopCdMode::hidden_default());
    cur = 0;
    while cur < prompt_tokens.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(prompt_tokens.len());
        let mode = if end == prompt_tokens.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&prompt_tokens[cur..end], &mut state, &runner, mode, false)
            .expect("prefill loopcd");
        cur = end;
    }
    decoder.clear();
    let mut lcd_toks = Vec::new();
    let mut lcd_text = String::new();
    let mut lt = sampler.sample(&mut state.logits, &lcd_toks);
    for _ in 0..24 {
        if model.tokenizer.is_stop_token(lt) {
            break;
        }
        lcd_toks.push(lt);
        lcd_text.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(lt)));
        model
            .forward_token(lt, &mut state, &runner, true)
            .expect("loopcd dec");
        lt = sampler.sample(&mut state.logits, &lcd_toks);
    }
    println!("[LoopCD=Hidden] tokens={:?} text={:?}", lcd_toks, lcd_text);
    assert!(
        lcd_text.contains('4'),
        "expected LoopCD=Hidden answer to contain '4', got {:?}",
        lcd_text
    );

    // 5. Verify long-prompt exact greedy parity vs reference llama-cli-modchip on Rust binary search!
    state.reset();
    state.set_loopcd_mode(LoopCdMode::Off);
    let rust_prompt = model.tokenizer.encode_chat_turns(
        "",
        &[(
            true,
            "Write a concise Rust function that implements binary search on a sorted slice.",
        )],
        false,
    );
    let t_rp = Instant::now();
    cur = 0;
    while cur < rust_prompt.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(rust_prompt.len());
        let mode = if end == rust_prompt.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&rust_prompt[cur..end], &mut state, &runner, mode, false)
            .expect("prefill rust");
        cur = end;
    }
    let rp_ms = t_rp.elapsed().as_secs_f64() * 1000.0;
    decoder.clear();
    let mut rust_toks = Vec::new();
    let mut rust_text = String::new();
    let mut rt = sampler.sample(&mut state.logits, &rust_toks);
    let t_rd = Instant::now();
    for _ in 0..32 {
        if model.tokenizer.is_stop_token(rt) {
            break;
        }
        rust_toks.push(rt);
        rust_text.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(rt)));
        model
            .forward_token(rt, &mut state, &runner, true)
            .expect("rust dec");
        rt = sampler.sample(&mut state.logits, &rust_toks);
    }
    let rd_secs = t_rd.elapsed().as_secs_f64();
    println!(
        "[Rust Parity LoopCD=OFF] pp={:.1} tok/s | tg={:.2} tok/s\nText:\n{}",
        rust_prompt.len() as f64 / (rp_ms / 1000.0),
        rust_toks.len() as f64 / rd_secs.max(1e-6),
        rust_text
    );
    assert!(
        rust_text.contains("fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize>"),
        "expected exact parity with reference llama-cli-modchip Rust signature, got:\n{}",
        rust_text
    );

    // 6. Verify Apple LoopCD-LogitsAdaptive (Eq. 4) aux Coda path executes cleanly!
    state.reset();
    state.set_loopcd_mode(LoopCdMode::logits_adaptive_default());
    cur = 0;
    while cur < prompt_tokens.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(prompt_tokens.len());
        let mode = if end == prompt_tokens.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&prompt_tokens[cur..end], &mut state, &runner, mode, false)
            .expect("prefill loopcd adaptive");
        cur = end;
    }
    decoder.clear();
    let mut ad_text = String::new();
    let mut at = sampler.sample(&mut state.logits, &[]);
    for _ in 0..16 {
        if model.tokenizer.is_stop_token(at) {
            break;
        }
        ad_text.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(at)));
        model
            .forward_token(at, &mut state, &runner, true)
            .expect("adaptive dec");
        at = sampler.sample(&mut state.logits, &[]);
    }
    println!("[LoopCD=Adaptive] text={:?}", ad_text);
    assert!(
        ad_text.contains('4'),
        "expected LoopCD=Adaptive answer to contain '4', got {:?}",
        ad_text
    );

    // 7. Verify incremental multi-turn KV + short-conv prefix reuse produces 100% IDENTICAL
    //    greedy tokens compared to resetting and re-prefilling the entire conversation!
    state.reset();
    state.set_loopcd_mode(LoopCdMode::Off);
    let turn1_tokens = model.tokenizer.encode_chat_turns(
        "Be brief.",
        &[(true, "My favorite number is 42. Reply OK.")],
        false,
    );
    let mut kv_history = turn1_tokens.clone();
    cur = 0;
    while cur < turn1_tokens.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(turn1_tokens.len());
        let mode = if end == turn1_tokens.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&turn1_tokens[cur..end], &mut state, &runner, mode, false)
            .expect("turn1 prefill");
        cur = end;
    }
    decoder.clear();
    let mut t1_reply = String::new();
    let mut t1_tok = sampler.sample(&mut state.logits, &[]);
    for _ in 0..16 {
        if model.tokenizer.is_stop_token(t1_tok) {
            break;
        }
        t1_reply.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(t1_tok)));
        model
            .forward_token(t1_tok, &mut state, &runner, true)
            .expect("turn1 dec");
        kv_history.push(t1_tok);
        t1_tok = sampler.sample(&mut state.logits, &[]);
    }
    // Incremental Turn 2 appended directly onto the live KV + short-conv state!
    let turn2_delta = model.tokenizer.encode_next_user_turn_delta(
        kv_history.last().copied(),
        "What is my favorite number?",
        false,
        false,
    );
    cur = 0;
    while cur < turn2_delta.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(turn2_delta.len());
        let mode = if end == turn2_delta.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&turn2_delta[cur..end], &mut state, &runner, mode, false)
            .expect("turn2 incremental prefill");
        cur = end;
    }
    decoder.clear();
    let mut inc_toks = Vec::new();
    let mut inc_text = String::new();
    let mut nt2 = sampler.sample(&mut state.logits, &inc_toks);
    for _ in 0..12 {
        if model.tokenizer.is_stop_token(nt2) {
            break;
        }
        inc_toks.push(nt2);
        inc_text.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(nt2)));
        model
            .forward_token(nt2, &mut state, &runner, true)
            .expect("turn2 inc dec");
        nt2 = sampler.sample(&mut state.logits, &inc_toks);
    }
    // Full recompute from token 0 with exact same token sequence:
    let mut full_seq = kv_history;
    full_seq.extend_from_slice(&turn2_delta);
    state.reset();
    cur = 0;
    while cur < full_seq.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(full_seq.len());
        let mode = if end == full_seq.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&full_seq[cur..end], &mut state, &runner, mode, false)
            .expect("turn2 full prefill");
        cur = end;
    }
    let mut full_toks = Vec::new();
    let mut ft2 = sampler.sample(&mut state.logits, &full_toks);
    for _ in 0..12 {
        if model.tokenizer.is_stop_token(ft2) {
            break;
        }
        full_toks.push(ft2);
        model
            .forward_token(ft2, &mut state, &runner, true)
            .expect("turn2 full dec");
        ft2 = sampler.sample(&mut state.logits, &full_toks);
    }
    println!(
        "[Incremental KV Reuse] turn1={:?} delta_toks={} inc_text={:?} inc_toks={:?}",
        t1_reply,
        turn2_delta.len(),
        inc_text,
        inc_toks
    );
    assert_eq!(
        inc_toks, full_toks,
        "incremental multi-turn KV + short-conv reuse must match full recompute bit-for-bit!"
    );
    assert!(
        inc_text.contains("42"),
        "expected turn 2 to remember 42, got {:?}",
        inc_text
    );

    // 8. Verify real Inkling-2-Mini native tool calling (`<|message_system|>tool_declare<|content_xml|>`,
    //    `<|content_invoke_tool_json|>`, and incremental `<|message_tool|>` continuation)!
    assert!(model.tokenizer.supports_inkling2_tools());
    state.reset();
    let tools_json = r#"[{"description":"Read live bare-metal CranOS hardware telemetry: CPU cores, temperature, P-state frequency, fan duty.","name":"sys_info","parameters":{"properties":{},"type":"object"},"type":"function"}]"#;
    let tool_prompt = model.tokenizer.encode_chat_turns_with_tools(
        "You are CranOS. Use your declared bare-metal tools when asked about hardware telemetry.",
        Some(tools_json),
        &[(
            true,
            "Check the live CPU temperature and fan duty using your tool.",
        )],
        false,
    );
    cur = 0;
    while cur < tool_prompt.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(tool_prompt.len());
        let mode = if end == tool_prompt.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&tool_prompt[cur..end], &mut state, &runner, mode, false)
            .expect("tool prefill");
        cur = end;
    }
    let mut tool_gen = Vec::new();
    let mut saw_invoke = false;
    let mut raw_pieces = String::new();
    let mut tt = sampler.sample(&mut state.logits, &tool_gen);
    let mut kv_last = tool_prompt.last().copied();
    for _ in 0..64 {
        if model.tokenizer.is_stop_token(tt) {
            break;
        }
        if model.tokenizer.inkling2_invoke_tool_json_id == Some(tt) {
            saw_invoke = true;
        }
        raw_pieces.push_str(model.tokenizer.token_str_raw(tt));
        tool_gen.push(tt);
        model
            .forward_token(tt, &mut state, &runner, true)
            .expect("tool dec");
        kv_last = Some(tt);
        if saw_invoke && model.tokenizer.inkling2_end_message_id == Some(tt) {
            break;
        }
        tt = sampler.sample(&mut state.logits, &tool_gen);
    }
    println!(
        "[Inkling-2 Tool Call] saw_invoke={} raw={:?}",
        saw_invoke, raw_pieces
    );
    assert!(
        saw_invoke && raw_pieces.contains("sys_info") && raw_pieces.contains("<|end_message|>"),
        "expected Inkling-2-Mini to emit complete sys_info tool call, got {:?}",
        raw_pieces
    );

    // Feed tool response incrementally onto the same KV cache and verify final answer!
    let tool_resp_delta = model.tokenizer.encode_tool_result_delta(
        kv_last,
        "sys_info",
        "temp_tctl=53C; pstate=P0 (3500 MHz); fan=18% (duty 46/255)",
        false,
    );
    cur = 0;
    while cur < tool_resp_delta.len() {
        let end = (cur + INKLING2_MAX_BATCH).min(tool_resp_delta.len());
        let mode = if end == tool_resp_delta.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        model
            .forward_batch(&tool_resp_delta[cur..end], &mut state, &runner, mode, false)
            .expect("tool resp prefill");
        cur = end;
    }
    decoder.clear();
    let mut final_ans = String::new();
    let mut ft = sampler.sample(&mut state.logits, &[]);
    for _ in 0..40 {
        if model.tokenizer.is_stop_token(ft) {
            break;
        }
        final_ans.push_str(&decoder.push_bytes(&model.tokenizer.decode_token_bytes(ft)));
        model
            .forward_token(ft, &mut state, &runner, true)
            .expect("tool final dec");
        ft = sampler.sample(&mut state.logits, &[]);
    }
    println!("[Inkling-2 Tool Answer] {:?}", final_ans);
    assert!(
        final_ans.contains("53"),
        "expected final answer after sys_info tool to cite 53C, got {:?}",
        final_ans
    );
}
