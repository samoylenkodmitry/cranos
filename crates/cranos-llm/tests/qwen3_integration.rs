use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_llm::{InferenceState, LogitsMode, Model, ParallelRunner, Sampler, Utf8StreamDecoder};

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

fn run_model_smoke(path: &str, threads: usize, max_tokens: usize) {
    if !std::path::Path::new(path).exists() {
        eprintln!("Skipping {}: file not present", path);
        return;
    }
    let t_read = Instant::now();
    let bytes = std::fs::read(path).expect("read gguf");
    let read_ms = t_read.elapsed().as_millis();

    let t_load = Instant::now();
    let model = Model::load(&bytes, 2048).expect("load model");
    let load_ms = t_load.elapsed().as_millis();

    println!("\n=== {} ({}) ===", model.config.name, model.config.arch);
    println!(
        "layers={} embed={} ffn={} heads={}/{} head_dim={} vocab={} neox={}",
        model.config.n_layers,
        model.config.embed_dim,
        model.config.ffn_dim,
        model.config.n_heads,
        model.config.n_kv_heads,
        model.config.head_dim,
        model.config.vocab_size,
        model.config.rope_neox
    );
    println!(
        "SIMD: {:?} | read={}ms parse={}ms | bytes/tok={} MiB",
        model.caps,
        read_ms,
        load_ms,
        model.bytes_per_token() / (1024 * 1024)
    );

    let mut state = InferenceState::new(&model.config);
    let runner = SpinPoolRunner::new(threads);

    let prompt_tokens = model.tokenizer.encode_chat_turns(
        "You are CranOS, a helpful bare-metal Rust AI assistant. Answer concisely.",
        &[(
            true,
            "What is 2 + 2, and why is bare-metal OS programming in Rust cool?",
        )],
        false,
    );
    println!(
        "Prompt tokens ({}): {:?}",
        prompt_tokens.len(),
        prompt_tokens
    );

    let t_prefill = Instant::now();
    model
        .forward_batch(&prompt_tokens, &mut state, &runner, LogitsMode::Last, false)
        .expect("batched prefill");
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let mut sampler = Sampler::greedy();
    let mut decoder = Utf8StreamDecoder::default();
    let mut generated = Vec::new();
    let mut text = String::new();

    let mut next_tok = sampler.sample(&mut state.logits, &generated);
    let t_decode = Instant::now();
    for _ in 0..max_tokens {
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        generated.push(next_tok);
        let piece = decoder.push_bytes(&model.tokenizer.decode_token_bytes(next_tok));
        text.push_str(&piece);
        model
            .forward_token(next_tok, &mut state, &runner, true)
            .expect("decode");
        next_tok = sampler.sample(&mut state.logits, &generated);
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let tok_s = (generated.len() as f64) / decode_secs.max(1e-6);
    let bw_gbs = (generated.len() as f64 * model.bytes_per_token() as f64) / (decode_secs * 1e9);

    println!("Output:\n{}\n", text);
    println!(
        "Prefill: {} tok in {:.1} ms ({:.1} tok/s) | Decode: {} tok in {:.2} s = {:.2} tok/s ({:.1} GB/s, {} threads)",
        prompt_tokens.len(),
        prefill_ms,
        prompt_tokens.len() as f64 / (prefill_ms / 1000.0),
        generated.len(),
        decode_secs,
        tok_s,
        bw_gbs,
        threads
    );
    assert!(generated.len() >= 5, "expected coherent generated response");
    assert!(
        text.contains('4'),
        "expected answer to contain '4', got: {}",
        text
    );
}

#[test]
fn qwen3_0_6b_inference_and_bench() {
    run_model_smoke("/media/data/cranos/Qwen3-0.6B-Q8_0.gguf", 6, 48);
}

#[test]
fn qwen3_4b_inference_and_bench() {
    run_model_smoke("/media/data/cranos/Qwen3-4B-Q4_K_M.gguf", 6, 32);
}

#[test]
fn zeroapp_2b_inference_and_batch_parity() {
    let path = "/media/data/cranos/minicpm5-2b-zeroapp-v21-q8_0.gguf";
    run_model_smoke(path, 6, 48);
    if !std::path::Path::new(path).exists() {
        return;
    }
    // Verify batched Q8_0 prefill produces bit-for-bit identical top-1 prediction vs serial prefill
    let bytes = std::fs::read(path).expect("read gguf");
    let model = Model::load(&bytes, 2048).expect("load model");
    assert!(
        model.tokenizer.supports_xml_tools(),
        "ZeroApp-2B must advertise native XML tool calling"
    );
    let runner = SpinPoolRunner::new(6);
    let prompt_tokens = model.tokenizer.encode_chat_turns(
        "You are CranOS, a bare-metal Rust AI OS.",
        &[(true, "Compute 7 * 6 and reply with the number.")],
        false,
    );
    let mut s_serial = InferenceState::new(&model.config);
    for (i, &tok) in prompt_tokens.iter().enumerate() {
        model
            .forward_token(tok, &mut s_serial, &runner, i + 1 == prompt_tokens.len())
            .expect("serial prefill");
    }
    let mut s_batch = InferenceState::new(&model.config);
    model
        .forward_batch(
            &prompt_tokens,
            &mut s_batch,
            &runner,
            LogitsMode::Last,
            false,
        )
        .expect("batch prefill");
    let sampler = Sampler::greedy();
    let tok_serial = sampler.sample_greedy(&s_serial.logits);
    let tok_batch = sampler.sample_greedy(&s_batch.logits);
    let max_diff = s_serial
        .logits
        .iter()
        .zip(s_batch.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[zeroapp-parity] serial_tok={} batch_tok={} max_logit_diff={:.6}",
        tok_serial, tok_batch, max_diff
    );
    assert_eq!(tok_serial, tok_batch, "batched prefill top-1 mismatch");
    assert!(
        max_diff < 1e-3,
        "batched prefill logit drift too large: {}",
        max_diff
    );

    // Verify ZeroApp-2B emits a valid native XML `<function name="exec_sandbox">` call
    let mini_tools = r#"[{"description":"Assemble and run x86_64 code in hardware Ring-3 W^X sandbox.","name":"exec_sandbox","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"code":{"type":"string"}},"required":["code"],"type":"object"},"type":"function"}]"#;
    let tool_prompt = model.tokenizer.encode_chat_turns_with_tools(
        "You are CranOS, a bare-metal Rust AI OS.",
        Some(mini_tools),
        &[(
            true,
            "Use exec_sandbox with code 'mov rax, rdi; add rax, rsi; ret', a0=19, a1=23.",
        )],
        false,
    );
    let mut s_tool = InferenceState::new(&model.config);
    model
        .forward_batch(&tool_prompt, &mut s_tool, &runner, LogitsMode::Last, false)
        .expect("tool prefill");
    let mut dec = Utf8StreamDecoder::default();
    let mut raw_out = String::new();
    let mut next = sampler.sample_greedy(&s_tool.logits);
    for _ in 0..64 {
        if model.tokenizer.is_stop_token(next) {
            break;
        }
        if model.tokenizer.xml_func_open_id == Some(next) {
            raw_out.push_str("<function");
        } else if model.tokenizer.xml_func_close_id == Some(next) {
            raw_out.push_str("</function>");
            break;
        } else if model.tokenizer.xml_param_open_id == Some(next) {
            raw_out.push_str("<param");
        } else if model.tokenizer.xml_param_close_id == Some(next) {
            raw_out.push_str("</param>");
        } else {
            raw_out.push_str(&dec.push_bytes(&model.tokenizer.decode_token_bytes(next)));
        }
        model
            .forward_token(next, &mut s_tool, &runner, true)
            .expect("tool decode");
        next = sampler.sample_greedy(&s_tool.logits);
    }
    println!("[zeroapp-xml-tool] {}", raw_out);
    assert!(
        raw_out.contains("<function")
            && raw_out.contains("exec_sandbox")
            && raw_out.contains("</function>"),
        "expected ZeroApp-2B XML tool call, got: {}",
        raw_out
    );
}
