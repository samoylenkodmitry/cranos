use cranos_llm::gguf::GgmlType;
use cranos_llm::stream_plan::{dequant_1d_f32_into, probe_dense_q8_stream_plan};
use cranos_llm::{GgufFile, Model};

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_u64(buf: &mut Vec<u8>, k: &str, v: u64) {
    push_str(buf, k);
    buf.extend_from_slice(&10u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_tokens(buf: &mut Vec<u8>, tokens: &[&str]) {
    push_str(buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array
    buf.extend_from_slice(&8u32.to_le_bytes()); // str
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        push_str(buf, t);
    }
}

fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[usize], ty: GgmlType, rel_off: usize) {
    push_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&(d as u64).to_le_bytes());
    }
    buf.extend_from_slice(&(ty as u32).to_le_bytes());
    buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
}

fn build_synthetic_dense_q8_gguf(tied_output: bool, add_q_bias: bool) -> (Vec<u8>, usize) {
    let dim = 512usize;
    let ffn = 512usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let kv_dim = n_kv_heads * head_dim;
    let vocab = 4usize;

    let mut tensors: Vec<(&str, Vec<usize>, GgmlType)> = vec![
        ("token_embd.weight", vec![dim, vocab], GgmlType::Q8_0),
        ("blk.0.attn_norm.weight", vec![dim], GgmlType::F32),
        (
            "blk.0.attn_q.weight",
            vec![dim, n_heads * head_dim],
            GgmlType::Q8_0,
        ),
        ("blk.0.attn_k.weight", vec![dim, kv_dim], GgmlType::Q8_0),
        ("blk.0.attn_v.weight", vec![dim, kv_dim], GgmlType::Q8_0),
        (
            "blk.0.attn_output.weight",
            vec![n_heads * head_dim, dim],
            GgmlType::Q8_0,
        ),
        ("blk.0.ffn_norm.weight", vec![dim], GgmlType::F32),
        ("blk.0.ffn_gate.weight", vec![dim, ffn], GgmlType::Q8_0),
        ("blk.0.ffn_up.weight", vec![dim, ffn], GgmlType::Q8_0),
        ("blk.0.ffn_down.weight", vec![ffn, dim], GgmlType::Q8_0),
        ("output_norm.weight", vec![dim], GgmlType::F32),
    ];
    if !tied_output {
        tensors.push(("output.weight", vec![dim, vocab], GgmlType::Q8_0));
    }
    if add_q_bias {
        tensors.push(("blk.0.attn_q.bias", vec![n_heads * head_dim], GgmlType::F32));
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&11u64.to_le_bytes()); // kv_count

    push_kv_str(&mut out, "general.architecture", "llama");
    push_kv_str(&mut out, "general.name", "SynthDenseQ8");
    push_kv_u64(&mut out, "llama.block_count", 1);
    push_kv_u64(&mut out, "llama.embedding_length", dim as u64);
    push_kv_u64(&mut out, "llama.feed_forward_length", ffn as u64);
    push_kv_u64(&mut out, "llama.attention.head_count", n_heads as u64);
    push_kv_u64(&mut out, "llama.attention.head_count_kv", n_kv_heads as u64);
    push_kv_u64(&mut out, "llama.context_length", 1024);
    push_kv_f32(&mut out, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_kv_f32(&mut out, "llama.rope.freq_base", 500_000.0);
    push_kv_tokens(&mut out, &["<unk>", "<s>", "</s>", "hi"]);

    let mut rel_off = 0usize;
    let mut payload_sizes = Vec::new();
    for (name, dims, ty) in &tensors {
        let rows = if dims.len() >= 2 { dims[1] } else { 1 };
        let bytes = ty.row_bytes(dims[0]) * rows;
        push_tensor_info(&mut out, name, dims, *ty, rel_off);
        payload_sizes.push((rel_off, bytes));
        rel_off = (rel_off + bytes + 31) & !31;
    }

    let data_base = (out.len() + 31) & !31;
    out.resize(data_base + rel_off, 0u8);
    // Stamp deterministic non-zero bytes into output_norm to verify dequant_1d_f32_into.
    let norm_idx = tensors
        .iter()
        .position(|(n, _, _)| *n == "output_norm.weight")
        .unwrap();
    let (norm_rel, _) = payload_sizes[norm_idx];
    for i in 0..dim {
        let v = (i as f32) * 0.25;
        let p = data_base + norm_rel + i * 4;
        out[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
    (out, data_base)
}

#[test]
fn prefix_probe_waits_for_header_then_matches_full_dense_q8_model() {
    let (gguf_bytes, data_base) = build_synthetic_dense_q8_gguf(false, false);
    let total_len = gguf_bytes.len();

    // Any prefix shorter than `data_base` must return Ok(None) without touching bytes past prefix.
    for cut in [0usize, 4, 16, 64, data_base / 2, data_base - 1] {
        assert_eq!(
            probe_dense_q8_stream_plan(&gguf_bytes[..cut], total_len, 2048),
            Ok(None),
            "expected Ok(None) for partial header prefix cut={cut}"
        );
    }

    // Exact header prefix returns the complete plan immediately, before any weight payload arrives.
    let plan = probe_dense_q8_stream_plan(&gguf_bytes[..data_base], total_len, 2048)
        .unwrap()
        .expect("header complete")
        .expect("pure-Q8_0 dense model eligible");

    let model = Model::load(&gguf_bytes, 2048).unwrap();
    let view = model.dense_q8_view().expect("dense_q8_view");
    assert_eq!(plan.name, model.config.name);
    assert_eq!(plan.arch, model.config.arch);
    assert_eq!(plan.n_layers, model.config.n_layers);
    assert_eq!(plan.embed_dim, model.config.embed_dim);
    assert_eq!(plan.ffn_dim, model.config.ffn_dim);
    assert_eq!(plan.n_heads, model.config.n_heads);
    assert_eq!(plan.n_kv_heads, model.config.n_kv_heads);
    assert_eq!(plan.head_dim, model.config.head_dim);
    assert_eq!(plan.vocab_size, model.config.vocab_size);
    assert_eq!(plan.max_seq_len, model.config.max_seq_len);
    assert!(!plan.tied_output);

    let full = GgufFile::parse_without_tokenizer(&gguf_bytes).unwrap();
    let base_ptr = gguf_bytes.as_ptr() as usize;
    assert_eq!(
        plan.token_embd.file_offset,
        view.token_embd.as_ptr() as usize - base_ptr
    );
    assert_eq!(plan.token_embd.byte_len, view.token_embd.len());
    assert_eq!(
        plan.output.file_offset,
        view.output.as_ptr() as usize - base_ptr
    );
    assert_eq!(plan.output.byte_len, view.output.len());
    assert_eq!(plan.layers.len(), view.layers.len());
    assert_eq!(
        plan.layers[0].ffn_down.file_offset,
        view.layers[0].ffn_down.as_ptr() as usize - base_ptr
    );
    assert_eq!(
        plan.output_norm.file_offset,
        full.tensor_info("output_norm.weight").unwrap().data_offset
    );

    // Verify 1D norm decode matches `Model::load`.
    let mut norm_out = Vec::new();
    let ns = plan.output_norm;
    dequant_1d_f32_into(
        ns.ty,
        ns.elems,
        &gguf_bytes[ns.file_offset..ns.file_offset + ns.byte_len],
        &mut norm_out,
    );
    assert_eq!(norm_out.as_slice(), view.output_norm);
}

#[test]
fn prefix_probe_handles_tied_output_and_rejects_biased_layers() {
    let (tied_bytes, tied_base) = build_synthetic_dense_q8_gguf(true, false);
    let plan = probe_dense_q8_stream_plan(&tied_bytes[..tied_base], tied_bytes.len(), 2048)
        .unwrap()
        .unwrap()
        .expect("tied Q8_0 model eligible");
    assert!(plan.tied_output);
    assert_eq!(plan.output, plan.token_embd);

    let (biased_bytes, biased_base) = build_synthetic_dense_q8_gguf(false, true);
    let biased = probe_dense_q8_stream_plan(&biased_bytes[..biased_base], biased_bytes.len(), 2048)
        .unwrap()
        .expect("header complete");
    assert!(
        biased.is_none(),
        "models with attention biases must be rejected to match dense_q8_view"
    );
}
