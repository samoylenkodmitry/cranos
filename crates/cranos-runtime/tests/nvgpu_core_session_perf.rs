use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_runtime::card_queue::head;
use cranos_runtime::gpu_vas::{GpuMemAperture, TuringPte};
use cranos_runtime::vram_layout::{
    C5B5_COPY_WORDS, C5B5_MAX_COPY_CHUNK, C5B5_SEM_WORDS, GSP_MSG_HDR_BYTES,
    GSP_MSG_MAX_PAGES_LIMIT, GSP_PAGE_BYTES, GSP_RPC_HDR_BYTES, discard_utf8_stream,
    encode_gsp_rpc_record, encode_turing_pte_run, gsp_rpc_checksum, push_c5b5_copy_cmd,
    push_c5b5_sem_release, push_json_escaped, push_utf8_stream_into,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    (count, res)
}

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
}

fn ref_shared_dma_batch_words(
    copies: &[(u64, u64, usize)],
    sem_va: u64,
    first_seq: u32,
) -> Vec<Vec<u32>> {
    let mut segs: Vec<(u64, u64, u32)> = Vec::with_capacity(copies.len());
    for &(dst, src, len) in copies {
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(1 << 30);
            segs.push((dst + off as u64, src + off as u64, chunk as u32));
            off += chunk;
        }
    }
    let mut submits = Vec::new();
    let mut seq = first_seq;
    if segs.is_empty() {
        seq = seq.wrapping_add(1);
        submits.push(vec![
            head(4, 0x0240, 3),
            (sem_va >> 32) as u32,
            sem_va as u32,
            seq,
            head(4, 0x0300, 1),
            (1 << 2) | (1 << 3),
        ]);
        return submits;
    }
    for chunk in segs.chunks(6) {
        seq = seq.wrapping_add(1);
        let mut pb = Vec::with_capacity(chunk.len() * 9 + 6);
        for &(dst, src, bytes) in chunk {
            pb.push(head(4, 0x0400, 4));
            pb.push((src >> 32) as u32);
            pb.push(src as u32);
            pb.push((dst >> 32) as u32);
            pb.push(dst as u32);
            pb.push(head(4, 0x0418, 1));
            pb.push(bytes);
            pb.push(head(4, 0x0300, 1));
            pb.push(2 | (1 << 2) | (1 << 7) | (1 << 8));
        }
        pb.push(head(4, 0x0240, 3));
        pb.push((sem_va >> 32) as u32);
        pb.push(sem_va as u32);
        pb.push(seq);
        pb.push(head(4, 0x0300, 1));
        pb.push((1 << 2) | (1 << 3));
        submits.push(pb);
    }
    submits
}

fn stream_shared_dma_batch_zero_alloc(
    copies: &[(u64, u64, usize)],
    sem_va: u64,
    first_seq: u32,
    mut on_submit: impl FnMut(&[u32]),
) -> u32 {
    let mut pb = [0u32; 64];
    let mut pb_len = 0usize;
    let mut chunk_copies = 0usize;
    let mut submitted_any = false;
    let mut seq = first_seq;

    for &(dst, src, len) in copies {
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
            assert!(push_c5b5_copy_cmd(
                &mut pb,
                &mut pb_len,
                dst + off as u64,
                src + off as u64,
                chunk as u32,
            ));
            chunk_copies += 1;
            off += chunk;
            if chunk_copies == 6 {
                seq = seq.wrapping_add(1);
                assert!(push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, seq));
                on_submit(&pb[..pb_len]);
                submitted_any = true;
                pb_len = 0;
                chunk_copies = 0;
            }
        }
    }
    if chunk_copies > 0 || !submitted_any {
        seq = seq.wrapping_add(1);
        assert!(push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, seq));
        on_submit(&pb[..pb_len]);
    }
    seq
}

fn ref_encode_gsp_rpc_record(seq: u32, func: u32, prefix: &[u8], body: &[u8]) -> Vec<u8> {
    let mut payload = vec![0u8; prefix.len() + body.len()];
    payload[..prefix.len()].copy_from_slice(prefix);
    payload[prefix.len()..].copy_from_slice(body);
    let rpc_len = GSP_RPC_HDR_BYTES + payload.len();
    let total_len = (GSP_MSG_HDR_BYTES + rpc_len).div_ceil(GSP_PAGE_BYTES) * GSP_PAGE_BYTES;
    let elem_count = (total_len / GSP_PAGE_BYTES) as u32;
    let mut msg = vec![0u8; total_len];
    msg[36..40].copy_from_slice(&seq.to_le_bytes());
    msg[40..44].copy_from_slice(&elem_count.to_le_bytes());
    msg[0x30..0x34].copy_from_slice(&(3u32 << 24).to_le_bytes());
    msg[0x34..0x38].copy_from_slice(&0x4350_5256u32.to_le_bytes());
    msg[0x38..0x3C].copy_from_slice(&(rpc_len as u32).to_le_bytes());
    msg[0x3C..0x40].copy_from_slice(&func.to_le_bytes());
    msg[0x40..0x44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    msg[0x44..0x48].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    msg[0x50..0x50 + payload.len()].copy_from_slice(&payload);
    let mut acc = 0u64;
    let (chunks, _) = msg.as_chunks::<8>();
    for &c in chunks {
        acc ^= u64::from_le_bytes(c);
    }
    let csum = ((acc >> 32) as u32) ^ (acc as u32);
    msg[32..36].copy_from_slice(&csum.to_le_bytes());
    msg
}

fn ref_utf8_stream_push(pending: &mut Vec<u8>, bytes: &[u8]) -> String {
    pending.extend_from_slice(bytes);
    let mut out = String::new();
    loop {
        match core::str::from_utf8(pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    if let Ok(s) = core::str::from_utf8(&pending[..valid_len]) {
                        out.push_str(s);
                    }
                    pending.drain(..valid_len);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
    out
}

fn ref_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

#[test]
fn c5b5_pushbuffer_parity_and_zero_alloc() {
    assert_alloc_canary_active();
    let sem_va = 0x7295_0000_1234u64;

    let dense_86: Vec<(u64, u64, usize)> = (0..86u64)
        .map(|i| (0x10_0000_0000 + i * 768, 0x20_0000_0000 + i * 768, 4))
        .collect();
    let cases: [&[(u64, u64, usize)]; 5] = [
        &[],
        &[(0x1000, 0x2000, 0)],
        &[(0x1_0000_0000, 0x2_0000_0000, 4096)],
        &[(0x3_0000_0000, 0x4_0000_0000, (2usize << 30) + 12345)],
        &dense_86,
    ];

    for case in cases {
        let expected = ref_shared_dma_batch_words(case, sem_va, 41);
        let mut actual = Vec::new();
        let last_seq = stream_shared_dma_batch_zero_alloc(case, sem_va, 41, |words| {
            actual.push(words.to_vec());
        });
        assert_eq!(actual, expected);
        assert_eq!(last_seq, 41u32.wrapping_add(expected.len() as u32));
    }

    // Fail-closed capacity checks.
    let mut tiny = [0u32; C5B5_COPY_WORDS - 1];
    let mut len = 0usize;
    assert!(!push_c5b5_copy_cmd(&mut tiny, &mut len, 0x10, 0x20, 4));
    assert_eq!(len, 0);
    let mut tiny_sem = [0u32; C5B5_SEM_WORDS - 1];
    assert!(!push_c5b5_sem_release(&mut tiny_sem, &mut len, sem_va, 1));
    assert_eq!(len, 0);

    // Zero-alloc steady-state proof across 1,000 86-copy batches.
    let (allocs, words_emitted) = count_thread_allocs(|| {
        let mut total_words = 0usize;
        for step in 0..1000u32 {
            stream_shared_dma_batch_zero_alloc(&dense_86, sem_va, step, |words| {
                total_words += words.len();
                std::hint::black_box(words);
            });
        }
        total_words
    });
    assert_eq!(allocs, 0, "streaming C5B5 pushbuffer must allocate 0 times");
    assert!(words_emitted > 0);
}

#[test]
fn turing_pte_batch_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    let flag_combos = [
        (GpuMemAperture::Vram, false, false, false, 0u8),
        (GpuMemAperture::Vram, true, true, true, 0x06u8),
        (GpuMemAperture::SysmemCoherent, true, false, true, 0xFEu8),
        (GpuMemAperture::SysmemCoherent, true, true, false, 0x00u8),
    ];

    let mut scratch = [0xAAu8; 4096];
    for &(aperture, volatile, privileged, read_only, kind) in &flag_combos {
        // 2 MiB PD0 run (entry_stride = 16, upper 8 bytes zeroed).
        let pa0 = 0x0000_0001_0020_0000u64;
        let step_2m = 2u64 << 20;
        let count_2m = 256usize;
        scratch.fill(0xAA);
        let base_pte = TuringPte {
            phys_addr: pa0,
            aperture,
            volatile,
            privileged,
            read_only,
            atomic_disable: false,
            kind,
        }
        .encode()
        .unwrap();
        let (allocs, written) = count_thread_allocs(|| {
            encode_turing_pte_run(&mut scratch, base_pte, count_2m, step_2m, 16)
        });
        assert_eq!(allocs, 0);
        assert_eq!(written, Some(count_2m * 16));
        for k in 0..count_2m {
            let expected = TuringPte {
                phys_addr: pa0 + (k as u64) * step_2m,
                aperture,
                volatile,
                privileged,
                read_only,
                atomic_disable: false,
                kind,
            }
            .encode()
            .unwrap();
            assert_eq!(&scratch[k * 16..k * 16 + 8], &expected.to_le_bytes());
            assert_eq!(&scratch[k * 16 + 8..k * 16 + 16], &[0u8; 8]);
        }

        // 4 KiB SPT run (entry_stride = 8).
        let pa4k = 0x0000_0002_3456_7000u64;
        let step_4k = 0x1000u64;
        let count_4k = 512usize;
        scratch.fill(0x55);
        let base_pte_4k = TuringPte {
            phys_addr: pa4k,
            aperture,
            volatile,
            privileged,
            read_only,
            atomic_disable: false,
            kind,
        }
        .encode()
        .unwrap();
        let (allocs4k, written4k) = count_thread_allocs(|| {
            encode_turing_pte_run(&mut scratch, base_pte_4k, count_4k, step_4k, 8)
        });
        assert_eq!(allocs4k, 0);
        assert_eq!(written4k, Some(count_4k * 8));
        for k in 0..count_4k {
            let expected = TuringPte {
                phys_addr: pa4k + (k as u64) * step_4k,
                aperture,
                volatile,
                privileged,
                read_only,
                atomic_disable: false,
                kind,
            }
            .encode()
            .unwrap();
            assert_eq!(&scratch[k * 8..k * 8 + 8], &expected.to_le_bytes());
        }
    }

    // Fail-closed validation checks.
    let valid_base = TuringPte {
        phys_addr: 0x1000,
        aperture: GpuMemAperture::Vram,
        volatile: false,
        privileged: false,
        read_only: false,
        atomic_disable: false,
        kind: 0,
    }
    .encode()
    .unwrap();
    assert_eq!(
        encode_turing_pte_run(&mut scratch, valid_base, 0, 0x1000, 8),
        Some(0)
    );
    assert_eq!(
        encode_turing_pte_run(&mut scratch, valid_base, 1, 0x1000, 12),
        None
    );
    assert_eq!(
        encode_turing_pte_run(&mut scratch, valid_base, 1, 0x1001, 8),
        None
    );
    assert_eq!(
        encode_turing_pte_run(&mut scratch, valid_base & !1, 1, 0x1000, 8),
        None
    );
    assert_eq!(
        encode_turing_pte_run(&mut scratch[..7], valid_base, 1, 0x1000, 8),
        None
    );
    // Overflow past 47-bit Turing PA limit (1 << 47).
    let near_limit = TuringPte {
        phys_addr: (1u64 << 47) - 0x1000,
        aperture: GpuMemAperture::Vram,
        volatile: false,
        privileged: false,
        read_only: false,
        atomic_disable: false,
        kind: 0xFE,
    }
    .encode()
    .unwrap();
    assert_eq!(
        encode_turing_pte_run(&mut scratch, near_limit, 1, 0x1000, 8),
        Some(8)
    );
    assert_eq!(
        encode_turing_pte_run(&mut scratch, near_limit, 2, 0x1000, 8),
        None
    );
}

#[test]
fn gsp_rpc_record_framing_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    let max_payload =
        GSP_MSG_MAX_PAGES_LIMIT * GSP_PAGE_BYTES - GSP_MSG_HDR_BYTES - GSP_RPC_HDR_BYTES;
    let mut tx_buf = vec![0xCCu8; GSP_MSG_MAX_PAGES_LIMIT * GSP_PAGE_BYTES];

    let body_sizes = [0usize, 1, 17, 64, 560, 3212, 8192, max_payload - 24];
    for (idx, &body_len) in body_sizes.iter().enumerate() {
        let prefix: Vec<u8> = (0..24u8)
            .map(|b| b.wrapping_mul(13).wrapping_add(idx as u8))
            .collect();
        let body: Vec<u8> = (0..body_len)
            .map(|i| ((i * 31 + idx * 7) & 0xFF) as u8)
            .collect();
        let expected = ref_encode_gsp_rpc_record(idx as u32 + 10, 0x4C, &prefix, &body);

        // Poison reusable buffer before encoding to prove header & padding tail are always zeroed.
        tx_buf.fill(0xEE);
        let (allocs, encoded_len) = count_thread_allocs(|| {
            encode_gsp_rpc_record(&mut tx_buf, idx as u32 + 10, 0x4C, &prefix, &body)
        });
        assert_eq!(
            allocs, 0,
            "reused tx_buf must allocate 0 times for body_len={body_len}"
        );
        assert_eq!(encoded_len, Some(expected.len()));
        assert_eq!(&tx_buf[..expected.len()], expected.as_slice());

        // Checksum over framed message with checksum field included folds to 0!
        assert_eq!(gsp_rpc_checksum(&tx_buf[..expected.len()]), 0);
    }

    // Fail-closed oversized record check (> 16 pages).
    let oversized = vec![0x11u8; max_payload + 1];
    assert_eq!(
        encode_gsp_rpc_record(&mut tx_buf, 1, 0x4C, &[], &oversized),
        None
    );
    assert_eq!(
        encode_gsp_rpc_record(
            &mut tx_buf,
            1,
            0x4C,
            &[1u8; 25],
            &oversized[..max_payload - 24]
        ),
        None
    );
}

#[test]
fn utf8_stream_and_json_escape_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    // Mixed ASCII, 2/3/4-byte UTF-8, invalid bytes, and empty chunks split across every byte boundary.
    let raw_stream: &[u8] = b"Hello \xC3\xA9 \xD0\x96 \xE4\xB8\xAD \xF0\x9F\x9A\x80 \xFF invalid \xC0\xAF \xE2\x9C\x93 \xF0\x9F\xA6\x80 end\xE4\xB8";
    for chunk_size in [1usize, 2, 3, 4, 7, 13, 64] {
        let mut ref_pending = Vec::new();
        let mut opt_pending = Vec::with_capacity(16);
        let mut disc_pending = Vec::with_capacity(16);
        let mut ref_out = String::with_capacity(256);
        let mut opt_out = String::with_capacity(256);

        let (allocs, ()) = count_thread_allocs(|| {
            for ch in raw_stream.chunks(chunk_size) {
                push_utf8_stream_into(&mut opt_pending, ch, &mut opt_out);
                push_utf8_stream_into(&mut opt_pending, &[], &mut opt_out);
                discard_utf8_stream(&mut disc_pending, ch);
                discard_utf8_stream(&mut disc_pending, &[]);
            }
        });
        assert_eq!(
            allocs, 0,
            "UTF-8 streaming into pre-sized buffers must allocate 0 times"
        );

        for ch in raw_stream.chunks(chunk_size) {
            ref_out.push_str(&ref_utf8_stream_push(&mut ref_pending, ch));
            ref_out.push_str(&ref_utf8_stream_push(&mut ref_pending, &[]));
        }
        assert_eq!(
            opt_out, ref_out,
            "decoded output mismatch for chunk_size={chunk_size}"
        );
        assert_eq!(
            opt_pending, ref_pending,
            "pending bytes mismatch for chunk_size={chunk_size}"
        );
        assert_eq!(
            disc_pending, ref_pending,
            "discard pending mismatch for chunk_size={chunk_size}"
        );
    }

    // JSON escaping parity across every control char, quotes, slashes, and Unicode.
    let mut all_ctrl = String::from("prefix\"quote\\slash\nline\rcr\ttab");
    for code in 0u8..=0x20 {
        all_ctrl.push(code as char);
    }
    all_ctrl.push_str("🚀日本語plain_text_suffix");
    let expected_json = ref_json_escape(&all_ctrl);
    let mut opt_json = String::with_capacity(expected_json.len() + 16);
    let (allocs, ()) = count_thread_allocs(|| {
        for _ in 0..1000 {
            opt_json.clear();
            push_json_escaped(&mut opt_json, &all_ctrl);
        }
    });
    assert_eq!(
        allocs, 0,
        "push_json_escaped into pre-sized String must allocate 0 times"
    );
    assert_eq!(opt_json, expected_json);
}

fn paired_abab(
    iters: usize,
    mut run_base: impl FnMut() -> f64,
    mut run_opt: impl FnMut() -> f64,
) -> (f64, f64) {
    let _ = iters;
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(4);
    let mut o = Vec::with_capacity(4);
    for pair in 0..4 {
        if pair % 2 == 0 {
            b.push(run_base());
            o.push(run_opt());
        } else {
            o.push(run_opt());
            b.push(run_base());
        }
    }
    b.sort_by(f64::total_cmp);
    o.sort_by(f64::total_cmp);
    ((b[1] + b[2]) * 0.5, (o[1] + o[2]) * 0.5)
}

#[test]
#[ignore]
fn bench_nvgpu_core_session_hotpaths() {
    // 1. Shared-card 86-copy dense LLM batch pushbuffer construction.
    let sem_va = 0x7295_0000_1234u64;
    let dense_86: Vec<(u64, u64, usize)> = (0..86u64)
        .map(|i| (0x10_0000_0000 + i * 768, 0x20_0000_0000 + i * 768, 4))
        .collect();
    let iters_pb = 2000usize;
    let (b_pb, o_pb) = paired_abab(
        iters_pb,
        || {
            let t0 = Instant::now();
            for step in 0..iters_pb as u32 {
                let subs = ref_shared_dma_batch_words(&dense_86, sem_va, step);
                std::hint::black_box(&subs);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pb as f64
        },
        || {
            let t0 = Instant::now();
            for step in 0..iters_pb as u32 {
                let last = stream_shared_dma_batch_zero_alloc(&dense_86, sem_va, step, |words| {
                    std::hint::black_box(words);
                });
                std::hint::black_box(last);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pb as f64
        },
    );
    let (base_pb_allocs, _) =
        count_thread_allocs(|| ref_shared_dma_batch_words(&dense_86, sem_va, 0));
    let (opt_pb_allocs, _) = count_thread_allocs(|| {
        stream_shared_dma_batch_zero_alloc(&dense_86, sem_va, 0, |w| {
            std::hint::black_box(w);
        })
    });
    println!(
        "[bench_c5b5] 86-copy shared DMA batch: base={b_pb:.2} us ({base_pb_allocs} allocs) -> opt={o_pb:.2} us ({opt_pb_allocs} allocs) | speedup={:.2}x",
        b_pb / o_pb
    );

    // 2. Turing MMU 512x4 KiB SPT PTE batch encoding.
    let iters_pte = 2000usize;
    let pa0 = 0x0000_0001_0000_0000u64;
    let base_pte = TuringPte {
        phys_addr: pa0,
        aperture: GpuMemAperture::Vram,
        volatile: false,
        privileged: false,
        read_only: false,
        atomic_disable: false,
        kind: 0,
    }
    .encode()
    .unwrap();
    let mut pte_scratch = [0u8; 4096];
    let (b_pte, o_pte) = paired_abab(
        iters_pte,
        || {
            let t0 = Instant::now();
            for _ in 0..iters_pte {
                let mut batch = vec![0u8; 512 * 8];
                for k in 0..512usize {
                    let pte = TuringPte {
                        phys_addr: pa0 + (k as u64) * 0x1000,
                        aperture: GpuMemAperture::Vram,
                        volatile: false,
                        privileged: false,
                        read_only: false,
                        atomic_disable: false,
                        kind: 0,
                    }
                    .encode()
                    .unwrap();
                    batch[k * 8..k * 8 + 8].copy_from_slice(&pte.to_le_bytes());
                }
                std::hint::black_box(&batch);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pte as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_pte {
                let n = encode_turing_pte_run(&mut pte_scratch, base_pte, 512, 0x1000, 8).unwrap();
                std::hint::black_box(&pte_scratch[..n]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_pte as f64
        },
    );
    println!(
        "[bench_pte] Turing 512x4KiB PTE batch: base={b_pte:.2} us (1 alloc, 4 KiB) -> opt={o_pte:.2} us (0 allocs) | speedup={:.2}x",
        b_pte / o_pte
    );

    // 3. GSP r570 RM_CONTROL (3212 B) TX record framing + checksum.
    let iters_rpc = 4000usize;
    let prefix = [0x2Au8; 24];
    let body = vec![0x55u8; 3212];
    let mut tx_buf = vec![0u8; 4096];
    let (b_rpc, o_rpc) = paired_abab(
        iters_rpc,
        || {
            let t0 = Instant::now();
            for seq in 0..iters_rpc as u32 {
                let msg = ref_encode_gsp_rpc_record(seq, 0x4C, &prefix, &body);
                std::hint::black_box(&msg);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_rpc as f64
        },
        || {
            let t0 = Instant::now();
            for seq in 0..iters_rpc as u32 {
                let n = encode_gsp_rpc_record(&mut tx_buf, seq, 0x4C, &prefix, &body).unwrap();
                std::hint::black_box(&tx_buf[..n]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_rpc as f64
        },
    );
    let (base_rpc_allocs, _) =
        count_thread_allocs(|| ref_encode_gsp_rpc_record(0, 0x4C, &prefix, &body));
    let (opt_rpc_allocs, _) =
        count_thread_allocs(|| encode_gsp_rpc_record(&mut tx_buf, 0, 0x4C, &prefix, &body));
    println!(
        "[bench_gsp_rpc] RM_CONTROL 3212B TX frame: base={b_rpc:.2} us ({base_rpc_allocs} allocs) -> opt={o_rpc:.2} us ({opt_rpc_allocs} allocs) | speedup={:.2}x",
        b_rpc / o_rpc
    );

    // 4. LLM 512-token UTF-8 streaming decode into piece buffer + JSON escaping.
    let token_chunks: Vec<&[u8]> = (0..512)
        .map(|i| match i % 8 {
            0 => b"The ".as_slice(),
            1 => b"bare-metal ".as_slice(),
            2 => b"RTX 2070 ".as_slice(),
            3 => b"engine ".as_slice(),
            4 => b"streams ".as_slice(),
            5 => "🚀 ".as_bytes(),
            6 => b"tokens ".as_slice(),
            _ => b"cleanly.\n".as_slice(),
        })
        .collect();
    let iters_tok = 500usize;
    let mut ref_pend = Vec::with_capacity(16);
    let mut opt_pend = Vec::with_capacity(16);
    let mut out_buf_ref = String::with_capacity(8192);
    let mut out_buf_opt = String::with_capacity(8192);
    let (b_tok, o_tok) = paired_abab(
        iters_tok,
        || {
            let t0 = Instant::now();
            for _ in 0..iters_tok {
                ref_pend.clear();
                out_buf_ref.clear();
                for &tb in &token_chunks {
                    let bytes = tb.to_vec(); // mirrors decode_token_bytes Vec alloc
                    let decoded = ref_utf8_stream_push(&mut ref_pend, &bytes);
                    out_buf_ref.push_str(&decoded);
                }
                std::hint::black_box(&out_buf_ref);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_tok as f64
        },
        || {
            let t0 = Instant::now();
            let mut decode_buf = Vec::with_capacity(64);
            for _ in 0..iters_tok {
                opt_pend.clear();
                out_buf_opt.clear();
                for &tb in &token_chunks {
                    decode_buf.clear();
                    decode_buf.extend_from_slice(tb);
                    push_utf8_stream_into(&mut opt_pend, &decode_buf, &mut out_buf_opt);
                }
                std::hint::black_box(&out_buf_opt);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_tok as f64
        },
    );
    let (base_tok_allocs, ()) = count_thread_allocs(|| {
        ref_pend.clear();
        out_buf_ref.clear();
        for &tb in &token_chunks {
            let bytes = tb.to_vec();
            let decoded = ref_utf8_stream_push(&mut ref_pend, &bytes);
            out_buf_ref.push_str(&decoded);
        }
    });
    let mut decode_buf = Vec::with_capacity(64);
    let (opt_tok_allocs, ()) = count_thread_allocs(|| {
        opt_pend.clear();
        out_buf_opt.clear();
        for &tb in &token_chunks {
            decode_buf.clear();
            decode_buf.extend_from_slice(tb);
            push_utf8_stream_into(&mut opt_pend, &decode_buf, &mut out_buf_opt);
        }
    });
    assert_eq!(out_buf_opt, out_buf_ref);
    println!(
        "[bench_llm_utf8] 512-tok UTF-8 stream: base={b_tok:.2} us ({base_tok_allocs} allocs) -> opt={o_tok:.2} us ({opt_tok_allocs} allocs) | speedup={:.2}x",
        b_tok / o_tok
    );

    // 5. XML tool JSON escaping (128 params).
    let sample_val = "mov rax, 42;\n\"echo \\\\path\\tvalue\"\nret\n";
    let iters_esc = 500usize;
    let mut json_out_ref = String::with_capacity(8192);
    let mut json_out_opt = String::with_capacity(8192);
    let (b_esc, o_esc) = paired_abab(
        iters_esc,
        || {
            let t0 = Instant::now();
            for _ in 0..iters_esc {
                json_out_ref.clear();
                for _ in 0..128 {
                    json_out_ref.push_str(&ref_json_escape(sample_val));
                }
                std::hint::black_box(&json_out_ref);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_esc as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_esc {
                json_out_opt.clear();
                for _ in 0..128 {
                    push_json_escaped(&mut json_out_opt, sample_val);
                }
                std::hint::black_box(&json_out_opt);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_esc as f64
        },
    );
    assert_eq!(json_out_opt, json_out_ref);
    println!(
        "[bench_json_esc] 128-param tool JSON escape: base={b_esc:.2} us (128 allocs) -> opt={o_esc:.2} us (0 allocs) | speedup={:.2}x",
        b_esc / o_esc
    );
}
