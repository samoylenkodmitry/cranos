use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::nvgpu_host_hotpath::{
    CardVaSummary, NvGpuDiagSnapshot, PteDiagKind, QmdProfKernel, Qwen4DrafterProf,
    Qwen4ProfSnapshot, Qwen4StatusSnapshot, UiBenchSnapshot, VsyncStatusSnapshot,
    encode_gsp_registry_table_into, push_fifo_engine_entry_into, select_top_missed_experts_by_freq,
    write_card_va_summary_into, write_dense_llm_status_line_into, write_nvgpu_diag_into,
    write_nvgpu_summary_idle_into, write_nvgpu_summary_ready_into, write_pte_diag_into,
    write_qmd_prof_json_into, write_qwen4_prof_line_into, write_qwen4_status_line_into,
    write_ui_bench_json_into, write_vsync_status_json_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOCS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let count = THREAD_ALLOCS.with(|n| n.get());
    (count, res)
}

fn ref_encode_gsp_registry_table(kvs: &[(&str, u32)]) -> Vec<u8> {
    let hdr_sz = 8usize;
    let ent_sz = 16usize * kvs.len();
    let mut names = Vec::new();
    let mut entries = Vec::with_capacity(ent_sz);
    for &(k, v) in kvs {
        let name_off = (hdr_sz + ent_sz + names.len()) as u32;
        let mut e = [0u8; 16];
        e[0..4].copy_from_slice(&name_off.to_le_bytes());
        e[4] = 1;
        e[8..12].copy_from_slice(&v.to_le_bytes());
        e[12..16].copy_from_slice(&4u32.to_le_bytes());
        entries.extend_from_slice(&e);
        names.extend_from_slice(k.as_bytes());
        names.push(0);
    }
    let total = hdr_sz + entries.len() + names.len();
    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(&(total as u32).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u32).to_le_bytes());
    buf.extend_from_slice(&entries);
    buf.extend_from_slice(&names);
    buf
}

fn ref_qmd_prof_json(
    enabled: bool,
    active: bool,
    batches: u64,
    tokens: u64,
    kernels: &[QmdProfKernel<'_>],
) -> String {
    if !active {
        return format!(
            "{{\"ok\":true,\"enabled\":{enabled},\"active\":false,\"batches\":0,\"tokens\":0,\"total_us\":0,\"kernels\":[]}}\n"
        );
    }
    let mut rows = kernels.to_vec();
    rows.sort_by_key(|r| core::cmp::Reverse(r.total_ns));
    let total_ns: u64 = rows.iter().map(|r| r.total_ns).sum();
    let mut out = format!(
        "{{\"ok\":true,\"enabled\":{},\"active\":true,\"batches\":{},\"tokens\":{},\"total_us\":{},\"kernels\":[",
        enabled,
        batches,
        tokens,
        total_ns / 1000
    );
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let c = r.calls.max(1);
        let pct_x10 = if total_ns > 0 {
            (u128::from(r.total_ns) * 1000 / u128::from(total_ns)) as u64
        } else {
            0
        };
        let avg_x10 = (u128::from(r.total_ns) / (u128::from(c) * 100)) as u64;
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"calls\":{},\"total_us\":{},\"avg_us\":{}.{},\"pct\":{}.{}}}",
            r.name,
            r.calls,
            r.total_ns / 1000,
            avg_x10 / 10,
            avg_x10 % 10,
            pct_x10 / 10,
            pct_x10 % 10
        ));
    }
    out.push_str("]}\n");
    out
}

fn ref_vsync_json(snap: Option<&VsyncStatusSnapshot<'_>>, presents: u64, deferred: u64) -> String {
    match snap {
        None => format!(
            "{{\"ok\":false,\"hw_head\":false,\"source\":\"none\",\"presents\":{presents},\"vsync_deferred\":{deferred}}}\n"
        ),
        Some(s) => format!(
            "{{\"ok\":true,\"hw_head\":true,\"source\":\"{}\",\"head\":{},\"vline_a\":{},\"hline_a\":{},\"vline_b\":{},\"hline_b\":{},\"moving\":{},\"vtotal\":{},\"vblanks\":{},\"vblanke\":{},\"pixel_clock_hz\":{},\"in_vblank\":{},\"presents\":{},\"vsync_deferred\":{}}}\n",
            s.source,
            s.head,
            s.vline_a,
            s.hline_a,
            s.vline_b,
            s.hline_b,
            s.moving,
            s.vtotal,
            s.vblanks,
            s.vblanke,
            s.pixel_clock_hz,
            s.in_vblank,
            presents,
            deferred,
        ),
    }
}

fn ref_ui_bench_json(s: &UiBenchSnapshot<'_>) -> String {
    format!(
        "{{\"ok\":true,\"mode\":\"{}\",\"gpu_attached\":{},\"avx2\":{},\"width\":{},\"height\":{},\"bytes\":{},\"scalar_us\":{},\"scalar_mbs\":{},\"avx2_us\":{},\"avx2_mbs\":{},\"speedup_avx2\":{}.{},\"gpu_dma_us\":{},\"gpu_dma_mbs\":{},\"speedup_dma\":{}.{},\"aurora_us\":{},\"aurora_fps\":{},\"aurora_gbs\":{}.{},\"last_us\":{},\"avg_us\":{},\"gpu_blits\":{},\"cpu_blits\":{}}}\n",
        s.mode,
        s.gpu_attached,
        s.avx2,
        s.width,
        s.height,
        s.bytes,
        s.scalar_us,
        s.scalar_mbs,
        s.avx2_us,
        s.avx2_mbs,
        s.speedup_avx2_x10 / 10,
        s.speedup_avx2_x10 % 10,
        s.gpu_dma_us,
        s.gpu_dma_mbs,
        s.speedup_dma_x10 / 10,
        s.speedup_dma_x10 % 10,
        s.aurora_us,
        s.aurora_fps,
        s.aurora_gbs_x10 / 10,
        s.aurora_gbs_x10 % 10,
        s.last_us,
        s.avg_us,
        s.gpu_blits,
        s.cpu_blits,
    )
}

fn ref_qwen4_prof_line(s: &Qwen4ProfSnapshot) -> String {
    let df_str = match s.drafter {
        Qwen4DrafterProf::None => String::new(),
        Qwen4DrafterProf::DFlash2 {
            is_q4,
            inj_us,
            dft_us,
            calls,
        } => format!(
            " df2[{} inj={}us dft={}us/c calls={}]",
            if is_q4 { "Q4" } else { "Q8" },
            inj_us,
            dft_us,
            calls
        ),
        Qwen4DrafterProf::Mtp {
            k,
            obs_us,
            dft_us,
            calls,
        } => format!(" mtp[k={k} obs={obs_us}us dft={dft_us}us/c calls={calls}]"),
    };
    format!(
        "dense={} cache={}/{} ({}.{}% hit, prom={}, inflight={}, allgpu={}% | {} slots {}MiB) us/tok[emb={} dma={} pre={} cpu={} wait={} tail={} cmt={}] b={} rb={} sparse={}{}",
        if s.dense_q4 { "Q4_0" } else { "Q8_0" },
        s.hits,
        s.hits + s.misses,
        s.hit_x10 / 10,
        s.hit_x10 % 10,
        s.promotions,
        s.inflight_misses,
        s.all_gpu_pct,
        s.total_slots,
        s.total_mib,
        s.emb_us,
        s.dma_us,
        s.pre_us,
        s.cpu_us,
        s.wait_us,
        s.tail_us,
        s.commit_us,
        s.batches,
        s.rebuilds,
        s.sparse_tokens,
        df_str,
    )
}

fn ref_qwen4_status_line(s: &Qwen4StatusSnapshot) -> String {
    let df_tag = match s.dflash2 {
        Some((is_q4, vram_mib)) => {
            format!(
                ", dflash2={}/{}MiB",
                if is_q4 { "Q4_0" } else { "Q8_0" },
                vram_mib
            )
        }
        None => String::new(),
    };
    format!(
        "active hybrid qwen4exp ({}L, dense={}, {} cached exp slots [{}MiB, {}.{}% hit]{}, ctx={}, {}MiB VRAM, upload={}ms)",
        s.n_layers,
        if s.dense_q4 { "Q4_0" } else { "Q8_0" },
        s.total_slots,
        s.total_mib,
        s.hit_x10 / 10,
        s.hit_x10 % 10,
        df_tag,
        s.max_seq_len,
        s.vram_used_mib,
        s.upload_ms,
    )
}

fn build_fixture_kernels() -> Vec<QmdProfKernel<'static>> {
    const NAMES: [&str; 32] = [
        "q4_rmsnorm_q8",
        "q4_qkv_imma",
        "q4_qk_rope_kv",
        "q4_gdn_conv_silu",
        "q4_gdn_step",
        "q4_o_proj",
        "q4_router_topk",
        "q4_moe_gate_up_q4k",
        "q4_moe_down_q4k",
        "q4_shexp_gate_up",
        "q4_shexp_down",
        "q4_res_add",
        "q4_idx_q",
        "q4_idx_score",
        "q4_idx_topk",
        "q4_qsa_attn",
        "q4_qsa_sk_part",
        "q4_qsa_sk_red",
        "q4_ple_conv_add",
        "q4_final_norm",
        "q4_lm_head",
        "q4_argmax",
        "df2_fc_proj",
        "df2_attn_qkv",
        "df2_attn_conv",
        "df2_rope_ring",
        "df2_sdpa",
        "df2_ffn_gu",
        "df2_ffn_down",
        "df2_lm_topk",
        "q4_commit_conv",
        "q4_commit_ssm",
    ];
    NAMES
        .iter()
        .enumerate()
        .map(|(i, &name)| QmdProfKernel {
            name,
            calls: 40 + (i as u64 * 13),
            total_ns: 120_000 + ((i as u64 * 7919) % 2_400_000),
        })
        .collect()
}

#[test]
fn parity_zero_alloc_and_500_adversarial_probes() {
    // Canary: verify CountingAlloc genuinely detects heap allocations on this thread.
    let (canary_allocs, canary_s) = count_thread_allocs(|| {
        let mut v = Vec::with_capacity(64);
        v.push(7u8);
        format!("nvgpu-canary-{}", v.len())
    });
    assert!(canary_allocs >= 2 && canary_s == "nvgpu-canary-1");

    let mut out = String::with_capacity(8192);

    // 1. GSP registry table exact binary parity.
    let kvs = [
        ("RMSecBusResetEnable", 1u32),
        ("RMForcePcieConfigSave", 1),
        ("RMDevidCheckIgnore", 1),
    ];
    let mut stack_reg = [0u8; 256];
    let written = encode_gsp_registry_table_into(&kvs, &mut stack_reg).expect("encode reg");
    assert_eq!(
        &stack_reg[..written],
        ref_encode_gsp_registry_table(&kvs).as_slice()
    );
    // Too-small buffer must fail closed cleanly.
    assert_eq!(
        encode_gsp_registry_table_into(&kvs, &mut stack_reg[..written - 1]),
        None
    );

    // 2. Driver summary, diag, card VA summary, FIFO engine list, PTE diag parity.
    write_nvgpu_summary_ready_into(&mut out, "GeForce RTX 2070 Mobile", 8192, 64);
    assert_eq!(
        out,
        "GeForce RTX 2070 Mobile ready (8192 MiB GDDR6, 64C, GSP 570.144)"
    );
    write_nvgpu_summary_ready_into(&mut out, "TU106M", 0, -5);
    assert_eq!(out, "TU106M ready (0 MiB GDDR6, -5C, GSP 570.144)");
    write_nvgpu_summary_idle_into(&mut out, 0x01, 0x00, 0);
    assert_eq!(out, "TU106M 01:00.0 detected (idle, POST /gpu/init)");
    write_nvgpu_summary_idle_into(&mut out, 0xab, 0x1f, 7);
    assert_eq!(out, "TU106M ab:1f.7 detected (idle, POST /gpu/init)");

    let diag = NvGpuDiagSnapshot {
        riscv_active: true,
        gsp_cpuctl: 0x0010_0040,
        gsp_mb0: 0xdead_beef,
        gsp_mb1: 0,
        sec2_mb0: 0x1234,
        wpr2_lo: 0x01fb_0000,
        wpr2_hi: 0x01ff_ffff,
        meta_verified: 0x5a5a_a5a5_0000_0001,
        cmdq_wptr: 14,
        cmdq_rptr: 14,
        msgq_wptr: 9,
        msgq_rptr: 8,
        msgq_entry_off: 0x1000,
        loginit_pp: 128,
        logintr_pp: 0,
        logrm_pp: 4096,
        seq_count: 3,
    };
    write_nvgpu_diag_into(&mut out, &diag);
    assert_eq!(
        out,
        format!(
            "riscv={} gsp_cpuctl={:#x} gsp_mb0={:#x} gsp_mb1={:#x} sec2_mb0={:#x} wpr2={:#x}..{:#x} meta_ver={:#x} cmdq={}/{} msgq={}/{} entryOff={:#x} logs=({},{},{}) seq={}",
            diag.riscv_active,
            diag.gsp_cpuctl,
            diag.gsp_mb0,
            diag.gsp_mb1,
            diag.sec2_mb0,
            diag.wpr2_lo,
            diag.wpr2_hi,
            diag.meta_verified,
            diag.cmdq_wptr,
            diag.cmdq_rptr,
            diag.msgq_wptr,
            diag.msgq_rptr,
            diag.msgq_entry_off,
            diag.loginit_pp,
            diag.logintr_pp,
            diag.logrm_pp,
            diag.seq_count,
        )
    );

    let card_va = CardVaSummary {
        open_va: 0x1000_0000,
        local_va: 0x2000_0000,
        code_va: 0x3000_0000,
        code_cur: 0x4500,
        stage_va: 0x4000_0000,
        win_va: 0x8000_0000,
        vram_count: 14,
        sys_count: 6,
    };
    write_card_va_summary_into(&mut out, &card_va);
    assert_eq!(
        out,
        "open=0x10000000 lmem=0x20000000 code=0x30000000+0x4500 stage=0x40000000 win=0x80000000 vram=14 sys=6"
    );

    out.clear();
    push_fifo_engine_entry_into(&mut out, 1, 0);
    push_fifo_engine_entry_into(&mut out, 9, 2);
    push_fifo_engine_entry_into(&mut out, 10, 3);
    assert_eq!(out, "1:r0 9:r2 10:r3");

    for (va, kind, expected) in [
        (0x1000u64, PteDiagKind::Shared, "0x1000:shared"),
        (0x2000, PteDiagKind::MissingL0(0), "0x2000:L0=0x0"),
        (0x3000, PteDiagKind::MissingL1(0xaa), "0x3000:L1=0xaa"),
        (0x4000, PteDiagKind::MissingL2(0xbb), "0x4000:L2=0xbb"),
        (
            0x20_0000,
            PteDiagKind::Leaf2M(0x1234_5678),
            "0x200000:2M=0x12345678",
        ),
        (
            0x5000,
            PteDiagKind::MissingL3(0x11, 0x22),
            "0x5000:L3=(0x11,0x22)",
        ),
        (
            0x6000,
            PteDiagKind::Leaf4K(0x9abc_def1),
            "0x6000:4K=0x9abcdef1",
        ),
    ] {
        write_pte_diag_into(&mut out, va, kind);
        assert_eq!(out, expected);
    }

    // 3. VSync & UI bench JSON exact parity.
    let vsync = VsyncStatusSnapshot {
        source: "nvgpu",
        head: 0,
        vline_a: 420,
        hline_a: 112,
        vline_b: 580,
        hline_b: 904,
        moving: true,
        vtotal: 1125,
        vblanks: 1080,
        vblanke: 1125,
        pixel_clock_hz: 148_500_000,
        in_vblank: false,
    };
    write_vsync_status_json_into(&mut out, None, 120, 4);
    assert_eq!(out, ref_vsync_json(None, 120, 4));
    write_vsync_status_json_into(&mut out, Some(&vsync), 120, 4);
    assert_eq!(out, ref_vsync_json(Some(&vsync), 120, 4));

    let ui_bench = UiBenchSnapshot {
        mode: "gpu-dma",
        gpu_attached: true,
        avx2: true,
        width: 1920,
        height: 1080,
        bytes: 1920 * 1080 * 4,
        scalar_us: 8200,
        scalar_mbs: 1011,
        avx2_us: 1450,
        avx2_mbs: 5720,
        speedup_avx2_x10: 56,
        gpu_dma_us: 690,
        gpu_dma_mbs: 12020,
        speedup_dma_x10: 118,
        aurora_us: 410,
        aurora_fps: 2439,
        aurora_gbs_x10: 202,
        last_us: 710,
        avg_us: 705,
        gpu_blits: 14_200,
        cpu_blits: 12,
    };
    write_ui_bench_json_into(&mut out, &ui_bench);
    assert_eq!(out, ref_ui_bench_json(&ui_bench));

    // 4. QMD profiler JSON, Qwen4 prof/status lines, dense LLM status, missed-expert selector parity.
    let kernels = build_fixture_kernels();
    write_qmd_prof_json_into(&mut out, true, false, 0, 0, &[]);
    assert_eq!(out, ref_qmd_prof_json(true, false, 0, 0, &[]));
    write_qmd_prof_json_into(&mut out, true, true, 18, 122, &kernels);
    assert_eq!(out, ref_qmd_prof_json(true, true, 18, 122, &kernels));

    for drafter in [
        Qwen4DrafterProf::None,
        Qwen4DrafterProf::DFlash2 {
            is_q4: true,
            inj_us: 410,
            dft_us: 2850,
            calls: 42,
        },
        Qwen4DrafterProf::Mtp {
            k: 3,
            obs_us: 190,
            dft_us: 950,
            calls: 19,
        },
    ] {
        let prof = Qwen4ProfSnapshot {
            dense_q4: true,
            hits: 512,
            misses: 248,
            hit_x10: 673,
            promotions: 88,
            inflight_misses: 3,
            all_gpu_pct: 42,
            total_slots: 1840,
            total_mib: 5210,
            emb_us: 11,
            dma_us: 320,
            pre_us: 1980,
            cpu_us: 2140,
            wait_us: 4,
            tail_us: 52,
            commit_us: 98,
            batches: 18,
            rebuilds: 2,
            sparse_tokens: 0,
            drafter,
        };
        write_qwen4_prof_line_into(&mut out, &prof);
        assert_eq!(out, ref_qwen4_prof_line(&prof));
    }

    for df2 in [None, Some((true, 412u64)), Some((false, 780u64))] {
        let st = Qwen4StatusSnapshot {
            n_layers: 40,
            dense_q4: df2.is_some(),
            total_slots: 1840,
            total_mib: 5210,
            hit_x10: 673,
            dflash2: df2,
            max_seq_len: 8192,
            vram_used_mib: 6912,
            upload_ms: 1420,
        };
        write_qwen4_status_line_into(&mut out, &st);
        assert_eq!(out, ref_qwen4_status_line(&st));
    }

    write_dense_llm_status_line_into(&mut out, 36, 2650, 412);
    assert_eq!(out, "active (36L, 2650MiB VRAM, upload=412ms)");

    let mut freq = [0u16; 256];
    for (i, slot) in freq.iter_mut().enumerate() {
        *slot = ((i * 37 + 11) % 97) as u16;
    }
    let miss_eids = [5usize, 12, 99, 200, 14, 7, 128, 255, 3, 44, 88, 19];
    let mut order = [0usize; 64];
    let n_cand = select_top_missed_experts_by_freq(&miss_eids, &freq, 4, &mut order);
    assert_eq!(n_cand, miss_eids.len());
    let mut ref_order = [0usize; 64];
    ref_order[..n_cand].copy_from_slice(&miss_eids);
    for i in 0..4 {
        let mut best = i;
        let mut bf = freq[ref_order[i]];
        for j in (i + 1)..n_cand {
            let fj = freq[ref_order[j]];
            if fj > bf {
                bf = fj;
                best = j;
            }
        }
        ref_order.swap(i, best);
    }
    assert_eq!(&order[..n_cand], &ref_order[..n_cand]);

    // 5. 550 adversarial/corner-case probes (extreme u64/i32, weird names, OOB expert IDs, empty/max).
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut probe = String::with_capacity(128);
    let mut probes_done = 0usize;
    let mut adv_order = [0usize; 64];
    for round in 0..550usize {
        probe.clear();
        if round % 5 == 0 {
            probe.push_str("TU106M\"\\\n\r\t\x00\x1f😀");
        } else {
            for _ in 0..(round % 48) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                probe.push((rng % 128) as u8 as char);
            }
        }
        write_nvgpu_summary_ready_into(
            &mut out,
            &probe,
            if round % 3 == 0 {
                u64::MAX
            } else {
                round as u64
            },
            if round % 2 == 0 { i32::MIN } else { i32::MAX },
        );
        assert!(out.ends_with("C, GSP 570.144)"));

        let v = VsyncStatusSnapshot {
            source: &probe,
            head: u32::MAX,
            vline_a: 0,
            hline_a: u32::MAX,
            vline_b: round as u32,
            hline_b: 0,
            moving: round % 2 == 0,
            vtotal: 0,
            vblanks: u32::MAX,
            vblanke: 0,
            pixel_clock_hz: u64::MAX,
            in_vblank: round % 3 == 0,
        };
        write_vsync_status_json_into(&mut out, Some(&v), u64::MAX, 0);
        assert!(!out[..out.len() - 1].bytes().any(|b| b < 0x20));

        let krow = [QmdProfKernel {
            name: &probe,
            calls: if round % 2 == 0 { 0 } else { u64::MAX },
            total_ns: if round % 4 == 0 {
                0
            } else {
                round as u64 * 123_456
            },
        }];
        write_qmd_prof_json_into(&mut out, true, true, round as u64, 0, &krow);
        assert!(!out[..out.len() - 1].bytes().any(|b| b < 0x20));

        // Adversarial OOB expert IDs (> layer_freq.len()) and >64 candidates must never panic.
        let mut oob_miss = [0usize; 70];
        for (idx, slot) in oob_miss.iter_mut().enumerate() {
            *slot = idx.wrapping_mul(17) + round;
        }
        let got_n = select_top_missed_experts_by_freq(&oob_miss, &freq, 8, &mut adv_order);
        assert_eq!(got_n, 64);

        let mut tiny = [0u8; 64];
        let _ = encode_gsp_registry_table_into(&[(&probe, round as u32)], &mut tiny);
        probes_done += 1;
    }
    assert!(probes_done >= 550);

    // 6. Strict (0, 0, 0) zero-allocation proof over 10,000 steady-state operations!
    let mut buf = String::with_capacity(8192);
    let mut reg_buf = [0u8; 256];
    let prof_snap = Qwen4ProfSnapshot {
        dense_q4: true,
        hits: 512,
        misses: 248,
        hit_x10: 673,
        promotions: 88,
        inflight_misses: 3,
        all_gpu_pct: 42,
        total_slots: 1840,
        total_mib: 5210,
        emb_us: 11,
        dma_us: 320,
        pre_us: 1980,
        cpu_us: 2140,
        wait_us: 4,
        tail_us: 52,
        commit_us: 98,
        batches: 18,
        rebuilds: 2,
        sparse_tokens: 0,
        drafter: Qwen4DrafterProf::DFlash2 {
            is_q4: true,
            inj_us: 410,
            dft_us: 2850,
            calls: 42,
        },
    };
    let status_snap = Qwen4StatusSnapshot {
        n_layers: 40,
        dense_q4: true,
        total_slots: 1840,
        total_mib: 5210,
        hit_x10: 673,
        dflash2: Some((true, 412)),
        max_seq_len: 8192,
        vram_used_mib: 6912,
        upload_ms: 1420,
    };

    let (allocs_driver_exec, acc1) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            acc += encode_gsp_registry_table_into(&kvs, &mut reg_buf).unwrap_or(0);
            write_nvgpu_summary_ready_into(&mut buf, "RTX 2070", 8192, 62);
            acc += buf.len();
            write_nvgpu_diag_into(&mut buf, &diag);
            acc += buf.len();
            write_card_va_summary_into(&mut buf, &card_va);
            acc += buf.len();
            buf.clear();
            push_fifo_engine_entry_into(&mut buf, 1, 0);
            push_fifo_engine_entry_into(&mut buf, 9, 2);
            acc += buf.len();
            write_pte_diag_into(&mut buf, 0x1000 + i, PteDiagKind::Leaf4K(0x9abc));
            acc += buf.len();
        }
        acc
    });

    let (allocs_ui_qmd, acc2) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            write_vsync_status_json_into(&mut buf, Some(&vsync), i, 0);
            acc += buf.len();
            write_ui_bench_json_into(&mut buf, &ui_bench);
            acc += buf.len();
            write_qmd_prof_json_into(&mut buf, true, true, 18, i, &kernels);
            acc += buf.len();
        }
        acc
    });

    let (allocs_llm_cache, acc3) = count_thread_allocs(|| {
        let mut acc = 0usize;
        let mut ord = [0usize; 64];
        for _ in 0..10_000 {
            write_qwen4_prof_line_into(&mut buf, &prof_snap);
            acc += buf.len();
            write_qwen4_status_line_into(&mut buf, &status_snap);
            acc += buf.len();
            write_dense_llm_status_line_into(&mut buf, 36, 2650, 412);
            acc += buf.len();
            let n = select_top_missed_experts_by_freq(&miss_eids, &freq, 4, &mut ord);
            acc += ord[0] + n;
        }
        acc
    });

    assert_eq!(
        (allocs_driver_exec, allocs_ui_qmd, allocs_llm_cache),
        (0, 0, 0),
        "10,000 steady-state nvgpu host ops must perform (0, 0, 0) allocations"
    );
    assert!(acc1 > 0 && acc2 > 0 && acc3 > 0);
}

#[test]
fn bench_nvgpu_host_hotpaths_abab() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };

    let kvs = [
        ("RMSecBusResetEnable", 1u32),
        ("RMForcePcieConfigSave", 1),
        ("RMDevidCheckIgnore", 1),
    ];
    let kernels = build_fixture_kernels();
    let diag = NvGpuDiagSnapshot {
        riscv_active: true,
        gsp_cpuctl: 0x0010_0040,
        gsp_mb0: 0xdead_beef,
        gsp_mb1: 0,
        sec2_mb0: 0x1234,
        wpr2_lo: 0x01fb_0000,
        wpr2_hi: 0x01ff_ffff,
        meta_verified: 0x5a5a_a5a5_0000_0001,
        cmdq_wptr: 14,
        cmdq_rptr: 14,
        msgq_wptr: 9,
        msgq_rptr: 8,
        msgq_entry_off: 0x1000,
        loginit_pp: 128,
        logintr_pp: 0,
        logrm_pp: 4096,
        seq_count: 3,
    };
    let card_va = CardVaSummary {
        open_va: 0x1000_0000,
        local_va: 0x2000_0000,
        code_va: 0x3000_0000,
        code_cur: 0x4500,
        stage_va: 0x4000_0000,
        win_va: 0x8000_0000,
        vram_count: 14,
        sys_count: 6,
    };
    let vsync = VsyncStatusSnapshot {
        source: "nvgpu",
        head: 0,
        vline_a: 420,
        hline_a: 112,
        vline_b: 580,
        hline_b: 904,
        moving: true,
        vtotal: 1125,
        vblanks: 1080,
        vblanke: 1125,
        pixel_clock_hz: 148_500_000,
        in_vblank: false,
    };
    let ui_bench = UiBenchSnapshot {
        mode: "gpu-dma",
        gpu_attached: true,
        avx2: true,
        width: 1920,
        height: 1080,
        bytes: 1920 * 1080 * 4,
        scalar_us: 8200,
        scalar_mbs: 1011,
        avx2_us: 1450,
        avx2_mbs: 5720,
        speedup_avx2_x10: 56,
        gpu_dma_us: 690,
        gpu_dma_mbs: 12020,
        speedup_dma_x10: 118,
        aurora_us: 410,
        aurora_fps: 2439,
        aurora_gbs_x10: 202,
        last_us: 710,
        avg_us: 705,
        gpu_blits: 14_200,
        cpu_blits: 12,
    };
    let prof_snap = Qwen4ProfSnapshot {
        dense_q4: true,
        hits: 512,
        misses: 248,
        hit_x10: 673,
        promotions: 88,
        inflight_misses: 3,
        all_gpu_pct: 42,
        total_slots: 1840,
        total_mib: 5210,
        emb_us: 11,
        dma_us: 320,
        pre_us: 1980,
        cpu_us: 2140,
        wait_us: 4,
        tail_us: 52,
        commit_us: 98,
        batches: 18,
        rebuilds: 2,
        sparse_tokens: 0,
        drafter: Qwen4DrafterProf::DFlash2 {
            is_q4: true,
            inj_us: 410,
            dft_us: 2850,
            calls: 42,
        },
    };
    let status_snap = Qwen4StatusSnapshot {
        n_layers: 40,
        dense_q4: true,
        total_slots: 1840,
        total_mib: 5210,
        hit_x10: 673,
        dflash2: Some((true, 412)),
        max_seq_len: 8192,
        vram_used_mib: 6912,
        upload_ms: 1420,
    };

    fn abab<F1, F2>(name: &str, iters: usize, base: F1, opt: F2)
    where
        F1: Fn(usize) -> (f64, usize),
        F2: Fn(usize) -> (f64, usize),
    {
        let (a1, alloc_a) = base(iters);
        let (b1, alloc_b) = opt(iters);
        let (a2, _) = base(iters);
        let (b2, _) = opt(iters);
        let a_avg = 0.5 * (a1 + a2);
        let b_avg = 0.5 * (b1 + b2);
        let speedup = a_avg / b_avg.max(1e-9);
        println!(
            "{name}: baseline={a_avg:.3} us ({alloc_a} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_avg:.3} us ({alloc_b} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
    }

    // 1. QMD 32-kernel profiler JSON streaming + index sort.
    abab(
        "nvgpu_qwen4_qmd_prof_32kernels",
        100 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let body = || ref_qmd_prof_json(true, true, 18, 122 + i as u64, &kernels).len();
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut out = String::with_capacity(4096);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    write_qmd_prof_json_into(&mut out, true, true, 18, 122 + i as u64, &kernels);
                    out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 2. VSync + UI Bench JSON streaming (`nvgpu_ui.rs`).
    abab(
        "nvgpu_ui_vsync_and_bench_json",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let presents = black_box(120 + i as u64);
                let body = || {
                    ref_vsync_json(Some(&vsync), presents, 4).len()
                        + ref_ui_bench_json(&ui_bench).len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut out = String::with_capacity(1024);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let presents = black_box(120 + i as u64);
                let mut body = || {
                    write_vsync_status_json_into(&mut out, Some(&vsync), presents, 4);
                    let l1 = out.len();
                    write_ui_bench_json_into(&mut out, &ui_bench);
                    l1 + out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 3. Qwen4 prof + status + dense LLM status lines (`nvgpu_qwen4.rs` + `nvgpu_llm.rs`).
    abab(
        "nvgpu_llm_prof_and_status_lines",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut p = prof_snap;
                p.hits = black_box(512 + i as u64);
                let body = || {
                    ref_qwen4_prof_line(&p).len()
                        + ref_qwen4_status_line(&status_snap).len()
                        + format!("active ({}L, {}MiB VRAM, upload={}ms)", 36, 2650, 412 + i).len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut out = String::with_capacity(512);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut p = prof_snap;
                p.hits = black_box(512 + i as u64);
                let mut body = || {
                    write_qwen4_prof_line_into(&mut out, &p);
                    let l1 = out.len();
                    write_qwen4_status_line_into(&mut out, &status_snap);
                    let l2 = out.len();
                    write_dense_llm_status_line_into(&mut out, 36, 2650, 412 + i as u64);
                    l1 + l2 + out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 4. GSP registry table encode + driver diag + card VA + 16-entry FIFO table (`nvgpu` + `nvgpu_card` + `nvgpu_exec`).
    abab(
        "nvgpu_driver_gsp_reg_diag_fifo",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let seq = black_box(3 + i as u32);
                let body = || {
                    let reg = ref_encode_gsp_registry_table(&kvs);
                    let d = format!(
                        "riscv={} gsp_cpuctl={:#x} gsp_mb0={:#x} gsp_mb1={:#x} sec2_mb0={:#x} wpr2={:#x}..{:#x} meta_ver={:#x} cmdq={}/{} msgq={}/{} entryOff={:#x} logs=({},{},{}) seq={}",
                        diag.riscv_active,
                        diag.gsp_cpuctl,
                        diag.gsp_mb0,
                        diag.gsp_mb1,
                        diag.sec2_mb0,
                        diag.wpr2_lo,
                        diag.wpr2_hi,
                        diag.meta_verified,
                        diag.cmdq_wptr,
                        diag.cmdq_rptr,
                        diag.msgq_wptr,
                        diag.msgq_rptr,
                        diag.msgq_entry_off,
                        diag.loginit_pp,
                        diag.logintr_pp,
                        diag.logrm_pp,
                        seq,
                    );
                    let cva = format!(
                        "open={:#x} lmem={:#x} code={:#x}+{:#x} stage={:#x} win={:#x} vram={} sys={}",
                        card_va.open_va,
                        card_va.local_va,
                        card_va.code_va,
                        card_va.code_cur,
                        card_va.stage_va,
                        card_va.win_va,
                        card_va.vram_count,
                        card_va.sys_count,
                    );
                    let mut di = String::new();
                    for e in 0..16u32 {
                        if !di.is_empty() {
                            di.push(' ');
                        }
                        di.push_str(&format!("{}:r{}", e + 1, e % 4));
                    }
                    reg.len() + d.len() + cva.len() + di.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut reg_buf = [0u8; 256];
            let mut out = String::with_capacity(512);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut dg = diag;
                dg.seq_count = black_box(3 + i as u32);
                let mut body = || {
                    let rlen = encode_gsp_registry_table_into(&kvs, &mut reg_buf).unwrap_or(0);
                    write_nvgpu_diag_into(&mut out, &dg);
                    let l1 = out.len();
                    write_card_va_summary_into(&mut out, &card_va);
                    let l2 = out.len();
                    out.clear();
                    for e in 0..16u32 {
                        push_fifo_engine_entry_into(&mut out, e + 1, e % 4);
                    }
                    rlen + l1 + l2 + out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );
}
