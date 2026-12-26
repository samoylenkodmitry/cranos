use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_runtime::vram_layout::{
    DenseQmdPatchArgs, DenseTailPatchKind, compact_strided_pixels_in_place,
    copy_strided_pixels_into, pack_rgb_tint, plan_dense_qmd_patches,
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

fn fill_pattern(buf: &mut [u32], width: usize, height: usize, stride_px: usize) {
    for y in 0..height {
        for x in 0..stride_px {
            let v = if x < width {
                ((y as u32) << 16) ^ (x as u32).wrapping_mul(0x9E37_79B1) ^ 0xFF00_0000
            } else {
                0xDEAD_BEEF
            };
            buf[y * stride_px + x] = v;
        }
    }
}

fn ref_strided_readback_double_alloc(
    src_vram_bytes: &[u8],
    width: usize,
    height: usize,
    stride_px: usize,
) -> Vec<u32> {
    let mut tmp = vec![0u8; stride_px * height * 4];
    tmp.copy_from_slice(src_vram_bytes);
    let mut packed = vec![0u32; width * height];
    for row in 0..height {
        for col in 0..width {
            let off = (row * stride_px + col) * 4;
            packed[row * width + col] =
                u32::from_le_bytes([tmp[off], tmp[off + 1], tmp[off + 2], tmp[off + 3]]);
        }
    }
    packed
}

fn opt_strided_readback_reused<'a>(
    src_vram_bytes: &[u8],
    readback: &'a mut Vec<u32>,
    width: usize,
    height: usize,
    stride_px: usize,
) -> &'a [u32] {
    let strided_px = stride_px * height;
    if readback.len() < strided_px {
        readback.resize(strided_px, 0);
    }
    let (chunks, _) = src_vram_bytes.as_chunks::<4>();
    for (dst, &chunk) in readback[..strided_px].iter_mut().zip(chunks.iter()) {
        *dst = u32::from_le_bytes(chunk);
    }
    let packed_px =
        compact_strided_pixels_in_place(&mut readback[..strided_px], width, height, stride_px)
            .expect("valid test geometry");
    &readback[..packed_px]
}

#[test]
fn strided_readback_compaction_and_tint_parity_zero_alloc() {
    assert_alloc_canary_active();

    let geometries = [
        (0usize, 0usize, 0usize),
        (0, 10, 64),
        (16, 0, 64),
        (1, 1, 1),
        (1, 1, 8),
        (3, 7, 3),
        (3, 7, 11),
        (1366, 768, 1408),
        (1920, 1080, 1920),
        (1920, 1080, 2048),
    ];

    for &(w, h, sp) in &geometries {
        let mut src_u32 = vec![0u32; sp * h];
        fill_pattern(&mut src_u32, w, h, sp);
        let mut expected = Vec::with_capacity(w * h);
        for row in 0..h {
            expected.extend_from_slice(&src_u32[row * sp..row * sp + w]);
        }

        let mut work = src_u32.clone();
        let (allocs, packed_len) =
            count_thread_allocs(|| compact_strided_pixels_in_place(&mut work, w, h, sp));
        assert_eq!(
            allocs, 0,
            "compaction must allocate 0 times for {w}x{h} stride {sp}"
        );
        assert_eq!(packed_len, Some(w * h));
        assert_eq!(&work[..w * h], expected.as_slice());

        let mut direct_dst = vec![0u32; w * h];
        let (allocs_direct, direct_len) =
            count_thread_allocs(|| copy_strided_pixels_into(&mut direct_dst, &src_u32, w, h, sp));
        assert_eq!(
            allocs_direct, 0,
            "direct strided copy must allocate 0 times for {w}x{h} stride {sp}"
        );
        assert_eq!(direct_len, Some(w * h));
        assert_eq!(direct_dst, expected);
    }

    // Fail-closed invalid geometry checks.
    let mut small = vec![0u32; 16];
    assert_eq!(compact_strided_pixels_in_place(&mut small, 9, 2, 8), None);
    assert_eq!(compact_strided_pixels_in_place(&mut small, 4, 5, 4), None);
    assert_eq!(
        compact_strided_pixels_in_place(&mut small, 4, usize::MAX, 4),
        None
    );
    let mut small_dst = vec![0u32; 8];
    assert_eq!(
        copy_strided_pixels_into(&mut small_dst, &small, 9, 2, 8),
        None
    );
    assert_eq!(
        copy_strided_pixels_into(&mut small_dst, &small, 4, 3, 4),
        None
    );
    assert_eq!(
        copy_strided_pixels_into(&mut small_dst, &small, 4, 5, 4),
        None
    );
    assert_eq!(
        copy_strided_pixels_into(&mut small_dst, &small, 4, usize::MAX, 4),
        None
    );

    // Steady-state 100-frame reused buffer zero-alloc proof.
    let (w, h, sp) = (320usize, 180usize, 384usize);
    let mut src_u32 = vec![0u32; sp * h];
    fill_pattern(&mut src_u32, w, h, sp);
    let mut src_bytes = Vec::with_capacity(sp * h * 4);
    for px in &src_u32 {
        src_bytes.extend_from_slice(&px.to_le_bytes());
    }
    let expected = ref_strided_readback_double_alloc(&src_bytes, w, h, sp);
    let mut reused = vec![0u32; sp * h];
    let (allocs, ()) = count_thread_allocs(|| {
        for _ in 0..100 {
            let out = opt_strided_readback_reused(&src_bytes, &mut reused, w, h, sp);
            assert_eq!(out, expected.as_slice());
        }
    });
    assert_eq!(allocs, 0, "100 reused readbacks must allocate 0 times");

    // Tint packing parity (BGRX vs RGBX).
    assert_eq!(pack_rgb_tint(0x0012_3456, true), 0x0012_3456);
    assert_eq!(pack_rgb_tint(0x0012_3456, false), 0x0056_3412);
    assert_eq!(pack_rgb_tint(0xFFAA_BBCC, true), 0x00AA_BBCC);
    assert_eq!(pack_rgb_tint(0xFFAA_BBCC, false), 0x00CC_BBAA);
    assert_eq!(pack_rgb_tint(0x0000_0000, true), 0);
    assert_eq!(pack_rgb_tint(0x00FF_FFFF, false), 0x00FF_FFFF);
}

#[test]
fn dense_qmd_patch_planner_state_machine_and_zero_alloc() {
    assert_alloc_canary_active();

    let n_layers = 42usize;
    let slot_stride = 768usize;
    let total_slots = 1 + n_layers * 13 + 3;
    let graph_bytes = total_slots * slot_stride;
    let rope_pos_offs: Vec<usize> = (0..n_layers)
        .map(|li| (1 + li * 13 + 4) * slot_stride + 256 + 0x160 + 48)
        .collect();
    let attn_seq_offs: Vec<usize> = (0..n_layers)
        .map(|li| (1 + li * 13 + 5) * slot_stride + 256 + 0x160 + 52)
        .collect();
    let down_off = (1 + (n_layers - 1) * 13 + 12) * slot_stride;
    let argmax_off = (total_slots - 1) * slot_stride;
    let rel0_payload_off = 100usize;
    let graph_vram_va = 0x10_0000_0000u64;
    let graph_sys_va = 0x20_0000_0000u64;

    let args = DenseQmdPatchArgs {
        graph_vram_va,
        graph_sys_va,
        tok_patch_off: 256 + 0x160 + 24,
        rope_pos_offs: &rope_pos_offs,
        attn_seq_offs: &attn_seq_offs,
        down_off,
        argmax_off,
        rel0_payload_off,
    };

    let mut copies = Vec::with_capacity(n_layers * 2 + 4);
    let mut tail_with_logits = true;
    let mut down_release_armed = false;

    // 1. Steady-state decode (compute_logits = true from initial wired logits state).
    let plan = plan_dense_qmd_patches(
        &args,
        true,
        tail_with_logits,
        down_release_armed,
        &mut copies,
    );
    assert_eq!(plan.kind, DenseTailPatchKind::PatchArgmaxSemOnly);
    assert!(plan.next_tail_with_logits);
    assert!(!plan.next_down_release_armed);
    assert_eq!(copies.len(), 1 + n_layers * 2 + 1);
    let steady_bytes: usize = copies.iter().map(|&(_, _, len)| len).sum();
    assert_eq!(steady_bytes, 86 * 4);
    assert!(
        graph_bytes / steady_bytes >= 1200,
        "expected >1200x DMA byte reduction, got {} / {}",
        graph_bytes,
        steady_bytes
    );
    assert_eq!(
        copies[0],
        (
            graph_vram_va + args.tok_patch_off as u64,
            graph_sys_va + args.tok_patch_off as u64,
            4
        )
    );
    assert_eq!(
        *copies.last().unwrap(),
        (
            graph_vram_va + (argmax_off + rel0_payload_off) as u64,
            graph_sys_va + (argmax_off + rel0_payload_off) as u64,
            4
        )
    );
    tail_with_logits = plan.next_tail_with_logits;
    down_release_armed = plan.next_down_release_armed;

    // 2. First prefill token (decode -> prefill transition): patches full 256B down QMD once.
    let plan = plan_dense_qmd_patches(
        &args,
        false,
        tail_with_logits,
        down_release_armed,
        &mut copies,
    );
    assert_eq!(plan.kind, DenseTailPatchKind::WireNoLogitsDownSem);
    assert!(!plan.next_tail_with_logits);
    assert!(plan.next_down_release_armed);
    assert_eq!(copies.len(), 1 + n_layers * 2 + 1);
    assert_eq!(
        *copies.last().unwrap(),
        (
            graph_vram_va + down_off as u64,
            graph_sys_va + down_off as u64,
            256
        )
    );
    // Simulate DMA error before commit: state must remain unchanged and re-plan identically!
    let retry_plan = plan_dense_qmd_patches(
        &args,
        false,
        tail_with_logits,
        down_release_armed,
        &mut copies,
    );
    assert_eq!(retry_plan, plan);
    tail_with_logits = plan.next_tail_with_logits;
    down_release_armed = plan.next_down_release_armed;

    // 3. Steady-state prefill token: only 4-byte down.release0 payload!
    let plan = plan_dense_qmd_patches(
        &args,
        false,
        tail_with_logits,
        down_release_armed,
        &mut copies,
    );
    assert_eq!(plan.kind, DenseTailPatchKind::PatchDownSemOnly);
    assert!(!plan.next_tail_with_logits);
    assert!(plan.next_down_release_armed);
    assert_eq!(
        *copies.last().unwrap(),
        (
            graph_vram_va + (down_off + rel0_payload_off) as u64,
            graph_sys_va + (down_off + rel0_payload_off) as u64,
            4
        )
    );
    tail_with_logits = plan.next_tail_with_logits;
    down_release_armed = plan.next_down_release_armed;

    // 4. Transition back to decode (prefill -> decode): re-wires 256B down QMD + 4B argmax payload.
    let plan = plan_dense_qmd_patches(
        &args,
        true,
        tail_with_logits,
        down_release_armed,
        &mut copies,
    );
    assert_eq!(plan.kind, DenseTailPatchKind::WireLogitsAndArgmaxSem);
    assert!(plan.next_tail_with_logits);
    assert!(!plan.next_down_release_armed);
    assert_eq!(copies.len(), 1 + n_layers * 2 + 2);
    assert_eq!(
        copies[copies.len() - 2],
        (
            graph_vram_va + down_off as u64,
            graph_sys_va + down_off as u64,
            256
        )
    );
    assert_eq!(
        copies[copies.len() - 1],
        (
            graph_vram_va + (argmax_off + rel0_payload_off) as u64,
            graph_sys_va + (argmax_off + rel0_payload_off) as u64,
            4
        )
    );
    tail_with_logits = plan.next_tail_with_logits;
    down_release_armed = plan.next_down_release_armed;

    // 5. 2,000-token steady-state zero-alloc proof.
    let (allocs, total_spans) = count_thread_allocs(|| {
        let mut spans = 0usize;
        for step in 0..2000usize {
            let compute_logits = step % 16 != 0;
            let p = plan_dense_qmd_patches(
                &args,
                compute_logits,
                tail_with_logits,
                down_release_armed,
                &mut copies,
            );
            tail_with_logits = p.next_tail_with_logits;
            down_release_armed = p.next_down_release_armed;
            spans += copies.len();
        }
        spans
    });
    assert_eq!(allocs, 0, "2,000 dense QMD plans must allocate 0 times");
    assert!(total_spans >= 2000 * 86);
}

#[test]
#[ignore]
fn bench_nvgpu_suite_hotpaths() {
    // 1. Framebuffer strided readback compaction (1080p strided + 4K strided + 1080p tight).
    let fb_cases = [
        (
            "UI readback 1080p tight (1920x1080, stride=1920)",
            1920usize,
            1080usize,
            1920usize,
            24usize,
        ),
        (
            "UI readback 1080p strided (1920x1080, stride=2048)",
            1920,
            1080,
            2048,
            24,
        ),
        (
            "UI readback 4K strided (3840x2160, stride=4096)",
            3840,
            2160,
            4096,
            8,
        ),
    ];

    for &(label, w, h, sp, iters) in &fb_cases {
        let mut src_u32 = vec![0u32; sp * h];
        fill_pattern(&mut src_u32, w, h, sp);
        let mut src_bytes = vec![0u8; sp * h * 4];
        for (i, px) in src_u32.iter().enumerate() {
            src_bytes[i * 4..i * 4 + 4].copy_from_slice(&px.to_le_bytes());
        }
        let mut reused = vec![0u32; sp * h];
        let mut fb_shadow = vec![0u32; w * h];

        let run_base = |shadow: &mut [u32]| -> f64 {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut tmp = vec![0u8; sp * h * 4];
                tmp.copy_from_slice(&src_bytes);
                let mut packed = vec![0u32; w * h];
                for row in 0..h {
                    let row_bytes = &tmp[row * sp * 4..(row * sp + w) * 4];
                    let (chunks, _) = row_bytes.as_chunks::<4>();
                    for (dst, &ch) in packed[row * w..(row + 1) * w].iter_mut().zip(chunks.iter()) {
                        *dst = u32::from_le_bytes(ch);
                    }
                }
                shadow.copy_from_slice(&packed);
                std::hint::black_box(&*shadow);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };

        let run_opt = |buf: &mut Vec<u32>, shadow: &mut [u32]| -> f64 {
            let t0 = Instant::now();
            for _ in 0..iters {
                // Mirror bare-metal DMA write into reused Vec<u32> + single direct strided copy into fb.shadow.
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, sp * h * 4)
                };
                dst_bytes.copy_from_slice(&src_bytes);
                let written = copy_strided_pixels_into(shadow, &buf[..sp * h], w, h, sp)
                    .expect("valid geometry");
                std::hint::black_box(&shadow[..written]);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };

        // Warmup.
        std::hint::black_box(run_base(&mut fb_shadow));
        std::hint::black_box(run_opt(&mut reused, &mut fb_shadow));

        let mut base_us = Vec::with_capacity(4);
        let mut opt_us = Vec::with_capacity(4);
        for pair in 0..4 {
            if pair % 2 == 0 {
                base_us.push(run_base(&mut fb_shadow));
                opt_us.push(run_opt(&mut reused, &mut fb_shadow));
            } else {
                opt_us.push(run_opt(&mut reused, &mut fb_shadow));
                base_us.push(run_base(&mut fb_shadow));
            }
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        let b_med = (base_us[1] + base_us[2]) * 0.5;
        let o_med = (opt_us[1] + opt_us[2]) * 0.5;
        println!(
            "[bench_ui] {label}: base={b_med:.1} us (2 allocs, {:.1} MiB/call) -> opt={o_med:.1} us (0 allocs) | speedup={:.2}x",
            ((sp * h + w * h) * 4) as f64 / (1024.0 * 1024.0),
            b_med / o_med
        );
    }

    // 2. Dense 42-layer QMD staging copy (425 KiB full graph vs 344 B incremental patch spans).
    let n_layers = 42usize;
    let slot_stride = 768usize;
    let total_slots = 1 + n_layers * 13 + 3;
    let graph_bytes = total_slots * slot_stride;
    let rope_pos_offs: Vec<usize> = (0..n_layers)
        .map(|li| (1 + li * 13 + 4) * slot_stride + 256 + 0x160 + 48)
        .collect();
    let attn_seq_offs: Vec<usize> = (0..n_layers)
        .map(|li| (1 + li * 13 + 5) * slot_stride + 256 + 0x160 + 52)
        .collect();
    let down_off = (1 + (n_layers - 1) * 13 + 12) * slot_stride;
    let argmax_off = (total_slots - 1) * slot_stride;
    let args = DenseQmdPatchArgs {
        graph_vram_va: 0,
        graph_sys_va: 0,
        tok_patch_off: 256 + 0x160 + 24,
        rope_pos_offs: &rope_pos_offs,
        attn_seq_offs: &attn_seq_offs,
        down_off,
        argmax_off,
        rel0_payload_off: 100,
    };
    let mut sys_shadow = vec![0x3Cu8; graph_bytes];
    let mut vram_graph = vec![0u8; graph_bytes];
    let mut copies = Vec::with_capacity(n_layers * 2 + 4);
    let iters = 2000usize;

    let run_full = |sys: &mut [u8], vram: &mut [u8]| -> f64 {
        let t0 = Instant::now();
        for step in 0..iters as u32 {
            sys[args.tok_patch_off..args.tok_patch_off + 4].copy_from_slice(&step.to_le_bytes());
            for &off in args.rope_pos_offs {
                sys[off..off + 4].copy_from_slice(&step.to_le_bytes());
            }
            for &off in args.attn_seq_offs {
                sys[off..off + 4].copy_from_slice(&(step + 1).to_le_bytes());
            }
            // Baseline read-modify-write 256B argmax QMD + copy full 425 KiB graph.
            let mut qmd = [0u8; 256];
            qmd.copy_from_slice(&sys[argmax_off..argmax_off + 256]);
            qmd[100..104].copy_from_slice(&step.to_le_bytes());
            sys[argmax_off..argmax_off + 256].copy_from_slice(&qmd);
            vram.copy_from_slice(sys);
            std::hint::black_box(&*vram);
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    let run_inc = |sys: &mut [u8], vram: &mut [u8], pcs: &mut Vec<(u64, u64, usize)>| -> f64 {
        let t0 = Instant::now();
        for step in 0..iters as u32 {
            sys[args.tok_patch_off..args.tok_patch_off + 4].copy_from_slice(&step.to_le_bytes());
            for &off in args.rope_pos_offs {
                sys[off..off + 4].copy_from_slice(&step.to_le_bytes());
            }
            for &off in args.attn_seq_offs {
                sys[off..off + 4].copy_from_slice(&(step + 1).to_le_bytes());
            }
            let _ = plan_dense_qmd_patches(&args, true, true, false, pcs);
            sys[argmax_off + 100..argmax_off + 104].copy_from_slice(&step.to_le_bytes());
            for &(dst, src, len) in pcs.iter() {
                let d = dst as usize;
                let s = src as usize;
                vram[d..d + len].copy_from_slice(&sys[s..s + len]);
            }
            std::hint::black_box(&*vram);
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    std::hint::black_box(run_full(&mut sys_shadow, &mut vram_graph));
    std::hint::black_box(run_inc(&mut sys_shadow, &mut vram_graph, &mut copies));
    let mut base_us = Vec::with_capacity(4);
    let mut opt_us = Vec::with_capacity(4);
    for pair in 0..4 {
        if pair % 2 == 0 {
            base_us.push(run_full(&mut sys_shadow, &mut vram_graph));
            opt_us.push(run_inc(&mut sys_shadow, &mut vram_graph, &mut copies));
        } else {
            opt_us.push(run_inc(&mut sys_shadow, &mut vram_graph, &mut copies));
            base_us.push(run_full(&mut sys_shadow, &mut vram_graph));
        }
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    let b_med = (base_us[1] + base_us[2]) * 0.5;
    let o_med = (opt_us[1] + opt_us[2]) * 0.5;
    let inc_bytes: usize = copies.iter().map(|&(_, _, len)| len).sum();
    println!(
        "[bench_dense_qmd] 42L token QMD stage ({graph_bytes} B -> {inc_bytes} B, {:.1}x less bytes): base={b_med:.2} us -> opt={o_med:.2} us | speedup={:.2}x",
        graph_bytes as f64 / inc_bytes as f64,
        b_med / o_med
    );
}
