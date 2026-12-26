use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::focus_contract::{
    HostWindowId, ModalScope, RunId, V2WindowEntry, WindowKind, capture_focused_owner_chain,
    is_last_window, is_v2_dock_eligible, purge_v2_session_windows, resolve_blocking_modal,
    resolve_v2_focus_after_sync, topmost_v2_window, window_group, window_of_session,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    ByteBufferPool, V2FocusNode, WgpuExtProbeJsonView, WgpuProbeJsonView, WgslHttpResponseView,
    assign_str_reuse, capture_focused_owner_chain_nodes_into, copy_strided_rows, format_debug_err,
    format_display_err, is_dock_eligible_node, is_last_window_nodes, join_comma_strs_into,
    purge_v2_session_windows_nodes, push_str_slot, resolve_blocking_modal_nodes,
    resolve_v2_focus_after_sync_nodes, small_batch_contains, strip_row_padding,
    topmost_v2_window_nodes, window_group_nodes_small, window_of_session_nodes,
    write_nak_compile_script_into, write_slm_alloc_err_into, write_stage_tag_into,
    write_u64_dec_into, write_wgpu_ext_probe_json_into, write_wgpu_probe_json_into,
    write_wgsl_http_response_into,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::wgpu_batch::semantic_entry_key;
use cranos_runtime::wgsl_pipeline::json_escape;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    let _ = TRACKING.with(|t| t.get());
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    (
        THREAD_ALLOCS.with(|c| c.get()),
        THREAD_REALLOCS.with(|c| c.get()),
        THREAD_BYTES.with(|b| b.get()),
    )
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = if x == 0 { 0x9E37_79B9_7F4A_7C15 } else { x };
        self.0
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() as usize) % bound
        }
    }
}

fn fnv1a_mix(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc ^ 0x9E37_79B9_7F4A_7C15;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn node_to_entry(n: &V2FocusNode, idx: usize) -> V2WindowEntry {
    V2WindowEntry {
        host_id: n.host_id,
        session_id: n.session_id,
        run_id: n.run_id,
        parent_host_id: n.parent_host_id,
        kind: n.kind,
        modal_scope: n.modal_scope,
        app_label: format!("App-{}", idx % 7),
        title: format!("Window Title #{}", n.host_id.0),
        hidden: n.hidden,
    }
}

fn nodes_to_entries(nodes: &[V2FocusNode]) -> Vec<V2WindowEntry> {
    nodes
        .iter()
        .enumerate()
        .map(|(i, n)| node_to_entry(n, i))
        .collect()
}

fn build_rich_multi_session_topology() -> Vec<V2FocusNode> {
    vec![
        V2FocusNode {
            host_id: HostWindowId(1000),
            session_id: 1,
            run_id: RunId(10),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1001),
            session_id: 1,
            run_id: RunId(10),
            parent_host_id: Some(HostWindowId(1000)),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Window(HostWindowId(1000)),
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1002),
            session_id: 1,
            run_id: RunId(10),
            parent_host_id: Some(HostWindowId(1001)),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Run(RunId(10)),
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1003),
            session_id: 1,
            run_id: RunId(10),
            parent_host_id: Some(HostWindowId(1002)),
            kind: WindowKind::Popup,
            modal_scope: ModalScope::None,
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1004),
            session_id: 2,
            run_id: RunId(10),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            hidden: true,
        },
        V2FocusNode {
            host_id: HostWindowId(1005),
            session_id: 2,
            run_id: RunId(20),
            parent_host_id: None,
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::None,
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1006),
            session_id: 3,
            run_id: RunId(30),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            hidden: false,
        },
        V2FocusNode {
            host_id: HostWindowId(1007),
            session_id: 3,
            run_id: RunId(30),
            parent_host_id: Some(HostWindowId(1006)),
            kind: WindowKind::Tooltip,
            modal_scope: ModalScope::None,
            hidden: false,
        },
    ]
}

fn assert_focus_graph_parity(nodes: &[V2FocusNode]) {
    let entries = nodes_to_entries(nodes);
    for (n, e) in nodes.iter().zip(entries.iter()) {
        assert_eq!(is_dock_eligible_node(n), is_v2_dock_eligible(e));
    }
    assert_eq!(topmost_v2_window_nodes(nodes), topmost_v2_window(&entries));

    let mut sessions = Vec::new();
    for n in nodes {
        if !sessions.contains(&n.session_id) {
            sessions.push(n.session_id);
        }
    }
    for sid in &sessions {
        assert_eq!(
            window_of_session_nodes(nodes, *sid),
            window_of_session(&entries, *sid)
        );
    }

    let mut node_chain = Vec::new();
    for n in nodes {
        assert_eq!(
            resolve_blocking_modal_nodes(nodes, n.host_id),
            resolve_blocking_modal(&entries, n.host_id)
        );
        assert_eq!(
            is_last_window_nodes(nodes, n.host_id),
            is_last_window(&entries, n.host_id)
        );

        let batch = window_group_nodes_small::<4>(nodes, n.host_id);
        let mut group_vec = Vec::with_capacity(batch.len());
        batch.for_each(|id| group_vec.push(id));
        assert_eq!(group_vec, window_group(&entries, n.host_id));

        capture_focused_owner_chain_nodes_into(nodes, Some(n.host_id), &mut node_chain);
        assert_eq!(
            node_chain,
            capture_focused_owner_chain(&entries, Some(n.host_id))
        );

        let newly_mapped = [HostWindowId(n.host_id.0), HostWindowId(9999)];
        assert_eq!(
            resolve_v2_focus_after_sync_nodes(nodes, Some(n.host_id), &node_chain, &newly_mapped),
            resolve_v2_focus_after_sync(&entries, Some(n.host_id), &node_chain, &newly_mapped)
        );
        assert_eq!(
            resolve_v2_focus_after_sync_nodes(nodes, Some(n.host_id), &node_chain, &[]),
            resolve_v2_focus_after_sync(&entries, Some(n.host_id), &node_chain, &[])
        );

        for sid in &sessions {
            let (purged_batch, next_foc) =
                purge_v2_session_windows_nodes::<4>(nodes, Some(n.host_id), *sid);
            let mut purged_vec = Vec::with_capacity(purged_batch.len());
            purged_batch.for_each(|id| purged_vec.push(id));
            let expected = purge_v2_session_windows(&entries, Some(n.host_id), *sid);
            assert_eq!((purged_vec, next_foc), expected);
        }
    }

    capture_focused_owner_chain_nodes_into(nodes, None, &mut node_chain);
    assert_eq!(node_chain, capture_focused_owner_chain(&entries, None));
}

#[test]
fn v2_focus_nodes_bit_exact_differential_parity_and_large_spill() {
    assert_focus_graph_parity(&[]);
    assert_focus_graph_parity(&build_rich_multi_session_topology());

    // Exercise > 64 node chains so SmallNodeIdBuf spills beyond INLINE_NODE_SCRATCH cleanly.
    let mut big = Vec::with_capacity(80);
    for i in 0..80u64 {
        big.push(V2FocusNode {
            host_id: HostWindowId(2000 + i),
            session_id: (i / 20) + 1,
            run_id: RunId(100 + (i / 20)),
            parent_host_id: (i > 0 && !i.is_multiple_of(20)).then_some(HostWindowId(2000 + i - 1)),
            kind: if i.is_multiple_of(20) {
                WindowKind::Normal
            } else {
                WindowKind::Dialog
            },
            modal_scope: if i > 0 && !i.is_multiple_of(20) {
                ModalScope::Window(HostWindowId(2000 + i - 1))
            } else {
                ModalScope::None
            },
            hidden: i % 19 == 0 && i != 0,
        });
    }
    assert_focus_graph_parity(&big);
}

#[test]
fn byte_buffer_pool_and_strided_copy_bit_exact_parity() {
    let mut pool: ByteBufferPool<3, 4096> = ByteBufferPool::new();
    let mut b1 = pool.take(128, true);
    assert_eq!(b1.len(), 128);
    assert!(b1.iter().all(|&x| x == 0));
    b1.fill(0xA5);
    let cap1 = b1.capacity();
    pool.put(b1);

    let mut b2 = pool.take(64, false);
    assert_eq!(b2.len(), 64);
    assert_eq!(b2.capacity(), cap1);
    b2.fill(0x5A);
    pool.put(b2);

    let b3 = pool.take(96, true);
    assert_eq!(b3.len(), 96);
    assert!(b3.iter().all(|&x| x == 0));
    pool.put(b3);

    // Oversized allocation exceeding MAX_BUF_BYTES is safely dropped rather than retained.
    let huge = pool.take(8192, false);
    assert_eq!(huge.len(), 8192);
    pool.put(huge);

    // Zero-length allocations must never corrupt pool slots.
    let zero_buf = pool.take(0, true);
    assert!(zero_buf.is_empty());
    pool.put(zero_buf);

    // Strided copy and row padding strip vs byte-by-byte reference.
    let src: Vec<u8> = (0..1024u32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    for &(dst_pitch, dst_x, src_base, src_bpr, copy_w, rows) in &[
        (64usize, 0usize, 0usize, 48usize, 48usize, 8usize),
        (128, 12, 19, 53, 40, 6),
        (32, 24, 500, 100, 24, 20),
        (64, 0, 0, 64, 0, 4),
        (64, 0, 0, 64, 32, 0),
    ] {
        let dst_len = rows.saturating_mul(dst_pitch).max(16);
        let mut actual = vec![0x7Eu8; dst_len];
        let mut expected = actual.clone();
        copy_strided_rows(
            &mut actual,
            dst_pitch,
            dst_x,
            &src,
            src_base,
            src_bpr,
            copy_w,
            rows,
        );
        for y in 0..rows {
            let so = src_base + y * src_bpr;
            let doff = y * dst_pitch + dst_x;
            let n = copy_w
                .min(src.len().saturating_sub(so))
                .min(expected.len().saturating_sub(doff));
            if n > 0 {
                expected[doff..doff + n].copy_from_slice(&src[so..so + n]);
            }
        }
        assert_eq!(actual, expected);

        let mut stripped_actual = vec![0u8; rows.saturating_mul(copy_w.max(1))];
        let mut stripped_expected = stripped_actual.clone();
        strip_row_padding(&mut stripped_actual, copy_w, &src, src_bpr, rows);
        for y in 0..rows {
            let s = y * src_bpr;
            let d = y * copy_w;
            let n = copy_w
                .min(src.len().saturating_sub(s))
                .min(stripped_expected.len().saturating_sub(d));
            if n > 0 {
                stripped_expected[d..d + n].copy_from_slice(&src[s..s + n]);
            }
        }
        assert_eq!(stripped_actual, stripped_expected);
    }
}

#[test]
fn formatting_and_json_helpers_bit_exact_parity() {
    let mut scratch = String::new();
    for v in [0u64, 1, 9, 10, 99, 42_000, u32::MAX as u64, u64::MAX] {
        scratch.clear();
        write_u64_dec_into(&mut scratch, v);
        assert_eq!(scratch, format!("{v}"));
    }

    assert_eq!(
        format_debug_err("prefix: ", &42u32),
        format!("prefix: {:?}", 42u32)
    );
    assert_eq!(format_display_err("err: ", &"boom"), "err: boom");

    write_slm_alloc_err_into(&mut scratch, 16384, "slab OOM");
    assert_eq!(scratch, "3D SLM alloc (16384 B/lane): slab OOM");

    write_nak_compile_script_into(&mut scratch, 75, "fragment", "fs_main");
    assert_eq!(
        scratch,
        "#!/usr/bin/bash\nset -euo pipefail\nmkdir -p /work/out\nexec cranos-nak-compile --sm 75 --stage fragment --entry fs_main --crnv /work/out/stage.crnv /work/stage.spv\n"
    );

    let consts_variants: [&[(&str, f64)]; 3] = [
        &[],
        &[("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 1.0)],
        &[("BLUR_RADIUS", 4.0)],
    ];
    for entry in ["fs_main", "fullscreen_vs", "vs_quad"] {
        for consts in consts_variants {
            write_stage_tag_into(&mut scratch, "ui_rect", entry, consts);
            let expected = format!("ui_rect:{}", semantic_entry_key(entry, consts));
            assert_eq!(scratch, expected);
        }
    }

    let wgsl_view = WgslHttpResponseView {
        pack_id: 91,
        surface_id: 7,
        sm: 75,
        stage_arg: "fragment",
        entry: "main_\"escaped\"\n\t\\",
        policy_str: "standard",
        wgsl_hash: 0x0123_4567_89ab_cdef,
        naga_hash: 0xfedc_ba98_7654_3210,
        compiler_id: 0x1111_2222_3333_4444,
        spirv_bytes: 2048,
        crnv_bytes: 1536,
    };
    write_wgsl_http_response_into(&mut scratch, &wgsl_view);
    let wgsl_expected = format!(
        "{{\"ok\":true,\"pack_id\":{},\"surface_id\":{},\"handle_bound\":true,\"sm\":{},\"stage\":\"{}\",\"entry\":\"{}\",\"policy\":\"{}\",\"wgsl_hash\":\"{:#018x}\",\"naga_hash\":\"{:#018x}\",\"compiler_id\":\"{:#018x}\",\"spirv_bytes\":{},\"crnv_bytes\":{}}}\n",
        wgsl_view.pack_id,
        wgsl_view.surface_id,
        wgsl_view.sm,
        wgsl_view.stage_arg,
        json_escape(wgsl_view.entry),
        wgsl_view.policy_str,
        wgsl_view.wgsl_hash,
        wgsl_view.naga_hash,
        wgsl_view.compiler_id,
        wgsl_view.spirv_bytes,
        wgsl_view.crnv_bytes,
    );
    assert_eq!(scratch, wgsl_expected);

    let probe_view = WgpuProbeJsonView {
        ok: true,
        hw_0xc597: true,
        shaded_px: 1152,
        corner: [16, 24, 48, 255],
        center: [40, 210, 80, 255],
        render_passes: 32,
        draws: 64,
    };
    write_wgpu_probe_json_into(&mut scratch, &probe_view);
    let probe_expected = format!(
        "{{\"ok\":{},\"hw_0xc597\":{},\"shaded_px\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"render_passes\":{},\"draws\":{}}}\n",
        probe_view.ok,
        probe_view.hw_0xc597,
        probe_view.shaded_px,
        probe_view.corner[0],
        probe_view.corner[1],
        probe_view.corner[2],
        probe_view.corner[3],
        probe_view.center[0],
        probe_view.center[1],
        probe_view.center[2],
        probe_view.center[3],
        probe_view.render_passes,
        probe_view.draws,
    );
    assert_eq!(scratch, probe_expected);

    let ext_view = WgpuExtProbeJsonView {
        ok: true,
        hw_0xc597: false,
        crnp_entries: 2,
        pack_hits: 5,
        nd_center: [220, 40, 40, 255],
        nd_err: "none",
        green_px: 912,
        red_px: 1580,
        corner: [16, 24, 48, 255],
        outer: [220, 40, 40, 255],
        center: [40, 210, 80, 255],
        err: "",
    };
    write_wgpu_ext_probe_json_into(&mut scratch, &ext_view);
    let ext_expected = format!(
        "{{\"ok\":{},\"hw_0xc597\":{},\"crnp_entries\":{},\"pack_hits\":{},\"ssbo_cbuf15\":true,\"instanced\":true,\"depth_zf32\":true,\"nd_center\":[{},{},{},{}],\"nd_err\":\"{}\",\"green_px\":{},\"red_px\":{},\"corner\":[{},{},{},{}],\"outer\":[{},{},{},{}],\"center\":[{},{},{},{}],\"err\":\"{}\"}}\n",
        ext_view.ok,
        ext_view.hw_0xc597,
        ext_view.crnp_entries,
        ext_view.pack_hits,
        ext_view.nd_center[0],
        ext_view.nd_center[1],
        ext_view.nd_center[2],
        ext_view.nd_center[3],
        ext_view.nd_err,
        ext_view.green_px,
        ext_view.red_px,
        ext_view.corner[0],
        ext_view.corner[1],
        ext_view.corner[2],
        ext_view.corner[3],
        ext_view.outer[0],
        ext_view.outer[1],
        ext_view.outer[2],
        ext_view.outer[3],
        ext_view.center[0],
        ext_view.center[1],
        ext_view.center[2],
        ext_view.center[3],
        ext_view.err,
    );
    assert_eq!(scratch, ext_expected);

    let mut slots: Vec<String> = Vec::new();
    push_str_slot(&mut slots, 0, "first-long-name");
    push_str_slot(&mut slots, 1, "second");
    push_str_slot(&mut slots, 0, "replaced");
    assert_eq!(slots, ["replaced", "second"]);
    assign_str_reuse(&mut scratch, "abc");
    assert_eq!(scratch, "abc");

    let items = ["Terminal", "Firefox", "Files"];
    join_comma_strs_into(&mut scratch, items.iter().copied());
    assert_eq!(scratch, "Terminal, Firefox, Files");
    join_comma_strs_into(&mut scratch, core::iter::empty());
    assert_eq!(scratch, "");
}

#[test]
fn adversarial_probes_720_cases_fail_closed_zero_panics() {
    let mut rng = Rng(0xBAD5_EED1_2345_6789);
    let kinds = [
        WindowKind::Normal,
        WindowKind::Dialog,
        WindowKind::Popup,
        WindowKind::Tooltip,
    ];

    // 320 randomized cyclic / orphan / multi-session V2FocusNode graphs.
    for _ in 0..320 {
        let len = rng.usize(18);
        let mut nodes = Vec::with_capacity(len);
        for i in 0..len {
            let hid = if rng.usize(12) == 0 {
                HostWindowId(0)
            } else {
                HostWindowId(100 + i as u64)
            };
            let parent = if len > 0 && rng.usize(2) == 0 {
                Some(HostWindowId(100 + rng.usize(len + 2) as u64))
            } else {
                None
            };
            let scope = match rng.usize(4) {
                0 => ModalScope::None,
                1 => ModalScope::Window(HostWindowId(100 + rng.usize(len.max(1) + 1) as u64)),
                2 => ModalScope::Run(RunId(1 + rng.usize(3) as u64)),
                _ => ModalScope::Window(hid),
            };
            nodes.push(V2FocusNode {
                host_id: hid,
                session_id: (rng.usize(4) + 1) as u64,
                run_id: RunId(1 + rng.usize(3) as u64),
                parent_host_id: parent,
                kind: kinds[rng.usize(kinds.len())],
                modal_scope: scope,
                hidden: rng.usize(3) == 0,
            });
        }
        assert_focus_graph_parity(&nodes);
    }

    // 200 adversarial strided copy / padding / pool edge probes.
    let src = [0xAAu8; 64];
    let mut dst = [0u8; 64];
    let mut pool: ByteBufferPool<2, 256> = ByteBufferPool::new();
    for _ in 0..200 {
        let dp = rng.usize(128);
        let dx = rng.usize(128);
        let sb = if rng.usize(8) == 0 {
            usize::MAX - 5
        } else {
            rng.usize(96)
        };
        let sp = rng.usize(128);
        let cw = rng.usize(96);
        let rows = rng.usize(16);
        copy_strided_rows(&mut dst, dp, dx, &src, sb, sp, cw, rows);
        strip_row_padding(&mut dst, cw, &src, sp, rows);
        let take_len = rng.usize(512);
        let mut buf = pool.take(take_len, rng.usize(2) == 0);
        if !buf.is_empty() {
            buf[0] = (rng.next() & 0xFF) as u8;
        }
        pool.put(buf);
    }

    // 200 adversarial JSON / formatter / SmallCopyBatch probes.
    let mut out = String::new();
    for i in 0..200u64 {
        let mut entry = String::new();
        for _ in 0..rng.usize(16) {
            let b = (rng.next() & 0x7F) as u8;
            entry.push(b as char);
        }
        let view = WgslHttpResponseView {
            pack_id: rng.next(),
            surface_id: rng.next(),
            sm: (rng.next() & 0xFF) as u32,
            stage_arg: "compute",
            entry: &entry,
            policy_str: "strict",
            wgsl_hash: rng.next(),
            naga_hash: rng.next(),
            compiler_id: rng.next(),
            spirv_bytes: rng.usize(100_000),
            crnv_bytes: rng.usize(100_000),
        };
        write_wgsl_http_response_into(&mut out, &view);
        assert!(out.starts_with("{\"ok\":true,"));
        assert!(out.ends_with("}\n"));

        let mut batch: SmallCopyBatch<u64, 4> = SmallCopyBatch::new();
        for j in 0..(i % 9) {
            batch.push(j);
        }
        assert_eq!(small_batch_contains(&batch, &2), (i % 9) > 2);
        assert!(!small_batch_contains(&batch, &999));
    }
}

#[test]
fn steady_state_zero_alloc_canary_12000_ops() {
    let nodes = build_rich_multi_session_topology();
    let mut owner_chain = Vec::with_capacity(16);
    let mut scratch = String::with_capacity(512);
    let mut slots = vec![
        String::with_capacity(64),
        String::with_capacity(64),
        String::with_capacity(64),
    ];
    let mut pool: ByteBufferPool<4, 16384> = ByteBufferPool::new();
    let warm_a = pool.take(4096, true);
    let warm_b = pool.take(8192, true);
    pool.put(warm_a);
    pool.put(warm_b);

    let src = vec![0x5Au8; 4096];
    let mut dst = vec![0u8; 4096];
    let newly_mapped = [HostWindowId(1002)];
    let empty_consts: [(&str, f64); 0] = [];
    let wgsl_view = WgslHttpResponseView {
        pack_id: 7,
        surface_id: 3,
        sm: 75,
        stage_arg: "fragment",
        entry: "fs_main",
        policy_str: "standard",
        wgsl_hash: 0x1111_2222_3333_4444,
        naga_hash: 0x5555_6666_7777_8888,
        compiler_id: 0x9999_AAAA_BBBB_CCCC,
        spirv_bytes: 1024,
        crnv_bytes: 768,
    };
    let probe_view = WgpuProbeJsonView {
        ok: true,
        hw_0xc597: true,
        shaded_px: 1152,
        corner: [16, 24, 48, 255],
        center: [40, 210, 80, 255],
        render_passes: 10,
        draws: 20,
    };

    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for iter in 0..1_500u64 {
            let eff = resolve_blocking_modal_nodes(&nodes, HostWindowId(1000));
            let group = window_group_nodes_small::<32>(&nodes, HostWindowId(1001));
            capture_focused_owner_chain_nodes_into(
                &nodes,
                Some(HostWindowId(1002)),
                &mut owner_chain,
            );
            let next_foc = resolve_v2_focus_after_sync_nodes(
                &nodes,
                Some(HostWindowId(1002)),
                &owner_chain,
                &newly_mapped,
            );
            let (purged, after_purge) =
                purge_v2_session_windows_nodes::<32>(&nodes, Some(HostWindowId(1002)), 1);
            let _ = black_box((
                eff,
                group.len(),
                next_foc,
                purged.len(),
                after_purge,
                window_of_session_nodes(&nodes, 1),
                is_last_window_nodes(&nodes, HostWindowId(1006)),
                is_dock_eligible_node(&nodes[0]),
            ));

            let buf = pool.take(4096, false);
            pool.put(buf);
            copy_strided_rows(&mut dst, 128, 0, &src, 0, 128, 128, 16);
            strip_row_padding(&mut dst, 96, &src, 128, 16);

            push_str_slot(&mut slots, (iter % 3) as usize, "Firefox");
            assign_str_reuse(&mut scratch, "window_title");
            write_u64_dec_into(&mut scratch, iter);
            write_stage_tag_into(&mut scratch, "ui_quad", "fs_main", &empty_consts);
            write_nak_compile_script_into(&mut scratch, 75, "fragment", "fs_main");
            write_slm_alloc_err_into(&mut scratch, 4096, "oom");
            write_wgsl_http_response_into(&mut scratch, &wgsl_view);
            write_wgpu_probe_json_into(&mut scratch, &probe_view);
            black_box(scratch.as_str());
        }
    });

    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero allocations in steady state, got ({allocs}, {reallocs}, {bytes})"
    );
}

#[derive(Clone, Copy)]
struct AbabStats {
    a_ns: u64,
    b_ns: u64,
    speedup: f64,
    a_allocs: usize,
    b_allocs: usize,
}

fn run_abab<A, B>(name: &str, iters: usize, mut baseline: A, mut opt: B) -> AbabStats
where
    A: FnMut() -> u64,
    B: FnMut() -> u64,
{
    for _ in 0..8 {
        let _ = black_box(baseline());
        let _ = black_box(opt());
    }

    let (a_allocs, a_reallocs, a_bytes) = measure_allocs(|| {
        let _ = black_box(baseline());
    });
    let (b_allocs, b_reallocs, b_bytes) = measure_allocs(|| {
        let _ = black_box(opt());
    });

    let mut a_total = 0u64;
    let mut b_total = 0u64;
    let mut hash_a = 0u64;
    let mut hash_b = 0u64;
    for phase in 0..4 {
        if phase % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                hash_a = hash_a.wrapping_add(black_box(baseline()));
            }
            a_total += t0.elapsed().as_nanos() as u64;
        } else {
            let t0 = Instant::now();
            for _ in 0..iters {
                hash_b = hash_b.wrapping_add(black_box(opt()));
            }
            b_total += t0.elapsed().as_nanos() as u64;
        }
    }
    assert_ne!(hash_a, 0, "{name}: baseline checksum must be non-zero");
    assert_eq!(hash_a, hash_b, "{name}: A/B checksum mismatch!");

    let speedup = a_total as f64 / b_total.max(1) as f64;
    println!(
        "ABAB {name:<36} | A={:>8.3}ms ({a_allocs}+{a_reallocs} allocs, {a_bytes}B) | B={:>8.3}ms ({b_allocs}+{b_reallocs} allocs, {b_bytes}B) | {speedup:.2}x | hash={hash_b:#018x}",
        a_total as f64 / 1e6,
        b_total as f64 / 1e6,
    );
    AbabStats {
        a_ns: a_total,
        b_ns: b_total,
        speedup,
        a_allocs: a_allocs + a_reallocs,
        b_allocs: b_allocs + b_reallocs,
    }
}

#[test]
#[ignore]
fn paired_abab_benchmarks_release() {
    let nodes = build_rich_multi_session_topology();
    let mut owner_chain = Vec::with_capacity(16);
    let newly_mapped = [HostWindowId(1002)];

    let r1 = run_abab(
        "livewin_v2_focus_modal_cycle_16w",
        4_000,
        || {
            let entries = nodes_to_entries(black_box(&nodes));
            let chain = capture_focused_owner_chain(&entries, Some(HostWindowId(1002)));
            let eff = resolve_blocking_modal(&entries, HostWindowId(1000));
            let next = resolve_v2_focus_after_sync(
                &entries,
                Some(HostWindowId(1002)),
                &chain,
                &newly_mapped,
            );
            let grp = window_group(&entries, HostWindowId(1001));
            eff.0 ^ next.map_or(0, |x| x.0) ^ (grp.len() as u64)
        },
        || {
            let n = black_box(&nodes);
            capture_focused_owner_chain_nodes_into(n, Some(HostWindowId(1002)), &mut owner_chain);
            let eff = resolve_blocking_modal_nodes(n, HostWindowId(1000));
            let next = resolve_v2_focus_after_sync_nodes(
                n,
                Some(HostWindowId(1002)),
                &owner_chain,
                &newly_mapped,
            );
            let grp = window_group_nodes_small::<32>(n, HostWindowId(1001));
            eff.0 ^ next.map_or(0, |x| x.0) ^ (grp.len() as u64)
        },
    );
    assert_eq!(r1.b_allocs, 0);
    assert!(r1.a_ns > 0 && r1.b_ns > 0);

    let r2 = run_abab(
        "livewin_purge_session_windows",
        4_000,
        || {
            let entries = nodes_to_entries(black_box(&nodes));
            let (removed, next) = purge_v2_session_windows(&entries, Some(HostWindowId(1002)), 1);
            (removed.len() as u64) ^ next.map_or(0, |x| x.0)
        },
        || {
            let (removed, next) = purge_v2_session_windows_nodes::<32>(
                black_box(&nodes),
                Some(HostWindowId(1002)),
                1,
            );
            (removed.len() as u64) ^ next.map_or(0, |x| x.0)
        },
    );
    assert_eq!(r2.b_allocs, 0);

    let mut pool: ByteBufferPool<4, 131_072> = ByteBufferPool::new();
    let src64k = vec![0xA7u8; 65_536];
    let wbuf = pool.take(65_536, false);
    pool.put(wbuf);
    let r3 = run_abab(
        "wgpu_readback_64k_pool_vs_vec",
        5_000,
        || {
            let mut v = vec![0u8; black_box(65_536)];
            v.copy_from_slice(black_box(&src64k));
            let s = u64::from(v[0]) + u64::from(v[32_768]) + u64::from(v[65_535]);
            black_box(v);
            s
        },
        || {
            let mut v = pool.take(black_box(65_536), false);
            v.copy_from_slice(black_box(&src64k));
            let s = u64::from(v[0]) + u64::from(v[32_768]) + u64::from(v[65_535]);
            pool.put(v);
            s
        },
    );
    assert_eq!(r3.b_allocs, 0);

    let mut scratch = String::with_capacity(512);
    let wgsl_view = WgslHttpResponseView {
        pack_id: 91,
        surface_id: 7,
        sm: 75,
        stage_arg: "fragment",
        entry: "main_shader",
        policy_str: "standard",
        wgsl_hash: 0x0123_4567_89ab_cdef,
        naga_hash: 0xfedc_ba98_7654_3210,
        compiler_id: 0x1111_2222_3333_4444,
        spirv_bytes: 2048,
        crnv_bytes: 1536,
    };
    let r4 = run_abab(
        "wgpu_wgsl_http_response_json",
        10_000,
        || {
            let v = black_box(&wgsl_view);
            let s = format!(
                "{{\"ok\":true,\"pack_id\":{},\"surface_id\":{},\"handle_bound\":true,\"sm\":{},\"stage\":\"{}\",\"entry\":\"{}\",\"policy\":\"{}\",\"wgsl_hash\":\"{:#018x}\",\"naga_hash\":\"{:#018x}\",\"compiler_id\":\"{:#018x}\",\"spirv_bytes\":{},\"crnv_bytes\":{}}}\n",
                v.pack_id,
                v.surface_id,
                v.sm,
                v.stage_arg,
                json_escape(v.entry),
                v.policy_str,
                v.wgsl_hash,
                v.naga_hash,
                v.compiler_id,
                v.spirv_bytes,
                v.crnv_bytes,
            );
            fnv1a_mix(0, s.as_bytes())
        },
        || {
            write_wgsl_http_response_into(&mut scratch, black_box(&wgsl_view));
            fnv1a_mix(0, scratch.as_bytes())
        },
    );
    assert_eq!(r4.b_allocs, 0);

    let probe_view = WgpuProbeJsonView {
        ok: true,
        hw_0xc597: true,
        shaded_px: 1152,
        corner: [16, 24, 48, 255],
        center: [40, 210, 80, 255],
        render_passes: 32,
        draws: 64,
    };
    let r5 = run_abab(
        "wgpu_probe_json_format_into",
        10_000,
        || {
            let v = black_box(&probe_view);
            let s = format!(
                "{{\"ok\":{},\"hw_0xc597\":{},\"shaded_px\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"render_passes\":{},\"draws\":{}}}\n",
                v.ok,
                v.hw_0xc597,
                v.shaded_px,
                v.corner[0],
                v.corner[1],
                v.corner[2],
                v.corner[3],
                v.center[0],
                v.center[1],
                v.center[2],
                v.center[3],
                v.render_passes,
                v.draws,
            );
            fnv1a_mix(0, s.as_bytes())
        },
        || {
            write_wgpu_probe_json_into(&mut scratch, black_box(&probe_view));
            fnv1a_mix(0, scratch.as_bytes())
        },
    );
    assert_eq!(r5.b_allocs, 0);

    let consts: [(&str, f64); 0] = [];
    let r6 = run_abab(
        "wgpu_stage_tag_empty_consts",
        20_000,
        || {
            let lbl = black_box("ui_rect");
            let ep = black_box("fs_main");
            let key = semantic_entry_key(ep, &consts);
            let s = format!("{lbl}:{key}");
            fnv1a_mix(0, s.as_bytes())
        },
        || {
            let lbl = black_box("ui_rect");
            let ep = black_box("fs_main");
            write_stage_tag_into(&mut scratch, lbl, ep, &consts);
            fnv1a_mix(0, scratch.as_bytes())
        },
    );
    assert_eq!(r6.b_allocs, 0);

    assert!(r1.a_allocs > 0 && r2.a_allocs > 0 && r3.a_allocs > 0);
    assert!(r4.a_allocs > 0 && r5.a_allocs > 0 && r6.a_allocs > 0);
    assert!(r1.speedup > 1.0 && r2.speedup > 1.0 && r3.speedup > 1.0);
    assert!(r4.speedup > 1.0 && r5.speedup > 1.0 && r6.speedup > 1.0);
}
