use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::cpu_topology_policy::{
    AcousticMode, CorePoolArbiter, CpuTopology, CpuTopologyPolicy, PlacementRequest, WorkloadClass,
    run_selftest as run_cpu_selftest,
};
use cranos_runtime::fb_kvm_stream_hotpath::{
    CRNF_FMT_BGRA8, CRNF_FMT_RGBA8, CRNF_MAGIC, CRNW_MAGIC, CRNW_MAX_HEIGHT, CRNW_MAX_WIDTH,
    CRNW_PROTO_VERSION, CpuTopologyKernelStatusView, CrnfHeaderError, FB_CURSOR_H, FB_CURSOR_MASK,
    FB_CURSOR_W, MemoryPressureKernelStatusView, PixelRect, RemoteWindowPullView,
    RemoteWindowStatusView, RfbClientMsg, RfbParseStatus, RfbPixelFormat, ShadowCursorOverlay,
    ShadowFrameView, VirtioGpuProbeView, bgra_to_rgba_in_place, build_claim_payload,
    claim_path_volume, encode_crnw_packet, encode_rect_rfb_into, encode_shadow_bmp_into,
    join_volume_path_into, kvm_json_bool, kvm_json_int, kvm_json_str_cow, kvm_scale_param,
    parse_crnf_header, parse_rfb_running_msg, tile_hash_shadow,
    write_cpu_topology_kernel_selftest_json, write_cpu_topology_kernel_status_json,
    write_memory_pressure_kernel_selftest_json, write_memory_pressure_kernel_status_json,
    write_remote_window_input_json, write_remote_window_pull_json, write_remote_window_status_json,
    write_rfb_fbu_header, write_rfb_raw_rect_header, write_rfb_server_init,
    write_virtio_gpu_probe_json,
};
use cranos_runtime::linux_app;
use cranos_runtime::memory_pressure_policy::{
    MAX_RECLAIM_ACTIONS, MemoryPressurePolicy, MemorySnapshot, PressureState, ReclaimAction,
    TenantId, TenantMemoryInfo, TenantRole, evaluate_pressure_into,
    run_selftest as run_mem_selftest,
};
use cranos_runtime::old_memory::{Kept, Question};
use cranos_runtime::system_config::{container_key, container_key_eq};

struct CountingAlloc;

static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static THIS_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_tid() -> u64 {
    THIS_TID.with(|id| *id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    DEALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let out = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    let calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let deallocs = DEALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, calls, deallocs, bytes)
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn make_shadow(w: u32, h: u32, seed: u32) -> Vec<u32> {
    let mut s = Vec::with_capacity((w * h) as usize);
    let mut x = seed.wrapping_add(0x9e37_79b9);
    for row in 0..h {
        for col in 0..w {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let px = (x ^ (row << 11) ^ (col << 3)) & 0x00FF_FFFF;
            s.push(px);
        }
    }
    s
}

fn legacy_sample_with_cursor(frame: &ShadowFrameView<'_>, x: usize, y: usize) -> (u8, u8, u8) {
    if frame.cursor.drawn {
        let cx = frame.cursor.x as usize;
        let cy = frame.cursor.y as usize;
        if x >= cx && y >= cy {
            let rx = x - cx;
            let ry = y - cy;
            if rx < FB_CURSOR_W && ry < FB_CURSOR_H {
                let m = FB_CURSOR_MASK[ry][rx];
                if m == 1 {
                    return (8, 12, 20);
                } else if m == 2 {
                    return (248, 250, 252);
                }
            }
        }
    }
    let idx = y * (frame.width as usize) + x;
    let px = frame.shadow.get(idx).copied().unwrap_or(0);
    if frame.is_bgrx {
        (
            ((px >> 16) & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            (px & 0xFF) as u8,
        )
    } else {
        (
            (px & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            ((px >> 16) & 0xFF) as u8,
        )
    }
}

fn legacy_encode_bmp(frame: &ShadowFrameView<'_>, scale: u32) -> Vec<u8> {
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let sc = match scale {
        1 => 1usize,
        4 => 4usize,
        _ => 2usize,
    };
    let out_w = (fw / sc).max(1);
    let out_h = (fh / sc).max(1);
    let row_bytes = (out_w * 3 + 3) & !3;
    let pixel_bytes = row_bytes * out_h;
    let file_size = 54 + pixel_bytes;

    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(out_w as i32).to_le_bytes());
    out.extend_from_slice(&(out_h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let pad = row_bytes - out_w * 3;
    for oy in (0..out_h).rev() {
        for ox in 0..out_w {
            let (r, g, b) = if sc == 1 {
                legacy_sample_with_cursor(frame, ox, oy)
            } else {
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                let sx = ox * sc;
                let sy = oy * sc;
                for dy in 0..sc {
                    for dx in 0..sc {
                        let (pr, pg, pb) = legacy_sample_with_cursor(frame, sx + dx, sy + dy);
                        sr += pr as u32;
                        sg += pg as u32;
                        sb += pb as u32;
                    }
                }
                let area = (sc * sc) as u32;
                (
                    ((sr + area / 2) / area) as u8,
                    ((sg + area / 2) / area) as u8,
                    ((sb + area / 2) / area) as u8,
                )
            };
            out.push(b);
            out.push(g);
            out.push(r);
        }
        out.resize(out.len() + pad, 0);
    }
    out
}

fn legacy_encode_rect_rfb(
    frame: &ShadowFrameView<'_>,
    rect: PixelRect,
    fmt: RfbPixelFormat,
    out: &mut Vec<u8>,
) {
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let x0 = (rect.x as usize).min(fw);
    let y0 = (rect.y as usize).min(fh);
    let x1 = (rect.x as usize + rect.w as usize).min(fw);
    let y1 = (rect.y as usize + rect.h as usize).min(fh);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    for py in y0..y1 {
        for px in x0..x1 {
            let (r, g, b) = legacy_sample_with_cursor(frame, px, py);
            let rv = ((r as u32 * fmt.r_max as u32 + 127) / 255) << (fmt.r_shift & 31);
            let gv = ((g as u32 * fmt.g_max as u32 + 127) / 255) << (fmt.g_shift & 31);
            let bv = ((b as u32 * fmt.b_max as u32 + 127) / 255) << (fmt.b_shift & 31);
            let val = rv | gv | bv;
            match fmt.bpp {
                32 => {
                    if fmt.big_endian {
                        out.extend_from_slice(&val.to_be_bytes());
                    } else {
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
                16 => {
                    let v16 = val as u16;
                    if fmt.big_endian {
                        out.extend_from_slice(&v16.to_be_bytes());
                    } else {
                        out.extend_from_slice(&v16.to_le_bytes());
                    }
                }
                _ => out.push(val as u8),
            }
        }
    }
}

fn legacy_json_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = &body[pos + needle.len()..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for ch in rest[1..].chars() {
        if esc {
            out.push(match ch {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                other => other,
            });
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn legacy_json_int(body: &str, key: &str) -> Option<i64> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = &body[pos + needle.len()..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    let mut end = 0;
    for (i, ch) in rest.char_indices() {
        if (i == 0 && ch == '-') || ch.is_ascii_digit() {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        None
    } else {
        rest[..end].parse::<i64>().ok()
    }
}

fn legacy_json_bool(body: &str, key: &str) -> bool {
    let needle = format!("\"{key}\"");
    let Some(pos) = body.find(&needle) else {
        return false;
    };
    let rest = &body[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return false;
    };
    rest[colon + 1..].trim_start().starts_with("true")
}

fn legacy_drain_rfb_batch(rx_buf: &mut Vec<u8>) -> (usize, u64) {
    let mut count = 0usize;
    let mut acc = 0u64;
    loop {
        if rx_buf.is_empty() {
            break;
        }
        match rx_buf[0] {
            0 => {
                if rx_buf.len() < 20 {
                    break;
                }
                acc = acc.wrapping_add(u64::from(rx_buf[4]));
                rx_buf.drain(..20);
                count += 1;
            }
            2 => {
                if rx_buf.len() < 4 {
                    break;
                }
                let n = u16::from_be_bytes([rx_buf[2], rx_buf[3]]) as usize;
                let need = 4 + n * 4;
                if rx_buf.len() < need {
                    break;
                }
                rx_buf.drain(..need);
                count += 1;
            }
            3 => {
                if rx_buf.len() < 10 {
                    break;
                }
                acc = acc.wrapping_add(u64::from(rx_buf[1]));
                rx_buf.drain(..10);
                count += 1;
            }
            4 => {
                if rx_buf.len() < 8 {
                    break;
                }
                let ks = u32::from_be_bytes([rx_buf[4], rx_buf[5], rx_buf[6], rx_buf[7]]);
                acc = acc.wrapping_add(u64::from(ks));
                rx_buf.drain(..8);
                count += 1;
            }
            5 => {
                if rx_buf.len() < 6 {
                    break;
                }
                let x = u16::from_be_bytes([rx_buf[2], rx_buf[3]]);
                let y = u16::from_be_bytes([rx_buf[4], rx_buf[5]]);
                acc = acc.wrapping_add(u64::from(x) ^ (u64::from(y) << 16));
                rx_buf.drain(..6);
                count += 1;
            }
            6 => {
                if rx_buf.len() < 8 {
                    break;
                }
                let len = u32::from_be_bytes([rx_buf[4], rx_buf[5], rx_buf[6], rx_buf[7]]) as usize;
                if len > 65536 || rx_buf.len() < 8 + len {
                    break;
                }
                rx_buf.drain(..8 + len);
                count += 1;
            }
            _ => break,
        }
    }
    (count, acc)
}

fn new_cursor_rfb_batch(rx_buf: &mut Vec<u8>) -> (usize, u64) {
    let mut count = 0usize;
    let mut acc = 0u64;
    let mut cursor = 0usize;
    while cursor < rx_buf.len() {
        match parse_rfb_running_msg(&rx_buf[cursor..]) {
            RfbParseStatus::NeedMore | RfbParseStatus::ProtocolError => break,
            RfbParseStatus::Message { msg, consumed } => {
                cursor += consumed;
                count += 1;
                match msg {
                    RfbClientMsg::SetPixelFormat(Some(fmt)) => {
                        acc = acc.wrapping_add(u64::from(fmt.bpp));
                    }
                    RfbClientMsg::SetPixelFormat(None) => {}
                    RfbClientMsg::FramebufferUpdateRequest { incremental, .. } => {
                        acc = acc.wrapping_add(u64::from(incremental));
                    }
                    RfbClientMsg::KeyEvent { keysym, .. } => {
                        acc = acc.wrapping_add(u64::from(keysym));
                    }
                    RfbClientMsg::PointerEvent { x, y, .. } => {
                        acc = acc.wrapping_add(u64::from(x) ^ (u64::from(y) << 16));
                    }
                    RfbClientMsg::SetEncodings | RfbClientMsg::ClientCutText => {}
                }
            }
        }
    }
    if cursor > 0 {
        rx_buf.drain(..cursor);
    }
    (count, acc)
}

fn legacy_cpu_topology_dom_json(v: &CpuTopologyKernelStatusView<'_>) -> String {
    let mut root: BTreeMap<&str, String> = BTreeMap::new();
    let mut host: BTreeMap<&str, String> = BTreeMap::new();
    host.insert("brand", format!("{:?}", v.brand));
    host.insert("avx2", format!("{}", v.avx2));
    host.insert("fma", format!("{}", v.fma));
    host.insert("phys_cores", format!("{}", v.phys_cores));
    host.insert("unreserved_cores", format!("{}", v.unreserved_cores));
    host.insert("reserved_mask", format!("\"0x{:x}\"", v.reserved_mask));
    host.insert(
        "cpu_c",
        v.cpu_c.map_or_else(|| "null".into(), |c| format!("{c}")),
    );
    host.insert("cpu_mhz", format!("{}", v.cpu_mhz));
    host.insert(
        "cpu_w",
        v.cpu_w.map_or_else(|| "null".into(), |w| format!("{w}")),
    );
    host.insert(
        "fan_duty",
        v.fan_duty.map_or_else(|| "null".into(), |f| format!("{f}")),
    );
    let llm_vec: Vec<u8> = v.llm_plan.map(|p| p.cpus().to_vec()).unwrap_or_default();
    let vr_vec: Vec<u8> = v.vr_plan.map(|p| p.cpus().to_vec()).unwrap_or_default();
    let bg_vec: Vec<u8> = v.bg_plan.map(|p| p.cpus().to_vec()).unwrap_or_default();
    let fmt_u8s = |xs: &[u8]| {
        let items: Vec<String> = xs.iter().map(|x| format!("{x}")).collect();
        format!("[{}]", items.join(","))
    };
    let host_pairs: Vec<String> = host
        .iter()
        .map(|(k, val)| format!("\"{k}\":{val}"))
        .collect();
    root.insert("ok", "true".into());
    root.insert("host", format!("{{{}}}", host_pairs.join(",")));
    root.insert(
        "live_plans",
        format!(
            "{{\"llm_simd_workers\":{},\"realtime_vr_audio\":{},\"background_build_or_pack\":{}}}",
            fmt_u8s(&llm_vec),
            fmt_u8s(&vr_vec),
            fmt_u8s(&bg_vec)
        ),
    );
    root.insert(
        "selftest",
        format!(
            "{{\"runs\":{},\"last\":{}}}",
            v.selftest_runs,
            v.last_report
                .as_ref()
                .map_or_else(|| "null".into(), |r| r.to_json())
        ),
    );
    let pairs: Vec<String> = root
        .iter()
        .map(|(k, val)| format!("\"{k}\":{val}"))
        .collect();
    format!("{{{}}}\n", pairs.join(","))
}

fn legacy_memory_pressure_dom_json(v: &MemoryPressureKernelStatusView) -> String {
    let mut snap: BTreeMap<&str, String> = BTreeMap::new();
    snap.insert("total_ram_mib", format!("{}", v.snapshot.total_ram_mib));
    snap.insert("free_ram_mib", format!("{}", v.snapshot.free_ram_mib));
    snap.insert(
        "free_pct_tenths",
        format!("{}", v.snapshot.free_pct_tenths()),
    );
    snap.insert(
        "model_arena_used_mib",
        format!("{}", v.model_arena_used_mib),
    );
    snap.insert("guest_ram_used_mib", format!("{}", v.guest_ram_used_mib));
    let mut state: BTreeMap<&str, String> = BTreeMap::new();
    state.insert("tier", format!("\"{}\"", v.pressure.tier().as_str()));
    state.insert("transitions", format!("{}", v.pressure.transitions()));
    state.insert(
        "oom_terminations_planned",
        format!("{}", v.pressure.oom_terminations_planned()),
    );
    state.insert(
        "unkillable_exhaustions",
        format!("{}", v.pressure.unkillable_exhaustions()),
    );
    state.insert(
        "planned_actions",
        format!("{}", v.eval.map_or(0, |r| r.action_count)),
    );
    state.insert(
        "deficit_mib",
        format!("{}", v.eval.map_or(0, |r| r.deficit_mib)),
    );
    state.insert(
        "critical_unkillable_exhaustion",
        format!(
            "{}",
            v.eval.is_some_and(|r| r.critical_unkillable_exhaustion)
        ),
    );
    let mut pol: BTreeMap<&str, String> = BTreeMap::new();
    pol.insert(
        "elevated_enter_pct",
        format!("{}", v.policy.elevated_enter_pct),
    );
    pol.insert(
        "elevated_exit_pct",
        format!("{}", v.policy.elevated_exit_pct),
    );
    pol.insert("high_enter_pct", format!("{}", v.policy.high_enter_pct));
    pol.insert("high_exit_pct", format!("{}", v.policy.high_exit_pct));
    pol.insert(
        "critical_enter_pct",
        format!("{}", v.policy.critical_enter_pct),
    );
    pol.insert(
        "critical_exit_pct",
        format!("{}", v.policy.critical_exit_pct),
    );
    pol.insert(
        "max_compressed_pool_pct",
        format!("{}", v.policy.max_compressed_pool_pct),
    );
    pol.insert(
        "default_balloon_floor_pct",
        format!("{}", v.policy.default_balloon_floor_pct),
    );
    pol.insert(
        "max_reclaim_actions",
        format!("{}", v.policy.max_reclaim_actions),
    );
    pol.insert(
        "allow_compression",
        format!("{}", v.policy.allow_compression),
    );
    let join_map = |m: BTreeMap<&str, String>| {
        let items: Vec<String> = m
            .into_iter()
            .map(|(k, val)| format!("\"{k}\":{val}"))
            .collect();
        format!("{{{}}}", items.join(","))
    };
    format!(
        "{{\"ok\":true,\"snapshot\":{},\"state\":{},\"policy\":{},\"selftest\":{{\"runs\":{},\"last\":{}}}}}\n",
        join_map(snap),
        join_map(state),
        join_map(pol),
        v.selftest_runs,
        v.last_report
            .as_ref()
            .map_or_else(|| "null".into(), |r| r.to_json())
    )
}

fn sample_cpu_view<'a>() -> CpuTopologyKernelStatusView<'a> {
    let policy = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::BalancedAuto,
        min_interactive_reserve: 2,
        burst_dwell_ms: 1500,
        max_fan_pct_quiet: 45,
        critical_c: 95,
        smt_for_simd: false,
    };
    let topo = CpuTopology::uniform_smp(8).unwrap();
    let arbiter = CorePoolArbiter::new(topo, policy).unwrap();
    let llm_plan = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 8,
            reserved_mask: 0x03,
            allow_smt_overflow: false,
        })
        .ok();
    let vr_plan = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::RealtimeVrAudio,
            desired_workers: 2,
            reserved_mask: 0x03,
            allow_smt_overflow: false,
        })
        .ok();
    let bg_plan = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: 8,
            reserved_mask: 0x03,
            allow_smt_overflow: false,
        })
        .ok();
    let report = run_cpu_selftest().unwrap();
    CpuTopologyKernelStatusView {
        brand: "AMD Ryzen 7 6800H with Radeon Graphics",
        avx2: true,
        fma: true,
        phys_cores: 8,
        unreserved_cores: 6,
        reserved_mask: 0x03,
        cpu_c: Some(54),
        cpu_mhz: 3650,
        cpu_w: Some(24),
        fan_duty: Some(32),
        policy,
        envelope: policy.acoustic_envelope(),
        llm_plan,
        vr_plan,
        bg_plan,
        selftest_runs: 3,
        last_report: Some(report),
    }
}

fn sample_mem_view() -> MemoryPressureKernelStatusView {
    let policy = MemoryPressurePolicy {
        elevated_enter_pct: 18,
        elevated_exit_pct: 22,
        high_enter_pct: 10,
        high_exit_pct: 14,
        critical_enter_pct: 4,
        critical_exit_pct: 7,
        max_compressed_pool_pct: 12,
        default_balloon_floor_pct: 35,
        max_reclaim_actions: 16,
        allow_compression: true,
    };
    let snapshot = MemorySnapshot {
        total_ram_mib: 16384,
        free_ram_mib: 6144,
        clean_cache_mib: 0,
        llm_optional_cache_mib: 0,
        compressed_pool_used_mib: 0,
    };
    let tenants = [
        TenantMemoryInfo {
            tenant_id: TenantId(1),
            role: TenantRole::HostKernel,
            rss_mib: 512,
            min_working_set_mib: 512,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(2),
            role: TenantRole::LoadedLlmModel,
            rss_mib: 4096,
            min_working_set_mib: 4096,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(3),
            role: TenantRole::BackgroundContainer,
            rss_mib: 2048,
            min_working_set_mib: 1024,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: None,
        },
    ];
    let mut pressure = PressureState::new();
    let mut actions = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS];
    let eval =
        evaluate_pressure_into(&policy, &mut pressure, &snapshot, &tenants, &mut actions).ok();
    let report = run_mem_selftest().unwrap();
    MemoryPressureKernelStatusView {
        snapshot,
        model_arena_used_mib: 4096,
        guest_ram_used_mib: 2048,
        pressure,
        eval,
        policy,
        selftest_runs: 2,
        last_report: Some(report),
    }
}

#[test]
fn fb_bmp_and_rfb_bit_exact_parity() {
    let cases = [
        (
            1u32,
            1u32,
            true,
            ShadowCursorOverlay {
                drawn: true,
                x: 0,
                y: 0,
            },
        ),
        (
            13,
            11,
            false,
            ShadowCursorOverlay {
                drawn: true,
                x: 5,
                y: 3,
            },
        ),
        (
            64,
            48,
            true,
            ShadowCursorOverlay {
                drawn: false,
                x: 0,
                y: 0,
            },
        ),
        (
            64,
            48,
            true,
            ShadowCursorOverlay {
                drawn: true,
                x: 10,
                y: 12,
            },
        ),
        (
            64,
            48,
            false,
            ShadowCursorOverlay {
                drawn: true,
                x: 58,
                y: 40,
            },
        ),
        (
            65,
            49,
            true,
            ShadowCursorOverlay {
                drawn: true,
                x: 1,
                y: 1,
            },
        ),
    ];
    let mut fast_bmp = Vec::new();
    for (idx, &(w, h, is_bgrx, cursor)) in cases.iter().enumerate() {
        let shadow = make_shadow(w, h, idx as u32 + 7);
        let view = ShadowFrameView {
            shadow: &shadow,
            width: w,
            height: h,
            is_bgrx,
            cursor,
        };
        for scale in [1u32, 2, 4, 99] {
            let expected = legacy_encode_bmp(&view, scale);
            assert!(encode_shadow_bmp_into(&view, scale, &mut fast_bmp));
            assert_eq!(
                fast_bmp, expected,
                "BMP mismatch w={w} h={h} is_bgrx={is_bgrx} scale={scale}"
            );
        }

        let formats = [
            RfbPixelFormat::DEFAULT_BGRX32,
            RfbPixelFormat {
                bpp: 32,
                big_endian: true,
                r_max: 255,
                g_max: 255,
                b_max: 255,
                r_shift: 8,
                g_shift: 16,
                b_shift: 24,
            },
            RfbPixelFormat {
                bpp: 16,
                big_endian: false,
                r_max: 31,
                g_max: 63,
                b_max: 31,
                r_shift: 11,
                g_shift: 5,
                b_shift: 0,
            },
            RfbPixelFormat {
                bpp: 16,
                big_endian: true,
                r_max: 31,
                g_max: 31,
                b_max: 31,
                r_shift: 10,
                g_shift: 5,
                b_shift: 0,
            },
            RfbPixelFormat {
                bpp: 8,
                big_endian: false,
                r_max: 7,
                g_max: 7,
                b_max: 3,
                r_shift: 5,
                g_shift: 2,
                b_shift: 0,
            },
        ];
        let rects = [
            PixelRect { x: 0, y: 0, w, h },
            PixelRect {
                x: 4,
                y: 4,
                w: 32,
                h: 32,
            },
            PixelRect {
                x: w.saturating_sub(10),
                y: h.saturating_sub(10),
                w: 32,
                h: 32,
            },
        ];
        for fmt in formats {
            for rect in rects {
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                legacy_encode_rect_rfb(&view, rect, fmt, &mut expected);
                encode_rect_rfb_into(&view, rect, fmt, &mut actual);
                assert_eq!(
                    actual, expected,
                    "RFB mismatch w={w} h={h} bpp={} be={} rect={rect:?}",
                    fmt.bpp, fmt.big_endian
                );
            }
        }
    }

    let shadow = make_shadow(64, 64, 42);
    let no_cur = ShadowFrameView {
        shadow: &shadow,
        width: 64,
        height: 64,
        is_bgrx: true,
        cursor: ShadowCursorOverlay {
            drawn: false,
            x: 8,
            y: 8,
        },
    };
    let with_cur = ShadowFrameView {
        cursor: ShadowCursorOverlay {
            drawn: true,
            x: 8,
            y: 8,
        },
        ..no_cur
    };
    let moved_cur = ShadowFrameView {
        cursor: ShadowCursorOverlay {
            drawn: true,
            x: 9,
            y: 8,
        },
        ..no_cur
    };
    let tile = PixelRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    assert_ne!(
        tile_hash_shadow(&no_cur, tile),
        tile_hash_shadow(&with_cur, tile)
    );
    assert_ne!(
        tile_hash_shadow(&with_cur, tile),
        tile_hash_shadow(&moved_cur, tile)
    );
}

#[test]
fn kvm_rfb_json_remote_virtio_claim_policy_parity() {
    let mut init = Vec::new();
    write_rfb_server_init(&mut init, 1920, 1080, b"CranOS");
    assert_eq!(init.len(), 30);
    assert_eq!(&init[0..2], &1920u16.to_be_bytes());
    assert_eq!(&init[2..4], &1080u16.to_be_bytes());
    assert_eq!(&init[24..], b"CranOS");

    let mut hdr = Vec::new();
    write_rfb_fbu_header(&mut hdr, 5);
    write_rfb_raw_rect_header(&mut hdr, 64, 128, 32, 16);
    assert_eq!(hdr, [0, 0, 0, 5, 0, 64, 0, 128, 0, 32, 0, 16, 0, 0, 0, 0]);

    let bodies = [
        r#"{"type":"mouse","x":640,"y":360,"buttons":1}"#,
        r#"{"type":"key","code":"Enter","down":true,"ctrl":false}"#,
        r#"{"type":"text","text":"hello\nworld\t\"quoted\"\\end"}"#,
        r#"{"type":"scroll","x":120,"y":240,"dy":-3}"#,
    ];
    for body in bodies {
        for key in ["type", "code", "text"] {
            let expected = legacy_json_str(body, key);
            let actual = kvm_json_str_cow(body, key);
            assert_eq!(actual.as_deref(), expected.as_deref());
            if key != "text"
                && let Some(cow) = actual
            {
                assert!(matches!(cow, Cow::Borrowed(_)));
            }
        }
        for key in ["x", "y", "buttons", "dy"] {
            assert_eq!(kvm_json_int(body, key), legacy_json_int(body, key));
        }
        for key in ["down", "ctrl", "alt"] {
            assert_eq!(kvm_json_bool(body, key), legacy_json_bool(body, key));
        }
    }
    assert_eq!(kvm_scale_param("/screen.bmp?scale=1"), 1);
    assert_eq!(kvm_scale_param("/screen.bmp?foo=bar&scale=4&baz=1"), 4);
    assert_eq!(kvm_scale_param("/screen.bmp?scale=2"), 2);
    assert_eq!(kvm_scale_param("/screen.bmp"), 2);

    let pkt = encode_crnw_packet(4, 3, -12, 77);
    assert_eq!(&pkt[0..4], &CRNW_MAGIC);
    assert_eq!(pkt[4], CRNW_PROTO_VERSION);
    assert_eq!(pkt[5], 4);
    assert_eq!(u16::from_le_bytes([pkt[6], pkt[7]]), 3);
    assert_eq!(i32::from_le_bytes([pkt[8], pkt[9], pkt[10], pkt[11]]), -12);
    assert_eq!(i32::from_le_bytes([pkt[12], pkt[13], pkt[14], pkt[15]]), 77);

    let mut crnf = [0u8; 20];
    crnf[0..4].copy_from_slice(&CRNF_MAGIC);
    crnf[4] = CRNW_PROTO_VERSION;
    crnf[5] = CRNF_FMT_BGRA8;
    crnf[8..12].copy_from_slice(&800u32.to_le_bytes());
    crnf[12..16].copy_from_slice(&600u32.to_le_bytes());
    crnf[16..20].copy_from_slice(&42u32.to_le_bytes());
    let parsed = parse_crnf_header(&crnf).unwrap();
    assert!(parsed.is_bgra);
    assert_eq!(parsed.width, 800);
    assert_eq!(parsed.height, 600);
    assert_eq!(parsed.seq, 42);
    assert_eq!(parsed.payload_bytes, 800 * 600 * 4);

    let mut px = [10u8, 20, 30, 255, 1, 2, 3, 4];
    bgra_to_rgba_in_place(&mut px);
    assert_eq!(px, [30, 20, 10, 255, 3, 2, 1, 4]);

    let pull = RemoteWindowPullView {
        width: 1280,
        height: 720,
        seq: 19,
        frames: 20,
        presented: true,
        pull_us: 4321,
        buffer_bytes: 1280 * 720 * 4,
        corner: [1, 2, 3, 255],
        center: [240, 120, 60, 255],
        fnv1a64: 0x00ab_cdef_0123_4567,
    };
    let mut s = String::new();
    write_remote_window_pull_json(&mut s, &pull);
    let expected_pull = format!(
        "{{\"ok\":true,\"connected\":true,\"width\":{},\"height\":{},\"seq\":{},\"frames\":{},\"presented\":{},\"pull_us\":{},\"buffer_bytes\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\"}}\n",
        pull.width,
        pull.height,
        pull.seq,
        pull.frames,
        pull.presented,
        pull.pull_us,
        pull.buffer_bytes,
        pull.corner[0],
        pull.corner[1],
        pull.corner[2],
        pull.corner[3],
        pull.center[0],
        pull.center[1],
        pull.center[2],
        pull.center[3],
        pull.fnv1a64,
    );
    assert_eq!(s, expected_pull);

    s.clear();
    write_remote_window_input_json(&mut s, 3, 2, -15, 42, 99);
    assert_eq!(
        s,
        "{\"ok\":true,\"kind\":3,\"flags\":2,\"a\":-15,\"b\":42,\"events_sent\":99}\n"
    );

    s.clear();
    write_remote_window_status_json(&mut s, None);
    assert_eq!(
        s,
        "{\"ok\":true,\"connected\":false,\"host\":\"\",\"port\":0,\"width\":0,\"height\":0,\"seq\":0,\"frames\":0,\"events_sent\":0,\"last_pull_us\":0,\"buffer_bytes\":0}\n"
    );
    s.clear();
    let status = RemoteWindowStatusView {
        ip: [192, 168, 10, 5],
        port: 5901,
        dst_x: 100,
        dst_y: 80,
        width: 1280,
        height: 720,
        seq: 7,
        frames: 8,
        events_sent: 12,
        last_pull_us: 900,
        buffer_bytes: 3686400,
    };
    write_remote_window_status_json(&mut s, Some(&status));
    assert_eq!(
        s,
        "{\"ok\":true,\"connected\":true,\"host\":\"192.168.10.5\",\"port\":5901,\"x\":100,\"y\":80,\"width\":1280,\"height\":720,\"seq\":7,\"frames\":8,\"events_sent\":12,\"last_pull_us\":900,\"buffer_bytes\":3686400}\n"
    );

    s.clear();
    write_virtio_gpu_probe_json(
        &mut s,
        &VirtioGpuProbeView {
            bus: 0x00,
            dev: 0x0a,
            func: 2,
            display_w: 1920,
            display_h: 1080,
            qsize: 64,
            resource_id: 1,
            present_us: 345,
            flushes: 9,
        },
    );
    assert_eq!(
        s,
        "{\"ok\":true,\"pci\":\"00:0a.2\",\"display_w\":1920,\"display_h\":1080,\"qsize\":64,\"resource_id\":1,\"present_us\":345,\"flushes\":9}\n"
    );

    let mut path_buf = String::new();
    join_volume_path_into("data0", "/docs/readme.txt", &mut path_buf);
    assert_eq!(path_buf, "/data0/docs/readme.txt");
    assert_eq!(claim_path_volume(&path_buf), Some("data0"));
    assert_eq!(
        build_claim_payload("/data0/a.bin", b"XYZ"),
        b"/data0/a.binXYZ"
    );

    let cpu_view = sample_cpu_view();
    let mut cpu_json = String::new();
    let mut scratch = String::new();
    write_cpu_topology_kernel_status_json(&mut cpu_json, &mut scratch, &cpu_view);
    assert!(cpu_json.starts_with(
        "{\"ok\":true,\"version\":1,\"host\":{\"brand\":\"AMD Ryzen 7 6800H with Radeon Graphics\""
    ));
    assert!(cpu_json.contains("\"reserved_mask\":\"0x3\""));
    assert!(cpu_json.contains("\"cpu_c\":54,\"cpu_mhz\":3650,\"cpu_w\":24,\"fan_duty\":32"));
    assert!(cpu_json.contains("\"ryzen_llm_physical_workers\":"));
    assert!(cpu_json.ends_with("}}\n"));

    let mut cpu_st = String::new();
    write_cpu_topology_kernel_selftest_json(
        &mut cpu_st,
        &mut scratch,
        4,
        cpu_view.last_report.as_ref().unwrap(),
    );
    assert!(cpu_st.starts_with("{\"ok\":true,\"version\":1,\"selftest_runs\":4,\"report\":{"));
    assert!(cpu_st.ends_with("}\n"));

    let mem_view = sample_mem_view();
    let mut mem_json = String::new();
    write_memory_pressure_kernel_status_json(&mut mem_json, &mut scratch, &mem_view);
    assert!(mem_json.starts_with(
        "{\"ok\":true,\"version\":1,\"snapshot\":{\"total_ram_mib\":16384,\"free_ram_mib\":6144"
    ));
    assert!(mem_json.contains("\"tier\":\"nominal\""));
    assert!(mem_json.contains("\"hysteresis_verified\":true"));
    assert!(mem_json.ends_with("}}\n"));

    let mut mem_st = String::new();
    write_memory_pressure_kernel_selftest_json(
        &mut mem_st,
        &mut scratch,
        5,
        mem_view.last_report.as_ref().unwrap(),
    );
    assert!(mem_st.starts_with("{\"ok\":true,\"version\":1,\"selftest_runs\":5,\"report\":{"));
    assert!(mem_st.ends_with("}\n"));

    let questions = [
        Question {
            programs: vec![Kept {
                name: "firefox".into(),
                label: Some("Firefox".into()),
                has_password: true,
                has_files: true,
            }],
            starts: Vec::new(),
            is_second: false,
        },
        Question {
            programs: vec![
                Kept {
                    name: "a".into(),
                    label: Some("App A".into()),
                    has_password: false,
                    has_files: false,
                },
                Kept {
                    name: "b".into(),
                    label: Some("App B".into()),
                    has_password: true,
                    has_files: true,
                },
            ],
            starts: Vec::new(),
            is_second: true,
        },
    ];
    let mut t_buf = String::new();
    let mut b_buf = String::new();
    for q in &questions {
        q.write_title_into(&mut t_buf);
        q.write_text_into(&mut b_buf);
        assert_eq!(t_buf, q.title());
        assert_eq!(b_buf, q.text());
    }
    let entries = linux_app::parse(b"disk firefox+web Firefox").unwrap();
    let entry = &entries[0];
    let key = container_key(entry);
    assert!(container_key_eq(entry, &key));
    assert!(!container_key_eq(entry, "other-key"));
}

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut probes = 0usize;

    assert_eq!(parse_rfb_running_msg(&[]), RfbParseStatus::NeedMore);
    probes += 1;
    for op in 0u8..=255 {
        let single = [op];
        let res = parse_rfb_running_msg(&single);
        if matches!(op, 0 | 2 | 3 | 4 | 5 | 6) {
            assert_eq!(res, RfbParseStatus::NeedMore);
        } else {
            assert_eq!(res, RfbParseStatus::ProtocolError);
        }
        probes += 1;
    }

    for trunc_len in 1..20 {
        let mut buf = vec![0u8; trunc_len];
        buf[0] = 0;
        assert_eq!(parse_rfb_running_msg(&buf), RfbParseStatus::NeedMore);
        probes += 1;
    }
    let mut bad_pf = [0u8; 20];
    bad_pf[4] = 24;
    bad_pf[7] = 1;
    assert_eq!(
        parse_rfb_running_msg(&bad_pf),
        RfbParseStatus::Message {
            msg: RfbClientMsg::SetPixelFormat(None),
            consumed: 20
        }
    );
    probes += 1;
    bad_pf[4] = 16;
    bad_pf[7] = 0;
    assert_eq!(
        parse_rfb_running_msg(&bad_pf),
        RfbParseStatus::Message {
            msg: RfbClientMsg::SetPixelFormat(None),
            consumed: 20
        }
    );
    probes += 1;
    bad_pf[4] = 16;
    bad_pf[7] = 1;
    if let RfbParseStatus::Message {
        msg: RfbClientMsg::SetPixelFormat(Some(fmt)),
        consumed: 20,
    } = parse_rfb_running_msg(&bad_pf)
    {
        assert_eq!((fmt.r_max, fmt.g_max, fmt.b_max), (1, 1, 1));
    } else {
        panic!("expected clamped pixel format");
    }
    probes += 1;

    for over in [65537u32, 100_000, u32::MAX] {
        let mut cut = [0u8; 8];
        cut[0] = 6;
        cut[4..8].copy_from_slice(&over.to_be_bytes());
        assert_eq!(parse_rfb_running_msg(&cut), RfbParseStatus::ProtocolError);
        probes += 1;
    }

    for len in 1..100usize {
        let mut enc = vec![0u8; 4 + len * 4 - 1];
        enc[0] = 2;
        enc[2..4].copy_from_slice(&(len as u16).to_be_bytes());
        assert_eq!(parse_rfb_running_msg(&enc), RfbParseStatus::NeedMore);
        probes += 1;
    }

    let mut bmp_out = Vec::new();
    let bad_views = [
        (0u32, 0u32, 0usize),
        (0, 10, 0),
        (10, 0, 0),
        (u32::MAX, u32::MAX, 0),
        (16, 16, 100),
        (16, 16, 300),
    ];
    for &(w, h, len) in &bad_views {
        let sh = vec![0u32; len];
        let view = ShadowFrameView {
            shadow: &sh,
            width: w,
            height: h,
            is_bgrx: true,
            cursor: ShadowCursorOverlay {
                drawn: true,
                x: u32::MAX,
                y: u32::MAX,
            },
        };
        assert!(!encode_shadow_bmp_into(&view, 2, &mut bmp_out));
        let hash = tile_hash_shadow(
            &view,
            PixelRect {
                x: 0,
                y: 0,
                w: 64,
                h: 64,
            },
        );
        if w.checked_mul(h) == Some(len as u32) {
            assert_eq!(hash, 0xcbf2_9ce4_8422_2325);
        } else {
            assert_eq!(hash, 0);
        }
        let before = bmp_out.len();
        encode_rect_rfb_into(
            &view,
            PixelRect {
                x: u32::MAX,
                y: u32::MAX,
                w: u32::MAX,
                h: u32::MAX,
            },
            RfbPixelFormat::DEFAULT_BGRX32,
            &mut bmp_out,
        );
        assert_eq!(bmp_out.len(), before);
        probes += 3;
    }

    for fmt_byte in 0u8..=255 {
        let mut hdr = [0u8; 20];
        hdr[0..4].copy_from_slice(&CRNF_MAGIC);
        hdr[4] = CRNW_PROTO_VERSION;
        hdr[5] = fmt_byte;
        hdr[8..12].copy_from_slice(&64u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&64u32.to_le_bytes());
        let res = parse_crnf_header(&hdr);
        if fmt_byte == CRNF_FMT_BGRA8 || fmt_byte == CRNF_FMT_RGBA8 {
            assert!(res.is_ok());
        } else {
            assert_eq!(res, Err(CrnfHeaderError::UnsupportedFormat(fmt_byte)));
        }
        probes += 1;
    }

    let bad_dims = [
        (0u32, 0u32),
        (0, 100),
        (100, 0),
        (CRNW_MAX_WIDTH + 1, 100),
        (100, CRNW_MAX_HEIGHT + 1),
        (u32::MAX, u32::MAX),
    ];
    for &(w, h) in &bad_dims {
        let mut hdr = [0u8; 20];
        hdr[0..4].copy_from_slice(&CRNF_MAGIC);
        hdr[4] = CRNW_PROTO_VERSION;
        hdr[5] = CRNF_FMT_RGBA8;
        hdr[8..12].copy_from_slice(&w.to_le_bytes());
        hdr[12..16].copy_from_slice(&h.to_le_bytes());
        assert_eq!(
            parse_crnf_header(&hdr),
            Err(CrnfHeaderError::DimensionsOutOfRange {
                width: w,
                height: h
            })
        );
        probes += 1;
    }
    let mut bad_magic = [0u8; 20];
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert_eq!(
        parse_crnf_header(&bad_magic),
        Err(CrnfHeaderError::InvalidHeader)
    );
    probes += 1;

    let mut odd = [1u8, 2, 3, 4, 5, 6, 7];
    bgra_to_rgba_in_place(&mut odd);
    assert_eq!(odd, [3, 2, 1, 4, 5, 6, 7]);
    probes += 1;

    let hostile_json = [
        "",
        "{}",
        r#"{"k":}"#,
        r#"{"k":"unterminated"#,
        r#"{"k":"trailing\"#,
        r#"{"k":99999999999999999999999999999}"#,
        r#"{"k":-}"#,
        r#"{"k":false}"#,
        r#"{"k":tru}"#,
        r#"{"k":null}"#,
        r#"{"k""#,
        r#"{"x":123"#,
    ];
    for body in hostile_json {
        let _ = kvm_json_str_cow(body, "k");
        let _ = kvm_json_int(body, "k");
        let _ = kvm_json_bool(body, "k");
        probes += 3;
    }
    for p in ["", "/", "//", "no-slash", "/v", "/v/a/b"] {
        let _ = claim_path_volume(p);
        let _ = kvm_scale_param(p);
        probes += 2;
    }

    let mut weird_cpu = sample_cpu_view();
    weird_cpu.brand = "CPU \"Quote\" \\ \n\r\t \x01";
    weird_cpu.cpu_c = None;
    weird_cpu.cpu_w = None;
    weird_cpu.fan_duty = None;
    weird_cpu.reserved_mask = u64::MAX;
    weird_cpu.llm_plan = None;
    weird_cpu.vr_plan = None;
    weird_cpu.bg_plan = None;
    weird_cpu.last_report = None;
    let mut out = String::new();
    let mut scratch = String::new();
    write_cpu_topology_kernel_status_json(&mut out, &mut scratch, &weird_cpu);
    assert!(out.contains("\"cpu_c\":null"));
    assert!(out.contains("\"reserved_mask\":\"0xffffffffffffffff\""));
    assert!(out.contains("\"llm_simd_workers\":[]"));
    assert!(out.contains("\"last\":null"));
    probes += 4;

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, got {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_canary_10k() {
    let shadow = make_shadow(64, 48, 123);
    let view = ShadowFrameView {
        shadow: &shadow,
        width: 64,
        height: 48,
        is_bgrx: true,
        cursor: ShadowCursorOverlay {
            drawn: true,
            x: 16,
            y: 12,
        },
    };
    let rect = PixelRect {
        x: 0,
        y: 0,
        w: 64,
        h: 48,
    };
    let fmt16 = RfbPixelFormat {
        bpp: 16,
        big_endian: false,
        r_max: 31,
        g_max: 63,
        b_max: 31,
        r_shift: 11,
        g_shift: 5,
        b_shift: 0,
    };
    let mut bmp_buf = Vec::with_capacity(64 * 48 * 3 + 128);
    let mut rfb_buf = Vec::with_capacity(64 * 48 * 4 + 64);
    let mut json_buf = String::with_capacity(2048);
    let mut scratch = String::with_capacity(512);
    let mut path_buf = String::with_capacity(128);
    let mut title_buf = String::with_capacity(128);
    let mut body_buf = String::with_capacity(256);
    let mut pixels = vec![0x11u8; 256];

    let rfb_wire = [5u8, 1, 0, 120, 0, 240];
    let mut crnf = [0u8; 20];
    crnf[0..4].copy_from_slice(&CRNF_MAGIC);
    crnf[4] = CRNW_PROTO_VERSION;
    crnf[5] = CRNF_FMT_BGRA8;
    crnf[8..12].copy_from_slice(&64u32.to_le_bytes());
    crnf[12..16].copy_from_slice(&64u32.to_le_bytes());

    let pull = RemoteWindowPullView {
        width: 64,
        height: 64,
        seq: 1,
        frames: 2,
        presented: true,
        pull_us: 100,
        buffer_bytes: 16384,
        corner: [1, 2, 3, 255],
        center: [4, 5, 6, 255],
        fnv1a64: 0x1234,
    };
    let rw_status = RemoteWindowStatusView {
        ip: [10, 0, 2, 15],
        port: 5901,
        dst_x: 0,
        dst_y: 0,
        width: 64,
        height: 64,
        seq: 1,
        frames: 2,
        events_sent: 3,
        last_pull_us: 100,
        buffer_bytes: 16384,
    };
    let gpu_probe = VirtioGpuProbeView {
        bus: 0,
        dev: 2,
        func: 0,
        display_w: 1920,
        display_h: 1080,
        qsize: 64,
        resource_id: 1,
        present_us: 250,
        flushes: 5,
    };
    let cpu_view = sample_cpu_view();
    let mem_view = sample_mem_view();
    let question = Question {
        programs: vec![Kept {
            name: "app".into(),
            label: Some("Browser".into()),
            has_password: true,
            has_files: true,
        }],
        starts: Vec::new(),
        is_second: false,
    };
    let input_body = r#"{"type":"mouse","x":320,"y":240,"buttons":1,"down":true}"#;

    let (acc, allocs, deallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            encode_shadow_bmp_into(&view, 2, &mut bmp_buf);
            acc ^= bmp_buf.len() as u64;

            rfb_buf.clear();
            write_rfb_fbu_header(&mut rfb_buf, 1);
            write_rfb_raw_rect_header(&mut rfb_buf, 0, 0, 64, 48);
            encode_rect_rfb_into(&view, rect, fmt16, &mut rfb_buf);
            acc ^= rfb_buf.len() as u64;

            acc ^= tile_hash_shadow(&view, rect);

            if let RfbParseStatus::Message { consumed, .. } = parse_rfb_running_msg(&rfb_wire) {
                acc ^= consumed as u64;
            }
            if let Some(Cow::Borrowed(t)) = kvm_json_str_cow(input_body, "type") {
                acc ^= t.len() as u64;
            }
            acc ^= kvm_json_int(input_body, "x").unwrap_or(0) as u64;
            acc ^= u64::from(kvm_json_bool(input_body, "down"));
            acc ^= u64::from(kvm_scale_param("/screen.bmp?scale=4"));

            let pkt = encode_crnw_packet(2, 0, 10, 20);
            acc ^= u64::from(pkt[5]);
            if let Ok(h) = parse_crnf_header(&crnf) {
                acc ^= h.payload_bytes as u64;
            }
            bgra_to_rgba_in_place(&mut pixels);

            json_buf.clear();
            write_remote_window_pull_json(&mut json_buf, &pull);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_remote_window_input_json(&mut json_buf, 2, 0, 10, 20, 7);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_remote_window_status_json(&mut json_buf, Some(&rw_status));
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_virtio_gpu_probe_json(&mut json_buf, &gpu_probe);
            acc ^= json_buf.len() as u64;

            join_volume_path_into("vol0", "/file.bin", &mut path_buf);
            acc ^= claim_path_volume(&path_buf).map_or(0, str::len) as u64;

            json_buf.clear();
            write_cpu_topology_kernel_status_json(&mut json_buf, &mut scratch, &cpu_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_memory_pressure_kernel_status_json(&mut json_buf, &mut scratch, &mem_view);
            acc ^= json_buf.len() as u64;

            question.write_title_into(&mut title_buf);
            question.write_text_into(&mut body_buf);
            acc ^= (title_buf.len() + body_buf.len()) as u64;
        }
        black_box(acc)
    });
    assert_ne!(acc, u64::MAX);
    assert_eq!(
        (allocs, deallocs, bytes),
        (0, 0, 0),
        "steady-state canary must perform zero allocations"
    );
}

fn run_abab<A, B>(name: &str, iters: usize, mut leg_a: A, mut leg_b: B)
where
    A: FnMut() -> u64,
    B: FnMut() -> u64,
{
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    let run_leg = |f: &mut dyn FnMut() -> u64| -> (f64, u64, usize) {
        let t0 = Instant::now();
        let (h, allocs, _, _) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc = acc.rotate_left(1) ^ black_box(f());
            }
            acc
        });
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (ms, h, allocs)
    };
    let _ = black_box(leg_a());
    let _ = black_box(leg_b());
    let (a1_ms, a1_h, a1_al) = run_leg(&mut leg_a);
    let (b1_ms, b1_h, b1_al) = run_leg(&mut leg_b);
    let (a2_ms, a2_h, a2_al) = run_leg(&mut leg_a);
    let (b2_ms, b2_h, b2_al) = run_leg(&mut leg_b);
    assert_eq!(a1_h, a2_h, "{name}: A checksum mismatch");
    assert_eq!(b1_h, b2_h, "{name}: B checksum mismatch");
    assert_eq!(a1_h, b1_h, "{name}: A vs B parity checksum mismatch");
    assert_ne!(b1_h, 0, "{name}: checksum must be non-zero");
    let a_avg = 0.5 * (a1_ms + a2_ms);
    let b_avg = 0.5 * (b1_ms + b2_ms);
    let speedup = a_avg / b_avg.max(1e-6);
    println!(
        "ABAB {name:<32} A={a1_ms:.2}/{a2_ms:.2}ms (avg {a_avg:.2}ms, {a1_al}/{a2_al} allocs) -> B={b1_ms:.2}/{b2_ms:.2}ms (avg {b_avg:.2}ms, {b1_al}/{b2_al} allocs) speedup={speedup:.2}x hash={b1_h:#018x}"
    );
}

#[test]
fn abab_release_benchmarks() {
    let shadow = make_shadow(320, 180, 99);
    let view = ShadowFrameView {
        shadow: &shadow,
        width: 320,
        height: 180,
        is_bgrx: true,
        cursor: ShadowCursorOverlay {
            drawn: true,
            x: 100,
            y: 80,
        },
    };
    let mut bmp_scratch = Vec::with_capacity(320 * 180 * 3 + 128);
    run_abab(
        "fb_bmp_scale2_320x180",
        300,
        || fnv1a_bytes(&legacy_encode_bmp(&view, 2)),
        || {
            encode_shadow_bmp_into(&view, 2, &mut bmp_scratch);
            fnv1a_bytes(&bmp_scratch)
        },
    );

    let rect = PixelRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let fmt16 = RfbPixelFormat {
        bpp: 16,
        big_endian: false,
        r_max: 31,
        g_max: 63,
        b_max: 31,
        r_shift: 11,
        g_shift: 5,
        b_shift: 0,
    };
    let mut rfb_a = Vec::with_capacity(128 * 128 * 2 + 16);
    let mut rfb_b = Vec::with_capacity(128 * 128 * 2 + 16);
    run_abab(
        "fb_rfb_rect_16bpp_128x128",
        400,
        || {
            rfb_a.clear();
            legacy_encode_rect_rfb(&view, rect, fmt16, &mut rfb_a);
            fnv1a_bytes(&rfb_a)
        },
        || {
            rfb_b.clear();
            encode_rect_rfb_into(&view, rect, fmt16, &mut rfb_b);
            fnv1a_bytes(&rfb_b)
        },
    );

    let mut rfb_template = Vec::new();
    for i in 0..64u16 {
        rfb_template.extend_from_slice(&[5, 1, (i >> 8) as u8, i as u8, 0, (i & 0xFF) as u8]);
        rfb_template.extend_from_slice(&[4, 1, 0, 0, 0, 0, 0, (b'a' + (i % 26) as u8)]);
    }
    let mut rfb_work_a = Vec::with_capacity(rfb_template.len());
    let mut rfb_work_b = Vec::with_capacity(rfb_template.len());
    run_abab(
        "kvm_rfb_rx_batch_128msgs",
        1_000,
        || {
            rfb_work_a.clear();
            rfb_work_a.extend_from_slice(&rfb_template);
            let (c, a) = legacy_drain_rfb_batch(&mut rfb_work_a);
            (c as u64) ^ a
        },
        || {
            rfb_work_b.clear();
            rfb_work_b.extend_from_slice(&rfb_template);
            let (c, a) = new_cursor_rfb_batch(&mut rfb_work_b);
            (c as u64) ^ a
        },
    );

    let input_body = r#"{"type":"mouse","x":960,"y":540,"buttons":1,"down":true,"ctrl":false}"#;
    run_abab(
        "kvm_input_json_parse",
        20_000,
        || {
            let t = legacy_json_str(input_body, "type").unwrap();
            let x = legacy_json_int(input_body, "x").unwrap();
            let y = legacy_json_int(input_body, "y").unwrap();
            let b = legacy_json_int(input_body, "buttons").unwrap();
            let d = legacy_json_bool(input_body, "down");
            (t.len() as u64) ^ (x as u64) ^ ((y as u64) << 12) ^ ((b as u64) << 24) ^ u64::from(d)
        },
        || {
            let t = kvm_json_str_cow(input_body, "type").unwrap();
            let x = kvm_json_int(input_body, "x").unwrap();
            let y = kvm_json_int(input_body, "y").unwrap();
            let b = kvm_json_int(input_body, "buttons").unwrap();
            let d = kvm_json_bool(input_body, "down");
            (t.len() as u64) ^ (x as u64) ^ ((y as u64) << 12) ^ ((b as u64) << 24) ^ u64::from(d)
        },
    );

    let rw_status = RemoteWindowStatusView {
        ip: [192, 168, 1, 42],
        port: 5901,
        dst_x: 120,
        dst_y: 80,
        width: 1280,
        height: 720,
        seq: 44,
        frames: 45,
        events_sent: 100,
        last_pull_us: 1234,
        buffer_bytes: 3686400,
    };
    let gpu_probe = VirtioGpuProbeView {
        bus: 0x00,
        dev: 0x04,
        func: 0,
        display_w: 1920,
        display_h: 1080,
        qsize: 64,
        resource_id: 1,
        present_us: 320,
        flushes: 12,
    };
    let mut json_b = String::with_capacity(512);
    run_abab(
        "rw_virtio_status_json",
        10_000,
        || {
            let ip = format!(
                "{}.{}.{}.{}",
                rw_status.ip[0], rw_status.ip[1], rw_status.ip[2], rw_status.ip[3]
            );
            let s1 = format!(
                "{{\"ok\":true,\"connected\":true,\"host\":\"{}\",\"port\":{},\"x\":{},\"y\":{},\"width\":{},\"height\":{},\"seq\":{},\"frames\":{},\"events_sent\":{},\"last_pull_us\":{},\"buffer_bytes\":{}}}\n",
                ip,
                rw_status.port,
                rw_status.dst_x,
                rw_status.dst_y,
                rw_status.width,
                rw_status.height,
                rw_status.seq,
                rw_status.frames,
                rw_status.events_sent,
                rw_status.last_pull_us,
                rw_status.buffer_bytes,
            );
            let pci = format!(
                "{:02x}:{:02x}.{}",
                gpu_probe.bus, gpu_probe.dev, gpu_probe.func
            );
            let s2 = format!(
                "{{\"ok\":true,\"pci\":\"{}\",\"display_w\":{},\"display_h\":{},\"qsize\":{},\"resource_id\":{},\"present_us\":{},\"flushes\":{}}}\n",
                pci,
                gpu_probe.display_w,
                gpu_probe.display_h,
                gpu_probe.qsize,
                gpu_probe.resource_id,
                gpu_probe.present_us,
                gpu_probe.flushes,
            );
            fnv1a_bytes(s1.as_bytes()) ^ fnv1a_bytes(s2.as_bytes())
        },
        || {
            json_b.clear();
            write_remote_window_status_json(&mut json_b, Some(&rw_status));
            let h1 = fnv1a_bytes(json_b.as_bytes());
            json_b.clear();
            write_virtio_gpu_probe_json(&mut json_b, &gpu_probe);
            h1 ^ fnv1a_bytes(json_b.as_bytes())
        },
    );

    let cpu_view = sample_cpu_view();
    let mem_view = sample_mem_view();
    let mut pol_out = String::with_capacity(2048);
    let mut pol_scratch = String::with_capacity(512);
    run_abab(
        "cpu_mem_policy_status_json",
        3_000,
        || {
            let s1 = legacy_cpu_topology_dom_json(&cpu_view);
            let s2 = legacy_memory_pressure_dom_json(&mem_view);
            let mut h = 0u64;
            for needle in [
                "\"phys_cores\":8",
                "\"reserved_mask\":\"0x3\"",
                "\"ryzen_llm_physical_workers\":",
                "\"total_ram_mib\":16384",
                "\"tier\":\"nominal\"",
                "\"hysteresis_verified\":true",
            ] {
                h = (h << 1) | u64::from(s1.contains(needle) || s2.contains(needle));
            }
            h
        },
        || {
            pol_out.clear();
            write_cpu_topology_kernel_status_json(&mut pol_out, &mut pol_scratch, &cpu_view);
            let mut h = 0u64;
            for needle in [
                "\"phys_cores\":8",
                "\"reserved_mask\":\"0x3\"",
                "\"ryzen_llm_physical_workers\":",
            ] {
                h = (h << 1) | u64::from(pol_out.contains(needle));
            }
            pol_out.clear();
            write_memory_pressure_kernel_status_json(&mut pol_out, &mut pol_scratch, &mem_view);
            for needle in [
                "\"total_ram_mib\":16384",
                "\"tier\":\"nominal\"",
                "\"hysteresis_verified\":true",
            ] {
                h = (h << 1) | u64::from(pol_out.contains(needle));
            }
            h
        },
    );
}
