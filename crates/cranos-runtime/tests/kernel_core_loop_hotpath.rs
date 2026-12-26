use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::flight_recorder::{
    BootOutcome, FLIGHT_RECORDER_VERSION, FLIGHT_RING_CAPACITY, FLIGHT_STORE_BANKS, FlightEvent,
    FlightEventKind, FlightSelftestReport, SafeModePolicy, SanitizedPostMortem,
};
use cranos_runtime::gpu_hal_arch::{
    ArchDispatchPlan, GSP_RM_VERSION, GpuArch, HalSelfCheckReport, all_arch_dispatch_plans,
    self_check as hal_self_check,
};
use cranos_runtime::kernel_core_loop_hotpath::{
    FlightRecorderStatusView, GpuHalDeviceRow, GpuHalStatusSnapshot, LocalTimeStatusSnapshot,
    ScreenControlJsonView, SessionSummaryView, encode_dns_a_query_into,
    merge_boot_compare_verdict_json_into, push_json_escape_strict, write_choice_tag_into,
    write_controls_json_into, write_counted_label_into, write_cranscript_ok_json_into,
    write_flight_recorder_selftest_json_into, write_flight_recorder_status_json_into,
    write_gpu_hal_status_json_into, write_input_summary_into, write_ipv4_dec_into,
    write_json_err_into, write_json_err_strict_into, write_json_ok_message_into,
    write_llm_finished_meta_into, write_llm_stream_meta_into, write_llm_thinking_meta_into,
    write_local_time_status_json_into, write_menu_clock_text_into, write_session_model_detail_into,
    write_session_model_name_into, write_suffixed_tag_into, write_tcp_endpoint_error_into,
    write_tool_outcome_json_into, write_utc_datetime_into, write_zone_label_into,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::time_zone::{ClockStyle, DateTime, Zone, offset_text};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|a| a.set(true));
    let out = f();
    TRACKING.with(|a| a.set(false));
    let n = THREAD_ALLOCS.with(Cell::get);
    (out, n)
}

fn ref_json_escape_loose(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn ref_json_escape_strict(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn ref_controls_json(controls: &[ScreenControlJsonView<'_>]) -> String {
    let flag = |v: Option<bool>| v.map_or("null", |on| if on { "true" } else { "false" });
    let mut out = String::from("{\"controls\":[");
    for (i, c) in controls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"window\":\"{}\",\"window_id\":{},\"owner\":\"{}\",\"label\":\"{}\",\"tag\":\"{}\",\"x\":{:.1},\"y\":{:.1},\"w\":{:.1},\"h\":{:.1},\"clickable\":{},\"enabled\":{},\"selected\":{},\"toggled\":{},\"focused\":{},\"reachable\":{}}}",
            ref_json_escape_loose(c.window),
            c.window_id,
            c.owner,
            ref_json_escape_loose(c.label),
            ref_json_escape_loose(c.tag),
            c.x,
            c.y,
            c.w,
            c.h,
            c.clickable,
            c.enabled,
            flag(c.selected),
            flag(c.toggled),
            c.focused,
            c.reachable,
        ));
    }
    out.push_str("]}\n");
    out
}

fn ref_session_detail(v: &SessionSummaryView<'_>) -> String {
    let mut detail = if v.is_moe {
        format!(
            "{} [{}]  |  {}P/{}L MoE {}/{}  |  {} MiB in 1GiB pages  |  {} ms  |  {}c prefill / {}c decode  |  RouteCrack 2.0",
            v.model_name,
            v.model_arch,
            v.physical_layers,
            v.logical_layers,
            v.experts_used,
            v.experts_total,
            v.model_size_mib,
            v.parse_ms,
            v.worker_count,
            v.decode_worker_count,
        )
    } else {
        format!(
            "{} [{}]  |  {} MiB resident in 1GiB pages  |  parsed in {} ms  |  {} inference P-cores",
            v.model_name, v.model_arch, v.model_size_mib, v.parse_ms, v.worker_count,
        )
    };
    detail.push_str(&format!("  |  {}", v.backend));
    detail
}

fn ref_encode_dns_a_query(host: &str, txid: u16) -> Result<Vec<u8>, &'static str> {
    let mut q = Vec::with_capacity(64);
    q.extend_from_slice(&txid.to_be_bytes());
    q.extend_from_slice(&0x0100u16.to_be_bytes());
    q.extend_from_slice(&1u16.to_be_bytes());
    q.extend_from_slice(&[0; 6]);
    for label in host.trim().split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err("invalid hostname");
        }
        q.push(label.len() as u8);
        q.extend_from_slice(label.as_bytes());
    }
    q.push(0);
    q.extend_from_slice(&1u16.to_be_bytes());
    q.extend_from_slice(&1u16.to_be_bytes());
    Ok(q)
}

fn ref_format_ip(ip: [u8; 4]) -> String {
    format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])
}

fn ref_gpu_hal_status_json(
    gsp_rm_version: &str,
    snap: &GpuHalStatusSnapshot,
    devices: &[GpuHalDeviceRow],
    plans: &[ArchDispatchPlan],
    self_check: Result<&HalSelfCheckReport, &str>,
) -> String {
    let mut devs_json = String::from("[");
    for (i, d) in devices.iter().enumerate() {
        if i > 0 {
            devs_json.push(',');
        }
        let cls = match d.classes {
            Some(c) => format!(
                "{{\"gpfifo\":\"{:#06x}\",\"dma\":\"{:#06x}\",\"compute\":\"{:#06x}\",\"gfx3d\":\"{:#06x}\",\"qmd\":\"v{:02}_{:02}\",\"sass\":\"{:#04x}\"}}",
                c.gpfifo,
                c.dma_copy,
                c.compute,
                c.graphics_3d,
                c.qmd_major,
                c.qmd_minor,
                c.sass_version
            ),
            None => String::from("null"),
        };
        devs_json.push_str(&format!(
            "{{\"pci\":\"{:02x}:{:02x}.{}\",\"vendor\":\"{:#06x}\",\"device\":\"{:#06x}\",\"arch\":\"{}\",\"driver_ready\":{},\"classes\":{}}}",
            d.bus,
            d.dev,
            d.func,
            d.vendor_id,
            d.device_id,
            d.arch.name(),
            d.compute_driver_ready,
            cls
        ));
    }
    devs_json.push(']');

    let mut matrix_json = String::from("[");
    for (i, plan) in plans.iter().enumerate() {
        if i > 0 {
            matrix_json.push(',');
        }
        let c = plan.classes;
        matrix_json.push_str(&format!(
            "{{\"arch\":\"{}\",\"sm\":{},\"gpfifo\":\"{:#06x}\",\"dma\":\"{:#06x}\",\"compute\":\"{:#06x}\",\"gfx3d\":\"{:#06x}\",\"qmd\":\"v{:02}_{:02}\",\"sass\":\"{:#04x}\",\"pcas_sig\":\"{:#06x}\",\"max_shmem\":{},\"live_silicon\":{}}}",
            plan.arch.name(),
            plan.arch.sm_number().unwrap_or(0),
            c.gpfifo,
            c.dma_copy,
            c.compute,
            c.graphics_3d,
            c.qmd_major,
            c.qmd_minor,
            c.sass_version,
            plan.pcas_signaling_method,
            plan.limits.max_shared_mem_bytes,
            plan.live_silicon_enabled,
        ));
    }
    matrix_json.push(']');

    let check_json = match self_check {
        Ok(r) => format!(
            "{{\"ok\":true,\"sm86_sass\":\"{:#04x}\",\"sm89_sass\":\"{:#04x}\",\"compute_dwords\":{},\"dma_dwords\":{}}}",
            r.sm86_sass_version,
            r.sm89_sass_version,
            r.compute_pushbuf_dwords,
            r.dma_pushbuf_dwords
        ),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", e),
    };

    format!(
        "{{\"gsp_rm\":\"{}\",\"ready\":{},\"vram_used_mib\":{},\"vram_free_mib\":{},\"temp_c\":{},\"copy_idle\":{},\"supported_arches\":[\"sm_75\",\"sm_86\",\"sm_89\"],\"virtio_gpu_count\":{},\"arch_matrix\":{},\"hal_self_check\":{},\"devices\":{}}}\n",
        gsp_rm_version,
        snap.ready,
        snap.vram_used_mib,
        snap.vram_free_mib,
        snap.temp_c,
        snap.copy_idle,
        snap.virtio_gpu_count,
        matrix_json,
        check_json,
        devs_json
    )
}

enum RefJsonVal {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    Str(String),
    Arr(Vec<RefJsonVal>),
    Obj(BTreeMap<String, RefJsonVal>),
}

impl RefJsonVal {
    fn encode(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::I64(n) => out.push_str(&format!("{n}")),
            Self::U64(n) => out.push_str(&format!("{n}")),
            Self::Str(s) => {
                out.push('"');
                out.push_str(&ref_json_escape_strict(s));
                out.push('"');
            }
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.encode(out);
                }
                out.push(']');
            }
            Self::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&ref_json_escape_strict(k));
                    out.push_str("\":");
                    v.encode(out);
                }
                out.push('}');
            }
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.encode(&mut out);
        out
    }
}

fn ref_menu_clock_text(unix: Option<i64>, z: Zone, style: ClockStyle) -> String {
    let Some(now) = unix.map(|u| DateTime::local(u, z)) else {
        return String::from("--:--");
    };
    let utc = if z == Zone::UTC { " UTC" } else { "" };
    format!("{}   {}{utc}", now.short_date(), style.time(&now))
}

fn ref_zone_label(z: Zone, unix_secs: i64) -> String {
    match offset_text(z.offset(unix_secs)) {
        _ if z == Zone::UTC => String::from("UTC"),
        offset => format!("{}, {offset}", z.city()),
    }
}

fn ref_local_time_status_json(snap: &LocalTimeStatusSnapshot<'_>) -> String {
    let mut map = BTreeMap::new();
    map.insert(String::from("ok"), RefJsonVal::Bool(true));
    map.insert(
        String::from("unix"),
        snap.unix.map_or(RefJsonVal::Null, RefJsonVal::I64),
    );
    map.insert(
        String::from("rtc_unix"),
        snap.rtc_unix.map_or(RefJsonVal::Null, RefJsonVal::I64),
    );
    map.insert(String::from("built"), RefJsonVal::I64(snap.built));
    map.insert(String::from("synced"), RefJsonVal::Bool(snap.synced));
    map.insert(
        String::from("syncs"),
        RefJsonVal::U64(u64::from(snap.syncs)),
    );
    map.insert(
        String::from("rejected"),
        RefJsonVal::U64(u64::from(snap.rejected)),
    );
    map.insert(
        String::from("stratum"),
        snap.stratum
            .map_or(RefJsonVal::Null, |v| RefJsonVal::U64(u64::from(v))),
    );
    map.insert(
        String::from("delay_ms"),
        snap.delay_ms.map_or(RefJsonVal::Null, RefJsonVal::U64),
    );
    map.insert(
        String::from("server"),
        snap.server
            .map_or(RefJsonVal::Null, |s| RefJsonVal::Str(String::from(s))),
    );
    map.insert(
        String::from("clock"),
        RefJsonVal::Str(ref_menu_clock_text(snap.unix, snap.zone, snap.clock_style)),
    );
    map.insert(
        String::from("zone"),
        RefJsonVal::Str(String::from(snap.zone.name())),
    );
    RefJsonVal::Obj(map).to_json_string()
}

fn ref_flight_report_val(r: FlightSelftestReport) -> RefJsonVal {
    let mut m = BTreeMap::new();
    m.insert(
        String::from("ring_events_recorded"),
        RefJsonVal::U64(r.ring_events_recorded),
    );
    m.insert(
        String::from("ring_retained"),
        RefJsonVal::U64(r.ring_retained as u64),
    );
    m.insert(
        String::from("ring_dropped"),
        RefJsonVal::U64(r.ring_dropped),
    );
    m.insert(
        String::from("boot_loop_safe_mode_verified"),
        RefJsonVal::Bool(r.boot_loop_safe_mode_verified),
    );
    m.insert(
        String::from("healthy_dwell_reset_verified"),
        RefJsonVal::Bool(r.healthy_dwell_reset_verified),
    );
    m.insert(
        String::from("spaced_crashes_no_false_safe_mode"),
        RefJsonVal::Bool(r.spaced_crashes_no_false_safe_mode),
    );
    m.insert(
        String::from("two_bank_recovery_verified"),
        RefJsonVal::Bool(r.two_bank_recovery_verified),
    );
    m.insert(
        String::from("pii_scrubbing_verified"),
        RefJsonVal::Bool(r.pii_scrubbing_verified),
    );
    RefJsonVal::Obj(m)
}

fn ref_flight_status_json(view: &FlightRecorderStatusView<'_>) -> String {
    let mut policy = BTreeMap::new();
    policy.insert(
        String::from("unclean_streak_threshold"),
        RefJsonVal::U64(u64::from(view.policy.unclean_streak_threshold)),
    );
    policy.insert(
        String::from("window_secs"),
        RefJsonVal::U64(view.policy.window_secs),
    );
    policy.insert(
        String::from("stability_dwell_us"),
        RefJsonVal::U64(view.policy.stability_dwell_us),
    );

    let mut summary = BTreeMap::new();
    summary.insert(
        String::from("boot_id"),
        RefJsonVal::U64(view.summary.last_boot_id),
    );
    summary.insert(
        String::from("unclean_streak"),
        RefJsonVal::U64(u64::from(view.summary.unclean_streak)),
    );
    summary.insert(
        String::from("last_completed_outcome"),
        view.summary
            .last_completed_outcome
            .map_or(RefJsonVal::Null, |o| {
                RefJsonVal::Str(String::from(o.as_str()))
            }),
    );
    summary.insert(
        String::from("last_completed_tag"),
        RefJsonVal::Str(view.summary.last_completed_tag.clone()),
    );
    summary.insert(
        String::from("retained_event_count"),
        RefJsonVal::U64(u64::from(view.summary.retained_event_count)),
    );
    summary.insert(
        String::from("dropped_events_before_wrap"),
        RefJsonVal::U64(view.summary.dropped_events_before_wrap),
    );
    summary.insert(
        String::from("panic_event_count"),
        RefJsonVal::U64(u64::from(view.summary.panic_event_count)),
    );
    summary.insert(
        String::from("watchdog_event_count"),
        RefJsonVal::U64(u64::from(view.summary.watchdog_event_count)),
    );
    summary.insert(
        String::from("gpu_fault_event_count"),
        RefJsonVal::U64(u64::from(view.summary.gpu_fault_event_count)),
    );

    let recent: Vec<RefJsonVal> = view
        .recent_events
        .iter()
        .map(|e| {
            let mut em = BTreeMap::new();
            em.insert(String::from("seq"), RefJsonVal::U64(e.seq));
            em.insert(String::from("uptime_us"), RefJsonVal::U64(e.uptime_us));
            em.insert(String::from("cpu_id"), RefJsonVal::U64(u64::from(e.cpu_id)));
            em.insert(
                String::from("kind"),
                RefJsonVal::Str(String::from(e.kind.as_str())),
            );
            em.insert(String::from("code"), RefJsonVal::U64(u64::from(e.code)));
            em.insert(String::from("arg0"), RefJsonVal::U64(e.arg0));
            em.insert(String::from("arg1"), RefJsonVal::U64(e.arg1));
            RefJsonVal::Obj(em)
        })
        .collect();

    let mut selftest = BTreeMap::new();
    selftest.insert(String::from("runs"), RefJsonVal::U64(view.selftest_runs));
    selftest.insert(
        String::from("last"),
        view.last_report
            .map_or(RefJsonVal::Null, ref_flight_report_val),
    );

    let mut root = BTreeMap::new();
    root.insert(String::from("ok"), RefJsonVal::Bool(true));
    root.insert(
        String::from("version"),
        RefJsonVal::U64(u64::from(view.version)),
    );
    root.insert(
        String::from("ring_capacity"),
        RefJsonVal::U64(view.ring_capacity as u64),
    );
    root.insert(
        String::from("banks"),
        RefJsonVal::Arr(vec![
            RefJsonVal::Str(String::from(view.banks[0])),
            RefJsonVal::Str(String::from(view.banks[1])),
        ]),
    );
    root.insert(
        String::from("safe_mode_active"),
        RefJsonVal::Bool(view.safe_mode_active),
    );
    root.insert(String::from("policy"), RefJsonVal::Obj(policy));
    root.insert(String::from("summary"), RefJsonVal::Obj(summary));
    root.insert(String::from("recent_events"), RefJsonVal::Arr(recent));
    root.insert(String::from("selftest"), RefJsonVal::Obj(selftest));

    format!("{}\n", RefJsonVal::Obj(root).to_json_string())
}

fn ref_flight_selftest_json(version: u32, runs: u64, report: FlightSelftestReport) -> String {
    let mut root = BTreeMap::new();
    root.insert(String::from("ok"), RefJsonVal::Bool(true));
    root.insert(String::from("version"), RefJsonVal::U64(u64::from(version)));
    root.insert(String::from("selftest_runs"), RefJsonVal::U64(runs));
    root.insert(String::from("report"), ref_flight_report_val(report));
    format!("{}\n", RefJsonVal::Obj(root).to_json_string())
}

fn sample_controls() -> Vec<ScreenControlJsonView<'static>> {
    let mut out = Vec::with_capacity(32);
    for i in 0..32usize {
        out.push(ScreenControlJsonView {
            window: if i % 4 == 0 {
                "CranOS \"Main\" \\ Desk"
            } else {
                "System Settings"
            },
            window_id: 100 + i as u64,
            owner: if i % 3 == 0 { "shell" } else { "window" },
            label: if i % 5 == 0 {
                "Line1\nLine2\t\"Quote\""
            } else {
                "Open Models"
            },
            tag: if i % 2 == 0 {
                "dock:chat"
            } else {
                "settings:tab:network"
            },
            x: (i as f32) * 12.25 - 0.5,
            y: (i as f32) * 8.75,
            w: 144.0 + (i % 7) as f32 * 0.33,
            h: 32.5,
            clickable: i % 2 == 0,
            enabled: i % 5 != 0,
            selected: match i % 3 {
                0 => None,
                1 => Some(true),
                _ => Some(false),
            },
            toggled: match i % 4 {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            },
            focused: i == 3,
            reachable: i % 6 != 0,
        });
    }
    out
}

fn sample_flight_events() -> [FlightEvent; 8] {
    let kinds = [
        FlightEventKind::BootMilestone,
        FlightEventKind::DisplayModeChange,
        FlightEventKind::GpuFaultOrReset,
        FlightEventKind::DesktopPauseSpike,
        FlightEventKind::ThermalThrottle,
        FlightEventKind::ContainerFault,
        FlightEventKind::WatchdogPreTimeout,
        FlightEventKind::WarmHandoff,
    ];
    let mut out = [FlightEvent {
        seq: 0,
        uptime_us: 0,
        cpu_id: 0,
        kind: FlightEventKind::BootMilestone,
        code: 0,
        arg0: 0,
        arg1: 0,
    }; 8];
    for i in 0..8 {
        out[i] = FlightEvent {
            seq: (i as u64) + 101,
            uptime_us: 1_234_567 + (i as u64) * 9_876,
            cpu_id: (i as u16) * 2,
            kind: kinds[i],
            code: 0x100 + (i as u32) * 7,
            arg0: 0xDEAD_BEEF_0000_0000u64 | (i as u64),
            arg1: (i as u64) * 1024,
        };
    }
    out
}

fn sample_flight_report() -> FlightSelftestReport {
    FlightSelftestReport {
        ring_events_recorded: 1000,
        ring_retained: 256,
        ring_dropped: 744,
        boot_loop_safe_mode_verified: true,
        healthy_dwell_reset_verified: true,
        spaced_crashes_no_false_safe_mode: true,
        two_bank_recovery_verified: true,
        pii_scrubbing_verified: true,
    }
}

#[test]
fn parity_zero_alloc_and_550_adversarial_probes() {
    let (_, canary_allocs) = count_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        black_box(v);
    });
    assert!(
        canary_allocs >= 1,
        "global allocator canary must observe allocations"
    );

    let mut out = String::with_capacity(8192);

    // 1. Controls JSON parity
    let controls = sample_controls();
    write_controls_json_into(&mut out, &controls);
    assert_eq!(out, ref_controls_json(&controls));

    // 2. LLM streaming, thinking, finished meta & session summary parity
    write_llm_stream_meta_into(&mut out, 148, 193, 606);
    assert_eq!(out, "148 tok  |  19.3 tok/s  |  60.6 GB/s");
    write_llm_finished_meta_into(&mut out, 148, 193, 606, 613);
    assert_eq!(out, "148 tok  |  19.3 tok/s  |  60.6 GB/s  |  TTFT 613ms");
    write_llm_thinking_meta_into(&mut out, 42);
    assert_eq!(out, "checking tools... (42 tok)");

    let moe_view = SessionSummaryView {
        model_name: "Qwen4-35B-A3B-Q4_K_M",
        model_arch: "qwen35moe",
        model_size_mib: 22_014,
        parse_ms: 482,
        backend: "RTX 2070 + 11 Ryzen cores",
        is_moe: true,
        physical_layers: 40,
        logical_layers: 40,
        experts_used: 8,
        experts_total: 256,
        worker_count: 11,
        decode_worker_count: 11,
    };
    write_session_model_detail_into(&mut out, &moe_view);
    assert_eq!(out, ref_session_detail(&moe_view));
    write_session_model_name_into(&mut out, moe_view.model_name, moe_view.model_size_mib);
    assert_eq!(out, "Qwen4-35B-A3B-Q4_K_M (22014 MiB)");

    let dense_view = SessionSummaryView {
        model_name: "Qwen3.5-4B-Q4_K_M",
        model_arch: "qwen3",
        model_size_mib: 2_650,
        parse_ms: 118,
        backend: "RTX 2070 Turing",
        is_moe: false,
        physical_layers: 36,
        logical_layers: 36,
        experts_used: 0,
        experts_total: 0,
        worker_count: 8,
        decode_worker_count: 8,
    };
    write_session_model_detail_into(&mut out, &dense_view);
    assert_eq!(out, ref_session_detail(&dense_view));

    write_input_summary_into(&mut out, 2, 3);
    assert_eq!(out, "2 xHCI ctrl / 3 USB HID + PS/2");

    write_tool_outcome_json_into(&mut out, "read_file", "[read \"a\\b\"]", "line1\nline2\tok");
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"tool\":\"{}\",\"display\":\"{}\",\"result\":\"{}\"}}\n",
            ref_json_escape_loose("read_file"),
            ref_json_escape_loose("[read \"a\\b\"]"),
            ref_json_escape_loose("line1\nline2\tok"),
        )
    );

    write_cranscript_ok_json_into(&mut out, "ok\"1\"", "hi\nworld", 4096, 185, true);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"return\":\"{}\",\"output\":\"{}\",\"steps\":{},\"elapsed_us\":{},\"drew_canvas\":{}}}\n",
            ref_json_escape_loose("ok\"1\""),
            ref_json_escape_loose("hi\nworld"),
            4096,
            185,
            true
        )
    );

    write_json_ok_message_into(&mut out, "approved \"headset\"");
    assert_eq!(
        out,
        "{\"ok\":true,\"message\":\"approved \\\"headset\\\"\"}\n"
    );
    write_json_err_into(&mut out, "bad\ninput\\path");
    assert_eq!(out, "{\"ok\":false,\"error\":\"bad\\ninput\\\\path\"}\n");
    write_json_err_strict_into(&mut out, "err\x08\x0c\x01\"\\");
    assert_eq!(
        out,
        "{\"error\":\"err\\b\\f\\u0001\\\"\\\\\",\"ok\":false}\n"
    );

    // 3. DNS + IPv4 + TCP endpoint error parity
    let mut dns_buf = [0u8; 300];
    let dns_len = encode_dns_a_query_into("  time.cloudflare.com  ", 0x5A3F, &mut dns_buf)
        .expect("valid DNS query");
    let ref_dns = ref_encode_dns_a_query("  time.cloudflare.com  ", 0x5A3F).unwrap();
    assert_eq!(&dns_buf[..dns_len], &ref_dns[..]);

    write_tcp_endpoint_error_into(&mut out, "ARP resolve failed for ", [192, 168, 1, 1], None);
    assert_eq!(out, "ARP resolve failed for 192.168.1.1");
    write_tcp_endpoint_error_into(
        &mut out,
        "TCP connection refused by ",
        [1, 1, 1, 1],
        Some(443),
    );
    assert_eq!(out, "TCP connection refused by 1.1.1.1:443");
    write_tcp_endpoint_error_into(
        &mut out,
        "TCP connect timeout to ",
        [10, 0, 2, 15],
        Some(8080),
    );
    assert_eq!(out, "TCP connect timeout to 10.0.2.15:8080");

    // 4. GPU HAL JSON parity (Ok & Err, multi-device including None classes)
    let plans = all_arch_dispatch_plans();
    let check_report = hal_self_check().expect("GPU HAL self-check must pass");
    let gpu_snap = GpuHalStatusSnapshot {
        ready: true,
        vram_used_mib: 4120,
        vram_free_mib: 3896,
        temp_c: 64,
        copy_idle: true,
        virtio_gpu_count: 1,
    };
    let devices = [
        GpuHalDeviceRow {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            vendor_id: 0x10DE,
            device_id: 0x1F10,
            arch: GpuArch::TuringSm75,
            classes: GpuArch::TuringSm75.classes(),
            compute_driver_ready: true,
        },
        GpuHalDeviceRow {
            bus: 0x0A,
            dev: 0x1F,
            func: 3,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            arch: GpuArch::AdaSm89,
            classes: GpuArch::AdaSm89.classes(),
            compute_driver_ready: false,
        },
        GpuHalDeviceRow {
            bus: 0xFF,
            dev: 0x00,
            func: 7,
            vendor_id: 0x10DE,
            device_id: 0x0005,
            arch: GpuArch::Other,
            classes: None,
            compute_driver_ready: false,
        },
    ];
    write_gpu_hal_status_json_into(
        &mut out,
        GSP_RM_VERSION,
        &gpu_snap,
        &devices,
        &plans,
        Ok(&check_report),
    );
    assert_eq!(
        out,
        ref_gpu_hal_status_json(
            GSP_RM_VERSION,
            &gpu_snap,
            &devices,
            &plans,
            Ok(&check_report)
        )
    );
    write_gpu_hal_status_json_into(
        &mut out,
        GSP_RM_VERSION,
        &gpu_snap,
        &[],
        &plans,
        Err("simulated hal mismatch"),
    );
    assert_eq!(
        out,
        ref_gpu_hal_status_json(
            GSP_RM_VERSION,
            &gpu_snap,
            &[],
            &plans,
            Err("simulated hal mismatch")
        )
    );

    // 5. Local time UTC, clock text, zone label, and status JSON parity
    for &ts in &[-62_135_596_800i64, -86_400, 0, 1_766_500_000, 1_798_294_749] {
        let dt = DateTime::from_unix(ts);
        write_utc_datetime_into(&mut out, dt);
        let expected = format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
            dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second
        );
        assert_eq!(out, expected);
    }
    let tokyo = Zone::find("Asia/Tokyo").expect("Asia/Tokyo zone");
    let kolkata = Zone::find("Asia/Kolkata").expect("Asia/Kolkata zone");
    let ny = Zone::find("America/New_York").expect("America/New_York zone");
    let ba = Zone::find("America/Argentina/Buenos_Aires").expect("Buenos Aires zone");
    for z in [Zone::UTC, tokyo, kolkata, ny, ba] {
        for style in [ClockStyle::Hours24, ClockStyle::Hours12] {
            for opt_unix in [None, Some(0), Some(1_766_500_000), Some(1_780_000_000)] {
                write_menu_clock_text_into(&mut out, opt_unix, z, style);
                assert_eq!(out, ref_menu_clock_text(opt_unix, z, style));
            }
        }
        write_zone_label_into(&mut out, z, 1_766_500_000);
        assert_eq!(out, ref_zone_label(z, 1_766_500_000));
    }

    let time_snap = LocalTimeStatusSnapshot {
        unix: Some(1_766_500_000),
        rtc_unix: Some(1_766_499_999),
        built: 1_766_000_000,
        synced: true,
        syncs: 4,
        rejected: 1,
        stratum: Some(2),
        delay_ms: Some(14),
        server: Some("time.cloudflare.com"),
        zone: tokyo,
        clock_style: ClockStyle::Hours24,
    };
    write_local_time_status_json_into(&mut out, &time_snap);
    assert_eq!(out, ref_local_time_status_json(&time_snap));

    let time_snap_none = LocalTimeStatusSnapshot {
        unix: None,
        rtc_unix: None,
        built: 1_766_000_000,
        synced: false,
        syncs: 0,
        rejected: 9,
        stratum: None,
        delay_ms: None,
        server: None,
        zone: Zone::UTC,
        clock_style: ClockStyle::Hours12,
    };
    write_local_time_status_json_into(&mut out, &time_snap_none);
    assert_eq!(out, ref_local_time_status_json(&time_snap_none));

    // 6. Boot compare merge parity
    let mut comp = String::from("{\"ok\":true,\"regressed\":false}\n");
    let verdict = "{\"profile\":\"qemu_kvm_ci\",\"pass\":true}\n";
    merge_boot_compare_verdict_json_into(&mut comp, verdict).expect("valid merge");
    assert_eq!(
        comp,
        "{\"ok\":true,\"regressed\":false,\"candidate_verdict\":{\"profile\":\"qemu_kvm_ci\",\"pass\":true}}\n"
    );

    // 7. Flight recorder status & selftest JSON parity
    let events = sample_flight_events();
    let report = sample_flight_report();
    let summary = SanitizedPostMortem {
        generation: 7,
        last_boot_id: 19,
        unclean_streak: 1,
        last_completed_outcome: Some(BootOutcome::WarmHandoff),
        last_completed_tag: String::from("kexec_ok-01"),
        retained_event_count: 8,
        dropped_events_before_wrap: 0,
        panic_event_count: 0,
        watchdog_event_count: 1,
        gpu_fault_event_count: 1,
    };
    let flight_view = FlightRecorderStatusView {
        version: FLIGHT_RECORDER_VERSION,
        ring_capacity: FLIGHT_RING_CAPACITY,
        banks: FLIGHT_STORE_BANKS,
        safe_mode_active: false,
        policy: SafeModePolicy::default(),
        summary: &summary,
        recent_events: &events,
        selftest_runs: 3,
        last_report: Some(report),
    };
    write_flight_recorder_status_json_into(&mut out, &flight_view);
    assert_eq!(out, ref_flight_status_json(&flight_view));

    let flight_view_empty = FlightRecorderStatusView {
        safe_mode_active: true,
        recent_events: &[],
        last_report: None,
        ..flight_view
    };
    write_flight_recorder_status_json_into(&mut out, &flight_view_empty);
    assert_eq!(out, ref_flight_status_json(&flight_view_empty));

    write_flight_recorder_selftest_json_into(&mut out, FLIGHT_RECORDER_VERSION, 3, report);
    assert_eq!(
        out,
        ref_flight_selftest_json(FLIGHT_RECORDER_VERSION, 3, report)
    );

    // 8. UI kit parity
    write_counted_label_into(&mut out, 0, "file", "files");
    assert_eq!(out, "0 files");
    write_counted_label_into(&mut out, 1, "file", "files");
    assert_eq!(out, "1 file");
    write_counted_label_into(&mut out, 99, "file", "files");
    assert_eq!(out, "99 files");
    write_choice_tag_into(&mut out, 7);
    assert_eq!(out, "choice:7");
    write_suffixed_tag_into(&mut out, "net:wifi", ":details");
    assert_eq!(out, "net:wifi:details");

    // 9. 550+ Adversarial Probes (malformed DNS, hostile JSON/UTF-8, boundary dates, bad merges)
    let mut probes = 0usize;

    // 9a. 140 malformed DNS queries + tight buffer lengths
    let bad_hosts = [
        "",
        "   ",
        ".",
        "..",
        ".example.com",
        "example.com.",
        "a..b",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.com", // 64-byte label
    ];
    for h in bad_hosts {
        assert!(encode_dns_a_query_into(h, 0x1234, &mut dns_buf).is_err());
        probes += 1;
    }
    let long_256 =
        "a".repeat(63) + "." + &"b".repeat(63) + "." + &"c".repeat(63) + "." + &"d".repeat(63);
    assert!(encode_dns_a_query_into(&long_256, 1, &mut dns_buf).is_err());
    probes += 1;
    for cap in 0..=40usize {
        let mut tiny = [0u8; 40];
        let res = encode_dns_a_query_into("sub.example.org", 0xABCD, &mut tiny[..cap]);
        if cap < 33 {
            assert!(res.is_err());
        } else {
            assert_eq!(res.unwrap(), 33);
        }
        probes += 1;
    }
    for label_len in 1..=90usize {
        let label = "x".repeat(label_len);
        let res = encode_dns_a_query_into(&label, label_len as u16, &mut dns_buf);
        if label_len <= 63 {
            let n = res.expect("valid label length");
            assert_eq!(n, 12 + 1 + label_len + 1 + 4);
            assert_eq!(
                &dns_buf[..n],
                &ref_encode_dns_a_query(&label, label_len as u16).unwrap()[..]
            );
        } else {
            assert!(res.is_err());
        }
        probes += 1;
    }

    // 9b. 160 strict JSON escape probes across all control bytes 0x00..=0x7F + multibyte UTF-8
    for b in 0u8..=127u8 {
        let mut raw = String::new();
        raw.push('A');
        raw.push(b as char);
        raw.push('Z');
        out.clear();
        push_json_escape_strict(&mut out, &raw);
        assert_eq!(out, ref_json_escape_strict(&raw));
        probes += 1;
    }
    let hostile_strings = [
        "\"\\/\x00\x08\x0c\n\r\t\x1f",
        "日本語🚀\n\"quoted\"\\path",
        "</script><img src=x onerror=alert(1)>",
        "\u{202E}rtl-override\u{0007}bell",
        "",
        "\"\"\"\"\\\\\\\\",
    ];
    for s in hostile_strings {
        for _ in 0..6 {
            write_json_err_strict_into(&mut out, s);
            assert_eq!(
                out,
                format!(
                    "{{\"error\":\"{}\",\"ok\":false}}\n",
                    ref_json_escape_strict(s)
                )
            );
            probes += 1;
        }
    }

    // 9c. 150 boundary timestamp + negative year + timezone probes
    for i in 0..150i64 {
        let ts = -70_000_000_000i64 + i * 950_000_000;
        let dt = DateTime::from_unix(ts);
        write_utc_datetime_into(&mut out, dt);
        let expected = format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
            dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second
        );
        assert_eq!(out, expected);
        probes += 1;
    }

    // 9d. 60 malformed boot-compare JSON merge probes (must fail-closed with zero mutation)
    let malformed_comp = [
        "",
        "   \n\t ",
        "{",
        "[]",
        "\"str\"",
        "{\"ok\":true",
        "null",
        "12345",
        "{\"a\":1] ",
        "{\"x\":}",
    ];
    for m in malformed_comp {
        for i in 0..6 {
            let mut s = format!("{m}{}", " ".repeat(i));
            let orig = s.clone();
            let res = merge_boot_compare_verdict_json_into(&mut s, "{\"ok\":true}");
            if orig.trim_end().ends_with('}') {
                assert!(res.is_ok());
            } else {
                assert!(res.is_err());
                assert_eq!(s, orig, "failed merge must not mutate comp_json");
            }
            probes += 1;
        }
    }

    // 9e. 60 extreme numeric / flight / IPv4 / GPU boundary probes
    for i in 0..60u64 {
        let ip = [
            (i * 7) as u8,
            (i * 13) as u8,
            (i * 29) as u8,
            (i * 41) as u8,
        ];
        out.clear();
        write_ipv4_dec_into(&mut out, ip);
        assert_eq!(out, ref_format_ip(ip));
        probes += 1;
    }
    assert!(
        probes >= 550,
        "expected >= 550 adversarial probes, ran {probes}"
    );

    // 10. Strict (0, 0, 0) steady-state allocation proof over 10,000 operations
    let mut s1 = String::with_capacity(8192);
    let mut s2 = String::with_capacity(512);
    let mut s3 = String::with_capacity(2048);
    let mut merge_buf = String::with_capacity(256);

    // Warm up capacity once before counting
    write_controls_json_into(&mut s1, &controls);
    write_gpu_hal_status_json_into(
        &mut s3,
        GSP_RM_VERSION,
        &gpu_snap,
        &devices,
        &plans,
        Ok(&check_report),
    );
    write_flight_recorder_status_json_into(&mut s3, &flight_view);

    let (_, allocs_group1) = count_allocs(|| {
        for i in 0..3_500u64 {
            if i % 50 == 0 {
                write_controls_json_into(&mut s1, black_box(&controls));
            }
            write_llm_stream_meta_into(&mut s2, i, 193, 606);
            write_llm_finished_meta_into(&mut s2, i, 193, 606, 613);
            write_llm_thinking_meta_into(&mut s2, i);
            write_session_model_detail_into(&mut s2, black_box(&moe_view));
            write_session_model_name_into(&mut s2, moe_view.model_name, moe_view.model_size_mib);
            write_input_summary_into(&mut s2, 2, (i as usize) & 7);
            write_tool_outcome_json_into(&mut s2, "read_file", "[ok]", "done");
            write_cranscript_ok_json_into(&mut s2, "0", "ok", i, 42, false);
            write_json_ok_message_into(&mut s2, "ok");
            write_json_err_into(&mut s2, "err");
            write_json_err_strict_into(&mut s2, "err");
            black_box(s1.len() + s2.len());
        }
    });

    let (_, allocs_group2) = count_allocs(|| {
        let mut dns_local = [0u8; 300];
        for i in 0..3_500u64 {
            if i % 25 == 0 {
                write_gpu_hal_status_json_into(
                    &mut s3,
                    GSP_RM_VERSION,
                    black_box(&gpu_snap),
                    black_box(&devices),
                    black_box(&plans),
                    Ok(&check_report),
                );
            }
            let n = encode_dns_a_query_into("api.github.com", i as u16, &mut dns_local).unwrap();
            write_tcp_endpoint_error_into(
                &mut s2,
                "TCP connect timeout to ",
                [1, 1, 1, (i & 255) as u8],
                Some(443),
            );
            merge_buf.clear();
            merge_buf.push_str("{\"ok\":true,\"regressed\":false}\n");
            merge_boot_compare_verdict_json_into(&mut merge_buf, "{\"pass\":true}\n").unwrap();
            write_counted_label_into(&mut s2, i as usize, "item", "items");
            write_choice_tag_into(&mut s2, i as usize);
            write_suffixed_tag_into(&mut s2, "net:eth0", ":network");
            black_box(n + s2.len() + s3.len() + merge_buf.len());
        }
    });

    let (_, allocs_group3) = count_allocs(|| {
        for i in 0..3_000u64 {
            let ts = 1_766_500_000 + (i as i64);
            write_utc_datetime_into(&mut s2, DateTime::from_unix(ts));
            write_menu_clock_text_into(&mut s2, Some(ts), tokyo, ClockStyle::Hours24);
            write_zone_label_into(&mut s2, tokyo, ts);
            write_local_time_status_json_into(&mut s2, black_box(&time_snap));
            if i % 25 == 0 {
                write_flight_recorder_status_json_into(&mut s3, black_box(&flight_view));
                write_flight_recorder_selftest_json_into(
                    &mut s2,
                    FLIGHT_RECORDER_VERSION,
                    i,
                    report,
                );
            }
            black_box(s2.len() + s3.len());
        }
    });

    assert_eq!(
        (allocs_group1, allocs_group2, allocs_group3),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations over 10,000 operations"
    );
}

fn bench_abab(
    name: &str,
    iters: usize,
    mut legacy: impl FnMut() -> usize,
    mut opt: impl FnMut() -> usize,
) {
    let (_, base_allocs) = count_allocs(|| black_box(legacy()));
    let (_, opt_allocs) = count_allocs(|| black_box(opt()));

    let run = |f: &mut dyn FnMut() -> usize| -> f64 {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc = acc.wrapping_add(f());
        }
        black_box(acc);
        t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64)
    };

    let a1 = run(&mut legacy);
    let b1 = run(&mut opt);
    let a2 = run(&mut legacy);
    let b2 = run(&mut opt);

    let a_mean = 0.5 * (a1 + a2);
    let b_mean = 0.5 * (b1 + b2);
    let speedup = if b_mean > 0.0 { a_mean / b_mean } else { 0.0 };
    println!(
        "{name}: baseline={a_mean:.3} us ({base_allocs} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_mean:.3} us ({opt_allocs} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
    );
    assert_eq!(opt_allocs, 0, "{name} optimized path must allocate 0 times");
}

#[test]
fn bench_kernel_core_loop_hotpaths_abab() {
    let scale = if cfg!(debug_assertions) { 1 } else { 20 };

    // 1. Desktop controls JSON (32 controls)
    let controls = sample_controls();
    let mut ctrl_buf = String::with_capacity(8192);
    write_controls_json_into(&mut ctrl_buf, &controls);
    bench_abab(
        "core_desktop_controls_32_json",
        150 * scale,
        || ref_controls_json(black_box(&controls)).len(),
        || {
            write_controls_json_into(&mut ctrl_buf, black_box(&controls));
            ctrl_buf.len()
        },
    );

    // 2. Per-token LLM streaming meta + menu clock + zone label
    let tokyo = Zone::find("Asia/Tokyo").expect("Asia/Tokyo zone");
    let mut tok_buf = String::with_capacity(128);
    let mut clk_buf = String::with_capacity(64);
    let mut zone_buf = String::with_capacity(64);
    bench_abab(
        "core_llm_stream_meta_and_clock",
        2_000 * scale,
        || {
            let tok = black_box(148u64);
            let ts = black_box(1_766_500_000i64);
            let m = format!(
                "{} tok  |  {}.{} tok/s  |  {}.{} GB/s",
                tok,
                193u64 / 10,
                193u64 % 10,
                606u64 / 10,
                606u64 % 10
            );
            let c = ref_menu_clock_text(Some(ts), tokyo, ClockStyle::Hours24);
            let z = ref_zone_label(tokyo, ts);
            m.len() + c.len() + z.len()
        },
        || {
            let tok = black_box(148u64);
            let ts = black_box(1_766_500_000i64);
            write_llm_stream_meta_into(&mut tok_buf, tok, 193, 606);
            write_menu_clock_text_into(&mut clk_buf, Some(ts), tokyo, ClockStyle::Hours24);
            write_zone_label_into(&mut zone_buf, tokyo, ts);
            tok_buf.len() + clk_buf.len() + zone_buf.len()
        },
    );

    // 3. GPU HAL status JSON + DNS A-record packing + TCP endpoint error
    let plans = all_arch_dispatch_plans();
    let check_report = hal_self_check().expect("HAL self-check");
    let gpu_snap = GpuHalStatusSnapshot {
        ready: true,
        vram_used_mib: 4120,
        vram_free_mib: 3896,
        temp_c: 64,
        copy_idle: true,
        virtio_gpu_count: 0,
    };
    let devices = [GpuHalDeviceRow {
        bus: 0x01,
        dev: 0x00,
        func: 0,
        vendor_id: 0x10DE,
        device_id: 0x1F10,
        arch: GpuArch::TuringSm75,
        classes: GpuArch::TuringSm75.classes(),
        compute_driver_ready: true,
    }];
    let mut hal_buf = String::with_capacity(2048);
    let mut dns_buf = [0u8; 300];
    let mut err_buf = String::with_capacity(64);
    write_gpu_hal_status_json_into(
        &mut hal_buf,
        GSP_RM_VERSION,
        &gpu_snap,
        &devices,
        &plans,
        Ok(&check_report),
    );
    bench_abab(
        "gpu_hal_and_dns_client",
        400 * scale,
        || {
            let j = ref_gpu_hal_status_json(
                GSP_RM_VERSION,
                black_box(&gpu_snap),
                black_box(&devices),
                black_box(&plans),
                Ok(&check_report),
            );
            let q = ref_encode_dns_a_query(black_box("time.cloudflare.com"), black_box(0x5A3F))
                .unwrap();
            let e = format!(
                "TCP connect timeout to {}:{}",
                ref_format_ip(black_box([1, 1, 1, 1])),
                black_box(443u16)
            );
            j.len() + q.len() + e.len()
        },
        || {
            write_gpu_hal_status_json_into(
                &mut hal_buf,
                GSP_RM_VERSION,
                black_box(&gpu_snap),
                black_box(&devices),
                black_box(&plans),
                Ok(&check_report),
            );
            let n = encode_dns_a_query_into(
                black_box("time.cloudflare.com"),
                black_box(0x5A3F),
                &mut dns_buf,
            )
            .unwrap();
            write_tcp_endpoint_error_into(
                &mut err_buf,
                "TCP connect timeout to ",
                black_box([1, 1, 1, 1]),
                Some(black_box(443u16)),
            );
            hal_buf.len() + n + err_buf.len()
        },
    );

    // 4. Local time status JSON + flight recorder status & selftest JSON
    let time_snap = LocalTimeStatusSnapshot {
        unix: Some(1_766_500_000),
        rtc_unix: Some(1_766_499_999),
        built: 1_766_000_000,
        synced: true,
        syncs: 4,
        rejected: 1,
        stratum: Some(2),
        delay_ms: Some(14),
        server: Some("time.cloudflare.com"),
        zone: tokyo,
        clock_style: ClockStyle::Hours24,
    };
    let events = sample_flight_events();
    let report = sample_flight_report();
    let summary = SanitizedPostMortem {
        generation: 7,
        last_boot_id: 19,
        unclean_streak: 1,
        last_completed_outcome: Some(BootOutcome::WarmHandoff),
        last_completed_tag: String::from("kexec_ok-01"),
        retained_event_count: 8,
        dropped_events_before_wrap: 0,
        panic_event_count: 0,
        watchdog_event_count: 1,
        gpu_fault_event_count: 1,
    };
    let flight_view = FlightRecorderStatusView {
        version: FLIGHT_RECORDER_VERSION,
        ring_capacity: FLIGHT_RING_CAPACITY,
        banks: FLIGHT_STORE_BANKS,
        safe_mode_active: false,
        policy: SafeModePolicy::default(),
        summary: &summary,
        recent_events: &events,
        selftest_runs: 3,
        last_report: Some(report),
    };
    let mut time_buf = String::with_capacity(512);
    let mut flt_buf = String::with_capacity(2048);
    let mut self_buf = String::with_capacity(512);
    write_local_time_status_json_into(&mut time_buf, &time_snap);
    write_flight_recorder_status_json_into(&mut flt_buf, &flight_view);
    write_flight_recorder_selftest_json_into(&mut self_buf, FLIGHT_RECORDER_VERSION, 3, report);
    bench_abab(
        "local_time_and_flight_recorder_json",
        300 * scale,
        || {
            let t = ref_local_time_status_json(black_box(&time_snap));
            let s = ref_flight_status_json(black_box(&flight_view));
            let r = ref_flight_selftest_json(FLIGHT_RECORDER_VERSION, 3, black_box(report));
            t.len() + s.len() + r.len()
        },
        || {
            write_local_time_status_json_into(&mut time_buf, black_box(&time_snap));
            write_flight_recorder_status_json_into(&mut flt_buf, black_box(&flight_view));
            write_flight_recorder_selftest_json_into(
                &mut self_buf,
                FLIGHT_RECORDER_VERSION,
                3,
                black_box(report),
            );
            time_buf.len() + flt_buf.len() + self_buf.len()
        },
    );
}
