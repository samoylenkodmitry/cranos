use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::{prelude::*, text::TextUnit};

use crate::ext4::DiscoveredModel;
use crate::llm_session::{PerfMetrics, SessionPhase};

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub is_user: bool,
    pub text: String,
    pub meta: String,
}

#[derive(Clone, Debug)]
pub struct ModelLoadProgress {
    pub title: String,
    pub path: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub mb_per_sec: u64,
    pub stage: String,
}

#[derive(Clone, Debug)]
pub struct SystemSummary {
    pub cpu_brand: String,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub ram_mib: usize,
    pub arena_mib: usize,
    pub simd_label: String,
    pub huge_pages_1g: bool,
    pub barrier_ns: u64,
    pub gop_res: String,
    pub input_summary: String,
    pub storage_summary: String,
    pub audio_summary: String,
    pub net_summary: String,
    pub model_name: String,
    pub model_detail: String,
    pub has_model: bool,
    pub is_looped: bool,
    pub has_routecrack: bool,
    pub has_tools: bool,
    pub boot_ms: u64,
}

#[derive(Clone, Debug)]
pub enum UiAction {
    SendPrompt(String),
    SendToolPrompt(String),
    StopGeneration,
    ToggleThinking,
    ToggleTools,
    CycleLoopCd,
    CyclePowerProfile,
    ToggleRing0,
    RunRamScript(String),
    RunBenchmark,
    ClearChat,
    OpenModelChooser,
    CloseModelChooser,
    RescanModels,
    LoadModel(usize),
    UnloadModel,
    ToggleTriage,
    RefreshTriage,
    DiagnoseTriageWithLlm,
    Reboot,
}

pub struct UiShared {
    pub sys: SystemSummary,
    pub discovered_models: Vec<DiscoveredModel>,
    pub active_model_idx: Option<usize>,
    pub show_model_chooser: bool,
    pub show_triage: bool,
    pub triage_report: String,
    pub airgap_mode: bool,
    pub loading_progress: Option<ModelLoadProgress>,
    pub load_error: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub ai_scripts: Vec<String>,
    pub draft: String,
    pub phase: SessionPhase,
    pub thinking: bool,
    pub tools_enabled: bool,
    pub ring0_unlocked: bool,
    pub accent_rgb: (u8, u8, u8),
    pub max_gen_tokens: usize,
    pub loopcd_label: &'static str,
    pub power_label: String,
    pub thermal_pill: String,
    pub usb_hid_count: usize,
    pub perf: PerfMetrics,
    pub caret_visible: bool,
    pub actions: Vec<UiAction>,
    pub rev_state: Option<MutableState<u64>>,
    pub scroll_state: Option<ScrollState>,
    pub auto_scroll_requested: bool,
    pub pin_to_bottom: bool,
    pub rev_counter: u64,
}

impl UiShared {
    pub fn new(
        sys: SystemSummary,
        discovered_models: Vec<DiscoveredModel>,
        usb_hid_count: usize,
    ) -> Rc<RefCell<Self>> {
        let default_tools = sys.has_tools;
        let show_chooser = !sys.has_model;
        Rc::new(RefCell::new(Self {
            sys,
            discovered_models,
            active_model_idx: None,
            show_model_chooser: show_chooser,
            show_triage: false,
            triage_report: String::new(),
            airgap_mode: false,
            loading_progress: None,
            load_error: None,
            messages: Vec::new(),
            ai_scripts: Vec::new(),
            draft: String::new(),
            phase: SessionPhase::Idle,
            thinking: false,
            tools_enabled: default_tools,
            ring0_unlocked: false,
            accent_rgb: (56, 189, 248),
            max_gen_tokens: 1536,
            loopcd_label: "OFF",
            power_label: String::from("Auto"),
            thermal_pill: String::new(),
            usb_hid_count,
            perf: PerfMetrics::default(),
            caret_visible: true,
            actions: Vec::new(),
            rev_state: None,
            scroll_state: None,
            auto_scroll_requested: false,
            pin_to_bottom: true,
            rev_counter: 0,
        }))
    }

    pub fn notify(&mut self) {
        self.rev_counter = self.rev_counter.wrapping_add(1);
        if let Some(state) = self.rev_state {
            state.set(self.rev_counter);
        }
    }

    pub fn request_scroll_to_bottom(&mut self, force: bool) {
        if force {
            self.pin_to_bottom = true;
            self.auto_scroll_requested = true;
        } else if self.pin_to_bottom {
            self.auto_scroll_requested = true;
        }
    }

    pub fn scroll_by(&mut self, delta: f32) -> bool {
        if let Some(st) = self.scroll_state {
            let moved = st.dispatch_raw_delta(delta).abs() > 0.1;
            let val = st.value_non_reactive();
            let max = st.max_value();
            self.pin_to_bottom = (max - val) <= 36.0;
            return moved;
        }
        false
    }

    pub fn scroll_to_end(&mut self) -> bool {
        if let Some(st) = self.scroll_state {
            let max = st.max_value();
            let cur = st.value_non_reactive();
            self.pin_to_bottom = true;
            if (max - cur).abs() > 0.5 {
                st.scroll_to(max);
                return true;
            }
        }
        false
    }

    pub fn scroll_to_top(&mut self) -> bool {
        if let Some(st) = self.scroll_state {
            let cur = st.value_non_reactive();
            self.pin_to_bottom = false;
            if cur > 0.5 {
                st.scroll_to(0.0);
                return true;
            }
        }
        false
    }
}

fn txt(color: Color, size: f32) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            ..SpanStyle::default()
        },
        ..TextStyle::default()
    }
}

fn fmt_tenths(x10: u64) -> String {
    format!("{}.{}", x10 / 10, x10 % 10)
}

fn fmt_size_gib(bytes: u64) -> String {
    let mib = bytes / (1024 * 1024);
    if mib >= 1024 {
        let gib_x100 = (bytes * 100) / (1024 * 1024 * 1024);
        format!("{}.{:02} GiB", gib_x100 / 100, gib_x100 % 100)
    } else {
        format!("{} MiB", mib)
    }
}

#[composable]
fn Pill(label: String, bg: Color, fg: Color) {
    Box(
        Modifier::empty()
            .background(bg)
            .rounded_corners(6.0)
            .padding_symmetric(10.0, 4.0),
        BoxSpec::default(),
        move || {
            Text(label.clone(), Modifier::empty(), txt(fg, 12.0));
        },
    );
}

#[composable]
fn ActionBtn(label: String, bg: Color, fg: Color, on_click: impl FnMut() + 'static) {
    Button(
        Modifier::empty()
            .background(bg)
            .rounded_corners(7.0)
            .padding_symmetric(9.0, 7.0),
        ButtonSpec::default(),
        on_click,
        move || {
            Text(label.clone(), Modifier::empty(), txt(fg, 12.0));
        },
    );
}

#[derive(Clone)]
pub struct UiHandle(pub Rc<RefCell<UiShared>>);

impl PartialEq for UiHandle {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[composable]
pub fn CranosApp(handle: UiHandle) {
    let shared = handle.0;
    let rev = rememberMutableStateOf(|| 0u64);
    let scroll_state = remember(|| ScrollState::new(0.0)).with(|s| *s);
    {
        let mut s = shared.borrow_mut();
        if s.rev_state.is_none() {
            s.rev_state = Some(rev);
        }
        if s.scroll_state.is_none() {
            s.scroll_state = Some(scroll_state);
        }
    }
    let _tick = rev.get();

    let (
        sys,
        models,
        active_model_idx,
        show_chooser,
        show_triage,
        triage_report,
        airgap_mode,
        loading_progress,
        load_error,
        messages,
        ai_scripts,
        draft,
        phase,
        thinking,
        tools_enabled,
        ring0_unlocked,
        accent_rgb,
        loopcd_label,
        power_label,
        thermal_pill,
        perf,
        caret,
    ) = {
        let s = shared.borrow();
        (
            s.sys.clone(),
            s.discovered_models.clone(),
            s.active_model_idx,
            s.show_model_chooser,
            s.show_triage,
            s.triage_report.clone(),
            s.airgap_mode,
            s.loading_progress.clone(),
            s.load_error.clone(),
            s.messages.clone(),
            s.ai_scripts.clone(),
            s.draft.clone(),
            s.phase,
            s.thinking,
            s.tools_enabled,
            s.ring0_unlocked,
            s.accent_rgb,
            s.loopcd_label,
            s.power_label.clone(),
            s.thermal_pill.clone(),
            s.perf,
            s.caret_visible,
        )
    };

    let bg_root = Color::from_rgb_u8(10, 14, 23);
    let bg_bar = Color::from_rgb_u8(15, 21, 34);
    let bg_card = Color::from_rgb_u8(17, 24, 39);
    let bg_user = Color::from_rgb_u8(28, 39, 64);
    let border_subtle = Color::from_rgb_u8(34, 46, 70);
    let accent_cyan = Color::from_rgb_u8(accent_rgb.0, accent_rgb.1, accent_rgb.2);
    let accent_green = Color::from_rgb_u8(34, 197, 94);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);
    let accent_rose = Color::from_rgb_u8(244, 63, 94);
    let text_primary = Color::from_rgb_u8(241, 245, 249);
    let text_muted = Color::from_rgb_u8(148, 163, 184);

    let (status_label, status_bg, status_fg) = if let Some(ref lp) = loading_progress {
        let pct = if lp.total_bytes > 0 {
            ((lp.done_bytes * 100) / lp.total_bytes).min(100)
        } else {
            0
        };
        (
            format!("LOADING {}%", pct),
            Color::from_rgb_u8(68, 48, 12),
            accent_amber,
        )
    } else if show_chooser && !sys.has_model {
        (
            String::from("MODEL CHOOSER"),
            Color::from_rgb_u8(22, 42, 68),
            accent_cyan,
        )
    } else if !sys.has_model {
        (
            String::from("NO MODEL"),
            Color::from_rgb_u8(69, 18, 30),
            accent_rose,
        )
    } else {
        match phase {
            SessionPhase::Idle => (
                String::from("READY"),
                Color::from_rgb_u8(16, 56, 36),
                accent_green,
            ),
            SessionPhase::Prefilling {
                done,
                total,
                kv_base,
                is_tool,
            } => (
                if is_tool {
                    format!("TOOL {}/{} (KV {})", done, total, kv_base + done)
                } else if kv_base > 0 {
                    format!("PREFILL +{}/{} (KV {})", done, total, kv_base + done)
                } else {
                    format!("PREFILL {}/{}", done, total)
                },
                Color::from_rgb_u8(68, 48, 12),
                accent_amber,
            ),
            SessionPhase::Generating => (
                String::from("STREAMING"),
                Color::from_rgb_u8(12, 54, 74),
                accent_cyan,
            ),
        }
    };

    Column(
        Modifier::empty().fill_max_size().background(bg_root),
        ColumnSpec::default(),
        move || {
            // 1. Top Bare-Metal OS Telemetry Header
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .background(bg_bar)
                    .padding_symmetric(20.0, 12.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                {
                    let status_label = status_label.clone();
                    let sys = sys.clone();
                    let thermal_pill = thermal_pill.clone();
                    move || {
                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(12.0))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            {
                                let status_label = status_label.clone();
                                let model_name = sys.model_name.clone();
                                move || {
                                    Text("CranOS v0.14", Modifier::empty(), txt(text_primary, 20.0));
                                    Pill(status_label.clone(), status_bg, status_fg);
                                    if airgap_mode {
                                        Pill(
                                            String::from("AIR-GAP"),
                                            Color::from_rgb_u8(88, 22, 36),
                                            accent_amber,
                                        );
                                    }
                                    Text(
                                        model_name.clone(),
                                        Modifier::empty(),
                                        txt(accent_cyan, 14.0),
                                    );
                                }
                            },
                        );

                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            {
                                let has_rc2 = sys.has_routecrack;
                                let thermal_pill = thermal_pill.clone();
                                move || {
                                    if perf.last_tok_per_sec_x10 > 0 {
                                        let rc_suffix = if has_rc2 && perf.spec_drafted > 0 {
                                            format!("  |  RC2 {}%", perf.spec_accept_pct)
                                        } else {
                                            String::new()
                                        };
                                        Pill(
                                            format!(
                                                "{} tok/s  |  {} GB/s  |  TTFT {}ms{}",
                                                fmt_tenths(perf.last_tok_per_sec_x10),
                                                fmt_tenths(perf.last_gb_per_sec_x10),
                                                perf.last_ttft_ms,
                                                rc_suffix
                                            ),
                                            Color::from_rgb_u8(14, 44, 62),
                                            accent_cyan,
                                        );
                                    }
                                    if perf.kv_pos > 0 {
                                        Pill(
                                            format!("CTX {}", perf.kv_pos),
                                            Color::from_rgb_u8(24, 34, 52),
                                            accent_green,
                                        );
                                    }
                                    if !thermal_pill.is_empty() {
                                        Pill(
                                            thermal_pill.clone(),
                                            Color::from_rgb_u8(24, 34, 52),
                                            accent_amber,
                                        );
                                    }
                                }
                            },
                        );
                    }
                },
            );

            Box(
                Modifier::empty()
                    .fill_max_width()
                    .height(1.0)
                    .background(border_subtle),
                BoxSpec::default(),
                || {},
            );

            // 2. Main Scrollable Viewport (Model Chooser OR Chat)
            let shared_body = Rc::clone(&shared);
            let sys_body = sys.clone();
            let msgs_body = messages.clone();
            let models_body = models.clone();
            let lp_body = loading_progress.clone();
            let err_body = load_error.clone();
            let triage_body = triage_report.clone();
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .vertical_scroll(scroll_state, false)
                    .padding_symmetric(28.0, 18.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(14.0)),
                move || {
                    if show_triage && lp_body.is_none() {
                        let s_ref = Rc::clone(&shared_body);
                        let s_ai = Rc::clone(&shared_body);
                        let s_back = Rc::clone(&shared_body);
                        let has_m = sys_body.has_model;
                        let report_c = triage_body.clone();
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(bg_card)
                                .rounded_corners(12.0)
                                .border(1.0, accent_cyan, RoundedCornerShape::uniform(12.0))
                                .padding(20.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                            move || {
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    {
                                        let s_ref = Rc::clone(&s_ref);
                                        let s_ai = Rc::clone(&s_ai);
                                        let s_back = Rc::clone(&s_back);
                                        move || {
                                            Text(
                                                "Hardware Triage & Silicon Forensics (F9)",
                                                Modifier::empty(),
                                                txt(text_primary, 20.0),
                                            );
                                            Row(
                                                Modifier::empty(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                                {
                                                    let s_ref = Rc::clone(&s_ref);
                                                    let s_ai = Rc::clone(&s_ai);
                                                    let s_back = Rc::clone(&s_back);
                                                    move || {
                                                        let sr = Rc::clone(&s_ref);
                                                        let sa = Rc::clone(&s_ai);
                                                        let sb = Rc::clone(&s_back);
                                                        ActionBtn(
                                                            String::from("Refresh"),
                                                            Color::from_rgb_u8(24, 34, 52),
                                                            accent_cyan,
                                                            move || {
                                                                sr.borrow_mut().actions.push(UiAction::RefreshTriage);
                                                            },
                                                        );
                                                        if has_m {
                                                            ActionBtn(
                                                                String::from("Diagnose with Local AI"),
                                                                Color::from_rgb_u8(16, 56, 36),
                                                                accent_green,
                                                                move || {
                                                                    sa.borrow_mut().actions.push(UiAction::DiagnoseTriageWithLlm);
                                                                },
                                                            );
                                                        }
                                                        ActionBtn(
                                                            String::from("Back (Esc)"),
                                                            Color::from_rgb_u8(44, 24, 36),
                                                            accent_rose,
                                                            move || {
                                                                sb.borrow_mut().actions.push(UiAction::ToggleTriage);
                                                            },
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                    },
                                );
                                // Render color-coded priority alerts followed by section cards
                                for line in report_c.lines() {
                                    let trimmed = line.trim_start();
                                    let color = if trimmed.starts_with("[CRITICAL]") {
                                        accent_rose
                                    } else if trimmed.starts_with("[WARN]") {
                                        accent_amber
                                    } else if trimmed.starts_with("[OK]") {
                                        accent_green
                                    } else if trimmed.ends_with(':') && !line.starts_with(' ') {
                                        accent_cyan
                                    } else {
                                        text_muted
                                    };
                                    let sz = if trimmed.starts_with('[') || (trimmed.ends_with(':') && !line.starts_with(' ')) {
                                        14.0
                                    } else {
                                        12.5
                                    };
                                    if !trimmed.is_empty() {
                                        Text(String::from(line), Modifier::empty(), txt(color, sz));
                                    }
                                }
                            },
                        );
                    } else if show_chooser || lp_body.is_some() {
                        // Bare-Metal Hardware Diagnostics Card
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(bg_card)
                                .rounded_corners(12.0)
                                .border(1.0, border_subtle, RoundedCornerShape::uniform(12.0))
                                .padding(20.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                            {
                                let sys_c = sys_body.clone();
                                move || {
                                    Text(
                                        "CranOS Model Chooser — Bare-Metal NVMe SSD Loader (Zero Linux)",
                                        Modifier::empty(),
                                        txt(text_primary, 20.0),
                                    );
                                    Text(
                                        format!(
                                            "CPU: {}  |  {} logical / {} physical  |  SMP barrier: {} ns  |  Boot: {} ms",
                                            sys_c.cpu_brand,
                                            sys_c.logical_cores,
                                            sys_c.physical_cores,
                                            sys_c.barrier_ns,
                                            sys_c.boot_ms
                                        ),
                                        Modifier::empty(),
                                        txt(text_muted, 13.0),
                                    );
                                    Text(
                                        format!(
                                            "RAM: {} MiB{} (Model Arena: {} MiB)  |  Storage: {}  |  Input: {}",
                                            sys_c.ram_mib,
                                            if sys_c.huge_pages_1g { " 1GiB" } else { "" },
                                            sys_c.arena_mib,
                                            sys_c.storage_summary,
                                            sys_c.input_summary,
                                        ),
                                        Modifier::empty(),
                                        txt(text_muted, 13.0),
                                    );
                                    Text(
                                        format!("Network: {}  |  Audio: {}", sys_c.net_summary, sys_c.audio_summary),
                                        Modifier::empty(),
                                        txt(accent_green, 13.0),
                                    );
                                }
                            },
                        );

                        if let Some(ref lp) = lp_body {
                            let pct = if lp.total_bytes > 0 {
                                ((lp.done_bytes as f32) / (lp.total_bytes as f32)).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let pct_int = (pct * 100.0) as u32;
                            let lp_c = lp.clone();
                            Column(
                                Modifier::empty()
                                    .fill_max_width()
                                    .background(Color::from_rgb_u8(15, 29, 48))
                                    .rounded_corners(12.0)
                                    .border(1.0, accent_cyan, RoundedCornerShape::uniform(12.0))
                                    .padding(20.0),
                                ColumnSpec::default()
                                    .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                                move || {
                                    Text(
                                        format!("Loading {} ({}%)", lp_c.title, pct_int),
                                        Modifier::empty(),
                                        txt(text_primary, 18.0),
                                    );
                                    Text(
                                        format!(
                                            "{}  |  {} / {}  |  {} MB/s  |  {}",
                                            lp_c.path,
                                            fmt_size_gib(lp_c.done_bytes),
                                            fmt_size_gib(lp_c.total_bytes),
                                            lp_c.mb_per_sec,
                                            lp_c.stage
                                        ),
                                        Modifier::empty(),
                                        txt(accent_cyan, 14.0),
                                    );
                                    // Graphical NVMe DMA progress bar
                                    Row(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .height(14.0)
                                            .background(Color::from_rgb_u8(20, 30, 48))
                                            .rounded_corners(7.0),
                                        RowSpec::default(),
                                        move || {
                                            let filled_w = (pct.max(0.01)) * 100.0;
                                            let rest_w = ((1.0 - pct).max(0.001)) * 100.0;
                                            Box(
                                                Modifier::empty()
                                                    .weight(filled_w)
                                                    .height(14.0)
                                                    .background(accent_cyan)
                                                    .rounded_corners(7.0),
                                                BoxSpec::default(),
                                                || {},
                                            );
                                            if pct < 0.999 {
                                                Box(
                                                    Modifier::empty()
                                                        .weight(rest_w)
                                                        .height(14.0),
                                                    BoxSpec::default(),
                                                    || {},
                                                );
                                            }
                                        },
                                    );
                                },
                            );
                        }

                        if let Some(ref err) = err_body {
                            let err_s = err.clone();
                            Box(
                                Modifier::empty()
                                    .fill_max_width()
                                    .background(Color::from_rgb_u8(69, 18, 30))
                                    .rounded_corners(10.0)
                                    .padding(14.0),
                                BoxSpec::default(),
                                move || {
                                    Text(
                                        format!("Load error: {}", err_s),
                                        Modifier::empty(),
                                        txt(accent_rose, 14.0),
                                    );
                                },
                            );
                        }

                        Text(
                            if models_body.is_empty() {
                                String::from("No .gguf models found on NVMe ext4 volumes (/cranos, /models, /home/*).")
                            } else {
                                format!(
                                    "Discovered {} GGUF model(s) on SSD (click Load or press 1..{}):",
                                    models_body.len(),
                                    models_body.len().min(9)
                                )
                            },
                            Modifier::empty(),
                            txt(text_muted, 14.0),
                        );

                        for (idx, m) in models_body.iter().enumerate() {
                            let is_active = active_model_idx == Some(idx) && sys_body.has_model;
                            let fits_ram =
                                (m.size_bytes / (1024 * 1024)) as usize <= sys_body.arena_mib;
                            let title = if m.title.is_empty() {
                                m.filename.clone()
                            } else {
                                m.title.clone()
                            };
                            let arch_badge = if m.arch.is_empty() {
                                String::from("gguf")
                            } else {
                                m.arch.clone()
                            };
                            let size_label = fmt_size_gib(m.size_bytes);
                            let path_label = format!("vol{}:{}", m.vol_idx, m.path);
                            let s_load = Rc::clone(&shared_body);
                            let s_chat = Rc::clone(&shared_body);
                            let busy_loading = lp_body.is_some();

                            Row(
                                Modifier::empty()
                                    .fill_max_width()
                                    .background(if is_active {
                                        Color::from_rgb_u8(16, 40, 56)
                                    } else {
                                        bg_card
                                    })
                                    .rounded_corners(10.0)
                                    .border(
                                        1.0,
                                        if is_active { accent_cyan } else { border_subtle },
                                        RoundedCornerShape::uniform(10.0),
                                    )
                                    .padding_symmetric(18.0, 14.0),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Column(
                                        Modifier::empty().weight(1.0),
                                        ColumnSpec::default()
                                            .vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                                        {
                                            let title = title.clone();
                                            let arch_badge = arch_badge.clone();
                                            let size_label = size_label.clone();
                                            let path_label = path_label.clone();
                                            move || {
                                                Row(
                                                    Modifier::empty(),
                                                    RowSpec::default()
                                                        .horizontal_arrangement(
                                                            LinearArrangement::spaced_by(8.0),
                                                        )
                                                        .vertical_alignment(
                                                            VerticalAlignment::CenterVertically,
                                                        ),
                                                    {
                                                        let title = title.clone();
                                                        let arch_badge = arch_badge.clone();
                                                        let size_label = size_label.clone();
                                                        move || {
                                                            Text(
                                                                format!("[{}] {}", idx + 1, title),
                                                                Modifier::empty(),
                                                                txt(text_primary, 16.0),
                                                            );
                                                            Pill(
                                                                arch_badge.clone(),
                                                                Color::from_rgb_u8(24, 38, 60),
                                                                accent_cyan,
                                                            );
                                                            Pill(
                                                                size_label.clone(),
                                                                Color::from_rgb_u8(24, 34, 52),
                                                                if fits_ram {
                                                                    accent_green
                                                                } else {
                                                                    accent_rose
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                                Text(
                                                    path_label.clone(),
                                                    Modifier::empty(),
                                                    txt(text_muted, 13.0),
                                                );
                                            }
                                        },
                                    );

                                    if is_active {
                                        let s_chat_btn = Rc::clone(&s_chat);
                                        ActionBtn(
                                            String::from("Open Chat"),
                                            Color::from_rgb_u8(16, 94, 62),
                                            text_primary,
                                            move || {
                                                s_chat_btn
                                                    .borrow_mut()
                                                    .actions
                                                    .push(UiAction::CloseModelChooser);
                                            },
                                        );
                                    } else if !busy_loading && fits_ram {
                                        let s_load_btn = Rc::clone(&s_load);
                                        ActionBtn(
                                            String::from("Load Model"),
                                            Color::from_rgb_u8(14, 116, 144),
                                            text_primary,
                                            move || {
                                                s_load_btn
                                                    .borrow_mut()
                                                    .actions
                                                    .push(UiAction::LoadModel(idx));
                                            },
                                        );
                                    } else if !fits_ram {
                                        Pill(
                                            String::from("Too large for RAM"),
                                            Color::from_rgb_u8(69, 18, 30),
                                            accent_rose,
                                        );
                                    }
                                },
                            );
                        }
                    } else if msgs_body.is_empty() {
                        // Welcome + Hardware Diagnostics Card (when model loaded)
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(bg_card)
                                .rounded_corners(12.0)
                                .border(1.0, border_subtle, RoundedCornerShape::uniform(12.0))
                                .padding(22.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                            {
                                let sys_c = sys_body.clone();
                                move || {
                                    Text(
                                        "Bare-Metal Rust AI Operating System (Zero Linux)",
                                        Modifier::empty(),
                                        txt(text_primary, 22.0),
                                    );
                                    Text(
                                        format!(
                                            "CPU: {}  |  Cores: {} logical / {} physical  |  SMP barrier: {} ns",
                                            sys_c.cpu_brand,
                                            sys_c.logical_cores,
                                            sys_c.physical_cores,
                                            sys_c.barrier_ns
                                        ),
                                        Modifier::empty(),
                                        txt(text_muted, 14.0),
                                    );
                                    Text(
                                        format!(
                                            "RAM: {} MiB{}  |  Storage: {}  |  Input: {}  |  Boot: {} ms",
                                            sys_c.ram_mib,
                                            if sys_c.huge_pages_1g { " (1GiB pages)" } else { "" },
                                            sys_c.storage_summary,
                                            sys_c.input_summary,
                                            sys_c.boot_ms
                                        ),
                                        Modifier::empty(),
                                        txt(text_muted, 14.0),
                                    );
                                    Text(
                                        format!("LLM: {}", sys_c.model_detail),
                                        Modifier::empty(),
                                        txt(accent_cyan, 14.0),
                                    );
                                    Text(
                                        format!("Network: {}  |  Audio: {}", sys_c.net_summary, sys_c.audio_summary),
                                        Modifier::empty(),
                                        txt(accent_cyan, 13.0),
                                    );
                                    if sys_c.has_tools {
                                        Text(
                                            "Rescue & Net Ring-0 tools: nvme_smart (SMART+GPT), hw_diag (ACPI+memtest), grep_files (ext4 logs/etc), net_diag (DHCP/ping/ARP/port_scan/sniff/HTTP), gpu_info (Turing BAR0/FW), exec_x86 (JIT), run_script, os_tune",
                                            Modifier::empty(),
                                            txt(accent_green, 13.0),
                                        );
                                    }
                                }
                            },
                        );

                        Text(
                            "Quick prompts (click or type below and press Enter):",
                            Modifier::empty(),
                            txt(text_muted, 13.0),
                        );
                        Row(
                            Modifier::empty().fill_max_width(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                            {
                                let s1 = Rc::clone(&shared_body);
                                let s2 = Rc::clone(&shared_body);
                                let s3 = Rc::clone(&shared_body);
                                let s4 = Rc::clone(&shared_body);
                                let s5 = Rc::clone(&shared_body);
                                let has_tools_btn = sys_body.has_tools;
                                move || {
                                    let p1 = String::from(
                                        "Run nvme_smart and gpu_info to audit all SSD SMART wear/errors, GPT partition tables, and GPU silicon status. Summarize any warnings.",
                                    );
                                    let p2 = String::from(
                                        "Run net_diag with action=info and action=arp_scan to inspect my bare-metal Ethernet link, DHCP IP, and live LAN hosts.",
                                    );
                                    let p3 = String::from(
                                        "Run hw_diag with memtest_mb=16 and sys_info to audit ACPI table checksums, RAM integrity, DDR bandwidth, and thermals.",
                                    );
                                    let p4 = String::from(
                                        "Use grep_files on /etc with pattern UUID and read /etc/fstab to inspect the host Linux boot mount configuration.",
                                    );
                                    let s1c = Rc::clone(&s1);
                                    let s2c = Rc::clone(&s2);
                                    let s3c = Rc::clone(&s3);
                                    let s4c = Rc::clone(&s4);
                                    let s5c = Rc::clone(&s5);
                                    if has_tools_btn {
                                        ActionBtn(
                                            String::from("Audit SSD SMART & GPT"),
                                            Color::from_rgb_u8(16, 54, 44),
                                            accent_green,
                                            move || {
                                                s1c.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SendToolPrompt(p1.clone()));
                                            },
                                        );
                                        ActionBtn(
                                            String::from("Scan LAN & Ethernet"),
                                            Color::from_rgb_u8(14, 62, 74),
                                            accent_cyan,
                                            move || {
                                                s2c.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SendToolPrompt(p2.clone()));
                                            },
                                        );
                                        ActionBtn(
                                            String::from("Audit ACPI & Memtest"),
                                            Color::from_rgb_u8(48, 32, 74),
                                            accent_amber,
                                            move || {
                                                s3c.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SendToolPrompt(p3.clone()));
                                            },
                                        );
                                        ActionBtn(
                                            String::from("Inspect Linux /etc/fstab"),
                                            Color::from_rgb_u8(68, 24, 46),
                                            accent_rose,
                                            move || {
                                                s5c.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SendToolPrompt(p4.clone()));
                                            },
                                        );
                                    } else {
                                        ActionBtn(
                                            String::from("Rust binary search"),
                                            Color::from_rgb_u8(22, 34, 54),
                                            text_primary,
                                            move || {
                                                s2c.borrow_mut().actions.push(UiAction::SendPrompt(
                                                    String::from("Write a concise Rust binary search function."),
                                                ));
                                            },
                                        );
                                    }
                                    ActionBtn(
                                        String::from("Speed Benchmark (F2)"),
                                        Color::from_rgb_u8(20, 42, 66),
                                        accent_cyan,
                                        move || {
                                            s4c.borrow_mut().actions.push(UiAction::RunBenchmark);
                                        },
                                    );
                                }
                            },
                        );
                    } else {
                        for (idx, msg) in msgs_body.iter().enumerate() {
                            let is_last = idx + 1 == msgs_body.len();
                            let card_bg = if msg.is_user { bg_user } else { bg_card };
                            let role = if msg.is_user { "YOU" } else { "CRANOS" };
                            let role_color = if msg.is_user { accent_amber } else { accent_cyan };
                            let mut body = msg.text.clone();
                            if !msg.is_user && is_last && phase == SessionPhase::Generating {
                                body.push_str(" |");
                            } else if !msg.is_user
                                && is_last
                                && matches!(phase, SessionPhase::Prefilling { .. })
                                && body.is_empty()
                            {
                                body.push_str("Prefilling prompt across bare-metal P-cores...");
                            }
                            let meta = msg.meta.clone();

                            Column(
                                Modifier::empty()
                                    .fill_max_width()
                                    .background(card_bg)
                                    .rounded_corners(10.0)
                                    .border(1.0, border_subtle, RoundedCornerShape::uniform(10.0))
                                    .padding_symmetric(16.0, 12.0),
                                ColumnSpec::default()
                                    .vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default()
                                            .horizontal_arrangement(LinearArrangement::SpaceBetween),
                                        {
                                            let meta = meta.clone();
                                            move || {
                                                Text(role, Modifier::empty(), txt(role_color, 12.0));
                                                if !meta.is_empty() {
                                                    Text(
                                                        meta.clone(),
                                                        Modifier::empty(),
                                                        txt(text_muted, 12.0),
                                                    );
                                                }
                                            }
                                        },
                                    );
                                    Text(
                                        body.clone(),
                                        Modifier::empty().fill_max_width(),
                                        txt(text_primary, 15.0),
                                    );
                                },
                            );
                        }
                    }
                },
            );

            Box(
                Modifier::empty()
                    .fill_max_width()
                    .height(1.0)
                    .background(border_subtle),
                BoxSpec::default(),
                || {},
            );

            // Dynamic Dock for LLM-authored `/ram/*.cs` apps (only shown when the AI writes apps)
            if !show_chooser && !ai_scripts.is_empty() {
                let shared_dock = Rc::clone(&shared);
                let scripts_dock = ai_scripts.clone();
                Row(
                    Modifier::empty()
                        .fill_max_width()
                        .background(Color::from_rgb_u8(12, 18, 30))
                        .padding_symmetric(20.0, 8.0),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                        .vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        Text("AI-Built Apps:", Modifier::empty(), txt(accent_green, 12.5));
                        for path in scripts_dock.iter().take(8) {
                            let label = path
                                .rsplit('/')
                                .next()
                                .unwrap_or(path.as_str())
                                .to_string();
                            let p_clone = path.clone();
                            let s_dock = Rc::clone(&shared_dock);
                            ActionBtn(
                                format!("Run {}", label),
                                Color::from_rgb_u8(20, 44, 62),
                                accent_cyan,
                                move || {
                                    s_dock
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::RunRamScript(p_clone.clone()));
                                },
                            );
                        }
                    },
                );
            }

            // 3. Bottom Bar (Chooser Controls OR Chat Input Composer)
            let shared_bar = Rc::clone(&shared);
            let draft_bar = draft.clone();
            let power_bar = power_label.clone();
            let has_model_bar = sys.has_model;
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .background(bg_bar)
                    .padding_symmetric(20.0, 14.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    if show_chooser {
                        Box(
                            Modifier::empty().weight(1.0),
                            BoxSpec::default(),
                            move || {
                                Text(
                                    "Pick a discovered GGUF model above to stream from NVMe SSD (keys 1..9 | F5 Power | F10 Reboot)",
                                    Modifier::empty(),
                                    txt(text_muted, 14.0),
                                );
                            },
                        );

                        let s_rescan = Rc::clone(&shared_bar);
                        let s_unload = Rc::clone(&shared_bar);
                        let s_back = Rc::clone(&shared_bar);
                        let s_power = Rc::clone(&shared_bar);
                        let s_reboot = Rc::clone(&shared_bar);

                        ActionBtn(
                            String::from("Rescan SSD"),
                            Color::from_rgb_u8(24, 34, 52),
                            accent_cyan,
                            move || {
                                s_rescan.borrow_mut().actions.push(UiAction::RescanModels);
                            },
                        );
                        if has_model_bar {
                            ActionBtn(
                                String::from("Unload"),
                                Color::from_rgb_u8(54, 34, 24),
                                accent_amber,
                                move || {
                                    s_unload.borrow_mut().actions.push(UiAction::UnloadModel);
                                },
                            );
                            ActionBtn(
                                String::from("Back to Chat"),
                                Color::from_rgb_u8(16, 94, 62),
                                text_primary,
                                move || {
                                    s_back
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::CloseModelChooser);
                                },
                            );
                        }
                        ActionBtn(
                            format!("Pwr: {}", power_bar),
                            Color::from_rgb_u8(24, 34, 52),
                            accent_amber,
                            move || {
                                s_power
                                    .borrow_mut()
                                    .actions
                                    .push(UiAction::CyclePowerProfile);
                            },
                        );
                        ActionBtn(
                            String::from("Reboot"),
                            Color::from_rgb_u8(54, 24, 34),
                            accent_rose,
                            move || {
                                s_reboot.borrow_mut().actions.push(UiAction::Reboot);
                            },
                        );
                        return;
                    }

                    let display_input = if draft_bar.is_empty() {
                        if caret {
                            String::from("| Type a prompt... (Enter send | F1-F10 keys)")
                        } else {
                            String::from("  Type a prompt... (Enter send | F1-F10 keys)")
                        }
                    } else if caret {
                        format!("{}|", draft_bar)
                    } else {
                        draft_bar.clone()
                    };
                    let input_color = if draft_bar.is_empty() {
                        text_muted
                    } else {
                        text_primary
                    };

                    Box(
                        Modifier::empty()
                            .weight(1.0)
                            .background(Color::from_rgb_u8(11, 16, 28))
                            .rounded_corners(8.0)
                            .border(1.0, border_subtle, RoundedCornerShape::uniform(8.0))
                            .padding_symmetric(14.0, 10.0),
                        BoxSpec::default(),
                        move || {
                            Text(display_input.clone(), Modifier::empty(), txt(input_color, 15.0));
                        },
                    );

                    let s_send = Rc::clone(&shared_bar);
                    let s_think = Rc::clone(&shared_bar);
                    let s_tools = Rc::clone(&shared_bar);
                    let s_loopcd = Rc::clone(&shared_bar);
                    let s_power = Rc::clone(&shared_bar);
                    let s_ring0 = Rc::clone(&shared_bar);
                    let s_models = Rc::clone(&shared_bar);
                    let s_triage = Rc::clone(&shared_bar);
                    let s_clear = Rc::clone(&shared_bar);
                    let s_reboot = Rc::clone(&shared_bar);
                    let is_looped_bar = sys.is_looped;
                    let has_tools_bar = sys.has_tools;

                    if phase != SessionPhase::Idle {
                        ActionBtn(
                            String::from("Stop"),
                            Color::from_rgb_u8(120, 24, 44),
                            text_primary,
                            move || {
                                s_send.borrow_mut().actions.push(UiAction::StopGeneration);
                            },
                        );
                    } else {
                        let d_send = draft_bar.clone();
                        ActionBtn(
                            String::from("Send"),
                            Color::from_rgb_u8(14, 116, 144),
                            text_primary,
                            move || {
                                if !d_send.trim().is_empty() {
                                    s_send
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::SendPrompt(d_send.clone()));
                                }
                            },
                        );
                    }

                    ActionBtn(
                        if thinking {
                            String::from("Think: ON")
                        } else {
                            String::from("Think: OFF")
                        },
                        if thinking {
                            Color::from_rgb_u8(56, 42, 110)
                        } else {
                            Color::from_rgb_u8(24, 34, 52)
                        },
                        text_primary,
                        move || {
                            s_think.borrow_mut().actions.push(UiAction::ToggleThinking);
                        },
                    );

                    if has_tools_bar {
                        ActionBtn(
                            if tools_enabled {
                                String::from("Tools: ON")
                            } else {
                                String::from("Tools: OFF")
                            },
                            if tools_enabled {
                                Color::from_rgb_u8(16, 54, 44)
                            } else {
                                Color::from_rgb_u8(24, 34, 52)
                            },
                            if tools_enabled {
                                accent_green
                            } else {
                                text_muted
                            },
                            move || {
                                s_tools.borrow_mut().actions.push(UiAction::ToggleTools);
                            },
                        );
                    }

                    if is_looped_bar {
                        ActionBtn(
                            format!("Loop: {}", loopcd_label),
                            if loopcd_label == "OFF" {
                                Color::from_rgb_u8(24, 34, 52)
                            } else {
                                Color::from_rgb_u8(22, 62, 52)
                            },
                            text_primary,
                            move || {
                                s_loopcd.borrow_mut().actions.push(UiAction::CycleLoopCd);
                            },
                        );
                    }

                    ActionBtn(
                        format!("Pwr: {}", power_bar),
                        Color::from_rgb_u8(24, 34, 52),
                        accent_amber,
                        move || {
                            s_power
                                .borrow_mut()
                                .actions
                                .push(UiAction::CyclePowerProfile);
                        },
                    );

                    ActionBtn(
                        if ring0_unlocked {
                            String::from("R0: ON")
                        } else {
                            String::from("R0: LOCK")
                        },
                        if ring0_unlocked {
                            Color::from_rgb_u8(110, 26, 42)
                        } else {
                            Color::from_rgb_u8(24, 34, 52)
                        },
                        if ring0_unlocked {
                            accent_amber
                        } else {
                            text_muted
                        },
                        move || {
                            s_ring0.borrow_mut().actions.push(UiAction::ToggleRing0);
                        },
                    );

                    ActionBtn(
                        String::from("Models"),
                        Color::from_rgb_u8(24, 34, 52),
                        accent_cyan,
                        move || {
                            s_models
                                .borrow_mut()
                                .actions
                                .push(UiAction::OpenModelChooser);
                        },
                    );

                    ActionBtn(
                        if show_triage {
                            String::from("Triage: ON")
                        } else {
                            String::from("Triage")
                        },
                        if show_triage {
                            Color::from_rgb_u8(16, 54, 68)
                        } else {
                            Color::from_rgb_u8(24, 34, 52)
                        },
                        accent_green,
                        move || {
                            s_triage
                                .borrow_mut()
                                .actions
                                .push(UiAction::ToggleTriage);
                        },
                    );

                    ActionBtn(
                        String::from("Clear"),
                        Color::from_rgb_u8(24, 34, 52),
                        text_muted,
                        move || {
                            s_clear.borrow_mut().actions.push(UiAction::ClearChat);
                        },
                    );

                    ActionBtn(
                        String::from("Reboot"),
                        Color::from_rgb_u8(54, 24, 34),
                        accent_rose,
                        move || {
                            s_reboot.borrow_mut().actions.push(UiAction::Reboot);
                        },
                    );
                },
            );
        },
    );
}
