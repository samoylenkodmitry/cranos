//! Live Jetpack-Compose-style Cranpose UI runtime executed directly inside Cranpose's
//! `Composer`, `SlotTable`, `Modifier`, `Brush`, `DrawScope`, and `GraphicsLayer` pipeline.
//!
//! Scripts live in `/ram/apps/<name>.cp.cs` (automatically included in CranOS workspace
//! persistence) and expose stateful reactive composition with `remember`, `mutable_state`,
//! `derived_state`, `launched_effect`, `spring`, `tween`, `animate_float`, `animate_color`,
//! `animatable`, chainable `Modifier` builders, gradients, custom `Canvas` drawing, and
//! interactive controls.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use cranpose::{
    BasicTextField, CornerRadii, DrawScope, GraphicsLayer, Stroke, TextFieldState, WindowConfig,
    WindowModifierExt, WindowResizeDirection, prelude::*, rememberMutableStateOf,
    text::{FontWeight, TextUnit},
};

use crate::cpu;
use crate::cranscript::{
    self, ScriptClosure, ScriptHost, ScriptProgram, Val, exec_program_hosted,
    invoke_closure_hosted, parse_program,
};
use cranos_shell::controls::{ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{self, palette, radius, size, space, text};

const APP_DIR_PREFIX: &str = "/ram/apps/";
const APP_EXT: &str = ".cp.cs";
const FRAME_STEP_LIMIT: usize = 100_000;
const EVENT_STEP_LIMIT: usize = 50_000;
const DRAW_STEP_LIMIT: usize = 40_000;

const NS_MODIFIER: u32 = 0xFFFF_0001;
const NS_COLOR: u32 = 0xFFFF_0002;
const NS_BRUSH: u32 = 0xFFFF_0003;
const NS_ARRANGEMENT: u32 = 0xFFFF_0004;
const NS_ALIGNMENT: u32 = 0xFFFF_0005;

const TAG_MASK: u32 = 0xFF00_0000;
const IDX_MASK: u32 = 0x00FF_FFFF;
const TAG_STATE: u32 = 0x0100_0000;
const TAG_ANIM: u32 = 0x0200_0000;
const TAG_SCROLL: u32 = 0x0300_0000;
const TAG_TEXT_STATE: u32 = 0x0400_0000;
const TAG_MODIFIER: u32 = 0x1100_0000;
const TAG_COLOR: u32 = 0x1200_0000;
const TAG_BRUSH: u32 = 0x1300_0000;
const TAG_STYLE: u32 = 0x1400_0000;
const TAG_ARRANGEMENT: u32 = 0x1500_0000;
const TAG_ALIGNMENT: u32 = 0x1600_0000;
const TAG_SPEC: u32 = 0x1700_0000;
const TAG_DRAW: u32 = 0x1800_0000;

#[inline]
fn tag_id(tag: u32, idx: usize) -> Val {
    Val::Opaque(tag | ((idx as u32) & IDX_MASK))
}

#[inline]
fn color_rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
    Color::from_rgb_u8(r, g, b).with_alpha(a.clamp(0.0, 1.0))
}

#[inline]
fn rect_xywh(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_origin_size(Point::new(x, y), Size::new(w, h))
}

#[derive(Clone)]
struct ActiveAppSource {
    name: String,
    code: String,
    revision: u64,
}

static ACTIVE_APP: Mutex<Option<ActiveAppSource>> = Mutex::new(None);
static SOURCE_REV: AtomicU64 = AtomicU64::new(1);
static HAS_ACTIVE_ANIMS: AtomicBool = AtomicBool::new(false);
static NEEDS_RECOMPOSE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when the currently displayed Cranpose script has running spring/tween motion.
pub fn has_active_animations() -> bool {
    HAS_ACTIVE_ANIMS.load(Ordering::Acquire)
}

/// Atomically takes the dirty flag raised by asynchronous interactive script callbacks.
pub fn take_needs_recompose() -> bool {
    NEEDS_RECOMPOSE.swap(false, Ordering::AcqRel)
}

/// Returns the active script app name for window chrome telemetry.
pub fn active_app_name() -> String {
    let guard = ACTIVE_APP.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .map(|a| a.name.clone())
        .unwrap_or_else(|| String::from("showcase"))
}

fn sanitize_name(raw: &str) -> Result<String, String> {
    let clean = raw.trim().trim_end_matches(APP_EXT);
    if clean.is_empty() || clean.len() > 40 {
        return Err(String::from("app name must be 1..=40 characters"));
    }
    if !clean
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(String::from("app name allows only ASCII letters, digits, '_' and '-'"));
    }
    Ok(String::from(clean))
}

fn app_ram_path(name: &str) -> String {
    format!("{APP_DIR_PREFIX}{name}{APP_EXT}")
}

/// Lists saved app names stored under `/ram/apps/*.cp.cs`.
pub fn list_saved_apps() -> Vec<String> {
    let mut names: Vec<String> = cranscript::ram_list()
        .into_iter()
        .filter_map(|(path, _)| {
            path.strip_prefix(APP_DIR_PREFIX)
                .and_then(|s| s.strip_suffix(APP_EXT))
                .map(String::from)
        })
        .collect();
    names.sort();
    names
}

/// Check direct control names before publishing a new revision or writing RAM.
/// Include user functions and callbacks, without invoking their bodies in preview.
fn parse_app(code: &str) -> Result<Rc<ScriptProgram>, String> {
    let program = parse_program(code)?;
    program.check_constructors(&[
        "Modifier", "TextStyle", "Column", "Row", "Box", "Card", "Surface",
        "Spacer", "Divider", "Text", "Button", "TextField", "ProgressBar",
        "Slider", "Switch", "Checkbox", "Canvas", "LazyColumn",
    ])?;
    Ok(program)
}

/// Activates the built-in showcase or a named app stored in `/ram/apps/<name>.cp.cs`.
pub fn select_app(name: &str) -> Result<(), String> {
    let code = if name == "showcase" && cranscript::ram_read(&app_ram_path("showcase")).is_none() {
        String::from(STARTER_SHOWCASE)
    } else {
        let clean = sanitize_name(name)?;
        cranscript::ram_read(&app_ram_path(&clean))
            .ok_or_else(|| format!("compose app '{clean}' not found"))?
    };
    parse_app(&code)?;
    let rev = SOURCE_REV.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let mut guard = ACTIVE_APP.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(ActiveAppSource {
        name: String::from(name.trim()),
        code,
        revision: rev,
    });
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
    Ok(())
}

/// Dispatches the `compose_app` agent tool. Returns `(result_text, should_open_window)`.
pub fn handle_tool(
    action: &str,
    name: Option<&str>,
    code: Option<&str>,
) -> (Result<String, String>, bool) {
    match action.trim() {
        "docs" => (Ok(String::from(API_DOCS)), false),
        "check" => {
            let Some(src) = code else {
                return (Err(String::from("missing 'code'")), false);
            };
            let res = parse_app(src).map(|p| format!("ok: parsed {} top-level statements", p.stmt_count()));
            (res, false)
        }
        "list" => {
            let saved = list_saved_apps();
            let active = active_app_name();
            let body = if saved.is_empty() {
                format!("active: {active}\nsaved: (none; built-in 'showcase' available)")
            } else {
                format!("active: {active}\nsaved ({}): {}", saved.len(), saved.join(", "))
            };
            (Ok(body), false)
        }
        "open" => {
            let target = name.unwrap_or("showcase");
            match select_app(target) {
                Ok(()) => (Ok(format!("opened compose app '{target}'")), true),
                Err(e) => (Err(e), false),
            }
        }
        "remove" => {
            let Some(raw) = name else {
                return (Err(String::from("missing 'name'")), false);
            };
            let clean = match sanitize_name(raw) {
                Ok(c) => c,
                Err(e) => return (Err(e), false),
            };
            if cranscript::ram_remove(&app_ram_path(&clean)) {
                let mut guard = ACTIVE_APP.lock().unwrap_or_else(|e| e.into_inner());
                if guard.as_ref().is_some_and(|a| a.name == clean) {
                    *guard = None;
                    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
                }
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
                (Ok(format!("removed compose app '{clean}'")), false)
            } else {
                (Err(format!("compose app '{clean}' not found")), false)
            }
        }
        "run" => {
            let Some(src) = code else {
                return (Err(String::from("missing 'code'")), false);
            };
            let clean = match sanitize_name(name.unwrap_or("app")) {
                Ok(c) => c,
                Err(e) => return (Err(e), false),
            };
            let stmts = match parse_app(src) {
                Ok(p) => p.stmt_count(),
                Err(e) => return (Err(format!("parse error: {e}")), false),
            };
            let path = app_ram_path(&clean);
            if let Err(e) = cranscript::ram_write(&path, src) {
                return (Err(String::from(e)), false);
            }
            let rev = SOURCE_REV.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
            let mut guard = ACTIVE_APP.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(ActiveAppSource {
                name: clean.clone(),
                code: String::from(src),
                revision: rev,
            });
            NEEDS_RECOMPOSE.store(true, Ordering::Release);
            (
                Ok(format!(
                    "validated '{clean}' ({stmts} statements), saved to {path}, requested Cranpose Apps window."
                )),
                true,
            )
        }
        other => (
            Err(format!("unknown action '{other}' (expected docs, run, check, list, open, remove)")),
            false,
        ),
    }
}

#[derive(Clone, Copy)]
enum EasingKind {
    Linear,
    Ease,
    EaseIn,
    EaseOut,
    EaseInOut,
    FastOutSlowIn,
}

impl EasingKind {
    fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Self::Linear,
            "ease" => Self::Ease,
            "ease_in" | "easein" => Self::EaseIn,
            "ease_out" | "easeout" => Self::EaseOut,
            "ease_in_out" | "easeinout" => Self::EaseInOut,
            _ => Self::FastOutSlowIn,
        }
    }

    fn eval(self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Ease => cubic_bezier_y(0.25, 0.1, 0.25, 1.0, u),
            Self::EaseIn => cubic_bezier_y(0.42, 0.0, 1.0, 1.0, u),
            Self::EaseOut => cubic_bezier_y(0.0, 0.0, 0.58, 1.0, u),
            Self::EaseInOut => cubic_bezier_y(0.42, 0.0, 0.58, 1.0, u),
            Self::FastOutSlowIn => cubic_bezier_y(0.4, 0.0, 0.2, 1.0, u),
        }
    }
}

fn cubic_bezier_y(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    let mut s = x;
    for _ in 0..5 {
        let inv = 1.0 - s;
        let bx = 3.0 * inv * inv * s * x1 + 3.0 * inv * s * s * x2 + s * s * s;
        let dbx = 3.0 * inv * inv * x1 + 6.0 * inv * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2);
        if dbx.abs() < 1e-5 {
            break;
        }
        s = (s - (bx - x) / dbx).clamp(0.0, 1.0);
    }
    let inv = 1.0 - s;
    3.0 * inv * inv * s * y1 + 3.0 * inv * s * s * y2 + s * s * s
}

#[derive(Clone, Copy)]
enum AnimSpec {
    Spring { damping_ratio: f32, stiffness: f32 },
    Tween { duration_s: f32, easing: EasingKind },
}

impl Default for AnimSpec {
    fn default() -> Self {
        Self::Spring {
            damping_ratio: 0.75,
            stiffness: 400.0,
        }
    }
}

struct AnimTrack {
    value: f32,
    velocity: f32,
    start: f32,
    target: f32,
    elapsed_s: f32,
    spec: AnimSpec,
    running: bool,
}

impl AnimTrack {
    fn new(initial: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            start: initial,
            target: initial,
            elapsed_s: 0.0,
            spec: AnimSpec::default(),
            running: false,
        }
    }

    fn snap_to(&mut self, v: f32) {
        self.value = v;
        self.velocity = 0.0;
        self.start = v;
        self.target = v;
        self.elapsed_s = 0.0;
        self.running = false;
    }

    fn animate_to(&mut self, target: f32, spec: AnimSpec) {
        if (self.target - target).abs() < 1e-4 && (self.value - target).abs() < 1e-4 {
            self.running = false;
            return;
        }
        if (self.target - target).abs() >= 1e-4 || !self.running {
            self.start = self.value;
            self.target = target;
            self.elapsed_s = 0.0;
            self.spec = spec;
            self.running = true;
        }
    }

    fn step(&mut self, dt_s: f32) -> bool {
        if !self.running {
            return false;
        }
        match self.spec {
            AnimSpec::Tween { duration_s, easing } => {
                if duration_s <= 1e-4 {
                    self.snap_to(self.target);
                    return false;
                }
                self.elapsed_s += dt_s;
                let t = (self.elapsed_s / duration_s).clamp(0.0, 1.0);
                self.value = self.start + (self.target - self.start) * easing.eval(t);
                if t >= 1.0 {
                    self.snap_to(self.target);
                }
            }
            AnimSpec::Spring {
                damping_ratio,
                stiffness,
            } => {
                let k = stiffness.clamp(1.0, 10_000.0);
                let zeta = damping_ratio.clamp(0.05, 4.0);
                let c = 2.0 * zeta * libm::sqrtf(k);
                let substeps = ((dt_s / 0.004).ceil() as usize).clamp(1, 16);
                let h = dt_s / (substeps as f32);
                for _ in 0..substeps {
                    let disp = self.value - self.target;
                    let accel = -k * disp - c * self.velocity;
                    self.velocity += accel * h;
                    self.value += self.velocity * h;
                }
                if (self.value - self.target).abs() < 0.001 && self.velocity.abs() < 0.01 {
                    self.snap_to(self.target);
                }
            }
        }
        self.running
    }
}

struct PersistentStore {
    revision: u64,
    program: Option<Rc<ScriptProgram>>,
    last_error: Option<String>,
    start_ns: u64,
    last_frame_ns: u64,
    frame_time_s: f32,
    remembers: Vec<(String, Val)>,
    effects: Vec<(String, String)>,
    states: Vec<Val>,
    anims: Vec<AnimTrack>,
    color_anims: Vec<(String, [AnimTrack; 4])>,
    scrolls: Vec<ScrollState>,
    text_states: Vec<TextFieldState>,
}

impl PersistentStore {
    fn new() -> Self {
        let now = cpu::now_nanos();
        Self {
            revision: 0,
            program: None,
            last_error: None,
            start_ns: now,
            last_frame_ns: now,
            frame_time_s: 0.0,
            remembers: Vec::new(),
            effects: Vec::new(),
            states: Vec::new(),
            anims: Vec::new(),
            color_anims: Vec::new(),
            scrolls: Vec::new(),
            text_states: Vec::new(),
        }
    }

    fn reset_for(&mut self, rev: u64, code: &str) {
        self.revision = rev;
        self.remembers.clear();
        self.effects.clear();
        self.states.clear();
        self.anims.clear();
        self.color_anims.clear();
        self.scrolls.clear();
        self.text_states.clear();
        let now = cpu::now_nanos();
        self.start_ns = now;
        self.last_frame_ns = now;
        self.frame_time_s = 0.0;
        match parse_app(code) {
            Ok(prog) => {
                self.program = Some(prog);
                self.last_error = None;
            }
            Err(err) => {
                self.program = None;
                self.last_error = Some(err);
            }
        }
    }

    fn advance_clock(&mut self) -> bool {
        let now = cpu::now_nanos();
        let dt_s = ((now.saturating_sub(self.last_frame_ns)) as f32 * 1e-9).clamp(0.0, 0.05);
        self.last_frame_ns = now;
        self.frame_time_s = (now.saturating_sub(self.start_ns)) as f32 * 1e-9;
        let mut any = false;
        for a in &mut self.anims {
            if a.step(dt_s) {
                any = true;
            }
        }
        for (_, chs) in &mut self.color_anims {
            for ch in chs.iter_mut() {
                if ch.step(dt_s) {
                    any = true;
                }
            }
        }
        any
    }

    fn find_remember(&self, key: &str) -> Option<Val> {
        self.remembers.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    fn put_remember(&mut self, key: String, val: Val) {
        if let Some((_, slot)) = self.remembers.iter_mut().find(|(k, _)| k == &key) {
            *slot = val;
        } else {
            self.remembers.push((key, val));
        }
    }
}

#[derive(Default)]
struct FrameArena {
    modifiers: Vec<Modifier>,
    colors: Vec<Color>,
    brushes: Vec<Brush>,
    styles: Vec<TextStyle>,
    arrangements: Vec<LinearArrangement>,
    alignments: Vec<Alignment>,
    specs: Vec<AnimSpec>,
    draw_ops: Vec<ScriptDrawOp>,
    draw_size: Size,
    key_prefix: Vec<String>,
    slot_seq: u32,
    node_seq: u64,
    first_error: Option<String>,
}

impl FrameArena {
    fn next_auto_key(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        if self.key_prefix.is_empty() {
            format!("{kind}#{}", self.slot_seq)
        } else {
            format!("{}/{kind}#{}", self.key_prefix.join("/"), self.slot_seq)
        }
    }

    fn scoped_key(&self, raw: &str) -> String {
        if self.key_prefix.is_empty() {
            String::from(raw)
        } else {
            format!("{}/{raw}", self.key_prefix.join("/"))
        }
    }

    fn next_node_key(&mut self) -> u64 {
        self.node_seq = self.node_seq.wrapping_add(1);
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ self.node_seq;
        for seg in &self.key_prefix {
            for &b in seg.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
        }
        h
    }

    fn push_mod(&mut self, m: Modifier) -> Val {
        let i = self.modifiers.len();
        self.modifiers.push(m);
        tag_id(TAG_MODIFIER, i)
    }

    fn push_color(&mut self, c: Color) -> Val {
        let i = self.colors.len();
        self.colors.push(c);
        tag_id(TAG_COLOR, i)
    }

    fn push_brush(&mut self, b: Brush) -> Val {
        let i = self.brushes.len();
        self.brushes.push(b);
        tag_id(TAG_BRUSH, i)
    }

    fn push_style(&mut self, s: TextStyle) -> Val {
        let i = self.styles.len();
        self.styles.push(s);
        tag_id(TAG_STYLE, i)
    }

    fn push_arr(&mut self, a: LinearArrangement) -> Val {
        let i = self.arrangements.len();
        self.arrangements.push(a);
        tag_id(TAG_ARRANGEMENT, i)
    }

    fn push_align(&mut self, a: Alignment) -> Val {
        let i = self.alignments.len();
        self.alignments.push(a);
        tag_id(TAG_ALIGNMENT, i)
    }

    fn push_spec(&mut self, s: AnimSpec) -> Val {
        let i = self.specs.len();
        self.specs.push(s);
        tag_id(TAG_SPEC, i)
    }

    fn get_mod(&self, v: &Val) -> Option<Modifier> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_MODIFIER)
            .then(|| self.modifiers.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    fn get_color(&self, v: &Val) -> Option<Color> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_COLOR)
            .then(|| self.colors.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_brush(&self, v: &Val) -> Option<Brush> {
        let id = v.as_opaque()?;
        if (id & TAG_MASK) == TAG_BRUSH {
            self.brushes.get((id & IDX_MASK) as usize).cloned()
        } else if (id & TAG_MASK) == TAG_COLOR {
            self.colors.get((id & IDX_MASK) as usize).copied().map(Brush::solid)
        } else {
            None
        }
    }

    fn get_style(&self, v: &Val) -> Option<TextStyle> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_STYLE)
            .then(|| self.styles.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    fn get_arr(&self, v: &Val) -> Option<LinearArrangement> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ARRANGEMENT)
            .then(|| self.arrangements.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_align(&self, v: &Val) -> Option<Alignment> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ALIGNMENT)
            .then(|| self.alignments.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_spec(&self, v: &Val) -> Option<AnimSpec> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_SPEC)
            .then(|| self.specs.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_color_list(&self, v: &Val) -> Result<Vec<Color>, String> {
        let Val::List(items) = v else {
            return Err(String::from("expected list of Color values"));
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(self.get_color(it).ok_or("list entry is not a Color")?);
        }
        if out.is_empty() {
            return Err(String::from("gradient color list cannot be empty"));
        }
        Ok(out)
    }

    fn record_error(&mut self, err: String) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }
}

#[derive(Clone)]
enum ScriptDrawOp {
    Content,
    Rect(Rect, Brush),
    RoundRect(Rect, f32, Brush),
    StrokeRect(Rect, f32, Brush),
    StrokeRoundRect(Rect, f32, f32, Brush),
    Circle(Point, f32, Brush),
    StrokeCircle(Point, f32, f32, Brush),
    Line(Point, Point, f32, Brush),
}

fn replay_draw_ops(ops: &[ScriptDrawOp], scope: &mut dyn DrawScope) {
    for op in ops {
        match op {
            ScriptDrawOp::Content => scope.draw_content(),
            ScriptDrawOp::Rect(r, b) => scope.draw_rect_at(*r, b.clone()),
            ScriptDrawOp::RoundRect(r, rad, b) => {
                scope.draw_round_rect_at(*r, b.clone(), CornerRadii::uniform(*rad));
            }
            ScriptDrawOp::StrokeRect(r, w, b) => scope.draw_rect_at_stroked(*r, b.clone(), Stroke::new(*w)),
            ScriptDrawOp::StrokeRoundRect(r, rad, w, b) => {
                scope.draw_round_rect_at_stroked(*r, b.clone(), CornerRadii::uniform(*rad), Stroke::new(*w));
            }
            ScriptDrawOp::Circle(c, rad, b) => scope.draw_circle(b.clone(), *c, *rad),
            ScriptDrawOp::StrokeCircle(c, rad, w, b) => {
                scope.draw_circle_stroked(b.clone(), *c, *rad, Stroke::new(*w));
            }
            ScriptDrawOp::Line(a, b, w, br) => scope.draw_line(br.clone(), *a, *b, Stroke::new(*w)),
        }
    }
}

fn parse_hex_color(raw: &str) -> Result<Color, String> {
    let h = raw.trim().trim_start_matches('#');
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).map_err(|_| String::from("invalid hex color"));
    match h.len() {
        6 => Ok(color_rgba(byte(0)?, byte(2)?, byte(4)?, 1.0)),
        8 => Ok(color_rgba(byte(0)?, byte(2)?, byte(4)?, byte(6)? as f32 / 255.0)),
        _ => Err(String::from("hex color expects #RRGGBB or #RRGGBBAA")),
    }
}

fn hsv_to_color(h: f32, s: f32, v: f32, a: f32) -> Color {
    let hue = ((h % 360.0) + 360.0) % 360.0;
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - (((hue / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = if hue < 60.0 {
        (c, x, 0.0)
    } else if hue < 120.0 {
        (x, c, 0.0)
    } else if hue < 180.0 {
        (0.0, c, x)
    } else if hue < 240.0 {
        (0.0, x, c)
    } else if hue < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    Color::rgba(r + m, g + m, b + m, a.clamp(0.0, 1.0))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvalPhase {
    Compose,
    Event,
    Draw,
}

struct ComposeHost {
    store: Rc<RefCell<PersistentStore>>,
    arena: Rc<RefCell<FrameArena>>,
    rev_state: MutableState<u64>,
    steps: Rc<Cell<usize>>,
    phase: EvalPhase,
}

impl ComposeHost {
    fn child_host(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            arena: Rc::clone(&self.arena),
            rev_state: self.rev_state,
            steps: Rc::clone(&self.steps),
            phase: self.phase,
        }
    }

    fn bump_reactive_state(&self) {
        self.rev_state.set(self.rev_state.get().wrapping_add(1));
        NEEDS_RECOMPOSE.store(true, Ordering::Release);
    }

    fn make_event_callback(&self, cl: ScriptClosure) -> Rc<dyn Fn(Vec<Val>)> {
        let store = Rc::clone(&self.store);
        let rev_state = self.rev_state;
        Rc::new(move |args: Vec<Val>| {
            let arena = Rc::new(RefCell::new(FrameArena::default()));
            let steps = Rc::new(Cell::new(0));
            let mut host = ComposeHost {
                store: Rc::clone(&store),
                arena,
                rev_state,
                steps: Rc::clone(&steps),
                phase: EvalPhase::Event,
            };
            if let Err(err) = invoke_closure_hosted(&cl, args, EVENT_STEP_LIMIT, steps, &mut host) {
                store.borrow_mut().last_error = Some(err);
                rev_state.set(rev_state.get().wrapping_add(1));
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
            }
        })
    }

    fn make_draw_callback(&self, cl: ScriptClosure) -> Rc<dyn Fn(&mut dyn DrawScope)> {
        let store = Rc::clone(&self.store);
        let rev_state = self.rev_state;
        Rc::new(move |scope: &mut dyn DrawScope| {
            let arena = Rc::new(RefCell::new(FrameArena {
                draw_size: scope.size(),
                ..FrameArena::default()
            }));
            let steps = Rc::new(Cell::new(0));
            let mut host = ComposeHost {
                store: Rc::clone(&store),
                arena: Rc::clone(&arena),
                rev_state,
                steps: Rc::clone(&steps),
                phase: EvalPhase::Draw,
            };
            let _ = invoke_closure_hosted(
                &cl,
                vec![tag_id(TAG_DRAW, 0)],
                DRAW_STEP_LIMIT,
                steps,
                &mut host,
            );
            let ops = core::mem::take(&mut arena.borrow_mut().draw_ops);
            replay_draw_ops(&ops, scope);
        })
    }

    fn invoke_content_closure(&self, cl: ScriptClosure) {
        let mut child = self.child_host();
        if let Err(err) =
            invoke_closure_hosted(&cl, Vec::new(), FRAME_STEP_LIMIT, Rc::clone(&self.steps), &mut child)
        {
            self.arena.borrow_mut().record_error(err);
        }
    }

    fn require_compose(&self, name: &str) -> Result<(), String> {
        if self.phase == EvalPhase::Compose {
            Ok(())
        } else {
            Err(format!("'{name}' can only be called during composition"))
        }
    }

    fn parse_container_args(
        &self,
        args: &[Val],
    ) -> (Modifier, LinearArrangement, Alignment, Option<ScriptClosure>) {
        let a = self.arena.borrow();
        let mut modifier = Modifier::empty();
        let mut arr = LinearArrangement::Start;
        let mut align = Alignment::TOP_START;
        let mut content = None;
        for v in args {
            if let Some(m) = a.get_mod(v) {
                modifier = m;
            } else if let Some(ar) = a.get_arr(v) {
                arr = ar;
            } else if let Some(al) = a.get_align(v) {
                align = al;
            } else if let Some(c) = v.as_closure() {
                content = Some(c);
            }
        }
        (modifier, arr, align, content)
    }

    fn eval_color_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let c = match name {
            "rgb" => color_rgba(
                args.first().ok_or("Color.rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u8,
                args.get(1).ok_or("Color.rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u8,
                args.get(2).ok_or("Color.rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u8,
                1.0,
            ),
            "rgba" => color_rgba(
                args.first().ok_or("Color.rgba(r,g,b,a)")?.as_i64()?.clamp(0, 255) as u8,
                args.get(1).ok_or("Color.rgba(r,g,b,a)")?.as_i64()?.clamp(0, 255) as u8,
                args.get(2).ok_or("Color.rgba(r,g,b,a)")?.as_i64()?.clamp(0, 255) as u8,
                args.get(3).ok_or("Color.rgba(r,g,b,a)")?.as_f32()?,
            ),
            "hex" => parse_hex_color(&args.first().ok_or("Color.hex(str)")?.to_display())?,
            "hsv" => hsv_to_color(
                args.first().ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(1).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(2).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(1.0),
            ),
            "alpha" => {
                let base = self.arena.borrow().get_color(args.first().ok_or("Color.alpha(c,a)")?)
                    .ok_or("first arg must be Color")?;
                base.with_alpha(args.get(1).ok_or("Color.alpha(c,a)")?.as_f32()?.clamp(0.0, 1.0))
            }
            "lerp" => {
                let arena = self.arena.borrow();
                let c1 = arena.get_color(args.first().ok_or("Color.lerp(a,b,t)")?).ok_or("expected Color")?;
                let c2 = arena.get_color(args.get(1).ok_or("Color.lerp(a,b,t)")?).ok_or("expected Color")?;
                let t = args.get(2).ok_or("Color.lerp(a,b,t)")?.as_f32()?.clamp(0.0, 1.0);
                Color::rgba(
                    c1.r() + (c2.r() - c1.r()) * t,
                    c1.g() + (c2.g() - c1.g()) * t,
                    c1.b() + (c2.b() - c1.b()) * t,
                    c1.a() + (c2.a() - c1.a()) * t,
                )
            }
            _ => return Err(format!("unknown Color.{name}()")),
        };
        Ok(self.arena.borrow_mut().push_color(c))
    }

    fn eval_brush_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let brush = match name {
            "solid" => {
                let c = self.arena.borrow().get_color(args.first().ok_or("Brush.solid(color)")?)
                    .ok_or("expected Color")?;
                Brush::solid(c)
            }
            "linear" => Brush::linear_gradient(self.arena.borrow().get_color_list(args.first().ok_or("Brush.linear(colors)")?)?),
            "linear_range" => {
                let colors = self.arena.borrow().get_color_list(args.first().ok_or("Brush.linear_range(colors,x0,y0,x1,y1)")?)?;
                let x0 = args.get(1).ok_or("missing x0")?.as_f32()?;
                let y0 = args.get(2).ok_or("missing y0")?.as_f32()?;
                let x1 = args.get(3).ok_or("missing x1")?.as_f32()?;
                let y1 = args.get(4).ok_or("missing y1")?.as_f32()?;
                Brush::linear_gradient_range(colors, Point::new(x0, y0), Point::new(x1, y1))
            }
            "vertical" => Brush::vertical_gradient_default(self.arena.borrow().get_color_list(args.first().ok_or("Brush.vertical(colors)")?)?),
            "horizontal" => Brush::horizontal_gradient_default(self.arena.borrow().get_color_list(args.first().ok_or("Brush.horizontal(colors)")?)?),
            "radial" => {
                let colors = self.arena.borrow().get_color_list(args.first().ok_or("Brush.radial(colors,cx,cy,r)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let r = args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(100.0);
                Brush::radial_gradient(colors, Point::new(cx, cy), r)
            }
            "sweep" => {
                let colors = self.arena.borrow().get_color_list(args.first().ok_or("Brush.sweep(colors,cx,cy)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                Brush::sweep_gradient(colors, Point::new(cx, cy))
            }
            _ => return Err(format!("unknown Brush.{name}()")),
        };
        Ok(self.arena.borrow_mut().push_brush(brush))
    }

    fn apply_modifier(&self, base: Modifier, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let f = |i: usize, def: f32| args.get(i).and_then(|v| v.as_f32().ok()).unwrap_or(def);
        let req_f = |i: usize| args.get(i).ok_or_else(|| format!("Modifier.{name}: missing arg {i}"))?.as_f32();
        let next = match name {
            "fill_max_size" => base.fill_max_size(),
            "fill_max_size_fraction" => base.fill_max_size_fraction(req_f(0)?),
            "fill_max_width" => base.fill_max_width(),
            "fill_max_width_fraction" => base.fill_max_width_fraction(req_f(0)?),
            "fill_max_height" => base.fill_max_height(),
            "fill_max_height_fraction" => base.fill_max_height_fraction(req_f(0)?),
            "size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.size_points(w, h)
            }
            "size_points" => base.size_points(req_f(0)?, req_f(1)?),
            "width" => base.width(req_f(0)?),
            "height" => base.height(req_f(0)?),
            "required_size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.required_size(Size::new(w, h))
            }
            "required_width" => base.required_width(req_f(0)?),
            "required_height" => base.required_height(req_f(0)?),
            "width_in" => base.width_in(req_f(0)?, req_f(1)?),
            "height_in" => base.height_in(req_f(0)?, req_f(1)?),
            "weight" => base.weight(req_f(0)?),
            "weight_fill" => base.weight_with_fill(req_f(0)?, args.get(1).is_none_or(Val::is_truthy)),
            "padding" => match args.len() {
                1 => base.padding(req_f(0)?),
                2 => base.padding_symmetric(req_f(0)?, req_f(1)?),
                4 => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                _ => return Err(String::from("padding takes 1, 2, or 4 numbers")),
            },
            "padding_xy" | "padding_symmetric" => base.padding_symmetric(req_f(0)?, req_f(1)?),
            "padding_horizontal" => base.padding_horizontal(req_f(0)?),
            "padding_vertical" => base.padding_vertical(req_f(0)?),
            "padding_each" => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
            "offset" => base.offset(req_f(0)?, req_f(1)?),
            "background" => {
                let v = args.first().ok_or("Modifier.background(color_or_brush)")?;
                let color = self.arena.borrow().get_color(v);
                if let Some(c) = color {
                    base.background(c)
                } else if let Some(b) = self.arena.borrow().get_brush(v) {
                    base.draw_behind(move |scope| scope.draw_rect(b.clone()))
                } else {
                    return Err(String::from("background expects Color or Brush"));
                }
            }
            "background_brush" => {
                let v = args.first().ok_or("Modifier.background_brush(brush, radius?)")?;
                let b = self.arena.borrow().get_brush(v).ok_or("expected Brush or Color")?;
                let rad = f(1, 0.0);
                base.draw_behind(move |scope| {
                    if rad > 0.0 {
                        scope.draw_round_rect(b.clone(), CornerRadii::uniform(rad));
                    } else {
                        scope.draw_rect(b.clone());
                    }
                })
            }
            "rounded_corners" => base.rounded_corners(req_f(0)?),
            "rounded_corner_shape" => {
                base.rounded_corner_shape(RoundedCornerShape::new(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?))
            }
            "border" => {
                let w = req_f(0)?;
                let v = args.get(1).ok_or("Modifier.border(width, color_or_brush, radius?)")?;
                let b = self.arena.borrow().get_brush(v).ok_or("border expects Color or Brush")?;
                let rad = f(2, 0.0);
                base.border(w, b, RoundedCornerShape::uniform(rad))
            }
            "clip_to_bounds" => base.clip_to_bounds(),
            "z_index" => base.z_index(req_f(0)?),
            "shadow" => base.shadow(req_f(0)?),
            "alpha" => base.graphics_layer_value(GraphicsLayer {
                alpha: req_f(0)?.clamp(0.0, 1.0),
                ..GraphicsLayer::default()
            }),
            "scale" => base.scale(req_f(0)?),
            "scale_xy" => base.scale_xy(req_f(0)?, req_f(1)?),
            "rotate" => base.rotate(req_f(0)?),
            "graphics_layer" => base.graphics_layer_value(GraphicsLayer {
                scale_x: f(0, 1.0),
                scale_y: f(1, 1.0),
                rotation_z: f(2, 0.0),
                translation_x: f(3, 0.0),
                translation_y: f(4, 0.0),
                alpha: f(5, 1.0).clamp(0.0, 1.0),
                shadow_elevation: f(6, 0.0),
                ..GraphicsLayer::default()
            }),
            "clickable" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("clickable expects closure")?;
                let cb = self.make_event_callback(cl);
                base.clickable(move |_| cb(Vec::new()))
            }
            "clickable_xy" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("clickable_xy expects |x, y| closure")?;
                let cb = self.make_event_callback(cl);
                base.clickable(move |pt| cb(vec![Val::Float(pt.x as f64), Val::Float(pt.y as f64)]))
            }
            "clickable_on_press" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("clickable_on_press expects closure")?;
                let cb = self.make_event_callback(cl);
                let cb_click = args.get(1).and_then(Val::as_closure).map(|c| self.make_event_callback(c));
                base.clickable_on_press(
                    move |_| cb(Vec::new()),
                    move |_| {
                        if let Some(ref f) = cb_click {
                            f(Vec::new());
                        }
                    },
                )
            }
            "vertical_scroll" => {
                let id = args.first().and_then(Val::as_opaque).ok_or("vertical_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let st = self.store.borrow().scrolls.get((id & IDX_MASK) as usize).cloned()
                    .ok_or("invalid ScrollState")?;
                base.vertical_scroll(st, false)
            }
            "horizontal_scroll" => {
                let id = args.first().and_then(Val::as_opaque).ok_or("horizontal_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let st = self.store.borrow().scrolls.get((id & IDX_MASK) as usize).cloned()
                    .ok_or("invalid ScrollState")?;
                base.horizontal_scroll(st, false)
            }
            "draw_behind" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("draw_behind expects |c| closure")?;
                let cb = self.make_draw_callback(cl);
                base.draw_behind(move |scope| cb(scope))
            }
            "draw_with_content" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("draw_with_content expects |c| closure")?;
                let cb = self.make_draw_callback(cl);
                base.draw_with_content(move |scope| cb(scope))
            }
            "window" => {
                let title = args
                    .first()
                    .map(Val::to_display)
                    .unwrap_or_else(|| String::from("Window"));
                let w = req_f(1)?;
                let h = req_f(2)?;
                let decorated = args.get(3).is_none_or(Val::is_truthy);
                let cfg = if decorated {
                    WindowConfig::new(title, w, h)
                } else {
                    WindowConfig::borderless(title, w, h)
                };
                base.window(cfg)
            }
            "window_drag_area" => base.window_drag_area(|| {}, || {}),
            "window_resize_area" => {
                let dir_s = args.first().map(Val::to_display).unwrap_or_default();
                let dir = match dir_s.to_ascii_lowercase().as_str() {
                    "n" | "north" => WindowResizeDirection::North,
                    "s" | "south" => WindowResizeDirection::South,
                    "e" | "east" => WindowResizeDirection::East,
                    "w" | "west" => WindowResizeDirection::West,
                    "ne" | "northeast" => WindowResizeDirection::NorthEast,
                    "nw" | "northwest" => WindowResizeDirection::NorthWest,
                    "sw" | "southwest" => WindowResizeDirection::SouthWest,
                    _ => WindowResizeDirection::SouthEast,
                };
                base.window_resize_area(dir)
            }
            "on_hover" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("on_hover expects |hovered| closure")?;
                let cb = self.make_event_callback(cl);
                base.pointer_input((), move |scope| {
                    let cb = Rc::clone(&cb);
                    async move {
                        scope
                            .await_pointer_event_scope(|await_scope| async move {
                                loop {
                                    match await_scope.await_pointer_event().await.kind {
                                        PointerEventKind::Enter => cb(vec![Val::Bool(true)]),
                                        PointerEventKind::Exit => cb(vec![Val::Bool(false)]),
                                        _ => {}
                                    }
                                }
                            })
                            .await;
                    }
                })
            }
            "on_scroll" => {
                let cl = args.first().and_then(Val::as_closure).ok_or("on_scroll expects |dx, dy| closure")?;
                let cb = self.make_event_callback(cl);
                base.pointer_input((), move |scope| {
                    let cb = Rc::clone(&cb);
                    async move {
                        scope
                            .await_pointer_event_scope(|await_scope| async move {
                                loop {
                                    let ev = await_scope.await_pointer_event().await;
                                    if ev.kind == PointerEventKind::Scroll {
                                        cb(vec![
                                            Val::Float(ev.scroll_delta.x as f64),
                                            Val::Float(ev.scroll_delta.y as f64),
                                        ]);
                                    }
                                }
                            })
                            .await;
                    }
                })
            }
            _ => return Err(format!("unknown Modifier.{name}()")),
        };
        Ok(self.arena.borrow_mut().push_mod(next))
    }

    fn eval_draw_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        if self.phase != EvalPhase::Draw {
            return Err(String::from("Canvas draw handle is only valid inside Canvas/draw_behind"));
        }
        let req_f = |i: usize| args.get(i).ok_or_else(|| format!("canvas.{name}: missing arg {i}"))?.as_f32();
        let req_b = |i: usize| -> Result<Brush, String> {
            let v = args.get(i).ok_or_else(|| format!("canvas.{name}: missing color/brush"))?;
            self.arena.borrow().get_brush(v).ok_or_else(|| String::from("expected Color or Brush"))
        };
        match name {
            "width" => return Ok(Val::Float(self.arena.borrow().draw_size.width as f64)),
            "height" => return Ok(Val::Float(self.arena.borrow().draw_size.height as f64)),
            "draw_content" => self.arena.borrow_mut().draw_ops.push(ScriptDrawOp::Content),
            "rect" => {
                let op = ScriptDrawOp::Rect(rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?), req_b(4)?);
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "round_rect" => {
                let op = ScriptDrawOp::RoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_rect" => {
                let op = ScriptDrawOp::StrokeRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_round_rect" => {
                let op = ScriptDrawOp::StrokeRoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_f(5)?,
                    req_b(6)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "circle" => {
                let op = ScriptDrawOp::Circle(Point::new(req_f(0)?, req_f(1)?), req_f(2)?, req_b(3)?);
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_circle" => {
                let op = ScriptDrawOp::StrokeCircle(Point::new(req_f(0)?, req_f(1)?), req_f(2)?, req_f(3)?, req_b(4)?);
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "line" => {
                let op = ScriptDrawOp::Line(
                    Point::new(req_f(0)?, req_f(1)?),
                    Point::new(req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            _ => return Err(format!("unknown canvas.{name}()")),
        }
        Ok(Val::Null)
    }

    fn key_and_rest<'a>(&self, kind: &str, args: &'a [Val], min_without_key: usize) -> (String, &'a [Val]) {
        if args.len() > min_without_key && matches!(args.first(), Some(Val::Str(_) | Val::Int(_))) {
            let k = self.arena.borrow().scoped_key(&args[0].to_display());
            (k, &args[1..])
        } else {
            (self.arena.borrow_mut().next_auto_key(kind), args)
        }
    }
}

impl ScriptHost for ComposeHost {
    fn resolve_global(&mut self, name: &str) -> Option<Val> {
        match name {
            "Modifier" => Some(Val::Opaque(NS_MODIFIER)),
            "Color" => Some(Val::Opaque(NS_COLOR)),
            "Brush" => Some(Val::Opaque(NS_BRUSH)),
            "Arrangement" => Some(Val::Opaque(NS_ARRANGEMENT)),
            "Alignment" => Some(Val::Opaque(NS_ALIGNMENT)),
            _ => None,
        }
    }

    fn field(&mut self, recv: Val, name: &str) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| format!("cannot read '.{name}' on value"))?;
        match id {
            NS_MODIFIER if name == "empty" => Ok(self.arena.borrow_mut().push_mod(Modifier::empty())),
            NS_COLOR => {
                let c = match name {
                    "white" => Color::from_rgb_u8(255, 255, 255),
                    "black" => Color::from_rgb_u8(0, 0, 0),
                    "transparent" => color_rgba(0, 0, 0, 0.0),
                    "red" => Color::from_rgb_u8(239, 68, 68),
                    "green" => Color::from_rgb_u8(34, 197, 94),
                    "blue" => Color::from_rgb_u8(59, 130, 246),
                    "cyan" => Color::from_rgb_u8(56, 189, 248),
                    "amber" => Color::from_rgb_u8(251, 191, 36),
                    "violet" => Color::from_rgb_u8(167, 139, 250),
                    "rose" => Color::from_rgb_u8(251, 113, 133),
                    "emerald" => Color::from_rgb_u8(52, 211, 153),
                    "slate" => Color::from_rgb_u8(148, 163, 184),
                    // Colors of the desktop. They follow Light, Dark and the accent.
                    "label" => palette().label,
                    "secondary" => palette().label_secondary,
                    "card" => palette().group,
                    "line" => palette().separator,
                    "control" => palette().control,
                    "accent" => palette().accent,
                    _ => return Err(format!("unknown Color.{name}")),
                };
                Ok(self.arena.borrow_mut().push_color(c))
            }
            NS_ARRANGEMENT => {
                let arr = match name {
                    "start" | "top" => LinearArrangement::Start,
                    "end" | "bottom" => LinearArrangement::End,
                    "center" => LinearArrangement::Center,
                    "space_between" => LinearArrangement::SpaceBetween,
                    "space_around" => LinearArrangement::SpaceAround,
                    "space_evenly" => LinearArrangement::SpaceEvenly,
                    _ => return Err(format!("unknown Arrangement.{name}")),
                };
                Ok(self.arena.borrow_mut().push_arr(arr))
            }
            NS_ALIGNMENT => {
                let al = match name {
                    "top_start" => Alignment::TOP_START,
                    "top_center" => Alignment::TOP_CENTER,
                    "top_end" => Alignment::TOP_END,
                    "center_start" => Alignment::CENTER_START,
                    "center" => Alignment::CENTER,
                    "center_end" => Alignment::CENTER_END,
                    "bottom_start" => Alignment::BOTTOM_START,
                    "bottom_center" => Alignment::BOTTOM_CENTER,
                    "bottom_end" => Alignment::BOTTOM_END,
                    "start" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_horizontally" => {
                        Alignment::new(HorizontalAlignment::CenterHorizontally, VerticalAlignment::Top)
                    }
                    "end" => Alignment::new(HorizontalAlignment::End, VerticalAlignment::Top),
                    "top" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_vertically" => {
                        Alignment::new(HorizontalAlignment::Start, VerticalAlignment::CenterVertically)
                    }
                    "bottom" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Bottom),
                    _ => return Err(format!("unknown Alignment.{name}")),
                };
                Ok(self.arena.borrow_mut().push_align(al))
            }
            x if (x & TAG_MASK) == TAG_STATE && name == "value" => Ok(self
                .store
                .borrow()
                .states
                .get((x & IDX_MASK) as usize)
                .cloned()
                .unwrap_or(Val::Null)),
            x if (x & TAG_MASK) == TAG_ANIM && name == "value" => Ok(Val::Float(
                self.store
                    .borrow()
                    .anims
                    .get((x & IDX_MASK) as usize)
                    .map_or(0.0, |a| a.value as f64),
            )),
            x if (x & TAG_MASK) == TAG_DRAW && name == "width" => {
                Ok(Val::Float(self.arena.borrow().draw_size.width as f64))
            }
            x if (x & TAG_MASK) == TAG_DRAW && name == "height" => {
                Ok(Val::Float(self.arena.borrow().draw_size.height as f64))
            }
            _ => Err(format!("unknown field '.{name}'")),
        }
    }

    fn method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| format!("cannot call '.{name}()' on value"))?;
        match id {
            NS_MODIFIER => self.apply_modifier(Modifier::empty(), name, args),
            NS_COLOR => self.eval_color_method(name, args),
            NS_BRUSH => self.eval_brush_method(name, args),
            NS_ARRANGEMENT if name == "spaced_by" => {
                let dp = args.first().ok_or("Arrangement.spaced_by(dp)")?.as_f32()?;
                Ok(self.arena.borrow_mut().push_arr(LinearArrangement::SpacedBy(dp)))
            }
            x if (x & TAG_MASK) == TAG_MODIFIER => {
                let base = self.arena.borrow().get_mod(&recv).ok_or("invalid Modifier")?;
                self.apply_modifier(base, name, args)
            }
            x if (x & TAG_MASK) == TAG_COLOR && name == "alpha" => {
                let c = self.arena.borrow().get_color(&recv).ok_or("invalid Color")?;
                let a = args.first().ok_or("color.alpha(a)")?.as_f32()?.clamp(0.0, 1.0);
                Ok(self.arena.borrow_mut().push_color(c.with_alpha(a)))
            }
            x if (x & TAG_MASK) == TAG_STATE => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "get" => Ok(self.store.borrow().states.get(idx).cloned().unwrap_or(Val::Null)),
                    "set" => {
                        let v = args.into_iter().next().unwrap_or(Val::Null);
                        if let Some(slot) = self.store.borrow_mut().states.get_mut(idx) {
                            *slot = v;
                        }
                        self.bump_reactive_state();
                        Ok(Val::Null)
                    }
                    _ => Err(format!("unknown State.{name}()")),
                }
            }
            x if (x & TAG_MASK) == TAG_ANIM => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "value" => Ok(Val::Float(
                        self.store.borrow().anims.get(idx).map_or(0.0, |a| a.value as f64),
                    )),
                    "target" => Ok(Val::Float(
                        self.store.borrow().anims.get(idx).map_or(0.0, |a| a.target as f64),
                    )),
                    "is_running" => Ok(Val::Bool(
                        self.store.borrow().anims.get(idx).is_some_and(|a| a.running),
                    )),
                    "snap_to" => {
                        let v = args.first().ok_or("animatable.snap_to(v)")?.as_f32()?;
                        if let Some(a) = self.store.borrow_mut().anims.get_mut(idx) {
                            a.snap_to(v);
                        }
                        self.bump_reactive_state();
                        Ok(Val::Null)
                    }
                    "animate_to" => {
                        let target = args.first().ok_or("animatable.animate_to(target, spec?)")?.as_f32()?;
                        let spec = args
                            .get(1)
                            .and_then(|v| self.arena.borrow().get_spec(v))
                            .unwrap_or_default();
                        if let Some(a) = self.store.borrow_mut().anims.get_mut(idx) {
                            a.animate_to(target, spec);
                        }
                        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                        self.bump_reactive_state();
                        Ok(Val::Null)
                    }
                    _ => Err(format!("unknown Animatable.{name}()")),
                }
            }
            x if (x & TAG_MASK) == TAG_SCROLL => {
                let idx = (x & IDX_MASK) as usize;
                let st = self.store.borrow().scrolls.get(idx).cloned().ok_or("invalid ScrollState")?;
                match name {
                    "value" => Ok(Val::Float(st.value() as f64)),
                    "scroll_to" => {
                        st.scroll_to(args.first().ok_or("scroll.scroll_to(px)")?.as_f32()?);
                        self.bump_reactive_state();
                        Ok(Val::Null)
                    }
                    _ => Err(format!("unknown ScrollState.{name}()")),
                }
            }
            x if (x & TAG_MASK) == TAG_TEXT_STATE => {
                let idx = (x & IDX_MASK) as usize;
                let st = self.store.borrow().text_states.get(idx).cloned().ok_or("invalid TextFieldState")?;
                match name {
                    "text" => Ok(Val::Str(st.text())),
                    "set" => {
                        let txt = args.first().map(Val::to_display).unwrap_or_default();
                        st.set_text(txt);
                        self.bump_reactive_state();
                        Ok(Val::Null)
                    }
                    _ => Err(format!("unknown TextFieldState.{name}()")),
                }
            }
            x if (x & TAG_MASK) == TAG_DRAW => self.eval_draw_method(name, args),
            _ => Err(format!("unknown method '.{name}()'")),
        }
    }

    fn call(&mut self, name: &str, args: Vec<Val>) -> Option<Result<Val, String>> {
        let res = match name {
            "Modifier" => Ok(self.arena.borrow_mut().push_mod(Modifier::empty())),
            "TextStyle" => {
                let size = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(14.0);
                let color = args
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_color(v))
                    .unwrap_or(palette().label);
                let weight = args
                    .get(2)
                    .and_then(|v| v.as_i64().ok())
                    .map(|w| FontWeight::new(w.clamp(1, 1000) as u16));
                let style = TextStyle {
                    span_style: SpanStyle {
                        color: Some(color),
                        font_size: TextUnit::Sp(size),
                        font_weight: weight,
                        ..SpanStyle::default()
                    },
                    ..TextStyle::default()
                };
                Ok(self.arena.borrow_mut().push_style(style))
            }
            "frame_time_secs" => Ok(Val::Float(self.store.borrow().frame_time_s as f64)),
            "spring" => {
                let damping_ratio = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.75);
                let stiffness = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(400.0);
                Ok(self.arena.borrow_mut().push_spec(AnimSpec::Spring {
                    damping_ratio,
                    stiffness,
                }))
            }
            "tween" => {
                let duration_ms = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(300.0);
                let easing = args
                    .get(1)
                    .map(|v| EasingKind::parse(&v.to_display()))
                    .unwrap_or(EasingKind::FastOutSlowIn);
                Ok(self.arena.borrow_mut().push_spec(AnimSpec::Tween {
                    duration_s: (duration_ms / 1000.0).max(0.0),
                    easing,
                }))
            }
            "mutable_state" => {
                let init = args.into_iter().next().unwrap_or(Val::Null);
                let mut st = self.store.borrow_mut();
                let idx = st.states.len();
                st.states.push(init);
                Ok(tag_id(TAG_STATE, idx))
            }
            "animatable" => {
                let init = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let mut st = self.store.borrow_mut();
                let idx = st.anims.len();
                st.anims.push(AnimTrack::new(init));
                Ok(tag_id(TAG_ANIM, idx))
            }
            "remember" => {
                let (k, rest) = self.key_and_rest("rem", &args, 1);
                if let Some(existing) = self.store.borrow().find_remember(&k) {
                    Ok(existing)
                } else if let Some(cl) = rest.first().and_then(Val::as_closure) {
                    let mut child = self.child_host();
                    invoke_closure_hosted(&cl, Vec::new(), FRAME_STEP_LIMIT, Rc::clone(&self.steps), &mut child)
                        .map(|val| {
                            self.store.borrow_mut().put_remember(k, val.clone());
                            val
                        })
                } else {
                    let val = rest.first().cloned().unwrap_or(Val::Null);
                    self.store.borrow_mut().put_remember(k, val.clone());
                    Ok(val)
                }
            }
            "derived_state" => {
                let (_, rest) = self.key_and_rest("drv", &args, 1);
                if let Some(cl) = rest.first().and_then(Val::as_closure) {
                    let mut child = self.child_host();
                    invoke_closure_hosted(&cl, Vec::new(), FRAME_STEP_LIMIT, Rc::clone(&self.steps), &mut child)
                } else {
                    Ok(rest.first().cloned().unwrap_or(Val::Null))
                }
            }
            "launched_effect" => {
                let (slot_k, dep_val, cl_opt) = if args.len() >= 3 {
                    (
                        self.arena.borrow().scoped_key(&args[0].to_display()),
                        args[1].to_display(),
                        args[2].as_closure(),
                    )
                } else if args.len() == 2 {
                    (
                        self.arena.borrow_mut().next_auto_key("eff"),
                        args[0].to_display(),
                        args[1].as_closure(),
                    )
                } else {
                    return Some(Err(String::from("launched_effect(key, || { ... })")));
                };
                let changed = {
                    let mut st = self.store.borrow_mut();
                    if let Some((_, prev)) = st.effects.iter_mut().find(|(k, _)| k == &slot_k) {
                        if *prev != dep_val {
                            *prev = dep_val;
                            true
                        } else {
                            false
                        }
                    } else {
                        st.effects.push((slot_k, dep_val));
                        true
                    }
                };
                if changed && let Some(cl) = cl_opt {
                    let mut child = self.child_host();
                    invoke_closure_hosted(&cl, Vec::new(), FRAME_STEP_LIMIT, Rc::clone(&self.steps), &mut child)
                } else {
                    Ok(Val::Null)
                }
            }
            "remember_scroll_state" => {
                let k = match args.first() {
                    Some(v) => self.arena.borrow().scoped_key(&v.to_display()),
                    None => self.arena.borrow_mut().next_auto_key("scr"),
                };
                if let Some(existing) = self.store.borrow().find_remember(&k) {
                    Ok(existing)
                } else {
                    let s = ScrollState::new(0.0);
                    let mut st = self.store.borrow_mut();
                    let idx = st.scrolls.len();
                    st.scrolls.push(s);
                    let handle = tag_id(TAG_SCROLL, idx);
                    st.put_remember(k, handle.clone());
                    Ok(handle)
                }
            }
            "remember_text_state" => {
                let (k, initial) = if args.len() >= 2 {
                    (self.arena.borrow().scoped_key(&args[0].to_display()), args[1].to_display())
                } else {
                    (
                        self.arena.borrow_mut().next_auto_key("txt"),
                        args.first().map(Val::to_display).unwrap_or_default(),
                    )
                };
                if let Some(existing) = self.store.borrow().find_remember(&k) {
                    Ok(existing)
                } else {
                    let ts = TextFieldState::new(initial);
                    let mut st = self.store.borrow_mut();
                    let idx = st.text_states.len();
                    st.text_states.push(ts);
                    let handle = tag_id(TAG_TEXT_STATE, idx);
                    st.put_remember(k, handle.clone());
                    Ok(handle)
                }
            }
            "animate_float" => {
                let (k, rest) = if matches!(args.first(), Some(Val::Str(_))) {
                    (self.arena.borrow().scoped_key(&args[0].to_display()), &args[1..])
                } else {
                    (self.arena.borrow_mut().next_auto_key("af"), args.as_slice())
                };
                let target = match rest
                    .first()
                    .ok_or_else(|| String::from("animate_float(target, spec?)"))
                    .and_then(Val::as_f32)
                {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                let spec = rest
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_spec(v))
                    .unwrap_or_default();
                let mut st = self.store.borrow_mut();
                let handle = if let Some(existing) = st.find_remember(&k) {
                    existing
                } else {
                    let idx = st.anims.len();
                    st.anims.push(AnimTrack::new(target));
                    let h = tag_id(TAG_ANIM, idx);
                    st.put_remember(k, h.clone());
                    h
                };
                let idx = (handle.as_opaque().unwrap_or(0) & IDX_MASK) as usize;
                let a = &mut st.anims[idx];
                a.animate_to(target, spec);
                if a.running {
                    HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                }
                Ok(Val::Float(a.value as f64))
            }
            "animate_color" => {
                let (k, rest) = if matches!(args.first(), Some(Val::Str(_))) {
                    (self.arena.borrow().scoped_key(&args[0].to_display()), &args[1..])
                } else {
                    (self.arena.borrow_mut().next_auto_key("ac"), args.as_slice())
                };
                let Some(target) = rest.first().and_then(|v| self.arena.borrow().get_color(v)) else {
                    return Some(Err(String::from("animate_color(color, spec?)")));
                };
                let spec = rest
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_spec(v))
                    .unwrap_or_else(|| AnimSpec::Tween {
                        duration_s: 0.28,
                        easing: EasingKind::FastOutSlowIn,
                    });
                let tg = [target.r(), target.g(), target.b(), target.a()];
                let cur = {
                    let mut st = self.store.borrow_mut();
                    let entry = if let Some(pos) = st.color_anims.iter().position(|(ek, _)| ek == &k) {
                        &mut st.color_anims[pos].1
                    } else {
                        st.color_anims.push((
                            k,
                            [
                                AnimTrack::new(tg[0]),
                                AnimTrack::new(tg[1]),
                                AnimTrack::new(tg[2]),
                                AnimTrack::new(tg[3]),
                            ],
                        ));
                        &mut st.color_anims.last_mut().unwrap().1
                    };
                    for i in 0..4 {
                        entry[i].animate_to(tg[i], spec);
                        if entry[i].running {
                            HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                        }
                    }
                    Color::rgba(
                        entry[0].value.clamp(0.0, 1.0),
                        entry[1].value.clamp(0.0, 1.0),
                        entry[2].value.clamp(0.0, 1.0),
                        entry[3].value.clamp(0.0, 1.0),
                    )
                };
                Ok(self.arena.borrow_mut().push_color(cur))
            }
            "key" => {
                if let Err(e) = self.require_compose("key") {
                    return Some(Err(e));
                }
                let seg = args.first().map(Val::to_display).unwrap_or_default();
                let Some(cl) = args.get(1).and_then(Val::as_closure) else {
                    return Some(Err(String::from("key(id, || { ... })")));
                };
                self.arena.borrow_mut().key_prefix.push(seg);
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    host.invoke_content_closure(cl.clone());
                });
                self.arena.borrow_mut().key_prefix.pop();
                Ok(Val::Null)
            }
            "Column" => {
                if let Err(e) = self.require_compose("Column") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(&args);
                let spec = ColumnSpec {
                    vertical_arrangement: arr,
                    horizontal_alignment: align.horizontal,
                };
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    Column(modifier.clone(), spec, move || {
                        if let Some(ref cl) = content {
                            host.invoke_content_closure(cl.clone());
                        }
                    });
                });
                Ok(Val::Null)
            }
            "Row" => {
                if let Err(e) = self.require_compose("Row") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(&args);
                let spec = RowSpec {
                    horizontal_arrangement: arr,
                    vertical_alignment: align.vertical,
                };
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    Row(modifier.clone(), spec, move || {
                        if let Some(ref cl) = content {
                            host.invoke_content_closure(cl.clone());
                        }
                    });
                });
                Ok(Val::Null)
            }
            "Box" => {
                if let Err(e) = self.require_compose("Box") {
                    return Some(Err(e));
                }
                let (modifier, _, align, content) = self.parse_container_args(&args);
                let spec = BoxSpec {
                    content_alignment: align,
                    propagate_min_constraints: false,
                };
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    Box(modifier.clone(), spec, move || {
                        if let Some(ref cl) = content {
                            host.invoke_content_closure(cl.clone());
                        }
                    });
                });
                Ok(Val::Null)
            }
            "Card" | "Surface" => {
                if let Err(e) = self.require_compose(name) {
                    return Some(Err(e));
                }
                let (mut modifier, bg, border, radius, content) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty();
                    let mut colors = Vec::new();
                    let mut rad = 12.0f32;
                    let mut cl = None;
                    for v in &args {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            colors.push(c);
                        } else if let Some(c) = v.as_closure() {
                            cl = Some(c);
                        } else if let Ok(r) = v.as_f32() {
                            rad = r;
                        }
                    }
                    let bg = colors.first().copied().unwrap_or(palette().group);
                    let bd = colors.get(1).copied().unwrap_or(palette().separator);
                    (m, bg, bd, rad, cl)
                };
                modifier = modifier
                    .background(bg)
                    .rounded_corners(radius)
                    .border(1.0, border, RoundedCornerShape::uniform(radius))
                    .padding(12.0);
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    Box(modifier.clone(), BoxSpec::default(), move || {
                        if let Some(ref cl) = content {
                            host.invoke_content_closure(cl.clone());
                        }
                    });
                });
                Ok(Val::Null)
            }
            "Spacer" => {
                if let Err(e) = self.require_compose("Spacer") {
                    return Some(Err(e));
                }
                let modifier = match args.first() {
                    Some(v) => {
                        let m = self.arena.borrow().get_mod(v);
                        match m {
                            Some(mv) => mv,
                            None => Modifier::empty().size_points(v.as_f32().unwrap_or(8.0), v.as_f32().unwrap_or(8.0)),
                        }
                    }
                    None => Modifier::empty().size_points(8.0, 8.0),
                };
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    Spacer(modifier.clone());
                });
                Ok(Val::Null)
            }
            "Divider" => {
                if let Err(e) = self.require_compose("Divider") {
                    return Some(Err(e));
                }
                let (mut modifier, color, thick) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty().fill_max_width();
                    let mut col = palette().separator;
                    let mut t = 1.0f32;
                    for v in &args {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            col = c;
                        } else if let Ok(tv) = v.as_f32() {
                            t = tv;
                        }
                    }
                    (m, col, t)
                };
                modifier = modifier.height(thick).background(color);
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    Spacer(modifier.clone());
                });
                Ok(Val::Null)
            }
            "Text" => {
                if let Err(e) = self.require_compose("Text") {
                    return Some(Err(e));
                }
                let text = args.first().map(Val::to_display).unwrap_or_default();
                let (modifier, style) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty();
                    let mut st: Option<TextStyle> = None;
                    let mut col = palette().label;
                    let mut sz = 14.0f32;
                    for v in args.iter().skip(1) {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(sv) = a.get_style(v) {
                            st = Some(sv);
                        } else if let Some(cv) = a.get_color(v) {
                            col = cv;
                        } else if let Ok(fv) = v.as_f32() {
                            sz = fv;
                        }
                    }
                    (m, st.unwrap_or_else(|| theme::text(col, sz)))
                };
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    Text(text.clone(), modifier.clone(), style.clone());
                });
                Ok(Val::Null)
            }
            "Button" => {
                if let Err(e) = self.require_compose("Button") {
                    return Some(Err(e));
                }
                let mut closures = Vec::new();
                let mut label: Option<String> = None;
                let mut custom_mod: Option<Modifier> = None;
                let mut bg = palette().accent;
                let mut radius = 8.0f32;
                {
                    let a = self.arena.borrow();
                    for v in &args {
                        if let Some(c) = v.as_closure() {
                            closures.push(c);
                        } else if let Some(m) = a.get_mod(v) {
                            custom_mod = Some(m);
                        } else if let Some(c) = a.get_color(v) {
                            bg = c;
                        } else if let Val::Str(s) = v {
                            label = Some(s.clone());
                        } else if let Ok(r) = v.as_f32() {
                            radius = r;
                        }
                    }
                }
                let on_click = closures.first().cloned().map(|c| self.make_event_callback(c));
                let content_cl = if closures.len() >= 2 {
                    Some(closures[1].clone())
                } else {
                    None
                };
                let modifier = custom_mod.unwrap_or_else(|| {
                    Modifier::empty()
                        .background(bg)
                        .rounded_corners(radius)
                        .padding_symmetric(14.0, 8.0)
                });
                let ink = ink_on(bg);
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    let cb = on_click.clone();
                    let c_cl = content_cl.clone();
                    let lbl = label.clone();
                    let h = host.child_host();
                    Button(
                        modifier.clone(),
                        ButtonSpec::default(),
                        move || {
                            if let Some(ref f) = cb {
                                f(Vec::new());
                            }
                        },
                        move || {
                            if let Some(ref cl) = c_cl {
                                h.invoke_content_closure(cl.clone());
                            } else if let Some(ref s) = lbl {
                                Text(s.clone(), Modifier::empty(), text(ink, size::BODY));
                            }
                        },
                    );
                });
                Ok(Val::Null)
            }
            "TextField" => {
                if let Err(e) = self.require_compose("TextField") {
                    return Some(Err(e));
                }
                let id = args.first().and_then(Val::as_opaque).ok_or("TextField expects TextFieldState");
                let id = match id {
                    Ok(v) if (v & TAG_MASK) == TAG_TEXT_STATE => v,
                    _ => return Some(Err(String::from("TextField expects remember_text_state(...)"))),
                };
                let Some(ts) = self.store.borrow().text_states.get((id & IDX_MASK) as usize).cloned() else {
                    return Some(Err(String::from("invalid TextFieldState")));
                };
                let modifier = args
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| {
                        Modifier::empty()
                            .fill_max_width()
                            .background(palette().field)
                            .rounded_corners(8.0)
                            .border(1.0, palette().separator, RoundedCornerShape::uniform(8.0))
                            .padding_symmetric(10.0, 8.0)
                    });
                let style = args
                    .get(2)
                    .and_then(|v| self.arena.borrow().get_style(v))
                    .unwrap_or_else(|| theme::text(palette().label, size::BODY));
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    BasicTextField(ts.clone(), modifier.clone(), style.clone());
                });
                Ok(Val::Null)
            }
            "ProgressBar" => {
                if let Err(e) = self.require_compose("ProgressBar") {
                    return Some(Err(e));
                }
                let progress = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.0).clamp(0.0, 1.0);
                let (modifier, accent, track, height) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty().fill_max_width();
                    let mut cols = Vec::new();
                    let mut h = 10.0f32;
                    for v in args.iter().skip(1) {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            cols.push(c);
                        } else if let Ok(fv) = v.as_f32() {
                            h = fv.clamp(2.0, 48.0);
                        }
                    }
                    (
                        m,
                        cols.first().copied().unwrap_or(palette().accent),
                        cols.get(1).copied().unwrap_or(palette().control),
                        h,
                    )
                };
                let rad = height * 0.5;
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    Box(
                        modifier.clone().height(height).draw_behind(move |scope| {
                            let sz = scope.size();
                            scope.draw_round_rect_at(
                                rect_xywh(0.0, 0.0, sz.width, sz.height),
                                Brush::solid(track),
                                CornerRadii::uniform(rad),
                            );
                            let fw = (sz.width * progress).max(if progress > 0.0 { rad } else { 0.0 });
                            if fw > 0.0 {
                                scope.draw_round_rect_at(
                                    rect_xywh(0.0, 0.0, fw, sz.height),
                                    Brush::horizontal_gradient_default(vec![accent.with_alpha(0.8), accent]),
                                    CornerRadii::uniform(rad),
                                );
                            }
                        }),
                        BoxSpec::default(),
                        || {},
                    );
                });
                Ok(Val::Null)
            }
            "Slider" => {
                if let Err(e) = self.require_compose("Slider") {
                    return Some(Err(e));
                }
                let val = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.5);
                let on_change = args.iter().find_map(Val::as_closure).map(|c| self.make_event_callback(c));
                let mut nums = Vec::new();
                let (mut accent, track) = (palette().accent, palette().control);
                let mut custom_mod: Option<Modifier> = None;
                {
                    let a = self.arena.borrow();
                    for v in args.iter().skip(1) {
                        if let Some(m) = a.get_mod(v) {
                            custom_mod = Some(m);
                        } else if let Some(c) = a.get_color(v) {
                            accent = c;
                        } else if let Ok(n) = v.as_f32() {
                            nums.push(n);
                        }
                    }
                }
                let min_v = nums.first().copied().unwrap_or(0.0);
                let max_v = nums.get(1).copied().unwrap_or(1.0);
                let width = nums.get(2).copied().unwrap_or(240.0).max(40.0);
                let span = (max_v - min_v).abs().max(1e-5);
                let frac = ((val - min_v) / span).clamp(0.0, 1.0);
                let base_mod = custom_mod.unwrap_or_else(|| Modifier::empty().width(width));
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    let cb = on_change.clone();
                    Box(
                        base_mod
                            .clone()
                            .height(24.0)
                            .clickable(move |pt| {
                                let t = (pt.x / width).clamp(0.0, 1.0);
                                let next_val = min_v + t * (max_v - min_v);
                                if let Some(ref f) = cb {
                                    f(vec![Val::Float(next_val as f64)]);
                                }
                            })
                            .draw_behind(move |scope| {
                                let sz = scope.size();
                                let cy = sz.height * 0.5;
                                let track_h = 6.0;
                                scope.draw_round_rect_at(
                                    rect_xywh(0.0, cy - track_h * 0.5, sz.width, track_h),
                                    Brush::solid(track),
                                    CornerRadii::uniform(3.0),
                                );
                                let tx = (sz.width * frac).clamp(8.0, (sz.width - 8.0).max(8.0));
                                scope.draw_round_rect_at(
                                    rect_xywh(0.0, cy - track_h * 0.5, tx, track_h),
                                    Brush::horizontal_gradient_default(vec![accent.with_alpha(0.75), accent]),
                                    CornerRadii::uniform(3.0),
                                );
                                scope.draw_circle(Brush::solid(Color::from_rgb_u8(248, 250, 252)), Point::new(tx, cy), 8.5);
                                scope.draw_circle_stroked(Brush::solid(accent), Point::new(tx, cy), 8.5, Stroke::new(2.0));
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                });
                Ok(Val::Null)
            }
            "Switch" => {
                if let Err(e) = self.require_compose("Switch") {
                    return Some(Err(e));
                }
                let checked = args.first().is_some_and(Val::is_truthy);
                let on_change = args.iter().find_map(Val::as_closure).map(|c| self.make_event_callback(c));
                let accent = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_color(v))
                    .unwrap_or(palette().green);
                let extra_mod = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(Modifier::empty);
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    let cb = on_change.clone();
                    let bg = if checked { accent } else { palette().control_pressed };
                    let knob_x = if checked { 32.0 } else { 12.0 };
                    Box(
                        extra_mod
                            .clone()
                            .size_points(44.0, 24.0)
                            .clickable(move |_| {
                                if let Some(ref f) = cb {
                                    f(vec![Val::Bool(!checked)]);
                                }
                            })
                            .draw_behind(move |scope| {
                                scope.draw_round_rect_at(
                                    rect_xywh(0.0, 0.0, 44.0, 24.0),
                                    Brush::solid(bg),
                                    CornerRadii::uniform(12.0),
                                );
                                scope.draw_circle(
                                    Brush::solid(Color::from_rgb_u8(248, 250, 252)),
                                    Point::new(knob_x, 12.0),
                                    9.0,
                                );
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                });
                Ok(Val::Null)
            }
            "Checkbox" => {
                if let Err(e) = self.require_compose("Checkbox") {
                    return Some(Err(e));
                }
                let checked = args.first().is_some_and(Val::is_truthy);
                let on_change = args.iter().find_map(Val::as_closure).map(|c| self.make_event_callback(c));
                let label = args.iter().find_map(|v| match v {
                    Val::Str(s) => Some(s.clone()),
                    _ => None,
                });
                let accent = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_color(v))
                    .unwrap_or(palette().accent);
                let (field, edge) = (palette().field, palette().label_tertiary);
                let extra_mod = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(Modifier::empty);
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    let cb = on_change.clone();
                    let lbl = label.clone();
                    Row(
                        extra_mod.clone().clickable(move |_| {
                            if let Some(ref f) = cb {
                                f(vec![Val::Bool(!checked)]);
                            }
                        }),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(8.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            Box(
                                Modifier::empty().size_points(20.0, 20.0).draw_behind(move |scope| {
                                    let r = rect_xywh(0.0, 0.0, 20.0, 20.0);
                                    if checked {
                                        scope.draw_round_rect_at(r, Brush::solid(accent), CornerRadii::uniform(5.0));
                                        let w = Brush::solid(ink_on(accent));
                                        scope.draw_line(w.clone(), Point::new(4.5, 10.5), Point::new(8.5, 14.5), Stroke::new(2.2));
                                        scope.draw_line(w, Point::new(8.5, 14.5), Point::new(15.5, 5.5), Stroke::new(2.2));
                                    } else {
                                        scope.draw_round_rect_at(r, Brush::solid(field), CornerRadii::uniform(5.0));
                                        scope.draw_round_rect_at_stroked(r, Brush::solid(edge), CornerRadii::uniform(5.0), Stroke::new(1.5));
                                    }
                                }),
                                BoxSpec::default(),
                                || {},
                            );
                            if let Some(ref s) = lbl {
                                Text(s.clone(), Modifier::empty(), text(palette().label, size::BODY));
                            }
                        },
                    );
                });
                Ok(Val::Null)
            }
            "Canvas" => {
                if let Err(e) = self.require_compose("Canvas") {
                    return Some(Err(e));
                }
                let modifier = args
                    .first()
                    .and_then(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from("Canvas(modifier, |c| { ... })")));
                };
                let cb = self.make_draw_callback(cl);
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    let draw = cb.clone();
                    Box(modifier.clone().draw_behind(move |scope| draw(scope)), BoxSpec::default(), || {});
                });
                Ok(Val::Null)
            }
            "LazyColumn" => {
                if let Err(e) = self.require_compose("LazyColumn") {
                    return Some(Err(e));
                }
                let count = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0).clamp(0, 500) as usize;
                let modifier = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width());
                let spacing = args
                    .iter()
                    .skip(1)
                    .find_map(|v| v.as_f32().ok())
                    .unwrap_or(6.0);
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from("LazyColumn(count, modifier?, spacing?, |i| { ... })")));
                };
                let sk = self.arena.borrow_mut().next_auto_key("lazy_scr");
                let scroll = {
                    let mut st = self.store.borrow_mut();
                    if let Some(h) = st.find_remember(&sk).and_then(|v| v.as_opaque()) {
                        st.scrolls[(h & IDX_MASK) as usize].clone()
                    } else {
                        let s = ScrollState::new(0.0);
                        let idx = st.scrolls.len();
                        st.scrolls.push(s.clone());
                        st.put_remember(sk, tag_id(TAG_SCROLL, idx));
                        s
                    }
                };
                let nk = self.arena.borrow_mut().next_node_key();
                let host = self.child_host();
                cranpose::key(nk, move || {
                    let cl_outer = cl.clone();
                    let h = host.child_host();
                    Column(
                        modifier.clone().vertical_scroll(scroll.clone(), false),
                        ColumnSpec {
                            vertical_arrangement: LinearArrangement::SpacedBy(spacing),
                            horizontal_alignment: HorizontalAlignment::Start,
                        },
                        move || {
                            for i in 0..count {
                                let cl_i = cl_outer.clone();
                                let mut hi = h.child_host();
                                cranpose::key(i as u64, move || {
                                    hi.arena.borrow_mut().key_prefix.push(format!("{i}"));
                                    if let Err(err) = invoke_closure_hosted(
                                        &cl_i,
                                        vec![Val::Int(i as i64)],
                                        FRAME_STEP_LIMIT,
                                        Rc::clone(&hi.steps),
                                        &mut hi,
                                    ) {
                                        hi.arena.borrow_mut().record_error(err);
                                    }
                                    hi.arena.borrow_mut().key_prefix.pop();
                                });
                            }
                        },
                    );
                });
                Ok(Val::Null)
            }
            _ => return None,
        };
        Some(res)
    }
}

/// Renders the Cranpose Apps desktop window containing a switcher strip and live script tree.
#[composable]
pub fn ComposeAppsView(host_rev: u64) {
    let _ = host_rev;
    let store = remember(|| Rc::new(RefCell::new(PersistentStore::new()))).with(|r| Rc::clone(r));
    let rev_state = rememberMutableStateOf(|| 0u64);
    let _rev_tick = rev_state.get();

    let (active_name, active_code, active_rev) = {
        let guard = ACTIVE_APP.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(a) => (a.name.clone(), a.code.clone(), a.revision),
            None => (String::from("showcase"), String::from(STARTER_SHOWCASE), 1),
        }
    };

    let (program, parse_err) = {
        let mut st = store.borrow_mut();
        if st.revision != active_rev {
            st.reset_for(active_rev, &active_code);
        }
        let running = st.advance_clock();
        HAS_ACTIVE_ANIMS.store(running, Ordering::Release);
        (st.program.clone(), st.last_error.clone())
    };

    let mut tabs = vec![String::from("showcase")];
    for name in list_saved_apps() {
        if name != "showcase" {
            tabs.push(name);
        }
    }

    Column(
        Modifier::empty().fill_max_size().padding(10.0),
        ColumnSpec {
            vertical_arrangement: LinearArrangement::SpacedBy(8.0),
            horizontal_alignment: HorizontalAlignment::Start,
        },
        move || {
            crate::tasks::TaskLauncher(crate::tasks::view_revision());
            crate::interactive::Launcher(crate::interactive::revision());
            let tabs_row = tabs.clone();
            let active_row = active_name.clone();
            let store_reset = Rc::clone(&store);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec {
                    horizontal_arrangement: LinearArrangement::SpaceBetween,
                    vertical_alignment: VerticalAlignment::CenterVertically,
                },
                move || {
                    let t2 = tabs_row.clone();
                    let a2 = active_row.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            for app_name in t2.iter().take(10) {
                                let is_cur = *app_name == a2;
                                let target = app_name.clone();
                                ToggleButton(format!("compose:{app_name}"), app_name.clone(), is_cur, move || {
                                    let _ = select_app(&target);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                });
                            }
                        },
                    );
                    let sr = Rc::clone(&store_reset);
                    PushButton("compose:reset".into(), "Reset State".into(), ButtonKind::Normal, true, move || {
                        sr.borrow_mut().revision = 0;
                        rev_state.set(rev_state.get().wrapping_add(1));
                        NEEDS_RECOMPOSE.store(true, Ordering::Release);
                    });
                },
            );

            let prog_box = program.clone();
            let store_box = Rc::clone(&store);
            let perr_box = parse_err.clone();
            Box(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(palette().content)
                    .rounded_corners(radius::ROW),
                BoxSpec {
                    content_alignment: Alignment::BOTTOM_CENTER,
                    propagate_min_constraints: false,
                },
                move || {
                    let arena = Rc::new(RefCell::new(FrameArena::default()));
                    let runtime_err = if let Some(ref prog) = prog_box {
                        let steps = Rc::new(Cell::new(0));
                        let prog_c = Rc::clone(prog);
                        let store_c = Rc::clone(&store_box);
                        let arena_c = Rc::clone(&arena);
                        let top_err_cell: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
                        let tec = Rc::clone(&top_err_cell);
                        cranpose::key(active_rev, move || {
                            let mut host = ComposeHost {
                                store: Rc::clone(&store_c),
                                arena: Rc::clone(&arena_c),
                                rev_state,
                                steps: Rc::clone(&steps),
                                phase: EvalPhase::Compose,
                            };
                            let err = exec_program_hosted(&prog_c, FRAME_STEP_LIMIT, Rc::clone(&steps), &mut host).err();
                            *tec.borrow_mut() = err;
                        });
                        let top_err = top_err_cell.borrow_mut().take();
                        let nested_err = arena.borrow().first_error.clone();
                        top_err.or(nested_err)
                    } else {
                        None
                    };

                    if let Some(err) = perr_box.clone().or(runtime_err) {
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .background(palette().panel)
                                .rounded_corners(radius::ROW)
                                .border(1.0, palette().red, RoundedCornerShape::uniform(radius::ROW))
                                .padding(space::M),
                            BoxSpec::default(),
                            move || {
                                Text(
                                    format!("The program failed: {err}"),
                                    Modifier::empty(),
                                    text(palette().red, size::BODY),
                                );
                            },
                        );
                    }
                },
            );
        },
    );
}

/// White or black, whichever a person reads better on `fill`.
fn ink_on(fill: Color) -> Color {
    let light = 0.299 * fill.0 + 0.587 * fill.1 + 0.114 * fill.2;
    if light > 0.62 { Color::BLACK } else { Color::WHITE }
}

const STARTER_SHOWCASE: &str = r##"
fn App() {
    let count = remember(|| mutable_state(3));
    let level = remember(|| mutable_state(0.68));
    let active = remember(|| mutable_state(true));
    let show_grid = remember(|| mutable_state(true));
    let pulse = remember(|| animatable(1.0));
    let scroll = remember_scroll_state();

    launched_effect(count.get(), || {
        pulse.snap_to(1.09);
        pulse.animate_to(1.0, spring(0.55, 360.0));
    });

    let hero_accent = animate_color(
        if active.get() { Color.hex("#38bdf8") } else { Color.hex("#a78bfa") },
        tween(280, "fast_out_slow_in"),
    );
    let smooth_level = animate_float(level.get(), spring(0.75, 280.0));

    Column(
        Modifier.fill_max_size().vertical_scroll(scroll).padding(6),
        Arrangement.spaced_by(12),
        || {
            Box(
                Modifier
                    .fill_max_width()
                    .background_brush(Brush.linear([Color.hex("#0f172a"), Color.hex("#1e3a5f"), hero_accent.alpha(0.45)]), 14)
                    .rounded_corners(14)
                    .border(1.2, hero_accent.alpha(0.75), 14)
                    .padding(16),
                || {
                    Row(Modifier.fill_max_width(), Arrangement.space_between, Alignment.center_vertically, || {
                        Column(Arrangement.spaced_by(4), || {
                            Text("A Program in One Script", TextStyle(19, Color.white, 700));
                            Text("Change it with the AI model or in Code Studio", TextStyle(12.5, Color.white.alpha(0.8)));
                        });
                        Box(
                            Modifier
                                .graphics_layer(pulse.value(), pulse.value(), 0, 0, 0, 1, 6)
                                .background(hero_accent.alpha(0.22))
                                .rounded_corners(10)
                                .border(1, hero_accent, 10)
                                .padding_xy(14, 8),
                            || {
                                Text("Count " + count.get(), TextStyle(15, Color.white, 700));
                            },
                        );
                    });
                },
            );

            Row(Modifier.fill_max_width(), Arrangement.spaced_by(10), || {
                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Buttons and Switches", TextStyle(14, Color.label, 700));
                        Row(Arrangement.spaced_by(8), || {
                            Button("-1", Color.hex("#334155"), || { count.set(count.get() - 1); });
                            Button("+1", Color.hex("#2563eb"), || { count.set(count.get() + 1); });
                            Button("Burst", Color.hex("#0d9488"), || {
                                pulse.snap_to(1.16);
                                pulse.animate_to(1.0, spring(0.42, 420.0));
                            });
                        });
                        Row(Arrangement.spaced_by(12), Alignment.center_vertically, || {
                            Switch(active.get(), |v| { active.set(v); }, hero_accent);
                            Text(if active.get() { "Cyan" } else { "Violet" }, TextStyle(12.5, Color.label));
                        });
                        Checkbox(show_grid.get(), |v| { show_grid.set(v); }, "Lines behind the bars", hero_accent);
                    });
                });

                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Level: " + int(smooth_level * 100) + "%", TextStyle(14, Color.label, 700));
                        Slider(level.get(), |v| { level.set(v); }, 0.0, 1.0, 260.0, hero_accent);
                        ProgressBar(smooth_level, hero_accent, Color.control, 12);
                        Text("Click the slider to set the height of the bars.", TextStyle(11.5, Color.secondary));
                    });
                });
            });

            Card(Modifier.fill_max_width(), Color.card, Color.line, 12, || {
                Column(Arrangement.spaced_by(8), || {
                    Text("Drawing", TextStyle(14, Color.label, 700));
                    let lv = smooth_level;
                    let cnt = count.get();
                    let grid = show_grid.get();
                    Canvas(Modifier.fill_max_width().height(130), |c| {
                        let w = c.width();
                        let h = c.height();
                        c.round_rect(0, 0, w, h, 8, Color.control);
                        if grid {
                            for g in 1..4 {
                                let gy = h * g / 4.0;
                                c.line(8, gy, w - 8, gy, 1, Color.rgba(148, 163, 184, 0.16));
                            }
                        }
                        let bars = 18;
                        let step = (w - 24) / bars;
                        for i in 0..bars {
                            let phase = i * 0.45 + cnt * 0.6;
                            let amp = (0.25 + 0.72 * lv) * (0.5 + 0.5 * sin(phase));
                            let bh = (h - 24) * amp;
                            let bx = 12 + i * step + 2;
                            let bw = step - 5;
                            let col = Color.lerp(Color.hex("#38bdf8"), Color.hex("#a78bfa"), i / 17.0);
                            c.round_rect(bx, h - 12 - bh, bw, bh, 4, col);
                        }
                    });
                });
            });
        },
    );
}
"##;

const API_DOCS: &str = r##"Use task_value("name","peak") or task_value("name","latest") to read a task (number or null).
Cranpose Live Compose Runtime (`compose_app` tool, files in `/ram/apps/<name>.cp.cs`):
Define `fn App() { ... }` using Jetpack-Compose-style declarative CranScript (supports `.` method chaining, `|| { ... }` / `|x| expr` closures, and `if cond { a } else { b }` expressions).

State & Lifecycle (keys are optional; positional Compose slot keys are assigned automatically):
- remember(|| init) / remember("key", || init)
- mutable_state(init) -> `.get()`, `.set(val)`, `.value`
- derived_state(|| expr)
- launched_effect(dep, || { ... }) / launched_effect("key", dep, || { ... })
- remember_scroll_state() / remember_scroll_state("key") -> `.value()`, `.scroll_to(px)`
- remember_text_state(initial) / remember_text_state("key", initial) -> `.text()`, `.set(str)`
- key(id, || { ... }), frame_time_secs()

Animations (real damped springs & cubic-bezier tweens at ~60 Hz):
- spring(damping_ratio, stiffness)  // defaults: 0.75, 400.0
- tween(duration_ms, easing)        // easing: "linear", "ease", "ease_in", "ease_out", "ease_in_out", "fast_out_slow_in"
- animate_float(target, spec?) / animate_float("key", target, spec?)
- animate_color(color, spec?) / animate_color("key", color, spec?)
- animatable(initial) -> `.value()`, `.target()`, `.is_running()`, `.snap_to(v)`, `.animate_to(target, spec?)`

Modifier (`Modifier` or `Modifier()`, chainable):
- fill_max_size(), fill_max_size_fraction(f), fill_max_width(), fill_max_width_fraction(f), fill_max_height(), fill_max_height_fraction(f)
- size(s) / size(w, h), size_points(w, h), width(w), height(h), required_size(w, h), required_width(w), required_height(w), width_in(min, max), height_in(min, max)
- weight(w), weight_fill(w, fill)
- padding(all) / padding(h, v) / padding(l, t, r, b), padding_xy(h, v), padding_symmetric(h, v), padding_horizontal(h), padding_vertical(v), padding_each(l, t, r, b)
- offset(x, y), clip_to_bounds(), z_index(z), shadow(elevation)
- background(color_or_brush), background_brush(brush, radius?), rounded_corners(r), rounded_corner_shape(tl, tr, br, bl), border(width, color_or_brush, radius?)
- alpha(a), scale(s), scale_xy(sx, sy), rotate(deg), graphics_layer(sx, sy, rot_z, tx, ty, alpha, shadow?)
- clickable(|| { ... }), clickable_xy(|x, y| { ... }), clickable_on_press(|| { ... })
- vertical_scroll(scroll), horizontal_scroll(scroll)
- draw_behind(|c| { ... }), draw_with_content(|c| { ... })

Colors, Brushes, Layout, TextStyle:
- Color.rgb(r,g,b), Color.rgba(r,g,b,a), Color.hex("#rrggbb"|"#rrggbbaa"), Color.hsv(h,s,v,a?), Color.lerp(a,b,t), c.alpha(a)
- Color.white, black, transparent, red, green, blue, cyan, amber, violet, rose, emerald, slate
- Color.label, secondary, card, line, control, accent follow Light and Dark. The window has the background of the desktop look, so use Color.label for text
- Brush.solid(c), Brush.linear([c..]), Brush.linear_range([c..], x0, y0, x1, y1), Brush.vertical([c..]), Brush.horizontal([c..]), Brush.radial([c..], cx, cy, r), Brush.sweep([c..], cx, cy)
- Arrangement.start, end, center, space_between, space_around, space_evenly, spaced_by(dp)
- Alignment.top_start, top_center, top_end, center_start, center, center_end, bottom_start, bottom_center, bottom_end, start, center_horizontally, end, top, center_vertically, bottom
- TextStyle(size_sp, color, weight?)

Composables:
- Column(modifier?, arrangement?, alignment?, || { ... })
- Row(modifier?, arrangement?, alignment?, || { ... })
- Box(modifier?, alignment?, || { ... })
- Card / Surface(modifier?, bg_color?, border_color?, radius?, || { ... })
- Spacer(modifier_or_dp), Divider(modifier?, color?, thickness?)
- Text(str, modifier?, style_or_color?, size?)
- Button("label", modifier?, bg_color?, radius?, || on_click) or Button(modifier, || on_click, || content)
- TextField(text_state, modifier?, style?)
- ProgressBar(progress_0_to_1, modifier?, accent?, track?, height?)
- Slider(value, |v| { ... }, modifier?, min?, max?, width?, accent?)
- Switch(checked, |b| { ... }, modifier?, accent?)
- Checkbox(checked, |b| { ... }, "label"?, modifier?, accent?)
- Canvas(modifier, |c| { ... })  // c.width(), c.height(), rect(x,y,w,h,paint), round_rect(x,y,w,h,r,paint), stroke_rect(x,y,w,h,w,paint), stroke_round_rect(x,y,w,h,r,w,paint), circle(cx,cy,r,paint), stroke_circle(cx,cy,r,w,paint), line(x0,y0,x1,y1,w,paint), draw_content()
- LazyColumn(count, modifier?, spacing?, |i| { ... })
"##;
