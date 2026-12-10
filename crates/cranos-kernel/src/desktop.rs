//! Bare-metal floating and tiling window manager state for the CranOS Desktop Environment.
//!
//! Manages 7 built-in applications (`Chat`, `Kiwix`, `Files`, `Web`, `Models`, `Triage`,
//! `Terminal`), Z-order focus, titlebar drag-to-move, double-click maximize/restore,
//! bottom-right corner resize, automatic master-stack tiling, popovers, and active text
//! input routing. Zero hotkey memorization required.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ext4::FsDirEntry;
use crate::search_index::IndexHit;
use crate::web::SearchResult;
use crate::zim::{ZimArchiveInfo, ZimSearchHit};

pub const TOP_BAR_H: f32 = 38.0;
pub const DOCK_AREA_H: f32 = 66.0;
pub const TITLE_BAR_H: f32 = 34.0;
pub const WIN_CTRL_W: f32 = 104.0; // reserved right edge on titlebar for min/max/close buttons
pub const RESIZE_GRIP: f32 = 22.0;
pub const MIN_WIN_W: f32 = 460.0;
pub const MIN_WIN_H: f32 = 300.0;
pub const TILE_GAP: f32 = 10.0;
pub const WORKSPACE_PAD: f32 = 12.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AppId {
    Chat = 0,
    Kiwix = 1,
    Files = 2,
    Editor = 3,
    Web = 4,
    Models = 5,
    Triage = 6,
    Terminal = 7,
    ComposeApp = 8,
}

pub const APP_COUNT: usize = 9;

pub const ALL_APPS: [AppId; APP_COUNT] = [
    AppId::Chat,
    AppId::Kiwix,
    AppId::Files,
    AppId::Editor,
    AppId::Web,
    AppId::Models,
    AppId::Triage,
    AppId::Terminal,
    AppId::ComposeApp,
];

impl AppId {
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Chat => "AI Chat",
            Self::Kiwix => "Kiwix Library",
            Self::Files => "Files & Search",
            Self::Editor => "Code Studio",
            Self::Web => "Web Search",
            Self::Models => "Models & GPU",
            Self::Triage => "System & Triage",
            Self::Terminal => "Terminal",
            Self::ComposeApp => "Cranpose Apps",
        }
    }

    pub const fn dock_label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Kiwix => "Kiwix",
            Self::Files => "Files",
            Self::Editor => "Code",
            Self::Web => "Web",
            Self::Models => "Models",
            Self::Triage => "System",
            Self::Terminal => "Term",
            Self::ComposeApp => "Apps",
        }
    }

    pub const fn badge(self) -> &'static str {
        match self {
            Self::Chat => "AI",
            Self::Kiwix => "KW",
            Self::Files => "FS",
            Self::Editor => "ED",
            Self::Web => "WB",
            Self::Models => "MD",
            Self::Triage => "HW",
            Self::Terminal => ">_",
            Self::ComposeApp => "CP",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::Chat => "Local LLM assistant with tool calling",
            Self::Kiwix => "Offline Wikipedia, StackOverflow & ZIM reader",
            Self::Files => "Browse ext4, NTFS, ESP & RAM BM25 index",
            Self::Editor => "Edit & run CranScript or Ring-3 x86_64 code",
            Self::Web => "Verified pure-Rust TLS 1.3 web search & reader",
            Self::Models => "Load GGUF models & configure bare-metal GPU",
            Self::Triage => "NVMe/SATA SMART, MCA, PCIe & ACPI forensics",
            Self::Terminal => "CranScript console & Ring-3 x86_64 sandbox",
            Self::ComposeApp => "Live Jetpack-Compose-style Cranpose apps",
        }
    }

    pub const fn accent_rgb(self) -> (u8, u8, u8) {
        match self {
            Self::Chat => (56, 189, 248),     // sky cyan
            Self::Kiwix => (52, 211, 153),    // emerald
            Self::Files => (251, 191, 36),    // amber
            Self::Editor => (244, 114, 182),  // coral pink
            Self::Web => (129, 140, 248),     // indigo
            Self::Models => (192, 132, 252),  // violet
            Self::Triage => (251, 113, 133),  // rose
            Self::Terminal => (45, 212, 191), // teal
            Self::ComposeApp => (96, 165, 250), // bright azure
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chat" | "ai" => Some(Self::Chat),
            "kiwix" | "zim" | "wiki" => Some(Self::Kiwix),
            "files" | "fs" | "search" => Some(Self::Files),
            "editor" | "code" | "ide" | "studio" => Some(Self::Editor),
            "web" | "browser" => Some(Self::Web),
            "models" | "model" | "gpu" => Some(Self::Models),
            "triage" | "system" | "sys" | "hw" => Some(Self::Triage),
            "terminal" | "term" | "console" | "script" => Some(Self::Terminal),
            "apps" | "compose" | "composeapp" | "compose_app" => Some(Self::ComposeApp),
            _ => None,
        }
    }

    pub const fn default_input(self) -> InputTarget {
        match self {
            Self::Chat => InputTarget::ChatDraft,
            Self::Kiwix => InputTarget::KiwixQuery,
            Self::Files => InputTarget::FilesSearch,
            Self::Editor => InputTarget::EditorBody,
            Self::Web => InputTarget::WebQuery,
            Self::Terminal => InputTarget::TerminalCmd,
            Self::Models | Self::Triage | Self::ComposeApp => InputTarget::None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutMode {
    Floating,
    Tiled,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SnapZone {
    Left,
    Right,
    Maximize,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl SnapZone {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "left" | "l" => Some(Self::Left),
            "right" | "r" => Some(Self::Right),
            "max" | "maximize" | "full" | "top" => Some(Self::Maximize),
            "tl" | "top_left" | "topleft" => Some(Self::TopLeft),
            "tr" | "top_right" | "topright" => Some(Self::TopRight),
            "bl" | "bottom_left" | "bottomleft" => Some(Self::BottomLeft),
            "br" | "bottom_right" | "bottomright" => Some(Self::BottomRight),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "Left Half",
            Self::Right => "Right Half",
            Self::Maximize => "Maximized",
            Self::TopLeft => "Top Left",
            Self::TopRight => "Top Right",
            Self::BottomLeft => "Bottom Left",
            Self::BottomRight => "Bottom Right",
        }
    }

    pub fn rect_for(self, ws_w: f32, ws_h: f32) -> WinRect {
        let p = WORKSPACE_PAD;
        let g = TILE_GAP;
        let aw = (ws_w - p * 2.0).max(MIN_WIN_W);
        let ah = (ws_h - p * 2.0).max(MIN_WIN_H);
        let hw = ((aw - g) * 0.5).max(MIN_WIN_W * 0.6);
        let hh = ((ah - g) * 0.5).max(MIN_WIN_H * 0.7);
        match self {
            Self::Left => WinRect { x: p, y: p, w: hw, h: ah },
            Self::Right => WinRect { x: p + hw + g, y: p, w: aw - hw - g, h: ah },
            Self::Maximize => WinRect { x: p, y: p, w: aw, h: ah },
            Self::TopLeft => WinRect { x: p, y: p, w: hw, h: hh },
            Self::TopRight => WinRect { x: p + hw + g, y: p, w: aw - hw - g, h: hh },
            Self::BottomLeft => WinRect { x: p, y: p + hh + g, w: hw, h: ah - hh - g },
            Self::BottomRight => WinRect { x: p + hw + g, y: p + hh + g, w: aw - hw - g, h: ah - hh - g },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WallpaperTheme {
    Midnight,
    Emerald,
    Nebula,
    Slate,
}

pub const ALL_THEMES: [WallpaperTheme; 4] = [
    WallpaperTheme::Midnight,
    WallpaperTheme::Emerald,
    WallpaperTheme::Nebula,
    WallpaperTheme::Slate,
];

impl WallpaperTheme {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "midnight" | "ocean" | "blue" => Some(Self::Midnight),
            "emerald" | "forest" | "green" => Some(Self::Emerald),
            "nebula" | "violet" | "purple" => Some(Self::Nebula),
            "slate" | "mono" | "carbon" => Some(Self::Slate),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Midnight => "Midnight",
            Self::Emerald => "Emerald",
            Self::Nebula => "Nebula",
            Self::Slate => "Slate",
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::Midnight => "midnight",
            Self::Emerald => "emerald",
            Self::Nebula => "nebula",
            Self::Slate => "slate",
        }
    }

    pub const fn bg_rgb(self) -> (u8, u8, u8) {
        match self {
            Self::Midnight => (6, 10, 18),
            Self::Emerald => (5, 13, 14),
            Self::Nebula => (10, 8, 20),
            Self::Slate => (10, 12, 16),
        }
    }

    pub const fn glow_rgbs(self) -> [(u8, u8, u8); 3] {
        match self {
            Self::Midnight => [(14, 116, 144), (16, 128, 92), (99, 102, 241)],
            Self::Emerald => [(16, 148, 106), (20, 130, 140), (74, 222, 128)],
            Self::Nebula => [(139, 92, 246), (219, 39, 119), (56, 189, 248)],
            Self::Slate => [(71, 85, 105), (51, 65, 85), (100, 116, 139)],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputTarget {
    None,
    ChatDraft,
    KiwixQuery,
    FilesSearch,
    EditorBody,
    EditorName,
    WebQuery,
    TerminalCmd,
}

#[derive(Clone, Copy, Debug)]
pub struct WinRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl WinRect {
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WindowState {
    pub open: bool,
    pub minimized: bool,
    pub maximized: bool,
    pub workspace: u8,
    pub rect: WinRect,
    pub saved_rect: WinRect,
}

#[derive(Clone, Copy, Debug)]
enum DragOp {
    Move {
        id: AppId,
        grab_dx: f32,
        grab_dy: f32,
    },
    Resize {
        id: AppId,
        start_px: f32,
        start_py: f32,
        start_w: f32,
        start_h: f32,
    },
}

pub enum PointerDownResult {
    PassThrough,
    Captured,
    RaisedPassThrough,
}

pub struct DesktopState {
    pub screen_w: f32,
    pub screen_h: f32,
    pub windows: [WindowState; APP_COUNT],
    pub z_order: Vec<AppId>,
    pub active_ws: u8,
    pub ws_layouts: [LayoutMode; 2],
    pub layout: LayoutMode,
    pub theme: WallpaperTheme,
    pub launcher_open: bool,
    pub power_menu_open: bool,
    pub context_menu: Option<(f32, f32)>,
    pub snap_preview: Option<SnapZone>,
    pub toast_text: String,
    pub toast_until_ns: u64,
    pub active_input: InputTarget,
    pub clock_text: String,
    drag: Option<DragOp>,
    last_title_click_ns: u64,
    last_title_click_app: Option<AppId>,
}

fn default_rect(id: AppId, ws_w: f32, ws_h: f32) -> WinRect {
    let clamp = |x: f32, y: f32, w: f32, h: f32| {
        let rw = w.min((ws_w - 24.0).max(MIN_WIN_W));
        let rh = h.min((ws_h - 24.0).max(MIN_WIN_H));
        WinRect {
            x: x.clamp(8.0, (ws_w - rw - 8.0).max(8.0)),
            y: y.clamp(8.0, (ws_h - rh - 8.0).max(8.0)),
            w: rw,
            h: rh,
        }
    };
    match id {
        AppId::Chat => clamp(ws_w * 0.14, 24.0, ws_w * 0.72, ws_h - 48.0),
        AppId::Kiwix => clamp(48.0, 26.0, ws_w * 0.68, ws_h - 56.0),
        AppId::Files => clamp(120.0, 48.0, ws_w * 0.64, ws_h - 92.0),
        AppId::Editor => clamp(96.0, 34.0, ws_w * 0.66, ws_h - 70.0),
        AppId::Web => clamp(170.0, 40.0, ws_w * 0.62, ws_h - 84.0),
        AppId::Models => clamp(ws_w * 0.16, 30.0, ws_w * 0.68, ws_h - 60.0),
        AppId::Triage => clamp(140.0, 32.0, ws_w * 0.66, ws_h - 68.0),
        AppId::Terminal => clamp(240.0, 74.0, ws_w * 0.56, ws_h - 138.0),
        AppId::ComposeApp => clamp(ws_w * 0.16, 34.0, ws_w * 0.68, ws_h - 68.0),
    }
}

impl DesktopState {
    pub fn new(screen_w: f32, screen_h: f32, has_model: bool) -> Self {
        let ws_w = screen_w.max(640.0);
        let ws_h = (screen_h - TOP_BAR_H - DOCK_AREA_H).max(360.0);
        let windows = ALL_APPS.map(|id| {
            let rect = default_rect(id, ws_w, ws_h);
            let open = if has_model {
                id == AppId::Chat
            } else {
                id == AppId::Models
            };
            WindowState {
                open,
                minimized: false,
                maximized: false,
                workspace: 0,
                rect,
                saved_rect: rect,
            }
        });
        let initial = if has_model { AppId::Chat } else { AppId::Models };
        Self {
            screen_w: ws_w,
            screen_h: screen_h.max(480.0),
            windows,
            z_order: vec![initial],
            active_ws: 0,
            ws_layouts: [LayoutMode::Floating, LayoutMode::Floating],
            layout: LayoutMode::Floating,
            theme: WallpaperTheme::Midnight,
            launcher_open: false,
            power_menu_open: false,
            context_menu: None,
            snap_preview: None,
            toast_text: String::new(),
            toast_until_ns: 0,
            active_input: initial.default_input(),
            clock_text: String::from("--:-- UTC"),
            drag: None,
            last_title_click_ns: 0,
            last_title_click_app: None,
        }
    }

    pub fn workspace_w(&self) -> f32 {
        self.screen_w
    }

    pub fn workspace_h(&self) -> f32 {
        (self.screen_h - TOP_BAR_H - DOCK_AREA_H).max(320.0)
    }

    pub fn is_visible(&self, id: AppId) -> bool {
        let w = self.windows[id.index()];
        w.open && !w.minimized && w.workspace == self.active_ws
    }

    pub fn ws_open_count(&self, ws: u8) -> usize {
        self.windows
            .iter()
            .filter(|w| w.open && w.workspace == ws)
            .count()
    }

    pub fn switch_workspace(&mut self, ws: u8) {
        let target = ws.min(1);
        if self.active_ws == target {
            self.close_popovers();
            return;
        }
        self.active_ws = target;
        self.layout = self.ws_layouts[target as usize];
        self.drag = None;
        self.snap_preview = None;
        self.close_popovers();
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn move_to_workspace(&mut self, id: AppId, ws: u8) {
        let target = ws.min(1);
        let w = &mut self.windows[id.index()];
        if w.open {
            w.workspace = target;
            w.minimized = false;
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn show_toast(&mut self, msg: String, now_ns: u64) {
        self.toast_text = msg;
        self.toast_until_ns = now_ns.saturating_add(3_500_000_000);
    }

    pub fn expire_toast(&mut self, now_ns: u64) -> bool {
        if !self.toast_text.is_empty() && now_ns >= self.toast_until_ns {
            self.toast_text.clear();
            self.toast_until_ns = 0;
            return true;
        }
        false
    }

    pub fn focused(&self) -> Option<AppId> {
        self.z_order.iter().rev().copied().find(|&id| self.is_visible(id))
    }

    pub fn is_focused(&self, id: AppId) -> bool {
        self.focused() == Some(id)
    }

    pub fn close_popovers(&mut self) {
        self.launcher_open = false;
        self.power_menu_open = false;
        self.context_menu = None;
    }

    pub fn open_context_menu(&mut self, sx: f32, sy: f32) {
        self.launcher_open = false;
        self.power_menu_open = false;
        let wx = sx.clamp(8.0, (self.workspace_w() - 246.0).max(8.0));
        let wy = (sy - TOP_BAR_H).clamp(8.0, (self.workspace_h() - 320.0).max(8.0));
        self.context_menu = Some((wx, wy));
    }

    pub fn open_or_focus(&mut self, id: AppId) {
        let cur_ws = self.active_ws;
        let w = &mut self.windows[id.index()];
        if !w.open {
            w.workspace = cur_ws;
        } else if w.workspace != cur_ws {
            self.active_ws = w.workspace;
            self.layout = self.ws_layouts[self.active_ws as usize];
        }
        w.open = true;
        w.minimized = false;
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.active_input = id.default_input();
        self.close_popovers();
    }

    pub fn dock_click(&mut self, id: AppId) {
        if self.is_focused(id) {
            self.minimize(id);
        } else {
            self.open_or_focus(id);
        }
    }

    pub fn close(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        w.open = false;
        w.minimized = false;
        w.maximized = false;
        self.z_order.retain(|&x| x != id);
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn minimize(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        if w.open {
            w.minimized = true;
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn minimize_all(&mut self) {
        let ws = self.active_ws;
        for w in &mut self.windows {
            if w.open && w.workspace == ws {
                w.minimized = true;
            }
        }
        self.active_input = InputTarget::None;
        self.close_popovers();
    }

    pub fn toggle_maximize(&mut self, id: AppId) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let w = &mut self.windows[id.index()];
        if !w.open {
            return;
        }
        w.minimized = false;
        if w.maximized {
            w.rect = w.saved_rect;
            w.maximized = false;
        } else {
            w.saved_rect = w.rect;
            w.rect = WinRect {
                x: WORKSPACE_PAD,
                y: WORKSPACE_PAD,
                w: (ws_w - WORKSPACE_PAD * 2.0).max(MIN_WIN_W),
                h: (ws_h - WORKSPACE_PAD * 2.0).max(MIN_WIN_H),
            };
            w.maximized = true;
        }
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.active_input = id.default_input();
    }

    pub fn set_rect(&mut self, id: AppId, x: f32, y: f32, w: f32, h: f32) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let rw = w.clamp(MIN_WIN_W, ws_w);
        let rh = h.clamp(MIN_WIN_H, ws_h);
        let win = &mut self.windows[id.index()];
        win.maximized = false;
        win.rect = WinRect {
            x: x.clamp(0.0, (ws_w - 80.0).max(0.0)),
            y: y.clamp(0.0, (ws_h - TITLE_BAR_H).max(0.0)),
            w: rw,
            h: rh,
        };
    }

    pub fn snap_window(&mut self, id: AppId, zone: SnapZone) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        self.layout = LayoutMode::Floating;
        self.ws_layouts[self.active_ws as usize] = LayoutMode::Floating;
        let w = &mut self.windows[id.index()];
        if !w.open {
            w.open = true;
            w.workspace = self.active_ws;
        }
        w.minimized = false;
        if !w.maximized {
            w.saved_rect = w.rect;
        }
        w.maximized = zone == SnapZone::Maximize;
        w.rect = zone.rect_for(ws_w, ws_h);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.active_input = id.default_input();
        self.close_popovers();
    }

    pub fn toggle_layout(&mut self) {
        self.layout = match self.layout {
            LayoutMode::Floating => LayoutMode::Tiled,
            LayoutMode::Tiled => LayoutMode::Floating,
        };
        self.ws_layouts[self.active_ws as usize] = self.layout;
        self.snap_preview = None;
        self.close_popovers();
    }

    /// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint order.
    pub fn visible_rects(&self) -> Vec<(AppId, WinRect)> {
        let vis: Vec<AppId> = self
            .z_order
            .iter()
            .copied()
            .filter(|&id| self.is_visible(id))
            .collect();
        if vis.is_empty() {
            return Vec::new();
        }
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        if self.layout == LayoutMode::Floating {
            return vis
                .into_iter()
                .map(|id| {
                    let w = self.windows[id.index()];
                    let r = if w.maximized {
                        WinRect {
                            x: WORKSPACE_PAD,
                            y: WORKSPACE_PAD,
                            w: (ws_w - WORKSPACE_PAD * 2.0).max(MIN_WIN_W),
                            h: (ws_h - WORKSPACE_PAD * 2.0).max(MIN_WIN_H),
                        }
                    } else {
                        w.rect
                    };
                    (id, r)
                })
                .collect();
        }
        // Tiled layout: master-left + stacked-right (stable order by AppId so clicking focus does not jump windows).
        let mut ordered = vis;
        ordered.sort_by_key(|id| id.index());
        let x0 = WORKSPACE_PAD;
        let y0 = WORKSPACE_PAD;
        let avail_w = (ws_w - WORKSPACE_PAD * 2.0).max(MIN_WIN_W);
        let avail_h = (ws_h - WORKSPACE_PAD * 2.0).max(MIN_WIN_H);
        let n = ordered.len();
        if n == 1 {
            return vec![(
                ordered[0],
                WinRect {
                    x: x0,
                    y: y0,
                    w: avail_w,
                    h: avail_h,
                },
            )];
        }
        let left_w = ((avail_w - TILE_GAP) * 0.5).floor();
        let right_w = avail_w - TILE_GAP - left_w;
        let mut out = Vec::with_capacity(n);
        out.push((
            ordered[0],
            WinRect {
                x: x0,
                y: y0,
                w: left_w,
                h: avail_h,
            },
        ));
        let rn = n - 1;
        let row_h = ((avail_h - TILE_GAP * (rn.saturating_sub(1) as f32)) / rn as f32).floor();
        for (i, &id) in ordered[1..].iter().enumerate() {
            let ry = y0 + (i as f32) * (row_h + TILE_GAP);
            let rh = if i + 1 == rn {
                (y0 + avail_h - ry).max(120.0)
            } else {
                row_h.max(120.0)
            };
            out.push((
                id,
                WinRect {
                    x: x0 + left_w + TILE_GAP,
                    y: ry,
                    w: right_w,
                    h: rh,
                },
            ));
        }
        out
    }

    /// Returns the topmost visible window containing screen-logical coordinate `(sx, sy)`.
    pub fn window_at(&self, sx: f32, sy: f32) -> Option<(AppId, WinRect)> {
        if sy < TOP_BAR_H || sy >= self.screen_h - DOCK_AREA_H {
            return None;
        }
        let wx = sx;
        let wy = sy - TOP_BAR_H;
        let rects = self.visible_rects();
        for (id, r) in rects.into_iter().rev() {
            if r.contains(wx, wy) {
                return Some((id, r));
            }
        }
        None
    }

    pub fn handle_secondary_down(&mut self, sx: f32, sy: f32) -> bool {
        if sy < TOP_BAR_H || sy >= self.screen_h - DOCK_AREA_H {
            self.close_popovers();
            return true;
        }
        if self.window_at(sx, sy).is_none() {
            self.open_context_menu(sx, sy);
            return true;
        }
        if self.context_menu.is_some() {
            self.context_menu = None;
            return true;
        }
        false
    }

    pub fn handle_pointer_down(&mut self, sx: f32, sy: f32, now_ns: u64) -> PointerDownResult {
        // Let clicks inside open popovers pass directly to Cranpose buttons.
        if self.launcher_open && sx <= 350.0 && sy >= TOP_BAR_H && sy <= TOP_BAR_H + 550.0 {
            return PointerDownResult::PassThrough;
        }
        if self.power_menu_open
            && sx >= self.screen_w - 310.0
            && sy >= TOP_BAR_H
            && sy <= TOP_BAR_H + 410.0
        {
            return PointerDownResult::PassThrough;
        }
        if let Some((cx, cy)) = self.context_menu {
            let wy = sy - TOP_BAR_H;
            if sx >= cx && sx <= cx + 238.0 && wy >= cy && wy <= cy + 330.0 {
                return PointerDownResult::PassThrough;
            }
        }
        // Top bar and bottom dock are handled by Cranpose button widgets.
        if sy < TOP_BAR_H || sy >= self.screen_h - DOCK_AREA_H {
            return PointerDownResult::PassThrough;
        }
        let had_popover = self.launcher_open || self.power_menu_open || self.context_menu.is_some();
        self.close_popovers();

        let wy = sy - TOP_BAR_H;
        let Some((id, rect)) = self.window_at(sx, sy) else {
            return if had_popover {
                PointerDownResult::Captured
            } else {
                PointerDownResult::PassThrough
            };
        };

        let was_focused = self.is_focused(id);
        if !was_focused {
            self.z_order.retain(|&x| x != id);
            self.z_order.push(id);
            self.active_input = id.default_input();
        }

        if self.layout == LayoutMode::Floating {
            // Bottom-right corner resize handle
            if !self.windows[id.index()].maximized
                && sx >= rect.x + rect.w - RESIZE_GRIP
                && wy >= rect.y + rect.h - RESIZE_GRIP
            {
                self.drag = Some(DragOp::Resize {
                    id,
                    start_px: sx,
                    start_py: wy,
                    start_w: rect.w,
                    start_h: rect.h,
                });
                return PointerDownResult::Captured;
            }
            // Titlebar drag area (left of min/max/close traffic-light controls)
            if wy <= rect.y + TITLE_BAR_H && sx < rect.x + rect.w - WIN_CTRL_W {
                let is_dbl = self.last_title_click_app == Some(id)
                    && now_ns.saturating_sub(self.last_title_click_ns) < 400_000_000;
                self.last_title_click_app = Some(id);
                self.last_title_click_ns = now_ns;
                if is_dbl {
                    self.toggle_maximize(id);
                    return PointerDownResult::Captured;
                }
                if !self.windows[id.index()].maximized {
                    self.drag = Some(DragOp::Move {
                        id,
                        grab_dx: sx - rect.x,
                        grab_dy: wy - rect.y,
                    });
                    return PointerDownResult::Captured;
                }
            }
        }

        if !was_focused || had_popover {
            PointerDownResult::RaisedPassThrough
        } else {
            PointerDownResult::PassThrough
        }
    }

    pub fn handle_pointer_move(&mut self, sx: f32, sy: f32) -> bool {
        let Some(op) = self.drag else {
            return false;
        };
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let wy = (sy - TOP_BAR_H).clamp(0.0, ws_h);
        match op {
            DragOp::Move {
                id,
                grab_dx,
                grab_dy,
            } => {
                let win = &mut self.windows[id.index()];
                win.rect.x = (sx - grab_dx).clamp(-win.rect.w + 120.0, ws_w - 120.0);
                win.rect.y = (wy - grab_dy).clamp(0.0, (ws_h - TITLE_BAR_H).max(0.0));
                // Detect edge-snap preview zones while dragging floating titlebars.
                const EDGE: f32 = 18.0;
                self.snap_preview = if sx <= EDGE {
                    if wy <= 80.0 {
                        Some(SnapZone::TopLeft)
                    } else if wy >= ws_h - 80.0 {
                        Some(SnapZone::BottomLeft)
                    } else {
                        Some(SnapZone::Left)
                    }
                } else if sx >= ws_w - EDGE {
                    if wy <= 80.0 {
                        Some(SnapZone::TopRight)
                    } else if wy >= ws_h - 80.0 {
                        Some(SnapZone::BottomRight)
                    } else {
                        Some(SnapZone::Right)
                    }
                } else if wy <= 6.0 {
                    Some(SnapZone::Maximize)
                } else {
                    None
                };
            }
            DragOp::Resize {
                id,
                start_px,
                start_py,
                start_w,
                start_h,
            } => {
                self.snap_preview = None;
                let win = &mut self.windows[id.index()];
                let max_w = (ws_w - win.rect.x).max(MIN_WIN_W);
                let max_h = (ws_h - win.rect.y).max(MIN_WIN_H);
                win.rect.w = (start_w + (sx - start_px)).clamp(MIN_WIN_W, max_w);
                win.rect.h = (start_h + (wy - start_py)).clamp(MIN_WIN_H, max_h);
            }
        }
        true
    }

    pub fn handle_pointer_up(&mut self) -> Option<Option<SnapZone>> {
        let op = self.drag.take()?;
        let snapped = self.snap_preview.take();
        if let (DragOp::Move { id, .. }, Some(zone)) = (op, snapped) {
            self.snap_window(id, zone);
            return Some(Some(zone));
        }
        Some(None)
    }
}

/// Interactive state for the native offline Kiwix OpenZIM reader window.
#[derive(Clone, Default)]
pub struct KiwixUiState {
    pub catalog: Vec<ZimArchiveInfo>,
    pub selected_archive: String, // filename, alias, or "all"
    pub mode: String,             // "auto", "fulltext", or "prefix"
    pub query: String,
    pub status: String,
    pub hits: Vec<ZimSearchHit>,
    pub article_title: String,
    pub article_archive: String,
    pub article_path: String,
    pub article_text: String,
    pub article_offset: usize,
    pub article_total: usize,
    pub history: Vec<(String, String, String)>, // (archive, path, title)
}

impl KiwixUiState {
    pub fn new(catalog: Vec<ZimArchiveInfo>) -> Self {
        let selected = catalog
            .iter()
            .find(|z| z.filename.to_ascii_lowercase().contains("wikipedia_en_all"))
            .or_else(|| catalog.first())
            .map(|z| z.filename.clone())
            .unwrap_or_else(|| String::from("all"));
        Self {
            catalog,
            selected_archive: selected,
            mode: String::from("auto"),
            query: String::new(),
            status: String::from("Select an archive and search offline."),
            hits: Vec::new(),
            article_title: String::new(),
            article_archive: String::new(),
            article_path: String::new(),
            article_text: String::new(),
            article_offset: 0,
            article_total: 0,
            history: Vec::new(),
        }
    }
}

/// Interactive state for the bare-metal `Code Studio` scratchpad & runner (`AppId::Editor`).
#[derive(Clone)]
pub struct EditorUiState {
    pub filename: String,
    pub lines: Vec<String>,
    pub cursor_line: usize,
    pub is_asm: bool,
    pub dirty: bool,
    pub ram_files: Vec<(String, usize)>,
    pub output: String,
    pub output_ok: bool,
    pub last_error: String,
    pub status: String,
}

pub const EDITOR_TEMPLATES: [(&str, bool, &str); 4] = [
    (
        "ring3_math.asm",
        true,
        "; Ring-3 W^X+NX hardware-isolated x86_64 sandbox\n; Returns result in RAX (safe hardware fault trap)\nmov rax, 19\nmov rcx, 23\nadd rax, rcx\nret",
    ),
    (
        "fibonacci.cs",
        false,
        "// CranScript bare-metal Fibonacci demo\nlet a = 0;\nlet b = 1;\nfor i in 0..12 {\n  let next = a + b;\n  a = b;\n  b = next;\n}\nprint(\"fib(12) =\", a);\nreturn a;",
    ),
    (
        "ring3_mul.asm",
        true,
        "; Multiply and store into Ring-3 scratch memory [r8]\nmov rax, 6\nmov rcx, 7\nimul rax, rcx\nmov [r8], rax\nret",
    ),
    (
        "hello.cs",
        false,
        "// Minimal CranScript program\nlet x = 21 * 2;\nprint(\"Hello from CranOS Code Studio:\", x);\nreturn x;",
    ),
];

impl Default for EditorUiState {
    fn default() -> Self {
        let (name, is_asm, src) = EDITOR_TEMPLATES[0];
        let mut s = Self {
            filename: String::from(name),
            lines: Vec::new(),
            cursor_line: 0,
            is_asm,
            dirty: false,
            ram_files: Vec::new(),
            output: String::from("Click Run to execute CranScript or Ring-3 x86_64 assembly."),
            output_ok: true,
            last_error: String::new(),
            status: String::from("Ready (Ring-3 W^X)"),
        };
        s.load_source(name, src, is_asm);
        s.dirty = false;
        s
    }
}

impl EditorUiState {
    pub fn load_source(&mut self, name: &str, src: &str, is_asm: bool) {
        let clean_name = name.trim().trim_start_matches("/ram/");
        self.filename = if clean_name.is_empty() {
            String::from(if is_asm { "scratch.asm" } else { "scratch.cs" })
        } else {
            String::from(clean_name)
        };
        self.lines = src.lines().take(240).map(String::from).collect();
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.cursor_line = self.lines.len().saturating_sub(1);
        self.is_asm = is_asm;
        self.dirty = true;
        self.last_error.clear();
        self.status = alloc::format!(
            "{} lines ({})",
            self.lines.len(),
            if is_asm { "x86_64 Ring-3" } else { "CranScript" }
        );
    }

    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    pub fn push_char(&mut self, ch: char) {
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        let idx = self.cursor_line.min(self.lines.len() - 1);
        if self.lines[idx].len() < 160 {
            self.lines[idx].push(ch);
            self.dirty = true;
        }
    }

    pub fn tab(&mut self) {
        self.push_char(' ');
        self.push_char(' ');
    }

    pub fn backspace(&mut self) -> bool {
        if self.lines.is_empty() {
            return false;
        }
        let idx = self.cursor_line.min(self.lines.len() - 1);
        if self.lines[idx].pop().is_some() {
            self.dirty = true;
            return true;
        }
        if idx > 0 {
            let tail = self.lines.remove(idx);
            self.cursor_line = idx - 1;
            self.lines[self.cursor_line].push_str(&tail);
            self.dirty = true;
            return true;
        }
        false
    }

    pub fn newline(&mut self) {
        if self.lines.len() >= 240 {
            return;
        }
        let idx = self.cursor_line.min(self.lines.len().saturating_sub(1));
        self.lines.insert(idx + 1, String::new());
        self.cursor_line = idx + 1;
        self.dirty = true;
    }

    pub fn move_up(&mut self) {
        self.cursor_line = self.cursor_line.saturating_sub(1);
    }

    pub fn move_down(&mut self) {
        if self.cursor_line + 1 < self.lines.len() {
            self.cursor_line += 1;
        }
    }
}

/// Interactive state for the native File Explorer & RAM BM25/trigram search window.
#[derive(Clone)]
pub struct FilesUiState {
    pub current_path: String,
    pub entries: Vec<FsDirEntry>,
    pub preview_path: String,
    pub preview_text: String,
    pub search_query: String,
    pub search_mode: String, // "bm25" or "substr"
    pub search_hits: Vec<IndexHit>,
    pub index_summary: String,
    pub status: String,
}

impl Default for FilesUiState {
    fn default() -> Self {
        Self {
            current_path: String::from("vol0:/"),
            entries: Vec::new(),
            preview_path: String::new(),
            preview_text: String::new(),
            search_query: String::new(),
            search_mode: String::from("bm25"),
            search_hits: Vec::new(),
            index_summary: String::from("No RAM index built yet"),
            status: String::from("Click a volume chip to browse storage."),
        }
    }
}

/// Interactive state for the verified pure-Rust TLS 1.3 Web Search & Reader window.
#[derive(Clone)]
pub struct WebUiState {
    pub engine: String, // "auto", "wikipedia", "github", "ddg"
    pub query: String,
    pub status: String,
    pub results: Vec<SearchResult>,
    pub page_url: String,
    pub page_text: String,
}

impl Default for WebUiState {
    fn default() -> Self {
        Self {
            engine: String::from("auto"),
            query: String::new(),
            status: String::from("Type a search query or an https:// URL (Mozilla root CA verified)."),
            results: Vec::new(),
            page_url: String::new(),
            page_text: String::new(),
        }
    }
}

#[derive(Clone)]
pub struct TermLine {
    pub text: String,
    pub kind: u8, // 0=normal, 1=cmd, 2=ok, 3=err
}

/// Interactive state for the CranScript + Ring-3 Sandbox + Tool Terminal window.
#[derive(Clone)]
pub struct TerminalUiState {
    pub input: String,
    pub lines: Vec<TermLine>,
}

impl Default for TerminalUiState {
    fn default() -> Self {
        Self {
            input: String::new(),
            lines: vec![
                TermLine {
                    text: String::from("CranOS Bare-Metal Terminal: type `help`, shell commands, `asm <x86>`, or CranScript."),
                    kind: 2,
                },
            ],
        }
    }
}

impl TerminalUiState {
    pub fn push(&mut self, kind: u8, text: String) {
        for ln in text.lines() {
            self.lines.push(TermLine {
                text: String::from(ln),
                kind,
            });
        }
        if self.lines.len() > 240 {
            let drop_n = self.lines.len() - 240;
            self.lines.drain(..drop_n);
        }
    }
}

pub fn format_clock_utc() -> String {
    let r = crate::power::rtc_utc();
    alloc::format!("{:02}:{:02} UTC", r.hour, r.minute)
}

pub fn list_any_dir(path: &str) -> Result<Vec<FsDirEntry>, String> {
    let p = path.trim();
    if p == "/ram" || p.starts_with("/ram/") {
        let mut out: Vec<FsDirEntry> = crate::cranscript::ram_list()
            .into_iter()
            .map(|(name, sz)| FsDirEntry {
                name: String::from(name.trim_start_matches("/ram/")),
                inode: 0,
                is_dir: false,
                size: sz as u64,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        return Ok(out);
    }
    if p.starts_with("/ntfs") {
        let list = crate::ntfs::list_dir(p).map_err(String::from)?;
        return Ok(list
            .into_iter()
            .map(|e| FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            })
            .collect());
    }
    if p.starts_with("/esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        let rel = if rel.is_empty() { "/" } else { rel };
        let list = crate::fat32::list_dir(rel).map_err(String::from)?;
        return Ok(list
            .into_iter()
            .map(|(name, is_dir, sz)| FsDirEntry {
                name,
                inode: 0,
                is_dir,
                size: sz as u64,
            })
            .collect());
    }
    crate::ext4::list_dir(p).map_err(String::from)
}

pub fn parent_dir(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "/ram" || trimmed == "/esp0" {
        return String::from(path);
    }
    if let Some((vol, rel)) = trimmed.split_once(':') {
        let r = rel.trim_end_matches('/');
        if r.is_empty() {
            return alloc::format!("{}:/", vol);
        }
        return match r.rfind('/') {
            Some(0) | None => alloc::format!("{}:/", vol),
            Some(i) => alloc::format!("{}:{}", vol, &r[..i]),
        };
    }
    if trimmed.starts_with("/ntfs") && trimmed.matches('/').count() <= 1 {
        return alloc::format!("{}/", trimmed);
    }
    match trimmed.rfind('/') {
        Some(0) | None => String::from("/"),
        Some(i) => String::from(&trimmed[..i]),
    }
}

pub fn read_any_text(path: &str) -> Result<String, String> {
    let p = path.trim();
    if p.starts_with("/ram/") {
        return crate::cranscript::ram_read(p)
            .ok_or_else(|| String::from("file not found in /ram"));
    }
    if p.starts_with("/ntfs") {
        return crate::ntfs::read_text_file(p, 1, 160, 12_000).map_err(String::from);
    }
    if p.starts_with("/esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        let bytes = crate::fat32::read_file(rel, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on ESP"));
    }
    crate::ext4::read_text_file(p, 1, 160, 12_000).map_err(String::from)
}

pub fn format_desktop_state_json(d: &DesktopState) -> String {
    let lay = match d.layout {
        LayoutMode::Floating => "floating",
        LayoutMode::Tiled => "tiled",
    };
    let foc = d.focused().map(AppId::dock_label).unwrap_or("none");
    let ctx_json = match d.context_menu {
        Some((cx, cy)) => alloc::format!("{{\"x\":{},\"y\":{}}}", cx as i32, cy as i32),
        None => String::from("null"),
    };
    let mut out = alloc::format!(
        "{{\"ok\":true,\"layout\":\"{}\",\"workspace\":{},\"theme\":\"{}\",\"focused\":\"{}\",\"launcher\":{},\"power_menu\":{},\"context_menu\":{},\"windows\":[",
        lay,
        d.active_ws + 1,
        d.theme.key(),
        foc,
        d.launcher_open,
        d.power_menu_open,
        ctx_json
    );
    for (i, id) in ALL_APPS.iter().enumerate() {
        let w = d.windows[id.index()];
        if i > 0 {
            out.push(',');
        }
        out.push_str(&alloc::format!(
            "{{\"app\":\"{}\",\"ws\":{},\"open\":{},\"minimized\":{},\"maximized\":{},\"x\":{},\"y\":{},\"w\":{},\"h\":{}}}",
            id.dock_label().to_ascii_lowercase(),
            w.workspace + 1,
            w.open,
            w.minimized,
            w.maximized,
            w.rect.x as i32,
            w.rect.y as i32,
            w.rect.w as i32,
            w.rect.h as i32
        ));
    }
    let ps = crate::fb::ui_present_stats();
    out.push_str(&alloc::format!(
        "],\"ui_present\":{{\"mode\":\"{}\",\"last_us\":{},\"avg_us\":{},\"gpu_blits\":{},\"cpu_blits\":{},\"total_bytes\":{}}}}}\n",
        ps.mode, ps.last_us, ps.avg_us, ps.gpu_blits, ps.cpu_blits, ps.total_bytes
    ));
    out
}

/// Runs a built-in shell shortcut, `asm <x86>` Ring-3 sandbox call, or CranScript snippet.
/// Returns `(kind: 0|2|3, output_text, drew_canvas, interactive_canvas)`.
pub fn exec_terminal(cmd: &str) -> (u8, String, bool, bool) {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return (0, String::new(), false, false);
    }
    if trimmed.eq_ignore_ascii_case("help") {
        return (
            2,
            String::from(
                "Commands: help | clear | sys | smart | zims | uibench | rtxdemo | ls <path> | cat <path> | ping <host> | asm <x86_64> | <CranScript code>",
            ),
            false,
            false,
        );
    }
    if trimmed.eq_ignore_ascii_case("sys") {
        let p = crate::power::snapshot();
        let m = crate::mem::stats();
        return (
            2,
            alloc::format!(
                "CranOS v0.22 | CPU {}c | RAM {} MiB (used {} MiB, arena {}/{} MiB) | NVMe {} | SATA: {} | Kiwix: {} | temp CPU={:?}C GPU={:?}C | {}",
                crate::smp::physical_cores(),
                m.total_bytes / (1024 * 1024),
                m.allocated_bytes / (1024 * 1024),
                m.model_arena_used / (1024 * 1024),
                m.model_arena_cap / (1024 * 1024),
                crate::nvme::disk_count(),
                crate::ahci::summary_line(),
                crate::zim::archive_count(),
                p.temp_c,
                p.gpu_temp_c,
                crate::net::summary_line(),
            ),
            false,
            false,
        );
    }
    if trimmed.eq_ignore_ascii_case("smart") {
        let mut s = crate::nvme::smart_and_gpt_report();
        s.push('\n');
        s.push_str(&crate::ahci::smart_report());
        return (0, s, false, false);
    }
    if trimmed.eq_ignore_ascii_case("rtxdemo") {
        let ok = crate::nvgpu_ui::is_ready();
        let msg = crate::nvgpu_ui::run_aurora_demo();
        return (if ok { 2 } else { 3 }, msg, ok, ok);
    }
    if trimmed.eq_ignore_ascii_case("uibench") {
        return match crate::nvgpu_ui::run_ui_bench() {
            Ok(j) => (2, j.trim().into(), false, false),
            Err(e) => (3, alloc::format!("uibench error: {}", e), false, false),
        };
    }
    if trimmed.eq_ignore_ascii_case("zims") {
        let list = crate::zim::discover(false);
        return (0, crate::zim::format_catalog_text(&list), false, false);
    }
    if let Some(rest) = trimmed.strip_prefix("ls")
        && (rest.is_empty() || rest.starts_with(' '))
    {
        let target = if rest.trim().is_empty() {
            "vol0:/"
        } else {
            rest.trim()
        };
        return match list_any_dir(target) {
            Ok(ents) => {
                let mut out = String::new();
                for e in ents.iter().take(60) {
                    if e.is_dir {
                        out.push_str(&alloc::format!("[DIR]  {}/\n", e.name));
                    } else {
                        out.push_str(&alloc::format!("[FILE] {} ({} B)\n", e.name, e.size));
                    }
                }
                if out.is_empty() {
                    out.push_str("(empty)");
                }
                (0, out, false, false)
            }
            Err(e) => (3, alloc::format!("ls error: {}", e), false, false),
        };
    }
    if let Some(rest) = trimmed.strip_prefix("cat ") {
        return match read_any_text(rest.trim()) {
            Ok(txt) => (0, txt.chars().take(2400).collect(), false, false),
            Err(e) => (3, alloc::format!("cat error: {}", e), false, false),
        };
    }
    if let Some(rest) = trimmed.strip_prefix("ping ") {
        return match crate::net::ping(rest.trim(), 2) {
            Ok(r) => (2, r, false, false),
            Err(e) => (3, alloc::format!("ping error: {}", e), false, false),
        };
    }
    if let Some(code) = trimmed.strip_prefix("asm ") {
        let res = crate::sandbox::exec_x86_ring3(code.trim(), 0, 0, 0, 0, 250);
        return match res {
            Ok(ok) => (
                2,
                alloc::format!("Ring-3 W^X OK: RAX={} ({:#x}) in {} ns", ok.rax, ok.rax, ok.elapsed_ns),
                false,
                false,
            ),
            Err(e) => (3, alloc::format!("sandbox: {:?}", e), false, false),
        };
    }
    match crate::cranscript::run_script(trimmed, None) {
        Ok(r) => {
            let mut msg = String::new();
            if !r.output.is_empty() {
                msg.push_str(&r.output);
                if !msg.ends_with('\n') {
                    msg.push('\n');
                }
            }
            msg.push_str(&alloc::format!("=> {} ({} us)", r.return_val, r.elapsed_us));
            (2, msg, r.drew_canvas, r.interactive_canvas)
        }
        Err(e) => (3, alloc::format!("error: {}", e.message), e.drew_canvas, false),
    }
}
