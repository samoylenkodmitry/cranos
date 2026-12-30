//! Pure multi-workspace floating and master-stack tiling desktop window manager, built-in app
//! descriptors, snap zones, and terminal input buffer for CranOS.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::{parse_app_id_index, parse_snap_zone_index};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::push_bounded_lines;
use cranos_runtime::system_config::BuiltinBootApp;

/// Menu bar height in logical desktop units.
pub const TOP_BAR_H: f32 = 30.0;
/// Dock reservation height at the bottom of the screen in logical desktop units.
pub const DOCK_AREA_H: f32 = 74.0;
/// Built-in window title bar height in logical desktop units.
pub const TITLE_BAR_H: f32 = 28.0;
/// Minimum built-in window width in logical desktop units.
pub const MIN_WIN_W: f32 = 460.0;
/// Minimum built-in window height in logical desktop units.
pub const MIN_WIN_H: f32 = 300.0;
/// Inter-window gap in master-stack tiled mode and split snap zones.
pub const TILE_GAP: f32 = 10.0;
/// Outer workspace padding around tiled and snapped windows.
pub const WORKSPACE_PAD: f32 = 12.0;

/// Built-in CranOS desktop applications managed by the window manager.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AppId {
    /// Local AI chat window.
    Chat = 0,
    /// Offline Kiwix OpenZIM library reader.
    Kiwix = 1,
    /// Files & search browser.
    Files = 2,
    /// Code Studio scratchpad and Ring-3/CranScript runner.
    Editor = 3,
    /// Pure-Rust TLS 1.3 web search & reader.
    Web = 4,
    /// Local model catalog and GPU settings.
    Models = 5,
    /// System settings and triage diagnostics.
    Triage = 6,
    /// Interactive bare-metal terminal.
    Terminal = 7,
    /// Cranpose app showcase and launcher.
    ComposeApp = 8,
    /// Shared container / guest display window.
    Guest = 9,
    /// CranVR bare-metal headset host window.
    CranVr = 10,
}

/// Total number of built-in [`AppId`] variants.
pub const APP_COUNT: usize = 11;

/// All built-in [`AppId`] values in canonical index order.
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
    AppId::Guest,
    AppId::CranVr,
];

/// Core system surfaces presented in the launcher's System section.
pub const SYSTEM_APPS: [AppId; 5] = [
    AppId::Files,
    AppId::Chat,
    AppId::Models,
    AppId::CranVr,
    AppId::Triage,
];

/// Secondary built-in developer & utility tools presented in the launcher's Tools section.
pub const TOOL_APPS: [AppId; 5] = [
    AppId::Terminal,
    AppId::Editor,
    AppId::Kiwix,
    AppId::Web,
    AppId::ComposeApp,
];

impl AppId {
    /// Zero-based index into `[WindowState; APP_COUNT]`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical window title used in logs, HTTP APIs, and tests.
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
            Self::Guest => "Guest",
            Self::CranVr => "CranVR",
        }
    }

    /// User-facing display name shown in windows, menus, and pages.
    pub const fn name(self) -> &'static str {
        match self.to_builtin_boot_app() {
            Some(app) => app.name(),
            None => "Containers",
        }
    }

    /// Short dock label for this built-in application.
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
            Self::Guest => "Guest",
            Self::CranVr => "CranVR",
        }
    }

    /// Lowercase dock label used for stable automation owner tags.
    pub const fn dock_label_lower(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Kiwix => "kiwix",
            Self::Files => "files",
            Self::Editor => "code",
            Self::Web => "web",
            Self::Models => "models",
            Self::Triage => "system",
            Self::Terminal => "term",
            Self::ComposeApp => "apps",
            Self::Guest => "guest",
            Self::CranVr => "cranvr",
        }
    }

    /// Catalog identifier (`native:<name>`) for this built-in application.
    pub const fn native_catalog_id(self) -> &'static str {
        match self {
            Self::Chat => "native:chat",
            Self::Kiwix => "native:kiwix",
            Self::Files => "native:files",
            Self::Editor => "native:code",
            Self::Web => "native:web",
            Self::Models => "native:models",
            Self::Triage => "native:system",
            Self::Terminal => "native:term",
            Self::ComposeApp => "native:apps",
            Self::Guest => "native:guest",
            Self::CranVr => "native:cranvr",
        }
    }

    /// One-line description presented in the launcher and menus.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Chat => "Talk to the language model on this computer",
            Self::Kiwix => "Read Wikipedia and other archives without a network",
            Self::Files => "Open the files on the disks of this computer",
            Self::Editor => "Write programs and run them",
            Self::Web => "Search the web and read pages",
            Self::Models => "Choose the language model and its settings",
            Self::Triage => "Change the settings of this computer",
            Self::Terminal => "Run commands and scripts",
            Self::Guest => "Windows of Linux and of other computers",
            Self::ComposeApp => "Example applications of Cranpose",
            Self::CranVr => "Show applications in a VR headset",
        }
    }

    /// Parses a case-insensitive application identifier or alias.
    pub fn parse(s: &str) -> Option<Self> {
        parse_app_id_index(s).and_then(|idx| ALL_APPS.get(idx).copied())
    }

    /// Default text input field focused when this application window activates.
    pub const fn default_input(self) -> InputTarget {
        match self {
            Self::Chat => InputTarget::ChatDraft,
            Self::Kiwix => InputTarget::KiwixQuery,
            Self::Editor => InputTarget::EditorBody,
            Self::Web => InputTarget::WebQuery,
            Self::Terminal => InputTarget::TerminalCmd,
            Self::Files
            | Self::Models
            | Self::Triage
            | Self::Guest
            | Self::ComposeApp
            | Self::CranVr => InputTarget::None,
        }
    }

    /// Converts to the persistent startup configuration [`BuiltinBootApp`] enum.
    pub const fn to_builtin_boot_app(self) -> Option<BuiltinBootApp> {
        match self {
            Self::Chat => Some(BuiltinBootApp::Chat),
            Self::Kiwix => Some(BuiltinBootApp::Kiwix),
            Self::Files => Some(BuiltinBootApp::Files),
            Self::Editor => Some(BuiltinBootApp::Editor),
            Self::Web => Some(BuiltinBootApp::Web),
            Self::Models => Some(BuiltinBootApp::Models),
            Self::Triage => Some(BuiltinBootApp::Triage),
            Self::Terminal => Some(BuiltinBootApp::Terminal),
            Self::ComposeApp => Some(BuiltinBootApp::ComposeApp),
            Self::CranVr => Some(BuiltinBootApp::CranVr),
            Self::Guest => None,
        }
    }

    /// Maps a [`BuiltinBootApp`] to its built-in window [`AppId`], if it has its own window.
    pub const fn from_builtin_boot_app(app: BuiltinBootApp) -> Option<Self> {
        Some(match app {
            BuiltinBootApp::Chat => Self::Chat,
            BuiltinBootApp::Kiwix => Self::Kiwix,
            BuiltinBootApp::Files => Self::Files,
            BuiltinBootApp::Editor => Self::Editor,
            BuiltinBootApp::Web => Self::Web,
            BuiltinBootApp::Models => Self::Models,
            BuiltinBootApp::Triage => Self::Triage,
            BuiltinBootApp::Terminal => Self::Terminal,
            BuiltinBootApp::ComposeApp => Self::ComposeApp,
            BuiltinBootApp::CranVr => Self::CranVr,
            BuiltinBootApp::Installer => return None,
        })
    }
}

/// Workspace window arrangement mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutMode {
    /// Free-floating windows with manual move, resize, and snap.
    Floating,
    /// Automatic master-left + stacked-right tiling layout.
    Tiled,
}

/// Screen-edge and quadrant snap targets for floating windows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SnapZone {
    /// Left half of the workspace.
    Left,
    /// Right half of the workspace.
    Right,
    /// Full workspace area.
    Maximize,
    /// Top-left quadrant.
    TopLeft,
    /// Top-right quadrant.
    TopRight,
    /// Bottom-left quadrant.
    BottomLeft,
    /// Bottom-right quadrant.
    BottomRight,
}

impl SnapZone {
    /// Parses a snap zone name or shorthand string.
    pub fn parse(s: &str) -> Option<Self> {
        match parse_snap_zone_index(s)? {
            0 => Some(Self::Left),
            1 => Some(Self::Right),
            2 => Some(Self::Maximize),
            3 => Some(Self::TopLeft),
            4 => Some(Self::TopRight),
            5 => Some(Self::BottomLeft),
            6 => Some(Self::BottomRight),
            _ => None,
        }
    }

    /// Human-readable menu label for this snap zone.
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

    /// Computes workspace-local target geometry for this snap zone.
    pub fn rect_for(self, ws_w: f32, ws_h: f32) -> WinRect {
        let p = WORKSPACE_PAD;
        let g = TILE_GAP;
        let aw = (ws_w - p * 2.0).max(MIN_WIN_W);
        let ah = (ws_h - p * 2.0).max(MIN_WIN_H);
        let hw = ((aw - g) * 0.5).max(MIN_WIN_W * 0.6);
        let hh = ((ah - g) * 0.5).max(MIN_WIN_H * 0.7);
        match self {
            Self::Left => WinRect {
                x: p,
                y: p,
                w: hw,
                h: ah,
            },
            Self::Right => WinRect {
                x: p + hw + g,
                y: p,
                w: aw - hw - g,
                h: ah,
            },
            Self::Maximize => WinRect {
                x: 0.0,
                y: 0.0,
                w: ws_w,
                h: ws_h,
            },
            Self::TopLeft => WinRect {
                x: p,
                y: p,
                w: hw,
                h: hh,
            },
            Self::TopRight => WinRect {
                x: p + hw + g,
                y: p,
                w: aw - hw - g,
                h: hh,
            },
            Self::BottomLeft => WinRect {
                x: p,
                y: p + hh + g,
                w: hw,
                h: ah - hh - g,
            },
            Self::BottomRight => WinRect {
                x: p + hw + g,
                y: p + hh + g,
                w: aw - hw - g,
                h: ah - hh - g,
            },
        }
    }
}

/// Logical text-input target within built-in desktop applications.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputTarget {
    /// No text input active.
    None,
    /// Chat prompt composer.
    ChatDraft,
    /// Kiwix offline archive search bar.
    KiwixQuery,
    /// Files search input.
    FilesSearch,
    /// Files rename/new-folder name input.
    FilesName,
    /// Code Studio source editor body.
    EditorBody,
    /// Code Studio filename field.
    EditorName,
    /// Web search query input.
    WebQuery,
    /// Terminal command prompt.
    TerminalCmd,
    /// Wi-Fi SSID entry field in System Settings.
    WifiSsid,
    /// Wi-Fi passphrase entry field in System Settings.
    WifiPassphrase,
    /// Container editor label field in System Settings.
    ContainerLabel,
    /// App Installer search field in System Settings.
    InstallerQuery,
}

impl InputTarget {
    /// Returns the built-in [`AppId`] owning this text input target.
    pub const fn app(self) -> Option<AppId> {
        Some(match self {
            Self::None => return None,
            Self::ChatDraft => AppId::Chat,
            Self::KiwixQuery => AppId::Kiwix,
            Self::FilesSearch | Self::FilesName => AppId::Files,
            Self::EditorBody | Self::EditorName => AppId::Editor,
            Self::WebQuery => AppId::Web,
            Self::TerminalCmd => AppId::Terminal,
            Self::WifiSsid | Self::WifiPassphrase | Self::ContainerLabel | Self::InstallerQuery => {
                AppId::Triage
            }
        })
    }

    /// The window has text fields, see [`InputTarget::app`].
    pub const fn has_fields(app: AppId) -> bool {
        matches!(
            app,
            AppId::Chat
                | AppId::Kiwix
                | AppId::Files
                | AppId::Editor
                | AppId::Web
                | AppId::Terminal
                | AppId::Triage
        )
    }

    /// Stable snake_case identifier used by desktop status JSON and tests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ChatDraft => "chat_draft",
            Self::KiwixQuery => "kiwix_query",
            Self::FilesSearch => "files_search",
            Self::FilesName => "files_name",
            Self::EditorBody => "editor_body",
            Self::EditorName => "editor_name",
            Self::WebQuery => "web_query",
            Self::TerminalCmd => "terminal_cmd",
            Self::WifiSsid => "wifi_ssid",
            Self::WifiPassphrase => "wifi_passphrase",
            Self::ContainerLabel => "container_label",
            Self::InstallerQuery => "installer_query",
        }
    }
}

/// Workspace-local floating or tiled window rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WinRect {
    /// Left X offset relative to workspace origin.
    pub x: f32,
    /// Top Y offset relative to workspace origin (below `TOP_BAR_H`).
    pub y: f32,
    /// Window width in logical desktop units.
    pub w: f32,
    /// Window height in logical desktop units.
    pub h: f32,
}

/// Lifecycle and geometry state for one built-in desktop window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowState {
    /// Whether the window is currently open.
    pub open: bool,
    /// Monotonic generation stamped when the window opened.
    pub open_gen: u64,
    /// Whether the window is minimized to the dock.
    pub minimized: bool,
    /// Whether the window currently fills the workspace.
    pub maximized: bool,
    /// Assigned workspace index (`0` or `1`).
    pub workspace: u8,
    /// Active floating rectangle.
    pub rect: WinRect,
    /// Saved floating rectangle restored when un-maximizing.
    pub saved_rect: WinRect,
}

/// Menus of the top menu bar provided directly by the desktop shell.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BarMenu {
    /// System logo menu.
    System,
    /// Active application menu.
    App,
    /// Commands for the documents of a built-in window.
    File,
    /// Commands for the text field with the keyboard, or for the selected files.
    Edit,
    /// Window management menu.
    Window,
    /// Active guest container menu.
    Container,
}

/// Built-in Code Studio templates `(filename, is_asm, source)`.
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

/// One formatted output line in [`TerminalUiState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermLine {
    /// Line text content.
    pub text: String,
    /// Presentation kind (`0=normal`, `1=cmd`, `2=ok`, `3=err`).
    pub kind: u8,
}

/// Interactive state for the CranScript + Ring-3 Sandbox + Tool Terminal window.
#[derive(Clone, Debug)]
pub struct TerminalUiState {
    /// Pending command input buffer.
    pub input: String,
    /// Set when the input line overflowed its maximum capacity.
    pub input_overflow: bool,
    /// Bounded ring of output lines (`<= 240`).
    pub lines: Vec<TermLine>,
}

impl Default for TerminalUiState {
    fn default() -> Self {
        Self {
            input: String::new(),
            input_overflow: false,
            lines: vec![TermLine {
                text: String::from(
                    "CranOS Bare-Metal Terminal: type `help`, shell commands, `asm <x86>`, or CranScript.",
                ),
                kind: 2,
            }],
        }
    }
}

impl TerminalUiState {
    /// Atomically drains the buffered command and overflow state on Enter / Run so a batched
    /// double-Enter can never submit a truncated command a second time.
    pub fn take_submission(&mut self) -> Option<Result<String, ()>> {
        let overflow = core::mem::replace(&mut self.input_overflow, false);
        let cmd = core::mem::take(&mut self.input);
        if overflow {
            Some(Err(()))
        } else if cmd.trim().is_empty() {
            None
        } else {
            Some(Ok(cmd))
        }
    }

    /// Appends one output line while keeping total retained history bounded to 240 lines.
    pub fn push(&mut self, kind: u8, text: String) {
        push_bounded_lines(
            &mut self.lines,
            240,
            kind,
            text,
            |line| &mut line.text,
            |line| &mut line.kind,
            |text, kind| TermLine { text, kind },
        );
    }
}

/// Computes the initial workspace-local rectangle for a built-in application window.
pub fn default_window_rect(id: AppId, ws_w: f32, ws_h: f32, has_guest_catalog: bool) -> WinRect {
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
        AppId::Guest if has_guest_catalog => {
            let w = 1120.0;
            let h = 700.0 + TITLE_BAR_H + 1.0;
            clamp((ws_w - w) / 2.0, (ws_h - h) / 2.0, w, h)
        }
        AppId::Guest => clamp(100.0, 84.0, 768.0, 483.0),
        AppId::ComposeApp => clamp(ws_w * 0.16, 34.0, ws_w * 0.68, ws_h - 68.0),
        AppId::CranVr => clamp(ws_w * 0.18, 36.0, ws_w * 0.62, ws_h - 72.0),
    }
}

/// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint order
/// directly into `out` with zero temporary heap allocations.
pub fn compute_visible_rects_into(
    windows: &[WindowState; APP_COUNT],
    z_order: &[AppId],
    active_ws: u8,
    layout: LayoutMode,
    ws_w: f32,
    ws_h: f32,
    out: &mut Vec<(AppId, WinRect)>,
) {
    out.clear();
    let mut vis = [AppId::Chat; APP_COUNT];
    let mut n = 0usize;
    for &id in z_order {
        let w = windows[id.index()];
        if w.open && !w.minimized && w.workspace == active_ws && n < APP_COUNT {
            vis[n] = id;
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    if layout == LayoutMode::Floating {
        out.reserve(n);
        for &id in &vis[..n] {
            let w = windows[id.index()];
            let r = if w.maximized {
                SnapZone::Maximize.rect_for(ws_w, ws_h)
            } else {
                w.rect
            };
            out.push((id, r));
        }
        return;
    }
    let ordered = &mut vis[..n];
    ordered.sort_unstable_by_key(|id| id.index());
    let x0 = WORKSPACE_PAD;
    let y0 = WORKSPACE_PAD;
    let avail_w = (ws_w - WORKSPACE_PAD * 2.0).max(MIN_WIN_W);
    let avail_h = (ws_h - WORKSPACE_PAD * 2.0).max(MIN_WIN_H);
    if n == 1 {
        out.push((
            ordered[0],
            WinRect {
                x: x0,
                y: y0,
                w: avail_w,
                h: avail_h,
            },
        ));
        return;
    }
    let left_w = libm::floorf((avail_w - TILE_GAP) * 0.5);
    let right_w = avail_w - TILE_GAP - left_w;
    out.reserve(n);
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
    let row_h = libm::floorf((avail_h - TILE_GAP * (rn.saturating_sub(1) as f32)) / rn as f32);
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
}

/// Detects the active edge/corner [`SnapZone`] for screen pointer coordinates `(sx, sy)`.
pub fn detect_snap_zone(ws_w: f32, ws_h: f32, sx: f32, sy: f32) -> Option<SnapZone> {
    let wy = (sy - TOP_BAR_H).clamp(0.0, ws_h);
    const EDGE: f32 = 18.0;
    if sx <= EDGE {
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
    }
}

/// Clamps a desktop context menu origin `(sx, sy)` into workspace coordinates.
#[inline]
pub fn clamp_context_menu_origin(ws_w: f32, ws_h: f32, sx: f32, sy: f32) -> (f32, f32) {
    let wx = sx.clamp(8.0, (ws_w - 246.0).max(8.0));
    let wy = (sy - TOP_BAR_H).clamp(8.0, (ws_h - 320.0).max(8.0));
    (wx, wy)
}

/// Applies clamped floating movement to `win`, returning `true` when position changed.
pub fn sync_floating_move(
    win: &mut WindowState,
    layout: LayoutMode,
    ws_w: f32,
    ws_h: f32,
    screen_x: f32,
    screen_y: f32,
) -> bool {
    if layout != LayoutMode::Floating || win.maximized {
        return false;
    }
    let nx = screen_x.clamp(-win.rect.w + 120.0, ws_w - 120.0);
    let ny = (screen_y - TOP_BAR_H).clamp(0.0, (ws_h - TITLE_BAR_H).max(0.0));
    if (win.rect.x - nx).abs() < 0.01 && (win.rect.y - ny).abs() < 0.01 {
        return false;
    }
    win.rect.x = nx;
    win.rect.y = ny;
    true
}

/// Applies clamped floating resize to `win`, returning `true` when size changed.
pub fn sync_floating_resize(
    win: &mut WindowState,
    layout: LayoutMode,
    ws_w: f32,
    ws_h: f32,
    width: f32,
    height: f32,
) -> bool {
    if layout != LayoutMode::Floating || win.maximized {
        return false;
    }
    let nw = width.clamp(MIN_WIN_W, ws_w);
    let nh = height.clamp(MIN_WIN_H, ws_h);
    if (win.rect.w - nw).abs() < 0.01 && (win.rect.h - nh).abs() < 0.01 {
        return false;
    }
    win.rect.w = nw;
    win.rect.h = nh;
    true
}

/// Self-contained multi-workspace floating + master-stack tiling desktop window manager.
pub struct WorkspaceWindowManager {
    /// Display width in logical units.
    pub screen_w: f32,
    /// Display height in logical units.
    pub screen_h: f32,
    /// Per-application window state table.
    pub windows: [WindowState; APP_COUNT],
    /// Back-to-front focus stack of open built-in apps.
    pub z_order: Vec<AppId>,
    /// Active workspace (`0` or `1`).
    pub active_ws: u8,
    /// Saved layout mode per workspace.
    pub ws_layouts: [LayoutMode; 2],
    /// Active workspace layout mode.
    pub layout: LayoutMode,
    /// Active text input target.
    pub active_input: InputTarget,
    /// Monotonic focus change generation counter.
    pub focus_gen: u64,
    /// Monotonic layout revision counter.
    pub layout_rev: u64,
    next_open_gen: u64,
}

impl WorkspaceWindowManager {
    /// Creates a new two-workspace window manager initialized with all windows closed.
    pub fn new(screen_w: f32, screen_h: f32, has_guest_catalog: bool) -> Self {
        let ws_w = screen_w.max(640.0);
        let ws_h = (screen_h - TOP_BAR_H - DOCK_AREA_H).max(360.0);
        let windows = ALL_APPS.map(|id| {
            let rect = default_window_rect(id, ws_w, ws_h, has_guest_catalog);
            WindowState {
                open: false,
                open_gen: 0,
                minimized: false,
                maximized: false,
                workspace: 0,
                rect,
                saved_rect: rect,
            }
        });
        Self {
            screen_w: ws_w,
            screen_h: screen_h.max(480.0),
            windows,
            z_order: Vec::with_capacity(APP_COUNT),
            active_ws: 0,
            ws_layouts: [LayoutMode::Floating, LayoutMode::Floating],
            layout: LayoutMode::Floating,
            active_input: InputTarget::None,
            focus_gen: 1,
            layout_rev: 0,
            next_open_gen: 1,
        }
    }

    /// Usable workspace width.
    #[inline]
    pub fn workspace_w(&self) -> f32 {
        self.screen_w
    }

    /// Usable workspace height between top menu bar and bottom dock.
    #[inline]
    pub fn workspace_h(&self) -> f32 {
        (self.screen_h - TOP_BAR_H - DOCK_AREA_H).max(320.0)
    }

    /// Returns whether `id` is open, unminimized, and on the active workspace.
    #[inline]
    pub fn is_visible(&self, id: AppId) -> bool {
        let w = self.windows[id.index()];
        w.open && !w.minimized && w.workspace == self.active_ws
    }

    /// Returns the currently focused visible built-in application, if any.
    pub fn focused(&self) -> Option<AppId> {
        self.z_order
            .iter()
            .rev()
            .copied()
            .find(|&id| self.is_visible(id))
    }

    /// Opens `id` (if closed) or switches to its workspace, unminimizes it, and focuses it.
    pub fn bring_to_front(&mut self, id: AppId) {
        let cur_ws = self.active_ws;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let w = &mut self.windows[id.index()];
            w.workspace = cur_ws;
            w.open_gen = self.next_open_gen;
        } else {
            let win_ws = self.windows[id.index()].workspace;
            if win_ws != cur_ws {
                self.active_ws = win_ws;
                self.layout = self.ws_layouts[self.active_ws as usize];
            }
        }
        let w = &mut self.windows[id.index()];
        w.open = true;
        w.minimized = false;
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        self.active_input = id.default_input();
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
    }

    /// Closes `id` and restores input focus to the next visible window.
    pub fn close(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        w.open = false;
        w.open_gen = 0;
        w.minimized = false;
        w.maximized = false;
        self.z_order.retain(|&x| x != id);
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    /// Minimizes `id` on its workspace and shifts input focus.
    pub fn minimize(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        if w.open {
            w.minimized = true;
            self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
            if self.layout == LayoutMode::Tiled {
                self.layout_rev = self.layout_rev.wrapping_add(1);
            }
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    /// Switches active workspace (`0` or `1`) and restores its saved layout mode.
    pub fn switch_workspace(&mut self, ws: u8) {
        let target = ws.min(1);
        if self.active_ws == target {
            return;
        }
        self.active_ws = target;
        self.layout = self.ws_layouts[target as usize];
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    /// Toggles maximized state on an open window, preserving and restoring `saved_rect`.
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
            w.rect = SnapZone::Maximize.rect_for(ws_w, ws_h);
            w.maximized = true;
        }
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        self.active_input = id.default_input();
    }

    /// Snaps `id` into `zone`, switching the active workspace to floating mode.
    pub fn snap_window(&mut self, id: AppId, zone: SnapZone) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        self.layout = LayoutMode::Floating;
        self.ws_layouts[self.active_ws as usize] = LayoutMode::Floating;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let w = &mut self.windows[id.index()];
            w.open = true;
            w.open_gen = self.next_open_gen;
            w.workspace = self.active_ws;
        }
        let w = &mut self.windows[id.index()];
        w.minimized = false;
        if !w.maximized {
            w.saved_rect = w.rect;
        }
        w.maximized = zone == SnapZone::Maximize;
        w.rect = zone.rect_for(ws_w, ws_h);
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        self.active_input = id.default_input();
    }

    /// Sets the active workspace layout mode (`Floating` or `Tiled`).
    pub fn set_layout(&mut self, layout: LayoutMode) {
        self.layout = layout;
        self.ws_layouts[self.active_ws as usize] = layout;
        self.layout_rev = self.layout_rev.wrapping_add(1);
    }

    /// Computes visible window rectangles for the active workspace into `out`.
    pub fn visible_rects_into(&self, out: &mut Vec<(AppId, WinRect)>) {
        compute_visible_rects_into(
            &self.windows,
            &self.z_order,
            self.active_ws,
            self.layout,
            self.workspace_w(),
            self.workspace_h(),
            out,
        );
    }

    /// Allocates and returns visible window rectangles in paint order.
    pub fn visible_rects(&self) -> Vec<(AppId, WinRect)> {
        let mut out = Vec::with_capacity(self.z_order.len());
        self.visible_rects_into(&mut out);
        out
    }
}
