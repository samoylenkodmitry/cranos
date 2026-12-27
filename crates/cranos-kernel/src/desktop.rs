//! Bare-metal floating and tiling window manager state for the CranOS Desktop Environment.
//!
//! Manages 7 built-in applications (`Chat`, `Kiwix`, `Files`, `Web`, `Models`, `Triage`,
//! `Terminal`), Z-order focus, titlebar drag-to-move, double-click maximize/restore,
//! bottom-right corner resize, automatic master-stack tiling, popovers, and active text
//! input routing. Zero hotkey memorization required.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::{
    load_limited_lines_into, parse_app_id_index, parse_snap_zone_index,
    truncate_utf8_chars_in_place, write_editor_status_into, write_parent_dir_into,
    write_ring3_ok_into, write_terminal_ls_entry_into,
};
use cranos_runtime::kernel_aux_hotpath::contains_ascii_ignore_case;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    append_cranscript_result_into, cmp_dir_entry_meta, prepend_str_in_place, push_bounded_lines,
    strip_prefix_repeated_in_place, trim_string_in_place,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    DesktopGpuLabel, DesktopStatePrefixView, TerminalSysInfoView,
    write_desktop_state_prefix_json_into, write_desktop_state_suffix_json_into,
    write_terminal_sys_info_into,
};
use cranos_runtime::openai_sse::write_desktop_window_json_into;
use cranos_runtime::session_end::Goal;
use cranos_runtime::system_config::BootApp;
use cranos_runtime::user_message::NetFailure;
use cranos_runtime::volume_path::volume_kind;

use crate::ext4::FsDirEntry;
use crate::web::SearchResult;
use crate::zim::{ZimArchiveInfo, ZimSearchHit};

pub const TOP_BAR_H: f32 = 30.0;
pub const DOCK_AREA_H: f32 = 74.0;
pub const TITLE_BAR_H: f32 = 28.0;
pub const MIN_WIN_W: f32 = 460.0;
pub const MIN_WIN_H: f32 = 300.0;
pub const TILE_GAP: f32 = 10.0;
pub const WORKSPACE_PAD: f32 = 12.0;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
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
    Guest = 9,
    CranVr = 10,
}

pub const APP_COUNT: usize = 11;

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
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Name of the window in the log, in the API and in the tests. The screen shows [`Self::name`].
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

    /// The one name that a person reads, in each window, menu and page.
    pub const fn name(self) -> &'static str {
        match self.to_builtin_boot_app() {
            Some(app) => app.name(),
            None => "Containers",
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
            Self::Guest => "Guest",
            Self::CranVr => "CranVR",
        }
    }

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

    pub fn parse(s: &str) -> Option<Self> {
        parse_app_id_index(s).and_then(|idx| ALL_APPS.get(idx).copied())
    }

    pub const fn default_input(self) -> InputTarget {
        match self {
            Self::Chat => InputTarget::ChatDraft,
            Self::Kiwix => InputTarget::KiwixQuery,
            Self::Editor => InputTarget::EditorBody,
            Self::Web => InputTarget::WebQuery,
            Self::Terminal => InputTarget::TerminalCmd,
            // The list of Files has the keyboard. Ctrl+F or a click starts a search.
            Self::Files
            | Self::Models
            | Self::Triage
            | Self::Guest
            | Self::ComposeApp
            | Self::CranVr => InputTarget::None,
        }
    }

    pub const fn to_builtin_boot_app(
        self,
    ) -> Option<cranos_runtime::system_config::BuiltinBootApp> {
        use cranos_runtime::system_config::BuiltinBootApp;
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

    /// The program with a window of its own. App Installer is a page of System Settings.
    pub const fn from_builtin_boot_app(
        app: cranos_runtime::system_config::BuiltinBootApp,
    ) -> Option<Self> {
        use cranos_runtime::system_config::BuiltinBootApp;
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputTarget {
    None,
    ChatDraft,
    KiwixQuery,
    FilesSearch,
    FilesName,
    EditorBody,
    EditorName,
    WebQuery,
    TerminalCmd,
    WifiSsid,
    WifiPassphrase,
    ContainerLabel,
    InstallerQuery,
}

impl InputTarget {
    /// The app with this field.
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

#[derive(Clone, Copy, Debug)]
pub struct WinRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct WindowState {
    pub open: bool,
    pub open_gen: u64,
    pub minimized: bool,
    pub maximized: bool,
    pub workspace: u8,
    pub rect: WinRect,
    pub saved_rect: WinRect,
}

/// Menus of the menu bar that the desktop provides itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BarMenu {
    System,
    App,
    Window,
    Container,
}

/// Open menu of a pop-up button.
pub struct ChoiceMenu {
    pub x: f32,
    pub y: f32,
    pub items: Vec<cranos_shell::menu::MenuItem>,
}

pub struct DesktopState {
    pub screen_w: f32,
    pub screen_h: f32,
    pub windows: [WindowState; APP_COUNT],
    pub z_order: Vec<AppId>,
    pub active_ws: u8,
    pub ws_layouts: [LayoutMode; 2],
    pub layout: LayoutMode,
    /// Present while the launcher is open.
    pub launcher: Option<crate::launcher::LauncherState>,
    pub power_menu_open: bool,
    /// Month that the calendar of the menu bar shows.
    pub calendar: Option<cranos_runtime::time_zone::Month>,
    pub clipboard_open: bool,
    /// Container that was in front when the clipboard opened. The panel sends to this one.
    pub clipboard_target: Option<cranos_runtime::surface::Binding>,
    /// The question before a restart or a power off.
    pub end_dialog: Option<Goal>,
    pub link_question: Option<crate::links::Question>,
    /// The question about saved memory without a key.
    pub memory_question: Option<crate::old_memory::Shown>,
    pub dock_overflow_open: bool,
    /// Tag of the dock icon with an open menu.
    pub dock_menu: Option<String>,
    /// Program that the pointer pulls along the dock, and the program whose place it takes.
    pub dock_pull: Option<(BootApp, BootApp)>,
    pub bar_menu: Option<BarMenu>,
    pub choices: Option<ChoiceMenu>,
    pub open_tray_id: Option<u64>,
    pub open_menubar_menu: Option<(u64, usize, u64, u64)>,
    pub active_native_window: Option<cranpose::WindowState>,
    pub active_native_title: Option<String>,
    pub focus_gen: u64,
    pub context_menu: Option<(f32, f32)>,
    pub snap_preview: Option<SnapZone>,
    pub toast_text: String,
    pub toast_until_ns: u64,
    pub notices: crate::notices::Notices,
    pub active_input: InputTarget,
    pub clock_text: String,
    pub keyboard: crate::input::KeyboardStatus,
    pub gpu: crate::gpu_status::GpuStatus,
    pub layout_rev: u64,
    next_open_gen: u64,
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
        AppId::Guest if !crate::live_window::catalog().is_empty() => {
            // The size of the X11 display in `scripts/linux_app/session.sh`.
            let w = 1120.0;
            let h = 700.0 + TITLE_BAR_H + 1.0;
            clamp((ws_w - w) / 2.0, (ws_h - h) / 2.0, w, h)
        }
        AppId::Guest => clamp(100.0, 84.0, 768.0, 483.0),
        AppId::ComposeApp => clamp(ws_w * 0.16, 34.0, ws_w * 0.68, ws_h - 68.0),
        AppId::CranVr => clamp(ws_w * 0.18, 36.0, ws_w * 0.62, ws_h - 72.0),
    }
}

impl DesktopState {
    pub fn new(screen_w: f32, screen_h: f32, _has_model: bool) -> Self {
        let ws_w = screen_w.max(640.0);
        let ws_h = (screen_h - TOP_BAR_H - DOCK_AREA_H).max(360.0);
        // Boot cleanly into the bare Liquid Glass desktop with zero auto-opened windows
        // (Launch-on-Startup entries open explicitly via system_config).
        let windows = ALL_APPS.map(|id| {
            let rect = default_rect(id, ws_w, ws_h);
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
            launcher: None,
            power_menu_open: false,
            calendar: None,
            clipboard_target: None,
            end_dialog: None,
            link_question: None,
            memory_question: None,
            clipboard_open: false,
            dock_overflow_open: false,
            dock_menu: None,
            dock_pull: None,
            bar_menu: None,
            choices: None,
            open_tray_id: None,
            open_menubar_menu: None,
            active_native_window: None,
            active_native_title: None,
            focus_gen: 1,
            context_menu: None,
            snap_preview: None,
            toast_text: String::new(),
            toast_until_ns: 0,
            notices: Default::default(),
            active_input: InputTarget::None,
            clock_text: String::from("--:--"),
            keyboard: crate::input::keyboard_status(),
            gpu: crate::gpu_bridge::desktop_status(),
            layout_rev: 0,
            next_open_gen: 1,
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

    pub fn bump_focus_gen(&mut self) {
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
    }

    /// True when the title bar of `state` has the colors of the active window.
    ///
    /// The built-in windows, the guest windows and the application windows each remember their own
    /// focus, so more than one can claim it. Only the front window shows it. An open menu or
    /// panel takes the keyboard from a guest, and the window behind it stays the active one.
    pub fn shows_active(&self, state: cranpose::WindowState, focused: bool) -> bool {
        match self.active_native_window {
            Some(front) => front == state && (focused || self.has_popover()),
            None => focused,
        }
    }

    pub fn sync_active_native_window(
        &mut self,
        top: Option<(&str, Option<cranpose::WindowState>)>,
    ) -> bool {
        let next_state = top.and_then(|(_, st)| st);
        let next_title_str = top.map(|(t, _)| t);
        if self.active_native_window != next_state
            || self.active_native_title.as_deref() != next_title_str
        {
            self.active_native_window = next_state;
            match (&mut self.active_native_title, next_title_str) {
                (Some(buf), Some(t)) => {
                    buf.clear();
                    buf.push_str(t);
                }
                (slot, Some(t)) => *slot = Some(String::from(t)),
                (slot, None) => *slot = None,
            }
            self.bump_focus_gen();
            self.open_menubar_menu = None;
            true
        } else {
            false
        }
    }

    pub fn switch_workspace(&mut self, ws: u8) {
        let target = ws.min(1);
        if self.active_ws == target {
            self.close_popovers();
            return;
        }
        self.active_ws = target;
        self.layout = self.ws_layouts[target as usize];
        self.snap_preview = None;
        self.bump_focus_gen();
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
        self.show_toast_for(msg, now_ns, 3_500_000_000);
    }

    pub fn show_toast_for(&mut self, msg: String, now_ns: u64, time_ns: u64) {
        self.notices
            .list
            .add_own(&msg, now_ns, crate::lock_screen::covers_desktop());
        if crate::ended_programs::refused(&msg) {
            return;
        }
        self.toast_text = msg;
        self.toast_until_ns = now_ns.saturating_add(time_ns);
    }

    pub fn expire_toast(&mut self, now_ns: u64) -> bool {
        let ended = self.notices.list.expire(now_ns);
        if !self.toast_text.is_empty() && now_ns >= self.toast_until_ns {
            self.toast_text.clear();
            self.toast_until_ns = 0;
            return true;
        }
        ended
    }

    /// A message covers a part of the desktop.
    pub fn has_banner(&self) -> bool {
        !self.toast_text.is_empty() || self.notices.list.banners().next().is_some()
    }

    pub fn focused(&self) -> Option<AppId> {
        self.z_order
            .iter()
            .rev()
            .copied()
            .find(|&id| self.is_visible(id))
    }

    pub fn is_focused(&self, id: AppId) -> bool {
        self.focused() == Some(id)
    }

    pub fn has_popover(&self) -> bool {
        self.launcher.is_some()
            || self.power_menu_open
            || self.calendar.is_some()
            || self.notices.open
            || self.end_dialog.is_some()
            || self.link_question.is_some()
            || self.memory_question.is_some()
            || self.clipboard_open
            || self.dock_overflow_open
            || self.dock_menu.is_some()
            || self.bar_menu.is_some()
            || self.choices.is_some()
            || self.open_tray_id.is_some()
            || self.open_menubar_menu.is_some()
            || self.context_menu.is_some()
    }

    pub fn close_popovers(&mut self) {
        self.launcher = None;
        self.power_menu_open = false;
        self.calendar = None;
        self.notices.open = false;
        self.end_dialog = None;
        self.link_question = None;
        self.memory_question = None;
        self.clipboard_open = false;
        self.dock_overflow_open = false;
        self.dock_menu = None;
        self.bar_menu = None;
        self.choices = None;
        self.open_tray_id = None;
        self.open_menubar_menu = None;
        self.context_menu = None;
    }

    pub fn toggle_launcher(&mut self) {
        let next = self.launcher.is_none();
        self.close_popovers();
        if next {
            self.open_launcher();
        }
    }

    pub fn open_launcher(&mut self) {
        self.launcher = Some(crate::launcher::LauncherState::default());
        crate::program_icons::retry();
    }

    pub fn toggle_clipboard(&mut self) {
        let next = !self.clipboard_open;
        self.close_popovers();
        self.clipboard_open = next;
        self.clipboard_target = next.then(crate::live_window::active_binding).flatten();
    }

    pub fn open_context_menu(&mut self, sx: f32, sy: f32) {
        self.close_popovers();
        let wx = sx.clamp(8.0, (self.workspace_w() - 246.0).max(8.0));
        let wy = (sy - TOP_BAR_H).clamp(8.0, (self.workspace_h() - 320.0).max(8.0));
        self.context_menu = Some((wx, wy));
    }

    /// Opens the window of a built-in app and brings it to the front. The last used guest can have
    /// windows of its own. The common window of the guests stays as it is then, and the result is
    /// `false`.
    pub fn open_or_focus(&mut self, id: AppId) -> bool {
        if id == AppId::Guest && crate::live_window::last_guest_has_own_windows() {
            self.close_popovers();
            return false;
        }
        self.bring_to_front(id);
        true
    }

    /// Opens the window of a built-in app, whatever the guests show.
    pub fn bring_to_front(&mut self, id: AppId) {
        let cur_ws = self.active_ws;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let open_gen = self.next_open_gen;
            let w = &mut self.windows[id.index()];
            w.workspace = cur_ws;
            w.open_gen = open_gen;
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
        self.bump_focus_gen();
        self.active_input = id.default_input();
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
        self.close_popovers();
    }

    pub fn close(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        w.open = false;
        w.open_gen = 0;
        w.minimized = false;
        w.maximized = false;
        self.z_order.retain(|&x| x != id);
        self.bump_focus_gen();
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn minimize(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        if w.open {
            w.minimized = true;
            self.bump_focus_gen();
            if self.layout == LayoutMode::Tiled {
                self.layout_rev = self.layout_rev.wrapping_add(1);
            }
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
            w.rect = SnapZone::Maximize.rect_for(ws_w, ws_h);
            w.maximized = true;
        }
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.bump_focus_gen();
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
        self.layout_rev = self.layout_rev.wrapping_add(1);
    }

    pub fn snap_window(&mut self, id: AppId, zone: SnapZone) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        self.layout = LayoutMode::Floating;
        self.ws_layouts[self.active_ws as usize] = LayoutMode::Floating;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let open_gen = self.next_open_gen;
            let w = &mut self.windows[id.index()];
            w.open = true;
            w.open_gen = open_gen;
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
        self.bump_focus_gen();
        self.active_input = id.default_input();
        self.close_popovers();
    }

    pub fn toggle_layout(&mut self) {
        self.set_layout(match self.layout {
            LayoutMode::Floating => LayoutMode::Tiled,
            LayoutMode::Tiled => LayoutMode::Floating,
        });
    }

    /// Each window takes the place given by the layout.
    pub fn set_layout(&mut self, layout: LayoutMode) {
        self.layout = layout;
        self.ws_layouts[self.active_ws as usize] = layout;
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.snap_preview = None;
        self.close_popovers();
    }

    /// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint
    /// order directly into `out` with zero temporary heap allocations.
    pub fn visible_rects_into(&self, out: &mut Vec<(AppId, WinRect)>) {
        out.clear();
        let mut vis = [AppId::Chat; APP_COUNT];
        let mut n = 0usize;
        for &id in &self.z_order {
            if self.is_visible(id) && n < APP_COUNT {
                vis[n] = id;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        if self.layout == LayoutMode::Floating {
            out.reserve(n);
            for &id in &vis[..n] {
                let w = self.windows[id.index()];
                let r = if w.maximized {
                    SnapZone::Maximize.rect_for(ws_w, ws_h)
                } else {
                    w.rect
                };
                out.push((id, r));
            }
            return;
        }
        // Tiled layout: master-left + stacked-right (stable order by AppId so clicking focus does not jump windows).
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
        let left_w = ((avail_w - TILE_GAP) * 0.5).floor();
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
    }

    /// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint order.
    pub fn visible_rects(&self) -> Vec<(AppId, WinRect)> {
        let mut out = Vec::with_capacity(self.z_order.len());
        self.visible_rects_into(&mut out);
        out
    }

    pub fn focus_and_dismiss_popovers(&mut self, id: AppId) -> bool {
        let had_popover = self.has_popover();
        if had_popover {
            self.close_popovers();
        }
        let focused = if self.is_visible(id) && !self.is_focused(id) {
            self.z_order.retain(|&x| x != id);
            self.z_order.push(id);
            self.active_input = id.default_input();
            true
        } else {
            false
        };
        had_popover || focused
    }

    pub fn sync_window_moved(&mut self, id: AppId, screen_x: f32, screen_y: f32) -> bool {
        if self.layout != LayoutMode::Floating {
            return false;
        }
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let win = &mut self.windows[id.index()];
        if win.maximized {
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

    pub fn sync_window_resized(&mut self, id: AppId, width: f32, height: f32) -> bool {
        if self.layout != LayoutMode::Floating {
            return false;
        }
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let win = &mut self.windows[id.index()];
        if win.maximized {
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

    pub fn snap_zone_for(&self, sx: f32, sy: f32) -> Option<SnapZone> {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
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
            .find(|z| contains_ascii_ignore_case(&z.filename, "wikipedia_en_all"))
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
    pub source: String,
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
            source: String::new(),
            is_asm,
            dirty: false,
            ram_files: Vec::new(),
            output: String::from("Press Run to start the script or the x86 program."),
            output_ok: true,
            last_error: String::new(),
            status: String::from("Ready"),
        };
        s.load_source(name, src, is_asm);
        s.dirty = false;
        s
    }
}

impl EditorUiState {
    pub fn load_source(&mut self, name: &str, src: &str, is_asm: bool) {
        let clean_name = name.trim().trim_start_matches("/ram/");
        self.filename.clear();
        self.filename.push_str(if clean_name.is_empty() {
            if is_asm { "scratch.asm" } else { "scratch.cs" }
        } else {
            clean_name
        });
        let line_count = load_limited_lines_into(&mut self.source, src, crate::fields::PAGE.lines);
        self.is_asm = is_asm;
        self.dirty = true;
        self.last_error.clear();
        write_editor_status_into(&mut self.status, line_count, is_asm);
    }

    /// Names of the files that a restart deletes: the ones in memory and the changed text in the window.
    pub fn files_in_memory(&self) -> Vec<String> {
        let ram = crate::cranscript::ram_list();
        let mut names = Vec::with_capacity(ram.len() + usize::from(self.dirty));
        for (mut path, _) in ram {
            strip_prefix_repeated_in_place(&mut path, "/ram/");
            names.push(path);
        }
        let template = EDITOR_TEMPLATES
            .iter()
            .any(|(.., source)| *source == self.source);
        let name = self.filename.trim_start_matches("/ram/");
        if self.dirty && !template && !names.iter().any(|known| known == name) {
            names.push(String::from(name));
        }
        names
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
    /// Why the last page or search did not come. A new one clears it.
    pub failure: Option<NetFailure>,
}

impl WebUiState {
    pub fn failed(&mut self, raw_reason: &str) {
        self.status.clear();
        self.failure = Some(NetFailure::new(raw_reason));
    }
}

impl Default for WebUiState {
    fn default() -> Self {
        Self {
            engine: String::from("auto"),
            query: String::new(),
            status: String::new(),
            results: Vec::new(),
            page_url: String::new(),
            page_text: String::new(),
            failure: None,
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
    pub input_overflow: bool,
    pub lines: Vec<TermLine>,
}

impl Default for TerminalUiState {
    fn default() -> Self {
        Self {
            input: String::new(),
            input_overflow: false,
            lines: alloc::vec![TermLine {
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

pub fn sort_dir_entries(entries: &mut [FsDirEntry]) {
    entries.sort_by(|a, b| cmp_dir_entry_meta(a.is_dir, &a.name, b.is_dir, &b.name));
}

pub(crate) fn normalize_ext4_vol_path(p: &str) -> alloc::borrow::Cow<'_, str> {
    if let Some(rest) = p.strip_prefix("/vol") {
        let (digits, tail) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, "/"),
        };
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            let mut out = String::with_capacity(4 + digits.len() + tail.len());
            out.push_str("vol");
            out.push_str(digits);
            out.push(':');
            out.push_str(tail);
            return alloc::borrow::Cow::Owned(out);
        }
    }
    alloc::borrow::Cow::Borrowed(p)
}

pub fn list_any_dir(path: &str) -> Result<Vec<FsDirEntry>, String> {
    let p = path.trim();
    let mut out = if let Some(live) = crate::storage_bridge::try_list_dir_live(p) {
        live?
    } else if p == "/ram" || p.starts_with("/ram/") {
        let list = crate::cranscript::ram_list();
        let mut entries = Vec::with_capacity(list.len());
        for (mut name, sz) in list {
            strip_prefix_repeated_in_place(&mut name, "/ram/");
            entries.push(FsDirEntry {
                name,
                inode: 0,
                is_dir: false,
                size: sz as u64,
            });
        }
        entries
    } else if volume_kind(p) == Some("ntfs") {
        let list = crate::ntfs::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("data") {
        let list = crate::fat32::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for (name, is_dir, sz) in list {
            entries.push(FsDirEntry {
                name,
                inode: 0,
                is_dir,
                size: sz as u64,
            });
        }
        entries
    } else if volume_kind(p) == Some("exfat") {
        let list = crate::exfat::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("iso") {
        let list = crate::iso9660::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        let rel = if rel.is_empty() { "/" } else { rel };
        let list = crate::fat32::list_dir(rel).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for (name, is_dir, sz) in list {
            if !crate::wifi::is_restricted_secret_path(&name) {
                entries.push(FsDirEntry {
                    name,
                    inode: 0,
                    is_dir,
                    size: sz as u64,
                });
            }
        }
        entries
    } else {
        let ext4_path = normalize_ext4_vol_path(p);
        crate::ext4::list_dir(&ext4_path).map_err(String::from)?
    };
    sort_dir_entries(&mut out);
    Ok(out)
}

pub fn parent_dir(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    let mut out = String::with_capacity(path.len().saturating_add(2));
    write_parent_dir_into(&mut out, path, volume_kind(trimmed));
    out
}

pub fn read_any_text(path: &str) -> Result<String, String> {
    let p = path.trim();
    if let Some(live) = crate::storage_bridge::try_read_text_live(p, 12_000) {
        return live;
    }
    if p.starts_with("/ram/") {
        return crate::cranscript::ram_read(p)
            .ok_or_else(|| String::from("file not found in /ram"));
    }
    if volume_kind(p) == Some("ntfs") {
        return crate::ntfs::read_text_file(p, 1, 160, 12_000).map_err(String::from);
    }
    if volume_kind(p) == Some("data") {
        let bytes = crate::fat32::read_file(p, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on CranOS storage"));
    }
    if volume_kind(p) == Some("exfat") {
        let (bytes, _) = crate::exfat::read_file_range(p, 0, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on exFAT volume"));
    }
    if volume_kind(p) == Some("iso") {
        let (bytes, _) = crate::iso9660::read_file_range(p, 0, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on ISO image"));
    }
    if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        if crate::wifi::is_restricted_secret_path(rel) {
            return Err(String::from("access denied: reserved credential file"));
        }
        let bytes = crate::fat32::read_file(rel, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("this file is not text"));
    }
    let ext4_path = normalize_ext4_vol_path(p);
    crate::ext4::read_text_file(&ext4_path, 1, 160, 12_000).map_err(String::from)
}

/// Reads up to `max_bytes` from any mounted CranOS filesystem, returning `(bytes, total_size)`.
/// Always rejects restricted secret files and parent-directory traversal.
pub fn read_any_bytes(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), String> {
    let p = path.trim();
    if p.is_empty() || p.split('/').any(|seg| seg == "..") {
        return Err(String::from("invalid file path"));
    }
    if crate::wifi::is_restricted_secret_path(p) {
        return Err(String::from("access denied: reserved credential file"));
    }
    if p.starts_with("/ram/") {
        let txt =
            crate::cranscript::ram_read(p).ok_or_else(|| String::from("file not found in /ram"))?;
        let mut raw = txt.into_bytes();
        let total = raw.len() as u64;
        raw.truncate(max_bytes);
        return Ok((raw, total));
    }
    crate::storage_bridge::may_read_direct(p)?;
    if volume_kind(p) == Some("ntfs") {
        if max_bytes <= 4 * 1024 * 1024 {
            return crate::ntfs::read_file_range(p, 0, max_bytes).map_err(String::from);
        }
        return crate::ntfs::read_file_all(p, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("data") {
        let bytes = crate::fat32::read_file(p, max_bytes).map_err(String::from)?;
        let total = bytes.len() as u64;
        return Ok((bytes, total));
    }
    if volume_kind(p) == Some("exfat") {
        return crate::exfat::read_file_range(p, 0, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("iso") {
        return crate::iso9660::read_file_range(p, 0, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        if crate::wifi::is_restricted_secret_path(rel) {
            return Err(String::from("access denied: reserved credential file"));
        }
        let bytes = crate::fat32::read_file(rel, max_bytes).map_err(String::from)?;
        let total = bytes.len() as u64;
        return Ok((bytes, total));
    }
    let ext4_path = normalize_ext4_vol_path(p);
    if max_bytes <= 4 * 1024 * 1024 {
        return crate::ext4::read_file_range(&ext4_path, 0, max_bytes).map_err(String::from);
    }
    let bytes = crate::ext4::read_file_all(&ext4_path, max_bytes)?;
    let total = bytes.len() as u64;
    Ok((bytes, total))
}

/// Returns `true` when `path` resolves to an existing directory on any mounted CranOS filesystem.
pub fn is_any_dir(path: &str) -> bool {
    let p = path.trim();
    if p.is_empty() || p.split('/').any(|seg| seg == "..") {
        return false;
    }
    if crate::wifi::is_restricted_secret_path(p) {
        return false;
    }
    if p == "/ram" || p.starts_with("/ram/") {
        return true;
    }
    list_any_dir(p).is_ok()
}

const fn desktop_gpu_label_kind(gpu: crate::gpu_status::GpuStatus) -> DesktopGpuLabel {
    use crate::gpu_status::GpuStatus;
    match gpu {
        GpuStatus::Idle => DesktopGpuLabel::Idle,
        GpuStatus::Native => DesktopGpuLabel::Native,
        GpuStatus::Starting => DesktopGpuLabel::Starting,
        GpuStatus::Venus(n) => DesktopGpuLabel::Venus(n),
        GpuStatus::Stopping => DesktopGpuLabel::Stopping,
        GpuStatus::Failed => DesktopGpuLabel::Failed,
        GpuStatus::Quarantined => DesktopGpuLabel::Quarantined,
    }
}

/// Formats the `/desktop` JSON state directly into `out` reusing any existing capacity.
pub fn format_desktop_state_json_into(s: &crate::ui::UiShared, out: &mut String) {
    let d = &s.desktop;
    let lay = match d.layout {
        LayoutMode::Floating => "floating",
        LayoutMode::Tiled => "tiled",
    };
    let foc = d.focused().map(AppId::dock_label).unwrap_or("none");
    let wifi_snap = s.wifi.redacted_snapshot();
    let wifi_live = crate::wifi::status_info();
    let wifi_notice = wifi_snap
        .notice
        .display_text(wifi_live.as_live_status())
        .unwrap_or_default();

    let prefix = DesktopStatePrefixView {
        layout: lay,
        workspace_1based: d.active_ws + 1,
        focused: foc,
        active_input: d.active_input.as_str(),
        wifi_ssid: &wifi_snap.ssid_input,
        wifi_passphrase_len: wifi_snap.passphrase_len,
        wifi_notice: &wifi_notice,
        models_scanned: s.models_scanned,
        launcher_open: d.launcher.is_some(),
        launcher_query: d.launcher.as_ref().map_or("", |l| l.query.as_str()),
        power_menu_open: d.power_menu_open,
        clipboard_open: d.clipboard_open,
        clock_text: &d.clock_text,
        calendar: d.calendar.map(|page| (page.year, page.month)),
        keyboard_layout: d.keyboard.layout.id(),
        caps_lock: d.keyboard.caps_lock,
        context_menu: d.context_menu.map(|(cx, cy)| (cx as i32, cy as i32)),
        gpu: desktop_gpu_label_kind(d.gpu),
    };
    write_desktop_state_prefix_json_into(out, &prefix);
    for name in crate::dock_ui::program_names(d) {
        out.push_str(",\"");
        out.push_str(&name);
        out.push('"');
    }
    out.push_str("],\"pictures\":[");
    for (i, name) in crate::program_icons::names().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(name);
        out.push('"');
    }
    out.push_str("],\"windows\":[");
    for (i, id) in ALL_APPS.iter().enumerate() {
        let w = d.windows[id.index()];
        if i > 0 {
            out.push(',');
        }
        write_desktop_window_json_into(
            out,
            id.dock_label_lower(),
            w.workspace + 1,
            w.open,
            w.minimized,
            w.maximized,
            w.rect.x as i32,
            w.rect.y as i32,
            w.rect.w as i32,
            w.rect.h as i32,
        );
    }
    let ps = crate::fb::ui_present_stats();
    let (v2_foc_id, managed_rows, dock_task_rows) = crate::live_window::v2_desktop_state_json();
    let focused_window_id = v2_foc_id.or_else(|| d.focused().map(|id| id.index() as u64 + 1));
    write_desktop_state_suffix_json_into(
        out,
        focused_window_id,
        crate::win_agent_host::recovery_desktop_active(),
        &managed_rows,
        &dock_task_rows,
        ps.mode,
        ps.last_us,
        ps.avg_us,
        ps.gpu_blits,
        ps.cpu_blits,
        ps.total_bytes,
    );
}

pub fn format_desktop_state_json(s: &crate::ui::UiShared) -> String {
    let mut out = String::with_capacity(2048);
    format_desktop_state_json_into(s, &mut out);
    out
}

fn terminal_ls_target(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("ls")?;
    if !rest.is_empty() && !rest.starts_with(' ') {
        return None;
    }
    Some(if rest.trim().is_empty() {
        "vol0:/"
    } else {
        rest.trim()
    })
}

fn format_terminal_ls(target: &str) -> (u8, String) {
    match list_any_dir(target) {
        Ok(ents) => {
            let count = ents.len().min(60);
            let mut out = String::with_capacity(count * 32 + 8);
            for e in ents.iter().take(60) {
                write_terminal_ls_entry_into(&mut out, &e.name, e.is_dir, e.size);
            }
            if out.is_empty() {
                out.push_str("(empty)");
            }
            (0, out)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e, "ls error: ");
            (3, e)
        }
    }
}

fn format_terminal_cat(path: &str) -> (u8, String) {
    match read_any_text(path) {
        Ok(mut txt) => {
            truncate_utf8_chars_in_place(&mut txt, 2400);
            (0, txt)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e, "cat error: ");
            (3, e)
        }
    }
}

/// Returns true when the terminal command reads disks and should run cooperatively via
/// [`exec_terminal_later`].
pub fn is_async_terminal_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    trimmed.eq_ignore_ascii_case("smart")
        || trimmed.eq_ignore_ascii_case("zims")
        || terminal_ls_target(trimmed).is_some()
        || trimmed.starts_with("cat ")
}

/// Cooperative executor for disk-reading built-in terminal commands (`smart`, `zims`, `ls`, `cat`).
pub async fn exec_terminal_later(cmd: String) -> (u8, String) {
    let trimmed = cmd.trim();
    if trimmed.eq_ignore_ascii_case("smart") {
        let health = crate::nvme::health_later().await;
        let gpt = if health.is_empty() {
            String::new()
        } else {
            crate::read_later::read_later(crate::nvme::gpt_report).await
        };
        let mut s = crate::nvme::format_smart_and_gpt(&health, &gpt);
        s.push('\n');
        s.push_str(&crate::ahci::smart_report());
        return (0, s);
    }
    if trimmed.eq_ignore_ascii_case("zims") {
        let list = crate::zim::discover_later(false).await;
        return (0, crate::zim::format_catalog_text(&list));
    }
    if let Some(target) = terminal_ls_target(trimmed) {
        let target = String::from(target);
        return crate::read_later::read_later(|| format_terminal_ls(&target)).await;
    }
    if let Some(rest) = trimmed.strip_prefix("cat ") {
        let path = String::from(rest.trim());
        return crate::read_later::read_later(|| format_terminal_cat(&path)).await;
    }
    let (kind, out, _, _) = exec_terminal(trimmed);
    (kind, out)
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
                "Commands: help | clear | sys | smart | zims | adb <cmd> | ls <path> | cat <path> | ping <host> | asm <x86_64> | toolchain verify <sha256> [commit] | toolchain status/cancel <id> | write_file <json> | rust_app <json> | vm_exec <json> | driver <json> | <CranScript code>",
            ),
            false,
            false,
        );
    }
    if trimmed.eq_ignore_ascii_case("adb")
        || trimmed
            .get(..4)
            .is_some_and(|p| p.eq_ignore_ascii_case("adb "))
    {
        let args = trimmed.get(3..).unwrap_or("").trim();
        return match crate::adb::exec_cli(args) {
            Ok(out) => (2, out, false, false),
            Err(mut err) => {
                prepend_str_in_place(&mut err, "adb error: ");
                (3, err, false, false)
            }
        };
    }
    if trimmed.eq_ignore_ascii_case("sys") {
        let p = crate::power::snapshot();
        let m = crate::mem::stats();
        let ahci_summary = crate::ahci::summary_line();
        let net_summary = crate::net::summary_line();
        let view = TerminalSysInfoView {
            release: crate::RELEASE,
            physical_cores: crate::smp::physical_cores(),
            total_bytes: m.total_bytes as u64,
            allocated_bytes: m.allocated_bytes as u64,
            model_arena_used: m.model_arena_used as u64,
            model_arena_cap: m.model_arena_cap as u64,
            nvme_disks: crate::nvme::disk_count(),
            ahci_summary: &ahci_summary,
            zim_archives: crate::zim::archive_count(),
            cpu_temp_c: p.temp_c.map(i32::from),
            gpu_temp_c: p.gpu_temp_c.map(i32::from),
            net_summary: &net_summary,
        };
        let mut out = String::with_capacity(
            160 + view.release.len() + view.ahci_summary.len() + view.net_summary.len(),
        );
        write_terminal_sys_info_into(&mut out, &view);
        return (2, out, false, false);
    }
    if trimmed.eq_ignore_ascii_case("smart") {
        let mut s = crate::nvme::smart_and_gpt_report();
        s.push('\n');
        s.push_str(&crate::ahci::smart_report());
        return (0, s, false, false);
    }
    if trimmed.eq_ignore_ascii_case("uibench") {
        return match crate::nvgpu_ui::run_ui_bench() {
            Ok(mut j) => {
                trim_string_in_place(&mut j);
                (2, j, false, false)
            }
            Err(mut e) => {
                prepend_str_in_place(&mut e, "uibench error: ");
                (3, e, false, false)
            }
        };
    }
    if trimmed.eq_ignore_ascii_case("zims") {
        let list = crate::zim::discover(false);
        return (0, crate::zim::format_catalog_text(&list), false, false);
    }
    if let Some(target) = terminal_ls_target(trimmed) {
        let (kind, out) = format_terminal_ls(target);
        return (kind, out, false, false);
    }
    if let Some(rest) = trimmed.strip_prefix("cat ") {
        let (kind, out) = format_terminal_cat(rest.trim());
        return (kind, out, false, false);
    }
    if let Some(rest) = trimmed.strip_prefix("ping ") {
        return match crate::net::ping(rest.trim(), 2) {
            Ok(r) => (2, r, false, false),
            Err(e) => {
                let mut msg = String::with_capacity("ping error: ".len() + e.len());
                msg.push_str("ping error: ");
                msg.push_str(e);
                (3, msg, false, false)
            }
        };
    }
    if let Some(code) = trimmed.strip_prefix("asm ") {
        let res = crate::sandbox::exec_x86_ring3(code.trim(), 0, 0, 0, 0, 250);
        return match res {
            Ok(ok) => {
                let mut out = String::with_capacity(72);
                write_ring3_ok_into(&mut out, ok.rax, ok.elapsed_ns);
                (2, out, false, false)
            }
            Err(e) => {
                let mut out = String::with_capacity(64);
                out.push_str("sandbox: ");
                match e {
                    crate::sandbox::SandboxError::NotReady(msg) => {
                        out.push_str("not ready: ");
                        out.push_str(msg);
                    }
                    crate::sandbox::SandboxError::Assemble(msg) => {
                        out.push_str("assemble: ");
                        out.push_str(&msg);
                    }
                    crate::sandbox::SandboxError::Fault(f) => {
                        out.push_str("fault vec=");
                        let mut dec = [0u8; 20];
                        let mut v = f.fault.vector;
                        let mut pos = dec.len();
                        loop {
                            pos -= 1;
                            dec[pos] = b'0' + (v % 10) as u8;
                            v /= 10;
                            if v == 0 {
                                break;
                            }
                        }
                        if let Ok(s) = core::str::from_utf8(&dec[pos..]) {
                            out.push_str(s);
                        }
                        out.push_str(" rip=0x");
                        const HEX: &[u8; 16] = b"0123456789abcdef";
                        let mut hbuf = [0u8; 16];
                        for (i, b) in hbuf.iter_mut().enumerate() {
                            *b = HEX[((f.fault.rip >> ((15 - i) * 4)) & 0xF) as usize];
                        }
                        if let Ok(s) = core::str::from_utf8(&hbuf) {
                            out.push_str(s);
                        }
                        if !f.pf_reason.is_empty() {
                            out.push_str(" (");
                            out.push_str(&f.pf_reason);
                            out.push(')');
                        }
                    }
                }
                (3, out, false, false)
            }
        };
    }
    match crate::cranscript::run_script(trimmed, None) {
        Ok(mut r) => {
            append_cranscript_result_into(&mut r.output, &r.return_val, r.elapsed_us);
            (2, r.output, r.drew_canvas, r.interactive_canvas)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e.message, "error: ");
            (3, e.message, e.drew_canvas, false)
        }
    }
}
