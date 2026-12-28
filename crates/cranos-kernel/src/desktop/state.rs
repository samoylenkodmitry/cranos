use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::session_end::Goal;
use cranos_runtime::system_config::BootApp;
use cranos_ui_host::desktop::{
    ALL_APPS, APP_COUNT, AppId, BarMenu, DOCK_AREA_H, InputTarget, LayoutMode, SnapZone, TOP_BAR_H,
    WinRect, WindowState, clamp_context_menu_origin, default_window_rect,
};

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
    pub(super) next_open_gen: u64,
}

fn default_rect(id: AppId, ws_w: f32, ws_h: f32) -> WinRect {
    default_window_rect(id, ws_w, ws_h, !crate::live_window::catalog().is_empty())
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
        self.context_menu = Some(clamp_context_menu_origin(
            self.workspace_w(),
            self.workspace_h(),
            sx,
            sy,
        ));
    }
}
