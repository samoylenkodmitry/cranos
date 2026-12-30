use crate::desktop_llm::apply_tool_completions;
use crate::*;

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn sync_desktop_polls_and_revisions(
        &mut self,
        pass: &mut PassState,
        force_render: &mut bool,
    ) {
        apply_tool_completions(
            &self.shared,
            &mut pass.need_full_repaint,
            &mut pass.hold_static_canvas,
            force_render,
        );

        opened_files::poll();
        *force_render |= old_memory::poll(&self.shared)
            | links::poll(&self.shared)
            | documents::poll(&self.shared)
            | intents::poll_kept_opens(&self.shared);
        *force_render |= open_wait::poll(&self.shared)
            | notices::poll(&self.shared)
            | local_time::poll(&self.shared);
        *force_render |= disk_space::poll(&self.shared)
            | unsaved_files::poll(&self.shared)
            | last_save::poll(&self.shared);

        // 4. Sync LLM-created `/ram/*.cs` apps + thermal/P-state/fan tick
        let cur_ram_rev = cranscript::ram_files_rev();
        if cur_ram_rev != self.last_ram_rev {
            self.last_ram_rev = cur_ram_rev;
            let scripts = cranscript::ram_scripts();
            let mut s = self.shared.borrow_mut();
            if s.ai_scripts != scripts {
                s.ai_scripts = scripts;
                s.notify();
                *force_render = true;
            }
        }
        let windows_launch_rev = win_agent_host::pending_launch_revision();
        if windows_launch_rev != self.last_windows_launch_rev {
            self.last_windows_launch_rev = windows_launch_rev;
            self.check_windows_notices = true;
            self.shared.borrow_mut().notify();
            *force_render = true;
        }
        let temp_disk_rev = svm_uefi::temp_disk_revision();
        if temp_disk_rev != self.last_temp_disk_rev {
            self.last_temp_disk_rev = temp_disk_rev;
            self.shared.borrow_mut().notify();
            *force_render = true;
        }
        let cur_wifi_rev = wifi::ui_revision();
        let cur_net_rev = net::interfaces_revision();
        if cur_wifi_rev != self.last_wifi_rev || cur_net_rev != self.last_net_rev {
            self.last_wifi_rev = cur_wifi_rev;
            self.last_net_rev = cur_net_rev;
            let live = wifi::status_info();
            let mut s = self.shared.borrow_mut();
            let was_inflight = matches!(
                s.wifi.notice,
                cranos_runtime::wifi::notice::WifiUiNotice::Connecting { .. }
                    | cranos_runtime::wifi::notice::WifiUiNotice::Scanning
            );
            let toast = s.wifi.notice.reconcile(live.as_live_status());
            let notice_changed = was_inflight
                && matches!(
                    s.wifi.notice,
                    cranos_runtime::wifi::notice::WifiUiNotice::None
                );
            if let Some(msg) = toast {
                s.desktop.show_toast(msg, cpu::now_nanos());
            }
            let sys_win = &s.desktop.windows[desktop::AppId::Triage.index()];
            let network_visible = sys_win.open
                && !sys_win.minimized
                && sys_win.workspace == s.desktop.active_ws
                && s.system_tab == system_ui::SystemTab::Network;
            if network_visible || notice_changed {
                s.notify();
                *force_render = true;
            }
        }
    }

    pub(super) fn sync_live_windows_and_apps(
        &mut self,
        pass: &PassState,
        force_render: &mut bool,
        active_demo: bool,
    ) {
        let allow_fast_blit = !active_demo && !pass.need_full_repaint && !*force_render;
        if live_window::sync(
            &mut self.shared.borrow_mut(),
            &mut self.hw_fb,
            &mut self.ui,
            self.cursor_moved,
            allow_fast_blit,
        ) {
            *force_render = true;
        }
        if desktop_bridge::sync_on_bsp(&mut self.shared.borrow_mut()) {
            *force_render = true;
        }
        if live_window::take_move_drag_request()
            && let Some(ws) = live_window::dedicated_guest_window_state()
            && self.ui.start_move_drag_by_state(ws)
        {
            *force_render = true;
        }
        if let Some(v2_hid) = live_window::take_v2_move_drag_request()
            && let Some(ws) = live_window::v2_window_state(v2_hid)
            && self.ui.start_move_drag_by_state(ws)
        {
            *force_render = true;
        }
        if vm_snapshot_store::load_percent_changed() {
            self.shared.borrow_mut().notify();
            *force_render = true;
        }
        if let Some(msg) = svm_uefi::take_temp_disk_fatal_notice()
            .or_else(svm_uefi::take_error_toast)
            .or_else(cranpose_services_host::take_toast)
            .or_else(zygote_bridge::take_notice)
            .or_else(|| {
                if !self.check_windows_notices
                    || !self.shared.borrow().desktop.toast_text.is_empty()
                {
                    return None;
                }
                // Drain one notice per toast interval. An empty queue sleeps until its next change.
                let notice = win_agent_host::take_launch_failure_notice();
                self.check_windows_notices = notice.is_some();
                notice
            })
        {
            let mut s = self.shared.borrow_mut();
            s.desktop.show_toast(msg, cpu::now_nanos());
            s.notify();
            *force_render = true;
        }
        {
            static LAST_MENU_HOST_REV: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let cur_menu_rev = cranpose::menu_host::revision();
            if cur_menu_rev != LAST_MENU_HOST_REV.load(core::sync::atomic::Ordering::Relaxed) {
                LAST_MENU_HOST_REV.store(cur_menu_rev, core::sync::atomic::Ordering::Relaxed);
                self.shared.borrow_mut().notify();
                *force_render = true;
            }
        }
        {
            static LAST_CLIP_REV: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let cur_clip_rev = clipboard::revision();
            if cur_clip_rev != LAST_CLIP_REV.load(core::sync::atomic::Ordering::Relaxed) {
                LAST_CLIP_REV.store(cur_clip_rev, core::sync::atomic::Ordering::Relaxed);
                self.shared.borrow_mut().notify();
                *force_render = true;
            }
        }
        let apps_changed = interactive::poll() | native::poll();
        let guests_changed = zygote_bridge::take_change();
        if tasks::poll() || apps_changed || guests_changed || compose_rt::take_needs_recompose() {
            self.shared.borrow_mut().notify();
            *force_render = true;
        } else if compose_rt::has_active_animations() {
            static LAST_COMPOSE_ANIM_NS: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let now_anim = cpu::now_nanos();
            let prev = LAST_COMPOSE_ANIM_NS.load(core::sync::atomic::Ordering::Relaxed);
            if now_anim.saturating_sub(prev) >= 16_000_000 {
                LAST_COMPOSE_ANIM_NS.store(now_anim, core::sync::atomic::Ordering::Relaxed);
                let visible = {
                    let s = self.shared.borrow();
                    let w = &s.desktop.windows[desktop::AppId::ComposeApp.index()];
                    w.open && !w.minimized && w.workspace == s.desktop.active_ws
                };
                if visible {
                    self.shared.borrow_mut().notify();
                    *force_render = true;
                }
            }
        }
    }
}
