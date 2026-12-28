use alloc::string::String;

use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    DesktopGpuLabel, DesktopStatePrefixView, write_desktop_state_prefix_json_into,
    write_desktop_state_suffix_json_into,
};
use cranos_runtime::openai_sse::write_desktop_window_json_into;
use cranos_ui_host::desktop::{ALL_APPS, AppId, LayoutMode};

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
fn format_desktop_state_json_into(s: &crate::ui::UiShared, out: &mut String) {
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
