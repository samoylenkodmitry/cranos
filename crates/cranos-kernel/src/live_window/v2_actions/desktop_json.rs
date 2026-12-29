use super::super::*;
use crate::desktop::WinRect;
use crate::sync::SpinMutex;
use cranos_runtime::focus_contract::{
    HostWindowId, ModalScope, V2WindowEntry, WindowKind, build_v2_dock_tasks,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::assign_str_reuse;
use cranos_runtime::surface::Binding;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    V2DockTaskJsonView, V2ModalScopeView, V2WindowJsonView, write_v2_dock_task_json_into,
    write_v2_window_json_into,
};

struct V2JsonMeta {
    host_id: HostWindowId,
    local_win_id: u32,
    parent_host_id: Option<HostWindowId>,
    modal_scope: ModalScope,
    launch_id: u32,
    binding: Binding,
    app_id: String,
    kind: WindowKind,
    has_frame: bool,
    minimized: bool,
    rect: WinRect,
}

struct V2DesktopJsonScratch {
    entries: Vec<V2WindowEntry>,
    meta: Vec<V2JsonMeta>,
    resolved_label: String,
}

impl V2DesktopJsonScratch {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            meta: Vec::new(),
            resolved_label: String::new(),
        }
    }
}

static V2_DESKTOP_JSON_SCRATCH: SpinMutex<V2DesktopJsonScratch> =
    SpinMutex::new(V2DesktopJsonScratch::new());

/// Read-only snapshot of mapped Wire ABI v2 windows and Dock tasks for `/desktop`
/// (`focused_window_id`, `managed_windows`, and `dock_tasks`), keeping legacy `/desktop`
/// `focused`/`windows` fields unchanged.
pub fn v2_desktop_state_json() -> (Option<u64>, Vec<String>, Vec<String>) {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = core::mem::replace(
        &mut *V2_DESKTOP_JSON_SCRATCH.lock(),
        V2DesktopJsonScratch::new(),
    );
    let (focused_id, dock_tasks) = {
        let st = V2_HOST_WINDOWS.lock();
        let entry_len = st.windows.len();
        fill_v2_window_entries_into(&st.windows, &mut scratch.entries);
        for (i, w) in st.windows.iter().enumerate() {
            if let Some(slot) = scratch.meta.get_mut(i) {
                slot.host_id = w.host_id;
                slot.local_win_id = w.local_win_id;
                slot.parent_host_id = w.parent_host_id;
                slot.modal_scope = w.modal_scope;
                slot.launch_id = w.launch_id;
                slot.binding = w.binding;
                assign_str_reuse(&mut slot.app_id, &w.app_id);
                slot.kind = w.kind;
                slot.has_frame = w.has_frame;
                slot.minimized = w.minimized;
                slot.rect = w.rect;
            } else {
                scratch.meta.push(V2JsonMeta {
                    host_id: w.host_id,
                    local_win_id: w.local_win_id,
                    parent_host_id: w.parent_host_id,
                    modal_scope: w.modal_scope,
                    launch_id: w.launch_id,
                    binding: w.binding,
                    app_id: w.app_id.clone(),
                    kind: w.kind,
                    has_frame: w.has_frame,
                    minimized: w.minimized,
                    rect: w.rect,
                });
            }
        }
        scratch.meta.truncate(entry_len);
        let visible_focused = st.focused.filter(|&hid| {
            st.windows
                .iter()
                .any(|w| w.host_id == hid && rec_binding != Some(w.binding))
        });
        let tasks = build_v2_dock_tasks(&scratch.entries, visible_focused, 9);
        (visible_focused.map(|id| id.0), tasks)
    };
    let mut rows = Vec::with_capacity(scratch.meta.len());
    for (w, entry) in scratch.meta.iter().zip(scratch.entries.iter()) {
        let kind = match w.kind {
            WindowKind::Normal => "normal",
            WindowKind::Dialog => "dialog",
            WindowKind::Popup => "popup",
            WindowKind::Tooltip => "tooltip",
        };
        let modal_scope = match w.modal_scope {
            ModalScope::None => V2ModalScopeView::None,
            ModalScope::Window(owner) => V2ModalScopeView::Window(owner.0),
            ModalScope::Run(run) => V2ModalScopeView::Run(run.0),
        };
        let app_label = if !entry.app_label.is_empty() {
            entry.app_label.as_str()
        } else {
            resolve_v2_window_app_label_into(
                w.binding,
                w.launch_id,
                &w.app_id,
                &mut scratch.resolved_label,
            );
            scratch.resolved_label.as_str()
        };
        let mut row = String::with_capacity(288);
        write_v2_window_json_into(
            &mut row,
            &V2WindowJsonView {
                host_id: w.host_id.0,
                local_win_id: w.local_win_id,
                parent_host_id: w.parent_host_id.map(|id| id.0),
                modal_scope,
                launch_id: w.launch_id,
                session_surface: w.binding.surface,
                app_id: &w.app_id,
                app_label,
                title: &entry.title,
                kind,
                has_frame: w.has_frame,
                focused: focused_id == Some(w.host_id.0),
                hidden_by_recovery: rec_binding == Some(w.binding),
                minimized: w.minimized,
                x: w.rect.x as i32,
                y: w.rect.y as i32,
                w: w.rect.w as i32,
                h: w.rect.h as i32,
            },
        );
        rows.push(row);
    }
    let mut dock_rows = Vec::with_capacity(dock_tasks.len());
    for t in &dock_tasks {
        let mut row = String::with_capacity(192);
        write_v2_dock_task_json_into(
            &mut row,
            &V2DockTaskJsonView {
                host_id: t.host_id.0,
                effective_target_id: t.effective_target_id.0,
                app_label: &t.app_label,
                title: &t.title,
                dock_badge: &t.dock_badge,
                dock_label: &t.dock_label,
                focused: t.focused,
                blocked_by_modal: t.blocked_by_modal,
            },
        );
        dock_rows.push(row);
    }
    if scratch.meta.capacity() <= 64 {
        let mut slot = V2_DESKTOP_JSON_SCRATCH.lock();
        if slot.meta.capacity() <= scratch.meta.capacity() {
            *slot = scratch;
        }
    }
    (focused_id, rows, dock_rows)
}
