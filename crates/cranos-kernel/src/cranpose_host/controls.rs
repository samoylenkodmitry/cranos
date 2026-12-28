//! Semantics-tree control collector mapping visible surfaces onto [`ScreenControl`].

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::ControlOwnerKind;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    StackFmtBuf, format_control_owner_stack,
};
use cranos_runtime::ui_frame_hotpath::clip_control_rect;
use cranos_ui_host::geometry::{ClipBounds, ScreenControl};
use cranpose_app_shell::RootId;
use cranpose_core::NodeId;
use cranpose_ui::SemanticsNode;

use super::managed::ManagedWindow;

pub(super) struct ControlWindow<'a> {
    pub(super) root: RootId,
    pub(super) title: &'a str,
    pub(super) id: u64,
    pub(super) owner: StackFmtBuf<48>,
    pub(super) origin: (f32, f32),
    pub(super) size: (f32, f32),
}

impl<'a> ControlWindow<'a> {
    pub(super) fn new(win: &'a ManagedWindow) -> Self {
        let state = win.window.state();
        let guest = state.and_then(crate::live_window::v2_host_id_for_state);
        let owner_kind = if let Some(id) = guest {
            ControlOwnerKind::Guest(id.0)
        } else if let Some(surface) = state.and_then(crate::applications::surface_of) {
            ControlOwnerKind::App(surface)
        } else if let Some(app) = state.and_then(crate::desktop_apps::builtin_app_of) {
            ControlOwnerKind::Desktop(app.dock_label_lower())
        } else {
            ControlOwnerKind::Shell
        };
        Self {
            root: RootId::Window(win.id),
            title: &win.title,
            id: guest.unwrap_or(win.native_host_id).0,
            owner: format_control_owner_stack(owner_kind),
            origin: win.content_origin(),
            size: (win.content_w, win.content_h),
        }
    }
}

pub(super) fn collect_controls(
    node: &SemanticsNode,
    window: &ControlWindow<'_>,
    clip: ClipBounds,
    out: &mut Vec<(NodeId, ScreenControl)>,
) {
    if node.hidden {
        return;
    }
    let b = node.bounds;
    let visible_box = (
        b.x.max(clip.0),
        b.y.max(clip.1),
        (b.x + b.width).min(clip.2),
        (b.y + b.height).min(clip.3),
    );
    let details = node.details();
    if let Some(visible) = clip_control_rect(b.x, b.y, b.width, b.height, clip) {
        let clickable = node.clickable;
        let label_cow = node.accessibility_label();
        let has_label = label_cow.as_deref().is_some_and(|l| !l.is_empty());
        let tag_opt = details.test_tag.as_deref().filter(|t| !t.is_empty());
        if clickable || has_label || tag_opt.is_some() {
            let label = label_cow.map(|l| l.into_owned()).unwrap_or_default();
            let tag = tag_opt.map(String::from).unwrap_or_default();
            out.push((
                node.node_id,
                ScreenControl {
                    window: String::from(window.title),
                    window_id: window.id,
                    owner: String::from(window.owner.as_str()),
                    label,
                    tag,
                    x: visible.0,
                    y: visible.1,
                    w: visible.2 - visible.0,
                    h: visible.3 - visible.1,
                    clickable,
                    enabled: node.enabled,
                    selected: node.selected,
                    toggled: node.toggled.map(|t| t == cranpose_ui::ToggleableState::On),
                    focused: node.focused,
                    reachable: false,
                },
            ));
        }
    }
    // A scroll container hides the rows outside its own box.
    let scrolls = details.vertical_scroll.is_some() || details.horizontal_scroll.is_some();
    let child_clip = if scrolls { visible_box } else { clip };
    for child in &node.children {
        collect_controls(child, window, child_clip, out);
    }
}
