use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::ControlOwnerKind;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    InlineList, format_control_owner_stack,
};
use cranos_ui_host::geometry::ScreenControl;
use cranpose_app_shell::RootId;
use cranpose_render_common::{HitTestTarget, RenderScene};

use super::super::controls::{ControlWindow, collect_controls};
use super::host::CranposeHost;

impl CranposeHost {
    pub fn controls(&mut self) -> Vec<ScreenControl> {
        let mut windows = InlineList::<ControlWindow<'_>, 16>::new();
        for w in self.router.windows.iter().rev().filter(|w| w.visible) {
            windows.push(ControlWindow::new(w));
        }
        let scale = self.router.scale;
        windows.push(ControlWindow {
            root: RootId::Primary,
            title: "",
            id: 0,
            owner: format_control_owner_stack(ControlOwnerKind::Shell),
            origin: (0.0, 0.0),
            size: (self.width_px as f32 / scale, self.height_px as f32 / scale),
        });

        let mut out = Vec::with_capacity(windows.len() * 16);
        let mut found = Vec::with_capacity(64);
        self.shell.set_semantics_enabled(true);
        let shell = &mut self.shell;
        let router = &self.router;
        windows.drain_each(|window| {
            router.window_host.in_scope(|| {
                let Some(mut surface) = shell.surface(window.root) else {
                    return;
                };
                found.clear();
                surface.with_semantics_tree(|tree| {
                    if let Some(tree) = tree {
                        let (w, h) = window.size;
                        collect_controls(tree.root(), &window, (0.0, 0.0, w, h), &mut found);
                    }
                });
                let origin = window.origin;
                for (node, mut c) in found.drain(..) {
                    let (cx, cy) = (c.x + c.w * 0.5, c.y + c.h * 0.5);
                    let on_top = router.hit_test(origin.0 + cx, origin.1 + cy) == window.root;
                    c.reachable = on_top
                        && (!c.clickable
                            || surface
                                .scene()
                                .hit_test(cx, cy)
                                .iter()
                                .any(|hit| hit.node_id() == node));
                    c.x += origin.0;
                    c.y += origin.1;
                    out.push(c);
                }
            });
        });
        self.shell.set_semantics_enabled(false);
        out
    }
}
