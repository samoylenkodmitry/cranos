use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    WindowDebugSummaryItem, write_window_debug_summary_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::StackFmtBuf;

use super::super::router::WindowRouter;

impl WindowRouter {
    pub fn debug_summary(&self) -> String {
        let mut active_buf = StackFmtBuf::<32>::new();
        let mut hovered_buf = StackFmtBuf::<32>::new();
        let mut icon_buf = StackFmtBuf::<32>::new();
        let _ = write!(active_buf, "{:?}", self.active_root);
        let _ = write!(hovered_buf, "{:?}", self.hovered_root);
        let _ = write!(icon_buf, "{:?}", self.pointer_icon);
        let mut out = String::with_capacity(64 + self.windows.len() * 48);
        if self.windows.len() <= 32 {
            let mut items = [WindowDebugSummaryItem {
                title: "",
                outer_x: 0.0,
                outer_y: 0.0,
                content_w: 0.0,
                content_h: 0.0,
                decorations: false,
                visible: false,
            }; 32];
            for (slot, w) in items.iter_mut().zip(self.windows.iter()) {
                *slot = WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                };
            }
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items[..self.windows.len()],
            );
        } else {
            let mut items = Vec::with_capacity(self.windows.len());
            for w in &self.windows {
                items.push(WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                });
            }
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items,
            );
        }
        out
    }
}
