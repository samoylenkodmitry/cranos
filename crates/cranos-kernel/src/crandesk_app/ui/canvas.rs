use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::crandesk_wire::{InputAction, MouseButton};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    crandesk_fit_rect, crandesk_pointer_norm,
};
use cranpose::prelude::*;
use cranpose_ui::{
    Alignment, BoxSpec, Color, FocusRequester, ImageBitmap, ImageSampling, Modifier, Rect,
};

use super::super::input::map_mouse_button;
use super::super::state::queue_input;
use super::theme::{MUTED, style};

pub(super) struct Props<'a> {
    pub(super) canvas_w: f32,
    pub(super) canvas_h: f32,
    pub(super) fw: u32,
    pub(super) fh: u32,
    pub(super) bmp: Option<ImageBitmap>,
    pub(super) waiting: bool,
    pub(super) cur_vis: bool,
    pub(super) cur_nx: f32,
    pub(super) cur_ny: f32,
    pub(super) focus: &'a FocusRequester,
    pub(super) status_wait: Option<Arc<str>>,
}

pub(super) fn render_canvas(view: Props<'_>) {
    let Props {
        canvas_w,
        canvas_h,
        fw,
        fh,
        bmp,
        waiting,
        cur_vis,
        cur_nx,
        cur_ny,
        focus,
        status_wait,
    } = view;
    let click_focus = focus.clone();

    Box(
        Modifier::empty()
            .focus_requester(focus)
            .focus_target()
            .size_points(canvas_w, canvas_h)
            .clip_to_bounds()
            .background(Color::BLACK)
            .draw_behind(move |scope| {
                if let Some(ref img) = bmp {
                    let (ox, oy, dw, dh) = crandesk_fit_rect(
                        scope.size().width,
                        scope.size().height,
                        img.width(),
                        img.height(),
                    );
                    let rect = Rect {
                        x: ox,
                        y: oy,
                        width: dw,
                        height: dh,
                    };
                    scope.draw_image_at_sampled(
                        rect,
                        img.clone(),
                        1.0,
                        None,
                        ImageSampling::Linear,
                    );
                    if cur_vis {
                        let cx = ox + cur_nx * dw;
                        let cy = oy + cur_ny * dh;
                        scope.draw_rect_at(
                            Rect {
                                x: cx - 4.0,
                                y: cy - 4.0,
                                width: 8.0,
                                height: 8.0,
                            },
                            cranpose_ui::Brush::solid(Color::rgba(0.0, 0.0, 0.0, 0.8)),
                        );
                        scope.draw_rect_at(
                            Rect {
                                x: cx - 3.0,
                                y: cy - 3.0,
                                width: 6.0,
                                height: 6.0,
                            },
                            cranpose_ui::Brush::solid(Color::rgba(1.0, 1.0, 1.0, 0.95)),
                        );
                    }
                }
            })
            .pointer_input(0x4352_444b_u64, move |scope| {
                let focus = click_focus.clone();
                async move {
                    scope
                        .await_pointer_event_scope(|events| async move {
                            loop {
                                let ev = events.await_pointer_event().await;
                                let (nx, ny) = crandesk_pointer_norm(
                                    ev.position.x,
                                    ev.position.y,
                                    canvas_w,
                                    canvas_h,
                                    fw,
                                    fh,
                                );
                                match ev.kind {
                                    PointerEventKind::Move => {
                                        queue_input(
                                            InputAction::PointerMoveAbs { x: nx, y: ny },
                                            false,
                                        );
                                    }
                                    PointerEventKind::Down => {
                                        let _ = focus.request_focus();
                                        queue_input(
                                            InputAction::PointerButton {
                                                button: MouseButton::Left,
                                                pressed: true,
                                                x: nx,
                                                y: ny,
                                            },
                                            true,
                                        );
                                    }
                                    PointerEventKind::Up | PointerEventKind::Cancel => {
                                        queue_input(
                                            InputAction::PointerButton {
                                                button: MouseButton::Left,
                                                pressed: false,
                                                x: nx,
                                                y: ny,
                                            },
                                            true,
                                        );
                                    }
                                    PointerEventKind::ButtonDown(btn) => {
                                        let _ = focus.request_focus();
                                        queue_input(
                                            InputAction::PointerButton {
                                                button: map_mouse_button(btn),
                                                pressed: true,
                                                x: nx,
                                                y: ny,
                                            },
                                            true,
                                        );
                                    }
                                    PointerEventKind::ButtonUp(btn) => {
                                        queue_input(
                                            InputAction::PointerButton {
                                                button: map_mouse_button(btn),
                                                pressed: false,
                                                x: nx,
                                                y: ny,
                                            },
                                            true,
                                        );
                                    }
                                    PointerEventKind::Scroll => {
                                        queue_input(
                                            InputAction::Scroll {
                                                dx: ev.scroll_delta.x,
                                                dy: ev.scroll_delta.y,
                                            },
                                            false,
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        })
                        .await;
                }
            }),
        BoxSpec::new().content_alignment(Alignment::CENTER),
        move || {
            if waiting {
                Text(
                    String::from(status_wait.as_deref().unwrap_or("")),
                    Modifier::empty(),
                    style(14.0, MUTED, false),
                );
            }
        },
    );
}
