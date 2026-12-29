use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::window_protocol_v2::DEFAULT_SESSION_BYTE_BUDGET;
use cranpose::prelude::*;
use cranpose_ui::{ImageBitmap, ImageSampling};

use crate::live_window::pointer_v2;

fn picture_place(size: Size, pixels: (u32, u32)) -> (Rect, ImageSampling) {
    let scale = crate::fb::scale_120() as f32 / 120.0;
    let fits = |points: f32, pixels: u32| libm::fabsf(points * scale - pixels as f32) < 1.0;
    if fits(size.width, pixels.0) && fits(size.height, pixels.1) {
        let size = Size::new(pixels.0 as f32 / scale, pixels.1 as f32 / scale);
        return (Rect::from_size(size), ImageSampling::Nearest);
    }
    (Rect::from_size(size), ImageSampling::Linear)
}

pub(in crate::live_window) fn picture_budget(scale_120: u64) -> usize {
    DEFAULT_SESSION_BYTE_BUDGET * (scale_120 * scale_120) as usize / (120 * 120)
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub(super) fn GuestPicture(hid: HostWindowId, bitmap: Option<ImageBitmap>) {
    Box(
        Modifier::empty()
            .test_tag("guest:view")
            .fill_max_size()
            .draw_behind(move |scope| {
                if let Some(ref img) = bitmap {
                    let (rect, sampling) = picture_place(scope.size(), (img.width(), img.height()));
                    scope.draw_image_at_sampled(rect, img.clone(), 1.0, None, sampling);
                }
            })
            .pointer_input(hid.0, move |scope| async move {
                scope
                    .await_pointer_event_scope(|events| async move {
                        loop {
                            let ev = events.await_pointer_event().await;
                            pointer_v2(hid, ev.kind, ev.position, ev.scroll_delta);
                        }
                    })
                    .await;
            }),
        BoxSpec::default(),
        || {},
    );
}
