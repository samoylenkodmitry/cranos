mod diag;
mod draw_2d;
mod live;
mod raycast;
mod session;

pub(super) use diag::glyph_5x7;
pub use diag::{diag_panic_banner, diag_strip, register_diag_fb};
pub use draw_2d::{
    canvas_circle, canvas_clear, canvas_fill_circle, canvas_fill_tri, canvas_grad_v, canvas_line,
    canvas_pixel, canvas_rect, canvas_text, canvas_tri,
};
pub(super) use live::{DARK, LIVE_FB_PTR};
pub use live::{
    clear_shadow_for_lock, flush_full_shadow_after_resume, is_live_cursor_active, live_cursor_pos,
    pump_live_mid_inference, pump_live_without_net, register_live_fb, set_dark, sync_live_cursor,
};
pub use raycast::canvas_raycast;
pub(super) use session::pack_rgb_fmt;
pub use session::{
    canvas_begin_doublebuf, canvas_begin_script, canvas_dims, canvas_end_script, canvas_present,
    canvas_set_cursor, take_canvas_dirty,
};
