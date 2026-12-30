// Pure VR host helpers: desktop scaling/geometry, menu views, stream negotiation, and pose/key input.

mod geometry;
mod input;
mod menu;
mod stream;

pub(super) use geometry::{
    downsample_32bpp, lifted_wire_list, populate_window_infos_into, primary_display_rect,
    target_desktop_dims, tracked_window_flags,
};
pub(super) use input::{
    core_motion_to_wire, keycode_to_u16, modifiers_to_u8, motion_to_pose, pose_to_motion,
    predict_hand, wire_motion_to_core,
};
pub(super) use menu::{
    build_menu_status_json, build_unified_menu_json, build_unified_model, detected_gpu_name,
    recommend_state_view, session_menu_view,
};
pub(super) use stream::{negotiate_stream, stream_params_view, timing_view};
