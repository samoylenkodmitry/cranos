use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::{
    ScreenControlJsonView, write_json_err_into, write_json_ok_message_into,
    write_screen_control_json_into,
};

use crate::{cranpose_host, net};

pub(crate) fn write_controls_json_into(
    out: &mut String,
    controls: &[cranpose_host::ScreenControl],
) {
    out.clear();
    out.reserve(controls.len() * 160 + 24);
    out.push_str("{\"controls\":[");
    for (i, c) in controls.iter().enumerate() {
        let view = ScreenControlJsonView {
            window: &c.window,
            window_id: c.window_id,
            owner: &c.owner,
            label: &c.label,
            tag: &c.tag,
            x: c.x,
            y: c.y,
            w: c.w,
            h: c.h,
            clickable: c.clickable,
            enabled: c.enabled,
            selected: c.selected,
            toggled: c.toggled,
            focused: c.focused,
            reachable: c.reachable,
        };
        write_screen_control_json_into(out, i, &view);
    }
    out.push_str("]}\n");
}

pub(crate) fn send_json_err(scratch: &mut String, conn_idx: usize, status: &str, err: &str) {
    write_json_err_into(scratch, err);
    net::finish_http_response(conn_idx, status, "application/json", scratch.as_bytes());
}

pub(crate) fn send_json_ok_message(scratch: &mut String, conn_idx: usize, msg: &str) {
    write_json_ok_message_into(scratch, msg);
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}
