use alloc::{string::String, vec::Vec};

use cranos_runtime::kernel_driver_build_intents_hotpath::format_prefixed_debug;

use crate::xhci;

fn decode_uvc_replay_body(
    body: &str,
) -> Result<cranos_runtime::usb_uvc::UvcReplayRecording, String> {
    let hex = cranos_runtime::tool_json_hotpath::extract_json_str_cow(body, "recording_hex")
        .ok_or_else(|| String::from("missing 'recording_hex' string field"))?;
    let mut raw = Vec::new();
    cranos_runtime::driver_service::decode_hex_bytes_into(
        &hex,
        cranos_runtime::usb_uvc::UVC_REPLAY_MAX_BYTES,
        &mut raw,
    )?;
    cranos_runtime::usb_uvc::UvcReplayRecording::decode(&raw)
        .map_err(|e| format_prefixed_debug("invalid CRNUVC01 recording: ", &e))
}

fn push_u64_dec(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    if value == 0 {
        out.push('0');
        return;
    }
    while value > 0 {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

fn format_uvc_replay_summary(summary: (u64, u16, u16, u8, usize)) -> String {
    let (instance_id, vid, pid, vs_iface, steps) = summary;
    let mut out = String::with_capacity(128);
    out.push_str("{\"ok\":true,\"instance_id\":");
    push_u64_dec(&mut out, instance_id);
    out.push_str(",\"vendor_id\":");
    push_u64_dec(&mut out, u64::from(vid));
    out.push_str(",\"product_id\":");
    push_u64_dec(&mut out, u64::from(pid));
    out.push_str(",\"vs_interface\":");
    push_u64_dec(&mut out, u64::from(vs_iface));
    out.push_str(",\"steps\":");
    push_u64_dec(&mut out, steps as u64);
    out.push_str("}\n");
    out
}

/// Attaches a CRC32-verified `CRNUVC01` recorded-transfer UVC replay camera behind trusted `xhci`.
pub fn camera_replay_attach_json(body: &str) -> Result<String, String> {
    let rec = decode_uvc_replay_body(body)?;
    xhci::attach_uvc_replay(rec).map(format_uvc_replay_summary)
}

/// Injects a mid-stream USB disconnect on an attached `CRNUVC01` replay camera.
pub fn camera_replay_disconnect_json(body: &str) -> Result<String, String> {
    let id = cranos_runtime::tool_json_hotpath::extract_json_u64(body, "instance_id");
    let disc_id = xhci::disconnect_uvc_replay(id)?;
    let mut out = String::with_capacity(64);
    out.push_str("{\"ok\":true,\"disconnected_instance_id\":");
    push_u64_dec(&mut out, disc_id);
    out.push_str("}\n");
    Ok(out)
}

/// Reconnects a `CRNUVC01` replay camera on a fresh monotonic `instance_id` with fresh steps.
pub fn camera_replay_reconnect_json(body: &str) -> Result<String, String> {
    let rec = decode_uvc_replay_body(body)?;
    xhci::reconnect_uvc_replay(rec).map(format_uvc_replay_summary)
}

/// Detaches all `CRNUVC01` replay cameras behind trusted `xhci`.
pub fn camera_replay_detach_json() -> String {
    let count = xhci::detach_uvc_replay_all();
    let mut out = String::with_capacity(48);
    out.push_str("{\"ok\":true,\"detached\":");
    push_u64_dec(&mut out, count as u64);
    out.push_str("}\n");
    out
}
