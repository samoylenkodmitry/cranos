use alloc::string::String;

use cranos_runtime::pkg_shared_homes::{ModeSwitchOutcome, PublishOutcome, push_sha256_hex};
use cranos_runtime::vram_layout::push_json_escaped;

pub(super) fn push_u64(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0usize;
    while value > 0 {
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i] as char);
    }
}

pub(super) fn write_publish_outcome_json_into(out: &mut String, outcome: &PublishOutcome) {
    out.push_str("{\"ok\":true,\"app_id\":\"");
    push_json_escaped(out, &outcome.app_id);
    out.push_str("\",\"revision\":");
    push_u64(out, outcome.revision.0);
    out.push_str(",\"replaced_revision\":");
    match outcome.replaced_revision {
        Some(prev) => push_u64(out, prev.0),
        None => out.push_str("null"),
    }
    out.push_str(",\"content_sha256\":\"");
    push_sha256_hex(out, &outcome.content_sha256);
    out.push_str("\",\"isolated_home_id\":\"");
    push_json_escaped(out, outcome.isolated_home_id.as_str());
    out.push_str("\",\"active_home_id\":\"");
    push_json_escaped(out, outcome.active_home_id.as_str());
    out.push_str("\",\"home_mode\":\"");
    out.push_str(outcome.mode.kind_str());
    out.push_str("\",\"shared_group\":");
    match outcome.mode.group_name() {
        Some(g) => {
            out.push('"');
            push_json_escaped(out, g);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

pub(super) fn write_mode_switch_json_into(out: &mut String, outcome: &ModeSwitchOutcome) {
    out.push_str("{\"ok\":true,\"app_id\":\"");
    push_json_escaped(out, &outcome.app_id);
    out.push_str("\",\"previous_mode\":\"");
    out.push_str(outcome.previous_mode.kind_str());
    out.push_str("\",\"active_mode\":\"");
    out.push_str(outcome.active_mode.kind_str());
    out.push_str("\",\"shared_group\":");
    match outcome.active_mode.group_name() {
        Some(g) => {
            out.push('"');
            push_json_escaped(out, g);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"isolated_home_id\":\"");
    push_json_escaped(out, outcome.isolated_home_id.as_str());
    out.push_str("\",\"active_home_id\":\"");
    push_json_escaped(out, outcome.active_home_id.as_str());
    out.push_str("\",\"preserved_previous_home_id\":\"");
    push_json_escaped(out, outcome.preserved_previous_home_id.as_str());
    out.push_str("\"}");
}
