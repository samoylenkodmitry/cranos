use alloc::string::String;

use crate::mem;

pub(in crate::vtx) fn merge_json_object(dst: &mut serde_json::Value, src: serde_json::Value) {
    if let (Some(dst_map), serde_json::Value::Object(src_map)) = (dst.as_object_mut(), src) {
        dst_map.extend(src_map);
    }
}

fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = core::fmt::write(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(in crate::vtx) fn format_vtx_probe_err_fields(
    supported: bool,
    false_fields: &[&str],
    error: &str,
) -> String {
    let arena = mem::vm_arena_used_bytes();
    let mut out = String::with_capacity(112 + false_fields.len() * 32 + error.len());
    let _ = core::fmt::write(
        &mut out,
        format_args!("{{\"supported\":{supported},\"ok\":false,"),
    );
    for field in false_fields {
        out.push('"');
        out.push_str(field);
        out.push_str("\":false,");
    }
    let _ = core::fmt::write(
        &mut out,
        format_args!("\"arena_bytes_after\":{arena},\"error\":"),
    );
    push_json_escaped_str(&mut out, error);
    out.push_str("}\n");
    out
}

/// Summary produced by executing one isolated 64-bit guest probe inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxProbeReport {
    pub supported: bool,
    pub ok: bool,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_out: String,
    pub vmcall_arg: Option<u64>,
    pub halted: bool,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
}
