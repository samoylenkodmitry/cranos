use alloc::string::String;

use cranos_runtime::generated_app::{
    LeafBackendKind, LeafExecError, LeafParityMismatch, LeafParityReceipt, push_sha256_hex_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::push_i64_dec;
use cranos_runtime::wgsl_pipeline::json_escape_into;

pub(super) fn push_u64_dec(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

pub(super) fn push_leaf_receipt_json_into(receipt: &LeafParityReceipt, out: &mut String) {
    out.push_str("{\"ok\":true,\"switched\":true,\"app\":\"");
    json_escape_into(&receipt.app_name, out);
    out.push_str("\",\"func\":\"");
    json_escape_into(&receipt.function_name, out);
    out.push_str("\",\"active_backend\":\"");
    out.push_str(receipt.active_backend.as_str());
    out.push_str("\",\"build_backend\":\"");
    out.push_str(receipt.build_backend.as_str());
    out.push_str("\",\"samples_verified\":");
    push_u64_dec(out, receipt.samples_verified as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(out, receipt.elf_bytes as u64);
    out.push_str(",\"parity_passed\":");
    out.push_str(if receipt.parity_passed {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"sha256\":\"");
    push_sha256_hex_into(&receipt.artifact_sha256, out);
    out.push_str("\"}\n");
}

pub(super) fn push_leaf_mismatch_json_into(
    active_backend: LeafBackendKind,
    mismatch: &LeafParityMismatch,
    out: &mut String,
) {
    let mut reason = String::new();
    let _ = core::fmt::write(&mut reason, format_args!("{mismatch}"));
    out.push_str("{\"ok\":false,\"switched\":false,\"active_backend\":\"");
    out.push_str(active_backend.as_str());
    out.push_str("\",\"code\":\"");
    out.push_str(mismatch.code());
    out.push_str("\",\"reason\":\"");
    json_escape_into(&reason, out);
    out.push('"');
    match mismatch {
        LeafParityMismatch::OutputMismatch {
            sample_index,
            expected,
            actual,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            out.push_str(",\"expected\":");
            push_i64_dec(out, *expected);
            out.push_str(",\"actual\":");
            push_i64_dec(out, *actual);
        }
        LeafParityMismatch::SandboxFault {
            sample_index,
            error,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            if let LeafExecError::Fault { vector, .. } = error {
                out.push_str(",\"fault_vector\":");
                push_u64_dec(out, u64::from(*vector));
            }
        }
        _ => {}
    }
    out.push_str("}\n");
}

pub(super) fn leaf_err_json(msg: &str) -> String {
    let mut out = String::with_capacity(32 + msg.len());
    out.push_str("{\"ok\":false,\"error\":\"");
    json_escape_into(msg, &mut out);
    out.push_str("\"}\n");
    out
}
