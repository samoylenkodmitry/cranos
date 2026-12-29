use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_err_receipt_unpersisted_into, write_dev_side_effect_receipt_err_into,
};

use crate::cpu;

use super::super::store::{commit_new_receipt, inject_receipt_id_owned};

pub(super) struct Metadata<'a> {
    pub(super) op: DevOp,
    pub(super) caller: DevCaller,
    pub(super) subject: &'a str,
    pub(super) input_sha256: Option<[u8; 32]>,
    pub(super) artifact_sha256: Option<[u8; 32]>,
    pub(super) parent_receipt_id: Option<u64>,
}

pub(super) fn commit_success<'a>(
    meta: Metadata<'_>,
    resp: String,
    detail: &str,
    side_effect_action: impl FnOnce() -> Cow<'a, str>,
) -> Result<String, (u16, String)> {
    match commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: meta.op,
        caller: meta.caller,
        ok: true,
        policy_denied: false,
        subject: meta.subject,
        input_sha256: meta.input_sha256,
        artifact_sha256: meta.artifact_sha256,
        parent_receipt_id: meta.parent_receipt_id,
        detail,
    }) {
        Ok(receipt_id) => Ok(inject_receipt_id_owned(resp, receipt_id)),
        Err((code, err)) => {
            let action = side_effect_action();
            let mut msg = String::new();
            write_dev_side_effect_receipt_err_into(&mut msg, &action, &err);
            Err((code, msg))
        }
    }
}

pub(super) fn commit_failure(meta: Metadata<'_>, err: String) -> Result<String, (u16, String)> {
    match commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: meta.op,
        caller: meta.caller,
        ok: false,
        policy_denied: false,
        subject: meta.subject,
        input_sha256: meta.input_sha256,
        artifact_sha256: meta.artifact_sha256,
        parent_receipt_id: meta.parent_receipt_id,
        detail: &err,
    }) {
        Ok(_) => Err((422, err)),
        Err((503, pe)) => Err((503, pe)),
        Err((_, pe)) => {
            let mut msg = String::new();
            write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
            Err((422, msg))
        }
    }
}
