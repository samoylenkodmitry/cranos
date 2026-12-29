use alloc::vec::Vec;

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::{
    SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, ServiceChannel, ServiceIpcHeader,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EFAULT, EINVAL, ENOSPC};

use crate::process::Space;

use super::super::state::SyscallRxScratch;
use super::dispatch::SyscallArgs;

pub(super) fn handle_svc_poll_req(
    grants: &mut GrantTable,
    service_ipc: Option<&mut ServiceChannel>,
    yield_slice: &mut bool,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    if args.handle_raw != 0 {
        grants.record_unauthorized();
        return EACCES;
    }
    let Some(ch) = service_ipc else {
        grants.record_unauthorized();
        return EACCES;
    };
    let Ok(cap) = usize::try_from(args.arg1) else {
        return EINVAL;
    };
    let Some((req_id, payload)) = ch.peek_next_request() else {
        *yield_slice = true;
        return EAGAIN;
    };
    let total = SVC_IPC_HDR_LEN + payload.len();
    if cap < total {
        return ENOSPC;
    }
    if !space.user_writable(args.arg0, total) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let hdr = ServiceIpcHeader {
        req_id,
        status: 0,
        payload_len: payload.len() as u32,
    }
    .encode();
    if !space.write_user(args.arg0, &hdr)
        || (!payload.is_empty() && !space.write_user(args.arg0 + SVC_IPC_HDR_LEN as u64, payload))
    {
        grants.record_unauthorized();
        return EFAULT;
    }
    let _ = ch.commit_in_flight(req_id);
    grants.record_granted();
    total as i64
}

pub(super) fn handle_svc_reply(
    grants: &mut GrantTable,
    service_ipc: Option<&mut ServiceChannel>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    if args.handle_raw != 0 {
        grants.record_unauthorized();
        return EACCES;
    }
    let Some(ch) = service_ipc else {
        grants.record_unauthorized();
        return EACCES;
    };
    let Ok(frame_len) = usize::try_from(args.arg1) else {
        return EINVAL;
    };
    if !(SVC_IPC_HDR_LEN..=SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN).contains(&frame_len) {
        return EINVAL;
    }
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, SVC_IPC_HDR_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some(hdr) = ServiceIpcHeader::decode(&rx.0) else {
        return EINVAL;
    };
    drop(rx);
    let payload_len = hdr.payload_len as usize;
    if frame_len != SVC_IPC_HDR_LEN + payload_len {
        return EINVAL;
    }
    let payload = if payload_len > 0 {
        let Some(data_va) = args.arg0.checked_add(SVC_IPC_HDR_LEN as u64) else {
            grants.record_unauthorized();
            return EFAULT;
        };
        let Some(bytes) = space.read_user(data_va, payload_len) else {
            grants.record_unauthorized();
            return EFAULT;
        };
        bytes
    } else {
        Vec::new()
    };
    match ch.submit_reply(hdr.req_id, hdr.status, payload) {
        Ok(()) => {
            grants.record_granted();
            0
        }
        Err(e) => e,
    }
}
