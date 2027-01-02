use cranos_runtime::home_mark::{Folder, Request, STEP_ASK, STEP_WATCH};
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::vfs_bridge::{OP_HOME_MARK, STATUS_ENOSYS};

use crate::storage_bridge;

pub(super) fn submit(request: Request) -> Result<RpcTicket, i16> {
    if !storage_bridge::marks_homes() {
        return Err(STATUS_ENOSYS);
    }
    let writes = request.step == STEP_WATCH;
    let message = VfsMessage {
        status: request.origin as i16,
        arg0: request.number,
        arg1: request.step,
        // The desktop asks again after `STATUS_EAGAIN`.
        aux0: (request.step == STEP_ASK) as u32,
        aux1: 0,
        payload: request.folder.path.into_bytes(),
    };
    storage_bridge::submit_message(&request.folder.vol, writes, OP_HOME_MARK, message)
}

pub(super) fn send(request: Request) {
    if let Ok(ticket) = submit(request) {
        storage_bridge::leave_rpc(ticket);
    }
}

pub(super) fn request(step: u32, number: u64, folder: &Folder) -> Request {
    Request {
        step,
        number,
        origin: 0,
        folder: folder.clone(),
    }
}
