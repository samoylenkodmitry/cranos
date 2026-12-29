use cranos_runtime::cranos_abi::{UI_IPC_HEADER_LEN, UI_IPC_MAX_FRAME};
use cranos_runtime::service_ipc::{SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME};
use cranos_runtime::worker::{EACCES, EFAULT, EINVAL, ENOSPC};

use super::super::process::HeadlessProcess;

impl HeadlessProcess {
    pub(super) fn sys_drv_op(&mut self, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
        match self.driver_grants.as_mut() {
            Some(grants) => crate::driver_host::handle_syscall(
                grants,
                self.pci_binding.as_mut(),
                self.service_ipc.as_mut(),
                &mut self.yield_slice,
                &mut self.space,
                a0,
                a1,
                a2,
                a3,
            ),
            None => EACCES,
        }
    }

    pub(super) fn handle_service_ipc(
        &mut self,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> Option<i64> {
        let Ok(req_len) = usize::try_from(req_len) else {
            return Some(EINVAL);
        };
        if !(SERVICE_IPC_HEADER_LEN..=SERVICE_IPC_MAX_FRAME).contains(&req_len) {
            return Some(EINVAL);
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return Some(EINVAL);
        };
        if out_ptr == 0 || out_cap < SERVICE_IPC_HEADER_LEN {
            return Some(ENOSPC);
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(SERVICE_IPC_MAX_FRAME))
        {
            return Some(EFAULT);
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return Some(EFAULT);
        }
        let step = match crate::services::dispatch_ring3_ipc_step(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(step) => {
                self.trim_io_scratch();
                step
            }
            Err(err) => {
                self.trim_io_scratch();
                return Some(err.as_errno());
            }
        };
        match step {
            crate::services::Ring3IpcStep::Reply(reply) => {
                if reply.len() > out_cap {
                    return Some(ENOSPC);
                }
                if !self.space.write_user(out_ptr, &reply) {
                    return Some(EFAULT);
                }
                Some(reply.len() as i64)
            }
            crate::services::Ring3IpcStep::PendingTls(auth) => {
                self.pending_tls = Some((auth, out_ptr, out_cap));
                self.yield_slice = true;
                None
            }
        }
    }

    pub(super) fn handle_ui_ipc(
        &mut self,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> i64 {
        let Ok(req_len) = usize::try_from(req_len) else {
            return EINVAL;
        };
        if !(UI_IPC_HEADER_LEN..=UI_IPC_MAX_FRAME).contains(&req_len) {
            return EINVAL;
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return EINVAL;
        };
        if out_ptr == 0 || out_cap < UI_IPC_HEADER_LEN {
            return ENOSPC;
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(UI_IPC_MAX_FRAME))
        {
            return EFAULT;
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return EFAULT;
        }
        let reply = match crate::ring3_ui_host::dispatch_ring3_ui_ipc(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(reply) => {
                self.trim_io_scratch();
                reply
            }
            Err(errno) => {
                self.trim_io_scratch();
                return errno;
            }
        };
        if reply.len() > out_cap {
            return ENOSPC;
        }
        if !self.space.write_user(out_ptr, &reply) {
            return EFAULT;
        }
        reply.len() as i64
    }
}
