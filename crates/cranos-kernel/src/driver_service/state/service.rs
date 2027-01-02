use alloc::{collections::VecDeque, string::String, vec::Vec};

use cranos_runtime::driver_sdk::DriverManifest;
use cranos_runtime::driver_service::{
    MAX_SERVICE_RESTARTS, SVC_MAX_COMPLETED_REPLIES, ServiceChannel, ServiceReply,
    ServiceRestartPolicy,
};
use cranos_runtime::worker::Workspace;

use crate::driver_host::UsbInterfaceQuiesceGuard;
use crate::worker::HeadlessProcess;

use super::types::ServiceTeardownSnapshot;

pub(in crate::driver_service) struct RunningService {
    pub(in crate::driver_service) instance_id: u64,
    pub(in crate::driver_service) proc: HeadlessProcess,
    pub(in crate::driver_service) workspace: Workspace,
    pub(in crate::driver_service) usb_quiesce: UsbInterfaceQuiesceGuard,
    pub(in crate::driver_service) pinned_usb: Vec<(u64, u8)>,
    pub(in crate::driver_service) idle_yielded: bool,
    pub(in crate::driver_service) last_step_ns: u64,
    pub(in crate::driver_service) startup_slices: u32,
}

pub(in crate::driver_service) struct ManagedService {
    pub(in crate::driver_service) name: String,
    pub(in crate::driver_service) revision: u32,
    pub(in crate::driver_service) elf_sha256: [u8; 32],
    pub(in crate::driver_service) args: Vec<String>,
    pub(in crate::driver_service) policy: ServiceRestartPolicy,
    pub(in crate::driver_service) running: Option<RunningService>,
    pub(in crate::driver_service) last_instance_id: u64,
    pub(in crate::driver_service) total_requests_handled: u64,
    pub(in crate::driver_service) last_error: Option<String>,
    pub(in crate::driver_service) last_teardown: ServiceTeardownSnapshot,
    pub(in crate::driver_service) archived_replies: VecDeque<ServiceReply>,
    pub(in crate::driver_service) watchdog_ns: u64,
    pub(in crate::driver_service) auto_rollback: bool,
    pub(in crate::driver_service) in_flight_started: Option<(u64, u64)>,
}

impl ManagedService {
    pub(in crate::driver_service) fn new(manifest: &DriverManifest, args: Vec<String>) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            args,
            policy: ServiceRestartPolicy::new(MAX_SERVICE_RESTARTS),
            running: None,
            last_instance_id: 0,
            total_requests_handled: 0,
            last_error: None,
            last_teardown: ServiceTeardownSnapshot::default(),
            archived_replies: VecDeque::new(),
            watchdog_ns: 0,
            auto_rollback: false,
            in_flight_started: None,
        }
    }

    fn push_archived_reply(&mut self, reply: ServiceReply) {
        while self.archived_replies.len() >= SVC_MAX_COMPLETED_REPLIES {
            let _ = self.archived_replies.pop_front();
        }
        self.archived_replies.push_back(reply);
    }

    pub(in crate::driver_service) fn find_reply(&self, req_id: u64) -> Option<&ServiceReply> {
        if let Some(ref run) = self.running
            && let Some(ch) = run.proc.service_ipc()
            && let Some(rep) = ch.peek_reply(req_id)
        {
            return Some(rep);
        }
        self.archived_replies
            .iter()
            .rev()
            .find(|r| r.req_id == req_id)
    }

    pub(in crate::driver_service) fn is_req_pending(&self, req_id: u64) -> bool {
        self.running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .is_some_and(|ch| ch.is_pending(req_id))
    }

    pub(in crate::driver_service) fn current_requests_handled(&self) -> u64 {
        let live = self
            .running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .map_or(0, ServiceChannel::requests_handled);
        self.total_requests_handled.saturating_add(live)
    }

    // Unconditionally aborts IPC callers, revokes every capability grant, tears down
    // PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page before returning.
    pub(in crate::driver_service) fn teardown_running(
        &mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
        abort_reason: &str,
        scratch: &mut Vec<ServiceReply>,
    ) -> Option<ServiceTeardownSnapshot> {
        let mut run = self.running.take()?;
        let forced_mid_op = run
            .proc
            .service_ipc()
            .is_some_and(|ch| ch.in_flight_id().is_some());
        if let Some(ch) = run.proc.service_ipc_mut() {
            self.total_requests_handled = self
                .total_requests_handled
                .saturating_add(ch.requests_handled());
            scratch.clear();
            ch.abort_all_into(abort_reason, scratch);
            ch.drain_completed_into(scratch);
            for rep in scratch.drain(..) {
                self.push_archived_reply(rep);
            }
        }
        let effective_exit = if exit_code == 0 && fault_vector.is_none() && forced_mid_op {
            -1
        } else {
            exit_code
        };
        let outcome = run
            .proc
            .finish_driver_service(effective_exit, fault_vector, fault_rip);
        drop(run.usb_quiesce);
        let snap = ServiceTeardownSnapshot::from_outcome(&outcome);
        self.last_teardown = snap;
        Some(snap)
    }
}
