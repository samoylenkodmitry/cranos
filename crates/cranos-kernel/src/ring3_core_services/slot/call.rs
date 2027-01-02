use core::sync::atomic::Ordering;

use cranos_runtime::ring3_services::{CoreRing3ServiceKind, RestartDecision};
use cranos_runtime::worker::EACCES;

use crate::cpu;
use crate::worker::ServiceStepOutcome;

use super::globals::{GPU_SUBMITTER, NEXT_SVC_REQ_ID, ring3_ready};
use super::types::{RunningCoreService, ServiceCallError, ServiceCallSuccess, ServiceSlot};

impl ServiceSlot {
    fn handle_call_fault(
        &mut self,
        run: RunningCoreService,
        persistent: bool,
        vec: u64,
        rip: u64,
    ) -> ServiceCallError {
        let instance_id = run.instance_id;
        let outcome = run.proc.finish_driver_service(-1, Some(vec), rip);
        let gpu_chunks_revoked = if self.kind == CoreRing3ServiceKind::Qwen {
            GPU_SUBMITTER.lock().revoke_owner_instance(instance_id)
        } else {
            0
        };
        let decision = self.sup.on_fault(
            cpu::now_nanos(),
            vec,
            rip,
            outcome.leaked_bytes,
            outcome.active_grants_after,
        );
        let mut restarted = false;
        let mut new_instance_id = instance_id;
        let mut new_cr3 = 0u64;
        if matches!(decision, RestartDecision::ScheduleRestart { .. }) {
            if persistent {
                if let Ok(fresh) = self.spawn_instance(true) {
                    new_instance_id = fresh.instance_id;
                    new_cr3 = fresh.cr3;
                    self.running = Some(fresh);
                    restarted = true;
                }
            } else {
                self.sup.restarts_completed = self.sup.restarts_completed.saturating_add(1);
                self.sup.on_stopped(0, outcome.active_grants_after);
                restarted = true;
            }
        }
        ServiceCallError::Faulted {
            vector: vec,
            rip,
            old_instance_id: instance_id,
            new_instance_id,
            new_cr3,
            restarted,
            leaked_bytes: outcome.leaked_bytes,
            active_grants_after: outcome.active_grants_after,
            gpu_chunks_revoked,
        }
    }

    pub(in crate::ring3_core_services) fn call_ring3(
        &mut self,
        payload: &[u8],
        timeout_override_ns: Option<u64>,
    ) -> Result<ServiceCallSuccess, ServiceCallError> {
        let budget = self.kind.default_budget();
        if payload.len() > budget.max_request_bytes {
            self.sup.record_oversized_rejected();
            return Err(ServiceCallError::Oversized);
        }
        if !ring3_ready() {
            return Err(ServiceCallError::NotReady);
        }
        let persistent = self.persistent;
        let mut run = if persistent {
            match self.running.take() {
                Some(r) => r,
                None => self
                    .spawn_instance(false)
                    .map_err(|_| ServiceCallError::SpawnFailed)?,
            }
        } else {
            self.spawn_instance(false)
                .map_err(|_| ServiceCallError::SpawnFailed)?
        };

        let instance_id = run.instance_id;
        let cr3 = run.cr3;
        let req_id = NEXT_SVC_REQ_ID.fetch_add(1, Ordering::Relaxed);
        if run
            .proc
            .service_ipc_mut()
            .ok_or(ServiceCallError::SpawnFailed)?
            .enqueue_request(req_id, payload.to_vec())
            .is_err()
        {
            let out = run.proc.finish_driver_service(-1, None, 0);
            self.sup
                .on_stopped(out.leaked_bytes, out.active_grants_after);
            return Err(ServiceCallError::SpawnFailed);
        }

        let timeout_ns = timeout_override_ns.unwrap_or(budget.timeout_ns);
        let start_ns = cpu::now_nanos();
        let mut fault: Option<(u64, u64)> = None;
        let mut completed_reply = None;

        loop {
            match run
                .proc
                .step_service_slice(&mut run.workspace, budget.slice_ms)
            {
                Ok(ServiceStepOutcome::IdleYielded | ServiceStepOutcome::Running) => {
                    if let Some(ch) = run.proc.service_ipc()
                        && let Some(rep) = ch.peek_reply(req_id)
                    {
                        completed_reply = Some(rep.clone());
                        break;
                    }
                    if cpu::now_nanos().saturating_sub(start_ns) >= timeout_ns {
                        fault = Some((0x40, 0));
                        break;
                    }
                }
                Ok(ServiceStepOutcome::Exited {
                    fault_vector,
                    fault_rip,
                    ..
                }) => {
                    fault = Some((fault_vector.unwrap_or(0xFF), fault_rip));
                    break;
                }
                Err(_) => {
                    fault = Some((0xFF, 0));
                    break;
                }
            }
        }

        if let Some((vec, rip)) = fault {
            return Err(self.handle_call_fault(run, persistent, vec, rip));
        }

        let rep = completed_reply.expect("service loop exits only on reply or fault");
        let cpl = if rep.payload.len() >= 2 {
            u16::from_le_bytes([rep.payload[0], rep.payload[1]])
        } else {
            0
        };
        let cpu_ns = run.proc.cpu_ns();
        let peak_bytes = run.proc.bytes();
        let (leaked_bytes, active_grants_after) = if persistent {
            self.running = Some(run);
            (0, 0)
        } else {
            let out = run.proc.finish_driver_service(0, None, 0);
            self.sup
                .on_stopped(out.leaked_bytes, out.active_grants_after);
            (out.leaked_bytes, out.active_grants_after)
        };
        self.sup.on_request_ok(cpl, cpu_ns, peak_bytes);
        if rep.status == EACCES as i32 {
            self.sup.record_unauthorized_denied();
        }
        Ok(ServiceCallSuccess {
            instance_id,
            cr3,
            status: rep.status,
            payload: rep.payload,
            cpl,
            leaked_bytes,
            active_grants_after,
        })
    }
}
