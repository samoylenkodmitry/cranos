use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::ring3_services::RestartDecision;
use cranos_runtime::ring3_vmm::{
    RING3_VMM_NO_SPAWN_DEPTH, Ring3VmmStatusView, Ring3VmmSupervisor, build_ring3_vmm_service_elf,
    default_vmm_service_budget,
};
use cranos_runtime::worker::{EACCES, Workspace};

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, ServiceStepOutcome, WorkerConfig};
use crate::{cpu, process, sandbox, smp};

static NEXT_VMM_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_VMM_REQ_ID: AtomicU64 = AtomicU64::new(1);
static VMM_PERSISTENT_ACTIVE: AtomicBool = AtomicBool::new(false);

pub(super) struct RunningVmmService {
    pub(super) instance_id: u64,
    pub(super) cr3: u64,
    pub(super) proc: HeadlessProcess,
    pub(super) workspace: Workspace,
}

pub(super) struct VmmServiceSlot {
    elf: Option<Vec<u8>>,
    pub(super) persistent: bool,
    running: Option<RunningVmmService>,
    sup: Ring3VmmSupervisor,
    pub(super) req_scratch: Vec<u8>,
}

impl VmmServiceSlot {
    const fn new() -> Self {
        Self {
            elf: None,
            persistent: false,
            running: None,
            sup: Ring3VmmSupervisor::new(),
            req_scratch: Vec::new(),
        }
    }

    fn elf_bytes(&mut self) -> &[u8] {
        self.elf.get_or_insert_with(build_ring3_vmm_service_elf)
    }

    fn spawn_instance(&mut self, is_restart: bool) -> Result<RunningVmmService, String> {
        let budget = default_vmm_service_budget();
        let instance_id = NEXT_VMM_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: budget.memory_limit,
            stack_len: budget.stack_len,
            time_budget_ns: budget.timeout_ns,
            depth: RING3_VMM_NO_SPAWN_DEPTH,
        };
        // Empty GrantTable: the Ring-3 VMM has zero direct PCI/MMIO/DMA/IOMMU/VMCB authority.
        let grants = GrantTable::default();
        let channel = ServiceChannel::new(instance_id);
        let elf = self.elf_bytes().to_vec();
        let proc = HeadlessProcess::load_compact_service(
            &elf,
            cfg,
            grants,
            channel,
            budget.readonly_workspace,
        )?;
        let cr3 = proc.root_cr3();
        self.sup.on_started(instance_id, cr3, is_restart);
        Ok(RunningVmmService {
            instance_id,
            cr3,
            proc,
            workspace: Workspace::new(4, 64 * 1024),
        })
    }

    pub(super) fn ensure_persistent_started(&mut self) -> Result<(u64, u64), String> {
        self.persistent = true;
        if let Some(ref run) = self.running {
            VMM_PERSISTENT_ACTIVE.store(true, Ordering::Release);
            return Ok((run.instance_id, run.cr3));
        }
        let run = self.spawn_instance(false)?;
        let info = (run.instance_id, run.cr3);
        self.running = Some(run);
        VMM_PERSISTENT_ACTIVE.store(true, Ordering::Release);
        Ok(info)
    }

    pub(super) fn stop_persistent(&mut self) -> (usize, usize) {
        self.persistent = false;
        VMM_PERSISTENT_ACTIVE.store(false, Ordering::Release);
        let Some(run) = self.running.take() else {
            return (0, 0);
        };
        let out = run.proc.finish_driver_service(0, None, 0);
        self.sup
            .on_stopped(out.leaked_bytes, out.active_grants_after);
        (out.leaked_bytes, out.active_grants_after)
    }

    pub(super) fn status_view(&self) -> Ring3VmmStatusView {
        let budget = default_vmm_service_budget();
        let (vmm_cr3, bytes) = match self.running.as_ref() {
            Some(run) => (run.cr3, run.proc.bytes()),
            None => (self.sup.last_cr3, 0),
        };
        Ring3VmmStatusView {
            ring3_ready: ring3_ready(),
            persistent: self.persistent,
            state: self.sup.state,
            instance_id: self.sup.instance_id,
            kernel_cr3: process::current_root(),
            vmm_cr3,
            cpl_verified: self.sup.cpl_verified,
            memory_limit: budget.memory_limit,
            bytes,
            peak_bytes: self.sup.peak_bytes,
            ring3_allocated_bytes: process::allocated(),
            core_service_allocated_bytes: process::core_service_allocated(),
            requests_served: self.sup.requests_served,
            boot_params_calls: self.sup.boot_params_calls,
            virtio_calls: self.sup.virtio_calls,
            gva_walk_calls: self.sup.gva_walk_calls,
            window_transport_calls: self.sup.window_transport_calls,
            faults_trapped: self.sup.faults_trapped,
            timeouts_trapped: self.sup.timeouts_trapped,
            oversized_rejected: self.sup.oversized_rejected,
            unauthorized_denied: self.sup.unauthorized_denied,
            restarts_completed: self.sup.restarts_completed,
            last_fault_vector: self.sup.last_fault_vector,
            leaked_bytes_total: self.sup.leaked_bytes_total,
            active_grants_after: self.sup.active_grants_after_last_teardown,
            last_cpu_ns: self.sup.last_cpu_ns,
        }
    }

    pub(super) fn call_ring3(
        &mut self,
        payload: &[u8],
        timeout_override_ns: Option<u64>,
    ) -> Result<VmmCallSuccess, VmmCallError> {
        let budget = default_vmm_service_budget();
        if payload.len() > budget.max_request_bytes {
            self.sup.record_oversized_rejected();
            return Err(VmmCallError::Oversized);
        }
        if !ring3_ready() {
            return Err(VmmCallError::NotReady);
        }
        let op = payload.first().copied().unwrap_or(0);
        let persistent = self.persistent;
        let mut run = if persistent {
            match self.running.take() {
                Some(r) => r,
                None => self
                    .spawn_instance(false)
                    .map_err(|_| VmmCallError::SpawnFailed)?,
            }
        } else {
            self.spawn_instance(false)
                .map_err(|_| VmmCallError::SpawnFailed)?
        };

        let instance_id = run.instance_id;
        let cr3 = run.cr3;
        let req_id = NEXT_VMM_REQ_ID.fetch_add(1, Ordering::Relaxed);
        if run
            .proc
            .service_ipc_mut()
            .ok_or(VmmCallError::SpawnFailed)?
            .enqueue_request(req_id, payload.to_vec())
            .is_err()
        {
            let out = run.proc.finish_driver_service(-1, None, 0);
            self.sup
                .on_stopped(out.leaked_bytes, out.active_grants_after);
            return Err(VmmCallError::SpawnFailed);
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
            let outcome = run.proc.finish_driver_service(-1, Some(vec), rip);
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
                        VMM_PERSISTENT_ACTIVE.store(true, Ordering::Release);
                        restarted = true;
                    } else {
                        VMM_PERSISTENT_ACTIVE.store(false, Ordering::Release);
                    }
                } else {
                    self.sup.restarts_completed = self.sup.restarts_completed.saturating_add(1);
                    self.sup.on_stopped(0, outcome.active_grants_after);
                    restarted = true;
                }
            } else {
                VMM_PERSISTENT_ACTIVE.store(false, Ordering::Release);
            }
            return Err(VmmCallError::Faulted {
                vector: vec,
                rip,
                old_instance_id: instance_id,
                new_instance_id,
                new_cr3,
                restarted,
                leaked_bytes: outcome.leaked_bytes,
                active_grants_after: outcome.active_grants_after,
            });
        }

        let rep = completed_reply.expect("vmm service loop exits only on reply or fault");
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
        self.sup.on_request_ok(op, cpl, cpu_ns, peak_bytes);
        if rep.status == EACCES as i32 {
            self.sup.record_unauthorized_denied();
        }
        Ok(VmmCallSuccess {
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

pub(super) struct VmmCallSuccess {
    pub(super) instance_id: u64,
    pub(super) cr3: u64,
    pub(super) status: i32,
    pub(super) payload: Vec<u8>,
    pub(super) cpl: u16,
    pub(super) leaked_bytes: usize,
    pub(super) active_grants_after: usize,
}

pub(super) enum VmmCallError {
    NotReady,
    Oversized,
    SpawnFailed,
    Faulted {
        vector: u64,
        rip: u64,
        old_instance_id: u64,
        new_instance_id: u64,
        new_cr3: u64,
        restarted: bool,
        leaked_bytes: usize,
        active_grants_after: usize,
    },
}

pub(super) static VMM_SVC: SpinMutex<VmmServiceSlot> = SpinMutex::new(VmmServiceSlot::new());

#[inline]
pub(super) fn ring3_ready() -> bool {
    smp::lapic_timer_ready() && sandbox::process_ready() && smp::current_physical_slot() == 0
}

#[inline]
pub(super) fn is_persistent_ready_on_bsp() -> bool {
    VMM_PERSISTENT_ACTIVE.load(Ordering::Acquire) && ring3_ready()
}
