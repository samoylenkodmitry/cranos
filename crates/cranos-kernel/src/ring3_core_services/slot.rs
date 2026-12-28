use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::ring3_services::{
    ChunkedGpuSubmitter, CoreRing3ServiceKind, CoreServiceRestartSupervisor, CoreServiceStatusView,
    GpuChunkPolicy, RING3_CORE_NO_SPAWN_DEPTH, RestartDecision, build_ring3_http_service_elf,
    build_ring3_qwen_service_elf, build_ring3_xapian_service_elf,
};
use cranos_runtime::worker::{EACCES, Workspace};

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, ServiceStepOutcome, WorkerConfig};
use crate::{cpu, sandbox, smp};

pub(super) const FAULT_TIMEOUT_PROBE_NS: u64 = 50_000_000;

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SVC_REQ_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static NEXT_GPU_JOB_ID: AtomicU64 = AtomicU64::new(1);

struct RunningCoreService {
    instance_id: u64,
    cr3: u64,
    proc: HeadlessProcess,
    workspace: Workspace,
}

pub(super) struct ServiceSlot {
    kind: CoreRing3ServiceKind,
    elf: Option<Vec<u8>>,
    pub(super) persistent: bool,
    running: Option<RunningCoreService>,
    pub(super) sup: CoreServiceRestartSupervisor,
    pub(super) req_scratch: Vec<u8>,
}

impl ServiceSlot {
    const fn new(kind: CoreRing3ServiceKind, persistent_by_default: bool) -> Self {
        Self {
            kind,
            elf: None,
            persistent: persistent_by_default,
            running: None,
            sup: CoreServiceRestartSupervisor::new(kind),
            req_scratch: Vec::new(),
        }
    }

    fn elf_bytes(&mut self) -> &[u8] {
        let kind = self.kind;
        self.elf.get_or_insert_with(|| match kind {
            CoreRing3ServiceKind::Http => build_ring3_http_service_elf(),
            CoreRing3ServiceKind::Xapian => build_ring3_xapian_service_elf(),
            CoreRing3ServiceKind::Qwen => build_ring3_qwen_service_elf(),
        })
    }

    fn spawn_instance(&mut self, is_restart: bool) -> Result<RunningCoreService, String> {
        let budget = self.kind.default_budget();
        let instance_id = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: budget.memory_limit,
            stack_len: budget.stack_len,
            time_budget_ns: budget.timeout_ns,
            depth: RING3_CORE_NO_SPAWN_DEPTH,
        };
        // Empty GrantTable: core services have zero direct PCI/USB/DMA/MMIO authority.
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
        Ok(RunningCoreService {
            instance_id,
            cr3,
            proc,
            workspace: Workspace::new(4, 64 * 1024),
        })
    }

    pub(super) fn ensure_persistent_started(&mut self) -> Result<(u64, u64), String> {
        self.persistent = true;
        if let Some(ref run) = self.running {
            return Ok((run.instance_id, run.cr3));
        }
        let run = self.spawn_instance(false)?;
        let info = (run.instance_id, run.cr3);
        self.running = Some(run);
        Ok(info)
    }

    pub(super) fn stop_persistent(&mut self) -> (usize, usize) {
        self.persistent = false;
        let Some(run) = self.running.take() else {
            return (0, 0);
        };
        let old_id = run.instance_id;
        let out = run.proc.finish_driver_service(0, None, 0);
        if self.kind == CoreRing3ServiceKind::Qwen {
            let _ = GPU_SUBMITTER.lock().revoke_owner_instance(old_id);
        }
        self.sup
            .on_stopped(out.leaked_bytes, out.active_grants_after);
        (out.leaked_bytes, out.active_grants_after)
    }

    pub(super) fn status_view(&self) -> CoreServiceStatusView {
        let budget = self.kind.default_budget();
        let (cr3, bytes) = match self.running.as_ref() {
            Some(run) => (run.cr3, run.proc.bytes()),
            None => (self.sup.last_cr3, 0),
        };
        CoreServiceStatusView {
            kind: self.kind,
            state: self.sup.state,
            persistent: self.persistent,
            instance_id: self.sup.instance_id,
            cr3,
            cpl_verified: self.sup.cpl_verified,
            memory_limit: budget.memory_limit,
            bytes,
            peak_bytes: self.sup.peak_bytes,
            requests_served: self.sup.requests_served,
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
            return Err(ServiceCallError::Faulted {
                vector: vec,
                rip,
                old_instance_id: instance_id,
                new_instance_id,
                new_cr3,
                restarted,
                leaked_bytes: outcome.leaked_bytes,
                active_grants_after: outcome.active_grants_after,
                gpu_chunks_revoked,
            });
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

pub(super) struct ServiceCallSuccess {
    pub(super) instance_id: u64,
    pub(super) cr3: u64,
    pub(super) status: i32,
    pub(super) payload: Vec<u8>,
    pub(super) cpl: u16,
    pub(super) leaked_bytes: usize,
    pub(super) active_grants_after: usize,
}

pub(super) enum ServiceCallError {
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
        gpu_chunks_revoked: u32,
    },
}

// HTTP parser stays persistent by default so steady-state HTTP traffic incurs 0 page allocations.
pub(super) static HTTP_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Http, true));
pub(super) static XAPIAN_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Xapian, false));
pub(super) static QWEN_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Qwen, false));
pub(super) static GPU_SUBMITTER: SpinMutex<ChunkedGpuSubmitter> =
    SpinMutex::new(ChunkedGpuSubmitter::new(GpuChunkPolicy {
        max_work_units_per_chunk: 8,
        max_chunk_deadline_us: 8_000,
        max_total_work_units: 4096,
        max_inflight_chunks: 1,
        interactive_yield_every_chunk: true,
    }));

#[inline]
pub(crate) fn ring3_ready() -> bool {
    smp::lapic_timer_ready() && sandbox::process_ready()
}
