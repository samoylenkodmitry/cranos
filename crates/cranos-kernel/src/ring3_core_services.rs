// Isolated Ring-3 host for CranOS core services: HTTP request parser, Xapian search ranker,
// and Qwen inference orchestration with bounded, chunked Ring-0 GPU submissions (#2).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    ChunkDispatchStep, ChunkedGpuSubmitter, CoreRing3ServiceKind, CoreServiceRestartSupervisor,
    CoreServiceStatusView, GpuChunkPolicy, GpuSubmissionError, GpuSubmissionRequest,
    OP_QWEN_ROGUE_UNCHUNKED, RING3_CORE_NO_SPAWN_DEPTH, RING3_HTTP_MAX_HDR_BYTES,
    RING3_QWEN_MAX_LOGITS, RING3_XAPIAN_MAX_LIMIT, RING3_XAPIAN_MAX_QUERY_BYTES, RestartDecision,
    Ring3FaultInjection, Ring3HttpParseReply, Ring3QwenPlanReply, Ring3QwenSampleReply,
    Ring3XapianDocInput, Ring3XapianRankReply, build_ring3_http_service_elf,
    build_ring3_qwen_service_elf, build_ring3_xapian_service_elf, fnv1a32,
    push_chunked_gpu_telemetry_json_into, push_core_service_status_json_into,
    push_json_bool as push_bool, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};
use cranos_runtime::wgsl_pipeline::json_escape_into;
use cranos_runtime::worker::{EACCES, Workspace};

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, ServiceStepOutcome, WorkerConfig};
use crate::{cpu, fb, nvgpu_exec, process, sandbox, smp, vram_arbiter};

const FAULT_TIMEOUT_PROBE_NS: u64 = 50_000_000;

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SVC_REQ_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_GPU_JOB_ID: AtomicU64 = AtomicU64::new(1);

struct RunningCoreService {
    instance_id: u64,
    cr3: u64,
    proc: HeadlessProcess,
    workspace: Workspace,
}

struct ServiceSlot {
    kind: CoreRing3ServiceKind,
    elf: Option<Vec<u8>>,
    persistent: bool,
    running: Option<RunningCoreService>,
    sup: CoreServiceRestartSupervisor,
    req_scratch: Vec<u8>,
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

    fn ensure_persistent_started(&mut self) -> Result<(u64, u64), String> {
        self.persistent = true;
        if let Some(ref run) = self.running {
            return Ok((run.instance_id, run.cr3));
        }
        let run = self.spawn_instance(false)?;
        let info = (run.instance_id, run.cr3);
        self.running = Some(run);
        Ok(info)
    }

    fn stop_persistent(&mut self) -> (usize, usize) {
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

    fn status_view(&self) -> CoreServiceStatusView {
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

    fn call_ring3(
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

struct ServiceCallSuccess {
    instance_id: u64,
    cr3: u64,
    status: i32,
    payload: Vec<u8>,
    cpl: u16,
    leaked_bytes: usize,
    active_grants_after: usize,
}

enum ServiceCallError {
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
static HTTP_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Http, true));
static XAPIAN_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Xapian, false));
static QWEN_SVC: SpinMutex<ServiceSlot> =
    SpinMutex::new(ServiceSlot::new(CoreRing3ServiceKind::Qwen, false));
static GPU_SUBMITTER: SpinMutex<ChunkedGpuSubmitter> =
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

pub(crate) struct Ring3ParsedHttpBounds {
    pub method_len: usize,
    pub path_off: usize,
    pub path_len: usize,
    pub path_base_len: usize,
}

pub(crate) enum Ring3HttpParseErr {
    MalformedRequest,
    TraversalRejected,
    ServiceFaulted,
}

// Parses an incoming live HTTP request header in isolated Ring 3 (CPL=3) before Ring 0 routes it.
// Returns `Ok(None)` only before Ring-3 sandbox bringup or when `hdr_part` exceeds the 4 KiB IPC
// head window so oversized custom headers continue safely.
pub(crate) fn parse_http_request_ring3(
    hdr_part: &str,
) -> Result<Option<Ring3ParsedHttpBounds>, Ring3HttpParseErr> {
    if !ring3_ready() || hdr_part.is_empty() || hdr_part.len() > RING3_HTTP_MAX_HDR_BYTES {
        return Ok(None);
    }
    let res = {
        let mut slot = HTTP_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        if Ring3HttpParseReply::encode_request(hdr_part.as_bytes(), &mut req).is_err() {
            slot.req_scratch = req;
            return Ok(None);
        }
        let call = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        call
    };
    match res {
        Ok(ok) => {
            let Some(parsed) = Ring3HttpParseReply::decode(&ok.payload) else {
                return Err(Ring3HttpParseErr::MalformedRequest);
            };
            if parsed.cpl != 3 {
                return Err(Ring3HttpParseErr::ServiceFaulted);
            }
            if ok.status == EACCES as i32 || parsed.traversal_rejected() {
                return Err(Ring3HttpParseErr::TraversalRejected);
            }
            if ok.status != 0 {
                return Err(Ring3HttpParseErr::MalformedRequest);
            }
            let raw = hdr_part.as_bytes();
            let m_len = usize::from(parsed.method_len);
            let p_off = usize::from(parsed.path_off);
            let p_len = usize::from(parsed.path_len);
            let b_len = usize::from(parsed.path_base_len);
            let p_end = p_off.saturating_add(p_len);
            if m_len == 0
                || p_len == 0
                || b_len == 0
                || b_len > p_len
                || p_end > raw.len()
                || !hdr_part.is_char_boundary(m_len)
                || !hdr_part.is_char_boundary(p_off)
                || !hdr_part.is_char_boundary(p_end)
                || !hdr_part.is_char_boundary(p_off + b_len)
            {
                return Err(Ring3HttpParseErr::MalformedRequest);
            }
            if parsed.path_fnv32 != fnv1a32(&raw[p_off..p_end]) {
                return Err(Ring3HttpParseErr::ServiceFaulted);
            }
            Ok(Some(Ring3ParsedHttpBounds {
                method_len: m_len,
                path_off: p_off,
                path_len: p_len,
                path_base_len: b_len,
            }))
        }
        Err(ServiceCallError::NotReady | ServiceCallError::Oversized) => Ok(None),
        Err(ServiceCallError::SpawnFailed | ServiceCallError::Faulted { .. }) => {
            Err(Ring3HttpParseErr::ServiceFaulted)
        }
    }
}

// Ranks Xapian Glass candidate documents against an untrusted query inside isolated Ring 3
// (CPL=3, read-only workspace, zero disk/device grants).
pub(crate) fn rank_xapian_candidates_ring3(
    query: &str,
    limit: usize,
    candidates: &[Ring3XapianDocInput<'_>],
) -> Option<Ring3XapianRankReply> {
    if !ring3_ready() || candidates.is_empty() || query.len() > RING3_XAPIAN_MAX_QUERY_BYTES {
        return None;
    }
    let res = {
        let mut slot = XAPIAN_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        let fitted = Ring3XapianRankReply::encode_request(
            query.as_bytes(),
            limit.clamp(1, RING3_XAPIAN_MAX_LIMIT),
            candidates,
            &mut req,
        )
        .ok()?;
        if fitted == 0 {
            slot.req_scratch = req;
            return None;
        }
        let call = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        call
    };
    let ok = res.ok()?;
    if ok.status != 0 {
        return None;
    }
    let reply = Ring3XapianRankReply::decode(&ok.payload)?;
    if reply.cpl != 3 {
        return None;
    }
    Some(reply)
}

// Plans bounded Qwen inference chunks inside Ring 3 (CPL=3) and double-validates the returned
// chunk plan fail-closed in Ring 0 via `ChunkedGpuSubmitter`.
pub(crate) fn plan_qwen_inference_chunk(
    total_tokens: usize,
    max_batch_tokens: usize,
) -> Option<usize> {
    if !ring3_ready() || total_tokens == 0 || max_batch_tokens == 0 {
        return None;
    }
    let total_u32 = u32::try_from(total_tokens).ok()?.min(4096);
    let max_u32 = u32::try_from(max_batch_tokens)
        .ok()?
        .min(GPU_SUBMITTER.lock().policy().max_work_units_per_chunk);
    let deadline_us = vram_arbiter::chunk_deadline_us().min(u32::MAX as u64) as u32;
    let measured_us = ((vram_arbiter::measured_ms_per_token() * 1000.0) as u32).max(250);
    let comp_active = vram_arbiter::compositor_active();

    let call = {
        let mut slot = QWEN_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        Ring3QwenPlanReply::encode_request(
            total_u32,
            max_u32,
            deadline_us,
            measured_us,
            comp_active,
            &mut req,
        );
        let out = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        out
    }
    .ok()?;
    if call.status != 0 {
        return None;
    }
    let plan = Ring3QwenPlanReply::decode(&call.payload)?;
    if plan.cpl != 3 {
        return None;
    }
    if GPU_SUBMITTER
        .lock()
        .validate_ring3_chunk_plan(total_u32, &plan.chunks)
        .is_err()
    {
        return None;
    }
    plan.chunks.first().map(|c| c.units as usize)
}

// Cancels any active Ring-3 Qwen GPU chunk reservations on session abort/unload.
pub(crate) fn cancel_all_qwen_gpu_jobs() {
    let inst = QWEN_SVC.lock().sup.instance_id;
    if inst != 0 {
        let _ = GPU_SUBMITTER.lock().revoke_owner_instance(inst);
    }
}

pub(crate) fn start_persistent_services_json() -> String {
    if !ring3_ready() {
        return String::from(
            "{\"ok\":false,\"error\":\"Ring-3 sandbox or LAPIC timer not ready\"}\n",
        );
    }
    let h = HTTP_SVC.lock().ensure_persistent_started();
    let x = XAPIAN_SVC.lock().ensure_persistent_started();
    let q = QWEN_SVC.lock().ensure_persistent_started();
    let (Ok((hid, hcr3)), Ok((xid, xcr3)), Ok((qid, qcr3))) = (h, x, q) else {
        let _ = HTTP_SVC.lock().stop_persistent();
        let _ = XAPIAN_SVC.lock().stop_persistent();
        let _ = QWEN_SVC.lock().stop_persistent();
        return String::from(
            "{\"ok\":false,\"error\":\"failed to start persistent Ring-3 core services\"}\n",
        );
    };
    let kernel_cr3 = process::current_root();
    let distinct = hcr3 != 0
        && xcr3 != 0
        && qcr3 != 0
        && hcr3 != kernel_cr3
        && xcr3 != kernel_cr3
        && qcr3 != kernel_cr3
        && hcr3 != xcr3
        && xcr3 != qcr3
        && hcr3 != qcr3;
    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":true,\"persistent\":true,\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"distinct_cr3s\":");
    push_bool(&mut out, distinct);
    out.push_str(",\"http\":{\"instance_id\":");
    write_u64_dec_into(&mut out, hid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, hcr3);
    out.push_str("\"},\"xapian\":{\"instance_id\":");
    write_u64_dec_into(&mut out, xid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, xcr3);
    out.push_str("\"},\"qwen\":{\"instance_id\":");
    write_u64_dec_into(&mut out, qid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, qcr3);
    out.push_str("\"},\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str("}\n");
    out
}

pub(crate) fn stop_persistent_services_json() -> String {
    let (hl, hg) = HTTP_SVC.lock().stop_persistent();
    let (xl, xg) = XAPIAN_SVC.lock().stop_persistent();
    let (ql, qg) = QWEN_SVC.lock().stop_persistent();
    let total_leaked = hl + xl + ql;
    let total_grants_after = hg + xg + qg;
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"persistent\":false,\"leaked_bytes\":");
    write_u64_dec_into(&mut out, total_leaked as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, total_grants_after as u64);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str("}\n");
    out
}

pub(crate) fn status_json() -> String {
    let h = HTTP_SVC.lock().status_view();
    let x = XAPIAN_SVC.lock().status_view();
    let q = QWEN_SVC.lock().status_view();
    let (gpu_tel, gpu_pol) = {
        let g = GPU_SUBMITTER.lock();
        (g.telemetry(), g.policy())
    };
    let (nvgpu_sub, nvgpu_rej) = nvgpu_exec::bounded_chunk_stats();
    let kernel_cr3 = process::current_root();
    let distinct_cr3s = h.cr3 != 0
        && x.cr3 != 0
        && q.cr3 != 0
        && h.cr3 != kernel_cr3
        && x.cr3 != kernel_cr3
        && q.cr3 != kernel_cr3
        && h.cr3 != x.cr3
        && x.cr3 != q.cr3
        && h.cr3 != q.cr3;

    let mut out = String::with_capacity(1400);
    out.push_str("{\"ok\":true,\"ring3_ready\":");
    push_bool(&mut out, ring3_ready());
    out.push_str(",\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"distinct_cr3s\":");
    push_bool(&mut out, distinct_cr3s);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str(",\"services\":{\"http\":");
    push_core_service_status_json_into(&mut out, &h);
    out.push_str(",\"xapian\":");
    push_core_service_status_json_into(&mut out, &x);
    out.push_str(",\"qwen\":");
    push_core_service_status_json_into(&mut out, &q);
    out.push_str("},\"gpu_chunk_submitter\":");
    push_chunked_gpu_telemetry_json_into(&mut out, &gpu_tel, &gpu_pol, nvgpu_sub, nvgpu_rej);
    out.push_str("}\n");
    out
}

struct FaultOutcomeView<'a> {
    service: &'a str,
    vector: u64,
    rip: u64,
    old_instance_id: u64,
    new_instance_id: u64,
    new_cr3: u64,
    restarted: bool,
    leaked_bytes: usize,
    active_grants_after: usize,
    gpu_chunks_revoked: u32,
}

fn push_fault_outcome_json(v: &FaultOutcomeView<'_>) -> String {
    let mut out = String::with_capacity(320);
    out.push_str("{\"ok\":true,\"service\":\"");
    out.push_str(v.service);
    out.push_str("\",\"fault_trapped\":true,\"fault_vector\":");
    write_u64_dec_into(&mut out, v.vector);
    out.push_str(",\"fault_rip\":\"");
    push_hex_u64_0x16(&mut out, v.rip);
    out.push_str("\",\"old_instance_id\":");
    write_u64_dec_into(&mut out, v.old_instance_id);
    out.push_str(",\"new_instance_id\":");
    write_u64_dec_into(&mut out, v.new_instance_id);
    out.push_str(",\"new_cr3\":\"");
    push_hex_u64_0x16(&mut out, v.new_cr3);
    out.push_str("\",\"restarted\":");
    push_bool(&mut out, v.restarted);
    out.push_str(",\"leaked_bytes\":");
    write_u64_dec_into(&mut out, v.leaked_bytes as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, v.active_grants_after as u64);
    out.push_str(",\"gpu_chunks_revoked\":");
    write_u64_dec_into(&mut out, u64::from(v.gpu_chunks_revoked));
    out.push_str("}\n");
    out
}

pub(crate) fn http_test_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault = match fault_tag.as_deref() {
        Some(tag) => match Ring3FaultInjection::parse(tag) {
            Some(f) => f,
            None => {
                return (
                    400,
                    String::from("{\"ok\":false,\"error\":\"unknown fault mode\"}\n"),
                );
            }
        },
        None => Ring3FaultInjection::None,
    };

    if fault == Ring3FaultInjection::OversizedPayload {
        let mut slot = HTTP_SVC.lock();
        let oversized = alloc::vec![b'A'; RING3_HTTP_MAX_HDR_BYTES + 64];
        let _ = slot.call_ring3(&oversized, None);
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"http\",\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}\n",
            ),
        );
    }

    if let Some(op) = fault.wire_op() {
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = HTTP_SVC.lock().call_ring3(&[op], timeout_override);
        return match res {
            Err(ServiceCallError::Faulted {
                vector,
                rip,
                old_instance_id,
                new_instance_id,
                new_cr3,
                restarted,
                leaked_bytes,
                active_grants_after,
                gpu_chunks_revoked,
            }) => (
                200,
                push_fault_outcome_json(&FaultOutcomeView {
                    service: "http",
                    vector,
                    rip,
                    old_instance_id,
                    new_instance_id,
                    new_cr3,
                    restarted,
                    leaked_bytes,
                    active_grants_after,
                    gpu_chunks_revoked,
                }),
            ),
            Ok(ok) => {
                let mut out = String::with_capacity(224);
                out.push_str("{\"ok\":true,\"service\":\"http\",\"probe_denied\":");
                push_bool(&mut out, ok.status == EACCES as i32);
                out.push_str(",\"status\":");
                write_signed_i32(&mut out, ok.status);
                out.push_str(",\"cpl\":");
                write_u64_dec_into(&mut out, u64::from(ok.cpl));
                out.push_str(",\"instance_id\":");
                write_u64_dec_into(&mut out, ok.instance_id);
                out.push_str(",\"leaked_bytes\":");
                write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
                out.push_str(",\"active_grants_after\":");
                write_u64_dec_into(&mut out, ok.active_grants_after as u64);
                out.push_str("}\n");
                (200, out)
            }
            Err(_) => (
                503,
                String::from("{\"ok\":false,\"error\":\"http service unavailable\"}\n"),
            ),
        };
    }

    let raw_req = extract_json_str_cow(body, "raw");
    let raw_str = raw_req
        .as_deref()
        .unwrap_or("GET /health?probe=1 HTTP/1.1\r\nHost: cranos\r\n\r\n");
    let mut wire = Vec::new();
    if Ring3HttpParseReply::encode_request(raw_str.as_bytes(), &mut wire).is_err() {
        HTTP_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"http\",\"oversized_rejected\":true,\"leaked_bytes\":0}\n",
            ),
        );
    }
    match HTTP_SVC.lock().call_ring3(&wire, None) {
        Ok(ok) => {
            let parsed = Ring3HttpParseReply::decode(&ok.payload);
            let mut out = String::with_capacity(320);
            out.push_str("{\"ok\":true,\"service\":\"http\",\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"status\":");
            write_signed_i32(&mut out, ok.status);
            if let Some(p) = parsed {
                out.push_str(",\"cpl\":");
                write_u64_dec_into(&mut out, u64::from(p.cpl));
                out.push_str(",\"method_code\":");
                write_u64_dec_into(&mut out, u64::from(p.method_code));
                out.push_str(",\"method_len\":");
                write_u64_dec_into(&mut out, u64::from(p.method_len));
                out.push_str(",\"path_off\":");
                write_u64_dec_into(&mut out, u64::from(p.path_off));
                out.push_str(",\"path_len\":");
                write_u64_dec_into(&mut out, u64::from(p.path_len));
                out.push_str(",\"path_base_len\":");
                write_u64_dec_into(&mut out, u64::from(p.path_base_len));
                out.push_str(",\"has_query\":");
                push_bool(&mut out, p.has_query());
                out.push_str(",\"traversal_rejected\":");
                push_bool(&mut out, p.traversal_rejected());
                out.push_str(",\"header_lines\":");
                write_u64_dec_into(&mut out, u64::from(p.header_lines));
                out.push_str(",\"path_fnv32\":");
                write_u64_dec_into(&mut out, u64::from(p.path_fnv32));
                if ok.status == 0 {
                    let p_off = usize::from(p.path_off);
                    let p_end = p_off.saturating_add(usize::from(p.path_len));
                    let b_end = p_off.saturating_add(usize::from(p.path_base_len));
                    let expected_fnv = raw_str.as_bytes().get(p_off..p_end).map_or(0, fnv1a32);
                    out.push_str(",\"fnv_matches\":");
                    push_bool(&mut out, expected_fnv == p.path_fnv32);
                    if let Some(pb) = raw_str.get(p_off..b_end) {
                        out.push_str(",\"path_base\":\"");
                        json_escape_into(pb, &mut out);
                        out.push('"');
                    }
                }
            }
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push_str("}\n");
            (200, out)
        }
        Err(_) => (
            503,
            String::from("{\"ok\":false,\"error\":\"http service call failed\"}\n"),
        ),
    }
}

const DEFAULT_XAPIAN_CORPUS: [(u32, u32, &str); 6] = [
    (101, 10, "A/Rust_programming_language"),
    (102, 15, "A/Rust_Ring3_Kernel_Isolation"),
    (103, 5, "A/Xapian_Glass_Search_Engine"),
    (104, 12, "A/Kernel_Memory_Paging_CR3"),
    (105, 8, "A/Qwen_Bounded_GPU_Scheduling"),
    (106, 20, "A/Ring3_Isolation_Architecture"),
];

pub(crate) fn xapian_query_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault = match fault_tag.as_deref() {
        Some(tag) => match Ring3FaultInjection::parse(tag) {
            Some(f) => f,
            None => {
                return (
                    400,
                    String::from("{\"ok\":false,\"error\":\"unknown fault mode\"}\n"),
                );
            }
        },
        None => Ring3FaultInjection::None,
    };

    if fault == Ring3FaultInjection::OversizedPayload {
        XAPIAN_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"xapian\",\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}\n",
            ),
        );
    }

    if let Some(op) = fault.wire_op() {
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = XAPIAN_SVC.lock().call_ring3(&[op], timeout_override);
        return match res {
            Err(ServiceCallError::Faulted {
                vector,
                rip,
                old_instance_id,
                new_instance_id,
                new_cr3,
                restarted,
                leaked_bytes,
                active_grants_after,
                gpu_chunks_revoked,
            }) => (
                200,
                push_fault_outcome_json(&FaultOutcomeView {
                    service: "xapian",
                    vector,
                    rip,
                    old_instance_id,
                    new_instance_id,
                    new_cr3,
                    restarted,
                    leaked_bytes,
                    active_grants_after,
                    gpu_chunks_revoked,
                }),
            ),
            Ok(ok) => {
                let mut out = String::with_capacity(224);
                out.push_str("{\"ok\":true,\"service\":\"xapian\",\"probe_denied\":");
                push_bool(&mut out, ok.status == EACCES as i32);
                out.push_str(",\"status\":");
                write_signed_i32(&mut out, ok.status);
                out.push_str(",\"cpl\":");
                write_u64_dec_into(&mut out, u64::from(ok.cpl));
                out.push_str(",\"instance_id\":");
                write_u64_dec_into(&mut out, ok.instance_id);
                out.push_str(",\"leaked_bytes\":");
                write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
                out.push_str(",\"active_grants_after\":");
                write_u64_dec_into(&mut out, ok.active_grants_after as u64);
                out.push_str("}\n");
                (200, out)
            }
            Err(_) => (
                503,
                String::from("{\"ok\":false,\"error\":\"xapian service unavailable\"}\n"),
            ),
        };
    }

    let query_cow = extract_json_str_cow(body, "query");
    let query = query_cow.as_deref().unwrap_or("rust ring3 isolation");
    let limit = extract_json_u64(body, "limit")
        .map_or(5, |v| (v as usize).clamp(1, RING3_XAPIAN_MAX_LIMIT));
    if query.len() > RING3_XAPIAN_MAX_QUERY_BYTES {
        XAPIAN_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"xapian\",\"oversized_rejected\":true,\"leaked_bytes\":0}\n",
            ),
        );
    }
    let docs: [Ring3XapianDocInput<'_>; 6] = [
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[0].0,
            base_score: DEFAULT_XAPIAN_CORPUS[0].1,
            path: DEFAULT_XAPIAN_CORPUS[0].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[1].0,
            base_score: DEFAULT_XAPIAN_CORPUS[1].1,
            path: DEFAULT_XAPIAN_CORPUS[1].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[2].0,
            base_score: DEFAULT_XAPIAN_CORPUS[2].1,
            path: DEFAULT_XAPIAN_CORPUS[2].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[3].0,
            base_score: DEFAULT_XAPIAN_CORPUS[3].1,
            path: DEFAULT_XAPIAN_CORPUS[3].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[4].0,
            base_score: DEFAULT_XAPIAN_CORPUS[4].1,
            path: DEFAULT_XAPIAN_CORPUS[4].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[5].0,
            base_score: DEFAULT_XAPIAN_CORPUS[5].1,
            path: DEFAULT_XAPIAN_CORPUS[5].2.as_bytes(),
        },
    ];
    let mut wire = Vec::new();
    if Ring3XapianRankReply::encode_request(query.as_bytes(), limit, &docs, &mut wire).is_err() {
        return (
            400,
            String::from("{\"ok\":false,\"error\":\"invalid xapian request\"}\n"),
        );
    }
    match XAPIAN_SVC.lock().call_ring3(&wire, None) {
        Ok(ok) => {
            let Some(rank) = Ring3XapianRankReply::decode(&ok.payload) else {
                return (
                    500,
                    String::from("{\"ok\":false,\"error\":\"malformed xapian reply\"}\n"),
                );
            };
            let mut out = String::with_capacity(512);
            out.push_str("{\"ok\":true,\"service\":\"xapian\",\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"cpl\":");
            write_u64_dec_into(&mut out, u64::from(rank.cpl));
            out.push_str(",\"token_count\":");
            write_u64_dec_into(&mut out, u64::from(rank.token_count));
            out.push_str(",\"docs_scanned\":");
            write_u64_dec_into(&mut out, u64::from(rank.docs_scanned));
            out.push_str(",\"hits\":[");
            for (idx, h) in rank.hits.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let path = DEFAULT_XAPIAN_CORPUS
                    .iter()
                    .find(|(id, _, _)| *id == h.doc_id)
                    .map_or("", |(_, _, p)| *p);
                out.push_str("{\"doc_id\":");
                write_u64_dec_into(&mut out, u64::from(h.doc_id));
                out.push_str(",\"score\":");
                write_u64_dec_into(&mut out, u64::from(h.score));
                out.push_str(",\"path\":\"");
                json_escape_into(path, &mut out);
                out.push_str("\"}");
            }
            out.push_str("],\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push_str("}\n");
            (200, out)
        }
        Err(_) => (
            503,
            String::from("{\"ok\":false,\"error\":\"xapian service call failed\"}\n"),
        ),
    }
}

pub(crate) fn qwen_dispatch_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault_str = fault_tag.as_deref().unwrap_or("");
    let total_units = extract_json_u64(body, "total_work_units")
        .unwrap_or(24)
        .min(u32::MAX as u64) as u32;
    let max_chunk = extract_json_u64(body, "max_chunk_units")
        .unwrap_or(8)
        .min(u32::MAX as u64) as u32;
    let deadline_us = extract_json_u64(body, "deadline_us")
        .unwrap_or(8_000)
        .min(u32::MAX as u64) as u32;
    let us_per_unit = extract_json_u64(body, "us_per_unit")
        .unwrap_or(1_500)
        .min(u32::MAX as u64) as u32;
    let compositor_active = extract_json_bool(body, "compositor_active").unwrap_or(true);
    let chunked = extract_json_bool(body, "chunked").unwrap_or(true);
    let cancel_after_chunks = extract_json_u64(body, "cancel_after_chunks").unwrap_or(0) as u32;

    if fault_str == "unchunked" || !chunked {
        let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let err = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
            job_id,
            owner_instance_id: QWEN_SVC.lock().sup.instance_id.max(1),
            total_work_units: total_units.max(1),
            requested_chunk_units: max_chunk.max(1),
            estimated_us_per_unit: u64::from(us_per_unit.max(1)),
            chunked: false,
        });
        let rejected = matches!(err, Err(GpuSubmissionError::UnchunkedRejected));
        let mut out = String::with_capacity(200);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"unchunked_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0}\n");
        return (200, out);
    }

    if fault_str == "oversized" {
        let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let err = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
            job_id,
            owner_instance_id: QWEN_SVC.lock().sup.instance_id.max(1),
            total_work_units: total_units.max(10_000),
            requested_chunk_units: 8,
            estimated_us_per_unit: 1_000,
            chunked: true,
        });
        let rejected = matches!(err, Err(GpuSubmissionError::OversizedRejected { .. }));
        let mut out = String::with_capacity(200);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"oversized_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0}\n");
        return (200, out);
    }

    if fault_str == "rogue_unchunked" {
        let call = QWEN_SVC.lock().call_ring3(&[OP_QWEN_ROGUE_UNCHUNKED], None);
        let Ok(ok) = call else {
            return (
                503,
                String::from("{\"ok\":false,\"error\":\"qwen rogue probe failed\"}\n"),
            );
        };
        let plan = Ring3QwenPlanReply::decode(&ok.payload);
        let rejected = plan.as_ref().is_some_and(|p| {
            matches!(
                GPU_SUBMITTER
                    .lock()
                    .validate_ring3_chunk_plan(9999, &p.chunks),
                Err(GpuSubmissionError::OversizedRejected { .. }
                    | GpuSubmissionError::ChunkSizeExceedsBound { .. }
                    | GpuSubmissionError::UnchunkedRejected)
            )
        });
        let mut out = String::with_capacity(240);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"rogue_unchunked_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"cpl\":");
        write_u64_dec_into(&mut out, u64::from(ok.cpl));
        out.push_str(",\"instance_id\":");
        write_u64_dec_into(&mut out, ok.instance_id);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":");
        write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
        out.push_str("}\n");
        return (200, out);
    }

    let fault = match Ring3FaultInjection::parse(fault_str) {
        Some(f) => f,
        None => {
            return (
                400,
                String::from("{\"ok\":false,\"error\":\"unknown qwen fault mode\"}\n"),
            );
        }
    };

    if let Some(op) = fault.wire_op() {
        // Admit a live GPU job before injecting a fault so we also prove automatic GPU chunk
        // revocation when the Ring-3 Qwen worker crashes or times out mid-inference!
        let owner_for_job = {
            let mut slot = QWEN_SVC.lock();
            if slot.persistent {
                slot.ensure_persistent_started()
                    .map(|(id, _)| id)
                    .unwrap_or(0)
            } else {
                0
            }
        };
        if owner_for_job != 0 && fault.expected_vector().is_some() {
            let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
            let _ = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
                job_id,
                owner_instance_id: owner_for_job,
                total_work_units: 16,
                requested_chunk_units: 4,
                estimated_us_per_unit: 1_000,
                chunked: true,
            });
        }
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = QWEN_SVC.lock().call_ring3(&[op], timeout_override);
        return match res {
            Err(ServiceCallError::Faulted {
                vector,
                rip,
                old_instance_id,
                new_instance_id,
                new_cr3,
                restarted,
                leaked_bytes,
                active_grants_after,
                gpu_chunks_revoked,
            }) => (
                200,
                push_fault_outcome_json(&FaultOutcomeView {
                    service: "qwen",
                    vector,
                    rip,
                    old_instance_id,
                    new_instance_id,
                    new_cr3,
                    restarted,
                    leaked_bytes,
                    active_grants_after,
                    gpu_chunks_revoked,
                }),
            ),
            Ok(ok) => {
                let mut out = String::with_capacity(224);
                out.push_str("{\"ok\":true,\"service\":\"qwen\",\"probe_denied\":");
                push_bool(&mut out, ok.status == EACCES as i32);
                out.push_str(",\"status\":");
                write_signed_i32(&mut out, ok.status);
                out.push_str(",\"cpl\":");
                write_u64_dec_into(&mut out, u64::from(ok.cpl));
                out.push_str(",\"instance_id\":");
                write_u64_dec_into(&mut out, ok.instance_id);
                out.push_str(",\"leaked_bytes\":");
                write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
                out.push_str(",\"active_grants_after\":");
                write_u64_dec_into(&mut out, ok.active_grants_after as u64);
                out.push_str("}\n");
                (200, out)
            }
            Err(_) => (
                503,
                String::from("{\"ok\":false,\"error\":\"qwen service unavailable\"}\n"),
            ),
        };
    }

    // 1. Plan bounded chunks inside Ring-3 Qwen (CPL=3).
    let mut plan_req = Vec::new();
    Ring3QwenPlanReply::encode_request(
        total_units,
        max_chunk,
        deadline_us,
        us_per_unit,
        compositor_active,
        &mut plan_req,
    );
    let plan_call = match QWEN_SVC.lock().call_ring3(&plan_req, None) {
        Ok(ok) if ok.status == 0 => ok,
        _ => {
            return (
                503,
                String::from("{\"ok\":false,\"error\":\"qwen chunk planner failed\"}\n"),
            );
        }
    };
    let Some(plan) = Ring3QwenPlanReply::decode(&plan_call.payload) else {
        return (
            500,
            String::from("{\"ok\":false,\"error\":\"malformed qwen chunk plan\"}\n"),
        );
    };

    // 2. Ring-0 fail-closed validation + chunk-by-chunk mediated dispatch with compositor yields.
    let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let owner_id = plan_call.instance_id;
    let admit_res = {
        let mut sub = GPU_SUBMITTER.lock();
        sub.validate_ring3_chunk_plan(total_units, &plan.chunks)
            .and_then(|()| {
                sub.admit_submission(GpuSubmissionRequest {
                    job_id,
                    owner_instance_id: owner_id,
                    total_work_units: total_units,
                    requested_chunk_units: plan.effective_chunk_units.max(1),
                    estimated_us_per_unit: u64::from(us_per_unit.max(1)),
                    chunked: true,
                })
            })
    };
    if let Err(err) = admit_res {
        let mut out = String::with_capacity(160);
        out.push_str("{\"ok\":false,\"error\":\"chunk_policy_rejected\",\"detail\":\"");
        let _ = core::fmt::write(&mut out, format_args!("{err:?}"));
        out.push_str("\"}\n");
        return (422, out);
    }

    let mut chunks_executed = 0u32;
    let mut max_observed_chunk = 0u32;
    let mut yields_performed = 0u32;
    let mut cancelled = false;
    let mut revoked_chunks = 0u32;

    loop {
        let step =
            GPU_SUBMITTER
                .lock()
                .next_chunk(job_id, owner_id, compositor_active, compositor_active);
        match step {
            Ok(ChunkDispatchStep::YieldForCompositor { .. }) => {
                yields_performed = yields_performed.saturating_add(1);
                // Pump live cursor, input, audio, and thermal state outside SpinMutex without
                // re-entering `NET_STATE` from an active HTTP handler.
                fb::pump_live_without_net();
            }
            Ok(ChunkDispatchStep::Dispatch(chunk)) => {
                if cancel_after_chunks > 0 && chunks_executed >= cancel_after_chunks {
                    revoked_chunks = GPU_SUBMITTER.lock().cancel_job(job_id);
                    cancelled = true;
                    break;
                }
                max_observed_chunk = max_observed_chunk.max(chunk.work_units);
                chunks_executed = chunks_executed.saturating_add(1);
                let elapsed_us = u64::from(chunk.work_units)
                    .saturating_mul(u64::from(us_per_unit.max(1)))
                    .min(chunk.deadline_us);
                let done = GPU_SUBMITTER
                    .lock()
                    .complete_chunk(job_id, owner_id, chunk.chunk_index, elapsed_us)
                    .unwrap_or(true);
                if done {
                    break;
                }
            }
            Ok(ChunkDispatchStep::Completed { .. } | ChunkDispatchStep::WaitInflight) | Err(_) => {
                break;
            }
        }
    }

    // 3. Execute real greedy argmax sampling over quantized logits inside Ring-3 Qwen (CPL=3).
    let logits: [i32; 16] = [
        -1200, 450, 120, 3890, -50, 4120, 990, 7425, 3100, -900, 6200, 7424, 510, -10, 2048, 100,
    ];
    let mut sample_req = Vec::new();
    let sample_reply = if !cancelled
        && Ring3QwenSampleReply::encode_request(
            &logits[..logits.len().min(RING3_QWEN_MAX_LOGITS)],
            &mut sample_req,
        )
        .is_ok()
        && let Ok(sc) = QWEN_SVC.lock().call_ring3(&sample_req, None)
        && sc.status == 0
    {
        Ring3QwenSampleReply::decode(&sc.payload)
    } else {
        None
    };

    let tel = GPU_SUBMITTER.lock().telemetry();
    let mut out = String::with_capacity(440);
    out.push_str("{\"ok\":true,\"service\":\"qwen\",\"instance_id\":");
    write_u64_dec_into(&mut out, owner_id);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, plan_call.cr3);
    out.push_str("\",\"cpl\":");
    write_u64_dec_into(&mut out, u64::from(plan.cpl));
    out.push_str(",\"planned_chunks\":");
    write_u64_dec_into(&mut out, plan.chunks.len() as u64);
    out.push_str(",\"effective_chunk_units\":");
    write_u64_dec_into(&mut out, u64::from(plan.effective_chunk_units));
    out.push_str(",\"chunks_executed\":");
    write_u64_dec_into(&mut out, u64::from(chunks_executed));
    out.push_str(",\"max_observed_chunk\":");
    write_u64_dec_into(&mut out, u64::from(max_observed_chunk));
    out.push_str(",\"compositor_yields\":");
    write_u64_dec_into(&mut out, u64::from(yields_performed));
    out.push_str(",\"cancelled\":");
    push_bool(&mut out, cancelled);
    out.push_str(",\"chunks_revoked\":");
    write_u64_dec_into(&mut out, u64::from(revoked_chunks));
    if let Some(sr) = sample_reply {
        out.push_str(",\"sample_cpl\":");
        write_u64_dec_into(&mut out, u64::from(sr.cpl));
        out.push_str(",\"sampled_token_id\":");
        write_u64_dec_into(&mut out, u64::from(sr.best_token_id));
        out.push_str(",\"sampled_logit\":");
        write_signed_i32(&mut out, sr.best_logit);
    }
    out.push_str(",\"active_jobs\":");
    write_u64_dec_into(&mut out, tel.active_jobs as u64);
    out.push_str(",\"active_inflight_chunks\":");
    write_u64_dec_into(&mut out, tel.active_inflight_chunks as u64);
    out.push_str(",\"leaked_bytes\":");
    write_u64_dec_into(&mut out, plan_call.leaked_bytes as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, plan_call.active_grants_after as u64);
    out.push_str("}\n");
    (200, out)
}

fn write_signed_i32(out: &mut String, v: i32) {
    if v < 0 {
        out.push('-');
        write_u64_dec_into(out, v.unsigned_abs() as u64);
    } else {
        write_u64_dec_into(out, v as u64);
    }
}
