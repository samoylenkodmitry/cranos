// Isolated Ring-3 VMM service host on dedicated `PagePool::CoreService` (#2).
//
// Executes Linux x86-64 `boot_params` / e820 construction, `virtio-mmio` v2 register mediation &
// split-virtqueue descriptor validation, 4-level/5-level (`LA57`) guest GVA page-table walking,
// and guest window surface/event transport inside a hardware-isolated `CPL=3` strict-`W^X` ELF
// process with zero hardware/DMA grants and read-only workspace isolation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    RestartDecision, Ring3FaultInjection, push_json_bool as push_bool,
    push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::ring3_vmm::{
    GVA_WALK_FLAG_LA57, GVA_WALK_FLAG_USER, GVA_WALK_FLAG_WRITE, GvaLeafPageSize,
    GvaWalkFaultReason, LINUX_BOOT_FLAG, LINUX_HDR_MAGIC, LINUX_TYPE_OF_LOADER_CUSTOM,
    OP_VMM_BUILD_BOOT_PARAMS, RING3_VMM_NO_SPAWN_DEPTH, RING3_VMM_VIRTUAL_ECAM_BASE,
    RING3_VMM_VIRTUAL_ECAM_SIZE, RING3_VMM_WINDOW_EVENT_RING_CAP, Ring3BootParamsReply,
    Ring3BootParamsReq, Ring3GvaWalkEntry, Ring3GvaWalkReply, Ring3VirtioMmioReply, Ring3VirtqDesc,
    Ring3VirtqValidateReply, Ring3VmmStatusView, Ring3VmmSupervisor, Ring3WindowEventReply,
    Ring3WindowSurfaceReply, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VENDOR_CRAN, VRING_DESC_F_NEXT,
    VRING_DESC_F_WRITE, WINDOW_FMT_ARGB8888, WINDOW_FMT_XRGB8888, boot_cmdline_fnv1a32,
    build_ring3_vmm_service_elf, default_vmm_service_budget, parse_vmm_fault_tag,
    push_ring3_vmm_status_json_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::wgsl_pipeline::json_escape_into;
use cranos_runtime::worker::{EACCES, EAGAIN, EFAULT, EINVAL, ELOOP, Workspace};

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, ServiceStepOutcome, WorkerConfig};
use crate::{cpu, process, sandbox, smp};

const FAULT_TIMEOUT_PROBE_NS: u64 = 50_000_000;

static NEXT_VMM_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_VMM_REQ_ID: AtomicU64 = AtomicU64::new(1);
static VMM_PERSISTENT_ACTIVE: AtomicBool = AtomicBool::new(false);

struct RunningVmmService {
    instance_id: u64,
    cr3: u64,
    proc: HeadlessProcess,
    workspace: Workspace,
}

struct VmmServiceSlot {
    elf: Option<Vec<u8>>,
    persistent: bool,
    running: Option<RunningVmmService>,
    sup: Ring3VmmSupervisor,
    req_scratch: Vec<u8>,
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

    fn ensure_persistent_started(&mut self) -> Result<(u64, u64), String> {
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

    fn stop_persistent(&mut self) -> (usize, usize) {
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

    fn status_view(&self) -> Ring3VmmStatusView {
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

    fn call_ring3(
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

struct VmmCallSuccess {
    instance_id: u64,
    cr3: u64,
    status: i32,
    payload: Vec<u8>,
    cpl: u16,
    leaked_bytes: usize,
    active_grants_after: usize,
}

enum VmmCallError {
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

static VMM_SVC: SpinMutex<VmmServiceSlot> = SpinMutex::new(VmmServiceSlot::new());

#[inline]
pub(crate) fn ring3_ready() -> bool {
    smp::lapic_timer_ready() && sandbox::process_ready() && smp::current_physical_slot() == 0
}

#[inline]
pub(crate) fn is_persistent_ready_on_bsp() -> bool {
    VMM_PERSISTENT_ACTIVE.load(Ordering::Acquire) && ring3_ready()
}

// Live delegation hook called by `svm.rs::write_linux_e820` on the BSP.
pub(crate) fn build_linux_e820_ring3(
    low_ram_bytes: u64,
    high_ram_start: u64,
    high_ram_end: u64,
    include_ecam: bool,
) -> Option<(u8, [u8; 80])> {
    if !ring3_ready() {
        return None;
    }
    let mut slot = VMM_SVC.lock();
    let mut req = core::mem::take(&mut slot.req_scratch);
    let spec = Ring3BootParamsReq {
        low_ram_bytes,
        high_ram_start,
        high_ram_end,
        include_ecam,
        ramdisk_addr: 0,
        ramdisk_size: 0,
        cmdline: b"",
    };
    let encode_ok = spec.encode_into(&mut req).is_ok();
    let res = if encode_ok {
        slot.call_ring3(&req, None).ok()
    } else {
        None
    };
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }
    let ok = res?;
    if ok.status != 0 || ok.cpl != 3 {
        return None;
    }
    let rep = Ring3BootParamsReply::decode(&ok.payload)?;
    if rep.cpl != 3 || rep.boot_flag != LINUX_BOOT_FLAG || rep.hdr_magic != LINUX_HDR_MAGIC {
        return None;
    }
    Some((rep.e820_count, rep.e820_raw))
}

// Live BSP delegation hook called by `svm.rs` on `HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA`
// when the persistent Ring-3 VMM service is active (zero per-frame page allocations).
pub(crate) fn validate_window_present_ring3(
    is_xrgb: bool,
    width: u32,
    height: u32,
    stride: u32,
    base_gva: u64,
) -> Option<bool> {
    if !is_persistent_ready_on_bsp() {
        return None;
    }
    let mut slot = VMM_SVC.lock();
    if !slot.persistent {
        return None;
    }
    let mut req = core::mem::take(&mut slot.req_scratch);
    let fmt = if is_xrgb {
        WINDOW_FMT_XRGB8888
    } else {
        WINDOW_FMT_ARGB8888
    };
    Ring3WindowSurfaceReply::encode_present_request(fmt, width, height, stride, base_gva, &mut req);
    let res = slot.call_ring3(&req, None).ok();
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }
    let ok = res?;
    let rep = Ring3WindowSurfaceReply::decode(&ok.payload)?;
    if rep.cpl != 3 {
        return None;
    }
    Some(ok.status == 0 && rep.accepted)
}

pub(crate) fn status_json() -> String {
    let view = VMM_SVC.lock().status_view();
    let mut out = String::with_capacity(640);
    push_ring3_vmm_status_json_into(&mut out, &view);
    out
}

pub(crate) fn stop_json() -> String {
    let (leaked_bytes, active_grants_after, view) = {
        let mut slot = VMM_SVC.lock();
        let (leaked, grants) = slot.stop_persistent();
        (leaked, grants, slot.status_view())
    };
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"persistent\":");
    push_bool(&mut out, view.persistent);
    out.push_str(",\"leaked_bytes\":");
    write_u64_dec_into(&mut out, leaked_bytes as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, active_grants_after as u64);
    out.push_str(",\"vmm_bytes\":");
    write_u64_dec_into(&mut out, view.bytes as u64);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push('}');
    out
}

fn push_err_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 32);
    out.push_str("{\"ok\":false,\"error\":\"");
    json_escape_into(msg, &mut out);
    out.push_str("\"}");
    out
}

fn push_fault_json(err: VmmCallError) -> (u16, String) {
    match err {
        VmmCallError::NotReady => (503, push_err_json("ring3_not_ready")),
        VmmCallError::Oversized => {
            let mut out = String::with_capacity(128);
            out.push_str("{\"ok\":false,\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}");
            (200, out)
        }
        VmmCallError::SpawnFailed => (500, push_err_json("ring3_vmm_spawn_failed")),
        VmmCallError::Faulted {
            vector,
            rip,
            old_instance_id,
            new_instance_id,
            new_cr3,
            restarted,
            leaked_bytes,
            active_grants_after,
        } => {
            let mut out = String::with_capacity(256);
            out.push_str("{\"ok\":false,\"fault_trapped\":true,\"fault_vector\":");
            write_u64_dec_into(&mut out, vector);
            out.push_str(",\"fault_rip\":\"");
            push_hex_u64_0x16(&mut out, rip);
            out.push_str("\",\"old_instance_id\":");
            write_u64_dec_into(&mut out, old_instance_id);
            out.push_str(",\"new_instance_id\":");
            write_u64_dec_into(&mut out, new_instance_id);
            out.push_str(",\"new_cr3\":\"");
            push_hex_u64_0x16(&mut out, new_cr3);
            out.push_str("\",\"restarted\":");
            push_bool(&mut out, restarted);
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, active_grants_after as u64);
            out.push('}');
            (200, out)
        }
    }
}

fn run_fault_probe(slot: &mut VmmServiceSlot, fault: Ring3FaultInjection) -> (u16, String) {
    if fault == Ring3FaultInjection::OversizedPayload {
        let oversized = alloc::vec![
            OP_VMM_BUILD_BOOT_PARAMS;
            default_vmm_service_budget().max_request_bytes + 1
        ];
        return match slot.call_ring3(&oversized, None) {
            Err(err) => push_fault_json(err),
            Ok(_) => (500, push_err_json("oversized_not_rejected")),
        };
    }
    let Some(op) = fault.wire_op() else {
        return (400, push_err_json("unsupported_vmm_fault_probe"));
    };
    let timeout_override =
        (fault == Ring3FaultInjection::InfiniteLoopTimeout).then_some(FAULT_TIMEOUT_PROBE_NS);
    let payload = [op, 0, 0, 0];
    match slot.call_ring3(&payload, timeout_override) {
        Err(err) => push_fault_json(err),
        Ok(ok) => {
            let mut out = String::with_capacity(224);
            out.push_str("{\"ok\":true,\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"cpl\":");
            write_u64_dec_into(&mut out, u64::from(ok.cpl));
            out.push_str(",\"status\":");
            if ok.status < 0 {
                out.push('-');
                write_u64_dec_into(&mut out, ok.status.unsigned_abs() as u64);
            } else {
                write_u64_dec_into(&mut out, ok.status as u64);
            }
            out.push_str(",\"probe_denied\":");
            push_bool(&mut out, ok.status == EACCES as i32);
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push('}');
            (200, out)
        }
    }
}

fn verify_boot_params_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u64, u32), &'static str> {
    let cmd = b"console=ttyS0 root=/dev/vda1 quiet cranos.vmm=ring3";
    let low_ram = 2u64 << 30;
    let high_start = 0x1_0000_0000u64;
    let high_end = 0x1_8000_0000u64;
    let rd_addr = 0x0400_0000u64;
    let rd_size = 0x0020_0000u64;
    Ring3BootParamsReq {
        low_ram_bytes: low_ram,
        high_ram_start: high_start,
        high_ram_end: high_end,
        include_ecam: true,
        ramdisk_addr: rd_addr,
        ramdisk_size: rd_size,
        cmdline: cmd,
    }
    .encode_into(req)
    .map_err(|_| "boot_params_encode")?;
    let ok = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_call_failed")?;
    if ok.status != 0 || ok.cpl != 3 {
        return Err("boot_params_bad_status_or_cpl");
    }
    let rep = Ring3BootParamsReply::decode(&ok.payload).ok_or("boot_params_decode")?;
    if rep.cpl != 3
        || rep.e820_count != 4
        || rep.boot_flag != LINUX_BOOT_FLAG
        || rep.hdr_magic != LINUX_HDR_MAGIC
        || rep.type_of_loader != LINUX_TYPE_OF_LOADER_CUSTOM
        || rep.cmdline_len as usize != cmd.len()
        || rep.cmdline_fnv32 != boot_cmdline_fnv1a32(cmd)
        || rep.ramdisk_image != rd_addr as u32
        || rep.ramdisk_size != rd_size as u32
    {
        return Err("boot_params_header_mismatch");
    }
    let expected_usable = 0x0009_FC00u64 + (low_ram - 0x0010_0000) + (high_end - high_start);
    if rep.usable_ram_bytes != expected_usable {
        return Err("boot_params_usable_ram_mismatch");
    }
    let e2 = rep.entry(2).ok_or("boot_params_missing_ecam")?;
    if e2.addr != RING3_VMM_VIRTUAL_ECAM_BASE
        || e2.size != RING3_VMM_VIRTUAL_ECAM_SIZE
        || e2.entry_type != 2
    {
        return Err("boot_params_ecam_mismatch");
    }
    let e3 = rep.entry(3).ok_or("boot_params_missing_high")?;
    if e3.addr != high_start || e3.size != (high_end - high_start) || e3.entry_type != 1 {
        return Err("boot_params_high_mismatch");
    }
    let mut zero_page = [0u8; 4096];
    rep.apply_to_zero_page(&mut zero_page, 0x0002_0000);
    if zero_page[0x1E8] != 4
        || u16::from_le_bytes([zero_page[0x1FE], zero_page[0x1FF]]) != LINUX_BOOT_FLAG
        || u32::from_le_bytes([
            zero_page[0x202],
            zero_page[0x203],
            zero_page[0x204],
            zero_page[0x205],
        ]) != LINUX_HDR_MAGIC
    {
        return Err("boot_params_zero_page_mismatch");
    }

    // Adversarial: control byte in cmdline must be rejected inside Ring 3 (-EINVAL).
    Ring3BootParamsReq {
        low_ram_bytes: low_ram,
        high_ram_start: 0,
        high_ram_end: 0,
        include_ecam: false,
        ramdisk_addr: 0,
        ramdisk_size: 0,
        cmdline: b"quiet\ninit=/bin/evil",
    }
    .encode_into(req)
    .map_err(|_| "boot_params_bad_cmd_encode")?;
    let bad_cmd = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_bad_cmd_call")?;
    if bad_cmd.status != EINVAL as i32 {
        return Err("boot_params_bad_cmd_not_rejected");
    }

    // Adversarial: ramdisk extending past low_ram_bytes must fail closed (-EINVAL).
    Ring3BootParamsReq {
        low_ram_bytes: 0x0100_0000,
        high_ram_start: 0,
        high_ram_end: 0,
        include_ecam: false,
        ramdisk_addr: 0x00F0_0000,
        ramdisk_size: 0x0020_0000,
        cmdline: b"quiet",
    }
    .encode_into(req)
    .map_err(|_| "boot_params_bad_rd_encode")?;
    let bad_rd = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_bad_rd_call")?;
    if bad_rd.status != EINVAL as i32 {
        return Err("boot_params_bad_rd_not_rejected");
    }

    Ok((rep.usable_ram_bytes, rep.cmdline_fnv32))
}

fn verify_virtio_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u32, u64, u64), &'static str> {
    let call_mmio =
        |slot: &mut VmmServiceSlot, req: &[u8]| -> Result<Ring3VirtioMmioReply, &'static str> {
            let ok = slot
                .call_ring3(req, None)
                .map_err(|_| "virtio_call_failed")?;
            if ok.status != 0 || ok.cpl != 3 {
                return Err("virtio_bad_status_or_cpl");
            }
            let rep = Ring3VirtioMmioReply::decode(&ok.payload).ok_or("virtio_decode")?;
            if rep.cpl != 3 {
                return Err("virtio_rep_cpl");
            }
            Ok(rep)
        };

    Ring3VirtioMmioReply::encode_init(2, 0x0000_1040, 2, 64, 0x0000_0002_0001_0000, req)
        .map_err(|_| "virtio_init_encode")?;
    let init = call_mmio(slot, req)?;
    if init.value != 2 || init.status != 0 || init.notifies != 0 {
        return Err("virtio_init_mismatch");
    }

    for (off, expected) in [
        (0x000u32, VIRTIO_MMIO_MAGIC),
        (0x004, 2),
        (0x008, 2),
        (0x00C, VIRTIO_MMIO_VENDOR_CRAN),
        (0x010, 0x0000_1040),
        (0x034, 64),
        (0x0B0, u32::MAX),
        (0x100, 0x0001_0000),
        (0x104, 0x0000_0002),
    ] {
        Ring3VirtioMmioReply::encode_read32(off, req);
        let r = call_mmio(slot, req)?;
        if r.value != expected {
            return Err("virtio_read32_mismatch");
        }
    }

    // Feature bank 1 -> VIRTIO_F_VERSION_1 (1).
    Ring3VirtioMmioReply::encode_write32(0x014, 1, req);
    let _ = call_mmio(slot, req)?;
    Ring3VirtioMmioReply::encode_read32(0x010, req);
    if call_mmio(slot, req)?.value != 1 {
        return Err("virtio_feat_hi_mismatch");
    }

    // Configure queue 0, set DRIVER_OK (0x0F), notify, verify IRQ latch & ACK, then reset.
    for (off, val) in [
        (0x070u32, 0x0F),
        (0x030, 0),
        (0x038, 32),
        (0x080, 0x0010_0000),
        (0x090, 0x0010_1000),
        (0x0A0, 0x0010_2000),
        (0x044, 1),
    ] {
        Ring3VirtioMmioReply::encode_write32(off, val, req);
        let _ = call_mmio(slot, req)?;
    }
    Ring3VirtioMmioReply::encode_read32(0x044, req);
    if call_mmio(slot, req)?.value != 1 {
        return Err("virtio_qready_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x050, 0, req);
    let notified = call_mmio(slot, req)?;
    if !notified.notify_triggered || notified.irq_status != 1 || notified.notifies != 1 {
        return Err("virtio_notify_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x064, 1, req);
    let acked = call_mmio(slot, req)?;
    if acked.irq_status != 0 {
        return Err("virtio_irq_ack_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x070, 0, req);
    let reset = call_mmio(slot, req)?;
    if reset.status != 0 || reset.notifies != 0 {
        return Err("virtio_reset_mismatch");
    }
    Ring3VirtioMmioReply::encode_read32(0x044, req);
    if call_mmio(slot, req)?.value != 0 {
        return Err("virtio_reset_qready_not_cleared");
    }

    // Valid 3-descriptor virtio-blk style chain (header read + sector write + status write).
    let ram_limit = 512u64 << 20;
    let good_descs = [
        Ring3VirtqDesc {
            addr: 0x0020_0000,
            len: 16,
            flags: VRING_DESC_F_NEXT,
            next: 1,
        },
        Ring3VirtqDesc {
            addr: 0x0020_1000,
            len: 4096,
            flags: VRING_DESC_F_NEXT | VRING_DESC_F_WRITE,
            next: 2,
        },
        Ring3VirtqDesc {
            addr: 0x0020_2000,
            len: 1,
            flags: VRING_DESC_F_WRITE,
            next: 0,
        },
    ];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &good_descs, req)
        .map_err(|_| "virtq_good_encode")?;
    let vq_ok = slot.call_ring3(req, None).map_err(|_| "virtq_good_call")?;
    if vq_ok.status != 0 || vq_ok.cpl != 3 {
        return Err("virtq_good_status");
    }
    let vq_rep = Ring3VirtqValidateReply::decode(&vq_ok.payload).ok_or("virtq_good_decode")?;
    if vq_rep.chain_len != 3 || vq_rep.readable_bytes != 16 || vq_rep.writable_bytes != 4097 {
        return Err("virtq_good_accounting");
    }

    // Adversarial: cyclic descriptor ring (0 -> 1 -> 0) must return -ELOOP (-40) inside Ring 3.
    let cyclic = [
        Ring3VirtqDesc {
            addr: 0x0020_0000,
            len: 512,
            flags: VRING_DESC_F_NEXT,
            next: 1,
        },
        Ring3VirtqDesc {
            addr: 0x0020_1000,
            len: 512,
            flags: VRING_DESC_F_NEXT,
            next: 0,
        },
    ];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &cyclic, req)
        .map_err(|_| "virtq_cycle_encode")?;
    let vq_cyc = slot.call_ring3(req, None).map_err(|_| "virtq_cycle_call")?;
    if vq_cyc.status != ELOOP as i32 || vq_cyc.cpl != 3 {
        return Err("virtq_cycle_not_eloop");
    }

    // Adversarial: out-of-RAM and u64 wrap-around descriptors must return -EFAULT (-14).
    let oob = [Ring3VirtqDesc {
        addr: ram_limit - 128,
        len: 4096,
        flags: 0,
        next: 0,
    }];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &oob, req)
        .map_err(|_| "virtq_oob_encode")?;
    let vq_oob = slot.call_ring3(req, None).map_err(|_| "virtq_oob_call")?;
    if vq_oob.status != EFAULT as i32 || vq_oob.cpl != 3 {
        return Err("virtq_oob_not_efault");
    }

    let wrap = [Ring3VirtqDesc {
        addr: u64::MAX - 16,
        len: 64,
        flags: 0,
        next: 0,
    }];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &wrap, req)
        .map_err(|_| "virtq_wrap_encode")?;
    let vq_wrap = slot.call_ring3(req, None).map_err(|_| "virtq_wrap_call")?;
    if vq_wrap.status != EFAULT as i32 || vq_wrap.cpl != 3 {
        return Err("virtq_wrap_not_efault");
    }

    Ok((
        notified.notifies,
        vq_rep.readable_bytes,
        vq_rep.writable_bytes,
    ))
}

fn verify_gva_walk_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u64, u64), &'static str> {
    let ram_limit = 4u64 << 30;
    let cr3 = 0x0010_0000u64;
    let pwu = 0x7u64; // PRESENT | WRITABLE | USER

    // 1. 4-level 4 KiB user read/write walk.
    let gva4k = 0x0000_0000_0040_2345u64; // PML4[0], PDPT[0], PD[2], PT[2], off=0x345
    let pts_4k = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3,
            pte_value: 0x0010_1000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_1000,
            pte_value: 0x0010_2000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_2000 + 2 * 8,
            pte_value: 0x0010_3000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_3000 + 2 * 8,
            pte_value: 0x0055_0000 | pwu,
        },
    ];
    Ring3GvaWalkReply::encode_request(
        GVA_WALK_FLAG_WRITE | GVA_WALK_FLAG_USER,
        cr3,
        gva4k,
        ram_limit,
        &pts_4k,
        req,
    )
    .map_err(|_| "walk4k_encode")?;
    let w4k = slot.call_ring3(req, None).map_err(|_| "walk4k_call")?;
    let r4k = Ring3GvaWalkReply::decode(&w4k.payload).ok_or("walk4k_decode")?;
    if w4k.status != 0
        || r4k.cpl != 3
        || r4k.levels_walked != 4
        || r4k.page_size != GvaLeafPageSize::Page4KiB
        || r4k.gpa != 0x0055_0345
    {
        return Err("walk4k_mismatch");
    }

    // 2. 4-level 2 MiB huge page walk.
    let gva2m = 0x0000_0000_0061_2345u64; // PML4[0], PDPT[0], PD[3], off=0x01_2345
    let pts_2m = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3,
            pte_value: 0x0010_1000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_1000,
            pte_value: 0x0010_2000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_2000 + 3 * 8,
            pte_value: 0x0200_0000 | 0x80 | pwu,
        },
    ];
    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_USER, cr3, gva2m, ram_limit, &pts_2m, req)
        .map_err(|_| "walk2m_encode")?;
    let w2m = slot.call_ring3(req, None).map_err(|_| "walk2m_call")?;
    let r2m = Ring3GvaWalkReply::decode(&w2m.payload).ok_or("walk2m_decode")?;
    if w2m.status != 0
        || r2m.cpl != 3
        || r2m.levels_walked != 3
        || r2m.page_size != GvaLeafPageSize::Page2MiB
        || r2m.gpa != 0x0201_2345
    {
        return Err("walk2m_mismatch");
    }

    // 3. 4-level 1 GiB huge page walk in kernel high half (0xFFFF_8000_4000_0ABC).
    let gva1g = 0xFFFF_8000_4000_0ABCu64; // PML4[256], PDPT[1], off=0x0ABC
    let pts_1g = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3 + 256 * 8,
            pte_value: 0x0010_4000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_4000 + 8,
            pte_value: 0x4000_0000 | 0x80 | 0x3,
        },
    ];
    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_WRITE, cr3, gva1g, ram_limit, &pts_1g, req)
        .map_err(|_| "walk1g_encode")?;
    let w1g = slot.call_ring3(req, None).map_err(|_| "walk1g_call")?;
    let r1g = Ring3GvaWalkReply::decode(&w1g.payload).ok_or("walk1g_decode")?;
    if w1g.status != 0
        || r1g.cpl != 3
        || r1g.levels_walked != 2
        || r1g.page_size != GvaLeafPageSize::Page1GiB
        || r1g.gpa != 0x4000_0ABC
    {
        return Err("walk1g_mismatch");
    }

    // 4. 5-level (CR4.LA57) 57-bit canonical walk (0xFF00_0000_0000_1777).
    let gva_la57 = 0xFF00_0000_0000_1777u64; // PML5[256], PML4[0], PDPT[0], PD[0], PT[1], off=0x777
    let pts_la57 = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3 + 256 * 8,
            pte_value: 0x0011_0000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_0000,
            pte_value: 0x0011_1000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_1000,
            pte_value: 0x0011_2000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_2000,
            pte_value: 0x0011_3000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_3000 + 8,
            pte_value: 0x0077_0000 | 0x3,
        },
    ];
    Ring3GvaWalkReply::encode_request(
        GVA_WALK_FLAG_LA57 | GVA_WALK_FLAG_WRITE,
        cr3,
        gva_la57,
        ram_limit,
        &pts_la57,
        req,
    )
    .map_err(|_| "walk_la57_encode")?;
    let w5 = slot.call_ring3(req, None).map_err(|_| "walk_la57_call")?;
    let r5 = Ring3GvaWalkReply::decode(&w5.payload).ok_or("walk_la57_decode")?;
    if w5.status != 0
        || r5.cpl != 3
        || r5.levels_walked != 5
        || r5.page_size != GvaLeafPageSize::Page4KiB
        || r5.gpa != 0x0077_0777
    {
        return Err("walk_la57_mismatch");
    }

    // 5. Adversarial GVA checks: non-canonical 48-bit, user perm denial on supervisor page,
    //    reserved PS bit at PML4, and translated GPA past guest RAM limit.
    Ring3GvaWalkReply::encode_request(0, cr3, 0x0000_8000_0000_1000, ram_limit, &pts_4k, req)
        .map_err(|_| "walk_nc_encode")?;
    let wnc = slot.call_ring3(req, None).map_err(|_| "walk_nc_call")?;
    let rnc = Ring3GvaWalkReply::decode(&wnc.payload).ok_or("walk_nc_decode")?;
    if wnc.status != EFAULT as i32 || rnc.fault_reason != GvaWalkFaultReason::NonCanonical {
        return Err("walk_nc_not_rejected");
    }

    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_USER, cr3, gva1g, ram_limit, &pts_1g, req)
        .map_err(|_| "walk_perm_encode")?;
    let wperm = slot.call_ring3(req, None).map_err(|_| "walk_perm_call")?;
    let rperm = Ring3GvaWalkReply::decode(&wperm.payload).ok_or("walk_perm_decode")?;
    if wperm.status != EACCES as i32 || rperm.fault_reason != GvaWalkFaultReason::PermissionDenied {
        return Err("walk_perm_not_denied");
    }

    let pts_bad_ps = [Ring3GvaWalkEntry {
        entry_gpa: cr3,
        pte_value: 0x0010_1000 | 0x80 | 0x3,
    }];
    Ring3GvaWalkReply::encode_request(0, cr3, gva4k, ram_limit, &pts_bad_ps, req)
        .map_err(|_| "walk_ps_encode")?;
    let wps = slot.call_ring3(req, None).map_err(|_| "walk_ps_call")?;
    let rps = Ring3GvaWalkReply::decode(&wps.payload).ok_or("walk_ps_decode")?;
    if wps.status != EINVAL as i32 || rps.fault_reason != GvaWalkFaultReason::ReservedPsBit {
        return Err("walk_resv_ps_not_rejected");
    }

    Ring3GvaWalkReply::encode_request(0, cr3, gva4k, 0x0050_0000, &pts_4k, req)
        .map_err(|_| "walk_oob_encode")?;
    let woob = slot.call_ring3(req, None).map_err(|_| "walk_oob_call")?;
    let roob = Ring3GvaWalkReply::decode(&woob.payload).ok_or("walk_oob_decode")?;
    if woob.status != EFAULT as i32 || roob.fault_reason != GvaWalkFaultReason::GpaOutOfBounds {
        return Err("walk_oob_not_rejected");
    }

    Ok((r4k.gpa, r5.gpa))
}

fn verify_window_transport_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u32, u64, u32), &'static str> {
    // 1. Valid 1280x720 ARGB8888 surface at unaligned offset +0x200.
    Ring3WindowSurfaceReply::encode_present_request(
        WINDOW_FMT_ARGB8888,
        1280,
        720,
        1280 * 4,
        0x0000_7F00_0000_0200,
        req,
    );
    let p_ok = slot.call_ring3(req, None).map_err(|_| "win_present_call")?;
    let p_rep = Ring3WindowSurfaceReply::decode(&p_ok.payload).ok_or("win_present_decode")?;
    if p_ok.status != 0
        || p_rep.cpl != 3
        || !p_rep.accepted
        || p_rep.row_bytes != 5120
        || p_rep.total_bytes != 3_686_400
        || p_rep.page_count != 901
    {
        return Err("win_present_mismatch");
    }

    // 2. Adversarial window geometries must fail closed inside Ring 3 (-EINVAL).
    for (fmt, w, h, stride, gva) in [
        (
            WINDOW_FMT_ARGB8888,
            0u32,
            720u32,
            5120u32,
            0x0000_1000_0000u64,
        ),
        (WINDOW_FMT_ARGB8888, 4096, 720, 4096 * 4, 0x0000_1000_0000),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4 - 4,
            0x0000_1000_0000,
        ),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4,
            0x0000_8000_0000_0000,
        ),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4,
            0x0000_7FFF_FFFF_F000,
        ),
        (2, 640, 480, 640 * 4, 0x0000_1000_0000),
    ] {
        Ring3WindowSurfaceReply::encode_present_request(fmt, w, h, stride, gva, req);
        let rej = slot.call_ring3(req, None).map_err(|_| "win_rej_call")?;
        let r = Ring3WindowSurfaceReply::decode(&rej.payload).ok_or("win_rej_decode")?;
        if rej.status != EINVAL as i32 || r.cpl != 3 || r.accepted {
            return Err("win_bad_geometry_not_rejected");
        }
    }

    // 3. Input event FIFO push/poll + 32-slot full backpressure (-EAGAIN) + clean drain.
    let sample_events = [
        0x0100_0000_0010_0020u64,
        0x0200_0000_0000_001Eu64,
        0x0300_0000_0040_0080u64,
    ];
    for &ev in &sample_events {
        Ring3WindowEventReply::encode_push_event(ev, req);
        let pr = slot.call_ring3(req, None).map_err(|_| "win_push_call")?;
        let rep = Ring3WindowEventReply::decode(&pr.payload).ok_or("win_push_decode")?;
        if pr.status != 0 || rep.cpl != 3 || rep.event != ev {
            return Err("win_push_mismatch");
        }
    }
    for &expected_ev in &sample_events {
        Ring3WindowEventReply::encode_poll_event(req);
        let po = slot.call_ring3(req, None).map_err(|_| "win_poll_call")?;
        let rep = Ring3WindowEventReply::decode(&po.payload).ok_or("win_poll_decode")?;
        if po.status != 0 || rep.cpl != 3 || rep.event != expected_ev {
            return Err("win_poll_fifo_mismatch");
        }
    }
    // Empty poll must return 0 (HC_WINDOW_POLL_EVENT idle).
    Ring3WindowEventReply::encode_poll_event(req);
    let empty = slot
        .call_ring3(req, None)
        .map_err(|_| "win_empty_poll_call")?;
    let empty_rep = Ring3WindowEventReply::decode(&empty.payload).ok_or("win_empty_poll_decode")?;
    if empty.status != 0 || empty_rep.event != 0 || empty_rep.pending_count != 0 {
        return Err("win_empty_poll_mismatch");
    }

    // Fill all 32 slots and confirm 33rd returns -EAGAIN with dropped_count >= 1.
    for i in 1..=(RING3_VMM_WINDOW_EVENT_RING_CAP as u64) {
        Ring3WindowEventReply::encode_push_event(0xAA00_0000 + i, req);
        let pr = slot.call_ring3(req, None).map_err(|_| "win_fill_call")?;
        if pr.status != 0 {
            return Err("win_fill_failed");
        }
    }
    Ring3WindowEventReply::encode_push_event(0xBB00_0001, req);
    let full = slot.call_ring3(req, None).map_err(|_| "win_full_call")?;
    let full_rep = Ring3WindowEventReply::decode(&full.payload).ok_or("win_full_decode")?;
    if full.status != EAGAIN as i32 || full_rep.cpl != 3 || full_rep.dropped_count == 0 {
        return Err("win_full_not_eagain");
    }
    for i in 1..=(RING3_VMM_WINDOW_EVENT_RING_CAP as u64) {
        Ring3WindowEventReply::encode_poll_event(req);
        let po = slot.call_ring3(req, None).map_err(|_| "win_drain_call")?;
        let rep = Ring3WindowEventReply::decode(&po.payload).ok_or("win_drain_decode")?;
        if po.status != 0 || rep.event != 0xAA00_0000 + i {
            return Err("win_drain_mismatch");
        }
    }

    Ok((p_rep.page_count, p_rep.total_bytes, full_rep.dropped_count))
}

struct VerifySuiteSummary {
    usable_ram: u64,
    cmd_fnv: u32,
    notifies: u32,
    vq_read: u64,
    vq_write: u64,
    gpa4k: u64,
    gpa5l: u64,
    win_pages: u32,
    win_bytes: u64,
    ev_dropped: u32,
}

pub(crate) fn verify_json(body: &str) -> (u16, String) {
    if !ring3_ready() {
        return (503, push_err_json("ring3_not_ready"));
    }
    let fault_tag = extract_json_str_cow(body, "fault").unwrap_or_default();
    let Some(fault) = parse_vmm_fault_tag(fault_tag.as_ref()) else {
        return (400, push_err_json("invalid_fault_tag"));
    };

    let mut slot = VMM_SVC.lock();
    let (instance_id, vmm_cr3) = match slot.ensure_persistent_started() {
        Ok(info) => info,
        Err(err) => return (500, push_err_json(&err)),
    };

    if fault != Ring3FaultInjection::None {
        return run_fault_probe(&mut slot, fault);
    }

    let mut req = core::mem::take(&mut slot.req_scratch);
    let res = (|| -> Result<VerifySuiteSummary, &'static str> {
        let (usable_ram, cmd_fnv) = verify_boot_params_suite(&mut slot, &mut req)?;
        let (notifies, vq_read, vq_write) = verify_virtio_suite(&mut slot, &mut req)?;
        let (gpa4k, gpa5l) = verify_gva_walk_suite(&mut slot, &mut req)?;
        let (win_pages, win_bytes, ev_dropped) =
            verify_window_transport_suite(&mut slot, &mut req)?;
        Ok(VerifySuiteSummary {
            usable_ram,
            cmd_fnv,
            notifies,
            vq_read,
            vq_write,
            gpa4k,
            gpa5l,
            win_pages,
            win_bytes,
            ev_dropped,
        })
    })();
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }

    let s = match res {
        Ok(v) => v,
        Err(tag) => return (500, push_err_json(tag)),
    };

    let kernel_cr3 = process::current_root();
    let mut out = String::with_capacity(512);
    out.push_str("{\"ok\":true,\"cpl\":3,\"instance_id\":");
    write_u64_dec_into(&mut out, instance_id);
    out.push_str(",\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"vmm_cr3\":\"");
    push_hex_u64_0x16(&mut out, vmm_cr3);
    out.push_str("\",\"distinct_cr3\":");
    push_bool(&mut out, vmm_cr3 != 0 && vmm_cr3 != kernel_cr3);
    out.push_str(",\"boot_params_ok\":true,\"usable_ram_bytes\":");
    write_u64_dec_into(&mut out, s.usable_ram);
    out.push_str(",\"cmdline_fnv32\":");
    write_u64_dec_into(&mut out, u64::from(s.cmd_fnv));
    out.push_str(",\"virtio_ok\":true,\"virtio_notifies\":");
    write_u64_dec_into(&mut out, u64::from(s.notifies));
    out.push_str(",\"virtq_readable_bytes\":");
    write_u64_dec_into(&mut out, s.vq_read);
    out.push_str(",\"virtq_writable_bytes\":");
    write_u64_dec_into(&mut out, s.vq_write);
    out.push_str(",\"gva_walk_ok\":true,\"gva_4k_gpa\":\"");
    push_hex_u64_0x16(&mut out, s.gpa4k);
    out.push_str("\",\"gva_la57_gpa\":\"");
    push_hex_u64_0x16(&mut out, s.gpa5l);
    out.push_str("\",\"window_transport_ok\":true,\"window_page_count\":");
    write_u64_dec_into(&mut out, u64::from(s.win_pages));
    out.push_str(",\"window_total_bytes\":");
    write_u64_dec_into(&mut out, s.win_bytes);
    out.push_str(",\"window_events_dropped\":");
    write_u64_dec_into(&mut out, u64::from(s.ev_dropped));
    out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0,\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push('}');
    (200, out)
}
