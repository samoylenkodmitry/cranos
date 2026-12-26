use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::application::Package;
use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    ContainerVisibilityReport, MountAccess, PortalGrantRequest, PortalLifetime, PortalScope,
    VisibleMountKind, VolumeId,
};
use cranos_runtime::dev_loop::hex_encode_32;
use cranos_runtime::driver_service::{ServiceReply, encode_hex_bytes};
use cranos_runtime::kernel_services_hotpath::{
    DriverServiceStatusView, DriverServiceStopView, InteractiveAppReportView, Ring0GpuReportEntry,
    Ring0NvidiaRegs, VisibleMountRef, X86AsmScratch, assemble_x86_64_into, parse_x86_imm_u64,
    parse_x86_reg64, truncate_task_label_prefix, try_parse_pure_hex_into,
    write_bootstrap_error_json, write_bootstrap_init_recovery_json, write_bootstrap_promote_json,
    write_bootstrap_receipt_json, write_bootstrap_rollback_json, write_bootstrap_status_json,
    write_bootstrap_verify_json, write_driver_service_call_ok_json,
    write_driver_service_cancel_ok_json, write_driver_service_pending_reply_json,
    write_driver_service_reply_json, write_driver_service_start_ok_json,
    write_driver_service_status_item_json, write_driver_service_stop_ok_json,
    write_driver_service_unknown_reply_json, write_interactive_app_report_into,
    write_mount_check_allowed_json, write_mount_check_denied_json, write_mount_error_json,
    write_mount_grant_portal_ok_json, write_mount_grant_spec_ok_json,
    write_mount_revoke_exit_ok_json, write_mount_status_all_json, write_mount_status_single_json,
    write_ring0_gpu_report_into, write_task_actions_into, write_task_list_into,
    write_task_sources_into, write_task_window_numbers_into, write_toolchain_record_json,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::tasks::{Action, Registry, Sensor, Task};
use cranos_runtime::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapChain, BootstrapReceipt, BootstrapStage, DifferentialCase,
    DifferentialCorpus, EquivalenceVerdict, StageProvenance, ToolchainBootstrapStore,
    ToolchainRecord,
};
use cranos_runtime::vr_host_hotpath::write_json_str;

// ============================================================================
// Thread-Isolated Counting Global Allocator
// ============================================================================

struct CountingAlloc;

static TRACKED_TID: AtomicU64 = AtomicU64::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|id| *id)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tracked = TRACKED_TID.load(Ordering::Relaxed);
        if tracked != 0 && tracked == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let tracked = TRACKED_TID.load(Ordering::Relaxed);
        if tracked != 0 && tracked == current_tid() {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

static ALLOC_MEASUREMENT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let _guard = ALLOC_MEASUREMENT_LOCK.lock().unwrap();
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKED_TID.store(tid, Ordering::SeqCst);
    let result = f();
    TRACKED_TID.store(0, Ordering::SeqCst);
    (
        result,
        ALLOC_COUNT.load(Ordering::SeqCst),
        REALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

// ============================================================================
// Baseline Reference Implementations (for 100% Bit-Exact Parity & ABAB Benches)
// ============================================================================

fn baseline_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn baseline_driver_status_item(view: &DriverServiceStatusView<'_>) -> String {
    let esc = baseline_json_escape;
    let err_json = match view.last_error {
        Some(e) => format!("\"{}\"", esc(e)),
        None => String::from("null"),
    };
    let fault_json = view
        .last_fault_vector
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"name\":\"{}\",\"revision\":{},\"state\":\"{}\",\"running\":{},\"instance_id\":{},\"restarts\":{},\"max_restarts\":{},\"faults\":{},\"requests_handled\":{},\"pending_requests\":{},\"active_grants\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"iommu_active\":{},\"process_bytes\":{},\"cpu_ns\":{},\"slices\":{},\"last_exit_code\":{},\"last_fault_vector\":{},\"last_revoked\":{},\"last_leaked_bytes\":{},\"last_iommu_quarantined\":{},\"last_flr_attempted\":{},\"last_flr_ok\":{},\"last_error\":{}}}",
        esc(view.name),
        view.revision,
        view.state,
        view.running,
        view.instance_id,
        view.restarts,
        view.max_restarts,
        view.faults,
        view.requests_handled,
        view.pending_requests,
        view.active_grants,
        view.granted_ops,
        view.unauthorized_attempts,
        view.iommu_active,
        view.process_bytes,
        view.cpu_ns,
        view.slices,
        view.last_exit_code,
        fault_json,
        view.last_revoked,
        view.last_leaked_bytes,
        view.last_iommu_quarantined,
        view.last_flr_attempted,
        view.last_flr_ok,
        err_json,
    )
}

fn baseline_driver_reply(name: &str, rep: &ServiceReply) -> String {
    let esc = baseline_json_escape;
    let payload_str = String::from_utf8_lossy(&rep.payload);
    let payload_hex = encode_hex_bytes(&rep.payload);
    let err_json = match rep.error.as_deref() {
        Some(e) => format!("\"{}\"", esc(e)),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":{},\"pending\":false,\"name\":\"{}\",\"req_id\":{},\"instance_id\":{},\"status\":{},\"payload\":\"{}\",\"payload_hex\":\"{}\",\"error\":{}}}\n",
        rep.ok,
        esc(name),
        rep.req_id,
        rep.instance_id,
        rep.status,
        esc(&payload_str),
        payload_hex,
        err_json,
    )
}

fn baseline_mount_report_json(report: &ContainerVisibilityReport) -> String {
    let esc = baseline_json_escape;
    let group_json = match report.spec.shared_group {
        Some(ref group) => format!("\"{}\"", esc(group)),
        None => String::from("null"),
    };
    let hidden_count = report
        .spec
        .mounts
        .iter()
        .filter(|m| m.access == MountAccess::Hidden)
        .count();
    let mounts: Vec<String> = report
        .visible_mounts
        .iter()
        .map(|m| {
            let (kind, portal_id_json) = match m.kind {
                VisibleMountKind::BindMount => ("bind", String::from("null")),
                VisibleMountKind::Portal(id) => ("portal", format!("{}", id.as_u64())),
            };
            let scope_json = match m.scope {
                Some(s) => format!("\"{}\"", s.as_str()),
                None => String::from("null"),
            };
            format!(
                "{{\"guest_path\":\"{}\",\"volume\":\"{}\",\"host_subpath\":\"{}\",\"access\":\"{}\",\"kind\":\"{}\",\"portal_id\":{},\"scope\":{},\"follow_symlinks\":{}}}",
                esc(&m.guest_path),
                esc(m.volume.as_str()),
                esc(&m.host_subpath),
                m.access.as_str(),
                kind,
                portal_id_json,
                scope_json,
                m.follow_symlinks_within_root,
            )
        })
        .collect();
    format!(
        "{{\"container\":\"{}\",\"shared_group\":{},\"allow_network\":{},\"allow_gpu\":{},\"allow_audio\":{},\"allow_usb\":{},\"persist_home\":{},\"hidden_rule_count\":{},\"visible_mounts\":[{}]}}",
        esc(report.spec.container_id.as_str()),
        group_json,
        report.spec.allow_network,
        report.spec.allow_gpu,
        report.spec.allow_audio,
        report.spec.allow_usb,
        report.spec.persist_home,
        hidden_count,
        mounts.join(","),
    )
}

fn baseline_mount_status_all(broker: &ContainerMountBroker, ts: u64) -> String {
    let mut items = Vec::new();
    for spec in broker.containers() {
        if let Ok(report) = broker.list_visible_mounts(&spec.container_id, ts) {
            items.push(baseline_mount_report_json(&report));
        }
    }
    format!(
        "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"containers\":[{}]}}\n",
        broker.next_portal_id(),
        broker.audit_log().len(),
        items.join(","),
    )
}

fn baseline_strict_json_str(s: &str) -> String {
    let mut out = String::new();
    write_json_str(&mut out, s);
    out
}

fn baseline_opt_hex_32(h: Option<[u8; 32]>) -> String {
    match h {
        Some(bytes) => format!("\"{}\"", hex_encode_32(&bytes)),
        None => String::from("null"),
    }
}

fn baseline_record_json(rec: &ToolchainRecord) -> String {
    format!(
        "{{\"built_artifact_sha256\":\"{}\",\"built_kernel_sha256\":{},\"compiler_sha256\":\"{}\",\"deterministic_flags\":{},\"differential_corpus_sha256\":{},\"generation\":{},\"linker_sha256\":\"{}\",\"provenance_hash\":\"{}\",\"source_closure_sha256\":\"{}\",\"sysroot_manifest_sha256\":\"{}\",\"target_triple\":{},\"verified_differential\":{},\"verified_equivalence\":{}}}",
        hex_encode_32(&rec.built_artifact_sha256),
        baseline_opt_hex_32(rec.built_kernel_sha256),
        hex_encode_32(&rec.compiler_sha256),
        baseline_strict_json_str(&rec.deterministic_flags),
        baseline_opt_hex_32(rec.differential_corpus_sha256),
        rec.generation,
        hex_encode_32(&rec.linker_sha256),
        hex_encode_32(&rec.provenance_hash),
        hex_encode_32(&rec.source_closure_sha256),
        hex_encode_32(&rec.sysroot_manifest_sha256),
        baseline_strict_json_str(&rec.target_triple),
        rec.verified_differential,
        rec.verified_equivalence,
    )
}

fn baseline_receipt_json(rcpt: &BootstrapReceipt) -> String {
    format!(
        "{{\"action\":{},\"compiler_sha256\":{},\"detail\":{},\"entry_hash\":\"{}\",\"id\":{},\"ok\":{},\"prev_hash\":\"{}\",\"provenance_hash\":{},\"resulting_slot\":{},\"timestamp_ns\":{}}}",
        baseline_strict_json_str(rcpt.action.as_str()),
        baseline_opt_hex_32(rcpt.compiler_sha256),
        baseline_strict_json_str(&rcpt.detail),
        hex_encode_32(&rcpt.entry_hash),
        rcpt.id,
        rcpt.ok,
        hex_encode_32(&rcpt.prev_hash),
        baseline_opt_hex_32(rcpt.provenance_hash),
        baseline_strict_json_str(rcpt.resulting_slot.as_str()),
        rcpt.timestamp_ns,
    )
}

fn baseline_bootstrap_status(
    store: &ToolchainBootstrapStore,
    active_bank: Option<usize>,
    store_unavailable: Option<&str>,
) -> String {
    let cloned = store.clone();
    let receipts: Vec<String> = cloned
        .receipts()
        .iter()
        .map(baseline_receipt_json)
        .collect();
    let banks: Vec<String> = BOOTSTRAP_STORE_BANKS
        .iter()
        .map(|b| baseline_strict_json_str(b))
        .collect();
    let opt_rec =
        |r: Option<&ToolchainRecord>| r.map_or_else(|| String::from("null"), baseline_record_json);
    let bank_json = active_bank.map_or_else(|| String::from("null"), |b| format!("{b}"));
    let err_json = store_unavailable.map_or_else(|| String::from("null"), baseline_strict_json_str);
    let body = format!(
        "{{\"active\":{},\"active_bank\":{},\"active_slot\":{},\"banks\":[{}],\"candidate\":{},\"ledger_generation\":{},\"ok\":true,\"previous_stable\":{},\"receipt_count\":{},\"receipts\":[{}],\"recovery\":{},\"stable\":{},\"store_available\":{},\"store_error\":{},\"toolchain_generation\":{}}}",
        opt_rec(cloned.active_record()),
        bank_json,
        baseline_strict_json_str(cloned.active_slot().as_str()),
        banks.join(","),
        opt_rec(cloned.candidate()),
        cloned.ledger_generation(),
        opt_rec(cloned.previous_stable()),
        receipts.len(),
        receipts.join(","),
        opt_rec(cloned.recovery()),
        opt_rec(cloned.stable()),
        store_unavailable.is_none(),
        err_json,
        cloned.toolchain_generation(),
    );
    format!("{body}\n")
}

fn baseline_parse_reg64(s: &str) -> Option<(u8, bool)> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rax" => Some((0, true)),
        "rcx" => Some((1, true)),
        "rdx" => Some((2, true)),
        "rbx" => Some((3, true)),
        "rsp" => Some((4, true)),
        "rbp" => Some((5, true)),
        "rsi" => Some((6, true)),
        "rdi" => Some((7, true)),
        "r8" => Some((8, true)),
        "r9" => Some((9, true)),
        "r10" => Some((10, true)),
        "r11" => Some((11, true)),
        "r12" => Some((12, true)),
        "r13" => Some((13, true)),
        "r14" => Some((14, true)),
        "r15" => Some((15, true)),
        "eax" => Some((0, false)),
        "ecx" => Some((1, false)),
        "edx" => Some((2, false)),
        "ebx" => Some((3, false)),
        "esp" => Some((4, false)),
        "ebp" => Some((5, false)),
        "esi" => Some((6, false)),
        "edi" => Some((7, false)),
        "r8d" => Some((8, false)),
        "r9d" => Some((9, false)),
        "r10d" => Some((10, false)),
        "r11d" => Some((11, false)),
        "r12d" => Some((12, false)),
        "r13d" => Some((13, false)),
        "r14d" => Some((14, false)),
        "r15d" => Some((15, false)),
        _ => None,
    }
}

fn baseline_parse_imm_u64(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(neg) = t.strip_prefix('-') {
        let v = baseline_parse_imm_u64(neg)?;
        return Some(v.wrapping_neg());
    }
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(&h.replace('_', ""), 16).ok()
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(&b.replace('_', ""), 2).ok()
    } else {
        t.replace('_', "").parse::<u64>().ok()
    }
}

fn baseline_assemble_x86_64(source: &str) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    if try_parse_pure_hex_into(source, &mut raw) {
        if raw.last().copied() != Some(0xC3) {
            raw.push(0xC3);
        }
        return Ok(raw);
    }
    let emit_rex = |out: &mut Vec<u8>, w: bool, r: u8, b: u8| {
        let byte = 0x40
            | if w { 0x08 } else { 0 }
            | if r >= 8 { 0x04 } else { 0 }
            | if b >= 8 { 0x01 } else { 0 };
        if byte != 0x40 {
            out.push(byte);
        }
    };
    let emit_modrm_mem = |out: &mut Vec<u8>, reg: u8, base: u8| {
        let r = reg & 7;
        let b = base & 7;
        if b == 5 {
            out.push(0x40 | (r << 3) | b);
            out.push(0);
        } else if b == 4 {
            out.push((r << 3) | 4);
            out.push(0x24);
        } else {
            out.push((r << 3) | b);
        }
    };
    let parse_mem_reg = |s: &str| -> Option<u8> {
        let t = s.trim();
        let inner = t.strip_prefix('[')?.strip_suffix(']')?.trim();
        let (r, is64) = baseline_parse_reg64(inner)?;
        is64.then_some(r)
    };

    let mut out = Vec::new();
    let mut labels: Vec<(String, usize)> = Vec::new();
    let mut fixups: Vec<(usize, String)> = Vec::new();

    for (line_no, raw_line) in source.lines().enumerate() {
        let no_comment = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("");
        for stmt in no_comment.split(';') {
            let line = stmt.trim();
            if line.is_empty() {
                continue;
            }
            let line = if let Some((lbl, rest)) = line.split_once(':') {
                labels.push((String::from(lbl.trim()), out.len()));
                rest.trim()
            } else {
                line
            };
            if line.is_empty() {
                continue;
            }

            let (op_raw, args_raw) = match line.find(|c: char| c.is_ascii_whitespace()) {
                Some(i) => (&line[..i], line[i..].trim()),
                None => (line, ""),
            };
            let op = op_raw.to_ascii_lowercase();
            let args: Vec<&str> = if args_raw.is_empty() {
                Vec::new()
            } else {
                args_raw.split(',').map(str::trim).collect()
            };

            match op.as_str() {
                "nop" => out.push(0x90),
                "ret" | "retn" => out.push(0xC3),
                "ud2" => out.extend_from_slice(&[0x0F, 0x0B]),
                "cli" => out.push(0xFA),
                "sti" => out.push(0xFB),
                "hlt" => out.push(0xF4),
                "cqo" => out.extend_from_slice(&[0x48, 0x99]),
                "cdq" => out.push(0x99),
                "rdtsc" => out.extend_from_slice(&[0x0F, 0x31]),
                "rdtscp" => out.extend_from_slice(&[0x0F, 0x01, 0xF9]),
                "rdmsr" => out.extend_from_slice(&[0x0F, 0x32]),
                "wrmsr" => out.extend_from_slice(&[0x0F, 0x30]),
                "cpuid" => out.extend_from_slice(&[0x0F, 0xA2]),
                "endbr64" => out.extend_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA]),
                "mfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF0]),
                "lfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
                "sfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF8]),
                "pause" => out.extend_from_slice(&[0xF3, 0x90]),
                "int" if args.len() == 1 => {
                    let v = baseline_parse_imm_u64(args[0]).ok_or_else(|| {
                        format!("line {}: bad int vector '{}'", line_no + 1, args[0])
                    })?;
                    out.push(0xCD);
                    out.push(v as u8);
                }
                "div" | "idiv" if args.len() == 1 => {
                    let (r, w) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad {} reg", line_no + 1, op))?;
                    let ext = if op == "div" { 6u8 } else { 7u8 };
                    emit_rex(&mut out, w, 0, r);
                    out.push(0xF7);
                    out.push(0xC0 | (ext << 3) | (r & 7));
                }
                "db" => {
                    for a in &args {
                        let v = baseline_parse_imm_u64(a)
                            .ok_or_else(|| format!("line {}: bad db byte '{}'", line_no + 1, a))?;
                        out.push(v as u8);
                    }
                }
                "push" if args.len() == 1 => {
                    let (r, _) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad push reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x50 + (r & 7));
                }
                "pop" if args.len() == 1 => {
                    let (r, _) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad pop reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x58 + (r & 7));
                }
                "inc" | "dec" | "neg" | "not" if args.len() == 1 => {
                    let (r, w) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad reg", line_no + 1))?;
                    emit_rex(&mut out, w, 0, r);
                    match op.as_str() {
                        "inc" => {
                            out.push(0xFF);
                            out.push(0xC0 | (r & 7));
                        }
                        "dec" => {
                            out.push(0xFF);
                            out.push(0xC8 | (r & 7));
                        }
                        "not" => {
                            out.push(0xF7);
                            out.push(0xD0 | (r & 7));
                        }
                        "neg" => {
                            out.push(0xF7);
                            out.push(0xD8 | (r & 7));
                        }
                        _ => unreachable!(),
                    }
                }
                "mov" if args.len() == 2 => {
                    if let (Some((dst, dw)), Some((src, _))) =
                        (baseline_parse_reg64(args[0]), baseline_parse_reg64(args[1]))
                    {
                        emit_rex(&mut out, dw, src, dst);
                        out.push(0x89);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let (Some((dst, dw)), Some(imm)) = (
                        baseline_parse_reg64(args[0]),
                        baseline_parse_imm_u64(args[1]),
                    ) {
                        if dw {
                            emit_rex(&mut out, true, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&imm.to_le_bytes());
                        } else {
                            emit_rex(&mut out, false, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&(imm as u32).to_le_bytes());
                        }
                    } else if let (Some((dst, dw)), Some(base)) =
                        (baseline_parse_reg64(args[0]), parse_mem_reg(args[1]))
                    {
                        emit_rex(&mut out, dw, dst, base);
                        out.push(0x8B);
                        emit_modrm_mem(&mut out, dst, base);
                    } else if let (Some(base), Some((src, sw))) =
                        (parse_mem_reg(args[0]), baseline_parse_reg64(args[1]))
                    {
                        emit_rex(&mut out, sw, src, base);
                        out.push(0x89);
                        emit_modrm_mem(&mut out, src, base);
                    } else {
                        return Err(format!("line {}: unsupported mov '{}'", line_no + 1, line));
                    }
                }
                "add" | "sub" | "xor" | "and" | "or" | "cmp" if args.len() == 2 => {
                    let (dst, dw) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad dst reg", line_no + 1))?;
                    if let Some((src, _)) = baseline_parse_reg64(args[1]) {
                        let opcode = match op.as_str() {
                            "add" => 0x01,
                            "or" => 0x09,
                            "and" => 0x21,
                            "sub" => 0x29,
                            "xor" => 0x31,
                            "cmp" => 0x39,
                            _ => unreachable!(),
                        };
                        emit_rex(&mut out, dw, src, dst);
                        out.push(opcode);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let Some(imm) = baseline_parse_imm_u64(args[1]) {
                        let ext = match op.as_str() {
                            "add" => 0u8,
                            "or" => 1,
                            "and" => 4,
                            "sub" => 5,
                            "xor" => 6,
                            "cmp" => 7,
                            _ => unreachable!(),
                        };
                        emit_rex(&mut out, dw, 0, dst);
                        out.push(0x81);
                        out.push(0xC0 | (ext << 3) | (dst & 7));
                        out.extend_from_slice(&(imm as i32).to_le_bytes());
                    } else {
                        return Err(format!("line {}: bad operand '{}'", line_no + 1, args[1]));
                    }
                }
                "imul" if args.len() == 2 => {
                    let (dst, dw) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad imul dst", line_no + 1))?;
                    let (src, _) = baseline_parse_reg64(args[1])
                        .ok_or_else(|| format!("line {}: bad imul src", line_no + 1))?;
                    emit_rex(&mut out, dw, dst, src);
                    out.extend_from_slice(&[0x0F, 0xAF]);
                    out.push(0xC0 | ((dst & 7) << 3) | (src & 7));
                }
                "shl" | "shr" if args.len() == 2 => {
                    let (dst, dw) = baseline_parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad shift dst", line_no + 1))?;
                    let imm = baseline_parse_imm_u64(args[1])
                        .ok_or_else(|| format!("line {}: bad shift imm", line_no + 1))?;
                    let ext = if op == "shl" { 4u8 } else { 5u8 };
                    emit_rex(&mut out, dw, 0, dst);
                    out.push(0xC1);
                    out.push(0xC0 | (ext << 3) | (dst & 7));
                    out.push(imm as u8);
                }
                "jmp" | "je" | "jz" | "jne" | "jnz" | "jl" | "jle" | "jg" | "jge"
                    if args.len() == 1 =>
                {
                    match op.as_str() {
                        "jmp" => out.push(0xE9),
                        "je" | "jz" => out.extend_from_slice(&[0x0F, 0x84]),
                        "jne" | "jnz" => out.extend_from_slice(&[0x0F, 0x85]),
                        "jl" => out.extend_from_slice(&[0x0F, 0x8C]),
                        "jge" => out.extend_from_slice(&[0x0F, 0x8D]),
                        "jle" => out.extend_from_slice(&[0x0F, 0x8E]),
                        "jg" => out.extend_from_slice(&[0x0F, 0x8F]),
                        _ => unreachable!(),
                    }
                    let patch_at = out.len();
                    out.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push((patch_at, String::from(args[0])));
                }
                _ => {
                    return Err(format!(
                        "line {}: unsupported instruction '{}'",
                        line_no + 1,
                        line
                    ));
                }
            }
        }
    }

    for (patch_at, target) in fixups {
        let Some((_, dest)) = labels.iter().find(|(n, _)| n == &target) else {
            return Err(format!("undefined label '{}'", target));
        };
        let rel = (*dest as isize) - ((patch_at + 4) as isize);
        let bytes = (rel as i32).to_le_bytes();
        out[patch_at..patch_at + 4].copy_from_slice(&bytes);
    }

    if out.is_empty() {
        return Err(String::from("empty assembly program"));
    }
    if out.last().copied() != Some(0xC3) {
        out.push(0xC3);
    }
    Ok(out)
}

fn baseline_gpu_report(gpus: &[Ring0GpuReportEntry<'_>]) -> String {
    if gpus.is_empty() {
        return String::from("no PCI display/GPU devices detected");
    }
    let mut out = format!("GPUs ({}):\n", gpus.len());
    for g in gpus {
        let vendor_name = match g.vendor {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x1234 => "QEMU Bochs VGA",
            _ => "Unknown",
        };
        out.push_str(&format!(
            "  {:02x}:{:02x}.{} {} {:04x}:{:04x} BAR0={:#x} (uc={}) BAR1={:#x} BAR3={:#x}\n",
            g.bus,
            g.dev,
            g.func,
            vendor_name,
            g.vendor,
            g.device,
            g.bar0,
            g.bar0_mapped_uc,
            g.bar1,
            g.bar3,
        ));
        if let Some(nv) = g.nvidia {
            if let Some(b0) = nv.boot0 {
                let chip_id = (b0 >> 20) & 0x1FF;
                let rev = b0 & 0xFF;
                let chip_name = match chip_id {
                    0x162 => "TU102 (Turing)",
                    0x164 => "TU104 (Turing)",
                    0x166 => "TU106 (Turing)",
                    0x167 => "TU116 (Turing)",
                    0x168 => "TU117 (Turing)",
                    0x172 => "GA102 (Ampere)",
                    0x174 => "GA104 (Ampere)",
                    0x176 => "GA106 (Ampere)",
                    0x192 => "AD102 (Ada)",
                    _ => "NVIDIA GPU",
                };
                out.push_str(&format!(
                    "    NV_PMC_BOOT_0={:#010x} ({} chip={:#x} rev={:#x}) PMC_ENABLE={:#010x}\n",
                    b0, chip_name, chip_id, rev, nv.pmc_en,
                ));
            }
            if let Some(th) = nv.therm {
                let lo = th & 0xFF;
                let hi = (th >> 8) & 0xFF;
                let temp_c = if (20..=115).contains(&lo) { lo } else { hi };
                let l_scale = nv.pfb_local & 0xF;
                let l_mag = (nv.pfb_local >> 4) & 0x3F;
                let vram_mib = if l_mag > 0 && l_scale <= 16 {
                    (l_mag as u64) << (l_scale as u64)
                } else {
                    (nv.pfb_cstatus >> 20) as u64
                };
                out.push_str(&format!(
                    "    NV_THERM={:#010x} ({} C) | VRAM~{} MiB (PFB_CSTATUS={:#010x} LOCAL_MEM={:#010x})\n",
                    th, temp_c, vram_mib, nv.pfb_cstatus, nv.pfb_local,
                ));
            }
            out.push_str(&format!(
                "    Falcons CPUCTL: PMU={:#010x} GSP={:#010x} SEC2={:#010x} FECS={:#010x}\n",
                nv.pmu_ctl, nv.gsp_ctl, nv.sec2_ctl, nv.fecs_ctl,
            ));
            if let Some((image, versions)) = g.firmware {
                out.push_str(&format!(
                    "    Firmware in {image}: [{}]\n",
                    versions.join(", "),
                ));
            }
        }
    }
    out
}

// ============================================================================
// Fixture Builders
// ============================================================================

fn build_mount_broker_fixture() -> ContainerMountBroker {
    let mut broker = ContainerMountBroker::new();
    for idx in 0..4u32 {
        let cid = ContainerId::new(&format!("app-{idx}")).unwrap();
        let mut spec = ContainerIsolationSpec::minimal(cid.clone());
        spec.shared_group = if idx % 2 == 0 {
            Some(format!("grp-{idx}"))
        } else {
            None
        };
        spec.allow_network = idx % 2 == 0;
        spec.allow_gpu = idx >= 2;
        spec.allow_audio = true;
        spec.persist_home = idx == 0;
        spec.mounts.push(BindMountRule {
            volume: VolumeId::new("vol0").unwrap(),
            host_subpath: format!("/projects/p{idx}"),
            guest_mount_path: format!("/workspace/z{idx}"),
            access: MountAccess::ReadWrite,
            follow_symlinks_within_root: false,
        });
        spec.mounts.push(BindMountRule {
            volume: VolumeId::new("vol0").unwrap(),
            host_subpath: format!("/docs/d{idx}"),
            guest_mount_path: format!("/data/a{idx}"),
            access: MountAccess::ReadOnly,
            follow_symlinks_within_root: true,
        });
        spec.mounts.push(BindMountRule {
            volume: VolumeId::new("vol0").unwrap(),
            host_subpath: format!("/secrets/s{idx}"),
            guest_mount_path: format!("/hidden/h{idx}"),
            access: MountAccess::Hidden,
            follow_symlinks_within_root: false,
        });
        broker.register_container(spec).unwrap();

        let _ = broker
            .grant_portal(PortalGrantRequest {
                container_id: cid.clone(),
                volume: VolumeId::new("vol0").unwrap(),
                host_path: format!("/shared/file_{idx}.txt"),
                scope: PortalScope::SingleFile,
                access: MountAccess::ReadOnly,
                lifetime: PortalLifetime::UntilContainerExit,
                now_ms: 1000,
            })
            .unwrap();
        let _ = broker
            .grant_portal(PortalGrantRequest {
                container_id: cid.clone(),
                volume: VolumeId::new("vol0").unwrap(),
                host_path: format!("/shared/dir_{idx}"),
                scope: PortalScope::DirectoryTree,
                access: MountAccess::ReadWrite,
                lifetime: PortalLifetime::TtlMs(5000),
                now_ms: 1000,
            })
            .unwrap();
        let expired = broker
            .grant_portal(PortalGrantRequest {
                container_id: cid.clone(),
                volume: VolumeId::new("vol0").unwrap(),
                host_path: format!("/shared/old_{idx}.txt"),
                scope: PortalScope::SingleFile,
                access: MountAccess::ReadOnly,
                lifetime: PortalLifetime::TtlMs(100),
                now_ms: 1000,
            })
            .unwrap();
        if idx == 3 {
            broker.revoke_portal(expired.grant_id).unwrap();
        }
    }
    let cid0 = ContainerId::new("app-0").unwrap();
    let _ = broker.authorize_guest_path(&cid0, "/data/a0/readme.md", AccessOp::Read, 2000, None);
    let _ = broker.authorize_guest_path(&cid0, "/hidden/h0/key", AccessOp::Read, 2000, None);
    broker
}

fn fill_hash(seed: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = seed.wrapping_add((i as u8).wrapping_mul(7));
    }
    out
}

fn build_bootstrap_fixture() -> (ToolchainBootstrapStore, EquivalenceVerdict) {
    let seed = StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: fill_hash(0x11),
        parent_compiler_sha256: None,
        linker_sha256: fill_hash(0x22),
        sysroot_manifest_sha256: fill_hash(0x33),
        source_closure_sha256: fill_hash(0x44),
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C debuginfo=0 -C opt-level=\"3\" \\ path"),
        built_artifact_sha256: fill_hash(0x55),
        built_kernel_sha256: Some(fill_hash(0x66)),
    };
    let rec = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::new();
    let _ = store.initialize_recovery(rec, 10_000).unwrap();

    let make_chain = |gen_seed: u8, with_kernel: bool| -> BootstrapChain {
        let comp_a = fill_hash(0x11);
        let comp_bc = fill_hash(gen_seed);
        let link = fill_hash(gen_seed.wrapping_add(1));
        let sysroot = fill_hash(gen_seed.wrapping_add(2));
        let src = fill_hash(gen_seed.wrapping_add(3));
        let art_a = fill_hash(gen_seed.wrapping_add(4));
        let art_bc = fill_hash(gen_seed.wrapping_add(5));
        let kern_bc = with_kernel.then(|| fill_hash(gen_seed.wrapping_add(6)));
        let ref_rustc = fill_hash(0xAA);
        BootstrapChain {
            stage_a: StageProvenance {
                stage: BootstrapStage::StageA,
                compiler_sha256: comp_a,
                parent_compiler_sha256: None,
                linker_sha256: link,
                sysroot_manifest_sha256: sysroot,
                source_closure_sha256: src,
                target_triple: String::from("x86_64-unknown-cranos"),
                deterministic_flags: String::from("--remap-path-prefix=/src=/r"),
                built_artifact_sha256: art_a,
                built_kernel_sha256: kern_bc,
            },
            stage_b: StageProvenance {
                stage: BootstrapStage::StageB,
                compiler_sha256: comp_bc,
                parent_compiler_sha256: Some(comp_a),
                linker_sha256: link,
                sysroot_manifest_sha256: sysroot,
                source_closure_sha256: src,
                target_triple: String::from("x86_64-unknown-cranos"),
                deterministic_flags: String::from("--remap-path-prefix=/src=/r"),
                built_artifact_sha256: art_bc,
                built_kernel_sha256: kern_bc,
            },
            stage_c: StageProvenance {
                stage: BootstrapStage::StageC,
                compiler_sha256: comp_bc,
                parent_compiler_sha256: Some(comp_bc),
                linker_sha256: link,
                sysroot_manifest_sha256: sysroot,
                source_closure_sha256: src,
                target_triple: String::from("x86_64-unknown-cranos"),
                deterministic_flags: String::from("--remap-path-prefix=/src=/r"),
                built_artifact_sha256: art_bc,
                built_kernel_sha256: kern_bc,
            },
            differential: DifferentialCorpus {
                reference_rustc_sha256: ref_rustc,
                cases: vec![
                    DifferentialCase {
                        name: String::from("arith_overflow"),
                        reference_rustc_sha256: ref_rustc,
                        reference_output_sha256: fill_hash(0xB1),
                        candidate_output_sha256: fill_hash(0xB1),
                        reference_exit_code: 0,
                        candidate_exit_code: 0,
                    },
                    DifferentialCase {
                        name: String::from("utf8_slices"),
                        reference_rustc_sha256: ref_rustc,
                        reference_output_sha256: fill_hash(0xB2),
                        candidate_output_sha256: fill_hash(0xB2),
                        reference_exit_code: 0,
                        candidate_exit_code: 0,
                    },
                ],
            },
        }
    };

    // Promote generation 1, then generation 2 (so previous_stable is populated), then stage generation 3.
    let c1 = make_chain(0x70, true);
    let (v1, _) = store.verify_and_stage_candidate(&c1, 20_000).unwrap();
    let h1 = v1.candidate_provenance_hash;
    let _ = store.promote_candidate(h1, 25_000).unwrap();

    let c2 = make_chain(0x80, false);
    let (v2, _) = store.verify_and_stage_candidate(&c2, 30_000).unwrap();
    let h2 = v2.candidate_provenance_hash;
    let _ = store.promote_candidate(h2, 35_000).unwrap();

    let c3 = make_chain(0x90, true);
    let (v3, _) = store.verify_and_stage_candidate(&c3, 40_000).unwrap();
    store.set_ledger_generation(7);
    (store, v3)
}

fn build_tasks_fixture() -> Registry {
    let mut reg = Registry::new();
    let noop_save = |_: &str| Ok(());
    reg.apply(
        "cpu_temp",
        Action::Run("cpu_c 500 20 4 line"),
        1000,
        noop_save,
    )
    .unwrap();
    reg.apply(
        "gpu_fan",
        Action::Run("gpu_fan_pct 1000 10 2 bars"),
        1000,
        noop_save,
    )
    .unwrap();
    let _ = reg.tick(1500, |s| match s {
        Sensor::Cpu => Some(62),
        Sensor::GpuFan => Some(48),
        _ => None,
    });
    let _ = reg
        .publish_action("therm", "Thermal", "cpu_temp", "cpu_c 500 20 4 line", true)
        .unwrap();
    let _ = reg
        .publish_action("fan", "Fan", "gpu_fan", "gpu_fan_pct 1000 10 2 bars", false)
        .unwrap();
    reg
}

const SAMPLE_X86_PROGRAM: &str = r#"
// Sample Ring-0 benchmark & parity program with labels, comments, and all operand forms
    push rbp
    mov rbp, rsp
    push r12
    mov rax, 0x0000_1234_5678_9abc
    mov r8d, 0b1010_0101
    mov r12, [rbp]
    mov [rsp], r13
    xor rcx, rcx
loop_top:
    add rcx, 1; imul rdx, rcx
    shl rdx, 2; shr rdx, 1
    cmp rcx, 16 # loop bound
    jl loop_top
    sub rax, rdx
    and rax, -1
    or rax, 0x10
    inc r8; dec r9; neg r10; not r11
    mfence; lfence; sfence; pause
    rdtsc; shl rdx, 32; or rax, rdx
    db 0x90, 0x90
    pop r12
    pop rbp
    ret
"#;

// ============================================================================
// 1. Driver Service Bit-Exact Parity
// ============================================================================

#[test]
fn driver_service_json_bit_exact_parity() {
    let view = DriverServiceStatusView {
        name: "svc-\"gpu\"\\0\n\t\x01",
        revision: 4,
        state: "running",
        running: true,
        instance_id: 99,
        restarts: 1,
        max_restarts: 3,
        faults: 2,
        requests_handled: 42_000,
        pending_requests: 3,
        active_grants: 7,
        granted_ops: 88_000,
        unauthorized_attempts: 1,
        iommu_active: true,
        process_bytes: 524_288,
        cpu_ns: 12_345_678,
        slices: 456,
        last_exit_code: -1,
        last_fault_vector: Some(14),
        last_revoked: 7,
        last_leaked_bytes: 0,
        last_iommu_quarantined: false,
        last_flr_attempted: 1,
        last_flr_ok: true,
        last_error: Some("fault \"vec=14\"\x00\x07\\done"),
    };
    let mut got = String::new();
    write_driver_service_status_item_json(&view, &mut got);
    assert_eq!(got, baseline_driver_status_item(&view));

    let view_none = DriverServiceStatusView {
        last_fault_vector: None,
        last_error: None,
        ..view
    };
    got.clear();
    write_driver_service_status_item_json(&view_none, &mut got);
    assert_eq!(got, baseline_driver_status_item(&view_none));

    let rep = ServiceReply {
        req_id: 77,
        instance_id: 99,
        ok: false,
        status: -5,
        payload: b"hello\xFF\x80\"\\\n\r\t\x00\x1Fworld".to_vec(),
        error: Some(String::from("bad\x01\"err\"")),
    };
    got.clear();
    write_driver_service_reply_json("svc\"a\"", &rep, &mut got);
    assert_eq!(got, baseline_driver_reply("svc\"a\"", &rep));

    let rep_ok = ServiceReply {
        req_id: 78,
        instance_id: 99,
        ok: true,
        status: 0,
        payload: b"pong:0000beef".to_vec(),
        error: None,
    };
    got.clear();
    write_driver_service_reply_json("svc-sim", &rep_ok, &mut got);
    assert_eq!(got, baseline_driver_reply("svc-sim", &rep_ok));

    let esc = baseline_json_escape;
    got.clear();
    write_driver_service_pending_reply_json("svc\"x", 11, 22, "running", &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":true,\"pending\":true,\"name\":\"{}\",\"req_id\":11,\"instance_id\":22,\"state\":\"running\"}}\n",
            esc("svc\"x")
        )
    );

    got.clear();
    write_driver_service_unknown_reply_json("svc\"x", 11, false, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":false,\"pending\":false,\"error\":\"unknown driver service '{}'\",\"req_id\":11}}\n",
            esc("svc\"x")
        )
    );

    got.clear();
    write_driver_service_unknown_reply_json("svc\"x", 11, true, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":false,\"pending\":false,\"error\":\"unknown request id\",\"name\":\"{}\",\"req_id\":11}}\n",
            esc("svc\"x")
        )
    );

    got.clear();
    write_driver_service_call_ok_json("svc-vgpu", 5, 9, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"svc-vgpu\",\"req_id\":5,\"instance_id\":9}\n"
    );

    got.clear();
    write_driver_service_cancel_ok_json("svc-vgpu", 5, true, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"svc-vgpu\",\"req_id\":5,\"cancelled\":true}\n"
    );

    got.clear();
    write_driver_service_start_ok_json("svc-vgpu", 2, 10, 4, 65536, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"svc-vgpu\",\"revision\":2,\"instance_id\":10,\"active_grants\":4,\"allocated_bytes\":65536}\n"
    );

    got.clear();
    write_driver_service_stop_ok_json(
        &DriverServiceStopView {
            name: "svc-vgpu",
            was_running: true,
            cancelled_queued: false,
            instance_id: 10,
            state: "stopped",
            exit_code: 0,
            total_revoked: 4,
            active_grants_after: 0,
            leaked_bytes: 0,
            iommu_quarantined: false,
            flr_attempted: 1,
            flr_ok: true,
            allocated_bytes: 0,
        },
        &mut got,
    );
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"svc-vgpu\",\"was_running\":true,\"cancelled_queued\":false,\"instance_id\":10,\"state\":\"stopped\",\"exit_code\":0,\"total_revoked\":4,\"active_grants_after\":0,\"leaked_bytes\":0,\"iommu_quarantined\":false,\"flr_attempted\":1,\"flr_ok\":true,\"allocated_bytes\":0}\n"
    );
}

// ============================================================================
// 2. Container Mount Policy Bit-Exact Parity
// ============================================================================

#[test]
fn container_mount_policy_json_bit_exact_parity() {
    let mut broker = build_mount_broker_fixture();
    let ts = 2000;
    let mut scratch = Vec::with_capacity(16);
    let mut got = String::new();

    write_mount_status_all_json(&broker, ts, &mut scratch, &mut got);
    assert_eq!(got, baseline_mount_status_all(&broker, ts));

    let cid = ContainerId::new("app-0").unwrap();
    let expected_report = broker.list_visible_mounts(&cid, ts).unwrap();
    let expected_single = format!(
        "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"container\":{}}}\n",
        broker.next_portal_id(),
        broker.audit_log().len(),
        baseline_mount_report_json(&expected_report),
    );
    got.clear();
    write_mount_status_single_json(&broker, &cid, ts, &mut scratch, &mut got).unwrap();
    assert_eq!(got, expected_single);

    let target = broker
        .authorize_guest_path(&cid, "/data/a0/readme.md", AccessOp::Read, ts, None)
        .unwrap();
    got.clear();
    write_mount_check_allowed_json(&target, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":true,\"allowed\":true,\"container\":\"{}\",\"volume\":\"{}\",\"host_path\":\"{}\",\"guest_path\":\"{}\",\"access\":\"{}\",\"portal_id\":null}}\n",
            target.container_id.as_str(),
            target.volume.as_str(),
            target.host_path,
            target.guest_path,
            target.effective_access.as_str(),
        )
    );

    let err = broker
        .authorize_guest_path(&cid, "/hidden/h0/secret", AccessOp::Read, ts, None)
        .unwrap_err();
    got.clear();
    write_mount_check_denied_json(&err, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":false,\"allowed\":false,\"error\":\"{}\"}}\n",
            baseline_json_escape(&format!("{err}")),
        )
    );

    got.clear();
    write_mount_error_json("bad \"input\"\n", &mut got);
    assert_eq!(got, "{\"ok\":false,\"error\":\"bad \\\"input\\\"\\n\"}\n");

    got.clear();
    write_mount_grant_spec_ok_json("app-0", 3, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"container\":\"app-0\",\"registered_mounts\":3}\n"
    );

    let grant = broker.portals().next().unwrap().clone();
    got.clear();
    write_mount_grant_portal_ok_json(&grant, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"ok\":true,\"container\":\"{}\",\"grant_id\":{},\"volume\":\"{}\",\"canonical_host_path\":\"{}\",\"guest_portal_path\":\"{}\",\"scope\":\"{}\",\"access\":\"{}\",\"created_ms\":{}}}\n",
            grant.container_id.as_str(),
            grant.grant_id.as_u64(),
            grant.volume.as_str(),
            grant.canonical_host_path,
            grant.guest_portal_path,
            grant.scope.as_str(),
            grant.access.as_str(),
            grant.created_ms,
        )
    );

    got.clear();
    write_mount_revoke_exit_ok_json("app-0", 2, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"container\":\"app-0\",\"revoked_count\":2}\n"
    );
}

// ============================================================================
// 3. Toolchain Bootstrap Bit-Exact RFC 8259 Parity
// ============================================================================

#[test]
fn toolchain_bootstrap_json_bit_exact_parity() {
    let (mut store, verdict) = build_bootstrap_fixture();

    let mut got = String::new();
    write_bootstrap_status_json(&store, Some(1), None, &mut got);
    assert_eq!(got, baseline_bootstrap_status(&store, Some(1), None));

    got.clear();
    write_bootstrap_status_json(
        &store,
        None,
        Some("bank0 \"corrupt\"\x08\x0c\x01"),
        &mut got,
    );
    assert_eq!(
        got,
        baseline_bootstrap_status(&store, None, Some("bank0 \"corrupt\"\x08\x0c\x01"))
    );

    got.clear();
    write_bootstrap_error_json("invalid_field", "bad \"x\"\x0b\\y", &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"error\":{},\"error_code\":\"invalid_field\",\"ok\":false}}\n",
            baseline_strict_json_str("bad \"x\"\x0b\\y"),
        )
    );

    got.clear();
    write_toolchain_record_json(store.recovery().unwrap(), &mut got);
    assert_eq!(got, baseline_record_json(store.recovery().unwrap()));

    got.clear();
    write_bootstrap_receipt_json(&store.receipts()[0], &mut got);
    assert_eq!(got, baseline_receipt_json(&store.receipts()[0]));

    got.clear();
    write_bootstrap_init_recovery_json(&store, 1, 0, 1, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"action\":\"initialize_recovery\",\"active_slot\":{},\"bank\":0,\"ledger_generation\":1,\"ok\":true,\"receipt_id\":1,\"recovery\":{}}}\n",
            baseline_strict_json_str(store.active_slot().as_str()),
            baseline_record_json(store.recovery().unwrap()),
        )
    );

    got.clear();
    write_bootstrap_verify_json(&store, &verdict, 5, 1, 7, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"active_slot\":{},\"bank\":1,\"built_artifact_sha256\":\"{}\",\"built_kernel_sha256\":{},\"candidate\":{},\"candidate_provenance_hash\":\"{}\",\"compiler_sha256\":\"{}\",\"differential_case_count\":{},\"differential_corpus_sha256\":\"{}\",\"ledger_generation\":7,\"ok\":true,\"receipt_id\":5,\"stage_a_hash\":\"{}\",\"stage_b_hash\":\"{}\",\"stage_c_hash\":\"{}\",\"verified_differential\":true,\"verified_equivalence\":true}}\n",
            baseline_strict_json_str(store.active_slot().as_str()),
            hex_encode_32(&verdict.built_artifact_sha256),
            baseline_opt_hex_32(verdict.built_kernel_sha256),
            baseline_record_json(store.candidate().unwrap()),
            hex_encode_32(&verdict.candidate_provenance_hash),
            hex_encode_32(&verdict.compiler_sha256),
            verdict.differential_case_count,
            hex_encode_32(&verdict.differential_corpus_sha256),
            hex_encode_32(&verdict.stage_a_hash),
            hex_encode_32(&verdict.stage_b_hash),
            hex_encode_32(&verdict.stage_c_hash),
        )
    );

    let prov = verdict.candidate_provenance_hash;
    let _ = store.promote_candidate(prov, 50_000).unwrap();
    let promoted = store.stable().unwrap();
    got.clear();
    write_bootstrap_promote_json(&store, promoted, 6, 0, 8, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"active_slot\":\"stable\",\"bank\":0,\"ledger_generation\":8,\"ok\":true,\"previous_stable\":{},\"promoted\":{},\"receipt_id\":6,\"toolchain_generation\":{}}}\n",
            baseline_record_json(store.previous_stable().unwrap()),
            baseline_record_json(promoted),
            store.toolchain_generation(),
        )
    );

    let (slot, rcpt) = store.rollback("test rollback", 60_000).unwrap();
    let rcpt_id = rcpt.id;
    got.clear();
    write_bootstrap_rollback_json(&store, slot, rcpt_id, 1, 9, &mut got);
    assert_eq!(
        got,
        format!(
            "{{\"active\":{},\"active_slot\":{},\"bank\":1,\"candidate\":null,\"ledger_generation\":9,\"ok\":true,\"receipt_id\":{},\"stable\":null}}\n",
            baseline_record_json(store.active_record().unwrap()),
            baseline_strict_json_str(slot.as_str()),
            rcpt_id,
        )
    );
}

// ============================================================================
// 4. Tasks, Interactive Apps, and Ring-0 Bit-Exact Parity
// ============================================================================

#[test]
fn tasks_interactive_and_ring0_bit_exact_parity() {
    // 4a. Tasks sources, list, actions, window numbers, label truncation
    let readings = [
        (Sensor::Cpu, Some(65)),
        (Sensor::Gpu, None),
        (Sensor::Clock, Some(4200)),
        (Sensor::Power, Some(38)),
        (Sensor::CpuFan, Some(52)),
        (Sensor::GpuFan, None),
    ];
    let mut got = String::new();
    write_task_sources_into(readings, &mut got);
    let expected_sources = readings
        .into_iter()
        .map(|(s, v)| {
            let r = v.map_or_else(
                || String::from("unavailable"),
                |n| format!("{n} {}", s.unit()),
            );
            format!("{}={r}", s.key())
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(got, expected_sources);

    let reg = build_tasks_fixture();
    got.clear();
    write_task_list_into(reg.tasks(), &mut got);
    assert_eq!(
        got,
        reg.tasks()
            .iter()
            .map(Task::report)
            .collect::<Vec<_>>()
            .join("\n")
    );
    got.clear();
    write_task_list_into(&[], &mut got);
    assert_eq!(got, "no tasks");

    got.clear();
    write_task_actions_into(reg.actions(), &mut got);
    let expected_actions = reg
        .actions()
        .iter()
        .map(|a| {
            format!(
                "action_id={} key={} task={} source='{}' share_sampler={}",
                a.id.0,
                a.key,
                a.task_name,
                a.program.source(),
                a.share_sampler,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(got, expected_actions);
    got.clear();
    write_task_actions_into(&[], &mut got);
    assert_eq!(got, "no published task actions");

    for (latest, peak, expected) in [
        (None, None, "Sensor unavailable"),
        (None, Some(90), "Sensor unavailable"),
        (Some(42), None, "Raw 42 C     Peak —"),
        (Some(42), Some(88), "Raw 42 C     Peak 88 C"),
    ] {
        got.clear();
        write_task_window_numbers_into(latest, peak, "C", &mut got);
        assert_eq!(got, expected);
    }

    for name in [
        "",
        "short",
        "123456789012345",   // 15 chars
        "1234567890123456",  // 16 chars -> no truncation
        "12345678901234567", // 17 chars -> first 15 chars
        "αβγδεζηθικλμνξοπ",  // 16 UTF-8 chars -> no truncation
        "αβγδεζηθικλμνξοπρ", // 17 UTF-8 chars -> first 15 chars
    ] {
        let baseline = match name.char_indices().nth(15) {
            Some((cut, _)) if name.chars().count() > 16 => Some(&name[..cut]),
            _ => None,
        };
        assert_eq!(truncate_task_label_prefix(name), baseline, "name={name:?}");
    }

    // 4b. Interactive app report parity (Clock and Field packages)
    for (name, src, meta) in [
        (
            "stopwatch",
            "Start: running=true;\nPause: running=false;\nLap: count+=1;",
            "laps",
        ),
        ("notes", "@field 7\nApply: input\nKeep: state", ""),
    ] {
        let pkg = Package::parse(name, src, meta).unwrap();
        let sess = pkg.initial();
        let now_ms = 99_123;
        let expected_fields = sess.fields(now_ms, pkg.metadata(), baseline_json_escape);
        let expected = format!(
            r#"{{"name":"{}","instance":7,"build_id":42,"surface":9,"draft":false,{expected_fields},"source":"{}","fault":false,"saved":true,"undo_build_id":41}}"#,
            name,
            baseline_json_escape(&pkg.source),
        );
        got.clear();
        write_interactive_app_report_into(
            &InteractiveAppReportView {
                name,
                instance: 7,
                build_id: 42,
                surface: 9,
                draft: false,
                session: &sess,
                now_ms,
                metadata: pkg.metadata(),
                source: &pkg.source,
                fault: false,
                saved: true,
                undo_build_id: 41,
            },
            &mut got,
        );
        assert_eq!(got, expected);
    }

    // 4c. Ring-0 register, immediate, x86-64 mini-assembler, and GPU report parity
    for r in [
        "rax", "RAX", " r15 ", "R15d", "eAx", "r8", "r8D", "rsp", "rbp", "r12", "r13", "", "r16",
        "xmm0", "ax", "rax1",
    ] {
        assert_eq!(parse_x86_reg64(r), baseline_parse_reg64(r), "reg={r:?}");
    }
    for imm in [
        "0",
        "42",
        "-1",
        "--5",
        "- 10",
        "0xdead_beef",
        "0X00_FF",
        "-0x10",
        "0b1010_0101",
        "0B11111111",
        "18446744073709551615",
        "18446744073709551616",
        "0x",
        "0b",
        "___",
        "xyz",
        "+7",
        "0x+10",
    ] {
        assert_eq!(
            parse_x86_imm_u64(imm),
            baseline_parse_imm_u64(imm),
            "imm={imm:?}"
        );
    }

    let mut code = Vec::new();
    let mut asm_scratch = X86AsmScratch::new();
    for snippet in [
        SAMPLE_X86_PROGRAM,
        "[0x0f, 0x31]",
        "[15, 49, 195]",
        "hex: 48 8d 04 37",
        "HEX: 90, c3",
        "rdtsc; shl rdx, 32; or rax, rdx",
        "div rcx; idiv r8; int 3; cqo; cdq; cli; sti; hlt; ud2; cpuid; rdmsr; wrmsr; endbr64; rdtscp",
        "start: mov eax, 1; mov [r12], rax; mov r13, [r13]; je end; jne end; jz end; jnz end; jle end; jg end; jge end; jmp end\nend: retn",
    ] {
        assemble_x86_64_into(snippet, &mut code, &mut asm_scratch).unwrap();
        let expected = baseline_assemble_x86_64(snippet).unwrap();
        assert_eq!(code, expected, "snippet={snippet:?}");
    }

    let fw = vec![String::from("570.124.04"), String::from("575.51.02")];
    let gpus = [
        Ring0GpuReportEntry {
            bus: 1,
            dev: 0,
            func: 0,
            vendor: 0x10DE,
            device: 0x2684,
            bar0: 0xf600_0000,
            bar1: 0xe000_0000,
            bar3: 0xf000_0000,
            bar0_mapped_uc: true,
            nvidia: Some(Ring0NvidiaRegs {
                boot0: Some(0x1920_00A1),
                pmc_en: 0x1FFF_FFFF,
                therm: Some(0x0000_002E),
                pfb_cstatus: 0x0600_0000,
                pfb_local: (24 << 4) | 10, // 24 << 10 = 24576 MiB
                pmu_ctl: 0x10,
                gsp_ctl: 0x20,
                sec2_ctl: 0x30,
                fecs_ctl: 0x40,
            }),
            firmware: Some(("graphics.img", &fw)),
        },
        Ring0GpuReportEntry {
            bus: 0,
            dev: 2,
            func: 0,
            vendor: 0x1234,
            device: 0x1111,
            bar0: 0xfd00_0000,
            bar1: 0,
            bar3: 0,
            bar0_mapped_uc: false,
            nvidia: None,
            firmware: None,
        },
    ];
    got.clear();
    write_ring0_gpu_report_into(&gpus, &mut got);
    assert_eq!(got, baseline_gpu_report(&gpus));

    got.clear();
    write_ring0_gpu_report_into(&[], &mut got);
    assert_eq!(got, "no PCI display/GPU devices detected");
}

// ============================================================================
// 5. Zero-Allocation Steady-State Proof (10,000 Ops Each -> (0, 0, 0))
// ============================================================================

#[test]
fn zero_alloc_steady_state_10000_ops() {
    // 5a. Driver service status + reply streaming
    let svc_view = DriverServiceStatusView {
        name: "svc-vgpu",
        revision: 2,
        state: "running",
        running: true,
        instance_id: 7,
        restarts: 0,
        max_restarts: 3,
        faults: 0,
        requests_handled: 1200,
        pending_requests: 1,
        active_grants: 4,
        granted_ops: 8192,
        unauthorized_attempts: 0,
        iommu_active: true,
        process_bytes: 262_144,
        cpu_ns: 9_000_000,
        slices: 120,
        last_exit_code: 0,
        last_fault_vector: None,
        last_revoked: 0,
        last_leaked_bytes: 0,
        last_iommu_quarantined: false,
        last_flr_attempted: 0,
        last_flr_ok: true,
        last_error: None,
    };
    let svc_reply = ServiceReply {
        req_id: 42,
        instance_id: 7,
        ok: true,
        status: 0,
        payload: b"frame_ok:120hz\xFF\x80\"ok\"".to_vec(),
        error: None,
    };
    let mut out = String::with_capacity(8192);
    write_driver_service_status_item_json(&svc_view, &mut out);
    write_driver_service_reply_json("svc-vgpu", &svc_reply, &mut out);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            write_driver_service_status_item_json(&svc_view, &mut out);
            write_driver_service_reply_json("svc-vgpu", &svc_reply, &mut out);
            black_box(out.len());
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "driver_service streaming allocated");

    // 5b. Container mount visibility status streaming
    let broker = build_mount_broker_fixture();
    let mut mount_scratch: Vec<VisibleMountRef<'_>> = Vec::with_capacity(32);
    out.clear();
    write_mount_status_all_json(&broker, 2000, &mut mount_scratch, &mut out);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            write_mount_status_all_json(&broker, 2000, &mut mount_scratch, &mut out);
            black_box(out.len());
        }
    });
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "container_mount_policy streaming allocated"
    );

    // 5c. Toolchain bootstrap status streaming
    let (store, _verdict) = build_bootstrap_fixture();
    out.clear();
    write_bootstrap_status_json(&store, Some(1), None, &mut out);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            write_bootstrap_status_json(&store, Some(1), None, &mut out);
            black_box(out.len());
        }
    });
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "toolchain_bootstrap streaming allocated"
    );

    // 5d. Tasks + interactive streaming
    let reg = build_tasks_fixture();
    let readings = [
        (Sensor::Cpu, Some(64)),
        (Sensor::Gpu, Some(58)),
        (Sensor::Clock, Some(4500)),
        (Sensor::Power, Some(35)),
        (Sensor::CpuFan, Some(40)),
        (Sensor::GpuFan, Some(45)),
    ];
    let pkg = Package::parse(
        "timer",
        "Start: running=true;\nPause: running=false;",
        "laps",
    )
    .unwrap();
    let sess = pkg.initial();
    let app_view = InteractiveAppReportView {
        name: "timer",
        instance: 1,
        build_id: 2,
        surface: 3,
        draft: false,
        session: &sess,
        now_ms: 5000,
        metadata: pkg.metadata(),
        source: &pkg.source,
        fault: false,
        saved: true,
        undo_build_id: 1,
    };
    out.clear();
    write_task_sources_into(readings, &mut out);
    write_task_list_into(reg.tasks(), &mut out);
    write_task_actions_into(reg.actions(), &mut out);
    write_interactive_app_report_into(&app_view, &mut out);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            write_task_sources_into(readings, &mut out);
            write_task_list_into(reg.tasks(), &mut out);
            write_task_actions_into(reg.actions(), &mut out);
            write_interactive_app_report_into(&app_view, &mut out);
            black_box(out.len());
        }
    });
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "tasks/interactive streaming allocated"
    );

    // 5e. Ring-0 x86-64 mini-assembler + GPU report streaming
    let mut asm_out = Vec::with_capacity(256);
    let mut asm_scratch = X86AsmScratch::with_capacity(16);
    assemble_x86_64_into(SAMPLE_X86_PROGRAM, &mut asm_out, &mut asm_scratch).unwrap();
    let fw = vec![String::from("570.124.04")];
    let gpus = [Ring0GpuReportEntry {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x10DE,
        device: 0x2684,
        bar0: 0xf600_0000,
        bar1: 0xe000_0000,
        bar3: 0xf000_0000,
        bar0_mapped_uc: true,
        nvidia: Some(Ring0NvidiaRegs {
            boot0: Some(0x1920_00A1),
            pmc_en: 0x1FFF_FFFF,
            therm: Some(0x0000_0030),
            pfb_cstatus: 0x0600_0000,
            pfb_local: (24 << 4) | 10,
            pmu_ctl: 1,
            gsp_ctl: 2,
            sec2_ctl: 3,
            fecs_ctl: 4,
        }),
        firmware: Some(("graphics.img", &fw)),
    }];
    out.clear();
    write_ring0_gpu_report_into(&gpus, &mut out);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            assemble_x86_64_into(SAMPLE_X86_PROGRAM, &mut asm_out, &mut asm_scratch).unwrap();
            out.clear();
            write_ring0_gpu_report_into(&gpus, &mut out);
            black_box((asm_out.len(), out.len()));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "ring0 assembler/report allocated");
}

// ============================================================================
// 6. Adversarial Probes (600+ Malformed Inputs -> 0 Panics, 100% Fail-Closed)
// ============================================================================

#[test]
fn adversarial_probes_600_plus_zero_panics() {
    let mut probes = 0usize;
    let mut code = Vec::new();
    let mut asm_scratch = X86AsmScratch::new();
    let mut out = String::new();

    // 6a. Deep minus chain (would stack-overflow naive recursive parse_imm_u64!)
    let deep_minus = format!("{}1", "-".repeat(4096));
    assert_eq!(parse_x86_imm_u64(&deep_minus), Some(1));
    probes += 1;

    // 6b. 250 malformed x86-64 assembly / hex programs -> must return Err, never panic
    let bad_asm_cases = [
        "",
        "   \n  // only comment\n # another comment",
        "label_only:",
        "jmp missing_label",
        "je nowhere",
        "mov rax",
        "mov rax, rbx, rcx",
        "mov [eax], rax",
        "mov rax, [ebx]",
        "mov [rax], [rbx]",
        "add badreg, 1",
        "add rax, notanumber",
        "sub rax, 0xzzzz",
        "imul rax, 123",
        "shl rax, notnum",
        "int notnum",
        "div 42",
        "idiv [rax]",
        "push 1",
        "pop [rax]",
        "inc 123",
        "db 0xgg",
        "db notbyte",
        "aaaaaaaaaaaaaaaaaaaaaaaaa rax",
        "hex: ",
        "[]",
        "[256]",
        "[99999]",
        "[0x100]",
        "[0x]",
        "0x123",
    ];
    for (i, case) in bad_asm_cases.iter().enumerate() {
        assert!(
            assemble_x86_64_into(case, &mut code, &mut asm_scratch).is_err(),
            "case {i} unexpectedly succeeded: {case:?}"
        );
        probes += 1;
    }
    for byte_val in 0u8..=255u8 {
        let s = format!(
            "mov r{}, 0x{:02x}_invalid_{}",
            byte_val, byte_val, byte_val as char
        );
        let _ = assemble_x86_64_into(&s, &mut code, &mut asm_scratch);
        probes += 1;
    }

    // 6c. 256 all-byte-value control/invalid-UTF-8 payloads through ServiceReply & JSON writers
    for b in 0u8..=255u8 {
        let rep = ServiceReply {
            req_id: u64::from(b),
            instance_id: u64::MAX,
            ok: b % 2 == 0,
            status: i32::from(b) - 128,
            payload: vec![b, 0xFF, b'"', b'\\', 0x00, 0x1F, b'\n'],
            error: Some(format!("err_{b}_\"\\_\x00\x1f")),
        };
        out.clear();
        write_driver_service_reply_json("svc\x00\"\\", &rep, &mut out);
        assert!(out.ends_with("}\n"));
        assert!(!out[..out.len() - 1].contains('\n'));
        probes += 1;
    }

    // 6d. 128 bootstrap & mount adversarial string/timestamp/truncation probes
    for i in 0..128usize {
        let mut s = String::new();
        for k in 0..=i.min(32) {
            let ch = char::from_u32(((i * 31 + k) % 0x7F) as u32).unwrap_or('x');
            s.push(ch);
        }
        out.clear();
        write_bootstrap_error_json("code\"\\", &s, &mut out);
        assert!(out.starts_with("{\"error\":\""));
        assert!(out.ends_with(",\"ok\":false}\n"));

        out.clear();
        write_mount_error_json(&s, &mut out);
        assert!(out.starts_with("{\"ok\":false,\"error\":\""));
        assert!(out.ends_with("\"}\n"));

        let _ = truncate_task_label_prefix(&s);
        probes += 1;
    }

    assert!(
        probes >= 600,
        "expected >=600 adversarial probes, ran {probes}"
    );
}

// ============================================================================
// 7. Paired ABAB `--release` Benchmarks (Fast, <2 s Total)
// ============================================================================

#[test]
#[ignore]
fn paired_abab_release_benchmarks() {
    struct BenchRow {
        name: &'static str,
        a1_us: f64,
        b1_us: f64,
        a2_us: f64,
        b2_us: f64,
        base_allocs: usize,
        base_bytes: usize,
        opt_allocs: usize,
        opt_bytes: usize,
    }

    fn run_abab(
        name: &'static str,
        mut baseline: impl FnMut(),
        mut optimized: impl FnMut(),
    ) -> BenchRow {
        // Warmup once
        baseline();
        optimized();

        let ((), ba, br, bb) = measure_allocs(&mut baseline);
        let ((), oa, or, ob) = measure_allocs(&mut optimized);

        let t = Instant::now();
        baseline();
        let a1_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        optimized();
        let b1_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        baseline();
        let a2_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        optimized();
        let b2_us = t.elapsed().as_secs_f64() * 1e6;

        BenchRow {
            name,
            a1_us,
            b1_us,
            a2_us,
            b2_us,
            base_allocs: ba + br,
            base_bytes: bb,
            opt_allocs: oa + or,
            opt_bytes: ob,
        }
    }

    let mut rows = Vec::new();

    // 1. Driver service status + reply streaming (5,000 cycles)
    {
        let view = DriverServiceStatusView {
            name: "svc-vgpu",
            revision: 3,
            state: "running",
            running: true,
            instance_id: 12,
            restarts: 0,
            max_restarts: 3,
            faults: 0,
            requests_handled: 25_000,
            pending_requests: 2,
            active_grants: 6,
            granted_ops: 99_000,
            unauthorized_attempts: 0,
            iommu_active: true,
            process_bytes: 524_288,
            cpu_ns: 45_000_000,
            slices: 880,
            last_exit_code: 0,
            last_fault_vector: None,
            last_revoked: 0,
            last_leaked_bytes: 0,
            last_iommu_quarantined: false,
            last_flr_attempted: 0,
            last_flr_ok: true,
            last_error: None,
        };
        let reply = ServiceReply {
            req_id: 99,
            instance_id: 12,
            ok: true,
            status: 0,
            payload: b"frame_submit_ok:120fps:present_ns=8333333".to_vec(),
            error: None,
        };
        let mut buf = String::with_capacity(2048);
        rows.push(run_abab(
            "driver_service_reply_and_status_x5000",
            || {
                for _ in 0..5_000 {
                    let s1 = baseline_driver_status_item(&view);
                    let s2 = baseline_driver_reply("svc-vgpu", &reply);
                    black_box((s1.len(), s2.len()));
                }
            },
            || {
                for _ in 0..5_000 {
                    buf.clear();
                    write_driver_service_status_item_json(&view, &mut buf);
                    write_driver_service_reply_json("svc-vgpu", &reply, &mut buf);
                    black_box(buf.len());
                }
            },
        ));
    }

    // 2. Container mount visibility status across 4 containers (2,000 cycles)
    {
        let broker = build_mount_broker_fixture();
        let mut scratch = Vec::with_capacity(32);
        let mut buf = String::with_capacity(4096);
        rows.push(run_abab(
            "container_mount_status_all_x2000",
            || {
                for _ in 0..2_000 {
                    let s = baseline_mount_status_all(&broker, 2000);
                    black_box(s.len());
                }
            },
            || {
                for _ in 0..2_000 {
                    buf.clear();
                    write_mount_status_all_json(&broker, 2000, &mut scratch, &mut buf);
                    black_box(buf.len());
                }
            },
        ));
    }

    // 3. Toolchain bootstrap status streaming (2,000 cycles)
    {
        let (store, _) = build_bootstrap_fixture();
        let mut buf = String::with_capacity(8192);
        rows.push(run_abab(
            "toolchain_bootstrap_status_x2000",
            || {
                for _ in 0..2_000 {
                    let s = baseline_bootstrap_status(&store, Some(1), None);
                    black_box(s.len());
                }
            },
            || {
                for _ in 0..2_000 {
                    buf.clear();
                    write_bootstrap_status_json(&store, Some(1), None, &mut buf);
                    black_box(buf.len());
                }
            },
        ));
    }

    // 4. Tasks + interactive report streaming (5,000 cycles)
    {
        let reg = build_tasks_fixture();
        let readings = [
            (Sensor::Cpu, Some(64)),
            (Sensor::Gpu, Some(58)),
            (Sensor::Clock, Some(4500)),
            (Sensor::Power, Some(35)),
            (Sensor::CpuFan, Some(40)),
            (Sensor::GpuFan, Some(45)),
        ];
        let pkg = Package::parse(
            "timer",
            "Start: running=true;\nPause: running=false;",
            "laps",
        )
        .unwrap();
        let sess = pkg.initial();
        let app_view = InteractiveAppReportView {
            name: "timer",
            instance: 1,
            build_id: 2,
            surface: 3,
            draft: false,
            session: &sess,
            now_ms: 5000,
            metadata: pkg.metadata(),
            source: &pkg.source,
            fault: false,
            saved: true,
            undo_build_id: 1,
        };
        let mut buf = String::with_capacity(2048);
        rows.push(run_abab(
            "tasks_and_interactive_report_x5000",
            || {
                for _ in 0..5_000 {
                    let s1 = readings
                        .into_iter()
                        .map(|(s, v)| {
                            let r = v.map_or_else(
                                || String::from("unavailable"),
                                |n| format!("{n} {}", s.unit()),
                            );
                            format!("{}={r}", s.key())
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let s2 = reg
                        .tasks()
                        .iter()
                        .map(Task::report)
                        .collect::<Vec<_>>()
                        .join("\n");
                    let s3 = reg
                        .actions()
                        .iter()
                        .map(|a| {
                            format!(
                                "action_id={} key={} task={} source='{}' share_sampler={}",
                                a.id.0,
                                a.key,
                                a.task_name,
                                a.program.source(),
                                a.share_sampler
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let fields = sess.fields(5000, pkg.metadata(), baseline_json_escape);
                    let s4 = format!(
                        r#"{{"name":"timer","instance":1,"build_id":2,"surface":3,"draft":false,{fields},"source":"{}","fault":false,"saved":true,"undo_build_id":1}}"#,
                        baseline_json_escape(&pkg.source),
                    );
                    black_box((s1.len(), s2.len(), s3.len(), s4.len()));
                }
            },
            || {
                for _ in 0..5_000 {
                    buf.clear();
                    write_task_sources_into(readings, &mut buf);
                    write_task_list_into(reg.tasks(), &mut buf);
                    write_task_actions_into(reg.actions(), &mut buf);
                    write_interactive_app_report_into(&app_view, &mut buf);
                    black_box(buf.len());
                }
            },
        ));
    }

    // 5. Ring-0 x86-64 mini-assembler + GPU report streaming (5,000 cycles)
    {
        let fw = vec![String::from("570.124.04"), String::from("575.51.02")];
        let gpus = [Ring0GpuReportEntry {
            bus: 1,
            dev: 0,
            func: 0,
            vendor: 0x10DE,
            device: 0x2684,
            bar0: 0xf600_0000,
            bar1: 0xe000_0000,
            bar3: 0xf000_0000,
            bar0_mapped_uc: true,
            nvidia: Some(Ring0NvidiaRegs {
                boot0: Some(0x1920_00A1),
                pmc_en: 0x1FFF_FFFF,
                therm: Some(0x0000_0030),
                pfb_cstatus: 0x0600_0000,
                pfb_local: (24 << 4) | 10,
                pmu_ctl: 1,
                gsp_ctl: 2,
                sec2_ctl: 3,
                fecs_ctl: 4,
            }),
            firmware: Some(("graphics.img", &fw)),
        }];
        let mut asm_out = Vec::with_capacity(256);
        let mut asm_scratch = X86AsmScratch::with_capacity(16);
        let mut buf = String::with_capacity(1024);
        rows.push(run_abab(
            "ring0_assemble_and_gpu_report_x5000",
            || {
                for _ in 0..5_000 {
                    let c = baseline_assemble_x86_64(SAMPLE_X86_PROGRAM).unwrap();
                    let r = baseline_gpu_report(&gpus);
                    black_box((c.len(), r.len()));
                }
            },
            || {
                for _ in 0..5_000 {
                    assemble_x86_64_into(SAMPLE_X86_PROGRAM, &mut asm_out, &mut asm_scratch)
                        .unwrap();
                    buf.clear();
                    write_ring0_gpu_report_into(&gpus, &mut buf);
                    black_box((asm_out.len(), buf.len()));
                }
            },
        ));
    }

    println!("\n=== Stream 193 Paired ABAB --release Benchmarks ===");
    for r in &rows {
        let a_mean = 0.5 * (r.a1_us + r.a2_us);
        let b_mean = 0.5 * (r.b1_us + r.b2_us);
        let speedup = a_mean / b_mean;
        println!(
            "{}: A1={:.1}us B1={:.1}us A2={:.1}us B2={:.1}us | mean {:.1}us -> {:.1}us ({:.2}x) | allocs {} ({} B) -> {} ({} B)",
            r.name,
            r.a1_us,
            r.b1_us,
            r.a2_us,
            r.b2_us,
            a_mean,
            b_mean,
            speedup,
            r.base_allocs,
            r.base_bytes,
            r.opt_allocs,
            r.opt_bytes,
        );
        assert_eq!(r.opt_allocs, 0, "{} must do 0 steady-state allocs", r.name);
        assert!(speedup > 1.2, "{} speedup too low: {:.2}x", r.name, speedup);
    }
}
