//! Kernel host for versioned `cranos-abi` Ring-3 UI & `CranScript` live-UI IPC,
//! per-session custom shader handles (`ShaderHandleRegistry`), static
//! `sandbox::exec_loaded_elf_ring3` / `exec_with_exchange` invocation, and
//! `ExternalApp` single-image recovery status.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::cranos_abi::{
    CRANOS_ABI_PAL_VERSION, CRANOS_ABI_UI_VERSION, ExternalAppRecoveryStatus, PalCaps,
    PalHandshakeRequest, Ring3UiSessionBroker, SANDBOX_EXCHANGE_PACKET_LEN,
    StaticSandboxExchangePacket, UI_IPC_HEADER_LEN, UI_IPC_MAX_FRAME, UiProcessRevocation,
    negotiate_pal_abi,
};
use cranos_runtime::process::VERSION as PROCESS_ABI_VERSION;
use cranos_runtime::shader_handles::pinned_nak_provenance_compiler_id;
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};
use cranos_runtime::worker::WORKER_ABI_VERSION;

use crate::sync::SpinMutex;

const DEFAULT_PINNED_SM: u32 = 75;
const PINNED_MESA_VER: &str = "26.0.1";
const PINNED_SHADER_TAG: &[u8] = b"cranos-ring3-ui-shader-pin-v1";

struct KernelRing3UiBroker {
    broker: Option<Ring3UiSessionBroker>,
    reply_scratch: Vec<u8>,
}

impl KernelRing3UiBroker {
    const fn new() -> Self {
        Self {
            broker: None,
            reply_scratch: Vec::new(),
        }
    }

    fn broker_mut(&mut self) -> &mut Ring3UiSessionBroker {
        self.broker.get_or_insert_with(|| {
            let cid = pinned_nak_provenance_compiler_id(PINNED_MESA_VER, PINNED_SHADER_TAG);
            Ring3UiSessionBroker::new(DEFAULT_PINNED_SM, cid)
        })
    }
}

static RING3_UI_BROKER: SpinMutex<KernelRing3UiBroker> = SpinMutex::new(KernelRing3UiBroker::new());
static HAS_RING3_UI_ACTIVITY: AtomicBool = AtomicBool::new(false);
static SANDBOX_ELF_RUNS: AtomicU64 = AtomicU64::new(0);
static SANDBOX_ELF_EXCHANGE_RUNS: AtomicU64 = AtomicU64::new(0);
static SANDBOX_ELF_FAULTS: AtomicU64 = AtomicU64::new(0);
static SANDBOX_ABI_REJECTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatch_ring3_ui_ipc(proc_id: u64, req_frame: &[u8]) -> Result<Vec<u8>, i64> {
    if !(UI_IPC_HEADER_LEN..=UI_IPC_MAX_FRAME).contains(&req_frame.len()) {
        return Err(cranos_runtime::worker::EINVAL);
    }
    HAS_RING3_UI_ACTIVITY.store(true, Ordering::Release);
    let mut guard = RING3_UI_BROKER.lock();
    let KernelRing3UiBroker {
        broker,
        reply_scratch,
    } = &mut *guard;
    let b = broker.get_or_insert_with(|| {
        let cid = pinned_nak_provenance_compiler_id(PINNED_MESA_VER, PINNED_SHADER_TAG);
        Ring3UiSessionBroker::new(DEFAULT_PINNED_SM, cid)
    });
    b.handle_frame_into(proc_id, req_frame, reply_scratch);
    Ok(reply_scratch.clone())
}

pub(crate) fn revoke_process_ui_sessions(proc_id: u64) -> UiProcessRevocation {
    if !HAS_RING3_UI_ACTIVITY.load(Ordering::Acquire) {
        return UiProcessRevocation::default();
    }
    let mut guard = RING3_UI_BROKER.lock();
    let rev = guard.broker_mut().revoke_process(proc_id);
    if rev.sessions_closed > 0 || rev.shader_handles_revoked > 0 {
        crate::kprintln!(
            "[ring3_ui] proc={} teardown sessions={} packs={} handles={}",
            proc_id,
            rev.sessions_closed,
            rev.shader_packs_revoked,
            rev.shader_handles_revoked
        );
    }
    rev
}

pub(crate) fn status_json() -> String {
    let tel = {
        let mut guard = RING3_UI_BROKER.lock();
        guard.broker_mut().telemetry()
    };
    let recovery = ExternalAppRecoveryStatus::canonical();
    let mut out = String::with_capacity(640);
    let _ = writeln!(
        out,
        "{{\"ok\":true,\"pal_version\":{},\"ui_ipc_version\":{},\"process_abi_version\":{},\"worker_abi_version\":{},\"pinned_target_sm\":{},\"pinned_compiler_id\":{},\"active_sessions\":{},\"live_shader_packs\":{},\"live_shader_handles\":{},\"handshakes_ok\":{},\"handshakes_rejected\":{},\"sessions_opened\":{},\"sessions_closed\":{},\"frames_committed\":{},\"liquid_controls_total\":{},\"cranscript_frames\":{},\"inputs_delivered\":{},\"shader_packs_registered\":{},\"shader_handles_minted\":{},\"shader_handles_revoked\":{},\"cross_session_denials\":{},\"malformed_frames\":{},\"process_teardowns\":{},\"sandbox_elf_runs\":{},\"sandbox_elf_exchange_runs\":{},\"sandbox_elf_faults\":{},\"sandbox_abi_rejects\":{},\"external_app_recovery_only\":{},\"external_app_exposed_to_ring3\":{},\"external_app_boot_ready\":true,\"allocated_bytes\":{}}}",
        CRANOS_ABI_PAL_VERSION,
        CRANOS_ABI_UI_VERSION,
        PROCESS_ABI_VERSION,
        WORKER_ABI_VERSION,
        tel.pinned_target_sm,
        tel.pinned_compiler_id,
        tel.active_sessions,
        tel.live_shader_packs,
        tel.live_shader_handles,
        tel.handshakes_ok,
        tel.handshakes_rejected,
        tel.sessions_opened,
        tel.sessions_closed,
        tel.frames_committed,
        tel.liquid_controls_total,
        tel.cranscript_frames,
        tel.inputs_delivered,
        tel.shader_packs_registered,
        tel.shader_handles_minted,
        tel.shader_handles_revoked,
        tel.cross_session_denials,
        tel.malformed_frames,
        tel.process_teardowns,
        SANDBOX_ELF_RUNS.load(Ordering::Relaxed),
        SANDBOX_ELF_EXCHANGE_RUNS.load(Ordering::Relaxed),
        SANDBOX_ELF_FAULTS.load(Ordering::Relaxed),
        SANDBOX_ABI_REJECTS.load(Ordering::Relaxed),
        recovery.recovery_only,
        recovery.exposed_to_ring3,
        crate::process::allocated(),
    );
    out
}

// Validates versioned `cranos-abi` PAL negotiation and executes a static `W^X` ELF64 inside
// Ring 3 via `sandbox::exec_loaded_elf_ring3` (or `sandbox::exec_with_exchange` when
// `exchange: true` is requested).
pub(crate) fn exec_ring3_ui_elf_json(body_part: &str) -> (bool, String) {
    let pal_version = extract_json_u64(body_part, "pal_version")
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(CRANOS_ABI_PAL_VERSION);
    let use_exchange = extract_json_bool(body_part, "exchange").unwrap_or(false);
    let a0 = extract_json_u64(body_part, "a0").unwrap_or(0);
    let a1 = extract_json_u64(body_part, "a1").unwrap_or(0);
    let op = extract_json_u64(body_part, "op")
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(1);
    let session_id = extract_json_u64(body_part, "session_id").unwrap_or(1);
    let arg0 = extract_json_u64(body_part, "arg0").unwrap_or(0);
    let caps = PalCaps::SURFACE_FRAME
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::CRANSCRIPT_LIVE_UI)
        .union(PalCaps::SANDBOX_EXCHANGE);
    let req = PalHandshakeRequest::static_sandbox(pal_version, caps);
    if let Err(err) = negotiate_pal_abi(&req) {
        SANDBOX_ABI_REJECTS.fetch_add(1, Ordering::Relaxed);
        let mut msg = String::with_capacity(96);
        let _ = writeln!(
            msg,
            "{{\"ok\":false,\"error\":\"abi_mismatch\",\"detail\":\"{err:?}\"}}"
        );
        return (false, msg);
    }

    let Some(hex) = extract_json_str_cow(body_part, "hex") else {
        return (
            false,
            String::from("{\"ok\":false,\"error\":\"missing hex field\"}\n"),
        );
    };
    let elf = match crate::elf_loader::decode_hex(hex.as_ref()) {
        Ok(bytes) => bytes,
        Err(err) => {
            let mut msg = String::with_capacity(64 + err.len());
            let _ = writeln!(msg, "{{\"ok\":false,\"error\":\"{}\"}}", err);
            return (false, msg);
        }
    };
    let plan = match crate::elf_loader::parse_and_validate(&elf) {
        Ok(p) => p,
        Err(err) => {
            let mut msg = String::with_capacity(64 + err.len());
            let _ = writeln!(msg, "{{\"ok\":false,\"error\":\"{}\"}}", err);
            return (false, msg);
        }
    };

    if use_exchange {
        let pkt = StaticSandboxExchangePacket::request(op, session_id, arg0);
        let mut exchange = pkt.encode();
        match crate::sandbox::exec_with_exchange(
            &elf,
            &plan,
            [u64::from(pal_version), 0, a0, a1],
            &mut exchange,
            250,
        ) {
            Ok(run) => match StaticSandboxExchangePacket::decode(&exchange) {
                Ok(reply) => {
                    SANDBOX_ELF_EXCHANGE_RUNS.fetch_add(1, Ordering::Relaxed);
                    let mut out = String::with_capacity(224);
                    let _ = writeln!(
                        out,
                        "{{\"ok\":true,\"mode\":\"exec_with_exchange\",\"pal_version\":{},\"rax\":{},\"entry_va\":\"{:#x}\",\"code_bytes\":{},\"elapsed_ns\":{},\"exchange_bytes\":{},\"reply_op\":{},\"reply_session\":{},\"reply_result\":{}}}",
                        pal_version,
                        run.rax,
                        run.code_va,
                        run.code_bytes,
                        run.elapsed_ns,
                        SANDBOX_EXCHANGE_PACKET_LEN,
                        reply.op,
                        reply.session_id,
                        reply.result,
                    );
                    (true, out)
                }
                Err(err) => {
                    SANDBOX_ABI_REJECTS.fetch_add(1, Ordering::Relaxed);
                    let mut out = String::with_capacity(128);
                    let _ = writeln!(
                        out,
                        "{{\"ok\":false,\"error\":\"invalid_exchange_reply\",\"detail\":\"{err:?}\"}}"
                    );
                    (false, out)
                }
            },
            Err(err) => format_sandbox_err(err),
        }
    } else {
        match crate::sandbox::exec_loaded_elf_ring3(&elf, &plan, a0, a1, 0, 0, 250) {
            Ok(run) => {
                SANDBOX_ELF_RUNS.fetch_add(1, Ordering::Relaxed);
                let mut out = String::with_capacity(160);
                let _ = writeln!(
                    out,
                    "{{\"ok\":true,\"mode\":\"exec_loaded_elf_ring3\",\"pal_version\":{},\"rax\":{},\"entry_va\":\"{:#x}\",\"code_bytes\":{},\"elapsed_ns\":{}}}",
                    pal_version, run.rax, run.code_va, run.code_bytes, run.elapsed_ns,
                );
                (true, out)
            }
            Err(err) => format_sandbox_err(err),
        }
    }
}

fn format_sandbox_err(err: crate::sandbox::SandboxError) -> (bool, String) {
    SANDBOX_ELF_FAULTS.fetch_add(1, Ordering::Relaxed);
    match err {
        crate::sandbox::SandboxError::Fault(f) => {
            let mut out = String::with_capacity(160);
            let _ = writeln!(
                out,
                "{{\"ok\":false,\"error\":\"ring3_fault\",\"fault_vector\":{},\"fault_rip\":\"{:#x}\",\"elapsed_ns\":{}}}",
                f.fault.vector, f.fault.rip, f.elapsed_ns,
            );
            (false, out)
        }
        other => {
            let mut out = String::with_capacity(128);
            let _ = writeln!(out, "{{\"ok\":false,\"error\":\"{other:?}\"}}");
            (false, out)
        }
    }
}
