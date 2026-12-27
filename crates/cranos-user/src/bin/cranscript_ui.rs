//! Isolated Ring-3 `CranScript` live-UI & per-session custom shader handle host
//! (`x86_64-unknown-cranos`, `--no-default-features`).
//!
//! Runs strictly in Ring 3 using the versioned `cranos-abi` Hosted Syscall PAL (`INT 0x81`,
//! `SYS_UI_IPC`), evaluating live `CranScript` declarative UI via `HostedCranScriptEvaluator`,
//! binding per-session `CRNP` v2 custom shader handles via `ShaderHandleRegistry`, enforcing
//! cross-session isolation and ambient hardware denial, and proving crash containment (`ud2`).
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

use core::arch::asm;

use cranos_runtime::cranos_abi::{
    CRANOS_ABI_PAL_VERSION, CRANOS_ABI_UI_MAGIC, CRANOS_ABI_UI_VERSION, PalCaps,
    PalHandshakeRequest, PalTransport, Ring3CranScriptLiveUi, Ring3UiClient, UI_IPC_FLAG_REQUEST,
    UiFrameCommit, UiInputKind, UiIpcHeader, UiIpcOp, UiIpcTransport, UiSessionKind,
    WireShaderHandle,
};
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64, wgsl_source_hash,
};
use cranos_runtime::worker::{EACCES, EINVAL};

const LIVE_CRANSCRIPT_PROGRAM: &str = r#"
fn App() {
    let taps = remember("taps", || mutable_state(0));
    let glass = remember("glass", || mutable_state(true));
    Card(|| {
        Column(|| {
            Text("Ring-3 CranScript Live UI");
            Text("taps=" + taps.get() + " glass=" + glass.get());
            Button("Boost", || {
                taps.set(taps.get() + 1);
            });
            Switch(glass.get(), |next| {
                glass.set(next);
            });
        });
    });
}
"#;

const WGSL_SESSION_A: &str = "@fragment fn fs_cranscript_a() -> @location(0) vec4<f32> { return vec4<f32>(0.15, 0.72, 0.98, 1.0); }";
const WGSL_SESSION_B: &str = "@fragment fn fs_cranscript_b() -> @location(0) vec4<f32> { return vec4<f32>(0.95, 0.42, 0.20, 1.0); }";

struct Ring3UiSyscallTransport;

impl UiIpcTransport for Ring3UiSyscallTransport {
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64> {
        let n = pal::ui_ipc(req_frame, rx_buf);
        if n < 0 { Err(n) } else { Ok(n as usize) }
    }
}

fn build_session_pack(sm: u32, compiler_id: u64, wgsl: &str, entry: &str) -> (u64, Vec<u8>) {
    let source_hash = wgsl_source_hash(wgsl);
    let entry_hash = fnv1a64(entry.as_bytes());
    let sph = [0u32; 32];
    let sass = [0x5Au8; 32];
    let crnv = encode_crnv_bytes_for_sm(sm, 4, 16, &sph, &sass);
    let key = CrnpStageKey {
        source_hash,
        overrides_hash: 0,
        entry_hash,
    };
    (
        source_hash,
        encode_crnp_v2_pack(sm, compiler_id, &[(key, &crnv)]),
    )
}

fn run_live() -> i32 {
    if pal::active_transport() != PalTransport::HostedSyscallInt81
        || pal::negotiated_pal_version() != CRANOS_ABI_PAL_VERSION
    {
        eprintln!("PAL split did not lock HostedSyscallInt81 v1");
        return 10;
    }

    let mut client = Ring3UiClient::new(Ring3UiSyscallTransport);

    // 1. Negative protocol probes: version mismatch and non-zero reserved bits must fail closed.
    let bad_ver = UiIpcHeader {
        magic: CRANOS_ABI_UI_MAGIC,
        version: CRANOS_ABI_UI_VERSION + 1,
        op: UiIpcOp::Handshake,
        flags: UI_IPC_FLAG_REQUEST,
        reserved: 0,
        payload_len: 0,
        req_id: 77,
        status: 0,
    }
    .encode();
    if client.exchange_raw(&bad_ver) != Err(EINVAL) {
        eprintln!("version-mismatched UI IPC header was not rejected");
        return 11;
    }
    let bad_reserved = UiIpcHeader {
        magic: CRANOS_ABI_UI_MAGIC,
        version: CRANOS_ABI_UI_VERSION,
        op: UiIpcOp::OpenSession,
        flags: UI_IPC_FLAG_REQUEST,
        reserved: 1,
        payload_len: 0,
        req_id: 78,
        status: 0,
    }
    .encode();
    if client.exchange_raw(&bad_reserved) != Err(EINVAL) {
        eprintln!("non-zero reserved UI IPC header was not rejected");
        return 12;
    }

    // 2. Negotiate versioned cranos-abi PAL handshake over INT 0x81 SYS_UI_IPC.
    let caps = PalCaps::SURFACE_FRAME
        .union(PalCaps::INPUT_EVENTS)
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::CRANSCRIPT_LIVE_UI)
        .union(PalCaps::SHADER_SESSION);
    let mut bad_pal_req = PalHandshakeRequest::hosted_syscall(CRANOS_ABI_PAL_VERSION + 1, caps);
    if client
        .handshake(&bad_pal_req, UiSessionKind::CranScriptLiveUi)
        .is_ok()
    {
        eprintln!("mismatched PAL version handshake was not rejected");
        return 13;
    }
    bad_pal_req.pal_version = CRANOS_ABI_PAL_VERSION;
    let hs = match client.handshake(&bad_pal_req, UiSessionKind::CranScriptLiveUi) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("UI IPC handshake failed: {e}");
            return 14;
        }
    };
    if hs.pal_version != CRANOS_ABI_PAL_VERSION
        || hs.ui_ipc_version != CRANOS_ABI_UI_VERSION
        || hs.transport != PalTransport::HostedSyscallInt81
    {
        eprintln!("unexpected handshake reply");
        return 15;
    }

    // 3. Open two isolated Ring-3 UI sessions and register per-session CRNP v2 custom shaders.
    let surf_a = match client.open_session(UiSessionKind::CranScriptLiveUi) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("open session A failed: {e}");
            return 20;
        }
    };
    let surf_b = match client.open_session(UiSessionKind::CranScriptLiveUi) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("open session B failed: {e}");
            return 21;
        }
    };

    let (hash_a, pack_a) = build_session_pack(
        hs.pinned_target_sm,
        hs.pinned_compiler_id,
        WGSL_SESSION_A,
        "fs_cranscript_a",
    );
    let (_, bad_pin_pack) = build_session_pack(
        hs.pinned_target_sm,
        hs.pinned_compiler_id ^ 1,
        WGSL_SESSION_A,
        "fs_cranscript_a",
    );
    if client.register_shader_pack(surf_a, &bad_pin_pack) != Err(EACCES) {
        eprintln!("wrong compiler-pin CRNP v2 pack was not rejected");
        return 22;
    }
    if let Err(e) = client.register_shader_pack(surf_a, &pack_a) {
        eprintln!("register pack A failed: {e}");
        return 23;
    }
    let handle_a = match client.resolve_shader_handle(
        surf_a,
        hash_a,
        "fs_cranscript_a",
        hs.pinned_target_sm,
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("resolve handle A failed: {e}");
            return 24;
        }
    };

    let (hash_b, pack_b) = build_session_pack(
        hs.pinned_target_sm,
        hs.pinned_compiler_id,
        WGSL_SESSION_B,
        "fs_cranscript_b",
    );
    if let Err(e) = client.register_shader_pack(surf_b, &pack_b) {
        eprintln!("register pack B failed: {e}");
        return 25;
    }
    let handle_b = match client.resolve_shader_handle(
        surf_b,
        hash_b,
        "fs_cranscript_b",
        hs.pinned_target_sm,
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("resolve handle B failed: {e}");
            return 26;
        }
    };

    // Per-session authorization & cross-session / forged-token denial.
    if client.authorize_shader_handle(surf_a, handle_a).is_err()
        || client.authorize_shader_handle(surf_b, handle_b).is_err()
    {
        eprintln!("valid owning session shader handle was rejected");
        return 27;
    }
    if client.authorize_shader_handle(surf_b, handle_a) != Err(EACCES) {
        eprintln!("cross-session shader handle access was not denied");
        return 28;
    }
    let forged = WireShaderHandle {
        handle_id: handle_a.handle_id,
        handle_token: handle_a.handle_token ^ 1,
        cached: false,
    };
    if client.authorize_shader_handle(surf_a, forged) != Err(EACCES) {
        eprintln!("forged shader handle token was not denied");
        return 29;
    }

    // 4. Evaluate real live CranScript UI inside Ring 3, trigger interactive control, commit frames.
    let mut live_ui = Ring3CranScriptLiveUi::new(1);
    let f1 = match live_ui.render_frame(LIVE_CRANSCRIPT_PROGRAM) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("CranScript frame 1 failed: {}", e.message);
            return 30;
        }
    };
    if !f1.texts.iter().any(|t| t == "taps=0 glass=true")
        || !f1.interactive_controls.iter().any(|c| c == "Boost")
    {
        eprintln!("unexpected CranScript frame 1 tree");
        return 31;
    }
    let h1 = Ring3CranScriptLiveUi::frame_state_hash(&f1);
    let ack1 = match client.commit_ui_frame(&UiFrameCommit {
        surface_id: surf_a,
        width: 560,
        height: 384,
        frame_seq: 1,
        liquid_controls: f1.interactive_controls.len() as u32,
        shader_handle: handle_a,
        state_hash: h1,
        summary: "cranscript:frame1",
    }) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("commit frame 1 failed: {e}");
            return 32;
        }
    };
    if ack1.accepted_frames != 1 || !ack1.shader_authorized {
        eprintln!("unexpected frame 1 ack");
        return 33;
    }

    // Cross-session commit using handle_a on surf_b must fail closed.
    if client.commit_ui_frame(&UiFrameCommit {
        surface_id: surf_b,
        width: 560,
        height: 384,
        frame_seq: 1,
        liquid_controls: 2,
        shader_handle: handle_a,
        state_hash: h1,
        summary: "cross-session-commit",
    }) != Err(EACCES)
    {
        eprintln!("cross-session shader commit was not denied");
        return 34;
    }

    // Deliver click input and execute live CranScript control handler inside Ring 3.
    if client.deliver_input(surf_a, UiInputKind::Click, 96, 140) != Ok(1) {
        eprintln!("deliver_input failed");
        return 35;
    }
    if let Err(e) = live_ui.trigger_control(LIVE_CRANSCRIPT_PROGRAM, "Boost", None) {
        eprintln!("CranScript Boost click failed: {}", e.message);
        return 36;
    }
    let f2 = match live_ui.render_frame(LIVE_CRANSCRIPT_PROGRAM) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("CranScript frame 2 failed: {}", e.message);
            return 37;
        }
    };
    if !f2.texts.iter().any(|t| t == "taps=1 glass=true") {
        eprintln!("CranScript state did not advance to taps=1");
        return 38;
    }
    let h2 = Ring3CranScriptLiveUi::frame_state_hash(&f2);
    if h1 == h2 {
        eprintln!("CranScript frame hash did not change");
        return 39;
    }
    if client
        .commit_ui_frame(&UiFrameCommit {
            surface_id: surf_a,
            width: 560,
            height: 384,
            frame_seq: 2,
            liquid_controls: f2.interactive_controls.len() as u32,
            shader_handle: handle_a,
            state_hash: h2,
            summary: "cranscript:frame2",
        })
        .is_err()
    {
        eprintln!("commit frame 2 failed");
        return 40;
    }

    // 5. Ambient hardware/OS primitives must fail closed inside Ring-3 CranScript sandbox.
    let mut ambient_denied = 0u32;
    for snippet in [
        "fn App() { let v = pci_read32(0, 0, 0, 0); Text(\"\" + v); }",
        "fn App() { let v = rdmsr(16); Text(\"\" + v); }",
        "fn App() { let v = raw_syscall(1); Text(\"\" + v); }",
        "fn App() { let v = ssd_read(0); Text(\"\" + v); }",
    ] {
        if live_ui.render_frame(snippet).is_err() {
            ambient_denied += 1;
        }
    }
    if ambient_denied != 4 {
        eprintln!("ambient hardware denial count mismatch: {ambient_denied}");
        return 41;
    }

    // 6. Hot-reload shader revocation immediately invalidates handle_a, then clean session close.
    match client.revoke_session_shaders(surf_a) {
        Ok((packs, handles)) if packs == 1 && handles == 1 => {}
        other => {
            eprintln!("unexpected revoke_session_shaders: {other:?}");
            return 42;
        }
    }
    if client.authorize_shader_handle(surf_a, handle_a) != Err(EACCES) {
        eprintln!("revoked shader handle was still accepted");
        return 43;
    }
    if client.close_session(surf_a).is_err() {
        eprintln!("close_session A failed");
        return 44;
    }
    match client.close_session(surf_b) {
        Ok(c) if c.packs_revoked == 1 && c.handles_revoked == 1 => {}
        other => {
            eprintln!("close_session B unexpected: {other:?}");
            return 45;
        }
    }

    println!(
        "CRANSCRIPT_RING3_UI_OK pal_v={} sm={} frames=2 ambient_denied={} cross_session_denied=2",
        hs.pal_version, hs.pinned_target_sm, ambient_denied
    );
    0
}

fn run_crash() -> i32 {
    let mut client = Ring3UiClient::new(Ring3UiSyscallTransport);
    let caps = PalCaps::SURFACE_FRAME
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::CRANSCRIPT_LIVE_UI)
        .union(PalCaps::SHADER_SESSION);
    let req = PalHandshakeRequest::hosted_syscall(CRANOS_ABI_PAL_VERSION, caps);
    let hs = match client.handshake(&req, UiSessionKind::CranScriptLiveUi) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("crash handshake failed: {e}");
            return 50;
        }
    };
    let surf = match client.open_session(UiSessionKind::CranScriptLiveUi) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("crash open_session failed: {e}");
            return 51;
        }
    };
    let (h_a, pack_a) = build_session_pack(
        hs.pinned_target_sm,
        hs.pinned_compiler_id,
        WGSL_SESSION_A,
        "fs_cranscript_a",
    );
    let (h_b, pack_b) = build_session_pack(
        hs.pinned_target_sm,
        hs.pinned_compiler_id,
        WGSL_SESSION_B,
        "fs_cranscript_b",
    );
    if client.register_shader_pack(surf, &pack_a).is_err()
        || client.register_shader_pack(surf, &pack_b).is_err()
    {
        eprintln!("crash shader pack register failed");
        return 52;
    }
    let sh_a = match client.resolve_shader_handle(surf, h_a, "fs_cranscript_a", hs.pinned_target_sm)
    {
        Ok(h) => h,
        Err(e) => {
            eprintln!("crash resolve A failed: {e}");
            return 53;
        }
    };
    if client
        .resolve_shader_handle(surf, h_b, "fs_cranscript_b", hs.pinned_target_sm)
        .is_err()
    {
        eprintln!("crash resolve B failed");
        return 54;
    }
    if client
        .commit_ui_frame(&UiFrameCommit {
            surface_id: surf,
            width: 560,
            height: 384,
            frame_seq: 1,
            liquid_controls: 2,
            shader_handle: sh_a,
            state_hash: 0xC4A5_0001,
            summary: "cranscript:pre-crash",
        })
        .is_err()
    {
        eprintln!("crash commit_ui_frame failed");
        return 55;
    }
    println!("CRANSCRIPT_CRASH_ARMED surface={} live_handles=2", surf);
    // Deliberately trigger hardware Ring-3 #UD fault while holding live session + 2 custom shader handles.
    unsafe {
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start() -> ! {
    unsafe { mem::init() };
    if pal::enter_hosted_syscall_abi(CRANOS_ABI_PAL_VERSION).is_err() {
        sys::exit(2);
    }
    let mut mode_buf = [0u8; 32];
    let mode = sys::argv_str(1, &mut mode_buf).unwrap_or("live");
    let code = match mode {
        "live" => run_live(),
        "crash" => run_crash(),
        _ => {
            eprintln!("unknown cranscript_ui mode: {mode}");
            2
        }
    };
    sys::exit(code);
}
