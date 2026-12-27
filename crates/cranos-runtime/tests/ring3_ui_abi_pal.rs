// Integration tests for versioned cranos-abi PAL split, Ring-3 UI & CranScript live-UI IPC,
// per-session custom shader handle isolation, static exec_loaded_elf_ring3 exchange packets,
// and ExternalApp single-image recovery invariants.

#![forbid(unsafe_code)]

use cranos_runtime::cranos_abi::{
    AbiNegotiationError, CRANOS_ABI_PAL_MAGIC, CRANOS_ABI_PAL_VERSION, CRANOS_ABI_UI_MAGIC,
    CRANOS_ABI_UI_VERSION, ExternalAppRecoveryStatus, PalCaps, PalHandshakeRequest, PalTransport,
    Ring3CranScriptLiveUi, Ring3UiClient, Ring3UiSessionBroker, SANDBOX_EXCHANGE_MAGIC,
    SANDBOX_EXCHANGE_VERSION, StaticSandboxExchangePacket, UI_IPC_FLAG_REQUEST, UiFrameCommit,
    UiInputKind, UiIpcHeader, UiIpcOp, UiIpcTransport, UiSessionKind, WireShaderHandle,
    negotiate_pal_abi,
};
use cranos_runtime::process::VERSION as PROCESS_ABI_VERSION;
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v1_pack, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
    wgsl_source_hash,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENOENT, WORKER_ABI_VERSION};
use std::cell::RefCell;
use std::rc::Rc;

const TEST_SM: u32 = 75;
const TEST_COMPILER_ID: u64 = 0x51A0_2601_0075_0001;
const CUSTOM_WGSL_A: &str = "@fragment fn fs_liquid_a() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.7, 1.0, 1.0); }";
const CUSTOM_WGSL_B: &str = "@fragment fn fs_liquid_b() -> @location(0) vec4<f32> { return vec4<f32>(0.9, 0.3, 0.5, 1.0); }";

const CRANSCRIPT_LIVE_UI: &str = r#"
fn App() {
    let taps = remember("taps", || mutable_state(0));
    let glow = remember("glow", || mutable_state(true));
    Card(|| {
        Column(|| {
            Text("Ring3 CranScript Liquid UI");
            Text("taps=" + taps.get() + " glow=" + glow.get());
            Button("Boost", || {
                taps.set(taps.get() + 1);
            });
            Switch(glow.get(), |v| {
                glow.set(v);
            });
        });
    });
}
"#;

struct DirectBrokerTransport {
    broker: Rc<RefCell<Ring3UiSessionBroker>>,
    proc_id: u64,
}

impl UiIpcTransport for DirectBrokerTransport {
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64> {
        let reply = self
            .broker
            .borrow_mut()
            .handle_frame(self.proc_id, req_frame);
        if reply.len() > rx_buf.len() {
            return Err(EINVAL);
        }
        rx_buf[..reply.len()].copy_from_slice(&reply);
        Ok(reply.len())
    }
}

fn make_crnp_v2_pack(sm: u32, compiler_id: u64, wgsl: &str, entry: &str) -> (u64, Vec<u8>) {
    let source_hash = wgsl_source_hash(wgsl);
    let entry_hash = fnv1a64(entry.as_bytes());
    let sph = [0u32; 32];
    let sass = [0x42u8; 32];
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

#[test]
fn pal_split_negotiation_enforces_versions_and_transport_capabilities() {
    let desktop_caps = PalCaps::SURFACE_FRAME
        .union(PalCaps::INPUT_EVENTS)
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::SHADER_SESSION)
        .union(PalCaps::SERVICE_IPC);
    let desktop_req = PalHandshakeRequest::desktop_surface(PROCESS_ABI_VERSION, desktop_caps);
    let desktop_desc = negotiate_pal_abi(&desktop_req).expect("valid desktop PAL handshake");
    assert_eq!(desktop_desc.magic, CRANOS_ABI_PAL_MAGIC);
    assert_eq!(desktop_desc.pal_version, CRANOS_ABI_PAL_VERSION);
    assert_eq!(desktop_desc.ui_ipc_version, CRANOS_ABI_UI_VERSION);
    assert_eq!(desktop_desc.transport, PalTransport::DesktopSurfaceExchange);
    assert_eq!(desktop_desc.caps, desktop_caps);

    let hosted_caps = desktop_caps.union(PalCaps::CRANSCRIPT_LIVE_UI);
    let hosted_req = PalHandshakeRequest::hosted_syscall(CRANOS_ABI_PAL_VERSION, hosted_caps);
    let hosted_desc = negotiate_pal_abi(&hosted_req).expect("valid hosted syscall PAL handshake");
    assert_eq!(hosted_desc.transport, PalTransport::HostedSyscallInt81);
    assert!(hosted_desc.caps.contains(PalCaps::CRANSCRIPT_LIVE_UI));

    let sandbox_caps = PalCaps::SURFACE_FRAME
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::SANDBOX_EXCHANGE);
    let sandbox_req = PalHandshakeRequest::static_sandbox(CRANOS_ABI_PAL_VERSION, sandbox_caps);
    let sandbox_desc = negotiate_pal_abi(&sandbox_req).expect("valid static sandbox PAL handshake");
    assert_eq!(sandbox_desc.transport, PalTransport::StaticSandboxExchange);

    // Desktop surface apps cannot request static sandbox exchange or Ring-3 CranScript syscall mode.
    let bad_desktop = PalHandshakeRequest::desktop_surface(
        PROCESS_ABI_VERSION,
        PalCaps::SURFACE_FRAME.union(PalCaps::SANDBOX_EXCHANGE),
    );
    assert_eq!(
        negotiate_pal_abi(&bad_desktop),
        Err(AbiNegotiationError::CapabilityForbiddenForTransport {
            transport: PalTransport::DesktopSurfaceExchange,
            forbidden: PalCaps::SANDBOX_EXCHANGE.bits(),
        })
    );

    // Static sandbox ELFs cannot request host service IPC.
    let bad_sandbox = PalHandshakeRequest::static_sandbox(
        CRANOS_ABI_PAL_VERSION,
        PalCaps::SANDBOX_EXCHANGE.union(PalCaps::SERVICE_IPC),
    );
    assert_eq!(
        negotiate_pal_abi(&bad_sandbox),
        Err(AbiNegotiationError::CapabilityForbiddenForTransport {
            transport: PalTransport::StaticSandboxExchange,
            forbidden: PalCaps::SERVICE_IPC.bits(),
        })
    );

    // Mismatched PAL, UI, process, worker versions, bad magic, unknown bits, and reserved bytes fail closed.
    let mut bad_pal_ver = hosted_req;
    bad_pal_ver.pal_version = CRANOS_ABI_PAL_VERSION + 1;
    assert_eq!(
        negotiate_pal_abi(&bad_pal_ver),
        Err(AbiNegotiationError::PalVersionMismatch {
            expected: CRANOS_ABI_PAL_VERSION,
            got: CRANOS_ABI_PAL_VERSION + 1,
        })
    );

    let mut bad_ui_ver = hosted_req;
    bad_ui_ver.ui_ipc_version = CRANOS_ABI_UI_VERSION + 2;
    assert_eq!(
        negotiate_pal_abi(&bad_ui_ver),
        Err(AbiNegotiationError::UiVersionMismatch {
            expected: CRANOS_ABI_UI_VERSION,
            got: CRANOS_ABI_UI_VERSION + 2,
        })
    );

    let mut bad_proc_ver = desktop_req;
    bad_proc_ver.process_abi_version = PROCESS_ABI_VERSION ^ 1;
    assert_eq!(
        negotiate_pal_abi(&bad_proc_ver),
        Err(AbiNegotiationError::ProcessVersionMismatch {
            expected: PROCESS_ABI_VERSION,
            got: PROCESS_ABI_VERSION ^ 1,
        })
    );

    let mut bad_worker_ver = hosted_req;
    bad_worker_ver.worker_abi_version = WORKER_ABI_VERSION + 1;
    assert_eq!(
        negotiate_pal_abi(&bad_worker_ver),
        Err(AbiNegotiationError::WorkerVersionMismatch {
            expected: WORKER_ABI_VERSION,
            got: WORKER_ABI_VERSION + 1,
        })
    );

    let mut bad_magic = hosted_req;
    bad_magic.magic = 0xDEAD_BEEF;
    assert_eq!(
        negotiate_pal_abi(&bad_magic),
        Err(AbiNegotiationError::BadMagic(0xDEAD_BEEF))
    );

    let mut bad_reserved = hosted_req;
    bad_reserved.reserved = 1;
    assert_eq!(
        negotiate_pal_abi(&bad_reserved),
        Err(AbiNegotiationError::ReservedNonZero(1))
    );

    let mut unknown_caps = hosted_req;
    unknown_caps.requested_caps = PalCaps::from_bits(1 << 31);
    assert_eq!(
        negotiate_pal_abi(&unknown_caps),
        Err(AbiNegotiationError::UnknownCapabilityBits(1 << 31))
    );
}

#[test]
fn static_sandbox_exchange_packet_roundtrips_and_rejects_mismatch() {
    let mut pkt = StaticSandboxExchangePacket::request(7, 42, 1337);
    pkt.result = 9001;
    let raw = pkt.encode();
    let decoded = StaticSandboxExchangePacket::decode(&raw).expect("valid packet decodes");
    assert_eq!(decoded, pkt);
    assert_eq!(decoded.magic, SANDBOX_EXCHANGE_MAGIC);
    assert_eq!(decoded.version, SANDBOX_EXCHANGE_VERSION);

    let mut bad_ver = raw;
    bad_ver[4..6].copy_from_slice(&(SANDBOX_EXCHANGE_VERSION + 1).to_le_bytes());
    assert_eq!(
        StaticSandboxExchangePacket::decode(&bad_ver),
        Err(AbiNegotiationError::PalVersionMismatch {
            expected: SANDBOX_EXCHANGE_VERSION,
            got: SANDBOX_EXCHANGE_VERSION + 1,
        })
    );

    let mut bad_magic = raw;
    bad_magic[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    assert_eq!(
        StaticSandboxExchangePacket::decode(&bad_magic),
        Err(AbiNegotiationError::BadMagic(0x1234_5678))
    );

    assert!(StaticSandboxExchangePacket::decode(&raw[..16]).is_err());
}

#[test]
fn per_session_shader_handles_and_cranscript_live_ui_isolate_processes_and_reclaim_on_crash() {
    let broker = Rc::new(RefCell::new(Ring3UiSessionBroker::new(
        TEST_SM,
        TEST_COMPILER_ID,
    )));
    let mut client_a = Ring3UiClient::new(DirectBrokerTransport {
        broker: Rc::clone(&broker),
        proc_id: 101,
    });
    let mut client_b = Ring3UiClient::new(DirectBrokerTransport {
        broker: Rc::clone(&broker),
        proc_id: 202,
    });

    // Version mismatch and non-zero reserved wire headers must fail closed with zero state mutation.
    let bad_version_frame = UiIpcHeader {
        magic: CRANOS_ABI_UI_MAGIC,
        version: CRANOS_ABI_UI_VERSION + 1,
        op: UiIpcOp::Handshake,
        flags: UI_IPC_FLAG_REQUEST,
        reserved: 0,
        payload_len: 0,
        req_id: 9,
        status: 0,
    }
    .encode();
    assert_eq!(client_a.exchange_raw(&bad_version_frame), Err(EINVAL));
    let bad_reserved_frame = UiIpcHeader {
        magic: CRANOS_ABI_UI_MAGIC,
        version: CRANOS_ABI_UI_VERSION,
        op: UiIpcOp::OpenSession,
        flags: UI_IPC_FLAG_REQUEST,
        reserved: 1,
        payload_len: 0,
        req_id: 10,
        status: 0,
    }
    .encode();
    assert_eq!(client_a.exchange_raw(&bad_reserved_frame), Err(EINVAL));
    assert_eq!(broker.borrow().telemetry().active_sessions, 0);
    assert_eq!(broker.borrow().telemetry().malformed_frames, 2);

    // Valid handshakes for Proc A (CranScript live UI) and Proc B (Native Cranpose Liquid).
    let caps_a = PalCaps::SURFACE_FRAME
        .union(PalCaps::INPUT_EVENTS)
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::CRANSCRIPT_LIVE_UI)
        .union(PalCaps::SHADER_SESSION);
    let hs_a = client_a
        .handshake(
            &PalHandshakeRequest::hosted_syscall(CRANOS_ABI_PAL_VERSION, caps_a),
            UiSessionKind::CranScriptLiveUi,
        )
        .expect("proc A handshake");
    assert_eq!(hs_a.pinned_target_sm, TEST_SM);
    assert_eq!(hs_a.pinned_compiler_id, TEST_COMPILER_ID);

    let caps_b = PalCaps::SURFACE_FRAME
        .union(PalCaps::INPUT_EVENTS)
        .union(PalCaps::LIQUID_CONTROLS)
        .union(PalCaps::SHADER_SESSION);
    let _hs_b = client_b
        .handshake(
            &PalHandshakeRequest::hosted_syscall(CRANOS_ABI_PAL_VERSION, caps_b),
            UiSessionKind::NativeCranposeLiquid,
        )
        .expect("proc B handshake");

    let surf_a = client_a
        .open_session(UiSessionKind::CranScriptLiveUi)
        .expect("open surf A");
    let surf_b = client_b
        .open_session(UiSessionKind::NativeCranposeLiquid)
        .expect("open surf B");
    assert_ne!(surf_a, surf_b);

    // Reject legacy v1 pack, wrong compiler ID, and wrong SM fail-closed.
    let (hash_a, pack_a) =
        make_crnp_v2_pack(TEST_SM, TEST_COMPILER_ID, CUSTOM_WGSL_A, "fs_liquid_a");
    let (_, bad_compiler_pack) =
        make_crnp_v2_pack(TEST_SM, TEST_COMPILER_ID ^ 1, CUSTOM_WGSL_A, "fs_liquid_a");
    let (_, bad_sm_pack) = make_crnp_v2_pack(89, TEST_COMPILER_ID, CUSTOM_WGSL_A, "fs_liquid_a");
    let v1_pack = encode_crnp_v1_pack(TEST_SM, &[(hash_a, fnv1a64(b"fs_liquid_a"), &[0u8; 40])]);
    assert_eq!(
        client_a.register_shader_pack(surf_a, &bad_compiler_pack),
        Err(EACCES)
    );
    assert_eq!(
        client_a.register_shader_pack(surf_a, &bad_sm_pack),
        Err(EINVAL)
    );
    assert_eq!(client_a.register_shader_pack(surf_a, &v1_pack), Err(EACCES));

    // Register valid CRNP v2 packs per session and mint opaque handles.
    let (_pack_id_a, count_a) = client_a
        .register_shader_pack(surf_a, &pack_a)
        .expect("register pack A");
    assert_eq!(count_a, 1);
    let handle_a = client_a
        .resolve_shader_handle(surf_a, hash_a, "fs_liquid_a", TEST_SM)
        .expect("mint handle A");
    assert!(handle_a.is_present());
    assert!(!handle_a.cached);
    let handle_a_cached = client_a
        .resolve_shader_handle(surf_a, hash_a, "fs_liquid_a", TEST_SM)
        .expect("cached handle A");
    assert_eq!(handle_a_cached.handle_id, handle_a.handle_id);
    assert_eq!(handle_a_cached.handle_token, handle_a.handle_token);
    assert!(handle_a_cached.cached);

    let (hash_b, pack_b) =
        make_crnp_v2_pack(TEST_SM, TEST_COMPILER_ID, CUSTOM_WGSL_B, "fs_liquid_b");
    client_b
        .register_shader_pack(surf_b, &pack_b)
        .expect("register pack B");
    let handle_b = client_b
        .resolve_shader_handle(surf_b, hash_b, "fs_liquid_b", TEST_SM)
        .expect("mint handle B");

    // Cross-session and forged handle access MUST fail closed with EACCES.
    assert_eq!(client_a.authorize_shader_handle(surf_a, handle_a), Ok(()));
    assert_eq!(client_b.authorize_shader_handle(surf_b, handle_b), Ok(()));
    assert_eq!(
        client_b.authorize_shader_handle(surf_b, handle_a),
        Err(EACCES)
    );
    assert_eq!(
        client_a.authorize_shader_handle(surf_b, handle_b),
        Err(EACCES)
    );
    assert_eq!(
        client_a.authorize_shader_handle(
            surf_a,
            WireShaderHandle {
                handle_id: handle_a.handle_id,
                handle_token: handle_a.handle_token ^ 1,
                cached: false,
            },
        ),
        Err(EACCES)
    );

    // Evaluate real live CranScript UI, mutate via interactive control click, commit with custom shader.
    let mut live_ui = Ring3CranScriptLiveUi::new(1);
    let f1 = live_ui
        .render_frame(CRANSCRIPT_LIVE_UI)
        .expect("render frame 1");
    assert!(f1.texts.iter().any(|t| t == "taps=0 glow=true"));
    assert!(f1.interactive_controls.iter().any(|c| c == "Boost"));
    assert!(
        f1.interactive_controls
            .iter()
            .any(|c| c.starts_with("switch#"))
    );
    let h1 = Ring3CranScriptLiveUi::frame_state_hash(&f1);

    let ack1 = client_a
        .commit_ui_frame(&UiFrameCommit {
            surface_id: surf_a,
            width: 560,
            height: 384,
            frame_seq: 1,
            liquid_controls: f1.interactive_controls.len() as u32,
            shader_handle: handle_a,
            state_hash: h1,
            summary: "cranscript:frame1",
        })
        .expect("commit frame 1");
    assert_eq!(ack1.accepted_frames, 1);
    assert!(ack1.shader_authorized);

    // Committing on surf_b using surf_a's custom shader handle MUST fail closed.
    assert_eq!(
        client_b.commit_ui_frame(&UiFrameCommit {
            surface_id: surf_b,
            width: 560,
            height: 384,
            frame_seq: 1,
            liquid_controls: 2,
            shader_handle: handle_a,
            state_hash: h1,
            summary: "cross-session-attempt",
        }),
        Err(EACCES)
    );

    // Deliver click input and re-evaluate live CranScript UI.
    assert_eq!(
        client_a.deliver_input(surf_a, UiInputKind::Click, 80, 120),
        Ok(1)
    );
    live_ui
        .trigger_control(CRANSCRIPT_LIVE_UI, "Boost", None)
        .expect("trigger Boost");
    let f2 = live_ui
        .render_frame(CRANSCRIPT_LIVE_UI)
        .expect("render frame 2");
    assert!(f2.texts.iter().any(|t| t == "taps=1 glow=true"));
    let h2 = Ring3CranScriptLiveUi::frame_state_hash(&f2);
    assert_ne!(h1, h2);
    let ack2 = client_a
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
        .expect("commit frame 2");
    assert_eq!(ack2.accepted_frames, 2);

    // Simulate sudden Ring-3 crash of proc A: revoke_process(101) reclaims 100% of A's resources
    // while leaving proc B's session and shader handle 100% operational.
    let rev = broker.borrow_mut().revoke_process(101);
    assert_eq!(rev.sessions_closed, 1);
    assert_eq!(rev.shader_packs_revoked, 1);
    assert_eq!(rev.shader_handles_revoked, 1);
    assert_eq!(broker.borrow().session_handle_count(surf_a), 0);
    assert_eq!(broker.borrow().session_handle_count(surf_b), 1);
    assert_eq!(
        client_a.authorize_shader_handle(surf_a, handle_a),
        Err(ENOENT)
    );

    // Sibling proc B continues operating normally and then closes cleanly to zero leaks.
    assert_eq!(client_b.authorize_shader_handle(surf_b, handle_b), Ok(()));
    let ack_b = client_b
        .commit_ui_frame(&UiFrameCommit {
            surface_id: surf_b,
            width: 560,
            height: 384,
            frame_seq: 1,
            liquid_controls: 3,
            shader_handle: handle_b,
            state_hash: 0xABCD,
            summary: "liquid:survivor",
        })
        .expect("proc B survives proc A crash");
    assert_eq!(ack_b.accepted_frames, 1);
    assert!(ack_b.shader_authorized);

    let close_b = client_b.close_session(surf_b).expect("close surf B");
    assert_eq!(close_b.packs_revoked, 1);
    assert_eq!(close_b.handles_revoked, 1);

    let final_tel = broker.borrow().telemetry();
    assert_eq!(final_tel.active_sessions, 0);
    assert_eq!(final_tel.live_shader_packs, 0);
    assert_eq!(final_tel.live_shader_handles, 0);
    assert!(final_tel.cross_session_denials >= 4);
    assert_eq!(final_tel.process_teardowns, 1);
}

#[test]
fn cranscript_ring3_live_ui_denies_ambient_hardware_and_enforces_budgets() {
    let mut live_ui = Ring3CranScriptLiveUi::new(1);
    for primitive in [
        "pci_read32(0, 0, 0, 0)",
        "rdmsr(0x10)",
        "raw_syscall(1)",
        "ssd_read(0)",
    ] {
        let script = format!("fn App() {{ let x = {primitive}; Text(\"\" + x); }}");
        let err = live_ui
            .render_frame(&script)
            .expect_err("ambient primitive must fail closed");
        assert!(
            err.message.contains("denied")
                || err.message.contains("ambient")
                || err.message.contains("unhandled"),
            "unexpected diagnostic for {primitive}: {err:?}"
        );
    }

    // Infinite loop must trip step budget instead of hanging Ring 3.
    let spin_script = "fn App() { let i = 0; while i >= 0 { i = i + 1; } Text(\"never\"); }";
    let spin_err = live_ui
        .render_frame(spin_script)
        .expect_err("infinite loop must hit resource limit");
    assert!(
        spin_err.message.contains("step") || spin_err.message.contains("limit"),
        "unexpected spin diagnostic: {spin_err:?}"
    );
}

#[test]
fn external_app_recovery_status_stays_recovery_only_and_hidden_from_ring3() {
    let status = ExternalAppRecoveryStatus::canonical();
    assert_eq!(status.entry_symbol, "cranos_kernel::boot");
    assert!(status.recovery_only);
    assert!(!status.exposed_to_ring3);
    assert!(status.desktop_apps_isolated_ring3);
    assert!(status.cranscript_live_ui_isolated_ring3);
}
