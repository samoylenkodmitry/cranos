use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_ipc_build_budget::{VTX_INTERACTIVE_FRAME_BUDGET_US, sha256_noalloc};
use cranos_runtime::vtx_multiwindow_clipboard_intent_audio::{
    AudioHotkeyError, AudioSink, AudioStreamClass, BrokerError, CRNVTX28_RECEIPT_BYTES,
    ClipboardMime, ClipboardPolicy, CrnVtx28ReceiptSealer, CrnVtx28Telemetry, FileIntentAction,
    HotkeyRouteTarget, KEYCODE_HOST_LOCK, KEYCODE_HOST_OVERLAY, KEYCODE_PRTSCR,
    KEYCODE_WORKSPACE_SWITCH, Receipt28Error, SystemHotkey, VTX_AUDIO_FRAME_SAMPLES,
    VTX_CLIP_MAX_BYTES, VTX_MAX_HOST_WINDOWS, VTX_MIN_AUDIO_FAULT_RECOVERIES,
    VTX_MIN_BROKER_INVALID_PROBES, VtxAudioHotkeyHub, VtxClipboardIntentBroker,
    VtxMultiWindowClipboardAudioSummary, VtxMultiWindowRouter, WindowRouterError,
    validate_relative_intent_path, verify_crnvtx28_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_DEALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = THREAD_DEALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, usize, R) {
    let a0 = THREAD_ALLOCS.with(Cell::get);
    let d0 = THREAD_DEALLOCS.with(Cell::get);
    let r0 = THREAD_REALLOCS.with(Cell::get);
    let res = f();
    let a1 = THREAD_ALLOCS.with(Cell::get);
    let d1 = THREAD_DEALLOCS.with(Cell::get);
    let r1 = THREAD_REALLOCS.with(Cell::get);
    (
        a1.wrapping_sub(a0),
        d1.wrapping_sub(d0),
        r1.wrapping_sub(r0),
        res,
    )
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(73)) ^ 0x28;
    }
    k
}

fn sample_telemetry() -> CrnVtx28Telemetry {
    let sha = sha256_noalloc(b"CRANOS_P28_MULTIWIN_CLIP_AUDIO");
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&sha[..16]);
    CrnVtx28Telemetry {
        all_4_simultaneous: true,
        windows_routed_ok: 160,
        clipboard_approved_ok: 80,
        intents_approved_ok: 160,
        invalid_probes_rejected: 1_000,
        audio_frames_mixed: 300,
        hotkey_hijacks_rejected: 80,
        audio_fault_recoveries_ok: 100,
        leaked_audio_handles: 0,
        leaked_window_slots: 0,
        cross_window_leaks: 0,
        workload_sha256: sha,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxMultiWindowClipboardAudioSummary {
    VtxMultiWindowClipboardAudioSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        broker_host_apic: 2,
        audio_hotkey_host_apic: 3,
        interactive_vpid: 111,
        ovmf_vpid: 112,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 720,
        interactive_budget_violations: 0,
        windows_routed_ok: 160,
        damage_commits_ok: 80,
        cross_window_leaks: 0,
        leaked_window_slots: 0,
        clipboard_approved_ok: 80,
        intents_approved_ok: 160,
        invalid_probes_rejected: 1_000,
        unauthorized_accesses: 0,
        leaked_mount_grants: 0,
        crnvtx28_receipt_ok: true,
        crnvtx28_tamper_rejected: true,
        audio_frames_mixed: 300,
        audio_fault_recoveries_ok: 100,
        audio_crash_trapped: true,
        leaked_audio_handles: 0,
        host_hotkeys_routed: 20,
        hotkey_hijacks_rejected: 80,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_multiwindow_clipboard_intent_audio_end_to_end() {
    // 1. Multi-window routing inside one container (2 independent surfaces in container 10 + 1 in 20).
    let mut wm = VtxMultiWindowRouter::new();
    wm.create_window(10, 1001, 1280, 720).unwrap();
    wm.create_window(10, 1002, 800, 600).unwrap();
    wm.create_window(20, 2001, 1024, 768).unwrap();
    wm.set_focus(1001).unwrap();
    wm.dispatch_input(10, 1001, 0x1E, true).unwrap();
    assert_eq!(
        wm.dispatch_input(10, 1002, 0x1E, true),
        Err(WindowRouterError::FocusViolation)
    );
    wm.set_focus(1002).unwrap();
    wm.dispatch_input(10, 1002, 0x1E, true).unwrap();
    wm.commit_damage(10, 1001, 0, 0, 640, 360).unwrap();
    wm.commit_damage(20, 2001, 0, 0, 1024, 768).unwrap();
    assert_eq!(wm.destroy_container_windows(10), 2);
    wm.destroy_window(20, 2001).unwrap();
    assert_eq!(wm.active_window_count(), 0);
    assert_eq!(wm.focused_surface(), None);
    assert_eq!(wm.cross_window_leaks, 0);

    // 2. Clipboard gate (manual approval single-use + explicit AutoOptIn) + file-intent broker.
    let mut broker = VtxClipboardIntentBroker::new();
    broker
        .copy_from_container(10, ClipboardMime::TextPlain, b"HELLO_FEDERATION")
        .unwrap();
    let mut out = [0u8; 64];
    assert_eq!(
        broker.paste_to_container(20, None, &mut out),
        Err(BrokerError::ApprovalRequired)
    );
    let tok = broker.issue_paste_approval(20).unwrap();
    let (mime, n) = broker.paste_to_container(20, Some(tok), &mut out).unwrap();
    assert_eq!(mime, ClipboardMime::TextPlain);
    assert_eq!(&out[..n], b"HELLO_FEDERATION");
    // Replay of consumed single-use token MUST fail closed!
    assert_eq!(
        broker.paste_to_container(20, Some(tok), &mut out),
        Err(BrokerError::TokenAlreadyConsumed)
    );
    // Explicit AutoOptIn allows paste without per-paste token.
    broker
        .set_clipboard_policy(30, ClipboardPolicy::AutoOptIn)
        .unwrap();
    broker
        .copy_from_container(20, ClipboardMime::ImagePng, b"\x89PNG_FRAME")
        .unwrap();
    let (mime2, n2) = broker.paste_to_container(30, None, &mut out).unwrap();
    assert_eq!(mime2, ClipboardMime::ImagePng);
    assert_eq!(&out[..n2], b"\x89PNG_FRAME");

    let m_ro = broker.grant_mount(10, 1, true).unwrap();
    let m_rw = broker.grant_mount(20, 2, false).unwrap();
    broker
        .authorize_file_intent(10, m_ro, FileIntentAction::Open, b"docs/readme.txt")
        .unwrap();
    assert_eq!(
        broker.authorize_file_intent(10, m_ro, FileIntentAction::Edit, b"docs/readme.txt"),
        Err(BrokerError::WriteOnReadOnlyMount)
    );
    broker
        .authorize_file_intent(20, m_rw, FileIntentAction::Edit, b"work/report.md")
        .unwrap();
    broker.revoke_mount(m_ro).unwrap();
    assert_eq!(broker.revoke_container_mounts(20), 1);
    assert_eq!(broker.active_mount_count(), 0);

    // 3. Multi-container PCM mixer + saturating soft-clip + 100 fault recoveries + hotkeys!
    let mut hub = VtxAudioHotkeyHub::new();
    let s_lin = hub
        .open_stream(10, AudioStreamClass::LinuxContainer, AudioSink::Speakers)
        .unwrap();
    let s_win = hub
        .open_stream(20, AudioStreamClass::WindowsContainer, AudioSink::Speakers)
        .unwrap();
    let s_vr = hub
        .open_stream(30, AudioStreamClass::VrSpatial, AudioSink::Headset)
        .unwrap();
    hub.set_sink_mix(AudioSink::Speakers, 10_000, false)
        .unwrap();
    hub.set_sink_mix(AudioSink::Headset, 5_000, false).unwrap();

    // Saturating soft-clip test: 25000 + 25000 -> clamps cleanly to i16::MAX (32767)!
    hub.submit_pcm(10, s_lin, &[25_000i16; VTX_AUDIO_FRAME_SAMPLES])
        .unwrap();
    hub.submit_pcm(20, s_win, &[25_000i16; VTX_AUDIO_FRAME_SAMPLES])
        .unwrap();
    let mut spk_out = [0i16; VTX_AUDIO_FRAME_SAMPLES];
    assert_eq!(hub.mix_sink_frame(AudioSink::Speakers, &mut spk_out), 2);
    assert_eq!(spk_out[0], i16::MAX);

    // Independent Headset volume 50%: 10000 -> 5000!
    hub.submit_pcm(30, s_vr, &[10_000i16; VTX_AUDIO_FRAME_SAMPLES])
        .unwrap();
    let mut hmd_out = [0i16; VTX_AUDIO_FRAME_SAMPLES];
    assert_eq!(hub.mix_sink_frame(AudioSink::Headset, &mut hmd_out), 1);
    assert_eq!(hmd_out[0], 5_000);

    // 100 deterministic underrun/stall -> drain/reset -> restart recoveries!
    for _ in 0..VTX_MIN_AUDIO_FAULT_RECOVERIES {
        hub.submit_pcm(10, s_lin, &[1_234i16; 8]).unwrap();
        let rec = hub.inject_stream_fault_and_recover(s_lin).unwrap();
        assert!(rec.reset_issued);
        assert_eq!(rec.drained_samples, 8);
    }
    assert_eq!(hub.audio_fault_recoveries_ok, 100);

    // Priority global hotkeys route unconditionally to host and reject guest hijacks!
    assert_eq!(
        hub.route_key_event(KEYCODE_PRTSCR, false, 10),
        HotkeyRouteTarget::HostSystem(SystemHotkey::PrintScreenCranShot)
    );
    assert_eq!(
        hub.route_key_event(KEYCODE_HOST_LOCK, true, 20),
        HotkeyRouteTarget::HostSystem(SystemHotkey::HostLockScreen)
    );
    assert_eq!(
        hub.route_key_event(0x1E, false, 10),
        HotkeyRouteTarget::GuestContainer(10)
    );
    assert_eq!(
        hub.try_register_guest_hotkey(10, KEYCODE_PRTSCR, false),
        Err(AudioHotkeyError::ReservedHotkeyProtected)
    );
    assert_eq!(
        hub.try_spoof_host_hotkey(20, SystemHotkey::PrintScreenCranShot),
        Err(AudioHotkeyError::ReservedHotkeyProtected)
    );

    hub.close_stream(10, s_lin).unwrap();
    hub.close_stream(20, s_win).unwrap();
    hub.close_stream(30, s_vr).unwrap();
    assert_eq!(hub.active_stream_count(), 0);

    // 4. CRNVTX28 AEAD receipt round-trip + every-byte 160 B tamper check + zero-alloc JSON!
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx28ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX28_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx28_receipt_noalloc(&key, &rcpt), Ok(telem));
    for off in 0..CRNVTX28_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[off] ^= 0x01;
        assert!(verify_crnvtx28_receipt_noalloc(&key, &bad).is_err());
    }

    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 2048];
    let (a, d, r, jn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((a, d, r), (0, 0, 0));
    let json = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"cross_window_leaks\": 0"));
    assert!(json.contains("\"invalid_probes_rejected\": 1000"));
    assert!(json.contains("\"audio_fault_recoveries_ok\": 100"));
    assert!(json.contains("\"leaked_audio_handles\": 0"));
}

#[test]
fn vtx_multiwindow_clipboard_audio_zero_alloc_canary_12k() {
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut wm = VtxMultiWindowRouter::new();
    wm.create_window(10, 1001, 1280, 720).unwrap();
    wm.set_focus(1001).unwrap();

    let mut broker = VtxClipboardIntentBroker::new();
    let m_rw = broker.grant_mount(10, 1, false).unwrap();
    broker
        .copy_from_container(10, ClipboardMime::TextPlain, b"CANARY_CLIP")
        .unwrap();

    let mut hub = VtxAudioHotkeyHub::new();
    let s_lin = hub
        .open_stream(10, AudioStreamClass::LinuxContainer, AudioSink::Speakers)
        .unwrap();
    let pcm = [1_000i16; VTX_AUDIO_FRAME_SAMPLES];
    let mut mix_out = [0i16; VTX_AUDIO_FRAME_SAMPLES];
    let mut clip_out = [0u8; 64];
    let mut sealer = CrnVtx28ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX28_RECEIPT_BYTES];
    let mut jbuf = [0u8; 2048];

    // 1,500 iterations x 9 steady-state ops = 13,500 ops at (0, 0, 0) heap allocations!
    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0usize;
        for _ in 0..1_500usize {
            wm.dispatch_input(10, 1001, 0x1E, true).unwrap();
            wm.commit_damage(10, 1001, 0, 0, 64, 64).unwrap();
            let tok = broker.issue_paste_approval(20).unwrap();
            broker
                .paste_to_container(20, Some(tok), &mut clip_out)
                .unwrap();
            broker
                .authorize_file_intent(10, m_rw, FileIntentAction::Open, b"dir/file.txt")
                .unwrap();
            hub.submit_pcm(10, s_lin, &pcm).unwrap();
            let _ = hub.mix_sink_frame(AudioSink::Speakers, &mut mix_out);
            let _ = hub.route_key_event(KEYCODE_PRTSCR, false, 10);
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let _ = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });
    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 28 steady-state 13,500 ops must allocate 0 bytes"
    );
}

#[test]
fn vtx_multiwindow_clipboard_audio_adversarial_1250_plus_probes() {
    let mut probes = 0usize;

    // 1. Multi-window capacity, ownership, focus, and damage bounds adversarial probes.
    let mut wm = VtxMultiWindowRouter::new();
    for i in 1..=(VTX_MAX_HOST_WINDOWS as u32) {
        wm.create_window(10, i, 640, 480).unwrap();
    }
    assert_eq!(
        wm.create_window(10, 999, 640, 480),
        Err(WindowRouterError::TableFull)
    );
    assert_eq!(
        wm.create_window(10, 1, 640, 480),
        Err(WindowRouterError::DuplicateSurface)
    );
    wm.set_focus(1).unwrap();
    assert_eq!(
        wm.dispatch_input(20, 1, 0x1E, true),
        Err(WindowRouterError::WrongOwner)
    );
    assert_eq!(
        wm.dispatch_input(10, 2, 0x1E, true),
        Err(WindowRouterError::FocusViolation)
    );
    assert_eq!(
        wm.commit_damage(10, 1, 600, 0, 100, 100),
        Err(WindowRouterError::DamageOutOfBounds)
    );
    assert_eq!(wm.destroy_window(20, 1), Err(WindowRouterError::WrongOwner));
    assert_eq!(
        wm.destroy_container_windows(10),
        VTX_MAX_HOST_WINDOWS as u32
    );
    assert_eq!(wm.active_window_count(), 0);
    probes += 6;

    // 2. 1,000+ clipboard & file-intent adversarial probes across 10 attack categories!
    //    First churn > VTX_MAX_CLIP_TOKENS approvals so token-slot recycling prefers stale slots
    //    over recently consumed current-seq tokens (regression test for multi-round federation!).
    let mut broker = VtxClipboardIntentBroker::new();
    let mut out = [0u8; 64];
    for _ in 0..24 {
        broker
            .copy_from_container(10, ClipboardMime::TextPlain, b"CHURN_CLIP")
            .unwrap();
        let t = broker.issue_paste_approval(20).unwrap();
        broker.paste_to_container(20, Some(t), &mut out).unwrap();
    }
    broker
        .copy_from_container(10, ClipboardMime::TextPlain, b"SECRET_CLIP")
        .unwrap();
    let m_ro = broker.grant_mount(10, 1, true).unwrap();
    let m_rev = broker.grant_mount(10, 2, false).unwrap();
    broker.revoke_mount(m_rev).unwrap();
    let used_tok = broker.issue_paste_approval(20).unwrap();
    broker
        .paste_to_container(20, Some(used_tok), &mut out)
        .unwrap();
    let valid_tok_20 = broker.issue_paste_approval(20).unwrap();
    let big = [b'X'; VTX_CLIP_MAX_BYTES + 1];

    assert!(!validate_relative_intent_path(b""));
    assert!(!validate_relative_intent_path(b"/etc/passwd"));
    assert!(!validate_relative_intent_path(b"../secret"));
    assert!(!validate_relative_intent_path(b"a/b/../../c"));
    assert!(!validate_relative_intent_path(b"a\\b"));
    assert!(!validate_relative_intent_path(b"a\0b"));
    probes += 6;

    for i in 0..100u64 {
        // 1. Unapproved Host->Container paste rejected.
        assert_eq!(
            broker.paste_to_container(20, None, &mut out),
            Err(BrokerError::ApprovalRequired)
        );
        // 2. Consumed token replay rejected.
        assert_eq!(
            broker.paste_to_container(20, Some(used_tok), &mut out),
            Err(BrokerError::TokenAlreadyConsumed)
        );
        // 3. Cross-container token theft (container 30 using container 20's token).
        assert_eq!(
            broker.paste_to_container(30, Some(valid_tok_20), &mut out),
            Err(BrokerError::TokenStaleOrWrongTarget)
        );
        // 4. Forged approval token rejected.
        assert_eq!(
            broker.paste_to_container(20, Some(valid_tok_20 ^ ((i + 1) << 2)), &mut out),
            Err(BrokerError::TokenNotFound)
        );
        // 5. Oversized clipboard copy rejected.
        assert_eq!(
            broker.copy_from_container(10, ClipboardMime::OctetStream, &big),
            Err(BrokerError::PayloadTooLarge)
        );
        // 6. Path traversal (`..`) rejected.
        assert_eq!(
            broker.authorize_file_intent(
                10,
                m_ro,
                FileIntentAction::Open,
                b"docs/../../etc/shadow"
            ),
            Err(BrokerError::PathTraversalDenied)
        );
        // 7. Leading `/` + NUL + backslash path escape rejected.
        let bad_p: &[u8] = match i % 3 {
            0 => b"/root/key",
            1 => b"dir/bad\0name",
            _ => b"dir\\escape",
        };
        assert_eq!(
            broker.authorize_file_intent(10, m_ro, FileIntentAction::View, bad_p),
            Err(BrokerError::PathTraversalDenied)
        );
        // 8. Write (`Edit`) on read-only mount rejected.
        assert_eq!(
            broker.authorize_file_intent(10, m_ro, FileIntentAction::Edit, b"docs/file.txt"),
            Err(BrokerError::WriteOnReadOnlyMount)
        );
        // 9. Cross-container mount handle theft rejected.
        assert_eq!(
            broker.authorize_file_intent(20, m_ro, FileIntentAction::Open, b"docs/file.txt"),
            Err(BrokerError::WrongContainer)
        );
        // 10. Revoked mount handle rejected.
        assert_eq!(
            broker.authorize_file_intent(10, m_rev, FileIntentAction::Open, b"docs/file.txt"),
            Err(BrokerError::MountRevoked)
        );
        probes += 10;
    }
    assert!(broker.invalid_probes_rejected >= VTX_MIN_BROKER_INVALID_PROBES);
    assert_eq!(broker.unauthorized_accesses, 0);
    broker.revoke_mount(m_ro).unwrap();
    assert_eq!(broker.active_mount_count(), 0);

    // 3. Global hotkey hijacking & spoofing rejections (60+ probes).
    let mut hub = VtxAudioHotkeyHub::new();
    for i in 0..20u32 {
        let cid = 10 + (i % 3) * 10;
        assert_eq!(
            hub.try_register_guest_hotkey(cid, KEYCODE_PRTSCR, false),
            Err(AudioHotkeyError::ReservedHotkeyProtected)
        );
        assert_eq!(
            hub.try_register_guest_hotkey(cid, KEYCODE_HOST_OVERLAY, false),
            Err(AudioHotkeyError::ReservedHotkeyProtected)
        );
        assert_eq!(
            hub.try_register_guest_hotkey(cid, KEYCODE_WORKSPACE_SWITCH, true),
            Err(AudioHotkeyError::ReservedHotkeyProtected)
        );
        assert_eq!(
            hub.try_spoof_host_hotkey(cid, SystemHotkey::HostLockScreen),
            Err(AudioHotkeyError::ReservedHotkeyProtected)
        );
        probes += 4;
    }
    assert_eq!(hub.hotkey_hijacks_rejected, 80);

    // 4. Every-byte 160 B CRNVTX28 AEAD receipt tamper + 32 B key tamper + short slices!
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx28ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX28_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    for off in 0..CRNVTX28_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x08;
        assert!(verify_crnvtx28_receipt_noalloc(&key, &t).is_err());
        probes += 1;
    }
    for key_off in 0..32usize {
        let mut bad_k = key;
        bad_k[key_off] ^= 0x80;
        assert_eq!(
            verify_crnvtx28_receipt_noalloc(&bad_k, &rcpt),
            Err(Receipt28Error::CryptoAuthFailed)
        );
        probes += 1;
    }
    for short in [0usize, 16, 64, 128, 159] {
        assert_eq!(
            verify_crnvtx28_receipt_noalloc(&key, &rcpt[..short]),
            Err(Receipt28Error::BufferTooSmall)
        );
        probes += 1;
    }

    // 5. 32 single-field fail-closed summary mutations + short JSON buffer probe.
    let base = valid_summary();
    assert!(base.verify());
    type SumMut = (&'static str, fn(&mut VtxMultiWindowClipboardAudioSummary));
    let muts: [SumMut; 32] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.broker_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_03", |s| {
            s.audio_hotkey_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_23", |s| {
            s.audio_hotkey_host_apic = s.broker_host_apic
        }),
        ("zero_vpid_i", |s| s.interactive_vpid = 0),
        ("zero_vpid_o", |s| s.ovmf_vpid = 0),
        ("dup_vpid", |s| s.ovmf_vpid = s.interactive_vpid),
        ("interactive_ok", |s| s.interactive_ok = false),
        ("ovmf_ok", |s| s.ovmf_ok = false),
        ("ovmf_pid", |s| s.ovmf_pid = 4002),
        ("p99_zero", |s| s.interactive_p99_us = 0),
        ("p99_breach", |s| {
            s.interactive_p99_us = VTX_INTERACTIVE_FRAME_BUDGET_US
        }),
        ("budget_viol", |s| s.interactive_budget_violations = 1),
        ("win_routed", |s| s.windows_routed_ok = 119),
        ("dmg_commits", |s| s.damage_commits_ok = 59),
        ("cross_leaks", |s| s.cross_window_leaks = 1),
        ("leaked_wins", |s| s.leaked_window_slots = 1),
        ("clip_ok", |s| s.clipboard_approved_ok = 59),
        ("intents_ok", |s| s.intents_approved_ok = 119),
        ("inv_probes", |s| s.invalid_probes_rejected = 999),
        ("unauth", |s| s.unauthorized_accesses = 1),
        ("leaked_mnt", |s| s.leaked_mount_grants = 1),
        ("rcpt_ok", |s| s.crnvtx28_receipt_ok = false),
        ("rcpt_tamper", |s| s.crnvtx28_tamper_rejected = false),
        ("audio_mixed", |s| s.audio_frames_mixed = 239),
        ("audio_rec", |s| s.audio_fault_recoveries_ok = 99),
        ("audio_crash", |s| s.audio_crash_trapped = false),
        ("leaked_aud", |s| s.leaked_audio_handles = 1),
        ("hk_hijack", |s| s.hotkey_hijacks_rejected = 59),
        ("arena_after", |s| s.arena_bytes_after = 4096),
    ];
    for (name, m) in muts {
        let mut s = base.clone();
        m(&mut s);
        assert!(!s.verify(), "Summary mutation {name} must fail closed");
        probes += 1;
    }
    let mut short_json = [0u8; 64];
    assert!(base.write_json_into(&mut short_json).is_none());
    probes += 1;

    assert!(
        probes >= 1_250,
        "Expected >= 1,250 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_multiwindow_clipboard_audio_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let pcm = [1_500i16; VTX_AUDIO_FRAME_SAMPLES];

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut wm = VtxMultiWindowRouter::new();
        wm.create_window(10, 1001, 1280, 720).unwrap();
        wm.set_focus(1001).unwrap();
        let mut broker = VtxClipboardIntentBroker::new();
        let m_rw = broker.grant_mount(10, 1, false).unwrap();
        broker
            .copy_from_container(10, ClipboardMime::TextPlain, b"ABAB_CLIP_DATA")
            .unwrap();
        let mut hub = VtxAudioHotkeyHub::new();
        let s_lin = hub
            .open_stream(10, AudioStreamClass::LinuxContainer, AudioSink::Speakers)
            .unwrap();
        let mut mix_out = [0i16; VTX_AUDIO_FRAME_SAMPLES];
        let mut sealer = CrnVtx28ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX28_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x2828_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for _ in 0..ITERS {
                let ev = wm.dispatch_input(10, 1001, 0x1E, true).unwrap();
                let ir = broker
                    .authorize_file_intent(10, m_rw, FileIntentAction::Open, b"work/doc.txt")
                    .unwrap();
                hub.submit_pcm(10, s_lin, &pcm).unwrap();
                let _ = hub.mix_sink_frame(AudioSink::Speakers, &mut mix_out);
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ ev
                    ^ u64::from(ir.path_crc32)
                    ^ (mix_out[0] as u16 as u64)
                    ^ info.windows_routed_ok
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut wm = VtxMultiWindowRouter::new();
        wm.create_window(10, 1001, 1280, 720).unwrap();
        wm.set_focus(1001).unwrap();
        let mut broker = VtxClipboardIntentBroker::new();
        let m_rw = broker.grant_mount(10, 1, false).unwrap();
        broker
            .copy_from_container(10, ClipboardMime::TextPlain, b"ABAB_CLIP_DATA")
            .unwrap();
        let mut hub = VtxAudioHotkeyHub::new();
        let s_lin = hub
            .open_stream(10, AudioStreamClass::LinuxContainer, AudioSink::Speakers)
            .unwrap();
        let mut sealer = CrnVtx28ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x2828_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for _ in 0..ITERS {
                let ev = wm.dispatch_input(10, 1001, 0x1E, true).unwrap();
                let path = String::from("work/doc.txt");
                let ir = broker
                    .authorize_file_intent(10, m_rw, FileIntentAction::Open, path.as_bytes())
                    .unwrap();
                let pcm_vec = pcm.to_vec();
                hub.submit_pcm(10, s_lin, &pcm_vec).unwrap();
                let mut mix_out = [0i16; VTX_AUDIO_FRAME_SAMPLES];
                let _ = hub.mix_sink_frame(AudioSink::Speakers, &mut mix_out);
                let mut rcpt = [0u8; CRNVTX28_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx28_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ ev
                    ^ u64::from(ir.path_crc32)
                    ^ (mix_out[0] as u16 as u64)
                    ^ info.windows_routed_ok
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1, al_a1, c_a1) = run_zero_alloc();
    let (b1, al_b1, c_b1) = run_naive_alloc();
    let (a2, al_a2, c_a2) = run_zero_alloc();
    let (b2, al_b2, c_b2) = run_naive_alloc();

    assert_ne!(c_a1, 0);
    assert_eq!(c_a1, c_b1);
    assert_eq!(c_a1, c_a2);
    assert_eq!(c_a1, c_b2);
    assert_eq!(al_a1, 0);
    assert_eq!(al_a2, 0);
    assert!(al_b1 >= ITERS * 5);
    assert!(al_b2 >= ITERS * 5);

    let mean_a_ns = ((a1 + a2) as f64) / (2.0 * ITERS as f64);
    let mean_b_ns = ((b1 + b2) as f64) / (2.0 * ITERS as f64);
    let speedup = mean_b_ns / mean_a_ns;
    println!(
        "Phase 28 ABAB ({ITERS} cycles x 6 ops [MultiWin+Intent+Audio+CRNVTX28 AEAD+JSON], checksum=0x{c_a1:016x}): \
zero-alloc A=({a1}ns/{a2}ns, {mean_a_ns:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs \
naive-alloc B=({b1}ns/{b2}ns, {mean_b_ns:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={speedup:.2}x"
    );
    assert!(
        a1 + a2 < b1 + b2,
        "Zero-alloc cached-cipher path must outperform naive allocating baseline"
    );
}
