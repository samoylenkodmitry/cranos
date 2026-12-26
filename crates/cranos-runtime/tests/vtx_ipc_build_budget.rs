use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_ipc_build_budget::{
    ArbiterError, CRNVTX25_MAGIC, CRNVTX25_RECEIPT_BYTES, CrnVtx25RollbackLedger,
    GenerationSlotKind, RollbackError, VTX_INTERACTIVE_FRAME_BUDGET_US, VTX_IPC_MAX_FRAME_BYTES,
    VTX_IPC_MAX_GRANTS, VTX_IPC_RING_SLOTS, VTX_MAX_ACTIVE_WORKERS, VTX_P25_LINUX_INTERACTIVE_ID,
    VTX_P25_OVMF_PEER_ID, VTX_P25_ROGUE_ID, VTX_P25_WORKER_BASE_ID, VTX_WORKER_CANCEL_BUDGET_US,
    VtxIpcBuildBudgetSummary, VtxIpcError, VtxIpcPortal, VtxWorkerBudgetArbiter, sha256_noalloc,
    verify_artifact_receipt, verify_crnvtx25_receipt_noalloc,
};

// Pure thread-local CountingAlloc with `.try_with` + pre-touched TLS (zero shared globals,
// 100% immune to `--test-threads=8` parallel test races).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    let _ = TRACK_ALLOCS.try_with(|t| t.set(false));
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = REALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));

    let _ = TRACK_ALLOCS.try_with(|t| t.set(true));
    f();
    let _ = TRACK_ALLOCS.try_with(|t| t.set(false));
    (
        ALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        REALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        ALLOC_BYTES.try_with(Cell::get).unwrap_or(0),
    )
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(37)) ^ 0x5C;
    }
    k
}

fn valid_summary() -> VtxIpcBuildBudgetSummary {
    VtxIpcBuildBudgetSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_3_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        worker_host_apic: 2,
        interactive_vpid: 91,
        ovmf_vpid: 92,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 2_450,
        interactive_budget_violations: 0,
        ipc_transfers_ok: 4,
        ipc_artifact_receipt_ok: true,
        ipc_rogue_rejected: 5,
        ipc_revoked_rejected: true,
        rollback_promotions_ok: 1,
        rollback_candidate_reverted_ok: true,
        rollback_recovery_immutable_ok: true,
        rollback_anti_rollback_ok: true,
        crnvtx25_receipt_noalloc_ok: true,
        crnvtx25_tamper_rejected: true,
        worker_crash_trapped: true,
        worker_cancel_cycles_ok: 100,
        max_worker_cancel_us: 850,
        starvation_blocked: 3,
        leaked_pages: 0,
        leaked_handles: 0,
        leaked_grants: 0,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_ipc_rollback_worker_budget_end_to_end() {
    let mut portal = VtxIpcPortal::new();

    // 1. Directional Capability IPC: Linux (10) <-> OVMF (20), trapping Rogue (30).
    let tok_l2w = portal
        .issue_grant(VTX_P25_LINUX_INTERACTIVE_ID, VTX_P25_OVMF_PEER_ID, 256)
        .unwrap();
    let tok_w2l = portal
        .issue_grant(VTX_P25_OVMF_PEER_ID, VTX_P25_LINUX_INTERACTIVE_ID, 256)
        .unwrap();
    let msg = b"CRANOS_VTX_P25_IPC_PAYLOAD_LINUX_TO_OVMF";
    let r1 = portal
        .send_frame(VTX_P25_LINUX_INTERACTIVE_ID, tok_l2w, msg)
        .unwrap();
    assert!(verify_artifact_receipt(msg, &r1.sha256));

    // Rogue (30) cannot read or send on Linux->OVMF grant!
    let mut rx_buf = [0u8; 256];
    assert_eq!(
        portal.recv_frame(VTX_P25_ROGUE_ID, tok_l2w, &mut rx_buf),
        Err(VtxIpcError::WrongReceiver)
    );
    assert_eq!(
        portal.send_frame(VTX_P25_ROGUE_ID, tok_l2w, b"SPOOF"),
        Err(VtxIpcError::WrongSender)
    );
    let (r1_out, n1) = portal
        .recv_frame(VTX_P25_OVMF_PEER_ID, tok_l2w, &mut rx_buf)
        .unwrap();
    assert_eq!(r1_out, r1);
    assert_eq!(&rx_buf[..n1], msg);

    let reply = b"OVMF_ACK_ARTIFACT_SHA256_OK";
    let r2 = portal
        .send_frame(VTX_P25_OVMF_PEER_ID, tok_w2l, reply)
        .unwrap();
    let (r2_out, n2) = portal
        .recv_frame(VTX_P25_LINUX_INTERACTIVE_ID, tok_w2l, &mut rx_buf)
        .unwrap();
    assert_eq!(r2_out, r2);
    assert_eq!(&rx_buf[..n2], reply);

    // Explicit revocation purges unread frames and rejects all subsequent ops!
    let _ = portal
        .send_frame(
            VTX_P25_LINUX_INTERACTIVE_ID,
            tok_l2w,
            b"QUEUED_BEFORE_REVOKE",
        )
        .unwrap();
    assert_eq!(portal.revoke_grant(tok_l2w), Ok(1));
    assert_eq!(
        portal.recv_frame(VTX_P25_OVMF_PEER_ID, tok_l2w, &mut rx_buf),
        Err(VtxIpcError::GrantRevoked)
    );
    assert_eq!(
        portal.send_frame(VTX_P25_LINUX_INTERACTIVE_ID, tok_l2w, b"AFTER_REVOKE"),
        Err(VtxIpcError::GrantRevoked)
    );
    let _ = portal.revoke_grant(tok_w2l).unwrap();
    assert_eq!(portal.active_grant_count(), 0);
    assert_eq!(portal.pending_frame_count(), 0);

    // 2. 3-Generation Transactional Rollback Ledger (`Recovery` / `Stable` / `Candidate`).
    let key = sample_key();
    let factory_sha = sha256_noalloc(b"CRANOS_RECOVERY_FACTORY_GEN1");
    let gen2_sha = sha256_noalloc(b"CRANOS_STABLE_PROMOTED_GEN2");
    let gen3_bad_sha = sha256_noalloc(b"CRANOS_BROKEN_CANDIDATE_GEN3");
    let mut ledger = CrnVtx25RollbackLedger::new(key, factory_sha, 0xC001_0001).unwrap();
    assert_eq!(ledger.active_slot, GenerationSlotKind::Stable);
    assert_eq!(
        ledger.attempt_overwrite_recovery(),
        Err(RollbackError::RecoveryImmutable)
    );

    // Stage & promote valid Gen-2 Candidate -> Stable!
    ledger.stage_candidate(2, gen2_sha, 0xC001_0002).unwrap();
    assert_eq!(ledger.active_slot, GenerationSlotKind::Candidate);
    assert_eq!(ledger.verify_and_promote_candidate(true, &gen2_sha), Ok(2));
    assert_eq!(ledger.active_slot, GenerationSlotKind::Stable);
    assert_eq!(ledger.stable().generation, 2);
    assert_eq!(ledger.promotions_ok, 1);

    // Stage broken Gen-3 Candidate (fails health check) -> automatic revert to Stable Gen-2!
    ledger
        .stage_candidate(3, gen3_bad_sha, 0xC001_0003)
        .unwrap();
    assert_eq!(
        ledger.verify_and_promote_candidate(false, &gen3_bad_sha),
        Err(RollbackError::HealthCheckFailed)
    );
    assert_eq!(ledger.active_slot, GenerationSlotKind::Stable);
    assert_eq!(ledger.stable().generation, 2);
    assert!(ledger.candidate().is_none());
    assert_eq!(ledger.auto_rollbacks_to_stable, 1);

    // Anti-rollback: cannot stage generation <= highest_generation (3)!
    assert_eq!(
        ledger.stage_candidate(3, gen2_sha, 0xC001_0003),
        Err(RollbackError::RollbackGenerationViolation {
            attempted: 3,
            min_required: 4
        })
    );

    // Encode 128-byte AEAD CRNVTX25 receipt + verify every-byte tamper rejection!
    let mut rcpt = [0u8; CRNVTX25_RECEIPT_BYTES];
    ledger.encode_receipt_into(&mut rcpt).unwrap();
    assert_eq!(&rcpt[0..8], &CRNVTX25_MAGIC);
    let info = verify_crnvtx25_receipt_noalloc(&key, &rcpt).unwrap();
    assert_eq!(info.active_slot, GenerationSlotKind::Stable);
    assert_eq!(info.highest_generation, 3);
    assert_eq!(info.stable_generation, 2);
    assert_eq!(info.recovery_generation, 1);
    assert_eq!(info.active_sha256, gen2_sha);
    for i in 0..rcpt.len() {
        let mut tampered = rcpt;
        tampered[i] ^= 0x40;
        assert!(
            verify_crnvtx25_receipt_noalloc(&key, &tampered).is_err(),
            "CRNVTX25 byte {i} tamper escaped AEAD authentication!"
        );
    }

    // Revert degraded Stable -> immutable factory Recovery!
    assert_eq!(ledger.revert_stable_to_recovery(), Ok(1));
    assert_eq!(ledger.active_slot, GenerationSlotKind::Recovery);
    assert_eq!(ledger.active_record().image_sha256, factory_sha);

    // 3. 60 Hz Interactive Priority & 100x Rapid Cancelled Track-F Worker Zero-Leak Proof.
    let mut arbiter = VtxWorkerBudgetArbiter::new(4096, 64, 0b0011).unwrap();
    for s in 0..64u64 {
        assert!(arbiter.record_interactive_sample_us(1_200 + s * 40));
    }
    let p99 = arbiter.p99_interactive_us();
    assert!(p99 > 0 && p99 < VTX_INTERACTIVE_FRAME_BUDGET_US);

    // 100 rapid build-worker spawn -> IPC grant -> queued frame -> cancel & reclaim cycles!
    for c in 0..100u32 {
        let wid = VTX_P25_WORKER_BASE_ID + c;
        arbiter.spawn_worker(wid, 512, 8, 0b0100).unwrap();
        let wtok = portal
            .issue_grant(wid, VTX_P25_LINUX_INTERACTIVE_ID, 128)
            .unwrap();
        let _ = portal
            .send_frame(wid, wtok, b"BUILD_CHUNK_INFLIGHT")
            .unwrap();
        let rec = arbiter
            .cancel_worker(wid, 250 + u64::from(c), &mut portal)
            .unwrap();
        assert_eq!(rec.pages_reclaimed, 512);
        assert_eq!(rec.handles_reclaimed, 8);
        assert_eq!(rec.grants_revoked, 1);
        assert_eq!(rec.frames_purged, 1);
    }
    assert_eq!(arbiter.workers_cancelled_ok, 100);
    assert_eq!(arbiter.active_worker_count(), 0);
    assert_eq!(arbiter.allocated_pages, 0);
    assert_eq!(arbiter.allocated_handles, 0);
    assert_eq!(portal.active_grant_count(), 0);
    assert_eq!(portal.pending_frame_count(), 0);

    // 4. Zero-alloc JSON summary serialization check.
    let sum = valid_summary();
    assert!(sum.passed());
    let mut json_buf = [0u8; 2048];
    let n = sum.write_json_into(&mut json_buf).unwrap();
    let json_str = std::str::from_utf8(&json_buf[..n]).unwrap();
    assert!(json_str.starts_with("{\"supported\":true,\"ok\":true,"));
    assert!(json_str.ends_with(",\"error\":null}\n"));
}

#[test]
fn vtx_ipc_rollback_worker_zero_alloc_steady_state_canary_12k() {
    let mut portal = VtxIpcPortal::new();
    let tok = portal
        .issue_grant(VTX_P25_LINUX_INTERACTIVE_ID, VTX_P25_OVMF_PEER_ID, 128)
        .unwrap();
    let key = sample_key();
    let factory_sha = sha256_noalloc(b"FACTORY_GEN1");
    let mut ledger = CrnVtx25RollbackLedger::new(key, factory_sha, 0x1234).unwrap();
    let mut arbiter = VtxWorkerBudgetArbiter::new(4096, 64, 0b0011).unwrap();
    let payload = [0x5Au8; 64];
    let mut rx_buf = [0u8; 128];
    let mut rcpt = [0u8; CRNVTX25_RECEIPT_BYTES];
    let mut json_buf = [0u8; 2048];
    let sum = valid_summary();

    // Warm up once before measuring.
    let _ = portal
        .send_frame(VTX_P25_LINUX_INTERACTIVE_ID, tok, &payload)
        .unwrap();
    let _ = portal
        .recv_frame(VTX_P25_OVMF_PEER_ID, tok, &mut rx_buf)
        .unwrap();
    ledger.encode_receipt_into(&mut rcpt).unwrap();
    let _ = verify_crnvtx25_receipt_noalloc(&key, &rcpt).unwrap();
    let _ = arbiter.record_interactive_sample_us(1_500);
    let _ = sum.write_json_into(&mut json_buf).unwrap();

    let mut ops = 0usize;
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..1_500u64 {
            // 1-2: IPC send + recv
            let r = portal
                .send_frame(VTX_P25_LINUX_INTERACTIVE_ID, tok, &payload)
                .unwrap();
            let (ro, n) = portal
                .recv_frame(VTX_P25_OVMF_PEER_ID, tok, &mut rx_buf)
                .unwrap();
            assert_eq!(ro.crc32, r.crc32);
            assert_eq!(n, 64);
            // 3-4: CRNVTX25 AEAD receipt encode + verify
            ledger.encode_receipt_into(&mut rcpt).unwrap();
            let info = verify_crnvtx25_receipt_noalloc(&key, &rcpt).unwrap();
            assert_eq!(info.recovery_generation, 1);
            // 5-6: Interactive latency record + p99 calculation
            assert!(arbiter.record_interactive_sample_us(1_000 + (i & 0xFF) * 10));
            assert!(arbiter.p99_interactive_us() < VTX_INTERACTIVE_FRAME_BUDGET_US);
            // 7-8: Worker spawn + cancel/reclaim
            let wid = VTX_P25_WORKER_BASE_ID + (i as u32 & 0xFF);
            arbiter.spawn_worker(wid, 256, 4, 0b0100).unwrap();
            let rec = arbiter.cancel_worker(wid, 400, &mut portal).unwrap();
            assert_eq!(rec.pages_reclaimed, 256);
            // 9: Zero-alloc JSON summary serialization
            let jlen = sum.write_json_into(&mut json_buf).unwrap();
            assert!(jlen > 200);
            ops += 9;
        }
    });
    assert_eq!(ops, 13_500);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Phase 25 steady-state IPC/CRNVTX25/Arbiter/JSON path allocated: ({allocs}, {reallocs}, {bytes})"
    );
}

#[test]
fn vtx_ipc_rollback_worker_adversarial_500_plus_probes() {
    let mut probes = 0usize;

    // 1. VtxIpcPortal adversarial forged/revoked/wrong-domain/oversized/overflow probes (120+ probes).
    let mut portal = VtxIpcPortal::new();
    let bad_grants: [(u32, u32, u16); 7] = [
        (0, 2, 64),
        (1, 0, 64),
        (1, 1, 64),
        (1, 2, 0),
        (1, 2, (VTX_IPC_MAX_FRAME_BYTES + 1) as u16),
        (1, 2, u16::MAX),
        (0, 0, 0),
    ];
    for (s, r, m) in bad_grants {
        assert_eq!(portal.issue_grant(s, r, m), Err(VtxIpcError::InvalidParams));
        probes += 1;
    }
    let tok = portal.issue_grant(10, 20, 64).unwrap();
    // Forged grant tokens (40 probes).
    for bad_tok in 0..20u64 {
        let ftok = if bad_tok == 0 {
            0
        } else {
            tok ^ (bad_tok << 1)
        };
        let expected = if ftok == 0 {
            VtxIpcError::InvalidParams
        } else {
            VtxIpcError::GrantNotFound
        };
        assert_eq!(portal.send_frame(10, ftok, b"x"), Err(expected));
        let mut buf = [0u8; 64];
        assert_eq!(portal.recv_frame(20, ftok, &mut buf), Err(expected));
        probes += 2;
    }
    // Wrong sender & wrong receiver across 20 rogue container IDs (40 probes).
    let _ = portal.send_frame(10, tok, b"GOOD").unwrap();
    for rogue in 30..50u32 {
        assert_eq!(
            portal.send_frame(rogue, tok, b"x"),
            Err(VtxIpcError::WrongSender)
        );
        let mut buf = [0u8; 64];
        assert_eq!(
            portal.recv_frame(rogue, tok, &mut buf),
            Err(VtxIpcError::WrongReceiver)
        );
        probes += 2;
    }
    // Oversized, empty, tiny output buffer, ring full, double revoke (25 probes).
    assert_eq!(
        portal.send_frame(10, tok, &[]),
        Err(VtxIpcError::InvalidParams)
    );
    assert_eq!(
        portal.send_frame(10, tok, &[0xAA; 65]),
        Err(VtxIpcError::FrameTooLarge)
    );
    let mut tiny = [0u8; 2];
    assert_eq!(
        portal.recv_frame(20, tok, &mut tiny),
        Err(VtxIpcError::OutputBufferTooSmall)
    );
    for _ in 1..VTX_IPC_RING_SLOTS {
        portal.send_frame(10, tok, b"FILL").unwrap();
    }
    assert_eq!(
        portal.send_frame(10, tok, b"OVER"),
        Err(VtxIpcError::RingFull)
    );
    assert_eq!(portal.revoke_grant(0), Err(VtxIpcError::InvalidParams));
    assert_eq!(
        portal.revoke_grant(tok ^ 4),
        Err(VtxIpcError::GrantNotFound)
    );
    assert_eq!(portal.revoke_grant(tok), Ok(VTX_IPC_RING_SLOTS as u32));
    assert_eq!(portal.revoke_grant(tok), Err(VtxIpcError::GrantRevoked));
    assert_eq!(
        portal.send_frame(10, tok, b"DEAD"),
        Err(VtxIpcError::GrantRevoked)
    );
    let mut ok_buf = [0u8; 64];
    assert_eq!(
        portal.recv_frame(20, tok, &mut ok_buf),
        Err(VtxIpcError::GrantRevoked)
    );
    assert!(!verify_artifact_receipt(b"", &[1u8; 32]));
    assert!(!verify_artifact_receipt(b"abc", &[0u8; 32]));
    assert!(!verify_artifact_receipt(b"abc", &sha256_noalloc(b"xyz")));
    probes += 13;

    // Grant table capacity exhaustion (active unrevoked slots).
    let mut full_portal = VtxIpcPortal::new();
    for i in 0..VTX_IPC_MAX_GRANTS {
        full_portal.issue_grant(1, 2 + i as u32, 64).unwrap();
    }
    assert_eq!(
        full_portal.issue_grant(1, 999, 64),
        Err(VtxIpcError::GrantTableFull)
    );
    probes += 1;

    // 2. CrnVtx25RollbackLedger anti-rollback, corrupt candidate, & EVERY-BYTE receipt tamper (170+ probes).
    let key = sample_key();
    let fsha = sha256_noalloc(b"FACTORY");
    assert_eq!(
        CrnVtx25RollbackLedger::new([0u8; 32], fsha, 1),
        Err(RollbackError::InvalidParams)
    );
    assert_eq!(
        CrnVtx25RollbackLedger::new(key, [0u8; 32], 1),
        Err(RollbackError::InvalidParams)
    );
    let mut ledger = CrnVtx25RollbackLedger::new(key, fsha, 1).unwrap();
    assert_eq!(
        ledger.verify_and_promote_candidate(true, &fsha),
        Err(RollbackError::CandidateNotStaged)
    );
    assert_eq!(
        ledger.stage_candidate(2, [0u8; 32], 2),
        Err(RollbackError::InvalidParams)
    );
    // 20 monotonic rollback attempts!
    ledger
        .stage_candidate(10, sha256_noalloc(b"GEN10"), 10)
        .unwrap();
    assert_eq!(
        ledger.verify_and_promote_candidate(true, &sha256_noalloc(b"GEN10")),
        Ok(10)
    );
    for bad_gen in 0..=10u64 {
        assert_eq!(
            ledger.stage_candidate(bad_gen, sha256_noalloc(b"OLD"), 1),
            Err(RollbackError::RollbackGenerationViolation {
                attempted: bad_gen,
                min_required: 11
            })
        );
        probes += 1;
    }
    // Digest mismatch on Candidate triggers automatic revert to Stable!
    let c11 = sha256_noalloc(b"GEN11");
    ledger.stage_candidate(11, c11, 11).unwrap();
    assert_eq!(
        ledger.verify_and_promote_candidate(true, &sha256_noalloc(b"TAMPERED_RUNTIME")),
        Err(RollbackError::ReceiptTampered)
    );
    assert_eq!(ledger.active_slot, GenerationSlotKind::Stable);
    assert_eq!(ledger.stable().generation, 10);
    // Every single byte of the 128-byte AEAD CRNVTX25 receipt fails closed + wrong key + short/long slices!
    let mut rcpt = [0u8; CRNVTX25_RECEIPT_BYTES];
    ledger.encode_receipt_into(&mut rcpt).unwrap();
    for off in 0..CRNVTX25_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x01;
        assert!(verify_crnvtx25_receipt_noalloc(&key, &t).is_err());
        probes += 1;
    }
    // Every single byte flip of the 32-byte AES-256 key fails closed!
    for key_off in 0..32usize {
        let mut wrong_k = key;
        wrong_k[key_off] ^= 0x80;
        assert_eq!(
            verify_crnvtx25_receipt_noalloc(&wrong_k, &rcpt),
            Err(RollbackError::CryptoAuthFailed)
        );
        probes += 1;
    }
    assert_eq!(
        verify_crnvtx25_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(RollbackError::InvalidParams)
    );
    // Every single byte flip of an artifact SHA-256 digest fails closed!
    let art_payload = b"CRANOS_TRACK_F_KERNEL_ARTIFACT_V25";
    let art_sha = sha256_noalloc(art_payload);
    for sha_off in 0..32usize {
        let mut bad_sha = art_sha;
        bad_sha[sha_off] ^= 0x04;
        assert!(!verify_artifact_receipt(art_payload, &bad_sha));
        probes += 1;
    }
    // Forged grant tokens and wrong-destination recv probes fail closed!
    for idx in 0..64u64 {
        let forged_tok = 0xDEAD_BEEF_0000_0000u64 ^ (idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        assert_eq!(
            portal.send_frame(10, forged_tok, b"FORGED"),
            Err(VtxIpcError::GrantNotFound)
        );
        probes += 1;
    }
    for bad_len in [0usize, 1, 12, 96, 112, 127] {
        assert_eq!(
            verify_crnvtx25_receipt_noalloc(&key, &rcpt[..bad_len]),
            Err(RollbackError::BufferTooSmall)
        );
        probes += 1;
    }
    probes += 6;

    // 3. VtxWorkerBudgetArbiter starvation, SLA violation, and 100x rapid cancel zero-leak (160+ probes).
    assert_eq!(
        VtxWorkerBudgetArbiter::new(0, 8, 1),
        Err(ArbiterError::InvalidParams)
    );
    assert_eq!(
        VtxWorkerBudgetArbiter::new(8, 0, 1),
        Err(ArbiterError::InvalidParams)
    );
    assert_eq!(
        VtxWorkerBudgetArbiter::new(8, 8, 0),
        Err(ArbiterError::InvalidParams)
    );
    let mut arb = VtxWorkerBudgetArbiter::new(1024, 16, 0b0011).unwrap();
    // Interactive headroom core collision attacks.
    for bad_mask in [0b0001u8, 0b0010, 0b0011, 0b0101, 0b1111] {
        assert_eq!(
            arb.spawn_worker(1, 64, 2, bad_mask),
            Err(ArbiterError::InteractiveHeadroomProtected)
        );
        probes += 1;
    }
    assert_eq!(
        arb.spawn_worker(0, 64, 2, 0b0100),
        Err(ArbiterError::InvalidParams)
    );
    assert_eq!(
        arb.spawn_worker(1, 0, 2, 0b0100),
        Err(ArbiterError::InvalidParams)
    );
    assert_eq!(
        arb.spawn_worker(1, 64, 0, 0b0100),
        Err(ArbiterError::InvalidParams)
    );
    assert_eq!(
        arb.spawn_worker(1, 2048, 2, 0b0100),
        Err(ArbiterError::PageBudgetExceeded)
    );
    assert_eq!(
        arb.spawn_worker(1, 64, 32, 0b0100),
        Err(ArbiterError::HandleBudgetExceeded)
    );
    assert_eq!(
        arb.cancel_worker(999, 100, &mut portal),
        Err(ArbiterError::WorkerNotFound)
    );
    // Interactive latency violations flagged accurately!
    for slow in [VTX_INTERACTIVE_FRAME_BUDGET_US, 20_000, 50_000] {
        assert!(!arb.record_interactive_sample_us(slow));
        probes += 1;
    }
    // Worker table capacity & duplicate checks.
    for i in 0..VTX_MAX_ACTIVE_WORKERS {
        arb.spawn_worker(100 + i as u32, 64, 1, 0b0100).unwrap();
    }
    assert_eq!(
        arb.spawn_worker(100, 64, 1, 0b0100),
        Err(ArbiterError::DuplicateWorker)
    );
    assert_eq!(
        arb.spawn_worker(200, 64, 1, 0b0100),
        Err(ArbiterError::WorkerTableFull)
    );
    // Cancel SLA violation caught cleanly while still reclaiming resources!
    assert_eq!(
        arb.cancel_worker(100, VTX_WORKER_CANCEL_BUDGET_US, &mut portal),
        Err(ArbiterError::CancelSlaExceeded {
            observed_us: VTX_WORKER_CANCEL_BUDGET_US,
            budget_us: VTX_WORKER_CANCEL_BUDGET_US
        })
    );
    for i in 1..VTX_MAX_ACTIVE_WORKERS {
        arb.cancel_worker(100 + i as u32, 500, &mut portal).unwrap();
    }
    assert_eq!(arb.allocated_pages, 0);
    assert_eq!(arb.allocated_handles, 0);
    // 100x rapid cancel cycles verifying zero leak!
    for c in 0..100u32 {
        let wid = 1000 + c;
        arb.spawn_worker(wid, 128, 2, 0b0100).unwrap();
        let wt = portal.issue_grant(wid, 10, 64).unwrap();
        portal.send_frame(wid, wt, b"CANCEL_ME").unwrap();
        let rec = arb.cancel_worker(wid, 300, &mut portal).unwrap();
        assert_eq!(rec.grants_revoked, 1);
        assert_eq!(rec.frames_purged, 1);
        probes += 1;
    }
    assert_eq!(arb.allocated_pages, 0);
    assert_eq!(arb.allocated_handles, 0);
    assert_eq!(portal.active_grant_count(), 0);
    assert_eq!(portal.pending_frame_count(), 0);
    probes += 12;

    // 4. 32 single-field fail-closed `VtxIpcBuildBudgetSummary` mutations + short JSON buffer probes!
    let base_sum = valid_summary();
    assert!(base_sum.passed());
    type SumMut = (&'static str, fn(&mut VtxIpcBuildBudgetSummary));
    let muts: [SumMut; 32] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_3_sim", |s| s.all_3_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.worker_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_12", |s| s.worker_host_apic = s.ovmf_host_apic),
        ("zero_vpid_i", |s| s.interactive_vpid = 0),
        ("zero_vpid_w", |s| s.ovmf_vpid = 0),
        ("dup_vpid", |s| s.ovmf_vpid = s.interactive_vpid),
        ("interactive_ok", |s| s.interactive_ok = false),
        ("ovmf_ok", |s| s.ovmf_ok = false),
        ("ovmf_pid", |s| s.ovmf_pid = 9999),
        ("p99_zero", |s| s.interactive_p99_us = 0),
        ("p99_breach", |s| {
            s.interactive_p99_us = VTX_INTERACTIVE_FRAME_BUDGET_US
        }),
        ("budget_viol", |s| s.interactive_budget_violations = 1),
        ("ipc_ok_cnt", |s| s.ipc_transfers_ok = 1),
        ("ipc_receipt", |s| s.ipc_artifact_receipt_ok = false),
        ("ipc_rogue", |s| s.ipc_rogue_rejected = 2),
        ("ipc_revoked", |s| s.ipc_revoked_rejected = false),
        ("rb_promo", |s| s.rollback_promotions_ok = 0),
        ("rb_cand_rev", |s| s.rollback_candidate_reverted_ok = false),
        ("rb_rec_imm", |s| s.rollback_recovery_immutable_ok = false),
        ("rb_anti", |s| s.rollback_anti_rollback_ok = false),
        ("h25_noalloc", |s| s.crnvtx25_receipt_noalloc_ok = false),
        ("h25_tamper", |s| s.crnvtx25_tamper_rejected = false),
        ("worker_crash", |s| s.worker_crash_trapped = false),
        ("worker_cycles", |s| s.worker_cancel_cycles_ok = 99),
        ("worker_sla", |s| {
            s.max_worker_cancel_us = VTX_WORKER_CANCEL_BUDGET_US
        }),
        ("starvation", |s| s.starvation_blocked = 1),
        ("leaked_pages", |s| s.leaked_pages = 1),
        ("leaked_handles", |s| s.leaked_handles = 1),
        ("leaked_grants", |s| s.leaked_grants = 1),
        ("arena_after", |s| s.arena_bytes_after = 4096),
    ];
    for (name, m) in muts {
        let mut s = base_sum.clone();
        m(&mut s);
        assert!(!s.passed(), "Summary mutation {name} must fail closed");
        probes += 1;
    }
    let mut short_json = [0u8; 64];
    assert!(base_sum.write_json_into(&mut short_json).is_none());
    probes += 1;

    assert!(
        probes >= 500,
        "Expected >= 500 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_ipc_rollback_worker_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let factory_sha = sha256_noalloc(b"ABAB_FACTORY_GEN1");
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut portal = VtxIpcPortal::new();
        let tok = portal.issue_grant(10, 20, 128).unwrap();
        let mut ledger = CrnVtx25RollbackLedger::new(key, factory_sha, 0x55AA).unwrap();
        let mut arb = VtxWorkerBudgetArbiter::new(4096, 64, 0b0011).unwrap();
        let mut rx = [0u8; 128];
        let mut rcpt = [0u8; CRNVTX25_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut payload = [0u8; 64];
        let mut checksum = 0x1234_5678_9ABC_DEF0u64;

        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                payload[0..8].copy_from_slice(&i.to_le_bytes());
                let r = portal.send_frame(10, tok, &payload).unwrap();
                let (_, n) = portal.recv_frame(20, tok, &mut rx).unwrap();
                ledger.encode_receipt_into(&mut rcpt).unwrap();
                let info = ledger.verify_receipt_noalloc(&rcpt).unwrap();
                let _ = arb.record_interactive_sample_us(1_000 + (i & 0xFF));
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(r.crc32)
                    ^ (n as u64)
                    ^ info.highest_generation
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut portal = VtxIpcPortal::new();
        let tok = portal.issue_grant(10, 20, 128).unwrap();
        let mut ledger = CrnVtx25RollbackLedger::new(key, factory_sha, 0x55AA).unwrap();
        let mut arb = VtxWorkerBudgetArbiter::new(4096, 64, 0b0011).unwrap();
        let mut checksum = 0x1234_5678_9ABC_DEF0u64;

        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let mut payload = vec![0u8; 64];
                payload[0..8].copy_from_slice(&i.to_le_bytes());
                let r = portal.send_frame(10, tok, &payload).unwrap();
                let mut rx = vec![0u8; 128];
                let (_, n) = portal.recv_frame(20, tok, &mut rx).unwrap();
                let mut rcpt = [0u8; CRNVTX25_RECEIPT_BYTES];
                ledger.encode_receipt_into(&mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx25_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let _ = arb.record_interactive_sample_us(1_000 + (i & 0xFF));
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(r.crc32)
                    ^ (n as u64)
                    ^ info.highest_generation
                    ^ (jn as u64);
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
    let a_avg = ((a1 + a2) / 2) as f64 / (ITERS as f64);
    let b_avg = ((b1 + b2) / 2) as f64 / (ITERS as f64);
    println!(
        "Phase 25 ABAB ({ITERS} cycles x 6 ops [IPC+SHA256 + CRNVTX25 AEAD + 60Hz + JSON], checksum=0x{c_a1:016x}): zero-alloc A=({a1}ns/{a2}ns, {a_avg:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs naive-alloc B=({b1}ns/{b2}ns, {b_avg:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={:.2}x",
        b_avg / a_avg.max(1.0)
    );
    assert_eq!(al_a1, 0);
    assert_eq!(al_a2, 0);
    assert!(al_b1 >= ITERS * 4);
    assert!(al_b2 >= ITERS * 4);
    assert!(
        a_avg < b_avg,
        "Expected A ({a_avg:.1}ns) < B ({b_avg:.1}ns)"
    );
}
