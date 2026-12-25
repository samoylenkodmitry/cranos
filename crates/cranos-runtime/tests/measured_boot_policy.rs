use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::measured_boot_policy::{
    ALL_PCR_MASK, AttestationVerdict, CORE_BOOT_PCR_MASK, DIGEST_LEN, ExpectedPcrPolicy,
    MAX_BOOT_EVENTS, MEASURED_BOOT_WIRE_LEN, MeasuredBootError, MeasuredBootLog, PCR_COUNT,
    PcrBank, PcrSlot, STRICT_SYSTEM_PCR_MASK, UnsealDecision, UnsealDenyReason,
    check_unseal_policy, ct_eq_32, evaluate_unseal, pcr_extend_digest, run_selftest, sha256_bytes,
};

struct CountingAlloc;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_HOT_PATH: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_if_hot_path() {
    if TRACK_ALLOCS.load(Ordering::Acquire) && IN_HOT_PATH.try_with(Cell::get).unwrap_or(false) {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn build_canonical_boot() -> (PcrBank, MeasuredBootLog) {
    let mut bank = PcrBank::new();
    let mut log = MeasuredBootLog::new();
    let chain: [(PcrSlot, &str, &[u8]); 10] = [
        (PcrSlot::Pcr0FirmwareAcpi, "uefi-acpi", b"ACPI_RSDP_2026"),
        (PcrSlot::Pcr1BootloaderSlots, "cranos.efi", b"CRANOS_EFI_A"),
        (PcrSlot::Pcr2KernelElf, "cranos-kernel", b"KERNEL_ELF_A"),
        (PcrSlot::Pcr3SystemPayloads, "STORAGE.CPO", b"STORAGE_CPO_1"),
        (PcrSlot::Pcr3SystemPayloads, "guest-tools", b"GUEST_TOOLS_1"),
        (PcrSlot::Pcr3SystemPayloads, "bzImage", b"BZIMAGE_1"),
        (PcrSlot::Pcr3SystemPayloads, "win-agent.exe", b"WIN_AGENT_1"),
        (
            PcrSlot::Pcr4DriversAndShaders,
            "gpu-shaders",
            b"SHADER_PACK_1",
        ),
        (PcrSlot::Pcr5LocalLlmModels, "qwen4-q4km", b"QWEN4_Q4KM_1"),
        (
            PcrSlot::Pcr6SecurityPolicies,
            "sec-policies",
            b"SEC_POLICY_1",
        ),
    ];
    for (idx, &(slot, tag, data)) in chain.iter().enumerate() {
        let seq = log
            .append_and_extend(
                &mut bank,
                slot,
                tag,
                sha256_bytes(data),
                (idx as u64 + 1) * 500,
            )
            .expect("canonical stage measurement succeeds");
        assert_eq!(seq, (idx + 1) as u32);
    }
    (bank, log)
}

#[test]
fn seven_stage_boot_chain_replay_order_swap_and_owner_promotion() {
    let (mut bank, log) = build_canonical_boot();
    assert_eq!(log.len(), 10);
    assert_eq!(bank.extend_count(PcrSlot::Pcr3SystemPayloads), 4);
    assert!(!bank.is_boot_finalized());

    // Exact TPM 2.0 chain check on PCR 2: SHA256(0^32 || SHA256("KERNEL_ELF_A")).
    let expected_pcr2 = pcr_extend_digest(&[0u8; DIGEST_LEN], &sha256_bytes(b"KERNEL_ELF_A"));
    assert!(ct_eq_32(
        &bank.value(PcrSlot::Pcr2KernelElf),
        &expected_pcr2
    ));

    let mut policy =
        ExpectedPcrPolicy::from_verified_bank(1, STRICT_SYSTEM_PCR_MASK, &bank).unwrap();

    // Before finalize_boot(), automatic unseal MUST be denied fail-closed.
    assert_eq!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::BootNotFinalized
        }
    );

    // Finalize boot -> further extensions MUST fail closed, replay + unseal MUST succeed.
    bank.finalize_boot();
    assert!(bank.is_boot_finalized());
    assert_eq!(bank.sealed_mask(), ALL_PCR_MASK);
    assert_eq!(
        bank.extend_pcr(PcrSlot::Pcr2KernelElf, sha256_bytes(b"late")),
        Err(MeasuredBootError::BankFinalized)
    );
    log.replay_and_verify(&bank)
        .expect("exact log replay matches");
    assert_eq!(
        policy.attest(&bank, STRICT_SYSTEM_PCR_MASK),
        AttestationVerdict::VerifiedTrusted
    );
    assert_eq!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log),
        UnsealDecision::GrantedAutoUnseal {
            verified_pcr_mask: STRICT_SYSTEM_PCR_MASK,
            policy_generation: 1
        }
    );

    // Order-swap detection: swapping STORAGE.CPO and guest-tools order produces a different PCR 3.
    let mut swapped_bank = PcrBank::new();
    let d1 = sha256_bytes(b"STORAGE_CPO_1");
    let d2 = sha256_bytes(b"GUEST_TOOLS_1");
    let d3 = sha256_bytes(b"BZIMAGE_1");
    let d4 = sha256_bytes(b"WIN_AGENT_1");
    swapped_bank
        .extend_pcr(PcrSlot::Pcr3SystemPayloads, d2)
        .unwrap();
    swapped_bank
        .extend_pcr(PcrSlot::Pcr3SystemPayloads, d1)
        .unwrap();
    swapped_bank
        .extend_pcr(PcrSlot::Pcr3SystemPayloads, d3)
        .unwrap();
    swapped_bank
        .extend_pcr(PcrSlot::Pcr3SystemPayloads, d4)
        .unwrap();
    assert!(!ct_eq_32(
        &bank.value(PcrSlot::Pcr3SystemPayloads),
        &swapped_bank.value(PcrSlot::Pcr3SystemPayloads)
    ));

    // Owner-authorized Slot B kernel update promotion atomically bumps policy_generation.
    let mut bank_b = PcrBank::new();
    let mut log_b = MeasuredBootLog::new();
    for ev in log.events() {
        let digest = if ev.pcr_slot == PcrSlot::Pcr2KernelElf {
            sha256_bytes(b"KERNEL_ELF_SLOT_B_NEW")
        } else {
            ev.digest
        };
        log_b
            .append_and_extend(
                &mut bank_b,
                ev.pcr_slot,
                ev.component_id(),
                digest,
                ev.timestamp_us,
            )
            .unwrap();
    }
    bank_b.finalize_boot();

    // Unapproved Slot B kernel fails closed on PCR 2.
    assert_eq!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank_b, &log_b),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::PcrMismatch {
                first_bad_pcr: PcrSlot::Pcr2KernelElf,
                mismatch_mask: PcrSlot::Pcr2KernelElf.bit(),
            }
        }
    );

    // Invalid promotion (zero digest) leaves existing policy untouched (atomic).
    let zero_pcrs = [[0u8; DIGEST_LEN]; PCR_COUNT];
    let snapshot_before = policy;
    assert!(
        policy
            .approve_new_kernel_update(PcrSlot::Pcr2KernelElf.bit(), &zero_pcrs)
            .is_err()
    );
    assert_eq!(policy, snapshot_before);

    // Valid owner promotion succeeds and immediately authorizes Slot B unseal while revoking Slot A!
    let new_gen = policy
        .approve_new_kernel_update(PcrSlot::Pcr2KernelElf.bit(), bank_b.values())
        .unwrap();
    assert_eq!(new_gen, 2);
    assert_eq!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank_b, &log_b),
        UnsealDecision::GrantedAutoUnseal {
            verified_pcr_mask: STRICT_SYSTEM_PCR_MASK,
            policy_generation: 2
        }
    );
    assert!(matches!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::PcrMismatch {
                first_bad_pcr: PcrSlot::Pcr2KernelElf,
                ..
            }
        }
    ));
}

#[test]
fn twelve_hundred_adversarial_probes_fail_closed_with_zero_bypasses() {
    let (mut bank, log) = build_canonical_boot();
    bank.finalize_boot();
    let policy = ExpectedPcrPolicy::from_verified_bank(1, STRICT_SYSTEM_PCR_MASK, &bank).unwrap();

    let mut probes_caught = 0usize;

    // 1. 7 * 32 * 4 = 896 single-bit drift probes across every byte & 4 bit positions of PCR 0..=6.
    for slot in &PcrSlot::ALL[..7] {
        for byte_idx in 0..DIGEST_LEN {
            for bit in [0u8, 2, 5, 7] {
                let mut bad_policy = policy;
                bad_policy.expected_pcrs[slot.index()][byte_idx] ^= 1u8 << bit;
                let decision =
                    check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &bad_policy, &bank, &log);
                assert_eq!(
                    decision,
                    UnsealDecision::DeniedRequireOwnerPassphrase {
                        reason: UnsealDenyReason::PcrMismatch {
                            first_bad_pcr: *slot,
                            mismatch_mask: slot.bit(),
                        }
                    }
                );
                probes_caught += 1;
            }
        }
    }

    // 2. 100 zero-digest, sealed-PCR, and finalized-bank extension rejection probes.
    for i in 0..100usize {
        let slot = PcrSlot::ALL[i % PCR_COUNT];
        let mut fresh = PcrBank::new();
        assert_eq!(
            fresh.extend_pcr(slot, [0u8; DIGEST_LEN]),
            Err(MeasuredBootError::ZeroDigest)
        );
        fresh.seal_pcr(slot);
        assert_eq!(
            fresh.extend_pcr(slot, sha256_bytes(&i.to_le_bytes())),
            Err(MeasuredBootError::PcrSealed(slot))
        );
        probes_caught += 2;
    }

    // 3. 120 log-tampering probes: mutated event digest, swapped event order, truncated log, bad seq.
    let base_events = log.events().to_vec();
    for i in 0..40usize {
        // Mutate one event's digest.
        let mut mutated = base_events.clone();
        let target = i % mutated.len();
        mutated[target].digest[i % DIGEST_LEN] ^= 0x40;
        let bad_log = MeasuredBootLog::from_events(&mutated).unwrap();
        assert!(bad_log.replay_and_verify(&bank).is_err());
        assert_eq!(
            check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &bad_log),
            UnsealDecision::DeniedRequireOwnerPassphrase {
                reason: UnsealDenyReason::EventLogNotVerified
            }
        );
        probes_caught += 1;

        // Swap two PCR 3 events (indices 3 and 4) while re-sequencing to simulate order swap.
        let mut swapped = base_events.clone();
        swapped.swap(3, 4);
        swapped[3].seq = 4;
        swapped[4].seq = 5;
        let swapped_log = MeasuredBootLog::from_events(&swapped).unwrap();
        assert!(swapped_log.replay_and_verify(&bank).is_err());
        assert_eq!(
            check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &swapped_log),
            UnsealDecision::DeniedRequireOwnerPassphrase {
                reason: UnsealDenyReason::EventLogNotVerified
            }
        );
        probes_caught += 1;

        // Truncate log so bank has unlogged extensions.
        let trunc_len = (i % (base_events.len() - 1)) + 1;
        let trunc_log = MeasuredBootLog::from_events(&base_events[..trunc_len]).unwrap();
        assert!(trunc_log.replay_and_verify(&bank).is_err());
        assert_eq!(
            check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &trunc_log),
            UnsealDecision::DeniedRequireOwnerPassphrase {
                reason: UnsealDenyReason::EventLogNotVerified
            }
        );
        probes_caught += 1;
    }

    // 4. Unseal bypass probes: empty mask, unpinned default policy, unverified log flag,
    //    narrower caller mask trying to bypass a stricter pinned policy mask, and log overflow.
    assert_eq!(
        evaluate_unseal(0, &policy, &bank, true),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EmptyPcrMask
        }
    );
    assert_eq!(
        evaluate_unseal(
            CORE_BOOT_PCR_MASK,
            &ExpectedPcrPolicy::default(),
            &bank,
            true
        ),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::InvalidPolicy
        }
    );
    assert_eq!(
        evaluate_unseal(STRICT_SYSTEM_PCR_MASK, &policy, &bank, false),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::EventLogNotVerified
        }
    );
    // Caller asks for PCR 0 only while policy requires PCR 0..=6, and PCR 6 is tampered -> still denied!
    let mut bad_pcr6_policy = policy;
    bad_pcr6_policy.expected_pcrs[PcrSlot::Pcr6SecurityPolicies.index()][0] ^= 0xFF;
    assert_eq!(
        check_unseal_policy(
            PcrSlot::Pcr0FirmwareAcpi.bit(),
            &bad_pcr6_policy,
            &bank,
            &log
        ),
        UnsealDecision::DeniedRequireOwnerPassphrase {
            reason: UnsealDenyReason::PcrMismatch {
                first_bad_pcr: PcrSlot::Pcr6SecurityPolicies,
                mismatch_mask: PcrSlot::Pcr6SecurityPolicies.bit(),
            }
        }
    );
    // Log capacity cap (MAX_BOOT_EVENTS = 64) fails closed without mutating PCR bank.
    let mut cap_bank = PcrBank::new();
    let mut cap_log = MeasuredBootLog::new();
    for i in 0..MAX_BOOT_EVENTS {
        cap_log
            .append_and_extend(
                &mut cap_bank,
                PcrSlot::Pcr3SystemPayloads,
                "payload",
                sha256_bytes(&i.to_le_bytes()),
                i as u64,
            )
            .unwrap();
    }
    let before_overflow = cap_bank;
    assert_eq!(
        cap_log.append_and_extend(
            &mut cap_bank,
            PcrSlot::Pcr3SystemPayloads,
            "overflow",
            sha256_bytes(b"too-many"),
            999,
        ),
        Err(MeasuredBootError::LogFull)
    );
    assert_eq!(cap_bank, before_overflow);
    probes_caught += 5;

    assert!(
        probes_caught >= 1_200,
        "expected >= 1,200 adversarial probes, ran {probes_caught}"
    );
}

#[test]
fn zero_heap_allocations_across_five_thousand_extend_and_unseal_cycles() {
    let (mut bank, log) = build_canonical_boot();
    bank.finalize_boot();
    let policy = ExpectedPcrPolicy::from_verified_bank(1, STRICT_SYSTEM_PCR_MASK, &bank).unwrap();
    let sample_digest = sha256_bytes(b"HOT_PATH_ARTIFACT");

    // Canary check: prove global counting allocator catches an intentional heap allocation.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);
    let canary = black_box(Box::new(0xCAFE_BABEu64));
    drop(canary);
    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    assert!(
        ALLOC_COUNT.load(Ordering::Acquire) >= 1,
        "counting allocator must detect intentional canary allocation"
    );

    // 5,000 cycles of extend_pcr + evaluate_unseal + check_unseal_policy with 0 heap allocations.
    let mut rolling_bank = PcrBank::new();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);

    for i in 0..5_000u64 {
        let slot = PcrSlot::ALL[(i as usize) % PCR_COUNT];
        let mut d = sample_digest;
        d[0] ^= (i & 0xFF) as u8;
        d[1] ^= ((i >> 8) & 0xFF) as u8;
        d[31] |= 1;
        let _ = rolling_bank.extend_pcr(slot, d).unwrap();
        let dec = evaluate_unseal(STRICT_SYSTEM_PCR_MASK, &policy, &bank, true);
        assert!(matches!(dec, UnsealDecision::GrantedAutoUnseal { .. }));
        if i % 100 == 0 {
            let full_dec = check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &policy, &bank, &log);
            assert!(matches!(full_dec, UnsealDecision::GrantedAutoUnseal { .. }));
        }
    }

    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    assert_eq!(
        ALLOC_COUNT.load(Ordering::Acquire),
        0,
        "5,000 extend_pcr + evaluate_unseal + check_unseal_policy cycles must allocate 0 bytes"
    );
}

#[test]
fn crnmba01_codec_round_trip_every_byte_tamper_and_selftest() {
    let (mut bank, log) = build_canonical_boot();
    bank.finalize_boot();
    let policy = ExpectedPcrPolicy::from_verified_bank(7, STRICT_SYSTEM_PCR_MASK, &bank).unwrap();

    let encoded = policy.encode().expect("encode valid CRNMBA01");
    assert_eq!(encoded.len(), MEASURED_BOOT_WIRE_LEN);
    let decoded = ExpectedPcrPolicy::decode(&encoded).expect("decode valid CRNMBA01");
    assert_eq!(decoded, policy);
    let (same, fell_back) = ExpectedPcrPolicy::decode_or_default(&encoded);
    assert!(!fell_back);
    assert_eq!(same, policy);

    // Exhaustive single-byte tamper rejection across every single byte of the 284-byte blob.
    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0xA5;
        assert!(
            ExpectedPcrPolicy::decode(&tampered).is_err(),
            "byte flip at index {idx} must fail CRNMBA01 validation"
        );
        let (fallback, used_default) = ExpectedPcrPolicy::decode_or_default(&tampered);
        assert!(used_default);
        assert_eq!(
            check_unseal_policy(CORE_BOOT_PCR_MASK, &fallback, &bank, &log),
            UnsealDecision::DeniedRequireOwnerPassphrase {
                reason: UnsealDenyReason::InvalidPolicy
            }
        );
    }

    // Truncated and extended blobs must fail closed.
    assert!(ExpectedPcrPolicy::decode(&encoded[..encoded.len() - 1]).is_err());
    let mut extended = encoded;
    extended.push(0);
    assert!(ExpectedPcrPolicy::decode(&extended).is_err());

    let report = run_selftest().expect("built-in measured boot selftest must pass");
    assert_eq!(report.boot_events_measured, 10);
    assert!(report.replay_verified);
    assert!(report.order_swap_detected);
    assert!(report.unseal_gate_verified);
    assert!(report.kernel_promotion_verified);
    assert!(report.codec_verified);
}
