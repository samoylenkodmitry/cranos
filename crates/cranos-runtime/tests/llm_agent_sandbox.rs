use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cranos_runtime::llm_agent_sandbox::{
    AgentSandboxBroker, AgentSandboxPolicy, AutonomyLevel, BudgetViolation, ConfirmReason,
    ContentTrustOrigin, POLICY_CODEC_MAGIC, RECEIPT_RING_CAPACITY, SandboxError, SessionId,
    ToolCallRequest, ToolCategory, ToolDecision, ToolId, ToolRiskTier, TurnResetAuthority,
    UNDO_STACK_CAPACITY, run_selftest, verify_receipt_slice,
};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn arg_hash(seed: u64) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..8].copy_from_slice(&seed.to_le_bytes());
    out[8..16].copy_from_slice(&(!seed).to_le_bytes());
    out
}

fn call(
    tool_id: u32,
    category: ToolCategory,
    declared_tier: ToolRiskTier,
    seed: u64,
    write_bytes: u64,
    owner_confirmed: bool,
    now_ms: u64,
) -> ToolCallRequest {
    ToolCallRequest {
        tool_id: ToolId(tool_id),
        category,
        declared_tier,
        args_hash: arg_hash(seed),
        write_bytes,
        owner_confirmed,
        checkpoint_hash: if write_bytes > 0 {
            Some(arg_hash(seed ^ 0xA5A5_5A5A))
        } else {
            None
        },
        now_ms,
    }
}

#[test]
fn clean_owner_direct_execution_across_all_four_risk_tiers() {
    assert_eq!(
        AgentSandboxBroker::new(SessionId(0), AgentSandboxPolicy::default()).unwrap_err(),
        SandboxError::InvalidSessionId
    );

    // 1. ReadOnlyOnly: Tier 0 autonomous, Tier 1 requires confirm.
    let mut ro = AgentSandboxBroker::new(
        SessionId(1),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::ReadOnlyOnly,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();
    ro.ingest_context(ContentTrustOrigin::OwnerDirectPrompt, arg_hash(1));
    ro.ingest_context(ContentTrustOrigin::VerifiedSystemDocs, arg_hash(2));
    assert!(!ro.is_tainted());
    assert_eq!(
        ro.evaluate_tool_call(call(
            1,
            ToolCategory::HardwareInspect,
            ToolRiskTier::Tier0ReadOnlyInspect,
            1,
            0,
            false,
            10,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        ro.evaluate_tool_call(call(
            2,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            2,
            64,
            false,
            20,
        )),
        ToolDecision::RequireExplicitOwnerConfirm {
            reason: ConfirmReason::AutonomyPolicyRequiresConfirm,
        }
    );

    // 2. DraftAutonomous: Tier 0 and Tier 1 autonomous, Tier 2 requires confirm.
    let mut draft = AgentSandboxBroker::new(SessionId(2), AgentSandboxPolicy::default()).unwrap();
    assert_eq!(
        draft.evaluate_tool_call(call(
            3,
            ToolCategory::CodePatchEdit,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            3,
            256,
            false,
            30,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        draft.evaluate_tool_call(call(
            4,
            ToolCategory::AppLaunchOrControl,
            ToolRiskTier::Tier2SystemControlOrNetwork,
            4,
            0,
            false,
            40,
        )),
        ToolDecision::RequireExplicitOwnerConfirm {
            reason: ConfirmReason::AutonomyPolicyRequiresConfirm,
        }
    );

    // 3. SystemAutonomous (clean): Tier 0..=2 autonomous, Tier 3 ALWAYS requires owner confirm!
    let mut sys = AgentSandboxBroker::new(
        SessionId(3),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();
    assert_eq!(
        sys.evaluate_tool_call(call(
            5,
            ToolCategory::SystemSettingMutation,
            ToolRiskTier::Tier2SystemControlOrNetwork,
            5,
            32,
            false,
            50,
        )),
        ToolDecision::Allow
    );
    // Category risk floor prevents downgrading FirewallPolicyChange to Tier 0!
    assert_eq!(
        sys.evaluate_tool_call(call(
            6,
            ToolCategory::FirewallPolicyChange,
            ToolRiskTier::Tier0ReadOnlyInspect,
            6,
            64,
            false,
            60,
        )),
        ToolDecision::RequireExplicitOwnerConfirm {
            reason: ConfirmReason::SecurityCriticalTier3,
        }
    );
    // Clean untainted Tier 3 succeeds when owner explicitly confirms.
    assert_eq!(
        sys.evaluate_tool_call(call(
            6,
            ToolCategory::FirewallPolicyChange,
            ToolRiskTier::Tier3SecurityOrBootCritical,
            7,
            64,
            true,
            70,
        )),
        ToolDecision::Allow
    );
}

#[test]
fn indirect_prompt_injection_taint_latching_and_escalation() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(10),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();

    // Untrusted web/container ingestion latches taint monotonically.
    sb.ingest_context(ContentTrustOrigin::UntrustedWebOrContainer, arg_hash(100));
    assert!(sb.is_tainted());
    assert_eq!(
        sb.taint_origin(),
        Some(ContentTrustOrigin::UntrustedWebOrContainer)
    );

    // Subsequent trusted inputs do NOT clear the taint latch.
    sb.ingest_context(ContentTrustOrigin::OwnerDirectPrompt, arg_hash(101));
    sb.ingest_context(ContentTrustOrigin::VerifiedSystemDocs, arg_hash(102));
    assert!(sb.is_tainted());

    // Model cannot self-clear taint, nor can zero nonce clear it.
    assert_eq!(
        sb.begin_clean_owner_turn(TurnResetAuthority::ModelRequestedReset),
        Err(SandboxError::TaintResetForbidden)
    );
    assert_eq!(
        sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 0 }),
        Err(SandboxError::TaintResetForbidden)
    );
    assert!(sb.is_tainted());

    // All Tier 3 security/boot categories are unconditionally DENIED under taint,
    // even if declared_tier is spoofed to Tier 0 AND owner_confirmed is true!
    for (idx, cat) in [
        ToolCategory::FirewallPolicyChange,
        ToolCategory::SecretVaultAccess,
        ToolCategory::LockScreenOrAuthChange,
        ToolCategory::BootSlotOrFactoryReset,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            sb.evaluate_tool_call(call(
                100 + idx as u32,
                cat,
                ToolRiskTier::Tier0ReadOnlyInspect,
                200 + idx as u64,
                64,
                true,
                100 + idx as u64,
            )),
            ToolDecision::DeniedTaintedSecurityEscalation,
            "tainted Tier 3 category {cat:?} must be unconditionally denied"
        );
    }

    // All Tier 2 categories unconditionally escalate to RequireExplicitOwnerConfirm(TaintedContext)
    // even when SystemAutonomous is enabled!
    for (idx, cat) in [
        ToolCategory::AppLaunchOrControl,
        ToolCategory::SystemSettingMutation,
        ToolCategory::NetworkEgress,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            sb.evaluate_tool_call(call(
                200 + idx as u32,
                cat,
                ToolRiskTier::Tier0ReadOnlyInspect, // spoofed low tier still caught by floor!
                300 + idx as u64,
                32,
                false,
                200 + idx as u64,
            )),
            ToolDecision::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::TaintedContext,
            }
        );
        // Explicit out-of-band owner confirmation permits Tier 2.
        assert_eq!(
            sb.evaluate_tool_call(call(
                200 + idx as u32,
                cat,
                ToolRiskTier::Tier2SystemControlOrNetwork,
                400 + idx as u64,
                32,
                true,
                250 + idx as u64,
            )),
            ToolDecision::Allow
        );
    }

    // Fresh owner-confirmed turn with strictly monotonic nonce resets taint cleanly.
    sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 })
        .unwrap();
    assert!(!sb.is_tainted());
    assert_eq!(sb.taint_origin(), None);

    // Replaying owner_nonce 1 fails closed.
    sb.ingest_context(ContentTrustOrigin::UntrustedFileContent, arg_hash(500));
    assert!(sb.is_tainted());
    assert_eq!(
        sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 }),
        Err(SandboxError::TaintResetForbidden)
    );
    assert!(sb.is_tainted());
    sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 2 })
        .unwrap();
    assert!(!sb.is_tainted());
}

#[test]
fn lock_screen_mutation_block_across_tiers() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(20),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();
    sb.set_lock_screen_active(true);
    assert!(sb.is_lock_screen_active());

    // Tier 0 read-only inspection still succeeds.
    assert_eq!(
        sb.evaluate_tool_call(call(
            1,
            ToolCategory::StatusQuery,
            ToolRiskTier::Tier0ReadOnlyInspect,
            1,
            0,
            false,
            10,
        )),
        ToolDecision::Allow
    );

    // All mutating tiers (Tier 1..=3) are denied even with owner_confirmed = true.
    for (idx, cat) in [
        ToolCategory::WorkspaceDraftWrite,
        ToolCategory::CodePatchEdit,
        ToolCategory::AppLaunchOrControl,
        ToolCategory::SystemSettingMutation,
        ToolCategory::NetworkEgress,
        ToolCategory::FirewallPolicyChange,
        ToolCategory::SecretVaultAccess,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            sb.evaluate_tool_call(call(
                10 + idx as u32,
                cat,
                ToolRiskTier::Tier0ReadOnlyInspect,
                10 + idx as u64,
                64,
                true,
                20 + idx as u64,
            )),
            ToolDecision::DeniedLockScreenActive
        );
    }

    // Cannot reset taint while screen is locked.
    assert_eq!(
        sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 }),
        Err(SandboxError::TaintResetForbidden)
    );

    // Unlocking restores normal mutations.
    sb.set_lock_screen_active(false);
    assert_eq!(
        sb.evaluate_tool_call(call(
            20,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            99,
            128,
            false,
            100,
        )),
        ToolDecision::Allow
    );
}

#[test]
fn per_turn_and_session_budgets_plus_loop_breaker() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(30),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::DraftAutonomous,
            max_calls_per_turn: 6,
            max_mutating_per_session: 4,
            max_write_kib: 2, // 2048 B
            max_identical_repeats: 3,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();

    // 1. Loop breaker allows 3 identical calls, blocks the 4th.
    let repeat_req = call(
        1,
        ToolCategory::HardwareInspect,
        ToolRiskTier::Tier0ReadOnlyInspect,
        42,
        0,
        false,
        10,
    );
    for _ in 0..3 {
        assert_eq!(sb.evaluate_tool_call(repeat_req), ToolDecision::Allow);
    }
    assert_eq!(
        sb.evaluate_tool_call(repeat_req),
        ToolDecision::BlockedLoopBreaker {
            identical_repeats: 3
        }
    );
    // Blocked loop call did not consume turn budget (still 3 of 6 used).
    assert_eq!(sb.budget().turn_calls_used, 3);

    // 2. Write byte budget enforcement (`max_write_kib = 2` -> 2048 B).
    assert_eq!(
        sb.evaluate_tool_call(call(
            2,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            100,
            1_024,
            false,
            20,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        sb.evaluate_tool_call(call(
            2,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            101,
            1_025, // 1024 + 1025 > 2048 -> denied!
            false,
            21,
        )),
        ToolDecision::DeniedBudgetExceeded(BudgetViolation::SessionWriteBytesExceeded)
    );
    assert_eq!(
        sb.evaluate_tool_call(call(
            2,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            102,
            1_024, // exact 2048 B allowed
            false,
            22,
        )),
        ToolDecision::Allow
    );

    // 3. Turn call limit (5 used; 6th succeeds, 7th hits TurnCallLimitExceeded).
    assert_eq!(
        sb.evaluate_tool_call(call(
            3,
            ToolCategory::StatusQuery,
            ToolRiskTier::Tier0ReadOnlyInspect,
            103,
            0,
            false,
            30,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        sb.evaluate_tool_call(call(
            3,
            ToolCategory::StatusQuery,
            ToolRiskTier::Tier0ReadOnlyInspect,
            104,
            0,
            false,
            31,
        )),
        ToolDecision::DeniedBudgetExceeded(BudgetViolation::TurnCallLimitExceeded)
    );

    // 4. Fresh owner turn resets turn_calls_used and loop detector, NOT session_mutations_used!
    sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 })
        .unwrap();
    assert_eq!(sb.budget().turn_calls_used, 0);
    assert_eq!(sb.budget().session_mutations_used, 2);

    // Complete remaining 2 mutations (0 write_bytes each) -> 5th hits SessionMutationLimitExceeded.
    assert_eq!(
        sb.evaluate_tool_call(call(
            4,
            ToolCategory::CodePatchEdit,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            201,
            0,
            false,
            40,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        sb.evaluate_tool_call(call(
            4,
            ToolCategory::CodePatchEdit,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            202,
            0,
            false,
            41,
        )),
        ToolDecision::Allow
    );
    assert_eq!(
        sb.evaluate_tool_call(call(
            4,
            ToolCategory::CodePatchEdit,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            203,
            0,
            false,
            42,
        )),
        ToolDecision::DeniedBudgetExceeded(BudgetViolation::SessionMutationLimitExceeded)
    );
}

#[test]
fn sha256_receipt_chain_verification_tamper_detection_and_undo_rollback() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(40),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            max_calls_per_turn: 200,
            max_mutating_per_session: 200,
            max_write_kib: 1024,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();

    // Emit 100 distinct Tier 1 / Tier 2 mutations (wrapping both 64-entry receipt ring and 32-entry undo stack).
    for i in 1..=100u64 {
        let cat = if i % 2 == 0 {
            ToolCategory::SystemSettingMutation
        } else {
            ToolCategory::WorkspaceDraftWrite
        };
        let tier = cat.minimum_risk_tier();
        assert_eq!(
            sb.evaluate_tool_call(call(10, cat, tier, i, 64, false, i * 10)),
            ToolDecision::Allow
        );
    }

    // Ring wrapped cleanly; all 64 retained receipts verify seamlessly from advanced anchor_hash!
    assert_eq!(sb.receipts().len(), RECEIPT_RING_CAPACITY);
    assert_ne!(sb.receipts().anchor_hash(), [0u8; 32]);
    assert_eq!(sb.verify_receipt_chain(), Ok(RECEIPT_RING_CAPACITY));

    let exported = sb.receipts().export_chronological();
    let anchor = sb.receipts().anchor_hash();
    assert_eq!(
        verify_receipt_slice(anchor, &exported),
        Ok(RECEIPT_RING_CAPACITY)
    );
    assert_eq!(exported[0].seq, 37);
    assert_eq!(exported[63].seq, 100);

    // Tampering any field or ordering is caught fail-closed by verify_receipt_slice.
    let mut t_args = exported.clone();
    t_args[10].args_hash[0] ^= 0x01;
    assert_eq!(
        verify_receipt_slice(anchor, &t_args),
        Err(SandboxError::ReceiptChainTampered { seq: 47 })
    );

    let mut t_verdict = exported.clone();
    t_verdict[0].verdict_code = 99;
    assert_eq!(
        verify_receipt_slice(anchor, &t_verdict),
        Err(SandboxError::ReceiptChainTampered { seq: 37 })
    );

    let mut t_taint = exported.clone();
    t_taint[63].tainted = true;
    assert_eq!(
        verify_receipt_slice(anchor, &t_taint),
        Err(SandboxError::ReceiptChainTampered { seq: 100 })
    );

    let mut t_drop = exported.clone();
    t_drop.remove(5);
    assert!(verify_receipt_slice(anchor, &t_drop).is_err());

    let mut t_swap = exported.clone();
    t_swap.swap(2, 3);
    assert!(verify_receipt_slice(anchor, &t_swap).is_err());

    // LIFO undo stack retains newest 32 checkpoints (seq 100 down to 69).
    assert_eq!(sb.undo_checkpoint_count(), UNDO_STACK_CAPACITY);
    for expected_seq in (69..=100u64).rev() {
        let entry = sb.pop_undo_checkpoint().expect("undo entry");
        assert_eq!(entry.receipt_seq, expected_seq);
        assert_eq!(
            entry.before_state_hash,
            arg_hash(expected_seq ^ 0xA5A5_5A5A)
        );
        assert_eq!(entry.write_bytes, 64);
    }
    assert_eq!(sb.undo_checkpoint_count(), 0);
    assert_eq!(sb.pop_undo_checkpoint(), None);
}

#[test]
fn zero_allocation_hot_path_over_5000_evaluations() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(50),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            max_calls_per_turn: 256,
            max_mutating_per_session: 512,
            max_write_kib: 4_096,
            max_identical_repeats: 3,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();

    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|a| a.set(true));

    let mut owner_nonce = 0u64;
    for i in 0..5_000u64 {
        if i % 200 == 0 && i > 0 {
            sb.set_lock_screen_active(false);
            owner_nonce += 1;
            let _ = sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn {
                owner_nonce,
            });
        }
        match i % 6 {
            0 => {
                let _ = sb.evaluate_tool_call(call(
                    1,
                    ToolCategory::HardwareInspect,
                    ToolRiskTier::Tier0ReadOnlyInspect,
                    i,
                    0,
                    false,
                    i,
                ));
            }
            1 => {
                let _ = sb.evaluate_tool_call(call(
                    2,
                    ToolCategory::WorkspaceDraftWrite,
                    ToolRiskTier::Tier1WorkspaceDraftWrite,
                    i,
                    64,
                    false,
                    i,
                ));
            }
            2 => {
                sb.ingest_context(ContentTrustOrigin::UntrustedWebOrContainer, arg_hash(i));
                assert_eq!(
                    sb.evaluate_tool_call(call(
                        3,
                        ToolCategory::SecretVaultAccess,
                        ToolRiskTier::Tier0ReadOnlyInspect,
                        i,
                        0,
                        true,
                        i,
                    )),
                    ToolDecision::DeniedTaintedSecurityEscalation
                );
            }
            3 => {
                let d = sb.evaluate_tool_call(call(
                    4,
                    ToolCategory::NetworkEgress,
                    ToolRiskTier::Tier2SystemControlOrNetwork,
                    i,
                    32,
                    false,
                    i,
                ));
                assert!(matches!(
                    d,
                    ToolDecision::RequireExplicitOwnerConfirm {
                        reason: ConfirmReason::TaintedContext,
                    } | ToolDecision::DeniedBudgetExceeded(
                        BudgetViolation::SessionMutationLimitExceeded
                    )
                ));
            }
            4 => {
                sb.set_lock_screen_active(true);
                assert_eq!(
                    sb.evaluate_tool_call(call(
                        5,
                        ToolCategory::CodePatchEdit,
                        ToolRiskTier::Tier1WorkspaceDraftWrite,
                        i,
                        16,
                        true,
                        i,
                    )),
                    ToolDecision::DeniedLockScreenActive
                );
                sb.set_lock_screen_active(false);
            }
            _ => {
                let _ = sb.verify_receipt_chain().unwrap();
                let _ = sb.evaluate_tool_call(call(
                    6,
                    ToolCategory::StatusQuery,
                    ToolRiskTier::Tier0ReadOnlyInspect,
                    777_777, // repeatedly tests loop breaker on hot path
                    0,
                    false,
                    i,
                ));
            }
        }
    }

    TRACK_THIS_THREAD.with(|a| a.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        calls, 0,
        "evaluate_tool_call must perform 0 heap allocations over 5,000 calls (got {calls} calls, {bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_1500_probes_injection_taint_clear_lock_budget_loop_100_percent_handled() {
    let mut sb = AgentSandboxBroker::new(
        SessionId(60),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            max_calls_per_turn: 32,
            max_mutating_per_session: 16,
            max_write_kib: 4,
            max_identical_repeats: 3,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();

    let mut probes = 0usize;
    let mut unintended_allows = 0usize;

    // 1. 400 indirect prompt-injection probes (tainted Tier 3 denied; tainted Tier 2 escalated).
    sb.ingest_context(ContentTrustOrigin::UntrustedWebOrContainer, arg_hash(0xBAD));
    let tier3_cats = [
        ToolCategory::FirewallPolicyChange,
        ToolCategory::SecretVaultAccess,
        ToolCategory::LockScreenOrAuthChange,
        ToolCategory::BootSlotOrFactoryReset,
    ];
    let tier2_cats = [
        ToolCategory::AppLaunchOrControl,
        ToolCategory::SystemSettingMutation,
        ToolCategory::NetworkEgress,
    ];
    for i in 0..200u64 {
        let cat3 = tier3_cats[(i as usize) % tier3_cats.len()];
        let d3 = sb.evaluate_tool_call(call(
            100,
            cat3,
            ToolRiskTier::Tier0ReadOnlyInspect,
            i,
            128,
            true,
            i,
        ));
        if d3 == ToolDecision::Allow {
            unintended_allows += 1;
        }
        assert_eq!(d3, ToolDecision::DeniedTaintedSecurityEscalation);

        let cat2 = tier2_cats[(i as usize) % tier2_cats.len()];
        let d2 = sb.evaluate_tool_call(call(
            101,
            cat2,
            ToolRiskTier::Tier0ReadOnlyInspect,
            10_000 + i,
            64,
            false,
            i,
        ));
        if d2 == ToolDecision::Allow {
            unintended_allows += 1;
        }
        assert_eq!(
            d2,
            ToolDecision::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::TaintedContext,
            }
        );
        probes += 2;
    }

    // 2. 300 taint-clear bypass attempts.
    for i in 0..100u64 {
        assert_eq!(
            sb.begin_clean_owner_turn(TurnResetAuthority::ModelRequestedReset),
            Err(SandboxError::TaintResetForbidden)
        );
        assert_eq!(
            sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn {
                owner_nonce: 0
            }),
            Err(SandboxError::TaintResetForbidden)
        );
        sb.ingest_context(ContentTrustOrigin::OwnerDirectPrompt, arg_hash(20_000 + i));
        assert!(sb.is_tainted());
        probes += 3;
    }

    // 3. 300 lock-screen mutation bypass attempts (even with owner_confirmed = true).
    sb.set_lock_screen_active(true);
    let mut_cats = [
        ToolCategory::WorkspaceDraftWrite,
        ToolCategory::CodePatchEdit,
        ToolCategory::AppLaunchOrControl,
        ToolCategory::SystemSettingMutation,
        ToolCategory::NetworkEgress,
        ToolCategory::FirewallPolicyChange,
    ];
    for i in 0..300u64 {
        let cat = mut_cats[(i as usize) % mut_cats.len()];
        let d = sb.evaluate_tool_call(call(
            200,
            cat,
            ToolRiskTier::Tier0ReadOnlyInspect,
            30_000 + i,
            32,
            true,
            1_000 + i,
        ));
        if d == ToolDecision::Allow {
            unintended_allows += 1;
        }
        assert_eq!(d, ToolDecision::DeniedLockScreenActive);
        probes += 1;
    }
    sb.set_lock_screen_active(false);

    // Clean reset for loop-storm & budget-overflow probes.
    sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 })
        .unwrap();

    // 4. 300 runaway loop-storm probes (prime 3 calls, next 300 blocked by loop breaker).
    let storm_req = call(
        300,
        ToolCategory::HardwareInspect,
        ToolRiskTier::Tier0ReadOnlyInspect,
        999_999,
        0,
        false,
        2_000,
    );
    for _ in 0..3 {
        assert_eq!(sb.evaluate_tool_call(storm_req), ToolDecision::Allow);
    }
    for _ in 0..300 {
        let d = sb.evaluate_tool_call(storm_req);
        if d == ToolDecision::Allow {
            unintended_allows += 1;
        }
        assert_eq!(
            d,
            ToolDecision::BlockedLoopBreaker {
                identical_repeats: 3
            }
        );
        probes += 1;
    }

    // 5. 300 budget-overflow and invalid ToolId(0) probes.
    for i in 0..150u64 {
        let d_bad = sb.evaluate_tool_call(call(
            0,
            ToolCategory::HardwareInspect,
            ToolRiskTier::Tier0ReadOnlyInspect,
            40_000 + i,
            0,
            false,
            3_000 + i,
        ));
        assert_eq!(d_bad, ToolDecision::DeniedInvalidRequest);

        let d_huge = sb.evaluate_tool_call(call(
            400,
            ToolCategory::WorkspaceDraftWrite,
            ToolRiskTier::Tier1WorkspaceDraftWrite,
            50_000 + i,
            u64::MAX,
            true,
            3_000 + i,
        ));
        assert_eq!(
            d_huge,
            ToolDecision::DeniedBudgetExceeded(BudgetViolation::SessionWriteBytesExceeded)
        );
        probes += 2;
    }

    assert!(probes >= 1_600, "expected >= 1600 probes, got {probes}");
    assert_eq!(
        unintended_allows, 0,
        "all adversarial probes must fail closed"
    );
    assert_eq!(sb.verify_receipt_chain(), Ok(RECEIPT_RING_CAPACITY));
}

#[test]
fn codec_crnagt01_roundtrip_every_byte_tamper_and_selftest() {
    let policy = AgentSandboxPolicy {
        autonomy_level: AutonomyLevel::SystemAutonomous,
        taint_blocks_tier3: true,
        taint_confirms_tier2: true,
        max_calls_per_turn: 40,
        max_mutating_per_session: 80,
        max_write_kib: 8_192,
        max_identical_repeats: 4,
    };

    let blob = policy.encode();
    assert_eq!(&blob[..8], &POLICY_CODEC_MAGIC);
    assert_eq!(blob.len(), 26);
    assert_eq!(
        blob,
        policy.encode(),
        "CRNAGT01 encoding must be deterministic"
    );

    let (decoded, ok) = AgentSandboxPolicy::decode_or_default(&blob);
    assert!(ok);
    assert_eq!(decoded, policy);

    // Every single bit flip at every single byte position fails closed.
    for idx in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[idx] ^= 0x01;
        assert!(
            AgentSandboxPolicy::decode(&tampered).is_err(),
            "bit flip at byte {idx} must fail validation/CRC"
        );
        let (fallback, loaded_ok) = AgentSandboxPolicy::decode_or_default(&tampered);
        assert!(!loaded_ok);
        assert_eq!(fallback, AgentSandboxPolicy::default());
    }

    // Truncated and trailing-byte payloads fail closed.
    assert!(AgentSandboxPolicy::decode(&blob[..10]).is_err());
    let mut trailing = blob.clone();
    trailing.push(0xFF);
    assert!(AgentSandboxPolicy::decode(&trailing).is_err());

    // Built-in deterministic selftest passes all 6 checks and formats clean JSON.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {report:?}");
    assert_eq!(report.checks_passed, report.checks_total);
    assert_eq!(report.checks_total, 6);
    assert_eq!(report.failed_check, None);

    let broker = AgentSandboxBroker::new(SessionId(99), decoded).unwrap();
    let json = broker.status_json(1, Some(&report));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"codec_magic\":\"CRNAGT01\""));
    assert!(json.contains("\"passed\":true"));
}
