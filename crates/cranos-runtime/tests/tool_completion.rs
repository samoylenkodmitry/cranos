use cranos_runtime::tool_completion::{
    ContinuationAction, DEFAULT_MAX_STORE_BYTES, DispatchedTool, HubError, MAX_PENDING_EVENTS,
    SpeculativeToolStep, ToolCompletionHub, ToolResultStore, ToolUiEffect, TurnDispatchOutcome,
    dispatch_turn_tool, plan_continuation, resolve_speculative_tool_step,
};

#[test]
fn continuation_exact_boundary_and_one_token_over_delivers_effects_once() {
    let mut hub = ToolCompletionHub::new();

    // Exact boundary: 1024 - 944 - 32 == 48 (REPLY_RESERVE) -> full result fits.
    let inv1 = hub.try_begin_invocation().unwrap();
    let inv1_id = inv1.id();
    hub.commit(inv1, "compose_app", vec![ToolUiEffect::OpenComposeApp])
        .unwrap();
    let action1 = plan_continuation(
        1_024,
        944,
        32,
        hub.results_mut(),
        "compose_app",
        "ok: app updated",
        |_| 16,
    );
    assert_eq!(action1, ContinuationAction::FeedFull);
    assert!(hub.results().is_empty());

    // One token over full result (1024 - 945 - 32 == 47 < 48), but compact receipt (16 tok) fits.
    let inv2 = hub.try_begin_invocation().unwrap();
    let inv2_id = inv2.id();
    hub.commit(inv2, "compose_app", vec![ToolUiEffect::OpenComposeApp])
        .unwrap();
    let long_diag = "x".repeat(4_000);
    let action2 = plan_continuation(
        1_024,
        945,
        32,
        hub.results_mut(),
        "compose_app",
        &long_diag,
        |_| 16,
    );
    let handle_id = match action2 {
        ContinuationAction::FeedReceipt { handle_id, receipt } => {
            assert!(receipt.contains("tool_result"));
            assert!(receipt.contains("4000 chars, complete"));
            handle_id
        }
        other => panic!("expected FeedReceipt, got {other:?}"),
    };

    // Full result is retrievable in bounded UTF-8 slices without rerunning the tool.
    let slice = hub.results().read_slice(handle_id, 0, 1_200).unwrap();
    assert_eq!(slice.original_chars, 4_000);
    assert_eq!(slice.total_chars, 4_000);
    assert!(!slice.truncated);
    assert_eq!(slice.returned_chars, 1_200);
    assert!(slice.has_more);
    let tail = hub.results().read_slice(handle_id, 3_600, 1_200).unwrap();
    assert_eq!(tail.returned_chars, 400);
    assert!(!tail.has_more);

    // Exactly two window-open events committed (one per invocation, zero duplicates).
    let events = hub.drain_events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].invocation_id, inv1_id);
    assert_eq!(events[1].invocation_id, inv2_id);
    assert!(hub.drain_events().is_empty());
}

#[test]
fn even_compact_receipt_over_context_ends_turn_while_preserving_effects_and_result() {
    let mut hub = ToolCompletionHub::new();

    // Only 55 tokens left; full result (200) and compact receipt (20) both exceed reserve (55 - 20 = 35 < 48).
    let inv = hub.try_begin_invocation().unwrap();
    hub.commit(
        inv,
        "run_script",
        vec![ToolUiEffect::CanvasDirty { interactive: true }],
    )
    .unwrap();
    let action = plan_continuation(
        1_024,
        969,
        200,
        hub.results_mut(),
        "run_script",
        "very long diagnostic output with UTF-8 🚀🔥",
        |_| 20,
    );
    let handle_id = match action {
        ContinuationAction::EndTurnContextFull { handle_id, receipt } => {
            assert!(receipt.contains("run_script"));
            assert!(receipt.contains("complete"));
            handle_id
        }
        other => panic!("expected EndTurnContextFull, got {other:?}"),
    };
    let events = hub.drain_events();
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].effects,
        vec![ToolUiEffect::CanvasDirty { interactive: true }]
    );

    // UTF-8 multibyte chars slice cleanly without panic.
    let s = hub.results().read_slice(handle_id, 39, 10).unwrap();
    assert_eq!(s.text, "🚀🔥");
    assert!(!s.has_more);
    assert!(!s.truncated);
}

#[test]
fn hub_never_evicts_undelivered_effects_and_never_allows_replay() {
    let mut hub = ToolCompletionHub::new();

    // Fill every pending effect slot to MAX_PENDING_EVENTS (64).
    let mut committed_ids = Vec::with_capacity(MAX_PENDING_EVENTS);
    for _ in 0..MAX_PENDING_EVENTS {
        let ticket = hub.try_begin_invocation().unwrap();
        committed_ids.push(ticket.id());
        hub.commit(ticket, "compose_app", vec![ToolUiEffect::OpenComposeApp])
            .unwrap();
    }
    // The 65th attempt before drain must be rejected BEFORE execution, never evicting #1.
    assert_eq!(hub.try_begin_invocation(), Err(HubError::EventQueueFull));
    assert_eq!(hub.pending_count(), MAX_PENDING_EVENTS);

    // Draining delivers every single one of the 64 accepted events in order.
    let delivered = hub.drain_events();
    assert_eq!(delivered.len(), MAX_PENDING_EVENTS);
    assert_eq!(delivered[0].invocation_id, committed_ids[0]);
    assert_eq!(
        delivered[MAX_PENDING_EVENTS - 1].invocation_id,
        committed_ids[MAX_PENDING_EVENTS - 1]
    );

    // Thousands of subsequent no-effect commits never exhaust pending slots or recycle IDs.
    let mut last_id = *committed_ids.last().unwrap();
    for _ in 0..512 {
        let ticket = hub.try_begin_invocation().unwrap();
        assert!(ticket.id() > last_id);
        last_id = ticket.id();
        hub.commit(ticket, "noop", vec![]).unwrap();
    }
    assert_eq!(hub.pending_count(), 0);
    assert_eq!(hub.outstanding_count(), 0);

    // Tickets from another hub cannot commit or cancel into this hub even when both hubs hold
    // overlapping live reservations at the exact same slot index.
    let mut hub_a = ToolCompletionHub::new();
    let mut hub_b = ToolCompletionHub::new();
    let ticket_a1 = hub_a.try_begin_invocation().unwrap();
    let ticket_b1 = hub_b.try_begin_invocation().unwrap();
    assert_ne!(ticket_a1.id(), ticket_b1.id());
    assert_eq!(
        hub_a.commit(ticket_b1, "compose_app", vec![ToolUiEffect::OpenComposeApp]),
        Err(HubError::UnknownInvocation)
    );
    assert_eq!(hub_a.outstanding_count(), 1);
    assert!(hub_a.drain_events().is_empty());
    hub_a
        .commit(ticket_a1, "compose_app", vec![ToolUiEffect::OpenComposeApp])
        .unwrap();
    assert_eq!(hub_a.drain_events().len(), 1);

    let ticket_a2 = hub_a.try_begin_invocation().unwrap();
    let ticket_b2 = hub_b.try_begin_invocation().unwrap();
    assert!(!hub_a.cancel_invocation(ticket_b2));
    assert_eq!(hub_a.outstanding_count(), 1);
    assert!(hub_a.cancel_invocation(ticket_a2));
    assert_eq!(hub_a.outstanding_count(), 0);
}

#[test]
fn result_store_preserves_large_supported_output_and_flags_over_cap_honestly() {
    let mut store = ToolResultStore::new();
    let mut large = "a".repeat(262_144);
    large.push('Z');
    assert_eq!(large.len(), 262_145);
    assert!(large.len() <= DEFAULT_MAX_STORE_BYTES);

    let (id, receipt) = store.store("compile", large);
    assert!(receipt.contains("262145 chars, complete"), "{receipt}");
    let tail = store.read_slice(id, 262_144, 16).unwrap();
    assert_eq!(tail.original_chars, 262_145);
    assert_eq!(tail.total_chars, 262_145);
    assert!(!tail.truncated);
    assert_eq!(tail.text, "Z");
    assert!(!tail.has_more);
    assert_eq!(store.retained_bytes(), 262_145);

    // Over-cap single output: drops oversized String allocation, reports exact original vs stored
    // counts, and marks both the receipt and ResultSlice as explicitly truncated.
    let mut capped = ToolResultStore::with_limits(4, 64);
    let oversized = format!("{}🚀{}", "b".repeat(62), "c".repeat(1_000));
    let original_chars = oversized.chars().count();
    let (cap_id, cap_receipt) = capped.store("compile", oversized);
    assert!(cap_receipt.contains("truncated to 64B cap"), "{cap_receipt}");
    assert!(
        cap_receipt.contains(&format!("62/{original_chars} chars")),
        "{cap_receipt}"
    );
    assert!(capped.retained_bytes() <= 64);
    let slice = capped.read_slice(cap_id, 0, 128).unwrap();
    assert!(slice.truncated);
    assert_eq!(slice.original_chars, original_chars);
    assert_eq!(slice.total_chars, 62);
    assert_eq!(slice.returned_chars, 62);
    assert_eq!(slice.text, "b".repeat(62));
}

#[test]
fn dispatch_enforces_hop_limit_queue_capacity_and_async_lifecycle() {
    let mut hub = ToolCompletionHub::new();
    let mut tool_calls = 0u32;
    let max_hops = 8u32;

    // 8 dispatched calls execute, commit once, increment tool_calls, and emit 8 effects.
    for _ in 0..max_hops {
        let mut executed = false;
        let out = dispatch_turn_tool::<_, (), _, _, _>(
            tool_calls,
            max_hops,
            || hub.try_begin_invocation(),
            || {
                executed = true;
                DispatchedTool::Completed((
                    "compose_app",
                    vec![ToolUiEffect::OpenComposeApp],
                    "ok",
                ))
            },
        );
        assert!(executed);
        match out {
            TurnDispatchOutcome::Completed {
                ticket,
                completed: (name, effects, text),
            } => {
                hub.commit(ticket, name, effects).unwrap();
                tool_calls += 1;
                let cont = plan_continuation(
                    1_024,
                    100,
                    10,
                    hub.results_mut(),
                    name,
                    text,
                    |_| 10,
                );
                assert_eq!(cont, ContinuationAction::FeedFull);
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }
    assert_eq!(tool_calls, max_hops);
    assert_eq!(hub.drain_events().len(), max_hops as usize);

    // 9th call at hop limit must NOT invoke executor and must emit ZERO effects.
    let mut ninth_executed = false;
    let rejected = dispatch_turn_tool::<_, (), _, _, _>(
        tool_calls,
        max_hops,
        || hub.try_begin_invocation(),
        || {
            ninth_executed = true;
            DispatchedTool::Completed(("compose_app", vec![ToolUiEffect::OpenComposeApp], "no"))
        },
    );
    assert_eq!(rejected, TurnDispatchOutcome::RejectedHopLimit);
    assert!(!ninth_executed);
    assert_eq!(tool_calls, max_hops);
    assert!(hub.drain_events().is_empty());

    // Async build cancellation releases reservation with zero effects; async completion preserves
    // the original invocation ticket ID.
    tool_calls = 0;
    let async_cancel = dispatch_turn_tool::<_, _, (), _, _>(
        tool_calls,
        max_hops,
        || hub.try_begin_invocation(),
        || DispatchedTool::PendingAsync("build-1"),
    );
    let ticket_cancel = match async_cancel {
        TurnDispatchOutcome::PendingAsync { ticket, pending } => {
            assert_eq!(pending, "build-1");
            ticket
        }
        other => panic!("expected PendingAsync, got {other:?}"),
    };
    assert_eq!(hub.outstanding_count(), 1);
    assert!(hub.cancel_invocation(ticket_cancel));
    assert_eq!(hub.outstanding_count(), 0);
    assert!(hub.drain_events().is_empty());

    let async_ok = dispatch_turn_tool::<_, _, (), _, _>(
        tool_calls,
        max_hops,
        || hub.try_begin_invocation(),
        || DispatchedTool::PendingAsync("build-2"),
    );
    let ticket_ok = match async_ok {
        TurnDispatchOutcome::PendingAsync { ticket, .. } => ticket,
        other => panic!("expected PendingAsync, got {other:?}"),
    };
    let orig_id = ticket_ok.id();
    hub.commit(ticket_ok, "rust_app", vec![ToolUiEffect::OpenComposeApp])
        .unwrap();
    let evs = hub.drain_events();
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].invocation_id, orig_id);

    // Queue-full rejection prevents execution before running any side effects.
    for _ in 0..MAX_PENDING_EVENTS {
        let t = hub.try_begin_invocation().unwrap();
        hub.commit(t, "set_power", vec![ToolUiEffect::PowerChanged])
            .unwrap();
    }
    let mut full_executed = false;
    let full_res = dispatch_turn_tool::<_, (), _, _, _>(
        tool_calls,
        max_hops,
        || hub.try_begin_invocation(),
        || {
            full_executed = true;
            DispatchedTool::Completed(("set_power", vec![ToolUiEffect::PowerChanged], "ok"))
        },
    );
    assert_eq!(full_res, TurnDispatchOutcome::RejectedQueueFull);
    assert!(!full_executed);
    assert_eq!(hub.drain_events().len(), MAX_PENDING_EVENTS);
}

#[test]
fn speculative_mid_draft_tool_delimiter_at_hop_limit_samples_accepted_row_not_final() {
    let mut hub = ToolCompletionHub::new();
    let tool_calls = 8u32;
    let max_hops = 8u32;

    // Simulate a 4-row speculative batch [tok, draft0, draft1(tool-close), draft2] with distinct
    // argmax tokens at every row AND a distinct stale single-token logits buffer (7777):
    //   row 0 -> 10, row 1 -> 20, row 2 (accepted == 2, right after tool-close) -> 4242,
    //   row 3 (final unaccepted row) -> 9999.
    let batch_logits: [[f32; 4]; 4] = [
        [10.0, 1.0, 0.0, 0.0],
        [0.0, 10.0, 0.0, 0.0],
        [0.0, 0.0, 10.0, 0.0], // accepted row -> token 4242
        [0.0, 0.0, 0.0, 10.0], // final unaccepted row -> token 9999
    ];
    let _stale_single_step_token = 7777u32;
    let row_tokens = [10u32, 20u32, 4242u32, 9999u32];

    let accepted = 2usize; // draft0 + draft1(tool-close) accepted; draft2 discarded
    let mut executed = false;

    let mut state = (&mut hub, &mut executed);
    let step = resolve_speculative_tool_step::<_, &'static str, _, _>(
        true,
        accepted,
        0, // final_next was unset (0) when loop broke on hit_tool
        &mut state,
        |(hub, executed)| {
            match dispatch_turn_tool::<_, (), _, _, _>(
                tool_calls,
                max_hops,
                || hub.try_begin_invocation(),
                || {
                    **executed = true;
                    DispatchedTool::Completed((
                        "compose_app",
                        vec![ToolUiEffect::OpenComposeApp],
                        "blocked",
                    ))
                },
            ) {
                TurnDispatchOutcome::RejectedHopLimit | TurnDispatchOutcome::RejectedQueueFull => {
                    None
                }
                _ => Some("dispatched"),
            }
        },
        |_, idx| {
            let best_col = batch_logits[idx]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            row_tokens[best_col]
        },
    );

    // Must reject the tool without execution, emit zero effects, and continue with row `accepted`
    // (4242) — NEVER `0`, NEVER stale single-step logits (7777), and NEVER the final row (9999)!
    assert!(!executed);
    assert!(hub.drain_events().is_empty());
    assert_eq!(step, SpeculativeToolStep::Continue(4242));
}
