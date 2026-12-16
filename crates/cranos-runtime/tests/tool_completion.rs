use cranos_runtime::tool_completion::{
    ContinuationAction, ToolCompletionHub, ToolUiEffect, plan_continuation,
};

#[test]
fn continuation_exact_boundary_and_one_token_over_delivers_effects_once() {
    let mut hub = ToolCompletionHub::new();

    // Exact boundary: 1024 - 944 - 32 == 48 (REPLY_RESERVE) -> full result fits.
    let inv1 = hub.allocate_invocation();
    assert!(hub.commit(inv1, "compose_app", vec![ToolUiEffect::OpenComposeApp]));
    // Replaying the same invocation ID must never duplicate effects.
    assert!(!hub.commit(inv1, "compose_app", vec![ToolUiEffect::OpenComposeApp]));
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

    // One token over full result (1024 - 945 - 32 == 47 < 48), but compact receipt (16 tok) fits!
    let inv2 = hub.allocate_invocation();
    assert!(hub.commit(inv2, "compose_app", vec![ToolUiEffect::OpenComposeApp]));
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
            assert!(receipt.contains("4000 chars"));
            handle_id
        }
        other => panic!("expected FeedReceipt, got {other:?}"),
    };

    // Full result is retrievable in bounded UTF-8 slices without rerunning the tool.
    let slice = hub.results().read_slice(handle_id, 0, 1_200).unwrap();
    assert_eq!(slice.total_chars, 4_000);
    assert_eq!(slice.returned_chars, 1_200);
    assert!(slice.has_more);
    let tail = hub.results().read_slice(handle_id, 3_600, 1_200).unwrap();
    assert_eq!(tail.returned_chars, 400);
    assert!(!tail.has_more);

    // Exactly two window-open events committed (one per invocation, zero duplicates).
    let events = hub.drain_events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].invocation_id, inv1);
    assert_eq!(events[1].invocation_id, inv2);
    assert!(hub.drain_events().is_empty());
}

#[test]
fn even_compact_receipt_over_context_ends_turn_while_preserving_effects_and_result() {
    let mut hub = ToolCompletionHub::new();

    // Only 55 tokens left; full result (200) and compact receipt (20) both exceed reserve (55 - 20 = 35 < 48).
    let inv = hub.allocate_invocation();
    assert!(hub.commit(
        inv,
        "run_script",
        vec![ToolUiEffect::CanvasDirty { interactive: true }],
    ));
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
}

#[test]
fn rejected_or_cancelled_invocation_produces_no_events() {
    let mut hub = ToolCompletionHub::new();
    // Never committed (e.g. rejected at hop limit or cancelled async build).
    let _rejected = hub.allocate_invocation();
    assert!(hub.drain_events().is_empty());
    assert!(!hub.commit(0, "noop", vec![ToolUiEffect::PowerChanged]));
    assert!(hub.drain_events().is_empty());

    // Out-of-order completion (e.g. HTTP tool completes while async build is still running)
    // commits each distinct invocation once without losing the earlier ID.
    let async_build = hub.allocate_invocation();
    let http_tool = hub.allocate_invocation();
    assert!(hub.commit(http_tool, "set_power", vec![ToolUiEffect::PowerChanged]));
    assert!(hub.commit(async_build, "vm_exec", vec![ToolUiEffect::OpenComposeApp]));
    assert!(!hub.commit(async_build, "vm_exec", vec![ToolUiEffect::OpenComposeApp]));
    let evs = hub.drain_events();
    assert_eq!(evs.len(), 2);
    assert_eq!(evs[0].invocation_id, http_tool);
    assert_eq!(evs[1].invocation_id, async_build);
}
