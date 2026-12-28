use std::cell::Cell;
use std::rc::Rc;
use std::task::Poll;

use cranos_runtime::checkpoint;
use cranos_runtime::net_tasks::{
    BoundedTaskQueue, CoalescedTask, DesktopSearchState, NetTaskSlot, join2, parse_dns_a_record,
    poll_once,
};

struct DropGuard(Rc<Cell<usize>>);

impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn slot_supersede_drops_previous_future_immediately() {
    let drops = Rc::new(Cell::new(0usize));
    let mut slot = NetTaskSlot::new();

    let d1 = drops.clone();
    let g1 = slot.start(async move {
        let _guard = DropGuard(d1);
        checkpoint().await;
        checkpoint().await;
        10u32
    });
    assert!(slot.is_busy());
    assert_eq!(slot.poll(), None);
    assert_eq!(drops.get(), 0);

    // Starting a new request immediately cancels & drops the previous in-flight future.
    let d2 = drops.clone();
    let g2 = slot.start(async move {
        let _guard = DropGuard(d2);
        checkpoint().await;
        20u32
    });
    assert_ne!(g1, g2);
    assert_eq!(drops.get(), 1);
    assert_eq!(slot.poll(), None);
    assert_eq!(slot.poll(), Some((g2, 20)));
    assert_eq!(drops.get(), 2);
    assert!(!slot.is_busy());
}

#[test]
fn join2_advances_both_futures_concurrently_without_serializing() {
    let steps = Rc::new(Cell::new(0usize));
    let s1 = steps.clone();
    let s2 = steps.clone();

    let mut combined = join2(
        async move {
            s1.set(s1.get() + 1);
            checkpoint().await;
            s1.set(s1.get() + 10);
            "official"
        },
        async move {
            s2.set(s2.get() + 100);
            checkpoint().await;
            s2.set(s2.get() + 1000);
            "aur"
        },
    );

    // First poll runs the initial segment of BOTH futures before either yields back.
    assert_eq!(poll_once(&mut combined), Poll::Pending);
    assert_eq!(steps.get(), 101);
    // Second poll finishes both concurrently in a single tick.
    assert_eq!(poll_once(&mut combined), Poll::Ready(("official", "aur")));
    assert_eq!(steps.get(), 1111);
}

#[test]
fn bounded_queue_drops_disconnected_clients_and_enforces_capacity() {
    let drops = Rc::new(Cell::new(0usize));
    let mut queue: BoundedTaskQueue<(usize, u64), &'static str, 2> = BoundedTaskQueue::new();

    let d1 = drops.clone();
    assert!(
        queue
            .spawn((0, 1), async move {
                let _g = DropGuard(d1);
                checkpoint().await;
                checkpoint().await;
                "first"
            })
            .is_ok()
    );
    let d2 = drops.clone();
    assert!(
        queue
            .spawn((1, 1), async move {
                let _g = DropGuard(d2);
                checkpoint().await;
                "second"
            })
            .is_ok()
    );
    // Queue at capacity rejects a third concurrent job cleanly.
    assert!(queue.spawn((2, 1), async { "overflow" }).is_err());

    assert!(queue.poll_all().is_empty());
    // Client (0, 1) disconnects -> pruned and dropped immediately without running to completion.
    queue.retain_keys(|&(idx, _)| idx != 0);
    assert_eq!(drops.get(), 1);
    assert_eq!(queue.len(), 1);

    // Remaining client finishes on the next poll and frees its slot.
    assert_eq!(queue.poll_all(), vec![((1, 1), "second")]);
    assert_eq!(drops.get(), 2);
    assert!(queue.is_empty());
}

#[test]
fn parse_dns_a_record_handles_compressed_names_wrong_txid_and_truncated_packets() {
    let mut pkt = Vec::new();
    pkt.extend_from_slice(&0x1234u16.to_be_bytes()); // TXID
    pkt.extend_from_slice(&0x8180u16.to_be_bytes()); // standard reply
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT=1
    pkt.extend_from_slice(&2u16.to_be_bytes()); // ANCOUNT=2 (CNAME + A)
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    // Question: archlinux.org IN A
    pkt.extend_from_slice(&[9]);
    pkt.extend_from_slice(b"archlinux");
    pkt.extend_from_slice(&[3]);
    pkt.extend_from_slice(b"org");
    pkt.push(0);
    pkt.extend_from_slice(&1u16.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes());
    // Answer 1: compressed pointer 0xC00C, CNAME (type 5), class IN, ttl 60, rdlen 2 (pointer)
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    pkt.extend_from_slice(&5u16.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&2u16.to_be_bytes());
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    // Answer 2: compressed pointer 0xC00C, A (type 1), class IN, ttl 60, rdlen 4, 95.217.163.246
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    pkt.extend_from_slice(&1u16.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&4u16.to_be_bytes());
    pkt.extend_from_slice(&[95, 217, 163, 246]);

    assert_eq!(parse_dns_a_record(0x9999, &pkt), None);
    assert_eq!(parse_dns_a_record(0x1234, &pkt[..8]), None);
    assert_eq!(
        parse_dns_a_record(0x1234, &pkt),
        Some(Ok([95, 217, 163, 246]))
    );
    // Truncated right before IP bytes reports no A record instead of panicking.
    assert!(matches!(
        parse_dns_a_record(0x1234, &pkt[..pkt.len() - 2]),
        Some(Err(_))
    ));
}

#[test]
fn desktop_search_clears_results_validates_selection_and_ignores_stale_gen() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Hit(&'static str, &'static str);

    let featured = || vec![Hit("firefox", "official"), Hit("vlc", "official")];
    let matches_hit = |h: &Hit, name: &str, source: &'static str| h.0 == name && h.1 == source;
    let mut state: DesktopSearchState<Hit, &'static str> = DesktopSearchState::new();

    // 0. Before the first search, initial featured packages are visible and selectable by exact
    //    (name, source), while absent entries or wrong sources are ignored.
    assert_eq!(state.visible_results(featured), featured());
    assert!(!state.select("firefox", "aur", featured, matches_hit));
    assert!(!state.select("nonexistent", "official", featured, matches_hit));
    assert_eq!(state.selected, None);
    assert!(state.select("firefox", "official", featured, matches_hit));
    assert_eq!(state.selected, Some((String::from("firefox"), "official")));

    // 1. Desktop searches "editor", completes with 2 hits, user picks "editor-two".
    let (g1, q1) = state.begin("editor", featured).unwrap().unwrap();
    assert!(state.searching);
    assert!(state.visible_results(featured).is_empty());
    assert_eq!(state.selected, None);
    // Selection is ignored while a search is in flight.
    assert!(!state.select("firefox", "official", featured, matches_hit));
    assert_eq!(state.selected, None);
    let res = state
        .finish(
            g1,
            &q1,
            vec![Hit("editor-one", "official"), Hit("editor-two", "aur")],
            vec![],
            |h| (String::from(h.0), h.1),
        )
        .unwrap()
        .unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(
        state.selected,
        Some((String::from("editor-one"), "official"))
    );
    assert!(state.select("editor-two", "aur", featured, matches_hit));
    assert_eq!(state.selected, Some((String::from("editor-two"), "aur")));

    // 2. Starting a new desktop search clears both prior results AND selection immediately, and
    //    rejects clicks on prior hits while searching.
    let (g2, q2) = state.begin("nomatch", featured).unwrap().unwrap();
    assert!(state.searching);
    assert!(state.results.is_empty());
    assert!(state.visible_results(featured).is_empty());
    assert_eq!(state.selected, None);
    assert!(!state.select("editor-two", "aur", featured, matches_hit));
    assert_eq!(state.selected, None);

    // A stale generation reply is ignored completely.
    assert!(
        state
            .finish(g1, "old", vec![Hit("old-pkg", "aur")], vec![], |h| (
                String::from(h.0),
                h.1
            ))
            .is_none()
    );
    assert!(state.searching);
    assert!(state.visible_results(featured).is_empty());
    assert_eq!(state.selected, None);

    // 3. Completing with zero hits leaves results empty and selection as None (and rejects stale
    //    or featured clicks while showing zero hits for "nomatch").
    let empty_res = state
        .finish(g2, &q2, vec![], vec![], |h| (String::from(h.0), h.1))
        .unwrap()
        .unwrap();
    assert!(empty_res.is_empty());
    assert!(!state.searching);
    assert!(state.visible_results(featured).is_empty());
    assert_eq!(state.selected, None);
    assert!(!state.select("editor-two", "aur", featured, matches_hit));
    assert!(!state.select("firefox", "official", featured, matches_hit));
    assert_eq!(state.selected, None);

    // 4. Clearing back to featured restores featured hits, clears selection, and validates against
    //    featured entries.
    assert_eq!(state.begin("   ", featured).unwrap(), None);
    assert!(!state.searching);
    assert_eq!(state.query, "");
    assert_eq!(state.selected, None);
    assert_eq!(state.visible_results(featured), featured());
    assert!(state.select("vlc", "official", featured, matches_hit));
    assert_eq!(state.selected, Some((String::from("vlc"), "official")));
    assert!(!state.select("editor-two", "aur", featured, matches_hit));
    assert_eq!(state.selected, Some((String::from("vlc"), "official")));

    // 5. Completing a narrower search rejects queued clicks targeting a previous hit or wrong
    //    source, AND a late read-only HTTP API search does not mutate desktop selection.
    let mut http_jobs: BoundedTaskQueue<(usize, u64), (&'static str, Vec<Hit>), 4> =
        BoundedTaskQueue::new();
    assert!(
        http_jobs
            .spawn((0, 1), async {
                checkpoint().await;
                ("old", vec![Hit("old-pkg", "aur")])
            })
            .is_ok()
    );
    assert!(http_jobs.poll_all().is_empty());

    let (g3, q3) = state.begin("editor", featured).unwrap().unwrap();
    let _ = state
        .finish(g3, &q3, vec![Hit("editor", "official")], vec![], |h| {
            (String::from(h.0), h.1)
        })
        .unwrap()
        .unwrap();
    assert_eq!(state.selected, Some((String::from("editor"), "official")));
    // Queued click from an earlier result list or wrong source is ignored.
    assert!(!state.select("editor-two", "official", featured, matches_hit));
    assert!(!state.select("editor", "aur", featured, matches_hit));
    assert_eq!(state.selected, Some((String::from("editor"), "official")));

    // Late HTTP API reply arrives; desktop selection & query remain untouched.
    let done = http_jobs.poll_all();
    assert_eq!(done, vec![((0, 1), ("old", vec![Hit("old-pkg", "aur")]))]);
    assert_eq!(state.query, "editor");
    assert_eq!(state.selected, Some((String::from("editor"), "official")));
}

#[test]
fn coalesced_task_shares_one_future_across_24_clients_and_cancels_when_all_drop() {
    let starts = Rc::new(Cell::new(0usize));
    let drops = Rc::new(Cell::new(0usize));
    let mut task: CoalescedTask<(usize, u64), &'static str, 24> = CoalescedTask::new();

    for i in 0..24usize {
        let s = starts.clone();
        let d = drops.clone();
        assert!(
            task.attach_or_start(
                (i, 1),
                |_| true,
                || {
                    s.set(s.get() + 1);
                    async move {
                        let _g = DropGuard(d);
                        checkpoint().await;
                        checkpoint().await;
                        "snapshot-v1"
                    }
                }
            )
            .is_ok()
        );
    }
    assert_eq!(starts.get(), 1);
    assert_eq!(task.waiter_count(), 24);
    assert!(task.is_busy());
    // Capacity limit refuses a 25th live client while all 24 are still waiting.
    assert!(
        task.attach_or_start((24, 1), |_| true, || async { "overflow" })
            .is_err()
    );

    // First poll advances the single shared future once without completing.
    let mut delivered: Vec<((usize, u64), &'static str)> = Vec::new();
    task.poll_into(|waiters, out| {
        for &w in waiters {
            delivered.push((w, out));
        }
    });
    assert!(delivered.is_empty());

    // 20 clients disconnect mid-flight; a new client attaches immediately without hitting capacity!
    let s = starts.clone();
    assert!(
        task.attach_or_start(
            (25, 2),
            |&(idx, _)| idx >= 20,
            || {
                s.set(s.get() + 1);
                async { "should-not-start" }
            }
        )
        .is_ok()
    );
    assert_eq!(starts.get(), 1);
    assert_eq!(task.waiter_count(), 5);

    // Remaining 5 clients disconnect -> the in-flight future is cancelled and dropped immediately.
    task.retain_waiters(|_| false);
    assert!(!task.is_busy());
    assert_eq!(task.waiter_count(), 0);
    assert_eq!(drops.get(), 1);
}

#[test]
fn coalesced_task_restart_supersedes_pre_mutation_scan_for_all_waiters() {
    let drops = Rc::new(Cell::new(0usize));
    let mut task: CoalescedTask<(usize, u64), &'static str, 8> = CoalescedTask::new();

    let d1 = drops.clone();
    assert!(
        task.attach_or_start(
            (0, 1),
            |_| true,
            || async move {
                let _g = DropGuard(d1);
                checkpoint().await;
                "pre-mutation"
            }
        )
        .is_ok()
    );
    task.poll_into(|_, _| panic!("must not complete on first poll"));
    assert_eq!(drops.get(), 0);

    // A mutating caller restarts the shared snapshot -> old future is dropped immediately and
    // BOTH the earlier reader and the mutator receive the fresh post-mutation reply.
    let d2 = drops.clone();
    assert!(
        task.restart_with(
            (1, 1),
            |_| true,
            || async move {
                let _g = DropGuard(d2);
                checkpoint().await;
                "post-mutation"
            }
        )
        .is_ok()
    );
    assert_eq!(drops.get(), 1);
    assert_eq!(task.waiter_count(), 2);

    let mut received: Vec<((usize, u64), &'static str)> = Vec::new();
    task.poll_into(|w, out| received.extend(w.iter().map(|&k| (k, out))));
    assert!(received.is_empty());
    task.poll_into(|w, out| received.extend(w.iter().map(|&k| (k, out))));
    assert_eq!(
        received,
        vec![((0, 1), "post-mutation"), ((1, 1), "post-mutation")]
    );
    assert_eq!(drops.get(), 2);
    assert!(!task.is_busy());
    assert_eq!(task.waiter_count(), 0);
}
