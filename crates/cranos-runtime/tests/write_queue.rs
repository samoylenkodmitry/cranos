use cranos_runtime::write_queue::{Change, ChangeKind, FULL, WriteQueue};
use std::sync::Arc;

fn change(path: &str, data: &str) -> Change {
    Change {
        path: path.into(),
        data: Arc::new(data.into()),
        kind: ChangeKind::SmallReplace,
    }
}

fn write(queue: &mut WriteQueue) -> Option<String> {
    let change = queue.begin()?;
    assert!(queue.begin().is_none(), "one change at a time");
    assert_eq!(queue.end(Ok(())), Some(change.clone()));
    Some(format!(
        "{}={}",
        change.path,
        String::from_utf8_lossy(&change.data)
    ))
}

fn newest(queue: &WriteQueue, path: &str) -> Option<String> {
    queue
        .newest(path)
        .map(|data| String::from_utf8_lossy(data).into_owned())
}

#[test]
fn changes_of_one_file_in_a_row_become_one_write() {
    let mut queue = WriteQueue::new();
    for volume in 0..50 {
        queue
            .push(change("/esp0/SOUND.CFG", &volume.to_string()))
            .unwrap();
    }
    assert_eq!(newest(&queue, "/esp0/sound.cfg").as_deref(), Some("49"));
    assert_eq!(write(&mut queue).as_deref(), Some("/esp0/SOUND.CFG=49"));
    assert!(queue.is_empty() && queue.begin().is_none());
    assert_eq!(newest(&queue, "/esp0/SOUND.CFG"), None);
}

#[test]
fn a_change_never_joins_a_write_that_has_begun() {
    let mut queue = WriteQueue::new();
    queue.push(change("A", "1")).unwrap();
    assert_eq!(queue.begin(), Some(change("A", "1")));
    queue.push(change("A", "2")).unwrap();
    queue.push(change("A", "3")).unwrap();
    assert_eq!(newest(&queue, "A").as_deref(), Some("3"));
    assert_eq!(queue.end(Ok(())), Some(change("A", "1")));
    assert_eq!(newest(&queue, "A").as_deref(), Some("3"));
    assert_eq!(write(&mut queue).as_deref(), Some("A=3"));
    assert!(queue.is_empty());
}

#[test]
fn files_keep_their_order() {
    let mut queue = WriteQueue::new();
    for (path, data) in [
        ("RECORD", "0"),
        ("IMAGE", "1"),
        ("RECORD", "1"),
        ("IMAGE", "2"),
        ("RECORD", "2"),
    ] {
        queue.push(change(path, data)).unwrap();
    }
    let order: Vec<_> = std::iter::from_fn(|| write(&mut queue)).collect();
    assert_eq!(
        order,
        ["RECORD=0", "IMAGE=1", "RECORD=1", "IMAGE=2", "RECORD=2"]
    );
}

#[test]
fn each_change_has_a_result() {
    let mut queue = WriteQueue::new();
    let push = |queue: &mut WriteQueue, path| {
        queue.push(change(path, "x")).unwrap();
        queue.number()
    };
    let (one, two, joined) = (
        push(&mut queue, "A"),
        push(&mut queue, "B"),
        push(&mut queue, "B"),
    );
    let last = push(&mut queue, "C");
    assert_eq!([one, two, joined, last].map(|n| queue.result(n)), [None; 4]);
    write(&mut queue);
    assert_eq!(
        [one, two, joined].map(|n| queue.result(n)),
        [Some(Ok(())), None, None]
    );
    queue.begin();
    assert_eq!(queue.end(Err("no answer")), Some(change("B", "x")));
    assert_eq!(
        [one, two, joined].map(|n| queue.result(n)),
        [Some(Ok(())), Some(Err("no answer")), Some(Err("no answer"))]
    );
    // The next file still goes to the disk.
    assert_eq!(queue.result(last), None);
    write(&mut queue);
    assert_eq!(queue.result(last), Some(Ok(())));
}

#[test]
fn a_full_queue_refuses_a_change_and_keeps_the_others() {
    let mut queue = WriteQueue::new();
    let mut taken = 0;
    while queue.push(change(&format!("F{taken}"), "x")).is_ok() {
        taken += 1;
        assert!(taken < 1000);
    }
    assert_eq!(queue.push(change("G", "x")), Err(FULL));
    // The last file can still change. It takes no new place.
    let last = format!("F{}", taken - 1);
    queue.push(change(&last, "y")).unwrap();
    assert_eq!(newest(&queue, &last).as_deref(), Some("y"));
    let big = Change {
        path: "BIG".into(),
        data: vec![0; 17 << 20].into(),
        kind: ChangeKind::SmallReplace,
    };
    let mut queue = WriteQueue::new();
    queue.push(change("A", "1")).unwrap();
    assert_eq!(queue.push(big), Err(FULL));
    assert_eq!(write(&mut queue).as_deref(), Some("A=1"));
}

#[test]
fn a_video_leaves_the_settings_their_place() {
    let video = |path: &str, mib: usize| Change {
        path: path.into(),
        data: vec![0; mib << 20].into(),
        kind: ChangeKind::New { free: 8 << 20 },
    };
    let mut queue = WriteQueue::new();
    queue.push(video("ONE.MP4", 96)).unwrap();
    assert_eq!(queue.push(video("TWO.MP4", 33)), Err(FULL));
    queue.push(video("TWO.MP4", 32)).unwrap();
    // No caller of a small change waits for a video of another one.
    assert_eq!((queue.number(), queue.number_of_small()), (2, 0));
    queue.push(change("A", &"x".repeat(16 << 20))).unwrap();
    assert_eq!((queue.number(), queue.number_of_small()), (3, 3));
    assert_eq!(queue.push(change("B", "x")), Err(FULL));
    let order: Vec<_> = std::iter::from_fn(|| {
        let change = queue.begin()?;
        queue.end(Ok(()));
        Some(change.path)
    })
    .collect();
    assert_eq!(order, ["ONE.MP4", "TWO.MP4", "A"]);
}

#[test]
fn a_cleared_queue_starts_again() {
    let mut queue = WriteQueue::new();
    queue.push(change("A", "1")).unwrap();
    queue.begin();
    queue.push(change("B", "1")).unwrap();
    queue.clear();
    assert!(queue.is_empty() && queue.end(Ok(())).is_none());
    queue.push(change("C", "1")).unwrap();
    assert_eq!(queue.result(queue.number()), None);
    assert_eq!(write(&mut queue).as_deref(), Some("C=1"));
    assert_eq!(queue.result(queue.number()), Some(Ok(())));
}

#[test]
fn verified_replace_keeps_128_mib_budget_and_never_coalesces() {
    let update = |path: &str, len: usize| Change {
        path: path.into(),
        data: vec![0x7f; len].into(),
        kind: ChangeKind::VerifiedReplace,
    };
    let mut queue = WriteQueue::new();
    // Exact 128 MiB kernel boundary fits without displacing settings or captures.
    queue
        .push(update("/esp0/EFI/cranos/STABLE0.ELF", 128 << 20))
        .unwrap();
    let img_num = queue.number();
    assert_eq!(queue.number_of_small(), 0);
    // Settings still get their full 16 MiB budget alongside a 128 MiB kernel update.
    queue.push(change("/esp0/SOUND.CFG", "50")).unwrap();
    assert_eq!(queue.number_of_small(), 2);
    // A second verified replace cannot exceed the 128 MiB update budget while the first waits.
    assert_eq!(
        queue.push(update("/esp0/EFI/cranos/STABLE0.MET", 88)),
        Err(FULL)
    );
    let first = queue.begin().unwrap();
    assert_eq!(first.kind, ChangeKind::VerifiedReplace);
    assert_eq!(queue.end(Ok(())), Some(first));
    assert_eq!(queue.result(img_num), Some(Ok(())));
    // Consecutive VerifiedReplace entries for the same path are never silently coalesced.
    queue
        .push(update("/esp0/EFI/cranos/SLOTB.MET", 64))
        .unwrap();
    let n1 = queue.number();
    queue
        .push(update("/esp0/EFI/cranos/SLOTB.MET", 64))
        .unwrap();
    let n2 = queue.number();
    assert_ne!(n1, n2);
    assert_eq!(queue.begin().unwrap().path, "/esp0/SOUND.CFG");
    queue.end(Ok(()));
    assert_eq!(queue.begin().unwrap().path, "/esp0/EFI/cranos/SLOTB.MET");
    queue.end(Err("disk read-only"));
    assert_eq!(queue.result(n1), Some(Err("disk read-only")));
    assert_eq!(queue.result(n2), None);
    assert_eq!(queue.begin().unwrap().path, "/esp0/EFI/cranos/SLOTB.MET");
    queue.end(Ok(()));
    assert_eq!(queue.result(n2), Some(Ok(())));
}
