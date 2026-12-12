use cranos_runtime::surface::*;
const ID: Binding = Binding {
    instance: 11,
    surface: 8,
};

#[test]
fn only_the_latest_complete_frame_survives() {
    let mut c = Channel::new(ID);
    assert!(c.push(ID, KEY, 30, 1, 42));
    assert_ne!(c.poll(ID), 0);
    let mut buf = vec![0x71; 16];
    assert!(c.publish(ID, 2, 2, &mut buf));
    assert!(!c.publish(ID, 1921, 1, &mut buf));
    assert!(!c.publish(ID, 2, 2, &mut vec![0; 15]));
    assert!(c.publish(ID, 1, 1, &mut vec![0x91; 4]));
    assert!(!c.publish(ID, 1, 1, &mut vec![]));
    let f = c.take().unwrap();
    assert_eq!((f.seq, f.input_ns, f.pixels), (2, Some(42), vec![0x91; 4]));
    assert_eq!(c.rejected, 3);
    assert!(!c.pending());
}

#[test]
fn input_is_bounded_and_old_callbacks_cannot_reach_a_new_surface() {
    let mut c = Channel::new(ID);
    for i in 0..500 {
        c.push(ID, MOTION, i, 7, 0);
    }
    assert_eq!(c.queued(), 1);
    for stale in [Binding { instance: 12, ..ID }, Binding { surface: 9, ..ID }] {
        assert!(!c.push(stale, FOCUS, 0, 0, 0));
        assert_eq!(c.poll(stale), 0);
        assert!(!c.publish(stale, 1, 1, &mut vec![0; 4]));
    }
    assert_eq!(c.poll(ID), (1 << 48) | (499 << 24) | 7);
    for i in 0..150 {
        c.push(ID, KEY, i, 1, 9);
    }
    assert_eq!((c.queued(), c.dropped), (128, 22));
    c.push(ID, FOCUS, 0, 0, 10);
    assert_eq!(c.poll(ID), (FOCUS as u64) << 48);
    assert_eq!(c.poll(ID), 0);
    assert!(c.publish(ID, 1, 1, &mut vec![0; 4]));
    drop(c);
    let next = Channel::new(Binding { surface: 10, ..ID });
    assert!(!next.pending());
}
