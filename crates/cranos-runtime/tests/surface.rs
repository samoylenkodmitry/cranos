use cranos_runtime::surface::*;
const ID: Binding = Binding {
    instance: 11,
    surface: 8,
};

#[test]
fn only_the_latest_complete_frame_survives() {
    let mut c = Channel::new(ID);
    assert!(c.push(ID, KEY, 30, 1, 42));
    assert_ne!(c.poll(ID, 45), 0);
    let mut buf = vec![0x71; 16];
    assert!(c.publish(ID, 2, 2, &mut buf, 80));
    assert!(!c.publish(ID, MAX_SURFACE_W + 1, 1, &mut buf, 80));
    assert!(!c.publish(ID, 2, 2, &mut vec![0; 15], 80));
    assert!(c.publish(ID, 1, 1, &mut vec![0x91; 4], 80));
    assert!(!c.publish(ID, 1, 1, &mut vec![], 80));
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
        assert_eq!(c.poll(stale, 45), 0);
        assert!(!c.publish(stale, 1, 1, &mut vec![0; 4], 80));
    }
    assert_eq!(c.poll(ID, 45), (1 << 48) | (499 << 24) | 7);
    for i in 0..INPUT_LIMIT + 22 {
        c.push(ID, KEY, i as u32, 1, 9);
    }
    assert_eq!((c.queued(), c.dropped), (INPUT_LIMIT, 22));
    c.push(ID, FOCUS, 0, 0, 10);
    assert_eq!(c.poll(ID, 45), (FOCUS as u64) << 48);
    assert_eq!(c.poll(ID, 45), 0);
    assert!(c.publish(ID, 1, 1, &mut vec![0; 4], 80));
    drop(c);
    let next = Channel::new(Binding { surface: 10, ..ID });
    assert!(!next.pending());
}

fn probe() -> (Channel, [u64; 3]) {
    let mut c = Channel::new(ID);
    c.push(ID, KEY, 42, 1, 10);
    c.poll(ID, 30);
    c.push(ID, KEY, 42, 0, 40);
    c.poll(ID, 60);
    (c, [(1 << 32) | 5, (11 << 32) | 15, (16 << 32) | 19])
}

#[test]
fn response_is_the_marked_frame_even_after_an_earlier_animation() {
    let (mut c, words) = probe();
    c.publish(ID, 1, 1, &mut vec![0; 4], 1000);
    c.presented(1, 2000);
    assert!(c.frame_timing().is_none());
    assert!(c.mark(ID, words, 21_000));
    assert!(!c.mark(ID, words, 21_100));
    c.publish(ID, 1, 1, &mut vec![0; 4], 22_000);
    c.presented(1, 22_100);
    assert!(c.frame_timing().is_none());
    c.presented(2, 23_000);
    c.presented(2, 24_000);
    let t = c.frame_timing().unwrap();
    assert_eq!(t.stages_us, [5, 11, 15, 16, 19]);
    assert_eq!((t.event, t.frame, t.queued, t.delivered), (1, 2, 10, 30));
    assert_eq!((t.marked, t.published, t.presented), (21_000, 22_000, 23_000));
    c.push(ID, FOCUS, 0, 0, 30_000);
    assert!(c.frame_timing().is_none());
}

#[test]
fn invalid_or_dropped_response_cannot_mark_the_next_frame() {
    for reject in [false, true] {
        let (mut c, words) = probe();
        assert!(!c.mark(Binding { surface: 4, ..ID }, words, 21_000));
        assert!(!c.mark(ID, [words[0], 0, words[2]], 21_000));
        assert!(!c.mark(ID, [words[0], words[1], u64::MAX], 21_000));
        assert!(c.mark(ID, words, 21_000));
        let mut pixels = vec![0; if reject { 3 } else { 4 }];
        assert_eq!(c.publish(ID, 1, 1, &mut pixels, 22_000), !reject);
        c.publish(ID, 1, 1, &mut vec![0; 4], 23_000);
        c.presented(c.frames, 24_000);
        assert!(c.frame_timing().is_none());
    }
    let (mut c, words) = probe();
    c.push(ID, KEY, 42, 1, 200);
    c.poll(ID, 300);
    assert!(!c.mark(ID, words, 21_000));
}

#[test]
fn surface_accepts_frames_up_to_shared_4k_limit() {
    let mut c = Channel::new(ID);
    let mut wide = vec![0x42; MAX_SURFACE_W as usize * 4];
    assert!(c.publish(ID, MAX_SURFACE_W, 1, &mut wide, 10));
    let mut tall = vec![0x43; MAX_SURFACE_H as usize * 4];
    assert!(c.publish(ID, 1, MAX_SURFACE_H, &mut tall, 20));
    let mut over_w = vec![0; (MAX_SURFACE_W as usize + 1) * 4];
    assert!(!c.publish(ID, MAX_SURFACE_W + 1, 1, &mut over_w, 30));
    let mut over_h = vec![0; (MAX_SURFACE_H as usize + 1) * 4];
    assert!(!c.publish(ID, 1, MAX_SURFACE_H + 1, &mut over_h, 40));
    assert!(!c.publish(ID, 0, 1, &mut vec![], 50));
    assert_eq!(c.rejected, 3);
}
