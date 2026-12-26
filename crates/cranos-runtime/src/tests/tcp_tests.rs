use super::*;

#[test]
fn compaction_keeps_in_flight_and_unsent_ranges() {
    let mut queue = Vec::from(*b"abcdefgh");
    let (mut acked, mut sent) = (3, 5);
    assert!(!append_record(
        &mut queue, &mut acked, &mut sent, 8, b"ijkl"
    ));
    assert_eq!((&queue[..], acked, sent), (&b"abcdefgh"[..], 3, 5));
    assert!(append_record(&mut queue, &mut acked, &mut sent, 8, b"ijk"));
    assert_eq!(&queue[acked..sent], b"de");
    assert_eq!(&queue[sent..], b"fghijk");
}
