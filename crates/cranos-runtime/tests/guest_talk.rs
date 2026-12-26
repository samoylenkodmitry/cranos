use cranos_runtime::guest_talk::Talk;

const MS: u64 = 1_000_000;

#[test]
fn a_guest_looks_at_the_card_only_during_a_conversation() {
    let mut talk = Talk::default();
    assert_eq!(talk.next_look_ns(5 * MS), None, "the guest never sent a packet");
    talk.packet(10 * MS);
    assert_eq!(talk.next_look_ns(12 * MS), Some(13 * MS));
    talk.packet(200 * MS);
    assert_eq!(talk.next_look_ns(449 * MS), Some(450 * MS));
    assert_eq!(talk.next_look_ns(450 * MS), None);
    talk.packet(900 * MS);
    assert_eq!(talk.next_look_ns(900 * MS), Some(901 * MS));
}
