#[path = "../../cranos-kernel/src/xhci/trb.rs"]
mod trb;
use trb::Trb;

#[test]
fn a_completion_between_reads_cannot_mix_two_events() {
    // The first pass starts with an empty slot. The second reuses it after wrap.
    for cycle in [true, false] {
        let control = (32 << 10) | (3 << 16) | (2 << 24) | u32::from(cycle);
        let old = if cycle {
            [0; 4]
        } else {
            [0x1000, 0, 1 << 24, control | 1]
        };
        let new = [0x1234_5010, 0x0000_0002, (13 << 24) | 44, control];
        // The controller can publish at any boundary between CPU reads.
        for publish_after in 0..=4 {
            let mut reads = 0;
            let event = Trb::read_event(cycle, |word| {
                let slot = if reads < publish_after { old } else { new };
                reads += 1;
                slot[word]
            });
            let event = if publish_after == 0 {
                event.expect("a ready event must be consumed")
            } else {
                assert!(
                    event.is_none(),
                    "consumed a partial event after {publish_after} reads"
                );
                assert_eq!(reads, 1, "the controller still owns the payload");
                Trb::read_event(cycle, |word| new[word]).expect("completion lost on the next poll")
            };
            assert_eq!(event.param, 0x0000_0002_1234_5010);
            assert_eq!(event.status, (13 << 24) | 44);
            assert_eq!(event.control, control);
        }
    }
}
