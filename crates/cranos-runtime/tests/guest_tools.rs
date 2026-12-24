use cranos_runtime::guest_tools::GuestTools;

const NEW: GuestTools = GuestTools::new(b"new tools");

#[test]
fn the_tools_follow_the_start_disk_at_a_multiple_of_four() {
    for length in 0..9 {
        let disk = vec![7; length];
        let both = NEW.append_to(&disk);
        assert_eq!(&both[..length], &disk[..]);
        let start = both.len() - NEW.len();
        assert_eq!(start % 4, 0);
        assert!(start - length < 4 && both[length..start].iter().all(|byte| *byte == 0));
        assert_eq!(&both[start..], b"new tools");
    }
}
