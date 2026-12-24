use cranos_runtime::guest_tools::GuestTools;
use cranos_runtime::vm_snapshot::{GuestSystem, SnapshotImage};

const NONE: GuestTools = GuestTools::new(b"");
const OLD: GuestTools = GuestTools::new(b"old tools");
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

#[test]
fn a_template_belongs_to_one_image_and_to_the_parts_of_one_cranos() {
    let image = SnapshotImage { size: 4096, superblock_sha256: [3; 32] };
    let other = SnapshotImage { size: 4096, superblock_sha256: [4; 32] };
    let system = |tools, kernel| GuestSystem { tools, kernel };
    let template = image.with_system(&system(&NEW, "one"));
    assert_eq!(template, image.with_system(&system(&NEW, "one")));
    assert_ne!(template, image.with_system(&system(&OLD, "one")));
    assert_ne!(template, image.with_system(&system(&NEW, "two")));
    assert_ne!(template, other.with_system(&system(&NEW, "one")));
    // The kept memory of a program has the identity of the image alone.
    assert_ne!(template, image);
    assert_eq!(template.size, image.size);
    // A template from before the own Linux kernel fits only to a CranOS without one.
    assert_ne!(template, image.with_system(&system(&NEW, "")));
    assert_ne!(image.with_system(&system(&NONE, "one")), image);
    assert_eq!(image.with_system(&system(&NONE, "")), image);
    // An image without an identity gets none from the parts.
    assert!(!SnapshotImage::default().with_system(&system(&NEW, "one")).has_identity());
}
