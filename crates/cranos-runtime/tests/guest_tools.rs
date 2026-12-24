use cranos_runtime::guest_tools::GuestTools;
use cranos_runtime::vm_snapshot::SnapshotImage;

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
fn a_template_belongs_to_one_image_and_one_set_of_tools() {
    let image = SnapshotImage { size: 4096, superblock_sha256: [3; 32] };
    let other = SnapshotImage { size: 4096, superblock_sha256: [4; 32] };
    let template = image.with_tools(&NEW);
    assert_eq!(template, image.with_tools(&NEW));
    assert_ne!(template, image.with_tools(&OLD));
    assert_ne!(template, other.with_tools(&NEW));
    // The kept memory of a program has the identity of the image alone.
    assert_ne!(template, image);
    assert_eq!(template.size, image.size);
    // A kernel without tools finds the templates of an older kernel.
    assert_eq!(image.with_tools(&NONE), image);
    // An image without an identity gets none from the tools.
    assert!(!SnapshotImage::default().with_tools(&NEW).has_identity());
}
