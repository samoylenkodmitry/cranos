use cranos_runtime::disk_space::{DiskSpace, is_full, limit};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{STATUS_EIO, STATUS_ENOSPC, STATUS_EROFS, STATUS_OK};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const SECOND: u64 = 1_000_000_000;

#[test]
fn a_small_disk_has_a_smaller_limit() {
    assert_eq!(limit(500 * GIB), GIB);
    assert_eq!(limit(20 * GIB), GIB);
    assert_eq!(limit(10 * GIB), GIB / 2);
    assert_eq!(limit(0), 0);
}

#[test]
fn a_disk_gives_one_message_until_it_has_space_again() {
    let mut disks = DiskSpace::new();
    let total = 500 * GIB;
    assert!(!disks.is_news("vol0", 3 * GIB, total));
    assert!(!disks.is_news("vol0", GIB, total));
    assert!(disks.is_news("vol0", GIB - 1, total));
    // The space goes up and down at the limit.
    for free in [0, GIB - 1, GIB + 1, 100 * MIB, 2 * GIB, GIB - 1] {
        assert!(!disks.is_news("vol0", free, total), "{free}");
    }
    assert!(!disks.is_news("vol0", 2 * GIB + 1, total));
    assert!(disks.is_news("vol0", 5 * MIB, total));
}

#[test]
fn each_disk_has_its_own_message() {
    let mut disks = DiskSpace::new();
    assert!(disks.is_news("vol0", 0, 100 * GIB));
    assert!(disks.is_news("vol1", 0, 100 * GIB));
    assert!(!disks.is_news("vol0", 0, 100 * GIB) && !disks.is_news("vol1", 0, 100 * GIB));
    // Another disk took the name.
    assert!(disks.is_news("vol1", 0, 50 * GIB));
    assert!(!disks.is_news("vol1", 0, 50 * GIB));
    // The service does not know the size.
    assert!(!disks.is_news("vol2", 0, 0));
}

#[test]
fn a_program_gives_one_message_in_a_minute() {
    let (browser, editor) = (Binding { surface: 1, instance: 1 }, Binding { surface: 2, instance: 1 });
    let mut disks = DiskSpace::new();
    assert!(disks.is_failure_news(browser, 0));
    assert!(disks.is_failure_news(editor, SECOND));
    assert!((1..60).all(|n| !disks.is_failure_news(browser, n * SECOND)));
    assert!(disks.is_failure_news(browser, 60 * SECOND));
    assert!(!disks.is_failure_news(browser, 61 * SECOND));
}

#[test]
fn only_a_full_disk_counts() {
    assert!(is_full(STATUS_ENOSPC) && is_full(-122));
    assert!([STATUS_OK, STATUS_EIO, STATUS_EROFS].iter().all(|&status| !is_full(status)));
}
