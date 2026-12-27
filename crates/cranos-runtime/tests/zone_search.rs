use std::pin::pin;
use std::task::{Context, Poll, Waker};

use cranos_runtime::storage_service::FsKind;
use cranos_runtime::time_zone::Zone;
use cranos_runtime::zone_search::{Disks, common, needs_service, zones};

struct Fake(Vec<(&'static str, &'static str)>);

impl Disks for Fake {
    async fn link(&self, volume: &str, path: &str) -> Option<String> {
        assert_eq!(volume, "disk0");
        let found = self.0.iter().find(|(link, _)| *link == path)?;
        Some(found.1.into())
    }

    async fn folders(&self, volume: &str) -> Vec<String> {
        assert_eq!(volume, "disk0");
        let mut names: Vec<String> = self
            .0
            .iter()
            .filter_map(|(path, _)| path[1..].split_once('/'))
            .map(|p| p.0.into())
            .collect();
        names.dedup();
        names
    }
}

fn found(kind: FsKind, files: &[(&'static str, &'static str)]) -> Vec<&'static str> {
    let disks = Fake(files.to_vec());
    let mut search = pin!(zones(&disks, "disk0", kind));
    match search
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(zones) => zones.into_iter().map(Zone::name).collect(),
        Poll::Pending => panic!("the fake disk answers at once"),
    }
}

const TOKYO: &str = "../usr/share/zoneinfo/Asia/Tokyo";
const NEW_YORK: &str = "/usr/share/zoneinfo/America/New_York";

#[test]
fn a_system_at_the_root_of_the_volume_gives_its_zone() {
    for kind in [FsKind::Btrfs, FsKind::Xfs, FsKind::F2fs] {
        assert_eq!(
            found(kind, &[("/etc/localtime", TOKYO), ("/home/", "")]),
            ["Asia/Tokyo"]
        );
        assert!(found(kind, &[("/etc/", ""), ("/home/", "")]).is_empty());
    }
}

#[test]
fn a_btrfs_volume_has_its_system_in_a_subvolume() {
    let arch = [
        ("/@/etc/localtime", TOKYO),
        ("/@home/", ""),
        ("/@snapshots/", ""),
    ];
    assert_eq!(found(FsKind::Btrfs, &arch), ["Asia/Tokyo"]);
    // Fedora calls it `root`.
    assert_eq!(
        found(
            FsKind::Btrfs,
            &[("/home/", ""), ("/root/etc/localtime", NEW_YORK)]
        ),
        ["America/New_York"]
    );
    // The folder of the user `root` is no system on the other disks.
    assert!(found(FsKind::Xfs, &[("/root/etc/localtime", NEW_YORK)]).is_empty());
    // The mount of openSUSE shows a snapshot as the root. Only that one runs.
    assert_eq!(
        found(
            FsKind::Btrfs,
            &[("/etc/localtime", TOKYO), ("/old/etc/localtime", NEW_YORK)]
        ),
        ["Asia/Tokyo"]
    );
}

#[test]
fn a_volume_with_many_folders_is_no_system() {
    let names: Vec<&'static str> = (0..65)
        .map(|n| &*format!("/{n}/etc/localtime").leak())
        .collect();
    let files: Vec<_> = names.iter().map(|name| (*name, TOKYO)).collect();
    assert!(found(FsKind::Btrfs, &files).is_empty());
    assert_eq!(found(FsKind::Btrfs, &files[1..]).len(), 64);
}

#[test]
fn systems_with_different_zones_give_none() {
    let zone = |name| Zone::find(name).unwrap();
    let (tokyo, york) = (zone("Asia/Tokyo"), zone("America/New_York"));
    assert_eq!(common(&[]), None);
    assert_eq!(common(&[tokyo]), Some(tokyo));
    assert_eq!(common(&[tokyo, tokyo]), Some(tokyo));
    assert_eq!(common(&[tokyo, tokyo, york]), None);
    let two = [
        ("/@/etc/localtime", TOKYO),
        ("/@old/etc/localtime", NEW_YORK),
    ];
    assert_eq!(
        found(FsKind::Btrfs, &two),
        ["Asia/Tokyo", "America/New_York"]
    );
}

#[test]
fn the_desktop_asks_the_service_only_for_disks_of_linux() {
    let asks: Vec<_> = [
        FsKind::Ext4,
        FsKind::Ntfs,
        FsKind::Btrfs,
        FsKind::Xfs,
        FsKind::Exfat,
        FsKind::Vfat,
        FsKind::F2fs,
    ]
    .into_iter()
    .filter(|kind| needs_service(*kind))
    .collect();
    assert_eq!(asks, [FsKind::Btrfs, FsKind::Xfs, FsKind::F2fs]);
}
