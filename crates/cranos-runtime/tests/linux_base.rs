use cranos_runtime::linux_base::{BootIdentity, KEY, ready};
use cranos_runtime::vm_snapshot::{
    PlatformSnapshot, SNAPSHOT_COOKIE_VERSION_V2, SnapshotImage, SnapshotManifest,
    SnapshotStoreIndex, SnapshotStoreSlot, VcpuSnapshot, VirtioDevSnapshot, cache_name,
    decode_store_index, encode_store_index,
};

fn identity(kernel: &[u8], initrd: &[u8], tools: &[u8]) -> SnapshotImage {
    let mut boot = BootIdentity::start(kernel.len(), initrd.len(), tools.len());
    for part in [kernel, initrd, tools] {
        boot.add(part);
    }
    boot.finish()
}

#[test]
fn same_linux_for_unrelated_images() {
    let boot = identity(b"kernel", b"initrd", b"tools");
    let mut streamed = BootIdentity::start(6, 6, 5);
    for chunk in b"kernelinitrdtools".chunks(4) {
        streamed.add(chunk);
    }
    assert_eq!(boot, streamed.finish());
    assert!(boot.has_identity());
    assert_ne!(boot, identity(b"kernel", b"initrd", b"tool2"));
    assert_ne!(boot, identity(b"kernel", b"initr2", b"tools"));
    assert_ne!(boot, identity(b"kerne2", b"initrd", b"tools"));
    assert_ne!(boot, identity(b"kerneli", b"nitrd", b"tools"));
    assert_eq!(cache_name(KEY), KEY);
    for image in ["linux", "office", "other"] {
        assert_ne!(format!("base:{image}"), KEY);
        assert_ne!(cache_name(&format!("{image}/editor")), KEY);
    }
    assert!(cranos_runtime::linux_app::parse(b"@linux calc Fake\n").is_err());
}

#[test]
fn reject_an_attached_disk_a_home_or_an_incompatible_guest() {
    let image = identity(b"kernel", b"initrd", b"tools");
    let mut manifest = SnapshotManifest {
        name: KEY.into(),
        mem_mib: 2048,
        tsc_hz: 2_000_000_000,
        vcpus: vec![VcpuSnapshot::default(); 2],
        device: Default::default(),
        chunks: vec![],
        platform: Some(PlatformSnapshot {
            app_key: KEY.into(),
            cookie_gpa: 4096,
            smp_vcpus: vec![Default::default(); 2],
            image,
            ..Default::default()
        }),
    };
    let valid = |m: &SnapshotManifest| ready(m, SNAPSHOT_COOKIE_VERSION_V2);
    assert!(valid(&manifest));
    assert!(manifest.matches_guest(KEY, image, None, 2048, 2));
    assert!(!manifest.matches_guest(KEY, image, None, 2048, 4));
    assert!(!manifest.matches_guest(KEY, image, None, 1024, 2));
    assert!(!manifest.matches_guest(KEY, identity(b"other", b"initrd", b"tools"), None, 2048, 2));
    assert!(!ready(&manifest, 0));
    assert!(!ready(&manifest, 1));
    manifest.platform.as_mut().unwrap().cookie_gpa = 0;
    assert!(!valid(&manifest));
    manifest.platform.as_mut().unwrap().cookie_gpa = 4096;
    manifest.platform.as_mut().unwrap().home_write_seq = 1;
    assert!(!valid(&manifest));
    manifest.platform.as_mut().unwrap().home_write_seq = 0;
    manifest
        .platform
        .as_mut()
        .unwrap()
        .virtio_devs
        .push(VirtioDevSnapshot {
            device_id: 2,
            ..Default::default()
        });
    assert!(!valid(&manifest));
    manifest.platform = None;
    assert!(!valid(&manifest));
}

#[test]
fn common_linux_evicts_oldest_kept_app_when_tight_and_uses_free_space_first() {
    let unit = SnapshotStoreIndex::SLOT_ALIGN;
    let draft = SnapshotStoreSlot {
        app_key: "office/editor".into(),
        offset: unit,
        byte_len: 2 * unit,
        ..Default::default()
    };
    let mut index = SnapshotStoreIndex {
        slots: vec![draft.clone()],
        seq: 1,
        ..Default::default()
    };
    // When free space is insufficient, the base container evicts the kept app rather than failing.
    let mut tight = index.clone();
    assert_eq!(
        tight.make_room(3 * unit, unit, KEY),
        Some((unit, vec!["office/editor".into()]))
    );
    assert!(tight.slots.is_empty());

    // When free space fits both, the kept app stays intact.
    let (offset, gone) = index.make_room(4 * unit, unit, KEY).unwrap();
    assert!(gone.is_empty());
    assert_eq!(offset, 3 * unit);
    index.add(SnapshotStoreSlot {
        app_key: KEY.into(),
        offset,
        byte_len: unit,
        ..Default::default()
    });
    let mut reboot = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert_eq!(reboot, index);
    // Replacing `base:@linux` with a larger copy evicts the kept app instead of failing.
    assert_eq!(
        reboot.clone().make_room(4 * unit, 2 * unit, KEY),
        Some((unit, vec!["office/editor".into()]))
    );
    // Replacing `base:@linux` with the same size reuses its own slot without touching `draft`.
    assert_eq!(
        reboot.make_room(4 * unit, unit, KEY),
        Some((offset, vec![]))
    );
    assert_eq!(reboot.slots, [draft]);
}

#[test]
fn migrate_per_image_bases_and_protect_common_linux_from_kept_apps() {
    let unit = SnapshotStoreIndex::SLOT_ALIGN;
    let slot = |name: &str, position| SnapshotStoreSlot {
        app_key: name.into(),
        offset: position * unit,
        byte_len: unit,
        generation: position,
        ..Default::default()
    };
    let draft = slot("office/editor", 1);
    let old = slot("base:office", 2);
    let mut index = SnapshotStoreIndex {
        slots: vec![draft.clone(), old],
        seq: 1,
        ..Default::default()
    };
    // Retiring legacy per-image `base:office` is enough for a 1-unit `base:@linux` without touching `draft`.
    assert_eq!(
        index.make_room(3 * unit, unit, KEY),
        Some((2 * unit, vec!["base:office".into()]))
    );
    assert_eq!(index.slots, std::slice::from_ref(&draft));
    index.add(slot(KEY, 2));
    // A kept app ("office/notes") evicts the oldest kept app (`draft`), never `base:@linux`.
    assert_eq!(
        index.make_room(3 * unit, unit, "office/notes"),
        Some((unit, vec!["office/editor".into()]))
    );
    assert_eq!(index.slots.len(), 1);
    assert_eq!(index.slots[0].app_key, KEY);
    // Asking for more than the non-base capacity fails rather than evicting `base:@linux`.
    assert_eq!(index.make_room(3 * unit, 2 * unit, "office/notes"), None);
    assert_eq!(index.slots.len(), 1);
    assert_eq!(index.slots[0].app_key, KEY);
}

#[test]
fn one_topology_serves_a_small_program_and_a_six_processor_game() {
    use cranos_runtime::linux_base::affinity;
    assert_eq!(affinity(8, 1), Some(1));
    assert_eq!(affinity(8, 2), Some(3));
    assert_eq!(affinity(8, 6), Some(63));
    assert_eq!(affinity(8, 8), Some(255));
    assert_eq!(affinity(4, 6), None);
    assert_eq!(affinity(8, 0), None);
    assert_eq!(affinity(1, 1), None);
    assert_eq!(affinity(255, 255), None);
}
