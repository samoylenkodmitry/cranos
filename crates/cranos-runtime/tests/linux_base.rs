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
fn no_space_for_a_template_keeps_a_saved_draft() {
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
    assert_eq!(index.make_room(3 * unit, unit, KEY), None);
    assert_eq!(index.slots, std::slice::from_ref(&draft));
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
    assert_eq!(reboot.make_room(4 * unit, 2 * unit, KEY), None);
    assert_eq!(reboot, index);
    assert_eq!(
        reboot.make_room(4 * unit, unit, KEY),
        Some((offset, vec![]))
    );
    assert_eq!(reboot.slots, [draft]);
}

#[test]
fn migrate_per_image_bases_without_losing_older_work() {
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
    let before = index.clone();
    assert_eq!(index.make_room(3 * unit, 2 * unit, KEY), None);
    assert_eq!(index, before);
    assert_eq!(
        index.make_room(3 * unit, unit, KEY),
        Some((2 * unit, vec!["base:office".into()]))
    );
    assert_eq!(index.slots, std::slice::from_ref(&draft));
    index.add(slot(KEY, 2));
    assert_eq!(
        index.make_room(3 * unit, unit, "office/notes"),
        Some((2 * unit, vec![KEY.into()]))
    );
    assert_eq!(index.slots, [draft]);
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
