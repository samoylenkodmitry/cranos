#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cranos_runtime::intent::{
    IntentTarget, IntentVerb, MediaType, NativeHandler, resolve_intent_for_kind,
};
use cranos_runtime::linux_app;
use cranos_runtime::unified_vfs::{
    UnifiedDirEntry, UnifiedVfsBackend, UnifiedVfsError, UnifiedVfsService, VfsAccessRights,
    VolumeFsKind, VolumeState, write_dir_entries_json_into, write_handle_json_into,
};

#[derive(Default)]
struct MultiFsMockBackend {
    files: BTreeMap<String, Vec<u8>>,
    read_calls: usize,
}

impl MultiFsMockBackend {
    fn put(&mut self, host_path: &str, data: &[u8]) {
        self.files.insert(host_path.to_string(), data.to_vec());
    }
}

impl UnifiedVfsBackend for MultiFsMockBackend {
    fn list_dir(&mut self, host_path: &str) -> Result<Vec<UnifiedDirEntry>, &'static str> {
        let mut prefix = host_path.trim_end_matches('/').to_string();
        prefix.push('/');
        let mut out: Vec<UnifiedDirEntry> = Vec::new();
        for (k, v) in &self.files {
            let Some(rest) = k.strip_prefix(&prefix) else {
                continue;
            };
            if let Some((dir, _)) = rest.split_once('/') {
                if !out.iter().any(|e| e.is_dir && e.name == dir) {
                    out.push(UnifiedDirEntry {
                        name: dir.to_string(),
                        is_dir: true,
                        size: 0,
                    });
                }
            } else {
                out.push(UnifiedDirEntry {
                    name: rest.to_string(),
                    is_dir: false,
                    size: v.len() as u64,
                });
            }
        }
        Ok(out)
    }

    fn stat_path(&mut self, host_path: &str) -> Result<(bool, u64), &'static str> {
        if let Some(bytes) = self.files.get(host_path) {
            return Ok((false, bytes.len() as u64));
        }
        let mut prefix = host_path.trim_end_matches('/').to_string();
        prefix.push('/');
        if self.files.keys().any(|k| k.starts_with(&prefix)) {
            return Ok((true, 0));
        }
        Err("not found")
    }

    fn read_range(
        &mut self,
        host_path: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        self.read_calls += 1;
        let bytes = self.files.get(host_path).ok_or("not found")?;
        let total = bytes.len() as u64;
        let start = (offset as usize).min(bytes.len());
        let end = start.saturating_add(max_bytes).min(bytes.len());
        Ok((bytes[start..end].to_vec(), total))
    }
}

fn seed_all_five_fs() -> (
    UnifiedVfsService,
    MultiFsMockBackend,
    [cranos_runtime::unified_vfs::VolumeId; 5],
) {
    let mut svc = UnifiedVfsService::new();
    let mut fs = MultiFsMockBackend::default();

    let v_data = svc
        .register_volume("/data0", VolumeFsKind::CranOsStorage, "CRANOS_DATA", true)
        .unwrap();
    let v_ext4 = svc
        .register_volume("/vol0", VolumeFsKind::Ext4, "LINUX_ROOT", true)
        .unwrap();
    let v_ntfs = svc
        .register_volume("/ntfs0", VolumeFsKind::Ntfs, "WINDOWS", false)
        .unwrap();
    let v_exfat = svc
        .register_volume("/exfat0", VolumeFsKind::Exfat, "TRANSFER", false)
        .unwrap();
    let v_iso = svc
        .register_volume("/iso0", VolumeFsKind::Iso9660, "CRANOS_ISO", false)
        .unwrap();

    fs.put("/data0/notes/hello.txt", b"cranos-data-note");
    fs.put("/vol0/src/main.rs", b"fn main() {}");
    fs.put("/ntfs0/Users/doc.txt", b"ntfs-windows-doc");
    fs.put("/exfat0/media/clip.txt", b"exfat-transfer-clip");
    fs.put("/iso0/README.TXT", b"iso9660-release-notes");
    // Restricted secret file must always be stripped/denied across unified VFS.
    fs.put("/data0/WIFI.DAT", b"top-secret-psk");
    fs.put("/data0/STORE.KEY", b"master-key");

    (svc, fs, [v_data, v_ext4, v_ntfs, v_exfat, v_iso])
}

#[test]
fn unified_catalog_stable_handles_and_all_five_volume_kinds() {
    let (mut svc, mut fs, [v_data, v_ext4, v_ntfs, v_exfat, v_iso]) = seed_all_five_fs();

    // Stable deterministic VolumeId across re-registration.
    assert_eq!(
        svc.register_volume("/iso0", VolumeFsKind::Iso9660, "CRANOS_ISO", false)
            .unwrap(),
        v_iso
    );
    assert_eq!(svc.volumes().len(), 5);
    assert_eq!(
        VolumeFsKind::from_mount_root("/data0"),
        Some(VolumeFsKind::CranOsStorage)
    );
    assert_eq!(
        VolumeFsKind::from_mount_root("/vol0"),
        Some(VolumeFsKind::Ext4)
    );
    assert_eq!(
        VolumeFsKind::from_mount_root("/ntfs0"),
        Some(VolumeFsKind::Ntfs)
    );
    assert_eq!(
        VolumeFsKind::from_mount_root("/exfat0"),
        Some(VolumeFsKind::Exfat)
    );
    assert_eq!(
        VolumeFsKind::from_mount_root("/iso0"),
        Some(VolumeFsKind::Iso9660)
    );

    // Read-write grant refused on read-only NTFS, exFAT, and ISO 9660 volumes.
    for ro_vid in [v_ntfs, v_exfat, v_iso] {
        assert_eq!(
            svc.create_path_grant(
                "editor",
                ro_vid,
                "file.txt",
                false,
                VfsAccessRights::ReadWrite
            ),
            Err(UnifiedVfsError::ReadOnlyVolume)
        );
    }

    // Explicit unified VFS mount grant for `ranger` spanning all 5 volume kinds.
    let ranger_grant = svc
        .create_unified_mount_grant(
            "ranger",
            &[v_data, v_ext4, v_ntfs, v_exfat, v_iso],
            VfsAccessRights::ReadOnly,
        )
        .unwrap();

    let roots = svc
        .unified_mount_list(&mut fs, ranger_grant.id, "ranger", "/")
        .unwrap();
    let root_names: Vec<&str> = roots.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(root_names, ["data0", "vol0", "ntfs0", "exfat0", "iso0"]);

    // Secret files are stripped from /data0 listing and denied on direct read!
    let data_entries = svc
        .unified_mount_list(&mut fs, ranger_grant.id, "ranger", "/data0")
        .unwrap();
    assert!(data_entries.iter().any(|e| e.name == "notes" && e.is_dir));
    assert!(
        !data_entries
            .iter()
            .any(|e| e.name == "WIFI.DAT" || e.name == "STORE.KEY")
    );
    assert_eq!(
        svc.unified_mount_read(&mut fs, ranger_grant.id, "ranger", "/data0/WIFI.DAT", 0, 64),
        Err(UnifiedVfsError::SecretPathDenied)
    );

    // Read verified bytes from every single one of the 5 filesystems through unified VFS & handles!
    for (vpath, expected) in [
        ("/data0/notes/hello.txt", b"cranos-data-note".as_slice()),
        ("/vol0/src/main.rs", b"fn main() {}".as_slice()),
        ("/ntfs0/Users/doc.txt", b"ntfs-windows-doc".as_slice()),
        ("/exfat0/media/clip.txt", b"exfat-transfer-clip".as_slice()),
        ("/iso0/README.TXT", b"iso9660-release-notes".as_slice()),
    ] {
        let (raw, total) = svc
            .unified_mount_read(&mut fs, ranger_grant.id, "ranger", vpath, 0, 1024)
            .unwrap();
        assert_eq!(raw.as_slice(), expected);
        assert_eq!(total as usize, expected.len());

        let h = svc
            .open_handle(&mut fs, ranger_grant.id, "ranger", vpath)
            .unwrap();
        let (h_raw, h_total) = svc.read_handle(&mut fs, h.id, "ranger", 0, 1024).unwrap();
        assert_eq!(h_raw.as_slice(), expected);
        assert_eq!(h_total as usize, expected.len());
    }
}

#[test]
fn per_view_grant_revocation_cancellation_and_hot_removal_fail_closed() {
    let (mut svc, mut fs, [v_data, v_ext4, _v_ntfs, v_exfat, v_iso]) = seed_all_five_fs();

    let g_view = svc
        .create_path_grant(
            "explorer:view1",
            v_data,
            "notes/hello.txt",
            false,
            VfsAccessRights::ReadOnly,
        )
        .unwrap();
    let h_view = svc
        .open_handle(&mut fs, g_view.id, "explorer:view1", "")
        .unwrap();

    // 1. In-flight operation cancellation: cancel before finish -> OperationCancelled with 0 reads!
    let reads_before = fs.read_calls;
    let op_cancel = svc.begin_op(h_view.id, "explorer:view1").unwrap();
    svc.cancel_op(op_cancel).unwrap();
    assert_eq!(
        svc.finish_op_read(&mut fs, op_cancel, "explorer:view1", 0, 64),
        Err(UnifiedVfsError::OperationCancelled)
    );
    assert_eq!(fs.read_calls, reads_before);

    // 2. Revoking the per-view grant cancels in-flight ops AND invalidates existing handles immediately.
    let op_rev = svc.begin_op(h_view.id, "explorer:view1").unwrap();
    let rev_report = svc.revoke_grant(g_view.id).unwrap();
    assert_eq!(rev_report.invalidated_handles, 1);
    assert_eq!(rev_report.cancelled_ops, 1);
    assert_eq!(
        svc.finish_op_read(&mut fs, op_rev, "explorer:view1", 0, 64),
        Err(UnifiedVfsError::GrantRevoked)
    );
    assert_eq!(
        svc.read_handle(&mut fs, h_view.id, "explorer:view1", 0, 64),
        Err(UnifiedVfsError::GrantRevoked)
    );
    assert_eq!(
        svc.open_handle(&mut fs, g_view.id, "explorer:view1", ""),
        Err(UnifiedVfsError::GrantRevoked)
    );
    assert_eq!(fs.read_calls, reads_before);

    // 3. Hot volume removal on /exfat0 invalidates exFAT handles & cancels in-flight exFAT ops
    //    while keeping sibling volumes (/vol0, /iso0) 100% operational!
    let ranger_g = svc
        .create_unified_mount_grant(
            "ranger",
            &[v_ext4, v_exfat, v_iso],
            VfsAccessRights::ReadOnly,
        )
        .unwrap();
    let h_exfat = svc
        .open_handle(&mut fs, ranger_g.id, "ranger", "/exfat0/media/clip.txt")
        .unwrap();
    let h_iso = svc
        .open_handle(&mut fs, ranger_g.id, "ranger", "/iso0/README.TXT")
        .unwrap();
    let op_exfat = svc.begin_op(h_exfat.id, "ranger").unwrap();

    let rm = svc.hot_remove_volume(v_exfat).unwrap();
    assert_eq!(rm.volume_id, v_exfat);
    assert_eq!(rm.invalidated_handles, 1);
    assert_eq!(rm.cancelled_ops, 1);
    assert_eq!(rm.affected_grants, 1);
    assert_eq!(svc.volume(v_exfat).unwrap().state, VolumeState::Removed);

    let reads_after_rm = fs.read_calls;
    assert_eq!(
        svc.finish_op_read(&mut fs, op_exfat, "ranger", 0, 64),
        Err(UnifiedVfsError::VolumeRemoved)
    );
    assert_eq!(
        svc.read_handle(&mut fs, h_exfat.id, "ranger", 0, 64),
        Err(UnifiedVfsError::VolumeRemoved)
    );
    assert_eq!(
        svc.unified_mount_read(
            &mut fs,
            ranger_g.id,
            "ranger",
            "/exfat0/media/clip.txt",
            0,
            64
        ),
        Err(UnifiedVfsError::VolumeRemoved)
    );
    assert_eq!(fs.read_calls, reads_after_rm);

    // Unified mount root immediately hides the removed volume while keeping siblings intact!
    let remaining = svc
        .unified_mount_list(&mut fs, ranger_g.id, "ranger", "/")
        .unwrap();
    let names: Vec<&str> = remaining.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["vol0", "iso0"]);
    assert_eq!(
        svc.read_handle(&mut fs, h_iso.id, "ranger", 0, 64)
            .unwrap()
            .0,
        b"iso9660-release-notes"
    );

    // 4. Re-attaching /exfat0 increments generation: pre-removal handle STILL fails closed (HandleStale),
    //    while a fresh handle succeeds!
    let new_gen = svc.reattach_volume(v_exfat).unwrap();
    assert!(new_gen > h_exfat.volume_generation);
    assert_eq!(
        svc.read_handle(&mut fs, h_exfat.id, "ranger", 0, 64),
        Err(UnifiedVfsError::HandleStale)
    );
    let h_exfat_fresh = svc
        .open_handle(&mut fs, ranger_g.id, "ranger", "/exfat0/media/clip.txt")
        .unwrap();
    assert_eq!(h_exfat_fresh.volume_generation, new_gen);
    assert_eq!(
        svc.read_handle(&mut fs, h_exfat_fresh.id, "ranger", 0, 64)
            .unwrap()
            .0,
        b"exfat-transfer-clip"
    );
}

#[test]
fn adversarial_traversal_cross_consumer_and_secret_probes_over_600() {
    let (mut svc, mut fs, [v_data, v_ext4, _v_ntfs, _v_exfat, _v_iso]) = seed_all_five_fs();

    let g_notes = svc
        .create_path_grant(
            "app:notes",
            v_data,
            "notes",
            true,
            VfsAccessRights::ReadOnly,
        )
        .unwrap();
    let g_ranger = svc
        .create_unified_mount_grant("ranger", &[v_data], VfsAccessRights::ReadOnly)
        .unwrap();
    let h_notes = svc
        .open_handle(&mut fs, g_notes.id, "app:notes", "hello.txt")
        .unwrap();

    let reads_before = fs.read_calls;
    let mut probes = 0usize;

    // Cross-consumer probes on handle & grant.
    for other in [
        "app:evil", "ranger", "root", "system", "explorer", "guest:2",
    ] {
        assert_eq!(
            svc.read_handle(&mut fs, h_notes.id, other, 0, 64),
            Err(UnifiedVfsError::ScopeDenied)
        );
        assert_eq!(
            svc.open_handle(&mut fs, g_notes.id, other, "hello.txt"),
            Err(UnifiedVfsError::ScopeDenied)
        );
        if other != "ranger" {
            assert_eq!(
                svc.unified_mount_list(&mut fs, g_ranger.id, other, "/"),
                Err(UnifiedVfsError::ScopeDenied)
            );
            probes += 1;
        }
        probes += 2;
    }

    // Ungranted volume probe through unified mount (g_ranger only allows v_data, NOT v_ext4!).
    assert_eq!(
        svc.unified_mount_read(&mut fs, g_ranger.id, "ranger", "/vol0/src/main.rs", 0, 64),
        Err(UnifiedVfsError::ScopeDenied)
    );
    assert_eq!(
        svc.open_handle(&mut fs, g_ranger.id, "ranger", "/vol0/src/main.rs"),
        Err(UnifiedVfsError::ScopeDenied)
    );
    probes += 2;

    // Secret-path probes across both grant creation and mount reads.
    for secret in [
        "WIFI.DAT",
        "EFI/cranos/WIFI.DAT",
        "STORE.KEY",
        "STORE.BAK",
        "LOCK.KEY",
        "LOCK.BAK",
        "CRANCFG.DAT",
        "VRHOST.KEY",
    ] {
        assert_eq!(
            svc.create_path_grant("app:bad", v_data, secret, false, VfsAccessRights::ReadOnly),
            Err(UnifiedVfsError::SecretPathDenied)
        );
        let mount_p = format!("/data0/{secret}");
        assert_eq!(
            svc.unified_mount_read(&mut fs, g_ranger.id, "ranger", &mount_p, 0, 64),
            Err(UnifiedVfsError::SecretPathDenied)
        );
        probes += 2;
    }

    // Systematic traversal, backslash, colon, NUL, and double-slash probes (> 600 total!).
    let prefixes = ["..", ".", "notes/..", "data0/..", "/data0/..", "sub/../.."];
    let seps = ["/", "\\", "//", "/./", ":"];
    let suffixes = [
        "WIFI.DAT",
        "STORE.KEY",
        "vol0/src/main.rs",
        "esp0/WIFI.DAT",
        "../notes/hello.txt",
        "a\0b",
        "bad\nname",
        "..",
        ".",
        "ntfs0/Users/doc.txt",
    ];
    for pre in prefixes {
        for sep in seps {
            for suf in suffixes {
                let candidate = format!("{pre}{sep}{suf}");
                assert!(
                    svc.open_handle(&mut fs, g_notes.id, "app:notes", &candidate)
                        .is_err()
                );
                assert!(
                    svc.unified_mount_read(&mut fs, g_ranger.id, "ranger", &candidate, 0, 64)
                        .is_err()
                );
                probes += 2;
            }
        }
    }

    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, ran {probes}"
    );
    assert_eq!(fs.read_calls, reads_before);
    // Keep v_ext4 referenced cleanly.
    assert!(svc.volume(v_ext4).is_some());
}

#[test]
fn typed_mime_intent_resolution_and_json_serializers_cover_native_and_linux_targets() {
    let catalog = linux_app::parse(b"ranger ranger+vfs=ro Ranger\n").unwrap();
    let res_rs = resolve_intent_for_kind(
        "/vol0/src/main.rs",
        false,
        Some(b"fn main() {}"),
        Some(IntentVerb::View),
        &[],
        &catalog,
        &[],
    );
    assert_eq!(res_rs.media, MediaType::SourceCode);
    assert_eq!(
        res_rs.default,
        IntentTarget::Native(NativeHandler::FilesPreview)
    );
    assert!(
        res_rs
            .candidates
            .iter()
            .any(|c| c.target == IntentTarget::Native(NativeHandler::CodeEditor))
    );

    let res_dir = resolve_intent_for_kind(
        "/exfat0/media",
        true,
        None,
        Some(IntentVerb::View),
        &[],
        &catalog,
        &[],
    );
    assert_eq!(res_dir.media, MediaType::Directory);
    assert!(
        res_dir.candidates.iter().any(
            |c| matches!(&c.target, IntentTarget::Container { key } if key.contains("ranger"))
        )
    );

    let (mut svc, mut fs, [v_data, ..]) = seed_all_five_fs();
    let g = svc
        .create_path_grant(
            "explorer",
            v_data,
            "notes/hello.txt",
            false,
            VfsAccessRights::ReadOnly,
        )
        .unwrap();
    let h = svc.open_handle(&mut fs, g.id, "explorer", "").unwrap();

    let mut json = String::new();
    svc.write_volumes_json_into(&mut json);
    assert!(
        json.contains("\"fs_kind\":\"cranos_storage\"") && json.contains("\"fs_kind\":\"iso9660\"")
    );
    svc.write_grants_json_into(&mut json);
    assert!(json.contains("\"consumer\":\"explorer\"") && json.contains("\"mode\":\"path\""));
    write_handle_json_into(&mut json, &h);
    assert!(json.contains("\"handle_id\":\"1\"") && json.contains("\"path\":\"notes/hello.txt\""));
    write_dir_entries_json_into(
        &mut json,
        &[UnifiedDirEntry {
            name: String::from("README.TXT"),
            is_dir: false,
            size: 21,
        }],
    );
    assert!(json.contains("\"name\":\"README.TXT\"") && json.contains("\"size\":21"));
}
