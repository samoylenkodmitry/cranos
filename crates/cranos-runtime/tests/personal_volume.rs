use std::collections::BTreeMap;

use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::personal_volume::{
    DEFAULT_NAMESPACE_MAX_FILES, DEFAULT_NAMESPACE_QUOTA_BYTES, DEFAULT_VOLUME_QUOTA_BYTES,
    NamespaceHandle, PersonalVolumeBackend, PersonalVolumeError, PersonalVolumeStore,
    QUOTA_BACKUP_REL, QUOTA_MANIFEST_REL, is_separate_personal_root, select_personal_volume,
    validate_namespace_name, validate_relative_path, write_namespace_list_json_into,
    write_unavailable_status_json_into,
};
use sha2::{Digest, Sha256};

#[derive(Default)]
struct MemPersonalBackend {
    files: BTreeMap<String, Vec<u8>>,
    dirs: Vec<String>,
    free_bytes: u64,
    write_calls: usize,
    fail_next_write: bool,
    simulate_fat32_upper_83: bool,
}

impl MemPersonalBackend {
    fn new(free_bytes: u64) -> Self {
        Self {
            files: BTreeMap::new(),
            dirs: Vec::new(),
            free_bytes,
            write_calls: 0,
            fail_next_write: false,
            simulate_fat32_upper_83: false,
        }
    }

    fn key_for(&self, abs_path: &str) -> String {
        abs_path.to_ascii_lowercase()
    }

    fn stored_bytes(&self, abs_path: &str) -> Option<&[u8]> {
        self.files.get(&self.key_for(abs_path)).map(Vec::as_slice)
    }

    fn corrupt_raw(&mut self, abs_path: &str, data: Vec<u8>) {
        self.files.insert(self.key_for(abs_path), data);
    }
}

impl PersonalVolumeBackend for MemPersonalBackend {
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str> {
        let lower = abs_path.to_ascii_lowercase();
        if !self.dirs.contains(&lower) {
            self.dirs.push(lower);
        }
        Ok(())
    }

    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str> {
        self.write_calls += 1;
        if self.fail_next_write {
            self.fail_next_write = false;
            return Err("injected NVMe write failure");
        }
        let key = self.key_for(abs_path);
        let old_len = self.files.get(&key).map_or(0u64, |v| v.len() as u64);
        let new_len = data.len() as u64;
        if new_len > old_len {
            let delta = new_len - old_len;
            if self.free_bytes < delta {
                return Err("disk full");
            }
            self.free_bytes -= delta;
        } else {
            self.free_bytes = self.free_bytes.saturating_add(old_len - new_len);
        }
        self.files.insert(key, data.to_vec());
        Ok(())
    }

    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        let key = self.key_for(abs_path);
        let bytes = self.files.get(&key).ok_or("not found")?;
        if bytes.len() > max_bytes {
            return Err("file exceeds limit");
        }
        Ok(bytes.clone())
    }

    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str> {
        let key = self.key_for(abs_path);
        if let Some(old) = self.files.remove(&key) {
            self.free_bytes = self.free_bytes.saturating_add(old.len() as u64);
        }
        Ok(())
    }

    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str> {
        let mut prefix = abs_path.to_ascii_lowercase();
        if !prefix.ends_with('/') {
            prefix.push('/');
        }
        let mut out: Vec<(String, bool, u32)> = Vec::new();
        for (k, v) in &self.files {
            let Some(rest) = k.strip_prefix(&prefix) else {
                continue;
            };
            if let Some((dir_name, _)) = rest.split_once('/') {
                let shown = if self.simulate_fat32_upper_83 {
                    dir_name.to_ascii_uppercase()
                } else {
                    dir_name.to_string()
                };
                if !out
                    .iter()
                    .any(|(n, d, _)| *d && n.eq_ignore_ascii_case(&shown))
                {
                    out.push((shown, true, 0));
                }
            } else {
                let shown = if self.simulate_fat32_upper_83 {
                    rest.to_ascii_uppercase()
                } else {
                    rest.to_string()
                };
                out.push((shown, false, v.len() as u32));
            }
        }
        for d in &self.dirs {
            let Some(rest) = d.strip_prefix(&prefix) else {
                continue;
            };
            let dir_name = rest.split('/').next().unwrap_or("");
            if !dir_name.is_empty()
                && !out
                    .iter()
                    .any(|(n, is_d, _)| *is_d && n.eq_ignore_ascii_case(dir_name))
            {
                let shown = if self.simulate_fat32_upper_83 {
                    dir_name.to_ascii_uppercase()
                } else {
                    dir_name.to_string()
                };
                out.push((shown, true, 0));
            }
        }
        Ok(out)
    }

    fn volume_free_bytes(&mut self) -> Result<u64, &'static str> {
        Ok(self.free_bytes)
    }
}

fn sha256_hex(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[test]
fn separate_volume_selection_never_uses_boot_esp() {
    let esp_only = [WritableVolumeInfo {
        mount: String::from("/esp0"),
        label: String::from("CRANOS"),
        disk_idx: 0,
        part_num: 1,
        free_bytes: 512 * 1024 * 1024,
        total_bytes: 1024 * 1024 * 1024,
        is_esp: true,
    }];
    assert!(select_personal_volume(&esp_only).is_none());

    for bad_root in [
        "/esp",
        "/esp0",
        "/efi",
        "/ram",
        "/vol0",
        "/ntfs0",
        "/data0/../esp0",
        "data0",
        "",
        "/data0 ",
    ] {
        assert!(!is_separate_personal_root(bad_root), "accepted {bad_root}");
        assert!(matches!(
            PersonalVolumeStore::new(bad_root, DEFAULT_VOLUME_QUOTA_BYTES, 0, 1),
            Err(PersonalVolumeError::NoSeparatePersonalVolume)
        ));
    }

    let mixed = [
        esp_only[0].clone(),
        WritableVolumeInfo {
            mount: String::from("/data0"),
            label: String::from("EXTRA"),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 64 * 1024 * 1024,
            total_bytes: 128 * 1024 * 1024,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: String::from("/data1"),
            label: String::from("CRANOS_PERSONAL"),
            disk_idx: 2,
            part_num: 1,
            free_bytes: 32 * 1024 * 1024,
            total_bytes: 64 * 1024 * 1024,
            is_esp: false,
        },
    ];
    let picked = select_personal_volume(&mixed).expect("select dedicated personal volume");
    assert_eq!(picked.mount, "/data1");
    assert!(!picked.is_esp);

    // FAT32 11-byte truncated label CRANOS_PERS also ranks above generic CRANOS_DATA.
    let fat32_truncated = [
        WritableVolumeInfo {
            mount: String::from("/data0"),
            label: String::from("CRANOS_DATA"),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 128 * 1024 * 1024,
            total_bytes: 256 * 1024 * 1024,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: String::from("/data1"),
            label: String::from("CRANOS_PERS"),
            disk_idx: 2,
            part_num: 1,
            free_bytes: 32 * 1024 * 1024,
            total_bytes: 64 * 1024 * 1024,
            is_esp: false,
        },
    ];
    let picked2 = select_personal_volume(&fat32_truncated).expect("select FAT32 CRANOS_PERS");
    assert_eq!(picked2.mount, "/data1");
}

#[test]
fn strict_private_namespace_isolation_and_adversarial_probes() {
    let mut disk = MemPersonalBackend::new(64 * 1024 * 1024);
    let mut store = PersonalVolumeStore::new("/data0", 1024 * 1024, 4096, 42).unwrap();

    let h_notes = store
        .open_or_create_namespace(&mut disk, "notes", Some(65536), Some(16))
        .unwrap();
    let h_fin = store
        .open_or_create_namespace(&mut disk, "finance", Some(65536), Some(16))
        .unwrap();

    let secret_fin = b"salary=999999\naccount=private\n";
    let secret_notes = b"my private diary entry\n";
    store
        .write_file(&mut disk, &h_fin, "finance", "budget.csv", secret_fin)
        .unwrap();
    store
        .write_file(&mut disk, &h_notes, "notes", "diary.txt", secret_notes)
        .unwrap();

    // Verify no files landed on /esp*
    assert!(disk.files.keys().all(|k| k.starts_with("/data0/personal/")));

    let writes_before_probes = disk.write_calls;

    // Cross-namespace access probes using notes' handle against finance (read/write/list/delete/rename).
    assert_eq!(
        store.read_file(&mut disk, &h_notes, "finance", "budget.csv"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    assert_eq!(
        store.write_file(&mut disk, &h_notes, "finance", "budget.csv", b"pwned"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    assert_eq!(
        store.list_files(&h_notes, "finance"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    assert_eq!(
        store.delete_file(&mut disk, &h_notes, "finance", "budget.csv"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    assert_eq!(
        store.rename_file(&mut disk, &h_notes, "finance", "budget.csv", "stolen.csv"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );

    // Forged handle tokens, mismatched volume roots, and revoked generations must all fail closed.
    let mut probes = 5usize;
    for delta in 1u64..=120 {
        let forged = NamespaceHandle {
            volume_root: h_fin.volume_root.clone(),
            namespace: h_fin.namespace.clone(),
            token: h_fin.token.wrapping_add(delta),
            generation: h_fin.generation,
        };
        assert_eq!(
            store.read_file(&mut disk, &forged, "finance", "budget.csv"),
            Err(PersonalVolumeError::CrossNamespaceDenied)
        );
        probes += 1;
    }
    let wrong_vol = NamespaceHandle {
        volume_root: String::from("/data1"),
        ..h_fin.clone()
    };
    assert_eq!(
        store.read_file(&mut disk, &wrong_vol, "finance", "budget.csv"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    probes += 1;

    // Adversarial path-traversal, mount-escape, hidden-file, and malformed-path probes.
    let bad_paths = [
        "",
        "/",
        ".",
        "..",
        "../finance/budget.csv",
        "sub/../../finance/budget.csv",
        "/data0/Personal/ns/finance/budget.csv",
        "/esp/EFI/cranos/CRANCFG.DAT",
        "/esp0/CRANOS.DAT",
        "a\\..\\finance\\budget.csv",
        "C:budget.csv",
        "~/secret.txt",
        ".hidden",
        "sub/.hidden",
        "trailing.",
        "a//b.txt",
        "a/b/",
        "a\0b.txt",
        "bad\nline.txt",
        "wild*.txt",
        "a/b/c/d/e/f/g/h/i.txt",
        " leading_space.txt",
        "trailing_space.txt ",
    ];
    for p in bad_paths {
        assert_eq!(
            validate_relative_path(p),
            Err(PersonalVolumeError::InvalidPath),
            "accepted bad path {p:?}"
        );
        assert_eq!(
            store.write_file(&mut disk, &h_notes, "notes", p, b"x"),
            Err(PersonalVolumeError::InvalidPath)
        );
        assert_eq!(
            store.read_file(&mut disk, &h_notes, "notes", p),
            Err(PersonalVolumeError::InvalidPath)
        );
        assert_eq!(
            store.delete_file(&mut disk, &h_notes, "notes", p),
            Err(PersonalVolumeError::InvalidPath)
        );
        probes += 4;
    }

    // Systematic generated traversal & escape combinations (> 300 extra probes).
    let prefixes = ["..", ".", "/esp", "/data0", "~", "sub/.."];
    let seps = ["/", "\\", "//", "/./"];
    let targets = [
        "finance/budget.csv",
        "CRANOS.DAT",
        "QUOTA.CFG",
        "../QUOTA.CFG",
        "a:b",
        ".secret",
        "file?.txt",
        "bad|name",
        "dir/sub/../../../x",
        "null\0byte",
    ];
    for pre in prefixes {
        for sep in seps {
            for tgt in targets {
                let candidate = format!("{pre}{sep}{tgt}");
                assert_eq!(
                    store.read_file(&mut disk, &h_notes, "notes", &candidate),
                    Err(PersonalVolumeError::InvalidPath),
                    "accepted {candidate:?}"
                );
                assert_eq!(
                    store.write_file(&mut disk, &h_notes, "notes", &candidate, b"x"),
                    Err(PersonalVolumeError::InvalidPath),
                    "accepted write {candidate:?}"
                );
                probes += 2;
            }
        }
    }

    // Reserved & invalid namespace identifiers.
    for bad_ns in [
        "",
        "ESP",
        "esp",
        "esp0",
        "efi",
        "boot",
        "system",
        "ram",
        "root",
        "personal",
        "ns",
        "quota",
        "Notes",
        "../notes",
        "a/b",
        "-bad",
        "_bad",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ] {
        assert_eq!(
            validate_namespace_name(bad_ns),
            Err(PersonalVolumeError::InvalidNamespace),
            "accepted bad namespace {bad_ns:?}"
        );
        probes += 1;
    }

    assert!(
        probes >= 500,
        "expected >= 500 adversarial probes, ran {probes}"
    );
    // Zero disk writes occurred during all adversarial probes!
    assert_eq!(disk.write_calls, writes_before_probes);

    // Revoking finance handles cuts off old handle immediately while keeping data intact for new handle.
    let h_fin2 = store.revoke_namespace_handles("finance").unwrap();
    assert_eq!(
        store.read_file(&mut disk, &h_fin, "finance", "budget.csv"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );
    assert_eq!(
        store
            .read_file(&mut disk, &h_fin2, "finance", "budget.csv")
            .unwrap(),
        secret_fin
    );
}

#[test]
fn per_namespace_quota_exhaustion_preserves_existing_files_and_isolates_siblings() {
    let mut disk = MemPersonalBackend::new(64 * 1024 * 1024);
    let mut store = PersonalVolumeStore::new("/data0", 65536, 4096, 7).unwrap();

    let h_a = store
        .open_or_create_namespace(&mut disk, "alpha", Some(16384), Some(4))
        .unwrap();
    let h_b = store
        .open_or_create_namespace(&mut disk, "beta", Some(16384), Some(4))
        .unwrap();

    let f1 = vec![0xA1; 8192];
    let f2 = vec![0xA2; 8192];
    let f1_sha = sha256_hex(&f1);
    let f2_sha = sha256_hex(&f2);
    store
        .write_file(&mut disk, &h_a, "alpha", "doc1.bin", &f1)
        .unwrap();
    store
        .write_file(&mut disk, &h_a, "alpha", "doc2.bin", &f2)
        .unwrap();

    let writes_at_limit = disk.write_calls;

    // 1. Over-quota new file fails explicitly with zero disk writes.
    assert_eq!(
        store.write_file(&mut disk, &h_a, "alpha", "doc3.bin", &[0xEE; 1]),
        Err(PersonalVolumeError::NamespaceQuotaExceeded {
            namespace: String::from("alpha"),
            used_bytes: 16384,
            quota_bytes: 16384,
            requested_bytes: 1,
            existing_file_bytes: 0,
        })
    );
    // 2. Over-quota replacement of an existing file leaves the original file intact!
    assert_eq!(
        store.write_file(&mut disk, &h_a, "alpha", "doc1.bin", &[0xFF; 8193]),
        Err(PersonalVolumeError::NamespaceQuotaExceeded {
            namespace: String::from("alpha"),
            used_bytes: 16384,
            quota_bytes: 16384,
            requested_bytes: 8193,
            existing_file_bytes: 8192,
        })
    );
    assert_eq!(disk.write_calls, writes_at_limit);

    // Committed files remain bit-for-bit intact.
    assert_eq!(
        sha256_hex(
            &store
                .read_file(&mut disk, &h_a, "alpha", "doc1.bin")
                .unwrap()
        ),
        f1_sha
    );
    assert_eq!(
        sha256_hex(
            &store
                .read_file(&mut disk, &h_a, "alpha", "doc2.bin")
                .unwrap()
        ),
        f2_sha
    );

    // 3. Sibling namespace beta continues operating normally while alpha is exhausted!
    let b_data = vec![0xB1; 12000];
    store
        .write_file(&mut disk, &h_b, "beta", "ledger.bin", &b_data)
        .unwrap();
    assert_eq!(
        store
            .read_file(&mut disk, &h_b, "beta", "ledger.bin")
            .unwrap(),
        b_data
    );

    // 4. Shrinking an existing file inside alpha frees space, then file-count quota triggers cleanly.
    store
        .write_file(&mut disk, &h_a, "alpha", "doc1.bin", &[0x11; 1024])
        .unwrap();
    store
        .write_file(&mut disk, &h_a, "alpha", "doc3.bin", &[0x33; 1024])
        .unwrap();
    store
        .write_file(&mut disk, &h_a, "alpha", "doc4.bin", &[0x44; 1024])
        .unwrap();
    assert_eq!(
        store.write_file(&mut disk, &h_a, "alpha", "doc5.bin", &[0x55; 16]),
        Err(PersonalVolumeError::NamespaceFileLimitExceeded {
            namespace: String::from("alpha"),
            used_files: 4,
            max_files: 4,
        })
    );
}

#[test]
fn whole_volume_quota_physical_headroom_and_recovery_via_delete_and_raise() {
    let mut disk = MemPersonalBackend::new(40_000);
    let mut store = PersonalVolumeStore::new("/data0", 24_000, 4_000, 99).unwrap();

    let h_a = store
        .open_or_create_namespace(&mut disk, "notes", Some(20_000), Some(8))
        .unwrap();
    let h_b = store
        .open_or_create_namespace(&mut disk, "media", Some(20_000), Some(8))
        .unwrap();

    let a_bytes = vec![0x10; 16_000];
    store
        .write_file(&mut disk, &h_a, "notes", "a.bin", &a_bytes)
        .unwrap();

    // Media has 20_000 namespace quota, but writing 10_000 exceeds whole-volume quota (16_000+10_000 > 24_000).
    assert!(matches!(
        store.write_file(&mut disk, &h_b, "media", "clip.bin", &[0x20; 10_000]),
        Err(PersonalVolumeError::VolumeQuotaExceeded {
            volume_used_bytes: 16_000,
            volume_quota_bytes: 24_000,
            requested_delta_bytes: 10_000,
            ..
        })
    ));
    assert_eq!(
        store.read_file(&mut disk, &h_a, "notes", "a.bin").unwrap(),
        a_bytes
    );

    // Recovery path 1: Delete file in notes -> immediate write in media succeeds!
    let del = store
        .delete_file(&mut disk, &h_a, "notes", "a.bin")
        .unwrap();
    assert_eq!(del.freed_bytes, 16_000);
    assert_eq!(del.volume_used_bytes, 0);
    let clip = vec![0x20; 10_000];
    store
        .write_file(&mut disk, &h_b, "media", "clip.bin", &clip)
        .unwrap();
    assert_eq!(store.total_used_bytes(), 10_000);

    // Recovery path 2: Raise volume quota -> still blocked if physical disk headroom reserve is hit!
    store.set_volume_quota(&mut disk, 100_000).unwrap();
    store
        .set_namespace_quota(&mut disk, "media", Some(80_000), None)
        .unwrap();
    // Free bytes on disk are < 40_000 - 10_000 = ~29_000, so 28_000 + 4_000 reserve must fail!
    assert!(matches!(
        store.write_file(&mut disk, &h_b, "media", "huge.bin", &[0x30; 28_000]),
        Err(PersonalVolumeError::VolumeQuotaExceeded { .. })
    ));
    // Committed file still untouched.
    assert_eq!(
        store
            .read_file(&mut disk, &h_b, "media", "clip.bin")
            .unwrap(),
        clip
    );
}

#[test]
fn backend_write_fault_preserves_committed_file_and_accounting() {
    let mut disk = MemPersonalBackend::new(64 * 1024 * 1024);
    let mut store = PersonalVolumeStore::new("/data0", 65536, 4096, 11).unwrap();
    let h = store
        .open_or_create_namespace(&mut disk, "notes", Some(16384), Some(8))
        .unwrap();

    let original = b"committed version 1";
    store
        .write_file(&mut disk, &h, "notes", "doc.txt", original)
        .unwrap();
    assert_eq!(store.total_used_bytes(), original.len() as u64);

    disk.fail_next_write = true;
    assert!(matches!(
        store.write_file(&mut disk, &h, "notes", "doc.txt", b"replacement v2 larger"),
        Err(PersonalVolumeError::IoError(_))
    ));
    // Original content and accounting must remain exact!
    assert_eq!(store.total_used_bytes(), original.len() as u64);
    assert_eq!(
        store.read_file(&mut disk, &h, "notes", "doc.txt").unwrap(),
        original
    );
}

#[test]
fn cold_reboot_hydration_restores_quotas_files_and_survives_corrupt_primary_manifest() {
    let mut disk = MemPersonalBackend::new(64 * 1024 * 1024);
    disk.simulate_fat32_upper_83 = true;

    let note_bytes = b"survives cold reboot!";
    let sub_bytes = vec![0x7c; 4096];
    let fin_bytes = b"q4,12345\n";

    let old_notes_handle = {
        let mut boot1 = PersonalVolumeStore::new("/data0", 40_960, 4096, 1001).unwrap();
        let h_notes = boot1
            .open_or_create_namespace(&mut disk, "notes", Some(16_384), Some(6))
            .unwrap();
        let h_fin = boot1
            .open_or_create_namespace(&mut disk, "finance", Some(12_288), Some(4))
            .unwrap();
        boot1
            .write_file(&mut disk, &h_notes, "notes", "diary.txt", note_bytes)
            .unwrap();
        boot1
            .write_file(&mut disk, &h_notes, "notes", "sub/entry.bin", &sub_bytes)
            .unwrap();
        boot1
            .write_file(&mut disk, &h_notes, "notes", "temp.txt", b"ephemeral")
            .unwrap();
        boot1
            .delete_file(&mut disk, &h_notes, "notes", "temp.txt")
            .unwrap();
        boot1
            .write_file(&mut disk, &h_fin, "finance", "old.csv", fin_bytes)
            .unwrap();
        boot1
            .rename_file(&mut disk, &h_fin, "finance", "old.csv", "budget.csv")
            .unwrap();
        boot1
            .set_namespace_quota(&mut disk, "notes", Some(32_768), Some(10))
            .unwrap();
        boot1.set_volume_quota(&mut disk, 65_536).unwrap();
        h_notes
    };

    // Corrupt primary QUOTA.CFG to verify automatic crash-safe recovery from QUOTA.BAK!
    let cfg_abs = format!("/data0/{QUOTA_MANIFEST_REL}");
    let bak_abs = format!("/data0/{QUOTA_BACKUP_REL}");
    assert!(disk.stored_bytes(&cfg_abs).is_some());
    assert!(disk.stored_bytes(&bak_abs).is_some());
    disk.corrupt_raw(&cfg_abs, b"CORRUPTED_MANIFEST".to_vec());

    let boot2 = PersonalVolumeStore::hydrate(&mut disk, "/data0", 4096, 2002).unwrap();
    assert_eq!(boot2.volume_quota_bytes(), 65_536);
    assert_eq!(
        boot2.total_used_bytes(),
        (note_bytes.len() + sub_bytes.len() + fin_bytes.len()) as u64
    );

    let summaries = boot2.namespace_summaries();
    let ns_notes = summaries.iter().find(|s| s.namespace == "notes").unwrap();
    assert_eq!(ns_notes.quota_bytes, 32_768);
    assert_eq!(ns_notes.max_files, 10);
    assert_eq!(ns_notes.file_count, 2);
    assert_eq!(
        ns_notes.used_bytes,
        (note_bytes.len() + sub_bytes.len()) as u64
    );

    // Handle from previous boot session must be rejected after reboot!
    assert_eq!(
        boot2.read_file(&mut disk, &old_notes_handle, "notes", "diary.txt"),
        Err(PersonalVolumeError::CrossNamespaceDenied)
    );

    // Fresh handles read back exact bytes (including uppercase FAT32 hydrated names!)
    let h_notes2 = boot2.handle_for("notes").unwrap();
    let h_fin2 = boot2.handle_for("finance").unwrap();
    assert_eq!(
        boot2
            .read_file(&mut disk, &h_notes2, "notes", "diary.txt")
            .unwrap(),
        note_bytes
    );
    assert_eq!(
        boot2
            .read_file(&mut disk, &h_notes2, "notes", "sub/entry.bin")
            .unwrap(),
        sub_bytes
    );
    assert_eq!(
        boot2.read_file(&mut disk, &h_notes2, "notes", "temp.txt"),
        Err(PersonalVolumeError::FileNotFound)
    );
    assert_eq!(
        boot2
            .read_file(&mut disk, &h_fin2, "finance", "budget.csv")
            .unwrap(),
        fin_bytes
    );

    // Corrupting BOTH QUOTA.CFG and QUOTA.BAK must fail closed with CorruptMetadata.
    disk.corrupt_raw(&bak_abs, b"ALSO_CORRUPT".to_vec());
    assert!(matches!(
        PersonalVolumeStore::hydrate(&mut disk, "/data0", 4096, 3003),
        Err(PersonalVolumeError::CorruptMetadata)
    ));
}

#[test]
fn json_status_and_error_serialization_is_well_formed() {
    let mut out = String::new();
    write_unavailable_status_json_into(&mut out);
    assert!(out.contains("\"available\":false") && out.contains("\"esp_isolated\":true"));

    let err = PersonalVolumeError::NamespaceQuotaExceeded {
        namespace: String::from("notes"),
        used_bytes: 16384,
        quota_bytes: 16384,
        requested_bytes: 512,
        existing_file_bytes: 0,
    };
    assert_eq!(err.http_status(), "507 Insufficient Storage");
    err.write_json_into(&mut out);
    assert!(out.contains("\"code\":\"namespace_quota_exceeded\""));
    assert!(out.contains("\"used_bytes\":16384"));
    assert!(out.contains("\"quota_bytes\":16384"));

    let mut disk = MemPersonalBackend::new(64 * 1024 * 1024);
    let mut store =
        PersonalVolumeStore::new("/data0", DEFAULT_VOLUME_QUOTA_BYTES, 4096, 5).unwrap();
    let h = store
        .open_or_create_namespace(
            &mut disk,
            "docs",
            Some(DEFAULT_NAMESPACE_QUOTA_BYTES),
            Some(DEFAULT_NAMESPACE_MAX_FILES),
        )
        .unwrap();
    store
        .write_file(&mut disk, &h, "docs", "readme.txt", b"hello")
        .unwrap();
    store.write_status_json_into(&mut out, 60 * 1024 * 1024);
    assert!(out.contains("\"root\":\"/data0\"") && out.contains("\"name\":\"docs\""));
    let files = store.list_files(&h, "docs").unwrap();
    write_namespace_list_json_into(&mut out, "docs", &files, 5, DEFAULT_NAMESPACE_QUOTA_BYTES);
    assert!(out.contains("\"path\":\"readme.txt\"") && out.contains("\"bytes\":5"));
}
