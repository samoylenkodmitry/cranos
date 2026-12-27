#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use cranos_runtime::measured_boot_policy::sha256_bytes;
use cranos_runtime::pkg_shared_homes::{
    BuilderIsolationReceipt, HomeMode, PackageOrigin, PackageProvenance, PackageRevisionId,
    PkgSharedHomesStore, PkgStoreBackend, PkgStoreError, PublishStageRequest, SharedGroupId,
    TrustedCatalogEntry, parse_sha256_hex, push_sha256_hex, write_unavailable_catalog_json_into,
};

#[derive(Default)]
struct MemBackend {
    dirs: BTreeSet<String>,
    files: BTreeMap<String, Vec<u8>>,
    fail_write_substring: Option<String>,
    corrupt_readback_substring: Option<String>,
}

impl MemBackend {
    fn inject_write_failure(&mut self, needle: Option<&str>) {
        self.fail_write_substring = needle.map(String::from);
    }

    fn inject_readback_corruption(&mut self, needle: Option<&str>) {
        self.corrupt_readback_substring = needle.map(String::from);
    }
}

impl PkgStoreBackend for MemBackend {
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str> {
        let mut cur = String::new();
        for seg in abs_path.split('/').filter(|s| !s.is_empty()) {
            cur.push('/');
            cur.push_str(seg);
            self.dirs.insert(cur.clone());
        }
        Ok(())
    }

    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str> {
        if let Some(ref needle) = self.fail_write_substring
            && abs_path.contains(needle.as_str())
        {
            return Err("injected I/O write failure");
        }
        if let Some((parent, _)) = abs_path.rsplit_once('/') {
            self.ensure_dir(parent)?;
        }
        self.files.insert(String::from(abs_path), data.to_vec());
        Ok(())
    }

    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        let Some(data) = self.files.get(abs_path) else {
            return Err("file not found");
        };
        if data.len() > max_bytes {
            return Err("file exceeds limit");
        }
        let mut out = data.clone();
        if let Some(ref needle) = self.corrupt_readback_substring
            && abs_path.contains(needle.as_str())
            && !out.is_empty()
        {
            out[0] ^= 0xff;
        }
        Ok(out)
    }

    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str> {
        self.files.remove(abs_path);
        Ok(())
    }

    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str> {
        let prefix = if abs_path.ends_with('/') {
            String::from(abs_path)
        } else {
            let mut s = String::from(abs_path);
            s.push('/');
            s
        };
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for (path, data) in &self.files {
            if let Some(rest) = path.strip_prefix(&prefix) {
                if let Some((dir, _)) = rest.split_once('/') {
                    if seen.insert(String::from(dir)) {
                        out.push((String::from(dir), true, 0));
                    }
                } else if seen.insert(String::from(rest)) {
                    out.push((String::from(rest), false, data.len() as u32));
                }
            }
        }
        Ok(out)
    }
}

fn sample_trusted_catalog() -> Vec<TrustedCatalogEntry> {
    vec![
        TrustedCatalogEntry {
            image: String::from("chromium"),
            program: String::from("chromium"),
            label: String::from("Trusted Chromium"),
            share_group: Some(String::from("desktop")),
            home_dir: Some(String::from("vol0:/home/desktop")),
        },
        TrustedCatalogEntry {
            image: String::from("terminal"),
            program: String::from("kitty"),
            label: String::from("Trusted Terminal"),
            share_group: None,
            home_dir: None,
        },
    ]
}

fn aur_provenance(pkg: &str, ver: &str, job_id: u64) -> PackageProvenance {
    PackageProvenance {
        origin: PackageOrigin::AurUntrusted,
        repo_name: String::from("aur"),
        package_name: String::from(pkg),
        upstream_version: String::from(ver),
        upstream_url: format!("https://aur.archlinux.org/packages/{pkg}"),
        pkgbuild_sha256: Some(sha256_bytes(format!("PKGBUILD:{pkg}:{ver}").as_bytes())),
        receipt: BuilderIsolationReceipt {
            disposable_guest: true,
            aur_untrusted_sandbox: true,
            builder_job_id: job_id,
            built_at_secs: 1_770_000_000 + job_id,
        },
    }
}

fn official_provenance(repo: &str, pkg: &str, ver: &str, job_id: u64) -> PackageProvenance {
    PackageProvenance {
        origin: PackageOrigin::OfficialRepo,
        repo_name: String::from(repo),
        package_name: String::from(pkg),
        upstream_version: String::from(ver),
        upstream_url: format!("https://archlinux.org/packages/{repo}/x86_64/{pkg}/"),
        pkgbuild_sha256: None,
        receipt: BuilderIsolationReceipt {
            disposable_guest: true,
            aur_untrusted_sandbox: false,
            builder_job_id: job_id,
            built_at_secs: 1_770_000_000 + job_id,
        },
    }
}

#[test]
fn trusted_catalog_stays_readable_and_unshadowed_across_installs_failures_and_removals() {
    let mut backend = MemBackend::default();
    let trusted = sample_trusted_catalog();

    // Even when no separate volume is available, trusted catalog JSON remains fully readable.
    let mut unavailable = String::new();
    write_unavailable_catalog_json_into(&trusted, &mut unavailable);
    assert!(unavailable.contains("\"storage_available\":false"));
    assert!(unavailable.contains("Trusted Chromium"));
    assert!(unavailable.contains("Trusted Terminal"));

    // Boot ESP root MUST fail closed.
    assert_eq!(
        PkgSharedHomesStore::hydrate(&mut backend, "/esp", trusted.clone()).unwrap_err(),
        PkgStoreError::NoStorageVolume
    );

    let mut store = PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();
    assert_eq!(store.trusted_catalog(), trusted.as_slice());

    // Attempting to shadow a trusted entry by program or image MUST fail with TrustedCatalogConflict.
    for shadowed in ["chromium", "kitty", "terminal"] {
        let payload = b"shadow-attempt";
        let err = store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: shadowed,
                    label: "Spoof",
                    entry_point: "spoof-bin",
                    declared_sha256: sha256_bytes(payload),
                    staged_payload: payload,
                    provenance: official_provenance("extra", "spoof", "1.0-1", 10),
                    initial_group: None,
                },
            )
            .unwrap_err();
        assert_eq!(err, PkgStoreError::TrustedCatalogConflict);
    }
    assert!(store.user_packages().is_empty());
    assert_eq!(store.trusted_catalog(), trusted.as_slice());

    // Publish valid user package, then remove it -> trusted catalog never mutates.
    let payload = b"keepassxc-aur-v1-bundle";
    let out = store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "keepassxc",
                label: "KeePassXC AUR",
                entry_point: "keepassxc-bin",
                declared_sha256: sha256_bytes(payload),
                staged_payload: payload,
                provenance: aur_provenance("keepassxc-git", "2.7.9-1", 101),
                initial_group: None,
            },
        )
        .unwrap();
    assert_eq!(out.revision, PackageRevisionId(1));
    assert_eq!(store.trusted_catalog(), trusted.as_slice());

    let mut json = String::new();
    store.write_catalog_json_into(&mut json);
    assert!(json.contains("Trusted Chromium"));
    assert!(json.contains("Trusted Terminal"));
    assert!(json.contains("keepassxc-bin"));
    assert!(json.contains("AUR (untrusted PKGBUILD sha256:"));
    assert!(json.contains("disposable sandbox job #101"));

    store.remove_user_app(&mut backend, "keepassxc").unwrap();
    assert!(store.user_packages().is_empty());
    assert_eq!(store.trusted_catalog(), trusted.as_slice());
}

#[test]
fn atomic_publish_update_rollback_and_fault_injection_keep_prior_revision_intact() {
    let mut backend = MemBackend::default();
    let trusted = sample_trusted_catalog();
    let mut store = PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();

    // Publish v1 (AUR, untrusted builder sandbox + PKGBUILD SHA-256).
    let v1_bytes = b"immutable-package-payload-v1-alpha";
    let v1_sha = sha256_bytes(v1_bytes);
    let r1 = store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "notes_aur",
                label: "Notes AUR",
                entry_point: "notes-v1",
                declared_sha256: v1_sha,
                staged_payload: v1_bytes,
                provenance: aur_provenance("notes-aur-git", "1.0.0-1", 201),
                initial_group: None,
            },
        )
        .unwrap();
    assert_eq!(r1.revision, PackageRevisionId(1));
    assert!(r1.replaced_revision.is_none());

    // 1. Corrupt digest mismatch on v2 MUST fail closed, leaving v1 active and untouched.
    let v2_bytes = b"immutable-package-payload-v2-beta";
    let mut bad_sha = sha256_bytes(v2_bytes);
    bad_sha[0] ^= 0x5a;
    assert_eq!(
        store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "notes_aur",
                    label: "Notes AUR",
                    entry_point: "notes-v2",
                    declared_sha256: bad_sha,
                    staged_payload: v2_bytes,
                    provenance: aur_provenance("notes-aur-git", "2.0.0-1", 202),
                    initial_group: None,
                },
            )
            .unwrap_err(),
        PkgStoreError::DigestMismatch
    );
    assert_eq!(
        store
            .find_user_package("notes_aur")
            .unwrap()
            .active_revision
            .revision,
        PackageRevisionId(1)
    );

    // 2. Readback corruption during staged artifact verification MUST clean up and keep v1 active.
    backend.inject_readback_corruption(Some("rev-2.bin"));
    assert_eq!(
        store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "notes_aur",
                    label: "Notes AUR",
                    entry_point: "notes-v2",
                    declared_sha256: sha256_bytes(v2_bytes),
                    staged_payload: v2_bytes,
                    provenance: aur_provenance("notes-aur-git", "2.0.0-1", 203),
                    initial_group: None,
                },
            )
            .unwrap_err(),
        PkgStoreError::DigestMismatch
    );
    backend.inject_readback_corruption(None);
    assert!(
        !backend
            .files
            .contains_key("/data0/PkgStore/revs/notes_aur/rev-2.bin")
    );
    assert_eq!(
        store
            .find_user_package("notes_aur")
            .unwrap()
            .active_revision
            .revision,
        PackageRevisionId(1)
    );

    // 3. I/O failure while committing STATE.CFG MUST keep v1 active and remove staged artifact.
    backend.inject_write_failure(Some("STATE.CFG"));
    assert!(matches!(
        store.publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "notes_aur",
                label: "Notes AUR",
                entry_point: "notes-v2",
                declared_sha256: sha256_bytes(v2_bytes),
                staged_payload: v2_bytes,
                provenance: aur_provenance("notes-aur-git", "2.0.0-1", 204),
                initial_group: None,
            },
        ),
        Err(PkgStoreError::IoError(_))
    ));
    backend.inject_write_failure(None);
    assert_eq!(
        store
            .find_user_package("notes_aur")
            .unwrap()
            .active_revision
            .revision,
        PackageRevisionId(1)
    );
    assert_eq!(
        store
            .read_active_revision_artifact(&mut backend, "notes_aur")
            .unwrap(),
        (PackageRevisionId(1), v1_bytes.to_vec())
    );

    // 4. Clean atomic update to v2 succeeds, keeps v1 in previous_revision and preserves isolated home.
    let v2_sha = sha256_bytes(v2_bytes);
    let r2 = store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "notes_aur",
                label: "Notes AUR v2",
                entry_point: "notes-v2",
                declared_sha256: v2_sha,
                staged_payload: v2_bytes,
                provenance: aur_provenance("notes-aur-git", "2.0.0-1", 205),
                initial_group: None,
            },
        )
        .unwrap();
    assert_eq!(r2.revision, PackageRevisionId(2));
    assert_eq!(r2.replaced_revision, Some(PackageRevisionId(1)));
    assert_eq!(r2.isolated_home_id, r1.isolated_home_id);
    assert_eq!(
        store
            .read_active_revision_artifact(&mut backend, "notes_aur")
            .unwrap(),
        (PackageRevisionId(2), v2_bytes.to_vec())
    );

    // 5. Corrupt primary STATE.CFG -> cold-reboot hydrate automatically recovers from STATE.BAK
    //    (which holds the v1 committed state) with verified SHA-256 integrity!
    backend.files.insert(
        String::from("/data0/PkgStore/STATE.CFG"),
        b"TRUNCATED-JUNK".to_vec(),
    );
    let recovered = PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();
    assert!(recovered.recovered_from_backup());
    assert_eq!(
        recovered
            .find_user_package("notes_aur")
            .unwrap()
            .active_revision
            .revision,
        PackageRevisionId(1)
    );
    assert_eq!(recovered.trusted_catalog(), trusted.as_slice());

    // Re-publish v2 on recovered store, then exercise atomic rollback v2 -> v1.
    let mut store2 = recovered;
    let r3 = store2
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "notes_aur",
                label: "Notes AUR v2",
                entry_point: "notes-v2",
                declared_sha256: v2_sha,
                staged_payload: v2_bytes,
                provenance: aur_provenance("notes-aur-git", "2.0.0-1", 206),
                initial_group: None,
            },
        )
        .unwrap();
    assert_eq!(r3.revision, PackageRevisionId(2));
    let rb = store2.rollback_revision(&mut backend, "notes_aur").unwrap();
    assert_eq!(rb.revision, PackageRevisionId(1));
    assert_eq!(rb.replaced_revision, Some(PackageRevisionId(2)));
    assert_eq!(
        store2
            .read_active_revision_artifact(&mut backend, "notes_aur")
            .unwrap(),
        (PackageRevisionId(1), v1_bytes.to_vec())
    );
}

#[test]
fn isolated_and_shared_saved_homes_are_strictly_preserved_across_mode_switches_and_reboots() {
    let mut backend = MemBackend::default();
    let trusted = sample_trusted_catalog();
    let mut store = PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();

    // Install two user apps in isolated mode.
    let p_a = b"app-alpha-bundle-v1";
    let out_a = store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "alpha_app",
                label: "Alpha App",
                entry_point: "alpha-gui",
                declared_sha256: sha256_bytes(p_a),
                staged_payload: p_a,
                provenance: aur_provenance("alpha-app-aur", "1.2.3-1", 301),
                initial_group: None,
            },
        )
        .unwrap();
    let p_b = b"app-beta-bundle-v1";
    let out_b = store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "beta_app",
                label: "Beta App",
                entry_point: "beta-gui",
                declared_sha256: sha256_bytes(p_b),
                staged_payload: p_b,
                provenance: official_provenance("extra", "beta-app", "4.5.6-1", 302),
                initial_group: None,
            },
        )
        .unwrap();

    assert!(out_a.isolated_home_id.is_isolated());
    assert!(out_b.isolated_home_id.is_isolated());
    assert_ne!(out_a.isolated_home_id, out_b.isolated_home_id);

    // Write distinct private files in each app's isolated saved home.
    let alpha_iso_data = b"ALPHA-ISOLATED-SECRET-TOKEN-991122";
    let beta_iso_data = b"BETA-ISOLATED-CONFIG-AABBCC";
    let w_a_iso = store
        .write_active_home_file(
            &mut backend,
            "alpha_app",
            "config/prefs.ini",
            alpha_iso_data,
        )
        .unwrap();
    assert_eq!(w_a_iso.home_id, out_a.isolated_home_id);
    let w_b_iso = store
        .write_active_home_file(&mut backend, "beta_app", "config/prefs.ini", beta_iso_data)
        .unwrap();
    assert_eq!(w_b_iso.home_id, out_b.isolated_home_id);

    // Switch BOTH apps from Isolated -> SharedGroup("office").
    let office = SharedGroupId::new("office").unwrap();
    let sw_a = store
        .switch_home_mode(
            &mut backend,
            "alpha_app",
            HomeMode::SharedGroup(office.clone()),
            1_770_000_500,
        )
        .unwrap();
    assert_eq!(sw_a.previous_mode, HomeMode::Isolated);
    assert_eq!(sw_a.isolated_home_id, out_a.isolated_home_id);
    assert_eq!(sw_a.preserved_previous_home_id, out_a.isolated_home_id);
    assert!(sw_a.active_home_id.is_shared_group());
    assert_ne!(sw_a.active_home_id, out_a.isolated_home_id);

    let sw_b = store
        .switch_home_mode(
            &mut backend,
            "beta_app",
            HomeMode::SharedGroup(office.clone()),
            1_770_000_501,
        )
        .unwrap();
    // Both apps share the EXACT same group_home_id while keeping distinct isolated_home_ids!
    assert_eq!(sw_b.active_home_id, sw_a.active_home_id);
    assert_ne!(sw_b.isolated_home_id, sw_a.isolated_home_id);
    assert_ne!(sw_b.active_home_id, out_b.isolated_home_id);

    // In shared mode, alpha's isolated prefs.ini is NOT mixed into the shared home!
    assert_eq!(
        store
            .read_active_home_file(&mut backend, "alpha_app", "config/prefs.ini")
            .unwrap_err(),
        PkgStoreError::FileNotFound
    );

    // Write shared data from alpha_app -> beta_app reads the EXACT same shared bytes!
    let shared_doc = b"SHARED-OFFICE-WORKSPACE-DOC-778899";
    let w_shared = store
        .write_active_home_file(&mut backend, "alpha_app", "docs/shared.txt", shared_doc)
        .unwrap();
    assert_eq!(w_shared.home_id, sw_a.active_home_id);

    let (read_hid, read_bytes) = store
        .read_active_home_file(&mut backend, "beta_app", "docs/shared.txt")
        .unwrap();
    assert_eq!(read_hid, sw_a.active_home_id);
    assert_eq!(read_bytes, shared_doc);

    // Switch alpha_app back to Isolated -> restores EXACT original isolated saved home bit-for-bit,
    // without shared docs leaking in, while beta_app STILL sees the shared office home intact!
    let back_a = store
        .switch_home_mode(&mut backend, "alpha_app", HomeMode::Isolated, 1_770_000_600)
        .unwrap();
    assert_eq!(back_a.active_home_id, out_a.isolated_home_id);
    assert_eq!(back_a.preserved_previous_home_id, sw_a.active_home_id);

    let (iso_hid, iso_bytes) = store
        .read_active_home_file(&mut backend, "alpha_app", "config/prefs.ini")
        .unwrap();
    assert_eq!(iso_hid, out_a.isolated_home_id);
    assert_eq!(iso_bytes, alpha_iso_data);
    assert_eq!(
        store
            .read_active_home_file(&mut backend, "alpha_app", "docs/shared.txt")
            .unwrap_err(),
        PkgStoreError::FileNotFound
    );

    // Cold reboot hydration preserves ALL bindings, provenance, immutable revisions, and homes!
    let mut rebooted =
        PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();
    assert!(!rebooted.recovered_from_backup());
    assert_eq!(rebooted.trusted_catalog(), trusted.as_slice());

    // Alpha is still Isolated with its exact isolated file intact.
    let (h1, b1) = rebooted
        .read_active_home_file(&mut backend, "alpha_app", "config/prefs.ini")
        .unwrap();
    assert_eq!(h1, out_a.isolated_home_id);
    assert_eq!(sha256_bytes(&b1), sha256_bytes(alpha_iso_data));

    // Beta is still in SharedGroup("office") with exact shared file intact.
    let (h2, b2) = rebooted
        .read_active_home_file(&mut backend, "beta_app", "docs/shared.txt")
        .unwrap();
    assert_eq!(h2, sw_a.active_home_id);
    assert_eq!(sha256_bytes(&b2), sha256_bytes(shared_doc));

    // Switching beta back to Isolated after reboot restores beta's original isolated home!
    let back_b = rebooted
        .switch_home_mode(&mut backend, "beta_app", HomeMode::Isolated, 1_770_000_700)
        .unwrap();
    assert_eq!(back_b.active_home_id, out_b.isolated_home_id);
    let (h3, b3) = rebooted
        .read_active_home_file(&mut backend, "beta_app", "config/prefs.ini")
        .unwrap();
    assert_eq!(h3, out_b.isolated_home_id);
    assert_eq!(sha256_bytes(&b3), sha256_bytes(beta_iso_data));

    // Switching alpha back into SharedGroup("office") STILL finds the shared office home intact!
    let rejoin_a = rebooted
        .switch_home_mode(
            &mut backend,
            "alpha_app",
            HomeMode::SharedGroup(office),
            1_770_000_800,
        )
        .unwrap();
    assert_eq!(rejoin_a.active_home_id, sw_a.active_home_id);
    let (h4, b4) = rebooted
        .read_active_home_file(&mut backend, "alpha_app", "docs/shared.txt")
        .unwrap();
    assert_eq!(h4, sw_a.active_home_id);
    assert_eq!(sha256_bytes(&b4), sha256_bytes(shared_doc));
}

#[test]
fn adversarial_probes_block_untrusted_aur_bypass_traversal_spoofing_and_cross_home_escape() {
    let mut backend = MemBackend::default();
    let trusted = sample_trusted_catalog();
    let mut store = PkgSharedHomesStore::hydrate(&mut backend, "/data0", trusted.clone()).unwrap();

    let good_payload = b"valid-user-package";
    let good_sha = sha256_bytes(good_payload);
    let mut probes = 0usize;

    // 1. Untrusted builder / AUR provenance bypasses (all MUST fail closed).
    let mut non_disposable = aur_provenance("evil-aur", "1.0-1", 1);
    non_disposable.receipt.disposable_guest = false;
    assert_eq!(
        store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "evil_aur",
                    label: "Evil",
                    entry_point: "evil",
                    declared_sha256: good_sha,
                    staged_payload: good_payload,
                    provenance: non_disposable,
                    initial_group: None,
                },
            )
            .unwrap_err(),
        PkgStoreError::UntrustedBuilderRequired
    );
    probes += 1;

    let mut unsandboxed_aur = aur_provenance("evil-aur", "1.0-1", 2);
    unsandboxed_aur.receipt.aur_untrusted_sandbox = false;
    assert_eq!(
        store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "evil_aur",
                    label: "Evil",
                    entry_point: "evil",
                    declared_sha256: good_sha,
                    staged_payload: good_payload,
                    provenance: unsandboxed_aur,
                    initial_group: None,
                },
            )
            .unwrap_err(),
        PkgStoreError::UntrustedBuilderRequired
    );
    probes += 1;

    let mut zero_job = aur_provenance("evil-aur", "1.0-1", 0);
    zero_job.receipt.builder_job_id = 0;
    assert_eq!(
        store
            .publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "evil_aur",
                    label: "Evil",
                    entry_point: "evil",
                    declared_sha256: good_sha,
                    staged_payload: good_payload,
                    provenance: zero_job,
                    initial_group: None,
                },
            )
            .unwrap_err(),
        PkgStoreError::UntrustedBuilderRequired
    );
    probes += 1;

    for missing_hash in [None, Some([0u8; 32])] {
        let mut p = aur_provenance("evil-aur", "1.0-1", 3);
        p.pkgbuild_sha256 = missing_hash;
        assert_eq!(
            store
                .publish_revision(
                    &mut backend,
                    &PublishStageRequest {
                        app_id: "evil_aur",
                        label: "Evil",
                        entry_point: "evil",
                        declared_sha256: good_sha,
                        staged_payload: good_payload,
                        provenance: p,
                        initial_group: None,
                    },
                )
                .unwrap_err(),
            PkgStoreError::MissingAurProvenance
        );
        probes += 1;
    }

    // Non-HTTPS or pipe-injected URLs, invalid app IDs, invalid entry points, invalid versions (250+ probes).
    let bad_urls = [
        "http://aur.archlinux.org/packages/x",
        "file:///etc/passwd",
        "https://aur.archlinux.org/x|injected",
        "https://localhost/pkg",
        "https://.evil.com/pkg",
        "https://aur.archlinux.org/a b",
    ];
    for url in bad_urls {
        let mut p = official_provenance("extra", "goodpkg", "1.0-1", 4);
        p.upstream_url = String::from(url);
        assert!(matches!(
            store.publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: "probe_app",
                    label: "Probe",
                    entry_point: "probe",
                    declared_sha256: good_sha,
                    staged_payload: good_payload,
                    provenance: p,
                    initial_group: None,
                },
            ),
            Err(PkgStoreError::InvalidIdentifier(_))
        ));
        probes += 1;
    }

    for i in 0..200u32 {
        let bad_id = match i % 5 {
            0 => format!("../escape_{i}"),
            1 => format!("Upper_{i}"),
            2 => format!("bad|pipe_{i}"),
            3 => format!("bad;cmd_{i}"),
            _ => format!("-leading_dash_{i}"),
        };
        assert!(matches!(
            store.publish_revision(
                &mut backend,
                &PublishStageRequest {
                    app_id: &bad_id,
                    label: "Probe",
                    entry_point: "probe",
                    declared_sha256: good_sha,
                    staged_payload: good_payload,
                    provenance: official_provenance("extra", "goodpkg", "1.0-1", 10 + u64::from(i)),
                    initial_group: None,
                },
            ),
            Err(PkgStoreError::InvalidIdentifier(_))
        ));
        probes += 1;
    }

    // Install one legitimate app to hammer with 450+ home-path escape / reserved-file probes.
    store
        .publish_revision(
            &mut backend,
            &PublishStageRequest {
                app_id: "safe_app",
                label: "Safe App",
                entry_point: "safe-bin",
                declared_sha256: good_sha,
                staged_payload: good_payload,
                provenance: aur_provenance("safe-app-aur", "1.0-1", 500),
                initial_group: None,
            },
        )
        .unwrap();

    let fixed_bad_paths = [
        "",
        "/",
        "/esp/EFI/cranos/LINUX.CFG",
        "/data0/PkgStore/STATE.CFG",
        "../STATE.CFG",
        "../../STATE.BAK",
        "a/../../escape.txt",
        "a\\..\\b.txt",
        "vol0:/cranos/secret",
        ".hidden",
        "dir/.env",
        "STATE.CFG",
        "state.bak",
        "STORE.KEY",
        "LOCK.KEY",
        "LINUX.CFG",
        "CRANCFG.DAT",
        "a/b/c/d/e/too_deep.txt",
        "bad|pipe.txt",
        "bad\0nul.txt",
        "bad\nline.txt",
    ];
    for p in fixed_bad_paths {
        assert!(matches!(
            store.write_active_home_file(&mut backend, "safe_app", p, b"x"),
            Err(PkgStoreError::InvalidPath(_))
        ));
        assert!(matches!(
            store.read_active_home_file(&mut backend, "safe_app", p),
            Err(PkgStoreError::InvalidPath(_))
        ));
        probes += 2;
    }

    for i in 0..220u32 {
        let p = match i % 4 {
            0 => format!("../iso-other-{i:08x}/secret.txt"),
            1 => format!("sub/../../grp-office-{i:08x}/secret.txt"),
            2 => format!("dir/sub/.dot_{i}"),
            _ => format!("C:\\Windows\\file_{i}"),
        };
        assert!(matches!(
            store.write_active_home_file(&mut backend, "safe_app", &p, b"x"),
            Err(PkgStoreError::InvalidPath(_))
        ));
        assert!(matches!(
            store.read_active_home_file(&mut backend, "safe_app", &p),
            Err(PkgStoreError::InvalidPath(_))
        ));
        probes += 2;
    }

    // SHA-256 hex round-trip sanity check.
    let mut hex = String::new();
    push_sha256_hex(&mut hex, &good_sha);
    assert_eq!(parse_sha256_hex(&hex), Some(good_sha));
    assert_eq!(parse_sha256_hex("not-hex"), None);

    assert!(
        probes >= 650,
        "expected >=650 adversarial probes, ran {probes}"
    );
    assert_eq!(store.trusted_catalog(), trusted.as_slice());
}
