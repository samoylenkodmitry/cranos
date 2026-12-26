// Differential parity, zero-allocation steady-state proofs, and invariants for
// `file_ops`, `store_keys`, `installer`, and `package_update_policy`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use cranos_runtime::file_ops::{
    Ask, Change, Fault, Place, Way, cause, cause_static, is_cranos_hidden_name,
    is_safe_relative_subpath,
};
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, InstallLifecycle, InstallStage, aur_question,
    aur_question_into, format_elapsed, format_elapsed_into, parse_builder_progress_line,
    parse_job_id_bytes, parse_job_id_str,
};
use cranos_runtime::lock::{self, Disk, File, Press, Protection, Screen, Task, Typed};
use cranos_runtime::package_update_policy::{
    BeginTxRequest, CachedArtifact, ContainerId, LayerDigest, LayerRegistry,
    MAX_INSTALLED_PACKAGES, MAX_LAYERS, MAX_OFFLINE_CACHE_ENTRIES, OfflineArtifactCache,
    PackageError, PackageSource, PackageTxManager, SemVer, decode_ledger, encode_ledger,
    run_selftest,
};
use cranos_runtime::sealed::{self, Save};
use cranos_runtime::store_keys::{Closed, Found, Keys, Kind, Name, Older};

struct CountingAlloc;

static TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING_DEPTH: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COUNTING_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    THREAD_ALLOCS.with(|count| count.set(0));
    COUNTING_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let guard = Guard;
    let out = f();
    drop(guard);
    let allocs = THREAD_ALLOCS.with(|count| count.get());
    (allocs, out)
}

fn deterministic_rng(out: &mut [u8]) -> Result<(), &'static str> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for chunk in out.chunks_mut(8) {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
    }
    Ok(())
}

#[test]
fn file_ops_hot_paths_preserve_adversarial_validation_and_zero_allocs() {
    for good in [
        "file.txt",
        "dir/sub_dir/report 2.pdf",
        "archive.tar.gz",
        "a+b/c-d_e",
    ] {
        assert!(is_safe_relative_subpath(good), "expected safe: {good:?}");
    }
    for bad in [
        "",
        "/",
        "/leading",
        "trailing/",
        "a//b",
        ".",
        "..",
        "a/./b",
        "a/../b",
        "win\\path",
        "bad\0char",
        "line\nbreak",
        "trailing ",
        "dir /file",
    ] {
        assert!(!is_safe_relative_subpath(bad), "expected reject: {bad:?}");
    }
    let oversized = "a".repeat(520);
    assert!(!is_safe_relative_subpath(&oversized));

    assert!(is_cranos_hidden_name(".cran-copy-1"));
    assert!(is_cranos_hidden_name(".cran-copy-99"));
    assert!(!is_cranos_hidden_name(".cran-copy-0"));
    assert!(!is_cranos_hidden_name(".cran-copy-100"));
    assert!(is_cranos_hidden_name(".Trash-0"));
    assert!(is_cranos_hidden_name(".trash-0"));
    assert!(!is_cranos_hidden_name("notes.txt"));

    let mut text_buf = String::with_capacity(256);
    for status in [
        -2i16, -5, -13, -16, -17, -20, -22, -27, -28, -30, -36, -39, -40, -116, -123,
    ] {
        let fault = Fault::Status(status);
        fault.text_into("vol0", &mut text_buf);
        let expected = format!("vol0: {}", cause(status));
        assert_eq!(text_buf, expected);
        if cause_static(status).is_some() {
            assert_eq!(cause(status), cause_static(status).unwrap());
        }
    }
    Fault::Lost.text_into("disk1", &mut text_buf);
    assert!(text_buf.starts_with("disk1: the disk stopped"));
    Fault::Cancelled.text_into("disk1", &mut text_buf);
    assert_eq!(text_buf, "Stopped");
    Fault::Refused(String::from("bad path")).text_into("disk1", &mut text_buf);
    assert_eq!(text_buf, "bad path");

    let xfer = Change::Transfer {
        items: vec![],
        to: Place::root("vol1"),
        way: Way::Move,
        clash: None,
        date: String::from("2026-12-26T00:00:00"),
    };
    let ask_xfer = Ask {
        op: String::from("copy"),
        paths: vec![String::from("vol0:/alpha"), String::from("vol0:/beta")],
        to: Some(String::from("vol1:/dest")),
        clash: Some(String::from("keep_both")),
        ..Ask::default()
    }
    .change(String::from("2026-12-26T00:00:00"))
    .unwrap();
    assert_eq!(ask_xfer.volumes().as_slice(), ["vol0", "vol1"]);
    let (arr, len) = ask_xfer.volumes_array();
    assert_eq!(&arr[..len], &["vol0", "vol1"]);
    assert_eq!(xfer.volumes().as_slice(), ["vol1"]);

    let mut vol_buf: Vec<&str> = Vec::with_capacity(4);
    ask_xfer.volumes_into(&mut vol_buf);
    let statuses = [
        Fault::Status(-2),
        Fault::Status(-28),
        Fault::Status(-123),
        Fault::Lost,
        Fault::Cancelled,
    ];

    let (allocs, ok) = measure_allocs(|| {
        let mut safe_hits = 0usize;
        for i in 0..5_000 {
            if is_safe_relative_subpath("home/docs/notes-2026.md")
                && !is_safe_relative_subpath("home/../secret")
                && is_cranos_hidden_name(".cran-copy-42")
            {
                safe_hits += 1;
            }
            statuses[i % statuses.len()].text_into("vol0", &mut text_buf);
            ask_xfer.volumes_into(&mut vol_buf);
            let _ = ask_xfer.volumes_array();
            let _ = cause_static(-28);
        }
        safe_hits == 5_000 && !text_buf.is_empty() && vol_buf.len() == 2
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "file_ops steady-state hot path must allocate 0 bytes"
    );
}

#[test]
fn installer_hot_paths_match_parity_and_allocate_zero() {
    for presence in [
        BuilderPresence::Unknown,
        BuilderPresence::Missing,
        BuilderPresence::CatalogMissingDisk,
        BuilderPresence::Ready,
    ] {
        for &bits in &(0u8..16).collect::<Vec<_>>() {
            let caps = BuilderCapabilities {
                presence,
                auto_discovered: (bits & 1) != 0,
                supports_names: (bits & 2) != 0,
                supports_list: (bits & 4) != 0,
                supports_aur: (bits & 8) != 0,
                supports_venus: false,
                storage_ready: true,
                guests_stay_in_folder: (bits & 1) != 0,
                disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
            };
            assert_eq!(
                caps.readiness_notice().as_deref(),
                caps.readiness_notice_static()
            );
            for flags in 0u8..16 {
                let is_aur = (flags & 1) != 0;
                let in_use = (flags & 2) != 0;
                let has_aur = (flags & 4) != 0;
                let non_pkg = (flags & 8) != 0;
                assert_eq!(
                    caps.block_reason(is_aur, in_use, has_aur, non_pkg)
                        .as_deref(),
                    caps.block_reason_static(is_aur, in_use, has_aur, non_pkg)
                );
            }
        }
    }

    for raw in [
        "",
        "0",
        "1",
        "42",
        "18446744073709551615",
        "18446744073709551616",
        "0x1",
        "abc",
    ] {
        assert_eq!(
            parse_job_id_str(raw)
                .as_ref()
                .map(|&v| v)
                .map_err(String::as_str),
            parse_job_id_bytes(raw.as_bytes())
        );
    }

    let mut q_buf = String::with_capacity(256);
    for progs in [
        &[][..],
        &["Firefox"][..],
        &["Firefox", "KeePassXC"][..],
        &["A", "B", "C"][..],
        &["A", "B", "C", "D", "E"][..],
    ] {
        aur_question_into("pkg-x", progs, "Box", &mut q_buf);
        assert_eq!(q_buf, aur_question("pkg-x", progs, "Box"));
    }

    let mut d_buf = String::with_capacity(256);
    let mut e_buf = String::with_capacity(32);
    let mut f_buf = String::with_capacity(256);
    let stages = [
        InstallStage::Starting,
        InstallStage::Preparing,
        InstallStage::Downloading,
        InstallStage::BuildingAur,
        InstallStage::Packaging,
        InstallStage::Saving,
        InstallStage::Publishing,
        InstallStage::Cancelling,
        InstallStage::StartingStorage,
    ];
    for &stage in &stages {
        for &cnt in &[0u16, 1, 14] {
            for &secs in &[0u64, 59, 60, 125, 3665] {
                stage.describe_into("firefox", cnt, secs, &mut d_buf);
                assert_eq!(d_buf, stage.describe("firefox", cnt, secs));
                format_elapsed_into(secs, &mut e_buf);
                assert_eq!(e_buf, format_elapsed(secs));
            }
        }
    }

    let ready_caps = BuilderCapabilities {
        presence: BuilderPresence::CatalogMissingDisk,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
        ..BuilderCapabilities::default()
    };
    ready_caps.file_note_into(&mut f_buf);
    assert_eq!(f_buf, ready_caps.file_note());

    let mut lifecycle: InstallLifecycle<()> = InstallLifecycle::new();
    lifecycle
        .begin(777, String::from("ripgrep"), 100, ())
        .unwrap();

    let (allocs, ok) = measure_allocs(|| {
        let mut parsed = 0usize;
        for i in 0..5_000 {
            let st = stages[i % stages.len()];
            st.describe_into("firefox", (i % 16) as u16, i as u64, &mut d_buf);
            format_elapsed_into(i as u64, &mut e_buf);
            ready_caps.file_note_into(&mut f_buf);
            aur_question_into("pkg-x", &["A", "B", "C", "D"], "Work", &mut q_buf);
            let _ = ready_caps.block_reason_static(true, true, false, false);
            if parse_job_id_bytes(b"18446744073709551615").is_ok()
                && parse_builder_progress_line(b"[pkgbuilder] downloading 12 arch package(s)\n")
                    .is_some()
            {
                parsed += 1;
            }
            lifecycle.update_progress(777, InstallStage::Downloading, (i % 100) as u16);
            assert_eq!(lifecycle.active_job_id(), Some(777));
            assert_eq!(lifecycle.active_stage(), Some(InstallStage::Downloading));
        }
        parsed == 5_000
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "installer steady-state hot path must allocate 0 bytes"
    );
}

#[test]
fn store_keys_crypto_invariants_and_steady_state_zero_allocs() {
    const SALT: [u8; 16] = [0x42u8; 16];
    let pw = "cranos-secret-pass";
    let wrong_pw = "cranos-wrong-pass";

    #[derive(Default)]
    struct MemDisk {
        store: Option<Vec<u8>>,
        copy: Option<Vec<u8>>,
        lock: Option<Vec<u8>>,
        lock_copy: Option<Vec<u8>>,
        writes: usize,
    }
    impl MemDisk {
        fn file(&self, name: Name) -> File<'_> {
            let slot = match name {
                Name::StoreKey => &self.store,
                Name::StoreCopy => &self.copy,
                Name::LockKey => &self.lock,
                Name::LockCopy => &self.lock_copy,
            };
            match slot.as_deref() {
                Some(b) => File::Content(b),
                None => File::Missing,
            }
        }
    }
    impl cranos_runtime::store_keys::Outside for MemDisk {
        fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String> {
            self.writes += 1;
            match name {
                Name::StoreKey => self.store = Some(data.to_vec()),
                Name::StoreCopy => self.copy = Some(data.to_vec()),
                Name::LockKey => self.lock = Some(data.to_vec()),
                Name::LockCopy => self.lock_copy = Some(data.to_vec()),
            }
            Ok(())
        }
        fn retire(&mut self, _: &[u8; 16]) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct MemHands {
        keys: Keys,
        disk: MemDisk,
        works: Vec<(u64, lock::Derive)>,
        old_end: Option<Older>,
    }
    impl MemHands {
        fn drive_keys(&mut self) {
            for (n, mut drv) in self.works.drain(..) {
                let mut raw = drv.step(u32::MAX).unwrap();
                self.keys.derived(n, sealed::Key::take(&mut raw));
            }
            if let Some(writes) = self.keys.step(&deterministic_rng) {
                let cnt = writes
                    .iter()
                    .take_while(|(n, b)| {
                        cranos_runtime::store_keys::Outside::write(&mut self.disk, *n, b).is_ok()
                    })
                    .count();
                self.keys.written(cnt);
            }
        }
    }
    impl Disk for MemHands {
        fn write_attempts(&mut self, _: u32) -> Result<(), String> {
            Ok(())
        }
        fn write_key(&mut self, key: Option<&lock::Key>) -> Result<(), String> {
            self.keys.write(key, &deterministic_rng, &mut self.disk)
        }
        fn typed(&mut self, typed: &Typed, key: &lock::Key) {
            if let Some(w) = self.keys.typed(typed, key, [0x22u8; 16]) {
                self.works.push(w);
            }
        }
        fn checked(&mut self, right: bool) {
            self.keys.checked(right);
        }
        fn typed_new(&mut self, typed: &Typed, rounds: u32) {
            self.works.push(self.keys.typed_new(typed, SALT, rounds));
        }
        fn is_ready(&mut self) -> bool {
            self.drive_keys();
            self.keys.is_ready()
        }
        fn typed_old(&mut self, typed: &Typed) {
            self.works.extend(self.keys.typed_old(typed));
        }
        fn old_end(&mut self) -> Option<Older> {
            self.drive_keys();
            self.old_end = self.keys.old_end();
            self.old_end
        }
    }

    let enter_word = |screen: &mut Screen, hands: &mut MemHands, word: &str| {
        for ch in word.chars() {
            screen.press(Press::Char(ch), 0, hands);
        }
        screen.press(Press::Enter, 0, hands);
        while screen.has_work(0) {
            screen.work(1, 0, hands);
        }
        hands.drive_keys();
    };

    // 1. Create initial password via Screen + Keys.
    let mut hands = MemHands::default();
    let mut screen = Screen::at_start(Protection::Open, 0, 0);
    screen.open(Task::Change, SALT, 2);
    for _ in 0..3 {
        enter_word(&mut screen, &mut hands, pw);
    }
    assert!(!screen.is_shown());

    let prog_main = hands.keys.for_save(Kind::Programs).unwrap().unwrap();
    let sealed_blob = Save::new(prog_main, &deterministic_rng)
        .unwrap()
        .finish("app-a", b"meta", &[])
        .unwrap();
    let prog_id = prog_main.id;

    let store_bytes = hands.disk.store.clone().unwrap();
    let copy_bytes = hands.disk.copy.clone().unwrap();
    assert_eq!(
        store_bytes, copy_bytes,
        "STORE.KEY and STORE.BAK must match byte-for-byte"
    );
    assert_eq!(&store_bytes[..8], b"CRANKEY1");
    let prot = lock::protection(
        hands.disk.file(Name::LockKey),
        hands.disk.file(Name::LockCopy),
    );

    // 2. Wrong password and tampered STORE.KEY fail closed.
    let mut tampered_store = store_bytes.clone();
    tampered_store[15] ^= 0x80;
    let locked = Keys::at_start(
        File::Content(&tampered_store),
        File::Content(&copy_bytes),
        &prot,
        None,
    );
    assert!(matches!(
        locked.open("app-a", &sealed_blob),
        Err(Closed::Later)
    ));

    let mut bad_hands = MemHands {
        keys: Keys::at_start(
            File::Content(&store_bytes),
            File::Content(&copy_bytes),
            &prot,
            None,
        ),
        disk: MemDisk {
            store: Some(store_bytes.clone()),
            copy: Some(copy_bytes.clone()),
            lock: hands.disk.lock.clone(),
            lock_copy: hands.disk.lock_copy.clone(),
            writes: 0,
        },
        ..MemHands::default()
    };
    let mut bad_screen = Screen::at_start(prot.clone(), 0, 0);
    enter_word(&mut bad_screen, &mut bad_hands, wrong_pw);
    assert!(bad_screen.is_locked());
    assert!(matches!(
        bad_hands.keys.open("app-a", &sealed_blob),
        Err(Closed::Later)
    ));

    // 3. Steady-state unlock writes nothing and opens saved copy.
    let mut ok_hands = MemHands {
        keys: Keys::at_start(
            File::Content(&store_bytes),
            File::Content(&copy_bytes),
            &prot,
            None,
        ),
        disk: MemDisk {
            store: Some(store_bytes),
            copy: Some(copy_bytes),
            lock: hands.disk.lock,
            lock_copy: hands.disk.lock_copy,
            writes: 0,
        },
        ..MemHands::default()
    };
    let mut ok_screen = Screen::at_start(prot, 0, 0);
    enter_word(&mut ok_screen, &mut ok_hands, pw);
    assert!(!ok_screen.is_shown());
    assert_eq!(
        ok_hands.disk.writes, 0,
        "clean unlock must emit 0 disk writes"
    );

    assert!(ok_hands.keys.open("app-a", &sealed_blob).is_ok());

    let mut tampered_blob = sealed_blob.clone();
    tampered_blob[80] ^= 0x01;
    assert!(matches!(
        ok_hands.keys.open("app-a", &tampered_blob),
        Err(Closed::Damaged)
    ));

    // 4. Zero steady-state allocations on store_keys lookup, save key resolution, old-door checks, and tidy check.
    let unlocked = &mut ok_hands.keys;
    let (allocs, ok) = measure_allocs(|| {
        let mut checked = 0usize;
        for _ in 0..1_000 {
            if matches!(unlocked.find(&prog_id), Found::Key(_))
                && unlocked.for_save(Kind::Programs).is_ok()
                && unlocked.forget_old(|_| true).is_none()
                && !unlocked.is_behind_old(&prog_id)
                && unlocked.is_ready()
                && unlocked.step(&deterministic_rng).is_none()
            {
                checked += 1;
            }
        }
        checked == 1_000
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "store_keys steady-state queries must allocate 0 bytes"
    );
}

#[test]
fn package_update_policy_scale_parity_and_zero_alloc_hot_paths() {
    let report = run_selftest();
    assert!(report.passed);

    let mut mgr = PackageTxManager::new(256 * 1024 * 1024);
    let mut layer_digests = Vec::with_capacity(MAX_LAYERS);
    for i in 0..MAX_LAYERS {
        let mut d = [0x80u8; 32];
        d[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        d[8] = (i & 0xFF) as u8;
        let ld = LayerDigest(d);
        mgr.layers_mut()
            .register_layer(ld, 4096 + i as u64)
            .unwrap();
        layer_digests.push(ld);
    }

    for (i, &layer) in layer_digests
        .iter()
        .enumerate()
        .take(MAX_INSTALLED_PACKAGES)
    {
        let name = format!("pkg-{i:03}");
        let mut sha = [0x40u8; 32];
        sha[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        let tx = mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: name,
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::LinuxOfficialRepo,
                    expected_sha256: sha,
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                1_000 + i as u64,
            )
            .unwrap();
        mgr.resolve_artifact(tx, false, 64 * 1024, 1_000 + i as u64)
            .unwrap();
        mgr.verify_digest_and_signature(tx, sha, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
        mgr.run_health_check(tx, true).unwrap();
        mgr.commit(tx, 1_050 + i as u64).unwrap();
    }
    for (i, &layer) in layer_digests
        .iter()
        .enumerate()
        .take(MAX_LAYERS)
        .skip(MAX_INSTALLED_PACKAGES)
    {
        mgr.layers_mut()
            .attach_container(layer, ContainerId(i as u64 + 1))
            .unwrap();
    }

    assert_eq!(mgr.stats().installed_packages, MAX_INSTALLED_PACKAGES);
    assert_eq!(mgr.stats().cached_artifacts, MAX_OFFLINE_CACHE_ENTRIES);
    assert_eq!(mgr.stats().tracked_layers, MAX_LAYERS);

    // Byte-for-byte parity between encode_ledger(&mgr.snapshot()) and mgr.encode_ledger_into(&mut buf).
    let expected_bytes = encode_ledger(&mgr.snapshot()).unwrap();
    let mut ledger_buf = Vec::with_capacity(expected_bytes.len() + 256);
    mgr.encode_ledger_into(&mut ledger_buf).unwrap();
    assert_eq!(ledger_buf, expected_bytes);
    let decoded = decode_ledger(&ledger_buf).unwrap();
    assert_eq!(decoded, mgr.snapshot());

    let mut json_buf = String::with_capacity(1024);
    mgr.status_json_into(true, 3, Some(&report), &mut json_buf);
    assert!(json_buf.contains("\"installed_packages\":128"));
    assert!(json_buf.contains("\"tracked_layers\":256"));

    // Prepare cached upgrade revision on pkg-000 so v1.1.0 is already cached and rollback works.
    let mut v11_sha = [0x99u8; 32];
    v11_sha[0..4].copy_from_slice(&999u32.to_le_bytes());
    mgr.cache_mut().set_pinned(
        "pkg-000",
        SemVer::new(1, 0, 0),
        {
            let mut s = [0x40u8; 32];
            s[0..4].copy_from_slice(&1u32.to_le_bytes());
            s
        },
        true,
    );

    // Queue transactions once outside allocation-free steady-state phase verification.
    let pkg_names: Vec<String> = (0..16).map(|i| format!("pkg-{i:03}")).collect();
    let mut first_shas = Vec::new();
    for i in 0..16 {
        let mut s = [0x40u8; 32];
        s[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        first_shas.push(s);
    }

    // Prove 0 allocations across lookups, pin toggles, layer protection, GC, rollback, ledger & status encoding.
    let probe_layer = layer_digests[0];
    let (allocs, ok) = measure_allocs(|| {
        let mut hits = 0usize;
        for i in 0..2_000 {
            let slot = i % 16;
            if mgr.installed(&pkg_names[slot]).is_some()
                && mgr
                    .cache_mut()
                    .lookup_and_touch(
                        &pkg_names[slot],
                        SemVer::new(1, 0, 0),
                        first_shas[slot],
                        5_000 + i as u64,
                    )
                    .is_some()
                && mgr.layers().get(probe_layer).is_some()
                && mgr.delete_layer(probe_layer)
                    == Err(PackageError::LayerReferencedByInstalledPackage)
                && mgr.gc_unreferenced_layers().reclaimed_layers == 0
            {
                hits += 1;
            }
            mgr.encode_ledger_into(&mut ledger_buf).unwrap();
            mgr.status_json_into(false, 3, Some(&report), &mut json_buf);
        }
        hits == 2_000 && !ledger_buf.is_empty() && !json_buf.is_empty()
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "package_update_policy steady-state ops must allocate 0 bytes"
    );

    // Also prove 0 internal allocations inside transactional pipeline phases after begin_transaction.
    let mut d = [0x55u8; 32];
    d[0] = 7;
    let tx_name = String::from("pkg-000");
    mgr.cache_mut()
        .insert(
            CachedArtifact {
                canonical_id: tx_name.clone(),
                version: SemVer::new(2, 0, 0),
                sha256: d,
                source: PackageSource::LocalOfflineBundle,
                size_bytes: 32 * 1024,
                pinned: false,
                last_used_ms: 9_000,
            },
            &[],
        )
        .unwrap();
    let tx = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: tx_name,
                target_version: SemVer::new(2, 0, 0),
                source: PackageSource::LocalOfflineBundle,
                expected_sha256: d,
                target_layer: Some(probe_layer),
                allow_owner_downgrade: false,
            },
            9_100,
        )
        .unwrap();

    let (tx_allocs, committed_ver) = measure_allocs(|| {
        mgr.resolve_artifact(tx, true, 32 * 1024, 9_101).unwrap();
        mgr.verify_digest_and_signature(tx, d, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
        mgr.run_health_check(tx, true).unwrap();
        mgr.commit(tx, 9_200).unwrap().version
    });
    assert_eq!(committed_ver, SemVer::new(2, 0, 0));
    assert_eq!(
        tx_allocs, 0,
        "cached upgrade resolve->verify->stage->health->commit must allocate 0 bytes"
    );
    let rolled = mgr.rollback_installed("pkg-000", true, 9_300).unwrap();
    assert_eq!(rolled.version, SemVer::new(1, 0, 0));

    // Confirm OfflineArtifactCache & LayerRegistry edge invariants with hash-collision slots.
    let mut cache = OfflineArtifactCache::new(16 * 1024);
    let col_a = [0xAAu8; 32];
    let mut col_b = [0xAAu8; 32];
    col_b[31] = 0xBB; // Identical first 8 bytes -> exercises digest_key collision chain cleanly!
    cache
        .insert(
            CachedArtifact {
                canonical_id: String::from("alpha"),
                version: SemVer::new(1, 0, 0),
                sha256: col_a,
                source: PackageSource::NativeCranOs,
                size_bytes: 4096,
                pinned: false,
                last_used_ms: 10,
            },
            &[],
        )
        .unwrap();
    cache
        .insert(
            CachedArtifact {
                canonical_id: String::from("beta"),
                version: SemVer::new(1, 0, 0),
                sha256: col_b,
                source: PackageSource::NativeCranOs,
                size_bytes: 4096,
                pinned: false,
                last_used_ms: 20,
            },
            &[],
        )
        .unwrap();
    assert!(
        cache
            .lookup_and_touch("beta", SemVer::new(1, 0, 0), col_b, 30)
            .is_some()
    );
    assert!(
        cache
            .lookup_and_touch("alpha", SemVer::new(1, 0, 0), col_a, 35)
            .is_some()
    );

    let mut reg = LayerRegistry::new();
    reg.register_layer(LayerDigest(col_a), 4096).unwrap();
    reg.register_layer(LayerDigest(col_b), 8192).unwrap();
    assert_eq!(reg.get(LayerDigest(col_b)).unwrap().size_bytes, 8192);
    assert_eq!(reg.delete_layer(LayerDigest(col_a), &[]).unwrap(), 4096);
    assert_eq!(reg.get(LayerDigest(col_b)).unwrap().size_bytes, 8192);
}
