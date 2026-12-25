use std::rc::Rc;

use cranos_runtime::image_lease::ImageLeases;
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, CancelDecision, ExitDecision, InstallLifecycle,
    InstallStage, StorageWait, StorageWaitStep, TargetChoice, aur_question, format_elapsed,
    pack_progress, package_list_has_aur, parse_builder_progress_line, parse_job_id_str,
    unpack_progress,
};

#[test]
fn builder_readiness_blocks_missing_stale_and_official_into_aur_shared_image() {
    // 1. Missing builder reports upfront notice and blocks Install.
    let missing = BuilderCapabilities::default();
    assert!(!missing.is_ready());
    let notice = missing.readiness_notice().unwrap();
    assert_eq!(notice, "App Installer needs one more file before it can install programs.");
    assert_eq!(missing.block_reason(false, false, false, false), Some(notice));
    assert!(missing.file_note().contains("pkgbuilder.img"));

    // The page does not call the builder missing while the disk has no answer yet.
    let unknown = BuilderCapabilities { presence: BuilderPresence::Unknown, ..BuilderCapabilities::default() };
    assert!(!unknown.is_ready());
    assert!(!unknown.readiness_notice().unwrap().contains("not installed"));
    assert!(unknown.block_reason(false, false, false, false).is_some());

    // 2. Stale LINUX.CFG entry pointing at a missing disk is NOT treated as ready.
    let stale = BuilderCapabilities {
        presence: BuilderPresence::CatalogMissingDisk,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
        ..BuilderCapabilities::default()
    };
    assert!(!stale.is_ready());
    let notice = stale.readiness_notice().unwrap();
    assert!(!notice.contains("pkgbuilder.img"), "{notice}");
    let file = stale.file_note();
    assert!(file.contains("LINUX.CFG names /cranos/pkgbuilder.img.") && !file.contains("vol0:"), "{file}");
    assert!(stale.block_reason(false, false, false, false).is_some());

    // 3. Builder without AUR marker allows fresh official install, but BLOCKS an official package
    //    added into a shared image that already contains an AUR package (and blocks AUR directly).
    let no_aur = BuilderCapabilities {
        presence: BuilderPresence::Ready,
        supports_names: true,
        supports_list: true,
        supports_aur: false,
        supports_venus: true,
        storage_ready: true,
        guests_stay_in_folder: true,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
        auto_discovered: false,
    };
    assert!(no_aur.is_ready());
    assert!(no_aur.readiness_notice().is_none());
    assert_eq!(no_aur.block_reason(false, false, false, false), None);
    assert_eq!(no_aur.block_reason(false, true, false, false), None);
    // Official install into a shared image with existing AUR packages MUST be blocked!
    let target_list = "firefox official firefox\nkeepassxc-git aur keepassxc\n";
    assert!(package_list_has_aur(target_list));
    let reason = no_aur
        .block_reason(false, true, package_list_has_aur(target_list), false)
        .expect("must block official install into AUR-containing shared image");
    assert!(reason.contains("AUR"));

    // 4. Old STORAGE.CPO (when storage service is running) also blocks official-into-AUR-image.
    let old_storage = BuilderCapabilities {
        supports_aur: true,
        guests_stay_in_folder: false,
        ..no_aur.clone()
    };
    let storage_reason = old_storage
        .block_reason(false, true, true, false)
        .expect("must block when STORAGE.CPO cannot isolate AUR rebuild");
    assert!(storage_reason.contains("STORAGE.CPO"));

    // 5. Full capabilities permit official-into-AUR-image and direct AUR installs.
    let full = BuilderCapabilities {
        supports_aur: true,
        guests_stay_in_folder: true,
        ..no_aur
    };
    assert_eq!(full.block_reason(false, true, true, false), None);
    assert_eq!(full.block_reason(true, true, true, true), None);
}

#[test]
fn progress_parser_maps_trusted_stages_and_ignores_untrusted_text() {
    assert_eq!(
        parse_builder_progress_line(
            b"[pkgbuilder] starting firefox (official, out=/host/pkgout)\n"
        ),
        Some((InstallStage::Preparing, 0))
    );
    assert_eq!(
        parse_builder_progress_line(b"[pkgbuilder] downloading 14 official package(s)...\r\n"),
        Some((InstallStage::Downloading, 14))
    );
    assert_eq!(
        parse_builder_progress_line(b"[pkgbuilder] building 2 AUR package(s)...\n"),
        Some((InstallStage::BuildingAur, 2))
    );
    assert_eq!(
        parse_builder_progress_line(b"[pkgbuilder] packaging pkg_firefox via arch_pkg.py...\n"),
        Some((InstallStage::Packaging, 0))
    );
    assert_eq!(
        parse_builder_progress_line(b"[pkgbuilder] writing /host/pkgout/pkg_firefox.img...\n"),
        Some((InstallStage::Saving, 0))
    );
    assert_eq!(
        parse_builder_progress_line(b"random untrusted pkgbuild stdout line\n"),
        None
    );
    assert_eq!(
        parse_builder_progress_line(b"[pkgbuilder] arbitrary spoofed text\n"),
        None
    );

    let packed = pack_progress(InstallStage::Downloading, 14);
    assert_eq!(unpack_progress(packed), (InstallStage::Downloading, 14));
    assert_eq!(format_elapsed(9), "9s");
    assert_eq!(format_elapsed(125), "2m 05s");
    assert_eq!(
        InstallStage::Downloading.describe("firefox", 14, 18),
        "Installing 'firefox': downloading 14 Arch package(s) (18s)"
    );
    assert_eq!(
        InstallStage::Packaging.describe("firefox", 0, 65),
        "Installing 'firefox': Packaging container image (1m 05s)"
    );
}

#[test]
fn cancel_with_late_receipt_keeps_image_reserved_until_stop_and_retry_alone_publishes() {
    // Models the exact Codex race from MULTIWINDOW_ARCH_DIALOG.md / turn 4260:
    // 1. Start install J1 into shared image `pkg_shared.img` (holding an ImageLeases replacement).
    // 2. Cancel J1 before publication even though builder J1 wrote a valid `ok: true` receipt.
    // 3. While builder J1 is still running, `pkg_shared.img` stays reserved (cannot open or retry).
    // 4. Once builder J1 stops, lifecycle returns CleanUpCancelled (MUST skip finish_install!),
    //    leaving old image & saved settings untouched, then releases the image lock on cleanup.
    // 5. Retry J2 for the same app & shared image succeeds; stale Cancel(J1) is ignored;
    //    once J2 enters Publishing, Cancel(J2) is rejected; J2 alone publishes.
    let shared_img = "/vol0/cranos/images/pkg_shared.img";
    let mut leases = ImageLeases::new();
    let mut lifecycle: InstallLifecycle<Rc<String>> = InstallLifecycle::new();

    // Existing apps in `pkg_shared.img` keep their saved settings until a retry publishes.
    let mut published_settings = String::from("original-shared-settings");
    let mut published_job_ids: Vec<u64> = Vec::new();

    // --- Attempt 1: J1 ---
    let j1 = 101u64;
    leases.replace(shared_img, j1).unwrap();
    lifecycle
        .begin(
            j1,
            String::from("keepassxc"),
            1_000,
            Rc::new(String::from(shared_img)),
        )
        .unwrap();
    lifecycle.update_progress(j1, InstallStage::Downloading, 8);
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Downloading);
    assert!(lifecycle.active().unwrap().stage.can_cancel());

    // Simulate builder J1 finishing its work and writing a valid `CRANINST.OK (ok=true, job_id=J1)`,
    // while Cancel(J1) wins BEFORE `poll_exit` enters Publishing!
    let late_receipt_ok_for_j1 = true;
    // Zero or mismatched job IDs must leave J1 running.
    assert!(lifecycle.request_cancel(0).is_err());
    assert!(lifecycle.request_cancel(999_999).is_err());
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Downloading);

    let cancel = lifecycle.request_cancel(j1).unwrap();
    assert!(matches!(
        cancel,
        CancelDecision::StopBuilder { job_id: 101, .. }
    ));
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Cancelling);
    assert!(!lifecycle.active().unwrap().stage.can_cancel());

    // While builder J1 has NOT exited yet:
    // - poll_exit stays Wait
    // - image stays reserved in ImageLeases (cannot open or start J2)
    // - lifecycle refuses to start retry J2
    assert_eq!(lifecycle.poll_exit(true, false), ExitDecision::Wait);
    assert!(leases.open(shared_img).is_err());
    assert!(leases.replace(shared_img, 202).is_err());
    assert!(
        lifecycle
            .begin(
                202,
                String::from("keepassxc"),
                2_000,
                Rc::new(String::from(shared_img))
            )
            .is_err()
    );

    // Builder J1 stops -> CleanUpCancelled (MUST NOT publish even though late_receipt_ok_for_j1 is true).
    match lifecycle.poll_exit(false, false) {
        ExitDecision::CleanUpCancelled {
            job_id, package, ..
        } => {
            assert_eq!(job_id, j1);
            assert_eq!(package, "keepassxc");
            assert!(late_receipt_ok_for_j1);
            // Host skips finish_install, removes staging folder, then drops lock via finish_cleanup.
            lifecycle.finish_cleanup(j1).unwrap();
            leases.end_replace(j1);
        }
        other => panic!("expected CleanUpCancelled for J1, got {other:?}"),
    }
    assert!(published_job_ids.is_empty());
    assert_eq!(published_settings, "original-shared-settings");
    // Old apps can open `pkg_shared.img` cleanly again after J1 stops.
    leases.open(shared_img).unwrap();
    leases.close(shared_img);

    // --- Attempt 2: Retry J2 for the exact same package & shared image ---
    let j2 = 202u64;
    leases.replace(shared_img, j2).unwrap();
    lifecycle
        .begin(
            j2,
            String::from("keepassxc"),
            3_000,
            Rc::new(String::from(shared_img)),
        )
        .unwrap();

    // A stale Cancel carrying J1 (or zero) must NEVER cancel J2!
    assert!(lifecycle.request_cancel(0).is_err());
    assert!(lifecycle.request_cancel(j1).is_err());
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Starting);

    // Progress updates from J1 are also ignored while J2 is active.
    lifecycle.update_progress(j1, InstallStage::Saving, 0);
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Starting);
    lifecycle.update_progress(j2, InstallStage::Packaging, 0);
    assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Packaging);

    // Original settings remain intact while J2 has not published yet.
    assert_eq!(published_settings, "original-shared-settings");

    // Builder J2 exits cleanly -> enters Publishing, disabling Cancel.
    match lifecycle.poll_exit(false, false) {
        ExitDecision::Publish { job_id, .. } => {
            assert_eq!(job_id, j2);
            assert_eq!(lifecycle.active().unwrap().stage, InstallStage::Publishing);
            assert!(!lifecycle.active().unwrap().stage.can_cancel());
            // Cancel once publication starts is rejected.
            assert!(lifecycle.request_cancel(j2).is_err());
            // Now publish succeeds.
            published_job_ids.push(j2);
            published_settings = String::from("updated-shared-settings-with-keepassxc");
            lifecycle.finish_cleanup(j2).unwrap();
            leases.end_replace(j2);
        }
        other => panic!("expected Publish for J2, got {other:?}"),
    }

    assert_eq!(published_job_ids, vec![j2]);
    assert_eq!(published_settings, "updated-shared-settings-with-keepassxc");
    assert!(lifecycle.active().is_none());
}

#[test]
fn closing_builder_window_externally_skips_publication() {
    let mut lifecycle: InstallLifecycle<()> = InstallLifecycle::new();
    lifecycle.begin(77, String::from("vlc"), 100, ()).unwrap();
    // Builder guest was cancelled via window close (`builder_aborted = true`) even without
    // clicking the Installer's Cancel button -> MUST discard any receipt and skip finish_install.
    assert_eq!(
        lifecycle.poll_exit(false, true),
        ExitDecision::CleanUpCancelled {
            job_id: 77,
            package: String::from("vlc"),
            payload: (),
        }
    );
    lifecycle.finish_cleanup(77).unwrap();
    assert!(lifecycle.active().is_none());
}

#[test]
fn cancel_job_id_decimal_string_parser_preserves_full_u64_and_rejects_bad_values() {
    assert_eq!(parse_job_id_str("1"), Ok(1));
    assert_eq!(parse_job_id_str("18446744073709551615"), Ok(u64::MAX));
    // Rejects zero, empty, negative, whitespace, hex, non-digits, and u64 overflow.
    for bad in [
        "",
        "0",
        "-1",
        " 12",
        "12 ",
        "0x10",
        "abc",
        "18446744073709551616",
    ] {
        assert!(parse_job_id_str(bad).is_err(), "should reject {bad:?}");
    }
}

#[test]
fn choice_of_a_container_ends_with_the_install() {
    let mut target = TargetChoice::new();
    target.choose(Some(String::from("firefox")));
    // Another package from the repositories of Arch keeps the choice until the install.
    target.package_selected(false);
    assert_eq!(target.container(), Some("firefox"));
    assert!(target.install_pressed(false, false));
    assert_eq!(target.container(), Some("firefox"));
    target.install_ended();
    assert_eq!(target, TargetChoice::new());
}

#[test]
fn package_from_the_aur_starts_with_a_new_container() {
    let mut target = TargetChoice::new();
    target.choose(Some(String::from("firefox")));
    target.package_selected(true);
    assert_eq!(target.container(), None);
    // A new container has no other programs, so there is no question.
    assert!(target.install_pressed(true, false));
    assert!(!target.asks());
}

#[test]
fn package_from_the_aur_joins_a_container_only_after_the_question() {
    let mut target = TargetChoice::new();
    target.package_selected(true);
    target.choose(Some(String::from("firefox")));
    // The button of the question does not exist yet.
    assert!(!target.install_pressed(true, true));
    assert!(target.asks());
    // A double click on the first button does not answer the question.
    assert!(!target.install_pressed(true, false));
    assert!(target.asks());
    assert!(target.install_pressed(true, true));
    assert!(!target.asks());

    // Another container or another package takes the question away.
    for change in [
        |target: &mut TargetChoice| target.choose(Some(String::from("office"))),
        |target: &mut TargetChoice| target.choose(None),
        |target: &mut TargetChoice| target.package_selected(false),
        |target: &mut TargetChoice| target.install_ended(),
    ] {
        target.choose(Some(String::from("firefox")));
        assert!(!target.install_pressed(true, false));
        change(&mut target);
        assert!(!target.asks());
    }
}

#[test]
fn question_names_the_programs_of_the_container() {
    let ask = |programs: &[&str]| aur_question("google-chrome", programs, "Firefox Container");
    assert_eq!(
        ask(&["Firefox", "KeePassXC"]),
        "google-chrome from the AUR can change Firefox and KeePassXC. Install into Firefox Container?"
    );
    assert!(ask(&["Firefox"]).contains("change Firefox. Install"));
    assert!(ask(&["A", "B", "C"]).contains("change A, B and C. Install"));
    assert!(ask(&["A", "B", "C", "D", "E"]).contains("change A, B, C and 2 more. Install"));
    assert!(ask(&[]).contains("change every program in this container. Install"));
}

#[test]
fn an_install_waits_for_the_storage_service_without_a_second_click() {
    let wait = |started_ns| Some(StorageWait { job_id: 7, package: String::from("yay"), started_ns, payload: "opts" });
    let limit = StorageWait::<&str>::LIMIT_NS;
    let mut slot = wait(100);
    assert_eq!(StorageWait::step(&mut slot, false, true, 200), StorageWaitStep::Wait);
    assert!(slot.is_some());
    assert_eq!(StorageWait::step(&mut slot, true, true, 300), StorageWaitStep::Install("opts"));
    // The install starts once.
    assert_eq!(StorageWait::step(&mut slot, true, true, 400), StorageWaitStep::Wait);

    let mut slot = wait(100);
    let ended = StorageWait::step(&mut slot, false, false, 200);
    assert_eq!(
        ended,
        StorageWaitStep::Failed(String::from("Cannot install 'yay': the storage service did not start."))
    );
    assert!(slot.is_none());

    let mut slot = wait(100);
    assert_eq!(StorageWait::step(&mut slot, false, true, limit + 99), StorageWaitStep::Wait);
    let late = StorageWait::step(&mut slot, false, true, limit + 100);
    assert!(matches!(late, StorageWaitStep::Failed(text) if text.contains("not ready after 60 s")));

    let mut slot = wait(100);
    assert_eq!(StorageWait::cancel(&mut slot, 8), None);
    assert_eq!(StorageWait::cancel(&mut slot, 7), Some(String::from("yay")));
    assert_eq!(StorageWait::step(&mut slot, true, true, 200), StorageWaitStep::Wait);

    let shown = InstallStage::StartingStorage;
    assert_eq!(InstallStage::from_u8(shown as u8), Some(shown));
    assert_eq!(shown.describe("yay", 0, 3), "Installing 'yay': Starting the storage service (3s)");
}
