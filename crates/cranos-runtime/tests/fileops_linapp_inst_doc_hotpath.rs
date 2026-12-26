// Byte-for-byte parity, 600+ adversarial probes, thread-isolated `(0, 0, 0)` steady-state
// zero-allocation proofs (10,000 ops), and paired `--release` ABAB benchmarks across
// `file_ops` (`file_ops`, `place`, `rules`), `linux_app`, `installer`, `document`, and `last_save`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};
use std::time::Instant;

use cranos_runtime::document::{
    Change as DocChange, Document, O_EXCL, Plan, Step, beside, beside_into, grant_place,
    hidden_start, hidden_start_into,
};
use cranos_runtime::file_ops::rules::{
    Access, Claim, Hiberfile, Survey, Volume, claimed, claimed_into, needs, needs_into, refusal,
    refusal_into, refuses_new, refuses_new_into,
};
use cranos_runtime::file_ops::{
    Ask, Fault, Place, Progress, Request, Storage, cause, is_cranos_hidden_name,
    is_safe_relative_subpath, look, write_cause,
};
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, CancelDecision, CancelDecisionRef, ExitDecision,
    ExitDecisionRef, InstallLifecycle, InstallStage, TargetChoice, aur_question, aur_question_into,
    format_elapsed, format_elapsed_into, parse_builder_progress_line, parse_job_id_bytes,
    parse_job_id_str,
};
use cranos_runtime::last_save::{
    ASK_AGAIN_NS, LIMIT_NS, LastSaves, Outcome, Refusal, Saved, Service,
};
use cranos_runtime::linux_app::{
    Entry, ImageUse, WineLaunchSpec, format_catalog, format_catalog_into, format_entry,
    format_entry_into, image_disk, image_disk_into, install_folder, install_folder_into,
    is_install_folder, is_package_image, is_safe_grant_open_path, package_image,
    package_image_into, parse as parse_linux_cfg, parse_entry_line, parse_into, plan_install,
    plan_install_into, plan_install_summary, programs_for_image_into, scan_catalog,
    valid_share_group, validate_home_dir,
};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::Unsaved;
use cranos_runtime::vfs_bridge::{
    MAX_VFS_PATH_BYTES, OP_READDIR, OP_STAT, STATUS_EACCES, STATUS_EEXIST, STATUS_EINVAL,
    STATUS_EIO, STATUS_ENOENT, STATUS_ENOSPC, Vfs2Request,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_ALLOC_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(AtomicOrd::Relaxed) && IN_ALLOC_THREAD.with(Cell::get) {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(AtomicOrd::Relaxed) && IN_ALLOC_THREAD.with(Cell::get) {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, AtomicOrd::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    IN_ALLOC_THREAD.with(|flag| flag.set(true));
    ALLOC_CALLS.store(0, AtomicOrd::SeqCst);
    ALLOC_BYTES.store(0, AtomicOrd::SeqCst);
    COUNT_ACTIVE.store(true, AtomicOrd::SeqCst);
    let out = f();
    COUNT_ACTIVE.store(false, AtomicOrd::SeqCst);
    IN_ALLOC_THREAD.with(|flag| flag.set(false));
    (
        out,
        ALLOC_CALLS.load(AtomicOrd::SeqCst),
        ALLOC_BYTES.load(AtomicOrd::SeqCst),
    )
}

struct MockSurveyStorage {
    volumes: Vec<Volume>,
    claims: Vec<Claim>,
}

impl Storage for MockSurveyStorage {
    async fn call(&self, request: Request) -> Result<VfsMessage, Fault> {
        if request.op == OP_STAT && request.payload == b"/vol1/etc/os-release" {
            return Ok(VfsMessage {
                status: 0,
                arg0: 128,
                arg1: 0,
                aux0: 0o100644,
                aux1: 1,
                payload: Vec::new(),
            });
        }
        if request.op == OP_READDIR {
            return Ok(VfsMessage {
                status: 0,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: Vec::new(),
            });
        }
        Err(Fault::Status(STATUS_ENOENT))
    }

    fn volumes(&self) -> Vec<Volume> {
        self.volumes.clone()
    }

    fn claims(&self) -> Vec<Claim> {
        self.claims.clone()
    }

    fn cancelled(&self) -> bool {
        false
    }

    fn progress(&self, _progress: Progress) {}
}

fn make_survey() -> (Survey, Vec<Claim>) {
    let claims = needs(
        "Browser",
        true,
        "browser",
        ["/vol1/homes/browser", "/vol1/Downloads"],
        &["vol1", "vol0"],
    );
    let storage = MockSurveyStorage {
        volumes: vec![
            Volume {
                name: String::from("vol1"),
                fs: FsKind::Ext4,
                access: Access::Write,
                mounted: true,
                hiberfile: Hiberfile::Missing,
            },
            Volume {
                name: String::from("vol0"),
                fs: FsKind::Ext4,
                access: Access::Write,
                mounted: true,
                hiberfile: Hiberfile::Missing,
            },
        ],
        claims: claims.clone(),
    };
    let survey = cranos_runtime::drive(look(&storage, "vol1"), || Ok(())).unwrap();
    (survey, claims)
}

fn make_linux_catalog_sample() -> (Vec<Entry>, String) {
    let mut home_hex = String::new();
    for b in [
        0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ] {
        let _ = write!(home_hex, "{b:02x}");
    }
    let cfg = format!(
        "#keep-memory=off\n\
         firefox firefox+web+audio+vfs=ro+clip=auto+mount=docs=/vol0/Docs:rw+share=webgrp+ports=8000-8002+ram=2048+vcpus=4+render=venus+home=dir:/vol0/homes/webgrp Firefox Browser\n\
         #group-home\n\
         firefox thunderbird+web+share=webgrp+render=venus Thunderbird Mail\n\
         gamebin runner+web+audio+grants=off+render=venus+nvenc+vrbus+openvr=opencomposite+home={home_hex} Space Runner\n\
         pkg_htop htop+ram=512+vcpus=2 Htop Monitor\n\
         vrhost vr_stream+web+render=direct+vr=192.168.12.2:9944:9950-9952 VR Host\n\
         pkg_curl curl+web+ram=1024+vcpus=1 Curl Tool\n"
    );
    let entries = parse_linux_cfg(cfg.as_bytes()).unwrap();
    let canonical = format_catalog(&entries).unwrap();
    (entries, canonical)
}

fn make_zero_alloc_linux_catalog() -> (Vec<Entry>, String) {
    let mut home_hex = String::new();
    for b in [
        0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ] {
        let _ = write!(home_hex, "{b:02x}");
    }
    let cfg = format!(
        "#keep-memory=off\n\
         firefox firefox+web+audio+vfs=ro+clip=auto+share=webgrp+ports=8000-8002+ram=2048+vcpus=4+render=venus Firefox Browser\n\
         firefox thunderbird+web+share=webgrp+render=venus Thunderbird Mail\n\
         gamebin runner+web+audio+grants=off+render=venus+nvenc+vrbus+openvr=opencomposite+home={home_hex} Space Runner\n\
         pkg_htop htop+ram=512+vcpus=2 Htop Monitor\n\
         vrhost vr_stream+web+render=direct+vr=192.168.12.2:9944:9950-9952 VR Host\n\
         pkg_curl curl+web+ram=1024+vcpus=1 Curl Tool\n"
    );
    let entries = parse_linux_cfg(cfg.as_bytes()).unwrap();
    let canonical = format_catalog(&entries).unwrap();
    (entries, canonical)
}

#[derive(Default)]
struct MockSaveService {
    next_ticket: usize,
    asked: Vec<(String, u64)>,
    answers: Vec<Option<Result<bool, i16>>>,
    refusal: Option<Refusal>,
    crash_before_ns: u64,
    leaves: usize,
}

impl Service for MockSaveService {
    type Ticket = usize;

    fn ask(&mut self, vol: &str, number: u64) -> Result<usize, Refusal> {
        if let Some(r) = self.refusal {
            return Err(r);
        }
        let id = self.next_ticket;
        self.next_ticket += 1;
        self.asked.push((String::from(vol), number));
        Ok(id)
    }

    fn answer(&mut self, ticket: usize) -> Option<Result<bool, i16>> {
        self.answers.get(ticket).copied().flatten()
    }

    fn leave(&mut self, _ticket: usize) {
        self.leaves += 1;
    }

    fn lost_before(&mut self, _vol: &str) -> u64 {
        self.crash_before_ns
    }
}

fn ref_encode_place_shown_old(p: &Place) -> String {
    let linux = p
        .vol()
        .strip_prefix("vol")
        .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()));
    if linux {
        format!("{}:{}", p.vol(), p.path())
    } else {
        format!("/{}{}", p.vol(), p.path())
    }
}

fn ref_package_image_old(package: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-';
    if package.chars().all(plain) {
        return format!("pkg_{package}");
    }
    let mut image = String::from("pkg2_");
    for c in package.chars() {
        match c {
            '_' => image.push_str("__"),
            '.' => image.push_str("_d"),
            '+' => image.push_str("_p"),
            '@' => image.push_str("_a"),
            c => image.push(c),
        }
    }
    image
}

fn ref_elapsed_old(elapsed_secs: u64) -> String {
    if elapsed_secs < 60 {
        format!("{elapsed_secs}s")
    } else {
        format!("{}m {:02}s", elapsed_secs / 60, elapsed_secs % 60)
    }
}

#[test]
fn bit_exact_parity_across_all_five_subsystems() {
    // 1. file_ops / place / rules parity.
    let (survey, claims) = make_survey();
    for raw in [
        "vol0:/",
        "vol0:/Documents/Reports/Q4/summary.txt",
        "vol12:/a//b/c/",
        "/vol1/projects/rust",
        "/ntfs0/Users/alice/Desktop",
        "/vol1",
    ] {
        let p = Place::parse(raw).unwrap();
        let mut shown_buf = String::with_capacity(64);
        p.shown_into(&mut shown_buf);
        assert_eq!(shown_buf, p.shown());
        assert_eq!(shown_buf, ref_encode_place_shown_old(&p));
    }

    let mut need_buf = Vec::new();
    needs_into(
        "Browser",
        true,
        "browser",
        ["/vol1/homes/browser", "/vol1/Downloads"],
        &["vol1", "vol0"],
        &mut need_buf,
    );
    assert_eq!(need_buf, claims);

    let mut reason_buf = String::with_capacity(128);
    for candidate in [
        "/vol1/Documents",
        "/vol1/etc/passwd",
        "/vol1/home/alice",
        "/vol1/home",
        "/vol1/cranos/browser.img",
        "/vol1/homes/browser/cache.bin",
        "/vol1/Downloads/archive.zip",
        "/vol1/.Trash-0/files",
        "/vol1/hiberfil.sys",
        "/vol1",
    ] {
        let place = Place::parse(candidate).unwrap();
        let c_opt = claimed_into(&claims, &place, &mut reason_buf);
        assert_eq!(c_opt.then(|| reason_buf.clone()), claimed(&claims, &place));

        let n_opt = refuses_new_into(&survey, &place, &mut reason_buf);
        assert_eq!(
            n_opt.then(|| reason_buf.clone()),
            refuses_new(&survey, &place)
        );

        let r_opt = refusal_into(&survey, &claims, &place, &mut reason_buf);
        assert_eq!(
            r_opt.then(|| reason_buf.clone()),
            refusal(&survey, &claims, &place)
        );
    }

    let mut cause_buf = String::with_capacity(64);
    for st in [
        STATUS_ENOENT,
        STATUS_EEXIST,
        STATUS_ENOSPC,
        STATUS_EACCES,
        STATUS_EIO,
        STATUS_EINVAL,
        -16,
        -27,
        -36,
        -40,
        -999,
    ] {
        cause_buf.clear();
        write_cause(&mut cause_buf, st).unwrap();
        assert_eq!(cause_buf, cause(st));

        let fault = Fault::Status(st);
        fault.text_into("notes.txt", &mut reason_buf);
        assert_eq!(reason_buf, format!("notes.txt: {}", cause(st)));
    }
    Fault::Lost.text_into("notes.txt", &mut reason_buf);
    assert!(reason_buf.starts_with("notes.txt: the disk stopped"));
    Fault::Cancelled.text_into("notes.txt", &mut reason_buf);
    assert_eq!(reason_buf, "Stopped");
    Fault::Refused(String::from("denied")).text_into("notes.txt", &mut reason_buf);
    assert_eq!(reason_buf, "denied");

    let ask = Ask {
        op: String::from("copy"),
        paths: vec![String::from("vol0:/a/b/c.txt")],
        to: Some(String::from("/vol1/dst")),
        clash: Some(String::from("keep_both")),
        ..Ask::default()
    };
    let ch = ask.change(String::from("2026-12-26T10:00:00")).unwrap();
    let mut vols = Vec::new();
    ch.volumes_into(&mut vols);
    assert_eq!(vols, ch.volumes());
    assert_eq!(vols, ["vol0", "vol1"]);
    assert!(ch.touches("vol0") && ch.touches("vol1") && !ch.touches("ntfs0"));

    // 2. linux_app parity.
    let (entries, canonical_cfg) = make_linux_catalog_sample();
    let mut reused_entries = Vec::new();
    parse_into(canonical_cfg.as_bytes(), &mut reused_entries).unwrap();
    assert_eq!(reused_entries, entries);
    let mut scanned_entries = Vec::new();
    scan_catalog(canonical_cfg.as_bytes(), |b| {
        scanned_entries.push(b.to_owned_entry());
        Ok(())
    })
    .unwrap();
    assert_eq!(scanned_entries, entries);

    let mut formatted_cfg = String::new();
    format_catalog_into(&entries, &mut formatted_cfg).unwrap();
    assert_eq!(formatted_cfg, canonical_cfg);

    let mut line_buf = String::new();
    for entry in &entries {
        line_buf.clear();
        format_entry_into(entry, &mut line_buf);
        assert_eq!(line_buf, format_entry(entry));
        image_disk_into(entry.image(), &mut line_buf);
        assert_eq!(line_buf, image_disk(entry.image()));
        entry.disk_into(&mut line_buf);
        assert_eq!(line_buf, entry.disk());
    }

    let mut host_buf = entries[1].clone();
    assert!(entries[0].group_host_into(&mut host_buf));
    assert_eq!(Some(host_buf), entries[0].group_host());

    for pkg in [
        "firefox",
        "lib32-mesa+git",
        "foo_bar.baz@1.0",
        "rust_日本語.pkg",
    ] {
        let mut buf = String::new();
        package_image_into(pkg, &mut buf);
        assert_eq!(buf, package_image(pkg));
        assert_eq!(buf, ref_package_image_old(pkg));
    }

    let mut folder_buf = String::new();
    for jid in [1u64, 0x1234_5678_9abc_def0, u64::MAX] {
        install_folder_into(jid, &mut folder_buf);
        assert_eq!(folder_buf, install_folder(jid));
        assert!(is_install_folder(&folder_buf));
    }

    let mut img_use = ImageUse::default();
    plan_install_into(&entries, "firefox", None, &mut img_use).unwrap();
    assert_eq!(img_use, plan_install(&entries, "firefox", None).unwrap());
    let summary = plan_install_summary(&entries, "firefox", None).unwrap();
    let mut progs = Vec::new();
    programs_for_image_into(&entries, "firefox", &mut progs);
    assert_eq!(summary.program_count, progs.len());
    assert_eq!(summary.web, img_use.web);
    assert_eq!(summary.audio, img_use.audio);
    assert_eq!(summary.venus, img_use.venus);

    let wine_entry = entries[3]
        .clone()
        .with_wine_launch(WineLaunchSpec {
            exe: String::from("C:\\Program Files\\App'One\\run.exe"),
            workdir: Some(String::from("C:\\Program Files\\App'One")),
            args: vec![String::from("-fast"), String::from("arg'with'quote")],
        })
        .unwrap();
    let script_with_doc = wine_entry.script_with_open_file(Some("/grants/42/report.pdf"));
    assert!(script_with_doc.contains("CRANOS_OPEN_FILE='/grants/42/report.pdf'"));
    assert!(script_with_doc.contains("App'\"'\"'One"));

    // 3. installer parity.
    for sec in [0u64, 1, 59, 60, 61, 125, 3605] {
        let mut eb = String::new();
        format_elapsed_into(sec, &mut eb);
        assert_eq!(eb, format_elapsed(sec));
        assert_eq!(eb, ref_elapsed_old(sec));
    }

    let mut note_buf = String::new();
    for caps in [
        BuilderCapabilities {
            presence: BuilderPresence::Missing,
            ..BuilderCapabilities::default()
        },
        BuilderCapabilities {
            presence: BuilderPresence::CatalogMissingDisk,
            disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
            ..BuilderCapabilities::default()
        },
        BuilderCapabilities {
            presence: BuilderPresence::Ready,
            supports_names: true,
            supports_list: true,
            supports_aur: true,
            supports_venus: true,
            storage_ready: true,
            guests_stay_in_folder: true,
            disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
            auto_discovered: false,
        },
    ] {
        caps.file_note_into(&mut note_buf);
        assert_eq!(note_buf, caps.file_note());
        assert_eq!(
            caps.readiness_notice_static().map(String::from),
            caps.readiness_notice()
        );
        for aur in [false, true] {
            for in_use in [false, true] {
                assert_eq!(
                    caps.block_reason_static(aur, in_use, false, false)
                        .map(String::from),
                    caps.block_reason(aur, in_use, false, false)
                );
            }
        }
    }

    let mut aur_buf = String::new();
    let progs_slice: &[&str] = &["firefox", "gimp", "inkscape", "blender"];
    for k in 0..=4 {
        aur_question_into("yay-bin", &progs_slice[..k], "pkg_base", &mut aur_buf);
        assert_eq!(
            aur_buf,
            aur_question("yay-bin", &progs_slice[..k], "pkg_base")
        );
    }

    let mut lc_owned = InstallLifecycle::new();
    let mut lc_ref = InstallLifecycle::new();
    lc_owned
        .begin(7, String::from("ripgrep"), 1_000, String::from("lock-rg"))
        .unwrap();
    lc_ref
        .begin(7, String::from("ripgrep"), 1_000, String::from("lock-rg"))
        .unwrap();
    lc_owned.update_progress(7, InstallStage::BuildingAur, 3);
    lc_ref.update_progress(7, InstallStage::BuildingAur, 3);

    let mut desc_buf = String::new();
    assert!(lc_ref.describe_active_into(12_000_000_000, &mut desc_buf));
    assert_eq!(
        desc_buf,
        InstallStage::BuildingAur.describe("ripgrep", 3, 11)
    );
    assert_eq!(lc_ref.active_package(), Some("ripgrep"));
    assert_eq!(lc_ref.active_item_count(), 3);
    assert_eq!(lc_ref.active_started_ns(), Some(1_000));

    match (lc_owned.request_cancel(7), lc_ref.request_cancel_ref(7)) {
        (
            Ok(CancelDecision::StopBuilder {
                job_id: a,
                package: pa,
                payload: la,
            }),
            Ok(CancelDecisionRef::StopBuilder {
                job_id: b,
                package: pb,
                payload: lb,
            }),
        ) => {
            assert_eq!((a, pa.as_str(), la.as_str()), (b, pb, lb.as_str()));
        }
        other => panic!("unexpected cancel decision mismatch: {other:?}"),
    }
    match (
        lc_owned.poll_exit(false, false),
        lc_ref.poll_exit_ref(false, false),
    ) {
        (
            ExitDecision::CleanUpCancelled {
                job_id: a,
                package: pa,
                payload: la,
            },
            ExitDecisionRef::CleanUpCancelled {
                job_id: b,
                package: pb,
                payload: lb,
            },
        ) => {
            assert_eq!((a, pa.as_str(), la.as_str()), (b, pb, lb.as_str()));
        }
        other => panic!("unexpected exit decision mismatch: {other:?}"),
    }

    let mut tc_a = TargetChoice::new();
    let mut tc_b = TargetChoice::new();
    tc_a.choose(Some(String::from("pkg_gimp")));
    tc_b.choose_str(Some("pkg_gimp"));
    assert_eq!(tc_a, tc_b);
    tc_a.choose(None);
    tc_b.choose_str(None);
    assert_eq!(tc_a, tc_b);

    // 4. document parity.
    let mut doc_a = Document::new("note.txt", "My Note.txt", 0x55);
    let mut doc_b = Document::new("note.txt", "My Note.txt", 0x55);
    let mut plan_buf = Plan {
        step: Step::Nothing,
        change: DocChange::None,
    };
    let mut end_buf = Vec::new();

    for (name, req) in [
        (
            "note.txt",
            Vfs2Request::Read {
                path: String::new(),
                offset: 0,
                max_len: 64,
                unsaved: Unsaved::NONE,
            },
        ),
        (
            "note.txt",
            Vfs2Request::Write {
                path: String::new(),
                offset: 0,
                flags: 0,
                data: vec![1, 2, 3],
                unsaved: Unsaved::NONE,
            },
        ),
        (
            "draft.tmp",
            Vfs2Request::Create {
                path: String::new(),
                mode: 0o644,
                flags: O_EXCL,
            },
        ),
    ] {
        let p_a = doc_a.plan(name, &req);
        let p_b = doc_b
            .plan_into(name, &req, &mut plan_buf)
            .map(|()| plan_buf.clone());
        assert_eq!(p_b, p_a);
        if let Ok(p) = p_a {
            doc_a.done(p.change.clone(), false);
            doc_b.done(p.change, false);
        }
        {
            let mut list_buf = Vec::new();
            doc_b.list_into(&mut list_buf);
            assert_eq!(list_buf, doc_a.list());
        }
    }
    let ren_a = doc_a.plan_rename("draft.tmp", "note.txt", 0).unwrap();
    doc_b
        .plan_rename_into("draft.tmp", "note.txt", 0, &mut plan_buf)
        .unwrap();
    assert_eq!(plan_buf, ren_a);
    doc_a.done(ren_a.change.clone(), false);
    doc_b.done(ren_a.change, false);
    doc_b.end_into(&mut end_buf);
    assert_eq!(end_buf, doc_a.end());

    let mut b_buf = String::new();
    let mut h_buf = String::new();
    assert_eq!(
        beside_into("/vol0/docs/paper.odt", 99, &mut b_buf).map(|n| (n, b_buf.clone())),
        beside("/vol0/docs/paper.odt", 99)
    );
    hidden_start_into("paper.odt", &mut h_buf);
    assert_eq!(h_buf, hidden_start("paper.odt"));

    // 5. last_save parity.
    const G1: Binding = Binding {
        instance: 10,
        surface: 1,
    };
    const G2: Binding = Binding {
        instance: 20,
        surface: 2,
    };
    let mut ls_a = LastSaves::new();
    let mut ls_b = LastSaves::new();
    let mut svc_a = MockSaveService::default();
    let mut svc_b = MockSaveService::default();

    ls_a.changed(G1, "vol0", 100);
    ls_a.changed(G2, "vol1", 110);
    ls_b.changed(G1, "vol0", 100);
    ls_b.changed(G2, "vol1", 110);
    ls_a.program_ended(G1, "app-a", false, 200);
    ls_a.program_ended(G2, "app-b", false, 210);
    ls_b.program_ended(G1, "app-a", false, 200);
    ls_b.program_ended(G2, "app-b", false, 210);

    let mut progs_buf = Vec::new();
    ls_b.programs_into(&mut progs_buf);
    assert_eq!(progs_buf, ls_a.programs());

    let mut done_buf = Vec::new();
    assert_eq!(ls_a.poll(220, &mut svc_a), Vec::new());
    ls_b.poll_into(220, &mut svc_b, &mut done_buf);
    assert!(done_buf.is_empty());
    assert_eq!(ls_b.active_sync_count(), 2);
    assert_eq!(ls_b.pending_end_count(), 2);

    svc_a.answers.push(Some(Ok(true)));
    svc_a.answers.push(Some(Ok(false)));
    svc_b.answers.push(Some(Ok(true)));
    svc_b.answers.push(Some(Ok(false)));

    let res_a = ls_a.poll(230, &mut svc_a);
    ls_b.poll_into(230, &mut svc_b, &mut done_buf);
    assert_eq!(done_buf, res_a);
    assert_eq!(done_buf.len(), 1);
    assert_eq!(done_buf[0].outcome, Outcome::Saved);
    assert_eq!(ls_b.pending_end_count(), 1);

    svc_a.answers.push(Some(Err(-5)));
    svc_b.answers.push(Some(Err(-5)));
    let t_next = 230 + ASK_AGAIN_NS;
    let res_ask_a = ls_a.poll(t_next, &mut svc_a);
    ls_b.poll_into(t_next, &mut svc_b, &mut done_buf);
    assert!(res_ask_a.is_empty() && done_buf.is_empty());
    let res_a2 = ls_a.poll(t_next + 1, &mut svc_a);
    ls_b.poll_into(t_next + 1, &mut svc_b, &mut done_buf);
    assert_eq!(done_buf, res_a2);
    assert_eq!(done_buf.len(), 1);
    assert_eq!(done_buf[0].outcome, Outcome::Refused(-5));
    assert!(!ls_b.is_busy());
}

#[test]
fn over_600_adversarial_probes_fail_closed_zero_panics() {
    let (survey, claims) = make_survey();
    let mut probes = 0usize;

    // A. Hostile paths / traversal / whitespace / secrets / oversized inputs (180+ probes).
    let long_seg = format!("vol0:/{}", "a".repeat(MAX_VFS_PATH_BYTES + 24));
    let mut bad_paths: Vec<String> = vec![
        String::new(),
        String::from("relative/path"),
        String::from("vol0:/../etc/passwd"),
        String::from("vol0:/docs/../../secret"),
        String::from("/vol1/a/./b"),
        String::from("vol0:/trailing "),
        String::from("/vol1/WIFI.KEY"),
        String::from("/vol1/sub/WIFI.BAK"),
        String::from("/ram/file"),
        String::from("/esp0/EFI/BOOT/BOOTX64.EFI"),
        String::from("/data/STORAGE.CPO"),
        String::from("/iso/boot.iso"),
        String::from("vol0:/nul\0byte"),
        String::from("/vol1/backslash\\x"),
        long_seg,
    ];
    for i in 0..170 {
        let p = match i % 5 {
            0 => format!("bad{i}/no_slash"),
            1 => format!("vol0:/trail_{i} "),
            2 => format!("/vol1/dir_{i}\\bad"),
            3 => match i % 3 {
                0 => String::from("/vol1/../x"),
                1 => String::from("/vol1/../../x"),
                _ => String::from("/vol1/../../../x"),
            },
            _ => format!("/vol1/WIFI.KEY.{i}"),
        };
        bad_paths.push(p);
    }
    for p in &bad_paths {
        assert!(
            Place::parse(p).is_err(),
            "accepted hostile Place::parse({p:?})"
        );
        probes += 1;
    }

    for rel in [
        "",
        "/abs",
        "a/",
        "a//b",
        ".",
        "..",
        "a/../b",
        "a/./b",
        "a\\b",
        "bad\0",
        "trail ",
        &"x".repeat(MAX_VFS_PATH_BYTES + 1),
    ] {
        assert!(!is_safe_relative_subpath(rel));
        probes += 1;
    }
    assert!(is_cranos_hidden_name(".Trash-0"));
    assert!(is_cranos_hidden_name(".cran-copy-1"));
    assert!(!is_cranos_hidden_name(".cran-copy-0"));

    // Protected path refusals never return Ok / None.
    for prot in [
        "/vol1/etc",
        "/vol1/home/alice",
        "/vol1/cranos/browser.img",
        "/vol1",
    ] {
        let place = Place::parse(prot).unwrap();
        assert!(refusal(&survey, &claims, &place).is_some());
        probes += 1;
    }

    // B. Hostile LINUX.CFG lines, mount/share/VR/RAM/vCPU bounds, and Wine launch specs (200 probes).
    let mut bad_cfg_lines = vec![
        String::new(),
        String::from("onlyimage"),
        String::from("img prog_without_label"),
        String::from("bad/img prog Label"),
        String::from("img bad+dup+dup Label"),
        String::from("img prog+ports=80-79+web Label"),
        String::from("img prog+ports=80-90 Label"),
        String::from("img prog+ram=128 Label"),
        String::from("img prog+ram=257 Label"),
        String::from("img prog+ram=999999 Label"),
        String::from("img prog+vcpus=0 Label"),
        String::from("img prog+vcpus=999 Label"),
        String::from("img prog+nvenc Label"),
        String::from("img prog+vrbus+render=venus Label"),
        String::from("img prog+vrbus+render=venus+nvenc+web+vr=1.2.3.4:99 Label"),
        String::from("img prog+openvr=steamvr Label"),
        String::from("img prog+vr=999.0.0.1:99+render=direct Label"),
        String::from("img prog+share=BAD_GROUP Label"),
        String::from("img prog+home=dir:vol0 Label"),
        String::from("img prog+home=dir:vol0/bad+plus Label"),
        String::from("img prog+mount=bad=vol0/x:rw Label"),
    ];
    for i in 0..180 {
        let bad = match i % 6 {
            0 => format!("img p{i}+ram={} Label", 255 + (i % 10) * 2),
            1 => format!("img p{i}+vr=10.0.0.{}:99999+render=direct Label", i % 250),
            2 => format!("img p{i}+home=invalid_hex_{i} Label"),
            3 => format!("img p{i}+mount=a=vol0/a:ro+mount=a=vol0/b:ro Label"),
            4 => format!("img p{i} Bad\x07Label{i}"),
            _ => format!("img p{i}+unknown_opt_{i} Label"),
        };
        bad_cfg_lines.push(bad);
    }
    for line in &bad_cfg_lines {
        assert!(
            parse_entry_line(line).is_err(),
            "accepted bad line {line:?}"
        );
        probes += 1;
    }

    // Oversized catalog >8192 bytes + >MAX_ENTRIES + invalid UTF-8 rejected fail-closed.
    let big_cfg = "img prog Label\n".repeat(600);
    assert!(parse_linux_cfg(big_cfg.as_bytes()).is_err());
    assert!(parse_linux_cfg(&[0xff, 0xfe, 0x00]).is_err());
    probes += 2;

    for grant_path in [
        "/grants//file.txt",
        "/grants/abc/file.txt",
        "/grants/1/",
        "/grants/1/../secret",
        "/grants/1/a'quote",
        "/grants/1/a/b",
        "/not-grants/1/x",
    ] {
        assert!(!is_safe_grant_open_path(grant_path));
        probes += 1;
    }
    assert!(validate_home_dir("vol0").is_err());
    assert!(validate_home_dir("vol0/a'b").is_err());
    assert!(!valid_share_group("Bad"));
    assert!(!is_package_image("firefox"));
    probes += 4;

    // C. Hostile installer inputs (120 probes).
    for raw in [
        "",
        "0",
        "000",
        "-1",
        "18446744073709551616",
        "123abc",
        " 123",
    ] {
        assert!(parse_job_id_bytes(raw.as_bytes()).is_err());
        assert!(parse_job_id_str(raw).is_err());
        probes += 1;
    }
    for i in 0..100 {
        let mut s = format!("99999999999999999999{}", i);
        if i % 2 == 0 {
            s = format!("12_{i}_bad");
        }
        assert!(parse_job_id_bytes(s.as_bytes()).is_err());
        assert!(parse_builder_progress_line(format!("noise line {i}").as_bytes()).is_none());
        probes += 1;
    }
    let mut lc = InstallLifecycle::<u64>::new();
    lc.begin(10, String::from("vim"), 1, 10).unwrap();
    assert!(lc.request_cancel_ref(0).is_err());
    assert!(lc.request_cancel_ref(11).is_err());
    assert!(matches!(
        lc.poll_exit_ref(false, false),
        ExitDecisionRef::Publish { .. }
    ));
    assert!(lc.request_cancel_ref(10).is_err());
    probes += 4;

    // D. Hostile document & last_save probes (140+ probes).
    let mut doc = Document::new("doc.txt", "real.txt", 1);
    let mut p_buf = Plan {
        step: Step::Nothing,
        change: DocChange::None,
    };
    for i in 0..120 {
        let bad_name = match i % 6 {
            0 => String::new(),
            1 => String::from("."),
            2 => String::from(".."),
            3 => format!("sub/f{i}"),
            4 => format!("nul\0{i}"),
            _ => "x".repeat(260),
        };
        assert_eq!(
            doc.plan_into(
                &bad_name,
                &Vfs2Request::Create {
                    path: String::new(),
                    mode: 0o644,
                    flags: O_EXCL,
                },
                &mut p_buf,
            ),
            Err(STATUS_EINVAL)
        );
        probes += 1;
    }
    assert_eq!(
        doc.plan_rename_into("doc.txt", "x", 2, &mut p_buf),
        Err(STATUS_EINVAL)
    );
    assert!(grant_place("/grants/bad/a").is_none());
    assert!(grant_place("/grants/1/a/b").is_none());
    let mut bs = String::new();
    assert!(beside_into("/", 1, &mut bs).is_none());
    assert!(beside_into("/a/..", 1, &mut bs).is_none());
    probes += 5;

    // E. LastSaves crash/refusal/timeout fail-closed probes (20 probes).
    let mut ls = LastSaves::new();
    let mut svc = MockSaveService {
        crash_before_ns: 500,
        ..MockSaveService::default()
    };
    let g = Binding {
        instance: 1,
        surface: 1,
    };
    ls.changed(g, "vol0", 100);
    ls.program_ended(g, "ed", false, 150);
    let mut out = Vec::new();
    ls.poll_into(400, &mut svc, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].outcome, Outcome::Crashed);

    svc.crash_before_ns = 0;
    ls.changed(g, "vol0", 600);
    ls.program_ended(g, "ed2", false, 650);
    ls.poll_into(700, &mut svc, &mut out);
    assert!(out.is_empty());
    ls.poll_into(650 + LIMIT_NS, &mut svc, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].outcome, Outcome::Late);
    probes += 2;

    assert!(
        probes >= 600,
        "expected >=600 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_10000_ops_all_subsystems() {
    // Allocator canary proof.
    let (_, canary_calls, canary_bytes) =
        measure_allocs(|| black_box(String::from("canary_check_buffer_123456")));
    assert!(
        canary_calls >= 1 && canary_bytes >= 24,
        "allocator instrumentation inactive"
    );

    // 1. file_ops + place + rules: 10,000 zero-alloc ops.
    let (survey, claims) = make_survey();
    let place_ok = Place::parse("vol0:/Documents/notes.txt").unwrap();
    let place_prot = Place::parse("/vol1/etc/passwd").unwrap();
    let ask = Ask {
        op: String::from("copy"),
        paths: vec![String::from("vol0:/a.txt")],
        to: Some(String::from("/vol1/dst")),
        ..Ask::default()
    };
    let change = ask.change(String::from("2026-12-26T10:00:00")).unwrap();
    let fault = Fault::Status(STATUS_ENOSPC);
    let mut shown_buf = String::with_capacity(128);
    let mut text_buf = String::with_capacity(128);
    let mut req_buf = Vec::with_capacity(MAX_VFS_PATH_BYTES);
    let place_parent = Place::parse("vol0:/Documents").unwrap();
    let (f_acc, f_calls, f_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            place_ok.shown_into(&mut shown_buf);
            let req_base = place_ok.request_path_into(&mut req_buf).unwrap();
            let holds_ok = place_parent.holds(&place_ok);
            let refused = refusal_into(&survey, &claims, &place_prot, &mut text_buf);
            let new_refused = refuses_new_into(&survey, &place_prot, &mut text_buf);
            fault.text_into("a.txt", &mut text_buf);
            let (_, nvols) = change.volumes_array();
            let safe = is_safe_relative_subpath("Documents/notes.txt");
            acc = acc.wrapping_add(
                shown_buf.len()
                    + req_buf.len()
                    + req_base as usize
                    + text_buf.len()
                    + nvols
                    + usize::from(holds_ok && refused && new_refused && safe),
            );
        }
        acc
    });
    assert!(f_acc > 0);
    assert_eq!(
        (f_calls, f_bytes),
        (0, 0),
        "file_ops allocated ({f_calls}, {f_bytes})"
    );

    // 2. linux_app: 10,000 zero-alloc ops.
    let (entries, cfg) = make_zero_alloc_linux_catalog();
    let cfg_bytes = cfg.as_bytes();
    let mut disk_buf = String::with_capacity(96);
    let mut pkg_buf = String::with_capacity(64);
    let mut fld_buf = String::with_capacity(32);
    let mut script_buf = String::with_capacity(1024);
    let mut host_buf = entries[0].clone();
    let mut progs_buf = Vec::with_capacity(8);
    let (l_acc, l_calls, l_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let mut count = 0usize;
            scan_catalog(cfg_bytes, |b| {
                count += b.label.len();
                Ok(())
            })
            .unwrap();
            let entry = &entries[i % entries.len()];
            entry.disk_into(&mut disk_buf);
            package_image_into("lib32-mesa+git", &mut pkg_buf);
            install_folder_into(i as u64 + 1, &mut fld_buf);
            script_buf.clear();
            entry.write_script_with_open_file_into(Some("/grants/7/doc.txt"), &mut script_buf);
            let _ = entries[0].group_host_into(&mut host_buf);
            let sum = plan_install_summary(&entries, "firefox", None).unwrap();
            programs_for_image_into(&entries, "firefox", &mut progs_buf);
            acc = acc.wrapping_add(
                count
                    + disk_buf.len()
                    + pkg_buf.len()
                    + fld_buf.len()
                    + script_buf.len()
                    + sum.program_count
                    + progs_buf.len(),
            );
        }
        acc
    });
    assert!(l_acc > 0);
    assert_eq!(
        (l_calls, l_bytes),
        (0, 0),
        "linux_app allocated ({l_calls}, {l_bytes})"
    );

    // 3. installer: 10,000 zero-alloc ops.
    let caps = BuilderCapabilities {
        presence: BuilderPresence::Ready,
        supports_names: true,
        supports_list: true,
        supports_aur: true,
        supports_venus: true,
        storage_ready: true,
        guests_stay_in_folder: true,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
        auto_discovered: false,
    };
    let mut lc = InstallLifecycle::new();
    lc.begin(42, String::from("ripgrep"), 1_000, 42u64).unwrap();
    let mut tc = TargetChoice::new();
    tc.choose_str(Some("pkg_firefox"));
    let mut inst_buf = String::with_capacity(256);
    let mut aur_buf = String::with_capacity(256);
    let mut el_buf = String::with_capacity(32);
    let mut note_buf = String::with_capacity(256);
    let aur_progs = ["firefox", "thunderbird", "vlc", "gimp"];
    let (i_acc, i_calls, i_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            let _ = caps.readiness_notice_static();
            let _ = caps.block_reason_static(true, true, false, false);
            caps.file_note_into(&mut note_buf);
            let parsed = parse_builder_progress_line(b"[pkgbuilder] downloading 12 packages");
            let jid = parse_job_id_bytes(b"42").unwrap();
            lc.update_progress(jid, InstallStage::Downloading, (i % 20) as u16);
            let _ = lc.describe_active_into(1_000 + i * 1_000_000_000, &mut inst_buf);
            aur_question_into("yay", &aur_progs, "pkg_firefox", &mut aur_buf);
            format_elapsed_into(i, &mut el_buf);
            tc.choose_str(Some(if i % 2 == 0 {
                "pkg_firefox"
            } else {
                "pkg_base"
            }));
            let exited = matches!(lc.poll_exit_ref(true, false), ExitDecisionRef::Wait);
            acc = acc.wrapping_add(
                note_buf.len()
                    + inst_buf.len()
                    + aur_buf.len()
                    + el_buf.len()
                    + usize::from(parsed.is_some() && exited),
            );
        }
        acc
    });
    assert!(i_acc > 0);
    assert_eq!(
        (i_calls, i_bytes),
        (0, 0),
        "installer allocated ({i_calls}, {i_bytes})"
    );

    // 4. document: 10,000 zero-alloc ops.
    let mut doc = Document::new("report.odt", "Report.odt", 77);
    let doc_ro = doc.clone();
    let write_req = Vfs2Request::Write {
        path: String::new(),
        offset: 0,
        flags: 0,
        data: Vec::new(),
        unsaved: Unsaved::NONE,
    };
    let read_req = Vfs2Request::Read {
        path: String::new(),
        offset: 0,
        max_len: 128,
        unsaved: Unsaved::NONE,
    };
    let mut plan_buf = Plan {
        step: Step::Same(String::with_capacity(64)),
        change: DocChange::None,
    };
    let mut rename_plan_buf = Plan {
        step: Step::Nothing,
        change: DocChange::None,
    };
    let mut list_buf = Vec::with_capacity(8);
    let mut b_buf = String::with_capacity(128);
    let mut h_buf = String::with_capacity(64);
    let (d_acc, d_calls, d_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            doc.plan_into("report.odt", &write_req, &mut plan_buf)
                .unwrap();
            doc.plan_rename_into("report.odt", "report.odt", 0, &mut rename_plan_buf)
                .unwrap();
            let ro = doc_ro
                .plan_readonly_or_same("report.odt", &read_req)
                .unwrap()
                .unwrap();
            doc_ro.list_into(&mut list_buf);
            let _ = beside_into("/vol0/docs/paper.odt", i, &mut b_buf);
            hidden_start_into("Report.odt", &mut h_buf);
            acc = acc.wrapping_add(ro.len() + list_buf.len() + b_buf.len() + h_buf.len());
        }
        acc
    });
    assert!(d_acc > 0);
    assert_eq!(
        (d_calls, d_bytes),
        (0, 0),
        "document allocated ({d_calls}, {d_bytes})"
    );

    // 5. last_save: 10,000 zero-alloc ops (live active sync polling + changed update + programs_into).
    const G: Binding = Binding {
        instance: 5,
        surface: 6,
    };
    let mut ls = LastSaves::new();
    let mut svc = MockSaveService {
        answers: vec![Some(Ok(false)); 16],
        refusal: Some(Refusal::Later),
        ..MockSaveService::default()
    };
    ls.changed(G, "vol0", 10);
    ls.program_ended(G, "editor", false, 20);
    let mut ls_ro = LastSaves::<usize>::new();
    ls_ro.changed(G, "vol0", 10);
    ls_ro.program_ended(G, "editor", false, 20);
    let mut done_buf: Vec<Saved> = Vec::with_capacity(8);
    let mut ls_progs: Vec<&str> = Vec::with_capacity(8);
    ls.poll_into(25, &mut svc, &mut done_buf);
    let (s_acc, s_calls, s_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            ls.changed(G, "vol0", 30 + i);
            ls.poll_into(30 + i, &mut svc, &mut done_buf);
            let busy = ls_ro.is_busy() && ls_ro.is_saving("editor");
            ls_ro.programs_into(&mut ls_progs);
            acc = acc.wrapping_add(usize::from(busy) + ls_progs.len() + ls.active_sync_count());
        }
        acc
    });
    assert!(s_acc > 0);
    assert_eq!(
        (s_calls, s_bytes),
        (0, 0),
        "last_save allocated ({s_calls}, {s_bytes})"
    );
}

#[test]
fn bench_fileops_linapp_inst_doc_abab() {
    let scale = if cfg!(debug_assertions) { 10 } else { 1 };
    let n_fast = 20_000 / scale;
    let n_cat = 2_000 / scale;

    fn run_abab<S, F1, F2>(
        name: &str,
        iters: usize,
        state: &mut S,
        mut base: F1,
        mut opt: F2,
    ) -> (f64, f64, usize, usize)
    where
        F1: FnMut(&mut S, usize) -> usize,
        F2: FnMut(&mut S, usize) -> usize,
    {
        let (_, alloc_a, _) = measure_allocs(|| base(state, 1));
        let (_, alloc_b, _) = measure_allocs(|| opt(state, 1));
        let mut a_sum = 0.0f64;
        let mut b_sum = 0.0f64;
        for _ in 0..2 {
            let t0 = Instant::now();
            black_box(base(state, iters));
            a_sum += t0.elapsed().as_nanos() as f64 / iters as f64;
            let t1 = Instant::now();
            black_box(opt(state, iters));
            b_sum += t1.elapsed().as_nanos() as f64 / iters as f64;
        }
        let a_avg = a_sum * 0.5;
        let b_avg = b_sum * 0.5;
        let speedup = a_avg / b_avg.max(0.01);
        eprintln!(
            "ABAB {name}: base={a_avg:.1} ns ({alloc_a} allocs) -> opt={b_avg:.1} ns ({alloc_b} allocs) [{speedup:.2}x]"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
        (a_avg, b_avg, alloc_a, alloc_b)
    }

    let (survey, claims) = make_survey();
    let place_ok = Place::parse("vol0:/Documents/Reports/summary.txt").unwrap();
    let place_prot = Place::parse("/vol1/etc/passwd").unwrap();
    let fault = Fault::Status(STATUS_ENOSPC);
    let mut fo_buf1 = String::with_capacity(128);
    let mut fo_buf2 = String::with_capacity(128);
    let mut fo_req = Vec::with_capacity(MAX_VFS_PATH_BYTES);
    let mut fo_state = (&mut fo_buf1, &mut fo_buf2, &mut fo_req);
    run_abab(
        "file_ops_place_rules_and_fault",
        n_fast,
        &mut fo_state,
        |_, iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let s = ref_encode_place_shown_old(&place_ok);
                let rp = format!(
                    "/{}{}",
                    place_ok.vol(),
                    place_ok.path().trim_end_matches('/')
                );
                let c = format!("a.txt: {}", cause(STATUS_ENOSPC));
                let r1 = refusal(&survey, &claims, &place_prot);
                let r2 = refuses_new(&survey, &place_prot);
                acc = acc.wrapping_add(
                    s.len() + rp.len() + c.len() + usize::from(r1.is_some() && r2.is_some()),
                );
            }
            acc
        },
        |(b1, b2, req), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                place_ok.shown_into(b1);
                let base_len = place_ok.request_path_into(req).unwrap();
                fault.text_into("a.txt", b2);
                let r1 = refusal_into(&survey, &claims, &place_prot, b2);
                let r2 = refuses_new_into(&survey, &place_prot, b2);
                acc = acc.wrapping_add(
                    b1.len() + req.len() + base_len as usize + b2.len() + usize::from(r1 && r2),
                );
            }
            acc
        },
    );

    let (entries, cfg) = make_zero_alloc_linux_catalog();
    let mut l_disk = String::with_capacity(96);
    let mut l_pkg = String::with_capacity(64);
    let mut l_fld = String::with_capacity(32);
    let mut l_script = String::with_capacity(1024);
    let mut l_host = entries[0].clone();
    let mut l_progs = Vec::with_capacity(8);
    let mut l_state = (
        &mut l_disk,
        &mut l_pkg,
        &mut l_fld,
        &mut l_script,
        &mut l_host,
        &mut l_progs,
    );
    run_abab(
        "linux_app_catalog_script_and_install",
        n_cat,
        &mut l_state,
        |_, iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let parsed = parse_linux_cfg(cfg.as_bytes()).unwrap();
                let d = entries[0].disk();
                let p = ref_package_image_old("lib32-mesa+git");
                let f = format!("job-{:016x}", i as u64 + 1);
                let sc = entries[0].script_with_open_file(Some("/grants/7/doc.txt"));
                let h = entries[0].group_host().unwrap();
                let plan = plan_install(&entries, "firefox", None).unwrap();
                acc = acc.wrapping_add(
                    parsed.len()
                        + d.len()
                        + p.len()
                        + f.len()
                        + sc.len()
                        + h.label.len()
                        + plan.programs.len(),
                );
            }
            acc
        },
        |(disk, pkg, fld, script, host, progs), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let mut count = 0usize;
                scan_catalog(cfg.as_bytes(), |b| {
                    count += b.label.len();
                    Ok(())
                })
                .unwrap();
                entries[0].disk_into(disk);
                package_image_into("lib32-mesa+git", pkg);
                install_folder_into(i as u64 + 1, fld);
                script.clear();
                entries[0].write_script_with_open_file_into(Some("/grants/7/doc.txt"), script);
                let _ = entries[0].group_host_into(host);
                let sum = plan_install_summary(&entries, "firefox", None).unwrap();
                programs_for_image_into(&entries, "firefox", progs);
                acc = acc.wrapping_add(
                    count
                        + disk.len()
                        + pkg.len()
                        + fld.len()
                        + script.len()
                        + sum.program_count
                        + progs.len(),
                );
            }
            acc
        },
    );

    let caps = BuilderCapabilities {
        presence: BuilderPresence::Ready,
        supports_names: true,
        supports_list: true,
        supports_aur: true,
        supports_venus: true,
        storage_ready: true,
        guests_stay_in_folder: true,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
        auto_discovered: false,
    };
    let mut lc = InstallLifecycle::new();
    lc.begin(42, String::from("ripgrep"), 1_000, 42u64).unwrap();
    let mut i_note = String::with_capacity(256);
    let mut i_desc = String::with_capacity(256);
    let mut i_aur = String::with_capacity(256);
    let mut i_el = String::with_capacity(32);
    let aur_progs = ["firefox", "thunderbird", "vlc", "gimp"];
    let mut i_state = (&mut lc, &mut i_note, &mut i_desc, &mut i_aur, &mut i_el);
    run_abab(
        "installer_status_aur_and_lifecycle",
        n_fast,
        &mut i_state,
        |(lc_s, _, _, _, _), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let n = caps.file_note();
                let d = InstallStage::BuildingAur.describe("ripgrep", 5, i as u64 + 1);
                let q = aur_question("yay", &aur_progs, "pkg_firefox");
                let e = ref_elapsed_old(i as u64 + 1);
                let ex = lc_s.poll_exit(true, false);
                acc = acc.wrapping_add(
                    n.len()
                        + d.len()
                        + q.len()
                        + e.len()
                        + usize::from(matches!(ex, ExitDecision::Wait)),
                );
            }
            acc
        },
        |(lc_s, note, desc, aur, el), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                caps.file_note_into(note);
                InstallStage::BuildingAur.describe_into("ripgrep", 5, i as u64 + 1, desc);
                aur_question_into("yay", &aur_progs, "pkg_firefox", aur);
                format_elapsed_into(i as u64 + 1, el);
                let ex = lc_s.poll_exit_ref(true, false);
                acc = acc.wrapping_add(
                    note.len()
                        + desc.len()
                        + aur.len()
                        + el.len()
                        + usize::from(matches!(ex, ExitDecisionRef::Wait)),
                );
            }
            acc
        },
    );

    let mut doc = Document::new("report.odt", "Report.odt", 77);
    let doc_ro = doc.clone();
    let write_req = Vfs2Request::Write {
        path: String::new(),
        offset: 0,
        flags: 0,
        data: Vec::new(),
        unsaved: Unsaved::NONE,
    };
    let mut d_plan = Plan {
        step: Step::Same(String::with_capacity(64)),
        change: DocChange::None,
    };
    let mut d_list = Vec::with_capacity(8);
    let mut d_beside = String::with_capacity(128);
    let mut d_state = (&mut doc, &mut d_plan, &mut d_list, &mut d_beside);
    run_abab(
        "document_plan_list_and_beside",
        n_fast,
        &mut d_state,
        |(doc_s, _, _, _), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let p = doc_s.plan("report.odt", &write_req).unwrap();
                let l = doc_ro.list();
                let (_, b) = beside("/vol0/docs/paper.odt", i as u64).unwrap();
                acc = acc
                    .wrapping_add(l.len() + b.len() + usize::from(matches!(p.step, Step::Same(_))));
            }
            acc
        },
        |(doc_s, plan_b, list_b, bes_b), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                doc_s.plan_into("report.odt", &write_req, plan_b).unwrap();
                doc_ro.list_into(list_b);
                let _ = beside_into("/vol0/docs/paper.odt", i as u64, bes_b);
                acc = acc.wrapping_add(
                    list_b.len() + bes_b.len() + usize::from(matches!(plan_b.step, Step::Same(_))),
                );
            }
            acc
        },
    );

    const G: Binding = Binding {
        instance: 5,
        surface: 6,
    };
    let mut ls = LastSaves::new();
    let mut svc = MockSaveService {
        answers: vec![Some(Ok(false)); 16],
        refusal: Some(Refusal::Later),
        ..MockSaveService::default()
    };
    ls.changed(G, "vol0", 10);
    ls.program_ended(G, "editor", false, 20);
    let mut ls_ro = LastSaves::<usize>::new();
    ls_ro.changed(G, "vol0", 10);
    ls_ro.program_ended(G, "editor", false, 20);
    let mut ls_done = Vec::with_capacity(8);
    let mut ls_progs = Vec::with_capacity(8);
    ls.poll_into(25, &mut svc, &mut ls_done);
    let mut ls_state = (&mut ls, &mut svc, &mut ls_done, &mut ls_progs);
    run_abab(
        "last_save_poll_and_programs",
        n_fast,
        &mut ls_state,
        |(ls_s, svc_s, _, _), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                ls_s.changed(G, "vol0", 30 + i as u64);
                let pr = ls_ro.programs();
                let res = ls_s.poll(30 + i as u64, *svc_s);
                acc = acc.wrapping_add(pr.len() + res.len());
            }
            acc
        },
        |(ls_s, svc_s, done_b, progs_b), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                ls_s.changed(G, "vol0", 30 + i as u64);
                ls_ro.programs_into(progs_b);
                ls_s.poll_into(30 + i as u64, *svc_s, done_b);
                acc = acc.wrapping_add(progs_b.len() + done_b.len());
            }
            acc
        },
    );
}
