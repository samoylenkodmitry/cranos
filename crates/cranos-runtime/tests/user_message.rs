use cranos_runtime::user_message::{
    InstallFailure, KEY_UNREADABLE, MAX_TOAST_CHARS, MEMORY_LOCKED, MEMORY_NO_KEY, NetFailure, app_ended, app_launch_failure, did_not_start, file_not_saved,
    file_open_status, gpu_busy_notice, home_closed, install_notice, memory_is_missing, memory_refusal, network_refresh_failure,
    stick_not_opened, windows_vm_failure,
};

const FORBIDDEN_JARGON: &[&str] = &[
    "vol0:",
    "ntfs2:",
    "ext4",
    "fat32",
    "bzImage",
    "SVM",
    "micro-VM",
    "hypercall",
    "session=",
    "surface_id",
    "app_id=",
    "host_token",
    "storage-service",
    "gpu-service",
    "LAPIC",
    "AMD-Vi",
    "IOMMU",
    "VM_CR",
    "CRANOSBL.CPO",
    "STORAGE.CPO",
    "live grant",
    "POST /vm/",
    "disk:auto",
    "nvme",
    "error:",
    "0x",
    "/mnt/",
];

fn assert_clean_toast(msg: &str) {
    assert!(!msg.is_empty(), "notice must not be empty");
    assert!(!msg.contains('\n') && !msg.contains('\r'), "must be single line: {msg:?}");
    assert!(
        msg.chars().count() <= MAX_TOAST_CHARS,
        "exceeds Lease::failed 115-char budget ({} chars): {msg:?}",
        msg.chars().count()
    );
    let lower = msg.to_ascii_lowercase();
    for bad in FORBIDDEN_JARGON {
        assert!(
            !lower.contains(&bad.to_ascii_lowercase()),
            "notice leaked technical jargon '{bad}': {msg:?}"
        );
    }
}

#[test]
fn launch_failures_translate_technical_reasons_into_actionable_plain_notices() {
    let cases = [
        (
            "Missing Reader",
            "container image not found: vol0:/cranos/missing_reader.img",
            "Missing Reader",
            "App Installer",
        ),
        (
            "Firefox",
            "error: ext4 open vol0:/cranos/firefox.img: NotFound",
            "Firefox",
            "App Installer",
        ),
        (
            "Chrome",
            "ext4 open vol0:/boot/vmlinuz-linux-lts: NotFound",
            "Chrome",
            "boot files",
        ),
        ("Chrome", cranos_runtime::guest_kernel::MISSING, "Chrome", "boot files"),
        (
            "Chrome",
            "fat32 read /EFI/cranos/CRANOSBL.CPO: NotFound",
            "Chrome",
            "boot files",
        ),
        (
            "Chrome",
            "invalid Linux bzImage (missing HdrS signature at 0x202)",
            "Chrome",
            "boot files",
        ),
        (
            "Mousepad",
            "volume 'vol0' is not mounted read-write by storage-service (close legacy .img containers on vol0 or choose another volume)",
            "Mousepad",
            "busy",
        ),
        (
            "Mousepad",
            "native home directory '/ram/home' is not on a physical filesystem",
            "Mousepad",
            "Settings",
        ),
        (
            "Galculator",
            "error: too many programs are open. Close one and try again.",
            "Galculator",
            "Close another program",
        ),
        (
            "Firefox",
            "GPU client limit (4) reached",
            "Firefox",
            "Close one",
        ),
        (
            "Galculator",
            "error: The computer restarts or shuts down. Cancel this first.",
            "Galculator",
            "Cancel this first",
        ),
        (
            "Busy",
            "Linux container 'Busy' used its startup budget of 45 s without a frame",
            "Busy",
            "too long",
        ),
        (
            "Broken",
            "Linux container 'Broken' exited with status 14: broken ended with status 137 before a frame",
            "Broken",
            "before its window opened",
        ),
        (
            "Chrome",
            "Linux container 'Chrome' exited with status 13: wl_headless ended with status 1",
            "Chrome",
            "display closed",
        ),
        (
            "Chrome",
            "AMD-Vi GPU domain is quarantined until reboot",
            "Chrome",
            "graphics",
        ),
        (
            "Chrome",
            "GPU-service micro-VM exited before handshake",
            "Chrome",
            "graphics",
        ),
        (
            "Firefox",
            "error: network blocked in air-gap mode",
            "Firefox",
            "Network",
        ),
        (
            "Audacious",
            "Audio output unavailable",
            "Audacious",
            "Sound",
        ),
        (
            "Chrome",
            "AMD SVM disabled in BIOS (VM_CR.SVMDIS=1)",
            "Chrome",
            "virtualization",
        ),
        (
            "Chrome",
            "Linux applications need the host preemption timer",
            "Chrome",
            "virtualization",
        ),
        (
            "Chrome",
            "64-bit guest image out of disposable RAM bounds",
            "Chrome",
            "memory",
        ),
        (
            "Viewer",
            "open file exceeds 64 MiB container handoff limit",
            "Viewer",
            "too large",
        ),
        (
            "Viewer",
            "container 'Viewer' has Files open grants disabled in policy",
            "Viewer",
            "Files access",
        ),
        (
            "OldApp",
            "error: unknown Linux application",
            "OldApp",
            "not installed",
        ),
        (
            "Mystery",
            "unexpected SVM exit 0x7f info1=0x0 RIP=0xffffffff81001234\nsecond line",
            "Mystery",
            "could not start",
        ),
    ];

    for (label, raw, expect_name, expect_hint) in cases {
        let msg = app_launch_failure(label, raw);
        assert_clean_toast(&msg);
        assert!(msg.contains(expect_name), "missing app name '{expect_name}' in {msg:?}");
        assert!(
            msg.to_ascii_lowercase().contains(&expect_hint.to_ascii_lowercase()),
            "missing recovery hint '{expect_hint}' in {msg:?}"
        );
    }
}

#[test]
fn exit_codes_parse_exact_numbers_and_storage_errors_never_claim_missing() {
    // 139 (SIGSEGV) and 143 (SIGTERM) must NOT prefix-match status 13 or 14.
    let segv = app_launch_failure("Editor", "Linux container 'Editor' exited with status 139");
    assert_clean_toast(&segv);
    assert!(segv.contains("closed unexpectedly"), "{segv:?}");
    assert!(!segv.contains("display closed"), "{segv:?}");

    let term = app_launch_failure("Editor", "Linux container 'Editor' exited with status 143");
    assert_clean_toast(&term);
    assert!(term.contains("closed unexpectedly"), "{term:?}");
    assert!(!term.contains("Reinstall"), "{term:?}");
    assert!(!term.contains("before its window opened"), "{term:?}");

    // Ext4 I/O / corruption and storage-service failures must NOT claim the image is missing.
    let storage_cases = [
        "cannot open container image vol0:/cranos/firefox.img: bad ext4 extent header",
        "ext4 open vol0:/cranos/firefox.img: I/O error",
        "container image unavailable for vol0:/cranos/firefox.img: storage-service OP_STAT on '/ntfs2/cranos/images/firefox.img' failed (-110)",
        "container image lookup unavailable for vol0:/cranos/firefox.img: no ext4 NVMe volumes mounted; storage-service exited before becoming ready",
    ];
    for raw in storage_cases {
        let msg = app_launch_failure("Firefox", raw);
        assert_clean_toast(&msg);
        assert!(msg.contains("Firefox"), "{msg:?}");
        assert!(msg.contains("could not open its program image"), "{msg:?}");
        assert!(!msg.contains("missing"), "uncertain storage error must not claim missing: {msg:?}");
        assert!(!msg.contains("Reinstall"), "uncertain storage error must not advise reinstall: {msg:?}");
        assert!(!msg.contains("App Installer"), "{msg:?}");
    }
}

#[test]
fn windows_network_gpu_and_unknown_raw_strings_fail_closed() {
    // Real svm_uefi.rs and win_agent_host.rs strings.
    let running = windows_vm_failure(
        "A UEFI / Windows VM is already running (POST /vm/uefi/stop first).",
    );
    assert_clean_toast(&running);
    assert!(running.contains("already running"), "{running:?}");

    let no_disk = windows_vm_failure("no NVMe disks or Windows image found for disk:auto");
    assert_clean_toast(&no_disk);
    assert!(no_disk.contains("no Windows drive or image"), "{no_disk:?}");

    let asleep = windows_vm_failure("Windows was not shut down completely. Windows sleeps on this disk.");
    assert_clean_toast(&asleep);
    assert!(asleep.contains("Start it without CranOS and shut it down."), "{asleep:?}");

    let bad_fw = windows_vm_failure(
        "invalid OVMF firmware size 1234 B (expected 128 KiB..=8 MiB, 4 KiB aligned)",
    );
    assert_clean_toast(&bad_fw);
    assert!(bad_fw.contains("invalid"), "{bad_fw:?}");
    assert!(!bad_fw.contains("missing"), "corrupt firmware must not say missing: {bad_fw:?}");

    let missing_fw = app_launch_failure(
        "Notepad",
        "OVMF.fd not found in /cranos/OVMF.fd — stage UEFI firmware to launch Windows 11 VM",
    );
    assert_clean_toast(&missing_fw);
    assert!(missing_fw.contains("Notepad"));
    assert!(missing_fw.contains("OVMF.fd"));
    assert!(missing_fw.contains("missing"));

    let unprovisioned = app_launch_failure(
        "Notepad",
        "Windows 11 managed image (vol0:/cranos/win11.img) is not provisioned. Import Windows into vol0:/cranos/win11.img.",
    );
    assert_clean_toast(&unprovisioned);
    assert!(unprovisioned.contains("not set up"), "{unprovisioned:?}");

    let win_exit = windows_vm_failure("unexpected SVM exit 0x400 info1=0x1 info2=0x2 RIP=0x1000");
    assert_clean_toast(&win_exit);
    assert!(win_exit.contains("Windows 11"));

    // Arbitrary unknown raw strings (including arbitrary volume numbers like ntfs2:) fail closed.
    let unknown_vol = app_launch_failure("Reader", "ntfs2:/games/archive.img");
    assert_clean_toast(&unknown_vol);
    assert!(unknown_vol.contains("Reader"));
    assert!(unknown_vol.contains("could not start"));
    assert!(!unknown_vol.contains("archive.img"), "{unknown_vol:?}");

    let dhcp = network_refresh_failure("DHCP timeout on r8169");
    assert_clean_toast(&dhcp);
    assert!(!dhcp.contains("DHCP"));

    let airgap = network_refresh_failure("air-gap mode enabled");
    assert_clean_toast(&airgap);
    assert!(airgap.contains("Air-Gap"));

    let gpu = gpu_busy_notice();
    assert_clean_toast(&gpu);
    assert!(gpu.contains("processor"));
    assert!(!gpu.contains("Close"));

    // Very long app label still stays inside 115 chars with zero newlines.
    let long_label = "A Very Long Application Display Name That Exceeds Normal Width\nExtra";
    let capped = app_launch_failure(long_label, "container image not found: vol0:/cranos/x.img");
    assert_clean_toast(&capped);
}

#[test]
fn file_open_status_hides_transport_and_distinguishes_live_file_from_copy() {
    let live_cold = file_open_status("Mousepad", "notes.txt", true, false);
    assert_clean_toast(&live_cold);
    assert_eq!(live_cold, "Opening notes.txt in Mousepad");

    let live_running = file_open_status("Mousepad", "notes.txt", true, true);
    assert_clean_toast(&live_running);
    assert_eq!(live_running, "Opened notes.txt in Mousepad");

    let copy_cold = file_open_status("Legacy Editor", "notes.txt", false, false);
    assert_clean_toast(&copy_cold);
    assert!(copy_cold.contains("copy"));
    assert!(copy_cold.contains("edits only change the copy"));

    let copy_running = file_open_status("Legacy Editor", "notes.txt", false, true);
    assert_clean_toast(&copy_running);
    assert!(copy_running.contains("copy"));
    assert!(copy_running.contains("edits only change the copy"));
}

#[test]
fn a_computer_without_a_network_has_one_text() {
    for raw in [
        "DNS resolve failed for archlinux.org: no IP/DNS configured (run DHCP first)",
        "Arch API: DNS resolve failed for archlinux.org: DNS query timed out; AUR: airgap mode active",
        "no Ethernet NIC ready",
        "ARP resolve failed for 10.0.2.2",
    ] {
        let failure = NetFailure::new(raw);
        assert_eq!((failure.text, failure.offline), ("No internet connection.", true), "{raw}");
        assert_eq!(failure.cause, raw);
    }
}

#[test]
fn a_fault_of_one_site_does_not_blame_the_network() {
    for (raw, text) in [
        ("DNS resolve failed for nowhere.example: DNS response contained no A record", "This address does not exist."),
        ("TLS 1.3 TCP connect failed for archlinux.org", "The site does not answer."),
        ("TCP connection refused by 10.0.2.2:80", "The site does not answer."),
        ("TLS 1.3 failed for old.example (aes128=InvalidCertificate, aes256=InvalidCertificate)", "CranOS cannot make a safe"),
        ("Wikipedia HTTP 503", "The site did not give an answer"),
        ("", "The site did not give an answer"),
    ] {
        let failure = NetFailure::new(raw);
        assert!(failure.text.starts_with(text) && !failure.offline, "{raw}: {failure:?}");
        for word in ["DNS", "DHCP", "TLS", "TCP", "HTTP"] {
            assert!(!failure.text.contains(word), "{failure:?}");
        }
    }
}

#[test]
fn an_install_says_what_works_and_what_is_missing() {
    let slow = "VLC media player is installed. It cannot use the graphics card, so videos and games can be slow.";
    for (raw, text) in [
        ("Installed 'VLC media player' without the GPU, because pkgbuilder.img has no Venus driver", slow),
        (
            "Installed 'VLC media player' from the AUR package vlc-git without the GPU, because pkgbuilder.img has no Venus driver",
            slow,
        ),
        ("Installed 'Editor' — ready to launch in Apps", "Editor is installed. The launcher has it."),
        ("Installed 'Joe's Editor' from the AUR package joe — ready to launch in Apps", "Joe's Editor is installed. The launcher has it."),
        ("Installing 'vlc' (Arch) into pkg_a.img of 'Editor'...", "Installing vlc"),
        ("Starting the storage service for the install of 'vlc'.", "Installing vlc"),
        ("Added 'hunspell-de' to pkg_a.img. It has no application of its own.", "This package has no window of its own, but it is installed: hunspell-de"),
        ("Cancelled install of 'vlc'", "Cancelled install of 'vlc'"),
        ("Already installing 'vlc'.", "Already installing 'vlc'."),
    ] {
        assert_eq!(install_notice(raw), text, "{raw}");
    }
}

#[test]
fn a_failed_install_does_not_blame_a_site_and_names_no_file() {
    for (raw, text) in [
        ("pkgbuilder.img is too old for this install. Build a new one.", "A file of App Installer is too old"),
        ("STORAGE.CPO is too old for a package from the AUR. Install a new one.", "A file of App Installer is too old"),
        ("pkgbuilder.img has no Venus driver for the installed container", "App Installer has no graphics driver"),
        ("The installer did not build tool.img. Add the package on a host.", "App Installer did not make this container"),
        ("Cannot install 'vlc': the storage service did not start.", "The service that writes to the disk did not start."),
        ("Install failed: failed to commit transaction (not enough free disk space)", "The disk or the memory is full."),
        ("Install failed: failed retrieving file 'vlc.pkg' from mirror.example : Could not resolve host", "The packages did not arrive"),
        ("Install failed: target not found: vlc", "The package is not in the list any more."),
        ("Install failed: vlc: signature from \"Someone\" is unknown trust", "The package has no valid signature"),
        ("Install failed: the builder ended without a result (os error 2)", "The install did not work."),
        ("Install failed: ", "The install did not work."),
    ] {
        let notice = install_notice(raw);
        assert!(notice.starts_with(text), "{raw}: {notice}");
        assert!(notice.chars().count() <= MAX_TOAST_CHARS && !notice.ends_with("..."), "{notice}");
        for word in FORBIDDEN_JARGON.iter().chain(&[".img", "the site", "builder", "Venus"]) {
            assert!(!notice.contains(word), "{raw}: {notice}");
        }
        let reason = raw.strip_prefix("Install failed: ").unwrap_or(raw);
        assert!(notice.starts_with(InstallFailure::new(reason).text), "{raw}: {notice}");
    }
}

#[test]
fn a_file_that_is_not_saved_has_a_name_and_a_reason() {
    let text = file_not_saved("/esp0/CRANCFG.DAT", "NVMe command timeout");
    assert_eq!(text, "The settings will be lost at a restart. The boot disk does not work.");
    let text = file_not_saved("/esp0/EFI/cranos/linux.cfg", "ESP FAT32 volume out of free clusters");
    assert_eq!(text, "The list of programs will be lost at a restart. The boot partition is full.");
    let text = file_not_saved("/esp0/EFI/cranos/OPENED.KEY", "NVMe command timeout");
    assert_eq!(text, "The addresses of opened files will be lost at a restart. The boot disk does not work.");
    let text = file_not_saved("/esp0/EFI/cranos/OPENLIST.DAT", "ESP FAT32 volume out of free clusters");
    assert_eq!(text, "The list of opened files will be lost at a restart. The boot partition is full.");
    let long = format!("/data0/{}.txt", "a long name ".repeat(20));
    for path in ["/esp0/NEW.CFG", "", &long] {
        assert_clean_toast(&file_not_saved(path, "the NVMe disk is busy"));
    }
}

#[test]
fn a_program_behind_the_password_says_what_to_do() {
    let label = "A program with 28 characters";
    for (reason, wanted) in [
        (MEMORY_LOCKED, "cannot start: its saved memory needs the password. Type it at the lock screen first."),
        (MEMORY_NO_KEY, "waits for your answer. CranOS cannot open its saved memory."),
        (KEY_UNREADABLE, "cannot start: CranOS cannot read the key of its saved memory now. Try it again."),
    ] {
        let message = app_launch_failure(label, &format!("error: {reason}"));
        assert_clean_toast(&message);
        assert_eq!(message, format!("{label} {wanted}"));
    }
}

#[test]
fn a_program_without_memory_does_not_start_and_names_the_missing_size() {
    let text = app_launch_failure("Windows 11", &memory_is_missing(4120 << 20));
    assert_eq!(text, "Windows 11 cannot start: it needs 4.1 GB more memory. Quit another program.");
    let linux = app_launch_failure("Notes", &memory_is_missing(62 << 20));
    assert_eq!(linux, "Notes cannot start: it needs 62 MB more memory. Quit another program.");
    let near = app_launch_failure(&"x".repeat(90), &memory_is_missing(1));
    assert_clean_toast(&near);
    assert!(near.contains("it needs 1 MB more memory"), "{near:?}");
    assert!(memory_is_missing(1 << 30).ends_with("1.0 GB more memory"));

    // The panel has the same words for a new guest and for one more program in a shared guest.
    for message in [&linux, &did_not_start("Notes", &format!("error: {}", memory_is_missing(62 << 20)))] {
        let (title, text) = memory_refusal(message).unwrap();
        assert!(title == "Notes cannot start" || title == "Notes did not start", "{title:?}");
        assert!(text.starts_with("It needs 62 MB more memory. Quit a program"), "{text:?}");
    }
    assert_eq!(memory_refusal(&app_launch_failure("Notes", "guest window busy")), None);
    assert_eq!(memory_refusal("Files: it needs a disk"), None);
}

#[test]
fn an_ended_program_has_its_name_and_no_word_about_the_start() {
    assert_eq!(app_ended("KeePassXC"), "KeePassXC ended without a warning");
    for name in ["", "Two\nlines", &"long name ".repeat(30)] {
        let title = app_ended(name);
        assert_clean_toast(&title);
        assert!(!title.contains("start"), "{title:?}");
        assert_clean_toast(&home_closed(name));
    }
    assert_eq!(home_closed("KeePassXC"), "KeePassXC cannot open its saved files");
}

#[test]
fn a_stick_that_does_not_open_says_what_to_do() {
    for (raw, text) in [
        ("all SMP pool slots are busy", "Too many programs are open. Close one of them"),
        ("no physical arena for micro-VM", "The memory is low. Close a program"),
        ("out of 2 MiB frames", "The memory is low. Close a program"),
        ("fat32 read /esp/EFI/cranos/STORAGE.CPO: not found", "Reinstall the CranOS boot files"),
        ("invalid storage-service bzImage", "Reinstall the CranOS boot files"),
        ("storage-service requires host LAPIC preemption timer", "hardware virtualization is off"),
        ("something else", "Open the stick again"),
    ] {
        let said = stick_not_opened(raw);
        assert!(said.contains(text), "{raw}: {said}");
        assert!(!said.contains(raw));
    }
}

#[test]
fn a_click_that_starts_nothing_names_the_program_and_the_reason() {
    let full = did_not_start("Program 7", "error: too many programs are open. Close one and try again.");
    assert_clean_toast(&full);
    assert_eq!(full, "Program 7 did not start: too many programs are open. Close one and try again.");
    let long = did_not_start(&"x".repeat(300), &"y ".repeat(300));
    assert_clean_toast(&long);
    assert!(did_not_start("", "It ended.").starts_with("The program did not start"));
}

#[test]
fn a_windows_that_is_not_ready_names_the_program_and_the_reason() {
    for (reason, words) in [
        ("the sign-in of Windows did not end", "waits for its sign-in"),
        ("Windows ended before it was ready: TRIPLE FAULT", "ended during its start"),
        ("other programs use the memory", "other programs use the memory"),
    ] {
        let text = app_launch_failure(&"Long name of a program ".repeat(3), reason);
        assert_clean_toast(&text);
        assert!(text.contains(words), "{text:?}");
        assert!(text.ends_with('.'), "the text is too long: {text:?}");
    }
}

#[test]
fn a_program_names_the_disk_that_gives_no_answer() {
    use cranos_runtime::sleeping_linux::{ASLEEP, Closed, Place};
    use cranos_runtime::user_message::silent_disk;
    for disk in ["Samsung SSD 990 PRO 2TB", "number 2", "A very long name of a disk that nobody can read at once"] {
        let name = disk.split_at(disk.len().min(20)).0;
        for raw in [silent_disk(disk), format!("error: {}", silent_disk(disk)), Closed::Unknown(1).tell(|_| disk.into()).unwrap()] {
            let said = app_launch_failure("A program with quite a long name", &raw);
            assert_clean_toast(&said);
            assert!(said.contains("gives no answer") && said.contains(name), "{said}");
        }
    }
    let said = app_launch_failure("Notes", Closed::Unknown(1).why().unwrap());
    assert_eq!(said, "Notes cannot start: a disk gives no answer. CranOS only reads now.");
    let late = Closed::Renamed(1).tell(|_| "Samsung SSD 990 PRO 2TB".into()).unwrap();
    let said = app_launch_failure("A program with quite a long name", &late);
    assert_clean_toast(&said);
    assert!(said.ends_with("cannot start: Samsung SSD 990 PRO 2TB answered too late. Restart the computer."), "{said}");
    let place = Place { pci: (1, 0, 0), sata_port: None };
    for raw in [Closed::NotStarted(place).tell(|_| String::new()).unwrap(), Closed::NotStarted(place).why().unwrap().into()] {
        let said = app_launch_failure("A program with quite a long name", &raw);
        assert_clean_toast(&said);
        assert!(said.ends_with("cannot start: a disk did not start. Restart the computer or remove the disk."), "{said}");
    }
    let said = app_launch_failure("Notes", ASLEEP);
    assert_clean_toast(&said);
    assert_eq!(said, "Notes cannot start: Linux is asleep on the disk. Start Linux and shut it down.");
}

#[test]
fn each_limit_of_the_open_programs_has_its_reason() {
    let raws = [
        "no free guest slot",
        "all SVM control page slots are busy",
        "too many programs are open. Close one and try again.",
    ];
    for raw in raws {
        let text = app_launch_failure("Notes", raw);
        assert_eq!(text, "Notes cannot start: too many programs are open. Close another program and retry.", "{raw}");
    }
    for raw in ["alloc SVM control pages failed", "insufficient contiguous arena RAM for micro-VM"] {
        let text = app_launch_failure("Notes", raw);
        assert_eq!(text, "Notes cannot start: other programs use the memory. Close another program.", "{raw}");
    }
    let card = app_launch_failure("Notes", "GPU client limit (8) reached");
    assert_eq!(card, "Notes cannot start: too many programs use the graphics card. Close one and try again.");
}
