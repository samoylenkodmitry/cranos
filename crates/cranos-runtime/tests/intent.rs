use cranos_runtime::intent::{
    IntentBinding, IntentTarget, IntentVerb, KEPT_OPEN_NS, KeptOpen, MediaType, NativeHandler, describe_binary_preview, resolve_intent,
    resolve_intent_for_kind, resolve_media, sanitize_open_filename,
};
use cranos_runtime::linux_app::parse as parse_catalog;
use cranos_runtime::program_types::{Opens, ProgramTypes, described_by_entries};
use cranos_runtime::system_config::SystemConfig;

#[test]
fn detects_media_types_from_extension_and_magic_bytes() {
    assert_eq!(MediaType::detect("vol0:/notes/readme.md", None), MediaType::Markdown);
    assert_eq!(MediaType::detect("/data0/Pictures/shot.PNG", None), MediaType::ImagePng);
    assert_eq!(MediaType::detect("vol0:/cranos/model.gguf", None), MediaType::GgufModel);
    assert_eq!(MediaType::detect("/ntfs0/wiki.zim", None), MediaType::KiwixZim);
    assert_eq!(MediaType::detect("/ram/main.rs", None), MediaType::SourceCode);
    assert_eq!(MediaType::detect("/ram/index.html", None), MediaType::Html);
    assert_eq!(MediaType::detect("/data0/Videos/clip.mp4", None), MediaType::VideoMp4);
    assert_eq!(MediaType::detect("/ntfs0/song.flac", None), MediaType::AudioFlac);

    // Magic byte fallback when extension is absent.
    let png_magic = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06";
    assert_eq!(MediaType::detect("/ram/capture", Some(png_magic)), MediaType::ImagePng);
    assert_eq!(MediaType::detect("/ram/bin", Some(b"\x7fELF\x02\x01\x01\x00")), MediaType::ElfBinary);
    assert_eq!(MediaType::detect("/ram/doc", Some(b"%PDF-1.7\n")), MediaType::Pdf);
    assert_eq!(MediaType::detect("/ram/plain", Some(b"hello cranos\n")), MediaType::PlainText);
    assert_eq!(MediaType::detect("/ram/blob", Some(&[0x00, 0xFF, 0x01])), MediaType::Binary);
}

#[test]
fn resolves_native_and_linux_container_intents_with_user_overrides() {
    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n\
          vrbs steam+web+render=venus+nvenc+vrbus+openvr=opencomposite Beat Saber\n",
    )
    .unwrap();

    // Native defaults for CranOS-first formats.
    let zim = resolve_intent("/ntfs0/wiki.zim", None, None, &[], &catalog);
    assert_eq!(zim.default, IntentTarget::Native(NativeHandler::KiwixReader));
    assert!(!zim.is_user_override);

    let gguf = resolve_intent("vol0:/cranos/model.gguf", None, None, &[], &catalog);
    assert_eq!(gguf.verb, IntentVerb::LoadModel);
    assert_eq!(gguf.default, IntentTarget::Native(NativeHandler::ModelsLoader));

    // The types of the packages decide. A browser shows more than it lists. A VR container opens no file.
    let programs = [
        ProgramTypes::new("music", "audacious", Some("audio/flac\n")),
        ProgramTypes::new("venus", "chrome", Some("x-scheme-handler/https\ntext/html\n")),
        ProgramTypes::new("vrbs", "steam", Some("audio/flac\n")),
    ];
    let open = |path: &str| resolve_intent_for_kind(path, false, None, None, &[], &catalog, &programs);
    let flac = open("/ntfs0/track.flac");
    assert_eq!(flac.verb, IntentVerb::Play);
    assert_eq!(flac.default, container("music/audacious"));
    assert!(
        !flac.candidates.iter().any(|c| matches!(&c.target, IntentTarget::Container { key } if key.contains("vrbs"))),
        "VR-bus containers must not appear as generic file-open targets"
    );
    assert_eq!(open("/data0/spec.pdf").default, container("venus/chrome+venus"));

    // Without data no name decides. A person can still choose each program.
    for path in ["/ntfs0/track.flac", "/data0/spec.pdf"] {
        let unknown = resolve_intent(path, None, None, &[], &catalog);
        assert_eq!(unknown.default, IntentTarget::Native(NativeHandler::FilesPreview), "{path}");
        assert_eq!(unknown.candidates.len(), 3, "{path}");
    }
    let pdf_empty = resolve_intent("/data0/spec.pdf", None, None, &[], &[]);
    assert_eq!(pdf_empty.default, IntentTarget::Native(NativeHandler::FilesPreview));

    // Saved user override routes PNG directly to Chrome container and pins it first.
    let mut cfg = SystemConfig::default();
    cfg.set_intent_binding(
        MediaType::ImagePng,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        },
    )
    .unwrap();
    let png = resolve_intent("/data0/Pictures/shot.png", None, None, &cfg.intents, &catalog);
    assert!(png.is_user_override);
    assert_eq!(
        png.default,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        }
    );
    assert!(png.candidates[0].is_default && png.candidates[0].is_user_override);

    // Stale override pointing to an uninstalled container safely falls back to built-in default.
    let png_stale = resolve_intent("/data0/Pictures/shot.png", None, None, &cfg.intents, &[]);
    assert!(!png_stale.is_user_override);
    assert_eq!(png_stale.default, IntentTarget::Native(NativeHandler::FilesPreview));
}

#[test]
fn system_config_round_trips_intent_bindings_and_keeps_v1_compat() {
    let mut cfg = SystemConfig::default();
    cfg.set_intent_binding(
        MediaType::Html,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        },
    )
    .unwrap();
    cfg.set_intent_binding(
        MediaType::SourceCode,
        IntentVerb::View,
        IntentTarget::Native(NativeHandler::CodeEditor),
    )
    .unwrap();

    let encoded = cfg.encode().unwrap();
    let mut decoded = SystemConfig::decode(&encoded).unwrap();
    assert_eq!(decoded, cfg);
    assert!(decoded.clear_intent_binding(MediaType::Html, IntentVerb::View));
    assert!(!decoded.clear_intent_binding(MediaType::Html, IntentVerb::View));

    // Legacy config with zero intent lines still decodes cleanly.
    let legacy = SystemConfig::default().encode().unwrap();
    let legacy_dec = SystemConfig::decode(&legacy).unwrap();
    assert!(legacy_dec.intents.is_empty());
}

#[test]
fn sanitizes_open_filenames_and_guards_launch_script_injection() {
    assert_eq!(
        sanitize_open_filename("/data0/Pictures/Screenshots/my shot (1).png").unwrap(),
        "open/my_shot__1_.png"
    );
    assert_eq!(
        sanitize_open_filename("vol0:/dir/.hidden.txt").unwrap(),
        "open/hidden.txt"
    );
    assert_eq!(
        sanitize_open_filename("/ram/a;rm -rf x.html").unwrap(),
        "open/a_rm_-rf_x.html"
    );
    assert_eq!(
        sanitize_open_filename("/ram/a;rm -rf /.html").unwrap(),
        "open/html"
    );
    // Leading '_', '-', punctuation, spaces, and non-ASCII (e.g. Cyrillic) must always produce
    // an ASCII-alphanumeric leading character so launch.sh accepts CRANOS_OPEN_FILE.
    assert_eq!(
        sanitize_open_filename("/ntfs0/_DSC1234.jpg").unwrap(),
        "open/f__DSC1234.jpg"
    );
    assert_eq!(
        sanitize_open_filename("/ntfs0/-report.pdf").unwrap(),
        "open/f_-report.pdf"
    );
    assert_eq!(
        sanitize_open_filename("/ntfs0/(2026) photo.png").unwrap(),
        "open/f__2026__photo.png"
    );
    let cyrillic = sanitize_open_filename("/ntfs0/Снимок экрана.png").unwrap();
    assert!(cyrillic.starts_with("open/f_") && cyrillic.ends_with(".png"), "{cyrillic}");

    // Long filenames > 96 chars must preserve the file extension for MIME handling in Chrome.
    let long_name = format!("/ntfs2/{}.pdf", "a".repeat(120));
    let sanitized_long = sanitize_open_filename(&long_name).unwrap();
    let base_long = sanitized_long.strip_prefix("open/").unwrap();
    assert!(base_long.len() <= cranos_runtime::intent::MAX_OPEN_FILENAME_LEN);
    assert!(base_long.ends_with(".pdf"), "{sanitized_long}");

    assert!(sanitize_open_filename("/ram/..").is_err());
    assert!(sanitize_open_filename("vol0:/").is_err());

    let catalog = parse_catalog(b"venus chrome+web+render=venus Chrome\n").unwrap();
    for sample in [
        "open/shot_1.png",
        "open/f__DSC1234.jpg",
        &cyrillic,
        &sanitized_long,
    ] {
        let script = catalog[0].script_with_open_file(Some(sample));
        assert!(
            script.contains(&format!("export CRANOS_OPEN_FILE=/work/{sample}\n")),
            "expected launch script to export {sample}, got:\n{script}"
        );
    }
    let script_bad = catalog[0].script_with_open_file(Some("open/bad;id"));
    assert!(!script_bad.contains("CRANOS_OPEN_FILE"));
    let script_trav = catalog[0].script_with_open_file(Some("../etc/passwd"));
    assert!(!script_trav.contains("CRANOS_OPEN_FILE"));
}

#[test]
fn describes_binary_headers_without_garbled_utf8() {
    let png_ihdr = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06\x00\x00\x00";
    let text = describe_binary_preview("/data0/shot.png", MediaType::ImagePng, 4096, png_ihdr);
    assert!(text.contains("image/png (Image)"));
    assert!(text.contains("1920 x 1080 px"));
    assert!(text.contains("Header Hex:"));
}

fn container(key: &str) -> IntentTarget {
    IntentTarget::Container { key: String::from(key) }
}

#[test]
fn the_package_of_a_program_decides_what_it_opens() {
    // No name in this catalog tells what the program does.
    let catalog = parse_catalog(
        b"one alpha Alpha\n\
          two beta Beta\n\
          three webcam Camera\n\
          four gamma+web Gamma\n\
          five audacious Player without data\n\
          six delta Old Player\n",
    )
    .unwrap();
    let programs = [
        ProgramTypes::new("one", "alpha", Some(
            "application/vnd.oasis.opendocument.text\napplication/msword\ntext/plain\n",
        )),
        ProgramTypes::new("two", "beta", Some("audio/x-flac\n  image/png \nBAD\nno-slash\na/b/c\n/x\n")),
        ProgramTypes::new("three", "webcam", None),
        ProgramTypes::new("four", "gamma", Some("x-scheme-handler/https\ntext/html\n")),
        ProgramTypes {
            image: "six".into(),
            program: "delta".into(),
            opens: Opens::Listed(vec!["audio/x-wav".into()]),
        },
    ];
    assert_eq!(programs[1].opens, Opens::Types(vec!["audio/x-flac".into(), "image/png".into()]));
    let open = |path: &str| resolve_intent_for_kind(path, false, None, None, &[], &catalog, &programs);
    let place = |res: &cranos_runtime::intent::IntentResolution, key: &str| {
        res.candidates.iter().position(|c| c.target == container(key)).unwrap()
    };

    // An office document opens in the program that lists it. Before it had no program at all.
    for name in ["letter.odt", "letter.docx", "LETTER.DOC"] {
        assert_eq!(open(name).default, container("one/alpha"), "{name}");
    }
    assert_eq!(open("table.ods").default, IntentTarget::Native(NativeHandler::FilesPreview));

    // The name of a program without data tells nothing.
    let flac = open("song.flac");
    assert_eq!(flac.default, container("two/beta"));
    assert!(place(&flac, "one/alpha") < place(&flac, "five/audacious"));
    assert_eq!(
        resolve_intent("song.flac", None, None, &[], &catalog).default,
        IntentTarget::Native(NativeHandler::FilesPreview)
    );
    // An older image tells its types with its desktop entries.
    assert_eq!(open("song.wav").default, container("six/delta"));

    // A program that takes no file stays at the end of the list.
    let html = open("page.html");
    assert_eq!(place(&html, "three/webcam"), html.candidates.len() - 1);
    assert_eq!(place(&html, "four/gamma"), 3);
    // Only the programs that fit stand in the first menu. A text editor also fits a page.
    let fitting = |res: &cranos_runtime::intent::IntentResolution| -> Vec<String> {
        res.candidates
            .iter()
            .filter(|c| c.fits)
            .filter_map(|c| match &c.target {
                IntentTarget::Container { key } => Some(key.clone()),
                IntentTarget::Native(_) => None,
            })
            .collect()
    };
    assert_eq!(fitting(&html), ["four/gamma", "one/alpha"]);
    assert_eq!(fitting(&open("shot.png")), ["two/beta", "four/gamma"]);
    assert_eq!(fitting(&open("disk.iso")), [""; 0]);
    assert!(html.candidates.iter().all(|c| c.fits || matches!(c.target, IntentTarget::Container { .. })));
    // A program that a person chose fits, also without data.
    let chosen = [IntentBinding {
        media: MediaType::ImagePng,
        verb: IntentVerb::View,
        target: container("five/audacious"),
    }];
    let png = resolve_intent_for_kind("shot.png", false, None, None, &chosen, &catalog, &programs);
    assert_eq!(fitting(&png), ["five/audacious", "two/beta", "four/gamma"]);
    // Source code is plain text for the package.
    let code = open("main.rs");
    assert!(place(&code, "one/alpha") < place(&code, "two/beta"));
}

#[test]
fn a_link_goes_only_to_a_program_that_opens_its_scheme() {
    let catalog = parse_catalog(
        b"one alpha+web Alpha\n\
          two beta Beta\n\
          three gamma+web Gamma\n\
          old chrome+web Chrome\n\
          mail post Post\n",
    )
    .unwrap();
    let https = "x-scheme-handler/https\nx-scheme-handler/http\n";
    let programs = [
        ProgramTypes::new("one", "alpha", Some("text/html\n")),
        // This browser has no network permission.
        ProgramTypes::new("two", "beta", Some(https)),
        ProgramTypes::new("three", "gamma", Some(https)),
        ProgramTypes::new("mail", "post", Some("x-scheme-handler/mailto\n")),
    ];
    let keys = |media, bindings: &[_]| {
        let res = resolve_media(media, None, bindings, &catalog, &programs);
        (res.default.clone(), res.candidates.iter().map(|c| c.target.encode().unwrap()).collect::<Vec<_>>())
    };

    let (default, all) = keys(MediaType::WebLink, &[]);
    assert_eq!(default, container("three/gamma"));
    // Nobody knows what the old program opens. It has the network, so a person can choose it.
    assert_eq!(all, ["container:three/gamma", "native:web", "container:old/chrome"]);
    let only_old = &catalog[3..4];
    assert_eq!(
        resolve_media(MediaType::WebLink, None, &[], only_old, &[]).default,
        IntentTarget::Native(NativeHandler::WebReader)
    );
    assert_eq!(keys(MediaType::MailLink, &[]), (container("mail/post"), vec!["container:mail/post".into()]));

    // The person chooses the browser. The choice stays after a restart.
    let mut cfg = SystemConfig::default();
    cfg.set_intent_binding(MediaType::WebLink, IntentVerb::View, container("old/chrome")).unwrap();
    let cfg = SystemConfig::decode(&cfg.encode().unwrap()).unwrap();
    assert_eq!(keys(MediaType::WebLink, &cfg.intents).0, container("old/chrome"));

    // A saved choice does not give the network to a program without permission.
    let mut cfg = SystemConfig::default();
    cfg.set_intent_binding(MediaType::WebLink, IntentVerb::View, container("two/beta")).unwrap();
    let (default, all) = keys(MediaType::WebLink, &cfg.intents);
    assert_eq!(default, container("three/gamma"));
    assert!(!all.iter().any(|key| key == "container:two/beta"));

    // Without a browser the desktop shows the text itself. Without a mail program nothing opens.
    let none = resolve_media(MediaType::WebLink, None, &[], &[], &[]);
    assert_eq!(none.default, IntentTarget::Native(NativeHandler::WebReader));
    assert!(resolve_media(MediaType::MailLink, None, &[], &[], &[]).candidates.is_empty());
}

#[test]
fn a_program_from_kept_memory_has_five_seconds_after_it_runs_again() {
    let mut open = KeptOpen::file("note.txt");
    // A slow restore counts for nothing.
    assert!(!open.is_awake() && !open.is_lost(u64::MAX));
    open.wake(1_000);
    open.wake(9_000);
    assert!(open.is_awake());
    assert!(!open.is_lost(1_000 + KEPT_OPEN_NS - 1));
    assert!(open.is_lost(1_000 + KEPT_OPEN_NS));
    let text = "Letters came back as you left it and cannot open note.txt. Quit it, then open the file again.";
    assert_eq!(open.lost_text("Letters"), text);
    let text = "Reader came back as you left it and cannot open the address. Quit it, then open the address again.";
    assert_eq!(KeptOpen::address().lost_text("Reader"), text);
}

fn described(script: &str, entries: &[&str]) -> Option<(Option<String>, Vec<String>)> {
    let entries: Vec<String> = entries.iter().map(|text| String::from(*text)).collect();
    described_by_entries(script, &entries).map(|found| (found.name, found.types))
}

fn listed(script: &str, entries: &[&str]) -> Option<Vec<String>> {
    described(script, entries).map(|(_, types)| types)
}

#[test]
fn the_desktop_entry_gives_the_name_of_a_program() {
    let name = |script: &str, entries: &[&str]| described(script, entries).unwrap().0;
    let entry = |file: &str| format!("[Desktop Entry]\nName[ru]=Другое\n{file}\n[Desktop Action new]\nName=New Window\nExec=other\n");
    let writer = entry("Name=Suite  Writer\nExec=suite --writer %U");
    let sheets = entry("Name=Suite Sheets\nExec=suite --calc %U");
    let hidden = entry("Name=Handler of links\nNoDisplay=true\nExec=suite --calc %u");
    let second = entry("Name=Second entry\nExec=suite --calc %U");
    let all = [&*writer, &*hidden, &*sheets, &*second];
    assert_eq!(name("exec /usr/bin/suite --writer", &all).as_deref(), Some("Suite Writer"));
    // The first visible entry of the same command counts.
    assert_eq!(name("exec /usr/bin/suite --calc", &all).as_deref(), Some("Suite Sheets"));
    assert_eq!(name("exec suite --calc", &[&*hidden]).as_deref(), Some("Handler of links"));
    // An entry without a name, with an empty name, with a long name and with other letters.
    assert_eq!(name("exec suite", &[&*entry("Exec=suite")]), None);
    assert_eq!(name("exec suite", &[&*entry("Name= \u{7}\nExec=suite")]), None);
    let long = name("exec suite", &[&*entry(&format!("Name={}\nExec=suite", "ab ".repeat(40)))]).unwrap();
    assert!(long.len() <= 36 && long.starts_with("ab ab") && !long.ends_with(' '), "{long:?}");
    assert_eq!(name("exec suite", &[&*entry("Name=Блокнот\nExec=suite")]).as_deref(), Some("Блокнот"));
}

#[test]
fn an_older_image_tells_its_types_with_its_desktop_entries() {
    let entry = |exec: &str, types: &str| {
        format!("# a comment\n[Desktop Entry]\nType=Application\nName=Any\nExec={exec}\nMimeType={types}\n\n[Desktop Action new]\nExec=other --new\nMimeType=image/png;\n")
    };
    // The start script of an older builder.
    let script = |command: &str| {
        format!("#!/bin/bash\nset -euo pipefail\n# other is no command here\nif [[ -n ${{CRANOS_OPEN_FILE:-}} && -r $CRANOS_OPEN_FILE ]]; then\n    exec {command} \"$CRANOS_OPEN_FILE\"\nfi\nexec {command}\n")
    };
    let writer = entry("suite --writer %U", "application/msword;Text/Plain; ;bad;");
    let sheets = entry("suite --calc %U", "application/vnd.ms-excel;text/plain;");
    let player = entry("env HOME=/tmp \"/opt/my player/play\" --fifty%% %f", "audio/flac;");
    let terminal = entry("term", "inode/directory;");
    let files = entry("walk %F", "inode/directory;text/x-note;");
    let all = [&*writer, &*sheets, &*player, &*terminal, &*files];

    // All entries of the same program count. A path in the script does not matter.
    for command in ["suite --writer", "/usr/bin/suite --writer", "'/usr/bin/suite' \"--writer\""] {
        assert_eq!(
            listed(&script(command), &all).unwrap(),
            ["application/msword", "text/plain", "application/vnd.ms-excel"],
            "{command}"
        );
    }
    assert_eq!(listed(&script("'/opt/my player/play' --fifty%"), &all).unwrap(), ["audio/flac"]);
    assert_eq!(listed(&script("env HOME=/tmp '/opt/my player/play' --fifty%"), &all).unwrap(), ["audio/flac"]);
    let place = entry("show --file=%f", "image/png;");
    assert_eq!(listed(&script("show --file="), &[&place]).unwrap(), ["image/png"]);
    // The program in a terminal counts and not the terminal.
    assert_eq!(listed(&script("term walk"), &all).unwrap(), ["inode/directory", "text/x-note"]);
    assert_eq!(listed(&script("term -e walk"), &all).unwrap(), ["inode/directory", "text/x-note"]);
    assert_eq!(listed(&script("term"), &all).unwrap(), ["inode/directory"]);

    // Another command, a word inside a comment, a second section and a broken entry give nothing.
    assert_eq!(listed(&script("suites --writer"), &all), None);
    assert_eq!(listed(&script("other"), &["[Desktop Entry]\nName=Other\n", "", "Exec=other\n"]), None);
    assert_eq!(listed(&script("other --new"), &all), None);
    assert_eq!(listed(&script("quiet"), &["[Desktop Entry]\nExec=\n", "[Desktop Entry]\nExec=%U\n"]), None);
    assert_eq!(listed("", &all), None);
    // A program without types stays a known program.
    assert_eq!(listed(&script("quiet"), &["[Desktop Entry]\nExec=quiet %f\n"]).unwrap(), [""; 0]);
}

#[test]
fn an_older_image_gets_web_links_and_no_mail_links() {
    let catalog = parse_catalog(b"one reader+web Reader\ntwo offline Offline\n").unwrap();
    let types = || vec!["x-scheme-handler/https".into(), "x-scheme-handler/mailto".into()];
    let programs = |opens: fn(Vec<String>) -> Opens| {
        [("one", "reader"), ("two", "offline")].map(|(image, program)| ProgramTypes {
            image: image.into(),
            program: program.into(),
            opens: opens(types()),
        })
    };
    let targets = |media, programs: &[ProgramTypes]| -> Vec<IntentTarget> {
        resolve_media(media, None, &[], &catalog, programs).candidates.into_iter().map(|c| c.target).collect()
    };
    let web = [container("one/reader"), IntentTarget::Native(NativeHandler::WebReader)];
    assert_eq!(targets(MediaType::WebLink, &programs(Opens::Listed)), web);
    assert_eq!(targets(MediaType::WebLink, &programs(Opens::Types)), web);
    assert_eq!(targets(MediaType::MailLink, &programs(Opens::Listed)), []);
    assert_eq!(targets(MediaType::MailLink, &programs(Opens::Types)).len(), 2);
}

#[test]
fn a_program_of_an_older_image_takes_no_file_while_it_runs() {
    use cranos_runtime::program_types::cannot_open_while_running;
    let old = Opens::Listed(vec!["text/plain".into()]);
    assert!(!old.is_told() && Opens::Nothing.is_told() && Opens::Types(vec![]).is_told());
    assert_eq!(cannot_open_while_running("Any", Some(&old)), cannot_open_while_running("Any", None));
}
