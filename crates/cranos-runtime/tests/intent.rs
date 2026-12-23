use cranos_runtime::intent::{
    IntentBinding, IntentTarget, IntentVerb, KEPT_OPEN_NS, KeptOpen, MediaType, NativeHandler, describe_binary_preview,
    resolve_intent, resolve_intent_for_kind, resolve_media, sanitize_open_filename,
};
use cranos_runtime::linux_app::parse as parse_catalog;
use cranos_runtime::program_types::{Opens, ProgramTypes};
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

    // Audio prefers matching Linux player over generic browser, excludes VR container.
    let flac = resolve_intent("/ntfs0/track.flac", None, None, &[], &catalog);
    assert_eq!(flac.verb, IntentVerb::Play);
    assert_eq!(
        flac.default,
        IntentTarget::Container {
            key: String::from("music/audacious"),
        }
    );
    assert!(
        !flac.candidates.iter().any(|c| matches!(&c.target, IntentTarget::Container { key } if key.contains("vrbs"))),
        "VR-bus containers must not appear as generic file-open targets"
    );

    // PDF prefers browser container when installed; falls back to native preview when catalog empty.
    let pdf = resolve_intent("/data0/spec.pdf", None, None, &[], &catalog);
    assert_eq!(
        pdf.default,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        }
    );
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
    // No name in this catalog tells what the program does. "webcam" looks like a browser.
    let catalog = parse_catalog(
        b"one alpha Alpha\n\
          two beta Beta\n\
          three webcam Camera\n\
          four gamma+web Gamma\n\
          five audacious Old Player\n",
    )
    .unwrap();
    let programs = [
        ProgramTypes::new("one", "alpha", Some(
            "application/vnd.oasis.opendocument.text\napplication/msword\ntext/plain\n",
        )),
        ProgramTypes::new("two", "beta", Some("audio/x-flac\n  image/png \nBAD\nno-slash\na/b/c\n/x\n")),
        ProgramTypes::new("three", "webcam", None),
        ProgramTypes::new("four", "gamma", Some("x-scheme-handler/https\ntext/html\n")),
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

    // The listed type wins against the name of an old image.
    let flac = open("song.flac");
    assert_eq!(flac.default, container("two/beta"));
    assert!(place(&flac, "five/audacious") < place(&flac, "one/alpha"));
    // An old image without data keeps its guess.
    assert_eq!(resolve_intent("song.flac", None, None, &[], &catalog).default, container("five/audacious"));

    // A program that takes no file stays at the end of the list.
    let html = open("page.html");
    assert_eq!(place(&html, "three/webcam"), html.candidates.len() - 1);
    assert_eq!(place(&html, "four/gamma"), 3);
    // Source code is plain text for the package.
    let code = open("main.rs");
    assert!(place(&code, "one/alpha") < place(&code, "two/beta"));
}

#[test]
fn programs_for_another_type_stand_in_the_second_list() {
    let catalog = parse_catalog(
        b"one keys Passwords\n\
          two sheets Sheets\n\
          three gamma+web Gamma\n\
          four tool Tool\n\
          old audacious Old Player\n\
          old keys Old Passwords\n\
          pkgbuilder pkgbuilder+web Package Builder\n",
    )
    .unwrap();
    let programs = [
        ProgramTypes::new("one", "keys", Some("application/x-keepass2\n")),
        ProgramTypes::new("two", "sheets", Some("text/csv\napplication/vnd.oasis.opendocument.spreadsheet\n")),
        ProgramTypes::new("three", "gamma", Some("x-scheme-handler/https\ntext/html\n")),
        // This package takes a file and names no types.
        ProgramTypes::new("four", "tool", Some("")),
    ];
    let lists = |path: &str, bindings: &[IntentBinding]| {
        let found = resolve_intent_for_kind(path, false, None, None, bindings, &catalog, &programs);
        let names = |fits| -> Vec<String> {
            let of_list = found.candidates.iter().filter(|c| c.fits == fits);
            of_list.filter(|c| matches!(c.target, IntentTarget::Container { .. })).map(|c| c.label.clone()).collect()
        };
        assert!(found.candidates.iter().all(|c| c.fits || matches!(c.target, IntentTarget::Container { .. })));
        (names(true), names(false))
    };

    let (fits, others) = lists("page.html", &[]);
    assert_eq!(fits, ["Gamma"]);
    assert_eq!(others, ["Passwords", "Sheets", "Tool", "Old Player", "Old Passwords"]);
    assert_eq!(lists("table.ods", &[]).0, ["Sheets"]);
    // An image from an older builder has no types. The name of the program gives a guess.
    assert_eq!(lists("song.flac", &[]).0, ["Old Player", "Gamma"]);
    assert_eq!(lists("data.unknown", &[]).0, Vec::<String>::new());

    // The choice of the person fits. It cannot be the package builder.
    let chosen = |key: &str| [IntentBinding { media: MediaType::Html, verb: IntentVerb::View, target: container(key) }];
    assert_eq!(lists("page.html", &chosen("four/tool")).0, ["Tool", "Gamma"]);
    assert_eq!(lists("page.html", &chosen("pkgbuilder/pkgbuilder")), (fits, others));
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
    assert_eq!(all, ["container:three/gamma", "native:web", "container:old/chrome"]);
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
