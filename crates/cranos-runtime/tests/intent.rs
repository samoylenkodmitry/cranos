use cranos_runtime::intent::{
    IntentTarget, IntentVerb, MediaType, NativeHandler, describe_binary_preview, resolve_intent,
    sanitize_open_filename,
};
use cranos_runtime::linux_app::parse as parse_catalog;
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
