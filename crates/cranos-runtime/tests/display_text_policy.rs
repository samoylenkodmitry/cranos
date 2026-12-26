use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::display_text_policy::{
    AccessibilityProfile, ConnectorName, DISPLAY_TEXT_MAGIC, DisplayKind, DisplayTextPolicyConfig,
    DisplayTextPolicyEngine, FallbackResolver, FontFaceId, FontFaceMeta, FontFamilyName, FontRole,
    HintingMode, MAX_GLYPH_ATLAS_PX_X100, MIN_GLYPH_ATLAS_PX_X100, MonitorOrientation,
    MonitorTextProfile, ResolutionTier, ScriptClass, ScriptMask, SrgbColor, SubpixelLayout,
    classify_codepoint, compute_raster_params, contrast_ratio_x100, evaluate_contrast,
    resolve_surface_policy, run_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

fn srgb_to_linear_ref(c: u8) -> f64 {
    let s = f64::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn wcag_ratio_x100_ref(fg: SrgbColor, bg: SrgbColor) -> f64 {
    let lum = |c: SrgbColor| {
        0.2126 * srgb_to_linear_ref(c.r)
            + 0.7152 * srgb_to_linear_ref(c.g)
            + 0.0722 * srgb_to_linear_ref(c.b)
    };
    let l1 = lum(fg);
    let l2 = lum(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    ((hi + 0.05) / (lo + 0.05)) * 100.0
}

#[test]
fn multi_script_fallback_coverage_latin_ukrainian_greek_cjk_emoji_math_no_tofu() {
    let mut resolver = FallbackResolver::cranos_default();
    assert_eq!(resolver.face_count(), 8);

    // Every major international & technical script resolves cleanly with 0 tofu across UiSans.
    let samples = [
        ('A', ScriptClass::Latin, ResolutionTier::PrimaryRole),
        ('é', ScriptClass::Latin, ResolutionTier::PrimaryRole),
        ('Ї', ScriptClass::Cyrillic, ResolutionTier::PrimaryRole),
        ('Ґ', ScriptClass::Cyrillic, ResolutionTier::PrimaryRole),
        ('Я', ScriptClass::Cyrillic, ResolutionTier::PrimaryRole),
        ('Ω', ScriptClass::Greek, ResolutionTier::PrimaryRole),
        ('你', ScriptClass::CjkUnified, ResolutionTier::FallbackChain),
        ('あ', ScriptClass::CjkUnified, ResolutionTier::FallbackChain),
        ('한', ScriptClass::CjkUnified, ResolutionTier::FallbackChain),
        (
            'ا',
            ScriptClass::ArabicHebrew,
            ResolutionTier::FallbackChain,
        ),
        (
            'ש',
            ScriptClass::ArabicHebrew,
            ResolutionTier::FallbackChain,
        ),
        ('🚀', ScriptClass::Emoji, ResolutionTier::FallbackChain),
        ('∑', ScriptClass::MathSymbols, ResolutionTier::PrimaryRole),
        ('┌', ScriptClass::BoxDrawing, ResolutionTier::FallbackChain),
    ];

    for (ch, want_script, want_tier) in samples {
        assert_eq!(classify_codepoint(ch), want_script, "char '{ch}'");
        let res = resolver.resolve_codepoint_face(FontRole::UiSans, ch);
        assert_eq!(res.script, want_script);
        assert_eq!(res.tier, want_tier, "unexpected tier for '{ch}'");
        assert!(!res.is_tofu, "unexpected tofu for '{ch}'");
        assert!(res.face_id.is_some());
        if want_script == ScriptClass::Emoji {
            assert!(res.is_color_emoji);
            assert_eq!(res.family.as_str(), "cran-emoji");
        }
    }
    assert_eq!(resolver.tofu_events(), 0);

    // CodeMono serves BoxDrawing as primary role directly.
    let box_mono = resolver.resolve_codepoint_face(FontRole::CodeMono, '█');
    assert_eq!(box_mono.tier, ResolutionTier::PrimaryRole);
    assert_eq!(box_mono.family.as_str(), "cran-mono");

    // Preferred family override elevates an alternate primary face over higher base priority.
    let mut alt_mono = FontFaceMeta::new(
        FontFaceId(50),
        FontFamilyName::new("jetbrains-mono"),
        FontRole::CodeMono,
        50,
        ScriptMask::LATIN_CYRILLIC,
    );
    alt_mono.fallback_mask = ScriptMask::from_scripts(&[ScriptClass::BoxDrawing]);
    resolver.register_face(alt_mono).unwrap();
    resolver.set_role_preference(FontRole::CodeMono, FontFamilyName::new("jetbrains-mono"));
    let pref_hit = resolver.resolve_codepoint_face(FontRole::CodeMono, 'A');
    assert_eq!(pref_hit.tier, ResolutionTier::PrimaryRole);
    assert_eq!(pref_hit.family.as_str(), "jetbrains-mono");

    // Custom minimal stack: SystemFallback guarantees resolution when primary lacks script.
    let mut min_with_fb = FallbackResolver::empty();
    min_with_fb
        .register_face(FontFaceMeta::new(
            FontFaceId(1),
            FontFamilyName::new("latin-only"),
            FontRole::UiSans,
            100,
            ScriptMask::LATIN,
        ))
        .unwrap();
    let mut sys_fb = FontFaceMeta::new(
        FontFaceId(99),
        FontFamilyName::new("emergency-fallback"),
        FontRole::SystemDisplay,
        10,
        ScriptMask::EMPTY,
    );
    sys_fb.fallback_mask = ScriptMask::ALL;
    sys_fb.is_system_fallback = true;
    min_with_fb.register_face(sys_fb).unwrap();

    let fb_hit = min_with_fb.resolve_codepoint_face(FontRole::UiSans, '你');
    assert_eq!(fb_hit.tier, ResolutionTier::SystemFallback);
    assert_eq!(fb_hit.family.as_str(), "emergency-fallback");
    assert!(!fb_hit.is_tofu);
    assert_eq!(min_with_fb.system_fallback_resolutions(), 1);

    // Stripped resolver with zero coverage for CJK fails closed and tracks missing-glyph tofu.
    let mut no_fb = FallbackResolver::empty();
    no_fb
        .register_face(FontFaceMeta::new(
            FontFaceId(1),
            FontFamilyName::new("latin-only"),
            FontRole::UiSans,
            100,
            ScriptMask::LATIN,
        ))
        .unwrap();
    let tofu = no_fb.resolve_codepoint_face(FontRole::UiSans, '你');
    assert_eq!(tofu.tier, ResolutionTier::MissingTofu);
    assert!(tofu.is_tofu);
    assert_eq!(tofu.face_id, None);
    assert_eq!(no_fb.tofu_events(), 1);
    assert_eq!(no_fb.last_missing_codepoint(), Some('你' as u32));
}

#[test]
fn mixed_dpi_1080p_rgb_vs_4k_hidpi_grayscale_vr_and_rotated_subpixel_selection() {
    let laptop_1080p = MonitorTextProfile {
        connector: ConnectorName::new("eDP-1"),
        scale_pct: 100,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Normal0,
        display_kind: DisplayKind::LaptopPanel,
        native_dpi: 141,
    };
    let hdmi_4k = MonitorTextProfile {
        connector: ConnectorName::new("HDMI-A-1"),
        scale_pct: 200,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Normal0,
        display_kind: DisplayKind::DesktopMonitor,
        native_dpi: 163,
    };
    let rotated_1080p = MonitorTextProfile {
        connector: ConnectorName::new("DP-1"),
        scale_pct: 100,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Rotate90,
        display_kind: DisplayKind::DesktopMonitor,
        native_dpi: 96,
    };
    let vr_hmd = MonitorTextProfile {
        connector: ConnectorName::new("VR-0"),
        scale_pct: 100,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Normal0,
        display_kind: DisplayKind::VrHeadset,
        native_dpi: 450,
    };
    let bgr_forced = MonitorTextProfile {
        override_subpixel: Some(SubpixelLayout::BgrHorizontal),
        ..hdmi_4k
    };

    assert_eq!(
        laptop_1080p.effective_subpixel(),
        SubpixelLayout::RgbHorizontal
    );
    assert_eq!(hdmi_4k.effective_subpixel(), SubpixelLayout::GrayscaleOnly);
    assert_eq!(
        rotated_1080p.effective_subpixel(),
        SubpixelLayout::GrayscaleOnly
    );
    assert_eq!(vr_hmd.effective_subpixel(), SubpixelLayout::GrayscaleOnly);
    assert_eq!(
        bgr_forced.effective_subpixel(),
        SubpixelLayout::BgrHorizontal
    );

    let a11y_125 = AccessibilityProfile {
        text_scale_pct: 125,
        bold_ui_text: true,
        ..AccessibilityProfile::default()
    };

    let rp_laptop = compute_raster_params(16, laptop_1080p, a11y_125);
    assert_eq!(rp_laptop.subpixel, SubpixelLayout::RgbHorizontal);
    assert_eq!(rp_laptop.hinting, HintingMode::SubpixelGridFit);
    assert_eq!(rp_laptop.scaled_px_x100, 2000); // 16 * 100% * 125% = 20.00 px
    assert_eq!(rp_laptop.combined_scale_pct, 125);
    assert_eq!(rp_laptop.bold_weight_offset, 120);
    assert!(rp_laptop.stem_darkening);

    let rp_4k = compute_raster_params(16, hdmi_4k, a11y_125);
    assert_eq!(rp_4k.subpixel, SubpixelLayout::GrayscaleOnly);
    assert_eq!(rp_4k.hinting, HintingMode::LightVertical);
    assert_eq!(rp_4k.scaled_px_x100, 4000); // 16 * 200% * 125% = 40.00 px
    assert_eq!(rp_4k.combined_scale_pct, 250);

    // Atlas clamping holds safely on extreme base_pt + scale combinations.
    let huge = compute_raster_params(
        200,
        MonitorTextProfile {
            scale_pct: 400,
            ..hdmi_4k
        },
        AccessibilityProfile {
            text_scale_pct: 500,
            ..AccessibilityProfile::default()
        },
    );
    assert_eq!(huge.scaled_px_x100, MAX_GLYPH_ATLAS_PX_X100);

    let tiny = compute_raster_params(
        2,
        MonitorTextProfile {
            scale_pct: 50,
            ..laptop_1080p
        },
        AccessibilityProfile {
            text_scale_pct: 20,
            ..AccessibilityProfile::default()
        },
    );
    assert_eq!(tiny.scaled_px_x100, MIN_GLYPH_ATLAS_PX_X100);
}

#[test]
fn wcag_aa_aaa_contrast_checker_srgb_lut_accuracy_and_liquid_glass_legibility() {
    // Verify integer sRGB LUT against floating-point IEC 61966-2-1 WCAG formula.
    let pairs = [
        (SrgbColor::BLACK, SrgbColor::WHITE),
        (SrgbColor::new(118, 118, 118), SrgbColor::WHITE),
        (SrgbColor::new(89, 89, 89), SrgbColor::WHITE),
        (SrgbColor::new(210, 225, 245), SrgbColor::new(18, 24, 38)),
        (SrgbColor::new(12, 13, 15), SrgbColor::new(12, 13, 15)),
        (SrgbColor::new(255, 90, 0), SrgbColor::new(20, 20, 25)),
    ];
    for (fg, bg) in pairs {
        let got = contrast_ratio_x100(fg, bg);
        let want = wcag_ratio_x100_ref(fg, bg).round() as u32;
        assert!(
            got.abs_diff(want) <= 1,
            "ratio mismatch for ({fg:?}, {bg:?}): got={got}, want={want}"
        );
    }

    assert_eq!(
        contrast_ratio_x100(SrgbColor::BLACK, SrgbColor::WHITE),
        2100
    );
    assert_eq!(contrast_ratio_x100(SrgbColor::BLACK, SrgbColor::BLACK), 100);

    // Gray #767676 on White passes AA normal (4.54:1) but fails AAA (7:1).
    let gray_on_white = evaluate_contrast(
        SrgbColor::new(118, 118, 118),
        SrgbColor::WHITE,
        false,
        AccessibilityProfile::default(),
    );
    assert!(gray_on_white.passes_aa);
    assert!(!gray_on_white.passes_aaa);
    assert!(gray_on_white.passes_policy);

    let enforced = evaluate_contrast(
        SrgbColor::new(118, 118, 118),
        SrgbColor::WHITE,
        false,
        AccessibilityProfile {
            high_contrast: true,
            focus_ring_px: 1,
            ..AccessibilityProfile::default()
        },
    );
    assert!(!enforced.passes_policy);
    assert_eq!(enforced.resolved_fg, SrgbColor::BLACK);

    // On dark background, high_contrast snaps dim foreground to WHITE.
    let dark_enforced = evaluate_contrast(
        SrgbColor::new(90, 90, 95),
        SrgbColor::new(12, 16, 24),
        false,
        AccessibilityProfile {
            high_contrast: true,
            ..AccessibilityProfile::default()
        },
    );
    assert_eq!(dark_enforced.resolved_fg, SrgbColor::WHITE);

    // Liquid Glass legibility & animation checks.
    let normal_surface = resolve_surface_policy(AccessibilityProfile::default());
    assert!(normal_surface.use_translucent_glass);
    assert!(normal_surface.backdrop_blur_radius_px > 0);
    assert_eq!(normal_surface.animation_duration_scale_pct, 100);

    let accessible_surface = resolve_surface_policy(AccessibilityProfile {
        reduce_motion: true,
        reduce_transparency: true,
        high_contrast: true,
        focus_ring_px: 1,
        ..AccessibilityProfile::default()
    });
    assert!(!accessible_surface.use_translucent_glass);
    assert_eq!(accessible_surface.backdrop_blur_radius_px, 0);
    assert_eq!(accessible_surface.background_alpha_pct, 100);
    assert_eq!(accessible_surface.animation_duration_scale_pct, 0);
    assert!(accessible_surface.focus_ring_px >= 3);

    // Dyslexia preset enables relaxed line height & non-zero tracking cleanly.
    let dys = AccessibilityProfile::dyslexia_friendly();
    let rp_dys = compute_raster_params(14, MonitorTextProfile::default(), dys);
    assert_eq!(rp_dys.letter_spacing_milli_em, 80);
    assert_eq!(rp_dys.line_height_pct, 150);
    assert_eq!(rp_dys.focus_ring_px, 3);
}

#[test]
fn crntxt01_codec_roundtrip_and_fail_closed_corruption_recovery() {
    let cfg = DisplayTextPolicyConfig {
        role_families: [
            FontFamilyName::new("inter-display"),
            FontFamilyName::new("jetbrains-mono"),
            FontFamilyName::new("source-serif-4"),
            FontFamilyName::new("cran-display"),
        ],
        accessibility: AccessibilityProfile {
            text_scale_pct: 135,
            high_contrast: true,
            reduce_motion: true,
            reduce_transparency: false,
            bold_ui_text: true,
            letter_spacing_milli_em: 45,
            focus_ring_px: 4,
        },
        monitors: vec![
            MonitorTextProfile {
                connector: ConnectorName::new("eDP-1"),
                scale_pct: 125,
                physical_subpixel: SubpixelLayout::RgbHorizontal,
                override_subpixel: None,
                orientation: MonitorOrientation::Normal0,
                display_kind: DisplayKind::LaptopPanel,
                native_dpi: 141,
            },
            MonitorTextProfile {
                connector: ConnectorName::new("HDMI-A-1"),
                scale_pct: 200,
                physical_subpixel: SubpixelLayout::RgbHorizontal,
                override_subpixel: Some(SubpixelLayout::BgrHorizontal),
                orientation: MonitorOrientation::Rotate90,
                display_kind: DisplayKind::DesktopMonitor,
                native_dpi: 163,
            },
        ],
    };

    let bytes = cfg.encode().expect("valid config encodes");
    assert_eq!(&bytes[..8], &DISPLAY_TEXT_MAGIC);
    let (decoded, err) = DisplayTextPolicyConfig::decode_or_default(&bytes);
    assert_eq!(err, None);
    assert_eq!(decoded, cfg);

    // Round-trip through engine preserves role preferences, accessibility, and monitor profiles.
    let engine = DisplayTextPolicyEngine::from_config(&decoded).unwrap();
    assert_eq!(
        engine
            .resolver()
            .role_preference(FontRole::CodeMono)
            .as_str(),
        "jetbrains-mono"
    );
    assert_eq!(engine.accessibility(), decoded.accessibility);
    let hdmi_rp = engine.raster_params_for_connector(ConnectorName::new("HDMI-A-1"), 12);
    assert_eq!(hdmi_rp.subpixel, SubpixelLayout::BgrHorizontal); // manual override kept
    assert_eq!(hdmi_rp.scaled_px_x100, 3240); // 12 * 200% * 135% = 32.40 px

    // Fail-closed checks on truncation, magic/version/reserved mismatch, and bit flips.
    assert!(DisplayTextPolicyConfig::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(DisplayTextPolicyConfig::decode(&[]).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'Z';
    assert!(DisplayTextPolicyConfig::decode(&bad_magic).is_err());

    let mut bad_ver = bytes.clone();
    bad_ver[8] = 2;
    assert!(DisplayTextPolicyConfig::decode(&bad_ver).is_err());

    for pos in [9usize, 10, 12, 16, bytes.len() - 20, bytes.len() - 1] {
        let mut flipped = bytes.clone();
        flipped[pos] ^= 0x01;
        let (fallback, err) = DisplayTextPolicyConfig::decode_or_default(&flipped);
        assert!(err.is_some(), "bit flip at {pos} must fail closed");
        assert_eq!(fallback, DisplayTextPolicyConfig::default());
    }
}

#[test]
fn hot_path_zero_heap_allocations_over_five_thousand_lookups() {
    let mut engine = DisplayTextPolicyEngine::new();
    let edp = ConnectorName::new("eDP-1");
    let hdmi = ConnectorName::new("HDMI-A-1");
    engine
        .upsert_monitor(MonitorTextProfile::default())
        .unwrap();
    engine
        .upsert_monitor(MonitorTextProfile {
            connector: hdmi,
            scale_pct: 200,
            ..MonitorTextProfile::default()
        })
        .unwrap();

    let chars = ['A', 'Ї', 'Ω', '你', 'ا', '🚀', '∑', '┌'];
    let roles = FontRole::ALL;

    let allocs = measure_allocs(|| {
        for i in 0..5_000usize {
            let ch = chars[i % chars.len()];
            let role = roles[i % roles.len()];
            let conn = if i % 2 == 0 { edp } else { hdmi };
            let _ = engine.resolve_codepoint(role, ch);
            let _ = engine.raster_params_for_connector(conn, 14);
            let _ = evaluate_contrast(
                SrgbColor::new(220, 220, 220),
                SrgbColor::new(24, 24, 28),
                false,
                engine.accessibility(),
            );
            let _ = engine.surface_policy();
        }
    });

    assert_eq!(
        allocs, 0,
        "display text hot-path lookups must make 0 heap allocations"
    );
}

#[test]
fn selftest_and_status_json_report_expected_fields() {
    let (ok, selftest) = run_selftest();
    assert!(ok, "display_text_policy selftest failed: {selftest}");
    assert!(selftest.contains("\"passed\":true"));
    assert!(selftest.contains("\"tofu_events\":0"));
    assert!(selftest.contains("\"crntxt01_ok\":true"));

    let mut engine = DisplayTextPolicyEngine::new();
    engine
        .upsert_monitor(MonitorTextProfile::default())
        .unwrap();
    let status = engine.status_json();
    assert!(status.contains("\"text_scale_pct\":100"));
    assert!(status.contains("\"ui_sans\":\"cran-ui-sans\""));
    assert!(status.contains("\"connector\":\"eDP-1\""));
}
