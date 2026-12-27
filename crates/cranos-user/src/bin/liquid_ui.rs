//! Ordinary native Cranpose application rendering precompiled `cranpose-liquid` controls
//! in an isolated Ring-3 native ELF process over the versioned `cranos-abi` surface PAL.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../shell.rs"]
mod shell;

use cranpose::liquid::prelude::*;
use cranpose::prelude::*;

#[composable]
fn liquid_app() {
    let taps = remember(|| mutableStateOf(0u32)).with(|s| *s);
    let glass_mode = remember(|| mutableStateOf(false)).with(|s| *s);

    LiquidTheme(LiquidThemeSpec::system(SchemeMode::Dark), move || {
        let count = taps.get();
        let active_glass = glass_mode.get();
        let banner_color = match (count % 3, active_glass) {
            (0, false) => Color::from_rgb_u8(28, 46, 78),
            (1, false) => Color::from_rgb_u8(36, 118, 84),
            (2, false) => Color::from_rgb_u8(132, 74, 34),
            (0, true) => Color::from_rgb_u8(94, 48, 138),
            (1, true) => Color::from_rgb_u8(24, 130, 156),
            _ => Color::from_rgb_u8(152, 54, 96),
        };
        Column(
            Modifier::empty()
                .fill_max_size()
                .background(Color::from_rgb_u8(14, 20, 32))
                .padding(24.0),
            ColumnSpec::default(),
            move || {
                Box(
                    Modifier::empty()
                        .width(512.0)
                        .height(56.0)
                        .background(banner_color)
                        .padding(12.0),
                    BoxSpec::default(),
                    move || {
                        let mode_name = if active_glass { "GLASS" } else { "SOLID" };
                        Text(
                            format!("Ring-3 Liquid UI | taps={count} | mode={mode_name}"),
                            Modifier::empty(),
                            TextStyle {
                                span_style: SpanStyle {
                                    color: Some(Color::from_rgb_u8(244, 248, 255)),
                                    font_size: cranpose::text::TextUnit::Sp(20.0),
                                    ..Default::default()
                                },
                                ..Default::default()
                            },
                        );
                    },
                );

                Box(Modifier::empty().height(16.0), BoxSpec::default(), || {});

                LiquidCard(
                    Modifier::empty().width(512.0).height(260.0).padding(20.0),
                    move || {
                        Column(
                            Modifier::empty().fill_max_size(),
                            ColumnSpec::default(),
                            move || {
                                GlassButton(
                                    Modifier::empty().width(220.0).height(56.0),
                                    GlassButtonSpec::prominent(),
                                    move || taps.set(taps.get().saturating_add(1)),
                                    move || {
                                        GlassButtonLabel(
                                            format!("Boost ({count})").into(),
                                            GlassButtonSpec::prominent(),
                                        );
                                    },
                                );

                                Box(Modifier::empty().height(20.0), BoxSpec::default(), || {});

                                LiquidToggle(Modifier::empty(), active_glass, move |next| {
                                    glass_mode.set(next)
                                });
                            },
                        );
                    },
                );
            },
        );
    });
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    version: u64,
    now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
) -> u64 {
    unsafe { shell::frame(version, now, event, first, pixels, capacity, liquid_app) }
}
