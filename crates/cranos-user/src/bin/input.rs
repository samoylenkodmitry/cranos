//! Exercise the standard Cranpose text field in an independent process.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../shell.rs"]
mod shell;

use cranpose::{BasicTextField, TextFieldState, prelude::*};

#[composable]
fn field() {
    let text = remember(|| TextFieldState::new("")).with(Clone::clone);
    BasicTextField(
        text,
        Modifier::empty()
            .fill_max_size()
            .background(Color::from_rgb_u8(26, 42, 65))
            .padding(18.0),
        TextStyle {
            span_style: SpanStyle {
                color: Some(Color::from_rgb_u8(240, 244, 252)),
                font_size: cranpose::text::TextUnit::Sp(28.),
                ..Default::default()
            },
            ..Default::default()
        },
    );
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
    unsafe { shell::frame(version, now, event, first, pixels, capacity, field) }
}
