//! The part of a window that a person sees.
//!
//! Windows gives a window an invisible strip on its left, right and lower side, about 7 pixels wide, that
//! takes the mouse for a change of the size. The picture of a window has this strip in black. So CranOS gets
//! only the part inside of it, and all sizes and places of the desktop mean this part.

/// The edges in pixels: left, top, right and lower one.
pub type Edges = [i32; 4];

/// The seen part of the whole window. `frame` comes from the window manager of Windows. It is unknown for a
/// window without this manager, and it can be older than `window` during a change of the size.
pub fn seen_part(window: Edges, frame: Option<Edges>) -> Edges {
    let Some(frame) = frame else { return window };
    let part = [
        frame[0].max(window[0]),
        frame[1].max(window[1]),
        frame[2].min(window[2]),
        frame[3].min(window[3]),
    ];
    if part[0] < part[2] && part[1] < part[3] { part } else { window }
}

/// Windows can give a black picture of a new window before it has put the window together. The agent waits for
/// this many turns of the screen at most, because a program can also be black.
pub const BLACK_TURNS: u32 = 3;

/// A pixel has 4 bytes. The last one has no colour.
pub fn is_black(pixels: &[u8]) -> bool {
    pixels.chunks_exact(4).all(|pixel| pixel[..3] == [0; 3])
}

/// The size of the whole window for a wanted size of its seen part.
pub fn whole_size(window: Edges, seen: Edges, wanted: (i32, i32)) -> (i32, i32) {
    let strip = |low: usize| (window[low + 2] - window[low]) - (seen[low + 2] - seen[low]);
    (wanted.0 + strip(0), wanted.1 + strip(1))
}

/// Moves the seen part to the start of the picture and returns it. A pixel has 4 bytes, and `pixels` has the
/// whole window.
pub fn cut(pixels: &mut [u8], window: Edges, seen: Edges) -> &[u8] {
    let whole = (window[2] - window[0]) as usize * 4;
    let line = (seen[2] - seen[0]) as usize * 4;
    let left = (seen[0] - window[0]) as usize * 4;
    let (top, lines) = ((seen[1] - window[1]) as usize, (seen[3] - seen[1]) as usize);
    if line < whole || top > 0 {
        for y in 0..lines {
            let from = (top + y) * whole + left;
            pixels.copy_within(from..from + line, y * line);
        }
    }
    &pixels[..line * lines]
}
