//! Application icons and one-color symbols. All of them are drawn, so they fit any size.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use cranpose::prelude::*;
use cranpose_ui::TileMode;

use crate::picture::Picture;
use crate::theme::{self, palette};

const WHITE: Color = Color::from_rgb_u8(255, 255, 255);

// One stroke or fill of a drawing, in the units of its grid.
enum Op {
    // Open or closed SVG path with the line width of the drawing.
    Line(&'static str),
    // Filled SVG path.
    Fill(&'static str),
    // Circle outline: center and radius.
    Ring(f32, f32, f32),
    // Filled circle.
    Dot(f32, f32, f32),
    // Rounded rectangle outline: left, top, width, height, radius.
    Frame(f32, f32, f32, f32, f32),
    // Filled rounded rectangle.
    Block(f32, f32, f32, f32, f32),
}

use Op::{Block, Dot, Fill, Frame, Line, Ring};

#[derive(Clone, Copy)]
enum Step {
    Move(f32, f32),
    Line(f32, f32),
    Quad(f32, f32, f32, f32),
    Cubic(f32, f32, f32, f32, f32, f32),
    Close,
}

#[inline]
fn next_ascii_tok<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return None;
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    core::str::from_utf8(&bytes[start..*pos]).ok()
}

#[inline]
fn parse_step_f32(tok: &str) -> Option<f32> {
    let bytes = tok.as_bytes();
    if !bytes.is_empty() && bytes.len() <= 9 {
        let (neg, body) = match bytes[0] {
            b'-' => (true, &bytes[1..]),
            b'+' => (false, &bytes[1..]),
            _ => (false, bytes),
        };
        if !body.is_empty() {
            let mut acc = 0i32;
            let mut digits = 0u32;
            let mut frac_digits = 0u32;
            let mut seen_dot = false;
            let mut fast_ok = true;
            for &b in body {
                if b.is_ascii_digit() {
                    if digits >= 7 {
                        fast_ok = false;
                        break;
                    }
                    acc = acc * 10 + i32::from(b - b'0');
                    digits += 1;
                    if seen_dot {
                        frac_digits += 1;
                    }
                } else if b == b'.' && !seen_dot {
                    seen_dot = true;
                } else {
                    fast_ok = false;
                    break;
                }
            }
            if fast_ok && digits > 0 && frac_digits <= 3 {
                let signed = (if neg { -acc } else { acc }) as f32;
                let value = match frac_digits {
                    0 => signed,
                    1 => signed / 10.0,
                    2 => signed / 100.0,
                    3 => signed / 1000.0,
                    _ => unreachable!(),
                };
                return Some(value);
            }
        }
    }
    tok.parse::<f32>().ok()
}

fn parse_steps(d: &str) -> Option<Vec<Step>> {
    let mut steps = Vec::with_capacity(8);
    let mut at = (0.0f32, 0.0f32);
    let bytes = d.as_bytes();
    let mut pos = 0usize;
    let mut command = "";
    while let Some(word) = next_ascii_tok(bytes, &mut pos) {
        let first = if word.as_bytes()[0].is_ascii_alphabetic() {
            command = word;
            if command == "Z" {
                steps.push(Step::Close);
                continue;
            }
            next_ascii_tok(bytes, &mut pos)?
        } else {
            word
        };
        let first: f32 = parse_step_f32(first)?;
        let mut next = || next_ascii_tok(bytes, &mut pos).and_then(parse_step_f32);
        match command {
            "M" | "L" => {
                at = (first, next()?);
                if command == "M" {
                    steps.push(Step::Move(at.0, at.1));
                    command = "L";
                } else {
                    steps.push(Step::Line(at.0, at.1));
                }
            }
            "H" => {
                at.0 = first;
                steps.push(Step::Line(at.0, at.1));
            }
            "V" => {
                at.1 = first;
                steps.push(Step::Line(at.0, at.1));
            }
            "Q" => {
                let c = (first, next()?);
                at = (next()?, next()?);
                steps.push(Step::Quad(c.0, c.1, at.0, at.1));
            }
            "C" => {
                let a = (first, next()?);
                let b = (next()?, next()?);
                at = (next()?, next()?);
                steps.push(Step::Cubic(a.0, a.1, b.0, b.1, at.0, at.1));
            }
            _ => return None,
        }
    }
    Some(steps)
}

fn apply_steps(steps: &[Step], x: f32, y: f32, k: f32, path: &mut Path) {
    let place = |px: f32, py: f32| Point::new(x + px * k, y + py * k);
    for &step in steps {
        match step {
            Step::Move(px, py) => path.move_to(place(px, py)),
            Step::Line(px, py) => path.line_to(place(px, py)),
            Step::Quad(cx, cy, px, py) => path.quadratic_to(place(cx, cy), place(px, py)),
            Step::Cubic(a, b, c, d, px, py) => {
                path.cubic_to(place(a, b), place(c, d), place(px, py))
            }
            Step::Close => path.close(),
        }
    }
}

const SVG_CACHE_SLOTS: usize = 512;

type SvgCacheEntry = (usize, usize, Box<[Step]>);

struct IconScratch {
    direct: [Option<SvgCacheEntry>; SVG_CACHE_SLOTS],
    overflow: Vec<SvgCacheEntry>,
    path: Path,
}

impl Default for IconScratch {
    fn default() -> Self {
        Self {
            direct: [const { None }; SVG_CACHE_SLOTS],
            overflow: Vec::new(),
            path: Path::new(),
        }
    }
}

std::thread_local! {
    static ICON_SCRATCH: RefCell<IconScratch> = RefCell::new(IconScratch::default());
}

fn lookup_or_parse<'a>(
    direct: &'a mut [Option<SvgCacheEntry>; SVG_CACHE_SLOTS],
    overflow: &'a mut Vec<SvgCacheEntry>,
    d: &'static str,
) -> Option<&'a [Step]> {
    let key = (d.as_ptr() as usize, d.len());
    let start = (key.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) & (SVG_CACHE_SLOTS - 1);
    if direct[start]
        .as_ref()
        .is_some_and(|(ptr, len, _)| (*ptr, *len) == key)
    {
        return direct[start].as_ref().map(|(_, _, steps)| &**steps);
    }
    for probe in 0..SVG_CACHE_SLOTS {
        let slot = (start + probe) & (SVG_CACHE_SLOTS - 1);
        match &direct[slot] {
            Some((ptr, len, _)) if (*ptr, *len) == key => {
                return direct[slot].as_ref().map(|(_, _, steps)| &**steps);
            }
            Some(_) => continue,
            None => {
                let boxed: Box<[Step]> = parse_steps(d)?.into_boxed_slice();
                direct[slot] = Some((key.0, key.1, boxed));
                return direct[slot].as_ref().map(|(_, _, steps)| &**steps);
            }
        }
    }
    if let Some(pos) = overflow
        .iter()
        .position(|(ptr, len, _)| (*ptr, *len) == key)
    {
        return Some(&overflow[pos].2);
    }
    let boxed: Box<[Step]> = parse_steps(d)?.into_boxed_slice();
    overflow.push((key.0, key.1, boxed));
    Some(&overflow.last()?.2)
}

fn with_icon_scratch(f: impl FnOnce(&mut IconScratch)) {
    ICON_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            f(&mut scratch);
        } else {
            let mut fallback = IconScratch::default();
            f(&mut fallback);
        }
    });
}

#[derive(Clone, Copy)]
struct GridFrame {
    x: f32,
    y: f32,
    k: f32,
}

fn draw_static_svg_with(
    scratch: &mut IconScratch,
    scope: &mut dyn DrawScope,
    d: &'static str,
    frame: GridFrame,
    brush: Brush,
    style: DrawStyle,
) {
    let IconScratch {
        direct,
        overflow,
        path,
    } = scratch;
    path.reset();
    if let Some(steps) = lookup_or_parse(direct, overflow, d) {
        apply_steps(steps, frame.x, frame.y, frame.k, path);
        scope.draw_path(path, brush, style);
    }
}

fn paint_ops_with(
    scratch: &mut IconScratch,
    scope: &mut dyn DrawScope,
    ops: &[Op],
    frame: GridFrame,
    width: f32,
    color: Color,
) {
    let (x, y, k) = (frame.x, frame.y, frame.k);
    let stroke = Stroke::new(width * k)
        .with_cap(StrokeCap::Round)
        .with_join(StrokeJoin::Round);
    let point = |px: f32, py: f32| Point::new(x + px * k, y + py * k);
    let rect = |l: f32, t: f32, w: f32, h: f32| Rect {
        x: x + l * k,
        y: y + t * k,
        width: w * k,
        height: h * k,
    };
    for op in ops {
        let brush = Brush::solid(color);
        match *op {
            Line(d) => {
                draw_static_svg_with(scratch, scope, d, frame, brush, DrawStyle::Stroke(stroke))
            }
            Fill(d) => draw_static_svg_with(scratch, scope, d, frame, brush, DrawStyle::Fill),
            Ring(cx, cy, r) => scope.draw_circle_stroked(brush, point(cx, cy), r * k, stroke),
            Dot(cx, cy, r) => scope.draw_circle(brush, point(cx, cy), r * k),
            Frame(l, t, w, h, r) => {
                scope.draw_round_rect_at_stroked(
                    rect(l, t, w, h),
                    brush,
                    CornerRadii::uniform(r * k),
                    stroke,
                );
            }
            Block(l, t, w, h, r) => {
                scope.draw_round_rect_at(rect(l, t, w, h), brush, CornerRadii::uniform(r * k));
            }
        }
    }
}

fn paint_no_path(
    scope: &mut dyn DrawScope,
    ops: &[Op],
    frame: GridFrame,
    width: f32,
    color: Color,
) {
    let (x, y, k) = (frame.x, frame.y, frame.k);
    let stroke = Stroke::new(width * k)
        .with_cap(StrokeCap::Round)
        .with_join(StrokeJoin::Round);
    let point = |px: f32, py: f32| Point::new(x + px * k, y + py * k);
    let rect = |l: f32, t: f32, w: f32, h: f32| Rect {
        x: x + l * k,
        y: y + t * k,
        width: w * k,
        height: h * k,
    };
    for op in ops {
        let brush = Brush::solid(color);
        match *op {
            Ring(cx, cy, r) => scope.draw_circle_stroked(brush, point(cx, cy), r * k, stroke),
            Dot(cx, cy, r) => scope.draw_circle(brush, point(cx, cy), r * k),
            Frame(l, t, w, h, r) => {
                scope.draw_round_rect_at_stroked(
                    rect(l, t, w, h),
                    brush,
                    CornerRadii::uniform(r * k),
                    stroke,
                );
            }
            Block(l, t, w, h, r) => {
                scope.draw_round_rect_at(rect(l, t, w, h), brush, CornerRadii::uniform(r * k));
            }
            Line(_) | Fill(_) => unreachable!(),
        }
    }
}

// Draws `ops` from a square grid of `grid` units into the square at (`x`, `y`).
fn paint(
    scope: &mut dyn DrawScope,
    ops: &[Op],
    grid: f32,
    (x, y, side): (f32, f32, f32),
    width: f32,
    color: Color,
) {
    let frame = GridFrame {
        x,
        y,
        k: side / grid,
    };
    if !ops.iter().any(|op| matches!(op, Line(_) | Fill(_))) {
        paint_no_path(scope, ops, frame, width, color);
        return;
    }
    with_icon_scratch(|scratch| paint_ops_with(scratch, scope, ops, frame, width, color));
}

fn paint_layers(
    scope: &mut dyn DrawScope,
    grid: f32,
    (x, y, side): (f32, f32, f32),
    layers: &[(&[Op], f32, Color)],
) {
    let frame = GridFrame {
        x,
        y,
        k: side / grid,
    };
    with_icon_scratch(|scratch| {
        for &(ops, width, color) in layers {
            paint_ops_with(scratch, scope, ops, frame, width, color);
        }
    });
}

// Reads the absolute SVG commands `M L H V C Q Z` and places the path at (`x`, `y`).
#[cfg(test)]
fn trace(d: &str, x: f32, y: f32, k: f32) -> Option<Path> {
    let steps = parse_steps(d)?;
    let mut path = Path::new();
    apply_steps(&steps, x, y, k, &mut path);
    Some(path)
}

/// A one-color sign for menus, toolbars and the menu bar. The grid has 24 units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Symbol {
    Logo,
    Search,
    Controls,
    Ethernet,
    EthernetOff,
    Wifi,
    WifiOff,
    Speaker,
    SpeakerOff,
    Clipboard,
    Thermometer,
    Chip,
    Bolt,
    Lock,
    Power,
    Restart,
    Gear,
    Grid,
    More,
    Folder,
    Document,
    Image,
    Drive,
    /// A disk that a person carries.
    Stick,
    Eject,
    Home,
    Globe,
    Display,
    Keyboard,
    Download,
    Box,
    Windows,
    Tiles,
    Desktop,
    Plus,
    Minus,
    Close,
    Check,
    Left,
    Right,
    Up,
    Down,
    Trash,
    Pin,
    Play,
    Stop,
    Eye,
    Pulse,
    Sidebar,
    Terminal,
    Sun,
    Moon,
    Info,
    Bell,
    /// The charge in quarters.
    Battery(u8),
    BatteryCharging,
}

// The case of a battery and its pole.
const CASE: Op = Op::Frame(1.6, 6.8, 18.6, 10.4, 2.6);
const POLE: Op = Op::Block(21.2, 10.0, 1.4, 4.0, 0.7);

impl Symbol {
    fn ops(self) -> &'static [Op] {
        match self {
            Self::Battery(0) => &[CASE, POLE],
            Self::Battery(1) => &[CASE, POLE, Block(3.8, 9.0, 3.6, 6.0, 1.0)],
            Self::Battery(2) => &[CASE, POLE, Block(3.8, 9.0, 7.1, 6.0, 1.0)],
            Self::Battery(3) => &[CASE, POLE, Block(3.8, 9.0, 10.6, 6.0, 1.0)],
            Self::Battery(_) => &[CASE, POLE, Block(3.8, 9.0, 14.2, 6.0, 1.0)],
            Self::BatteryCharging => &[
                CASE,
                POLE,
                Fill("M 12.4 7.8 L 7.2 12.8 L 10.4 12.8 L 9.4 16.2 L 14.6 11.2 L 11.4 11.2 Z"),
            ],
            // A crane: neck, head and one wing. It is the mark of CranOS.
            Self::Logo => &[
                Fill(
                    "M 3 20 C 6 15 9 13 12.5 12.6 C 14.8 12.3 15.8 10.6 15.6 8.4 C 15.4 5.4 17 3.4 19.2 3.6 \
                 L 22 5.4 L 19.4 6 C 18.4 6.2 18 7 18.2 8.6 C 18.8 13 16.6 16 12.8 16.8 C 10 17.4 6.6 17.8 3 20 Z",
                ),
                Fill(
                    "M 5.4 11.4 C 7.6 8.4 10.2 6.8 13.4 6.4 C 13.8 8.6 12.8 10.4 10.8 11 C 8.8 11.4 7.2 11.2 5.4 11.4 Z",
                ),
            ],
            Self::Search => &[Ring(10.5, 10.5, 6.0), Line("M 15 15 L 20 20")],
            Self::Controls => &[
                Frame(3.0, 4.5, 18.0, 6.6, 3.3),
                Dot(17.4, 7.8, 2.1),
                Frame(3.0, 13.4, 18.0, 6.6, 3.3),
                Dot(6.6, 16.7, 2.1),
            ],
            Self::Ethernet => &[
                Line("M 7.4 6.2 L 2.6 12 L 7.4 17.8"),
                Line("M 16.6 6.2 L 21.4 12 L 16.6 17.8"),
                Dot(8.2, 12.0, 1.3),
                Dot(12.0, 12.0, 1.3),
                Dot(15.8, 12.0, 1.3),
            ],
            Self::EthernetOff => &[
                Line("M 7.4 6.2 L 2.6 12 L 7.4 17.8"),
                Line("M 16.6 6.2 L 21.4 12 L 16.6 17.8"),
                Line("M 15 4 L 9 20"),
            ],
            Self::Wifi => &[
                Line("M 2.6 9.4 C 8 4.4 16 4.4 21.4 9.4"),
                Line("M 6 13 C 9.4 9.8 14.6 9.8 18 13"),
                Line("M 9.4 16.4 C 11 15 13 15 14.6 16.4"),
                Dot(12.0, 19.4, 1.4),
            ],
            Self::WifiOff => &[
                Line("M 2.6 9.4 C 8 4.4 16 4.4 21.4 9.4"),
                Line("M 6 13 C 9.4 9.8 14.6 9.8 18 13"),
                Dot(12.0, 19.4, 1.4),
                Line("M 4 3.4 L 20 20.4"),
            ],
            Self::Speaker => &[
                Fill("M 3 9.4 L 6.8 9.4 L 12 5 L 12 19 L 6.8 14.6 L 3 14.6 Z"),
                Line("M 15.2 9.2 C 16.8 10.8 16.8 13.2 15.2 14.8"),
                Line("M 18 6.6 C 21 9.6 21 14.4 18 17.4"),
            ],
            Self::SpeakerOff => &[
                Fill("M 3 9.4 L 6.8 9.4 L 12 5 L 12 19 L 6.8 14.6 L 3 14.6 Z"),
                Line("M 15.6 9.4 L 20.8 14.6"),
                Line("M 20.8 9.4 L 15.6 14.6"),
            ],
            Self::Clipboard => &[
                Frame(5.0, 5.0, 14.0, 16.0, 2.4),
                Block(8.6, 3.0, 6.8, 4.2, 1.4),
                Line("M 8.6 12 H 15.4"),
                Line("M 8.6 16 H 13.4"),
            ],
            Self::Thermometer => &[
                Line(
                    "M 9.4 13.4 V 5.6 C 9.4 2.4 14.6 2.4 14.6 5.6 V 13.4 C 18.4 16 16.4 21.4 12 21.4 \
                      C 7.6 21.4 5.6 16 9.4 13.4 Z",
                ),
                Dot(12.0, 17.2, 2.1),
                Line("M 12 16 V 8"),
            ],
            Self::Chip => &[
                Frame(6.0, 6.0, 12.0, 12.0, 2.0),
                Frame(9.6, 9.6, 4.8, 4.8, 0.8),
                Line("M 9.4 2.8 V 6"),
                Line("M 14.6 2.8 V 6"),
                Line("M 9.4 18 V 21.2"),
                Line("M 14.6 18 V 21.2"),
                Line("M 2.8 9.4 H 6"),
                Line("M 2.8 14.6 H 6"),
                Line("M 18 9.4 H 21.2"),
                Line("M 18 14.6 H 21.2"),
            ],
            Self::Bolt => &[Fill(
                "M 13.6 2.6 L 5.4 13.4 L 11 13.4 L 10 21.4 L 18.6 10.2 L 12.8 10.2 Z",
            )],
            Self::Lock => &[
                Block(5.0, 10.6, 14.0, 10.0, 2.4),
                Line("M 8 10.6 V 7.6 C 8 2.2 16 2.2 16 7.6 V 10.6"),
            ],
            Self::Power => &[
                Line("M 12 3.4 V 11.4"),
                Line("M 7.2 6.6 C 0.8 11.6 4.4 20.6 12 20.6 C 19.6 20.6 23.2 11.6 16.8 6.6"),
            ],
            Self::Restart => &[
                Line("M 19.6 12 C 19.6 22 4.4 22 4.4 12 C 4.4 4.4 13.6 2 17.8 7.4"),
                Line("M 18.6 3.2 V 8 H 13.8"),
            ],
            Self::Gear => &[
                Ring(12.0, 12.0, 6.0),
                Ring(12.0, 12.0, 2.4),
                Line("M 12 2.8 V 5.8"),
                Line("M 12 18.2 V 21.2"),
                Line("M 2.8 12 H 5.8"),
                Line("M 18.2 12 H 21.2"),
                Line("M 5.5 5.5 L 7.6 7.6"),
                Line("M 16.4 16.4 L 18.5 18.5"),
                Line("M 18.5 5.5 L 16.4 7.6"),
                Line("M 7.6 16.4 L 5.5 18.5"),
            ],
            Self::Grid => &[
                Block(3.6, 3.6, 4.6, 4.6, 1.3),
                Block(9.7, 3.6, 4.6, 4.6, 1.3),
                Block(15.8, 3.6, 4.6, 4.6, 1.3),
                Block(3.6, 9.7, 4.6, 4.6, 1.3),
                Block(9.7, 9.7, 4.6, 4.6, 1.3),
                Block(15.8, 9.7, 4.6, 4.6, 1.3),
                Block(3.6, 15.8, 4.6, 4.6, 1.3),
                Block(9.7, 15.8, 4.6, 4.6, 1.3),
                Block(15.8, 15.8, 4.6, 4.6, 1.3),
            ],
            Self::Folder => &[Line(
                "M 3 7.4 C 3 6 3.8 5.2 5.2 5.2 H 9.2 L 11.4 7.6 H 18.8 C 20.2 7.6 21 8.4 21 9.8 V 16.8 \
                 C 21 18.2 20.2 19 18.8 19 H 5.2 C 3.8 19 3 18.2 3 16.8 Z",
            )],
            Self::Document => &[
                Line(
                    "M 6 4.6 C 6 3.6 6.6 3 7.6 3 H 13.6 L 18 7.4 V 19.4 C 18 20.4 17.4 21 16.4 21 H 7.6 C 6.6 21 6 20.4 6 19.4 Z",
                ),
                Line("M 13.4 3.2 V 7.8 H 18"),
            ],
            Self::More => &[
                Ring(12.0, 12.0, 8.8),
                Dot(8.0, 12.0, 1.25),
                Dot(12.0, 12.0, 1.25),
                Dot(16.0, 12.0, 1.25),
            ],
            Self::Image => &[
                Frame(3.2, 5.0, 17.6, 14.0, 2.2),
                Dot(8.0, 9.6, 1.6),
                Line("M 4 17 L 10 12.6 L 13.4 15.4 L 16.2 13 L 20.4 16.8"),
            ],
            Self::Drive => &[
                Line(
                    "M 3.4 13.6 L 6.2 6.6 C 6.6 5.6 7.2 5.2 8.2 5.2 H 15.8 C 16.8 5.2 17.4 5.6 17.8 6.6 L 20.6 13.6",
                ),
                Frame(3.2, 13.2, 17.6, 5.8, 1.8),
                Dot(17.0, 16.1, 1.0),
            ],
            Self::Stick => &[
                Frame(6.6, 9.4, 10.8, 11.6, 2.0),
                Frame(8.6, 3.4, 6.8, 6.0, 0.8),
                Dot(12.0, 16.4, 1.0),
            ],
            Self::Eject => &[
                Fill("M 12 5.4 L 19.4 14.2 H 4.6 Z"),
                Block(4.6, 16.6, 14.8, 2.4, 0.8),
            ],
            Self::Home => &[
                Line("M 3.4 11.6 L 12 4 L 20.6 11.6"),
                Line("M 6 9.8 V 19.6 H 18 V 9.8"),
                Line("M 10 19.4 V 14 H 14 V 19.4"),
            ],
            Self::Globe => &[
                Ring(12.0, 12.0, 8.8),
                Line("M 3.2 12 H 20.8"),
                Line("M 12 3.2 C 7 8 7 16 12 20.8"),
                Line("M 12 3.2 C 17 8 17 16 12 20.8"),
            ],
            Self::Display => &[
                Frame(2.8, 4.4, 18.4, 12.4, 2.0),
                Line("M 12 17 V 20.2"),
                Line("M 8 20.4 H 16"),
            ],
            Self::Keyboard => &[
                Frame(2.2, 6.2, 19.6, 11.6, 2.2),
                Line("M 8 14.6 H 16"),
                Dot(6.2, 10.0, 0.9),
                Dot(10.0, 10.0, 0.9),
                Dot(14.0, 10.0, 0.9),
                Dot(17.8, 10.0, 0.9),
            ],
            Self::Download => &[
                Line("M 12 3.6 V 14.6"),
                Line("M 7.4 10.4 L 12 15 L 16.6 10.4"),
                Line("M 4 16.4 V 19.4 H 20 V 16.4"),
            ],
            Self::Box => &[
                Line("M 12 2.8 L 20.4 7.2 V 16.8 L 12 21.2 L 3.6 16.8 V 7.2 Z"),
                Line("M 3.8 7.4 L 12 11.6 L 20.2 7.4"),
                Line("M 12 11.6 V 21"),
            ],
            Self::Windows => &[
                Frame(3.0, 4.2, 13.4, 10.4, 1.8),
                Line(
                    "M 19 9 C 20.4 9 21 9.6 21 10.8 V 18 C 21 19.2 20.4 19.8 19.2 19.8 H 9.4 C 8.2 19.8 7.6 19.2 7.6 18",
                ),
            ],
            Self::Tiles => &[
                Frame(3.4, 4.4, 7.8, 15.2, 1.6),
                Frame(13.6, 4.4, 7.0, 6.6, 1.6),
                Frame(13.6, 13.0, 7.0, 6.6, 1.6),
            ],
            Self::Desktop => &[Frame(2.8, 5.0, 18.4, 14.0, 2.0), Line("M 9 19 V 5")],
            Self::Plus => &[Line("M 12 5 V 19"), Line("M 5 12 H 19")],
            Self::Minus => &[Line("M 5 12 H 19")],
            Self::Close => &[Line("M 6 6 L 18 18"), Line("M 18 6 L 6 18")],
            Self::Check => &[Line("M 5 12.8 L 10 17.6 L 19.4 6.8")],
            Self::Left => &[Line("M 14.8 5 L 8 12 L 14.8 19")],
            Self::Right => &[Line("M 9.2 5 L 16 12 L 9.2 19")],
            Self::Up => &[Line("M 5 14.8 L 12 8 L 19 14.8")],
            Self::Down => &[Line("M 5 9.2 L 12 16 L 19 9.2")],
            Self::Trash => &[
                Line("M 4 6.6 H 20"),
                Line("M 9 6.4 V 3.8 H 15 V 6.4"),
                Line("M 6 6.8 L 7 20.4 H 17 L 18 6.8"),
                Line("M 10.2 10.4 V 16.8"),
                Line("M 13.8 10.4 V 16.8"),
            ],
            Self::Pin => &[
                Fill("M 8 3 H 16 L 14.8 10 L 18 13.4 V 14.8 H 6 V 13.4 L 9.2 10 Z"),
                Line("M 12 15 V 21"),
            ],
            Self::Play => &[Fill("M 7 4.4 L 19.4 12 L 7 19.6 Z")],
            Self::Stop => &[Block(6.0, 6.0, 12.0, 12.0, 2.4)],
            Self::Eye => &[
                Line("M 2.4 12 C 7 4.6 17 4.6 21.6 12 C 17 19.4 7 19.4 2.4 12 Z"),
                Ring(12.0, 12.0, 3.2),
            ],
            Self::Pulse => &[Line(
                "M 2.8 12.4 H 7.2 L 9.8 5 L 14.2 19 L 16.8 12.4 H 21.2",
            )],
            Self::Sidebar => &[Frame(2.8, 4.8, 18.4, 14.4, 2.4), Line("M 9.4 4.8 V 19.2")],
            Self::Terminal => &[Line("M 5 6.4 L 11 12 L 5 17.6"), Line("M 12.6 18 H 19.4")],
            Self::Sun => &[
                Ring(12.0, 12.0, 4.0),
                Line("M 12 2.8 V 5"),
                Line("M 12 19 V 21.2"),
                Line("M 2.8 12 H 5"),
                Line("M 19 12 H 21.2"),
                Line("M 5.5 5.5 L 7 7"),
                Line("M 17 17 L 18.5 18.5"),
                Line("M 18.5 5.5 L 17 7"),
                Line("M 7 17 L 5.5 18.5"),
            ],
            Self::Moon => &[Line(
                "M 19.8 14.4 C 13 17.4 6.6 11 9.6 4.2 C -1.4 8.4 5.2 24.4 19.8 14.4 Z",
            )],
            Self::Info => &[
                Ring(12.0, 12.0, 8.8),
                Dot(12.0, 7.8, 1.2),
                Line("M 12 11.4 V 16.6"),
            ],
            Self::Bell => &[
                Line(
                    "M 4 17 C 6 15.4 6.4 13.4 6.4 10.6 C 6.4 2.4 17.6 2.4 17.6 10.6 C 17.6 13.4 18 15.4 20 17 Z",
                ),
                Line("M 9.8 20 C 11 21.2 13 21.2 14.2 20"),
            ],
        }
    }

    /// Draws the symbol into the square at (`x`, `y`) with a line of 1.7 grid units.
    pub fn draw(self, scope: &mut dyn DrawScope, x: f32, y: f32, side: f32, color: Color) {
        paint(scope, self.ops(), 24.0, (x, y, side), 1.7, color);
    }
}

/// Symbol in its own layout box.
#[composable]
pub fn SymbolView(symbol: Symbol, side: f32, color: Color) {
    Box(
        Modifier::empty()
            .size_points(side, side)
            .draw_behind(move |scope| symbol.draw(scope, 0.0, 0.0, side, color)),
        BoxSpec::default(),
        || {},
    );
}

/// Picture of an application. The grid has 100 units with a tile of 88.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AppIcon {
    Launcher,
    /// Place for the programs without room in the dock.
    More,
    Files,
    Chat,
    Models,
    Settings,
    Terminal,
    Editor,
    Web,
    Library,
    Scripts,
    Containers,
    Headset,
    Installer,
    /// Program that CranOS starts from a file.
    Program,
    /// Window with measured values of a task.
    Monitor,
    /// Any other application: the first letter of its name on a color from the name.
    Letter(String),
    /// Program with its own picture. It has no tile.
    Picture(Picture),
}

const TILE: f32 = 6.0;
const TILE_SIDE: f32 = 88.0;
const TILE_RADIUS: f32 = 20.5;

fn make_tile_brush(colors: [Color; 2]) -> Brush {
    Brush::LinearGradient {
        colors: Arc::from(colors),
        stops: None,
        start: Point { x: 0.0, y: 0.0 },
        end: Point {
            x: 0.0,
            y: f32::INFINITY,
        },
        tile_mode: TileMode::Clamp,
    }
}

fn named_tile_brush(slot: usize, colors: [Color; 2]) -> Brush {
    static NAMED: [OnceLock<Brush>; 15] = [const { OnceLock::new() }; 15];
    NAMED[slot].get_or_init(|| make_tile_brush(colors)).clone()
}

fn letter_tile_brush(slot: usize) -> Brush {
    const TILES: [[Color; 2]; 7] = [
        [
            Color::from_rgb_u8(255, 142, 120),
            Color::from_rgb_u8(222, 62, 74),
        ],
        [
            Color::from_rgb_u8(120, 182, 255),
            Color::from_rgb_u8(44, 96, 222),
        ],
        [
            Color::from_rgb_u8(134, 222, 150),
            Color::from_rgb_u8(30, 146, 96),
        ],
        [
            Color::from_rgb_u8(255, 200, 104),
            Color::from_rgb_u8(230, 126, 30),
        ],
        [
            Color::from_rgb_u8(196, 150, 255),
            Color::from_rgb_u8(122, 66, 216),
        ],
        [
            Color::from_rgb_u8(116, 220, 224),
            Color::from_rgb_u8(18, 130, 150),
        ],
        [
            Color::from_rgb_u8(255, 150, 196),
            Color::from_rgb_u8(214, 54, 128),
        ],
    ];
    static LETTERS: [OnceLock<Brush>; 7] = [const { OnceLock::new() }; 7];
    LETTERS[slot % TILES.len()]
        .get_or_init(|| make_tile_brush(TILES[slot % TILES.len()]))
        .clone()
}

fn settings_rays() -> &'static [(f32, f32); 8] {
    static RAYS: OnceLock<[(f32, f32); 8]> = OnceLock::new();
    RAYS.get_or_init(|| {
        core::array::from_fn(|i| {
            let a = core::f32::consts::FRAC_PI_4 * i as f32;
            (libm::sinf(a), libm::cosf(a))
        })
    })
}

fn uppercase_first_into<'a>(name: &str, buf: &'a mut [u8; 16]) -> &'a str {
    let Some(ch) = name.trim().chars().next() else {
        return "";
    };
    if ch.is_ascii() {
        buf[0] = (ch as u8).to_ascii_uppercase();
        return core::str::from_utf8(&buf[..1]).unwrap_or("");
    }
    let mut len = 0;
    for up in ch.to_uppercase() {
        let mut enc = [0u8; 4];
        let s = up.encode_utf8(&mut enc);
        if len + s.len() <= buf.len() {
            buf[len..len + s.len()].copy_from_slice(s.as_bytes());
            len += s.len();
        }
    }
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}

impl AppIcon {
    // Cached gradient brush of the tile with zero per-frame Vec allocations.
    fn tile_brush(&self) -> Brush {
        let rgb = Color::from_rgb_u8;
        match self {
            Self::Launcher | Self::More => {
                named_tile_brush(0, [rgb(98, 100, 116), rgb(56, 57, 70)])
            }
            Self::Files => named_tile_brush(1, [rgb(112, 196, 255), rgb(24, 118, 236)]),
            Self::Chat => named_tile_brush(2, [rgb(176, 122, 255), rgb(98, 58, 224)]),
            Self::Models => named_tile_brush(3, [rgb(255, 168, 92), rgb(232, 80, 84)]),
            Self::Settings => named_tile_brush(4, [rgb(172, 176, 186), rgb(98, 102, 114)]),
            Self::Terminal => named_tile_brush(5, [rgb(64, 66, 74), rgb(20, 21, 26)]),
            Self::Editor => named_tile_brush(6, [rgb(74, 100, 214), rgb(38, 46, 138)]),
            Self::Web => named_tile_brush(7, [rgb(98, 224, 236), rgb(16, 128, 224)]),
            Self::Library => named_tile_brush(8, [rgb(255, 214, 116), rgb(240, 146, 32)]),
            Self::Scripts => named_tile_brush(9, [rgb(122, 230, 154), rgb(22, 156, 104)]),
            Self::Containers => named_tile_brush(10, [rgb(108, 208, 224), rgb(14, 112, 150)]),
            Self::Headset => named_tile_brush(11, [rgb(248, 132, 196), rgb(172, 44, 148)]),
            Self::Installer => named_tile_brush(12, [rgb(92, 204, 255), rgb(10, 116, 224)]),
            Self::Program => named_tile_brush(13, [rgb(250, 250, 253), rgb(210, 213, 224)]),
            Self::Monitor => named_tile_brush(14, [rgb(52, 58, 72), rgb(22, 25, 34)]),
            Self::Letter(name) => {
                let hash = name
                    .bytes()
                    .fold(5381u32, |h, b| h.wrapping_mul(33) ^ u32::from(b));
                letter_tile_brush(hash as usize)
            }
            Self::Picture(_) => Brush::solid(Color::TRANSPARENT),
        }
    }

    /// Draws the icon into the square at (`x`, `y`).
    pub fn draw(&self, scope: &mut dyn DrawScope, x: f32, y: f32, side: f32) {
        let k = side / 100.0;
        let rect = |l: f32, t: f32, w: f32, h: f32| Rect {
            x: x + l * k,
            y: y + t * k,
            width: w * k,
            height: h * k,
        };
        let tile = rect(TILE, TILE, TILE_SIDE, TILE_SIDE);
        if let Self::Picture(picture) = self {
            picture.draw(scope, tile);
            return;
        }
        let corners = CornerRadii::uniform(TILE_RADIUS * k);
        // A dark copy one unit lower separates the tile from a bright wallpaper.
        scope.draw_round_rect_at(
            Rect {
                y: tile.y + 1.6 * k,
                ..tile
            },
            Brush::solid(Color::from_rgb_u8(0, 0, 0).with_alpha(0.28)),
            corners,
        );
        scope.draw_round_rect_at(tile, self.tile_brush(), corners);
        let ink = |scope: &mut dyn DrawScope, ops: &[Op], width: f32, color: Color| {
            paint(scope, ops, 100.0, (x, y, side), width, color);
        };
        match self {
            Self::Launcher => {
                let p = [
                    (255, 107, 96),
                    (255, 188, 60),
                    (80, 210, 106),
                    (64, 156, 255),
                    (188, 116, 246),
                    (255, 112, 158),
                    (104, 214, 236),
                    (240, 240, 246),
                    (255, 152, 64),
                ];
                for (i, (r, g, b)) in p.into_iter().enumerate() {
                    let (col, row) = ((i % 3) as f32, (i / 3) as f32);
                    scope.draw_round_rect_at(
                        rect(21.0 + col * 21.0, 21.0 + row * 21.0, 16.0, 16.0),
                        Brush::solid(Color::from_rgb_u8(r, g, b)),
                        CornerRadii::uniform(4.4 * k),
                    );
                }
            }
            // The badge with the number lies over the lower right part.
            Self::More => ink(
                scope,
                &[
                    Dot(30.0, 44.0, 6.0),
                    Dot(50.0, 44.0, 6.0),
                    Dot(70.0, 44.0, 6.0),
                ],
                1.0,
                WHITE,
            ),
            Self::Files => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[Fill(
                            "M 20 35 C 20 30.6 22.6 28 27 28 H 41 L 48 35 H 73 C 77.4 35 80 37.6 80 42 V 50 H 20 Z",
                        )],
                        1.0,
                        WHITE.with_alpha(0.62),
                    ),
                    (&[Block(20.0, 41.0, 60.0, 34.0, 6.5)], 1.0, WHITE),
                    (
                        &[Line("M 31 66 H 48")],
                        3.2,
                        Color::from_rgb_u8(52, 140, 240).with_alpha(0.7),
                    ),
                ],
            ),
            Self::Chat => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[Fill(
                            "M 50 22 C 68 22 81 33 81 47.6 C 81 62 68 73 50 73 C 46.4 73 43 72.6 39.8 71.8 \
                      C 35.6 75.8 30.4 78 24.6 78.4 C 27.6 74.8 29.2 71 29.4 66.8 C 22.8 62.2 19 55.4 19 47.6 C 19 33 32 22 50 22 Z",
                        )],
                        1.0,
                        WHITE,
                    ),
                    (
                        &[Fill(
                            "M 50 33 C 51.8 42.4 55 45.8 64.6 47.6 C 55 49.4 51.8 52.8 50 62.2 C 48.2 52.8 45 49.4 35.4 47.6 C 45 45.8 48.2 42.4 50 33 Z",
                        )],
                        1.0,
                        Color::from_rgb_u8(118, 74, 236),
                    ),
                ],
            ),
            Self::Models => {
                ink(
                    scope,
                    &[
                        Line("M 50 24 L 73 36.5 V 62.5 L 50 75.5 L 27 62.5 V 36.5 Z"),
                        Line("M 27.6 37 L 50 49.6 L 72.4 37"),
                        Line("M 50 49.6 V 75"),
                    ],
                    5.0,
                    WHITE,
                );
            }
            Self::Settings => {
                let stroke = Stroke::new(9.0 * k).with_cap(StrokeCap::Round);
                for &(s, c) in settings_rays() {
                    scope.draw_line(
                        Brush::solid(WHITE),
                        Point::new(x + (50.0 + 20.0 * c) * k, y + (50.0 + 20.0 * s) * k),
                        Point::new(x + (50.0 + 29.0 * c) * k, y + (50.0 + 29.0 * s) * k),
                        stroke,
                    );
                }
                ink(scope, &[Ring(50.0, 50.0, 17.5)], 9.0, WHITE);
                ink(scope, &[Dot(50.0, 50.0, 4.6)], 1.0, WHITE);
            }
            Self::Terminal => {
                scope.draw_round_rect_at_stroked(
                    rect(TILE + 2.0, TILE + 2.0, TILE_SIDE - 4.0, TILE_SIDE - 4.0),
                    Brush::solid(WHITE.with_alpha(0.22)),
                    CornerRadii::uniform((TILE_RADIUS - 2.0) * k),
                    Stroke::new(1.4 * k),
                );
                paint_layers(
                    scope,
                    100.0,
                    (x, y, side),
                    &[
                        (
                            &[Line("M 24 34 L 37 45 L 24 56")],
                            5.4,
                            Color::from_rgb_u8(108, 232, 138),
                        ),
                        (&[Line("M 43 58 H 58")], 5.4, WHITE),
                    ],
                );
            }
            Self::Editor => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[
                            Line("M 36 34 L 21 50 L 36 66"),
                            Line("M 64 34 L 79 50 L 64 66"),
                        ],
                        6.0,
                        WHITE,
                    ),
                    (
                        &[Line("M 55 29 L 45 71")],
                        6.0,
                        Color::from_rgb_u8(255, 200, 92),
                    ),
                ],
            ),
            Self::Web => ink(
                scope,
                &[
                    Ring(50.0, 50.0, 28.0),
                    Line("M 22 50 H 78"),
                    Line("M 26.6 36 H 73.4"),
                    Line("M 26.6 64 H 73.4"),
                    Line("M 50 22 C 35 37 35 63 50 78"),
                    Line("M 50 22 C 65 37 65 63 50 78"),
                ],
                4.0,
                WHITE,
            ),
            Self::Library => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[Fill(
                            "M 48 33 C 41 27.4 31 26 20 27.4 V 68 C 31 66.6 41 68 48 73.4 Z",
                        )],
                        1.0,
                        WHITE,
                    ),
                    (
                        &[Fill(
                            "M 52 33 C 59 27.4 69 26 80 27.4 V 68 C 69 66.6 59 68 52 73.4 Z",
                        )],
                        1.0,
                        WHITE.with_alpha(0.82),
                    ),
                    (
                        &[
                            Line("M 27 38 C 32 37.6 37 38.4 41 40"),
                            Line("M 27 48 C 32 47.6 37 48.4 41 50"),
                            Line("M 73 38 C 68 37.6 63 38.4 59 40"),
                            Line("M 73 48 C 68 47.6 63 48.4 59 50"),
                        ],
                        3.0,
                        Color::from_rgb_u8(226, 134, 28),
                    ),
                ],
            ),
            Self::Scripts => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[Block(22.0, 26.0, 40.0, 40.0, 8.0)],
                        1.0,
                        WHITE.with_alpha(0.55),
                    ),
                    (&[Block(36.0, 38.0, 42.0, 38.0, 8.0)], 1.0, WHITE),
                    (
                        &[Fill("M 51 47 L 66 57 L 51 67 Z")],
                        1.0,
                        Color::from_rgb_u8(24, 156, 104),
                    ),
                ],
            ),
            Self::Containers => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (&[Block(20.0, 33.0, 60.0, 36.0, 4.0)], 1.0, WHITE),
                    (
                        &[
                            Line("M 32 41 V 61"),
                            Line("M 41 41 V 61"),
                            Line("M 50 41 V 61"),
                            Line("M 59 41 V 61"),
                            Line("M 68 41 V 61"),
                        ],
                        3.4,
                        Color::from_rgb_u8(18, 122, 156),
                    ),
                ],
            ),
            Self::Headset => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[Line("M 24 44 C 26 24 74 24 76 44")],
                        5.0,
                        WHITE.with_alpha(0.72),
                    ),
                    (
                        &[Fill(
                            "M 27 38 H 73 C 78.6 38 82 41.4 82 47 V 61 C 82 66.6 78.6 70 73 70 H 64 C 60 70 58 68.4 56 65 \
                      C 53 60 47 60 44 65 C 42 68.4 40 70 36 70 H 27 C 21.4 70 18 66.6 18 61 V 47 C 18 41.4 21.4 38 27 38 Z",
                        )],
                        1.0,
                        WHITE,
                    ),
                ],
            ),
            Self::Installer => {
                ink(
                    scope,
                    &[
                        Line("M 50 25 V 57"),
                        Line("M 36 44.6 L 50 58.6 L 64 44.6"),
                        Line("M 27 62 V 72 H 73 V 62"),
                    ],
                    6.4,
                    WHITE,
                );
            }
            Self::Program => {
                ink(
                    scope,
                    &[Block(22.0, 26.0, 56.0, 48.0, 7.0)],
                    1.0,
                    Color::from_rgb_u8(70, 116, 232),
                );
                ink(scope, &[Block(26.0, 38.0, 48.0, 32.0, 3.0)], 1.0, WHITE);
                ink(
                    scope,
                    &[
                        Dot(30.0, 32.0, 2.0),
                        Dot(37.0, 32.0, 2.0),
                        Dot(44.0, 32.0, 2.0),
                    ],
                    1.0,
                    WHITE,
                );
            }
            Self::Monitor => paint_layers(
                scope,
                100.0,
                (x, y, side),
                &[
                    (
                        &[
                            Line("M 20 70 H 80"),
                            Line("M 20 56 H 80"),
                            Line("M 20 42 H 80"),
                            Line("M 20 28 H 80"),
                        ],
                        1.4,
                        WHITE.with_alpha(0.2),
                    ),
                    (
                        &[Line(
                            "M 20 58 L 32 58 L 39 34 L 50 72 L 58 46 L 64 58 L 80 58",
                        )],
                        4.6,
                        Color::from_rgb_u8(94, 232, 132),
                    ),
                ],
            ),
            // It is drawn above.
            Self::Picture(_) => {}
            Self::Letter(name) => {
                let mut buf = [0u8; 16];
                let first = uppercase_first_into(name, &mut buf);
                let mut drawn = DrawTextStyle {
                    font_size: 50.0 * k,
                    ..DrawTextStyle::default()
                };
                drawn.font_weight.0 = 500;
                let extent = scope.measure_text(first, &drawn);
                scope.draw_text_from(
                    Point::new(
                        x + 50.0 * k - extent.size.width * 0.5,
                        y + 50.0 * k - extent.size.height * 0.5,
                    ),
                    Brush::solid(WHITE),
                    first,
                    &drawn,
                );
            }
        }
    }
}

/// Icon with an optional number that separates two windows with one name.
#[composable]
pub fn AppIconView(icon: AppIcon, side: f32, badge: String) {
    let badge_slot = remember(|| Rc::new(RefCell::new(String::new()))).with(Rc::clone);
    let has_badge = !badge.is_empty();
    if has_badge {
        let mut slot = badge_slot.borrow_mut();
        if *slot != badge {
            slot.clear();
            slot.push_str(&badge);
        }
    }
    Box(
        Modifier::empty()
            .size_points(side, side)
            .draw_behind(move |scope| icon.draw(scope, 0.0, 0.0, side)),
        BoxSpec::default().content_alignment(Alignment::BOTTOM_END),
        move || {
            if has_badge {
                let badge_slot = Rc::clone(&badge_slot);
                Box(
                    Modifier::empty()
                        .background(palette().accent)
                        .rounded_corners(theme::radius::PILL)
                        .padding_symmetric(5.0, 1.0),
                    BoxSpec::default(),
                    move || {
                        let text_str = badge_slot.borrow().clone();
                        Text(
                            text_str,
                            Modifier::empty(),
                            theme::strong(palette().on_accent, theme::size::SMALL),
                        );
                    },
                );
            }
        },
    );
}

/// Kind of a file in a list. It selects the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Folder,
    Text,
    Code,
    Web,
    Image,
    Video,
    Audio,
    Document,
    Book,
    Model,
    Disk,
    Program,
    Other,
}

impl FileKind {
    pub const ALL: [Self; 13] = [
        Self::Folder,
        Self::Text,
        Self::Code,
        Self::Web,
        Self::Image,
        Self::Video,
        Self::Audio,
        Self::Document,
        Self::Book,
        Self::Model,
        Self::Disk,
        Self::Program,
        Self::Other,
    ];

    // Mark on the sheet of paper and its color.
    fn mark(self) -> (Option<Symbol>, Color) {
        let rgb = Color::from_rgb_u8;
        match self {
            Self::Folder | Self::Other => (None, rgb(140, 146, 158)),
            Self::Text => (None, rgb(140, 146, 158)),
            Self::Code => (Some(Symbol::Terminal), rgb(58, 82, 196)),
            Self::Web => (Some(Symbol::Globe), rgb(20, 132, 222)),
            Self::Image => (Some(Symbol::Image), rgb(24, 150, 172)),
            Self::Video => (Some(Symbol::Play), rgb(146, 74, 222)),
            Self::Audio => (Some(Symbol::Speaker), rgb(226, 62, 124)),
            Self::Document => (Some(Symbol::Document), rgb(222, 62, 58)),
            Self::Book => (Some(Symbol::Info), rgb(228, 136, 28)),
            Self::Model => (Some(Symbol::Box), rgb(226, 88, 62)),
            Self::Disk => (Some(Symbol::Drive), rgb(98, 104, 118)),
            Self::Program => (Some(Symbol::Gear), rgb(98, 104, 118)),
        }
    }

    pub fn draw(self, scope: &mut dyn DrawScope, x: f32, y: f32, side: f32) {
        let rgb = Color::from_rgb_u8;
        if self == Self::Folder {
            let back = "M 2 7 C 2 5.4 2.9 4.4 4.6 4.4 H 8.8 L 11.2 6.6 H 19.4 C 21.1 6.6 22 7.6 22 9.2 V 13 H 2 Z";
            paint(
                scope,
                &[Fill(back)],
                24.0,
                (x, y, side),
                1.0,
                rgb(40, 134, 226),
            );
            let k = side / 24.0;
            scope.draw_round_rect_at(
                Rect {
                    x: x + 2.0 * k,
                    y: y + 8.4 * k,
                    width: 20.0 * k,
                    height: 11.8 * k,
                },
                Brush::solid(rgb(94, 186, 252)),
                CornerRadii::uniform(2.2 * k),
            );
            scope.draw_round_rect_at(
                Rect {
                    x: x + 2.0 * k,
                    y: y + 8.4 * k,
                    width: 20.0 * k,
                    height: k,
                },
                Brush::solid(WHITE.with_alpha(0.35)),
                CornerRadii::uniform(0.5 * k),
            );
            return;
        }
        let sheet = "M 4.6 3.6 C 4.6 2.6 5.2 2 6.2 2 H 14 L 19.4 7.4 V 20.4 C 19.4 21.4 18.8 22 17.8 22 H 6.2 C 5.2 22 4.6 21.4 4.6 20.4 Z";
        let fold = "M 14 2 L 19.4 7.4 H 15 C 14.4 7.4 14 7 14 6.4 Z";
        let k = side / 24.0;
        let sheet_stroke = Stroke::new(0.5 * k)
            .with_cap(StrokeCap::Round)
            .with_join(StrokeJoin::Round);
        let (mark, color) = self.mark();
        with_icon_scratch(|scratch| {
            let IconScratch {
                direct,
                overflow,
                path,
            } = scratch;
            path.reset();
            if let Some(steps) = lookup_or_parse(direct, overflow, sheet) {
                apply_steps(steps, x, y, k, path);
                scope.draw_path(path, Brush::solid(rgb(240, 241, 245)), DrawStyle::Fill);
                scope.draw_path(
                    path,
                    Brush::solid(rgb(146, 150, 162)),
                    DrawStyle::Stroke(sheet_stroke),
                );
            }
            let file_frame = GridFrame { x, y, k };
            draw_static_svg_with(
                scratch,
                scope,
                fold,
                file_frame,
                Brush::solid(rgb(196, 200, 212)),
                DrawStyle::Fill,
            );
            match mark {
                Some(symbol) => {
                    let sym_frame = GridFrame {
                        x: x + 7.0 * k,
                        y: y + 9.2 * k,
                        k: (10.0 * k) / 24.0,
                    };
                    paint_ops_with(scratch, scope, symbol.ops(), sym_frame, 1.7, color);
                }
                None if self == Self::Text => {
                    paint_ops_with(
                        scratch,
                        scope,
                        &[
                            Line("M 7.4 11 H 16.6"),
                            Line("M 7.4 14 H 16.6"),
                            Line("M 7.4 17 H 13.6"),
                        ],
                        file_frame,
                        1.0,
                        color,
                    );
                }
                None => {}
            }
        });
    }
}

/// Picture of a file or a folder.
#[composable]
pub fn FileIconView(kind: FileKind, side: f32) {
    Box(
        Modifier::empty()
            .size_points(side, side)
            .draw_behind(move |scope| kind.draw(scope, 0.0, 0.0, side)),
        BoxSpec::default(),
        || {},
    );
}

#[cfg(test)]
#[path = "tests/icons_tests.rs"]
mod tests;
