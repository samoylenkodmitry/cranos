//! Pure window geometry, damage tracking, chrome hit-testing, rounded-corner strip splitting,
//! and fast-blit planning primitives for `cranos-ui-host`.

use alloc::string::String;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    DecorResizeDir, ResizeDragInput, ResizeDragResult, classify_decor_resize_edge,
    compute_resize_drag_rect,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    PixelBox, clamp_window_drag_xy, clip_pixel_box, compute_window_damage_box, intersect_pixel_box,
    union_pixel_box,
};

/// Logical scroll distance produced by one mouse wheel notch.
pub const WHEEL_PX_PER_NOTCH: f32 = 40.0;
/// Decorated window title bar height in logical units.
pub const DECOR_TITLE_H: f32 = 26.0;
/// Decorated window border thickness in logical units.
pub const DECOR_BORDER: f32 = 1.0;
/// Resize grip margin around decorated window edges in logical units.
pub const DECOR_RESIZE_EDGE: f32 = 6.0;
/// Close button width in decorated title bars in logical units.
pub const DECOR_CLOSE_W: f32 = 24.0;
/// Minimum resizable window content dimension in logical units.
pub const MIN_SURFACE_DIM: f32 = 32.0;
/// High bit marking GPU drop-shadow layers in host layer IDs.
pub const SHADOW_LAYER: u64 = 1 << 62;

/// Axis-aligned rectangle in physical display pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    /// Left pixel coordinate.
    pub x: u32,
    /// Top pixel coordinate.
    pub y: u32,
    /// Rectangle width in pixels.
    pub width: u32,
    /// Rectangle height in pixels.
    pub height: u32,
}

impl PixelRect {
    /// Constructs a new pixel rectangle.
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Pixel area (`width * height`) using saturating arithmetic.
    #[inline]
    pub const fn area_px(self) -> u64 {
        (self.width as u64).saturating_mul(self.height as u64)
    }
}

/// Logical clipping bounds `(left, top, right, bottom)`.
pub type ClipBounds = (f32, f32, f32, f32);

/// Window chrome insets `(left, top, right, bottom)` in logical units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChromeInsets {
    /// Left border width.
    pub left: f32,
    /// Top chrome/titlebar height.
    pub top: f32,
    /// Right border width.
    pub right: f32,
    /// Bottom border height.
    pub bottom: f32,
}

impl ChromeInsets {
    /// Returns standard insets for decorated or borderless windows.
    #[inline]
    pub const fn for_decorations(decorations: bool) -> Self {
        if decorations {
            Self {
                left: DECOR_BORDER,
                top: DECOR_TITLE_H,
                right: DECOR_BORDER,
                bottom: DECOR_BORDER,
            }
        } else {
            Self {
                left: 0.0,
                top: 0.0,
                right: 0.0,
                bottom: 0.0,
            }
        }
    }

    /// Tuple `(left, top, right, bottom)` view.
    #[inline]
    pub const fn as_tuple(self) -> (f32, f32, f32, f32) {
        (self.left, self.top, self.right, self.bottom)
    }
}

/// Compositor window Z-level band.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WindowLayerLevel {
    /// Ordinary desktop/application window.
    #[default]
    Normal = 0,
    /// Popover or always-on-top panel.
    AlwaysOnTop = 1,
    /// Non-blocking overlay banner or snap preview.
    Overlay = 2,
}

impl WindowLayerLevel {
    /// Numeric Z-band ordering rank (`Normal < AlwaysOnTop < Overlay`).
    #[inline]
    pub const fn rank(self) -> u8 {
        self as u8
    }
}

/// Window keyboard focus acquisition policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowFocusPolicy {
    /// Window receives keyboard focus when raised or clicked.
    #[default]
    Focusable,
    /// Window never steals keyboard focus (e.g., notification banners).
    Never,
}

/// Interactive window resize edge or corner direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResizeEdge {
    /// Top edge.
    North,
    /// Bottom edge.
    South,
    /// Left edge.
    West,
    /// Right edge.
    East,
    /// Top-left corner.
    NorthWest,
    /// Top-right corner.
    NorthEast,
    /// Bottom-left corner.
    SouthWest,
    /// Bottom-right corner.
    SouthEast,
}

impl ResizeEdge {
    /// Converts to the runtime hotpath resize direction enum.
    #[inline]
    pub const fn to_decor_dir(self) -> DecorResizeDir {
        match self {
            Self::North => DecorResizeDir::North,
            Self::South => DecorResizeDir::South,
            Self::West => DecorResizeDir::West,
            Self::East => DecorResizeDir::East,
            Self::NorthWest => DecorResizeDir::NorthWest,
            Self::NorthEast => DecorResizeDir::NorthEast,
            Self::SouthWest => DecorResizeDir::SouthWest,
            Self::SouthEast => DecorResizeDir::SouthEast,
        }
    }

    /// Converts from the runtime hotpath resize direction enum.
    #[inline]
    pub const fn from_decor_dir(dir: DecorResizeDir) -> Self {
        match dir {
            DecorResizeDir::North => Self::North,
            DecorResizeDir::South => Self::South,
            DecorResizeDir::West => Self::West,
            DecorResizeDir::East => Self::East,
            DecorResizeDir::NorthWest => Self::NorthWest,
            DecorResizeDir::NorthEast => Self::NorthEast,
            DecorResizeDir::SouthWest => Self::SouthWest,
            DecorResizeDir::SouthEast => Self::SouthEast,
        }
    }
}

/// Hit-test classification for a primary pointer press on a decorated window frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromeHitPart {
    /// Close button in the decorated title bar.
    CloseButton,
    /// Interactive resize edge or corner.
    Resize(ResizeEdge),
    /// Title bar drag region.
    TitleBar,
    /// Interior window content area.
    Content,
}

/// Geometry snapshot of one visible window surface in physical screen pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleWindowBounds {
    /// Opaque compositor surface identifier.
    pub surface_id: u64,
    /// Content left edge in physical pixels.
    pub content_x_px: i32,
    /// Content top edge in physical pixels.
    pub content_y_px: i32,
    /// Content width in physical pixels.
    pub content_w_px: u32,
    /// Content height in physical pixels.
    pub content_h_px: u32,
    /// Whether the content surface uses alpha transparency.
    pub transparent: bool,
}

/// One labelled element of a visible surface with its screen coordinates in logical desktop units.
#[derive(Clone, Debug, PartialEq)]
pub struct ScreenControl {
    /// Window title, or empty for the primary desktop surface.
    pub window: String,
    /// Stable host window ID (`0` for the primary desktop surface).
    pub window_id: u64,
    /// Ownership tag (`app:<surface>`, `guest:<host window>`, `desktop:<app>`, or `shell`).
    pub owner: String,
    /// Accessible label text.
    pub label: String,
    /// Optional test/automation tag.
    pub tag: String,
    /// Visible clipped left X coordinate in desktop units.
    pub x: f32,
    /// Visible clipped top Y coordinate in desktop units.
    pub y: f32,
    /// Visible clipped width in desktop units.
    pub w: f32,
    /// Visible clipped height in desktop units.
    pub h: f32,
    /// Whether the element handles pointer clicks.
    pub clickable: bool,
    /// Whether the element is enabled.
    pub enabled: bool,
    /// Optional selection state.
    pub selected: Option<bool>,
    /// Optional toggle state.
    pub toggled: Option<bool>,
    /// Whether the element currently holds keyboard focus.
    pub focused: bool,
    /// Whether a click at the center of the visible bounds reaches this element unobstructed.
    pub reachable: bool,
}

/// One horizontal compositing strip produced by splitting a rounded-corner window into top-corner,
/// middle-body, and bottom-corner bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CornerBlitStrip {
    /// Destination X in screen pixels.
    pub dst_x: i32,
    /// Destination Y in screen pixels.
    pub dst_y: i32,
    /// Strip width in pixels.
    pub width: u32,
    /// Strip height in pixels.
    pub height: u32,
    /// Source X offset inside the cached surface buffer.
    pub src_x: u32,
    /// Source Y offset inside the cached surface buffer.
    pub src_y: u32,
    /// Whether this strip requires alpha blending (`true` for corner bands or translucent windows).
    pub blend: bool,
}

/// Validated screen-space geometry for the zero-recomposition body fast-blit path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastBlitClip {
    /// Clipped body rectangle in screen coordinates.
    pub body_screen: PixelRect,
    /// Clipped rounded-corner screen rectangles that must be re-composited over the desktop.
    pub corner_redraws: [Option<PixelRect>; 4],
}

/// Clips signed pixel coordinates `[x0, x1) x [y0, y1)` to `[0, max_w) x [0, max_h)`.
#[inline]
pub fn clip_rect(x0: i32, y0: i32, x1: i32, y1: i32, max_w: u32, max_h: u32) -> Option<PixelRect> {
    clip_pixel_box(x0, y0, x1, y1, max_w, max_h).map(|b| PixelRect {
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
    })
}

/// Returns the bounding union of an optional accumulated damage rect and `next`.
#[inline]
pub fn union_rect(acc: Option<PixelRect>, next: PixelRect) -> Option<PixelRect> {
    let acc_box = acc.map(|a| PixelBox {
        x: a.x,
        y: a.y,
        width: a.width,
        height: a.height,
    });
    union_pixel_box(
        acc_box,
        PixelBox {
            x: next.x,
            y: next.y,
            width: next.width,
            height: next.height,
        },
    )
    .map(|b| PixelRect {
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
    })
}

/// Returns the non-empty intersection of two pixel rectangles, if any.
#[inline]
pub fn intersect_rect(a: PixelRect, b: PixelRect) -> Option<PixelRect> {
    intersect_pixel_box(
        PixelBox {
            x: a.x,
            y: a.y,
            width: a.width,
            height: a.height,
        },
        PixelBox {
            x: b.x,
            y: b.y,
            width: b.width,
            height: b.height,
        },
    )
    .map(|r| PixelRect {
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    })
}

/// Returns `true` when two optional logical points match within sub-pixel tolerance (`0.25`).
#[inline]
pub fn approx_pt(a: Option<(f32, f32)>, b: Option<(f32, f32)>) -> bool {
    match (a, b) {
        (Some((ax, ay)), Some((bx, by))) => (ax - bx).abs() < 0.25 && (ay - by).abs() < 0.25,
        _ => false,
    }
}

/// Returns `true` when a requested logical size matches an optional cached host size within `0.25`.
#[inline]
pub fn approx_size(w: f32, h: f32, host: Option<(f32, f32)>) -> bool {
    match host {
        Some((hw, hh)) => (w - hw).abs() < 0.25 && (h - hh).abs() < 0.25,
        None => false,
    }
}

/// Clamps a dragged window's outer `(x, y)` inside the display / work-area constraints.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn clamp_drag_position(
    x: f32,
    y: f32,
    outer_w: f32,
    decorations: bool,
    normal_level: bool,
    work_area_top: f32,
    work_area_bottom: f32,
    screen_w: f32,
    screen_h: f32,
) -> (f32, f32) {
    clamp_window_drag_xy(
        x,
        y,
        outer_w,
        decorations,
        normal_level,
        work_area_top,
        work_area_bottom,
        screen_w,
        screen_h,
        DECOR_TITLE_H,
    )
}

/// Computes clamped outer origin and content dimensions for an interactive resize drag.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_resize_drag(
    dir: ResizeEdge,
    dx: f32,
    dy: f32,
    orig_outer_x: f32,
    orig_outer_y: f32,
    orig_content_w: f32,
    orig_content_h: f32,
    min_w: f32,
    max_w: f32,
    min_h: f32,
    max_h: f32,
) -> ResizeDragResult {
    compute_resize_drag_rect(ResizeDragInput {
        dir: dir.to_decor_dir(),
        dx,
        dy,
        orig_outer_x,
        orig_outer_y,
        orig_content_w,
        orig_content_h,
        min_w,
        max_w,
        min_h,
        max_h,
    })
}

/// Computes the screen-clipped pixel damage rectangle of a window including optional shadow reach.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_damage_rect(
    outer_x: f32,
    outer_y: f32,
    outer_w: f32,
    outer_h: f32,
    shadow: bool,
    shadow_left: f32,
    shadow_top: f32,
    shadow_right: f32,
    shadow_bottom: f32,
    scale: f32,
    screen_px_w: u32,
    screen_px_h: u32,
) -> Option<PixelRect> {
    compute_window_damage_box(
        outer_x,
        outer_y,
        outer_w,
        outer_h,
        shadow,
        shadow_left,
        shadow_top,
        shadow_right,
        shadow_bottom,
        scale,
        screen_px_w,
        screen_px_h,
    )
    .map(|b| PixelRect {
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
    })
}

/// Classifies a pointer coordinate `pos` `(lx, ly)` relative to outer box `(x, y, w, h)`.
pub fn classify_chrome_hit(
    outer: (f32, f32, f32, f32),
    decorations: bool,
    resizable: bool,
    pos: (f32, f32),
) -> ChromeHitPart {
    if !decorations {
        return ChromeHitPart::Content;
    }
    let (outer_x, outer_y, outer_w, outer_h) = outer;
    let rx = pos.0 - outer_x;
    let ry = pos.1 - outer_y;
    if ry < DECOR_TITLE_H && rx >= outer_w - DECOR_CLOSE_W {
        return ChromeHitPart::CloseButton;
    }
    if resizable
        && let Some(dir) = classify_decor_resize_edge(rx, ry, outer_w, outer_h, DECOR_RESIZE_EDGE)
    {
        return ChromeHitPart::Resize(ResizeEdge::from_decor_dir(dir));
    }
    if ry < DECOR_TITLE_H {
        return ChromeHitPart::TitleBar;
    }
    ChromeHitPart::Content
}

/// Splits a window content surface blit into up to 3 horizontal strips so only rounded corner
/// rows pay alpha-blending overhead on opaque windows.
#[allow(clippy::too_many_arguments)]
pub fn plan_corner_blit_strips(
    content_x_px: i32,
    content_y_px: i32,
    surface_w: u32,
    surface_h: u32,
    corner_radius: u32,
    transparent: bool,
    damage: PixelRect,
    screen_w: u32,
    screen_h: u32,
) -> ([Option<CornerBlitStrip>; 3], usize) {
    let mut out = [None; 3];
    let Some(crect) = clip_rect(
        content_x_px,
        content_y_px,
        content_x_px.saturating_add(surface_w as i32),
        content_y_px.saturating_add(surface_h as i32),
        screen_w,
        screen_h,
    ) else {
        return (out, 0);
    };
    let Some(vis) = intersect_rect(crect, damage) else {
        return (out, 0);
    };
    let corner = corner_radius as i32;
    let bottom = content_y_px.saturating_add(surface_h as i32);
    let bands = [
        (content_y_px, content_y_px.saturating_add(corner), true),
        (
            content_y_px.saturating_add(corner),
            bottom.saturating_sub(corner),
            transparent,
        ),
        (bottom.saturating_sub(corner), bottom, true),
    ];
    let vis_y0 = vis.y as i32;
    let vis_y1 = (vis.y + vis.height) as i32;
    let mut count = 0usize;
    for (y0, y1, blend) in bands {
        let sy0 = y0.max(vis_y0);
        let sy1 = y1.min(vis_y1);
        if sy1 <= sy0 {
            continue;
        }
        out[count] = Some(CornerBlitStrip {
            dst_x: vis.x as i32,
            dst_y: sy0,
            width: vis.width,
            height: (sy1 - sy0) as u32,
            src_x: (vis.x as i32 - content_x_px) as u32,
            src_y: (sy0 - content_y_px) as u32,
            blend,
        });
        count += 1;
    }
    (out, count)
}

/// Validates and computes clipped screen bounds and rounded-corner redraw areas for body fast-blit.
#[allow(clippy::too_many_arguments)]
pub fn plan_fast_blit_rect(
    content_x_px: i32,
    content_y_px: i32,
    content_w: u32,
    content_h: u32,
    body_top_px: u32,
    frame_w: u32,
    frame_h: u32,
    corner_radius: u32,
    screen_w: u32,
    screen_h: u32,
    above_damage_rects: &[Option<PixelRect>],
) -> Option<FastBlitClip> {
    if content_w != frame_w || content_h != frame_h.saturating_add(body_top_px) {
        return None;
    }
    if content_w < 2 * corner_radius.max(1)
        || content_h < 2 * corner_radius.max(1)
        || frame_h <= corner_radius
    {
        return None;
    }
    let body_y_px = content_y_px.saturating_add(body_top_px as i32);
    let body_screen = clip_rect(
        content_x_px,
        body_y_px,
        content_x_px.saturating_add(frame_w as i32),
        body_y_px.saturating_add(frame_h as i32),
        screen_w,
        screen_h,
    )?;
    for above in above_damage_rects {
        if let Some(admg) = *above
            && intersect_rect(admg, body_screen).is_some()
        {
            return None;
        }
    }
    let c = corner_radius;
    let corners = [
        (0u32, 0u32),
        (content_w - c, 0),
        (0, content_h - c),
        (content_w - c, content_h - c),
    ];
    let mut corner_redraws = [None; 4];
    for (slot, (cx, cy)) in corner_redraws.iter_mut().zip(corners) {
        if cy >= body_top_px {
            let sx = content_x_px.saturating_add(cx as i32);
            let sy = content_y_px.saturating_add(cy as i32);
            *slot = clip_rect(
                sx,
                sy,
                sx.saturating_add(c as i32),
                sy.saturating_add(c as i32),
                screen_w,
                screen_h,
            );
        }
    }
    Some(FastBlitClip {
        body_screen,
        corner_redraws,
    })
}
