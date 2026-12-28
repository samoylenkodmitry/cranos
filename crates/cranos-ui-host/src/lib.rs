//! Platform-independent UI host, compositor, desktop window manager, and shell view-model crate
//! for CranOS behind [`CranosHal`].
//!
//! Hardware framebuffer memory, `wgpu::custom` command submission, Cranpose rendering backends,
//! and bare-metal kernel singletons stay inside `crates/cranos-kernel`; this crate is `#![no_std]`
//! (`alloc`), `#![forbid(unsafe_code)]`, and fully host-testable over mocked [`CranosHal`]
//! implementations.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

pub mod compositor;
pub mod desktop;
pub mod geometry;
pub mod hal;
pub mod shell_model;
pub mod window_stack;

pub use desktop::{
    ALL_APPS, APP_COUNT, AppId, BarMenu, DOCK_AREA_H, EDITOR_TEMPLATES, InputTarget, LayoutMode,
    MIN_WIN_H, MIN_WIN_W, SYSTEM_APPS, SnapZone, TILE_GAP, TITLE_BAR_H, TOOL_APPS, TOP_BAR_H,
    TermLine, TerminalUiState, WORKSPACE_PAD, WinRect, WindowState, WorkspaceWindowManager,
};
pub use geometry::{
    ChromeHitPart, ChromeInsets, ClipBounds, CornerBlitStrip, DECOR_BORDER, DECOR_CLOSE_W,
    DECOR_RESIZE_EDGE, DECOR_TITLE_H, FastBlitClip, MIN_SURFACE_DIM, PixelRect, ResizeEdge,
    SHADOW_LAYER, ScreenControl, VisibleWindowBounds, WHEEL_PX_PER_NOTCH, WindowFocusPolicy,
    WindowLayerLevel,
};
pub use hal::{
    CranosHal, GpuPresentOutcome, SurfaceLayerInput, SwapchainFramePacer, WgpuCompositeStats,
};
pub use shell_model::{
    BANNER_W, BAR_PAD, BATTERY_GROUP_H, BRIGHTNESS_GROUP_H, CLIPBOARD_ROW_H, CLIPBOARD_ROWS,
    CLIPBOARD_W, CONTROL_CENTER_H, CONTROL_CENTER_W, GAP, PopoverRect, SHOW_W,
};
pub use window_stack::{
    HitRoot, PointerButtonKind, StackWindowId, WindowDragState, WindowSlot, WindowStack,
};
