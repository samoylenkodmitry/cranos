//! Integration tests for `cranos-ui-host` exercising `CranosHal`-backed compositing, multi-window
//! Z-order/focus/pointer-capture routing, workspace window management, and shell popover geometry.

use cranos_runtime::compositor::PixelRect as RuntimePixelRect;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::ShellBarSlotKind;
use cranos_runtime::session_end::Area;
use cranos_ui_host::compositor::{
    composite_surface_strips_via_hal, fill_clipped_via_hal, flush_cpu_frame_via_hal,
    paint_shade_spans_via_hal, paint_window_decorations_via_hal, shade_visible_area,
};
use cranos_ui_host::desktop::{
    AppId, BarMenu, InputTarget, LayoutMode, SnapZone, TerminalUiState, WorkspaceWindowManager,
    default_window_rect, detect_snap_zone, sync_floating_move, sync_floating_resize,
};
use cranos_ui_host::geometry::{
    ChromeHitPart, PixelRect, ResizeEdge, WindowFocusPolicy, WindowLayerLevel, plan_fast_blit_rect,
};
use cranos_ui_host::hal::{CranosHal, SwapchainFramePacer, WgpuCompositeStats};
use cranos_ui_host::shell_model::{
    BANNER_W, GAP, bar_menu_for_slot_kind, close_hint, place_calendar_popover, place_ends_corner,
    place_menu_popover, quit_hint, should_suppress_key_text,
};
use cranos_ui_host::window_stack::{
    HitRoot, PointerButtonKind, StackWindowId, WindowSlot, WindowStack,
};

#[derive(Default)]
struct MockHal {
    now_ns: u64,
    blits: Vec<(i32, i32, u32, u32, bool)>,
    fills: Vec<(i32, i32, i32, i32, u8)>,
    texts: Vec<(i32, i32, String)>,
    shade_rows: Vec<(u32, u32, usize, u32)>,
    flushes: Vec<PixelRect>,
    cursor_draws: Vec<(u32, u32)>,
    cursor_active: bool,
    cursor_pos: (u32, u32),
    recorded_cpu_us: Vec<u64>,
}

impl CranosHal for MockHal {
    fn now_nanos(&self) -> u64 {
        self.now_ns
    }

    fn composite_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        width: u32,
        height: u32,
        _src_x: u32,
        _src_y: u32,
        _src_stride_px: u32,
        _rgba: &[u8],
        blend: bool,
    ) {
        self.blits.push((dst_x, dst_y, width, height, blend));
    }

    fn darken_shadow_row(&mut self, x: u32, y: u32, coverage: &[u8], strength: u32) {
        self.shade_rows.push((x, y, coverage.len(), strength));
    }

    fn fill_shadow_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        _r: u8,
        _g: u8,
        _b: u8,
        a: u8,
    ) {
        self.fills.push((x, y, w, h, a));
    }

    fn draw_shadow_text(
        &mut self,
        x: i32,
        y: i32,
        _clip_x0: i32,
        _clip_y0: i32,
        _clip_x1: i32,
        _clip_y1: i32,
        text: &str,
        _r: u8,
        _g: u8,
        _b: u8,
    ) {
        self.texts.push((x, y, String::from(text)));
    }

    fn flush_shadow_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        self.flushes.push(PixelRect::new(x, y, width, height));
    }

    fn hide_cursor(&mut self) {}

    fn draw_cursor(&mut self, x: u32, y: u32) {
        self.cursor_draws.push((x, y));
    }

    fn draw_cursor_direct(&mut self, x: u32, y: u32, _restore_shadow: bool) {
        self.cursor_draws.push((x, y));
    }

    fn is_live_cursor_active(&self) -> bool {
        self.cursor_active
    }

    fn live_cursor_pos(&self) -> (u32, u32) {
        self.cursor_pos
    }

    fn record_cpu_frame_us(&mut self, us: u64) {
        self.recorded_cpu_us.push(us);
    }
}

fn make_slot(
    id: u64,
    title: &str,
    rect: (f32, f32, f32, f32),
    decorations: bool,
    level: WindowLayerLevel,
    focus: WindowFocusPolicy,
) -> WindowSlot {
    WindowSlot {
        id: StackWindowId(id),
        title: String::from(title),
        decorations,
        transparent: false,
        shadow: true,
        resizable: true,
        visible: true,
        level,
        focus,
        min_w: 120.0,
        min_h: 80.0,
        max_w: 1600.0,
        max_h: 900.0,
        outer_x: rect.0,
        outer_y: rect.1,
        content_w: rect.2,
        content_h: rect.3,
    }
}

#[test]
fn window_stack_z_order_focus_capture_and_chrome_drag() {
    let mut stack = WindowStack::new(1920, 1080, 1.0);
    stack.set_work_area(30.0, 74.0);

    let w1 = StackWindowId(1);
    let w2 = StackWindowId(2);
    let banner = StackWindowId(3);
    stack.add_window(make_slot(
        1,
        "First",
        (100.0, 100.0, 400.0, 300.0),
        true,
        WindowLayerLevel::Normal,
        WindowFocusPolicy::Focusable,
    ));
    stack.add_window(make_slot(
        2,
        "Second",
        (200.0, 140.0, 400.0, 300.0),
        true,
        WindowLayerLevel::Normal,
        WindowFocusPolicy::Focusable,
    ));
    stack.add_window(make_slot(
        3,
        "Toast",
        (1500.0, 42.0, 344.0, 80.0),
        false,
        WindowLayerLevel::Overlay,
        WindowFocusPolicy::Never,
    ));

    // Overlay with Focus::Never must stay above Normal windows without stealing keyboard focus.
    assert_eq!(stack.active_root(), HitRoot::Window(w2));
    assert_eq!(stack.hit_test(1600.0, 60.0), HitRoot::Window(banner));
    assert_eq!(stack.hit_test(250.0, 200.0), HitRoot::Window(w2));
    assert_eq!(stack.top_normal_window().map(|w| w.id), Some(w2));

    // Clicking the non-focusable banner must NOT steal active_root from w2.
    stack.pointer_move(1600.0, 60.0);
    let press_banner = stack.pointer_press(PointerButtonKind::Primary);
    assert_eq!(press_banner.target, HitRoot::Window(banner));
    assert_eq!(stack.active_root(), HitRoot::Window(w2));
    stack.pointer_release(PointerButtonKind::Primary);

    // Multi-button capture preserves original target even if cursor moves onto another window.
    stack.pointer_move(120.0, 200.0);
    let press1 = stack.pointer_press(PointerButtonKind::Primary);
    assert_eq!(press1.target, HitRoot::Window(w1));
    assert_eq!(stack.active_root(), HitRoot::Window(w1));
    stack.pointer_move(550.0, 200.0);
    let press2 = stack.pointer_press(PointerButtonKind::Secondary);
    assert!(!press2.first_press);
    assert_eq!(press2.target, HitRoot::Window(w1));
    stack.pointer_release(PointerButtonKind::Secondary);
    assert_eq!(stack.pressed_root(), Some(HitRoot::Window(w1)));
    stack.pointer_release(PointerButtonKind::Primary);
    assert_eq!(stack.pressed_root(), None);

    // Clicking decorated titlebar starts interactive Move drag and clamps against top edge (0.0).
    stack.pointer_move(150.0, 112.0);
    let drag_start = stack.pointer_press(PointerButtonKind::Primary);
    assert_eq!(drag_start.chrome_hit, Some(ChromeHitPart::TitleBar));
    assert!(!drag_start.close_requested);
    stack.pointer_move(180.0, -40.0);
    let moved = &stack.windows()[stack.index_of(w1).unwrap()];
    assert!((moved.outer_y - 0.0).abs() < 0.01);
    assert!((moved.outer_x - 130.0).abs() < 0.5);
    stack.pointer_release(PointerButtonKind::Primary);

    // Borderless normal windows clamp against work_area_top (30.0).
    let (_, borderless_y) = cranos_ui_host::geometry::clamp_drag_position(
        100.0, 5.0, 400.0, false, true, 30.0, 74.0, 1920.0, 1080.0,
    );
    assert!((borderless_y - 30.0).abs() < 0.01);

    // Clicking close button in titlebar requests close without initiating a drag.
    let w1_slot = &stack.windows()[stack.index_of(w1).unwrap()];
    let close_x = w1_slot.outer_x + w1_slot.outer_size().0 - 8.0;
    let close_y = w1_slot.outer_y + 10.0;
    stack.pointer_move(close_x, close_y);
    let close_hit = stack.pointer_press(PointerButtonKind::Primary);
    assert_eq!(close_hit.chrome_hit, Some(ChromeHitPart::CloseButton));
    assert!(close_hit.close_requested);

    // Hiding the active window cleanly evicts focus back to w2.
    assert!(stack.set_window_visible(w1, false));
    assert_eq!(stack.active_root(), HitRoot::Window(w2));

    // Clicking a resize edge starts Resize drag and respects min_w/min_h clamps.
    let w2_slot = &stack.windows()[stack.index_of(w2).unwrap()];
    let (ow, oh) = w2_slot.outer_size();
    let corner_x = w2_slot.outer_x + ow - 2.0;
    let corner_y = w2_slot.outer_y + oh - 2.0;
    stack.pointer_move(corner_x, corner_y);
    let resize_hit = stack.pointer_press(PointerButtonKind::Primary);
    assert_eq!(
        resize_hit.chrome_hit,
        Some(ChromeHitPart::Resize(ResizeEdge::SouthEast))
    );
    stack.pointer_move(corner_x + 50.0, corner_y + 40.0);
    let resized = &stack.windows()[stack.index_of(w2).unwrap()];
    assert!((resized.content_w - 450.0).abs() < 0.5);
    assert!((resized.content_h - 340.0).abs() < 0.5);
}

#[test]
fn workspace_window_manager_tiling_snapping_and_terminal_buffer() {
    let mut wm = WorkspaceWindowManager::new(1920.0, 1080.0, true);
    assert_eq!(wm.focused(), None);
    assert!(default_window_rect(AppId::Guest, 1920.0, 976.0, true).w >= 1000.0);

    wm.bring_to_front(AppId::Chat);
    wm.bring_to_front(AppId::Terminal);
    assert_eq!(wm.focused(), Some(AppId::Terminal));
    assert_eq!(wm.active_input, InputTarget::TerminalCmd);

    // Master-stack tiling splits left master + right stack deterministically.
    wm.set_layout(LayoutMode::Tiled);
    let tiled = wm.visible_rects();
    assert_eq!(tiled.len(), 2);
    assert_eq!(tiled[0].0, AppId::Chat);
    assert_eq!(tiled[1].0, AppId::Terminal);
    assert!(tiled[0].1.x < tiled[1].1.x);

    // Snapping switches active workspace back to Floating and places Terminal on Right Half.
    wm.snap_window(AppId::Terminal, SnapZone::Right);
    assert_eq!(wm.layout, LayoutMode::Floating);
    assert_eq!(
        detect_snap_zone(1920.0, 976.0, 5.0, 50.0),
        Some(SnapZone::TopLeft)
    );
    assert_eq!(
        detect_snap_zone(1920.0, 976.0, 1918.0, 500.0),
        Some(SnapZone::Right)
    );
    assert_eq!(
        detect_snap_zone(1920.0, 976.0, 960.0, 32.0),
        Some(SnapZone::Maximize)
    );

    // Maximize and restore preserves saved_rect.
    let before = wm.windows[AppId::Terminal.index()].rect;
    wm.toggle_maximize(AppId::Terminal);
    assert!(wm.windows[AppId::Terminal.index()].maximized);
    wm.toggle_maximize(AppId::Terminal);
    assert!(!wm.windows[AppId::Terminal.index()].maximized);
    assert_eq!(wm.windows[AppId::Terminal.index()].rect, before);

    // Floating move/resize clamps cleanly.
    assert!(sync_floating_move(
        &mut wm.windows[AppId::Chat.index()],
        LayoutMode::Floating,
        1920.0,
        976.0,
        300.0,
        120.0,
    ));
    assert!(sync_floating_resize(
        &mut wm.windows[AppId::Chat.index()],
        LayoutMode::Floating,
        1920.0,
        976.0,
        640.0,
        480.0,
    ));

    // Workspace isolation hides ws0 windows when switching to ws1.
    wm.switch_workspace(1);
    assert_eq!(wm.visible_rects().len(), 0);
    wm.switch_workspace(0);
    assert_eq!(wm.visible_rects().len(), 2);

    // Terminal submission drains atomically and bounds history to 240 lines.
    let mut term = TerminalUiState::default();
    term.input.push_str("ls /ram");
    assert_eq!(term.take_submission(), Some(Ok(String::from("ls /ram"))));
    assert_eq!(term.take_submission(), None);
    term.input.push_str("truncated");
    term.input_overflow = true;
    assert_eq!(term.take_submission(), Some(Err(())));
    assert_eq!(term.take_submission(), None);
    for i in 0..300 {
        term.push(0, format!("line {i}"));
    }
    assert_eq!(term.lines.len(), 240);
}

#[test]
fn mock_hal_compositor_pacer_and_shell_placement() {
    let mut hal = MockHal {
        now_ns: 2_500_000,
        cursor_active: true,
        cursor_pos: (400, 300),
        ..MockHal::default()
    };

    // Opaque rounded window emits 3 strips: top blended, middle opaque fast path, bottom blended.
    let rgba = vec![255u8; 200 * 100 * 4];
    let strips = composite_surface_strips_via_hal(
        &mut hal,
        50,
        60,
        200,
        100,
        10,
        false,
        &rgba,
        PixelRect::new(0, 0, 1920, 1080),
        1920,
        1080,
    );
    assert_eq!(strips, 3);
    assert_eq!(hal.blits.len(), 3);
    assert!(hal.blits[0].4);
    assert!(!hal.blits[1].4);
    assert!(hal.blits[2].4);

    // Decorated window emits border, titlebar, close fill, and title + "X" text.
    paint_window_decorations_via_hal(
        &mut hal,
        100,
        100,
        300,
        200,
        1.0,
        true,
        "Demo",
        PixelRect::new(0, 0, 1920, 1080),
    );
    assert!(hal.fills.len() >= 3);
    assert!(hal.texts.iter().any(|(_, _, t)| t == "Demo"));
    assert!(hal.texts.iter().any(|(_, _, t)| t == "X"));

    // Clipped fill skips fully off-clip rectangles.
    let fills_before = hal.fills.len();
    fill_clipped_via_hal(
        &mut hal,
        500,
        500,
        40,
        40,
        PixelRect::new(0, 0, 100, 100),
        1,
        2,
        3,
        255,
    );
    assert_eq!(hal.fills.len(), fills_before);

    // Drop-shadow helper skips interior-only clips and paints exposed shadow bands.
    assert_eq!(
        shade_visible_area(
            (100, 100, 300, 300),
            8,
            PixelRect::new(80, 80, 240, 240),
            PixelRect::new(120, 120, 50, 50),
        ),
        None
    );
    let area = shade_visible_area(
        (100, 100, 300, 300),
        8,
        PixelRect::new(80, 80, 240, 240),
        PixelRect::new(80, 80, 20, 10),
    )
    .expect("exposed shadow band");
    let across = vec![128u8; area.width as usize];
    let down = vec![200u8; area.height as usize];
    paint_shade_spans_via_hal(&mut hal, (100, 100, 300, 300), 8, area, &across, &down, 255);
    assert_eq!(hal.shade_rows.len(), area.height as usize);

    // Flush records elapsed frame duration and redraws live cursor.
    hal.now_ns = 3_750_000;
    flush_cpu_frame_via_hal(&mut hal, PixelRect::new(10, 20, 100, 80), 2_500_000, false);
    assert_eq!(hal.flushes, vec![PixelRect::new(10, 20, 100, 80)]);
    assert_eq!(hal.recorded_cpu_us, vec![1250]);
    assert_eq!(hal.cursor_draws, vec![(400, 300)]);

    // Fast-blit planner rejects obstructed windows and succeeds when unobstructed, including when
    // an overlay banner (with drop shadow) is present outside the guest body rectangle.
    let blocker = [Some(PixelRect::new(120, 120, 50, 50))];
    assert!(
        plan_fast_blit_rect(100, 100, 200, 140, 28, 200, 112, 8, 1920, 1080, &blocker).is_none()
    );
    let fast = plan_fast_blit_rect(100, 100, 200, 140, 28, 200, 112, 8, 1920, 1080, &[])
        .expect("unobstructed fast-blit");
    assert_eq!(fast.body_screen, PixelRect::new(100, 128, 200, 112));
    assert!(fast.corner_redraws[0].is_none());
    assert!(fast.corner_redraws[2].is_some());

    let disjoint_banner = [Some(PixelRect::new(1492, 16, 428, 142))];
    let centered_guest = plan_fast_blit_rect(
        400,
        154,
        1120,
        729,
        29,
        1120,
        700,
        10,
        1920,
        1080,
        &disjoint_banner,
    )
    .expect("disjoint top-right banner must not block fast-blit");
    assert_eq!(
        centered_guest.body_screen,
        PixelRect::new(400, 183, 1120, 700)
    );
    let overlapping_banner_shadow = [Some(PixelRect::new(1492, 86, 428, 142))];
    assert!(
        plan_fast_blit_rect(
            400,
            154,
            1120,
            729,
            29,
            1120,
            700,
            10,
            1920,
            1080,
            &overlapping_banner_shadow,
        )
        .is_none()
    );

    // Swapchain pacer and composite stats track GPU attach/detach and busy flip deferral.
    let mut pacer = SwapchainFramePacer::new(false);
    assert!(!pacer.detect_gpu_transition(false));
    assert!(pacer.detect_gpu_transition(true));
    assert!(!pacer.apply_flip_outcome(Ok(Some(true))));
    assert!(pacer.pending_flip);
    assert!(pacer.apply_flip_outcome(Ok(Some(false))));
    assert!(!pacer.pending_flip);

    let mut stats = WgpuCompositeStats::default();
    stats.record_zero_damage_skip();
    stats.record_composite_pass(
        true,
        3,
        1,
        2,
        6400,
        RuntimePixelRect {
            x: 0,
            y: 0,
            width: 80,
            height: 80,
        },
    );
    assert_eq!(stats.zero_damage_skips, 1);
    assert_eq!(stats.gpu_composites, 1);
    assert_eq!(stats.gpu_quad_draws, 3);
    assert_eq!(stats.damaged_px, 6400);

    // Shell placement clamps popovers inside screen bounds and avoids guest prompt area.
    let menu = place_menu_popover(1900.0, 20.0, 1920.0, 1080.0, 220.0, 300.0);
    assert!(menu.x + menu.width <= 1920.0 - GAP + 0.01);
    assert!(menu.y >= 30.0);
    let cal = place_calendar_popover(1920.0, 280.0, 260.0);
    assert!(cal.x + cal.width <= 1920.0);
    let (ex, ey) = place_ends_corner(
        1920.0,
        1080.0,
        120.0,
        Some(Area {
            x: 1400.0,
            y: 40.0,
            w: 500.0,
            h: 200.0,
        }),
    );
    assert!(ex + BANNER_W <= 1920.0 && ey >= 30.0);
    assert_eq!(
        bar_menu_for_slot_kind(ShellBarSlotKind::Window),
        Some(BarMenu::Window)
    );
    for (kind, menu) in [
        (ShellBarSlotKind::File, BarMenu::File),
        (ShellBarSlotKind::Edit, BarMenu::Edit),
    ] {
        assert_eq!(bar_menu_for_slot_kind(kind), Some(menu));
    }
    for field in [
        InputTarget::ChatDraft,
        InputTarget::KiwixQuery,
        InputTarget::FilesName,
        InputTarget::EditorBody,
        InputTarget::WebQuery,
        InputTarget::TerminalCmd,
        InputTarget::InstallerQuery,
    ] {
        assert!(field.app().is_some_and(InputTarget::has_fields), "{field:?}");
    }
    assert!(!InputTarget::has_fields(AppId::Models));
    assert_eq!(
        bar_menu_for_slot_kind(ShellBarSlotKind::Host { owner: 1, index: 0 }),
        None
    );
    assert_eq!(close_hint(true), "Continues later");
    assert_eq!(close_hint(false), "");
    assert_eq!(quit_hint(true), "Starts new");
    assert_eq!(quit_hint(false), "");
    assert!(should_suppress_key_text(false, true, false, false));
    assert!(!should_suppress_key_text(false, false, false, false));
}
