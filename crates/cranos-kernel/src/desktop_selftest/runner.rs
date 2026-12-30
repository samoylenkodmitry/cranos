use alloc::rc::Rc;

use cranpose::WindowState;
use cranpose::prelude::{Modifiers, PointerButton};
use cranpose_app_shell::RootId;
use cranpose_ui::Point;

use super::probes::{BG_RGB, SelftestProbes};
use super::scene::build_selftest_host;
use crate::cranpose_host::WHEEL_PX_PER_NOTCH;
use crate::{cpu, fb, kprintln};

pub(crate) fn run_cranpose_host_selftest(hw_fb: &mut fb::Framebuffer) {
    let probes = SelftestProbes::new();
    let mut host = build_selftest_host(hw_fb, Rc::clone(&probes));

    let t0 = cpu::now_nanos();
    let _ = host.tick_and_present(t0, hw_fb, true, false);
    let initial_count = host.window_count();
    let corner_rgb = hw_fb.shadow_rgb(364, 84);
    let decor_pos = probes
        .decor_state
        .get()
        .and_then(WindowState::position_non_reactive);

    // Move Primary -> STMain drag area, record screen_position, drag (+50, +40) to (410, 120).
    let _ = host.pointer_move(20.0, 20.0);
    let _ = host.pointer_move(400.0, 96.0);
    let sp_before = probes.last_screen_pos.get();
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_move(450.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 16_000_000, hw_fb, false, false);
    let _ = host.pointer_move(460.0, 136.0);
    let sp_after = probes.last_screen_pos.get();

    // Resize STMain via window_resize_area(SouthEast) (at 410, 120, size 260x200).
    let _ = host.pointer_move(540.0, 306.0);
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_move(600.0, 356.0);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 32_000_000, hw_fb, false, false);

    // Vertical scroll + Alt+wheel horizontal scroll inside STMain PopupHost content area.
    let _ = host.pointer_move(500.0, 220.0);
    let v_ok = host.pointer_wheel(0.0, -WHEEL_PX_PER_NOTCH, 48);
    host.set_modifiers(Modifiers {
        alt: true,
        ..Modifiers::default()
    });
    let h_ok = host.pointer_wheel(0.0, -WHEEL_PX_PER_NOTCH, 64);
    host.set_modifiers(Modifiers::default());
    let _ = host.tick_and_present(t0 + 200_000_000, hw_fb, false, false);

    // Dynamic tear-off and re-dock preserving remembered state across Modifier::window toggle.
    if let Some(cnt) = probes.pane_cnt.get() {
        cnt.set(42);
    }
    if let Some(det) = probes.pane_det.get() {
        det.set(true);
    }
    let _ = host.tick_and_present(t0 + 216_000_000, hw_fb, false, false);
    let tearoff_count = host.window_count();
    let tearoff_val = probes.pane_cnt.get().map_or(-1, |c| c.get_non_reactive());
    if let Some(det) = probes.pane_det.get() {
        det.set(false);
    }
    let _ = host.tick_and_present(t0 + 232_000_000, hw_fb, false, false);
    let redock_count = host.window_count();
    let redock_val = probes.pane_cnt.get().map_or(-1, |c| c.get_non_reactive());

    // Hiding the focused/hovered window evicts focus and hover; showing it restores active root.
    let _ = host.pointer_move(460.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 248_000_000, hw_fb, false, false);
    let focused_root = host.active_root();
    let focused_ok = focused_root != RootId::Primary && host.hovered_root() == focused_root;
    if let Some(vis) = probes.main_vis.get() {
        vis.set(false);
    }
    let _ = host.tick_and_present(t0 + 264_000_000, hw_fb, false, false);
    let hidden_evicted = host.active_root() != focused_root && host.hovered_root() != focused_root;
    if let Some(vis) = probes.main_vis.get() {
        vis.set(true);
    }
    let _ = host.tick_and_present(t0 + 280_000_000, hw_fb, false, false);
    let shown_restored = host.active_root() == focused_root;

    // Leave STMain onto Primary, then click unpositioned STDecor's host close button.
    let _ = host.pointer_move(460.0, 136.0);
    let _ = host.pointer_move(10.0, 10.0);
    if let Some(dp) = decor_pos {
        let _ = host.pointer_move(dp.x + 192.0, dp.y + 12.0);
        let _ = host.pointer_button(PointerButton::Primary, true);
        let _ = host.pointer_button(PointerButton::Primary, false);
        let _ = host.tick_and_present(t0 + 296_000_000, hw_fb, false, false);
    }

    let evs = probes.events.borrow();
    let v_val = probes
        .v_scroll
        .get()
        .map_or(0.0, |s| s.value_non_reactive());
    let h_val = probes
        .h_scroll
        .get()
        .map_or(0.0, |s| s.value_non_reactive());
    let final_count = host.window_count();
    let alpha_ok = corner_rgb == BG_RGB;
    let screen_pos_ok =
        sp_before == Some(Point::new(400.0, 96.0)) && sp_after == Some(Point::new(460.0, 136.0));
    let tearoff_ok =
        tearoff_count == 3 && tearoff_val == 42 && redock_count == 2 && redock_val == 42;
    let vis_ok = focused_ok && hidden_evicted && shown_restored;
    let ok = initial_count == 2
        && final_count == 1
        && alpha_ok
        && probes.presented_seen.get()
        && screen_pos_ok
        && decor_pos.is_some()
        && probes.moved.get() == (410.0, 120.0)
        && probes.resized.get() == (320.0, 250.0)
        && v_ok
        && v_val > 0.0
        && h_ok
        && h_val > 0.0
        && tearoff_ok
        && vis_ok
        && probes.closed.get()
        && evs.contains(&"p:in")
        && evs.contains(&"p:out")
        && evs.contains(&"w:in")
        && evs.contains(&"w:out")
        && evs.contains(&"d:start")
        && evs.contains(&"d:end");
    kprintln!(
        "[selftest] cranpose_window_host ok={} count={}->{} alpha={:?}=={:?} presented={} sp=({:?}->{:?}) decor_pos={:?} tearoff=({}:{}->{}:{}) vis=({},{},{}) moved={:?} resized={:?} vscroll=({},{:.1}) hscroll=({},{:.1}) decor_closed={} events={:?}",
        ok,
        initial_count,
        final_count,
        corner_rgb,
        BG_RGB,
        probes.presented_seen.get(),
        sp_before,
        sp_after,
        decor_pos,
        tearoff_count,
        tearoff_val,
        redock_count,
        redock_val,
        focused_ok,
        hidden_evicted,
        shown_restored,
        probes.moved.get(),
        probes.resized.get(),
        v_ok,
        v_val,
        h_ok,
        h_val,
        probes.closed.get(),
        *evs,
    );
}
