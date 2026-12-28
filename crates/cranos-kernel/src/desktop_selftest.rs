use alloc::rc::Rc;
use alloc::vec::Vec;

use cranpose_app_shell::RootId;

use crate::cranpose_host::{CranposeHost, WHEEL_PX_PER_NOTCH};
use crate::{cpu, fb, kprintln};

pub(crate) fn run_cranpose_host_selftest(hw_fb: &mut fb::Framebuffer) {
    use core::cell::{Cell, RefCell};
    use cranpose::{
        LocalWindowState, WindowConfig, WindowModifierExt, WindowResizeDirection, WindowState,
        prelude::*, rememberScrollState, rememberWindowState, rememberWindowStateAt,
    };
    use cranpose_core::MutableState;
    use cranpose_ui::Point;

    let bg_rgb = (12u8, 60u8, 96u8);
    let events = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    let moved = Rc::new(Cell::new((0.0f32, 0.0f32)));
    let resized = Rc::new(Cell::new((0.0f32, 0.0f32)));
    let closed = Rc::new(Cell::new(false));
    let presented_seen = Rc::new(Cell::new(false));
    let last_screen_pos = Rc::new(Cell::new(None::<Point>));
    let v_scroll = Rc::new(Cell::new(None::<ScrollState>));
    let h_scroll = Rc::new(Cell::new(None::<ScrollState>));
    let main_vis_cell = Rc::new(Cell::new(None::<MutableState<bool>>));
    let pane_det_cell = Rc::new(Cell::new(None::<MutableState<bool>>));
    let pane_cnt_cell = Rc::new(Cell::new(None::<MutableState<i32>>));
    let decor_state_cell = Rc::new(Cell::new(None::<WindowState>));

    let ev_r = Rc::clone(&events);
    let mv_r = Rc::clone(&moved);
    let rs_r = Rc::clone(&resized);
    let cl_r = Rc::clone(&closed);
    let pr_r = Rc::clone(&presented_seen);
    let sp_r = Rc::clone(&last_screen_pos);
    let vs_r = Rc::clone(&v_scroll);
    let hs_r = Rc::clone(&h_scroll);
    let mv_vis_r = Rc::clone(&main_vis_cell);
    let pd_r = Rc::clone(&pane_det_cell);
    let pc_r = Rc::clone(&pane_cnt_cell);
    let ds_r = Rc::clone(&decor_state_cell);
    let mut host = CranposeHost::new(
        hw_fb.width,
        hw_fb.height,
        1.0,
        SystemTheme::Dark,
        &[],
        move || {
            let ev_p = Rc::clone(&ev_r);
            Box(
                Modifier::empty()
                    .fill_max_size()
                    .background(Color::from_rgb_u8(bg_rgb.0, bg_rgb.1, bg_rgb.2))
                    .pointer_input((), move |scope| {
                        let ev_p = Rc::clone(&ev_p);
                        async move {
                            scope
                                .await_pointer_event_scope(|a| async move {
                                    loop {
                                        match a.await_pointer_event().await.kind {
                                            PointerEventKind::Enter => {
                                                ev_p.borrow_mut().push("p:in")
                                            }
                                            PointerEventKind::Exit => {
                                                ev_p.borrow_mut().push("p:out")
                                            }
                                            _ => {}
                                        }
                                    }
                                })
                                .await;
                        }
                    }),
                BoxSpec::default(),
                || {},
            );

            let main_state = rememberWindowStateAt(360.0, 80.0, 260.0, 200.0);
            let main_vis = cranpose::rememberMutableStateOf(|| true);
            mv_vis_r.set(Some(main_vis));
            let main_size = main_state.size();
            let mv_c = Rc::clone(&mv_r);
            let rs_c = Rc::clone(&rs_r);
            let ev_w = Rc::clone(&ev_r);
            let pr_c = Rc::clone(&pr_r);
            let sp_c = Rc::clone(&sp_r);
            let vs_c = Rc::clone(&vs_r);
            let hs_c = Rc::clone(&hs_r);
            let cfg = WindowConfig::borderless_for_state("STMain", main_state)
                .with_transparent(true)
                .with_shadow(false)
                .with_resizable(true)
                .with_visible(main_vis.get())
                .on_moved(move |x, y| mv_c.set((x, y)))
                .on_resized(move |w, h| rs_c.set((w, h)));
            Column(
                Modifier::empty()
                    .window(cfg)
                    .size_points(main_size.width, main_size.height),
                ColumnSpec::default(),
                move || {
                    if LocalWindowState::current().is_some_and(WindowState::presented) {
                        pr_c.set(true);
                    }
                    let e0 = Rc::clone(&ev_w);
                    let e1 = Rc::clone(&ev_w);
                    let eh = Rc::clone(&ev_w);
                    let sp_in = Rc::clone(&sp_c);
                    Row(
                        Modifier::empty().fill_max_width().height(32.0),
                        RowSpec::default(),
                        move || {
                            // Leave local (0..16, 0..32) unpainted to verify transparent clear alpha.
                            Box(
                                Modifier::empty().size_points(16.0, 32.0),
                                BoxSpec::default(),
                                || {},
                            );
                            let e0 = Rc::clone(&e0);
                            let e1 = Rc::clone(&e1);
                            let eh = Rc::clone(&eh);
                            let sp_in = Rc::clone(&sp_in);
                            Box(
                                Modifier::empty()
                                    .weight(1.0)
                                    .height(32.0)
                                    .background(Color::from_rgb_u8(20, 30, 50))
                                    .window_drag_area(
                                        move || e0.borrow_mut().push("d:start"),
                                        move || e1.borrow_mut().push("d:end"),
                                    )
                                    .pointer_input((), move |scope| {
                                        let eh = Rc::clone(&eh);
                                        let sp_in = Rc::clone(&sp_in);
                                        async move {
                                            scope
                                                .await_pointer_event_scope(|a| async move {
                                                    loop {
                                                        let ev = a.await_pointer_event().await;
                                                        if let Some(sp) = ev.screen_position {
                                                            sp_in.set(Some(sp));
                                                        }
                                                        match ev.kind {
                                                            PointerEventKind::Enter => {
                                                                eh.borrow_mut().push("w:in");
                                                            }
                                                            PointerEventKind::Exit => {
                                                                eh.borrow_mut().push("w:out");
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                })
                                                .await;
                                        }
                                    }),
                                BoxSpec::default(),
                                || {},
                            );
                        },
                    );
                    let vs = rememberScrollState!(0.0);
                    let hs = rememberScrollState!(0.0);
                    vs_c.set(Some(vs));
                    hs_c.set(Some(hs));
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .background(Color::from_rgb_u8(20, 30, 50)),
                        BoxSpec::default(),
                        move || {
                            cranpose_ui::widgets::PopupHost(move || {
                                Row(
                                    Modifier::empty()
                                        .fill_max_size()
                                        .horizontal_scroll(hs, false),
                                    RowSpec::default(),
                                    move || {
                                        Column(
                                            Modifier::empty()
                                                .width(600.0)
                                                .fill_max_height()
                                                .vertical_scroll(vs, false),
                                            ColumnSpec::default(),
                                            || {
                                                Box(
                                                    Modifier::empty().size_points(600.0, 500.0),
                                                    BoxSpec::default(),
                                                    || {},
                                                );
                                            },
                                        );
                                    },
                                );
                            });
                        },
                    );
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .height(28.0)
                            .background(Color::from_rgb_u8(24, 36, 58))
                            .window_resize_area(WindowResizeDirection::SouthEast),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );

            let pane_detached = cranpose::rememberMutableStateOf(|| false);
            pd_r.set(Some(pane_detached));
            let pane_state = rememberWindowStateAt(740.0, 120.0, 140.0, 90.0);
            let mut pane_mod = Modifier::empty();
            if pane_detached.get() {
                pane_mod =
                    pane_mod.window(WindowConfig::borderless_for_state("STPane", pane_state));
            }
            let pc_c = Rc::clone(&pc_r);
            Box(
                pane_mod.size_points(140.0, 90.0),
                BoxSpec::default(),
                move || {
                    let c = cranpose::rememberMutableStateOf(|| 0i32);
                    pc_c.set(Some(c));
                },
            );

            let decor_open = cranpose::rememberMutableStateOf(|| true);
            if decor_open.get() {
                let decor_state = rememberWindowState(200.0, 120.0);
                ds_r.set(Some(decor_state));
                let cl_c = Rc::clone(&cl_r);
                let dcfg = WindowConfig::new_for_state("STDecor", decor_state).on_close_requested(
                    move || {
                        cl_c.set(true);
                        decor_open.set(false);
                    },
                );
                Box(
                    Modifier::empty()
                        .window(dcfg)
                        .size_points(200.0, 120.0)
                        .background(Color::from_rgb_u8(30, 44, 70)),
                    BoxSpec::default(),
                    || {},
                );
            }
        },
    );

    let t0 = cpu::now_nanos();
    let _ = host.tick_and_present(t0, hw_fb, true, false);
    let initial_count = host.window_count();
    let corner_rgb = hw_fb.shadow_rgb(364, 84);
    let decor_pos = decor_state_cell
        .get()
        .and_then(WindowState::position_non_reactive);

    // Move Primary -> STMain drag area, record screen_position, drag (+50, +40) to (410, 120).
    let _ = host.pointer_move(20.0, 20.0);
    let _ = host.pointer_move(400.0, 96.0);
    let sp_before = last_screen_pos.get();
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_move(450.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 16_000_000, hw_fb, false, false);
    let _ = host.pointer_move(460.0, 136.0);
    let sp_after = last_screen_pos.get();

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
    if let Some(cnt) = pane_cnt_cell.get() {
        cnt.set(42);
    }
    if let Some(det) = pane_det_cell.get() {
        det.set(true);
    }
    let _ = host.tick_and_present(t0 + 216_000_000, hw_fb, false, false);
    let tearoff_count = host.window_count();
    let tearoff_val = pane_cnt_cell.get().map_or(-1, |c| c.get_non_reactive());
    if let Some(det) = pane_det_cell.get() {
        det.set(false);
    }
    let _ = host.tick_and_present(t0 + 232_000_000, hw_fb, false, false);
    let redock_count = host.window_count();
    let redock_val = pane_cnt_cell.get().map_or(-1, |c| c.get_non_reactive());

    // Hiding the focused/hovered window evicts focus and hover; showing it restores active root.
    let _ = host.pointer_move(460.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 248_000_000, hw_fb, false, false);
    let focused_root = host.active_root();
    let focused_ok = focused_root != RootId::Primary && host.hovered_root() == focused_root;
    if let Some(vis) = main_vis_cell.get() {
        vis.set(false);
    }
    let _ = host.tick_and_present(t0 + 264_000_000, hw_fb, false, false);
    let hidden_evicted = host.active_root() != focused_root && host.hovered_root() != focused_root;
    if let Some(vis) = main_vis_cell.get() {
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

    let evs = events.borrow();
    let v_val = v_scroll.get().map_or(0.0, |s| s.value_non_reactive());
    let h_val = h_scroll.get().map_or(0.0, |s| s.value_non_reactive());
    let final_count = host.window_count();
    let alpha_ok = corner_rgb == bg_rgb;
    let screen_pos_ok =
        sp_before == Some(Point::new(400.0, 96.0)) && sp_after == Some(Point::new(460.0, 136.0));
    let tearoff_ok =
        tearoff_count == 3 && tearoff_val == 42 && redock_count == 2 && redock_val == 42;
    let vis_ok = focused_ok && hidden_evicted && shown_restored;
    let ok = initial_count == 2
        && final_count == 1
        && alpha_ok
        && presented_seen.get()
        && screen_pos_ok
        && decor_pos.is_some()
        && moved.get() == (410.0, 120.0)
        && resized.get() == (320.0, 250.0)
        && v_ok
        && v_val > 0.0
        && h_ok
        && h_val > 0.0
        && tearoff_ok
        && vis_ok
        && closed.get()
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
        bg_rgb,
        presented_seen.get(),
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
        moved.get(),
        resized.get(),
        v_ok,
        v_val,
        h_ok,
        h_val,
        closed.get(),
        *evs,
    );
}
