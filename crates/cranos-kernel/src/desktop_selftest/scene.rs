use alloc::rc::Rc;

use cranpose::{
    LocalWindowState, WindowConfig, WindowModifierExt, WindowResizeDirection, WindowState,
    prelude::*, rememberScrollState, rememberWindowState, rememberWindowStateAt,
};

use super::probes::{BG_RGB, SelftestProbes};
use crate::cranpose_host::CranposeHost;
use crate::fb;

pub(super) fn build_selftest_host(
    hw_fb: &fb::Framebuffer,
    probes: Rc<SelftestProbes>,
) -> CranposeHost {
    CranposeHost::new(
        hw_fb.width,
        hw_fb.height,
        1.0,
        SystemTheme::Dark,
        &[],
        move || {
            let p_bg = Rc::clone(&probes);
            Box(
                Modifier::empty()
                    .fill_max_size()
                    .background(Color::from_rgb_u8(BG_RGB.0, BG_RGB.1, BG_RGB.2))
                    .pointer_input((), move |scope| {
                        let p_bg = Rc::clone(&p_bg);
                        async move {
                            scope
                                .await_pointer_event_scope(|a| async move {
                                    loop {
                                        match a.await_pointer_event().await.kind {
                                            PointerEventKind::Enter => {
                                                p_bg.events.borrow_mut().push("p:in")
                                            }
                                            PointerEventKind::Exit => {
                                                p_bg.events.borrow_mut().push("p:out")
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
            probes.main_vis.set(Some(main_vis));
            let main_size = main_state.size();
            let p_mv = Rc::clone(&probes);
            let p_rs = Rc::clone(&probes);
            let p_main = Rc::clone(&probes);
            let cfg = WindowConfig::borderless_for_state("STMain", main_state)
                .with_transparent(true)
                .with_shadow(false)
                .with_resizable(true)
                .with_visible(main_vis.get())
                .on_moved(move |x, y| p_mv.moved.set((x, y)))
                .on_resized(move |w, h| p_rs.resized.set((w, h)));
            Column(
                Modifier::empty()
                    .window(cfg)
                    .size_points(main_size.width, main_size.height),
                ColumnSpec::default(),
                move || {
                    if LocalWindowState::current().is_some_and(WindowState::presented) {
                        p_main.presented_seen.set(true);
                    }
                    let p_bar = Rc::clone(&p_main);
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
                            let p_d0 = Rc::clone(&p_bar);
                            let p_d1 = Rc::clone(&p_bar);
                            let p_ptr = Rc::clone(&p_bar);
                            Box(
                                Modifier::empty()
                                    .weight(1.0)
                                    .height(32.0)
                                    .background(Color::from_rgb_u8(20, 30, 50))
                                    .window_drag_area(
                                        move || p_d0.events.borrow_mut().push("d:start"),
                                        move || p_d1.events.borrow_mut().push("d:end"),
                                    )
                                    .pointer_input((), move |scope| {
                                        let p_ptr = Rc::clone(&p_ptr);
                                        async move {
                                            scope
                                                .await_pointer_event_scope(|a| async move {
                                                    loop {
                                                        let ev = a.await_pointer_event().await;
                                                        if let Some(sp) = ev.screen_position {
                                                            p_ptr.last_screen_pos.set(Some(sp));
                                                        }
                                                        match ev.kind {
                                                            PointerEventKind::Enter => {
                                                                p_ptr
                                                                    .events
                                                                    .borrow_mut()
                                                                    .push("w:in");
                                                            }
                                                            PointerEventKind::Exit => {
                                                                p_ptr
                                                                    .events
                                                                    .borrow_mut()
                                                                    .push("w:out");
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
                    p_main.v_scroll.set(Some(vs));
                    p_main.h_scroll.set(Some(hs));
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
            probes.pane_det.set(Some(pane_detached));
            let pane_state = rememberWindowStateAt(740.0, 120.0, 140.0, 90.0);
            let mut pane_mod = Modifier::empty();
            if pane_detached.get() {
                pane_mod =
                    pane_mod.window(WindowConfig::borderless_for_state("STPane", pane_state));
            }
            let p_pane = Rc::clone(&probes);
            Box(
                pane_mod.size_points(140.0, 90.0),
                BoxSpec::default(),
                move || {
                    let c = cranpose::rememberMutableStateOf(|| 0i32);
                    p_pane.pane_cnt.set(Some(c));
                },
            );

            let decor_open = cranpose::rememberMutableStateOf(|| true);
            if decor_open.get() {
                let decor_state = rememberWindowState(200.0, 120.0);
                probes.decor_state.set(Some(decor_state));
                let p_cl = Rc::clone(&probes);
                let dcfg = WindowConfig::new_for_state("STDecor", decor_state).on_close_requested(
                    move || {
                        p_cl.closed.set(true);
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
    )
}
