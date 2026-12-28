use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::Ordering;

use cranpose::{prelude::*, rememberMutableStateOf, rememberWindowStateAt};

use crate::app_window::{AppWindow, first_place};
use crate::cranscript;
use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;
use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, ResourceBudget, ResourceLimits, exec_program_hosted,
};
use cranos_runtime::generated_app::{AppRights, AppStateSnapshot};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::compose_ink_is_dark;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    collect_unique_app_tabs_into, str_slice_differs,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    compose_needs_hydrate, compose_window_initial_x, write_compose_tab_tag_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::tasks::ActionCaller;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{Action as Click, ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{palette, radius, size, space, text};

use super::host_core::{ComposeHost, EvalPhase, HostBackend, LiveBackend, LiveBackendMeta};
use super::registry::{
    APP_DIR_PREFIX, APP_EXT, HAS_ACTIVE_ANIMS, MANAGER, NEEDS_RECOMPOSE, WINDOW_REV, bind_window,
    invoke_action_by_id, reset_app_state, select_app, sync_instance_snapshot, sync_live_snapshot,
    undo_app,
};
use super::store::{FrameArena, PersistentStore};

/// Renders the Cranpose Apps desktop window containing a switcher strip and live script tree.
#[composable]
pub fn ComposeAppsView(host_rev: u64) {
    let _ = host_rev;
    let store = remember(|| Rc::new(RefCell::new(PersistentStore::new()))).with(|r| Rc::clone(r));
    let frame_arena =
        remember(|| Rc::new(RefCell::new(FrameArena::default()))).with(|r| Rc::clone(r));
    let meta_cache = remember(|| Rc::new(RefCell::new(None::<(u64, u64, Rc<LiveBackendMeta>)>)))
        .with(|r| Rc::clone(r));
    let rev_state = rememberMutableStateOf(|| 0u64);
    let _rev_tick = rev_state.get();

    let (active_rev, state_gen, meta_rc, undo_ready, published_actions) = {
        let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let target = mgr.active_name.as_deref().unwrap_or("showcase");
        let (app_name, rev, undo) = match mgr.registry.app(target) {
            Some(app) => (
                app.name.as_str(),
                app.current.id.0,
                app.previous.is_some() && app.previous_state.is_some(),
            ),
            None => ("showcase", 1, false),
        };
        let sgen = mgr.state_gen;
        let mut cache = meta_cache.borrow_mut();
        let reuse = cache
            .as_ref()
            .filter(|(r, g, m)| *r == rev && *g == sgen && m.sync_name == app_name)
            .map(|(_, _, m)| Rc::clone(m));
        let meta = match reuse {
            Some(m) => m,
            None => {
                let rights = mgr
                    .registry
                    .app(target)
                    .map_or_else(AppRights::standard_ui, |app| app.rights.clone());
                let fresh = Rc::new(LiveBackendMeta::new(
                    rights,
                    String::from(app_name),
                    None,
                    None,
                ));
                *cache = Some((rev, sgen, Rc::clone(&fresh)));
                fresh
            }
        };
        let actions = if mgr.registry.actions().is_empty() {
            None
        } else {
            let mut list = Vec::with_capacity(mgr.registry.actions().len().min(8));
            for action in mgr.registry.actions().iter().take(8) {
                list.push((action.id, action.title.clone()));
            }
            Some(Rc::new(list))
        };
        (rev, sgen, meta, undo, actions)
    };
    let active_name = meta_rc.sync_name.as_str();

    let (program, parse_err, needs_hydrate) = {
        let mut st = store.borrow_mut();
        let switching_away = !st.bound_name.is_empty() && st.bound_name != active_name;
        if switching_away {
            let prev_name = st.bound_name.clone();
            let prev_snap = st.export_snapshot(1);
            drop(st);
            sync_live_snapshot(&prev_name, prev_snap);
            st = store.borrow_mut();
        }
        let hydrate = compose_needs_hydrate(
            &st.bound_name,
            active_name,
            st.revision,
            active_rev,
            st.state_gen,
            state_gen,
        );
        if hydrate {
            let (program_res, snap) = {
                let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                let mgr = &mut *mgr_guard;
                if let Some((app_id, rev_id, code, snap)) =
                    mgr.registry.app(active_name).map(|app| {
                        (
                            app.id,
                            app.current.id,
                            app.current.code.clone(),
                            app.live_state.clone(),
                        )
                    })
                {
                    let prog = mgr.program_cache.get_or_parse_revision(
                        app_id,
                        rev_id,
                        &code,
                        Some(COMPOSE_CONTROL_CONSTRUCTORS),
                    );
                    (prog, snap)
                } else {
                    let prog = mgr
                        .program_cache
                        .get_or_parse_staged(STARTER_SHOWCASE, Some(COMPOSE_CONTROL_CONSTRUCTORS));
                    (prog, AppStateSnapshot::new(1))
                }
            };
            st.hydrate_from(active_name, active_rev, state_gen, program_res, &snap);
        }
        let running = st.advance_clock();
        HAS_ACTIVE_ANIMS.store(running, Ordering::Release);
        (st.program.clone(), st.last_error.clone(), hydrate)
    };

    let tabs_cache = remember(|| {
        Rc::new(RefCell::new((
            Vec::<String>::new(),
            Rc::new(vec![String::from("showcase")]),
        )))
    })
    .with(|r| Rc::clone(r));
    let tabs = {
        let ram = cranscript::ram_list();
        let mut cache = tabs_cache.borrow_mut();
        let (ref mut scratch, ref mut published) = *cache;
        collect_unique_app_tabs_into(
            ram.iter().map(|(p, _)| p.as_str()),
            APP_DIR_PREFIX,
            APP_EXT,
            "showcase",
            scratch,
        );
        if str_slice_differs(published.as_slice(), scratch.as_slice()) {
            *published = Rc::new(scratch.clone());
        }
        Rc::clone(published)
    };
    let eval_budget = remember(|| Rc::new(ResourceBudget::new(ResourceLimits::hosted_frame())))
        .with(|r| Rc::clone(r));
    let top_err_cell = remember(|| Rc::new(RefCell::new(None::<String>))).with(|r| Rc::clone(r));
    let parse_err: Option<Rc<str>> = parse_err.map(Rc::<str>::from);

    Column(
        Modifier::empty().fill_max_size().padding(10.0),
        ColumnSpec {
            vertical_arrangement: LinearArrangement::SpacedBy(8.0),
            horizontal_alignment: HorizontalAlignment::Start,
        },
        move || {
            crate::tasks::TaskLauncher(crate::tasks::view_revision());
            crate::interactive::Launcher(crate::interactive::revision());
            if let Some(ref actions_rc) = published_actions {
                let actions_row = Rc::clone(actions_rc);
                Row(
                    Modifier::empty().fill_max_width(),
                    RowSpec {
                        horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                        vertical_alignment: VerticalAlignment::CenterVertically,
                    },
                    move || {
                        for (action_id, action_title) in actions_row.iter() {
                            let id = *action_id;
                            let mut tag = String::with_capacity(28);
                            write_prefixed_u64_into(&mut tag, "compose:action:", id.0);
                            PushButton(
                                tag,
                                action_title.clone(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    let _ = invoke_action_by_id(id, ActionCaller::Launcher, None);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                },
                            );
                        }
                    },
                );
            }
            let tabs_row = Rc::clone(&tabs);
            let meta_row = Rc::clone(&meta_rc);
            let store_reset = Rc::clone(&store);
            let meta_for_undo = Rc::clone(&meta_rc);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec {
                    horizontal_arrangement: LinearArrangement::SpaceBetween,
                    vertical_alignment: VerticalAlignment::CenterVertically,
                },
                move || {
                    let t2 = Rc::clone(&tabs_row);
                    let m2 = Rc::clone(&meta_row);
                    Row(
                        Modifier::empty(),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            for app_name in t2.iter().take(10) {
                                let is_cur = app_name.as_str() == m2.sync_name.as_str();
                                let target = app_name.clone();
                                let mut tag = String::with_capacity(12 + app_name.len());
                                write_compose_tab_tag_into(&mut tag, app_name);
                                ToggleButton(tag, app_name.clone(), is_cur, move || {
                                    let _ = select_app(&target);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                });
                            }
                        },
                    );
                    let sr = Rc::clone(&store_reset);
                    let u_meta = Rc::clone(&meta_for_undo);
                    Row(
                        Modifier::empty(),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            if undo_ready {
                                let target = Rc::clone(&u_meta);
                                PushButton(
                                    "compose:undo".into(),
                                    "Undo".into(),
                                    ButtonKind::Normal,
                                    true,
                                    move || {
                                        let _ = undo_app(&target.sync_name);
                                        rev_state.set(rev_state.get().wrapping_add(1));
                                    },
                                );
                            }
                            let sr = Rc::clone(&sr);
                            let reset_meta = Rc::clone(&u_meta);
                            PushButton(
                                "compose:reset".into(),
                                "Reset State".into(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    sr.borrow_mut().revision = 0;
                                    reset_app_state(&reset_meta.sync_name);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                },
                            );
                        },
                    );
                },
            );

            let prog_box = program.clone();
            let store_box = Rc::clone(&store);
            let arena_box = Rc::clone(&frame_arena);
            let budget_box = Rc::clone(&eval_budget);
            let err_box = Rc::clone(&top_err_cell);
            let perr_box = parse_err.clone();
            let meta_box = Rc::clone(&meta_rc);
            Box(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(palette().content)
                    .rounded_corners(radius::ROW),
                BoxSpec {
                    content_alignment: Alignment::BOTTOM_CENTER,
                    propagate_min_constraints: false,
                },
                move || {
                    arena_box.borrow_mut().reset_for_frame(Size::ZERO);
                    let arena = Rc::clone(&arena_box);
                    let runtime_err = if let Some(ref prog) = prog_box {
                        budget_box.reset();
                        let budget = Rc::clone(&budget_box);
                        let prog_c = Arc::clone(prog);
                        let store_c = Rc::clone(&store_box);
                        let arena_c = Rc::clone(&arena);
                        let meta_c = Rc::clone(&meta_box);
                        let tec = Rc::clone(&err_box);
                        *tec.borrow_mut() = None;
                        cranpose::key((active_rev, state_gen), move || {
                            let mut host = ComposeHost {
                                backend: HostBackend::Live(LiveBackend {
                                    store: Rc::clone(&store_c),
                                    rev_state,
                                    meta: Rc::clone(&meta_c),
                                }),
                                arena: Rc::clone(&arena_c),
                                budget: Rc::clone(&budget),
                                phase: EvalPhase::Compose,
                            };
                            let err =
                                exec_program_hosted(&prog_c, Rc::clone(&budget), &mut host).err();
                            *tec.borrow_mut() = err;
                        });
                        if !needs_hydrate
                            && let Some(snap) = store_box.borrow_mut().export_snapshot_if_dirty(1)
                        {
                            sync_live_snapshot(&meta_box.sync_name, snap);
                        }
                        let top_err = err_box.borrow_mut().take();
                        let nested_err = arena.borrow_mut().first_error.take();
                        top_err.or(nested_err)
                    } else {
                        None
                    };

                    if let Some(err) = perr_box
                        .clone()
                        .or_else(|| runtime_err.map(Rc::<str>::from))
                    {
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .background(palette().panel)
                                .rounded_corners(radius::ROW)
                                .border(
                                    1.0,
                                    palette().red,
                                    RoundedCornerShape::uniform(radius::ROW),
                                )
                                .padding(space::M),
                            BoxSpec::default(),
                            move || {
                                let mut msg = String::with_capacity(20 + err.len());
                                write_prefixed_str_into("The program failed: ", &err, &mut msg);
                                Text(msg, Modifier::empty(), text(palette().red, size::BODY));
                            },
                        );
                    }
                },
            );
        },
    );
}

fn close_instance_surface(instance: u64, surface: u64) {
    {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let _ = mgr.registry.close_surface(
            cranos_runtime::lifecycle::InstanceId(instance),
            cranos_runtime::lifecycle::SurfaceId(surface),
        );
    }
    #[cfg(feature = "wgpu-custom")]
    {
        let _ = crate::wgpu_custom::revoke_surface_shaders(surface);
    }
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

fn stop_instance_run(instance: u64) {
    let closed_surface = {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let surf = mgr
            .registry
            .instances()
            .iter()
            .find(|inst| inst.status().run == Some(instance))
            .and_then(|inst| inst.status().surface);
        let _ = mgr
            .registry
            .stop_instance(cranos_runtime::lifecycle::InstanceId(instance));
        surf
    };
    #[cfg(feature = "wgpu-custom")]
    if let Some(surface) = closed_surface {
        let _ = crate::wgpu_custom::revoke_surface_shaders(surface);
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = closed_surface;
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

/// Renders independent spawned generated-app windows keyed strictly by immutable
/// `(InstanceId, SurfaceId)` so multiple instances with identical titles never collide.
#[composable]
pub fn ComposeWindows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let (views, mgr_state_gen) = {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        if mgr.registry.instances().is_empty() {
            mgr.window_states.clear();
            return;
        }
        let mut list = StackOrSpillList::<_, 8>::new();
        let mut active_surfaces = [0u64; 8];
        let mut active_len = 0usize;
        let mut active_spill = Vec::new();
        for inst in mgr.registry.instances() {
            let Some(surface) = inst.status().surface else {
                continue;
            };
            let Some(run) = inst.status().run else {
                continue;
            };
            if active_len < active_surfaces.len() {
                active_surfaces[active_len] = surface;
                active_len += 1;
            } else {
                active_spill.push(surface);
            }
            list.push((surface, run, inst.title.clone(), inst.current_revision.id.0));
        }
        mgr.window_states
            .retain(|(s, _)| active_surfaces[..active_len].contains(s) || active_spill.contains(s));
        (list, mgr.state_gen)
    };
    for (surface, run, title, rev_id) in views {
        let instance_gen = run.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mgr_state_gen;
        cranpose::key(0x434D_5053_0000_0000u64 ^ surface, move || {
            let place = first_place(compose_window_initial_x(surface), 460.0, 320.0);
            let win_state = rememberWindowStateAt(place.x, place.y, 460.0, 320.0);
            bind_window(surface, win_state);
            let store =
                remember(|| Rc::new(RefCell::new(PersistentStore::new()))).with(|r| Rc::clone(r));
            let frame_arena =
                remember(|| Rc::new(RefCell::new(FrameArena::default()))).with(|r| Rc::clone(r));
            let meta_cache =
                remember(|| Rc::new(RefCell::new(None::<(u64, u64, Rc<LiveBackendMeta>)>)))
                    .with(|r| Rc::clone(r));
            let eval_budget =
                remember(|| Rc::new(ResourceBudget::new(ResourceLimits::hosted_frame())))
                    .with(|r| Rc::clone(r));
            let rev_tick = rememberMutableStateOf(|| 0u64);
            let _t = rev_tick.get();
            let ((program, parse_err), meta_box) = {
                let mut st = store.borrow_mut();
                let mut meta_slot = meta_cache.borrow_mut();
                let need_fetch = st.revision != rev_id
                    || st.state_gen != instance_gen
                    || meta_slot
                        .as_ref()
                        .is_none_or(|(r, g, _)| *r != rev_id || *g != instance_gen);
                if need_fetch {
                    let fetched = {
                        let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                        let mgr = &mut *mgr_guard;
                        let found = mgr
                            .registry
                            .instances()
                            .iter()
                            .find(|inst| inst.status().run == Some(run))
                            .map(|inst| {
                                (
                                    inst.app_id,
                                    inst.current_revision.id,
                                    inst.current_revision.code.clone(),
                                    inst.state.clone(),
                                    inst.rights.clone(),
                                )
                            });
                        found.map(|(app_id, revision, code, snap, rights)| {
                            let prog = mgr.program_cache.get_or_parse_revision(
                                app_id,
                                revision,
                                &code,
                                Some(COMPOSE_CONTROL_CONSTRUCTORS),
                            );
                            (prog, snap, rights)
                        })
                    };
                    if let Some((prog_res, snap, rights)) = fetched {
                        if st.revision != rev_id || st.state_gen != instance_gen {
                            st.hydrate_from(&title, rev_id, instance_gen, prog_res, &snap);
                        }
                        *meta_slot = Some((
                            rev_id,
                            instance_gen,
                            Rc::new(LiveBackendMeta::new(
                                rights,
                                String::new(),
                                Some(run),
                                Some(surface),
                            )),
                        ));
                    }
                }
                let meta_rc = meta_slot
                    .as_ref()
                    .map(|(_, _, m)| Rc::clone(m))
                    .unwrap_or_else(|| {
                        Rc::new(LiveBackendMeta::new(
                            AppRights::standard_ui(),
                            String::new(),
                            Some(run),
                            Some(surface),
                        ))
                    });
                let running = st.advance_clock();
                if running {
                    HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                }
                ((st.program.clone(), st.last_error.clone()), meta_rc)
            };
            let mut win_id = String::with_capacity(28);
            write_prefixed_u64_into(&mut win_id, "compose:", surface);
            let mut detail = String::with_capacity(28);
            write_prefixed_u64_into(&mut detail, "Instance ", run);
            let window = AppWindow {
                id: win_id,
                title,
                detail,
                state: win_state,
                active: front == Some(win_state),
                limits: None,
                on_close: Click::new(move || close_instance_surface(run, surface)),
                on_resized: Rc::new(|_, _| {}),
                inset: 80.0,
            };
            let prog_box = program;
            let store_box = Rc::clone(&store);
            let arena_box = Rc::clone(&frame_arena);
            let perr_box = parse_err;
            AppWindow(
                window,
                Modifier::empty(),
                move || {
                    let mut stop_tag = String::with_capacity(32);
                    write_prefixed_u64_into(&mut stop_tag, "compose:stop:", surface);
                    PushButton(
                        stop_tag,
                        "Stop".into(),
                        ButtonKind::Normal,
                        true,
                        move || stop_instance_run(run),
                    );
                },
                move || {
                    arena_box.borrow_mut().reset_for_frame(Size::ZERO);
                    let arena = Rc::clone(&arena_box);
                    let runtime_err = if let Some(ref prog) = prog_box {
                        eval_budget.reset();
                        let budget = Rc::clone(&eval_budget);
                        let mut host = ComposeHost {
                            backend: HostBackend::Live(LiveBackend {
                                store: Rc::clone(&store_box),
                                rev_state: rev_tick,
                                meta: Rc::clone(&meta_box),
                            }),
                            arena: Rc::clone(&arena),
                            budget: Rc::clone(&budget),
                            phase: EvalPhase::Compose,
                        };
                        let top = exec_program_hosted(prog, Rc::clone(&budget), &mut host).err();
                        if let Some(snap) = store_box.borrow_mut().export_snapshot_if_dirty(1) {
                            sync_instance_snapshot(run, snap);
                        }
                        top.or_else(|| arena.borrow_mut().first_error.take())
                    } else {
                        None
                    };
                    if let Some(err) = perr_box.clone().or(runtime_err) {
                        let mut msg = String::with_capacity(20 + err.len());
                        write_prefixed_str_into("The program failed: ", &err, &mut msg);
                        Text(msg, Modifier::empty(), text(palette().red, size::BODY));
                    }
                },
            );
        });
    }
}

pub(super) fn ink_on(fill: Color) -> Color {
    if compose_ink_is_dark(fill.0, fill.1, fill.2) {
        Color::BLACK
    } else {
        Color::WHITE
    }
}

pub(super) const STARTER_SHOWCASE: &str = r##"
fn App() {
    let count = remember(|| mutable_state(3));
    let level = remember(|| mutable_state(0.68));
    let active = remember(|| mutable_state(true));
    let show_grid = remember(|| mutable_state(true));
    let pulse = remember(|| animatable(1.0));
    let scroll = remember_scroll_state();

    launched_effect(count.get(), || {
        pulse.snap_to(1.09);
        pulse.animate_to(1.0, spring(0.55, 360.0));
    });

    let hero_accent = animate_color(
        if active.get() { Color.hex("#38bdf8") } else { Color.hex("#a78bfa") },
        tween(280, "fast_out_slow_in"),
    );
    let smooth_level = animate_float(level.get(), spring(0.75, 280.0));

    Column(
        Modifier.fill_max_size().vertical_scroll(scroll).padding(6),
        Arrangement.spaced_by(12),
        || {
            Box(
                Modifier
                    .fill_max_width()
                    .background_brush(Brush.linear([Color.hex("#0f172a"), Color.hex("#1e3a5f"), hero_accent.alpha(0.45)]), 14)
                    .rounded_corners(14)
                    .border(1.2, hero_accent.alpha(0.75), 14)
                    .padding(16),
                || {
                    Row(Modifier.fill_max_width(), Arrangement.space_between, Alignment.center_vertically, || {
                        Column(Arrangement.spaced_by(4), || {
                            Text("A Program in One Script", TextStyle(19, Color.white, 700));
                            Text("Change it with the AI model or in Code Studio", TextStyle(12.5, Color.white.alpha(0.8)));
                        });
                        Box(
                            Modifier
                                .graphics_layer(pulse.value(), pulse.value(), 0, 0, 0, 1, 6)
                                .background(hero_accent.alpha(0.22))
                                .rounded_corners(10)
                                .border(1, hero_accent, 10)
                                .padding_xy(14, 8),
                            || {
                                Text("Count " + count.get(), TextStyle(15, Color.white, 700));
                            },
                        );
                    });
                },
            );

            Row(Modifier.fill_max_width(), Arrangement.spaced_by(10), || {
                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Buttons and Switches", TextStyle(14, Color.label, 700));
                        Row(Arrangement.spaced_by(8), || {
                            Button("-1", Color.hex("#334155"), || { count.set(count.get() - 1); });
                            Button("+1", Color.hex("#2563eb"), || { count.set(count.get() + 1); });
                            Button("Burst", Color.hex("#0d9488"), || {
                                pulse.snap_to(1.16);
                                pulse.animate_to(1.0, spring(0.42, 420.0));
                            });
                        });
                        Row(Arrangement.spaced_by(12), Alignment.center_vertically, || {
                            Switch(active.get(), |v| { active.set(v); }, hero_accent);
                            Text(if active.get() { "Cyan" } else { "Violet" }, TextStyle(12.5, Color.label));
                        });
                        Checkbox(show_grid.get(), |v| { show_grid.set(v); }, "Lines behind the bars", hero_accent);
                    });
                });

                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Level: " + int(smooth_level * 100) + "%", TextStyle(14, Color.label, 700));
                        Slider(level.get(), |v| { level.set(v); }, 0.0, 1.0, 260.0, hero_accent);
                        ProgressBar(smooth_level, hero_accent, Color.control, 12);
                        Text("Click the slider to set the height of the bars.", TextStyle(11.5, Color.secondary));
                    });
                });
            });

            Card(Modifier.fill_max_width(), Color.card, Color.line, 12, || {
                Column(Arrangement.spaced_by(8), || {
                    Text("Drawing", TextStyle(14, Color.label, 700));
                    let lv = smooth_level;
                    let cnt = count.get();
                    let grid = show_grid.get();
                    Canvas(Modifier.fill_max_width().height(130), |c| {
                        let w = c.width();
                        let h = c.height();
                        c.round_rect(0, 0, w, h, 8, Color.control);
                        if grid {
                            for g in 1..4 {
                                let gy = h * g / 4.0;
                                c.line(8, gy, w - 8, gy, 1, Color.rgba(148, 163, 184, 0.16));
                            }
                        }
                        let bars = 18;
                        let step = (w - 24) / bars;
                        for i in 0..bars {
                            let phase = i * 0.45 + cnt * 0.6;
                            let amp = (0.25 + 0.72 * lv) * (0.5 + 0.5 * sin(phase));
                            let bh = (h - 24) * amp;
                            let bx = 12 + i * step + 2;
                            let bw = step - 5;
                            let col = Color.lerp(Color.hex("#38bdf8"), Color.hex("#a78bfa"), i / 17.0);
                            c.round_rect(bx, h - 12 - bh, bw, bh, 4, col);
                        }
                    });
                });
            });
        },
    );
}
"##;

pub(super) const API_DOCS: &str = r##"Use task_value("name","peak") or task_value("name","latest") to read a task (number or null).
Cranpose Live Compose Runtime (`compose_app` tool, files in `/ram/apps/<name>.cp.cs`):
Define `fn App() { ... }` using Jetpack-Compose-style declarative CranScript (supports `.` method chaining, `|| { ... }` / `|x| expr` closures, and `if cond { a } else { b }` expressions).

State & Lifecycle (keys are optional; positional Compose slot keys are assigned automatically):
- remember(|| init) / remember("key", || init)
- mutable_state(init) -> `.get()`, `.set(val)`, `.value`
- state_get("key", default?) / state_set("key", value)  // shared between generated actions and thin views
- timer_every(interval_ms, "handler", arg?)           // run-scoped periodic action timer
- derived_state(|| expr)
- launched_effect(dep, || { ... }) / launched_effect("key", dep, || { ... })
- remember_scroll_state() / remember_scroll_state("key") -> `.value()`, `.scroll_to(px)`
- remember_text_state(initial) / remember_text_state("key", initial) -> `.text()`, `.set(str)`
- key(id, || { ... }), frame_time_secs()

Animations (real damped springs & cubic-bezier tweens at ~60 Hz):
- spring(damping_ratio, stiffness)  // defaults: 0.75, 400.0
- tween(duration_ms, easing)        // easing: "linear", "ease", "ease_in", "ease_out", "ease_in_out", "fast_out_slow_in"
- animate_float(target, spec?) / animate_float("key", target, spec?)
- animate_color(color, spec?) / animate_color("key", color, spec?)
- animatable(initial) -> `.value()`, `.target()`, `.is_running()`, `.snap_to(v)`, `.animate_to(target, spec?)`

Modifier (`Modifier` or `Modifier()`, chainable):
- fill_max_size(), fill_max_size_fraction(f), fill_max_width(), fill_max_width_fraction(f), fill_max_height(), fill_max_height_fraction(f)
- size(s) / size(w, h), size_points(w, h), width(w), height(h), required_size(w, h), required_width(w), required_height(w), width_in(min, max), height_in(min, max)
- weight(w), weight_fill(w, fill)
- padding(all) / padding(h, v) / padding(l, t, r, b), padding_xy(h, v), padding_symmetric(h, v), padding_horizontal(h), padding_vertical(v), padding_each(l, t, r, b)
- offset(x, y), clip_to_bounds(), z_index(z), shadow(elevation)
- background(color_or_brush), background_brush(brush, radius?), rounded_corners(r), rounded_corner_shape(tl, tr, br, bl), border(width, color_or_brush, radius?)
- alpha(a), scale(s), scale_xy(sx, sy), rotate(deg), graphics_layer(sx, sy, rot_z, tx, ty, alpha, shadow?)
- clickable(|| { ... }), clickable_xy(|x, y| { ... }), clickable_on_press(|| { ... })
- vertical_scroll(scroll), horizontal_scroll(scroll)
- draw_behind(|c| { ... }), draw_with_content(|c| { ... })

Colors, Brushes, Layout, TextStyle:
- Color.rgb(r,g,b), Color.rgba(r,g,b,a), Color.hex("#rrggbb"|"#rrggbbaa"), Color.hsv(h,s,v,a?), Color.lerp(a,b,t), c.alpha(a)
- Color.white, black, transparent, red, green, blue, cyan, amber, violet, rose, emerald, slate
- Color.label, secondary, card, line, control, accent follow Light and Dark. The window has the background of the desktop look, so use Color.label for text
- Brush.solid(c), Brush.linear([c..]), Brush.linear_range([c..], x0, y0, x1, y1), Brush.vertical([c..]), Brush.horizontal([c..]), Brush.radial([c..], cx, cy, r), Brush.sweep([c..], cx, cy)
- Arrangement.start, end, center, space_between, space_around, space_evenly, spaced_by(dp)
- Alignment.top_start, top_center, top_end, center_start, center, center_end, bottom_start, bottom_center, bottom_end, start, center_horizontally, end, top, center_vertically, bottom
- TextStyle(size_sp, color, weight?)

Composables:
- Column(modifier?, arrangement?, alignment?, || { ... })
- Row(modifier?, arrangement?, alignment?, || { ... })
- Box(modifier?, alignment?, || { ... })
- Card / Surface(modifier?, bg_color?, border_color?, radius?, || { ... })
- Spacer(modifier_or_dp), Divider(modifier?, color?, thickness?)
- Text(str, modifier?, style_or_color?, size?)
- Button("label", modifier?, bg_color?, radius?, || on_click) or Button(modifier, || on_click, || content)
- TextField(text_state, modifier?, style?)
- ProgressBar(progress_0_to_1, modifier?, accent?, track?, height?)
- Slider(value, |v| { ... }, modifier?, min?, max?, width?, accent?)
- Switch(checked, |b| { ... }, modifier?, accent?)
- Checkbox(checked, |b| { ... }, "label"?, modifier?, accent?)
- Canvas(modifier, |c| { ... })  // c.width(), c.height(), rect(x,y,w,h,paint), round_rect(x,y,w,h,r,paint), stroke_rect(x,y,w,h,w,paint), stroke_round_rect(x,y,w,h,r,w,paint), circle(cx,cy,r,paint), stroke_circle(cx,cy,r,w,paint), line(x0,y0,x1,y1,w,paint), draw_content()
- LazyColumn(count, modifier?, spacing?, |i| { ... })
"##;
