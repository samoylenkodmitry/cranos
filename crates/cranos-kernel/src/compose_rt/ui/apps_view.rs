use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::{prelude::*, rememberMutableStateOf};

use crate::compose_rt::host_core::{
    ComposeHost, EvalPhase, HostBackend, LiveBackend, LiveBackendMeta,
};
use crate::compose_rt::registry::{
    APP_DIR_PREFIX, APP_EXT, invoke_action_by_id, reset_app_state, select_app, sync_live_snapshot,
    undo_app,
};
use crate::compose_rt::store::{FrameArena, PersistentStore};
use crate::cranscript;
use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;
use cranos_runtime::cranscript::{ResourceBudget, ResourceLimits, exec_program_hosted};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    collect_unique_app_tabs_into, str_slice_differs,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::write_compose_tab_tag_into;
use cranos_runtime::tasks::ActionCaller;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{palette, radius, size, space, text};

use super::lifecycle::{ActiveAppSnapshot, hydrate_active_store, resolve_active_app};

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

    let ActiveAppSnapshot {
        active_rev,
        state_gen,
        meta_rc,
        undo_ready,
        published_actions,
    } = resolve_active_app(&meta_cache);
    let active_name = meta_rc.sync_name.as_str();

    let (program, parse_err, needs_hydrate) =
        hydrate_active_store(&store, active_name, active_rev, state_gen);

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
