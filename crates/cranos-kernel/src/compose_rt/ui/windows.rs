use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranpose::{prelude::*, rememberMutableStateOf, rememberWindowStateAt};

use crate::app_window::{AppWindow, first_place};
use crate::compose_rt::host_core::{
    ComposeHost, EvalPhase, HostBackend, LiveBackend, LiveBackendMeta,
};
use crate::compose_rt::registry::{bind_window, sync_instance_snapshot};
use crate::compose_rt::store::{FrameArena, PersistentStore};
use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;
use cranos_runtime::cranscript::{ResourceBudget, ResourceLimits, exec_program_hosted};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::compose_window_initial_x;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{Action as Click, ButtonKind, PushButton};
use cranos_shell::theme::{palette, size, text};

use super::lifecycle::{
    HydratedInstance, InstanceHydrateParams, close_instance_surface, collect_active_windows,
    hydrate_instance_store, stop_instance_run,
};

/// Renders independent spawned generated-app windows keyed strictly by immutable
/// `(InstanceId, SurfaceId)` so multiple instances with identical titles never collide.
#[composable]
pub fn ComposeWindows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let Some((views, mgr_state_gen)) = collect_active_windows() else {
        return;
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
            let HydratedInstance {
                program,
                parse_err,
                meta_box,
            } = hydrate_instance_store(
                &store,
                &meta_cache,
                InstanceHydrateParams {
                    surface,
                    run,
                    title: &title,
                    rev_id,
                    instance_gen,
                },
            );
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
