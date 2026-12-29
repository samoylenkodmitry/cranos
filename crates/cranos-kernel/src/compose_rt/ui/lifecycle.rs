use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::Ordering;

use cranos_runtime::cranscript::{COMPOSE_CONTROL_CONSTRUCTORS, ScriptProgram};
use cranos_runtime::generated_app::{AppRights, AppStateSnapshot};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::compose_needs_hydrate;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::lifecycle::ActionId;

use crate::compose_rt::host_core::LiveBackendMeta;
use crate::compose_rt::registry::{
    HAS_ACTIVE_ANIMS, MANAGER, NEEDS_RECOMPOSE, WINDOW_REV, sync_live_snapshot,
};
use crate::compose_rt::store::PersistentStore;

use super::docs::STARTER_SHOWCASE;

pub(super) type MetaCacheSlot = Rc<RefCell<Option<(u64, u64, Rc<LiveBackendMeta>)>>>;
pub(super) type PublishedActions = Option<Rc<Vec<(ActionId, String)>>>;
pub(super) type WindowEntry = (u64, u64, String, u64);

pub(super) struct ActiveAppSnapshot {
    pub(super) active_rev: u64,
    pub(super) state_gen: u64,
    pub(super) meta_rc: Rc<LiveBackendMeta>,
    pub(super) undo_ready: bool,
    pub(super) published_actions: PublishedActions,
}

pub(super) fn resolve_active_app(meta_cache: &MetaCacheSlot) -> ActiveAppSnapshot {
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
    ActiveAppSnapshot {
        active_rev: rev,
        state_gen: sgen,
        meta_rc: meta,
        undo_ready: undo,
        published_actions: actions,
    }
}

pub(super) fn hydrate_active_store(
    store: &Rc<RefCell<PersistentStore>>,
    active_name: &str,
    active_rev: u64,
    state_gen: u64,
) -> (Option<Arc<ScriptProgram>>, Option<String>, bool) {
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
            if let Some((app_id, rev_id, code, snap)) = mgr.registry.app(active_name).map(|app| {
                (
                    app.id,
                    app.current.id,
                    app.current.code.clone(),
                    app.live_state.clone(),
                )
            }) {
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
}

pub(super) fn collect_active_windows() -> Option<(StackOrSpillList<WindowEntry, 8>, u64)> {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    if mgr.registry.instances().is_empty() {
        mgr.window_states.clear();
        return None;
    }
    let mut list = StackOrSpillList::<WindowEntry, 8>::new();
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
    Some((list, mgr.state_gen))
}

pub(super) struct InstanceHydrateParams<'a> {
    pub(super) surface: u64,
    pub(super) run: u64,
    pub(super) title: &'a str,
    pub(super) rev_id: u64,
    pub(super) instance_gen: u64,
}

pub(super) struct HydratedInstance {
    pub(super) program: Option<Arc<ScriptProgram>>,
    pub(super) parse_err: Option<String>,
    pub(super) meta_box: Rc<LiveBackendMeta>,
}

pub(super) fn hydrate_instance_store(
    store: &Rc<RefCell<PersistentStore>>,
    meta_cache: &MetaCacheSlot,
    params: InstanceHydrateParams<'_>,
) -> HydratedInstance {
    let mut st = store.borrow_mut();
    let mut meta_slot = meta_cache.borrow_mut();
    let need_fetch = st.revision != params.rev_id
        || st.state_gen != params.instance_gen
        || meta_slot
            .as_ref()
            .is_none_or(|(r, g, _)| *r != params.rev_id || *g != params.instance_gen);
    if need_fetch {
        let fetched = {
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let found = mgr
                .registry
                .instances()
                .iter()
                .find(|inst| inst.status().run == Some(params.run))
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
            if st.revision != params.rev_id || st.state_gen != params.instance_gen {
                st.hydrate_from(
                    params.title,
                    params.rev_id,
                    params.instance_gen,
                    prog_res,
                    &snap,
                );
            }
            *meta_slot = Some((
                params.rev_id,
                params.instance_gen,
                Rc::new(LiveBackendMeta::new(
                    rights,
                    String::new(),
                    Some(params.run),
                    Some(params.surface),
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
                Some(params.run),
                Some(params.surface),
            ))
        });
    let running = st.advance_clock();
    if running {
        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
    }
    HydratedInstance {
        program: st.program.clone(),
        parse_err: st.last_error.clone(),
        meta_box: meta_rc,
    }
}

pub(super) fn close_instance_surface(instance: u64, surface: u64) {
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

pub(super) fn stop_instance_run(instance: u64) {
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
