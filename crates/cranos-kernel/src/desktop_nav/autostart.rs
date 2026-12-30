use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::kernel_lib_spine_hotpath::join3;

use crate::cranpose_host::CranposeHost;
use crate::ui::UiAction;
use crate::{
    cpu, desktop, gpu_bridge, kprintln, live_window, net, session_end, storage_bridge, store_key,
    svm, svm_uefi, system_config, tools, ui, vm_snapshot_store,
};

use super::windows::{open_builtin_window, raise_builtin_window, refresh_app_open_state};

pub(crate) struct BootAutostart {
    pub(crate) pending: Vec<cranos_runtime::system_config::BootApp>,
    pub(crate) scratch: Vec<cranos_runtime::system_config::BootApp>,
    pub(crate) net_deadline_ns: Option<u64>,
    pub(crate) prewarmed_gpu: bool,
    pub(crate) prepare_linux: bool,
}

impl BootAutostart {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            pending: if enabled {
                system_config::boot_apps()
            } else {
                Vec::new()
            },
            scratch: Vec::new(),
            net_deadline_ns: None,
            prewarmed_gpu: false,
            prepare_linux: enabled,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        self.prepare_linux && self.pending.is_empty()
    }

    pub(crate) fn has_pending_gpu_app(&self) -> bool {
        !self.pending.is_empty()
    }

    pub(crate) fn poll(
        &mut self,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        ui: &mut CranposeHost,
    ) -> bool {
        // The first launch of any app can use the same guest, even after a power-off.
        // Check again after installation when the catalog was empty at startup.
        if self.prepare_linux {
            storage_bridge::start_early();
            svm::linux_base::poll();
            svm_uefi::windows_base::poll();
        }
        if self.pending.is_empty() {
            return false;
        }
        let now = cpu::now_nanos();
        let deadline = *self
            .net_deadline_ns
            .get_or_insert(now.saturating_add(20_000_000_000));
        let catalog = live_window::catalog();
        if !self.prewarmed_gpu && !net::is_airgap() {
            let needs_venus = self.pending.iter().any(|app| {
                matches!(app, cranos_runtime::system_config::BootApp::Container(key)
                if catalog.iter().any(|e| {
                    cranos_runtime::system_config::container_key(e) == *key
                        && e.render == Some(cranos_runtime::render::Backend::Venus)
                }))
            });
            if needs_venus {
                self.prewarmed_gpu = true;
                gpu_bridge::prewarm_service_if_idle();
            }
        }
        self.scratch.clear();
        core::mem::swap(&mut self.pending, &mut self.scratch);
        let mut triggered_render = false;
        // The saved memory of a program needs the password first. A container without one starts behind the lock.
        let locked = store_key::state() == store_key::State::Locked;
        let waits = |app: &cranos_runtime::system_config::BootApp| match app {
            cranos_runtime::system_config::BootApp::Builtin(_) => false,
            cranos_runtime::system_config::BootApp::App(_) => true,
            cranos_runtime::system_config::BootApp::Container(key) => {
                let mut own = catalog
                    .iter()
                    .filter(|e| cranos_runtime::system_config::container_key(e) == *key);
                own.any(|entry| {
                    entry.keep_memory
                        && vm_snapshot_store::may_have_slot(&session_end::memory_name(entry))
                })
            }
        };
        for app in self.scratch.drain(..) {
            if locked && waits(&app) {
                self.pending.push(app);
                continue;
            }
            match app {
                cranos_runtime::system_config::BootApp::Builtin(b) => {
                    let Some(id) = desktop::AppId::from_builtin_boot_app(b) else {
                        shared.borrow_mut().actions.push(UiAction::OpenAppInstaller);
                        continue;
                    };
                    refresh_app_open_state(shared, id);
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(id);
                        s.notify();
                    }
                    let _ = raise_builtin_window(ui, id);
                    kprintln!(
                        "[autostart] Opened built-in app {} at {}ms",
                        b.id(),
                        now / 1_000_000
                    );
                    triggered_render = true;
                }
                cranos_runtime::system_config::BootApp::Container(key) => {
                    let Some(index) = catalog
                        .iter()
                        .position(|e| cranos_runtime::system_config::container_key(e) == key)
                    else {
                        kprintln!(
                            "[autostart] Container '{}' not found in LINUX.CFG; skipping",
                            key
                        );
                        continue;
                    };
                    if live_window::is_app_running(index) {
                        continue;
                    }
                    let entry = &catalog[index];
                    if entry.web || entry.vr_grant.is_some() {
                        if net::is_airgap() {
                            let msg = join3("Autostart '", &entry.label, "' skipped: air-gap mode");
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                        if !net::guest::can_open(entry.web, entry.vr_grant) {
                            if now < deadline {
                                self.pending
                                    .push(cranos_runtime::system_config::BootApp::Container(key));
                                continue;
                            }
                            let msg = join3(
                                "Autostart '",
                                &entry.label,
                                "' skipped: network unavailable",
                            );
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                    }
                    let temporary = system_config::default_temporary(entry);
                    let res = tools::start_guest(Some(index), temporary);
                    if res.starts_with("error:") {
                        kprintln!("[autostart] Container '{}' failed: {res}", entry.label);
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(
                            cranos_runtime::user_message::app_launch_failure(&entry.label, &res),
                            now,
                        );
                        s.notify();
                    } else {
                        kprintln!(
                            "[autostart] Started container '{}' ({}, {}) at {}ms",
                            entry.label,
                            if temporary { "temporary" } else { "saved" },
                            res,
                            now / 1_000_000
                        );
                        open_builtin_window(ui, shared, desktop::AppId::Guest);
                        triggered_render = true;
                    }
                }
                cranos_runtime::system_config::BootApp::App(app_id) => {
                    match crate::app_registry::launch_app(&app_id, None, shared) {
                        Ok(msg) => {
                            kprintln!("[autostart] {msg} at {}ms", now / 1_000_000);
                            triggered_render = true;
                        }
                        Err(err) => {
                            kprintln!("[autostart] App '{app_id}' failed: {err}");
                        }
                    }
                }
            }
        }
        triggered_render
    }
}
