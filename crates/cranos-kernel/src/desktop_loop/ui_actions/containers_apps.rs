use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::desktop_nav::raise_builtin_window;
use crate::ui::ContainerEditorDraft;
use crate::{
    app_installer, app_registry, cpu, desktop, disk_look, live_window, storage_bridge, svm_uefi,
    system_config, system_ui, tools, win_agent_host,
};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn open_app_installer(&mut self) {
        {
            let mut s = self.shared.borrow_mut();
            s.desktop.launcher = None;
            s.desktop.open_or_focus(desktop::AppId::Triage);
            s.system_tab = system_ui::SystemTab::Installer;
            s.desktop.active_input = desktop::InputTarget::InstallerQuery;
            s.notify();
        }
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Triage);
    }

    pub(super) fn installer_search(&mut self) {
        let q = self.shared.borrow().installer_query.clone();
        self.net_tasks.start_installer_search(&self.shared, &q);
    }

    pub(super) fn installer_install(&mut self, confirmed: bool) {
        let msg = app_installer::install_selected(confirmed);
        let mut s = self.shared.borrow_mut();
        if let Some(msg) = msg {
            s.desktop.show_toast(
                cranos_runtime::user_message::install_notice(&msg),
                cpu::now_nanos(),
            );
        }
        s.notify();
    }

    pub(super) fn installer_cancel(&mut self, job_id: u64) {
        let msg = match app_installer::cancel_install(job_id) {
            Ok(m) | Err(m) => m,
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn start_storage_service(&mut self) {
        match tools::start_storage_service_vm() {
            Ok(()) => {
                let mut s = self.shared.borrow_mut();
                s.desktop
                    .show_toast(String::from("The storage service starts"), cpu::now_nanos());
                s.notify();
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.show_toast(
                    join2("The storage service did not start: ", &err),
                    cpu::now_nanos(),
                );
                s.notify();
            }
        }
    }

    pub(super) fn stop_storage_service(&mut self) {
        let mut s = self.shared.borrow_mut();
        if let Some(result) = storage_bridge::start_ui_eject() {
            s.desktop
                .show_toast(storage_bridge::eject_toast(result), cpu::now_nanos());
        }
        s.notify();
    }

    pub(super) fn allow_writes_with_faulted_disk(&mut self) {
        let msg = match storage_bridge::allow_writes_with_faulted_disk() {
            Ok(true) => String::from(
                "Healthy disks are reopening for writing; the faulted disk stays read-only.",
            ),
            Ok(false) => String::from("Healthy disks are already open for writing."),
            Err(err) => err,
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn open_container_editor(&mut self, idx_opt: Option<usize>) {
        disk_look::start();
        let draft = idx_opt.and_then(|idx| {
            live_window::catalog()
                .get(idx)
                .map(|e| ContainerEditorDraft::from_entry(idx, e))
        });
        let mut s = self.shared.borrow_mut();
        s.system_tab = system_ui::SystemTab::Storage;
        s.container_editor = draft;
        s.desktop.open_or_focus(desktop::AppId::Triage);
        s.notify();
        drop(s);
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Triage);
    }

    pub(super) fn start_add_container(&mut self, draft: ContainerEditorDraft) {
        let mut s = self.shared.borrow_mut();
        s.container_editor = Some(draft);
        s.desktop.active_input = desktop::InputTarget::ContainerLabel;
        s.notify();
    }

    pub(super) fn save_container_draft(&mut self) {
        let prepared = {
            let s = self.shared.borrow();
            s.container_editor
                .as_ref()
                .map(|draft| (draft.index, draft.into_entry().map_err(String::from)))
        };
        if let Some((index, res)) = prepared {
            let res = res.and_then(|entry| system_config::upsert_container_entry(index, entry));
            match res {
                Ok(()) => {
                    disk_look::start();
                    let mut s = self.shared.borrow_mut();
                    let saved = s.container_editor.take();
                    if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                        s.desktop.active_input = desktop::InputTarget::None;
                    }
                    let label = saved.as_ref().map_or("", |d| d.label.as_str());
                    s.desktop
                        .show_toast(join2("Saved the container ", label), cpu::now_nanos());
                    s.notify();
                }
                Err(err) => {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.show_toast(
                        join2("The container was not saved: ", &err),
                        cpu::now_nanos(),
                    );
                    s.notify();
                }
            }
        }
    }

    pub(super) fn remove_container(&mut self, idx: usize) {
        match system_config::remove_container_entry(idx) {
            Ok(()) => {
                disk_look::start();
                let mut s = self.shared.borrow_mut();
                s.container_editor = None;
                if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                    s.desktop.active_input = desktop::InputTarget::None;
                }
                s.desktop
                    .show_toast(String::from("Removed the container"), cpu::now_nanos());
                s.notify();
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.show_toast(
                    join2("The container was not removed: ", &err),
                    cpu::now_nanos(),
                );
                s.notify();
            }
        }
    }

    pub(super) fn cancel_container_editor(&mut self) {
        let mut s = self.shared.borrow_mut();
        s.container_editor = None;
        if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
            s.desktop.active_input = desktop::InputTarget::None;
        }
        s.notify();
    }

    pub(super) fn launch_app_record(&mut self, app_id: &str) {
        let now = cpu::now_nanos();
        match app_registry::launch_app(app_id, None, &self.shared) {
            Ok(msg) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.close_popovers();
                s.desktop.show_toast(msg, now);
                s.notify();
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.show_toast(err, now);
                s.notify();
            }
        }
    }

    pub(super) fn cancel_windows_launch(&mut self, run: cranos_runtime::win_lifecycle::RunId) {
        let msg = if win_agent_host::cancel_launch(run) {
            "Launch cancelled"
        } else {
            "Launch is no longer pending"
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(String::from(msg), cpu::now_nanos());
        s.notify();
    }

    pub(super) fn dismiss_windows_temp_disk_warning(
        &mut self,
        overlay_id: cranos_runtime::win_lifecycle::TempDiskOverlayId,
    ) {
        if svm_uefi::dismiss_temp_disk_warning(overlay_id) {
            self.shared.borrow_mut().notify();
        }
    }

    pub(super) fn set_win_recovery_desktop(&mut self, open: bool) {
        let now = cpu::now_nanos();
        let msg = match win_agent_host::set_recovery_desktop(open) {
            Ok(()) => {
                if open {
                    String::from("Opened Windows 11 Recovery Desktop")
                } else {
                    String::from("Returned to Windows 11 App Windows")
                }
            }
            Err(err) => err,
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.close_popovers();
        s.desktop.show_toast(msg, now);
        s.notify();
    }

    pub(super) fn warm_base_container(&mut self, image: &str) {
        let msg = match tools::warm_base_container(image) {
            Ok(m) => m,
            Err(e) => join2("Warm pool failed: ", &e),
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }
}
