use alloc::rc::Rc;

use cranos_runtime::kernel_lib_spine_hotpath::format_apply_display_toast;

use crate::desktop_loop::DesktopLoop;
use crate::{cpu, gpu_bridge, system_config, vr_host};

impl DesktopLoop {
    pub(in crate::desktop_loop::ui_actions) fn refresh_displays(&mut self) {
        let _ = gpu_bridge::request_display_refresh();
        let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
        let vdisps = Rc::new(vr_host::virtual_displays_summary());
        let mut s = self.shared.borrow_mut();
        s.display_outputs = outputs;
        s.virtual_displays = vdisps;
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn apply_display_mode(
        &mut self,
        pref: cranos_runtime::system_config::DisplayOutputPref,
    ) {
        let name = pref.name.clone();
        let enabled = pref.enabled;
        let width = pref.width;
        let height = pref.height;
        let millihz = pref.millihz;
        let layout = pref.layout;
        let save_err =
            system_config::apply_change(system_config::ConfigChange::SetDisplayMode(pref)).err();
        let msg = match gpu_bridge::request_display_mode(
            &name, enabled, width, height, millihz, layout,
        ) {
            Ok(()) => format_apply_display_toast(
                &name,
                enabled,
                width,
                height,
                millihz,
                layout.label(),
                save_err.as_deref(),
            ),
            Err(e) => e,
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn refresh_vr_menu(&mut self) {
        let menu = Rc::new(vr_host::local_menu_snapshot());
        let mut s = self.shared.borrow_mut();
        s.vr_menu = menu;
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn vr_menu_request(
        &mut self,
        req: cranvr_common::menu::Request,
    ) {
        let note = vr_host::apply_local_menu_request(req);
        let menu = Rc::new(vr_host::local_menu_snapshot());
        let vdisps = Rc::new(vr_host::virtual_displays_summary());
        let mut s = self.shared.borrow_mut();
        s.vr_menu = menu;
        s.virtual_displays = vdisps;
        if let Some(msg) = note {
            s.desktop.show_toast(msg, cpu::now_nanos());
        }
        s.notify();
    }
}
