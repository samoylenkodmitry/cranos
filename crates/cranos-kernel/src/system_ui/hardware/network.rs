use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_iface_detail_into, append_iface_title_into,
};
use cranos_shell::controls::{Badge, ButtonKind, Group, SectionTitle};
use cranos_shell::theme::palette;

use crate::ui::UiAction;
use crate::ui_kit::Shared;

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, title};
use super::wifi::{wifi_join, wifi_networks, wifi_state};

pub(in crate::system_ui) fn network_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Network, move || {
        button(
            &sh,
            "network:dhcp",
            "Renew Address",
            ButtonKind::Normal,
            UiAction::NetworkDhcpRefresh,
        )
    });
    let p_if = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_if.interfaces.is_empty() {
            rows.note("No network adapter was found.");
        }
        for iface in &p_if.interfaces {
            let p = palette();
            let (state, color) = if iface.link_up {
                ("Connected", p.green)
            } else {
                ("Not connected", p.gray)
            };
            let mut detail = String::with_capacity(
                iface.ip.len() + iface.gw.len() + iface.driver.len() + iface.mac.len() + 44,
            );
            append_iface_detail_into(
                &mut detail,
                &iface.ip,
                &iface.gw,
                iface.speed_mbps,
                &iface.driver,
                &iface.mac,
            );
            let mut name = String::with_capacity(iface.kind.len() + iface.name.len() + 3);
            append_iface_title_into(&mut name, iface.kind, &iface.name);
            rows.row(name, detail, move || Badge(state.into(), color));
        }
    });

    SectionTitle("Wi-Fi".into());
    if props.wifi_info.airgap_blocked || !props.wifi_info.available {
        let p_wifi = Rc::clone(props);
        Group(move || {
            let airgap = p_wifi.wifi_info.airgap_blocked;
            let reason = if airgap {
                "The air gap is on, so CranOS does not use the wireless adapter."
            } else {
                p_wifi
                    .wifi_info
                    .last_error
                    .as_deref()
                    .unwrap_or("No supported Intel AX200 adapter was found.")
            };
            let color = if airgap {
                palette().orange
            } else {
                palette().gray
            };
            Rows::default().row("Wi-Fi is not available", reason, move || {
                Badge("Off".into(), color)
            });
        });
        return;
    }
    wifi_state(props, shared);
    wifi_join(props, shared);
    wifi_networks(props, shared);
}
