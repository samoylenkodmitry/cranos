use alloc::string::String;

use cranos_runtime::audio::AudioConfig;
use cranos_runtime::battery::Supply;
use cranos_runtime::compose_shell_files_hotpath::{write_ipv4_into, write_perf_facts_into};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    shell_control_center_height, shell_power_profile_index,
};
use cranos_shell::icons::Symbol;
use cranos_ui_host::shell_model::{
    BATTERY_GROUP_H, BRIGHTNESS_GROUP_H, CONTROL_CENTER_H, GAP, place_control_center,
};
use cranpose::prelude::Rect;

use super::super::bar::{link_symbol, model_activity};
use crate::desktop::{LayoutMode, TOP_BAR_H};
use crate::gpu_status::GpuStatus;
use crate::ui::UiShared;

pub(super) struct ControlCenterSnapshot {
    pub(super) place: Rect,
    pub(super) network: String,
    pub(super) network_name: &'static str,
    pub(super) network_symbol: Symbol,
    pub(super) online: bool,
    pub(super) model: String,
    pub(super) has_model: bool,
    pub(super) gpu: GpuStatus,
    pub(super) gpu_on: bool,
    pub(super) tiled: bool,
    pub(super) ws: u8,
    pub(super) supply: Option<Supply>,
    pub(super) brightness: Option<u8>,
    pub(super) audio: AudioConfig,
    pub(super) profile: usize,
    pub(super) heat: String,
    pub(super) facts: String,
}

impl ControlCenterSnapshot {
    pub(super) fn from_ui(s: &UiShared) -> Self {
        let d = &s.desktop;
        let supply = crate::battery::supply();
        let brightness = crate::brightness::percent();
        let h = shell_control_center_height(
            CONTROL_CENTER_H,
            supply.is_some(),
            BATTERY_GROUP_H,
            brightness.is_some(),
            BRIGHTNESS_GROUP_H,
            d.screen_h,
            TOP_BAR_H,
            GAP,
        );
        let cc = place_control_center(d.screen_w, h);
        let place = Rect {
            x: cc.x,
            y: cc.y,
            width: cc.width,
            height: cc.height,
        };
        let link = s.sys.link.as_ref().filter(|_| !s.airgap_mode);
        let network = match link {
            _ if s.airgap_mode => String::from("Air gap, off"),
            None => s.sys.net_summary.clone(),
            Some(link) => match link.address {
                Some(octets) => {
                    let mut ip = String::with_capacity(16);
                    write_ipv4_into(octets, &mut ip);
                    ip
                }
                None if link.up => String::from("No address"),
                None => String::from("Not connected"),
            },
        };
        let network_name = match link {
            Some(link) if link.wireless => "Wi-Fi",
            Some(_) => "Ethernet",
            None => "Network",
        };
        let online = link.is_some_and(|link| link.up);
        let network_symbol = link_symbol(link);
        let model = model_activity(s).unwrap_or_else(|| {
            if s.sys.has_model {
                s.sys.model_name.clone()
            } else {
                String::from("Not loaded")
            }
        });
        let gpu = d.gpu;
        let mut facts = String::with_capacity(48);
        write_perf_facts_into(
            s.perf.last_tok_per_sec_x10,
            s.perf.last_gb_per_sec_x10,
            s.perf.kv_pos,
            &mut facts,
        );
        Self {
            place,
            network,
            network_name,
            network_symbol,
            online,
            model,
            has_model: s.sys.has_model,
            gpu,
            gpu_on: matches!(gpu, GpuStatus::Native | GpuStatus::Venus(_)),
            tiled: d.layout == LayoutMode::Tiled,
            ws: d.active_ws,
            supply,
            brightness,
            audio: crate::audio::config(),
            profile: shell_power_profile_index(&s.power_label),
            heat: s.thermal_pill.clone(),
            facts,
        }
    }
}
