//! Live bare-metal multi-head display topology manager backed by
//! [`cranos_runtime::display_topology`] and read-only `gpu_bridge` display inventories.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
    MonitorConfigPatch, TopologyUpdate,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    clamp_scale_pct_u16, find_monitors_array_body, hz_to_refresh_mhz, next_json_monitor_object,
    write_invalid_arrangement_err_into,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    DisplayTopologyStatusView, json_extract_i32, query_param, query_param_bool, query_param_i32,
    query_param_u32, write_display_topology_status_json,
};

use crate::fb;
use crate::gpu_bridge;
use crate::nvgpu_ui;
use crate::sync::SpinMutex;
use crate::tools;
use crate::vram_arbiter;

struct KernelDisplayTopologyState {
    store: DisplayProfileStore,
    last_epoch: u64,
    source: &'static str,
    outputs: Vec<ConnectedOutput>,
    topology: Option<DisplayTopology>,
}

impl KernelDisplayTopologyState {
    const fn new() -> Self {
        Self {
            store: DisplayProfileStore {
                arrangement: LayoutArrangement::ExtendRight,
                primary_connector: None,
                profiles: Vec::new(),
            },
            last_epoch: u64::MAX,
            source: "gop",
            outputs: Vec::new(),
            topology: None,
        }
    }

    fn sync_live(&mut self) {
        let epoch = gpu_bridge::display_inventory_epoch();
        if let Some(inv) = gpu_bridge::display_outputs_snapshot() {
            if self.last_epoch == epoch && self.source == "drm" {
                return;
            }
            let drm = ConnectedOutput::list_from_inventory(&inv);
            if !drm.is_empty() {
                if self.last_epoch == epoch && self.source == "drm" && self.outputs == drm {
                    return;
                }
                self.last_epoch = epoch;
                self.source = "drm";
                self.outputs = drm;
                self.reconcile_live();
                return;
            }
        }
        let (w, h) = live_gop_dimensions();
        if self.last_epoch == epoch
            && self.source == "gop"
            && self.outputs.len() == 1
            && self.outputs[0]
                .current_mode
                .is_some_and(|m| m.width == w && m.height == h)
        {
            return;
        }
        let mode = ConnectorMode {
            width: w,
            height: h,
            refresh_mhz: 60_000,
            preferred: true,
        };
        self.last_epoch = epoch;
        self.source = "gop";
        self.outputs = vec![ConnectedOutput {
            connector_id: 1,
            name: String::from("GOP-1"),
            crtc: 1,
            current_mode: Some(mode),
            modes: vec![mode],
        }];
        self.reconcile_live();
    }

    fn reconcile_live(&mut self) {
        let vram_bytes = vram_arbiter::current_ui_vram_budget().total_vram_bytes;
        if let Some(topo) = self.topology.as_mut() {
            if DisplayTopology::reconcile_into(&self.outputs, &self.store, Some(vram_bytes), topo)
                .is_err()
            {
                self.topology = None;
            }
        } else {
            self.topology =
                DisplayTopology::reconcile(&self.outputs, &self.store, Some(vram_bytes)).ok();
        }
    }
}

static DISPLAY_TOPOLOGY: SpinMutex<KernelDisplayTopologyState> =
    SpinMutex::new(KernelDisplayTopologyState::new());

fn live_gop_dimensions() -> (u32, u32) {
    if let Some(info) = fb::live_fb_info()
        && info.width > 0
        && info.height > 0
    {
        (info.width, info.height)
    } else if let Some((gw, gh, _, _)) = nvgpu_ui::gop_geometry()
        && gw > 0
        && gh > 0
    {
        (gw, gh)
    } else {
        (1920, 1080)
    }
}

/// Returns the live multi-head display topology JSON for `GET /display/topology`.
pub fn status_json() -> String {
    let mut state = DISPLAY_TOPOLOGY.lock();
    state.sync_live();
    format_state_json(&state)
}

/// Parses and transactionally applies a `POST /display/topology` update, returning HTTP 200 JSON
/// or an explicit validation error message (for HTTP 422).
pub fn apply_http_update(query_path: &str, body: &str) -> Result<String, String> {
    let trimmed = body.trim();
    if query_param_bool(query_path, "refresh")
        .or_else(|| tools::extract_json_bool(trimmed, "refresh"))
        .unwrap_or(false)
    {
        let _ = gpu_bridge::request_display_refresh();
    }

    let mut update = TopologyUpdate {
        reset_auto: query_param_bool(query_path, "reset")
            .or_else(|| tools::extract_json_bool(trimmed, "reset"))
            .unwrap_or(false),
        ..Default::default()
    };

    let arr_body;
    let arr_opt = match query_param(query_path, "arrangement") {
        Some(v) => Some(v),
        None => {
            arr_body = tools::extract_json_str(trimmed, "arrangement");
            arr_body.as_deref()
        }
    };
    if let Some(arr_raw) = arr_opt {
        let Some(arr) = LayoutArrangement::parse(arr_raw) else {
            let mut msg = String::with_capacity(32 + arr_raw.len());
            write_invalid_arrangement_err_into(&mut msg, arr_raw);
            return Err(msg);
        };
        update.arrangement = Some(arr);
    }

    update.primary = query_param(query_path, "primary")
        .map(String::from)
        .or_else(|| tools::extract_json_str(trimmed, "primary"));

    if let Some(name) = query_param(query_path, "connector")
        .or_else(|| query_param(query_path, "name"))
        .map(String::from)
        .or_else(|| tools::extract_json_str(trimmed, "connector"))
        .or_else(|| tools::extract_json_str(trimmed, "name"))
    {
        update
            .monitors
            .push(parse_monitor_patch(query_path, trimmed, name));
    }
    if update.monitors.is_empty() {
        push_json_monitor_patches(trimmed, &mut update.monitors);
    }

    let mut guard = DISPLAY_TOPOLOGY.lock();
    let state = &mut *guard;
    state.sync_live();
    let vram_bytes = vram_arbiter::current_ui_vram_budget().total_vram_bytes;
    let topo =
        DisplayTopology::apply_update(&state.outputs, &mut state.store, &update, Some(vram_bytes))
            .map_err(|e| display_to_string(&e, 96))?;
    state.topology = Some(topo);
    Ok(format_state_json(state))
}

fn format_state_json(state: &KernelDisplayTopologyState) -> String {
    let mut out = String::with_capacity(512);
    write_display_topology_status_json(
        &mut out,
        &DisplayTopologyStatusView {
            source: state.source,
            inventory_epoch: state.last_epoch,
            saved_profiles: state.store.profiles.len(),
            config_crc32: state.store.config_crc32(),
            outputs: &state.outputs,
            topology: state.topology.as_ref(),
        },
    );
    out
}

fn parse_monitor_patch(query_path: &str, obj: &str, name: String) -> MonitorConfigPatch {
    let width = query_param_u32(query_path, "width")
        .or_else(|| tools::extract_json_u64(obj, "width").map(|v| v as u32));
    let height = query_param_u32(query_path, "height")
        .or_else(|| tools::extract_json_u64(obj, "height").map(|v| v as u32));
    let refresh_mhz = query_param_u32(query_path, "refresh_mhz")
        .or_else(|| tools::extract_json_u64(obj, "refresh_mhz").map(|v| v as u32))
        .or_else(|| {
            query_param_u32(query_path, "hz")
                .or_else(|| tools::extract_json_u64(obj, "hz").map(|v| v as u32))
                .map(hz_to_refresh_mhz)
        });
    let scale_pct = query_param_u32(query_path, "scale_pct")
        .or_else(|| tools::extract_json_u64(obj, "scale_pct").map(|v| v as u32))
        .map(clamp_scale_pct_u16);
    let x = query_param_i32(query_path, "x").or_else(|| json_extract_i32(obj, "x"));
    let y = query_param_i32(query_path, "y").or_else(|| json_extract_i32(obj, "y"));
    let enabled = query_param_bool(query_path, "enabled")
        .or_else(|| tools::extract_json_bool(obj, "enabled"));
    let primary = query_param_bool(query_path, "make_primary")
        .or_else(|| tools::extract_json_bool(obj, "make_primary"))
        .or_else(|| tools::extract_json_bool(obj, "primary"));
    MonitorConfigPatch {
        name,
        width,
        height,
        refresh_mhz,
        scale_pct,
        x,
        y,
        enabled,
        primary,
    }
}

fn push_json_monitor_patches(json: &str, patches: &mut Vec<MonitorConfigPatch>) {
    let Some(mut slice) = find_monitors_array_body(json) else {
        return;
    };
    while let Some((obj, rest)) = next_json_monitor_object(slice) {
        if let Some(name) = tools::extract_json_str(obj, "name")
            .or_else(|| tools::extract_json_str(obj, "connector"))
        {
            patches.push(parse_monitor_patch("", obj, name));
        }
        slice = rest;
    }
}
