//! Live bare-metal multi-head display topology manager backed by
//! [`cranos_runtime::display_topology`] and read-only `gpu_bridge` display inventories.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
    MonitorConfigPatch, TopologyUpdate,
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
        let (source, outputs) = live_connected_outputs();
        if self.last_epoch == epoch && self.source == source && self.outputs == outputs {
            return;
        }
        self.last_epoch = epoch;
        self.source = source;
        self.outputs = outputs;
        let vram_bytes = vram_arbiter::current_ui_vram_budget().total_vram_bytes;
        if let Some(topo) = self.topology.as_mut() {
            if DisplayTopology::reconcile_into(
                &self.outputs,
                &self.store,
                Some(vram_bytes),
                topo,
            )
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

fn live_connected_outputs() -> (&'static str, Vec<ConnectedOutput>) {
    if let Some(inv) = gpu_bridge::display_outputs_snapshot() {
        let drm = ConnectedOutput::list_from_inventory(&inv);
        if !drm.is_empty() {
            return ("drm", drm);
        }
    }
    let (w, h) = if let Some(info) = fb::live_fb_info()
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
    };
    let mode = ConnectorMode {
        width: w,
        height: h,
        refresh_mhz: 60_000,
        preferred: true,
    };
    (
        "gop",
        vec![ConnectedOutput {
            connector_id: 1,
            name: String::from("GOP-1"),
            crtc: 1,
            current_mode: Some(mode),
            modes: vec![mode],
        }],
    )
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
            return Err(format!("invalid display arrangement '{arr_raw}'"));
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
        update
            .monitors
            .extend(extract_json_monitor_patches(trimmed));
    }

    let mut guard = DISPLAY_TOPOLOGY.lock();
    let state = &mut *guard;
    state.sync_live();
    let vram_bytes = vram_arbiter::current_ui_vram_budget().total_vram_bytes;
    let topo =
        DisplayTopology::apply_update(&state.outputs, &mut state.store, &update, Some(vram_bytes))
            .map_err(|e| format!("{e}"))?;
    state.topology = Some(topo);
    Ok(format_state_json(state))
}

fn format_state_json(state: &KernelDisplayTopologyState) -> String {
    let mut out = String::new();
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
                .map(|hz| hz.saturating_mul(1000))
        });
    let scale_pct = query_param_u32(query_path, "scale_pct")
        .or_else(|| tools::extract_json_u64(obj, "scale_pct").map(|v| v as u32))
        .map(|v| v.min(u16::MAX as u32) as u16);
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

fn extract_json_monitor_patches(json: &str) -> Vec<MonitorConfigPatch> {
    let mut patches = Vec::new();
    let Some(pos) = json.find("\"monitors\"") else {
        return patches;
    };
    let rest = &json[pos + "\"monitors\"".len()..];
    let Some(open) = rest.find('[') else {
        return patches;
    };
    let mut slice = &rest[open + 1..];
    while let Some(obj_start) = slice.find('{') {
        if let Some(arr_end) = slice.find(']')
            && arr_end < obj_start
        {
            break;
        }
        let body = &slice[obj_start..];
        let Some(obj_end) = body.find('}') else {
            break;
        };
        let obj = &body[..=obj_end];
        if let Some(name) = tools::extract_json_str(obj, "name")
            .or_else(|| tools::extract_json_str(obj, "connector"))
        {
            patches.push(parse_monitor_patch("", obj, name));
        }
        slice = &body[obj_end + 1..];
    }
    patches
}
