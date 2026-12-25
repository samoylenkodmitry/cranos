//! Live bare-metal multi-head display topology manager backed by
//! [`cranos_runtime::display_topology`] and read-only `gpu_bridge` display inventories.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
    MonitorConfigPatch, TopologyUpdate,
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
        self.topology =
            DisplayTopology::reconcile(&self.outputs, &self.store, Some(vram_bytes)).ok();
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
    if query_bool(query_path, "refresh")
        .or_else(|| tools::extract_json_bool(trimmed, "refresh"))
        .unwrap_or(false)
    {
        let _ = gpu_bridge::request_display_refresh();
    }

    let mut update = TopologyUpdate {
        reset_auto: query_bool(query_path, "reset")
            .or_else(|| tools::extract_json_bool(trimmed, "reset"))
            .unwrap_or(false),
        ..Default::default()
    };

    if let Some(arr_raw) = query_str(query_path, "arrangement")
        .or_else(|| tools::extract_json_str(trimmed, "arrangement"))
    {
        let Some(arr) = LayoutArrangement::parse(&arr_raw) else {
            return Err(format!("invalid display arrangement '{arr_raw}'"));
        };
        update.arrangement = Some(arr);
    }

    update.primary =
        query_str(query_path, "primary").or_else(|| tools::extract_json_str(trimmed, "primary"));

    if let Some(name) = query_str(query_path, "connector")
        .or_else(|| query_str(query_path, "name"))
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
    let mut out = String::with_capacity(1024);
    let crc = state.store.config_crc32();
    let Some(topo) = state.topology.as_ref() else {
        let _ = write!(
            out,
            "{{\"ok\":true,\"source\":\"{}\",\"inventory_epoch\":{},\"active_displays\":0,\"monitors\":[],\"saved_profiles\":{},\"config_crc32\":\"{crc:08x}\"}}\n",
            state.source,
            state.last_epoch,
            state.store.profiles.len(),
        );
        return out;
    };
    let _ = write!(
        out,
        "{{\"ok\":true,\"source\":\"{}\",\"inventory_epoch\":{},\"arrangement\":\"{}\",\"primary_connector\":\"{}\",\"active_displays\":{},\"virtual_physical\":[{},{}],\"virtual_logical\":[{},{}],\"min_scanout_vram_mib\":{},\"saved_profiles\":{},\"config_crc32\":\"{crc:08x}\",\"monitors\":[",
        state.source,
        state.last_epoch,
        topo.arrangement.kind_str(),
        tools::json_escape(&topo.primary_connector),
        topo.active_display_count(),
        topo.virtual_physical_width,
        topo.virtual_physical_height,
        topo.virtual_logical_width,
        topo.virtual_logical_height,
        topo.min_scanout_vram_bytes >> 20,
        state.store.profiles.len(),
    );
    for (i, p) in topo.placements.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let supported_count = state
            .outputs
            .iter()
            .find(|o| o.name == p.name)
            .map_or(0, |o| o.modes.iter().filter(|m| m.is_valid()).count());
        let _ = write!(
            out,
            "{{\"connector_id\":{},\"name\":\"{}\",\"enabled\":{},\"primary\":{},\"scale_pct\":{},\"mode\":{{\"width\":{},\"height\":{},\"refresh_mhz\":{},\"hz\":{},\"preferred\":{}}},\"physical_rect\":[{},{},{},{}],\"logical_rect\":[{},{},{},{}],\"mode_fingerprint\":\"{:08x}\",\"supported_mode_count\":{}}}",
            p.connector_id,
            tools::json_escape(&p.name),
            p.enabled,
            p.primary,
            p.scale_pct,
            p.mode.width,
            p.mode.height,
            p.mode.refresh_mhz,
            p.mode.hz_rounded(),
            p.mode.preferred,
            p.physical_rect.x,
            p.physical_rect.y,
            p.physical_rect.width,
            p.physical_rect.height,
            p.logical_rect.x,
            p.logical_rect.y,
            p.logical_rect.width,
            p.logical_rect.height,
            p.mode_fingerprint,
            supported_count,
        );
    }
    out.push_str("]}\n");
    out
}

fn query_str(path: &str, key: &str) -> Option<String> {
    let (_, query) = path.split_once('?')?;
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k == key {
            return Some(String::from(v));
        }
    }
    None
}

fn query_u32(path: &str, key: &str) -> Option<u32> {
    query_str(path, key)?.parse().ok()
}

fn query_i32(path: &str, key: &str) -> Option<i32> {
    query_str(path, key)?.parse().ok()
}

fn query_bool(path: &str, key: &str) -> Option<bool> {
    let val = query_str(path, key)?;
    if val == "1" || val.eq_ignore_ascii_case("true") {
        Some(true)
    } else if val == "0" || val.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_monitor_patch(query_path: &str, obj: &str, name: String) -> MonitorConfigPatch {
    let width = query_u32(query_path, "width")
        .or_else(|| tools::extract_json_u64(obj, "width").map(|v| v as u32));
    let height = query_u32(query_path, "height")
        .or_else(|| tools::extract_json_u64(obj, "height").map(|v| v as u32));
    let refresh_mhz = query_u32(query_path, "refresh_mhz")
        .or_else(|| tools::extract_json_u64(obj, "refresh_mhz").map(|v| v as u32))
        .or_else(|| {
            query_u32(query_path, "hz")
                .or_else(|| tools::extract_json_u64(obj, "hz").map(|v| v as u32))
                .map(|hz| hz.saturating_mul(1000))
        });
    let scale_pct = query_u32(query_path, "scale_pct")
        .or_else(|| tools::extract_json_u64(obj, "scale_pct").map(|v| v as u32))
        .map(|v| v.min(u16::MAX as u32) as u16);
    let x = query_i32(query_path, "x").or_else(|| extract_json_i32(obj, "x"));
    let y = query_i32(query_path, "y").or_else(|| extract_json_i32(obj, "y"));
    let enabled =
        query_bool(query_path, "enabled").or_else(|| tools::extract_json_bool(obj, "enabled"));
    let primary = query_bool(query_path, "make_primary")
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

fn extract_json_i32(json: &str, key: &str) -> Option<i32> {
    let needle = format!("\"{key}\"");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(rest.len());
    rest[..end].parse::<i32>().ok()
}
