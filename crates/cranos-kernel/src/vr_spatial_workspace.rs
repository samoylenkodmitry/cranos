//! In-kernel spatial VR workspace state and HTTP endpoints (`/vr/workspace`,
//! `/vr/workspace/lift`, `/vr/workspace/dock`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::host_desktop::WindowIdentity;
use cranos_runtime::vr_spatial_workspace::{
    DualControllerArbiter, EyeHeightProfile, HostTransport, PanelSource, SpatialHostId,
    SpatialPanel, SpatialPanelId, VrSpatialWorkspace, WorkspaceError,
};

use crate::desktop_bridge;
use crate::fb::{self, SnapshotRead};
use crate::sync::SpinMutex;
use crate::tools::json_escape;

const LOCAL_HOST_KEY: &str = "cranos-local";
const LOCAL_HOST_LABEL: &str = "CranOS Desktop";

struct VrSpatialKernelState {
    workspace: VrSpatialWorkspace,
    arbiter: DualControllerArbiter,
    local_host_id: Option<SpatialHostId>,
}

impl VrSpatialKernelState {
    fn new() -> Self {
        Self {
            workspace: VrSpatialWorkspace::new(EyeHeightProfile::Seated)
                .expect("seated VR spatial workspace must initialize"),
            arbiter: DualControllerArbiter::default(),
            local_host_id: None,
        }
    }

    fn ensure_local_host(&mut self, desktop_px: [u32; 2]) -> SpatialHostId {
        if let Some(id) = self.local_host_id
            && self.workspace.host(id).is_some_and(|h| h.connected)
        {
            let _ = self.workspace.register_host(
                LOCAL_HOST_KEY,
                LOCAL_HOST_LABEL,
                HostTransport::LocalCranOs,
                desktop_px,
            );
            return id;
        }
        let id = self
            .workspace
            .register_host(
                LOCAL_HOST_KEY,
                LOCAL_HOST_LABEL,
                HostTransport::LocalCranOs,
                desktop_px,
            )
            .expect("local CranOS host registration must succeed");
        self.local_host_id = Some(id);
        id
    }
}

static VR_SPATIAL_STATE: SpinMutex<Option<VrSpatialKernelState>> = SpinMutex::new(None);

fn live_desktop_size_px() -> [u32; 2] {
    match fb::read_published_snapshot(0, |_, w, h, _, _| [w, h]) {
        SnapshotRead::Ready([w, h]) if (64..=7680).contains(&w) && (64..=7680).contains(&h) => {
            [w, h]
        }
        _ => [1920, 1080],
    }
}

fn panel_json(panel: &SpatialPanel) -> serde_json::Value {
    let (source_kind, window_id, container_key) = match &panel.source {
        PanelSource::HostDesktop => ("host_desktop", None, None),
        PanelSource::LiftedWindow {
            window_id,
            container_key,
        } => ("lifted_window", Some(*window_id), container_key.as_deref()),
    };
    serde_json::json!({
        "panel_id": panel.id.0,
        "host_id": panel.host_id.0,
        "panel_key": panel.panel_key,
        "title": panel.title,
        "source": source_kind,
        "window_id": window_id,
        "container_key": container_key,
        "size_px": panel.size_px,
        "physical_size_m": panel.physical_size_m,
        "visible": panel.visible,
        "focused": panel.focused,
        "revision": panel.revision,
        "pose": {
            "position": [panel.pose.position.x, panel.pose.position.y, panel.pose.position.z],
            "orientation": [
                panel.pose.orientation.x,
                panel.pose.orientation.y,
                panel.pose.orientation.z,
                panel.pose.orientation.w
            ],
            "scale": panel.pose.scale,
            "curvature_rad": panel.pose.curvature_rad,
        }
    })
}

fn workspace_snapshot_json(st: &VrSpatialKernelState) -> serde_json::Value {
    let hosts: Vec<serde_json::Value> = st
        .workspace
        .hosts()
        .iter()
        .map(|h| {
            serde_json::json!({
                "host_id": h.id.0,
                "host_key": h.host_key,
                "label": h.label,
                "transport": h.transport.as_str(),
                "connected": h.connected,
                "desktop_size_px": h.desktop_size_px,
            })
        })
        .collect();
    let panels: Vec<serde_json::Value> = st.workspace.panels().iter().map(panel_json).collect();
    let lifted_count = st
        .workspace
        .panels()
        .iter()
        .filter(|p| matches!(p.source, PanelSource::LiftedWindow { .. }))
        .count();

    serde_json::json!({
        "ok": true,
        "revision": st.workspace.revision(),
        "eye_profile": st.workspace.eye_profile().kind_str(),
        "eye_height_m": st.workspace.eye_height_m(),
        "active_pointer_hand": st.arbiter.active_hand().as_str(),
        "grabbed_panel_id": st.arbiter.grabbed_panel().map(|id| id.0),
        "lifted_window_count": lifted_count,
        "hosts": hosts,
        "panels": panels,
    })
}

/// Returns current multi-host spatial VR workspace state (`GET /vr/workspace`).
pub fn status_json() -> String {
    let desktop_px = live_desktop_size_px();
    let mut guard = VR_SPATIAL_STATE.lock();
    let st = guard.get_or_insert_with(VrSpatialKernelState::new);
    st.ensure_local_host(desktop_px);
    format!("{}\n", workspace_snapshot_json(st))
}

/// Lifts a desktop or containerized window into its own 3D VR panel (`POST /vr/workspace/lift`).
pub fn lift_json(body: &str) -> (&'static str, String) {
    let parsed: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => {
            return (
                "400 Bad Request",
                String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
            );
        }
    };
    let Some(window_id_u64) = parsed.get("window_id").and_then(|v| v.as_u64()) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing window_id\"}\n"),
        );
    };
    let Some(window_id) = u32::try_from(window_id_u64).ok().filter(|w| *w > 0) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"window_id must fit non-zero u32\"}\n"),
        );
    };

    let desktop_px = live_desktop_size_px();
    let local_win = desktop_bridge::local_windows()
        .into_iter()
        .find(|w| w.window_id == window_id);

    let host_key_opt = parsed.get("host_key").and_then(|v| v.as_str());
    let req_title = parsed.get("title").and_then(|v| v.as_str());
    let req_container = parsed.get("container_key").and_then(|v| v.as_str());
    let req_w = parsed
        .get("width")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let req_h = parsed
        .get("height")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let req_curvature = parsed
        .get("curvature_rad")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32);

    let title = req_title
        .map(String::from)
        .or_else(|| local_win.as_ref().map(|w| w.title.clone()))
        .unwrap_or_else(|| format!("Window {window_id}"));
    let container_key = req_container.map(String::from).or_else(|| {
        local_win.as_ref().and_then(|w| match w.identity {
            WindowIdentity::LiveSurface(_) | WindowIdentity::HostWindow(_)
                if !w.owner.is_empty() =>
            {
                Some(w.owner.clone())
            }
            _ => None,
        })
    });
    let size_px = [
        req_w
            .or_else(|| local_win.as_ref().map(|w| w.bounds.width))
            .unwrap_or(1280),
        req_h
            .or_else(|| local_win.as_ref().map(|w| w.bounds.height))
            .unwrap_or(720),
    ];

    let mut guard = VR_SPATIAL_STATE.lock();
    let st = guard.get_or_insert_with(VrSpatialKernelState::new);
    let local_id = st.ensure_local_host(desktop_px);

    let target_host_id = match host_key_opt {
        None | Some(LOCAL_HOST_KEY) => local_id,
        Some(key) => match st.workspace.hosts().iter().find(|h| h.host_key == key) {
            Some(h) => h.id,
            None => {
                return (
                    "404 Not Found",
                    String::from("{\"ok\":false,\"error\":\"unknown host_key\"}\n"),
                );
            }
        },
    };

    match st
        .workspace
        .lift_window(target_host_id, window_id, container_key, title, size_px)
    {
        Ok(panel_id) => {
            if let Some(curv) = req_curvature
                && let Err(err) = st.workspace.set_panel_curvature(panel_id, curv)
            {
                let _ = st.workspace.dock_panel(panel_id);
                let msg = format!("{err}");
                return (
                    "400 Bad Request",
                    format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(&msg)),
                );
            }
            let panel = st
                .workspace
                .panel(panel_id)
                .map(panel_json)
                .unwrap_or(serde_json::Value::Null);
            let body = serde_json::json!({
                "ok": true,
                "panel": panel,
                "revision": st.workspace.revision(),
            });
            ("200 OK", format!("{body}\n"))
        }
        Err(err) => {
            let status = match err {
                WorkspaceError::AlreadyLifted(_) | WorkspaceError::HostDisconnected(_) => {
                    "409 Conflict"
                }
                WorkspaceError::HostNotFound(_) => "404 Not Found",
                _ => "400 Bad Request",
            };
            let msg = format!("{err}");
            (
                status,
                format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(&msg)),
            )
        }
    }
}

/// Docks a lifted 3D VR window panel back to its host (`POST /vr/workspace/dock`).
pub fn dock_json(body: &str) -> (&'static str, String) {
    let parsed: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => {
            return (
                "400 Bad Request",
                String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
            );
        }
    };

    let mut guard = VR_SPATIAL_STATE.lock();
    let st = guard.get_or_insert_with(VrSpatialKernelState::new);

    let res = if let Some(pid) = parsed.get("panel_id").and_then(|v| v.as_u64()) {
        if pid == 0 {
            Err(WorkspaceError::InvalidIdentifier(
                "panel_id must be non-zero",
            ))
        } else {
            let panel_id = SpatialPanelId(pid);
            st.workspace.dock_panel(panel_id).map(|()| panel_id)
        }
    } else if let Some(wid) = parsed
        .get("window_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|w| *w > 0)
    {
        let host_id = match parsed.get("host_key").and_then(|v| v.as_str()) {
            None | Some(LOCAL_HOST_KEY) => st.local_host_id.unwrap_or(SpatialHostId(1)),
            Some(key) => st
                .workspace
                .hosts()
                .iter()
                .find(|h| h.host_key == key)
                .map_or(SpatialHostId(0), |h| h.id),
        };
        if host_id.0 == 0 {
            Err(WorkspaceError::HostNotFound(host_id))
        } else {
            st.workspace.dock_window(host_id, wid)
        }
    } else {
        Err(WorkspaceError::InvalidIdentifier(
            "missing panel_id or non-zero window_id",
        ))
    };

    match res {
        Ok(docked_id) => {
            let json = serde_json::json!({
                "ok": true,
                "docked_panel_id": docked_id.0,
                "revision": st.workspace.revision(),
            });
            ("200 OK", format!("{json}\n"))
        }
        Err(err) => {
            let status = match err {
                WorkspaceError::PanelNotFound(_) | WorkspaceError::HostNotFound(_) => {
                    "404 Not Found"
                }
                _ => "400 Bad Request",
            };
            let msg = format!("{err}");
            (
                status,
                format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(&msg)),
            )
        }
    }
}
