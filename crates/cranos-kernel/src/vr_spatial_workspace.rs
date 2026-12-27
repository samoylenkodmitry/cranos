//! In-kernel spatial VR workspace state and HTTP endpoints (`/vr/workspace`,
//! `/vr/workspace/lift`, `/vr/workspace/dock`).

use alloc::string::String;

use cranos_runtime::host_desktop::WindowIdentity;
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    parse_spatial_dock_json, parse_spatial_lift_json, write_json_error_display_loose_into,
    write_window_fallback_title_into,
};
use cranos_runtime::vr_host_hotpath::{
    write_spatial_dock_ok_json, write_spatial_lift_ok_json, write_spatial_workspace_json,
};
use cranos_runtime::vr_spatial_workspace::{
    DualControllerArbiter, EyeHeightProfile, HostTransport, SpatialHostId, SpatialPanelId,
    VrSpatialWorkspace, WorkspaceError,
};

use crate::desktop_bridge;
use crate::fb::{self, SnapshotRead};
use crate::sync::SpinMutex;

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
            && let Some(host) = self.workspace.host(id)
            && host.connected
        {
            if host.desktop_size_px != desktop_px {
                let _ = self.workspace.register_host(
                    LOCAL_HOST_KEY,
                    LOCAL_HOST_LABEL,
                    HostTransport::LocalCranOs,
                    desktop_px,
                );
            }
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

/// Returns current multi-host spatial VR workspace state (`GET /vr/workspace`).
pub fn status_json() -> String {
    let desktop_px = live_desktop_size_px();
    let mut guard = VR_SPATIAL_STATE.lock();
    let st = guard.get_or_insert_with(VrSpatialKernelState::new);
    st.ensure_local_host(desktop_px);
    let est = 256
        + st.workspace.hosts().len().saturating_mul(160)
        + st.workspace.panels().len().saturating_mul(384);
    let mut out = String::with_capacity(est);
    write_spatial_workspace_json(&mut out, &st.workspace, &st.arbiter);
    out
}

/// Lifts a desktop or containerized window into its own 3D VR panel (`POST /vr/workspace/lift`).
pub fn lift_json(body: &str) -> (&'static str, String) {
    let mut json_scratch = String::new();
    let Ok(req) = parse_spatial_lift_json(body, &mut json_scratch) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
        );
    };
    let Some(window_id_u64) = req.window_id else {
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
    let host_key_opt = req.host_key.map(|s| s.resolve(&json_scratch));
    let req_title = req.title.map(|s| s.resolve(&json_scratch));
    let req_container = req.container_key.map(|s| s.resolve(&json_scratch));
    let req_w = req.width.and_then(|n| u32::try_from(n).ok());
    let req_h = req.height.and_then(|n| u32::try_from(n).ok());
    let req_curvature = req.curvature_rad.map(|f| f as f32);

    let mut local_win =
        if req_title.is_none() || req_container.is_none() || req_w.is_none() || req_h.is_none() {
            desktop_bridge::local_windows()
                .into_iter()
                .find(|w| w.window_id == window_id)
        } else {
            None
        };

    let size_px = [
        req_w
            .or_else(|| local_win.as_ref().map(|w| w.bounds.width))
            .unwrap_or(1280),
        req_h
            .or_else(|| local_win.as_ref().map(|w| w.bounds.height))
            .unwrap_or(720),
    ];
    let title = req_title
        .map(String::from)
        .or_else(|| local_win.as_mut().map(|w| core::mem::take(&mut w.title)))
        .unwrap_or_else(|| {
            let mut s = String::with_capacity(18);
            write_window_fallback_title_into(&mut s, window_id);
            s
        });
    let container_key = req_container.map(String::from).or_else(|| {
        local_win.as_mut().and_then(|w| match w.identity {
            WindowIdentity::LiveSurface(_) | WindowIdentity::HostWindow(_)
                if !w.owner.is_empty() =>
            {
                Some(core::mem::take(&mut w.owner))
            }
            _ => None,
        })
    });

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
                let mut err_body = String::with_capacity(64);
                write_json_error_display_loose_into(&mut err_body, &err);
                return ("400 Bad Request", err_body);
            }
            let mut body = String::with_capacity(448);
            write_spatial_lift_ok_json(
                &mut body,
                st.workspace.panel(panel_id),
                st.workspace.revision(),
            );
            ("200 OK", body)
        }
        Err(err) => {
            let status = match err {
                WorkspaceError::AlreadyLifted(_) | WorkspaceError::HostDisconnected(_) => {
                    "409 Conflict"
                }
                WorkspaceError::HostNotFound(_) => "404 Not Found",
                _ => "400 Bad Request",
            };
            let mut err_body = String::with_capacity(64);
            write_json_error_display_loose_into(&mut err_body, &err);
            (status, err_body)
        }
    }
}

/// Docks a lifted 3D VR window panel back to its host (`POST /vr/workspace/dock`).
pub fn dock_json(body: &str) -> (&'static str, String) {
    let mut json_scratch = String::new();
    let Ok(req) = parse_spatial_dock_json(body, &mut json_scratch) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
        );
    };

    let mut guard = VR_SPATIAL_STATE.lock();
    let st = guard.get_or_insert_with(VrSpatialKernelState::new);

    let res = if let Some(pid) = req.panel_id {
        if pid == 0 {
            Err(WorkspaceError::InvalidIdentifier(
                "panel_id must be non-zero",
            ))
        } else {
            let panel_id = SpatialPanelId(pid);
            st.workspace.dock_panel(panel_id).map(|()| panel_id)
        }
    } else if let Some(wid) = req
        .window_id
        .and_then(|n| u32::try_from(n).ok())
        .filter(|w| *w > 0)
    {
        let host_id = match req.host_key.map(|s| s.resolve(&json_scratch)) {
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
            let mut body = String::with_capacity(96);
            write_spatial_dock_ok_json(&mut body, docked_id.0, st.workspace.revision());
            ("200 OK", body)
        }
        Err(err) => {
            let status = match err {
                WorkspaceError::PanelNotFound(_) | WorkspaceError::HostNotFound(_) => {
                    "404 Not Found"
                }
                _ => "400 Bad Request",
            };
            let mut err_body = String::with_capacity(64);
            write_json_error_display_loose_into(&mut err_body, &err);
            (status, err_body)
        }
    }
}
