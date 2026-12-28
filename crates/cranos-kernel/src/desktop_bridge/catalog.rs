use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::{
    CatalogReply, LiveContainerView, resolve_container_action_direct,
    write_catalog_action_reply_into,
};
use cranos_runtime::host_desktop::{
    BridgeStatus, CatalogItem, CatalogKind, ContainerCommand, ContainerPersistence,
    RunningContainer,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_linux_catalog_id_into;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::LiveContainerViewBuf;
use cranos_runtime::linux_app;

use crate::desktop::{ALL_APPS, AppId};
use crate::live_window;
use crate::ui::UiAction;

use super::state::{BRIDGE, BridgeState, PendingBridgeAction};

fn container_persistence(
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
    idx: usize,
    entry: &linux_app::Entry,
) -> ContainerPersistence {
    if !entry.has_persistent_home() {
        ContainerPersistence::TemporaryOnly
    } else if live_surfaces.iter().any(|s| {
        s.saved
            && s.app_index
                .is_some_and(|app| linux_app::saved_home_conflict(entries, app, idx))
    }) {
        ContainerPersistence::SavedInUse
    } else {
        ContainerPersistence::SavedAvailable
    }
}

fn push_linux_catalog_id(idx: usize) -> String {
    let mut id = String::with_capacity(12);
    write_linux_catalog_id_into(&mut id, idx);
    id
}

pub(super) fn append_container_catalog(
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
    items: &mut Vec<CatalogItem>,
) {
    items.reserve(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let persistence = container_persistence(entries, live_surfaces, idx, entry);
        let mut emitted = false;
        for surf in live_surfaces.iter().filter(|s| s.app_index == Some(idx)) {
            emitted = true;
            let running = Some(RunningContainer {
                binding: surf.binding,
                saved: surf.saved,
            });
            items.push(CatalogItem {
                id: push_linux_catalog_id(idx),
                title: entry.label.clone(),
                detail: String::from(CatalogItem::container_detail(persistence, running)),
                kind: CatalogKind::Container {
                    persistence,
                    running,
                },
            });
        }
        if !emitted {
            items.push(CatalogItem {
                id: push_linux_catalog_id(idx),
                title: entry.label.clone(),
                detail: String::from(CatalogItem::container_detail(persistence, None)),
                kind: CatalogKind::Container {
                    persistence,
                    running: None,
                },
            });
        }
    }
}

pub(super) fn catalog_matches_live(
    existing: &[CatalogItem],
    native_open_mask: u32,
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
) -> bool {
    let mut pos = 0usize;
    for app in ALL_APPS {
        if app == AppId::Guest {
            continue;
        }
        let Some(cur) = existing.get(pos) else {
            return false;
        };
        let running = (native_open_mask & (1u32 << app.index())) != 0;
        if cur.kind != (CatalogKind::Native { running }) || cur.id != app.native_catalog_id() {
            return false;
        }
        pos += 1;
    }
    for (idx, entry) in entries.iter().enumerate() {
        let persistence = container_persistence(entries, live_surfaces, idx, entry);
        let mut emitted = false;
        for surf in live_surfaces.iter().filter(|s| s.app_index == Some(idx)) {
            emitted = true;
            let running = Some(RunningContainer {
                binding: surf.binding,
                saved: surf.saved,
            });
            let Some(cur) = existing.get(pos) else {
                return false;
            };
            if cur.title != entry.label
                || cur.kind
                    != (CatalogKind::Container {
                        persistence,
                        running,
                    })
            {
                return false;
            }
            pos += 1;
        }
        if !emitted {
            let Some(cur) = existing.get(pos) else {
                return false;
            };
            if cur.title != entry.label
                || cur.kind
                    != (CatalogKind::Container {
                        persistence,
                        running: None,
                    })
            {
                return false;
            }
            pos += 1;
        }
    }
    pos == existing.len()
}

/// Queues a CranOS app, Linux guest, or layout/workspace action from the local CranVR app.
pub fn run_local_catalog_action(id: &str, subject: Option<&str>) -> Result<String, BridgeStatus> {
    let mut st = BRIDGE.lock();
    dispatch_catalog_action(&mut st, id, subject)
}

/// Queues a CranOS app, Linux guest, or layout/workspace action from the VR hand menu.
pub fn run_catalog_action(
    grant_id: u64,
    id: &str,
    subject: Option<&str>,
) -> Result<String, BridgeStatus> {
    let mut st = BRIDGE.lock();
    if !st.grants(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    dispatch_catalog_action(&mut st, id, subject)
}

fn resolve_live_container_command(
    id: &str,
    subj: &str,
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
) -> Result<ContainerCommand, BridgeStatus> {
    let mut views = LiveContainerViewBuf::new();
    for surf in live_surfaces {
        views.push(LiveContainerView {
            app_index: surf.app_index,
            binding: surf.binding,
        });
    }
    resolve_container_action_direct(id, subj, entries.len(), views.as_slice(), |idx| {
        container_persistence(entries, live_surfaces, idx, &entries[idx])
            == ContainerPersistence::SavedAvailable
    })
}

fn format_catalog_reply(reply: CatalogReply<'_>) -> String {
    let mut out = String::with_capacity(48);
    write_catalog_action_reply_into(&mut out, reply);
    out
}

fn dispatch_catalog_action(
    st: &mut BridgeState,
    id: &str,
    subject: Option<&str>,
) -> Result<String, BridgeStatus> {
    match id {
        "cranos.open" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            if let Some(name) = subj.strip_prefix("native:") {
                let app = AppId::parse(name).ok_or(BridgeStatus::Invalid)?;
                st.push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(app)));
                return Ok(format_catalog_reply(CatalogReply::Opened(app.title())));
            }
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::LaunchSaved(idx) => {
                    let label = entries
                        .get(idx)
                        .ok_or(BridgeStatus::Invalid)?
                        .label
                        .as_str();
                    st.push_pending(PendingBridgeAction::Ui(UiAction::StartGuest(
                        Some(idx),
                        false,
                    )));
                    Ok(format_catalog_reply(CatalogReply::StartingSaved(label)))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.open_temp" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::LaunchTemporary(idx) => {
                    let label = entries
                        .get(idx)
                        .ok_or(BridgeStatus::Invalid)?
                        .label
                        .as_str();
                    st.push_pending(PendingBridgeAction::Ui(UiAction::StartGuest(
                        Some(idx),
                        true,
                    )));
                    Ok(format_catalog_reply(CatalogReply::StartingTemporary(label)))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.focus" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::Focus(binding) => {
                    st.push_pending(PendingBridgeAction::FocusLiveSurface(binding));
                    Ok(String::from("Focused running container"))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.close" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            if let Some(name) = subj.strip_prefix("native:") {
                let app = AppId::parse(name).ok_or(BridgeStatus::Invalid)?;
                st.push_pending(PendingBridgeAction::Ui(UiAction::WinClose(app)));
                return Ok(format_catalog_reply(CatalogReply::Closed(app.title())));
            }
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::Stop(binding) => {
                    st.push_pending(PendingBridgeAction::CloseLiveSurface(binding));
                    Ok(String::from(
                        "Stopping container and returning to CranOS lobby",
                    ))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.layout" => {
            st.push_pending(PendingBridgeAction::Ui(UiAction::ToggleLayout));
            Ok(String::from("Toggled desktop layout"))
        }
        "cranos.workspace" => {
            let ws = subject
                .and_then(|s| s.parse::<u8>().ok())
                .ok_or(BridgeStatus::Invalid)?;
            st.push_pending(PendingBridgeAction::Ui(UiAction::SwitchWorkspace(
                ws.min(1),
            )));
            Ok(format_catalog_reply(CatalogReply::SwitchedWorkspace(ws)))
        }
        _ => Err(BridgeStatus::Invalid),
    }
}
