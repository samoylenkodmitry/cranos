use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::desktop_host_openai_hotpath::{WindowDescRefBuf, clamp_window_rect_px};
use cranos_runtime::host_desktop::{CatalogItem, CatalogKind, WindowDescriptorRef, WindowIdentity};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::desktop_bridge_fallback_live_bounds;
use cranos_runtime::surface::Binding;

use crate::desktop::{ALL_APPS, AppId, TOP_BAR_H, WinRect};
use crate::fb;
use crate::live_window;
use crate::sync::SpinMutex;
use crate::ui::UiShared;

use super::catalog::{append_container_catalog, catalog_matches_live};
use super::state::{BRIDGE, GRANT_ACTIVE_HINT, PENDING_HINT, PendingBridgeAction};

struct BspSyncScratch {
    visible: Vec<(AppId, WinRect)>,
    emitted_live: Vec<Binding>,
    pending_drain: Vec<PendingBridgeAction>,
}

impl BspSyncScratch {
    const fn new() -> Self {
        Self {
            visible: Vec::new(),
            emitted_live: Vec::new(),
            pending_drain: Vec::new(),
        }
    }
}

static BSP_SCRATCH: SpinMutex<BspSyncScratch> = SpinMutex::new(BspSyncScratch::new());

/// Runs on BSP once per desktop loop iteration:
/// 1. Drains pending focus/catalog/toast actions requested by bare-metal CranVR.
/// 2. Syncs generation-checked native + live-guest window descriptors and catalog entries when a
///    host desktop session grant is active (zero work when inactive).
pub fn sync_on_bsp(shared: &mut UiShared) -> bool {
    let grant_active = GRANT_ACTIVE_HINT.load(Ordering::Acquire);
    let has_pending = PENDING_HINT.swap(false, Ordering::AcqRel);
    if !grant_active && !has_pending {
        return false;
    }
    if grant_active {
        fb::sync_initial_desktop_snapshot_on_bsp();
    }

    let mut changed = false;
    if has_pending {
        let mut pending = {
            let mut scratch = BSP_SCRATCH.lock();
            core::mem::take(&mut scratch.pending_drain)
        };
        {
            let mut st = BRIDGE.lock();
            core::mem::swap(&mut st.pending, &mut pending);
        }
        let now = crate::cpu::now_nanos();
        for action in pending.drain(..) {
            match action {
                PendingBridgeAction::FocusNative { app, open_gen } => {
                    let w = shared.desktop.windows[app.index()];
                    if w.open && w.open_gen == open_gen {
                        shared.desktop.open_or_focus(app);
                        changed = true;
                    }
                }
                PendingBridgeAction::FocusLiveSurface(binding) => {
                    if live_window::focus_live_surface(binding) {
                        shared.desktop.open_or_focus(AppId::Guest);
                        changed = true;
                    }
                }
                PendingBridgeAction::CloseLiveSurface(binding) => {
                    let remaining_other = live_window::list_live_surfaces()
                        .iter()
                        .any(|s| s.binding != binding);
                    if live_window::close_binding(binding) {
                        if !remaining_other {
                            shared.desktop.close(AppId::Guest);
                        }
                        changed = true;
                    }
                }
                PendingBridgeAction::Ui(ui_action) => {
                    shared.actions.push(ui_action);
                    changed = true;
                }
                PendingBridgeAction::Toast(msg) => {
                    shared.desktop.show_toast(msg, now);
                    changed = true;
                }
            }
        }
        BSP_SCRATCH.lock().pending_drain = pending;
    }
    if !grant_active {
        if changed {
            shared.notify();
        }
        return changed;
    }

    let (disp_w, disp_h) = fb::screen_dims();
    if disp_w == 0 || disp_h == 0 {
        return changed;
    }
    let live_surfaces = live_window::list_live_surfaces();
    let v2_windows = live_window::v2_host_windows_for_bridge();
    let mut scratch_guard = BSP_SCRATCH.lock();
    let scratch = &mut *scratch_guard;
    shared.desktop.visible_rects_into(&mut scratch.visible);
    scratch.emitted_live.clear();
    let mut descs = WindowDescRefBuf::new();

    for (host_id, binding, title, rect) in &v2_windows {
        scratch.emitted_live.push(*binding);
        let Some(bounds) =
            clamp_window_rect_px(rect.x, rect.y, rect.w, rect.h, TOP_BAR_H, disp_w, disp_h)
        else {
            continue;
        };
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::HostWindow(*host_id),
            title: title.as_str(),
            owner: "Linux",
            bounds,
            isolated_surface: true,
        });
    }
    for &(app, rect) in scratch.visible.iter().rev() {
        let Some(bounds) =
            clamp_window_rect_px(rect.x, rect.y, rect.w, rect.h, TOP_BAR_H, disp_w, disp_h)
        else {
            continue;
        };
        if app == AppId::Guest {
            let common = live_window::common_binding();
            if let Some(fg) = live_surfaces
                .iter()
                .find(|live| Some(live.binding) == common)
                && !scratch.emitted_live.contains(&fg.binding)
            {
                scratch.emitted_live.push(fg.binding);
                descs.push(WindowDescriptorRef {
                    identity: WindowIdentity::LiveSurface(fg.binding),
                    title: fg.title.as_str(),
                    owner: "Linux",
                    bounds,
                    isolated_surface: true,
                });
            }
            continue;
        }
        let open_gen = shared.desktop.windows[app.index()].open_gen;
        if open_gen == 0 {
            continue;
        }
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::Native {
                app_index: app.index() as u8,
                open_gen,
            },
            title: app.title(),
            owner: "CranOS",
            bounds,
            isolated_surface: false,
        });
    }

    for surf in &live_surfaces {
        if scratch.emitted_live.contains(&surf.binding) {
            continue;
        }
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::LiveSurface(surf.binding),
            title: surf.title.as_str(),
            owner: "Linux",
            bounds: desktop_bridge_fallback_live_bounds(
                surf.size.0,
                surf.size.1,
                disp_w,
                disp_h,
                TOP_BAR_H as u32,
            ),
            isolated_surface: true,
        });
    }

    let mut native_open_mask = 0u32;
    for app in ALL_APPS {
        if app != AppId::Guest && shared.desktop.windows[app.index()].open {
            native_open_mask |= 1u32 << app.index();
        }
    }
    let entries = live_window::catalog();

    let mut st = BRIDGE.lock();
    st.policy.sync_windows_refs(descs.as_slice());
    if !catalog_matches_live(&st.catalog, native_open_mask, &entries, &live_surfaces) {
        st.catalog.clear();
        st.catalog.reserve(ALL_APPS.len() - 1 + entries.len());
        for app in ALL_APPS {
            if app == AppId::Guest {
                continue;
            }
            let running = (native_open_mask & (1u32 << app.index())) != 0;
            st.catalog.push(CatalogItem {
                id: String::from(app.native_catalog_id()),
                title: String::from(app.title()),
                detail: String::from(app.summary()),
                kind: CatalogKind::Native { running },
            });
        }
        append_container_catalog(&entries, &live_surfaces, &mut st.catalog);
    }
    drop(st);
    drop(descs);
    drop(scratch_guard);
    if changed {
        shared.notify();
    }
    changed
}
