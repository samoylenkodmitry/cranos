use super::vr_bus::DRM_SCANOUT_SG_SCRATCH;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::gpu_service::{ClientGrant, RevocationId};
use cranos_runtime::host_nvenc::write_scatter_gather_rows;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    GpuServiceActiveHeaderView, GpuServiceActiveMetricsView, write_gpu_service_active_metrics_into,
    write_gpu_service_active_prefix_into, write_gpu_service_fence_tail_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_parked_age_secs, gpu_bridge_resident_idle,
};
use cranos_runtime::live_surface_batch::{
    Bar1ConsoleJsonFields, DisplayClientJsonRow, FenceClientJsonRow, MAX_RETAINED_SG_RANGES,
    ParkedCardJsonRow, ScatterGatherIndex, write_bar1_fields_json, write_display_client_json,
    write_fence_client_json, write_parked_card_json,
};
use cranos_runtime::venus_bridge::{GuestCompletion, GuestNptAction, VenusBridge};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    DisplayCancelJsonView, write_display_cancel_json_into, write_invalid_connector_err_into,
};

use super::state::*;

pub(super) static LAST_VENUS_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);

/// Nanosecond timestamp of the most recent Venus guest frame or Vulkan command submission.
/// Background LLM GPU re-upload yields while programs actively draw ("windows go first").
pub fn last_venus_present_ns() -> u64 {
    LAST_VENUS_ACTIVITY_NS.load(Ordering::Relaxed)
}

#[inline]
pub(super) fn record_venus_activity() {
    LAST_VENUS_ACTIVITY_NS.store(crate::cpu::now_nanos(), Ordering::Relaxed);
}

/// Copy an already fenced transfer buffer into private host memory. No
/// guest pointer escapes this VM exit. The bridge lock pins the service
/// arena and excludes revocation through the last read.
pub fn copy_frame(
    grant: ClientGrant,
    address: u64,
    output: &mut [u8],
    translate: impl FnMut(u64) -> Option<(u64, u64)>,
) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    if !svc.service_vm_alive || svc.stopping {
        return false;
    }
    let Some(ranges) = svc
        .bridge
        .as_ref()
        .and_then(|b| b.mapped_ram(grant, address, output.len(), translate))
    else {
        return false;
    };
    let mut remaining = output;
    for range in ranges {
        let len = (range.end - range.start) as usize;
        let (part, rest) = remaining.split_at_mut(len);
        // Only live, identity-mapped service RAM passed mapped_ram. The
        // private destination cannot alias the guest arena.
        unsafe { core::ptr::copy_nonoverlapping(range.start as *const u8, part.as_mut_ptr(), len) };
        remaining = rest;
    }
    let ok = remaining.is_empty();
    if ok {
        record_venus_activity();
    }
    ok
}

/// Submits one VirtIO-GPU `controlq` request from an isolated Venus app guest.
pub fn submit_guest_cmd(
    grant: ClientGrant,
    token: u16,
    req_bytes: &[u8],
    resp_cap: usize,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let (res, grew) = {
                    let bridge = svc
                        .bridge
                        .as_mut()
                        .ok_or_else(|| String::from("GPU-service bridge not initialized"))?;
                    let before = bridge.service_tx_len();
                    let res = bridge.submit_guest_cmd(grant, token, req_bytes, resp_cap);
                    (res, bridge.service_tx_len() > before)
                };
                if grew {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    record_venus_activity();
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                drain_venus_invalidations(svc);
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Takes the most recent bridge-level service error detail for kernel diagnostics.
pub fn take_last_error() -> Option<String> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_last_error(),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response or forced NPT unmap action for `grant`.
#[expect(dead_code)]
pub fn pop_guest_completion(grant: ClientGrant) -> Option<GuestCompletion> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion(grant),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller buffer `dst` without allocating.
pub fn pop_guest_completion_into(
    grant: ClientGrant,
    dst: &mut [u8],
) -> Option<(u16, usize, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion_into(grant, dst),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller-owned `reply_dst` (reusing its
/// buffer capacity for zero steady-state allocations), returning `(token, npt_action)`.
pub fn pop_guest_completion_into_vec(
    grant: ClientGrant,
    reply_dst: &mut Vec<u8>,
) -> Option<(u16, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc
            .bridge
            .as_mut()?
            .pop_guest_completion_vec(grant, reply_dst),
        ServiceState::Idle => None,
    }
}

/// Confirms guest NPT unmap + TLB flush so the supervisor can release its pinned blob.
pub fn confirm_guest_npt_unmapped(rev_id: RevocationId) {
    let mut wake = false;
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        let before = bridge.service_tx_len();
        let _ = bridge.confirm_guest_npt_unmapped(rev_id);
        wake = bridge.service_tx_len() > before;
    }
    if wake {
        notify_service_tx_ready();
    }
}

/// Permanently quarantines host physical pages if guest NPT unmap failed.
pub fn quarantine_guest_npt_unmap(rev_id: RevocationId) {
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge.quarantine_guest_npt_unmap(rev_id);
    }
}

/// Returns an owned snapshot of the GPU service's physical DRM display connectors, if active.
///
/// Callers cache this snapshot on explicit refresh/open rather than invoking it during UI repaints.
pub fn display_outputs_snapshot() -> Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>
{
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) => svc
            .bridge
            .as_ref()
            .and_then(|bridge| bridge.displays().cloned()),
        ServiceState::Idle => None,
    }
}

pub(super) static DISPLAY_INVENTORY_EPOCH: AtomicU64 = AtomicU64::new(0);
pub(super) static DRM_SCANOUT_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static LAST_DRM_BLIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_DRM_CONTENT_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
pub(super) static LAST_DRM_CURSOR_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);

/// Monotonic counter incremented whenever the GPU service publishes fresh display inventory.
pub fn display_inventory_epoch() -> u64 {
    DISPLAY_INVENTORY_EPOCH.load(Ordering::Acquire)
}

/// Enqueues a non-blocking live display inventory refresh (`HELLO` with `DISPLAY_QUERY`) on
/// the active GPU service so hotplugged monitors and unprobed connectors populate fresh modes.
pub fn request_display_refresh() -> bool {
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
            && bridge.is_service_ready()
        {
            let before = bridge.service_tx_len();
            if matches!(bridge.request_display_refresh(), Ok(true))
                && bridge.service_tx_len() > before
            {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        notify_service_tx_ready();
    }
    wake
}

pub(super) fn reset_drm_scanout_state() {
    DRM_SCANOUT_ACTIVE.store(false, Ordering::Release);
    LAST_DRM_BLIT_NS.store(0, Ordering::Release);
    LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
    LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
}

pub(super) fn write_scatter_gather_pixel_indexed(
    sg: &ScatterGatherIndex,
    byte_offset: usize,
    px: u32,
) {
    if let Some(phys) = sg.resolve_span(byte_offset, 4) {
        let dst = phys as *mut u8;
        // SAFETY: `sg` ranges were validated by `validate_host_slot_pfn_runs` as WB
        // GPU-service RAM and `HOST_SLOT_ACTIVE_WRITERS` pins VM RAM across the write.
        unsafe {
            core::ptr::copy_nonoverlapping(px.to_le_bytes().as_ptr(), dst, 4);
        }
    }
}

/// Enqueues a non-blocking DRM/KMS mode change on the active GPU service (`OP_DISPLAY_SET_MODE`).
pub fn request_display_mode(
    name: &str,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout: cranos_runtime::system_config::DisplayLayout,
) -> Result<(), String> {
    let (conn_type, conn_index) =
        cranos_runtime::gpu_protocol::displays::parse_connector_name(name).ok_or_else(|| {
            let mut err = String::with_capacity(36 + name.len());
            write_invalid_connector_err_into(&mut err, name);
            err
        })?;
    let (gw, gh) = crate::fb::screen_dims();
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if !svc.service_vm_alive || svc.stopping {
                    Err(String::from("GPU service is stopping"))
                } else if let Some(bridge) = svc.bridge.as_mut() {
                    if !bridge.is_service_ready() {
                        Err(String::from("GPU service is still initializing"))
                    } else {
                        let before = bridge.service_tx_len();
                        if enabled
                            && gw > 0
                            && gh > 0
                            && bridge.display_scanout_ready().is_none()
                            && !bridge.display_scanout_setup_inflight()
                        {
                            let _ = bridge.request_display_scanout_setup(gw, gh, gw * 4);
                        }
                        let r = bridge.request_display_set_mode(
                            conn_type,
                            conn_index,
                            width,
                            height,
                            millihz,
                            enabled,
                            layout.wire_bits(),
                        );
                        if bridge.service_tx_len() > before {
                            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                            wake = true;
                        }
                        r.map(|_| ())
                    }
                } else {
                    Err(String::from("GPU bridge unavailable"))
                }
            }
            ServiceState::Idle => Err(String::from(
                "GPU service is idle — click Refresh Displays to start it first",
            )),
        }
    };
    if wake {
        notify_service_tx_ready();
    }
    res
}

/// Drains the completed `OP_DISPLAY_SET_MODE` reply from the GPU service, if ready.
pub fn take_display_mode_result()
-> Option<Result<Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>, String>> {
    let res = match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_display_modeset_result(),
        ServiceState::Idle => None,
    };
    if let Some(Ok(Some(ref inv))) = res {
        let any_active = inv.items.iter().any(|o| o.crtc != 0);
        DRM_SCANOUT_ACTIVE.store(any_active, Ordering::Release);
        LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
        LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
        if any_active {
            LAST_DRM_BLIT_NS.store(0, Ordering::Release);
            present_drm_displays_if_active(0);
        }
    }
    res
}

/// Streams the live CranOS desktop shadow framebuffer into the pinned GPU-service DRM scanout
/// buffer and triggers a non-blocking `OP_DISPLAY_SCANOUT_BLIT` to every active CRTC (`eDP-1` +
/// external HDMI/DP outputs). Zero-cost atomic early-out when DRM KMS scanout is inactive or
/// when neither desktop pixels nor cursor state changed since the last scanout blit.
pub fn present_drm_displays_if_active(now_ns: u64) {
    if !DRM_SCANOUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let content_seq = crate::fb::content_seq();
    let cursor_seq = crate::fb::cursor_snapshot().seq;
    if now_ns != 0 {
        if content_seq == LAST_DRM_CONTENT_SEQ.load(Ordering::Acquire)
            && cursor_seq == LAST_DRM_CURSOR_SEQ.load(Ordering::Acquire)
        {
            return;
        }
        let prev = LAST_DRM_BLIT_NS.load(Ordering::Acquire);
        if now_ns.saturating_sub(prev) < 16_000_000 {
            return;
        }
    }
    let mut sg = core::mem::take(&mut *DRM_SCANOUT_SG_SCRATCH.lock());
    let dims = {
        let guard = lock_state_ro();
        match &*guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                if let Some(bridge) = svc.bridge.as_ref()
                    && !bridge.display_scanout_blit_inflight()
                    && let Some(((w, h, pitch), ranges)) = bridge.display_scanout_ready()
                    && sg.rebuild_from(ranges)
                {
                    HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                    Some((w, h, pitch))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let Some((dst_w, dst_h, dst_pitch)) = dims else {
        sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
        *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
        return;
    };
    struct ScanoutWriterGuard;
    impl Drop for ScanoutWriterGuard {
        fn drop(&mut self) {
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _writer_guard = ScanoutWriterGuard;
    let copied = crate::fb::with_shadow_bytes(|sw, sh, sstride, sbytes| {
        if sw != dst_w || sh != dst_h {
            return false;
        }
        write_scatter_gather_rows(
            sg.ranges(),
            dst_pitch,
            dst_h,
            (sw as usize) * 4,
            sstride,
            sbytes,
            |phys_addr, chunk| {
                // SAFETY: `validate_host_slot_pfn_runs` verified every range lies in WB
                // GPU-service RAM and `_writer_guard` prevents VM RAM reclamation during copy.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        phys_addr as *mut u8,
                        chunk.len(),
                    );
                }
            },
        )
        .is_ok()
    })
    .unwrap_or(false);
    if copied {
        let pitch_usize = dst_pitch as usize;
        crate::fb::for_each_cursor_pixel(|px, py, color| {
            if px < dst_w && py < dst_h {
                let off = (py as usize)
                    .saturating_mul(pitch_usize)
                    .saturating_add((px as usize).saturating_mul(4));
                write_scatter_gather_pixel_indexed(&sg, off, color);
            }
        });
    }
    drop(_writer_guard);
    sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
    *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
    if !copied {
        return;
    }
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
        {
            let before = bridge.service_tx_len();
            if bridge.request_display_scanout_blit().is_ok() && bridge.service_tx_len() > before {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        LAST_DRM_CONTENT_SEQ.store(content_seq, Ordering::Release);
        LAST_DRM_CURSOR_SEQ.store(cursor_seq, Ordering::Release);
        LAST_DRM_BLIT_NS.store(
            if now_ns != 0 {
                now_ns
            } else {
                crate::cpu::now_nanos()
            },
            Ordering::Release,
        );
        notify_service_tx_ready();
    }
}

/// JSON diagnostic summary of the on-demand GPU-service micro-VM and Venus bridge.
pub fn status_json() -> String {
    let bar1 = crate::fb::bar1_console_diag();
    let dedicated_ap = is_service_dedicated_ap();
    let direct_gpu = is_direct_gpu_active();
    let drain = *LAST_RENDERER_DRAIN.lock();
    let bar1_fields = Bar1ConsoleJsonFields {
        dedicated_ap,
        direct_gpu,
        last_renderer_drain: drain,
        writes_allowed: bar1.writes_allowed,
        shift_bytes: bar1.shift_bytes,
        top_shadow: bar1.top_shadow,
        top_pixel: bar1.top_pixel,
        mid_shadow: bar1.mid_shadow,
        mid_pixel: bar1.mid_pixel,
    };
    let mut out = String::with_capacity(1024);
    let mut wake_service = false;
    let prepared = crate::kept_cards::prepared();
    {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Idle => {
                out.push_str(
                    r#"{"active":false,"ready":false,"resident_idle":false,"clients":0,"active_spans":0,"pending_unmaps":0,"display_outputs":null,"gpu_telemetry_state":"idle","gpu_telemetry":null"#,
                );
                write_bar1_fields_json(&mut out, &bar1_fields);
                out.push('}');
            }
            ServiceState::Active(svc) => {
                let notifications = svc
                    .bridge
                    .as_ref()
                    .map_or(0, VenusBridge::fence_notifications);
                let service_polls = svc
                    .bridge
                    .as_ref()
                    .map_or(0, VenusBridge::service_fence_polls);
                let display_copies = svc.bridge.as_ref().map_or(0, VenusBridge::display_copies);
                let (
                    ready,
                    clients,
                    spans,
                    unmaps,
                    waiting_fences,
                    inflight,
                    queued,
                    tx_bytes,
                    ready_completions,
                ) = match svc.bridge.as_ref() {
                    Some(b) => (
                        b.is_service_ready(),
                        b.active_client_count(),
                        b.active_page_span_count(),
                        b.pending_unmap_span_count(),
                        b.has_waiting_fences(),
                        b.inflight_op_count(),
                        b.queued_cmd_count(),
                        b.service_tx_len() + svc.service_tx_buf.len(),
                        b.ready_completion_count(),
                    ),
                    None => (false, 0, 0, 0, false, 0, 0, svc.service_tx_buf.len(), 0),
                };
                let host_nvenc_pins = svc.host_nvenc.pinned_span_count();
                let host_nvenc_frames = svc.host_nvenc.total_completed_frames();
                let card_open = !svc.card_link.is_closed();
                let card_lost = svc.card_link.is_lost();
                let resident_idle =
                    gpu_bridge_resident_idle(svc.service_vm_alive, svc.stopping, svc.refcount);
                let now = crate::cpu::now_nanos();
                if svc.service_vm_alive
                    && !svc.stopping
                    && ready
                    && svc.telemetry.maybe_enqueue(now)
                {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake_service = true;
                }
                let telemetry_state = svc.telemetry.state_label();
                write_gpu_service_active_prefix_into(
                    &mut out,
                    &GpuServiceActiveHeaderView {
                        alive: svc.service_vm_alive,
                        stopping: svc.stopping,
                        ready,
                        resident_idle,
                        nvenc_available: svc.nvenc.is_nvenc_available(),
                        host_vr_refs: svc.host_vr_refs,
                        host_nvenc_pins,
                        host_nvenc_frames,
                        card_open,
                        card_lost,
                        refcount: svc.refcount,
                        clients,
                    },
                );
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for card in bridge.parked() {
                        if !first {
                            out.push(',');
                        }
                        first = false;
                        write_parked_card_json(
                            &mut out,
                            &ParkedCardJsonRow {
                                program: &card.program,
                                seconds: gpu_bridge_parked_age_secs(now, card.since_ns),
                                blob_bytes: card.blob_bytes,
                                prepared: prepared.contains(&card.program),
                            },
                        );
                    }
                }
                write_gpu_service_active_metrics_into(
                    &mut out,
                    &GpuServiceActiveMetricsView {
                        active_spans: spans,
                        pending_unmaps: unmaps,
                        waiting_fences,
                        inflight,
                        queued,
                        tx_bytes,
                        ready_completions,
                        display_copies,
                    },
                );
                if let Some(outputs) = svc.bridge.as_ref().and_then(|bridge| bridge.displays()) {
                    outputs.append_json_into(&mut out);
                } else {
                    out.push_str("null");
                }
                out.push_str(r#","display_clients":["#);
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for &(id, grant) in &svc.client_bindings {
                        if let Some(copies) = bridge.client_display_copies(grant) {
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            write_display_client_json(
                                &mut out,
                                &DisplayClientJsonRow {
                                    instance: id.instance,
                                    surface_id: id.surface,
                                    generation: grant.client_generation,
                                    copies,
                                },
                            );
                        }
                    }
                }
                out.push_str(r#"],"last_display_cancel":"#);
                let display_cancel = svc.last_display_cancel.map(|hit| DisplayCancelJsonView {
                    instance: hit.id.instance,
                    surface_id: hit.id.surface,
                    generation: hit.generation,
                    seq: hit.seq,
                    copies: hit.copies,
                    renderer_pending: hit.renderer_pending,
                });
                write_display_cancel_json_into(&mut out, display_cancel.as_ref());
                out.push_str(r#","fence_clients":["#);
                if let Some(bridge) = svc.bridge.as_ref() {
                    let mut first = true;
                    for &(_, grant) in &svc.client_bindings {
                        if let Some(f) = bridge.fence_stats(grant) {
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            write_fence_client_json(
                                &mut out,
                                &FenceClientJsonRow {
                                    generation: grant.client_generation,
                                    fused: f.fused,
                                    split: f.split,
                                    empty: f.empty,
                                    polls: f.polls,
                                    notifications: f.notifications,
                                    acks: f.acknowledgements,
                                    ack_ns: f.ack_ns,
                                    retired: f.retired,
                                    retire_ns: f.retire_ns,
                                    max_retire_ns: f.max_retire_ns,
                                    dequeued: f.dequeued,
                                    dequeue_ns: f.dequeue_ns,
                                    max_dequeue_ns: f.max_dequeue_ns,
                                },
                            );
                        }
                    }
                }
                write_gpu_service_fence_tail_into(
                    &mut out,
                    service_polls,
                    notifications,
                    svc.last_unmap_cancel
                        .map(|(id, rev)| (id.instance, id.surface, rev.0)),
                    telemetry_state,
                );
                svc.telemetry.write_json(now, &mut out);
                write_bar1_fields_json(&mut out, &bar1_fields);
                out.push('}');
            }
        }
    }
    if wake_service {
        notify_service_tx_ready();
    }
    out
}

/// Runs the in-kernel `GpuServiceBar1Coordinator` teardown/re-attach race selftest and verifies
/// live host framebuffer BAR1 scanout parity for `POST /gpu/service/bar1_race_selftest`.
pub fn bar1_race_selftest_json() -> String {
    use core::fmt::Write as _;

    let report = cranos_runtime::bar1_console::run_bar1_teardown_race_selftest();
    let bar1 = crate::fb::bar1_console_diag();
    let teardown_suspended = crate::fb::is_bar1_teardown_suspended();
    let slot_busy = crate::tools::is_gpu_service_slot_busy();
    let service_resident_alive = matches!(
        &*lock_state(),
        ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping && svc.failed.is_none()
    );
    let verdict = cranos_runtime::bar1_console::evaluate_bar1_selftest_live_health(
        &cranos_runtime::bar1_console::Bar1SelftestLiveProbe {
            selftest_ok: report.ok,
            writes_allowed: bar1.writes_allowed,
            teardown_suspended,
            slot_busy,
            service_resident_alive,
            shift_bytes: bar1.shift_bytes,
            top_shadow: bar1.top_shadow,
            top_pixel: bar1.top_pixel,
            mid_shadow: bar1.mid_shadow,
            mid_pixel: bar1.mid_pixel,
        },
    );
    let mut out = String::with_capacity(416);
    let _ = write!(
        out,
        "{{\"ok\":{},\"selftest_ok\":{},\"directed_cases_passed\":{},\"interleaving_steps\":{},\"spawn_cycles\":{},\"stale_releases_ignored\":{},\"wait_yields_enforced\":{},\"stranded_teardown_count\":{},\"bar1_writes_allowed\":{},\"bar1_teardown_suspended\":{},\"bar1_shift_bytes\":{},\"slot_busy\":{},\"service_alive\":{},\"pixels_match\":{}}}",
        verdict.ok,
        report.ok,
        report.directed_cases_passed,
        report.interleaving_steps,
        report.spawn_cycles,
        report.stale_releases_ignored,
        report.wait_yields_enforced,
        report.stranded_teardown_count,
        bar1.writes_allowed,
        teardown_suspended,
        bar1.shift_bytes,
        slot_busy,
        service_resident_alive,
        verdict.pixels_match,
    );
    out
}
