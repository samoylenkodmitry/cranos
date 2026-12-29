use alloc::string::String;
use core::fmt::Write as _;

use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    GpuServiceActiveHeaderView, GpuServiceActiveMetricsView, write_gpu_service_active_metrics_into,
    write_gpu_service_active_prefix_into, write_gpu_service_fence_tail_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_parked_age_secs, gpu_bridge_resident_idle,
};
use cranos_runtime::live_surface_batch::{
    Bar1ConsoleJsonFields, DisplayClientJsonRow, FenceClientJsonRow, ParkedCardJsonRow,
    write_bar1_fields_json, write_display_client_json, write_fence_client_json,
    write_parked_card_json,
};
use cranos_runtime::venus_bridge::VenusBridge;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    DisplayCancelJsonView, write_display_cancel_json_into,
};

use super::super::state::{
    LAST_RENDERER_DRAIN, ServiceState, is_direct_gpu_active, is_service_dedicated_ap, lock_state,
    notify_service_tx_ready,
};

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
