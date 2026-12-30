use alloc::string::String;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::card_link::{CardLink, PageOp as CardPageOp};
use cranos_runtime::gpu_protocol::Opcode;
use cranos_runtime::host_nvenc::{HostNvencPool, HostPageOp};
use cranos_runtime::nvenc_bridge::NvencBridge;
use cranos_runtime::venus_bridge::VenusBridge;

use crate::gpu_bridge::display::DISPLAY_INVENTORY_EPOCH;
use crate::gpu_bridge::leases::READY_SHADERS;
use crate::gpu_bridge::state::{
    ActiveService, FENCE_POLL_QUIET_UNTIL_NS, ServiceState, drain_venus_invalidations,
    is_service_dedicated_ap, live_nvenc_resource, lock_state, maybe_begin_renderer_drain,
    notify_service_tx_ready, notify_smp_clients_with_ready_work,
};

/// Feeds incoming reply bytes from the GPU-service VM (`0xD000_5000` TX) into [`VenusBridge`]
/// and [`NvencBridge`], routing each decoded frame by its disjoint opcode/sequence namespace.
pub fn push_service_rx(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    unsafe { push_service_rx_raw(&[(bytes.as_ptr() as usize, bytes.len())]) }
}

/// Feeds one or more validated guest-memory reply segments under a single lock acquisition
/// for both `virtio-console` TX and the direct `HC_GPU_SVC_SEND` hypercall path.
///
/// # Safety
/// Every `(host, len)` entry must point to readable memory valid for the duration of the call.
pub unsafe fn push_service_rx_raw(segs: &[(usize, usize)]) -> Result<(), String> {
    if segs.is_empty() {
        return Ok(());
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return Ok(());
    };
    let before_ready = svc
        .bridge
        .as_ref()
        .map_or(0, VenusBridge::ready_completion_count);
    let before_nvenc_tx = svc.nvenc.total_guest_tx_bytes();
    let before_host_events = svc.host_nvenc.event_count();
    let mut first_err: Option<String> = None;
    let mut verify_bar1_after_unlock: Option<Option<(Range<u64>, u64)>> = None;
    let mut wake_service_after_rx = false;
    let mut woke_card = false;
    let mut dec = core::mem::take(&mut svc.service_rx_decoder);
    let rx_res = (|| -> Result<(), String> {
        for &(host, len) in segs {
            if len > 0 {
                let bytes = unsafe { core::slice::from_raw_parts(host as *const u8, len) };
                dec.push_bytes(bytes)?;
            }
        }
        while let Some(()) = dec.try_next_frame(|frame| {
            if CardLink::is_card_frame(&frame.header) {
                let had_msg = svc.card_link.pending_message();
                let ActiveService {
                    bridge, card_link, ..
                } = &mut **svc;
                let res = card_link.handle_ref(frame, |op| match op {
                    CardPageOp::Reserve(id, ranges) => match bridge.as_mut() {
                        Some(b) => b.card_spans(id, Some(ranges)),
                        None => Err(String::from("GPU-service bridge missing for card pin")),
                    },
                    CardPageOp::Release(id) => {
                        if let Some(b) = bridge.as_mut() {
                            let _ = b.card_spans(id, None);
                        }
                        Ok(())
                    }
                });
                woke_card = true;
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if !had_msg && svc.card_link.has_message() {
                    wake_service_after_rx = true;
                }
                if maybe_begin_renderer_drain(svc) {
                    wake_service_after_rx = true;
                }
                return Ok(());
            }
            if HostNvencPool::is_host_nvenc_frame(&frame.header) {
                let before_tx = svc.host_nvenc.service_tx_count();
                let ActiveService {
                    bridge, host_nvenc, ..
                } = &mut **svc;
                let res = host_nvenc.handle_service_frame_ref(frame, |op| match op {
                    HostPageOp::Reserve {
                        channel,
                        slot_id,
                        slot_generation,
                        host_ranges,
                    } => match bridge.as_mut() {
                        Some(b) => b.reserve_host_slot_spans(
                            channel,
                            slot_id,
                            slot_generation,
                            host_ranges,
                        ),
                        None => Err(String::from("GPU-service bridge missing for host slot pin")),
                    },
                    HostPageOp::Release {
                        channel,
                        slot_id,
                        slot_generation,
                    } => {
                        if let Some(b) = bridge.as_mut() {
                            b.release_host_slot_spans(channel, slot_id, slot_generation);
                        }
                        Ok(())
                    }
                });
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if svc.host_nvenc.service_tx_count() > before_tx {
                    wake_service_after_rx = true;
                }
                if maybe_begin_renderer_drain(svc) {
                    wake_service_after_rx = true;
                }
                return Ok(());
            }
            if NvencBridge::is_nvenc_service_frame(frame.header.opcode, frame.header.seq) {
                let bridge_ref = svc.bridge.as_ref();
                if let Err(err) = svc
                    .nvenc
                    .handle_service_frame_ref(frame, |g, rh| live_nvenc_resource(bridge_ref, g, rh))
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                return Ok(());
            }
            if frame.header.opcode == Opcode::GpuTelemetry && frame.header.client_generation == 0 {
                if let Err(err) = svc
                    .telemetry
                    .handle_reply_ref(frame, crate::cpu::now_nanos())
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                return Ok(());
            }
            let is_hello = frame.header.opcode == Opcode::Hello;
            let is_drain = frame.header.opcode == Opcode::RendererDrain;
            let is_shaders = frame.header.opcode == Opcode::ShadersTake;
            if is_shaders {
                // The service waits for the request for the next part.
                wake_service_after_rx = true;
            }
            if let Some(bridge) = svc.bridge.as_mut() {
                let was_ready = bridge.is_service_ready();
                let had_display_query = is_hello && bridge.has_pending_display_query();
                if is_drain {
                    bridge.waiting_for_renderers(crate::cpu::now_nanos());
                }
                if let Err(err) = bridge.handle_service_frame_ref(frame)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if is_shaders && let Some(set) = bridge.take_ready_shaders() {
                    READY_SHADERS.lock().push(set);
                }
                if had_display_query
                    && !bridge.has_pending_display_query()
                    && bridge.displays().is_some()
                {
                    DISPLAY_INVENTORY_EPOCH.fetch_add(1, Ordering::Release);
                }
                if is_hello && let Some(hello) = bridge.hello() {
                    svc.nvenc.set_nvenc_available(hello.nvenc_available);
                    svc.host_nvenc.set_nvenc_available(hello.nvenc_available);
                    if !was_ready
                        && bridge.is_service_ready()
                        && !svc.stopping
                        && svc.service_vm_alive
                    {
                        verify_bar1_after_unlock = Some(svc.raw_bar1.clone());
                    }
                }
            }
            drain_venus_invalidations(svc);
            Ok(())
        })? {}
        Ok(())
    })();
    svc.service_rx_decoder = dec;
    rx_res?;
    let after_ready = svc
        .bridge
        .as_ref()
        .map_or(0, VenusBridge::ready_completion_count);
    let after_nvenc_tx = svc.nvenc.total_guest_tx_bytes();
    let woke_host_vr = woke_card
        || svc.host_nvenc.event_count() > before_host_events
        || (!svc.vr_bus_peers.is_empty() && after_nvenc_tx > before_nvenc_tx);
    let woke_guest = after_ready > before_ready || after_nvenc_tx > before_nvenc_tx;
    if woke_guest {
        svc.guest_reply_epoch = svc.guest_reply_epoch.wrapping_add(1);
    }
    let run_on_bsp = !is_service_dedicated_ap();
    if let Some(raw_bar1) = verify_bar1_after_unlock {
        if run_on_bsp {
            drop(guard);
            crate::fb::try_verify_service_bar1_console(raw_bar1);
        } else {
            if let ServiceState::Active(svc) = &mut *guard {
                svc.pending_bar1_verify = Some(raw_bar1);
            }
            drop(guard);
            crate::smp::wake_bsp();
        }
    } else {
        drop(guard);
    }
    FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
    if wake_service_after_rx {
        notify_service_tx_ready();
    }
    if woke_host_vr && is_service_dedicated_ap() {
        crate::smp::wake_bsp();
    }
    if woke_guest {
        notify_smp_clients_with_ready_work();
    }
    if let Some(err) = first_err {
        Err(err)
    } else {
        Ok(())
    }
}
