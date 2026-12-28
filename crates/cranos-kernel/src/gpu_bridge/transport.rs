use alloc::string::String;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::card_link::{CardLink, PageOp as CardPageOp};
use cranos_runtime::gpu_protocol::Opcode;
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::host_nvenc::{HostNvencPool, HostPageOp};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::nvenc_bridge::NvencBridge;
use cranos_runtime::venus_bridge::VenusBridge;

use super::display::*;
use super::leases::*;
use super::state::*;

/// Returns `true` when the GPU-service VM should receive priority scheduling ticks.
///
/// Any live Venus client (`active_client_count() > 0`) communicates with `virgl_render_server`
/// through lockless shared-memory rings (`active_spans > 0`) without touching `0xD000_5000`, so
/// the GPU-service VM must alternate turns with app guests whenever clients are attached. When
/// idle, its `VMEXIT_HLT` handler yields back immediately.
pub fn service_needs_poll() -> bool {
    match &*lock_state_ro() {
        ServiceState::Active(svc) if svc.service_vm_alive => {
            svc.stopping
                || !svc.service_tx_buf.is_empty()
                || svc.card_link.has_pending_ops()
                || svc.host_nvenc.has_pending_ops()
                || svc.nvenc.has_pending_service_ops()
                || (!svc.stopping && svc.telemetry.has_pending())
                || svc
                    .bridge
                    .as_ref()
                    .is_none_or(VenusBridge::needs_service_poll)
        }
        _ => false,
    }
}

/// Cooperatively enqueues `OP_POLL_FENCES` for live clients with pending GPU fences.
pub fn poll_waiting_fences() {
    let now_ns = crate::cpu::now_nanos();
    let enqueued = if let ServiceState::Active(svc) = &mut *lock_state()
        && svc.service_vm_alive
        && !svc.stopping
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge
            .poll_waiting_fences_paced(now_ns, cranos_runtime::venus_bridge::FENCE_POLL_INTERVAL_NS)
            .unwrap_or(0)
            > 0
    } else {
        false
    };
    if enqueued {
        notify_service_tx_ready();
    }
}

pub(super) fn drain_service_tx_locked(svc: &mut ActiveService, dst: &mut [u8]) -> usize {
    let mut copied = 0usize;
    while copied < dst.len() {
        if svc.service_tx_buf.is_empty() && !svc.venus_tx_mid_frame {
            refill_service_tx_buf(svc);
        }
        if svc.service_tx_buf.is_empty() {
            if let Some(bridge) = svc.bridge.as_mut()
                && bridge.has_service_tx()
            {
                let n = bridge.drain_service_tx_into(&mut dst[copied..]);
                copied += n;
                svc.venus_tx_mid_frame = bridge.has_service_tx();
                if n == 0 {
                    break;
                }
                continue;
            }
            svc.venus_tx_mid_frame = false;
            break;
        }
        let rem = dst.len() - copied;
        let (front, back) = svc.service_tx_buf.as_slices();
        let take1 = front.len().min(rem);
        dst[copied..copied + take1].copy_from_slice(&front[..take1]);
        copied += take1;
        let take2 = back.len().min(rem - take1);
        if take2 > 0 {
            dst[copied..copied + take2].copy_from_slice(&back[..take2]);
            copied += take2;
        }
        svc.service_tx_buf.drain(..take1 + take2);
    }
    copied
}

/// Drains up to `dst.len()` bytes of framed requests destined for the GPU-service VM
/// (`0xD000_5000` RX) directly into `dst` without heap allocation, returning bytes written.
pub fn drain_service_tx_into(dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    drain_service_tx_locked(svc, dst)
}

/// Drains queued host->service frames into validated guest host-RAM segments `(host_addr, len)`
/// under a single lock acquisition for the direct `HC_GPU_SVC_RECV` hypercall path.
///
/// # Safety
/// Every `(host, len)` entry must point to writable guest RAM owned by the stopped calling vCPU.
pub unsafe fn drain_service_tx_into_raw(segs: &[(usize, usize)]) -> usize {
    if segs.is_empty() || !is_service_ready() || !service_port_ready() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    let mut total = 0usize;
    for &(host, len) in segs {
        if len == 0 {
            continue;
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
        let n = drain_service_tx_locked(svc, dst);
        total += n;
        if n < len {
            break;
        }
    }
    if total > 0 {
        SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
    }
    total
}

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

/// Returns `true` when reply bytes are queued for opt-in VR guest `grant`'s `0xD000_5000` RX ring.
#[inline]
pub fn has_guest_nvenc_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_NVENC_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.nvenc.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CNVG"` reply bytes directly into opt-in VR guest `grant`
/// without heap allocation, returning bytes written.
pub fn drain_guest_nvenc_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.nvenc.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CNVG"` request bytes from opt-in VR guest `grant`'s `0xD000_5000` TX queue.
pub fn push_guest_nvenc_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.nvenc.service_tx_count();
                let bridge_ref = svc.bridge.as_ref();
                let res = svc
                    .nvenc
                    .push_guest_rx(grant, bytes, |g, rh| live_nvenc_resource(bridge_ref, g, rh));
                if svc.nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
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

/// Returns `true` when at least one opt-in VR app guest is attached to `0xD000_6000`.
#[inline]
pub fn has_vr_bus_clients() -> bool {
    VR_BUS_CLIENT_COUNT.load(Ordering::Acquire) > 0
}

/// Returns `true` when `"CVRB"` host->guest bytes are queued for opt-in VR guest `grant`.
#[inline]
pub fn has_guest_vr_bus_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_VR_BUS_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.vr_bus.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CVRB"` host->guest bytes directly into `grant` without
/// heap allocation, returning bytes written.
pub fn drain_guest_vr_bus_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.vr_bus.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CVRB"` bytes from opt-in VR guest `grant`'s `0xD000_6000` TX queue.
/// Any malformed or overflowing frame immediately revokes `CNVG` op 7 authorization for `grant`.
pub fn push_guest_vr_bus_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => match svc.vr_bus.push_guest_rx(grant, bytes) {
                Ok(()) => Ok(()),
                Err(err) => {
                    let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                    Err(format_display_err("", &err))
                }
            },
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if has_any_smp_client_apic() {
        crate::smp::wake_bsp();
    }
    res
}
