use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::usb_uvc::{UvcReplayDevice, UvcReplayRecording, parse_uvc_config};

use crate::kprintln;

pub(super) static NEXT_USB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
const MAX_UVC_REPLAY_DEVICES: usize = 2;
pub(in crate::xhci) static UVC_REPLAY_DEVICES: crate::sync::SpinMutex<Vec<UvcReplayDevice>> =
    crate::sync::SpinMutex::new(Vec::new());

pub(crate) fn attach_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let dev = UvcReplayDevice::from_recording(instance_id, recording)
        .map_err(|_| String::from("invalid UVC replay recording"))?;
    let summary = (
        dev.instance_id,
        dev.vendor_id,
        dev.product_id,
        dev.parsed_uvc.vs_interface,
        dev.step_count(),
    );
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == dev.vendor_id && d.product_id == dev.product_id)
    {
        *existing = dev;
    } else if slots.len() >= MAX_UVC_REPLAY_DEVICES {
        return Err(String::from("UVC replay slot limit reached"));
    } else {
        slots.push(dev);
    }
    kprintln!(
        "[xhci] Attached recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
        summary.1,
        summary.2,
        summary.0,
        summary.3,
        summary.4,
    );
    Ok(summary)
}

pub(crate) fn disconnect_uvc_replay(instance_id: Option<u64>) -> Result<u64, String> {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let target = match instance_id {
        Some(id) => slots.iter_mut().find(|d| d.instance_id == id),
        None => slots.iter_mut().find(|d| d.connected),
    }
    .ok_or_else(|| String::from("no matching connected UVC replay camera"))?;
    target.inject_disconnect();
    let id = target.instance_id;
    kprintln!(
        "[xhci] Injected mid-stream USB disconnect on UVC replay camera instance={}",
        id
    );
    Ok(id)
}

pub(crate) fn reconnect_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let new_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == recording.vendor_id && d.product_id == recording.product_id)
    {
        let _ = parse_uvc_config(&recording.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        let steps_len = recording.steps.len();
        existing.raw_config_desc = recording.raw_config_desc;
        existing.parsed_uvc = parse_uvc_config(&existing.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        existing.reconnect_with_steps(new_id, recording.steps);
        let vs_iface = existing.parsed_uvc.vs_interface;
        let vid = existing.vendor_id;
        let pid = existing.product_id;
        kprintln!(
            "[xhci] Reconnected recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
            vid,
            pid,
            new_id,
            vs_iface,
            steps_len,
        );
        return Ok((new_id, vid, pid, vs_iface, steps_len));
    }
    drop(slots);
    attach_uvc_replay(recording)
}

pub(crate) fn detach_uvc_replay_all() -> usize {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let n = slots.len();
    slots.clear();
    n
}
