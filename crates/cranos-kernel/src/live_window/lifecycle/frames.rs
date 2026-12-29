use crate::cpu;
use crate::live_window::windows;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{Binding, CLOSE};

pub fn record_render(owner: Binding, backend: Backend, stats: Stats) {
    if let Some(w) = windows().find(owner) {
        w.render = Some((backend, stats));
    }
}

/// This is surface format conversion only. The application owns rendering.
pub fn import_xrgb(id: Binding, width: u32, height: u32, pixels: &mut [u8]) {
    let Some(first_gpu) = windows().find(id).map(|w| w.gpu_imports == 0) else {
        return;
    };
    let start = cpu::now_nanos();
    let gpu = crate::nvgpu_ui::is_ready()
        && crate::vram_arbiter::can_submit_ui_gpu()
        && crate::nvgpu_exec::with_compute(|st| st.import_xrgb(pixels, width, height, first_gpu))
            .unwrap_or_else(|err| {
                crate::kprintln!("[surface] {err}, switching to CPU conversion");
                false
            });
    if !gpu {
        cranos_runtime::surface::convert_xrgb(pixels);
    }
    let elapsed_us = cpu::now_nanos().saturating_sub(start) / 1000;
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        if gpu {
            w.gpu_imports += 1;
        } else {
            w.cpu_imports += 1;
        }
        w.import_us = elapsed_us;
    }
}

fn publish_imported(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
    venus: bool,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    let now = cpu::now_nanos();
    if !w.channel.publish(id, width, height, pixels, now) {
        return false;
    }
    w.cpu_imports += 1;
    if venus {
        w.venus_imports += 1;
    }
    w.import_us = now.saturating_sub(start) / 1000;
    true
}

/// A direct Venus import still uses the CPU to snapshot the GPU output.
pub fn publish_venus(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
) -> bool {
    publish_imported(id, width, height, pixels, start, true)
}

/// Publishes an XRGB frame already converted to RGBA on a dedicated SMP AP core.
pub fn publish_cpu_xrgb(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
) -> bool {
    publish_imported(id, width, height, pixels, start, false)
}

pub fn publish(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
    windows().find(id).is_some_and(|w| {
        w.channel
            .publish(id, width, height, pixels, cpu::now_nanos())
    })
}

pub fn mark(id: Binding, words: [u64; 3]) -> bool {
    windows()
        .find(id)
        .is_some_and(|w| w.channel.mark(id, words, cpu::now_nanos()))
}

pub fn rejected(id: Binding) {
    if let Some(w) = windows().find(id) {
        w.channel.reject();
    }
}

pub fn poll(id: Binding) -> Option<u64> {
    let mut slot = windows();
    let w = slot.find(id)?;
    let now = cpu::now_nanos();
    w.alive_ns = now;
    // A program can bring its own display program. The one of the session ends too.
    if w.ending && w.channel.queued() == 0 {
        if w.bridge_closes {
            w.channel.push(id, CLOSE, 1, 0, now);
        } else {
            // It cannot tell how many windows it has. Without a picture it has none.
            w.ignores_end = w.channel.frames == 0;
        }
    }
    let ev = w.channel.poll(id, now);
    // Polling an empty input queue only means the bridge is idle. Give
    // the X server and client time to handle a delivered event on this
    // single vCPU. A normal scheduler checkpoint still occurs every poll.
    w.idle_until =
        cranos_runtime::surface::poll_deadline(&mut w.active_until, now, w.channel.frames, ev);
    Some(ev)
}

pub fn sleeping(instance: u64, app: bool) -> bool {
    let id = {
        let slots = windows();
        let Some(w) = slots
            .items
            .iter()
            .chain(&slots.hidden)
            .find(|w| w.channel.id.instance == instance && w.is_app_window() == app)
        else {
            return false;
        };
        if w.channel.queued() != 0
            || w.v2.has_pending_events()
            || !w.open_inbox.is_empty()
            || cpu::now_nanos() >= w.idle_until
        {
            return false;
        }
        w.channel.id
    };
    !crate::net::guest::readable(id)
        && !crate::net::usb::readable(id)
        && !crate::gpu_bridge::guest_needs_wakeup(id)
}
