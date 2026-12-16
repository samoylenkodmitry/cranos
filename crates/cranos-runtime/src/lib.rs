#![no_std]
extern crate alloc;
pub mod ap_service;
pub mod application;
pub mod audio;
pub mod bar1_console;
pub mod block_volume;
pub mod builder;
pub mod elf;
pub mod files;
pub mod gpu_protocol;
pub mod gpu_service;
pub mod host_desktop;
pub mod host_nvenc;
pub mod nvenc_bridge;
pub mod venus_bridge;
pub mod video_meter;
pub mod vr_bus;
pub mod vr_presentation;
pub mod guest;
pub mod guest_memory;
pub mod guest_net;
pub mod hid_mouse;
pub mod interactive;
pub mod iommu_domain;
pub mod lifecycle;
pub mod linux_app;
#[cfg(target_os = "zkvm")]
mod math;
pub mod mp_table;
pub mod npt_plan;
pub mod pci_passthrough;
pub mod pit;
pub mod power_policy;
pub mod process;
pub mod render;
pub mod saved_apps;
pub mod scheduler;
pub mod service;
pub mod surface;
pub mod svm_msrpm;
pub mod svm_xstate;
pub mod tasks;
pub mod tcp;
pub mod tool_completion;
pub mod touchpad;
pub mod usb_adb;
pub mod usb_ipv6;
pub mod usb_ncm;
pub mod vlapic;
pub mod xhci_quirks;

/// The caller must deliver the completed effects even when continuation is impossible.
pub fn continuation_fits(capacity: usize, used: usize, result: usize) -> bool {
    const REPLY_RESERVE: usize = 48;
    capacity
        .checked_sub(used)
        .and_then(|n| n.checked_sub(result))
        .is_some_and(|n| n >= REPLY_RESERVE)
}

/// Firmware preload takes precedence. Refuse stale paths, ambiguous names and
/// truncated config files rather than silently loading another model.
#[derive(Debug, PartialEq, Eq)]
pub enum BootModel {
    Manual,
    Preloaded,
    Discovered(usize),
}

pub fn boot_model(
    preloaded: bool,
    config: Option<&[u8]>,
    paths: impl Iterator<Item = impl AsRef<str>>,
) -> Result<BootModel, &'static str> {
    if preloaded {
        return Ok(BootModel::Preloaded);
    }
    let Some(bytes) = config else {
        return Ok(BootModel::Manual);
    };
    let path = core::str::from_utf8(bytes)
        .map_err(|_| "Invalid UTF-8 in MODEL.CFG")?
        .trim();
    if bytes.len() > 1024 || path.is_empty() || path.chars().any(char::is_control) {
        return Err("Expected one model path in MODEL.CFG");
    }
    let mut matches = paths.enumerate().filter(|(_, p)| p.as_ref() == path);
    let (idx, _) = matches.next().ok_or("Configured model unavailable")?;
    if matches.next().is_some() {
        return Err("Ambiguous configured model");
    }
    Ok(BootModel::Discovered(idx))
}

/// Place both F16 banks after the GGUF and below a running guest's reservation.
/// The range is in bytes relative to the page-aligned model arena.
pub fn dense_kv_range(
    weights: usize,
    elements: usize,
    capacity: usize,
    guest_bytes: usize,
) -> Option<core::ops::Range<usize>> {
    let start = weights.checked_next_multiple_of(4096)?;
    let bytes = elements.checked_mul(core::mem::size_of::<u16>())?;
    let end = start.checked_add(bytes)?;
    (bytes > 0 && bytes <= isize::MAX as usize && end <= capacity.checked_sub(guest_bytes)?)
        .then_some(start..end)
}

/// The BSP polls a suspended job once per desktop iteration. A checkpoint
/// always returns Pending exactly once, including when polled immediately.
pub async fn checkpoint() {
    let mut suspended = false;
    core::future::poll_fn(move |cx| {
        if suspended {
            core::task::Poll::Ready(())
        } else {
            suspended = true;
            cx.waker().wake_by_ref();
            core::task::Poll::Pending
        }
    })
    .await
}

/// For synchronous callers of the same guest engine. Each Pending is a point
/// where the guest has already restored the host's CPU state.
pub fn drive<T>(
    job: impl core::future::Future<Output = T>,
    mut service: impl FnMut() -> Result<(), T>,
) -> T {
    let mut job = core::pin::pin!(job);
    let mut cx = core::task::Context::from_waker(core::task::Waker::noop());
    loop {
        if let core::task::Poll::Ready(result) = job.as_mut().poll(&mut cx) {
            return result;
        }
        if let Err(cancelled) = service() {
            return cancelled;
        }
    }
}
