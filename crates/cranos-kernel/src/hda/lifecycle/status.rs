use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_io_drivers_hotpath::{HdaSummaryView, write_hda_summary_line_into};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{hda_decode_pci_bdf, hda_state_label};

use super::super::regs::{ASYNC_STOP_NS, DEVICE, DISCONNECTS, HDA_READY, LOCATION, LOST, RESTARTS};
use super::super::stream;

pub fn is_ready() -> bool {
    HDA_READY.load(Ordering::Acquire)
}

/// The output exists and has not lost its device.
pub fn is_usable() -> bool {
    is_ready() && !LOST.load(Ordering::Acquire)
}

pub fn restarts() -> u64 {
    RESTARTS.load(Ordering::Acquire)
}

pub fn disconnects() -> u64 {
    DISCONNECTS.load(Ordering::Acquire)
}

pub fn is_playing() -> bool {
    is_usable()
        && (stream::RUNNING.load(Ordering::Acquire) || ASYNC_STOP_NS.load(Ordering::Acquire) != 0)
}

pub fn state() -> &'static str {
    hda_state_label(is_ready(), is_usable(), is_playing())
}

pub fn summary_line() -> String {
    let stream::Status {
        underruns,
        dropped_frames,
        ..
    } = stream::status();
    match DEVICE.lock().as_ref().filter(|_| is_ready()) {
        Some(c) => {
            let view = HdaSummaryView {
                pci_loc: c.pci_loc,
                vendor: c.vendor,
                device: c.device,
                codec_vendor: c.codec_vendor,
                pin_nids: &c.pin_nids,
                dac_nids: &c.dac_nids,
                dma_verified: c.dma_verified,
                output_state: state(),
                restarts: restarts(),
                underruns,
                dropped_frames,
            };
            let mut out = String::with_capacity(160);
            let _ = write_hda_summary_line_into(&mut out, &view);
            out
        }
        None => String::from("none"),
    }
}

/// Returns the PCI `(bus, dev, func)` of the initialized HDA audio controller, if any.
pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    hda_decode_pci_bdf(is_ready(), LOCATION.load(Ordering::Acquire))
}
