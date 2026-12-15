//! Single-owner L2 Ethernet frame bridge between the bare-metal xHCI USB CDC-NCM
//! driver and one scoped VR guest (`usb0` TAP interface).
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::{
    surface::Binding,
    usb_ncm::{NtbParams, UsbNetBridge},
};
use std::sync::{Mutex, MutexGuard};

static BRIDGE: Mutex<UsbNetBridge> = Mutex::new(UsbNetBridge::new());

fn bridge() -> MutexGuard<'static, UsbNetBridge> {
    BRIDGE.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Lease(Binding);

impl Lease {
    pub fn open(id: Binding) -> Result<Self, String> {
        if bridge().open_lease(id) {
            Ok(Self(id))
        } else {
            Err("USB VR network bridge already leased by another guest".into())
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        bridge().release_lease(self.0);
    }
}

pub fn is_attached() -> bool {
    bridge().is_attached()
}

pub fn attach_device(vendor: u16, product: u16, mac: [u8; 6]) {
    bridge().attach_device(vendor, product, mac);
}

pub fn detach_device() {
    bridge().detach_device();
}

pub fn push_from_usb(frame: &[u8]) {
    bridge().push_from_usb(frame);
}

pub fn note_rx_error() {
    bridge().note_rx_error();
}

pub fn encode_next_ntb16(
    seq: u16,
    params: &NtbParams,
    out_mps: u16,
    dst: &mut [u8],
) -> Option<usize> {
    bridge().encode_next_ntb16(seq, params, out_mps, dst)
}

pub fn is_owner(id: Binding) -> bool {
    bridge().is_owner(id)
}

pub fn readable(id: Binding) -> bool {
    bridge().guest_readable(id)
}

pub fn transfer(id: Binding, page: &mut [u8], send: bool) -> Option<usize> {
    let mut b = bridge();
    if send {
        b.guest_send(id, page)
    } else {
        b.guest_recv(id, page)
    }
}

#[expect(dead_code)]
pub fn set_host_active(active: bool) {
    bridge().set_host_active(active);
}

#[expect(dead_code)]
pub fn device_mac() -> [u8; 6] {
    bridge().device_mac()
}

#[expect(dead_code)]
pub fn host_recv() -> Option<Vec<u8>> {
    bridge().host_recv()
}

#[expect(dead_code)]
pub fn host_send(frame: &[u8]) -> bool {
    bridge().host_send(frame)
}

pub fn status_json() -> String {
    let s = bridge().stats();
    format!(
        r#"{{"link_up":{},"vendor":"{:04x}","product":"{:04x}","mac":"{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}","leased":{},"rx_frames":{},"tx_frames":{},"rx_dropped":{},"tx_dropped":{},"tx_queue_drops":{},"tx_peak_queued":{},"rx_errors":{}}}"#,
        s.link_up,
        s.vendor,
        s.product,
        s.mac[0],
        s.mac[1],
        s.mac[2],
        s.mac[3],
        s.mac[4],
        s.mac[5],
        s.leased,
        s.rx_frames,
        s.tx_frames,
        s.rx_dropped,
        s.tx_dropped,
        s.tx_queue_drops,
        s.tx_peak_queued,
        s.rx_errors,
    )
}
