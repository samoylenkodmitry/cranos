//! Single-owner L2 Ethernet frame bridge between the bare-metal xHCI USB CDC-NCM
//! driver and one scoped VR guest (`usb0` TAP interface).
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::{
    kernel_tail_apps_pol_hotpath::write_usb_net_status_json,
    surface::Binding,
    usb_ipv6::UsbIpv6Stack,
    usb_ncm::{NtbParams, UsbNetBridge},
};
use std::sync::{Mutex, MutexGuard};

static BRIDGE: Mutex<UsbNetBridge> = Mutex::new(UsbNetBridge::new());
static ATTACHED: AtomicBool = AtomicBool::new(false);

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
    ATTACHED.load(Ordering::Acquire)
}

pub fn attach_device(vendor: u16, product: u16, mac: [u8; 6]) {
    let mut b = bridge();
    b.attach_device(vendor, product, mac);
    ATTACHED.store(true, Ordering::Release);
}

pub fn detach_device() {
    let mut b = bridge();
    b.detach_device();
    ATTACHED.store(false, Ordering::Release);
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

pub fn set_host_active(active: bool) {
    bridge().set_host_active(active);
}

pub fn device_mac() -> [u8; 6] {
    bridge().device_mac()
}

pub fn host_recv() -> Option<Vec<u8>> {
    bridge().host_recv()
}

pub fn flush_tx(stack: &mut UsbIpv6Stack) {
    stack.flush_tx(&mut bridge());
}

pub fn status_json() -> String {
    let s = bridge().stats();
    let mut out = String::with_capacity(256);
    write_usb_net_status_json(&mut out, &s);
    out
}
