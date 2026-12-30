use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cranos_runtime::ap_service::ApBlkMailbox;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::surface::Binding;

use crate::svm::handle_vfs_ro_hypercall;
use crate::svm_smp::slots::{SmpSlot, app_slot_entry};
use crate::sync::SpinMutex;

pub(in crate::svm_smp) enum ProxyRequest {
    None,
    UsbNetTransfer {
        id: Binding,
        buf: *mut u8,
        len: usize,
        send: bool,
    },
    WindowGpuXrgbPresent {
        id: Binding,
        w: u32,
        h: u32,
        buf: *mut Vec<u8>,
    },
    VfsRpc {
        id: Binding,
        mem: *const GuestMemTable,
        cr3: u64,
        gva: u64,
        len: usize,
    },
}

pub(in crate::svm_smp) struct BspVmProxy {
    app_slot_idx: Option<usize>,
    caller_lock: SpinMutex<()>,
    mailbox: ApBlkMailbox,
    caller_apic_id: AtomicU32,
    req: UnsafeCell<ProxyRequest>,
    reply_u64: UnsafeCell<u64>,
}

unsafe impl Sync for BspVmProxy {}
unsafe impl Send for BspVmProxy {}

impl BspVmProxy {
    pub(in crate::svm_smp) fn new(slot: SmpSlot) -> Self {
        Self {
            app_slot_idx: match slot {
                SmpSlot::App(i) => Some(i),
                SmpSlot::GpuService => None,
            },
            caller_lock: SpinMutex::new(()),
            mailbox: ApBlkMailbox::new(),
            caller_apic_id: AtomicU32::new(0),
            req: UnsafeCell::new(ProxyRequest::None),
            reply_u64: UnsafeCell::new(0),
        }
    }

    #[inline]
    pub(in crate::svm_smp) fn set_pending(&self, val: bool) {
        if let Some(i) = self.app_slot_idx {
            app_slot_entry(i)
                .proxy_pending
                .store(val, Ordering::Release);
        }
    }

    pub(in crate::svm_smp) fn abort(&self) {
        self.mailbox.abort();
        self.set_pending(false);
    }

    pub(in crate::svm_smp) fn call(
        &self,
        caller_apic_id: u32,
        req: ProxyRequest,
        stop: &AtomicBool,
    ) -> Option<u64> {
        let _guard = self.caller_lock.lock();
        if stop.load(Ordering::Acquire) || self.mailbox.is_aborted() {
            return None;
        }
        unsafe {
            *self.req.get() = req;
            *self.reply_u64.get() = 0;
        }
        self.caller_apic_id.store(caller_apic_id, Ordering::Release);
        if !self.mailbox.submit() {
            return None;
        }
        self.set_pending(true);
        crate::smp::wake_bsp();
        loop {
            // Once submitted, wait for BSP to either complete `service_once` or abort on
            // `DedicatedApGroupGuard::drop` so stack-owned request buffers stay alive for BSP.
            if let Some(ok) = self.mailbox.poll_result() {
                if !ok {
                    return None;
                }
                return Some(unsafe { *self.reply_u64.get() });
            }
            core::hint::spin_loop();
        }
    }

    pub(in crate::svm_smp) fn service_once(&self) -> bool {
        if !self.mailbox.has_pending() {
            self.set_pending(false);
            return false;
        }
        let req = unsafe { core::mem::replace(&mut *self.req.get(), ProxyRequest::None) };
        let mut out_val = u64::MAX;
        match req {
            ProxyRequest::None => {}
            ProxyRequest::UsbNetTransfer { id, buf, len, send } => {
                let page = unsafe { core::slice::from_raw_parts_mut(buf, len) };
                if !send && crate::net::usb::is_owner(id) && !crate::net::usb::readable(id) {
                    crate::xhci::poll_transfers_only();
                }
                let res = crate::net::usb::transfer(id, page, send).map(|n| n as u64);
                if send && matches!(res, Some(n) if n > 0) {
                    crate::xhci::pump_usb_net();
                }
                if let Some(n) = res {
                    out_val = n;
                }
            }
            ProxyRequest::WindowGpuXrgbPresent { id, w, h, buf } => {
                let pixels = unsafe { &mut *buf };
                crate::live_window::import_xrgb(id, w, h, pixels);
                crate::live_window::publish(id, w, h, pixels);
                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                out_val = 0;
            }
            ProxyRequest::VfsRpc {
                id,
                mem,
                cr3,
                gva,
                len,
            } => {
                out_val = unsafe { handle_vfs_ro_hypercall(id, &*mem, cr3, gva, len) }
                    .unwrap_or(u64::MAX);
            }
        }
        unsafe {
            *self.reply_u64.get() = out_val;
        }
        self.set_pending(false);
        let _ = self.mailbox.complete(true);
        crate::smp::wake_ap(self.caller_apic_id.load(Ordering::Acquire));
        true
    }
}
