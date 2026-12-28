use alloc::vec::Vec;

use cranos_runtime::driver_sdk::UsbInterfaceDesc;
use cranos_runtime::hda_xhci_hotpath::XhciSlotDispatch;
use cranos_runtime::kernel_io_drivers_hotpath::{
    XhciHidStatusView, write_xhci_hid_status_line_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    write_xhci_ctrl_index_err_into, write_xhci_port_bound_err_into, write_xhci_port_range_err_into,
    write_xhci_setup_err_into, write_xhci_xfer_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_collect_connected_ports;
use cranos_runtime::usb_generic::{GenericDmaPool, resolve_unique_usb_instance};
use cranos_runtime::worker::ENOENT;
use cranos_runtime::xhci_init::{
    ControllerFailReason, ControllerStart, ParallelXhciInit, PortBatchOutcome, PortBatchStart,
    StepOutcome, XhciInitOps,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci;

use super::generic_usb::UVC_REPLAY_DEVICES;
use super::parallel_probe::ParallelPortBatch;
use super::types::*;

pub(super) static mut XHCI_CONTROLLERS: Vec<XhciController> = Vec::new();

struct ControllerSlot {
    pci: PciXhci,
    ctrl: Option<XhciController>,
    active_batch: Option<ParallelPortBatch>,
    max_slots: u8,
    max_scratchpads: usize,
    bios_cap_off: Option<u64>,
    erst_phys: u64,
    evt_ring_phys: u64,
    begin_ns: u64,
    handoff_done_ns: u64,
    running_ns: u64,
}

struct XhciInit {
    scheduler: ParallelXhciInit,
    slots: Vec<ControllerSlot>,
    has_intel_ehci: bool,
}

static mut XHCI_INIT: Option<XhciInit> = None;

#[inline]
pub(super) fn xhci_controllers() -> &'static [XhciController] {
    let ptr = &raw const XHCI_CONTROLLERS;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn xhci_controllers_mut() -> &'static mut Vec<XhciController> {
    let ptr = &raw mut XHCI_CONTROLLERS;
    unsafe { &mut *ptr }
}

#[inline]
fn xhci_init() -> &'static Option<XhciInit> {
    let ptr = &raw const XHCI_INIT;
    unsafe { &*ptr }
}

#[inline]
fn xhci_init_mut() -> &'static mut Option<XhciInit> {
    let ptr = &raw mut XHCI_INIT;
    unsafe { &mut *ptr }
}

struct KernelXhciInitOps<'a> {
    slots: &'a mut [ControllerSlot],
    has_intel_ehci: bool,
    pml4_phys: u64,
    allow_bind: bool,
}

impl XhciInitOps for KernelXhciInitOps<'_> {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        let now_ns = cpu::now_nanos();
        let slot = &mut self.slots[idx];
        slot.begin_ns = now_ns;
        let pci = slot.pci;
        kprintln!(
            "[xhci] PCI {:02x}:{:02x}.{} [{:04x}:{:04x}] BAR0={:#x}",
            pci.bus,
            pci.dev,
            pci.func,
            pci.id.vendor,
            pci.id.device,
            pci.bar0
        );

        // Map 1 MiB of BAR0 as Uncacheable (PAT UC) before touching MMIO registers
        // (AMD Matisse xHCI uses a 1 MiB BAR0 region).
        cpu::set_identity_range_cache_attr(self.pml4_phys, pci.bar0, 0x10_0000, cpu::PAT_UC_BITS);

        let cap_base = pci.bar0;
        let cap_len = unsafe { (cap_base as *const u8).read_volatile() } as u64;
        let hcsparams1 = unsafe { ((cap_base + 0x04) as *const u32).read_volatile() };
        if cap_len < 0x20 || cap_len == 0xFF || hcsparams1 == 0xFFFF_FFFF || hcsparams1 == 0 {
            kprintln!(
                "[xhci] Skipping PCI {:02x}:{:02x}.{} (unresponsive/D3: cap_len={:#x})",
                pci.bus,
                pci.dev,
                pci.func,
                cap_len
            );
            return ControllerStart::Skip;
        }
        let hcsparams2 = unsafe { ((cap_base + 0x08) as *const u32).read_volatile() };
        let hccparams1 = unsafe { ((cap_base + 0x10) as *const u32).read_volatile() };
        let dboff = unsafe { ((cap_base + 0x14) as *const u32).read_volatile() } & !0x3;
        let rtsoff = unsafe { ((cap_base + 0x18) as *const u32).read_volatile() } & !0x1F;
        if dboff == 0 || rtsoff == 0 || dboff >= 0x10_0000 || rtsoff >= 0x10_0000 {
            kprintln!(
                "[xhci] Skipping PCI {:02x}:{:02x}.{} (invalid offsets db={:#x} rt={:#x})",
                pci.bus,
                pci.dev,
                pci.func,
                dboff,
                rtsoff
            );
            return ControllerStart::Skip;
        }

        let max_slots = (hcsparams1 & 0xFF).min(64) as u8;
        let max_ports = ((hcsparams1 >> 24) & 0xFF) as u8;
        if max_slots == 0 || max_ports == 0 {
            return ControllerStart::Skip;
        }
        let max_scratch_hi = (hcsparams2 >> 21) & 0x1F;
        let max_scratch_lo = (hcsparams2 >> 27) & 0x1F;
        let max_scratchpads = ((max_scratch_hi << 5) | max_scratch_lo) as usize;
        let ctx_size = if (hccparams1 & (1 << 2)) != 0 { 64 } else { 32 };
        let xecp = (hccparams1 >> 16) & 0xFFFF;

        let op_base = cap_base + cap_len;
        let db_base = cap_base + dboff as u64;
        let rt_base = cap_base + rtsoff as u64;

        let Some(dcbaa) = mem::alloc_dma_zeroed(4096, 4096) else {
            return ControllerStart::Skip;
        };
        let Some(cmd_ring) = TrbRing::new() else {
            return ControllerStart::Skip;
        };
        let Some(evt_ring_phys) = mem::alloc_dma_zeroed(EVENT_RING_LEN * 16, 4096) else {
            return ControllerStart::Skip;
        };
        let Some(erst_phys) = mem::alloc_dma_zeroed(4096, 4096) else {
            return ControllerStart::Skip;
        };

        let ctrl = XhciController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            cap_base,
            op_base,
            db_base,
            rt_base,
            ctx_size,
            max_ports,
            dcbaa,
            cmd_ring,
            evt_ring_phys,
            evt_deq: 0,
            evt_cycle: true,
            hid_devices: Vec::new(),
            sticks: Vec::new(),
            stick_memory: Vec::new(),
            ncm_device: None,
            adb_device: None,
            generic_usb_devices: Vec::new(),
            generic_dma_pool: GenericDmaPool::default(),
            usb_devices: Vec::new(),
            port_bound_slot: [0; MAX_PORTS_TRACKED],
            port_child_slots: Vec::new(),
            hubs: Vec::new(),
            port_probe_attempts: [0; MAX_PORTS_TRACKED],
            port_next_retry_ns: [0; MAX_PORTS_TRACKED],
            last_port_scan_ns: cpu::now_nanos(),
            pending_hotplug_mask: 0,
            slot_dispatch: XhciSlotDispatch::new(),
            raw_dev_ctx: 0,
            raw_in_ctx: 0,
            raw_ep0_phys: 0,
            raw_buf: 0,
        };

        let bios_cap_off = ctrl.find_bios_handoff_cap(xecp);
        let start = if let Some(off) = bios_cap_off {
            // USBLEGSUP: claim OS ownership (bit 24) and check BIOS ownership (bit 16).
            let reg = ctrl.rd32(cap_base + off);
            ctrl.wr32(cap_base + off, reg | (1 << 24));
            if (ctrl.rd32(cap_base + off) & (1 << 16)) == 0 {
                ctrl.clear_bios_legacy_smi(off);
                ControllerStart::ReadyToHalt
            } else {
                ControllerStart::WaitBiosHandoff
            }
        } else {
            ControllerStart::ReadyToHalt
        };

        slot.max_slots = max_slots;
        slot.max_scratchpads = max_scratchpads;
        slot.bios_cap_off = bios_cap_off;
        slot.erst_phys = erst_phys;
        slot.evt_ring_phys = evt_ring_phys;
        slot.handoff_done_ns = if start == ControllerStart::ReadyToHalt {
            cpu::now_nanos()
        } else {
            0
        };
        slot.ctrl = Some(ctrl);
        start
    }

    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        let slot = &self.slots[idx];
        let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) else {
            return true;
        };
        (ctrl.rd32(ctrl.cap_base + off) & (1 << 16)) == 0
    }

    fn finish_bios_handoff(&mut self, idx: usize) {
        let slot = &mut self.slots[idx];
        slot.handoff_done_ns = cpu::now_nanos();
        if let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) {
            ctrl.clear_bios_legacy_smi(off);
        }
    }

    fn start_halt(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            let cmd = ctrl.rd32(ctrl.op_base);
            ctrl.wr32(ctrl.op_base, cmd & !1);
        }
    }

    fn is_halted(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0)
    }

    fn start_reset(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.op_base, 1 << 1);
        }
    }

    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.slots[idx].ctrl.as_ref().is_some_and(|ctrl| {
            let c = ctrl.rd32(ctrl.op_base);
            let s = ctrl.rd32(ctrl.op_base + 0x04);
            (c & (1 << 1)) == 0 && (s & (1 << 11)) == 0
        })
    }

    fn configure_and_start(&mut self, idx: usize) {
        let slot = &self.slots[idx];
        let Some(ctrl) = slot.ctrl.as_ref() else {
            return;
        };
        // Route Intel 7/8/9-series PCH switchable USB2/USB3 ports only after BAR0
        // validation, BIOS handoff, and controller reset succeed so a dead controller
        // cannot steal input devices from the companion EHCI controller.
        route_intel_xhci_ports(&slot.pci, self.has_intel_ehci);

        // MaxSlotsEn
        ctrl.wr32(ctrl.op_base + 0x38, slot.max_slots as u32);

        // Scratchpad buffers (required on Intel 600-series and AMD xHCI)
        if slot.max_scratchpads > 0
            && let Some(sp_arr) = mem::alloc_dma_zeroed((slot.max_scratchpads * 8).max(4096), 4096)
        {
            for i in 0..slot.max_scratchpads {
                if let Some(page) = mem::alloc_dma_zeroed(4096, 4096) {
                    unsafe {
                        ((sp_arr + (i as u64) * 8) as *mut u64).write_volatile(page);
                    }
                }
            }
            unsafe {
                (ctrl.dcbaa as *mut u64).write_volatile(sp_arr);
            }
        }

        // DCBAAP + CRCR
        ctrl.wr64(ctrl.op_base + 0x30, ctrl.dcbaa);
        ctrl.wr64(ctrl.op_base + 0x18, ctrl.cmd_ring.phys | 1);

        // Event Ring Segment Table + Interrupter 0
        unsafe {
            (slot.erst_phys as *mut ErstEntry).write_volatile(ErstEntry {
                base: slot.evt_ring_phys,
                size: EVENT_RING_LEN as u32,
                reserved: 0,
            });
        }
        let ir0 = ctrl.rt_base + 0x20;
        ctrl.wr32(ir0 + 0x04, 0); // IMOD = 0 (zero event moderation delay in polling mode)
        ctrl.wr32(ir0 + 0x08, 1); // ERSTSZ = 1
        ctrl.wr64(ir0 + 0x18, slot.evt_ring_phys); // ERDP
        ctrl.wr64(ir0 + 0x10, slot.erst_phys); // ERSTBA
        ctrl.wr32(ir0, 0); // IMAN polling mode

        // Run controller (RS = 1)
        ctrl.wr32(ctrl.op_base, 1);
    }

    fn is_running(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) == 0)
    }

    fn on_controller_running(&mut self, idx: usize) -> u8 {
        let slot = &mut self.slots[idx];
        slot.running_ns = cpu::now_nanos();
        let Some(ctrl) = slot.ctrl.as_ref() else {
            return 0;
        };
        kprintln!(
            "[xhci] Running {:02x}:{:02x}.{} (ports={}, slots={}, ctx={}B, scratch={})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            ctrl.max_ports,
            slot.max_slots,
            ctrl.ctx_size,
            slot.max_scratchpads
        );
        ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8)
    }

    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        let slot = &mut self.slots[idx];
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} ({})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            reason.as_str()
        );
        slot.ctrl = None;
    }

    fn drain_events(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            // Dispatch live interrupt transfers for already-bound ports and stash
            // port-status changes for runtime hotplug without running a hotplug scan.
            ctrl.poll_transfers_only();
        }
    }

    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        self.slots[idx]
            .ctrl
            .as_ref()
            .map_or(0, |ctrl| ctrl.rd32(ctrl.portsc_addr(port)))
    }

    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.portsc_addr(port), val);
        }
    }

    fn address_port(&mut self, idx: usize, port: u8) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            let t0 = cpu::now_nanos();
            let (outcome, timing) = ctrl.probe_enabled_port_timed(port);
            let elapsed_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
            if elapsed_ms >= 20 {
                kprintln!(
                    "[xhci] {:02x}:{:02x}.{} port {} probe took {}ms (addr={}ms dev={}ms cfg={}ms setcfg={}ms bind={}ms)",
                    ctrl.pci_loc.0,
                    ctrl.pci_loc.1,
                    ctrl.pci_loc.2,
                    port,
                    elapsed_ms,
                    timing.addr_ms,
                    timing.dev_ms,
                    timing.cfg_ms,
                    timing.setcfg_ms,
                    timing.bind_ms
                );
            }
            if outcome == ProbeOutcome::NonHid {
                ctrl.port_probe_attempts[port as usize] = 255;
            }
        }
    }

    fn start_port_batch(&mut self, idx: usize, ports: &[u8], now_ns: u64) -> PortBatchStart {
        let slot = &mut self.slots[idx];
        let Some(ctrl) = slot.ctrl.as_mut() else {
            return PortBatchStart::Declined;
        };
        if let Some(batch) = ctrl.start_parallel_port_batch(ports, now_ns) {
            slot.active_batch = Some(batch);
            PortBatchStart::InProgress
        } else {
            PortBatchStart::Done
        }
    }

    fn step_port_batch(&mut self, idx: usize, now_ns: u64, allow_bind: bool) -> PortBatchOutcome {
        let slot = &mut self.slots[idx];
        let (Some(ctrl), Some(batch)) = (slot.ctrl.as_mut(), slot.active_batch.as_mut()) else {
            return PortBatchOutcome::Done;
        };
        let outcome = ctrl.step_parallel_port_batch(batch, now_ns, allow_bind && self.allow_bind);
        if outcome == PortBatchOutcome::Done {
            slot.active_batch = None;
        }
        outcome
    }

    fn on_controller_ready(&mut self, idx: usize, _now_ns: u64) {
        let finish_ns = cpu::now_nanos();
        let slot = &mut self.slots[idx];
        let begin_ns = slot.begin_ns;
        let handoff_ns = slot.handoff_done_ns.max(begin_ns);
        let running_ns = slot.running_ns.max(handoff_ns);
        if let Some(ctrl) = slot.ctrl.as_mut() {
            ctrl.last_port_scan_ns = finish_ns;
            let total_ms = finish_ns.saturating_sub(begin_ns) / 1_000_000;
            let handoff_ms = handoff_ns.saturating_sub(begin_ns) / 1_000_000;
            let reset_ms = running_ns.saturating_sub(handoff_ns) / 1_000_000;
            let ports_ms = finish_ns.saturating_sub(running_ns) / 1_000_000;
            kprintln!(
                "[xhci] {:02x}:{:02x}.{} bound {} HID device(s) (total={}ms handoff={}ms reset={}ms ports={}ms)",
                ctrl.pci_loc.0,
                ctrl.pci_loc.1,
                ctrl.pci_loc.2,
                ctrl.hid_devices.len(),
                total_ms,
                handoff_ms,
                reset_ms,
                ports_ms
            );
        }
    }
}

fn finish_init() {
    let active = controller_count();
    let total_hid = hid_device_count();
    kprintln!(
        "[xhci] {} active controller(s), {} total HID device(s)",
        active,
        total_hid
    );
    unsafe {
        XHCI_INIT = None;
    }
}

/// Discovers PCI xHCI controllers and prepares incremental parallel startup.
/// Returns `true` immediately when no xHCI controller is present.
pub fn begin_init(devices: &[pci::Device]) -> bool {
    let (controllers, has_intel_ehci) = find_all_xhci_pci(devices);
    if controllers.is_empty() {
        kprintln!("[xhci] No xHCI controller found on PCI");
        unsafe {
            XHCI_INIT = None;
        }
        return true;
    }
    let mut slots = Vec::with_capacity(controllers.len());
    for pci in controllers {
        slots.push(ControllerSlot {
            pci,
            ctrl: None,
            active_batch: None,
            max_slots: 0,
            max_scratchpads: 0,
            bios_cap_off: None,
            erst_phys: 0,
            evt_ring_phys: 0,
            begin_ns: 0,
            handoff_done_ns: 0,
            running_ns: 0,
        });
    }
    let scheduler = ParallelXhciInit::new(slots.len());
    unsafe {
        XHCI_INIT = Some(XhciInit {
            scheduler,
            slots,
            has_intel_ehci,
        });
    }
    false
}

/// Advances parallel non-blocking xHCI startup and publishes ready controllers once all
/// controllers complete enumeration.
pub fn step_init(pml4_phys: u64, blocking_settle: bool) -> bool {
    step_init_deferred(pml4_phys, blocking_settle, true)
}

fn publish_ready_controllers(state: &mut XhciInit) {
    // Publish ready controllers in deterministic PCI discovery order.
    let ctrls = xhci_controllers_mut();
    for (idx, slot) in state.slots.iter_mut().enumerate() {
        if state.scheduler.is_controller_ready(idx)
            && let Some(ctrl) = slot.ctrl.take()
        {
            ctrls.push(ctrl);
        }
    }
}

/// Advances only non-blocking controller and port reset/settle transitions before the first
/// desktop frame is presented (never runs USB port addressing or publishes controllers).
pub fn step_init_pre_frame(pml4_phys: u64) {
    let Some(state) = xhci_init_mut().as_mut() else {
        return;
    };
    if state.scheduler.is_done() {
        return;
    }
    let now_ns = cpu::now_nanos();
    let mut ops = KernelXhciInitOps {
        slots: &mut state.slots,
        has_intel_ehci: state.has_intel_ehci,
        pml4_phys,
        allow_bind: false,
    };
    let _ = state.scheduler.step_with(now_ns, &mut ops, false);
}

/// Advances parallel non-blocking xHCI hardware startup (BIOS handoff, controller
/// reset/settle, and non-blocking parallel port enumeration), deferring device binding and
/// controller publication to `XHCI_CONTROLLERS` while `allow_publish` is `false` so early
/// boot steps overlap slow xHCI bringup without stalling core volume/Ethernet bringup or
/// shifting `block` indices.
pub fn step_init_deferred(pml4_phys: u64, blocking_settle: bool, allow_publish: bool) -> bool {
    let done = {
        let Some(state) = xhci_init_mut().as_mut() else {
            return true;
        };
        if state.scheduler.is_done() {
            if !allow_publish {
                return false;
            }
            publish_ready_controllers(state);
            true
        } else {
            let now_ns = cpu::now_nanos();
            let outcome = {
                let mut ops = KernelXhciInitOps {
                    slots: &mut state.slots,
                    has_intel_ehci: state.has_intel_ehci,
                    pml4_phys,
                    allow_bind: allow_publish,
                };
                state.scheduler.step(now_ns, &mut ops)
            };
            match outcome {
                StepOutcome::Done => {
                    if !allow_publish {
                        return false;
                    }
                    publish_ready_controllers(state);
                    true
                }
                StepOutcome::Progressed => false,
                StepOutcome::Waiting {
                    earliest_deadline_ns,
                } => {
                    if blocking_settle {
                        let wait_us = earliest_deadline_ns
                            .map(|dl| dl.saturating_sub(now_ns) / 1000)
                            .unwrap_or(50)
                            .clamp(1, 50);
                        cpu::busy_wait_us(wait_us);
                    }
                    false
                }
            }
        }
    };
    if done {
        finish_init();
    }
    done
}

static RESUME_PML4: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Kicks off non-blocking xHCI USB controller re-initialization after ACPI S3 resume so
/// USB HID/storage/NCM devices come back without delaying desktop interactivity.
pub fn resume_after_s3(pml4_phys: u64) {
    let had_any = !xhci_controllers().is_empty() || xhci_init().is_some();
    if !had_any {
        return;
    }
    xhci_controllers_mut().clear();
    *xhci_init_mut() = None;
    RESUME_PML4.store(pml4_phys, core::sync::atomic::Ordering::Release);
    if begin_init(pci::devices()) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    } else {
        let _ = step_init(pml4_phys, false);
    }
}

pub fn poll() {
    let resume_pml4 = RESUME_PML4.load(core::sync::atomic::Ordering::Acquire);
    if resume_pml4 != 0 && step_init(resume_pml4, false) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    }
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll();
    }
    if let Some(init) = xhci_init_mut().as_mut() {
        for (idx, slot) in init.slots.iter_mut().enumerate() {
            if init.scheduler.is_controller_ready(idx)
                && let Some(ctrl) = slot.ctrl.as_mut()
            {
                ctrl.poll();
            }
        }
    }
}

fn halt_controller(ctrl: &XhciController) {
    let cmd = ctrl.rd32(ctrl.op_base);
    ctrl.wr32(ctrl.op_base, cmd & !0x05); // clear RS (bit 0) and INTE (bit 2)
    let dl = cpu::now_nanos().saturating_add(50_000_000);
    while cpu::now_nanos() < dl {
        if (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0 {
            break;
        }
        core::hint::spin_loop();
    }
    pci::pci_disable_bus_master(ctrl.pci_loc.0, ctrl.pci_loc.1, ctrl.pci_loc.2);
}

/// Halts every initialized xHCI USB controller (`USBCMD.RS = 0`, wait for `HCH`)
/// and disables PCI bus-master DMA before platform reset.
pub fn shutdown() {
    for ctrl in xhci_controllers() {
        halt_controller(ctrl);
    }
    if let Some(init) = xhci_init() {
        for slot in &init.slots {
            if let Some(ctrl) = slot.ctrl.as_ref() {
                halt_controller(ctrl);
            }
        }
    }
}

/// Fast mid-inference poll that drains HID/NCM transfer events and pumps outbound NCM frames
/// without performing port hot-plug resets or delays (< 2 microseconds).
pub fn poll_transfers_only() {
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll_transfers_only();
    }
}

/// Immediately submits queued outbound USB CDC-NCM frames and drains completed transfers.
pub fn pump_usb_net() {
    poll_transfers_only();
}

pub fn controller_count() -> usize {
    xhci_controllers().len()
}

pub fn hid_device_count() -> usize {
    xhci_controllers().iter().map(|c| c.hid_devices.len()).sum()
}

/// Returns descriptor summaries for all USB devices enumerated across active xHCI root ports.
pub fn list_devices() -> Vec<UsbDeviceInfo> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.usb_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        out.extend(ctrl.usb_devices.iter().cloned());
    }
    out
}

/// Returns `(vendor_id, product_id, interface, events)` for bound nonessential USB HID interfaces
/// mediated to isolated Ring-3 drivers (excluding boot-critical keyboard and mouse interfaces).
pub fn generic_hid_devices() -> Vec<(u16, u16, u8, u64)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.hid_devices.iter())
        .filter(|d| matches!(d.kind, HidKind::Generic { .. }))
        .count();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        for dev in &ctrl.hid_devices {
            if let HidKind::Generic {
                vendor_id,
                product_id,
                interface,
            } = dev.kind
            {
                out.push((vendor_id, product_id, interface, dev.events));
            }
        }
    }
    out
}

/// Returns unclaimed nonessential USB interfaces with configured Bulk endpoints mediated for
/// isolated Ring-3 drivers (never includes boot keyboard/mouse, hubs, MSC, NCM, or ADB).
pub fn generic_usb_devices() -> Vec<GenericUsbSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .map(|d| d.interfaces.len())
        .sum();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            let device_interface_count = dev.total_alt0_ifaces;
            for iface in &dev.interfaces {
                let ep_count = iface.endpoints.iter().flatten().count();
                let mut endpoints = Vec::with_capacity(ep_count);
                for ep in iface.endpoints.iter().flatten() {
                    endpoints.push(ep.descriptor());
                }
                out.push(GenericUsbSummary {
                    instance_id: dev.instance_id,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    interface: iface.iface_num,
                    class: iface.class,
                    subclass: iface.subclass,
                    protocol: iface.protocol,
                    speed: dev.speed,
                    device_interface_count,
                    endpoints,
                });
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if let Ok(desc) = dev.desc_for_iface(dev.parsed_uvc.vs_interface) {
            out.push(GenericUsbSummary {
                instance_id: dev.instance_id,
                vendor_id: desc.vendor_id,
                product_id: desc.product_id,
                interface: desc.interface,
                class: desc.class,
                subclass: desc.subclass,
                protocol: desc.protocol,
                speed: desc.speed,
                device_interface_count: desc.device_interface_count,
                endpoints: desc.endpoints,
            });
        }
    }
    out
}

/// Returns attached USB-UVC cameras mediated behind trusted `xhci` for isolated Ring-3 drivers.
pub fn generic_uvc_cameras() -> Vec<GenericUvcCameraSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .filter(|d| d.uvc_camera.is_some())
        .count();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if let Some(ref uvc) = dev.uvc_camera {
                out.push(GenericUvcCameraSummary {
                    instance_id: dev.instance_id,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    speed: dev.speed,
                    uvc: uvc.clone(),
                });
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.connected {
            out.push(GenericUvcCameraSummary {
                instance_id: dev.instance_id,
                vendor_id: dev.vendor_id,
                product_id: dev.product_id,
                speed: 3,
                uvc: dev.parsed_uvc.clone(),
            });
        }
    }
    out
}

/// Resolves a `(vid, pid, iface_num)` grant to a unique live mediated USB `instance_id`.
///
/// Returns `Ok(None)` when absent, `Ok(Some(id))` when uniquely identified, and fails closed
/// with an error when multiple identical matching devices are simultaneously attached.
pub fn resolve_unique_generic_usb(
    vid: u16,
    pid: u16,
    iface_num: u8,
) -> Result<Option<u64>, alloc::string::String> {
    let mut matches = [0u64; 2];
    let mut count = 0usize;
    'outer: for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.vendor_id == vid
                && dev.product_id == pid
                && dev.interfaces.iter().any(|i| i.iface_num == iface_num)
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break 'outer;
                }
            }
        }
    }
    if count < matches.len() {
        for dev in UVC_REPLAY_DEVICES.lock().iter() {
            if dev.connected
                && dev.vendor_id == vid
                && dev.product_id == pid
                && dev.parsed_uvc.vs_interface == iface_num
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break;
                }
            }
        }
    }
    resolve_unique_usb_instance(matches[..count].iter().copied())
        .map_err(alloc::string::String::from)
}

/// Returns the mediated [`UsbInterfaceDesc`] for a pinned live `(instance_id, iface_num)`.
pub fn generic_usb_desc(instance_id: u64, iface_num: u8) -> Option<UsbInterfaceDesc> {
    for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.instance_id == instance_id {
                let device_interface_count = dev.total_alt0_ifaces;
                if let Some(iface) = dev.interfaces.iter().find(|i| i.iface_num == iface_num) {
                    let ep_count = iface.endpoints.iter().flatten().count();
                    let mut endpoints = Vec::with_capacity(ep_count);
                    for ep in iface.endpoints.iter().flatten() {
                        endpoints.push(ep.descriptor());
                    }
                    return Some(UsbInterfaceDesc {
                        vendor_id: dev.vendor_id,
                        product_id: dev.product_id,
                        interface: iface.iface_num,
                        class: iface.class,
                        subclass: iface.subclass,
                        protocol: iface.protocol,
                        speed: dev.speed,
                        device_interface_count,
                        endpoints,
                    });
                }
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.instance_id == instance_id {
            return dev.desc_for_iface(iface_num).ok();
        }
    }
    None
}

fn with_generic_usb<R>(
    instance_id: u64,
    iface_num: u8,
    f: impl FnOnce(&mut XhciController, &mut GenericUsbDevice) -> Result<R, i64>,
) -> Result<R, i64> {
    for ctrl in xhci_controllers_mut().iter_mut() {
        let pos = ctrl.generic_usb_devices.iter().position(|slot| {
            slot.as_ref().is_some_and(|d| {
                d.instance_id == instance_id
                    && d.interfaces.iter().any(|i| i.iface_num == iface_num)
            })
        });
        if let Some(idx) = pos
            && let Some(mut dev) = ctrl.generic_usb_devices[idx].take()
        {
            let res = f(ctrl, &mut dev);
            ctrl.generic_usb_devices[idx] = Some(dev);
            return res;
        }
    }
    Err(ENOENT)
}

/// Executes a scope-validated mediated EP0 control transfer on a pinned nonessential USB device.
pub fn generic_usb_control(
    instance_id: u64,
    iface_num: u8,
    setup: [u8; 8],
    data_out: &[u8],
    data_in: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_control_op(dev, iface_num, setup, data_out, data_in, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.control_for_iface(iface_num, setup, data_out, data_in);
    }
    Err(ENOENT)
}

/// Executes a mediated Bulk OUT transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_out(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    data: &[u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_out_op(dev, iface_num, ep_addr, data, timeout_ms)
    })
}

/// Executes a mediated Bulk IN transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_in(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    dst: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_in_op(dev, iface_num, ep_addr, dst, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.bulk_in_for_iface(iface_num, ep_addr, dst);
    }
    Err(ENOENT)
}

/// Resets and clears halt state on a Bulk endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_reset_ep(instance_id: u64, iface_num: u8, ep_addr: u8) -> Result<(), i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_reset_ep_op(dev, iface_num, ep_addr)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.reset_ep_for_iface(iface_num, ep_addr);
    }
    Err(ENOENT)
}

/// Stops any in-flight Bulk IN TRBs and clears buffered RX bytes on a pinned `(instance_id, iface)`
/// when an isolated Ring-3 driver exits, faults, or is cancelled.
pub fn generic_usb_quiesce_interface(instance_id: u64, iface_num: u8) {
    if with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_quiesce_iface_op(dev, iface_num);
        Ok(())
    })
    .is_ok()
    {
        return;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        dev.quiesce_endpoint();
    }
}

/// Returns `(bus, dev, func, cap_base, max_ports, connected_ports)` for each initialized xHCI controller.
pub fn controllers_info() -> Vec<(u8, u8, u8, u64, u8, Vec<u8>)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ctrls.len());
    for ctrl in ctrls {
        let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        let mut connected_mask = 0u64;
        for port in 1..=limit {
            if (ctrl.rd32(ctrl.portsc_addr(port)) & 1) != 0 {
                connected_mask |= 1u64 << port;
            }
        }
        let mut connected = Vec::with_capacity(connected_mask.count_ones() as usize);
        xhci_collect_connected_ports(connected_mask, &mut connected);
        out.push((
            ctrl.pci_loc.0,
            ctrl.pci_loc.1,
            ctrl.pci_loc.2,
            ctrl.cap_base,
            ctrl.max_ports,
            connected,
        ));
    }
    out
}

/// Executes a raw USB EP0 control transfer against an unbound connected root port.
#[expect(clippy::too_many_arguments)]
pub fn raw_control_transfer(
    ctrl_idx: usize,
    port: u8,
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    data_out: &[u8],
    in_len: u16,
) -> Result<Vec<u8>, String> {
    let dir_in = (bm_req & 0x80) != 0;
    if !dir_in && !crate::ring0::is_write_unlocked() {
        return Err(String::from(
            "USB OUT control transfer locked (press F8 to unlock Ring-0 writes)",
        ));
    }
    let xfer_len = if dir_in {
        in_len as usize
    } else {
        data_out.len()
    };
    if xfer_len > 1024 {
        return Err(String::from("USB control transfer exceeds 1024 bytes"));
    }
    let ctrl = xhci_controllers_mut().get_mut(ctrl_idx).ok_or_else(|| {
        let mut msg = String::with_capacity(48);
        write_xhci_ctrl_index_err_into(ctrl_idx, &mut msg);
        msg
    })?;
    let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
    if port == 0 || port > limit {
        let mut msg = String::with_capacity(56);
        write_xhci_port_range_err_into(port, limit, &mut msg);
        return Err(msg);
    }
    if ctrl.port_bound_slot[port as usize] != 0 {
        let mut msg = String::with_capacity(64);
        write_xhci_port_bound_err_into(port, &mut msg);
        return Err(msg);
    }
    ctrl.ensure_raw_buffers()?;
    let (dev_ctx, in_ctx, ep0_phys, raw_buf) = (
        ctrl.raw_dev_ctx,
        ctrl.raw_in_ctx,
        ctrl.raw_ep0_phys,
        ctrl.raw_buf,
    );
    let (slot_id, _speed, mut ep0_ring) = ctrl
        .setup_port_ep0(port, true, dev_ctx, in_ctx, ep0_phys)
        .map_err(|(_, step, detail)| {
            let mut msg = String::with_capacity(64);
            write_xhci_setup_err_into(port, step, detail, &mut msg);
            msg
        })?;
    if xfer_len > 0 {
        unsafe {
            if dir_in {
                core::ptr::write_bytes(raw_buf as *mut u8, 0, xfer_len);
            } else {
                core::ptr::copy_nonoverlapping(data_out.as_ptr(), raw_buf as *mut u8, xfer_len);
            }
        }
    }
    let data_arg = if xfer_len > 0 {
        Some((raw_buf, xfer_len as u16, dir_in))
    } else {
        None
    };
    let setup = make_setup(bm_req, b_req, w_val, w_idx, xfer_len as u16);
    let res = ctrl.control_transfer_len(slot_id, &mut ep0_ring, setup, data_arg);
    let out = if let Some(got) = res {
        if dir_in {
            let n = got.min(xfer_len);
            Ok(unsafe { core::slice::from_raw_parts(raw_buf as *const u8, n) }.to_vec())
        } else {
            Ok(Vec::new())
        }
    } else {
        let mut msg = String::with_capacity(64);
        write_xhci_xfer_err_into(ctrl_idx, port, &mut msg);
        Err(msg)
    };
    ctrl.disable_slot(slot_id);
    out
}

/// Returns metadata for the currently attached USB ADB interface, if any.
pub fn adb_info() -> Option<AdbDeviceInfo> {
    for ctrl in xhci_controllers() {
        if let Some(ref adb) = ctrl.adb_device {
            return Some(AdbDeviceInfo {
                controller_pci: ctrl.pci_loc,
                port: adb.port,
                route: adb.route,
                vendor: adb.vendor,
                product: adb.product,
                serial: adb.serial.clone(),
                in_mps: adb.in_mps,
                out_mps: adb.out_mps,
                composite_ncm: adb.composite_ncm,
            });
        }
    }
    None
}

fn with_usb_adb<R>(
    f: impl FnOnce(&mut XhciController, &mut AdbDevice) -> Result<R, String>,
) -> Result<R, String> {
    for ctrl in xhci_controllers_mut().iter_mut() {
        if let Some(mut adb) = ctrl.adb_device.take() {
            let res = f(ctrl, &mut adb);
            ctrl.adb_device = Some(adb);
            return res;
        }
    }
    Err(String::from("no USB ADB device attached"))
}

/// Reads up to `dst.len()` bytes from the attached USB ADB Bulk IN endpoint.
pub fn adb_read(dst: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
    with_usb_adb(|ctrl, adb| ctrl.adb_bulk_in_once(adb, dst, timeout_ms))
}

/// Discards buffered and already-queued USB ADB Bulk IN packets until `quiet_ms` elapses quietly.
pub fn adb_drain_rx(quiet_ms: u64) {
    let _ = with_usb_adb(|ctrl, adb| {
        adb.clear_rx();
        let mut scratch = [0u8; 4096];
        for _ in 0..16 {
            if ctrl.adb_bulk_in_once(adb, &mut scratch, quiet_ms).is_err() {
                break;
            }
        }
        adb.clear_rx();
        Ok(())
    });
}

/// Writes `data` (and an optional USB zero-length packet) to the attached USB ADB Bulk OUT endpoint.
pub fn adb_write(data: &[u8], send_zlp: bool, timeout_ms: u64) -> Result<(), String> {
    with_usb_adb(|ctrl, adb| {
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + 16_384).min(data.len());
            ctrl.adb_bulk_out_chunk(adb, &data[off..end], timeout_ms)?;
            off = end;
        }
        if send_zlp {
            ctrl.adb_bulk_out_chunk(adb, &[], timeout_ms)?;
        }
        Ok(())
    })
}

/// Returns live Interrupt IN ring diagnostics for every bound USB HID endpoint.
pub fn hid_status_lines() -> Vec<String> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.hid_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        for dev in &ctrl.hid_devices {
            let kind = match dev.kind {
                HidKind::Keyboard => "keyboard",
                HidKind::Mouse => "mouse",
                HidKind::Wheel(_) => "wheel_mouse",
                HidKind::AbsMouse => "abs_mouse",
                HidKind::Generic { .. } => "generic_hid",
            };
            let view = XhciHidStatusView {
                pci_loc: ctrl.pci_loc,
                port: dev.port,
                route: dev.route,
                slot_id: dev.slot_id,
                dci: dev.dci,
                kind,
                mps: dev.mps,
                report_len: usize::from(dev.report_len),
                events: dev.events,
                errors: u64::from(dev.errors),
                halted: dev.halted,
            };
            let mut line = String::with_capacity(112);
            let _ = write_xhci_hid_status_line_into(&mut line, &view);
            out.push(line);
        }
    }
    out
}
