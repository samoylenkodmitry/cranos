use alloc::vec::Vec;

use cranos_runtime::hda_xhci_hotpath::XhciSlotDispatch;
use cranos_runtime::usb_generic::GenericDmaPool;
use cranos_runtime::xhci_init::ControllerStart;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci;

use super::super::types::*;
use super::state::ControllerSlot;

pub(super) fn begin_controller_slot(slot: &mut ControllerSlot, pml4_phys: u64) -> ControllerStart {
    let now_ns = cpu::now_nanos();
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
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 0x10_0000, cpu::PAT_UC_BITS);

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

pub(super) fn configure_and_start_slot(slot: &ControllerSlot, has_intel_ehci: bool) {
    let Some(ctrl) = slot.ctrl.as_ref() else {
        return;
    };
    // Route Intel 7/8/9-series PCH switchable USB2/USB3 ports only after BAR0
    // validation, BIOS handoff, and controller reset succeed so a dead controller
    // cannot steal input devices from the companion EHCI controller.
    route_intel_xhci_ports(&slot.pci, has_intel_ehci);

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

    // Run controller (RS = 1) and flush the posted MMIO write so fast hardware clears
    // USBSTS.HCH within the same boot tick instead of sitting in `Starting` across the
    // next synchronous device probe.
    ctrl.wr32(ctrl.op_base, 1);
    let _ = ctrl.rd32(ctrl.op_base);
    let dl = cpu::now_nanos().saturating_add(100_000);
    while (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0 && cpu::now_nanos() < dl {
        core::hint::spin_loop();
    }
}

pub(super) fn halt_controller(ctrl: &XhciController) {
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
