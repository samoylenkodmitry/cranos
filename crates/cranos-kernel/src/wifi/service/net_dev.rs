use core::sync::atomic::Ordering;

use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::net_irq::{ArmOutcome, NicIrqStats};

use crate::cpu;
use crate::net::NetDevice;

use super::power::shutdown_for_reboot;
use super::types::{WIFI_DATA_PORT_OPEN, WIFI_LINK_EPOCH, WIFI_STATE, WIFI_STOPPED};

pub(super) struct Ax200NetDevice {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) pci_ids: (u16, u16),
    pub(super) mmio_base: u64,
    pub(super) mac: [u8; 6],
}

impl NetDevice for Ax200NetDevice {
    fn driver_name(&self) -> &'static str {
        "Intel AX200"
    }

    fn link_kind(&self) -> LinkKind {
        LinkKind::Wifi
    }

    fn pci_loc(&self) -> (u8, u8, u8) {
        self.pci_loc
    }

    fn pci_ids(&self) -> (u16, u16) {
        self.pci_ids
    }

    fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link_status(&self) -> (bool, u32, bool) {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return (false, 0, false);
        }
        let guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_ref() else {
            return (false, 0, false);
        };
        let open = svc.ctrl.is_data_port_open();
        let speed = if open {
            svc.ctrl.hw().link_speed_mbps().max(54)
        } else {
            0
        };
        (open, speed, true)
    }

    fn link_epoch(&self) -> u64 {
        WIFI_LINK_EPOCH.load(Ordering::Acquire)
    }

    fn set_promisc(&self, _enable: bool) {}

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_mut() else {
            return false;
        };
        svc.ctrl.send_eth_frame(frame)
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        if WIFI_STOPPED.load(Ordering::Acquire) || !WIFI_DATA_PORT_OPEN.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = WIFI_STATE.lock();
        let svc = guard.as_mut()?;
        // Avoid non-posted AX200 PCIe MMIO reads when the host-RAM RX status ring has no
        // completed descriptor (matching RTL8168's zero-MMIO idle poll). BSP's `wifi::poll_tick`
        // handles MLME timers and hardware error interrupts independently.
        if svc.ctrl.rx_queue_len() == 0 && svc.ctrl.hw().has_pending_rx_in_ram() {
            svc.poll_once(cpu::now_nanos());
        }
        let frame = svc.ctrl.pop_rx_eth()?;
        let n = frame.len().min(out.len());
        out[..n].copy_from_slice(&frame[..n]);
        Some(n)
    }

    fn counters(&self) -> (u64, u64) {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return (0, 0);
        }
        let guard = WIFI_STATE.lock();
        guard
            .as_ref()
            .map_or((0, 0), |svc| svc.ctrl.hw().counters())
    }

    fn irq_stats(&self) -> NicIrqStats {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return NicIrqStats::default();
        }
        let guard = WIFI_STATE.lock();
        guard
            .as_ref()
            .map_or_else(NicIrqStats::default, |svc| svc.ctrl.hw().irq_stats())
    }

    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return ArmOutcome::NotCapable;
        }
        let Some(mut guard) = WIFI_STATE.try_lock() else {
            return ArmOutcome::RxAlreadyPending;
        };
        let Some(svc) = guard.as_mut() else {
            return ArmOutcome::NotCapable;
        };
        let sw_rx_pending = svc.ctrl.rx_queue_len() > 0;
        svc.ctrl.hw_mut().arm_rx_irq_for_idle(sw_rx_pending)
    }

    fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_mut() else {
            return false;
        };
        svc.ctrl.hw_mut().disarm_rx_irq_on_wake(irq_fired)
    }

    fn suspend_rx_irq(&mut self) {
        if let Some(mut guard) = WIFI_STATE.try_lock()
            && let Some(svc) = guard.as_mut()
        {
            svc.ctrl.hw_mut().suspend_rx_irq();
        }
    }

    fn shutdown_dma(&self) {
        // Delegates to the single idempotent, non-blocking shutdown path shared with cpu::reboot().
        shutdown_for_reboot();
    }
}
