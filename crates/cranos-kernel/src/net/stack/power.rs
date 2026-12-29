use core::sync::atomic::Ordering;

use cranos_net::device::MAX_TCP_CONNS;
use cranos_runtime::net_irq::IrqMode;

use crate::cpu;

use super::super::listener::ApiConnState;
use super::state::{NET_IRQ_ARMED, NET_IRQ_CAPABLE, NET_READY, NET_STATE, is_airgap};

/// Quiesces NIC RX/TX DMA rings and clears bus-mastering before ACPI S3 sleep while
/// preserving interface state, IPv4 leases, and router configuration for fast resume.
pub fn suspend_for_s3() {
    NET_READY.store(false, Ordering::Release);
    NET_IRQ_CAPABLE.store(false, Ordering::Release);
    NET_IRQ_ARMED.store(false, Ordering::Release);
    let _ = crate::idt::take_net_rx_irq_pending();
    if let Some(st) = NET_STATE.lock().as_mut() {
        for i in 0..MAX_TCP_CONNS {
            if st.api_conns[i].state != ApiConnState::Free {
                st.reset_api_conn(i);
            }
        }
        for ki in &mut st.engine.ifaces {
            ki.hw.suspend_rx_irq();
            ki.hw.shutdown_dma();
        }
    }
}

/// Restores wired Ethernet NICs after ACPI S3 resume using existing DMA rings and leases.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    if is_airgap() {
        return 0;
    }
    let mut resumed = 0usize;
    let mut guard = NET_STATE.lock();
    if let Some(st) = guard.as_mut() {
        for ki in &mut st.engine.ifaces {
            if ki.hw.resume_dma(pml4_phys) {
                resumed += 1;
            }
        }
        let now = cpu::now_nanos();
        st.poll_interfaces(now);
        let irq_capable = st
            .engine
            .ifaces
            .iter()
            .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
        NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
        NET_IRQ_ARMED.store(false, Ordering::Release);
        NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
    }
    resumed
}

/// Disables NIC RX/TX DMA rings, masks NIC interrupts, and clears PCI bus-mastering before reboot.
pub fn shutdown_for_reboot() {
    if !NET_READY.swap(false, Ordering::AcqRel) {
        return;
    }
    NET_IRQ_CAPABLE.store(false, Ordering::Release);
    NET_IRQ_ARMED.store(false, Ordering::Release);
    let deadline = cpu::now_nanos().saturating_add(20_000_000);
    let guard = loop {
        if let Some(g) = NET_STATE.try_lock() {
            break Some(g);
        }
        if cpu::now_nanos() >= deadline {
            break None;
        }
        core::hint::spin_loop();
    };
    if let Some(guard) = guard
        && let Some(st) = guard.as_ref()
    {
        for ki in &st.engine.ifaces {
            ki.hw.shutdown_dma();
        }
    }
}
