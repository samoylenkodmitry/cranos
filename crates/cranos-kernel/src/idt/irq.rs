use core::arch::naked_asm;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::stubs::isr_lapic_eoi;

/// Dedicated EOI-only host IDT vector used for AP-core SVM preemption timer and wakeup IPIs.
pub const AP_SVM_WAKE_VECTOR: u8 = 0x42;
/// Dedicated host IDT vector for wired NIC (RTL8168 / Intel E1000e) RX MSI wakeups (`#415` p.139).
pub const NET_RX_IRQ_VECTOR: u8 = 0x43;

#[unsafe(no_mangle)]
static NET_RX_IRQ_PENDING: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
static NET_RX_IRQ_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if a wired NIC RX MSI interrupt has fired since the last wake drain.
pub fn has_net_rx_irq_pending() -> bool {
    NET_RX_IRQ_PENDING.load(Ordering::Acquire) != 0
}

/// Atomically drains the wired NIC RX IRQ pending latch, returning `true` if an IRQ fired.
pub fn take_net_rx_irq_pending() -> bool {
    NET_RX_IRQ_PENDING.swap(0, Ordering::AcqRel) != 0
}

/// Returns the cumulative count of hardware wired NIC RX MSI interrupts delivered to Core 0.
pub fn net_rx_irq_total() -> u64 {
    NET_RX_IRQ_TOTAL.load(Ordering::Acquire)
}

#[unsafe(naked)]
pub(super) extern "C" fn isr_net_rx_irq() {
    naked_asm!(
        "lock or dword ptr [rip + {pending}], 1",
        "lock inc qword ptr [rip + {total}]",
        "jmp {eoi_stub}",
        pending = sym NET_RX_IRQ_PENDING,
        total = sym NET_RX_IRQ_TOTAL,
        eoi_stub = sym isr_lapic_eoi,
    );
}

/// First host IDT vector reserved for passthrough GPU physical MSI/MSI-X delivery.
pub const GPU_MSI_VECTOR_BASE: u8 = 0x50;
/// Number of contiguous host IDT vectors (`0x50..=0x5F`) reserved for GPU passthrough interrupts.
pub const GPU_MSI_VECTOR_COUNT: usize = 16;

#[unsafe(no_mangle)]
static GPU_MSI_PENDING: AtomicU32 = AtomicU32::new(0);

/// Returns `true` if any physical GPU MSI/MSI-X slot is currently latched.
pub fn has_gpu_msi_pending() -> bool {
    GPU_MSI_PENDING.load(Ordering::Acquire) != 0
}

/// Atomically drains the latched bitmask of fired host GPU MSI/MSI-X slots (`0..16`).
pub fn take_gpu_msi_pending() -> u32 {
    GPU_MSI_PENDING.swap(0, Ordering::AcqRel)
}

/// Atomically clears and returns whether a single host GPU MSI/MSI-X `slot` (`0..16`) was latched.
pub fn take_gpu_msi_slot(slot: usize) -> bool {
    if slot >= GPU_MSI_VECTOR_COUNT {
        return false;
    }
    let mask = 1u32 << slot;
    (GPU_MSI_PENDING.fetch_and(!mask, Ordering::AcqRel) & mask) != 0
}

/// Clears any stale latched host GPU MSI/MSI-X interrupts before attach or after teardown.
pub fn clear_gpu_msi_pending() {
    GPU_MSI_PENDING.store(0, Ordering::Release);
}

macro_rules! gpu_msi_isr {
    ($name:ident, $slot:literal) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            naked_asm!(
                "lock or dword ptr [rip + {pending}], {bit}",
                "jmp {eoi_stub}",
                pending = sym GPU_MSI_PENDING,
                bit = const (1u32 << $slot),
                eoi_stub = sym isr_lapic_eoi,
            );
        }
    };
}

gpu_msi_isr!(isr_gpu_msi_0, 0);
gpu_msi_isr!(isr_gpu_msi_1, 1);
gpu_msi_isr!(isr_gpu_msi_2, 2);
gpu_msi_isr!(isr_gpu_msi_3, 3);
gpu_msi_isr!(isr_gpu_msi_4, 4);
gpu_msi_isr!(isr_gpu_msi_5, 5);
gpu_msi_isr!(isr_gpu_msi_6, 6);
gpu_msi_isr!(isr_gpu_msi_7, 7);
gpu_msi_isr!(isr_gpu_msi_8, 8);
gpu_msi_isr!(isr_gpu_msi_9, 9);
gpu_msi_isr!(isr_gpu_msi_10, 10);
gpu_msi_isr!(isr_gpu_msi_11, 11);
gpu_msi_isr!(isr_gpu_msi_12, 12);
gpu_msi_isr!(isr_gpu_msi_13, 13);
gpu_msi_isr!(isr_gpu_msi_14, 14);
gpu_msi_isr!(isr_gpu_msi_15, 15);

pub(super) const GPU_MSI_HANDLERS: [extern "C" fn(); GPU_MSI_VECTOR_COUNT] = [
    isr_gpu_msi_0,
    isr_gpu_msi_1,
    isr_gpu_msi_2,
    isr_gpu_msi_3,
    isr_gpu_msi_4,
    isr_gpu_msi_5,
    isr_gpu_msi_6,
    isr_gpu_msi_7,
    isr_gpu_msi_8,
    isr_gpu_msi_9,
    isr_gpu_msi_10,
    isr_gpu_msi_11,
    isr_gpu_msi_12,
    isr_gpu_msi_13,
    isr_gpu_msi_14,
    isr_gpu_msi_15,
];

/// First host IDT vector reserved for isolated Ring-3 PCI driver physical MSI delivery.
pub const DRIVER_MSI_VECTOR_BASE: u8 = 0x60;
/// Number of contiguous host IDT vectors (`0x60..=0x6F`) reserved for isolated PCI drivers.
pub const DRIVER_MSI_VECTOR_COUNT: usize = 16;

macro_rules! driver_msi_slot {
    ($isr:ident, $counter:ident) => {
        #[unsafe(no_mangle)]
        static $counter: AtomicU32 = AtomicU32::new(0);

        #[unsafe(naked)]
        extern "C" fn $isr() {
            naked_asm!(
                "lock inc dword ptr [rip + {counter}]",
                "jmp {eoi_stub}",
                counter = sym $counter,
                eoi_stub = sym isr_lapic_eoi,
            );
        }
    };
}

driver_msi_slot!(isr_driver_msi_0, DRIVER_MSI_COUNT_0);
driver_msi_slot!(isr_driver_msi_1, DRIVER_MSI_COUNT_1);
driver_msi_slot!(isr_driver_msi_2, DRIVER_MSI_COUNT_2);
driver_msi_slot!(isr_driver_msi_3, DRIVER_MSI_COUNT_3);
driver_msi_slot!(isr_driver_msi_4, DRIVER_MSI_COUNT_4);
driver_msi_slot!(isr_driver_msi_5, DRIVER_MSI_COUNT_5);
driver_msi_slot!(isr_driver_msi_6, DRIVER_MSI_COUNT_6);
driver_msi_slot!(isr_driver_msi_7, DRIVER_MSI_COUNT_7);
driver_msi_slot!(isr_driver_msi_8, DRIVER_MSI_COUNT_8);
driver_msi_slot!(isr_driver_msi_9, DRIVER_MSI_COUNT_9);
driver_msi_slot!(isr_driver_msi_10, DRIVER_MSI_COUNT_10);
driver_msi_slot!(isr_driver_msi_11, DRIVER_MSI_COUNT_11);
driver_msi_slot!(isr_driver_msi_12, DRIVER_MSI_COUNT_12);
driver_msi_slot!(isr_driver_msi_13, DRIVER_MSI_COUNT_13);
driver_msi_slot!(isr_driver_msi_14, DRIVER_MSI_COUNT_14);
driver_msi_slot!(isr_driver_msi_15, DRIVER_MSI_COUNT_15);

static DRIVER_MSI_COUNTS: [&AtomicU32; DRIVER_MSI_VECTOR_COUNT] = [
    &DRIVER_MSI_COUNT_0,
    &DRIVER_MSI_COUNT_1,
    &DRIVER_MSI_COUNT_2,
    &DRIVER_MSI_COUNT_3,
    &DRIVER_MSI_COUNT_4,
    &DRIVER_MSI_COUNT_5,
    &DRIVER_MSI_COUNT_6,
    &DRIVER_MSI_COUNT_7,
    &DRIVER_MSI_COUNT_8,
    &DRIVER_MSI_COUNT_9,
    &DRIVER_MSI_COUNT_10,
    &DRIVER_MSI_COUNT_11,
    &DRIVER_MSI_COUNT_12,
    &DRIVER_MSI_COUNT_13,
    &DRIVER_MSI_COUNT_14,
    &DRIVER_MSI_COUNT_15,
];

pub(super) const DRIVER_MSI_HANDLERS: [extern "C" fn(); DRIVER_MSI_VECTOR_COUNT] = [
    isr_driver_msi_0,
    isr_driver_msi_1,
    isr_driver_msi_2,
    isr_driver_msi_3,
    isr_driver_msi_4,
    isr_driver_msi_5,
    isr_driver_msi_6,
    isr_driver_msi_7,
    isr_driver_msi_8,
    isr_driver_msi_9,
    isr_driver_msi_10,
    isr_driver_msi_11,
    isr_driver_msi_12,
    isr_driver_msi_13,
    isr_driver_msi_14,
    isr_driver_msi_15,
];

/// Atomically drains and returns the number of hardware MSI interrupts delivered to driver `slot`.
pub fn take_driver_msi_count(slot: usize) -> u32 {
    DRIVER_MSI_COUNTS
        .get(slot)
        .map_or(0, |c| c.swap(0, Ordering::AcqRel))
}

/// Non-destructively peeks whether any hardware MSI interrupt is latched on driver `slot`.
pub fn peek_driver_msi_count(slot: usize) -> u32 {
    DRIVER_MSI_COUNTS
        .get(slot)
        .map_or(0, |c| c.load(Ordering::Acquire))
}

/// Clears any latched count for isolated driver MSI `slot` before enabling or after silencing MSI.
pub fn clear_driver_msi_slot(slot: usize) {
    if let Some(c) = DRIVER_MSI_COUNTS.get(slot) {
        c.store(0, Ordering::Release);
    }
}
