use core::arch::asm;

use crate::gdt::KERNEL_CS;
use cranos_x86::descriptors::DescriptorTablePointer as IdtPointer;
use cranos_x86::idt::IdtEntry;

use super::irq::{
    DRIVER_MSI_HANDLERS, DRIVER_MSI_VECTOR_BASE, GPU_MSI_HANDLERS, GPU_MSI_VECTOR_BASE,
    NET_RX_IRQ_VECTOR, isr_net_rx_irq,
};
use super::stubs::{
    isr_bp, isr_db, isr_de, isr_df, isr_gp, isr_lapic_eoi, isr_lapic_timer, isr_mf, isr_nm,
    isr_nmi, isr_np, isr_pf, isr_ring3_exit, isr_ring3_syscall, isr_spurious, isr_ss, isr_ts,
    isr_ud, isr_xm,
};

#[inline]
const fn kernel_interrupt_gate(handler: u64, ist: u8) -> IdtEntry {
    IdtEntry::interrupt_gate(KERNEL_CS, handler, ist)
}

#[inline]
const fn user_interrupt_gate(handler: u64, ist: u8) -> IdtEntry {
    IdtEntry::user_interrupt_gate(KERNEL_CS, handler, ist)
}

static mut IDT: [IdtEntry; 256] = [IdtEntry::missing(); 256];

pub fn init() {
    unsafe {
        // Mask all legacy 8259A PIC IRQs before ever enabling interrupts for HLT idle.
        crate::serial::outb(0x21, 0xFF);
        crate::serial::outb(0xA1, 0xFF);

        IDT[0] = kernel_interrupt_gate(isr_de as *const () as u64, 0);
        IDT[1] = kernel_interrupt_gate(isr_db as *const () as u64, 0);
        IDT[2] = kernel_interrupt_gate(isr_nmi as *const () as u64, 0);
        IDT[3] = kernel_interrupt_gate(isr_bp as *const () as u64, 0);
        IDT[6] = kernel_interrupt_gate(isr_ud as *const () as u64, 0);
        IDT[7] = kernel_interrupt_gate(isr_nm as *const () as u64, 0);
        IDT[8] = kernel_interrupt_gate(isr_df as *const () as u64, 1); // IST1
        IDT[10] = kernel_interrupt_gate(isr_ts as *const () as u64, 0);
        IDT[11] = kernel_interrupt_gate(isr_np as *const () as u64, 0);
        IDT[12] = kernel_interrupt_gate(isr_ss as *const () as u64, 0);
        IDT[13] = kernel_interrupt_gate(isr_gp as *const () as u64, 0);
        IDT[14] = kernel_interrupt_gate(isr_pf as *const () as u64, 0);
        IDT[16] = kernel_interrupt_gate(isr_mf as *const () as u64, 0);
        IDT[19] = kernel_interrupt_gate(isr_xm as *const () as u64, 0);

        let eoi_entry = kernel_interrupt_gate(isr_lapic_eoi as *const () as u64, 0);
        let idt_ptr = &raw mut IDT;
        let idt = &mut *idt_ptr;
        idt[32..=254].fill(eoi_entry);
        // Preemptive 250 Hz LAPIC timer tick (DPL=0; used for idle HLT wakeup + Ring-3 timeouts)
        IDT[0x40] = kernel_interrupt_gate(isr_lapic_timer as *const () as u64, 0);
        // Wired NIC RX MSI wakeup gate (0x43; wakes BSP immediately out of idle HLT / CC6)
        IDT[NET_RX_IRQ_VECTOR as usize] =
            kernel_interrupt_gate(isr_net_rx_irq as *const () as u64, 0);
        // Passthrough GPU physical MSI/MSI-X delivery slots (0x50..=0x5F)
        for (slot, handler) in GPU_MSI_HANDLERS.iter().enumerate() {
            let vec = GPU_MSI_VECTOR_BASE as usize + slot;
            IDT[vec] = kernel_interrupt_gate(*handler as *const () as u64, 0);
        }
        // Isolated Ring-3 PCI driver physical MSI delivery slots (0x60..=0x6F)
        for (slot, handler) in DRIVER_MSI_HANDLERS.iter().enumerate() {
            let vec = DRIVER_MSI_VECTOR_BASE as usize + slot;
            IDT[vec] = kernel_interrupt_gate(*handler as *const () as u64, 0);
        }
        // Clean Ring-3 sandbox exit gate (DPL=3)
        IDT[0x80] = user_interrupt_gate(isr_ring3_exit as *const () as u64, 0);
        // Headless Ring-3 worker syscall gate (DPL=3)
        IDT[0x81] = user_interrupt_gate(isr_ring3_syscall as *const () as u64, 0);
        IDT[0xFF] = kernel_interrupt_gate(isr_spurious as *const () as u64, 0);
        load();
    }
}

pub fn load() {
    unsafe {
        let idtr = IdtPointer {
            limit: (core::mem::size_of::<[IdtEntry; 256]>() - 1) as u16,
            base: &raw const IDT as u64,
        };
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    }
}
