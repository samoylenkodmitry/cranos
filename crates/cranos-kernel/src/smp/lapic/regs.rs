use crate::cpu;

use super::state::{
    IA32_APIC_BASE_MSR, IA32_X2APIC_ICR_MSR, IA32_X2APIC_ID_MSR, IA32_X2APIC_LVT_ERR_MSR,
    IA32_X2APIC_LVT_LINT0_MSR, IA32_X2APIC_LVT_LINT1_MSR, IA32_X2APIC_LVT_PERF_MSR,
    IA32_X2APIC_LVT_THERMAL_MSR, IA32_X2APIC_SIVR_MSR, LAPIC_ICR_HI, LAPIC_ICR_LO, LAPIC_ID,
    LAPIC_LVT_ERR, LAPIC_LVT_LINT0, LAPIC_LVT_LINT1, LAPIC_LVT_PERF, LAPIC_LVT_THERMAL, LAPIC_SVR,
};

pub(in super::super) struct Lapic {
    pub(in super::super) mmio: u64,
    pub(in super::super) x2apic: bool,
}

impl Lapic {
    pub(in super::super) fn new(mmio_phys: u64, pml4_phys: u64) -> Self {
        let base_msr = unsafe { cpu::rdmsr(IA32_APIC_BASE_MSR) };
        let x2apic = (base_msr & (1 << 10)) != 0;
        let mmio = if mmio_phys != 0 {
            mmio_phys
        } else {
            base_msr & 0xFFFF_F000
        };
        if !x2apic {
            cpu::set_identity_range_cache_attr(pml4_phys, mmio, 4096, cpu::PAT_UC_BITS);
        }
        Self { mmio, x2apic }
    }

    pub(in super::super) fn enable(&self) {
        unsafe {
            if self.x2apic {
                let svr = cpu::rdmsr(IA32_X2APIC_SIVR_MSR);
                cpu::wrmsr(IA32_X2APIC_SIVR_MSR, svr | 0x1FF);
            } else {
                let ptr = (self.mmio as usize + LAPIC_SVR) as *mut u32;
                let v = ptr.read_volatile();
                ptr.write_volatile(v | 0x1FF);
            }
        }
    }

    pub(in super::super) fn current_id(&self) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(IA32_X2APIC_ID_MSR) as u32
            } else {
                let ptr = (self.mmio as usize + LAPIC_ID) as *const u32;
                ptr.read_volatile() >> 24
            }
        }
    }

    pub(in super::super) fn send_ipi(&self, dest_apic_id: u32, icr_lo: u32) {
        unsafe {
            if self.x2apic {
                let val = ((dest_apic_id as u64) << 32) | (icr_lo as u64);
                cpu::wrmsr(IA32_X2APIC_ICR_MSR, val);
            } else {
                let hi = (self.mmio as usize + LAPIC_ICR_HI) as *mut u32;
                let lo = (self.mmio as usize + LAPIC_ICR_LO) as *mut u32;
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
                hi.write_volatile(dest_apic_id << 24);
                lo.write_volatile(icr_lo);
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
            }
        }
    }

    pub(super) fn write_reg(&self, mmio_off: usize, x2_msr: u32, val: u32) {
        unsafe {
            if self.x2apic {
                cpu::wrmsr(x2_msr, val as u64);
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *mut u32;
                ptr.write_volatile(val);
            }
        }
    }

    pub(super) fn read_reg(&self, mmio_off: usize, x2_msr: u32) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(x2_msr) as u32
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *const u32;
                ptr.read_volatile()
            }
        }
    }

    pub(in super::super) fn mask_non_timer_lvts(&self) {
        const MASKED: u32 = 1 << 16;
        self.write_reg(LAPIC_LVT_THERMAL, IA32_X2APIC_LVT_THERMAL_MSR, MASKED);
        self.write_reg(LAPIC_LVT_PERF, IA32_X2APIC_LVT_PERF_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT0, IA32_X2APIC_LVT_LINT0_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT1, IA32_X2APIC_LVT_LINT1_MSR, MASKED);
        self.write_reg(LAPIC_LVT_ERR, IA32_X2APIC_LVT_ERR_MSR, MASKED);
    }
}
