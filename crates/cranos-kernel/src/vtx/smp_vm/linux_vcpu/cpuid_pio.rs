use alloc::string::String;
use core::sync::atomic::AtomicBool;

use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{IoAccessSize, IoDirection, IoExitInfo, VmcallArgs};
use cranos_runtime::vtx_pci_smp_linux::{VtxPciEcam, VtxVirtioBalloon, VtxVirtualIoapic};
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::vcpu::filter_linux_cpuid;
use super::super::super::vmx_ops::VtxGuestRegs;
use crate::sync::SpinMutex;

pub(in crate::vtx) fn filter_linux_cpuid_smp(
    leaf: u32,
    subleaf: u32,
    apic_id: u8,
    vcpu_count: u8,
) -> (u64, u64, u64, u64) {
    let (mut eax, mut ebx, ecx, mut edx) = filter_linux_cpuid(leaf, subleaf);
    if leaf == 1 {
        ebx = (ebx & 0x0000_FFFF) | (u64::from(vcpu_count) << 16) | (u64::from(apic_id) << 24);
        edx |= (1 << 9) | (1 << 28); // APIC + HTT
    } else if leaf == 4 && (eax & 0x1F) != 0 {
        eax = (eax & 0x03FF_FFFF) | (u64::from(vcpu_count.saturating_sub(1)) << 26);
    } else if leaf == 0x8000_0008 {
        return (
            eax,
            ebx,
            (ecx & !0xFF) | u64::from(vcpu_count.saturating_sub(1)),
            edx,
        );
    }
    (eax, ebx, ecx, edx)
}

pub(in crate::vtx::smp_vm) struct SmpLinuxSharedDevices {
    pub(in crate::vtx::smp_vm) bus: VtxDeviceBus,
    pub(in crate::vtx::smp_vm) blk: VtxVirtioBlk,
    pub(in crate::vtx::smp_vm) balloon: VtxVirtioBalloon,
    pub(in crate::vtx::smp_vm) ioapic: VtxVirtualIoapic,
    pub(in crate::vtx::smp_vm) ecam: VtxPciEcam,
    pub(in crate::vtx::smp_vm) balloon_mmio_accesses: u32,
}

pub(super) struct SmpVcpuCtx<'a> {
    pub(super) apic_id: u8,
    pub(super) vcpu_count: u8,
    pub(super) sparse: &'a SparseVmFramesGuard,
    pub(super) smp: &'a SpinMutex<VtxSmpGuest>,
    pub(super) devs: &'a SpinMutex<SmpLinuxSharedDevices>,
    pub(super) smp_done: &'a AtomicBool,
    pub(super) abort: &'a AtomicBool,
}

pub(in crate::vtx) fn dispatch_pio_with_regs(
    regs: &mut VtxGuestRegs,
    bus: &mut VtxDeviceBus,
    io: IoExitInfo,
) {
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    match io.direction {
        IoDirection::Out => {
            if io.is_string {
                return;
            }
            let mask = match io.size {
                IoAccessSize::Byte1 => 0xFF,
                IoAccessSize::Word2 => 0xFFFF,
                IoAccessSize::Dword4 => 0xFFFF_FFFF,
            };
            bus.pio_out(io.port, width, (regs.rax & mask) as u32);
        }
        IoDirection::In => {
            if io.is_string {
                return;
            }
            let val = u64::from(bus.pio_in(io.port, width));
            match io.size {
                IoAccessSize::Byte1 => regs.rax = (regs.rax & !0xFF) | (val & 0xFF),
                IoAccessSize::Word2 => regs.rax = (regs.rax & !0xFFFF) | (val & 0xFFFF),
                IoAccessSize::Dword4 => regs.rax = val & 0xFFFF_FFFF,
            }
        }
    }
}

pub(in crate::vtx::smp_vm) struct LinuxSmpWorkerOutcome {
    pub(in crate::vtx::smp_vm) host_apic_id: u32,
    pub(in crate::vtx::smp_vm) vpid: u16,
    pub(in crate::vtx::smp_vm) exits: u32,
    pub(in crate::vtx::smp_vm) done_args: Option<VmcallArgs>,
    pub(in crate::vtx::smp_vm) online_cpus: String,
    pub(in crate::vtx::smp_vm) error: Option<String>,
}
