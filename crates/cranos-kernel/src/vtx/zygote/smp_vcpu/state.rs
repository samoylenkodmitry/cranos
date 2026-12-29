use crate::cpu;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_linux_zygote::VtxLinuxVirtioBus;
use cranos_runtime::vtx_mmio::VtxGuestSnapshot;
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_pci_smp_linux::VtxVirtualIoapic;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_virtio::VtxVirtioBlk;
use cranos_runtime::vtx_zygote::VtxSyscallMsrState;

pub(in crate::vtx::zygote) struct Phase20SharedDevices {
    pub(in crate::vtx::zygote) bus: VtxDeviceBus,
    pub(in crate::vtx::zygote) blk_mmio: VtxVirtioBlk,
    pub(in crate::vtx::zygote) ioapic: VtxVirtualIoapic,
    pub(in crate::vtx::zygote) vmod: VtxLinuxVirtioBus,
}

pub(in crate::vtx::zygote) struct Phase20BootCheckpoint {
    pub(in crate::vtx::zygote) vcpu_snap: VtxGuestSnapshot,
    pub(in crate::vtx::zygote) syscall_msrs: VtxSyscallMsrState,
    pub(in crate::vtx::zygote) shadow_msrs: Vec<(u32, u64)>,
    pub(in crate::vtx::zygote) checkpoint_cpl: u8,
    pub(in crate::vtx::zygote) buf_va: u64,
    pub(in crate::vtx::zygote) buf_gpa: u64,
    pub(in crate::vtx::zygote) kernel_version: String,
    pub(in crate::vtx::zygote) online_cpus: String,
    pub(in crate::vtx::zygote) observed_cpu0: u16,
    pub(in crate::vtx::zygote) observed_cpu1: u16,
    pub(in crate::vtx::zygote) observed_cpu_back: u16,
    pub(in crate::vtx::zygote) base_portal_ok: bool,
    pub(in crate::vtx::zygote) base_portal_traversal_blocked: bool,
}

pub(in crate::vtx::zygote) struct Phase20WorkerOut {
    pub(in crate::vtx::zygote) host_apic_id: u32,
    pub(in crate::vtx::zygote) exits: u32,
    pub(in crate::vtx::zygote) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(in crate::vtx::zygote) ckpt: Option<Phase20BootCheckpoint>,
    pub(in crate::vtx::zygote) error: Option<String>,
}

pub(in crate::vtx) fn syscall_msrs_to_array(s: VtxSyscallMsrState) -> [u64; 5] {
    [s.star, s.lstar, s.cstar, s.fmask, s.kernel_gs_base]
}

pub(in crate::vtx) fn syscall_msrs_from_array(a: [u64; 5]) -> VtxSyscallMsrState {
    VtxSyscallMsrState {
        star: a[0],
        lstar: a[1],
        cstar: a[2],
        fmask: a[3],
        kernel_gs_base: a[4],
    }
}

pub(in crate::vtx) fn save_smp_lapic_state(apic_id: u8) -> VtxLapicSavedState {
    VtxLapicSavedState {
        apic_id,
        apic_base: VTX_LAPIC_MMIO_BASE | 0x800 | if apic_id == 0 { 0x100 } else { 0 },
        irr: [0; 4],
        lapic: VirtualLapic::for_pc_firmware(apic_id, cpu::tsc_hz().max(1_000_000_000))
            .snapshot_state(unsafe { core::arch::x86_64::_rdtsc() }),
    }
}
