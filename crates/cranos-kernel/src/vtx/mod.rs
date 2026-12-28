//! Ring-0 Intel VT-x (`VMX`) and Extended Page Table (`EPT`) hypervisor backend foundation.
//!
//! Provides:
//! - Fault-safe runtime CPU vendor and Intel VT-x/EPT capability probing (`GenuineIntel`
//!   CPUID VMX bit + `IA32_FEATURE_CONTROL` + `IA32_VMX_*` MSRs via `idt::safe_rdmsr_local`,
//!   never faulting with `#GP` on AMD or QEMU CPUs without VMX).
//! - Audited Ring-0 VMX instruction primitives (`vmxon`, `vmxoff`, `vmclear`, `vmptrld`,
//!   `vmread`, `vmwrite`, `invept`, `invvpid`) and RAII 4 KiB VMXON/VMCS region allocation.
//! - Owned 4-level physical Intel EPT page-table builder (`EptTable`) backed by CranOS's
//!   identity-mapped 4 KiB allocator with automatic RAII reclamation on [`Drop`].
//! - Unified hardware virtualization status JSON for `GET /vm/virt/status`.

mod ept;
mod ovmf_platform;
mod ovmf_zygote;
mod probes_core_devices;
mod probes_dual_os;
mod probes_lifecycle_arbiter;
mod probes_pool_media;
mod probes_runtime_gates;
mod probes_venus_services;
mod probes_vr_power_gates;
mod probes_warmup_sleep_gates;
mod smp_vm;
mod vcpu;
mod vmx_ops;
mod workspace;
mod zygote;

pub use ovmf_platform::{run_vtx_ovmf_platform_probe, run_vtx_uefi_ovmf_probe};
pub use ovmf_zygote::run_vtx_ovmf_zygote_probe;
pub use probes_core_devices::{
    run_vtx_container_probe, run_vtx_device_probe, run_vtx_net_fb_probe, run_vtx_snapshot_probe,
    run_vtx_virtio_probe,
};
pub use probes_dual_os::{run_vtx_media_balloon_probe, run_vtx_virtio_dual_os_probe};
pub use probes_lifecycle_arbiter::{
    run_vtx_bootstrap_driver_sandbox_probe, run_vtx_gpu_shared_arbiter_capture_probe,
    run_vtx_ipc_build_budget_probe, run_vtx_multiwindow_clipboard_intent_audio_probe,
    run_vtx_vtd_pci_lifecycle_probe,
};
pub use probes_pool_media::{run_vtx_gpu_snap_probe, run_vtx_mp_snd_probe, run_vtx_pool_probe};
pub use probes_runtime_gates::{
    run_vtx_ap_handback_wait_hiber_probe, run_vtx_direct_blk_eject_glx_gpuidle_probe,
    run_vtx_rcu_wait_cache_wake_probe, run_vtx_vkinit_cmdline_id_multiprotocol_probe,
};
pub use probes_venus_services::{
    run_vtx_host_services_dualos_probe, run_vtx_venus_v2_nested_probe,
};
pub use probes_vr_power_gates::{
    run_vtx_autonomous_loop_updates_tray_probe, run_vtx_idle_power_warm_display_probe,
    run_vtx_live_sleep_zerocopy_autoprep_probe, run_vtx_multidisplay_vfs_bootgate_probe,
    run_vtx_vr_zygote_dual_workload_probe,
};
pub use probes_warmup_sleep_gates::{
    run_vtx_async_wl_warm_vk_idle_ap_probe, run_vtx_halted_sleep_start_pages_probe,
    run_vtx_readahead_hint_driver_warmup_probe,
};
pub use smp_vm::{run_vtx_pci_smp_linux_probe, run_vtx_smp_huge_probe, run_vtx_smp_probe};
pub use vcpu::{boot_linux_bzimage_vtx, run_vtx_ondemand_guest_cycle, run_vtx_probe};
pub use vmx_ops::{is_supported, virt_status_json};
pub use workspace::exec_workspace_in_linux_vm_with_volumes;
pub use zygote::{run_vtx_linux_zygote_probe, run_vtx_zygote_probe};

#[expect(
    unused_imports,
    reason = "VT-x/EPT foundation API retained at crate::vtx::*"
)]
pub use ept::EptTable;
#[expect(
    unused_imports,
    reason = "VT-x/EPT foundation API retained at crate::vtx::*"
)]
pub use vcpu::{VtxLinuxBootReport, VtxVcpu};
#[expect(
    unused_imports,
    reason = "VT-x/EPT foundation API retained at crate::vtx::*"
)]
pub use vmx_ops::{
    InveptKind, InvvpidKind, VmxInstrError, VmxRegion, VtxGuestRegs, VtxProbe, VtxProbeReport,
    invept, invvpid, probe, vmclear, vmptrld, vmread, vmwrite, vmxoff, vmxon,
};
