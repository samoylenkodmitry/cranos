use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::driver_sdk::{DriverManifest, GrantTable};
use cranos_runtime::kernel_driver_build_intents_hotpath::format_usb_iface_claimed_err;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::assign_copy_slice_reusing_capacity;
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, WORKER_STACK_LEN, Workspace};

use crate::worker::{DriverRunOutcome, HeadlessProcess, WorkerConfig};
use crate::xhci;

use super::super::state::HOST;
use super::attach::PciDriverBinding;

pub(crate) struct UsbInterfaceQuiesceGuard(Vec<(u64, u8)>);

impl UsbInterfaceQuiesceGuard {
    pub(crate) fn new(pinned: Vec<(u64, u8)>) -> Self {
        Self(pinned)
    }
}

impl Drop for UsbInterfaceQuiesceGuard {
    fn drop(&mut self) {
        for &(instance_id, iface) in &self.0 {
            xhci::generic_usb_quiesce_interface(instance_id, iface);
        }
    }
}

struct TrialUsbClaimGuard(bool);

impl TrialUsbClaimGuard {
    fn acquire(pinned: &[(u64, u8)]) -> Self {
        if !pinned.is_empty() {
            assign_copy_slice_reusing_capacity(&mut HOST.lock().active_trial_usb, pinned);
            Self(true)
        } else {
            Self(false)
        }
    }
}

impl Drop for TrialUsbClaimGuard {
    fn drop(&mut self) {
        if self.0 {
            HOST.lock().active_trial_usb.clear();
        }
    }
}

pub(crate) fn check_trial_usb_free(requested: &[(u64, u8)]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    let host = HOST.lock();
    for &(inst, iface) in requested {
        if host.active_trial_usb.contains(&(inst, iface)) {
            return Err(format_usb_iface_claimed_err(inst, iface, None));
        }
    }
    Ok(())
}

pub(crate) fn installed_manifest_for_service(name: &str) -> Option<DriverManifest> {
    HOST.lock().registry.installed(name).cloned()
}

pub(crate) fn record_service_receipt(
    action: &str,
    manifest: &DriverManifest,
    ok: bool,
    fault_vector: Option<u64>,
    detail: String,
) {
    HOST.lock()
        .registry
        .record_runtime_receipt(action, manifest, ok, fault_vector, detail);
}

pub(in crate::driver_host) async fn run_driver_once(
    manifest: &DriverManifest,
    elf: &[u8],
    args: Vec<String>,
    time_budget_ns: u64,
    iommu_ok: bool,
) -> Result<DriverRunOutcome, String> {
    let grants = GrantTable::from_manifest_with_usb_resolver(
        manifest,
        iommu_ok,
        xhci::resolve_unique_generic_usb,
    )?;
    let pinned_usb = grants.pinned_usb_interfaces();
    crate::driver_service::check_usb_interfaces_available(&pinned_usb)?;
    let _trial_usb_claim = TrialUsbClaimGuard::acquire(&pinned_usb);
    let pci_spec = grants.pci_grant_spec();
    let _usb_quiesce = UsbInterfaceQuiesceGuard::new(pinned_usb);
    let cfg = WorkerConfig {
        args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: DEFAULT_MEMORY_LIMIT,
        stack_len: WORKER_STACK_LEN,
        time_budget_ns,
        depth: 0,
    };
    let mut proc = HeadlessProcess::load_with_grants(elf, cfg, grants)?;
    let pci_binding = PciDriverBinding::attach(manifest, pci_spec)?;
    proc.attach_pci_binding(pci_binding);
    crate::worker::run_loaded_driver(proc, Workspace::default()).await
}
