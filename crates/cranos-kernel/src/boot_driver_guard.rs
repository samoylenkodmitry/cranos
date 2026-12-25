//! Kernel governance state and HTTP endpoints for the boot-critical driver safety envelope and
//! owner-authorized autonomous policy gate (`GET /drivers/policy/status`,
//! `POST /drivers/policy/evaluate`, `POST /drivers/policy/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::boot_driver_guard::{
    AdmissionOperation, AdmissionRequest, BOOT_DRIVER_GUARD_ABI_VERSION, BootCriticalRegistry,
    BootGuardSelftestReport, DriverAdmissionGuard, KernelBootGeneration, KernelPipelineState,
    OwnerAuthorization, PciBdf, PciDeviceDescriptor, PlatformDeviceRole, TestReceiptPayload,
    VerifiedTestReceipt, run_selftest,
};

use crate::sync::SpinMutex;
use crate::tools::{extract_json_bool, extract_json_str, extract_json_u64, json_escape};

const DEFAULT_OWNER_SESSION_SECRET: [u8; 32] = [0x63; 32];
const DEFAULT_VERIFIER_SECRET: [u8; 32] = [0x36; 32];

struct BootDriverGuardState {
    guard: Option<DriverAdmissionGuard>,
    selftest_runs: u64,
    last_selftest: Option<BootGuardSelftestReport>,
}

impl BootDriverGuardState {
    const fn new() -> Self {
        Self {
            guard: None,
            selftest_runs: 0,
            last_selftest: None,
        }
    }

    fn ensure_guard(&mut self) -> &mut DriverAdmissionGuard {
        self.guard.get_or_insert_with(|| {
            let mut registry = BootCriticalRegistry::new();
            if let Some((bus, dev, func)) = crate::hw_watchdog::claimed_pci_bdf()
                && let Some(bdf) = PciBdf::new(bus, dev, func)
            {
                registry.register_watchdog(bdf);
            }
            DriverAdmissionGuard::new(
                DEFAULT_OWNER_SESSION_SECRET,
                DEFAULT_VERIFIER_SECRET,
                registry,
            )
        })
    }
}

static STATE: SpinMutex<BootDriverGuardState> = SpinMutex::new(BootDriverGuardState::new());

fn hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn parse_hex_32(text: &str) -> Option<[u8; 32]> {
    let trimmed = text.trim().strip_prefix("0x").unwrap_or(text.trim());
    if trimmed.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&trimmed[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn parse_operation(name: &str) -> Option<AdmissionOperation> {
    match name {
        "driver.trial" => Some(AdmissionOperation::DriverTrial),
        "driver.install" => Some(AdmissionOperation::DriverInstall),
        "kernel.trial" => Some(AdmissionOperation::KernelTrial),
        "kernel.promote" => Some(AdmissionOperation::KernelPromote),
        _ => None,
    }
}

fn parse_platform_role(name: &str) -> PlatformDeviceRole {
    match name {
        "boot_volume_host" => PlatformDeviceRole::BootVolumeHost,
        "esp_or_recovery_host" => PlatformDeviceRole::EspOrRecoveryHost,
        "iommu_hardware" => PlatformDeviceRole::IommuHardware,
        "hardware_watchdog" => PlatformDeviceRole::HardwareWatchdog,
        "platform_interrupt_fabric" => PlatformDeviceRole::PlatformInterruptFabric,
        "secondary_data_storage" => PlatformDeviceRole::SecondaryDataStorage,
        "discrete_accelerator" => PlatformDeviceRole::DiscreteAccelerator,
        "hot_pluggable_usb_peripheral" => PlatformDeviceRole::HotPluggableUsbPeripheral,
        _ => PlatformDeviceRole::General,
    }
}

fn parse_generation(name: &str) -> KernelBootGeneration {
    match name {
        "candidate" | "B" | "b" => KernelBootGeneration::Candidate,
        "recovery" | "R" | "r" => KernelBootGeneration::Recovery,
        _ => KernelBootGeneration::Stable,
    }
}

fn format_selftest_report(report: &BootGuardSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"classifications_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_admissions\":{},\"policy_corruptions\":{},\"ledger_roundtrip_verified\":{},\"audit_chain_verified\":{},\"audit_receipts_recorded\":{}}}",
        report.passed,
        report.classifications_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_admissions,
        report.policy_corruptions,
        report.ledger_roundtrip_verified,
        report.audit_chain_verified,
        report.audit_receipts_recorded,
    )
}

/// JSON telemetry payload for `GET /drivers/policy/status`.
pub fn status_json() -> String {
    let wd = crate::hw_watchdog::status();
    let wd_present = wd.bdf.is_some();
    let wd_bdf_json = match wd.bdf {
        Some((bus, dev, func)) => format!("\"{bus:02x}:{dev:02x}.{func}\""),
        None => String::from("null"),
    };
    let iommu_hw_present = crate::iommu::hw_present();
    let iommu_pci_isolatable = crate::iommu::pci_isolatable();
    let iommu_quarantined = crate::iommu::is_quarantined();
    let boot_slots_mounted = crate::boot_slots::mounted();
    let active_slot = crate::boot_slots::active_slot_label();

    let (policy, stats, head_hash, selftest_runs, last_selftest) = {
        let mut st = STATE.lock();
        let runs = st.selftest_runs;
        let last = st.last_selftest;
        let guard = st.ensure_guard();
        (
            *guard.policy(),
            guard.stats(),
            guard.audit_head_hash(),
            runs,
            last,
        )
    };
    let ledger_crc32 = policy.ledger_crc32().unwrap_or(0);
    let head_hex = hex_32(&head_hash);
    let last_json = match last_selftest {
        Some(ref report) => format_selftest_report(report),
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"abi_version\":\"{BOOT_DRIVER_GUARD_ABI_VERSION:#018x}\",\"policy\":{{\"version\":{},\"ledger_magic\":\"CRNPOL01\",\"ledger_crc32\":\"{ledger_crc32:#010x}\",\"peripheral_mode\":\"{}\",\"managed_device_mode\":\"{}\",\"boot_critical_mode\":\"{}\",\"max_concurrent_trials\":{},\"min_adversarial_probes\":{},\"min_fault_recovery_cycles\":{},\"receipt_max_age_secs\":{},\"require_iommu_for_dma\":{},\"require_hw_watchdog_when_present\":{},\"block_immutable_recovery_writes\":{}}},\"hardware\":{{\"iommu_hw_present\":{iommu_hw_present},\"iommu_pci_isolatable\":{iommu_pci_isolatable},\"iommu_quarantined\":{iommu_quarantined},\"watchdog_kind\":\"{}\",\"watchdog_present\":{wd_present},\"watchdog_armed\":{},\"watchdog_bdf\":{wd_bdf_json},\"boot_slots_mounted\":{boot_slots_mounted},\"active_slot\":\"{}\"}},\"stats\":{{\"admitted_count\":{},\"denied_count\":{},\"policy_updates_applied\":{},\"policy_updates_denied\":{},\"recovery_writes_blocked\":{},\"active_trials\":{},\"total_audit_receipts\":{},\"audit_head_hash\":\"{head_hex}\"}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n",
        policy.policy_version,
        policy.peripheral_mode.as_str(),
        policy.managed_device_mode.as_str(),
        policy.boot_critical_mode.as_str(),
        policy.max_concurrent_trials,
        policy.min_adversarial_probes,
        policy.min_fault_recovery_cycles,
        policy.receipt_max_age_secs,
        policy.require_iommu_for_dma,
        policy.require_hw_watchdog_when_present,
        policy.block_immutable_recovery_writes,
        json_escape(wd.kind),
        wd.armed,
        json_escape(active_slot),
        stats.admitted_count,
        stats.denied_count,
        stats.policy_updates_applied,
        stats.policy_updates_denied,
        stats.recovery_writes_blocked,
        stats.active_trials,
        stats.total_audit_receipts,
    )
}

/// Evaluate a JSON admission request against the live boot-driver safety envelope for
/// `POST /drivers/policy/evaluate`.
pub fn evaluate_json(body: &str) -> Result<String, String> {
    let op_str = extract_json_str(body, "operation")
        .ok_or_else(|| String::from("missing field 'operation'"))?;
    let operation =
        parse_operation(&op_str).ok_or_else(|| format!("unsupported operation '{op_str}'"))?;

    let bus = u8::try_from(extract_json_u64(body, "bus").unwrap_or(0))
        .map_err(|_| String::from("invalid PCI bus"))?;
    let dev = u8::try_from(extract_json_u64(body, "device").unwrap_or(0))
        .map_err(|_| String::from("invalid PCI device"))?;
    let func = u8::try_from(extract_json_u64(body, "function").unwrap_or(0))
        .map_err(|_| String::from("invalid PCI function"))?;
    let bdf = PciBdf::new(bus, dev, func).ok_or_else(|| String::from("PCI BDF out of range"))?;

    let vendor_id = u16::try_from(extract_json_u64(body, "vendor_id").unwrap_or(0))
        .map_err(|_| String::from("invalid vendor_id"))?;
    let device_id = u16::try_from(extract_json_u64(body, "device_id").unwrap_or(0))
        .map_err(|_| String::from("invalid device_id"))?;
    let class_code = u8::try_from(extract_json_u64(body, "class_code").unwrap_or(0xFF))
        .map_err(|_| String::from("invalid class_code"))?;
    let subclass = u8::try_from(extract_json_u64(body, "subclass").unwrap_or(0xFF))
        .map_err(|_| String::from("invalid subclass"))?;
    let prog_if = u8::try_from(extract_json_u64(body, "prog_if").unwrap_or(0))
        .map_err(|_| String::from("invalid prog_if"))?;
    let dma_capable = extract_json_bool(body, "dma_capable").unwrap_or(true);
    let platform_role = extract_json_str(body, "platform_role")
        .as_deref()
        .map(parse_platform_role)
        .unwrap_or(PlatformDeviceRole::General);

    let device = PciDeviceDescriptor {
        bdf,
        vendor_id,
        device_id,
        class_code,
        subclass,
        prog_if,
        dma_capable,
        platform_role,
    };

    let artifact_sha256 = extract_json_str(body, "artifact_sha256")
        .and_then(|s| parse_hex_32(&s))
        .unwrap_or([0u8; 32]);
    let source_sha256 = extract_json_str(body, "source_sha256")
        .and_then(|s| parse_hex_32(&s))
        .unwrap_or([0u8; 32]);
    let abi_version =
        extract_json_u64(body, "abi_version").unwrap_or(BOOT_DRIVER_GUARD_ABI_VERSION);
    let target_device_id =
        extract_json_u64(body, "target_device_id").unwrap_or_else(|| device.canonical_device_id());
    let now_secs = extract_json_u64(body, "now_secs").unwrap_or(1);

    let wd = crate::hw_watchdog::status();
    let iommu_available = crate::iommu::hw_present() && crate::iommu::pci_isolatable();
    let active_slot = crate::boot_slots::active_slot_label();
    let pipeline = KernelPipelineState {
        active_generation: extract_json_str(body, "active_generation")
            .as_deref()
            .map(parse_generation)
            .unwrap_or_else(|| parse_generation(active_slot)),
        candidate_armed: extract_json_bool(body, "candidate_armed").unwrap_or(false),
        stable_intact: extract_json_bool(body, "stable_intact")
            .unwrap_or_else(crate::boot_slots::mounted),
        recovery_intact: extract_json_bool(body, "recovery_intact")
            .unwrap_or_else(crate::boot_slots::mounted),
        hardware_watchdog_present: wd.bdf.is_some(),
        hardware_watchdog_armed: wd.armed,
        iommu_available,
        iommu_active_for_target: iommu_available
            && extract_json_bool(body, "iommu_active_for_target").unwrap_or(false),
    };

    let test_receipt = extract_json_str(body, "receipt_hash")
        .and_then(|s| parse_hex_32(&s))
        .map(|receipt_hash| VerifiedTestReceipt {
            payload: TestReceiptPayload {
                receipt_nonce: extract_json_u64(body, "receipt_nonce").unwrap_or(0),
                issued_at_secs: extract_json_u64(body, "receipt_issued_at_secs").unwrap_or(0),
                artifact_sha256,
                source_sha256,
                abi_version,
                target_device_id,
                adversarial_probes_passed: u32::try_from(
                    extract_json_u64(body, "adversarial_probes_passed").unwrap_or(0),
                )
                .unwrap_or(u32::MAX),
                fault_recovery_cycles_passed: u32::try_from(
                    extract_json_u64(body, "fault_recovery_cycles_passed").unwrap_or(0),
                )
                .unwrap_or(u32::MAX),
                unauthorized_accesses: extract_json_u64(body, "unauthorized_accesses").unwrap_or(0),
                leaked_resources: u32::try_from(
                    extract_json_u64(body, "leaked_resources").unwrap_or(0),
                )
                .unwrap_or(u32::MAX),
                iommu_verified: extract_json_bool(body, "iommu_verified").unwrap_or(false),
            },
            receipt_hash,
        });

    let owner_auth = extract_json_str(body, "owner_auth_tag")
        .and_then(|s| parse_hex_32(&s))
        .map(|tag_sha256| OwnerAuthorization {
            nonce: extract_json_u64(body, "owner_auth_nonce").unwrap_or(0),
            issued_at_secs: extract_json_u64(body, "owner_auth_issued_at_secs").unwrap_or(0),
            tag_sha256,
        });

    let req = AdmissionRequest {
        operation,
        device,
        artifact_sha256,
        source_sha256,
        abi_version,
        target_device_id,
        now_secs,
        pipeline,
        test_receipt,
        owner_auth,
    };

    let (classification, outcome, head_hash, audit_seq) = {
        let mut st = STATE.lock();
        let guard = st.ensure_guard();
        let classification = guard.classify(&device);
        let outcome = guard.evaluate(&req);
        let head = guard.audit_head_hash();
        let seq = guard.stats().total_audit_receipts;
        (classification, outcome, head, seq)
    };
    let chain_hash_hex = hex_32(&head_hash);

    match outcome {
        Ok(audit) => Ok(format!(
            "{{\"ok\":true,\"admitted\":true,\"operation\":\"{}\",\"criticality\":\"{}\",\"device_kind\":\"{}\",\"allows_ring3_dynamic_driver\":{},\"requires_iommu\":{},\"requires_kernel_3gen_pipeline\":{},\"owner_authorized\":{},\"audit_seq\":{},\"audit_chain_hash\":\"{}\"}}\n",
            operation.as_str(),
            classification.criticality.as_str(),
            classification.kind.as_str(),
            classification.allows_ring3_dynamic_driver,
            classification.requires_iommu,
            classification.requires_kernel_3gen_pipeline,
            audit.owner_authorized,
            audit.seq,
            hex_32(&audit.chain_hash),
        )),
        Err(denial) => Ok(format!(
            "{{\"ok\":true,\"admitted\":false,\"operation\":\"{}\",\"criticality\":\"{}\",\"device_kind\":\"{}\",\"allows_ring3_dynamic_driver\":{},\"requires_iommu\":{},\"requires_kernel_3gen_pipeline\":{},\"denial\":\"{}\",\"audit_seq\":{audit_seq},\"audit_chain_hash\":\"{chain_hash_hex}\"}}\n",
            operation.as_str(),
            classification.criticality.as_str(),
            classification.kind.as_str(),
            classification.allows_ring3_dynamic_driver,
            classification.requires_iommu,
            classification.requires_kernel_3gen_pipeline,
            denial.as_str(),
        )),
    }
}

/// Run the deterministic boot-critical safety envelope and autonomous policy gate self-test for
/// `POST /drivers/policy/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut st = STATE.lock();
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_selftest = Some(report);
        st.selftest_runs
    };
    let wd = crate::hw_watchdog::status();
    let iommu_hw_present = crate::iommu::hw_present();
    let iommu_pci_isolatable = crate::iommu::pci_isolatable();
    let report_json = format_selftest_report(&report);

    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"iommu_hw_present\":{iommu_hw_present},\"iommu_pci_isolatable\":{iommu_pci_isolatable},\"watchdog_present\":{},\"watchdog_armed\":{},\"report\":{report_json}}}\n",
        report.passed,
        wd.bdf.is_some(),
        wd.armed,
    )
}
