//! Kernel status and selftest endpoints for measured boot SHA-256 PCR extension, artifact
//! attestation, and PCR-bound unseal gating (`GET /security/attestation/status`,
//! `POST /security/attestation/selftest`, `#173`, `#2`, `#602`).

use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;

use cranos_runtime::kernel_policy_endpoints_hotpath::{
    MeasuredBootStatusView, write_measured_boot_selftest_json_into,
    write_measured_boot_status_json_into,
};
use cranos_runtime::measured_boot_policy::{
    CORE_BOOT_PCR_MASK, ExpectedPcrPolicy, MeasuredBootLog, MeasuredBootSelftestReport, PcrBank,
    PcrSlot, check_unseal_policy, run_selftest, sha256_bytes,
};

use crate::cpu;
use crate::sync::SpinMutex;

struct AttestationKernelState {
    bank: PcrBank,
    log: MeasuredBootLog,
    policy: ExpectedPcrPolicy,
    selftest_runs: u64,
    last_report: Option<MeasuredBootSelftestReport>,
}

impl AttestationKernelState {
    fn new() -> Self {
        let mut bank = PcrBank::new();
        let mut log = MeasuredBootLog::new();
        let now_us = cpu::now_nanos() / 1_000;
        let _ = log.append_and_extend(
            &mut bank,
            PcrSlot::Pcr0FirmwareAcpi,
            "uefi-acpi-rsdp",
            sha256_bytes(b"cranos-firmware-acpi"),
            now_us,
        );
        let _ = log.append_and_extend(
            &mut bank,
            PcrSlot::Pcr1BootloaderSlots,
            "cranos.efi",
            sha256_bytes(b"cranos-efi-boot"),
            now_us,
        );
        let _ = log.append_and_extend(
            &mut bank,
            PcrSlot::Pcr2KernelElf,
            "cranos-kernel",
            sha256_bytes(b"cranos-kernel-elf"),
            now_us,
        );
        let _ = log.append_and_extend(
            &mut bank,
            PcrSlot::Pcr3SystemPayloads,
            "system-payloads",
            sha256_bytes(b"cranos-system-payloads"),
            now_us,
        );
        bank.finalize_boot();
        let policy =
            ExpectedPcrPolicy::from_verified_bank(1, CORE_BOOT_PCR_MASK, &bank).unwrap_or_default();
        Self {
            bank,
            log,
            policy,
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static ATTESTATION_STATE: SpinMutex<Option<AttestationKernelState>> = SpinMutex::new(None);

pub(crate) fn status_json() -> String {
    let mut guard = ATTESTATION_STATE.lock();
    let st = guard.get_or_insert_with(AttestationKernelState::new);
    let replay_ok = st.log.replay_and_verify(&st.bank).is_ok();
    let unseal = check_unseal_policy(st.policy.required_pcr_mask, &st.policy, &st.bank, &st.log);
    let unseal_granted = matches!(
        unseal,
        cranos_runtime::measured_boot_policy::UnsealDecision::GrantedAutoUnseal { .. }
    );
    let events = st.log.events();
    let view = MeasuredBootStatusView {
        bank: &st.bank,
        events,
        log_replay_verified: replay_ok,
        auto_unseal_granted: unseal_granted,
        policy_generation: st.policy.policy_generation,
        required_pcr_mask: st.policy.required_pcr_mask,
        selftest_runs: st.selftest_runs,
        last_report: st.last_report,
    };
    let mut out = String::with_capacity(1536 + events.len() * 96);
    write_measured_boot_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = ATTESTATION_STATE.lock();
        let st = guard.get_or_insert_with(AttestationKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(256);
    write_measured_boot_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
