//! Kernel status and selftest endpoints for measured boot SHA-256 PCR extension, artifact
//! attestation, and PCR-bound unseal gating (`GET /security/attestation/status`,
//! `POST /security/attestation/selftest`, `#173`, `#2`, `#602`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::measured_boot_policy::{
    CORE_BOOT_PCR_MASK, DIGEST_LEN, ExpectedPcrPolicy, MAX_BOOT_EVENTS, MEASURED_BOOT_VERSION,
    MeasuredBootLog, MeasuredBootSelftestReport, PCR_COUNT, PcrBank, PcrSlot, check_unseal_policy,
    run_selftest, sha256_bytes,
};
use serde_json::{Value, json};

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

fn hex_digest(digest: &[u8; DIGEST_LEN]) -> String {
    let mut s = String::with_capacity(DIGEST_LEN * 2);
    for b in digest {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn report_json(r: MeasuredBootSelftestReport) -> Value {
    json!({
        "boot_events_measured": r.boot_events_measured,
        "replay_verified": r.replay_verified,
        "order_swap_detected": r.order_swap_detected,
        "unseal_gate_verified": r.unseal_gate_verified,
        "kernel_promotion_verified": r.kernel_promotion_verified,
        "codec_verified": r.codec_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (
        finalized,
        sealed_mask,
        replay_ok,
        unseal_granted,
        policy_gen,
        req_mask,
        pcrs,
        events,
        runs,
        last,
    ) = {
        let mut guard = ATTESTATION_STATE.lock();
        let st = guard.get_or_insert_with(AttestationKernelState::new);
        let replay_ok = st.log.replay_and_verify(&st.bank).is_ok();
        let unseal =
            check_unseal_policy(st.policy.required_pcr_mask, &st.policy, &st.bank, &st.log);
        let unseal_granted = matches!(
            unseal,
            cranos_runtime::measured_boot_policy::UnsealDecision::GrantedAutoUnseal { .. }
        );
        let pcrs: Vec<Value> = PcrSlot::ALL
            .iter()
            .map(|&slot| {
                let v = st.bank.value(slot);
                json!({
                    "slot": slot.index(),
                    "name": slot.as_str(),
                    "extends": st.bank.extend_count(slot),
                    "sealed": st.bank.is_pcr_sealed(slot),
                    "sha256": hex_digest(&v),
                })
            })
            .collect();
        let events: Vec<Value> = st
            .log
            .events()
            .iter()
            .map(|ev| {
                json!({
                    "seq": ev.seq,
                    "pcr": ev.pcr_slot.as_str(),
                    "component": ev.component_id(),
                    "timestamp_us": ev.timestamp_us,
                })
            })
            .collect();
        (
            st.bank.is_boot_finalized(),
            st.bank.sealed_mask(),
            replay_ok,
            unseal_granted,
            st.policy.policy_generation,
            st.policy.required_pcr_mask,
            pcrs,
            events,
            st.selftest_runs,
            st.last_report,
        )
    };
    let body = json!({
        "ok": true,
        "version": MEASURED_BOOT_VERSION,
        "pcr_count": PCR_COUNT,
        "max_boot_events": MAX_BOOT_EVENTS,
        "boot_finalized": finalized,
        "sealed_mask": sealed_mask,
        "log_replay_verified": replay_ok,
        "auto_unseal_granted": unseal_granted,
        "policy": {
            "generation": policy_gen,
            "required_pcr_mask": req_mask,
        },
        "pcrs": pcrs,
        "events": events,
        "selftest": {
            "runs": runs,
            "last": last.map(report_json),
        },
    });
    format!("{body}\n")
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = ATTESTATION_STATE.lock();
        let st = guard.get_or_insert_with(AttestationKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let body = json!({
        "ok": true,
        "runs": runs,
        "report": report_json(report),
    });
    Ok(format!("{body}\n"))
}
