use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp, DevPersistError, NewReceipt, commit_ledger_to};
use cranos_runtime::kernel_driver_build_intents_hotpath::parse_autonomy_policy_patch_json;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_policy_503_err_into, write_dev_policy_denial_err_into,
};
use cranos_runtime::tools_script_mload_hotpath::write_dev_policy_ok_json_into;

use crate::cpu;
use crate::driver_host;

use super::super::deploy::{handle_driver_install, handle_driver_rollback, handle_driver_trial};
use super::super::state::{DEV_STATE, Fat32DevStoreIo, persist_lock};
use super::super::store::{commit_new_receipt, dev_store_err, parse_dev_op_object};

/// Updates the user-authorized autonomy policy (`POST /dev/policy`, strictly `DevCaller::User`).
pub fn set_policy_user_json(body: &str) -> Result<String, (u16, String)> {
    let patch = parse_autonomy_policy_patch_json(body)?;
    // Stage policy update strictly off-lock on a cloned DevLedger so an unverified policy is
    // never visible in RAM before commit + reconciliation succeeds.
    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        (st.ledger.clone(), st.ledger.generation(), st.active_bank)
    };
    let updated = staged
        .set_policy(DevCaller::User, patch)
        .map_err(|e| (403, String::from(e)))?;
    let io = Fat32DevStoreIo;
    match commit_ledger_to(&io, &staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_generation(new_gen);
            let mut st = DEV_STATE.lock();
            st.ledger = staged;
            st.active_bank = Some(new_bank);
            let mut out = String::with_capacity(264);
            write_dev_policy_ok_json_into(&mut out, updated);
            Ok(out)
        }
        Err(DevPersistError::AbortedClean(err)) => {
            Err((500, join2("failed to persist autonomy policy: ", &err)))
        }
        Err(DevPersistError::Ambiguous(err)) => {
            let ret = join2(
                "autonomy policy commit ambiguous; dev store unavailable: ",
                &err,
            );
            DEV_STATE.lock().store_unavailable = Some(err);
            Err((503, ret))
        }
    }
}

pub(crate) fn authorize_llm_driver_action(action: &str, name: Option<&str>) -> Result<(), String> {
    let subject = name.unwrap_or("driver");
    match action {
        "trial" | "fault" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::DriverTrial,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "install" => {
            let (is_pci, elf_sha, src_sha) = name
                .and_then(driver_host::pending_trial_info)
                .map_or((false, None, None), |(_, elf, src, pci)| {
                    (pci, Some(elf), src)
                });
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                src_sha,
                elf_sha,
            )
            .map_err(|(_, e)| e)
        }
        "uninstall" => {
            let is_pci = name.is_some_and(driver_host::installed_driver_is_pci);
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                None,
                None,
            )
            .map_err(|(_, e)| e)
        }
        "rollback" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
}

pub(crate) fn exec_llm_driver_tool(action: &str, json_payload: &str) -> Result<String, String> {
    let obj = parse_dev_op_object(json_payload).map_err(|(_, e)| e)?;
    let res = match action {
        "trial" => handle_driver_trial(DevCaller::Llm, &obj),
        "install" => handle_driver_install(DevCaller::Llm, &obj),
        "rollback" => handle_driver_rollback(DevCaller::Llm, &obj),
        _ => Err((400, String::from("unsupported LLM driver tool action"))),
    };
    res.map_err(|(_, e)| e)
}

pub(crate) fn authorize_llm_boot_slot_action(action: &str) -> Result<(), String> {
    match action {
        "arm_last" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelTrial,
            false,
            "kernel:slot_b",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "promote" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelPromote,
            false,
            "kernel:stable",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "clear" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            "kernel:recovery",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
}

pub(in crate::dev_loop) fn check_policy_or_record_denial(
    caller: DevCaller,
    op: DevOp,
    is_pci_driver: bool,
    subject: &str,
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
) -> Result<(), (u16, String)> {
    let policy = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        st.ledger.policy()
    };
    if let Err(reason) = policy.authorize(caller, op, is_pci_driver) {
        return match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op,
            caller,
            ok: false,
            policy_denied: true,
            subject,
            input_sha256,
            artifact_sha256,
            parent_receipt_id: None,
            detail: reason,
        }) {
            Ok(receipt_id) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, Some(receipt_id), None);
                Err((403, msg))
            }
            Err((503, err)) => {
                let mut msg = String::new();
                write_dev_policy_503_err_into(&mut msg, reason, &err);
                Err((503, msg))
            }
            Err((_, err)) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, None, Some(&err));
                Err((403, msg))
            }
        };
    }
    Ok(())
}
