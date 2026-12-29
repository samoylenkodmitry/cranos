use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_nvme_selftest_display_into, write_tool_arg_ok_len_into, write_tool_arg_u64_suffix_into,
    write_tool_u64_suffix_into, write_unknown_action_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_error_prefixed_into, write_tool_arg_err_display_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::tools_script_mload_hotpath::{
    EspRescueAction, NvmeSmartAction, parse_esp_rescue_action, parse_nvme_smart_action,
    write_dir_entry_line_into,
};

use crate::acpi;
use crate::fat32;
use crate::forensics;
use crate::nvme;
use crate::ring0;
use crate::tools::schema::{
    ToolContext, ToolOutcome, extract_json_usize, outcome_arg_ok, outcome_arg_status_err,
    outcome_bracket_err, outcome_pair, outcome_with_display, selected_output,
};

pub(super) fn triage(resolved: String) -> ToolOutcome {
    let report = forensics::triage_report();
    let len = report.len() as u64;
    outcome_with_display(resolved, report, 56, |display| {
        write_tool_u64_suffix_into(display, "triage", "full bare-metal sweep (", len, "B)");
    })
}

pub(super) fn esp_rescue(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
    let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
    let res: Result<String, &'static str> = match parse_esp_rescue_action(&action) {
        Some(EspRescueAction::BootEntries) => Ok(forensics::uefi_boot_entries_report()),
        Some(EspRescueAction::List) => fat32::list_dir(&path).map(|items| {
            let visible_count = items
                .iter()
                .filter(|(name, _, _)| !crate::wifi::is_restricted_secret_path(name))
                .count();
            let mut out = String::with_capacity(32 + path.len() + visible_count * 36);
            out.push_str("ESP ");
            out.push_str(&path);
            out.push_str(" (");
            push_u64_dec(&mut out, visible_count as u64);
            out.push_str(" entries):\n");
            for (name, is_dir, sz) in items {
                if !crate::wifi::is_restricted_secret_path(&name) {
                    write_dir_entry_line_into(&mut out, &name, is_dir, sz as u64, false);
                }
            }
            out
        }),
        Some(EspRescueAction::Read) => {
            if crate::wifi::is_restricted_secret_path(&path) {
                Err("access denied: reserved credential file")
            } else {
                fat32::read_file(&path, 65536).map(|b| {
                    String::from_utf8(b)
                        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
                })
            }
        }
        Some(EspRescueAction::Write) => {
            if crate::wifi::is_restricted_secret_write_path(&path) {
                Err("access denied: reserved credential file")
            } else if !ring0::is_write_unlocked() {
                Err(
                    "ESP write locked (press F8 to unlock Ring-0 writes, or use POST /esp/write with confirm:true)",
                )
            } else {
                let content =
                    extract_json_str_cow(json_payload, "content").unwrap_or(Cow::Borrowed(""));
                fat32::write_file_safe(&path, content.as_bytes())
            }
        }
        None => Err("unknown esp_rescue action (use list|read|write|boot_entries)"),
    };
    match res {
        Ok(out) => {
            let len = out.len();
            outcome_with_display(resolved, out, 36 + action.len(), |display| {
                write_tool_arg_ok_len_into(display, "esp_rescue", &action, len);
            })
        }
        Err(e) => outcome_pair(
            resolved,
            36 + action.len() + e.len(),
            8 + e.len(),
            |display, body| {
                write_tool_arg_err_display_into(display, "esp_rescue", &action, e);
                write_error_prefixed_into(body, e);
            },
        ),
    }
}

pub(super) fn nvme_smart(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("smart"));
    let ctrl = extract_json_usize(json_payload, "ctrl");
    match parse_nvme_smart_action(&action) {
        NvmeSmartAction::ErrorLog => {
            let report = nvme::error_log_report(ctrl);
            let len = report.len() as u64;
            outcome_with_display(resolved, report, 48, |display| {
                write_tool_arg_u64_suffix_into(display, "nvme_smart", "error_log", len, "B");
            })
        }
        NvmeSmartAction::SelfTestShort => {
            let c = ctrl.unwrap_or(0);
            match nvme::run_device_self_test(c, false) {
                Ok(msg) => outcome_with_display(resolved, msg, 48, |display| {
                    write_nvme_selftest_display_into(display, false, c);
                }),
                Err(e) => outcome_bracket_err(resolved, "nvme_smart", e),
            }
        }
        NvmeSmartAction::SelfTestExt => {
            let c = ctrl.unwrap_or(0);
            match nvme::run_device_self_test(c, true) {
                Ok(msg) => outcome_with_display(resolved, msg, 48, |display| {
                    write_nvme_selftest_display_into(display, true, c);
                }),
                Err(e) => outcome_bracket_err(resolved, "nvme_smart", e),
            }
        }
        NvmeSmartAction::SelfTestLog => {
            let report = nvme::self_test_log_report(ctrl);
            let len = report.len() as u64;
            outcome_with_display(resolved, report, 52, |display| {
                write_tool_arg_u64_suffix_into(display, "nvme_smart", "self_test_log", len, "B");
            })
        }
        NvmeSmartAction::Smart => {
            let report = nvme::smart_and_gpt_report();
            let disks = nvme::disk_count() as u64;
            outcome_with_display(resolved, report, 48, |display| {
                write_tool_u64_suffix_into(
                    display,
                    "nvme_smart",
                    "",
                    disks,
                    " NVMe disk(s) audited",
                );
            })
        }
    }
}

pub(super) fn hw_diag(resolved: String, json_payload: &str) -> ToolOutcome {
    let (mca_txt, _, _) = forensics::mca_report();
    let (pcie_txt, _) = forensics::pcie_audit_report();
    let smbios_txt = forensics::smbios_report();
    let acpi_txt = acpi::audit_tables_report();
    let mem_mb = extract_json_usize(json_payload, "memtest_mb").unwrap_or(0);
    let torture_txt = (mem_mb > 0).then(|| forensics::ram_torture_report(mem_mb));
    let extra_cap = torture_txt.as_ref().map_or(0, |s| 1 + s.len());
    let mut out = String::with_capacity(
        mca_txt.len() + pcie_txt.len() + smbios_txt.len() + acpi_txt.len() + 3 + extra_cap,
    );
    out.push_str(&mca_txt);
    out.push('\n');
    out.push_str(&pcie_txt);
    out.push('\n');
    out.push_str(&smbios_txt);
    out.push('\n');
    out.push_str(&acpi_txt);
    if let Some(t) = torture_txt {
        out.push('\n');
        out.push_str(&t);
    }
    let display = if mem_mb > 0 {
        let mut d = String::with_capacity(72);
        d.push_str("[tool hw_diag -> MCA+PCIe+SMBIOS+ACPI + ");
        push_u64_dec(&mut d, mem_mb as u64);
        d.push_str(" MiB DDR torture]");
        d
    } else {
        String::from("[tool hw_diag -> MCA + PCIe/AER + SMBIOS + ACPI audited]")
    };
    ToolOutcome::plain(resolved, display, out)
}

pub(super) fn boot_slots(
    resolved: String,
    json_payload: &str,
    ctx: &ToolContext<'_>,
) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
    let policy_res = if matches!(ctx.caller, cranos_runtime::dev_loop::DevCaller::Llm) {
        crate::dev_loop::authorize_llm_boot_slot_action(&action)
    } else {
        Ok(())
    };
    let res = match policy_res {
        Err(err) => Err(err),
        Ok(()) => match action.as_ref() {
            "status" => Ok(crate::boot_slots::status_json()),
            "last_crash" => Ok(crate::crash_log::read_last()),
            "arm_last" => {
                let tries = extract_json_usize(json_payload, "tries").unwrap_or(1) as u32;
                match selected_output(json_payload, true) {
                    Ok((_, bytes)) => crate::boot_slots::stage_and_arm_slot_b(&bytes, tries),
                    Err(err) => Err(err),
                }
            }
            "promote" => crate::boot_slots::promote_slot_b(),
            "clear" => crate::boot_slots::clear_slot_b(),
            other => {
                let mut msg = String::with_capacity(20 + other.len());
                write_unknown_action_err_into(&mut msg, other);
                Err(msg)
            }
        },
    };
    match res {
        Ok(body) => outcome_arg_ok(resolved, "boot_slots", &action, body),
        Err(err) => outcome_arg_status_err(resolved, "boot_slots", &action, &err),
    }
}
