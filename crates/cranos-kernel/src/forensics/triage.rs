use alloc::string::String;

use cranos_runtime::kernel_aux_hotpath::{
    ForensicsBundleView, ForensicsModelView, UefiBootEntryView, write_forensics_bundle_json_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{TriageSummaryView, write_triage_summary_into};

use crate::acpi;
use crate::cpu;
use crate::ext4;
use crate::mem;
use crate::net;
use crate::nvme;
use crate::power;
use crate::ring0;
use crate::serial;

use super::boot_inventory::{boot_current, uefi_boot_entries_report, with_uefi_boot_entries};
use super::mca::mca_report;
use super::pcie_audit::pcie_audit_report;
use super::smbios::smbios_report;
use super::thermal;

fn build_triage_report(nvme_health: &[nvme::ControllerHealth], nvme_gpt: &str) -> String {
    let pwr = power::snapshot();
    let nvme_smart = nvme::format_smart_and_gpt(nvme_health, nvme_gpt);
    let (mca_txt, mca_valid, mca_uc) = mca_report();
    let (good, clock) = crate::cpu::clock_text();
    let (pcie_txt, pcie_issues) = pcie_audit_report();
    let acpi_txt = acpi::audit_tables_report();
    let cpu_line = pwr.temp_c.map(|tc| {
        thermal::cpu_line(
            tc,
            power::thermal_tier(),
            pwr.pstate_mhz,
            pwr.cpu_w,
            pwr.fan_duty,
        )
    });
    let nvme_alerts = nvme::format_smart_alerts(nvme_health);
    let airgap = net::is_airgap();
    let net_summary = (!airgap && net::is_ready()).then(net::summary_line);
    let fat32_summary = crate::fat32::summary_line();
    let ntfs_summary = crate::ntfs::summary_line();

    let mut out = String::with_capacity(
        4096 + nvme_smart.len() + mca_txt.len() + pcie_txt.len() + acpi_txt.len(),
    );
    write_triage_summary_into(
        &TriageSummaryView {
            release: crate::RELEASE,
            cpu_line: cpu_line.as_deref(),
            gpu_temp_c: pwr.gpu_temp_c.map(i16::from),
            mca_valid,
            mca_uc,
            clock_good: good,
            clock_text: &clock,
            pcie_issues,
            acpi_ok: acpi_txt.contains("0 checksum errors"),
            airgap,
            net_summary: net_summary.as_deref(),
            fat32_summary: &fat32_summary,
            ntfs_summary: &ntfs_summary,
        },
        nvme_alerts.iter().map(String::as_str),
        &mut out,
    );

    out.push('\n');
    out.push_str(&nvme_smart);
    out.push('\n');
    out.push_str(&crate::ahci::smart_report());
    out.push('\n');
    out.push_str(&nvme::format_error_log(nvme_health));
    out.push('\n');
    out.push_str(&mca_txt);
    out.push('\n');
    out.push_str(&pcie_txt);
    out.push('\n');
    out.push_str(&smbios_report());
    out.push('\n');
    out.push_str(&acpi_txt);
    out.push('\n');
    out.push_str(&ring0::gpu_report());
    out.push('\n');
    out.push_str(&uefi_boot_entries_report());
    out
}

/// Runs a complete non-destructive bare-metal health sweep and returns a prioritized triage report.
pub fn triage_report() -> String {
    let nvme_health = nvme::collect_health(true, None);
    let nvme_gpt = if nvme_health.is_empty() {
        String::new()
    } else {
        nvme::gpt_report()
    };
    build_triage_report(&nvme_health, &nvme_gpt)
}

/// Runs the bare-metal health sweep cooperatively without blocking the desktop core on NVMe admin
/// health commands or GPT partition reads.
pub async fn triage_report_later() -> String {
    let nvme_health = nvme::health_later().await;
    let nvme_gpt = if nvme_health.is_empty() {
        String::new()
    } else {
        crate::read_later::read_later(nvme::gpt_report).await
    };
    build_triage_report(&nvme_health, &nvme_gpt)
}

fn format_bundle_json(triage: &str, models: &[ext4::DiscoveredModel]) -> String {
    let pwr = power::snapshot();
    let mst = mem::stats();
    let logs = serial::recent_logs(24576);
    let net_info = net::info_report();
    let esp_list = crate::fat32::summary_line();
    let ntfs_list = crate::ntfs::summary_line();
    let cur = boot_current();

    with_uefi_boot_entries(|entries| {
        let mut out = String::with_capacity(
            1024 + triage.len()
                + logs.len()
                + net_info.len()
                + esp_list.len()
                + ntfs_list.len()
                + models.len() * 128
                + entries.len() * 48,
        );
        write_forensics_bundle_json_into(
            &mut out,
            &ForensicsBundleView {
                os: crate::RELEASE,
                airgap: net::is_airgap(),
                uptime_s: cpu::now_nanos() / 1_000_000_000,
                cpu_c: i32::from(pwr.temp_c.unwrap_or(0)),
                gpu_c: i32::from(pwr.gpu_temp_c.unwrap_or(0)),
                cpu_mhz: pwr.pstate_mhz,
                ram_mib: mst.total_bytes / (1024 * 1024),
                arena_mib: mst.model_arena_cap / (1024 * 1024),
                esp: &esp_list,
                ntfs: &ntfs_list,
                net: &net_info,
                boot_current: cur,
                triage,
                logs: &logs,
            },
            models.iter().map(|m| ForensicsModelView {
                title: &m.title,
                path: &m.path,
                arch: &m.arch,
                size_bytes: m.size_bytes,
            }),
            entries.iter().map(|e| UefiBootEntryView {
                id: e.id,
                active: e.active != 0,
                name: e.name_str(),
            }),
        );
        out
    })
}

/// Builds a single structured JSON archive containing live hardware telemetry, triage, logs, and storage state.
#[allow(dead_code)]
pub fn bundle_json() -> String {
    let triage = triage_report();
    let models = ext4::discover_models();
    format_bundle_json(&triage, &models)
}

/// Cooperative variant of [`bundle_json`] that keeps the desktop responsive while querying NVMe
/// health, GPT tables, and discovered models.
pub async fn bundle_json_later() -> String {
    let triage = triage_report_later().await;
    let models = crate::read_later::read_later(ext4::discover_models).await;
    format_bundle_json(&triage, &models)
}
