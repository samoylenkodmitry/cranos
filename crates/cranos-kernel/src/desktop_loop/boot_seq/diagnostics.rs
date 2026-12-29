use crate::desktop_selftest::run_cranpose_host_selftest;
#[cfg(feature = "wgpu-custom")]
use crate::render_bench;
use crate::{acpi, cranscript, ext4, fb, forensics, kprintln, net, nvme, power, startup};

pub(super) fn run_storage_and_rescue_selftests(
    diagnostics: bool,
    startup: &startup::Startup,
    esp_vols: usize,
) {
    let ext4_vols = startup.ext4;
    let ntfs_vols = startup.ntfs;
    if diagnostics && ext4_vols > 0 {
        let list_ok = ext4::list_dir("/cranos").map(|v| v.len()).unwrap_or(0);
        let script_ok = cranscript::run_script(
            "fn sq(x) { return x * x; } let s = 0; let arr = zeros(3); for i in 1..5 { s += sq(i); } arr = push(arr, s); return arr[3];",
            None,
        )
        .map(|r| r.return_val == "30")
        .unwrap_or(false);
        if list_ok > 0 && script_ok {
            kprintln!(
                "[selftest] CranScript + list_files(/cranos)={} verified (hda={} net={} esp={} ntfs={})",
                list_ok,
                startup.audio,
                startup.network || net::is_ready(),
                esp_vols,
                ntfs_vols
            );
        }
    }
    if diagnostics && power::snapshot().is_hypervisor {
        let smart_s = nvme::smart_and_gpt_report();
        let err_s = nvme::error_log_report(None);
        let (mca_s, _, _) = forensics::mca_report();
        let (pcie_s, _) = forensics::pcie_audit_report();
        let smbios_s = forensics::smbios_report();
        let acpi_s = acpi::audit_tables_report();
        let grep_ok = ext4::grep_dir("/home", "utf8-test", 5)
            .map(|r| r.contains("utf8-test"))
            .unwrap_or(false);
        if smart_s.contains("SMART:")
            && smart_s.contains("Linux Data")
            && err_s.contains("Error Information Log")
            && mca_s.contains("MCA")
            && pcie_s.contains("PCIe Link Health")
            && smbios_s.contains("SMBIOS")
            && acpi_s.contains("checksum errors")
            && grep_ok
        {
            kprintln!(
                "[selftest] Rescue+Forensics verified (SMART+ErrLog+MCA+PCIe+SMBIOS+ACPI+grep)"
            );
        } else {
            kprintln!(
                "[selftest] Rescue detail: smart={} gpt={} err={} mca={} pcie={} smbios={} acpi={} grep={}",
                smart_s.contains("SMART:"),
                smart_s.contains("Linux Data"),
                err_s.contains("Error Information Log"),
                mca_s.contains("MCA"),
                pcie_s.contains("PCIe Link Health"),
                smbios_s.contains("SMBIOS"),
                acpi_s.contains("checksum errors"),
                grep_ok
            );
        }
    }
}

pub(super) fn run_ui_and_env_selftests(diagnostics: bool, hw_fb: &mut fb::Framebuffer) {
    if !diagnostics || !power::snapshot().is_hypervisor {
        return;
    }
    assert_eq!(
        std::env::var("CRANOS_UNSET_ENV_PROBE"),
        Err(std::env::VarError::NotPresent),
        "std::sys::env::hermit must be initialized before env queries"
    );
    assert_eq!(std::env::vars().count(), 0);
    let prim_ok = cranscript::run_script(
        "fb_begin(); clear(0x0A1020); fill_tri(10,10,80,20,40,90,0x38BDF8); raycast(1.5,1.5,0.0,'11111..11..11111',4,4,0,0,320,200); fb_present(); return audio_ready();",
        None,
    )
    .map(|r| r.drew_canvas && r.interactive_canvas && r.return_val == "true")
    .unwrap_or(false);
    if prim_ok {
        kprintln!("[selftest] 3D/canvas/HDA primitives verified");
    }
    run_cranpose_host_selftest(hw_fb);
    #[cfg(feature = "wgpu-custom")]
    render_bench::log_default();
}
