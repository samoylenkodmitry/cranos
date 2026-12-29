use alloc::string::String;

use cranos_runtime::kernel_aux_hotpath::{AdbStatusView, write_adb_status_json_into};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_adb_devices_line_into, write_adb_launch_cmd_into, write_adb_logcat_cmd_into,
    write_adb_pushed_summary_into, write_adb_uploaded_summary_into, write_storage_text_parts_into,
};

use super::keys::ensure_key_loaded;
use super::services::{connect, push_host_file, reboot_device, shell};
use super::state::STATE;
use super::transport::ensure_connected_locked;

/// Returns JSON status of the bare-metal USB ADB transport and session.
pub fn status_json() -> String {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    ensure_key_loaded(&mut st);
    let info = crate::xhci::adb_info();
    let attached = info.is_some();
    let connected = st.connected_to.is_some() && attached;
    let key_src = st
        .keys
        .get(st.active_key_idx)
        .or_else(|| st.keys.first())
        .map_or("", |k| k.source.as_str());
    let serial = info.as_ref().map_or("", |i| i.serial.as_str());
    let mut out = String::with_capacity(
        256 + serial.len() + st.banner.len() + key_src.len() + st.last_error.len(),
    );
    write_adb_status_json_into(
        &mut out,
        &AdbStatusView {
            attached,
            connected,
            pci: info.as_ref().map(|i| i.controller_pci),
            vendor: info.as_ref().map_or(0, |i| i.vendor),
            product: info.as_ref().map_or(0, |i| i.product),
            serial,
            port: info.as_ref().map_or(0, |i| i.port),
            in_mps: info.as_ref().map_or(0, |i| i.in_mps),
            out_mps: info.as_ref().map_or(0, |i| i.out_mps),
            composite_ncm: info.as_ref().is_some_and(|i| i.composite_ncm),
            max_data: st.max_data,
            banner: &st.banner,
            keys_loaded: st.keys.len(),
            key_source: key_src,
            last_error: &st.last_error,
        },
    );
    out
}

/// Runs a CLI-style `adb` command (`devices`, `status`, `connect`, `shell ...`, `logcat ...`,
/// `push <src> <dst>`, `install <apk>`, `launch <pkg>`, `reboot [mode]`).
pub fn exec_cli(args: &str) -> Result<String, String> {
    let trimmed = args.trim();
    if trimmed.is_empty() || trimmed == "help" {
        return Ok(String::from(
            "Usage: adb devices | status | connect | shell <cmd> | logcat [args] | push <host_path> <remote_path> | install <host_apk> | launch <pkg> | reboot [mode]",
        ));
    }
    let (sub, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((a, b)) => (a, b.trim()),
        None => (trimmed, ""),
    };
    match sub {
        "devices" | "status" => {
            let Some(info) = crate::xhci::adb_info() else {
                return Ok(String::from("List of devices attached\n(none)"));
            };
            let _ = connect(5_000);
            let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = String::with_capacity(96 + info.serial.len() + st.banner.len());
            write_adb_devices_line_into(
                &info.serial,
                info.vendor,
                info.product,
                st.connected_to.is_some(),
                info.composite_ncm,
                &st.banner,
                &mut out,
            );
            Ok(out)
        }
        "connect" => {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            ensure_connected_locked(&mut st, 15_000)?;
            let mut out = String::with_capacity(16 + st.banner.len());
            write_storage_text_parts_into("ADB connected: ", &st.banner, "", &mut out);
            Ok(out)
        }
        "shell" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb shell <command>"));
            }
            shell(rest, 15_000)
        }
        "logcat" => {
            let mut cmd = String::with_capacity(32 + rest.len());
            write_adb_logcat_cmd_into(rest, &mut cmd);
            shell(&cmd, 15_000)
        }
        "push" => {
            let mut parts = rest.split_whitespace();
            let (Some(src), Some(dst)) = (parts.next(), parts.next()) else {
                return Err(String::from("usage: adb push <host_path> <remote_path>"));
            };
            let n = push_host_file(src, dst)?;
            let mut out = String::with_capacity(48 + src.len() + dst.len());
            write_adb_pushed_summary_into(n, src, dst, &mut out);
            Ok(out)
        }
        "install" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb install <host_apk_path>"));
            }
            let tmp = "/data/local/tmp/cranos_install.apk";
            let n = push_host_file(rest, tmp)?;
            let shell_out = shell(
                "pm install -r /data/local/tmp/cranos_install.apk && rm -f /data/local/tmp/cranos_install.apk",
                60_000,
            )?;
            let mut out = String::with_capacity(48 + shell_out.len());
            write_adb_uploaded_summary_into(n, &shell_out, &mut out);
            Ok(out)
        }
        "launch" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb launch <package_or_component>"));
            }
            let mut cmd = String::with_capacity(64 + rest.len());
            write_adb_launch_cmd_into(rest, &mut cmd);
            shell(&cmd, 10_000)
        }
        "reboot" => reboot_device(rest),
        other => {
            let mut msg = String::with_capacity(48 + other.len());
            write_storage_text_parts_into(
                "unknown adb subcommand '",
                other,
                "' (try `adb help`)",
                &mut msg,
            );
            Err(msg)
        }
    }
}
