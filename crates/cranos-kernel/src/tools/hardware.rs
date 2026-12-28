// Bare-metal hardware, firmware, storage, audio, network, and OS-tuning tools.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::LoopCdMode;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_acpi_found_display_into, write_acpi_missing_into, write_audio_melody_outcome_into,
    write_audio_tone_outcome_into, write_net_pcap_summary_into, write_nvme_selftest_display_into,
    write_pci_bdf_display_into, write_pci_list_display_into, write_prefixed_str_into,
    write_tool_arg_ok_len_into, write_tool_arg_u64_suffix_into, write_tool_u64_suffix_into,
    write_unknown_action_err_into, write_web_fetch_outcome_into, write_web_search_display_into,
    write_web_search_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    SysInfoView, UsbDiskLineView, parse_port_scan_list, push_os_tune_accent, push_os_tune_fans,
    push_os_tune_sep, write_error_prefixed_into, write_sys_info_into,
    write_tool_arg_err_display_into, write_tool_display_into, write_usb_disk_line_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::{
    extract_json_str_cow, parse_hex16_trimmed, parse_subsys_hex,
};
use cranos_runtime::tools_script_mload_hotpath::{
    EspRescueAction, NetDiagAction, NvmeSmartAction, WifiToolAction, parse_esp_rescue_action,
    parse_net_diag_action, parse_nvme_smart_action, parse_wifi_tool_action,
    write_dir_entry_line_into, write_hex_dump_rows_into, write_pci_device_line_into,
    write_usb_device_line_into, write_usb_endpoints_line_into, write_usb_interfaces_line_into,
};

use crate::acpi;
use crate::cpu;
use crate::ext4;
use crate::fat32;
use crate::forensics;
use crate::hda;
use crate::mem;
use crate::net;
use crate::ntfs;
use crate::nvme;
use crate::power::{self, PowerProfile};
use crate::ring0;
use crate::sandbox;
use crate::smp;
use crate::xhci;

use super::schema::{
    ToolContext, ToolOutcome, extract_json_bool, extract_json_u64, extract_json_usize,
    outcome_arg_bracket_err, outcome_arg_ok, outcome_arg_status_err, outcome_bracket_err,
    outcome_pair, outcome_with_display, parse_accent_color, selected_output,
};

pub(super) fn dispatch(resolved: String, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    match resolved.as_str() {
        "triage" => {
            let report = forensics::triage_report();
            let len = report.len() as u64;
            outcome_with_display(resolved, report, 56, |display| {
                write_tool_u64_suffix_into(display, "triage", "full bare-metal sweep (", len, "B)");
            })
        }
        "esp_rescue" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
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
                            String::from_utf8(b).unwrap_or_else(|e| {
                                String::from_utf8_lossy(e.as_bytes()).into_owned()
                            })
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
                        let content = extract_json_str_cow(json_payload, "content")
                            .unwrap_or(Cow::Borrowed(""));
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
        "wifi" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
            let res: Result<String, String> = match parse_wifi_tool_action(&action) {
                Some(WifiToolAction::Status) => Ok(crate::wifi::status_json()),
                Some(WifiToolAction::Scan) => {
                    crate::wifi::request_scan().map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Connect) => {
                    let ssid =
                        extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
                    let saved = extract_json_bool(json_payload, "saved").unwrap_or(false);
                    let open = extract_json_bool(json_payload, "open").unwrap_or(false);
                    let save = extract_json_bool(json_payload, "save").unwrap_or(false);
                    let auto_connect =
                        extract_json_bool(json_payload, "auto_connect").unwrap_or(false);
                    let op = if extract_json_str_cow(json_payload, "passphrase").is_some() {
                        Err(String::from(
                            "WPA2 passphrases are not accepted via the LLM wifi tool to avoid retaining secrets in model transcripts; use System Settings -> Network & Wi-Fi or POST /wifi/connect",
                        ))
                    } else if saved {
                        crate::wifi::connect_saved(&ssid)
                    } else if open {
                        crate::wifi::connect_open(&ssid, save, auto_connect)
                    } else {
                        Err(String::from(
                            "specify saved=true or open=true for wifi tool connect (use System Settings UI or POST /wifi/connect for WPA2 passphrases)",
                        ))
                    };
                    op.map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Disconnect) => {
                    crate::wifi::disconnect().map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Forget) => {
                    let ssid =
                        extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
                    crate::wifi::forget_profile(&ssid).map(|removed| {
                        let status = crate::wifi::status_json();
                        let mut out = String::with_capacity(28 + status.len());
                        out.push_str("{\"removed\":");
                        out.push_str(if removed { "true" } else { "false" });
                        out.push_str(",\"status\":");
                        out.push_str(&status);
                        out.push('}');
                        out
                    })
                }
                None => Err(String::from(
                    "unknown wifi action (use status|scan|connect|disconnect|forget)",
                )),
            };
            match res {
                Ok(out) => outcome_arg_ok(resolved, "wifi", &action, out),
                Err(e) => outcome_arg_status_err(resolved, "wifi", &action, &e),
            }
        }
        "nvme_smart" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("smart"));
            let ctrl = extract_json_usize(json_payload, "ctrl");
            match parse_nvme_smart_action(&action) {
                NvmeSmartAction::ErrorLog => {
                    let report = nvme::error_log_report(ctrl);
                    let len = report.len() as u64;
                    outcome_with_display(resolved, report, 48, |display| {
                        write_tool_arg_u64_suffix_into(
                            display,
                            "nvme_smart",
                            "error_log",
                            len,
                            "B",
                        );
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
                        write_tool_arg_u64_suffix_into(
                            display,
                            "nvme_smart",
                            "self_test_log",
                            len,
                            "B",
                        );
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
        "hw_diag" => {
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
        "net_diag" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("info"));
            let target = extract_json_str_cow(json_payload, "target")
                .or_else(|| extract_json_str_cow(json_payload, "host"))
                .or_else(|| extract_json_str_cow(json_payload, "url"))
                .unwrap_or(Cow::Borrowed(""));
            let res: Result<String, &'static str> = match parse_net_diag_action(&action) {
                Some(NetDiagAction::Info) => Ok(net::info_report()),
                Some(NetDiagAction::Dhcp) => net::run_dhcp_refresh(),
                Some(NetDiagAction::Ping) => {
                    let t = if target.is_empty() {
                        "1.1.1.1"
                    } else {
                        target.as_ref()
                    };
                    net::ping(t, 4)
                }
                Some(NetDiagAction::ArpScan) => net::arp_scan_lan(),
                Some(NetDiagAction::PortScan) => {
                    let ports_s =
                        extract_json_str_cow(json_payload, "ports").unwrap_or(Cow::Borrowed(""));
                    let mut stack = [0u16; 64];
                    let mut overflow = Vec::new();
                    let count = parse_port_scan_list(&ports_s, &mut stack, &mut overflow);
                    let ports: &[u16] = if overflow.is_empty() {
                        &stack[..count]
                    } else {
                        &overflow
                    };
                    if target.is_empty() {
                        Err("port_scan requires 'target' IP or host")
                    } else {
                        net::tcp_port_scan(&target, ports)
                    }
                }
                Some(NetDiagAction::Sniff) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1000);
                    net::sniff_wire(ms)
                }
                Some(NetDiagAction::Pcap) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::capture_pcap(ms).map(|(bytes, count)| {
                        let mut out = String::with_capacity(64);
                        write_net_pcap_summary_into(&mut out, count, bytes.len(), ms);
                        out
                    })
                }
                Some(NetDiagAction::Wol) => {
                    if target.is_empty() {
                        Err("wol requires 'target' MAC address (aa:bb:cc:dd:ee:ff)")
                    } else {
                        net::send_wol(&target)
                    }
                }
                Some(NetDiagAction::DhcpAudit) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::detect_dhcp_servers(ms)
                }
                Some(NetDiagAction::HttpGet) => {
                    if target.is_empty() {
                        Err("http_get requires 'target' (e.g. 'http://192.168.50.1/')")
                    } else {
                        net::http_get(&target)
                    }
                }
                None => Err(
                    "unknown net_diag action (use info|dhcp|dhcp_audit|ping|arp_scan|port_scan|sniff|pcap|wol|http_get)",
                ),
            };
            match res {
                Ok(out) => {
                    let len = out.len();
                    outcome_with_display(resolved, out, 36 + action.len(), |display| {
                        write_tool_arg_ok_len_into(display, "net_diag", &action, len);
                    })
                }
                Err(e) => outcome_arg_bracket_err(resolved, "net_diag", &action, e),
            }
        }
        "web_search" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(5) as usize;
            let engine = extract_json_str_cow(json_payload, "engine");
            match crate::web::web_search(&query, limit, engine.as_deref()) {
                Ok((results, note)) => {
                    let txt = crate::web::format_results_text(&query, &note, &results);
                    outcome_with_display(resolved, txt, 48 + query.len() + note.len(), |display| {
                        write_web_search_display_into(display, &query, results.len(), &note)
                    })
                }
                Err(e) => outcome_pair(
                    resolved,
                    36 + query.len() + e.len(),
                    16 + e.len(),
                    |display, body| write_web_search_err_into(display, body, &query, &e),
                ),
            }
        }
        "web_fetch" => {
            let url = extract_json_str_cow(json_payload, "url").unwrap_or(Cow::Borrowed(""));
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(6000) as usize;
            match crate::web::web_fetch_markdown(&url, max_chars) {
                Ok((status, final_url, body)) => outcome_pair(
                    resolved,
                    48 + final_url.len(),
                    32 + final_url.len() + body.len(),
                    |display, out_body| {
                        write_web_fetch_outcome_into(display, out_body, status, &final_url, &body);
                    },
                ),
                Err(e) => outcome_arg_bracket_err(resolved, "web_fetch", &url, &e),
            }
        }
        "audio_play" => {
            let wave_s =
                extract_json_str_cow(json_payload, "wave").unwrap_or(Cow::Borrowed("sine"));
            let wave = hda::WaveKind::parse(&wave_s);
            if let Some(melody) =
                extract_json_str_cow(json_payload, "melody").filter(|m| !m.trim().is_empty())
            {
                match hda::play_melody(&melody, wave) {
                    Ok((n, ms)) => {
                        let sum = hda::summary_line();
                        outcome_pair(resolved, 56, 64 + sum.len(), |display, body| {
                            write_audio_melody_outcome_into(display, body, n, ms, &sum);
                        })
                    }
                    Err(e) => outcome_bracket_err(resolved, "audio_play", e),
                }
            } else {
                let freq = extract_json_str_cow(json_payload, "freq")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(440.0);
                let ms = extract_json_usize(json_payload, "ms").unwrap_or(280) as u32;
                match hda::play_tone_blocking(freq, ms, wave) {
                    Ok(dur) => outcome_pair(resolved, 56, 56, |display, body| {
                        write_audio_tone_outcome_into(
                            display,
                            body,
                            freq as u32,
                            dur as u32,
                            &wave,
                        );
                    }),
                    Err(e) => outcome_bracket_err(resolved, "audio_play", e),
                }
            }
        }
        "sys_info" => {
            let pwr = power::snapshot();
            let mst = mem::stats();
            let sata = crate::ahci::summary_line();
            let esp = fat32::summary_line();
            let ntfs_sum = ntfs::summary_line();
            let hda_sum = hda::summary_line();
            let net_sum = net::summary_line();
            let sbox_sum = sandbox::summary_line();
            outcome_pair(resolved, 72, 1024, |display, result| {
                write_sys_info_into(
                    display,
                    result,
                    &SysInfoView {
                        physical_cores: smp::physical_cores(),
                        online_cores: smp::online_cores(),
                        prefill_cores: ctx.prefill_cores,
                        decode_cores: ctx.decode_cores,
                        profile_label: pwr.profile.label(),
                        target_temp_c: pwr.target_temp_c,
                        cpu_temp_c: pwr.temp_c.map(i16::from),
                        gpu_temp_c: pwr.gpu_temp_c.map(i16::from),
                        has_pstate: pwr.has_pstate,
                        pstate: pwr.pstate,
                        pstate_mhz: pwr.pstate_mhz,
                        boost_enabled: pwr.boost_enabled,
                        fan_duty: pwr.fan_duty,
                        gpu_fan_duty: pwr.gpu_fan_duty,
                        total_mib: (mst.total_bytes / (1024 * 1024)) as u64,
                        allocated_mib: (mst.allocated_bytes / (1024 * 1024)) as u64,
                        arena_used_mib: (mst.model_arena_used / (1024 * 1024)) as u64,
                        arena_cap_mib: (mst.model_arena_cap / (1024 * 1024)) as u64,
                        nvme_disks: nvme::disk_count(),
                        ext4_volumes: ext4::volume_count(),
                        ntfs_volumes: ntfs::volume_count(),
                        sata_summary: &sata,
                        zims: crate::zim::archive_count(),
                        esp_summary: &esp,
                        ntfs_summary: &ntfs_sum,
                        usb_hid: xhci::hid_device_count(),
                        hda_summary: &hda_sum,
                        net_summary: &net_sum,
                        sandbox_summary: &sbox_sum,
                        ring0_unlocked: ring0::is_write_unlocked(),
                        jit_arena_phys: ring0::jit_arena_phys(),
                        model_name: ctx.model_name,
                        model_size_mib: ctx.model_size_mib,
                        loopcd_label: ctx.loopcd_label,
                        kv_pos: ctx.kv_pos,
                        max_seq_len: ctx.max_seq_len,
                        uptime_s: cpu::now_nanos() / 1_000_000_000,
                    },
                );
            })
        }
        "gpu_info" => {
            let report = ring0::gpu_report();
            let count = ring0::gpu_devices().len() as u64;
            outcome_with_display(resolved, report, 44, |display| {
                write_tool_u64_suffix_into(display, "gpu_info", "", count, " GPU(s) probed");
            })
        }
        "pci_list" => {
            if let Some(bdf) =
                extract_json_str_cow(json_payload, "bdf").filter(|s| !s.trim().is_empty())
            {
                return match crate::hwids::inspect_pci_bdf(&bdf) {
                    Ok(report) => {
                        outcome_with_display(resolved, report, 32 + bdf.len(), |display| {
                            write_pci_bdf_display_into(display, bdf.trim(), true);
                        })
                    }
                    Err(err) => {
                        outcome_pair(resolved, 32 + bdf.len(), 8 + err.len(), |display, body| {
                            write_pci_bdf_display_into(display, bdf.trim(), false);
                            write_error_prefixed_into(body, &err);
                        })
                    }
                };
            }
            let show_all = extract_json_bool(json_payload, "all").unwrap_or(false);
            let devs = crate::pci::devices();
            let filtered_len = devs.iter().filter(|d| show_all || d.class != 0x06).count();
            let db_src = crate::hwids::pci_db_source()
                .unwrap_or_else(|| String::from("none (place pci.ids in /cranos/refs/pci.ids)"));
            let mut out = String::with_capacity(64 + db_src.len() + filtered_len.min(48) * 76);
            out.push_str("PCI/PCIe (");
            push_u64_dec(&mut out, filtered_len as u64);
            out.push('/');
            push_u64_dec(&mut out, devs.len() as u64);
            out.push_str(" shown, db: ");
            out.push_str(&db_src);
            out.push_str("):\n");
            for d in devs.iter().filter(|d| show_all || d.class != 0x06).take(48) {
                let hdr =
                    ((crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x0C) >> 16) & 0x7F) as u8;
                let subsys = if hdr == 0 {
                    let s = crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
                    Some(((s & 0xFFFF) as u16, (s >> 16) as u16))
                } else {
                    None
                };
                let label = crate::hwids::lookup_pci(d.vendor, d.device, subsys);
                let cls_owned = crate::hwids::lookup_pci_class(d.class, d.subclass);
                let cls = cls_owned.as_deref().unwrap_or(d.class_name());
                write_pci_device_line_into(
                    &mut out,
                    d.bus,
                    d.dev,
                    d.func,
                    d.vendor,
                    d.device,
                    label.as_deref(),
                    cls,
                    d.bar0,
                );
            }
            outcome_with_display(resolved, out, 44, |display| {
                write_pci_list_display_into(display, filtered_len.min(48), devs.len());
            })
        }
        "usb_list" => {
            let devs = crate::xhci::list_devices();
            let db_src = crate::hwids::usb_db_source()
                .unwrap_or_else(|| String::from("none (place usb.ids in /cranos/refs/usb.ids)"));
            let mut out = String::with_capacity(80 + db_src.len() + devs.len() * 192);
            out.push_str("USB (");
            push_u64_dec(&mut out, devs.len() as u64);
            out.push_str(" device(s) across ");
            push_u64_dec(&mut out, crate::xhci::controller_count() as u64);
            out.push_str(" xHCI controller(s), db: ");
            out.push_str(&db_src);
            out.push_str("):\n");
            let mut iface_scratch = String::new();
            for d in &devs {
                let port_str = crate::xhci::format_port(d.port, d.route);
                let name = crate::hwids::lookup_usb(d.vendor, d.product);
                let dcls = crate::hwids::lookup_usb_class(d.dev_class, d.dev_subclass);
                write_usb_device_line_into(
                    &mut out,
                    d.controller_pci.0,
                    d.controller_pci.1,
                    d.controller_pci.2,
                    &port_str,
                    d.speed,
                    d.bcd_usb,
                    d.vendor,
                    d.product,
                    name.as_deref(),
                    dcls.as_deref(),
                    d.dev_class,
                    d.dev_subclass,
                    d.dev_proto,
                );
                write_usb_interfaces_line_into(
                    &mut out,
                    &d.interfaces,
                    |c, s, dst| {
                        if let Some(t) = crate::hwids::lookup_usb_class(c, s) {
                            dst.push_str(&t);
                            true
                        } else {
                            false
                        }
                    },
                    &mut iface_scratch,
                );
                write_usb_endpoints_line_into(&mut out, &d.endpoints);
            }
            let hid_lines = crate::xhci::hid_status_lines();
            if !hid_lines.is_empty() {
                out.push_str("HID rings:\n");
                for line in hid_lines {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
            if crate::xhci::attached_count() > 0 {
                out.push_str("USB disks:\n");
                for ui in 0..crate::xhci::disk_count() {
                    if let Some(d) = crate::xhci::disk_info(ui) {
                        let gib = d.total_sectors.saturating_mul(d.sector_size as u64)
                            / (1024 * 1024 * 1024);
                        let port_str = crate::xhci::format_port(d.port, d.route);
                        write_usb_disk_line_into(
                            &mut out,
                            &UsbDiskLineView {
                                idx: ui,
                                bus: d.controller_pci.0,
                                dev: d.controller_pci.1,
                                func: d.controller_pci.2,
                                port: &port_str,
                                vendor_product: &d.vendor_product,
                                gib,
                                total_sectors: d.total_sectors,
                                sector_size: d.sector_size as u32,
                            },
                        );
                    }
                }
            }
            let count = devs.len() as u64;
            outcome_with_display(resolved, out, 44, |display| {
                write_tool_u64_suffix_into(display, "usb_list", "", count, " USB device(s)");
            })
        }
        "adb_status" => {
            let status = crate::adb::status_json();
            ToolOutcome::plain(resolved, String::from("[tool adb_status -> ok]"), status)
        }
        "adb_shell" => {
            let timeout_ms = extract_json_u64(json_payload, "timeout_ms")
                .unwrap_or(15_000)
                .clamp(500, 120_000);
            let res = if let Some(args) =
                extract_json_str_cow(json_payload, "args").filter(|s| !s.trim().is_empty())
            {
                crate::adb::exec_cli(args.trim())
            } else if let Some(cmd) =
                extract_json_str_cow(json_payload, "cmd").filter(|s| !s.trim().is_empty())
            {
                crate::adb::shell(cmd.trim(), timeout_ms)
            } else {
                Err(String::from("provide `cmd` or `args`"))
            };
            match res {
                Ok(out) => {
                    let len = out.len() as u64;
                    outcome_with_display(resolved, out, 44, |display| {
                        write_tool_u64_suffix_into(display, "adb_shell", "", len, " bytes");
                    })
                }
                Err(err) => {
                    let mut body = String::with_capacity(11 + err.len());
                    write_prefixed_str_into(&mut body, "ADB error: ", &err);
                    ToolOutcome::plain(resolved, String::from("[tool adb_shell -> error]"), body)
                }
            }
        }
        "acpi_tables" => {
            if let Some(sig) =
                extract_json_str_cow(json_payload, "sig").filter(|s| s.trim().len() == 4)
            {
                let s = sig.trim().as_bytes();
                let tag = [s[0], s[1], s[2], s[3]];
                let index = extract_json_usize(json_payload, "index").unwrap_or(0);
                let offset = extract_json_usize(json_payload, "offset").unwrap_or(0);
                return match crate::acpi::find_table_bytes_nth(&tag, index) {
                    Some(bytes) => {
                        let start = offset.min(bytes.len());
                        let end = start.saturating_add(2048).min(bytes.len());
                        let span = end.saturating_sub(start);
                        let rows = span.div_ceil(16);
                        let mut out = String::with_capacity(64 + rows * 56);
                        out.push_str("ACPI '");
                        out.push_str(sig.trim());
                        out.push_str("'[");
                        push_u64_dec(&mut out, index as u64);
                        out.push_str("] (");
                        push_u64_dec(&mut out, bytes.len() as u64);
                        out.push_str(" bytes, showing ");
                        push_u64_dec(&mut out, start as u64);
                        out.push_str("..");
                        push_u64_dec(&mut out, end as u64);
                        out.push_str("):\n");
                        write_hex_dump_rows_into(&mut out, &bytes[start..end], start);
                        outcome_with_display(resolved, out, 56, |display| {
                            write_acpi_found_display_into(display, sig.trim(), index, bytes.len());
                        })
                    }
                    None => outcome_pair(resolved, 44, 44, |display, body| {
                        write_acpi_missing_into(display, body, sig.trim());
                    }),
                };
            }
            let report = crate::acpi::audit_tables_report();
            ToolOutcome::plain(resolved, String::from("[tool acpi_tables -> ok]"), report)
        }
        "hw_lookup" => {
            let bus = extract_json_str_cow(json_payload, "bus").unwrap_or(Cow::Borrowed("pci"));
            let vendor = extract_json_str_cow(json_payload, "vendor")
                .as_deref()
                .and_then(parse_hex16_trimmed);
            let device = extract_json_str_cow(json_payload, "device")
                .as_deref()
                .and_then(parse_hex16_trimmed);
            let subsys = extract_json_str_cow(json_payload, "subsys")
                .as_deref()
                .and_then(parse_subsys_hex);
            let query = extract_json_str_cow(json_payload, "query");
            let limit = extract_json_usize(json_payload, "limit").unwrap_or(15);
            let text =
                crate::hwids::query_ids(&bus, vendor, device, subsys, query.as_deref(), limit);
            outcome_arg_ok(resolved, "hw_lookup", &bus, text)
        }
        "boot_slots" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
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
                            Ok((_, bytes)) => {
                                crate::boot_slots::stage_and_arm_slot_b(&bytes, tries)
                            }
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
        "get_time" => {
            let uptime_s = cpu::now_nanos() / 1_000_000_000;
            let ts = crate::local_time::utc_text();
            let mut result = String::with_capacity(28 + ts.len());
            result.push_str("utc=");
            result.push_str(&ts);
            result.push_str("; uptime_seconds=");
            push_u64_dec(&mut result, uptime_s);
            let mut display = String::with_capacity(32 + ts.len());
            display.push_str("[tool get_time -> ");
            display.push_str(&ts);
            display.push_str(" (uptime ");
            push_u64_dec(&mut display, uptime_s);
            display.push_str("s)]");
            ToolOutcome::plain(resolved, display, result)
        }
        "os_tune" => {
            const RESULT_PREFIX: &str = "applied live OS changes: ";
            let mut result_text = String::with_capacity(96);
            result_text.push_str(RESULT_PREFIX);
            let mut out = ToolOutcome::plain(resolved, String::new(), result_text);
            let base_len = RESULT_PREFIX.len();
            if let Some(m) = extract_json_str_cow(json_payload, "power_mode")
                && let Some(prof) = PowerProfile::from_str_name(&m)
            {
                power::set_profile(prof);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("power_mode=");
                out.result_text.push_str(prof.label());
            }
            if let Some(t) = extract_json_usize(json_payload, "temp_target") {
                let applied = power::set_temp_target(t.min(255) as u8);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("temp_target=");
                push_u64_dec(&mut out.result_text, u64::from(applied));
                out.result_text.push('C');
            }
            let fan_cpu = extract_json_usize(json_payload, "fan_cpu").map(|v| v.min(255) as u8);
            let fan_gpu = extract_json_usize(json_payload, "fan_gpu").map(|v| v.min(255) as u8);
            if fan_cpu.is_some() || fan_gpu.is_some() {
                power::set_manual_fan_override(fan_cpu, fan_gpu);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                push_os_tune_fans(&mut out.result_text, fan_cpu, fan_gpu);
            }
            if let Some(c) = extract_json_usize(json_payload, "prefill_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.prefill_cores_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("prefill_cores=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if let Some(c) = extract_json_usize(json_payload, "decode_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.decode_cores_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("decode_cores=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if let Some(l) = extract_json_str_cow(json_payload, "loopcd")
                && ctx.is_looped
            {
                let parsed = if l.eq_ignore_ascii_case("off") {
                    Some(LoopCdMode::Off)
                } else if l.eq_ignore_ascii_case("hidden") {
                    Some(LoopCdMode::hidden_default())
                } else if l.eq_ignore_ascii_case("adaptive") || l.eq_ignore_ascii_case("logits") {
                    Some(LoopCdMode::logits_adaptive_default())
                } else {
                    None
                };
                if let Some(m) = parsed {
                    out.loopcd_changed = Some(m);
                    push_os_tune_sep(&mut out.result_text, base_len);
                    out.result_text.push_str("loopcd=");
                    out.result_text.push_str(m.label());
                }
            }
            if let Some(col) = extract_json_str_cow(json_payload, "accent_color")
                && let Some(rgb) = parse_accent_color(&col)
            {
                out.accent_rgb_changed = Some(rgb);
                push_os_tune_sep(&mut out.result_text, base_len);
                push_os_tune_accent(&mut out.result_text, rgb);
            }
            if let Some(mt) = extract_json_usize(json_payload, "max_tokens") {
                let clamped = mt.clamp(64, 2048);
                out.max_tokens_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("max_tokens=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if out.power_changed {
                power::tick(true);
            }
            if out.result_text.len() == base_len {
                out.display_line = String::from("[tool os_tune -> no recognized parameters]");
                out.result_text.clear();
                out.result_text
                    .push_str("error: no valid os_tune parameters supplied");
            } else {
                write_tool_display_into(
                    &mut out.display_line,
                    "os_tune",
                    &out.result_text[base_len..],
                );
            }
            out
        }
        _ => unreachable!("hardware::dispatch called with non-hardware tool"),
    }
}
