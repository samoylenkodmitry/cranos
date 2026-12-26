use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::http_wire::url_decode_cow;
use cranos_runtime::kernel_aux_hotpath::write_url_encoded;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    HttpUrlError, IommuAmdViView, IommuDriverProbeView, IommuGpuFuncView, IommuHandoffView,
    IommuStatusHeaderView, IommuVtdScopeView, IommuVtdUnitView, IommuVtdView, IommuWindowProbeView,
    McaBankSample, PcieAuditDeviceView, RamTortureReportView, TriageSummaryView,
    decode_chunked_into, decode_mca_err_code, format_adb_dest_stack, http_response_complete,
    parse_http_url, parse_smbios_tables_report_into, pcie_gen_str, push_mca_bank_line,
    push_mca_footer, push_pcie_audit_device_line, push_pcie_audit_footer,
    resolve_http_redirect_into, smbios_mem_type, smbios_string, validate_readdir_page,
    write_adb_auth_wait_err_into, write_adb_cnxn_recv_err_into, write_adb_cnxn_timeout_err_into,
    write_adb_devices_line_into, write_adb_ext4_vol_path_into, write_adb_home_key_path_into,
    write_adb_launch_cmd_into, write_adb_logcat_cmd_into, write_adb_pushed_summary_into,
    write_adb_read_timeout_err_into, write_adb_unexpected_cmd_err_into,
    write_adb_uploaded_summary_into, write_ddg_resolved_url_into, write_ddg_search_url_into,
    write_disk_fallback_name_into, write_github_repo_title_into, write_github_search_url_into,
    write_host_vfs_path_ok_json_into, write_host_vfs_stat_json_into,
    write_host_vfs_statfs_json_into, write_host_vfs_written_json_into, write_http_get_request_into,
    write_http_url_error_into, write_iommu_driver_probe_json_into,
    write_iommu_gpa_capacity_err_into, write_iommu_handoff_json_into, write_iommu_hex_err_into,
    write_iommu_ivhd_cap_err_into, write_iommu_ivhd_vendor_err_into, write_iommu_map_err_into,
    write_iommu_status_json_into, write_iommu_vtd_info_json_into,
    write_iommu_vtd_unresponsive_err_into, write_mca_header_into, write_pci_bar_error_into,
    write_pci_bar_geometry_err_into, write_pci_bar_type_err_into, write_pci_bdf_error_into,
    write_pci_edu_mismatch_into, write_pci_msix_bounds_err_into, write_pci_msix_map_err_into,
    write_pci_vid_did_mismatch_into, write_pcie_audit_header_into, write_ram_torture_report_into,
    write_searxng_search_url_into, write_smbios_unknown_anchor_into, write_storage_eject_json_into,
    write_storage_mkdir_err_into, write_storage_publish_fsync_err_into,
    write_storage_request_err_into, write_storage_ro_reason_into,
    write_storage_short_write_err_into, write_storage_status_err_into,
    write_storage_text_limit_err_into, write_storage_text_parts_into, write_triage_summary_into,
    write_u64_framed_err_into, write_u64_string_into, write_uefi_boot_entries_report_into,
    write_vfs_grant_path_into, write_vfs_service_path_into, write_web_dns_err_into,
    write_web_http_status_err_into, write_wikipedia_article_url_into,
    write_wikipedia_search_url_into, write_worker_cancelled_json_into,
    write_worker_cancelled_status_json_into, write_worker_mem_limit_err_into,
    write_worker_read_elf_err_into, write_worker_running_json_into, write_worker_seed_err_into,
    write_worker_seed_inline_err_into, write_worker_started_json_into,
    write_worker_unknown_id_json_into,
};
use cranos_runtime::storage_vfs_hotpath::target_vol_and_tail;
use cranos_runtime::vfs_bridge::{
    VfsDirEntry, pack_readdir_page, parse_host_path, unpack_readdir_page,
};

struct CountingAlloc;

static ACTIVE_THREAD: AtomicU64 = AtomicU64::new(0);
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_TAG: Cell<u64> = const { Cell::new(0) };
}

fn current_thread_tag() -> u64 {
    THREAD_TAG.with(|cell| {
        let cur = cell.get();
        if cur != 0 {
            return cur;
        }
        let next = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
        cell.set(next);
        next
    })
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE_THREAD.load(Ordering::Relaxed) == current_thread_tag() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE_THREAD.load(Ordering::Relaxed) == current_thread_tag() {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tag = current_thread_tag();
    ALLOCS.store(0, Ordering::SeqCst);
    REALLOCS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    ACTIVE_THREAD.store(tag, Ordering::SeqCst);
    let result = f();
    ACTIVE_THREAD.store(0, Ordering::SeqCst);
    (
        result,
        (
            ALLOCS.load(Ordering::SeqCst),
            REALLOCS.load(Ordering::SeqCst),
            BYTES.load(Ordering::SeqCst),
        ),
    )
}

fn legacy_json_sanitized(out: &mut String, s: &str) {
    for ch in s.chars() {
        out.push(if ch == '"' { '\'' } else { ch });
    }
}

fn legacy_iommu_vtd_json(vtd: &IommuVtdView<'_>, out: &mut String) {
    let _ = write!(
        out,
        "{{\"dmar_len\":{},\"host_addr_width\":{},\"flags\":\"{:#x}\",\"intr_remap\":{},\"x2apic_opt_out\":{},\"rmrr_count\":{},\"other_structures\":{},\"units\":[",
        vtd.dmar_len,
        vtd.host_addr_width,
        vtd.flags,
        vtd.intr_remap,
        vtd.x2apic_opt_out,
        vtd.rmrr_count,
        vtd.other_structures,
    );
    for (ui, u) in vtd.units.iter().enumerate() {
        if ui > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"segment\":{},\"register_base\":\"{:#x}\",\"size_bytes\":{},\"include_pci_all\":{},\"ver\":\"{}.{}\",\"cap\":\"{:#x}\",\"ecap\":\"{:#x}\",\"gsts\":\"{:#x}\",\"ndoms\":{},\"sagaw\":\"{:#x}\",\"mgaw\":{},\"qi_sup\":{},\"ir_sup\":{},\"pt_sup\":{},\"translation_enabled\":{},\"scopes\":[",
            u.segment,
            u.register_base,
            u.size_bytes,
            u.include_pci_all,
            u.ver_major,
            u.ver_minor,
            u.cap,
            u.ecap,
            u.gsts,
            u.ndoms,
            u.sagaw,
            u.mgaw,
            u.qi_sup,
            u.ir_sup,
            u.pt_sup,
            u.translation_enabled,
        );
        for (si, s) in u.scopes.iter().enumerate() {
            if si > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"type\":{},\"enum_id\":{},\"start_bus\":{},\"path\":[",
                s.scope_type, s.enum_id, s.start_bus,
            );
            for (pi, &(d, f)) in s.path.iter().enumerate() {
                if pi > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{d:02x}.{f}\"");
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
}

fn legacy_iommu_status_json(
    hdr: &IommuStatusHeaderView,
    amd: Result<&IommuAmdViView<'_>, &str>,
    vtd: Result<&IommuVtdView<'_>, &str>,
) -> String {
    let mut out = String::with_capacity(1024);
    let write_bdf = |out: &mut String, active: Option<(u8, u8, u8)>| match active {
        Some((b, d, f)) => {
            let _ = write!(out, "\"{b:02x}:{d:02x}.{f}\"");
        }
        None => out.push_str("null"),
    };
    match amd {
        Ok(info) => {
            let _ = write!(
                out,
                "{{\"ok\":true,\"backend\":\"amd-vi\",\"amd_vi_present\":true,\"intel_vtd_present\":{},\"busy\":{},\"active_driver_bdf\":",
                vtd.is_ok(),
                hdr.busy,
            );
            write_bdf(&mut out, hdr.active_driver_bdf);
            let _ = write!(
                out,
                ",\"quarantined\":{},\"driver_msi_active_slots\":{},\"driver_msi_quarantined_slots\":{},\"ivrs_len\":{},\"ivhd_type\":\"{:#04x}\",\"devid\":\"{:#06x}\",\"cap_off\":\"{:#04x}\",\"mmio_base\":\"{:#x}\",\"va_bits\":{},\"pa_bits\":{},\"efr_sup\":{},\"ctrl\":\"{:#x}\",\"status\":\"{:#x}\",\"efr\":\"{:#x}\",\"gpu_funcs\":[",
                hdr.quarantined,
                hdr.driver_msi_active_slots,
                hdr.driver_msi_quarantined_slots,
                info.ivrs_len,
                info.ivhd_type,
                info.devid,
                info.cap_off,
                info.mmio_base,
                info.va_bits,
                info.pa_bits,
                info.efr_supported,
                info.ctrl,
                info.status,
                info.efr,
            );
            for (fi, f) in info.gpu_funcs.iter().enumerate() {
                if fi > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"bdf\":\"{:02x}:{:02x}.{}\",\"devid\":\"{:#06x}\",\"id\":\"{:04x}:{:04x}\",\"flr\":{}}}",
                    f.bus, f.dev, f.func, f.devid, f.vendor, f.device, f.flr_supported
                );
            }
            out.push_str("],\"intel_vtd\":");
            match vtd {
                Ok(v) => legacy_iommu_vtd_json(v, &mut out),
                Err(_) => out.push_str("null"),
            }
            out.push_str("}\n");
        }
        Err(amd_err) => match vtd {
            Ok(v) => {
                let _ = write!(
                    out,
                    "{{\"ok\":true,\"backend\":\"intel-vtd\",\"amd_vi_present\":false,\"intel_vtd_present\":true,\"busy\":{},\"active_driver_bdf\":",
                    hdr.busy,
                );
                write_bdf(&mut out, hdr.active_driver_bdf);
                let _ = write!(
                    out,
                    ",\"quarantined\":{},\"driver_msi_active_slots\":{},\"driver_msi_quarantined_slots\":{},\"intel_vtd\":",
                    hdr.quarantined, hdr.driver_msi_active_slots, hdr.driver_msi_quarantined_slots,
                );
                legacy_iommu_vtd_json(v, &mut out);
                out.push_str(",\"amd_error\":\"");
                legacy_json_sanitized(&mut out, amd_err);
                out.push_str("\"}\n");
            }
            Err(vtd_err) => {
                let _ = write!(
                    out,
                    "{{\"ok\":false,\"backend\":\"none\",\"amd_vi_present\":false,\"intel_vtd_present\":false,\"busy\":{},\"active_driver_bdf\":",
                    hdr.busy,
                );
                write_bdf(&mut out, hdr.active_driver_bdf);
                let _ = write!(
                    out,
                    ",\"quarantined\":{},\"driver_msi_active_slots\":{},\"driver_msi_quarantined_slots\":{},\"intel_vtd\":null,\"error\":\"",
                    hdr.quarantined, hdr.driver_msi_active_slots, hdr.driver_msi_quarantined_slots,
                );
                legacy_json_sanitized(&mut out, amd_err);
                out.push_str("; ");
                legacy_json_sanitized(&mut out, vtd_err);
                out.push_str("\"}\n");
            }
        },
    }
    out
}

fn legacy_iommu_driver_probe_json(v: &IommuDriverProbeView<'_>) -> String {
    let window_s = match v.window {
        IommuWindowProbeView::Outcome {
            read_ok,
            write_refused,
            closed,
            read_after_close_refused,
        } => format!(
            "{{\"read_ok\":{},\"write_refused\":{},\"closed\":{},\"read_after_close_refused\":{}}}",
            read_ok, write_refused, closed, read_after_close_refused
        ),
        IommuWindowProbeView::Error(why) => format!("\"{why}\""),
        IommuWindowProbeView::NotRun => String::from("null"),
    };
    let evt_s = match v.first_evt {
        Some(e) => format!(
            "[\"{:#x}\",\"{:#x}\",\"{:#x}\",\"{:#x}\"]",
            e[0], e[1], e[2], e[3]
        ),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":{},\"iommu_backend\":\"{}\",\"bdf\":\"{:02x}:{:02x}.{}\",\"id\":\"{:04x}:{:04x}\",\"bar0\":\"{:#x}\",\"edu_id\":\"{:#010x}\",\"liveness_ok\":{},\"domid\":{},\"iova_base\":\"{:#x}\",\"mapped_pa\":\"{:#x}\",\"canary_pa\":\"{:#x}\",\"dma_to_dev_ok\":{},\"dma_from_dev_ok\":{},\"mapped_dma_ok\":{},\"evts_after_mapped\":{},\"oob_dma_idle\":{},\"canary_intact\":{},\"oob_fault_logged\":{},\"window\":{},\"evt_count\":{},\"first_evt\":{},\"attach_wait_ok\":{},\"detach_wait_ok\":{},\"quiesce_ok\":{},\"cmd_restored\":{},\"ram_reusable\":{},\"quarantined\":{}}}\n",
        v.ok,
        v.backend,
        v.bdf.0,
        v.bdf.1,
        v.bdf.2,
        v.pci_id.0,
        v.pci_id.1,
        v.bar0,
        v.edu_id,
        v.liveness_ok,
        v.domid,
        v.iova_base,
        v.mapped_pa,
        v.canary_pa,
        v.dma_to_dev_ok,
        v.dma_from_dev_ok,
        v.mapped_dma_ok,
        v.evts_after_mapped,
        v.oob_dma_idle,
        v.canary_intact,
        v.oob_fault_logged,
        window_s,
        v.evt_count,
        evt_s,
        v.attach_wait_ok,
        v.detach_wait_ok,
        v.quiesce_ok,
        v.cmd_restored,
        v.ram_reusable,
        v.quarantined
    )
}

fn legacy_iommu_handoff_json(v: &IommuHandoffView<'_>) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"ok\":{},\"was_ready\":{},\"mmio_base\":\"{:#x}\",\"domid\":{},\"mapped_mib\":{},\"devids\":[",
        v.ok, v.was_ready, v.mmio_base, v.domid, v.mapped_mib,
    );
    for (i, d) in v.devids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{d:#06x}\"");
    }
    let _ = write!(
        out,
        "],\"attach_wait_ok\":{},\"detach_wait_ok\":{},\"quiesce_ok\":{},\"flr_attempted\":{},\"flr_ok\":{},\"cmd_restored\":{},\"ram_reusable\":{},\"quarantined\":{},\"evt_count\":{},\"first_evt\":",
        v.attach_wait_ok,
        v.detach_wait_ok,
        v.quiesce_ok,
        v.flr_attempted,
        v.flr_ok,
        v.cmd_restored,
        v.ram_reusable,
        v.quarantined,
        v.evt_count,
    );
    match v.first_evt {
        Some(e) => {
            let _ = write!(
                out,
                "[\"{:#x}\",\"{:#x}\",\"{:#x}\",\"{:#x}\"]",
                e[0], e[1], e[2], e[3]
            );
        }
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"unload_ms\":{},\"unload\":\"", v.unload_ms);
    legacy_json_sanitized(&mut out, v.unload_note);
    let _ = write!(out, "\",\"flr_done\":{},\"flr_id\":\"", v.flr_id.is_some());
    if let Some((vid, did)) = v.flr_id {
        let _ = write!(out, "{:04x}:{:04x}", vid, did);
    }
    let _ = write!(
        out,
        "\",\"flr_ms\":{},\"flr_tp_cleared\":{},\"boot0_after_flr\":\"{:#010x}\",\"gfw_ok\":{},\"gfw_ms\":{},\"reinit_ok\":{},\"reinit_ms\":{},\"reinit\":\"",
        v.flr_ms, v.flr_tp_cleared, v.boot0_after_flr, v.gfw_ok, v.gfw_ms, v.reinit_ok, v.reinit_ms,
    );
    legacy_json_sanitized(&mut out, v.reinit_note);
    let _ = writeln!(out, "\",\"arena_bytes_after\":{}}}", v.arena_bytes_after);
    out
}

fn legacy_smbios_report(ver_maj: u8, ver_min: u8, raw: &[u8]) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "SMBIOS v{}.{} Hardware & DIMM Inventory:",
        ver_maj, ver_min
    );
    let mut dimms_populated = 0usize;
    let mut dimms_total = 0usize;
    let mut off = 0usize;
    while off + 4 <= raw.len() {
        let ty = raw[off];
        let len = raw[off + 1] as usize;
        if len < 4 || off + len > raw.len() {
            break;
        }
        let mut end = off + len;
        while end + 1 < raw.len() {
            if raw[end] == 0 && raw[end + 1] == 0 {
                end += 2;
                break;
            }
            end += 1;
        }
        if end > raw.len() {
            break;
        }
        let entry = &raw[off..end];
        match ty {
            0 if len >= 9 => {
                let vendor = smbios_string(entry, len, entry[4]);
                let ver = smbios_string(entry, len, entry[5]);
                let date = smbios_string(entry, len, entry[8]);
                let _ = writeln!(out, "  BIOS: {} ver='{}' date='{}'", vendor, ver, date);
            }
            1 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                let ver = smbios_string(entry, len, entry[6]);
                let _ = writeln!(out, "  System: {} '{}' ({})", mfg, prod, ver);
            }
            2 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                let _ = writeln!(out, "  Board: {} '{}'", mfg, prod);
            }
            17 if len >= 21 => {
                dimms_total += 1;
                let size_raw = u16::from_le_bytes([entry[12], entry[13]]);
                let size_mib: u64 = if size_raw == 0 || size_raw == 0xFFFF {
                    0
                } else if size_raw == 0x7FFF && len >= 32 {
                    u64::from(u32::from_le_bytes([
                        entry[28], entry[29], entry[30], entry[31],
                    ]))
                } else if (size_raw & 0x8000) != 0 {
                    u64::from(size_raw & 0x7FFF) / 1024
                } else {
                    u64::from(size_raw)
                };
                let loc = smbios_string(entry, len, entry[16]);
                let bank = smbios_string(entry, len, entry[17]);
                let mtype = smbios_mem_type(entry[18]);
                let speed = if len >= 23 {
                    u16::from_le_bytes([entry[21], entry[22]])
                } else {
                    0
                };
                let cfg_speed = if len >= 34 {
                    u16::from_le_bytes([entry[32], entry[33]])
                } else {
                    speed
                };
                let mfg = if len >= 24 {
                    smbios_string(entry, len, entry[23])
                } else {
                    ""
                };
                let part = if len >= 27 {
                    smbios_string(entry, len, entry[26])
                } else {
                    ""
                };
                if size_mib > 0 {
                    dimms_populated += 1;
                    let _ = writeln!(
                        out,
                        "  DIMM [{} / {}]: {} MiB {} {} MT/s (cfg {} MT/s) {} {}",
                        loc, bank, size_mib, mtype, speed, cfg_speed, mfg, part
                    );
                } else {
                    let _ = writeln!(out, "  DIMM [{} / {}]: empty", loc, bank);
                }
            }
            127 => break,
            _ => {}
        }
        off = end;
    }
    let _ = writeln!(
        out,
        "  Memory slots: {}/{} populated",
        dimms_populated, dimms_total
    );
    out
}

fn build_sample_smbios() -> Vec<u8> {
    let mut raw = Vec::new();
    // Type 0 BIOS
    let mut t0 = vec![0u8; 9];
    t0[0] = 0;
    t0[1] = 9;
    t0[4] = 1;
    t0[5] = 2;
    t0[8] = 3;
    raw.extend_from_slice(&t0);
    raw.extend_from_slice(b"AMI\0F24\x0004/15/2026\0\0");
    // Type 1 System
    let mut t1 = vec![0u8; 8];
    t1[0] = 1;
    t1[1] = 8;
    t1[4] = 1;
    t1[5] = 2;
    t1[6] = 3;
    raw.extend_from_slice(&t1);
    raw.extend_from_slice(b"CranCorp\0Workstation\0Rev2\0\0");
    // Type 2 Board
    let mut t2 = vec![0u8; 8];
    t2[0] = 2;
    t2[1] = 8;
    t2[4] = 1;
    t2[5] = 2;
    raw.extend_from_slice(&t2);
    raw.extend_from_slice(b"CranBoard\0X870E\0\0");
    // Type 17 DIMM populated (32768 MiB via extended size 0x7FFF, DDR5)
    let mut t17a = vec![0u8; 34];
    t17a[0] = 17;
    t17a[1] = 34;
    t17a[12..14].copy_from_slice(&0x7FFFu16.to_le_bytes());
    t17a[16] = 1;
    t17a[17] = 2;
    t17a[18] = 0x22;
    t17a[21..23].copy_from_slice(&6000u16.to_le_bytes());
    t17a[23] = 3;
    t17a[26] = 4;
    t17a[28..32].copy_from_slice(&32768u32.to_le_bytes());
    t17a[32..34].copy_from_slice(&5600u16.to_le_bytes());
    raw.extend_from_slice(&t17a);
    raw.extend_from_slice(b"DIMM_A2\0BANK 0\0SK Hynix\0HMCG88AGBUA\0\0");
    // Type 17 DIMM empty
    let mut t17b = vec![0u8; 21];
    t17b[0] = 17;
    t17b[1] = 21;
    t17b[16] = 1;
    t17b[17] = 2;
    raw.extend_from_slice(&t17b);
    raw.extend_from_slice(b"DIMM_A1\0BANK 0\0\0");
    // Type 127 End
    raw.extend_from_slice(&[127, 4, 0, 0, 0, 0]);
    raw
}

fn legacy_url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    write_url_encoded(&mut out, s);
    out
}

fn legacy_decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = core::str::from_utf8(&raw[pos..pos + rel_end]).unwrap_or("");
        let hex = line.split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if sz == 0 {
            break;
        }
        let take = sz.min(raw.len().saturating_sub(pos));
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

#[test]
fn storage_bridge_and_vfs_ro_byte_exact_parity() {
    let mut out = String::new();

    write_disk_fallback_name_into(0, &mut out);
    assert_eq!(out, "number 1");
    write_disk_fallback_name_into(4, &mut out);
    assert_eq!(out, "number 5");

    write_storage_ro_reason_into("vol0", &mut out);
    assert_eq!(
        out,
        "The storage service cannot write to 'vol0'. Eject the disks and try again. An old STORAGE.CPO can be the reason too."
    );

    let svc = "{\"state\":\"ready\"}";
    write_storage_eject_json_into(None, svc, &mut out);
    assert_eq!(out, format!("{{\"ok\":true,\"storage_service\":{svc}}}\n"));

    for why in [
        "disk busy",
        "quote \" single ' slash \\ tab \t cr \r lf \n nul \0 ctrl \x01\x1f",
        "unicode 日本語 ✓",
    ] {
        write_storage_eject_json_into(Some(why), svc, &mut out);
        assert_eq!(
            out,
            format!("{{\"ok\":false,\"error\":{why:?},\"storage_service\":{svc}}}\n"),
            "eject JSON mismatch for why={why:?}"
        );
    }

    write_storage_mkdir_err_into("/vol0/cranos/homes", -13, &mut out);
    assert_eq!(out, "mkdir '/vol0/cranos/homes' failed (status -13)");

    write_storage_status_err_into("stat failed (", -5, ")", &mut out);
    assert_eq!(out, "stat failed (-5)");

    write_host_vfs_stat_json_into("vol0", true, 4096, false, 0o100644, 1700000000, &mut out);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"vol\":\"vol0\",\"rw\":true,\"size\":4096,\"is_dir\":false,\"mode\":{},\"mtime\":1700000000}}",
            0o100644u32
        )
    );

    write_host_vfs_statfs_json_into("ntfs0", false, 512000, 128000, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"vol\":\"ntfs0\",\"rw\":false,\"total_mib\":512000,\"free_mib\":128000}"
    );

    write_host_vfs_path_ok_json_into("vol0", "created", "/vol0/dir", &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"vol\":\"vol0\",\"created\":\"/vol0/dir\"}"
    );

    write_host_vfs_written_json_into("vol0", 1234, &mut out);
    assert_eq!(out, "{\"ok\":true,\"vol\":\"vol0\",\"written\":1234}\n");

    write_storage_text_limit_err_into(9000, 4096, &mut out);
    assert_eq!(
        out,
        "the text has 9000 bytes, and one request takes at most 4096"
    );
    write_storage_short_write_err_into(12, 64, &mut out);
    assert_eq!(out, "the volume took only 12 of 64 bytes");
    write_storage_request_err_into(7, -30, &mut out);
    assert_eq!(out, "storage request 7 failed with status -30");
    write_storage_publish_fsync_err_into("app.img", "io err", &mut out);
    assert_eq!(
        out,
        "app.img moved, but its folder could not be saved (io err). Install again."
    );
    write_storage_text_parts_into("unknown storage VFS action: ", "chmod", "", &mut out);
    assert_eq!(out, "unknown storage VFS action: chmod");

    // VFS-RO grant & service path parity.
    write_vfs_grant_path_into(42, "report.pdf", &mut out);
    assert_eq!(out, "/grants/42/report.pdf");
    write_u64_string_into(987654321, &mut out);
    assert_eq!(out, "987654321");

    for raw_host in [
        "vol0:/",
        "vol0:/docs/work/note.md",
        "/ntfs0/",
        "/ntfs0/Games/save.bin",
        "/btrfs1/sub/file",
    ] {
        let target = parse_host_path(raw_host).expect("valid host path");
        let want = target
            .service_path()
            .map(|(vol, path)| format!("/{vol}{path}"))
            .unwrap_or_default();
        let (vol, tail) = target_vol_and_tail(&target).expect("service vol/tail");
        write_vfs_service_path_into(vol, tail, &mut out);
        assert_eq!(out, want, "service_path parity for {raw_host}");
    }

    // Packed VFS2 readdir page validation parity.
    let entries = vec![
        VfsDirEntry {
            name: String::from("alpha.txt"),
            is_dir: false,
            size: 512,
        },
        VfsDirEntry {
            name: String::from("subdir"),
            is_dir: true,
            size: 0,
        },
    ];
    let (packed, _) = pack_readdir_page(&entries, 0, 4096);
    assert!(validate_readdir_page(&packed));
    assert!(unpack_readdir_page(&packed).is_ok());
    assert!(validate_readdir_page(&[]));
    assert!(!validate_readdir_page(&packed[..5]));
    assert!(!validate_readdir_page(&packed[..packed.len() - 1]));
    let mut bad_utf8 = packed.clone();
    bad_utf8[12] = 0xFF;
    assert!(!validate_readdir_page(&bad_utf8));
    assert!(unpack_readdir_page(&bad_utf8).is_err());
}

#[test]
fn iommu_json_and_errors_byte_exact_parity() {
    let scopes_a = [
        IommuVtdScopeView {
            scope_type: 1,
            enum_id: 0,
            start_bus: 0,
            path: &[(0x01, 0), (0x00, 0)],
        },
        IommuVtdScopeView {
            scope_type: 3,
            enum_id: 2,
            start_bus: 0,
            path: &[(0x1f, 3)],
        },
    ];
    let units = [IommuVtdUnitView {
        segment: 0,
        register_base: 0xfed9_0000,
        size_bytes: 4096,
        include_pci_all: true,
        ver_major: 1,
        ver_minor: 0,
        cap: 0x01c0_000c_4066_0462,
        ecap: 0x0000_0000_000f_0505,
        gsts: 0x8000_0000,
        ndoms: 65536,
        sagaw: 0x06,
        mgaw: 48,
        qi_sup: true,
        ir_sup: true,
        pt_sup: true,
        translation_enabled: true,
        scopes: &scopes_a,
    }];
    let vtd = IommuVtdView {
        dmar_len: 136,
        host_addr_width: 46,
        flags: 0x01,
        intr_remap: true,
        x2apic_opt_out: false,
        rmrr_count: 2,
        other_structures: 1,
        units: &units,
    };
    let gpu_funcs = [
        IommuGpuFuncView {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            devid: 0x0100,
            vendor: 0x10de,
            device: 0x2684,
            flr_supported: true,
        },
        IommuGpuFuncView {
            bus: 0x01,
            dev: 0x00,
            func: 1,
            devid: 0x0101,
            vendor: 0x10de,
            device: 0x22ba,
            flr_supported: false,
        },
    ];
    let amd = IommuAmdViView {
        ivrs_len: 208,
        ivhd_type: 0x11,
        devid: 0x0002,
        cap_off: 0x40,
        mmio_base: 0xfc00_0000,
        va_bits: 64,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 0x20dd,
        status: 0x0005,
        efr: 0x0002_2294_adae_f7ef,
        gpu_funcs: &gpu_funcs,
    };
    let hdr = IommuStatusHeaderView {
        busy: true,
        active_driver_bdf: Some((0x03, 0x0a, 2)),
        quarantined: false,
        driver_msi_active_slots: 2,
        driver_msi_quarantined_slots: 1,
    };

    let mut out = String::new();
    let mut vtd_only = String::new();
    write_iommu_vtd_info_json_into(&vtd, &mut out);
    legacy_iommu_vtd_json(&vtd, &mut vtd_only);
    assert_eq!(out, vtd_only);

    for (amd_res, vtd_res) in [
        (Ok(&amd), Ok(&vtd)),
        (Ok(&amd), Err("no \"DMAR\"")),
        (Err("no \"IVRS\" table"), Ok(&vtd)),
        (Err("no \"IVRS\""), Err("no \"DMAR\"")),
    ] {
        write_iommu_status_json_into(&hdr, amd_res, vtd_res, &mut out);
        assert_eq!(out, legacy_iommu_status_json(&hdr, amd_res, vtd_res));
    }

    for (window, evt) in [
        (
            IommuWindowProbeView::Outcome {
                read_ok: true,
                write_refused: true,
                closed: true,
                read_after_close_refused: true,
            },
            Some([0x10, 0x2000_0100, 0xdead_beef, 0x0]),
        ),
        (IommuWindowProbeView::Error("window unsupported"), None),
        (IommuWindowProbeView::NotRun, None),
    ] {
        let probe = IommuDriverProbeView {
            ok: true,
            backend: "amd-vi",
            bdf: (0x00, 0x04, 0),
            pci_id: (0x1234, 0x11e8),
            bar0: 0xfeb0_0000,
            edu_id: 0x0100_00ed,
            liveness_ok: true,
            domid: 2,
            iova_base: 0x4000_0000,
            mapped_pa: 0x1234_5000,
            canary_pa: 0x1234_6000,
            dma_to_dev_ok: true,
            dma_from_dev_ok: true,
            mapped_dma_ok: true,
            evts_after_mapped: 0,
            oob_dma_idle: true,
            canary_intact: true,
            oob_fault_logged: true,
            window,
            evt_count: 1,
            first_evt: evt,
            attach_wait_ok: true,
            detach_wait_ok: true,
            quiesce_ok: true,
            cmd_restored: false,
            ram_reusable: true,
            quarantined: false,
        };
        write_iommu_driver_probe_json_into(&probe, &mut out);
        assert_eq!(out, legacy_iommu_driver_probe_json(&probe));
    }

    for (flr_id, evt) in [(Some((0x10de, 0x2684)), None), (None, Some([1, 2, 3, 4]))] {
        let handoff = IommuHandoffView {
            ok: true,
            was_ready: true,
            mmio_base: 0xfc00_0000,
            domid: 1,
            mapped_mib: 512,
            devids: &[0x0100, 0x0101],
            attach_wait_ok: true,
            detach_wait_ok: true,
            quiesce_ok: true,
            flr_attempted: 2,
            flr_ok: flr_id.is_some(),
            cmd_restored: true,
            ram_reusable: true,
            quarantined: false,
            evt_count: 0,
            first_evt: evt,
            unload_ms: 42,
            unload_note: "unloaded \"gsp\" ok",
            flr_id,
            flr_ms: 108,
            flr_tp_cleared: true,
            boot0_after_flr: 0x1920_00a1,
            gfw_ok: true,
            gfw_ms: 210,
            reinit_ok: true,
            reinit_ms: 340,
            reinit_note: "ready \"ok\"",
            arena_bytes_after: 0,
        };
        write_iommu_handoff_json_into(&handoff, &mut out);
        assert_eq!(out, legacy_iommu_handoff_json(&handoff));
    }

    // Error formatter parity checks.
    write_pci_bdf_error_into("invalid PCI BDF ", (0x0a, 0x1f, 7), "", &mut out);
    assert_eq!(out, "invalid PCI BDF 0a:1f.7");
    write_pci_bar_error_into((0, 4, 0), "BAR", 2, " is unassigned", &mut out);
    assert_eq!(out, "PCI 00:04.0 BAR2 is unassigned");
    write_pci_msix_bounds_err_into((1, 0, 0), "table", 0x2000, 0, 0x1000, &mut out);
    assert_eq!(
        out,
        "PCI 01:00.0 MSI-X table end 0x2000 exceeds BAR0 size 0x1000"
    );
    write_pci_msix_map_err_into((1, 0, 0), 0, 0xfeb0_0000, "oom", &mut out);
    assert_eq!(out, "map PCI 01:00.0 MSI-X BAR0 @0xfeb00000: oom");
    write_pci_bar_geometry_err_into((0, 4, 0), 0, 0x1234, 0x3, &mut out);
    assert_eq!(
        out,
        "PCI 00:04.0 BAR0 invalid geometry base=0x1234 size=0x3"
    );
    write_pci_bar_type_err_into((0, 4, 0), 1, 3, &mut out);
    assert_eq!(out, "PCI 00:04.0 BAR1 unsupported MMIO type 3");
    write_pci_vid_did_mismatch_into((0, 4, 0), (0x8086, 0x100e), (0x1234, 0x11e8), &mut out);
    assert_eq!(out, "PCI 00:04.0 is 8086:100e, expected 1234:11e8");
    write_pci_edu_mismatch_into((0, 4, 0), 0x8086, 0x100e, &mut out);
    assert_eq!(
        out,
        "driver_probe supports QEMU edu (1234:11e8), got 8086:100e at 00:04.0"
    );
    write_iommu_hex_err_into("invalid AMD-Vi IVHD MMIO base ", 0x123, "", &mut out);
    assert_eq!(out, "invalid AMD-Vi IVHD MMIO base 0x123");
    write_iommu_map_err_into("map AMD-Vi MMIO ", 0xfc00_0000, "denied", &mut out);
    assert_eq!(out, "map AMD-Vi MMIO 0xfc000000: denied");
    write_iommu_ivhd_vendor_err_into((0, 0, 2), 0x8086, &mut out);
    assert_eq!(out, "IVHD device 00:00.2 vendor 0x8086 != 0x1022");
    write_iommu_ivhd_cap_err_into(0x40, 0x05, &mut out);
    assert_eq!(out, "IVHD cap @0x40 id 0x05 != 0x0f");
    write_iommu_vtd_unresponsive_err_into(0xfed9_0000, 0xFFFF_FFFF, u64::MAX, &mut out);
    assert_eq!(
        out,
        "Intel VT-d DRHD @0xfed90000 unresponsive (ver=0xffffffff cap=0xffffffffffffffff)"
    );
    write_iommu_gpa_capacity_err_into(0x0040_0000_0000, 0x0020_0000_0000, &mut out);
    assert_eq!(
        out,
        "AMD-Vi guest RAM GPA end (0x4000000000) exceeds IO page table capacity (0x2000000000)"
    );
    write_u64_framed_err_into("ACPI IVRS table truncated (", 32, " B)", &mut out);
    assert_eq!(out, "ACPI IVRS table truncated (32 B)");
}

#[test]
fn adb_and_worker_byte_exact_parity() {
    let mut out = String::new();

    write_adb_ext4_vol_path_into(2, "/cranos/adbkey", &mut out);
    assert_eq!(out, "vol2:/cranos/adbkey");
    write_adb_home_key_path_into(0, "alice", &mut out);
    assert_eq!(out, "vol0:/home/alice/.android/adbkey");

    let mut stack = [0u8; 255];
    assert_eq!(
        format_adb_dest_stack("shell:", "getprop ro.build.version.release", &mut stack),
        Some("shell:getprop ro.build.version.release")
    );
    assert_eq!(
        format_adb_dest_stack("reboot:", "bootloader", &mut stack),
        Some("reboot:bootloader")
    );
    let long_cmd = "x".repeat(250);
    assert_eq!(format_adb_dest_stack("shell:", &long_cmd, &mut stack), None);

    write_adb_read_timeout_err_into(12, 24, &mut out);
    assert_eq!(out, "USB ADB read_exact timed out (12/24 bytes)");
    write_adb_cnxn_timeout_err_into(2, 1, &mut out);
    assert_eq!(out, "ADB CNXN handshake timed out (tokens=2 sigs=1)");
    write_adb_auth_wait_err_into("esp:/ADBKEY", 2, &mut out);
    assert_eq!(
        out,
        "awaiting USB debugging authorization tap on device (key=esp:/ADBKEY, tried 2 sig(s))"
    );
    write_adb_cnxn_recv_err_into("usb err", 1, 2, true, &mut out);
    assert_eq!(out, "usb err (tokens=1 sigs=2 sent_pub=true)");
    write_adb_unexpected_cmd_err_into(0x4554_5257, &mut out);
    assert_eq!(out, "unexpected ADB command 0x45545257 during CNXN");

    write_adb_devices_line_into("", 0x2833, 0x5018, false, true, "device::quest", &mut out);
    assert_eq!(
        out,
        "List of devices attached\n2833:5018\tunauthorized\tusb:2833:5018 ncm=true device::quest"
    );
    write_adb_devices_line_into(
        "2G0YC1Z",
        0x2833,
        0x5013,
        true,
        false,
        "device::quest",
        &mut out,
    );
    assert_eq!(
        out,
        "List of devices attached\n2G0YC1Z\tdevice\tusb:2833:5013 ncm=false device::quest"
    );

    write_adb_pushed_summary_into(8192, "vol0:/app.apk", "/data/local/tmp/a.apk", &mut out);
    assert_eq!(
        out,
        "Pushed 8192 bytes: vol0:/app.apk -> /data/local/tmp/a.apk"
    );
    write_adb_uploaded_summary_into(4096, "Success", &mut out);
    assert_eq!(out, "Uploaded 4096 bytes\nSuccess");

    write_adb_logcat_cmd_into("", &mut out);
    assert_eq!(out, "logcat -d -t 80");
    write_adb_logcat_cmd_into("-d -s VrApi", &mut out);
    assert_eq!(out, "logcat -d -s VrApi");
    write_adb_logcat_cmd_into("-t 20", &mut out);
    assert_eq!(out, "logcat -d -t 20");

    write_adb_launch_cmd_into("org.cranvr/.MainActivity", &mut out);
    assert_eq!(out, "am start -n org.cranvr/.MainActivity");
    write_adb_launch_cmd_into("org.cranvr", &mut out);
    assert_eq!(
        out,
        "monkey -p org.cranvr -c android.intent.category.LAUNCHER 1"
    );

    // Worker formatters & JSON parity.
    write_worker_mem_limit_err_into(16_000_000, 8_000_000, &mut out);
    assert_eq!(
        out,
        "worker initial image (16000000 bytes) exceeds memory limit (8000000 bytes)"
    );
    write_worker_started_json_into(7, 1_048_576, &mut out);
    assert_eq!(out, "{\"ok\":true,\"id\":7,\"allocated_bytes\":1048576}\n");
    write_worker_cancelled_json_into(7, true, 0, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":7,\"cancelled\":true,\"allocated_bytes\":0}\n"
    );
    write_worker_unknown_id_json_into(4096, &mut out);
    assert_eq!(
        out,
        "{\"ok\":false,\"error\":\"unknown worker id\",\"allocated_bytes\":4096}\n"
    );
    write_worker_running_json_into(7, 55, 1200, 65536, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":7,\"running\":true,\"polls\":55,\"longest_us\":1200,\"allocated_bytes\":65536}\n"
    );
    write_worker_cancelled_status_json_into(7, 0, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":7,\"running\":false,\"cancelled\":true,\"allocated_bytes\":0}\n"
    );
    write_worker_read_elf_err_into("/esp/EFI/cranos/WORKER.ELF", "not found", &mut out);
    assert_eq!(out, "cannot read /esp/EFI/cranos/WORKER.ELF: not found");
    write_worker_seed_err_into("bin/worker.elf", -28, &mut out);
    assert_eq!(out, "seed bin/worker.elf failed: -28");
    write_worker_seed_inline_err_into("src/main.rs", -12, &mut out);
    assert_eq!(out, "seed inline src/main.rs failed: -12");
}

#[test]
fn forensics_and_web_byte_exact_parity() {
    let mut out = String::new();

    // UEFI boot report (empty & populated).
    write_uefi_boot_entries_report_into(0x000A, core::iter::empty(), &mut out);
    assert_eq!(out, "UEFI BootCurrent=000A (no BootOrder entries exported)");
    let boot_items = [(0x0001u16, true, "CranOS"), (0x000Au16, false, "Linux")];
    write_uefi_boot_entries_report_into(0x0001, boot_items.iter().copied(), &mut out);
    assert_eq!(
        out,
        "UEFI Boot Entries (BootCurrent=0001):\n  Boot0001* CranOS [CURRENT]\n  Boot000A  Linux\n"
    );

    // MCA report parity.
    assert_eq!(decode_mca_err_code(0), "none");
    assert_eq!(decode_mca_err_code(0x0405), "internal-timer/unclassified");
    assert_eq!(decode_mca_err_code(0x0801), "bus/interconnect");
    assert_eq!(decode_mca_err_code(0x008f), "memory-controller");
    assert_eq!(decode_mca_err_code(0x0134), "cache-hierarchy");
    assert_eq!(decode_mca_err_code(0x0015), "TLB");
    assert_eq!(decode_mca_err_code(0x0003), "hw-error");

    write_mca_header_into(24, "AMD SMCA", 0x118, 0x0, &mut out);
    let st = (1u64 << 63) | (1u64 << 62) | (1u64 << 61) | (1u64 << 59) | (1u64 << 58) | 0x0005_0081;
    push_mca_bank_line(
        McaBankSample {
            bank: 3,
            status: st,
            addr: 0x1_2345_0000,
            misc: 0xfeed,
        },
        &mut out,
    );
    push_mca_footer(1, 1, 1, &mut out);
    assert_eq!(
        out,
        format!(
            "CPU MCA Crash-Bank Forensics (24 banks, AMD SMCA, MCG_CAP=0x118, MCG_STATUS=0x0):\n  [bank 03] UNCORRECTED status={st:#018x} code=0x0081(memory-controller) ext=0x0005 flags=OVER ADDRV addr=0x123450000 misc=0xfeed\n  Summary: 1 valid bank(s), 1 uncorrected error(s)\n"
        )
    );

    // PCIe audit parity.
    assert_eq!(pcie_gen_str(4), "Gen4(16GT)");
    assert_eq!(pcie_gen_str(9), "Gen?");
    write_pcie_audit_header_into(12, 0xe000_0000, &mut out);
    push_pcie_audit_device_line(
        &PcieAuditDeviceView {
            tag: "DEGRADED",
            bdf: (0x01, 0x00, 0),
            pci_id: (0x10de, 0x2684),
            class_sub: (0x03, 0x00),
            cur_speed: 4,
            cur_width: 8,
            max_speed: 4,
            max_width: 16,
            dev_err_bits: 0x02,
            aer: Some((0x10, 0x20)),
        },
        &mut out,
    );
    push_pcie_audit_footer(6, 1, &mut out);
    assert_eq!(
        out,
        "PCIe Link Health & AER Audit (12 PCI devices, ECAM=0xe0000000):\n  [DEGRADED] 01:00.0 10de:2684 cls=03:00 link=Gen4(16GT) x8 (max Gen4(16GT) x16) dev_sta=0x2 AER(uc=0x10,ce=0x20)\n  Summary: 6 PCIe device(s) audited, 1 link/AER issue(s)\n"
    );

    // SMBIOS parser parity.
    let smbios = build_sample_smbios();
    parse_smbios_tables_report_into(3, 5, &smbios, &mut out);
    assert_eq!(out, legacy_smbios_report(3, 5, &smbios));
    write_smbios_unknown_anchor_into(0xf0000, &mut out);
    assert_eq!(out, "SMBIOS: unknown anchor @ 0xf0000");

    // DDR torture parity.
    write_ram_torture_report_into(
        &RamTortureReportView {
            test_mib: 512,
            base_phys: 0x1_0000_0000,
            region_label: "Model Arena (1GiB physical)",
            cores: 8,
            errs: 1,
            elapsed_ms: 420,
            gb_s_x10: 734,
            first_err_phys: 0x1_0000_0040,
            first_err_exp: 0x5555_aaaa_5555_aaaa,
            first_err_got: 0x5555_aaaa_5555_aaab,
        },
        &mut out,
    );
    assert_eq!(
        out,
        "Multi-Core DDR Torture (512 MiB @ 0x100000000, Model Arena (1GiB physical), 8 physical cores):\n  Result: FAIL (1 errors) | 3-pass 6x-traffic in 420 ms | aggregate 73.4 GB/s\n  First bit-flip @ phys 0x100000040: expected=0x5555aaaa5555aaaa got=0x5555aaaa5555aaab\n"
    );

    // Triage summary parity.
    let alerts = ["[WARN] NVMe0 temp 75 C"];
    write_triage_summary_into(
        &TriageSummaryView {
            release: "CranOS 0.22",
            cpu_line: Some("[OK] CPU thermal: 52 C"),
            gpu_temp_c: Some(89),
            mca_valid: 2,
            mca_uc: 0,
            clock_good: true,
            clock_text: "4.8 GHz",
            pcie_issues: 0,
            acpi_ok: true,
            airgap: false,
            net_summary: Some("10.0.2.15/24"),
            fat32_summary: "esp0 OK",
            ntfs_summary: "ntfs0 OK",
        },
        alerts.iter().copied(),
        &mut out,
    );
    assert!(out.contains("=== CranOS 0.22 Autonomous Bare-Metal Triage ==="));
    assert!(out.contains("[WARN] GPU temperature elevated: 89 C\n"));
    assert!(out.contains("[WARN] CPU MCA logged 2 corrected error bank(s)\n"));
    assert!(out.contains("[OK] Network: 10.0.2.15/24\n"));
    assert!(out.contains("[OK] Volumes: esp0 OK | ntfs0 OK\n"));

    // Web borrowed URL parser, redirect, HTTP framing, chunked decoder & search URL builders.
    let pu = parse_http_url("https://example.org:8443/a/b/page.html?x=1").expect("valid URL");
    assert!(pu.https);
    assert_eq!(pu.host, "example.org");
    assert_eq!(pu.port, 8443);
    assert_eq!(pu.path, "/a/b/page.html?x=1");
    resolve_http_redirect_into(&pu, "next.html", &mut out);
    assert_eq!(out, "https://example.org:8443/a/b/next.html");
    resolve_http_redirect_into(&pu, "/root", &mut out);
    assert_eq!(out, "https://example.org:8443/root");
    resolve_http_redirect_into(&pu, "//cdn.example.org/x", &mut out);
    assert_eq!(out, "https://cdn.example.org/x");

    assert_eq!(
        parse_http_url("http://host:bad/"),
        Err(HttpUrlError::InvalidPort)
    );
    assert_eq!(
        parse_http_url("https:///onlypath"),
        Err(HttpUrlError::EmptyHost)
    );
    write_http_url_error_into(HttpUrlError::InvalidPort, "http://a:x", &mut out);
    assert_eq!(out, "invalid port in URL: http://a:x");

    write_http_get_request_into("/api/v1", "example.org", &mut out);
    assert_eq!(
        out,
        "GET /api/v1 HTTP/1.1\r\nHost: example.org\r\nUser-Agent: CranOS/0.17 (+https://github.com/samoylenkodmitry/cranos)\r\nAccept: text/html,application/json,text/plain;q=0.9,*/*;q=0.5\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n"
    );

    let chunked_resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n";
    assert!(http_response_complete(chunked_resp));
    assert!(!http_response_complete(
        &chunked_resp[..chunked_resp.len() - 2]
    ));
    let body_start = chunked_resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap()
        + 4;
    let mut decoded = Vec::new();
    decode_chunked_into(&chunked_resp[body_start..], &mut decoded);
    assert_eq!(decoded, b"hello world");
    assert_eq!(decoded, legacy_decode_chunked(&chunked_resp[body_start..]));

    write_ddg_resolved_url_into(
        "//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F&rut=1",
        &mut out,
    );
    assert_eq!(out, "https://rust-lang.org/");
    write_ddg_resolved_url_into("//example.com/a", &mut out);
    assert_eq!(out, "https://example.com/a");
    write_ddg_search_url_into("rust bare metal", &mut out);
    assert_eq!(
        out,
        format!(
            "https://html.duckduckgo.com/html/?q={}",
            legacy_url_encode("rust bare metal")
        )
    );
    write_wikipedia_search_url_into("AMD IOMMU", 5, &mut out);
    assert_eq!(
        out,
        format!(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit=5&format=json&utf8=1",
            legacy_url_encode("AMD IOMMU")
        )
    );
    for title in [
        "Rust (programming language)",
        "AMD-Vi / IOMMU",
        "C++ & Rust",
        "  Spaces  ",
    ] {
        write_wikipedia_article_url_into(title, &mut out);
        let want = format!(
            "https://en.wikipedia.org/wiki/{}",
            legacy_url_encode(&title.replace(' ', "_"))
        );
        assert_eq!(out, want, "wikipedia article URL mismatch for {title:?}");
    }
    write_github_search_url_into("cranpose", 4, &mut out);
    assert_eq!(
        out,
        "https://api.github.com/search/repositories?q=cranpose&per_page=4"
    );
    write_github_repo_title_into("org/repo", 1234, &mut out);
    assert_eq!(out, "org/repo (1234 stars)");
    write_searxng_search_url_into("http://127.0.0.1:8080///", "gpu", &mut out);
    assert_eq!(out, "http://127.0.0.1:8080/search?q=gpu&format=json");
    write_web_http_status_err_into("Wikipedia", 503, &mut out);
    assert_eq!(out, "Wikipedia HTTP 503");
    write_web_dns_err_into("example.org", "timeout", &mut out);
    assert_eq!(out, "DNS resolve failed for example.org: timeout");
}

#[test]
fn adversarial_probes_fail_closed_and_parity() {
    let mut probes = 0usize;
    let mut out = String::new();
    let mut bytes_out = Vec::new();

    // 1. Storage & VFS-RO probes: all 128 ASCII chars in eject JSON + malformed readdir pages (160).
    for byte in 0u8..128u8 {
        let ch = byte as char;
        let msg = format!("err-{ch}-'\"\\-{byte}");
        write_storage_eject_json_into(Some(&msg), "{}", &mut out);
        assert_eq!(
            out,
            format!("{{\"ok\":false,\"error\":{msg:?},\"storage_service\":{{}}}}\n")
        );
        probes += 1;
    }
    for i in 0..32usize {
        let mut page = vec![0u8; 16 + (i % 13)];
        page[0] = (i % 2) as u8;
        let fake_len = if i % 3 == 0 {
            u16::MAX
        } else if i % 3 == 1 {
            (page.len() - 12) as u16
        } else {
            4
        };
        page[2..4].copy_from_slice(&fake_len.to_le_bytes());
        if i % 4 == 0 && page.len() > 13 {
            page[12] = 0xFE;
            page[13] = 0xFF;
        }
        assert_eq!(
            validate_readdir_page(&page),
            unpack_readdir_page(&page).is_ok()
        );
        probes += 1;
    }

    // 2. IOMMU probes: boundary registers, quotes in errors, empty/populated lists (160).
    for i in 0..160usize {
        let hdr = IommuStatusHeaderView {
            busy: i % 2 == 0,
            active_driver_bdf: (i % 3 == 0).then_some((
                (i & 0xFF) as u8,
                (i & 0x1F) as u8,
                (i & 7) as u8,
            )),
            quarantined: i % 5 == 0,
            driver_msi_active_slots: i,
            driver_msi_quarantined_slots: i / 2,
        };
        let err_a = format!("amd \"fault\" #{i}");
        let err_v = format!("vtd \"fault\" #{i}");
        write_iommu_status_json_into(&hdr, Err(&err_a), Err(&err_v), &mut out);
        assert_eq!(
            out,
            legacy_iommu_status_json(&hdr, Err(&err_a), Err(&err_v))
        );
        probes += 1;
    }

    // 3. ADB & Worker probes: stack framing 0..280 bytes + extreme counters (160).
    let mut stack = [0u8; 255];
    for len in 0..160usize {
        let payload = "a".repeat(len * 2);
        let got = format_adb_dest_stack("shell:", &payload, &mut stack);
        if 6 + payload.len() <= 255 {
            assert_eq!(got.map(str::len), Some(6 + payload.len()));
        } else {
            assert!(got.is_none());
        }
        write_worker_running_json_into(
            u64::MAX.wrapping_sub(len as u64),
            len as u64,
            u64::MAX / 2,
            len * 4096,
            &mut out,
        );
        assert!(out.ends_with("}\n"));
        probes += 1;
    }

    // 4. Forensics probes: truncated/fuzzed SMBIOS tables & MCA codes (160).
    let good_smbios = build_sample_smbios();
    for cut in 0..good_smbios.len().min(120) {
        let slice = &good_smbios[..cut];
        parse_smbios_tables_report_into(3, 0, slice, &mut out);
        assert_eq!(out, legacy_smbios_report(3, 0, slice));
        probes += 1;
    }
    for k in 0..40usize {
        let mut corrupt = vec![17u8; 40];
        corrupt[1] = (k % 50) as u8;
        corrupt[12] = 0xFF;
        corrupt[13] = 0x7F;
        corrupt[16] = 250;
        parse_smbios_tables_report_into(2, 1, &corrupt, &mut out);
        assert_eq!(out, legacy_smbios_report(2, 1, &corrupt));
        probes += 1;
    }

    // 5. Web probes: hostile URLs, malformed/overflow chunked bodies, tricky DDG encodings (160).
    let hostile_urls = [
        "",
        "   ",
        "http://",
        "https://",
        "https://:443/path",
        "http://host:99999/",
        "http://host:abc/path",
        "http://user:pass@host:8080/a/b",
        "example.com",
        "///",
    ];
    for i in 0..160usize {
        let raw_u = hostile_urls[i % hostile_urls.len()];
        let _ = parse_http_url(raw_u);

        let chunked = match i % 5 {
            0 => b"FFFFFFFFFFFFFFFF\r\nabc\r\n".as_slice(),
            1 => b"zz\r\nhello\r\n0\r\n\r\n".as_slice(),
            2 => b"4\r\nab\r\n".as_slice(),
            3 => b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999999999999\r\n\r\nhi".as_slice(),
            _ => b"3;foo=bar\r\nabc\r\n0\r\n\r\n".as_slice(),
        };
        let _ = http_response_complete(chunked);
        decode_chunked_into(chunked, &mut bytes_out);
        assert_eq!(bytes_out, legacy_decode_chunked(chunked));

        let href = format!("//ddg.gg/?uddg=https%3A%2F%2Fsite.test%2F{i}%20ok&k=1");
        write_ddg_resolved_url_into(&href, &mut out);
        let want = url_decode_cow(&format!("https%3A%2F%2Fsite.test%2F{i}%20ok")).into_owned();
        assert_eq!(out, want);
        probes += 1;
    }

    assert!(
        probes >= 800,
        "expected >= 800 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_canary() {
    let entries = vec![
        VfsDirEntry {
            name: String::from("main.rs"),
            is_dir: false,
            size: 1024,
        },
        VfsDirEntry {
            name: String::from("Cargo.toml"),
            is_dir: false,
            size: 256,
        },
    ];
    let (packed_readdir, _) = pack_readdir_page(&entries, 0, 4096);
    let scopes = [IommuVtdScopeView {
        scope_type: 1,
        enum_id: 0,
        start_bus: 0,
        path: &[(0x01, 0)],
    }];
    let units = [IommuVtdUnitView {
        segment: 0,
        register_base: 0xfed9_0000,
        size_bytes: 4096,
        include_pci_all: true,
        ver_major: 1,
        ver_minor: 0,
        cap: 0x01c0_000c_4066_0462,
        ecap: 0x000f_0505,
        gsts: 0x8000_0000,
        ndoms: 65536,
        sagaw: 0x06,
        mgaw: 48,
        qi_sup: true,
        ir_sup: true,
        pt_sup: true,
        translation_enabled: true,
        scopes: &scopes,
    }];
    let vtd = IommuVtdView {
        dmar_len: 136,
        host_addr_width: 46,
        flags: 1,
        intr_remap: true,
        x2apic_opt_out: false,
        rmrr_count: 1,
        other_structures: 0,
        units: &units,
    };
    let gpu_funcs = [IommuGpuFuncView {
        bus: 1,
        dev: 0,
        func: 0,
        devid: 0x0100,
        vendor: 0x10de,
        device: 0x2684,
        flr_supported: true,
    }];
    let amd = IommuAmdViView {
        ivrs_len: 208,
        ivhd_type: 0x11,
        devid: 2,
        cap_off: 0x40,
        mmio_base: 0xfc00_0000,
        va_bits: 64,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 0x20dd,
        status: 5,
        efr: 0x1234,
        gpu_funcs: &gpu_funcs,
    };
    let hdr = IommuStatusHeaderView {
        busy: false,
        active_driver_bdf: Some((0, 4, 0)),
        quarantined: false,
        driver_msi_active_slots: 1,
        driver_msi_quarantined_slots: 0,
    };
    let smbios = build_sample_smbios();
    let chunked_body = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    let boot_entries = [(0x0001u16, true, "CranOS"), (0x0002u16, true, "Fallback")];

    let mut out = String::with_capacity(4096);
    let mut byte_buf = Vec::with_capacity(256);
    let mut stack = [0u8; 255];

    let (ops, allocs) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_000usize {
            black_box(validate_readdir_page(&packed_readdir));
            write_host_vfs_stat_json_into(
                "vol0", true, 4096, false, 0o100644, 1700000000, &mut out,
            );
            write_host_vfs_statfs_json_into("vol0", true, 500_000, 200_000, &mut out);
            write_storage_eject_json_into(Some("busy \"disk\""), "{}", &mut out);
            write_vfs_grant_path_into(i as u64, "file.txt", &mut out);
            write_vfs_service_path_into("vol0", "docs/notes.md", &mut out);

            write_iommu_status_json_into(&hdr, Ok(&amd), Ok(&vtd), &mut out);
            write_pci_bdf_error_into("PCI ", (1, 0, 0), " ready", &mut out);
            write_pci_bar_geometry_err_into((0, 4, 0), 0, 0xfeb0_0000, 0x10_0000, &mut out);

            black_box(format_adb_dest_stack(
                "shell:",
                "getprop ro.product.model",
                &mut stack,
            ));
            write_adb_devices_line_into(
                "2G0YC1Z",
                0x2833,
                0x5018,
                true,
                true,
                "device::quest",
                &mut out,
            );
            write_adb_logcat_cmd_into("-t 40", &mut out);
            write_adb_launch_cmd_into("org.cranvr/.Main", &mut out);

            write_uefi_boot_entries_report_into(0x0001, boot_entries.iter().copied(), &mut out);
            write_mca_header_into(24, "AMD SMCA", 0x118, 0, &mut out);
            push_mca_bank_line(
                McaBankSample {
                    bank: 1,
                    status: (1u64 << 63) | (1u64 << 58) | 0x0134,
                    addr: 0x1000,
                    misc: 0,
                },
                &mut out,
            );
            push_mca_footer(1, 1, 0, &mut out);
            parse_smbios_tables_report_into(3, 5, &smbios, &mut out);

            let pu = parse_http_url("https://example.org:8443/a/b/index.html").unwrap();
            resolve_http_redirect_into(&pu, "next.html", &mut out);
            write_http_get_request_into(pu.path, pu.host, &mut out);
            decode_chunked_into(chunked_body, &mut byte_buf);
            write_wikipedia_article_url_into("Rust programming language", &mut out);
            write_github_repo_title_into("org/cranos", 500, &mut out);

            write_worker_started_json_into(i as u64, 65536, &mut out);
            write_worker_running_json_into(i as u64, 12, 450, 65536, &mut out);
            write_worker_cancelled_json_into(i as u64, true, 0, &mut out);

            ops += 27;
        }
        ops
    });

    assert_eq!(ops, 27_000);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state canary must perform zero heap allocations across 27,000 operations"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let entries = vec![
        VfsDirEntry {
            name: String::from("kernel.elf"),
            is_dir: false,
            size: 4_194_304,
        },
        VfsDirEntry {
            name: String::from("README.md"),
            is_dir: false,
            size: 12_288,
        },
        VfsDirEntry {
            name: String::from("crates"),
            is_dir: true,
            size: 0,
        },
        VfsDirEntry {
            name: String::from("scripts"),
            is_dir: true,
            size: 0,
        },
    ];
    let (packed_readdir, _) = pack_readdir_page(&entries, 0, 4096);
    let scopes = [IommuVtdScopeView {
        scope_type: 1,
        enum_id: 0,
        start_bus: 0,
        path: &[(0x01, 0), (0x00, 0)],
    }];
    let units = [IommuVtdUnitView {
        segment: 0,
        register_base: 0xfed9_0000,
        size_bytes: 4096,
        include_pci_all: true,
        ver_major: 1,
        ver_minor: 0,
        cap: 0x01c0_000c_4066_0462,
        ecap: 0x000f_0505,
        gsts: 0x8000_0000,
        ndoms: 65536,
        sagaw: 0x06,
        mgaw: 48,
        qi_sup: true,
        ir_sup: true,
        pt_sup: true,
        translation_enabled: true,
        scopes: &scopes,
    }];
    let vtd = IommuVtdView {
        dmar_len: 136,
        host_addr_width: 46,
        flags: 1,
        intr_remap: true,
        x2apic_opt_out: false,
        rmrr_count: 1,
        other_structures: 0,
        units: &units,
    };
    let gpu_funcs = [
        IommuGpuFuncView {
            bus: 1,
            dev: 0,
            func: 0,
            devid: 0x0100,
            vendor: 0x10de,
            device: 0x2684,
            flr_supported: true,
        },
        IommuGpuFuncView {
            bus: 1,
            dev: 0,
            func: 1,
            devid: 0x0101,
            vendor: 0x10de,
            device: 0x22ba,
            flr_supported: false,
        },
    ];
    let amd = IommuAmdViView {
        ivrs_len: 208,
        ivhd_type: 0x11,
        devid: 2,
        cap_off: 0x40,
        mmio_base: 0xfc00_0000,
        va_bits: 64,
        pa_bits: 48,
        efr_supported: true,
        ctrl: 0x20dd,
        status: 5,
        efr: 0x0002_2294_adae_f7ef,
        gpu_funcs: &gpu_funcs,
    };
    let hdr = IommuStatusHeaderView {
        busy: true,
        active_driver_bdf: Some((0, 4, 0)),
        quarantined: false,
        driver_msi_active_slots: 1,
        driver_msi_quarantined_slots: 0,
    };
    let probe = IommuDriverProbeView {
        ok: true,
        backend: "amd-vi",
        bdf: (0, 4, 0),
        pci_id: (0x1234, 0x11e8),
        bar0: 0xfeb0_0000,
        edu_id: 0x0100_00ed,
        liveness_ok: true,
        domid: 2,
        iova_base: 0x4000_0000,
        mapped_pa: 0x1234_5000,
        canary_pa: 0x1234_6000,
        dma_to_dev_ok: true,
        dma_from_dev_ok: true,
        mapped_dma_ok: true,
        evts_after_mapped: 0,
        oob_dma_idle: true,
        canary_intact: true,
        oob_fault_logged: true,
        window: IommuWindowProbeView::Outcome {
            read_ok: true,
            write_refused: true,
            closed: true,
            read_after_close_refused: true,
        },
        evt_count: 1,
        first_evt: Some([0x10, 0x2000_0100, 0xdead_beef, 0]),
        attach_wait_ok: true,
        detach_wait_ok: true,
        quiesce_ok: true,
        cmd_restored: false,
        ram_reusable: true,
        quarantined: false,
    };
    let smbios = build_sample_smbios();
    let chunked_body = b"10\r\n0123456789abcdef\r\n10\r\nfedcba9876543210\r\n0\r\n\r\n";

    fn run_abab<FA, FB>(name: &str, iters: usize, mut run_a: FA, mut run_b: FB)
    where
        FA: FnMut(usize) -> usize,
        FB: FnMut(usize) -> usize,
    {
        let mut a_us = [0u128; 2];
        let mut b_us = [0u128; 2];
        let mut a_alloc = (0usize, 0usize, 0usize);
        let mut b_alloc = (0usize, 0usize, 0usize);

        for round in 0..2 {
            let t0 = Instant::now();
            let (hash_a, alloc_a) = measure_allocs(|| run_a(iters));
            a_us[round] = t0.elapsed().as_micros();
            a_alloc = alloc_a;

            let t1 = Instant::now();
            let (hash_b, alloc_b) = measure_allocs(|| run_b(iters));
            b_us[round] = t1.elapsed().as_micros();
            b_alloc = alloc_b;

            assert_eq!(hash_a, hash_b, "parity checksum mismatch on {name}");
            assert_eq!(alloc_b, (0, 0, 0), "B leg must have 0 allocs on {name}");
        }

        let a_best = a_us[0].min(a_us[1]).max(1);
        let b_best = b_us[0].min(b_us[1]).max(1);
        let speedup = a_best as f64 / b_best as f64;
        println!(
            "ABAB {name:<36} | A={a_best:>7}us ({:>6} allocs, {:>10} B) | B={b_best:>7}us ({:>2} allocs, {:>2} B) | {speedup:>5.2}x",
            a_alloc.0 + a_alloc.1,
            a_alloc.2,
            b_alloc.0 + b_alloc.1,
            b_alloc.2,
        );
    }

    let mut out = String::with_capacity(4096);
    let mut byte_buf = Vec::with_capacity(256);

    // 1. Storage bridge & VFS-RO readdir validation + JSON/grant paths.
    run_abab(
        "storage_bridge_vfs_json_and_readdir",
        20_000,
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let valid = unpack_readdir_page(&packed_readdir).is_ok() as usize;
                let s1 = format!(
                    "{{\"ok\":true,\"vol\":\"vol0\",\"rw\":true,\"size\":4096,\"is_dir\":false,\"mode\":{},\"mtime\":1700000000}}",
                    0o100644u32
                );
                let s2 = format!(
                    "{{\"ok\":false,\"error\":{:?},\"storage_service\":{}}}\n",
                    "busy disk", "{}"
                );
                let g = format!("/grants/{}/{}", i, "document.pdf");
                acc = acc.wrapping_add(valid + s1.len() + s2.len() + g.len());
                black_box((s1, s2, g));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let valid = validate_readdir_page(&packed_readdir) as usize;
                write_host_vfs_stat_json_into(
                    "vol0", true, 4096, false, 0o100644, 1700000000, &mut out,
                );
                let l1 = out.len();
                write_storage_eject_json_into(Some("busy disk"), "{}", &mut out);
                let l2 = out.len();
                write_vfs_grant_path_into(i as u64, "document.pdf", &mut out);
                let l3 = out.len();
                acc = acc.wrapping_add(valid + l1 + l2 + l3);
                black_box(out.as_str());
            }
            acc
        },
    );

    // 2. IOMMU status + driver probe JSON streaming.
    run_abab(
        "iommu_status_and_driver_probe_json",
        5_000,
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let s = legacy_iommu_status_json(&hdr, Ok(&amd), Ok(&vtd));
                let p = legacy_iommu_driver_probe_json(&probe);
                acc = acc.wrapping_add(s.len() + p.len());
                black_box((s, p));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                write_iommu_status_json_into(&hdr, Ok(&amd), Ok(&vtd), &mut out);
                let l1 = out.len();
                write_iommu_driver_probe_json_into(&probe, &mut out);
                let l2 = out.len();
                acc = acc.wrapping_add(l1 + l2);
                black_box(out.as_str());
            }
            acc
        },
    );

    // 3. ADB transport framing & CLI formatting.
    let mut stack = [0u8; 255];
    run_abab(
        "adb_framing_cli_and_errors",
        25_000,
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let dest = format!("reboot:{}", "bootloader");
                let dev = format!(
                    "List of devices attached\n{}\t{}\tusb:{:04x}:{:04x} ncm={} {}",
                    "2G0YC1Z", "device", 0x2833u16, 0x5018u16, true, "device::quest"
                );
                let lc = format!("logcat -d {}", "-t 40");
                let ln = format!("am start -n {}", "org.cranvr/.Main");
                let p = format!(
                    "Pushed {} bytes: {} -> {}",
                    8192usize, "vol0:/a.apk", "/tmp/a.apk"
                );
                acc = acc.wrapping_add(dest.len() + dev.len() + lc.len() + ln.len() + p.len());
                black_box((dest, dev, lc, ln, p));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let dlen =
                    format_adb_dest_stack("reboot:", "bootloader", &mut stack).map_or(0, str::len);
                write_adb_devices_line_into(
                    "2G0YC1Z",
                    0x2833,
                    0x5018,
                    true,
                    true,
                    "device::quest",
                    &mut out,
                );
                let l1 = out.len();
                write_adb_logcat_cmd_into("-t 40", &mut out);
                let l2 = out.len();
                write_adb_launch_cmd_into("org.cranvr/.Main", &mut out);
                let l3 = out.len();
                write_adb_pushed_summary_into(8192, "vol0:/a.apk", "/tmp/a.apk", &mut out);
                let l4 = out.len();
                acc = acc.wrapping_add(dlen + l1 + l2 + l3 + l4);
                black_box(out.as_str());
            }
            acc
        },
    );

    // 4. Forensics SMBIOS + MCA + PCIe report streaming.
    run_abab(
        "forensics_smbios_and_mca_reports",
        10_000,
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let s = legacy_smbios_report(3, 5, &smbios);
                let mut m = String::with_capacity(256);
                let _ = writeln!(
                    m,
                    "CPU MCA Crash-Bank Forensics (24 banks, AMD SMCA, MCG_CAP={:#x}, MCG_STATUS={:#x}):",
                    0x118u64, 0u64
                );
                let _ = writeln!(m, "  All MCA banks clean (0 logged machine-check errors)");
                acc = acc.wrapping_add(s.len() + m.len());
                black_box((s, m));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                parse_smbios_tables_report_into(3, 5, &smbios, &mut out);
                let l1 = out.len();
                write_mca_header_into(24, "AMD SMCA", 0x118, 0, &mut out);
                push_mca_footer(0, 0, 0, &mut out);
                let l2 = out.len();
                acc = acc.wrapping_add(l1 + l2);
                black_box(out.as_str());
            }
            acc
        },
    );

    // 5. Web URL parsing, Wikipedia slug, HTTP GET, chunked decode & worker JSON.
    run_abab(
        "web_http_chunked_and_worker_json",
        15_000,
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let host = String::from("example.org");
                let path = String::from("/api/v1/items");
                let mut req = String::with_capacity(224 + path.len() + host.len());
                let _ = write!(
                    req,
                    "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: CranOS/0.17 (+https://github.com/samoylenkodmitry/cranos)\r\nAccept: text/html,application/json,text/plain;q=0.9,*/*;q=0.5\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
                    path, host
                );
                let dec = legacy_decode_chunked(chunked_body);
                let slug = legacy_url_encode(&"Rust programming language".replace(' ', "_"));
                let wiki = format!("https://en.wikipedia.org/wiki/{slug}");
                let wj = format!(
                    "{{\"ok\":true,\"id\":{i},\"running\":true,\"polls\":12,\"longest_us\":450,\"allocated_bytes\":65536}}\n"
                );
                acc = acc.wrapping_add(req.len() + dec.len() + wiki.len() + wj.len());
                black_box((req, dec, wiki, wj));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let pu = parse_http_url("https://example.org/api/v1/items").unwrap();
                write_http_get_request_into(pu.path, pu.host, &mut out);
                let l1 = out.len();
                decode_chunked_into(chunked_body, &mut byte_buf);
                let l2 = byte_buf.len();
                write_wikipedia_article_url_into("Rust programming language", &mut out);
                let l3 = out.len();
                write_worker_running_json_into(i as u64, 12, 450, 65536, &mut out);
                let l4 = out.len();
                acc = acc.wrapping_add(l1 + l2 + l3 + l4);
                black_box((out.as_str(), byte_buf.as_slice()));
            }
            acc
        },
    );
}
