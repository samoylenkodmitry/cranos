use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use cranos_runtime::hda_xhci_hotpath::format_usb_port_into;
use cranos_runtime::kernel_io_drivers_hotpath::{
    AhciPortReportView, AhciSmartSummary, Ax200CcmpCheck, Ax200RxMpduFlags, HdaSummaryView,
    HdaVisitedSet, IWL_TLV_HEADER_LEN, IWL_TLV_MAGIC, UsbPortDisplay, UsbSerialDeviceView,
    UsbSerialLeasePoolView, UsbSerialLeaseView, WifiProfileView, WifiScanView, WifiStatusView,
    XhciHidStatusView, copy_normalized_ax200_mpdu_into, decode_ata_identify_string_into,
    encap_eapol_to_80211_into, encap_eth_to_80211_into, expand_hda_conn_list_into,
    for_each_decap_80211_eth, for_each_iwl_tlv, format_fw_candidate_path_into,
    inspect_ax200_rx_mpdu, parse_ata_smart_sector, validate_iwl_tlv_header,
    write_ahci_smart_report_into, write_ahci_summary_line_into, write_fw_version_into,
    write_hda_summary_line_into, write_usb_serial_error_json_into,
    write_usb_serial_selftest_json_into, write_usb_serial_status_json_into,
    write_wifi_json_escaped, write_wifi_status_json_into, write_xhci_hid_status_line_into,
};
use cranos_runtime::net_irq::{IrqMode, NicIrqStats};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::usb_serial::{LineCoding, ModemLines, Parity, SerialSelftestReport, StopBits};
use cranos_runtime::wifi::frame::{
    ETH_TYPE_EAPOL, FC_FROM_DS, FC_ORDER, FC_PROTECTED, FC_RETRY, FC_SUBTYPE_BEACON,
    FC_SUBTYPE_QOS_DATA, FC_TO_DS, FC_TYPE_DATA, FC_TYPE_MGMT, LLC_SNAP_HDR,
    decap_80211_data_to_eth_frames, encap_eth_to_80211_data, encap_eth_to_80211_qos_data,
};

// ---------------------------------------------------------------------------
// Thread-isolated global allocation counter (zero interference across threads)
// ---------------------------------------------------------------------------

struct CountingAlloc;

static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|id| *id)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && current_tid() == active {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && current_tid() == active {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn alloc_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (usize, usize, T) {
    let _guard = alloc_lock().lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let out = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
        out,
    )
}

// ---------------------------------------------------------------------------
// Verbatim legacy baselines (for 100% byte-for-byte parity & ABAB benchmarks)
// ---------------------------------------------------------------------------

const NON_QOS_TID: u8 = 16;

fn legacy_wifi_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn legacy_fmt_mac(mac: [u8; 6]) -> String {
    format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    )
}

fn legacy_wifi_status_json(
    info: &WifiStatusView<'_>,
    scans: &[WifiScanView<'_>],
    profiles: &[WifiProfileView<'_>],
) -> String {
    let rx_irqs = if info.irq.mode == IrqMode::Msi {
        info.irq.wakes
    } else {
        0
    };
    let ssid_json = info.ssid.map_or_else(
        || String::from("null"),
        |s| format!("\"{}\"", legacy_wifi_json_escape(s)),
    );
    let bssid_json = info.bssid.map_or_else(
        || String::from("null"),
        |b| format!("\"{}\"", legacy_fmt_mac(b)),
    );
    let sec_json = info
        .security
        .map_or_else(|| String::from("null"), |s| format!("\"{s}\""));
    let err_json = info.last_error.map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", legacy_wifi_json_escape(e)),
    );

    let mut scan_arr = String::from("[");
    for (i, e) in scans.iter().enumerate() {
        if i > 0 {
            scan_arr.push(',');
        }
        scan_arr.push_str(&format!(
            "{{\"ssid\":\"{}\",\"bssid\":\"{}\",\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":\"{}\",\"joinable\":{}}}",
            legacy_wifi_json_escape(e.ssid),
            legacy_fmt_mac(e.bssid),
            e.channel,
            e.freq_mhz,
            e.rssi_dbm,
            e.security,
            e.joinable
        ));
    }
    scan_arr.push(']');

    let mut prof_arr = String::from("[");
    for (i, p) in profiles.iter().enumerate() {
        if i > 0 {
            prof_arr.push(',');
        }
        prof_arr.push_str(&format!(
            "{{\"ssid\":\"{}\",\"security\":\"{}\",\"auto_connect\":{}}}",
            legacy_wifi_json_escape(p.ssid),
            p.security,
            p.auto_connect
        ));
    }
    prof_arr.push(']');

    format!(
        "{{\"available\":{},\"airgap_blocked\":{},\"state\":\"{}\",\"data_port_open\":{},\"mac\":\"{}\",\"fw_version\":\"{}\",\"ssid\":{},\"bssid\":{},\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":{},\"link_mode\":\"{}\",\"channel_width_mhz\":{},\"link_speed_mbps\":{},\"retry_attempts\":{},\"last_error\":{},\"tx_packets\":{},\"rx_packets\":{},\"tx_errors\":{},\"rx_ccmp_errors\":{},\"rx_replays\":{},\"rx_duplicates\":{},\"rx_replays_ooo\":{},\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{},\"irq_races_caught\":{},\"scan_results\":{},\"saved_profiles\":{}}}",
        info.available,
        info.airgap_blocked,
        info.state,
        info.data_port_open,
        legacy_fmt_mac(info.mac),
        legacy_wifi_json_escape(info.fw_version),
        ssid_json,
        bssid_json,
        info.channel,
        info.freq_mhz,
        info.rssi_dbm,
        sec_json,
        info.link_mode,
        info.channel_width_mhz,
        info.link_speed_mbps,
        info.retry_attempts,
        err_json,
        info.tx_packets,
        info.rx_packets,
        info.tx_errors,
        info.rx_ccmp_errors,
        info.rx_replays,
        info.rx_duplicates,
        info.rx_replays_ooo,
        info.irq.mode.as_str(),
        info.irq.vector,
        rx_irqs,
        info.irq.arms,
        info.irq.wakes,
        info.irq.races_caught,
        scan_arr,
        prof_arr,
    )
}

#[derive(Debug, PartialEq, Eq)]
enum LegacyRxOutcome {
    Dropped,
    Mgmt(Vec<u8>),
    CcmpError,
    Data {
        ccmp: Option<(bool, u8, u8, u64, u16, bool)>,
        eth_frames: Vec<Vec<u8>>,
    },
}

fn legacy_handle_ax200_mpdu(raw_mpdu: &[u8], flags: Ax200RxMpduFlags) -> LegacyRxOutcome {
    if raw_mpdu.len() < 24 {
        return LegacyRxOutcome::Dropped;
    }
    let mut mpdu = raw_mpdu.to_vec();
    let fc = u16::from_le_bytes([mpdu[0], mpdu[1]]);
    let ftype = fc & 0x000C;
    let subtype = fc & 0x00F0;

    let hdr_len = match ftype {
        FC_TYPE_MGMT => 24usize,
        FC_TYPE_DATA => {
            let mut h = 24usize;
            if (fc & (FC_TO_DS | FC_FROM_DS)) == (FC_TO_DS | FC_FROM_DS) {
                h += 6;
            }
            if (subtype & FC_SUBTYPE_QOS_DATA) != 0 {
                h += 2;
                if (fc & FC_ORDER) != 0 {
                    h += 4;
                }
            }
            h
        }
        _ => return LegacyRxOutcome::Dropped,
    };
    if mpdu.len() < hdr_len {
        return LegacyRxOutcome::Dropped;
    }

    if flags.has_hw_pad {
        let pad_pos = hdr_len + if flags.sec_ccm_enc { 8 } else { 0 };
        if pad_pos + 2 > mpdu.len() {
            return LegacyRxOutcome::Dropped;
        }
        mpdu.drain(pad_pos..pad_pos + 2);
    }

    let is_qos = ftype == FC_TYPE_DATA && (subtype & FC_SUBTYPE_QOS_DATA) != 0;
    let qos_off = if (fc & (FC_TO_DS | FC_FROM_DS)) == (FC_TO_DS | FC_FROM_DS) {
        30
    } else {
        24
    };
    if flags.is_amsdu && is_qos && qos_off + 2 <= mpdu.len() {
        mpdu[qos_off] &= !0x80;
    }

    if ftype == FC_TYPE_MGMT {
        return LegacyRxOutcome::Mgmt(mpdu);
    }
    if (subtype & 0x0040) != 0 {
        return LegacyRxOutcome::Dropped;
    }

    let was_protected = (fc & FC_PROTECTED) != 0;
    let ccmp = if was_protected {
        if !flags.sec_ccm_enc || !flags.dec_and_mic_ok || mpdu.len() < hdr_len + 8 {
            return LegacyRxOutcome::CcmpError;
        }
        let iv = &mpdu[hdr_len..hdr_len + 8];
        if (iv[3] & 0x20) == 0 {
            return LegacyRxOutcome::CcmpError;
        }
        let is_mcast = (mpdu[4] & 1) != 0;
        let kid = (iv[3] >> 6) & 3;
        let tid = if is_qos && qos_off < mpdu.len() {
            mpdu[qos_off] & 0x0F
        } else {
            flags.non_qos_tid
        };
        let seq_num = u16::from_le_bytes([mpdu[22], mpdu[23]]) >> 4;
        let pn: u64 = u64::from(iv[0])
            | (u64::from(iv[1]) << 8)
            | (u64::from(iv[4]) << 16)
            | (u64::from(iv[5]) << 24)
            | (u64::from(iv[6]) << 32)
            | (u64::from(iv[7]) << 40);
        mpdu.drain(hdr_len..hdr_len + 8);
        mpdu[1] &= !0x40;
        Some((is_mcast, kid, tid, pn, seq_num, (fc & FC_RETRY) != 0))
    } else {
        None
    };

    let eth_frames = decap_80211_data_to_eth_frames(&mpdu);
    LegacyRxOutcome::Data { ccmp, eth_frames }
}

fn optimized_handle_ax200_mpdu(
    raw_mpdu: &[u8],
    flags: Ax200RxMpduFlags,
    scratch: &mut Vec<u8>,
) -> LegacyRxOutcome {
    let Some(plan) = inspect_ax200_rx_mpdu(raw_mpdu, flags) else {
        return LegacyRxOutcome::Dropped;
    };
    if plan.ftype == FC_TYPE_MGMT {
        let mut mpdu = Vec::new();
        copy_normalized_ax200_mpdu_into(raw_mpdu, plan, false, &mut mpdu);
        return LegacyRxOutcome::Mgmt(mpdu);
    }
    if plan.is_null_data {
        return LegacyRxOutcome::Dropped;
    }
    let ccmp = match plan.ccmp {
        Ax200CcmpCheck::Unprotected => None,
        Ax200CcmpCheck::Error => return LegacyRxOutcome::CcmpError,
        Ax200CcmpCheck::Valid(m) => Some((m.is_mcast, m.kid, m.tid, m.pn, m.seq_num, m.is_retry)),
    };
    copy_normalized_ax200_mpdu_into(raw_mpdu, plan, plan.was_protected, scratch);
    let mut eth_frames = Vec::new();
    for_each_decap_80211_eth(scratch, |da, sa, rest| {
        let mut eth = Vec::with_capacity(12 + rest.len());
        eth.extend_from_slice(&da);
        eth.extend_from_slice(&sa);
        eth.extend_from_slice(rest);
        eth_frames.push(eth);
    });
    LegacyRxOutcome::Data { ccmp, eth_frames }
}

fn legacy_ata_swap_string(words: &[u16]) -> String {
    let mut out = String::with_capacity(words.len() * 2);
    for &w in words {
        let hi = (w >> 8) as u8;
        let lo = (w & 0xFF) as u8;
        out.push(if (0x20..0x7F).contains(&hi) {
            hi as char
        } else {
            ' '
        });
        out.push(if (0x20..0x7F).contains(&lo) {
            lo as char
        } else {
            ' '
        });
    }
    let trimmed_end = out.trim_end().len();
    out.truncate(trimmed_end);
    let trimmed_start = out.len() - out.trim_start().len();
    if trimmed_start > 0 {
        out.drain(..trimmed_start);
    }
    out
}

fn legacy_ahci_smart_report(ports: &[AhciPortReportView<'_>]) -> String {
    if ports.is_empty() {
        return String::from("SATA AHCI: none\n");
    }
    let mut out = String::new();
    for p in ports {
        out.push_str(&format!(
            "sata{}: '{}' fw={} ({} GiB, {}, {:02x}:{:02x}.{} p{})",
            p.index,
            p.model,
            p.firmware,
            p.gib,
            if p.is_ssd { "SSD" } else { "HDD" },
            p.pci_loc.0,
            p.pci_loc.1,
            p.pci_loc.2,
            p.port_num
        ));
        if let Some(s) = p.smart {
            if let Some(tc) = s.temp_c {
                out.push_str(&format!(" temp={tc}C"));
            }
            if let Some(poh) = s.power_on_hours {
                out.push_str(&format!(" poh={poh}h"));
            }
            if let Some(w) = s.wear_val {
                out.push_str(&format!(" wear={w}"));
            }
            if s.reallocated > 0 || s.pending > 0 || s.uncorrectable > 0 {
                out.push_str(&format!(
                    " [WARN realloc={} pend={} uncorr={}]",
                    s.reallocated, s.pending, s.uncorrectable
                ));
            } else {
                out.push_str(" SMART=OK");
            }
        }
        out.push('\n');
    }
    out
}

fn legacy_ahci_summary_line(ports: &[AhciPortReportView<'_>]) -> String {
    if ports.is_empty() {
        return String::from("none");
    }
    let mut parts = Vec::new();
    for p in ports {
        let t = p
            .smart
            .and_then(|s| s.temp_c)
            .map(|c| format!(" {c}C"))
            .unwrap_or_default();
        parts.push(format!("sata{}('{}',{}GiB{})", p.index, p.model, p.gib, t));
    }
    format!("{} SATA drive(s): {}", ports.len(), parts.join(", "))
}

fn legacy_hda_summary_line(v: &HdaSummaryView<'_>) -> String {
    format!(
        "{:02x}:{:02x}.{} {:04x}:{:04x} codec={:#010x} pins={:?} dacs={:?} dma={} output={} restarts={} underruns={} dropped={}",
        v.pci_loc.0,
        v.pci_loc.1,
        v.pci_loc.2,
        v.vendor,
        v.device,
        v.codec_vendor,
        v.pin_nids,
        v.dac_nids,
        if v.dma_verified { "ok" } else { "init" },
        v.output_state,
        v.restarts,
        v.underruns,
        v.dropped_frames,
    )
}

fn legacy_hda_conn_expand(raw_nodes: &[u16], long_form: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let range_bit: u16 = if long_form { 0x8000 } else { 0x80 };
    let mask: u16 = if long_form { 0x7FFF } else { 0x7F };
    for &entry in raw_nodes {
        let node = (entry & mask) as u8;
        if (entry & range_bit) != 0
            && let Some(&prev) = out.last()
            && node > prev
        {
            for n in (prev + 1)..=node {
                out.push(n);
            }
        } else if node != 0 {
            out.push(node);
        }
    }
    out
}

fn legacy_xhci_hid_line(v: &XhciHidStatusView<'_>) -> String {
    let mut buf = [0u8; 24];
    let port_str = String::from(format_usb_port_into(v.port, v.route, &mut buf));
    format!(
        "  xhci {:02x}:{:02x}.{} port={} slot={} dci={} {} mps={} report_len={} events={} errors={} halted={}",
        v.pci_loc.0,
        v.pci_loc.1,
        v.pci_loc.2,
        port_str,
        v.slot_id,
        v.dci,
        v.kind,
        v.mps,
        v.report_len,
        v.events,
        v.errors,
        v.halted,
    )
}

fn legacy_usb_serial_status_json(
    pool: &UsbSerialLeasePoolView,
    devices: &[UsbSerialDeviceView<'_>],
    last_selftest: Option<&SerialSelftestReport>,
) -> String {
    // Emulates `serde_json::json!` DOM tree materialization (BTreeMap-sorted keys + format!).
    use std::collections::BTreeMap;

    fn selftest_map(r: &SerialSelftestReport) -> String {
        let mut m: BTreeMap<&str, String> = BTreeMap::new();
        m.insert("passed", format!("{}", r.passed));
        m.insert("cdc_acm_passed", format!("{}", r.cdc_acm_passed));
        m.insert("ftdi_passed", format!("{}", r.ftdi_passed));
        m.insert("cp210x_passed", format!("{}", r.cp210x_passed));
        m.insert("isolation_checks", format!("{}", r.isolation_checks));
        m.insert(
            "unauthorized_blocked",
            format!("{}", r.unauthorized_blocked),
        );
        m.insert("recovery_cycles", format!("{}", r.recovery_cycles));
        m.insert("leaked_grants", format!("{}", r.leaked_grants));
        m.insert("leaked_leases", format!("{}", r.leaked_leases));
        m.insert("leaked_buffer_bytes", format!("{}", r.leaked_buffer_bytes));
        let inner: Vec<String> = m.into_iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        format!("{{{}}}", inner.join(","))
    }

    let dev_objs: Vec<String> = devices
        .iter()
        .map(|d| {
            let mut lc: BTreeMap<&str, String> = BTreeMap::new();
            lc.insert("baud_rate", format!("{}", d.line_coding.baud_rate));
            lc.insert("data_bits", format!("{}", d.line_coding.data_bits));
            lc.insert("parity", format!("{}", d.line_coding.parity.code()));
            lc.insert("stop_bits", format!("{}", d.line_coding.stop_bits.code()));
            lc.insert("dtr", format!("{}", d.line_coding.modem.dtr));
            lc.insert("rts", format!("{}", d.line_coding.modem.rts));
            let lc_str = format!(
                "{{{}}}",
                lc.into_iter()
                    .map(|(k, v)| format!("\"{k}\":{v}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );

            let lease_str = match d.lease {
                Some(l) => {
                    let mut lm: BTreeMap<&str, String> = BTreeMap::new();
                    lm.insert("id", format!("{}", l.id));
                    lm.insert("capacity", format!("{}", l.capacity));
                    lm.insert("rx_len", format!("{}", l.rx_len));
                    lm.insert("tx_len", format!("{}", l.tx_len));
                    lm.insert("tx_bytes", format!("{}", l.tx_bytes));
                    lm.insert("rx_bytes", format!("{}", l.rx_bytes));
                    lm.insert("tx_backpressure", format!("{}", l.tx_backpressure));
                    lm.insert("rx_backpressure", format!("{}", l.rx_backpressure));
                    format!(
                        "{{{}}}",
                        lm.into_iter()
                            .map(|(k, v)| format!("\"{k}\":{v}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                }
                None => String::from("null"),
            };

            let mut dm: BTreeMap<&str, String> = BTreeMap::new();
            dm.insert("instance_id", format!("{}", d.instance_id));
            dm.insert("vendor_id", format!("{}", d.vendor_id));
            dm.insert("product_id", format!("{}", d.product_id));
            dm.insert("vid_hex", format!("\"{:04x}\"", d.vendor_id));
            dm.insert("pid_hex", format!("\"{:04x}\"", d.product_id));
            dm.insert("speed", format!("{}", d.speed));
            dm.insert("port_index", format!("{}", d.port_index));
            dm.insert("chipset", format!("\"{}\"", d.chipset));
            dm.insert("control_interface", format!("{}", d.control_interface));
            dm.insert("data_interface", format!("{}", d.data_interface));
            dm.insert(
                "device_interface_count",
                format!("{}", d.device_interface_count),
            );
            dm.insert("bulk_in_ep", format!("{}", d.bulk_in_ep));
            dm.insert("bulk_in_mps", format!("{}", d.bulk_in_mps));
            dm.insert("bulk_out_ep", format!("{}", d.bulk_out_ep));
            dm.insert("bulk_out_mps", format!("{}", d.bulk_out_mps));
            dm.insert("union_verified", format!("{}", d.union_verified));
            dm.insert("line_coding", lc_str);
            dm.insert("lease", lease_str);
            format!(
                "{{{}}}",
                dm.into_iter()
                    .map(|(k, v)| format!("\"{k}\":{v}"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();

    let mut pm: BTreeMap<&str, String> = BTreeMap::new();
    pm.insert("slots", format!("{}", pool.slots));
    pm.insert("max_slots", format!("{}", pool.max_slots));
    pm.insert(
        "ring_capacity_bytes",
        format!("{}", pool.ring_capacity_bytes),
    );
    pm.insert("active_leases", format!("{}", pool.active_leases));
    pm.insert(
        "active_buffer_bytes",
        format!("{}", pool.active_buffer_bytes),
    );
    pm.insert("total_opened", format!("{}", pool.total_opened));
    pm.insert("total_released", format!("{}", pool.total_released));
    pm.insert("total_revoked", format!("{}", pool.total_revoked));
    let pool_str = format!(
        "{{{}}}",
        pm.into_iter()
            .map(|(k, v)| format!("\"{k}\":{v}"))
            .collect::<Vec<_>>()
            .join(",")
    );

    let mut root: BTreeMap<&str, String> = BTreeMap::new();
    root.insert("ok", String::from("true"));
    root.insert("mediated_ring3_only", String::from("true"));
    root.insert(
        "supported_chipsets",
        String::from("[\"cdc_acm\",\"ftdi\",\"cp210x\"]"),
    );
    root.insert("lease_pool", pool_str);
    root.insert("devices", format!("[{}]", dev_objs.join(",")));
    root.insert(
        "last_selftest",
        last_selftest.map_or_else(|| String::from("null"), selftest_map),
    );
    let out = format!(
        "{{{}}}",
        root.into_iter()
            .map(|(k, v)| format!("\"{k}\":{v}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    format!("{out}\n")
}

// ---------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------

struct SampleFixtures {
    wifi_status: WifiStatusView<'static>,
    wifi_scans: Vec<WifiScanView<'static>>,
    wifi_profiles: Vec<WifiProfileView<'static>>,
    serial_pool: UsbSerialLeasePoolView,
    serial_devices: Vec<UsbSerialDeviceView<'static>>,
    serial_selftest: SerialSelftestReport,
    xhci_hids: Vec<XhciHidStatusView<'static>>,
    hda_summary: HdaSummaryView<'static>,
    ahci_ports: Vec<AhciPortReportView<'static>>,
    ahci_model_words: [u16; 20],
    smart_sector: [u8; 512],
    fw_tlv_blob: Vec<u8>,
    eth_frame: Vec<u8>,
    rx_protected_padded_qos: Vec<u8>,
    rx_amsdu_qos: Vec<u8>,
}

fn build_protected_padded_qos_rx(payload_len: usize) -> Vec<u8> {
    let fc: u16 = FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS | FC_PROTECTED | FC_RETRY;
    let mut mpdu = Vec::with_capacity(26 + 8 + 2 + 8 + payload_len);
    mpdu.extend_from_slice(&fc.to_le_bytes());
    mpdu.extend_from_slice(&0u16.to_le_bytes());
    mpdu.extend_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]); // DA (unicast)
    mpdu.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]); // BSSID
    mpdu.extend_from_slice(&[0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB]); // SA
    mpdu.extend_from_slice(&(0x123u16 << 4).to_le_bytes()); // seq = 0x123
    mpdu.extend_from_slice(&0x0005u16.to_le_bytes()); // QoS TID = 5
    // 8-byte CCMP IV (ExtIV=0x20, key_id=1 -> byte3 = 0x60)
    mpdu.extend_from_slice(&[0x11, 0x22, 0x00, 0x60, 0x33, 0x44, 0x55, 0x66]);
    // 2-byte HW alignment pad after CCMP IV
    mpdu.extend_from_slice(&[0xDE, 0xAD]);
    // LLC/SNAP + IPv4 ethertype + payload
    mpdu.extend_from_slice(&LLC_SNAP_HDR);
    mpdu.extend_from_slice(&0x0800u16.to_be_bytes());
    for i in 0..payload_len {
        mpdu.push((i.wrapping_mul(31) ^ 0x5A) as u8);
    }
    mpdu
}

fn build_amsdu_qos_rx() -> Vec<u8> {
    let fc: u16 = FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS;
    let mut mpdu = Vec::new();
    mpdu.extend_from_slice(&fc.to_le_bytes());
    mpdu.extend_from_slice(&0u16.to_le_bytes());
    mpdu.extend_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    mpdu.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    mpdu.extend_from_slice(&[0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB]);
    mpdu.extend_from_slice(&(0x45u16 << 4).to_le_bytes());
    mpdu.extend_from_slice(&0x0083u16.to_le_bytes()); // A-MSDU present bit (0x80) + TID 3
    for sub in 0..3u8 {
        let payload_len = 40 + usize::from(sub) * 17;
        let msdu_len = (8 + payload_len) as u16;
        mpdu.extend_from_slice(&[0x02, 0xAA, 0xBB, 0xCC, 0xDD, sub]);
        mpdu.extend_from_slice(&[0x02, 0x10, 0x20, 0x30, 0x40, sub]);
        mpdu.extend_from_slice(&msdu_len.to_be_bytes());
        mpdu.extend_from_slice(&LLC_SNAP_HDR);
        mpdu.extend_from_slice(&0x0800u16.to_be_bytes());
        for j in 0..payload_len {
            mpdu.push((j as u8).wrapping_add(sub * 13));
        }
        let sub_total = 14 + usize::from(msdu_len);
        let pad = ((sub_total + 3) & !3) - sub_total;
        mpdu.resize(mpdu.len() + pad, 0);
    }
    mpdu
}

fn build_sample_tlv_blob() -> Vec<u8> {
    let mut raw = vec![0u8; IWL_TLV_HEADER_LEN];
    raw[4..8].copy_from_slice(&IWL_TLV_MAGIC);
    let human = b"iwlwifi-cc-a0-77.0";
    raw[8..8 + human.len()].copy_from_slice(human);

    let mut push_tlv = |ty: u32, body: &[u8]| {
        raw.extend_from_slice(&ty.to_le_bytes());
        raw.extend_from_slice(&(body.len() as u32).to_le_bytes());
        raw.extend_from_slice(body);
        let pad = ((body.len() + 3) & !3) - body.len();
        raw.resize(raw.len() + pad, 0);
    };

    push_tlv(23, &0x0033_0105u32.to_le_bytes()); // PHY SKU
    let mut ver = [0u8; 12];
    ver[0..4].copy_from_slice(&77u32.to_le_bytes());
    ver[4..8].copy_from_slice(&0x01a2_b3c4u32.to_le_bytes());
    ver[8..12].copy_from_slice(&39u32.to_le_bytes());
    push_tlv(36, &ver); // FW_VERSION
    push_tlv(48, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]); // CMD_VERSIONS
    let mut sec = vec![0u8; 68];
    sec[0..4].copy_from_slice(&0x0000_1000u32.to_le_bytes());
    push_tlv(19, &sec); // LMAC
    push_tlv(19, &0xFFFF_CCCCu32.to_le_bytes()); // separator
    sec[0..4].copy_from_slice(&0x0080_0000u32.to_le_bytes());
    push_tlv(19, &sec); // UMAC
    push_tlv(19, &0xAAAA_BBBBu32.to_le_bytes()); // paging separator
    sec[0..4].copy_from_slice(&0x00C0_0000u32.to_le_bytes());
    push_tlv(19, &sec); // Paging
    raw
}

fn encode_ata_words<const N: usize>(raw: &[u8]) -> [u16; N] {
    let mut words = [0x2020u16; N];
    for (i, slot) in words.iter_mut().enumerate() {
        let hi = raw.get(i * 2).copied().unwrap_or(b' ');
        let lo = raw.get(i * 2 + 1).copied().unwrap_or(b' ');
        *slot = (u16::from(hi) << 8) | u16::from(lo);
    }
    words
}

fn build_fixtures() -> SampleFixtures {
    let wifi_status = WifiStatusView {
        available: true,
        airgap_blocked: false,
        state: "connected",
        data_port_open: true,
        mac: [0x24, 0x77, 0x03, 0xab, 0xcd, 0xef],
        fw_version: "77.01a2b3c4.39",
        ssid: Some("Lab \"5GHz\"\\Net\tA\r\n\x01"),
        bssid: Some([0xc0, 0xff, 0xee, 0x12, 0x34, 0x56]),
        channel: 149,
        freq_mhz: 5745,
        rssi_dbm: -48,
        security: Some("wpa2-psk"),
        link_mode: "vht",
        channel_width_mhz: 80,
        link_speed_mbps: 866,
        retry_attempts: 1,
        last_error: Some("transient \"deauth\"\\n\x07retry"),
        tx_packets: 123_456,
        rx_packets: 987_654,
        tx_errors: 2,
        rx_ccmp_errors: 0,
        rx_replays: 3,
        rx_duplicates: 1,
        rx_replays_ooo: 2,
        irq: NicIrqStats {
            mode: IrqMode::Msi,
            vector: 0x43,
            arms: 4100,
            wakes: 4092,
            races_caught: 1,
        },
    };

    let wifi_scans = vec![
        WifiScanView {
            ssid: "HomeFiber_5G",
            bssid: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60],
            channel: 36,
            freq_mhz: 5180,
            rssi_dbm: -41,
            security: "wpa2-psk",
            joinable: true,
        },
        WifiScanView {
            ssid: "Guest \"Cafe\"\\Wi-Fi\x00\x1f",
            bssid: [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01],
            channel: 6,
            freq_mhz: 2437,
            rssi_dbm: -63,
            security: "open",
            joinable: true,
        },
        WifiScanView {
            ssid: "CorpWPA3\tLine\r\nNext",
            bssid: [0xde, 0xad, 0xbe, 0xef, 0x00, 0x02],
            channel: 100,
            freq_mhz: 5500,
            rssi_dbm: -72,
            security: "wpa3-sae",
            joinable: false,
        },
        WifiScanView {
            ssid: "Studio_24G",
            bssid: [0x00, 0x11, 0x22, 0x33, 0x44, 0x55],
            channel: 11,
            freq_mhz: 2462,
            rssi_dbm: -55,
            security: "wpa2/wpa3",
            joinable: true,
        },
        WifiScanView {
            ssid: "BenchAP-5",
            bssid: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06],
            channel: 149,
            freq_mhz: 5745,
            rssi_dbm: -49,
            security: "wpa2-psk",
            joinable: true,
        },
        WifiScanView {
            ssid: "HiddenNet",
            bssid: [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54],
            channel: 1,
            freq_mhz: 2412,
            rssi_dbm: -80,
            security: "unsupported",
            joinable: false,
        },
    ];

    let wifi_profiles = vec![
        WifiProfileView {
            ssid: "HomeFiber_5G",
            security: "wpa2-psk",
            auto_connect: true,
        },
        WifiProfileView {
            ssid: "Lab \"5GHz\"\\Net\tA\r\n\x01",
            security: "wpa2-psk",
            auto_connect: true,
        },
        WifiProfileView {
            ssid: "Guest \"Cafe\"\\Wi-Fi",
            security: "open",
            auto_connect: false,
        },
    ];

    let serial_pool = UsbSerialLeasePoolView {
        slots: 8,
        max_slots: 16,
        ring_capacity_bytes: 16_384,
        active_leases: 2,
        active_buffer_bytes: 32_768,
        total_opened: 7,
        total_released: 4,
        total_revoked: 1,
    };

    let serial_devices = vec![
        UsbSerialDeviceView {
            instance_id: 42,
            vendor_id: 0x0403,
            product_id: 0x6001,
            speed: 3,
            port_index: 0,
            chipset: "ftdi",
            control_interface: 0,
            data_interface: 0,
            device_interface_count: 1,
            bulk_in_ep: 0x81,
            bulk_in_mps: 64,
            bulk_out_ep: 0x02,
            bulk_out_mps: 64,
            union_verified: false,
            line_coding: LineCoding {
                baud_rate: 115_200,
                data_bits: 8,
                parity: Parity::None,
                stop_bits: StopBits::One,
                modem: ModemLines {
                    dtr: true,
                    rts: false,
                },
            },
            lease: Some(UsbSerialLeaseView {
                id: 3,
                capacity: 16_384,
                rx_len: 128,
                tx_len: 64,
                tx_bytes: 98_304,
                rx_bytes: 204_800,
                tx_backpressure: 1,
                rx_backpressure: 0,
            }),
        },
        UsbSerialDeviceView {
            instance_id: 77,
            vendor_id: 0x10c4,
            product_id: 0x000a,
            speed: 4,
            port_index: 1,
            chipset: "cp210x",
            control_interface: 0,
            data_interface: 1,
            device_interface_count: 2,
            bulk_in_ep: 0x82,
            bulk_in_mps: 512,
            bulk_out_ep: 0x01,
            bulk_out_mps: 512,
            union_verified: true,
            line_coding: LineCoding {
                baud_rate: 921_600,
                data_bits: 8,
                parity: Parity::Even,
                stop_bits: StopBits::Two,
                modem: ModemLines {
                    dtr: true,
                    rts: true,
                },
            },
            lease: None,
        },
    ];

    let serial_selftest = SerialSelftestReport {
        passed: true,
        cdc_acm_passed: true,
        ftdi_passed: true,
        cp210x_passed: true,
        isolation_checks: 16,
        unauthorized_blocked: 12,
        recovery_cycles: 100,
        leaked_grants: 0,
        leaked_leases: 0,
        leaked_buffer_bytes: 0,
    };

    let xhci_hids = vec![
        XhciHidStatusView {
            pci_loc: (0x04, 0x00, 3),
            port: 2,
            route: 0x0000_0132,
            slot_id: 7,
            dci: 3,
            kind: "keyboard",
            mps: 8,
            report_len: 8,
            events: 54_321,
            errors: 0,
            halted: false,
        },
        XhciHidStatusView {
            pci_loc: (0x00, 0x14, 0),
            port: 1,
            route: 0,
            slot_id: 2,
            dci: 5,
            kind: "wheel_mouse",
            mps: 16,
            report_len: 5,
            events: 998_120,
            errors: 2,
            halted: true,
        },
    ];

    static PINS: [u8; 2] = [20, 33];
    static DACS: [u8; 2] = [2, 3];
    let hda_summary = HdaSummaryView {
        pci_loc: (0x06, 0x00, 6),
        vendor: 0x1022,
        device: 0x1487,
        codec_vendor: 0x10ec_0293,
        pin_nids: &PINS,
        dac_nids: &DACS,
        dma_verified: true,
        output_state: "playing",
        restarts: 1,
        underruns: 0,
        dropped_frames: 4,
    };

    let ahci_ports = vec![
        AhciPortReportView {
            index: 0,
            model: "Samsung SSD 870 EVO 2TB",
            firmware: "SVT02B6Q",
            gib: 1863,
            is_ssd: true,
            pci_loc: (0x02, 0x00, 0),
            port_num: 0,
            smart: Some(AhciSmartSummary {
                temp_c: Some(36),
                reallocated: 0,
                pending: 0,
                uncorrectable: 0,
                power_on_hours: Some(4120),
                wear_val: Some(98),
            }),
        },
        AhciPortReportView {
            index: 1,
            model: "WDC WD40EFAX-68JH4N1",
            firmware: "83.00A83",
            gib: 3726,
            is_ssd: false,
            pci_loc: (0x02, 0x00, 0),
            port_num: 4,
            smart: Some(AhciSmartSummary {
                temp_c: Some(42),
                reallocated: 2,
                pending: 1,
                uncorrectable: 0,
                power_on_hours: Some(12_888),
                wear_val: None,
            }),
        },
        AhciPortReportView {
            index: 2,
            model: "QEMU HARDDISK",
            firmware: "2.5+",
            gib: 64,
            is_ssd: false,
            pci_loc: (0x00, 0x1f, 2),
            port_num: 1,
            smart: None,
        },
    ];

    let ahci_model_words = encode_ata_words::<20>(b"  \x00Samsung SSD 870 EVO 2TB\x01   ");

    let mut smart_sector = [0u8; 512];
    let mut put_attr = |slot: usize, id: u8, val: u8, raw: u64| {
        let off = 2 + slot * 12;
        smart_sector[off] = id;
        smart_sector[off + 3] = val;
        let le = raw.to_le_bytes();
        smart_sector[off + 5..off + 11].copy_from_slice(&le[..6]);
    };
    put_attr(0, 0xBE, 60, 41); // airflow temp (should be overridden by 0xC2)
    put_attr(1, 0xC2, 64, 36); // main temp
    put_attr(2, 0x05, 100, 3);
    put_attr(3, 0xC5, 100, 1);
    put_attr(4, 0xC6, 100, 2);
    put_attr(5, 0x09, 99, 0x0001_0000_1234); // masked to low 32 bits -> 0x1234
    put_attr(6, 0xB1, 97, 15);

    let mut eth_frame = vec![0u8; 1514];
    eth_frame[0..6].copy_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);
    eth_frame[6..12].copy_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    eth_frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    for (i, b) in eth_frame[14..].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(17);
    }

    SampleFixtures {
        wifi_status,
        wifi_scans,
        wifi_profiles,
        serial_pool,
        serial_devices,
        serial_selftest,
        xhci_hids,
        hda_summary,
        ahci_ports,
        ahci_model_words,
        smart_sector,
        fw_tlv_blob: build_sample_tlv_blob(),
        eth_frame,
        rx_protected_padded_qos: build_protected_padded_qos_rx(1400),
        rx_amsdu_qos: build_amsdu_qos_rx(),
    }
}

// ---------------------------------------------------------------------------
// 1. 100% Byte-for-Byte Parity Tests across ALL 7 modules
// ---------------------------------------------------------------------------

#[test]
fn parity_ax200_tx_rx_codecs() {
    let fx = build_fixtures();
    let bssid = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
    let mut dst = [0u8; 2048];

    for protected in [false, true] {
        for &seq in &[0u16, 1, 777, 4095] {
            let legacy_data = encap_eth_to_80211_data(bssid, &fx.eth_frame, seq, protected)
                .expect("legacy data encap");
            let len = encap_eth_to_80211_into(bssid, &fx.eth_frame, seq, None, protected, &mut dst)
                .expect("opt data encap");
            assert_eq!(&dst[..len], legacy_data.as_slice());

            for tid in [0u8, 5, 15, 0xFF] {
                let legacy_qos =
                    encap_eth_to_80211_qos_data(bssid, &fx.eth_frame, seq, tid, protected)
                        .expect("legacy qos encap");
                let len = encap_eth_to_80211_into(
                    bssid,
                    &fx.eth_frame,
                    seq,
                    Some(tid),
                    protected,
                    &mut dst,
                )
                .expect("opt qos encap");
                assert_eq!(&dst[..len], legacy_qos.as_slice());
            }

            let eapol_payload = b"eapol-key-message-body-1234567890";
            let dst_mac = [0xde, 0xad, 0xbe, 0xef, 0x01, 0x02];
            let src_mac = [0x02, 0x43, 0x52, 0x4e, 0x03, 0x04];
            let mut eth = Vec::with_capacity(14 + eapol_payload.len());
            eth.extend_from_slice(&dst_mac);
            eth.extend_from_slice(&src_mac);
            eth.extend_from_slice(&ETH_TYPE_EAPOL.to_be_bytes());
            eth.extend_from_slice(eapol_payload);
            let legacy_eapol = encap_eth_to_80211_data(bssid, &eth, seq, protected).unwrap();
            let len = encap_eapol_to_80211_into(
                bssid,
                dst_mac,
                src_mac,
                eapol_payload,
                seq,
                protected,
                &mut dst,
            )
            .unwrap();
            assert_eq!(&dst[..len], legacy_eapol.as_slice());
        }
    }

    // RX parity across protected+padded QoS, A-MSDU, Beacon, Null Data, CCMP error variants
    let mut scratch = Vec::with_capacity(4096);
    let protected_flags = Ax200RxMpduFlags {
        has_hw_pad: true,
        sec_ccm_enc: true,
        dec_and_mic_ok: true,
        is_amsdu: false,
        non_qos_tid: NON_QOS_TID,
    };
    assert_eq!(
        optimized_handle_ax200_mpdu(&fx.rx_protected_padded_qos, protected_flags, &mut scratch),
        legacy_handle_ax200_mpdu(&fx.rx_protected_padded_qos, protected_flags),
    );

    let amsdu_flags = Ax200RxMpduFlags {
        has_hw_pad: false,
        sec_ccm_enc: false,
        dec_and_mic_ok: false,
        is_amsdu: false,
        non_qos_tid: NON_QOS_TID,
    };
    let amsdu_out = optimized_handle_ax200_mpdu(&fx.rx_amsdu_qos, amsdu_flags, &mut scratch);
    assert_eq!(
        amsdu_out,
        legacy_handle_ax200_mpdu(&fx.rx_amsdu_qos, amsdu_flags),
    );
    if let LegacyRxOutcome::Data { eth_frames, .. } = amsdu_out {
        assert_eq!(eth_frames.len(), 3);
    } else {
        panic!("expected 3 A-MSDU subframes");
    }

    // Beacon management frame with HW pad
    let mut beacon = vec![0u8; 64];
    beacon[0..2].copy_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    let mgmt_flags = Ax200RxMpduFlags {
        has_hw_pad: true,
        sec_ccm_enc: false,
        dec_and_mic_ok: false,
        is_amsdu: false,
        non_qos_tid: NON_QOS_TID,
    };
    assert_eq!(
        optimized_handle_ax200_mpdu(&beacon, mgmt_flags, &mut scratch),
        legacy_handle_ax200_mpdu(&beacon, mgmt_flags),
    );

    // Null Data frame (subtype 0x40)
    let mut null_data = vec![0u8; 32];
    null_data[0..2].copy_from_slice(&(FC_TYPE_DATA | 0x0040 | FC_FROM_DS).to_le_bytes());
    assert_eq!(
        optimized_handle_ax200_mpdu(&null_data, amsdu_flags, &mut scratch),
        LegacyRxOutcome::Dropped,
    );

    // CCMP missing ExtIV error
    let mut bad_extiv = fx.rx_protected_padded_qos.clone();
    bad_extiv[26 + 3] &= !0x20;
    assert_eq!(
        optimized_handle_ax200_mpdu(&bad_extiv, protected_flags, &mut scratch),
        LegacyRxOutcome::CcmpError,
    );
}

#[test]
fn parity_wifi_service_json_and_firmware() {
    let fx = build_fixtures();

    // Connected full status with scans and profiles
    let legacy = legacy_wifi_status_json(&fx.wifi_status, &fx.wifi_scans, &fx.wifi_profiles);
    let mut opt = String::new();
    write_wifi_status_json_into(
        &mut opt,
        &fx.wifi_status,
        fx.wifi_scans.iter().copied(),
        fx.wifi_profiles.iter().copied(),
    )
    .unwrap();
    assert_eq!(opt, legacy);

    // Unavailable / stopped / null fields / non-MSI IRQ
    let unavail = WifiStatusView {
        available: false,
        airgap_blocked: true,
        state: "unavailable",
        data_port_open: false,
        mac: [0; 6],
        fw_version: "",
        ssid: None,
        bssid: None,
        channel: 0,
        freq_mhz: 0,
        rssi_dbm: 0,
        security: None,
        link_mode: "legacy",
        channel_width_mhz: 20,
        link_speed_mbps: 0,
        retry_attempts: 0,
        last_error: None,
        tx_packets: 0,
        rx_packets: 0,
        tx_errors: 0,
        rx_ccmp_errors: 0,
        rx_replays: 0,
        rx_duplicates: 0,
        rx_replays_ooo: 0,
        irq: NicIrqStats::default(),
    };
    let legacy_u = legacy_wifi_status_json(&unavail, &[], &[]);
    opt.clear();
    write_wifi_status_json_into(&mut opt, &unavail, [], []).unwrap();
    assert_eq!(opt, legacy_u);

    // Candidate firmware path formatter
    let mut path_buf = [0u8; 128];
    for dir in ["/usr/lib/firmware/intel/iwlwifi", "/esp/EFI/cranos"] {
        for base in ["iwlwifi-cc-a0-77.ucode", "iwlwifi-cc-a0-50.ucode"] {
            for zst in [false, true] {
                let got = format_fw_candidate_path_into(dir, base, zst, &mut path_buf).unwrap();
                let expected = if zst {
                    format!("{dir}/{base}.zst")
                } else {
                    format!("{dir}/{base}")
                };
                assert_eq!(got, expected);
            }
        }
    }
    assert!(
        format_fw_candidate_path_into(&"a".repeat(120), "iwlwifi.ucode", true, &mut path_buf)
            .is_none()
    );

    // Firmware version + TLV header/iterator
    let mut ver = String::new();
    write_fw_version_into(&mut ver, 77, 0x000a_bc09, 39).unwrap();
    assert_eq!(ver, format!("{}.{:08x}.{}", 77, 0x000a_bc09u32, 39));

    let human = validate_iwl_tlv_header(&fx.fw_tlv_blob).unwrap();
    assert_eq!(human, b"iwlwifi-cc-a0-77.0");
    let mut types = Vec::new();
    for_each_iwl_tlv(&fx.fw_tlv_blob, |ty, _| types.push(ty)).unwrap();
    assert_eq!(types, vec![23, 36, 48, 19, 19, 19, 19, 19]);
}

#[test]
fn parity_usb_serial_xhci_hda_ahci() {
    let fx = build_fixtures();

    // USB Serial status JSON (with devices + selftest, and empty + None)
    let legacy_s = legacy_usb_serial_status_json(
        &fx.serial_pool,
        &fx.serial_devices,
        Some(&fx.serial_selftest),
    );
    let mut opt_s = String::new();
    write_usb_serial_status_json_into(
        &mut opt_s,
        &fx.serial_pool,
        fx.serial_devices.iter().copied(),
        Some(&fx.serial_selftest),
    )
    .unwrap();
    assert_eq!(opt_s, legacy_s);

    let legacy_empty = legacy_usb_serial_status_json(&fx.serial_pool, &[], None);
    opt_s.clear();
    write_usb_serial_status_json_into(&mut opt_s, &fx.serial_pool, [], None).unwrap();
    assert_eq!(opt_s, legacy_empty);

    // USB Serial selftest JSON + error JSON
    let mut selftest_out = String::new();
    write_usb_serial_selftest_json_into(&mut selftest_out, &fx.serial_selftest).unwrap();
    assert!(selftest_out.starts_with("{\"ok\":true,\"report\":{\"cdc_acm_passed\":true,"));
    assert!(selftest_out.ends_with("}}\n"));

    let mut err_out = String::new();
    let msg = "bad \"desc\"\\line\n\r\t\x01end";
    write_usb_serial_error_json_into(&mut err_out, msg);
    let mut esc = String::new();
    push_json_escape_loose(&mut esc, msg);
    assert_eq!(err_out, format!("{{\"ok\":false,\"error\":\"{esc}\"}}\n"));

    // xHCI HID status line + UsbPortDisplay
    for h in &fx.xhci_hids {
        let mut line = String::new();
        write_xhci_hid_status_line_into(&mut line, h).unwrap();
        assert_eq!(line, legacy_xhci_hid_line(h));
        let mut buf = [0u8; 24];
        assert_eq!(
            format!("{}", UsbPortDisplay::new(h.port, h.route)),
            format_usb_port_into(h.port, h.route, &mut buf)
        );
    }

    // HDA summary line + visited set + conn list expansion
    let mut hda_out = String::new();
    write_hda_summary_line_into(&mut hda_out, &fx.hda_summary).unwrap();
    assert_eq!(hda_out, legacy_hda_summary_line(&fx.hda_summary));

    let empty_hda = HdaSummaryView {
        pin_nids: &[],
        dac_nids: &[],
        codec_vendor: 0,
        dma_verified: false,
        ..fx.hda_summary
    };
    hda_out.clear();
    write_hda_summary_line_into(&mut hda_out, &empty_hda).unwrap();
    assert_eq!(hda_out, legacy_hda_summary_line(&empty_hda));

    let mut set = HdaVisitedSet::new();
    for nid in 0u8..=255 {
        assert!(!set.contains(nid));
        set.insert(nid);
        assert!(set.contains(nid));
    }
    for nid in (0u8..=255).step_by(3) {
        set.remove(nid);
        assert!(!set.contains(nid));
    }
    for nid in 0u8..=255 {
        assert_eq!(set.contains(nid), nid % 3 != 0);
    }

    let raw_short = [0x02u16, 0x85, 0x00, 0x10, 0x92, 0x81];
    let mut expanded = Vec::new();
    expand_hda_conn_list_into(&raw_short, false, &mut expanded);
    assert_eq!(expanded, legacy_hda_conn_expand(&raw_short, false));

    let raw_long = [0x000au16, 0x800e, 0x0000, 0x0020, 0x8023];
    expand_hda_conn_list_into(&raw_long, true, &mut expanded);
    assert_eq!(expanded, legacy_hda_conn_expand(&raw_long, true));

    // AHCI IDENTIFY + SMART parser + SMART report + summary line
    let mut model = String::new();
    decode_ata_identify_string_into(&fx.ahci_model_words, &mut model);
    assert_eq!(model, legacy_ata_swap_string(&fx.ahci_model_words));
    assert_eq!(model, "Samsung SSD 870 EVO 2TB");

    let smart = parse_ata_smart_sector(&fx.smart_sector).unwrap();
    assert_eq!(smart.temp_c, Some(36)); // 0xC2 wins over 0xBE
    assert_eq!(smart.reallocated, 3);
    assert_eq!(smart.pending, 1);
    assert_eq!(smart.uncorrectable, 2);
    assert_eq!(smart.power_on_hours, Some(0x1234));
    assert_eq!(smart.wear_val, Some(97));

    let mut report = String::new();
    write_ahci_smart_report_into(&mut report, fx.ahci_ports.iter().copied()).unwrap();
    assert_eq!(report, legacy_ahci_smart_report(&fx.ahci_ports));

    report.clear();
    write_ahci_smart_report_into(&mut report, []).unwrap();
    assert_eq!(report, legacy_ahci_smart_report(&[]));

    let mut summary = String::new();
    write_ahci_summary_line_into(
        &mut summary,
        fx.ahci_ports.len(),
        fx.ahci_ports.iter().copied(),
    )
    .unwrap();
    assert_eq!(summary, legacy_ahci_summary_line(&fx.ahci_ports));

    summary.clear();
    write_ahci_summary_line_into(&mut summary, 0, []).unwrap();
    assert_eq!(summary, legacy_ahci_summary_line(&[]));
}

// ---------------------------------------------------------------------------
// 2. 10,000-Cycle Steady-State (0, 0) Zero-Allocation Canary
// ---------------------------------------------------------------------------

#[test]
fn zero_alloc_canary_10k_cycles_all_seven_drivers() {
    let fx = build_fixtures();
    let bssid = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
    let dst_mac = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let src_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let eapol = b"eapol-4way-payload-bytes";
    let rx_flags = Ax200RxMpduFlags {
        has_hw_pad: true,
        sec_ccm_enc: true,
        dec_and_mic_ok: true,
        is_amsdu: false,
        non_qos_tid: NON_QOS_TID,
    };

    // Pre-allocated steady-state scratch buffers (allocated once outside the 10k loop)
    let mut tx_buf = [0u8; 2048];
    let mut mpdu_scratch = Vec::with_capacity(4096);
    let mut wifi_json_buf = String::with_capacity(4096);
    let mut fw_path_buf = [0u8; 128];
    let mut fw_ver_buf = String::with_capacity(64);
    let mut serial_json_buf = String::with_capacity(4096);
    let mut xhci_line_buf = String::with_capacity(256);
    let mut hda_line_buf = String::with_capacity(256);
    let mut hda_conn_buf = Vec::with_capacity(64);
    let mut ahci_str_buf = String::with_capacity(64);
    let mut ahci_out_buf = String::with_capacity(1024);
    let hda_raw_conn = [0x02u16, 0x85, 0x10, 0x92];

    // Warm up every buffer once so capacities are final.
    let _ = write_wifi_status_json_into(
        &mut wifi_json_buf,
        &fx.wifi_status,
        fx.wifi_scans.iter().copied(),
        fx.wifi_profiles.iter().copied(),
    );
    let _ = write_usb_serial_status_json_into(
        &mut serial_json_buf,
        &fx.serial_pool,
        fx.serial_devices.iter().copied(),
        Some(&fx.serial_selftest),
    );
    let _ = write_ahci_smart_report_into(&mut ahci_out_buf, fx.ahci_ports.iter().copied());
    copy_normalized_ax200_mpdu_into(
        &fx.rx_protected_padded_qos,
        inspect_ax200_rx_mpdu(&fx.rx_protected_padded_qos, rx_flags).unwrap(),
        true,
        &mut mpdu_scratch,
    );

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            // 1. AX200 TX + RX
            let n1 = encap_eth_to_80211_into(
                bssid,
                black_box(&fx.eth_frame),
                (i & 0x0FFF) as u16,
                Some(0),
                true,
                &mut tx_buf,
            )
            .unwrap();
            let n2 = encap_eapol_to_80211_into(
                bssid,
                dst_mac,
                src_mac,
                eapol,
                (i & 0x0FFF) as u16,
                true,
                &mut tx_buf,
            )
            .unwrap();
            let plan =
                inspect_ax200_rx_mpdu(black_box(&fx.rx_protected_padded_qos), rx_flags).unwrap();
            copy_normalized_ax200_mpdu_into(
                &fx.rx_protected_padded_qos,
                plan,
                true,
                &mut mpdu_scratch,
            );
            for_each_decap_80211_eth(&mpdu_scratch, |_, _, rest| {
                acc = acc.wrapping_add(rest.len());
            });
            acc = acc.wrapping_add(n1 + n2);

            // 2. Wi-Fi service JSON
            wifi_json_buf.clear();
            write_wifi_status_json_into(
                &mut wifi_json_buf,
                &fx.wifi_status,
                fx.wifi_scans.iter().copied(),
                fx.wifi_profiles.iter().copied(),
            )
            .unwrap();
            acc = acc.wrapping_add(wifi_json_buf.len());

            // 3. Wi-Fi firmware probe + TLV scan + version
            let p = format_fw_candidate_path_into(
                "/usr/lib/firmware/intel/iwlwifi",
                "iwlwifi-cc-a0-77.ucode",
                true,
                &mut fw_path_buf,
            )
            .unwrap();
            let _ = validate_iwl_tlv_header(&fx.fw_tlv_blob).unwrap();
            for_each_iwl_tlv(&fx.fw_tlv_blob, |_, body| {
                acc = acc.wrapping_add(body.len());
            })
            .unwrap();
            fw_ver_buf.clear();
            write_fw_version_into(&mut fw_ver_buf, 77, 0x01a2_b3c4, 39).unwrap();
            acc = acc.wrapping_add(p.len() + fw_ver_buf.len());

            // 4. USB serial JSON
            serial_json_buf.clear();
            write_usb_serial_status_json_into(
                &mut serial_json_buf,
                &fx.serial_pool,
                fx.serial_devices.iter().copied(),
                Some(&fx.serial_selftest),
            )
            .unwrap();
            acc = acc.wrapping_add(serial_json_buf.len());

            // 5. xHCI HID status line
            xhci_line_buf.clear();
            write_xhci_hid_status_line_into(&mut xhci_line_buf, &fx.xhci_hids[i & 1]).unwrap();
            acc = acc.wrapping_add(xhci_line_buf.len());

            // 6. HDA visited set + conn list + summary
            let mut visited = HdaVisitedSet::new();
            visited.insert((i & 0xFF) as u8);
            expand_hda_conn_list_into(&hda_raw_conn, false, &mut hda_conn_buf);
            hda_line_buf.clear();
            write_hda_summary_line_into(&mut hda_line_buf, &fx.hda_summary).unwrap();
            acc = acc.wrapping_add(
                usize::from(visited.contains((i & 0xFF) as u8))
                    + hda_conn_buf.len()
                    + hda_line_buf.len(),
            );

            // 7. AHCI IDENTIFY + SMART + report + summary
            decode_ata_identify_string_into(&fx.ahci_model_words, &mut ahci_str_buf);
            let s = parse_ata_smart_sector(&fx.smart_sector).unwrap();
            ahci_out_buf.clear();
            write_ahci_smart_report_into(&mut ahci_out_buf, fx.ahci_ports.iter().copied()).unwrap();
            acc = acc.wrapping_add(
                ahci_str_buf.len() + ahci_out_buf.len() + usize::from(s.temp_c.unwrap_or(0)),
            );
            ahci_out_buf.clear();
            write_ahci_summary_line_into(
                &mut ahci_out_buf,
                fx.ahci_ports.len(),
                fx.ahci_ports.iter().copied(),
            )
            .unwrap();
            acc = acc.wrapping_add(ahci_out_buf.len());
        }
        black_box(acc)
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state 10,000-cycle I/O drivers canary must allocate 0 bytes"
    );
}

// ---------------------------------------------------------------------------
// 3. 600+ Adversarial Malformed / Boundary Probes (0 Panics, Fail-Closed)
// ---------------------------------------------------------------------------

struct Xorshift64(u64);

impl Xorshift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next() & 0xFF) as u8;
        }
    }
}

#[test]
fn adversarial_610_malformed_probes_fail_closed_zero_panics() {
    let mut rng = Xorshift64(0xC0DE_2060_DEAD_BEEF);
    let mut probes = 0usize;

    // 160 adversarial AX200 RX MPDUs + TX short-buffer probes
    let mut scratch = Vec::with_capacity(512);
    for case in 0..160usize {
        let len = case % 129;
        let mut raw = vec![0u8; len];
        rng.fill(&mut raw);
        let flags = Ax200RxMpduFlags {
            has_hw_pad: (case & 1) != 0,
            sec_ccm_enc: (case & 2) != 0,
            dec_and_mic_ok: (case & 4) != 0,
            is_amsdu: (case & 8) != 0,
            non_qos_tid: NON_QOS_TID,
        };
        let opt = optimized_handle_ax200_mpdu(&raw, flags, &mut scratch);
        let leg = legacy_handle_ax200_mpdu(&raw, flags);
        assert_eq!(
            opt, leg,
            "AX200 RX parity mismatch on adversarial case {case}"
        );

        let mut tiny = [0u8; 31];
        assert!(
            encap_eth_to_80211_into([0; 6], &raw, case as u16, None, true, &mut tiny).is_none()
        );
        assert!(
            encap_eapol_to_80211_into([0; 6], [0; 6], [0; 6], &raw, case as u16, false, &mut tiny)
                .is_none()
        );
        probes += 1;
    }

    // 100 adversarial Intel TLV firmware blobs (truncated, bad magic, overflow lengths)
    for case in 0..100usize {
        let len = (case * 7) % 180;
        let mut raw = vec![0u8; len];
        rng.fill(&mut raw);
        if case % 3 == 0 && len >= IWL_TLV_HEADER_LEN {
            raw[0..4].fill(0);
            raw[4..8].copy_from_slice(&IWL_TLV_MAGIC);
            if case % 6 == 0 && len >= IWL_TLV_HEADER_LEN + 8 {
                // Inject u32::MAX tlv_len to verify saturating arithmetic fails closed
                raw[IWL_TLV_HEADER_LEN + 4..IWL_TLV_HEADER_LEN + 8]
                    .copy_from_slice(&u32::MAX.to_le_bytes());
            }
        }
        if validate_iwl_tlv_header(&raw).is_ok() {
            let _ = for_each_iwl_tlv(&raw, |_, _| {});
        }
        probes += 1;
    }

    // 100 adversarial Wi-Fi JSON & USB serial error strings (all control bytes & UTF-8)
    let mut out = String::new();
    for case in 0..100usize {
        let mut s = String::new();
        for j in 0..(case % 64) {
            let v = (rng.next() % 132) as u32;
            match v {
                0..=127 => s.push(char::from_u32(v).unwrap()),
                128 => s.push('"'),
                129 => s.push('\\'),
                130 => s.push('Я'),
                _ => s.push('🚀'),
            }
            if j % 9 == 0 {
                s.push('\r');
                s.push('\n');
            }
        }
        out.clear();
        write_wifi_json_escaped(&mut out, &s).unwrap();
        assert_eq!(out, legacy_wifi_json_escape(&s));

        out.clear();
        write_usb_serial_error_json_into(&mut out, &s);
        let mut esc = String::new();
        push_json_escape_loose(&mut esc, &s);
        assert_eq!(out, format!("{{\"ok\":false,\"error\":\"{esc}\"}}\n"));
        probes += 1;
    }

    // 100 adversarial HDA connection lists (short & long forms, boundary 0xFF/0x00 ranges)
    let mut hda_out = Vec::new();
    for case in 0..100usize {
        let count = case % 65;
        let mut raw = vec![0u16; count];
        for entry in &mut raw {
            *entry = (rng.next() & 0xFFFF) as u16;
        }
        let long_form = (case & 1) != 0;
        expand_hda_conn_list_into(&raw, long_form, &mut hda_out);
        assert_eq!(hda_out, legacy_hda_conn_expand(&raw, long_form));
        probes += 1;
    }

    // 100 adversarial AHCI IDENTIFY word arrays + truncated/full SMART sectors
    let mut ident_out = String::new();
    for case in 0..100usize {
        let wlen = case % 24;
        let mut words = vec![0u16; wlen];
        for w in &mut words {
            *w = (rng.next() & 0xFFFF) as u16;
        }
        decode_ata_identify_string_into(&words, &mut ident_out);
        assert_eq!(ident_out, legacy_ata_swap_string(&words));

        let slen = (case * 11) % 520;
        let mut sec = vec![0u8; slen];
        rng.fill(&mut sec);
        let parsed = parse_ata_smart_sector(&sec);
        assert_eq!(parsed.is_some(), slen >= 362);
        probes += 1;
    }

    // 60 adversarial xHCI port/route formatting cases
    let mut pbuf = [0u8; 24];
    for case in 0..60usize {
        let port = if case == 0 {
            0
        } else if case == 1 {
            u8::MAX
        } else {
            (rng.next() & 0xFF) as u8
        };
        let route = if case == 0 {
            0
        } else if case == 1 {
            u32::MAX
        } else {
            (rng.next() & 0xFFFF_FFFF) as u32
        };
        let mut disp = String::new();
        write!(&mut disp, "{}", UsbPortDisplay::new(port, route)).unwrap();
        assert_eq!(disp, format_usb_port_into(port, route, &mut pbuf));
        probes += 1;
    }

    assert!(probes >= 620, "expected >= 620 probes, ran {probes}");
}

// ---------------------------------------------------------------------------
// 4. Paired ABAB (--release) Benchmarks across ALL Hot-Path Groups
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut legacy: A, mut opt: B)
where
    A: FnMut() -> usize,
    B: FnMut() -> usize,
{
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    // Single warm-up pass before timing (eliminates cold page-fault skew on B1).
    let _ = black_box(legacy());
    let _ = black_box(opt());

    let (_, _, _) = (0usize, 0usize, 0usize);
    let (a_allocs, a_bytes, _) = measure_allocs(&mut legacy);
    let (b_allocs, b_bytes, _) = measure_allocs(&mut opt);

    let time_it = |f: &mut dyn FnMut() -> usize| -> (u128, usize) {
        let t0 = Instant::now();
        let mut sum = 0usize;
        for _ in 0..iters {
            sum = sum.wrapping_add(black_box(f()));
        }
        (t0.elapsed().as_nanos(), black_box(sum))
    };

    let (a1, s_a1) = time_it(&mut legacy);
    let (b1, s_b1) = time_it(&mut opt);
    let (a2, s_a2) = time_it(&mut legacy);
    let (b2, s_b2) = time_it(&mut opt);
    assert_eq!(s_a1, s_a2);
    assert_eq!(s_b1, s_b2);
    assert_eq!(s_a1, s_b1, "checksum mismatch in benchmark {name}");

    let a_avg = (a1 + a2) as f64 / 2.0;
    let b_avg = (b1 + b2) as f64 / 2.0;
    let speedup = a_avg / b_avg.max(1.0);
    println!(
        "ABAB [{name}] iters={iters}: A1={:.2}ms B1={:.2}ms A2={:.2}ms B2={:.2}ms | speedup={speedup:.2}x | allocs/op: {a_allocs} ({a_bytes}B) -> {b_allocs} ({b_bytes}B)",
        a1 as f64 / 1e6,
        b1 as f64 / 1e6,
        a2 as f64 / 1e6,
        b2 as f64 / 1e6,
    );
}

#[test]
fn abab_bench_kernel_io_drivers_hotpaths() {
    let fx = build_fixtures();
    let bssid = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
    let rx_flags = Ax200RxMpduFlags {
        has_hw_pad: true,
        sec_ccm_enc: true,
        dec_and_mic_ok: true,
        is_amsdu: false,
        non_qos_tid: NON_QOS_TID,
    };

    // 1. AX200 TX QoS encap + RX protected padded MPDU normalize/decap
    let mut tx_scratch = [0u8; 2048];
    let mut mpdu_scratch = Vec::with_capacity(4096);
    run_abab(
        "ax200_tx_rx_datapath",
        25_000,
        || {
            let tx =
                encap_eth_to_80211_qos_data(bssid, black_box(&fx.eth_frame), 7, 0, true).unwrap();
            let mut mpdu = black_box(&fx.rx_protected_padded_qos).to_vec();
            mpdu.drain(34..36);
            mpdu.drain(26..34);
            mpdu[1] &= !0x40;
            let eths = decap_80211_data_to_eth_frames(&mpdu);
            let mut total = tx.len();
            for e in &eths {
                total += e.len();
            }
            total
        },
        || {
            let tx_len = encap_eth_to_80211_into(
                bssid,
                black_box(&fx.eth_frame),
                7,
                Some(0),
                true,
                &mut tx_scratch,
            )
            .unwrap();
            let plan =
                inspect_ax200_rx_mpdu(black_box(&fx.rx_protected_padded_qos), rx_flags).unwrap();
            copy_normalized_ax200_mpdu_into(
                &fx.rx_protected_padded_qos,
                plan,
                true,
                &mut mpdu_scratch,
            );
            let mut total = tx_len;
            for_each_decap_80211_eth(&mpdu_scratch, |_, _, rest| {
                total += 12 + rest.len();
            });
            total
        },
    );

    // 2. Wi-Fi /api/wifi status JSON (6 scans + 3 profiles)
    let mut wifi_buf = String::with_capacity(2048);
    run_abab(
        "wifi_status_json",
        10_000,
        || {
            let s = legacy_wifi_status_json(
                black_box(&fx.wifi_status),
                black_box(&fx.wifi_scans),
                black_box(&fx.wifi_profiles),
            );
            black_box(s.len())
        },
        || {
            wifi_buf.clear();
            write_wifi_status_json_into(
                &mut wifi_buf,
                black_box(&fx.wifi_status),
                black_box(&fx.wifi_scans).iter().copied(),
                black_box(&fx.wifi_profiles).iter().copied(),
            )
            .unwrap();
            black_box(wifi_buf.len())
        },
    );

    // 3. USB serial /drivers/serial/status JSON (2 devices + lease + selftest)
    let mut serial_buf = String::with_capacity(2048);
    run_abab(
        "usb_serial_status_json",
        10_000,
        || {
            let s = legacy_usb_serial_status_json(
                black_box(&fx.serial_pool),
                black_box(&fx.serial_devices),
                Some(black_box(&fx.serial_selftest)),
            );
            black_box(s.len())
        },
        || {
            serial_buf.clear();
            write_usb_serial_status_json_into(
                &mut serial_buf,
                black_box(&fx.serial_pool),
                black_box(&fx.serial_devices).iter().copied(),
                Some(black_box(&fx.serial_selftest)),
            )
            .unwrap();
            black_box(serial_buf.len())
        },
    );

    // 4. Wi-Fi firmware path probe (28 candidate paths) + version
    let dirs = [
        "/usr/lib/firmware/intel/iwlwifi",
        "/usr/lib/firmware",
        "/lib/firmware/intel/iwlwifi",
        "/lib/firmware",
    ];
    let names = [
        "iwlwifi-cc-a0-77.ucode",
        "iwlwifi-cc-a0-74.ucode",
        "iwlwifi-cc-a0-73.ucode",
        "iwlwifi-cc-a0-72.ucode",
        "iwlwifi-cc-a0-66.ucode",
        "iwlwifi-cc-a0-59.ucode",
        "iwlwifi-cc-a0-50.ucode",
    ];
    let mut fw_path_buf = [0u8; 128];
    run_abab(
        "wifi_firmware_probe_paths",
        10_000,
        || {
            let mut sum = 0usize;
            for base in black_box(&names) {
                for dir in black_box(&dirs) {
                    let p1 = format!("{dir}/{base}.zst");
                    let p2 = format!("{dir}/{base}");
                    sum += p1.len() + p2.len();
                }
            }
            sum
        },
        || {
            let mut sum = 0usize;
            for base in black_box(&names) {
                for dir in black_box(&dirs) {
                    let p1 =
                        format_fw_candidate_path_into(dir, base, true, &mut fw_path_buf).unwrap();
                    sum += p1.len();
                    let p2 =
                        format_fw_candidate_path_into(dir, base, false, &mut fw_path_buf).unwrap();
                    sum += p2.len();
                }
            }
            sum
        },
    );

    // 5. xHCI HID status + HDA summary & conn list
    let mut line_buf = String::with_capacity(256);
    let mut hda_conn_buf = Vec::with_capacity(64);
    let raw_conn = [0x02u16, 0x85, 0x00, 0x10, 0x92, 0x1a];
    run_abab(
        "xhci_hid_and_hda_status",
        25_000,
        || {
            let l1 = legacy_xhci_hid_line(black_box(&fx.xhci_hids[0]));
            let l2 = legacy_hda_summary_line(black_box(&fx.hda_summary));
            let c = legacy_hda_conn_expand(black_box(&raw_conn), false);
            l1.len() + l2.len() + c.len()
        },
        || {
            line_buf.clear();
            write_xhci_hid_status_line_into(&mut line_buf, black_box(&fx.xhci_hids[0])).unwrap();
            let a = line_buf.len();
            line_buf.clear();
            write_hda_summary_line_into(&mut line_buf, black_box(&fx.hda_summary)).unwrap();
            let b = line_buf.len();
            expand_hda_conn_list_into(black_box(&raw_conn), false, &mut hda_conn_buf);
            a + b + hda_conn_buf.len()
        },
    );

    // 6. AHCI IDENTIFY decode + SMART report + summary line
    let mut ident_buf = String::with_capacity(64);
    let mut ahci_buf = String::with_capacity(512);
    run_abab(
        "ahci_identify_smart_summary",
        20_000,
        || {
            let m = legacy_ata_swap_string(black_box(&fx.ahci_model_words));
            let r = legacy_ahci_smart_report(black_box(&fx.ahci_ports));
            let s = legacy_ahci_summary_line(black_box(&fx.ahci_ports));
            m.len() + r.len() + s.len()
        },
        || {
            decode_ata_identify_string_into(black_box(&fx.ahci_model_words), &mut ident_buf);
            ahci_buf.clear();
            write_ahci_smart_report_into(&mut ahci_buf, black_box(&fx.ahci_ports).iter().copied())
                .unwrap();
            let rlen = ahci_buf.len();
            ahci_buf.clear();
            write_ahci_summary_line_into(
                &mut ahci_buf,
                fx.ahci_ports.len(),
                black_box(&fx.ahci_ports).iter().copied(),
            )
            .unwrap();
            ident_buf.len() + rlen + ahci_buf.len()
        },
    );
}
