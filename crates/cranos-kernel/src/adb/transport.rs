use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    adb_next_stream_id, remaining_timeout_ms, write_adb_banner_lossy_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_adb_auth_wait_err_into, write_adb_cnxn_recv_err_into, write_adb_cnxn_timeout_err_into,
    write_adb_read_timeout_err_into, write_adb_unexpected_cmd_err_into,
    write_storage_text_parts_into,
};
use cranos_runtime::usb_adb::{
    A_AUTH, A_CLSE, A_CNXN, A_OKAY, A_OPEN, A_WRTE, ADB_AUTH_RSAPUBLICKEY, ADB_AUTH_SIGNATURE,
    ADB_AUTH_TOKEN, ADB_HEADER_BYTES, ADB_MAX_DATA, ADB_VERSION, AdbHeader, adb_checksum,
    build_auth_digest_info, needs_usb_zlp,
};
use rsa::Pkcs1v15Sign;

use super::keys::ensure_key_loaded;
use super::state::{AdbState, AttachedId, record_last_error};

fn read_exact_into(dst: &mut [u8], timeout_ms: u64) -> Result<(), String> {
    let len = dst.len();
    let mut got = 0usize;
    let mut zero_packets = 0u8;
    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    while got < len {
        let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
            let mut msg = String::new();
            write_adb_read_timeout_err_into(got, len, &mut msg);
            return Err(msg);
        };
        let n = crate::xhci::adb_read(&mut dst[got..], rem_ms)?;
        if n == 0 {
            // Android adbd / FunctionFS may emit a trailing USB ZLP after a payload
            // whose length is an exact multiple of the Bulk IN MPS (512/1024 B).
            zero_packets = zero_packets.saturating_add(1);
            if zero_packets > 8 {
                return Err(String::from("USB ADB repeated zero-length packets"));
            }
            continue;
        }
        zero_packets = 0;
        got += n;
    }
    Ok(())
}

pub(super) fn send_pkt(
    command: u32,
    arg0: u32,
    arg1: u32,
    payload: &[u8],
    out_mps: u16,
    timeout_ms: u64,
) -> Result<(), String> {
    let hdr = AdbHeader::for_payload(command, arg0, arg1, payload);
    crate::xhci::adb_write(&hdr.encode(), false, timeout_ms)?;
    if !payload.is_empty() {
        let zlp = needs_usb_zlp(payload.len(), out_mps);
        crate::xhci::adb_write(payload, zlp, timeout_ms)?;
    }
    Ok(())
}

pub(super) fn recv_pkt_into(
    data_buf: &mut Vec<u8>,
    max_data: u32,
    timeout_ms: u64,
) -> Result<AdbHeader, String> {
    let mut raw_hdr = [0u8; ADB_HEADER_BYTES];
    read_exact_into(&mut raw_hdr, timeout_ms)?;
    let hdr = AdbHeader::decode(&raw_hdr, max_data).map_err(String::from)?;
    if hdr.data_length > 0 {
        data_buf.resize(hdr.data_length as usize, 0);
        read_exact_into(data_buf, timeout_ms)?;
        if hdr.data_check != 0 && adb_checksum(data_buf) != hdr.data_check {
            return Err(String::from("ADB payload checksum mismatch"));
        }
    } else {
        data_buf.clear();
    }
    Ok(hdr)
}

pub(super) fn ensure_connected_locked(st: &mut AdbState, timeout_ms: u64) -> Result<u16, String> {
    let info = crate::xhci::adb_info().ok_or_else(|| String::from("no USB ADB device attached"))?;
    if st.connected_to.as_ref().is_some_and(|cur| {
        cur.port == info.port
            && cur.route == info.route
            && cur.vendor == info.vendor
            && cur.product == info.product
            && cur.serial == info.serial
    }) {
        return Ok(info.out_mps);
    }
    let cur_id = AttachedId {
        port: info.port,
        route: info.route,
        vendor: info.vendor,
        product: info.product,
        serial: info.serial,
    };

    ensure_key_loaded(st);

    st.connected_to = None;
    st.banner.clear();
    st.next_local_id = 1;
    st.last_error.clear();

    // Flush any stale Bulk IN packets left by an earlier timed-out handshake or session.
    crate::xhci::adb_drain_rx(25);

    send_pkt(
        A_CNXN,
        ADB_VERSION,
        ADB_MAX_DATA,
        b"host::cranos\0",
        info.out_mps,
        3_000,
    )?;

    let mut sig_idx = 0usize;
    let mut sent_pub = false;
    let mut tokens_seen = 0u32;
    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    loop {
        let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
            let mut msg = String::with_capacity(72);
            if sent_pub {
                msg.push_str("awaiting USB debugging authorization tap on device");
            } else {
                write_adb_cnxn_timeout_err_into(tokens_seen, sig_idx, &mut msg);
            }
            return record_last_error(st, msg);
        };
        let hdr = match recv_pkt_into(&mut st.rx_scratch, ADB_MAX_DATA, rem_ms) {
            Ok(v) => v,
            Err(err) => {
                let mut msg = String::with_capacity(96 + err.len());
                if sent_pub && err.contains("timed out") {
                    let src = st.keys.first().map_or("", |k| k.source.as_str());
                    write_adb_auth_wait_err_into(src, sig_idx, &mut msg);
                } else {
                    write_adb_cnxn_recv_err_into(&err, tokens_seen, sig_idx, sent_pub, &mut msg);
                }
                crate::kprintln!("[adb] CNXN failed: {}", msg);
                return record_last_error(st, msg);
            }
        };
        match hdr.command {
            A_CNXN => {
                st.max_data = hdr.arg1.clamp(4096, ADB_MAX_DATA);
                write_adb_banner_lossy_into(&st.rx_scratch, &mut st.banner);
                if sig_idx > 0 && sig_idx <= st.keys.len() {
                    st.active_key_idx = sig_idx - 1;
                } else {
                    st.active_key_idx = 0;
                }
                st.connected_to = Some(cur_id);
                st.last_error.clear();
                let used = st
                    .keys
                    .get(st.active_key_idx)
                    .map_or("none", |k| k.source.as_str());
                crate::kprintln!(
                    "[adb] Connected (key={} max_data={}): {}",
                    used,
                    st.max_data,
                    st.banner
                );
                return Ok(info.out_mps);
            }
            A_AUTH if hdr.arg0 == ADB_AUTH_TOKEN => {
                tokens_seen = tokens_seen.saturating_add(1);
                if st.keys.is_empty() {
                    let msg = String::from(
                        "no ADB RSA key found (/EFI/cranos/adbkey or host ~/.android/adbkey)",
                    );
                    return record_last_error(st, msg);
                }
                if sig_idx < st.keys.len() {
                    let key = &st.keys[sig_idx];
                    let di = build_auth_digest_info(&st.rx_scratch).map_err(String::from)?;
                    let sig = key
                        .private
                        .sign(Pkcs1v15Sign::new_unprefixed(), &di)
                        .map_err(|_| String::from("ADB RSA signature failed"))?;
                    crate::kprintln!(
                        "[adb] AUTH token #{} -> signing with key[{}/{}] ({})",
                        tokens_seen,
                        sig_idx + 1,
                        st.keys.len(),
                        key.source
                    );
                    send_pkt(A_AUTH, ADB_AUTH_SIGNATURE, 0, &sig, info.out_mps, 3_000)?;
                    sig_idx += 1;
                } else if !sent_pub {
                    let key = &st.keys[0];
                    crate::kprintln!(
                        "[adb] All {} key sig(s) rejected; sending RSAPUBLICKEY ({})",
                        st.keys.len(),
                        key.source
                    );
                    send_pkt(
                        A_AUTH,
                        ADB_AUTH_RSAPUBLICKEY,
                        0,
                        &key.pubkey_wire,
                        info.out_mps,
                        3_000,
                    )?;
                    sent_pub = true;
                } else {
                    let msg = String::from("ADB device rejected RSA authentication");
                    return record_last_error(st, msg);
                }
            }
            // Drain stray packets from a prior session before CNXN completes.
            A_CLSE | A_OKAY | A_WRTE => {}
            other => {
                let mut msg = String::with_capacity(52);
                write_adb_unexpected_cmd_err_into(other, &mut msg);
                return record_last_error(st, msg);
            }
        }
    }
}

pub(super) fn open_stream_locked(
    st: &mut AdbState,
    dest: &str,
    out_mps: u16,
    timeout_ms: u64,
) -> Result<(u32, u32), String> {
    let local_id = st.next_local_id;
    st.next_local_id = adb_next_stream_id(st.next_local_id);
    let raw = dest.as_bytes();
    if raw.len() < 256 {
        let mut stack_payload = [0u8; 256];
        stack_payload[..raw.len()].copy_from_slice(raw);
        stack_payload[raw.len()] = 0;
        send_pkt(
            A_OPEN,
            local_id,
            0,
            &stack_payload[..raw.len() + 1],
            out_mps,
            3_000,
        )?;
    } else {
        st.sync_pkt_buf.clear();
        st.sync_pkt_buf.reserve(raw.len() + 1);
        st.sync_pkt_buf.extend_from_slice(raw);
        st.sync_pkt_buf.push(0);
        let send_res = send_pkt(A_OPEN, local_id, 0, &st.sync_pkt_buf, out_mps, 3_000);
        st.sync_pkt_buf.clear();
        send_res?;
    }

    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    loop {
        let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
            let mut msg = String::with_capacity(24 + dest.len());
            write_storage_text_parts_into("ADB OPEN '", dest, "' timed out", &mut msg);
            return Err(msg);
        };
        let max_data = st.max_data;
        let hdr = recv_pkt_into(&mut st.rx_scratch, max_data, rem_ms)?;
        match hdr.command {
            A_OKAY if hdr.arg1 == local_id => return Ok((local_id, hdr.arg0)),
            A_CLSE if hdr.arg1 == local_id => {
                let mut msg = String::with_capacity(32 + dest.len());
                write_storage_text_parts_into("ADB device refused stream '", dest, "'", &mut msg);
                return Err(msg);
            }
            A_WRTE if hdr.arg1 != local_id => {
                let _ = send_pkt(A_CLSE, hdr.arg1, hdr.arg0, &[], out_mps, 1_000);
            }
            _ => {}
        }
    }
}
