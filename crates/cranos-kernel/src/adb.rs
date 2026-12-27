//! Native bare-metal USB Android Debug Bridge (ADB) client over xHCI Bulk IN/OUT.
//!
//! Works directly on any USB-connected Android/Horizon OS device (such as Meta Quest 3
//! in both standalone `2833:5013` and composite NCM+ADB `2833:5018` modes) without
//! needing Linux or a host `adb` server.

use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    AdbSyncStatusBuf, adb_next_stream_id, adb_rsa_pub_exponent_le, adb_sync_chunk_cap,
    remaining_timeout_ms, utf8_vec_to_string_lossy, write_adb_banner_lossy_into,
};
use cranos_runtime::kernel_aux_hotpath::{
    AdbStatusView, encode_sync_data_into, encode_sync_send_into, write_adb_status_json_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    format_adb_dest_stack, write_adb_auth_wait_err_into, write_adb_cnxn_recv_err_into,
    write_adb_cnxn_timeout_err_into, write_adb_devices_line_into, write_adb_ext4_vol_path_into,
    write_adb_home_key_path_into, write_adb_launch_cmd_into, write_adb_logcat_cmd_into,
    write_adb_pushed_summary_into, write_adb_read_timeout_err_into,
    write_adb_unexpected_cmd_err_into, write_adb_uploaded_summary_into,
    write_storage_text_parts_into,
};
use cranos_runtime::usb_adb::{
    A_AUTH, A_CLSE, A_CNXN, A_OKAY, A_OPEN, A_WRTE, ADB_AUTH_RSAPUBLICKEY, ADB_AUTH_SIGNATURE,
    ADB_AUTH_TOKEN, ADB_HEADER_BYTES, ADB_MAX_DATA, ADB_VERSION, AdbHeader, SYNC_DATA_MAX,
    adb_checksum, build_auth_digest_info, decode_pem_der, encode_android_rsa_pubkey,
    encode_sync_done, encode_sync_quit, needs_usb_zlp, parse_sync_status,
};
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs8::DecodePrivateKey;
use rsa::traits::PublicKeyParts;
use rsa::{Pkcs1v15Sign, RsaPrivateKey};

const MAX_SHELL_OUTPUT: usize = 512 * 1024;
const MAX_PUSH_FILE_BYTES: usize = 128 * 1024 * 1024;
const MAX_KEY_BYTES: usize = 32 * 1024;

struct AdbKeyMaterial {
    private: RsaPrivateKey,
    pubkey_wire: Vec<u8>,
    source: String,
}

#[derive(Clone, PartialEq, Eq)]
struct AttachedId {
    port: u8,
    route: u32,
    vendor: u16,
    product: u16,
    serial: String,
}

struct AdbState {
    keys: Vec<AdbKeyMaterial>,
    active_key_idx: usize,
    key_searched: bool,
    connected_to: Option<AttachedId>,
    banner: String,
    max_data: u32,
    next_local_id: u32,
    last_error: String,
    rx_scratch: Vec<u8>,
    sync_pkt_buf: Vec<u8>,
}

impl AdbState {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            active_key_idx: 0,
            key_searched: false,
            connected_to: None,
            banner: String::new(),
            max_data: 4096,
            next_local_id: 1,
            last_error: String::new(),
            rx_scratch: Vec::new(),
            sync_pkt_buf: Vec::new(),
        }
    }
}

static STATE: Mutex<AdbState> = Mutex::new(AdbState::new());

/// Called by xHCI hot-plug teardown whenever the USB ADB device detaches or re-enumerates.
pub fn on_usb_detached() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.connected_to = None;
    st.banner.clear();
    st.max_data = 4096;
    st.rx_scratch = Vec::new();
    st.sync_pkt_buf = Vec::new();
}

fn parse_key_pair(
    priv_pem: &[u8],
    pub_bytes: Option<&[u8]>,
    source: String,
) -> Result<AdbKeyMaterial, String> {
    let (label, der) = decode_pem_der(priv_pem).map_err(String::from)?;
    let private = if label.contains("RSA PRIVATE KEY") {
        RsaPrivateKey::from_pkcs1_der(&der).map_err(|_| String::from("invalid PKCS#1 RSA key"))?
    } else {
        RsaPrivateKey::from_pkcs8_der(&der)
            .or_else(|_| RsaPrivateKey::from_pkcs1_der(&der))
            .map_err(|_| String::from("invalid PKCS#8/PKCS#1 RSA key"))?
    };
    let pubkey_wire = if let Some(raw_pub) = pub_bytes {
        let trimmed = core::str::from_utf8(raw_pub)
            .map_err(|_| String::from("adbkey.pub is not UTF-8"))?
            .trim();
        let mut out = Vec::with_capacity(trimmed.len() + 1);
        out.extend_from_slice(trimmed.as_bytes());
        out.push(0);
        out
    } else {
        let n_be = private.n().to_bytes_be();
        let e_le = private.e().to_bytes_le();
        let exp = adb_rsa_pub_exponent_le(&e_le);
        encode_android_rsa_pubkey(&n_be, exp, "cranos@baremetal").map_err(String::from)?
    };
    Ok(AdbKeyMaterial {
        private,
        pubkey_wire,
        source,
    })
}

fn try_load_ext4_key(path: &str, pub_path: &mut String) -> Option<AdbKeyMaterial> {
    let pem = crate::ext4::read_file_all(path, MAX_KEY_BYTES).ok()?;
    write_storage_text_parts_into(path, ".pub", "", pub_path);
    let pub_bytes = crate::ext4::read_file_all(pub_path, MAX_KEY_BYTES).ok();
    parse_key_pair(&pem, pub_bytes.as_deref(), String::from(path)).ok()
}

fn push_unique_key(keys: &mut Vec<AdbKeyMaterial>, mat: AdbKeyMaterial) {
    if !keys.iter().any(|k| k.pubkey_wire == mat.pubkey_wire) {
        keys.push(mat);
    }
}

fn ensure_key_loaded(st: &mut AdbState) {
    if !st.keys.is_empty() || st.key_searched {
        return;
    }
    st.key_searched = true;

    let mut path_buf = String::with_capacity(64);
    let mut pub_buf = String::with_capacity(68);

    // 1. Explicit persistent ESP keys (`/EFI/cranos/adbkey`, `/ADBKEY`).
    for esp_path in ["/EFI/cranos/adbkey", "/ADBKEY"] {
        if let Ok(pem) = crate::fat32::read_file(esp_path, MAX_KEY_BYTES) {
            write_storage_text_parts_into(esp_path, ".pub", "", &mut pub_buf);
            let pub_bytes = crate::fat32::read_file(&pub_buf, MAX_KEY_BYTES).ok();
            let mut src = String::with_capacity(4 + esp_path.len());
            write_storage_text_parts_into("esp:", esp_path, "", &mut src);
            if let Ok(mat) = parse_key_pair(&pem, pub_bytes.as_deref(), src) {
                push_unique_key(&mut st.keys, mat);
            }
        }
    }

    // 2. Host ext4 volumes: explicit `/cranos/adbkey`, then user homes (`/home/*/.android/adbkey`),
    //    and `/root/.android/adbkey` last so user-authorized workstation keys are always tried first.
    if let Some(mat) = try_load_ext4_key("/cranos/adbkey", &mut pub_buf) {
        push_unique_key(&mut st.keys, mat);
    }
    let vols = crate::ext4::volume_count();
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/cranos/adbkey", &mut path_buf);
        if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
            push_unique_key(&mut st.keys, mat);
        }
    }
    let mut home_dir = String::with_capacity(24);
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/home", &mut home_dir);
        if let Ok(entries) = crate::ext4::list_dir(&home_dir) {
            for e in entries {
                if e.is_dir && e.name != "." && e.name != ".." {
                    write_adb_home_key_path_into(vol_idx, &e.name, &mut path_buf);
                    if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
                        push_unique_key(&mut st.keys, mat);
                    }
                }
            }
        }
    }
    if let Some(mat) = try_load_ext4_key("/root/.android/adbkey", &mut pub_buf) {
        push_unique_key(&mut st.keys, mat);
    }
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/root/.android/adbkey", &mut path_buf);
        if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
            push_unique_key(&mut st.keys, mat);
        }
    }
    if !st.keys.is_empty() {
        crate::kprintln!(
            "[adb] Loaded {} RSA key(s); primary={}",
            st.keys.len(),
            st.keys[0].source
        );
    }
}

/// Installs an RSA private key (PEM) as the highest-priority key in memory for ADB authentication.
pub fn set_key_pem(priv_pem: &[u8], pub_bytes: Option<&[u8]>) -> Result<String, String> {
    const API_MEMORY_SOURCE: &str = "api:memory";
    let mat = parse_key_pair(priv_pem, pub_bytes, String::from(API_MEMORY_SOURCE))?;
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.keys.retain(|k| k.pubkey_wire != mat.pubkey_wire);
    st.keys.insert(0, mat);
    st.active_key_idx = 0;
    st.key_searched = true;
    st.connected_to = None;
    Ok(String::from(API_MEMORY_SOURCE))
}

#[inline]
fn record_last_error<T>(st: &mut AdbState, msg: String) -> Result<T, String> {
    st.last_error.clear();
    st.last_error.push_str(&msg);
    Err(msg)
}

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

fn send_pkt(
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

fn recv_pkt_into(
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

fn ensure_connected_locked(st: &mut AdbState, timeout_ms: u64) -> Result<u16, String> {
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

fn open_stream_locked(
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

/// Connects and authenticates with the attached USB ADB device.
pub fn connect(timeout_ms: u64) -> Result<String, String> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    ensure_connected_locked(&mut st, timeout_ms)?;
    Ok(st.banner.clone())
}

/// Executes one `adb shell <cmd>` service request on the attached USB ADB device.
pub fn shell(cmd: &str, timeout_ms: u64) -> Result<String, String> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let out_mps = ensure_connected_locked(&mut st, 8_000)?;
    let mut dest_buf = [0u8; 255];
    let (local_id, remote_id) =
        if let Some(dest) = format_adb_dest_stack("shell:", cmd, &mut dest_buf) {
            open_stream_locked(&mut st, dest, out_mps, 5_000)?
        } else {
            let mut dest = String::with_capacity(6 + cmd.len());
            write_storage_text_parts_into("shell:", cmd, "", &mut dest);
            open_stream_locked(&mut st, &dest, out_mps, 5_000)?
        };

    let mut out = Vec::with_capacity(1024);
    let max_data = st.max_data;
    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms.max(500) * 1_000_000);
    loop {
        let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
            let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
            break;
        };
        let hdr = match recv_pkt_into(&mut st.rx_scratch, max_data, rem_ms) {
            Ok(v) => v,
            Err(_) if !out.is_empty() => {
                let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
                break;
            }
            Err(e) => {
                st.connected_to = None;
                return Err(e);
            }
        };
        match hdr.command {
            A_WRTE if hdr.arg1 == local_id => {
                let room = MAX_SHELL_OUTPUT.saturating_sub(out.len());
                out.extend_from_slice(&st.rx_scratch[..st.rx_scratch.len().min(room)]);
                send_pkt(A_OKAY, local_id, remote_id, &[], out_mps, 3_000)?;
            }
            A_CLSE if hdr.arg1 == local_id => {
                let _ = send_pkt(A_CLSE, local_id, hdr.arg0, &[], out_mps, 1_000);
                break;
            }
            _ => {}
        }
    }
    Ok(utf8_vec_to_string_lossy(out))
}

fn sync_write_and_ack(
    max_data: u32,
    rx_scratch: &mut Vec<u8>,
    local_id: u32,
    remote_id: u32,
    bytes: &[u8],
    out_mps: u16,
    timeout_ms: u64,
) -> Result<(), String> {
    let max_chunk = (max_data as usize).max(4096);
    let mut off = 0usize;
    while off < bytes.len() {
        let chunk = &bytes[off..(off + max_chunk).min(bytes.len())];
        send_pkt(A_WRTE, local_id, remote_id, chunk, out_mps, timeout_ms)?;
        let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        loop {
            let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
                return Err(String::from("ADB sync WRTE ACK timed out"));
            };
            let hdr = recv_pkt_into(rx_scratch, max_data, rem_ms)?;
            if hdr.command == A_OKAY && hdr.arg1 == local_id {
                break;
            }
            if hdr.command == A_CLSE && hdr.arg1 == local_id {
                return Err(String::from("ADB sync stream closed during transfer"));
            }
        }
        off += chunk.len();
    }
    Ok(())
}

/// Pushes `data` to `remote_path` on the attached USB ADB device via the `sync:` service.
pub fn push_bytes(
    data: &[u8],
    remote_path: &str,
    mode: u32,
    timeout_ms: u64,
) -> Result<usize, String> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let out_mps = ensure_connected_locked(&mut st, 8_000)?;
    let (local_id, remote_id) = open_stream_locked(&mut st, "sync:", out_mps, 5_000)?;
    let max_data = st.max_data;
    let mut rx_scratch = core::mem::take(&mut st.rx_scratch);
    let mut sync_pkt = core::mem::take(&mut st.sync_pkt_buf);

    let res = (|| -> Result<usize, String> {
        encode_sync_send_into(remote_path, mode, &mut sync_pkt);
        sync_write_and_ack(
            max_data,
            &mut rx_scratch,
            local_id,
            remote_id,
            &sync_pkt,
            out_mps,
            5_000,
        )?;

        let chunk_cap = adb_sync_chunk_cap(max_data, SYNC_DATA_MAX);
        sync_pkt.reserve(8 + chunk_cap.min(data.len()));
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + chunk_cap).min(data.len());
            encode_sync_data_into(&data[off..end], &mut sync_pkt).map_err(String::from)?;
            sync_write_and_ack(
                max_data,
                &mut rx_scratch,
                local_id,
                remote_id,
                &sync_pkt,
                out_mps,
                timeout_ms,
            )?;
            off = end;
        }

        let done_pkt = encode_sync_done(0);
        sync_write_and_ack(
            max_data,
            &mut rx_scratch,
            local_id,
            remote_id,
            &done_pkt,
            out_mps,
            5_000,
        )?;

        // Read sync status reply (OKAY / FAIL) on stack without heap allocation.
        let mut status_buf = AdbSyncStatusBuf::new();
        let deadline = crate::cpu::now_nanos().saturating_add(10_000 * 1_000_000);
        while status_buf.len() < 8 {
            let Some(rem_ms) = remaining_timeout_ms(deadline, crate::cpu::now_nanos(), 1) else {
                let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
                return Err(String::from("ADB sync status timed out"));
            };
            let hdr = recv_pkt_into(&mut rx_scratch, max_data, rem_ms)?;
            if hdr.command == A_WRTE && hdr.arg1 == local_id {
                status_buf.extend_from_slice(&rx_scratch);
                let _ = send_pkt(A_OKAY, local_id, remote_id, &[], out_mps, 2_000);
            } else if hdr.command == A_CLSE && hdr.arg1 == local_id {
                break;
            }
        }
        let _ = sync_write_and_ack(
            max_data,
            &mut rx_scratch,
            local_id,
            remote_id,
            &encode_sync_quit(),
            out_mps,
            2_000,
        );
        let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
        parse_sync_status(status_buf.as_slice())?;
        Ok(data.len())
    })();

    rx_scratch.clear();
    sync_pkt.clear();
    st.rx_scratch = rx_scratch;
    st.sync_pkt_buf = sync_pkt;
    res
}

/// Pushes a file from CranOS storage (`vol0:/...` ext4 or `esp:/...` FAT32) to the ADB device.
pub fn push_host_file(src_path: &str, remote_path: &str) -> Result<usize, String> {
    let bytes = if let Some(esp_rel) = src_path.strip_prefix("esp:") {
        crate::fat32::read_file(esp_rel, MAX_PUSH_FILE_BYTES).map_err(String::from)?
    } else {
        crate::ext4::read_file_all(src_path, MAX_PUSH_FILE_BYTES)?
    };
    push_bytes(&bytes, remote_path, 0o100644, 30_000)
}

/// Reboots the attached ADB device (`""`, `"bootloader"`, or `"recovery"`).
pub fn reboot_device(target: &str) -> Result<String, String> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let out_mps = ensure_connected_locked(&mut st, 8_000)?;
    let mut dest_buf = [0u8; 255];
    if let Some(dest) = format_adb_dest_stack("reboot:", target, &mut dest_buf) {
        let _ = open_stream_locked(&mut st, dest, out_mps, 5_000)?;
    } else {
        let mut dest = String::with_capacity(7 + target.len());
        write_storage_text_parts_into("reboot:", target, "", &mut dest);
        let _ = open_stream_locked(&mut st, &dest, out_mps, 5_000)?;
    }
    st.connected_to = None;
    let mut msg = String::with_capacity(42 + target.len());
    write_storage_text_parts_into(
        "Reboot command sent to device (target='",
        target,
        "')",
        &mut msg,
    );
    Ok(msg)
}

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
