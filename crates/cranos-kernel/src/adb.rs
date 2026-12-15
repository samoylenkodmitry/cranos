//! Native bare-metal USB Android Debug Bridge (ADB) client over xHCI Bulk IN/OUT.
//!
//! Works directly on any USB-connected Android/Horizon OS device (such as Meta Quest 3
//! in both standalone `2833:5013` and composite NCM+ADB `2833:5018` modes) without
//! needing Linux or a host `adb` server.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::usb_adb::{
    A_AUTH, A_CLSE, A_CNXN, A_OKAY, A_OPEN, A_WRTE, ADB_AUTH_RSAPUBLICKEY, ADB_AUTH_SIGNATURE,
    ADB_AUTH_TOKEN, ADB_HEADER_BYTES, ADB_MAX_DATA, ADB_VERSION, AdbHeader, SYNC_DATA_MAX,
    adb_checksum, build_auth_digest_info, decode_pem_der, encode_android_rsa_pubkey,
    encode_sync_data, encode_sync_done, encode_sync_quit, encode_sync_send, needs_usb_zlp,
    parse_sync_status,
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
        let mut out = trimmed.as_bytes().to_vec();
        out.push(0);
        out
    } else {
        let n_be = private.n().to_bytes_be();
        let e_le = private.e().to_bytes_le();
        let mut e_buf = [0u8; 4];
        let copy_len = e_le.len().min(4);
        e_buf[..copy_len].copy_from_slice(&e_le[..copy_len]);
        let exp = u32::from_le_bytes(e_buf);
        encode_android_rsa_pubkey(&n_be, exp, "cranos@baremetal").map_err(String::from)?
    };
    Ok(AdbKeyMaterial {
        private,
        pubkey_wire,
        source,
    })
}

fn try_load_ext4_key(path: &str) -> Option<AdbKeyMaterial> {
    let pem = crate::ext4::read_file_all(path, MAX_KEY_BYTES).ok()?;
    let pub_path = format!("{path}.pub");
    let pub_bytes = crate::ext4::read_file_all(&pub_path, MAX_KEY_BYTES).ok();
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

    // 1. Explicit persistent ESP keys (`/EFI/cranos/adbkey`, `/ADBKEY`).
    for esp_path in ["/EFI/cranos/adbkey", "/ADBKEY"] {
        if let Ok(pem) = crate::fat32::read_file(esp_path, MAX_KEY_BYTES) {
            let pub_path = format!("{esp_path}.pub");
            let pub_bytes = crate::fat32::read_file(&pub_path, MAX_KEY_BYTES).ok();
            if let Ok(mat) = parse_key_pair(&pem, pub_bytes.as_deref(), format!("esp:{esp_path}")) {
                push_unique_key(&mut st.keys, mat);
            }
        }
    }

    // 2. Host ext4 volumes: explicit `/cranos/adbkey`, then user homes (`/home/*/.android/adbkey`),
    //    and `/root/.android/adbkey` last so user-authorized workstation keys are always tried first.
    let mut candidates = vec![String::from("/cranos/adbkey")];
    let vols = crate::ext4::volume_count();
    for vol_idx in 0..vols {
        candidates.push(format!("vol{vol_idx}:/cranos/adbkey"));
    }
    for vol_idx in 0..vols {
        let home_dir = format!("vol{vol_idx}:/home");
        if let Ok(entries) = crate::ext4::list_dir(&home_dir) {
            for e in entries {
                if e.is_dir && e.name != "." && e.name != ".." {
                    candidates.push(format!("vol{vol_idx}:/home/{}/.android/adbkey", e.name));
                }
            }
        }
    }
    candidates.push(String::from("/root/.android/adbkey"));
    for vol_idx in 0..vols {
        candidates.push(format!("vol{vol_idx}:/root/.android/adbkey"));
    }
    for cand in candidates {
        if let Some(mat) = try_load_ext4_key(&cand) {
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
    let mat = parse_key_pair(priv_pem, pub_bytes, String::from("api:memory"))?;
    let src = mat.source.clone();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.keys.retain(|k| k.pubkey_wire != mat.pubkey_wire);
    st.keys.insert(0, mat);
    st.active_key_idx = 0;
    st.key_searched = true;
    st.connected_to = None;
    Ok(src)
}

fn read_exact(len: usize, timeout_ms: u64) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; len];
    let mut got = 0usize;
    let mut zero_packets = 0u8;
    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    while got < len {
        let now = crate::cpu::now_nanos();
        if now >= deadline {
            return Err(format!("USB ADB read_exact timed out ({got}/{len} bytes)"));
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(1);
        let n = crate::xhci::adb_read(&mut out[got..], rem_ms)?;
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
    Ok(out)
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

fn recv_pkt(max_data: u32, timeout_ms: u64) -> Result<(AdbHeader, Vec<u8>), String> {
    let raw_hdr = read_exact(ADB_HEADER_BYTES, timeout_ms)?;
    let hdr = AdbHeader::decode(&raw_hdr, max_data).map_err(String::from)?;
    let data = if hdr.data_length > 0 {
        let d = read_exact(hdr.data_length as usize, timeout_ms)?;
        if hdr.data_check != 0 && adb_checksum(&d) != hdr.data_check {
            return Err(String::from("ADB payload checksum mismatch"));
        }
        d
    } else {
        Vec::new()
    };
    Ok((hdr, data))
}

fn ensure_connected_locked(st: &mut AdbState, timeout_ms: u64) -> Result<u16, String> {
    let info = crate::xhci::adb_info().ok_or_else(|| String::from("no USB ADB device attached"))?;
    let cur_id = AttachedId {
        port: info.port,
        route: info.route,
        vendor: info.vendor,
        product: info.product,
        serial: info.serial.clone(),
    };
    if st.connected_to.as_ref() == Some(&cur_id) {
        return Ok(info.out_mps);
    }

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
        let now = crate::cpu::now_nanos();
        if now >= deadline {
            let msg = if sent_pub {
                String::from("awaiting USB debugging authorization tap on device")
            } else {
                format!("ADB CNXN handshake timed out (tokens={tokens_seen} sigs={sig_idx})")
            };
            st.last_error = msg.clone();
            return Err(msg);
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(1);
        let (hdr, data) = match recv_pkt(ADB_MAX_DATA, rem_ms) {
            Ok(v) => v,
            Err(err) => {
                let msg = if sent_pub && err.contains("timed out") {
                    let src = st.keys.first().map_or("", |k| k.source.as_str());
                    format!(
                        "awaiting USB debugging authorization tap on device (key={src}, tried {sig_idx} sig(s))"
                    )
                } else {
                    format!("{err} (tokens={tokens_seen} sigs={sig_idx} sent_pub={sent_pub})")
                };
                crate::kprintln!("[adb] CNXN failed: {}", msg);
                st.last_error = msg.clone();
                return Err(msg);
            }
        };
        match hdr.command {
            A_CNXN => {
                st.max_data = hdr.arg1.clamp(4096, ADB_MAX_DATA);
                st.banner = String::from_utf8_lossy(&data)
                    .trim_matches('\0')
                    .into();
                if sig_idx > 0 && sig_idx <= st.keys.len() {
                    st.active_key_idx = sig_idx - 1;
                } else {
                    st.active_key_idx = 0;
                }
                st.connected_to = Some(cur_id);
                st.last_error.clear();
                let used = st.keys.get(st.active_key_idx).map_or("none", |k| k.source.as_str());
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
                    st.last_error = msg.clone();
                    return Err(msg);
                }
                if sig_idx < st.keys.len() {
                    let key = &st.keys[sig_idx];
                    let di = build_auth_digest_info(&data).map_err(String::from)?;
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
                    send_pkt(
                        A_AUTH,
                        ADB_AUTH_SIGNATURE,
                        0,
                        &sig,
                        info.out_mps,
                        3_000,
                    )?;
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
                    st.last_error = msg.clone();
                    return Err(msg);
                }
            }
            // Drain stray packets from a prior session before CNXN completes.
            A_CLSE | A_OKAY | A_WRTE => {}
            other => {
                let msg = format!("unexpected ADB command {other:#010x} during CNXN");
                st.last_error = msg.clone();
                return Err(msg);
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
    st.next_local_id = st.next_local_id.wrapping_add(1).max(1);
    let mut payload = dest.as_bytes().to_vec();
    payload.push(0);
    send_pkt(A_OPEN, local_id, 0, &payload, out_mps, 3_000)?;

    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    loop {
        let now = crate::cpu::now_nanos();
        if now >= deadline {
            return Err(format!("ADB OPEN '{dest}' timed out"));
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(1);
        let (hdr, _data) = recv_pkt(st.max_data, rem_ms)?;
        match hdr.command {
            A_OKAY if hdr.arg1 == local_id => return Ok((local_id, hdr.arg0)),
            A_CLSE if hdr.arg1 == local_id => {
                return Err(format!("ADB device refused stream '{dest}'"));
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
    let dest = format!("shell:{cmd}");
    let (local_id, remote_id) = open_stream_locked(&mut st, &dest, out_mps, 5_000)?;

    let mut out = Vec::new();
    let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms.max(500) * 1_000_000);
    loop {
        let now = crate::cpu::now_nanos();
        if now >= deadline {
            let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
            break;
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(1);
        let (hdr, data) = match recv_pkt(st.max_data, rem_ms) {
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
                out.extend_from_slice(&data[..data.len().min(room)]);
                send_pkt(A_OKAY, local_id, remote_id, &[], out_mps, 3_000)?;
            }
            A_CLSE if hdr.arg1 == local_id => {
                let _ = send_pkt(A_CLSE, local_id, hdr.arg0, &[], out_mps, 1_000);
                break;
            }
            _ => {}
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn sync_write_and_ack(
    st: &AdbState,
    local_id: u32,
    remote_id: u32,
    bytes: &[u8],
    out_mps: u16,
    timeout_ms: u64,
) -> Result<(), String> {
    let max_chunk = (st.max_data as usize).max(4096);
    let mut off = 0usize;
    while off < bytes.len() {
        let chunk = &bytes[off..(off + max_chunk).min(bytes.len())];
        send_pkt(A_WRTE, local_id, remote_id, chunk, out_mps, timeout_ms)?;
        let deadline = crate::cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        loop {
            let now = crate::cpu::now_nanos();
            if now >= deadline {
                return Err(String::from("ADB sync WRTE ACK timed out"));
            }
            let rem_ms = ((deadline - now) / 1_000_000).max(1);
            let (hdr, _) = recv_pkt(st.max_data, rem_ms)?;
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

    let send_req = encode_sync_send(remote_path, mode);
    sync_write_and_ack(&st, local_id, remote_id, &send_req, out_mps, 5_000)?;

    let chunk_cap = SYNC_DATA_MAX.min((st.max_data as usize).saturating_sub(8).max(4096));
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + chunk_cap).min(data.len());
        let pkt = encode_sync_data(&data[off..end]).map_err(String::from)?;
        sync_write_and_ack(&st, local_id, remote_id, &pkt, out_mps, timeout_ms)?;
        off = end;
    }

    let done_pkt = encode_sync_done(0);
    sync_write_and_ack(&st, local_id, remote_id, &done_pkt, out_mps, 5_000)?;

    // Read sync status reply (OKAY / FAIL).
    let mut status_buf = Vec::new();
    let deadline = crate::cpu::now_nanos().saturating_add(10_000 * 1_000_000);
    while status_buf.len() < 8 {
        let now = crate::cpu::now_nanos();
        if now >= deadline {
            let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
            return Err(String::from("ADB sync status timed out"));
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(1);
        let (hdr, payload) = recv_pkt(st.max_data, rem_ms)?;
        if hdr.command == A_WRTE && hdr.arg1 == local_id {
            status_buf.extend_from_slice(&payload);
            let _ = send_pkt(A_OKAY, local_id, remote_id, &[], out_mps, 2_000);
        } else if hdr.command == A_CLSE && hdr.arg1 == local_id {
            break;
        }
    }
    let _ = sync_write_and_ack(&st, local_id, remote_id, &encode_sync_quit(), out_mps, 2_000);
    let _ = send_pkt(A_CLSE, local_id, remote_id, &[], out_mps, 1_000);
    parse_sync_status(&status_buf)?;
    Ok(data.len())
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
    let dest = format!("reboot:{target}");
    let _ = open_stream_locked(&mut st, &dest, out_mps, 5_000)?;
    st.connected_to = None;
    Ok(format!("Reboot command sent to device (target='{target}')"))
}

/// Returns JSON status of the bare-metal USB ADB transport and session.
pub fn status_json() -> String {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    ensure_key_loaded(&mut st);
    let info = crate::xhci::adb_info();
    let attached = info.is_some();
    let (pci, vendor, product, serial, port, in_mps, out_mps, composite_ncm) = match info {
        Some(i) => (
            format!(
                "{:02x}:{:02x}.{}",
                i.controller_pci.0, i.controller_pci.1, i.controller_pci.2
            ),
            format!("{:04x}", i.vendor),
            format!("{:04x}", i.product),
            i.serial,
            i.port,
            i.in_mps,
            i.out_mps,
            i.composite_ncm,
        ),
        None => (
            String::new(),
            String::from("0000"),
            String::from("0000"),
            String::new(),
            0,
            0,
            0,
            false,
        ),
    };
    let connected = st.connected_to.is_some() && attached;
    let key_src = st
        .keys
        .get(st.active_key_idx)
        .or_else(|| st.keys.first())
        .map_or("", |k| k.source.as_str());
    format!(
        r#"{{"attached":{},"connected":{},"pci":"{}","vendor":"{}","product":"{}","serial":"{}","port":{},"in_mps":{},"out_mps":{},"composite_ncm":{},"max_data":{},"banner":"{}","keys_loaded":{},"key_source":"{}","last_error":"{}"}}"#,
        attached,
        connected,
        pci,
        vendor,
        product,
        crate::tools::json_escape(&serial),
        port,
        in_mps,
        out_mps,
        composite_ncm,
        st.max_data,
        crate::tools::json_escape(&st.banner),
        st.keys.len(),
        crate::tools::json_escape(key_src),
        crate::tools::json_escape(&st.last_error),
    )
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
            let state = if st.connected_to.is_some() {
                "device"
            } else {
                "unauthorized"
            };
            let id = if info.serial.is_empty() {
                format!("{:04x}:{:04x}", info.vendor, info.product)
            } else {
                info.serial
            };
            Ok(format!(
                "List of devices attached\n{}\t{}\tusb:{:04x}:{:04x} ncm={} {}",
                id, state, info.vendor, info.product, info.composite_ncm, st.banner
            ))
        }
        "connect" => {
            let banner = connect(15_000)?;
            Ok(format!("ADB connected: {banner}"))
        }
        "shell" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb shell <command>"));
            }
            shell(rest, 15_000)
        }
        "logcat" => {
            let cmd = if rest.is_empty() {
                String::from("logcat -d -t 80")
            } else if rest.contains("-d") {
                format!("logcat {rest}")
            } else {
                format!("logcat -d {rest}")
            };
            shell(&cmd, 15_000)
        }
        "push" => {
            let mut parts = rest.split_whitespace();
            let (Some(src), Some(dst)) = (parts.next(), parts.next()) else {
                return Err(String::from("usage: adb push <host_path> <remote_path>"));
            };
            let n = push_host_file(src, dst)?;
            Ok(format!("Pushed {n} bytes: {src} -> {dst}"))
        }
        "install" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb install <host_apk_path>"));
            }
            let tmp = "/data/local/tmp/cranos_install.apk";
            let n = push_host_file(rest, tmp)?;
            let out = shell(&format!("pm install -r {tmp} && rm -f {tmp}"), 60_000)?;
            Ok(format!("Uploaded {n} bytes\n{out}"))
        }
        "launch" => {
            if rest.is_empty() {
                return Err(String::from("usage: adb launch <package_or_component>"));
            }
            let cmd = if rest.contains('/') {
                format!("am start -n {rest}")
            } else {
                format!("monkey -p {rest} -c android.intent.category.LAUNCHER 1")
            };
            shell(&cmd, 10_000)
        }
        "reboot" => reboot_device(rest),
        other => Err(format!(
            "unknown adb subcommand '{other}' (try `adb help`)"
        )),
    }
}
