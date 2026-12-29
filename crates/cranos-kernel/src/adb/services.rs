use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    AdbSyncStatusBuf, adb_sync_chunk_cap, remaining_timeout_ms, utf8_vec_to_string_lossy,
};
use cranos_runtime::kernel_aux_hotpath::{encode_sync_data_into, encode_sync_send_into};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    format_adb_dest_stack, write_storage_text_parts_into,
};
use cranos_runtime::usb_adb::{
    A_CLSE, A_OKAY, A_WRTE, SYNC_DATA_MAX, encode_sync_done, encode_sync_quit, parse_sync_status,
};

use super::state::{MAX_PUSH_FILE_BYTES, MAX_SHELL_OUTPUT, STATE};
use super::transport::{ensure_connected_locked, open_stream_locked, recv_pkt_into, send_pkt};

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

fn push_bytes(data: &[u8], remote_path: &str, mode: u32, timeout_ms: u64) -> Result<usize, String> {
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

pub(super) fn reboot_device(target: &str) -> Result<String, String> {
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
