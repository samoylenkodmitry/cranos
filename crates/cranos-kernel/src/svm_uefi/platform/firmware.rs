use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_utf8_lossy_tail_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_fs_read_err;
use cranos_runtime::npt_plan::PAGE_2M;

use super::super::api::{MAX_DEBUG_LOG_BYTES, MAX_OVMF_BYTES};

pub(in crate::svm_uefi) fn push_capped_log(buf: &mut Vec<u8>, byte: u8) {
    if buf.len() >= MAX_DEBUG_LOG_BYTES {
        let drop_n = MAX_DEBUG_LOG_BYTES / 4;
        buf.drain(..drop_n);
    }
    buf.push(byte);
}

pub(in crate::svm_uefi) fn tail_string(bytes: &[u8], max_chars: usize) -> String {
    let mut out = String::with_capacity(bytes.len().min(max_chars));
    write_utf8_lossy_tail_into(&mut out, bytes, max_chars);
    out
}

pub(in crate::svm_uefi) struct LoadedFirmware {
    pub(in crate::svm_uefi) bytes: alloc::sync::Arc<Vec<u8>>,
    pub(in crate::svm_uefi) sha256: [u8; 32],
}

struct CachedFirmware {
    path: String,
    stamp: String,
    bytes: alloc::sync::Arc<Vec<u8>>,
    sha256: [u8; 32],
}

static FIRMWARE_CACHE: crate::sync::SpinMutex<Option<CachedFirmware>> =
    crate::sync::SpinMutex::new(None);

pub(in crate::svm_uefi) fn read_firmware(path: &str) -> Result<LoadedFirmware, String> {
    let esp_path = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"));
    if esp_path.is_some() || !path.contains(':') {
        let bytes = crate::fat32::read_file(esp_path.unwrap_or(path), MAX_OVMF_BYTES)
            .map_err(|e| format_fs_read_err("fat32", path, e))?;
        let sha256 = cranos_runtime::win_snapshot::sha256_bytes(&bytes);
        return Ok(LoadedFirmware {
            bytes: alloc::sync::Arc::new(bytes),
            sha256,
        });
    }
    let stamp = crate::ext4::OpenFile::open(path)
        .and_then(|file| file.stamp())
        .ok();
    if let Some(ref current_stamp) = stamp
        && let Some(cached) = FIRMWARE_CACHE.lock().as_ref()
        && cached.path == path
        && cached.stamp == *current_stamp
    {
        return Ok(LoadedFirmware {
            bytes: alloc::sync::Arc::clone(&cached.bytes),
            sha256: cached.sha256,
        });
    }
    let raw = crate::ext4::read_file_all(path, MAX_OVMF_BYTES)
        .map_err(|e| format_fs_read_err("ext4", path, &e))?;
    let sha256 = cranos_runtime::win_snapshot::sha256_bytes(&raw);
    let bytes = alloc::sync::Arc::new(raw);
    if let Some(stamp) = stamp {
        *FIRMWARE_CACHE.lock() = Some(CachedFirmware {
            path: String::from(path),
            stamp,
            bytes: alloc::sync::Arc::clone(&bytes),
            sha256,
        });
    }
    Ok(LoadedFirmware { bytes, sha256 })
}

pub(in crate::svm_uefi) unsafe fn write_flash_slice(
    flash_frames: &[u64],
    start_off: usize,
    src: &[u8],
) {
    let mut rem = src;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let dst = (flash_frames[frame_idx] + in_frame as u64) as *mut u8;
        unsafe {
            core::ptr::copy_nonoverlapping(rem.as_ptr(), dst, chunk);
        }
        rem = &rem[chunk..];
        off += chunk;
    }
}

pub(in crate::svm_uefi) unsafe fn read_flash_slice(
    flash_frames: &[u64],
    start_off: usize,
    dst: &mut [u8],
) {
    let mut rem = dst;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let src = (flash_frames[frame_idx] + in_frame as u64) as *const u8;
        unsafe {
            core::ptr::copy_nonoverlapping(src, rem.as_mut_ptr(), chunk);
        }
        rem = &mut rem[chunk..];
        off += chunk;
    }
}
