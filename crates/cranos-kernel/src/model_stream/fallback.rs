use cranos_runtime::model_load::{ExtentCursor, StreamStep};

use crate::block;
use crate::cpu;

use super::copy_pool::FALLBACK_PIECE_BYTES;

pub(super) fn poll_block_chunk(
    disk_idx: usize,
    cursor: &mut ExtentCursor,
    done_bytes: &mut u64,
    dst_phys: u64,
    deadline: u64,
) -> Option<Result<(), &'static str>> {
    while cpu::now_nanos() < deadline {
        let Some(step) = cursor.next_step() else {
            return Some(Ok(()));
        };
        match step {
            StreamStep::Zero { file_off, len } => {
                unsafe {
                    core::ptr::write_bytes((dst_phys + file_off) as *mut u8, 0, len);
                }
                *done_bytes = done_bytes.saturating_add(len as u64);
            }
            StreamStep::Read {
                disk_off,
                skip,
                file_off,
                copy_len,
                ..
            } => {
                let res = block::read_bytes_phys(
                    disk_idx,
                    disk_off + skip as u64,
                    dst_phys + file_off,
                    copy_len,
                );
                if let Err(e) = res {
                    return Some(Err(e));
                }
                *done_bytes = done_bytes.saturating_add(copy_len as u64);
            }
        }
    }
    None
}

pub(super) fn poll_iso_chunk(
    file: &crate::iso9660::IsoFile,
    offset: &mut u64,
    total_bytes: u64,
    dst_phys: u64,
    deadline: u64,
) -> Option<Result<(), &'static str>> {
    while cpu::now_nanos() < deadline {
        if *offset >= total_bytes {
            return Some(Ok(()));
        }
        let take = (total_bytes - *offset).min(FALLBACK_PIECE_BYTES as u64) as usize;
        let dst = unsafe { core::slice::from_raw_parts_mut((dst_phys + *offset) as *mut u8, take) };
        match file.read_at(*offset, dst) {
            Ok(got) if got > 0 => {
                *offset = offset.saturating_add(got as u64);
            }
            Ok(_) => {
                return Some(Err("short ISO model read"));
            }
            Err(e) => {
                return Some(Err(e));
            }
        }
    }
    None
}
