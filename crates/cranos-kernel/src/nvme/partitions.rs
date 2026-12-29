use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::fs_hotpath::{parse_gpt_entry, parse_gpt_header};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    append_nvme_gpt_disk_header_into, append_nvme_gpt_part_line_into,
};

use super::disk::read_bytes;
use super::state::{disk_count, disk_info, nvme_disks};

#[derive(Clone, Debug)]
pub struct GptPartition {
    pub guid: [u8; 16],
    pub disk_idx: usize,
    pub part_num: usize,
    pub kind: &'static str,
    pub start_lba: u64,
    pub sector_size: usize,
}

/// Enumerates all GPT partitions of the NVMe namespaces from `first` on.
pub fn gpt_partitions(first: usize) -> Vec<GptPartition> {
    let count = disk_count();
    let mut parts = Vec::with_capacity(count.saturating_sub(first).saturating_mul(4));
    let mut stack_buf = [0u8; 4096];
    let mut heap_buf = Vec::new();
    for di in first..count {
        let Some(info) = disk_info(di) else {
            continue;
        };
        let hdr_slice = if info.sector_size <= stack_buf.len() {
            &mut stack_buf[..info.sector_size]
        } else {
            heap_buf.resize(info.sector_size, 0);
            &mut heap_buf[..info.sector_size]
        };
        if read_bytes(di, info.sector_size as u64, hdr_slice).is_err() {
            continue;
        }
        let Some(hdr) = parse_gpt_header(hdr_slice) else {
            continue;
        };
        let Some(entries_len) = hdr.num_parts.checked_mul(hdr.entry_size) else {
            continue;
        };
        let Some(entries_off) = hdr.part_lba.checked_mul(info.sector_size as u64) else {
            continue;
        };
        let entries_slice = if entries_len <= stack_buf.len() {
            &mut stack_buf[..entries_len]
        } else {
            heap_buf.resize(entries_len, 0);
            &mut heap_buf[..entries_len]
        };
        if read_bytes(di, entries_off, entries_slice).is_err() {
            continue;
        }
        for p in 0..hdr.num_parts {
            let e = &entries_slice[p * hdr.entry_size..(p + 1) * hdr.entry_size];
            let Some(parsed) = parse_gpt_entry(e) else {
                continue;
            };
            parts.push(GptPartition {
                guid: parsed.guid,
                disk_idx: di,
                part_num: p + 1,
                kind: parsed.kind,
                start_lba: parsed.start_lba,
                sector_size: info.sector_size,
            });
        }
    }
    parts
}

/// Reads GPT partition tables across all NVMe namespaces. Safe to run inside `read_later::read_later`.
pub fn gpt_report() -> String {
    let disks = nvme_disks();
    let mut out = String::with_capacity(disks.len().saturating_mul(256));
    let mut stack_buf = [0u8; 4096];
    let mut heap_buf = Vec::new();
    for (di, d) in disks.iter().enumerate() {
        let total_gib = (d.total_sectors as u128 * d.sector_size as u128) / (1024 * 1024 * 1024);
        append_nvme_gpt_disk_header_into(
            di,
            d.ctrl_idx,
            d.nsid,
            total_gib,
            d.sector_size,
            &mut out,
        );
        let hdr_slice = if d.sector_size <= stack_buf.len() {
            &mut stack_buf[..d.sector_size]
        } else {
            heap_buf.resize(d.sector_size, 0);
            &mut heap_buf[..d.sector_size]
        };
        if read_bytes(di, d.sector_size as u64, hdr_slice).is_ok()
            && let Some(hdr) = parse_gpt_header(hdr_slice)
        {
            if let (Some(entries_len), Some(entries_off)) = (
                hdr.num_parts.checked_mul(hdr.entry_size),
                hdr.part_lba.checked_mul(d.sector_size as u64),
            ) {
                let entries_slice = if entries_len <= stack_buf.len() {
                    &mut stack_buf[..entries_len]
                } else {
                    heap_buf.resize(entries_len, 0);
                    &mut heap_buf[..entries_len]
                };
                if read_bytes(di, entries_off, entries_slice).is_ok() {
                    for p in 0..hdr.num_parts {
                        let e = &entries_slice[p * hdr.entry_size..(p + 1) * hdr.entry_size];
                        let Some(parsed) = parse_gpt_entry(e) else {
                            continue;
                        };
                        let mib = ((parsed.end_lba.saturating_sub(parsed.start_lba) + 1) as u128
                            * d.sector_size as u128)
                            / (1024 * 1024);
                        append_nvme_gpt_part_line_into(
                            p + 1,
                            parsed.kind,
                            mib,
                            parsed.start_lba,
                            parsed.end_lba,
                            e,
                            &mut out,
                        );
                    }
                }
            }
        } else {
            out.push_str("    (no GPT header at LBA 1)\n");
        }
    }
    out
}
