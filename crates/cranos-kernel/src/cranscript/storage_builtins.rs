use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::cranscript::Val;

use crate::{acpi, ext4, nvme, xhci};

use super::ram_fs::{ram_list, ram_read, ram_write};

pub(super) fn call_storage(name: &str, args: &[Val]) -> Option<Result<Val, String>> {
    let res = match name {
        "file_write" => match (args.first(), args.get(1)) {
            (Some(p), Some(c)) => {
                let p_s = p.as_str_cow();
                let c_s = c.as_str_cow();
                ram_write(&p_s, &c_s)
                    .map(|n| Val::Int(n as i64))
                    .map_err(String::from)
            }
            _ => Err(String::from("file_write(path, text)")),
        },
        "file_read" => match args.first() {
            Some(p) => {
                let p_s = p.as_str_cow();
                ram_read(&p_s)
                    .map(Val::Str)
                    .ok_or_else(|| String::from("file not found in /ram"))
            }
            None => Err(String::from("file_read(path)")),
        },
        "file_list" => {
            let listed = ram_list();
            let mut items = Vec::with_capacity(listed.len());
            for (p, _) in listed {
                items.push(Val::Str(p));
            }
            Ok(Val::List(items))
        }
        "ssd_list" => {
            let p = args
                .first()
                .map(Val::as_str_cow)
                .unwrap_or(Cow::Borrowed("/"));
            let mut vals = Vec::new();
            let list_res = if p.starts_with("/exfat") {
                crate::exfat::list_dir(&p)
                    .map_err(String::from)
                    .map(|entries| {
                        vals.reserve(entries.len().min(64));
                        for e in entries.into_iter().take(64) {
                            vals.push(Val::Str(e.name));
                        }
                    })
            } else if p.starts_with("/iso") {
                crate::iso9660::list_dir(&p)
                    .map_err(String::from)
                    .map(|entries| {
                        vals.reserve(entries.len().min(64));
                        for e in entries.into_iter().take(64) {
                            vals.push(Val::Str(e.name));
                        }
                    })
            } else {
                ext4::list_dir(&p).map_err(String::from).map(|entries| {
                    vals.reserve(entries.len().min(64));
                    for e in entries.into_iter().take(64) {
                        vals.push(Val::Str(e.name));
                    }
                })
            };
            list_res.map(|()| Val::List(vals))
        }
        "ssd_read" => match args.first() {
            Some(p_val) => {
                let p = p_val.as_str_cow();
                let start = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(1)
                    .max(1) as usize;
                let max_l = args
                    .get(2)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(40)
                    .clamp(1, 500) as usize;
                let text_res = if p.starts_with("/exfat") {
                    crate::exfat::read_text_file(&p, start, max_l, 16_384).map_err(String::from)
                } else if p.starts_with("/iso") {
                    crate::iso9660::read_text_file(&p, start, max_l, 16_384).map_err(String::from)
                } else {
                    ext4::read_text_file(&p, start, max_l, 16_384).map_err(String::from)
                };
                text_res.map(Val::Str)
            }
            None => Err(String::from("ssd_read(path)")),
        },
        "ssd_read_range" => match args.first() {
            Some(p_val) => {
                let p = p_val.as_str_cow();
                let offset = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0)
                    .max(0) as u64;
                let len = args
                    .get(2)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(4096)
                    .clamp(1, 16_384) as usize;
                let bytes_res = if p.starts_with("/exfat") {
                    crate::exfat::read_file_range(&p, offset, len).map_err(String::from)
                } else if p.starts_with("/iso") {
                    crate::iso9660::read_file_range(&p, offset, len).map_err(String::from)
                } else {
                    ext4::read_file_range(&p, offset, len).map_err(String::from)
                };
                bytes_res.map(|(bytes, _)| Val::Str(String::from_utf8_lossy(&bytes).into_owned()))
            }
            None => Err(String::from("ssd_read_range(path,offset,len)")),
        },
        "block_disks" => {
            let count = crate::block::disk_count();
            let mut rows = Vec::with_capacity(count);
            for i in 0..count {
                if let Some(d) = crate::block::disk_info(i) {
                    rows.push(Val::List(vec![
                        Val::Int(i as i64),
                        Val::Str(d.name),
                        Val::Int(d.sector_size as i64),
                        Val::Int(d.total_sectors as i64),
                    ]));
                }
            }
            Ok(Val::List(rows))
        }
        "block_read" => (|| {
            let idx = args
                .first()
                .ok_or("block_read(disk_idx,byte_offset,len)")?
                .as_i64()?
                .max(0) as usize;
            let off = args.get(1).ok_or("block_read")?.as_i64()?.max(0) as u64;
            let len = args.get(2).ok_or("block_read")?.as_i64()?.clamp(0, 16_384) as usize;
            let mut vals = Vec::with_capacity(len);
            if len <= 512 {
                let mut stack = [0u8; 512];
                crate::block::read_bytes(idx, off, &mut stack[..len]).map_err(String::from)?;
                for &b in &stack[..len] {
                    vals.push(Val::Int(b as i64));
                }
            } else {
                let mut buf = vec![0u8; len];
                crate::block::read_bytes(idx, off, &mut buf).map_err(String::from)?;
                for &b in &buf {
                    vals.push(Val::Int(b as i64));
                }
            }
            Ok(Val::List(vals))
        })(),
        "usb_disks" => {
            let count = xhci::disk_count();
            let mut rows = Vec::with_capacity(count);
            for i in 0..count {
                if let Some(d) = xhci::disk_info(i) {
                    rows.push(Val::List(vec![
                        Val::Int(i as i64),
                        Val::Int(d.controller_pci.0 as i64),
                        Val::Int(d.controller_pci.1 as i64),
                        Val::Int(d.controller_pci.2 as i64),
                        Val::Int(d.port as i64),
                        Val::Str(d.vendor_product),
                        Val::Int(d.sector_size as i64),
                        Val::Int(d.total_sectors as i64),
                    ]));
                }
            }
            Ok(Val::List(rows))
        }
        "ventoy_info" => Ok(Val::Str(crate::iso9660::ventoy_status())),
        "nvme_smart" => Ok(Val::Str(nvme::smart_and_gpt_report())),
        "acpi_audit" => Ok(Val::Str(acpi::audit_tables_report())),
        _ => return None,
    };
    Some(res)
}
