//! Dynamic hardware identification using CranOS-staged `pci.ids` and `usb.ids` databases
//! plus general PCI configuration-space BAR and capability decoding for any bus/device/function.

use alloc::string::String;
use std::sync::Mutex;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    HWIDS_MEDIA_DIRS, PCI_IDS_ESP_PATHS, PCI_IDS_EXT4_PATHS, PciFunctionBodyView,
    PciFunctionHeaderView, USB_IDS_ESP_PATHS, USB_IDS_EXT4_PATHS, decode_ids_text_utf8_lossy,
    write_hwids_fallback_path_into, write_hwids_loaded_summary_into, write_hwids_not_found_into,
    write_hwids_source_suffix_into, write_hwids_vendor_prefix_into, write_no_pci_function_err_into,
    write_pci_bar_io_line_into, write_pci_bar_mem32_line_into, write_pci_bar_mem64_line_into,
    write_pci_bdf_body_into, write_pci_bdf_header_into, write_pci_cap_item_into,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::hwids_db_is_empty;
use cranos_runtime::xapian_hwid_hotpath::{
    IdsIndex, parse_pci_bdf, pci_cap_name, query_ids_substr_into,
};

use crate::{ext4, fat32, ring0};

const MAX_IDS_BYTES: usize = 4 * 1024 * 1024;

struct CachedIds {
    source: Option<String>,
    text: String,
    index: IdsIndex,
}

impl CachedIds {
    fn from_loaded(source: String, text: String) -> Self {
        let index = IdsIndex::build(&text);
        Self {
            source: Some(source),
            text,
            index,
        }
    }
}

static PCI_DB: Mutex<Option<CachedIds>> = Mutex::new(None);
static USB_DB: Mutex<Option<CachedIds>> = Mutex::new(None);

fn load_first_db(ext4_paths: &[&str], esp_paths: &[&str]) -> CachedIds {
    for &p in ext4_paths {
        if let Ok(raw) = ext4::read_file_all(p, MAX_IDS_BYTES)
            && !raw.is_empty()
        {
            return CachedIds::from_loaded(String::from(p), decode_ids_text_utf8_lossy(raw));
        }
    }
    for &p in esp_paths {
        if let Ok(raw) = fat32::read_file(p, MAX_IDS_BYTES)
            && !raw.is_empty()
        {
            return CachedIds::from_loaded(String::from(p), decode_ids_text_utf8_lossy(raw));
        }
    }
    let fname = ext4_paths
        .first()
        .and_then(|p| p.rsplit('/').next())
        .unwrap_or("");
    let mut full = String::with_capacity(48);
    for (prefix, count, is_iso) in [
        ("exfat", crate::exfat::volume_count(), false),
        ("iso", crate::iso9660::volume_count(), true),
    ] {
        for idx in 0..count {
            for rel in HWIDS_MEDIA_DIRS {
                write_hwids_fallback_path_into(&mut full, prefix, idx, rel, fname);
                let res = if is_iso {
                    crate::iso9660::read_file_range(&full, 0, MAX_IDS_BYTES)
                } else {
                    crate::exfat::read_file_range(&full, 0, MAX_IDS_BYTES)
                };
                if let Ok((raw, _)) = res
                    && !raw.is_empty()
                {
                    return CachedIds::from_loaded(full, decode_ids_text_utf8_lossy(raw));
                }
            }
        }
    }
    CachedIds {
        source: None,
        text: String::new(),
        index: IdsIndex::default(),
    }
}

fn with_db<R>(
    slot: &Mutex<Option<CachedIds>>,
    ext4_paths: &[&str],
    esp_paths: &[&str],
    f: impl FnOnce(&CachedIds) -> R,
) -> R {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let db = guard.get_or_insert_with(|| load_first_db(ext4_paths, esp_paths));
    f(db)
}

fn lookup_in_db(
    db: &CachedIds,
    vendor: u16,
    device: Option<u16>,
    subsys: Option<(u16, u16)>,
) -> Option<String> {
    if hwids_db_is_empty(&db.text) {
        return None;
    }
    let mut out = String::with_capacity(64);
    db.index
        .lookup_vendor_into(&db.text, vendor, device, subsys, &mut out)
        .then_some(out)
}

/// Resolves a PCI vendor, device, and optional subsystem name from the staged `pci.ids` file.
pub fn lookup_pci(vendor: u16, device: u16, subsys: Option<(u16, u16)>) -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_EXT4_PATHS, PCI_IDS_ESP_PATHS, |db| {
        lookup_in_db(db, vendor, Some(device), subsys)
    })
}

/// Resolves a USB vendor and product name from the staged `usb.ids` file.
pub fn lookup_usb(vendor: u16, product: u16) -> Option<String> {
    with_db(&USB_DB, USB_IDS_EXT4_PATHS, USB_IDS_ESP_PATHS, |db| {
        lookup_in_db(db, vendor, Some(product), None)
    })
}

/// Resolves a USB class and subclass name dynamically from `usb.ids`.
pub fn lookup_usb_class(class: u8, subclass: u8) -> Option<String> {
    with_db(&USB_DB, USB_IDS_EXT4_PATHS, USB_IDS_ESP_PATHS, |db| {
        if hwids_db_is_empty(&db.text) {
            return None;
        }
        let mut out = String::with_capacity(48);
        db.index
            .lookup_class_into(&db.text, class, subclass, &mut out)
            .then_some(out)
    })
}

/// Resolves a PCI class and subclass name dynamically from `pci.ids`.
pub fn lookup_pci_class(class: u8, subclass: u8) -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_EXT4_PATHS, PCI_IDS_ESP_PATHS, |db| {
        if hwids_db_is_empty(&db.text) {
            return None;
        }
        let mut out = String::with_capacity(48);
        db.index
            .lookup_class_into(&db.text, class, subclass, &mut out)
            .then_some(out)
    })
}

/// Resolves an exact vendor/device lookup or case-insensitive substring search in `pci.ids`/`usb.ids`.
pub fn query_ids(
    bus: &str,
    vendor: Option<u16>,
    device: Option<u16>,
    subsys: Option<(u16, u16)>,
    substr: Option<&str>,
    limit: usize,
) -> String {
    let (slot, ext4_paths, esp_paths, label) = if bus.eq_ignore_ascii_case("usb") {
        (&USB_DB, USB_IDS_EXT4_PATHS, USB_IDS_ESP_PATHS, "usb.ids")
    } else {
        (&PCI_DB, PCI_IDS_EXT4_PATHS, PCI_IDS_ESP_PATHS, "pci.ids")
    };
    let cap = limit.clamp(1, 50);
    with_db(slot, ext4_paths, esp_paths, |db| {
        let Some(ref src) = db.source else {
            let mut out = String::with_capacity(192);
            write_hwids_not_found_into(&mut out, label, ext4_paths);
            return out;
        };
        if let Some(v) = vendor {
            let mut out = String::with_capacity(96);
            write_hwids_vendor_prefix_into(&mut out, v, device);
            if !db
                .index
                .lookup_vendor_into(&db.text, v, device, subsys, &mut out)
            {
                out.push_str("not listed");
            }
            write_hwids_source_suffix_into(&mut out, src);
            return out;
        }
        let Some(q) = substr.map(str::trim).filter(|s| !s.is_empty()) else {
            let mut out = String::with_capacity(64 + src.len());
            write_hwids_loaded_summary_into(&mut out, label, src, db.text.len());
            return out;
        };
        let mut out = String::with_capacity(256);
        query_ids_substr_into(&db.text, src, q, cap, &mut out);
        out
    })
}

pub fn pci_db_source() -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_EXT4_PATHS, PCI_IDS_ESP_PATHS, |db| {
        db.source.clone()
    })
}

pub fn usb_db_source() -> Option<String> {
    with_db(&USB_DB, USB_IDS_EXT4_PATHS, USB_IDS_ESP_PATHS, |db| {
        db.source.clone()
    })
}

/// Parses `"BB:DD.F"` (hex) and returns standard PCI type-0/1 header fields, BARs, and capability list.
pub fn inspect_pci_bdf(bdf: &str) -> Result<String, String> {
    let (bus, dev, func) = parse_pci_bdf(bdf).map_err(String::from)?;
    let id = ring0::pci_read32(bus, dev, func, 0x00);
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF {
        let mut msg = String::with_capacity(32);
        write_no_pci_function_err_into(&mut msg, bus, dev, func);
        return Err(msg);
    }
    let cmd_sts = ring0::pci_read32(bus, dev, func, 0x04);
    let class_rev = ring0::pci_read32(bus, dev, func, 0x08);
    let hdr = ((ring0::pci_read32(bus, dev, func, 0x0C) >> 16) & 0x7F) as u8;
    let rev = (class_rev & 0xFF) as u8;
    let prog_if = ((class_rev >> 8) & 0xFF) as u8;
    let subclass = ((class_rev >> 16) & 0xFF) as u8;
    let class = ((class_rev >> 24) & 0xFF) as u8;
    let subsys = if hdr == 0 {
        let s = ring0::pci_read32(bus, dev, func, 0x2C);
        Some(((s & 0xFFFF) as u16, (s >> 16) as u16))
    } else {
        None
    };
    let irq = ring0::pci_read32(bus, dev, func, 0x3C);
    let mut out = String::with_capacity(1024);
    write_pci_bdf_header_into(
        &mut out,
        PciFunctionHeaderView {
            bus,
            dev,
            func,
            vendor,
            device,
            rev,
        },
    );
    let found = with_db(&PCI_DB, PCI_IDS_EXT4_PATHS, PCI_IDS_ESP_PATHS, |db| {
        db.index
            .lookup_vendor_into(&db.text, vendor, Some(device), subsys, &mut out)
    });
    if !found {
        out.push_str("unlisted");
    }
    write_pci_bdf_body_into(
        &mut out,
        PciFunctionBodyView {
            class,
            subclass,
            prog_if,
            hdr,
            cmd: (cmd_sts & 0xFFFF) as u16,
            sts: (cmd_sts >> 16) as u16,
            irq_line: (irq & 0xFF) as u8,
            irq_pin: ((irq >> 8) & 0xFF) as u8,
            subsys,
        },
    );
    let bar_count = if hdr == 0 { 6usize } else { 2usize };
    let mut i = 0usize;
    while i < bar_count {
        let off = (0x10 + i * 4) as u8;
        let lo = ring0::pci_read32(bus, dev, func, off);
        if (lo & 1) != 0 {
            write_pci_bar_io_line_into(&mut out, i, lo & !0x3);
            i += 1;
        } else if (lo & 0x6) == 0x4 && i + 1 < bar_count {
            let hi = ring0::pci_read32(bus, dev, func, off + 4);
            let addr = ((hi as u64) << 32) | ((lo & !0xF) as u64);
            if addr != 0 {
                write_pci_bar_mem64_line_into(&mut out, i, (lo & 0x8) != 0, addr);
            }
            i += 2;
        } else {
            let addr = lo & !0xF;
            if addr != 0 {
                write_pci_bar_mem32_line_into(&mut out, i, addr);
            }
            i += 1;
        }
    }
    if (cmd_sts & (1 << 20)) != 0 {
        let mut ptr = (ring0::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
        let mut wrote_cap = false;
        let mut guard = 0u8;
        while ptr >= 0x40 && guard < 48 {
            let dw = ring0::pci_read32(bus, dev, func, ptr);
            let cid = (dw & 0xFF) as u8;
            let next = ((dw >> 8) & 0xFC) as u8;
            write_pci_cap_item_into(&mut out, !wrote_cap, cid, pci_cap_name(cid), ptr);
            wrote_cap = true;
            if next == ptr {
                break;
            }
            ptr = next;
            guard += 1;
        }
        if wrote_cap {
            out.push('\n');
        }
    }
    Ok(out)
}
