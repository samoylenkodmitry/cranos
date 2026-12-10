//! Dynamic hardware identification using standard Linux `pci.ids` and `usb.ids` databases
//! plus general PCI configuration-space BAR and capability decoding for any bus/device/function.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use crate::ext4;
use crate::ring0;

const MAX_IDS_BYTES: usize = 4 * 1024 * 1024;

const PCI_IDS_PATHS: &[&str] = &[
    "/cranos/refs/pci.ids",
    "/usr/share/hwdata/pci.ids",
    "/usr/share/misc/pci.ids",
    "/usr/share/pci.ids",
];

const USB_IDS_PATHS: &[&str] = &[
    "/cranos/refs/usb.ids",
    "/usr/share/hwdata/usb.ids",
    "/usr/share/misc/usb.ids",
    "/usr/share/usb.ids",
];

struct CachedIds {
    source: Option<String>,
    text: String,
}

static PCI_DB: Mutex<Option<CachedIds>> = Mutex::new(None);
static USB_DB: Mutex<Option<CachedIds>> = Mutex::new(None);

fn load_first_db(paths: &[&str]) -> CachedIds {
    for &p in paths {
        if let Ok(raw) = ext4::read_file_all(p, MAX_IDS_BYTES)
            && !raw.is_empty()
        {
            return CachedIds {
                source: Some(String::from(p)),
                text: String::from_utf8_lossy(&raw).into_owned(),
            };
        }
    }
    let fname = paths
        .first()
        .and_then(|p| p.rsplit('/').next())
        .unwrap_or("");
    for (prefix, count, is_iso) in [
        ("exfat", crate::exfat::volume_count(), false),
        ("iso", crate::iso9660::volume_count(), true),
    ] {
        for idx in 0..count {
            for rel in ["/cranos/refs/", "/cranos/", "/"] {
                let full = format!("/{prefix}{idx}{rel}{fname}");
                let res = if is_iso {
                    crate::iso9660::read_file_range(&full, 0, MAX_IDS_BYTES)
                } else {
                    crate::exfat::read_file_range(&full, 0, MAX_IDS_BYTES)
                };
                if let Ok((raw, _)) = res
                    && !raw.is_empty()
                {
                    return CachedIds {
                        source: Some(full),
                        text: String::from_utf8_lossy(&raw).into_owned(),
                    };
                }
            }
        }
    }
    CachedIds {
        source: None,
        text: String::new(),
    }
}

fn with_db<R>(slot: &Mutex<Option<CachedIds>>, paths: &[&str], f: impl FnOnce(&CachedIds) -> R) -> R {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let db = guard.get_or_insert_with(|| load_first_db(paths));
    f(db)
}

fn parse_hex16(s: &str) -> Option<u16> {
    (s.len() == 4).then(|| u16::from_str_radix(s, 16).ok()).flatten()
}

fn lookup_in_text(
    text: &str,
    vendor: u16,
    device: Option<u16>,
    subsys: Option<(u16, u16)>,
) -> Option<String> {
    let mut in_vendor = false;
    let mut in_device = false;
    let mut v_name: Option<&str> = None;
    let mut d_name: Option<&str> = None;
    let mut s_name: Option<&str> = None;
    for line in text.lines() {
        let bytes = line.as_bytes();
        if bytes.is_empty() || bytes[0] == b'#' {
            continue;
        }
        if bytes[0] == b'C' && bytes.get(1) == Some(&b' ') {
            break;
        }
        if bytes[0] != b'\t' {
            if in_vendor {
                break;
            }
            if bytes.len() > 6 && bytes[4] == b' ' && parse_hex16(&line[..4]) == Some(vendor) {
                v_name = Some(line[4..].trim());
                in_vendor = true;
                if device.is_none() {
                    break;
                }
            }
        } else if in_vendor && bytes.get(1) != Some(&b'\t') {
            if in_device {
                break;
            }
            if let Some(want_d) = device
                && bytes.len() > 7
                && bytes[5] == b' '
                && parse_hex16(&line[1..5]) == Some(want_d)
            {
                d_name = Some(line[5..].trim());
                in_device = true;
                if subsys.is_none() {
                    break;
                }
            }
        } else if in_device
            && bytes.get(1) == Some(&b'\t')
            && let Some((sv, sd)) = subsys
            && bytes.len() > 13
            && bytes[6] == b' '
            && parse_hex16(&line[2..6]) == Some(sv)
            && parse_hex16(&line[7..11]) == Some(sd)
        {
            s_name = Some(line[11..].trim());
            break;
        }
    }
    let vn = v_name?;
    match (d_name, s_name) {
        (Some(dn), Some(sn)) => Some(format!("{vn} — {dn} [{sn}]")),
        (Some(dn), None) => Some(format!("{vn} — {dn}")),
        (None, _) => Some(String::from(vn)),
    }
}

/// Resolves a PCI vendor, device, and optional subsystem name from the installed `pci.ids` file.
pub fn lookup_pci(vendor: u16, device: u16, subsys: Option<(u16, u16)>) -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_PATHS, |db| {
        lookup_in_text(&db.text, vendor, Some(device), subsys)
    })
}

/// Resolves a USB vendor and product name from the installed `usb.ids` file.
pub fn lookup_usb(vendor: u16, product: u16) -> Option<String> {
    with_db(&USB_DB, USB_IDS_PATHS, |db| {
        lookup_in_text(&db.text, vendor, Some(product), None)
    })
}

fn lookup_class_in_text(text: &str, class: u8, subclass: u8) -> Option<String> {
    let mut in_cls = false;
    let mut c_name: Option<&str> = None;
    let mut s_name: Option<&str> = None;
    let parse_hex8 = |s: &str| (s.len() == 2).then(|| u8::from_str_radix(s, 16).ok()).flatten();
    for line in text.lines() {
        let b = line.as_bytes();
        if b.is_empty() || b[0] == b'#' {
            continue;
        }
        if b[0] == b'C' && b.get(1) == Some(&b' ') && b.len() > 5 && b[4] == b' ' {
            if in_cls {
                break;
            }
            if parse_hex8(&line[2..4]) == Some(class) {
                c_name = Some(line[4..].trim());
                in_cls = true;
            }
        } else if in_cls && b[0] == b'\t' && b.get(1) != Some(&b'\t') && b.len() > 5 && b[3] == b' ' {
            if parse_hex8(&line[1..3]) == Some(subclass) {
                s_name = Some(line[3..].trim());
                break;
            }
        } else if in_cls && b[0] != b'\t' {
            break;
        }
    }
    match (c_name, s_name) {
        (Some(cn), Some(sn)) => Some(format!("{cn}/{sn}")),
        (Some(cn), None) => Some(String::from(cn)),
        _ => None,
    }
}

/// Resolves a USB class and subclass name dynamically from `usb.ids`.
pub fn lookup_usb_class(class: u8, subclass: u8) -> Option<String> {
    with_db(&USB_DB, USB_IDS_PATHS, |db| {
        lookup_class_in_text(&db.text, class, subclass)
    })
}

/// Resolves a PCI class and subclass name dynamically from `pci.ids`.
pub fn lookup_pci_class(class: u8, subclass: u8) -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_PATHS, |db| {
        lookup_class_in_text(&db.text, class, subclass)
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
    let (slot, paths, label) = if bus.eq_ignore_ascii_case("usb") {
        (&USB_DB, USB_IDS_PATHS, "usb.ids")
    } else {
        (&PCI_DB, PCI_IDS_PATHS, "pci.ids")
    };
    let cap = limit.clamp(1, 50);
    with_db(slot, paths, |db| {
        let Some(ref src) = db.source else {
            return format!("{label} not found on mounted ext4 volumes (checked {paths:?})");
        };
        if let Some(v) = vendor {
            let desc = lookup_in_text(&db.text, v, device, subsys)
                .unwrap_or_else(|| String::from("not listed"));
            return match device {
                Some(d) => format!("{v:04x}:{d:04x} = {desc} (source: {src})"),
                None => format!("{v:04x} = {desc} (source: {src})"),
            };
        }
        let Some(q) = substr.map(str::trim).filter(|s| !s.is_empty()) else {
            return format!("{label} loaded from {src} ({} bytes)", db.text.len());
        };
        let needle = q.to_ascii_lowercase();
        let mut cur_v: Option<(&str, &str)> = None;
        let mut hits: Vec<String> = Vec::new();
        for line in db.text.lines() {
            let b = line.as_bytes();
            if b.is_empty() || b[0] == b'#' {
                continue;
            }
            if b[0] == b'C' && b.get(1) == Some(&b' ') {
                break;
            }
            if b[0] != b'\t' && b.len() > 6 && b[4] == b' ' {
                let vid = &line[..4];
                let vname = line[4..].trim();
                cur_v = Some((vid, vname));
                if vname.to_ascii_lowercase().contains(&needle) {
                    hits.push(format!("{vid}  {vname}"));
                }
            } else if b[0] == b'\t' && b.get(1) != Some(&b'\t') && b.len() > 7 && b[5] == b' ' {
                let did = &line[1..5];
                let dname = line[5..].trim();
                if let Some((vid, vname)) = cur_v
                    && (dname.to_ascii_lowercase().contains(&needle)
                        || vname.to_ascii_lowercase().contains(&needle))
                {
                    hits.push(format!("{vid}:{did}  {vname} {dname}"));
                }
            }
            if hits.len() >= cap {
                break;
            }
        }
        if hits.is_empty() {
            format!("0 matches for '{q}' in {src}")
        } else {
            format!("Matches in {src} ({}):\n{}", hits.len(), hits.join("\n"))
        }
    })
}

pub fn pci_db_source() -> Option<String> {
    with_db(&PCI_DB, PCI_IDS_PATHS, |db| db.source.clone())
}

pub fn usb_db_source() -> Option<String> {
    with_db(&USB_DB, USB_IDS_PATHS, |db| db.source.clone())
}

fn pci_cap_name(id: u8) -> &'static str {
    match id {
        0x01 => "PM",
        0x03 => "VPD",
        0x05 => "MSI",
        0x09 => "Vendor",
        0x10 => "PCIe",
        0x11 => "MSI-X",
        0x12 => "SATA",
        0x13 => "AF",
        _ => "Cap",
    }
}

/// Parses `"BB:DD.F"` (hex) and returns standard PCI type-0/1 header fields, BARs, and capability list.
pub fn inspect_pci_bdf(bdf: &str) -> Result<String, String> {
    let trimmed = bdf.trim();
    let trimmed = trimmed.strip_prefix("0000:").unwrap_or(trimmed);
    let (bs, rest) = trimmed.split_once(':').ok_or("expected BB:DD.F")?;
    let (ds, fs) = rest.split_once('.').ok_or("expected BB:DD.F")?;
    let bus = u8::from_str_radix(bs, 16).map_err(|_| "invalid PCI bus hex")?;
    let dev = u8::from_str_radix(ds, 16).map_err(|_| "invalid PCI dev hex")?;
    let func = u8::from_str_radix(fs, 16).map_err(|_| "invalid PCI func hex")?;
    if dev >= 32 || func >= 8 {
        return Err(String::from("PCI dev must be < 32 and func < 8"));
    }
    let id = ring0::pci_read32(bus, dev, func, 0x00);
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF {
        return Err(format!("no PCI function at {bus:02x}:{dev:02x}.{func}"));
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
    let name = lookup_pci(vendor, device, subsys).unwrap_or_else(|| String::from("unlisted"));
    let irq = ring0::pci_read32(bus, dev, func, 0x3C);
    let mut out = format!(
        "{bus:02x}:{dev:02x}.{func} {vendor:04x}:{device:04x} (rev {rev:02x}) {name}\n  class={class:02x}.{subclass:02x}.{prog_if:02x} hdr={hdr} cmd={:#06x} sts={:#06x} irq_line={} irq_pin={}\n",
        cmd_sts & 0xFFFF,
        cmd_sts >> 16,
        irq & 0xFF,
        (irq >> 8) & 0xFF
    );
    if let Some((sv, sd)) = subsys {
        out.push_str(&format!("  subsys={sv:04x}:{sd:04x}\n"));
    }
    let bar_count = if hdr == 0 { 6usize } else { 2usize };
    let mut i = 0usize;
    while i < bar_count {
        let off = (0x10 + i * 4) as u8;
        let lo = ring0::pci_read32(bus, dev, func, off);
        if (lo & 1) != 0 {
            out.push_str(&format!("  BAR{i}: io {:#x}\n", lo & !0x3));
            i += 1;
        } else if (lo & 0x6) == 0x4 && i + 1 < bar_count {
            let hi = ring0::pci_read32(bus, dev, func, off + 4);
            let addr = ((hi as u64) << 32) | ((lo & !0xF) as u64);
            let pref = if (lo & 0x8) != 0 { " prefetch" } else { "" };
            if addr != 0 {
                out.push_str(&format!("  BAR{i}: mem64{pref} {addr:#x}\n"));
            }
            i += 2;
        } else {
            let addr = lo & !0xF;
            if addr != 0 {
                out.push_str(&format!("  BAR{i}: mem32 {addr:#x}\n"));
            }
            i += 1;
        }
    }
    if (cmd_sts & (1 << 20)) != 0 {
        let mut ptr = (ring0::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
        let mut caps = Vec::new();
        let mut guard = 0u8;
        while ptr >= 0x40 && guard < 48 {
            let dw = ring0::pci_read32(bus, dev, func, ptr);
            let cid = (dw & 0xFF) as u8;
            let next = ((dw >> 8) & 0xFC) as u8;
            caps.push(format!("{:#04x} {} @{:#04x}", cid, pci_cap_name(cid), ptr));
            if next == ptr {
                break;
            }
            ptr = next;
            guard += 1;
        }
        if !caps.is_empty() {
            out.push_str(&format!("  caps: {}\n", caps.join(", ")));
        }
    }
    Ok(out)
}
