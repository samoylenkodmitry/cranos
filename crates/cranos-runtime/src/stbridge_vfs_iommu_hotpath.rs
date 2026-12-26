#![forbid(unsafe_code)]
//! Zero-allocation hot-path formatters, parsers, chunked HTTP decoders, SMBIOS/MCA/PCIe
//! forensics encoders, and JSON streamers for CranOS's bare-metal storage bridge, VFS-RO
//! portal, AMD-Vi/Intel VT-d IOMMU diagnostics, USB ADB, web client, and Ring-3 worker runner.

use alloc::string::String;
use alloc::vec::Vec;

use crate::http_wire::url_decode_cow;
use crate::kernel_aux_hotpath::{contains_ascii_ignore_case, write_url_encoded};
use crate::openai_sse::push_u64_dec;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

#[inline]
fn ensure_spare(out: &mut String, additional: usize) {
    if out.capacity() - out.len() < additional {
        out.reserve(additional);
    }
}

#[inline]
fn push_bool(out: &mut String, value: bool) {
    out.push_str(if value { "true" } else { "false" });
}

#[inline]
fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs());
    } else {
        push_u64_dec(out, val as u64);
    }
}

#[inline]
fn push_hex_digits(out: &mut String, mut val: u64, min_digits: usize, upper: bool) {
    let table = if upper { HEX_UPPER } else { HEX_LOWER };
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = table[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 && buf.len() - i >= min_digits {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_prefixed(out: &mut String, val: u64) {
    out.push_str("0x");
    push_hex_digits(out, val, 1, false);
}

#[inline]
fn push_hex_prefixed_width(out: &mut String, val: u64, total_width: usize) {
    out.push_str("0x");
    push_hex_digits(out, val, total_width.saturating_sub(2).max(1), false);
}

#[inline]
fn push_pci_bdf(out: &mut String, bus: u8, dev: u8, func: u8) {
    push_hex_digits(out, u64::from(bus), 2, false);
    out.push(':');
    push_hex_digits(out, u64::from(dev), 2, false);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

#[inline]
fn push_pci_id(out: &mut String, vendor: u16, device: u16) {
    push_hex_digits(out, u64::from(vendor), 4, false);
    out.push(':');
    push_hex_digits(out, u64::from(device), 4, false);
}

#[inline]
fn push_json_sanitized(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push('\'');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

#[inline]
fn push_rust_debug_quoted_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }
        if start < i {
            out.push_str(&s[start..i]);
        }
        if b < 0x80 {
            match b {
                b'\0' => out.push_str("\\0"),
                b'\t' => out.push_str("\\t"),
                b'\r' => out.push_str("\\r"),
                b'\n' => out.push_str("\\n"),
                b'\\' => out.push_str("\\\\"),
                b'"' => out.push_str("\\\""),
                _ => {
                    out.push_str("\\u{");
                    push_hex_digits(out, u64::from(b), 1, false);
                    out.push('}');
                }
            }
            i += 1;
            start = i;
        } else if let Some(ch) = s[i..].chars().next() {
            let step = ch.len_utf8();
            if ch == '\'' {
                out.push('\'');
            } else {
                for esc in ch.escape_debug() {
                    out.push(esc);
                }
            }
            i += step;
            start = i;
        } else {
            break;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

#[inline]
fn push_evt_quad_json(out: &mut String, evt: Option<[u32; 4]>) {
    match evt {
        Some(e) => {
            out.push('[');
            for (idx, &w) in e.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push('"');
                push_hex_prefixed(out, u64::from(w));
                out.push('"');
            }
            out.push(']');
        }
        None => out.push_str("null"),
    }
}

// ============================================================================
// 1. Storage Bridge Formatters & JSON Streamers
// ============================================================================

/// Validates a packed `VFS2` `OP_READDIR` reply page identically to
/// `vfs_bridge::unpack_readdir_page` with strictly zero heap allocations.
pub fn validate_readdir_page(mut bytes: &[u8]) -> bool {
    while !bytes.is_empty() {
        if bytes.len() < 12 {
            return false;
        }
        let name_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let Some(end) = 12usize.checked_add(name_len) else {
            return false;
        };
        if bytes.len() < end {
            return false;
        }
        if core::str::from_utf8(&bytes[12..end]).is_err() {
            return false;
        }
        bytes = &bytes[end..];
    }
    true
}

/// Formats `"number {disk + 1}"` fallback drive name directly into `out`.
pub fn write_disk_fallback_name_into(disk: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 28);
    out.push_str("number ");
    push_u64_dec(out, (disk + 1) as u64);
}

/// Formats the read-only storage-service diagnostic message for `vol` directly into `out`.
pub fn write_storage_ro_reason_into(vol: &str, out: &mut String) {
    const PFX: &str = "The storage service cannot write to '";
    const SFX: &str = "'. Eject the disks and try again. An old STORAGE.CPO can be the reason too.";
    out.clear();
    ensure_spare(out, PFX.len() + vol.len() + SFX.len());
    out.push_str(PFX);
    out.push_str(vol);
    out.push_str(SFX);
}

/// Streams the HTTP eject response JSON (`{"ok":...,"storage_service":...}\n`) directly into `out`.
pub fn write_storage_eject_json_into(error: Option<&str>, service_json: &str, out: &mut String) {
    out.clear();
    match error {
        None => {
            ensure_spare(out, 36 + service_json.len());
            out.push_str("{\"ok\":true,\"storage_service\":");
            out.push_str(service_json);
            out.push_str("}\n");
        }
        Some(why) => {
            ensure_spare(out, 48 + why.len() + service_json.len());
            out.push_str("{\"ok\":false,\"error\":");
            push_rust_debug_quoted_str(out, why);
            out.push_str(",\"storage_service\":");
            out.push_str(service_json);
            out.push_str("}\n");
        }
    }
}

/// Formats `"mkdir '{path}' failed (status {status})"` directly into `out`.
pub fn write_storage_mkdir_err_into(path: &str, status: i16, out: &mut String) {
    out.clear();
    ensure_spare(out, 32 + path.len());
    out.push_str("mkdir '");
    out.push_str(path);
    out.push_str("' failed (status ");
    push_i64_dec(out, i64::from(status));
    out.push(')');
}

/// Formats `"{prefix}{status}{suffix}"` directly into `out`.
pub fn write_storage_status_err_into(prefix: &str, status: i16, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + 8 + suffix.len());
    out.push_str(prefix);
    push_i64_dec(out, i64::from(status));
    out.push_str(suffix);
}

/// Formats `"{prefix}{value}{suffix}"` directly into `out` without `core::fmt`.
pub fn write_storage_text_parts_into(prefix: &str, value: &str, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + value.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(value);
    out.push_str(suffix);
}

/// Streams `host_vfs_op("stat", ...)` JSON directly into `out`.
pub fn write_host_vfs_stat_json_into(
    vol: &str,
    rw: bool,
    size: u64,
    is_dir: bool,
    mode: u32,
    mtime: u32,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 112 + vol.len());
    out.push_str("{\"ok\":true,\"vol\":\"");
    out.push_str(vol);
    out.push_str("\",\"rw\":");
    push_bool(out, rw);
    out.push_str(",\"size\":");
    push_u64_dec(out, size);
    out.push_str(",\"is_dir\":");
    push_bool(out, is_dir);
    out.push_str(",\"mode\":");
    push_u64_dec(out, u64::from(mode));
    out.push_str(",\"mtime\":");
    push_u64_dec(out, u64::from(mtime));
    out.push('}');
}

/// Streams `host_vfs_op("statfs", ...)` JSON directly into `out`.
pub fn write_host_vfs_statfs_json_into(
    vol: &str,
    rw: bool,
    total_mib: u64,
    free_mib: u64,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 96 + vol.len());
    out.push_str("{\"ok\":true,\"vol\":\"");
    out.push_str(vol);
    out.push_str("\",\"rw\":");
    push_bool(out, rw);
    out.push_str(",\"total_mib\":");
    push_u64_dec(out, total_mib);
    out.push_str(",\"free_mib\":");
    push_u64_dec(out, free_mib);
    out.push('}');
}

/// Streams `{"ok":true,"vol":"...","<key>":"<path>"}` for `mkdir`/`rename`/`unlink`/`rmdir`.
pub fn write_host_vfs_path_ok_json_into(vol: &str, key: &str, path: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 32 + vol.len() + key.len() + path.len());
    out.push_str("{\"ok\":true,\"vol\":\"");
    out.push_str(vol);
    out.push_str("\",\"");
    out.push_str(key);
    out.push_str("\":\"");
    out.push_str(path);
    out.push_str("\"}");
}

/// Streams `{"ok":true,"vol":"...","written":<n>}\n` directly into `out`.
pub fn write_host_vfs_written_json_into(vol: &str, written: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 52 + vol.len());
    out.push_str("{\"ok\":true,\"vol\":\"");
    out.push_str(vol);
    out.push_str("\",\"written\":");
    push_u64_dec(out, written as u64);
    out.push_str("}\n");
}

/// Formats `"the text has {actual} bytes, and one request takes at most {max}"` into `out`.
pub fn write_storage_text_limit_err_into(actual: usize, max: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 88);
    out.push_str("the text has ");
    push_u64_dec(out, actual as u64);
    out.push_str(" bytes, and one request takes at most ");
    push_u64_dec(out, max as u64);
}

/// Formats `"the volume took only {written} of {expected} bytes"` into `out`.
pub fn write_storage_short_write_err_into(written: u64, expected: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("the volume took only ");
    push_u64_dec(out, written);
    out.push_str(" of ");
    push_u64_dec(out, expected as u64);
    out.push_str(" bytes");
}

/// Formats `"storage request {op} failed with status {status}"` into `out`.
pub fn write_storage_request_err_into(op: u16, status: i16, out: &mut String) {
    out.clear();
    ensure_spare(out, 48);
    out.push_str("storage request ");
    push_u64_dec(out, u64::from(op));
    out.push_str(" failed with status ");
    push_i64_dec(out, i64::from(status));
}

/// Formats `"{name} moved, but its folder could not be saved ({error}). Install again."` into `out`.
pub fn write_storage_publish_fsync_err_into(name: &str, error: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 64 + name.len() + error.len());
    out.push_str(name);
    out.push_str(" moved, but its folder could not be saved (");
    out.push_str(error);
    out.push_str("). Install again.");
}

// ============================================================================
// 2. VFS-RO Path & Grant Formatters
// ============================================================================

/// Formats `"/grants/{grant_id}/{display_name}"` directly into `out`.
pub fn write_vfs_grant_path_into(grant_id: u64, display_name: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 30 + display_name.len());
    out.push_str("/grants/");
    push_u64_dec(out, grant_id);
    out.push('/');
    out.push_str(display_name);
}

/// Formats `"/{vol}/{tail}"` directly into `out`, matching `format!("/{vol}{path}")` for
/// `HostVfsTarget::service_path`.
pub fn write_vfs_service_path_into(vol: &str, tail: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 2 + vol.len() + tail.len());
    out.push('/');
    out.push_str(vol);
    out.push('/');
    out.push_str(tail);
}

/// Writes decimal `val` directly into `out`.
pub fn write_u64_string_into(val: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, 20);
    push_u64_dec(out, val);
}

// ============================================================================
// 3. IOMMU Status, Topology, Probe & Error Streamers
// ============================================================================

/// Borrowed Intel VT-d DMAR device scope entry.
#[derive(Clone, Copy, Debug)]
pub struct IommuVtdScopeView<'a> {
    /// ACPI DMAR device scope type.
    pub scope_type: u8,
    /// ACPI enumeration ID.
    pub enum_id: u8,
    /// Starting PCI bus number.
    pub start_bus: u8,
    /// PCI `(device, function)` bridge/endpoint path pairs.
    pub path: &'a [(u8, u8)],
}

/// Borrowed Intel VT-d DRHD hardware unit snapshot.
#[derive(Clone, Copy, Debug)]
pub struct IommuVtdUnitView<'a> {
    /// PCI segment group number.
    pub segment: u16,
    /// DRHD MMIO register physical base.
    pub register_base: u64,
    /// DRHD MMIO aperture byte size.
    pub size_bytes: u64,
    /// Whether `INCLUDE_PCI_ALL` flag is set.
    pub include_pci_all: bool,
    /// Major version nibble.
    pub ver_major: u8,
    /// Minor version nibble.
    pub ver_minor: u8,
    /// `CAP_REG` raw value.
    pub cap: u64,
    /// `ECAP_REG` raw value.
    pub ecap: u64,
    /// `GSTS_REG` raw value.
    pub gsts: u32,
    /// Supported domain count.
    pub ndoms: u32,
    /// Supported adjusted guest address widths bitmask.
    pub sagaw: u8,
    /// Maximum guest address width.
    pub mgaw: u8,
    /// Queued invalidation supported.
    pub qi_sup: bool,
    /// Interrupt remapping supported.
    pub ir_sup: bool,
    /// Pass-through translation supported.
    pub pt_sup: bool,
    /// Translation enabled status bit.
    pub translation_enabled: bool,
    /// Device scopes attached to this DRHD.
    pub scopes: &'a [IommuVtdScopeView<'a>],
}

/// Borrowed Intel VT-d DMAR summary snapshot.
#[derive(Clone, Copy, Debug)]
pub struct IommuVtdView<'a> {
    /// Raw DMAR ACPI table length in bytes.
    pub dmar_len: usize,
    /// Host physical address width.
    pub host_addr_width: u8,
    /// DMAR header flags.
    pub flags: u8,
    /// Interrupt remapping enabled flag.
    pub intr_remap: bool,
    /// x2APIC opt-out flag.
    pub x2apic_opt_out: bool,
    /// Number of RMRR structures.
    pub rmrr_count: usize,
    /// Number of other DMAR remapping structures.
    pub other_structures: usize,
    /// DRHD units discovered in DMAR.
    pub units: &'a [IommuVtdUnitView<'a>],
}

/// Borrowed GPU PCI function metadata for AMD-Vi status JSON.
#[derive(Clone, Copy, Debug)]
pub struct IommuGpuFuncView {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// Packed 16-bit PCI requester ID.
    pub devid: u16,
    /// PCI vendor ID.
    pub vendor: u16,
    /// PCI device ID.
    pub device: u16,
    /// Whether PCIe FLR is advertised.
    pub flr_supported: bool,
}

/// Borrowed AMD-Vi IVRS capability snapshot.
#[derive(Clone, Copy, Debug)]
pub struct IommuAmdViView<'a> {
    /// Raw IVRS ACPI table length in bytes.
    pub ivrs_len: usize,
    /// IVHD header type byte.
    pub ivhd_type: u8,
    /// IOMMU PCI device ID.
    pub devid: u16,
    /// PCI capability offset.
    pub cap_off: u8,
    /// IOMMU MMIO base address.
    pub mmio_base: u64,
    /// Supported virtual address bits.
    pub va_bits: u8,
    /// Supported physical address bits.
    pub pa_bits: u8,
    /// Extended feature register supported flag.
    pub efr_supported: bool,
    /// Control register snapshot.
    pub ctrl: u64,
    /// Status register snapshot.
    pub status: u64,
    /// Extended feature register snapshot.
    pub efr: u64,
    /// Discovered GPU slot functions.
    pub gpu_funcs: &'a [IommuGpuFuncView],
}

/// Common live IOMMU runtime flags emitted in `iommu::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct IommuStatusHeaderView {
    /// Whether an IOMMU domain is currently active.
    pub busy: bool,
    /// Currently attached driver domain PCI `(bus, dev, func)`, if any.
    pub active_driver_bdf: Option<(u8, u8, u8)>,
    /// Whether the IOMMU domain has been permanently quarantined.
    pub quarantined: bool,
    /// Count of active MSI driver interrupt slots.
    pub driver_msi_active_slots: usize,
    /// Count of quarantined MSI driver interrupt slots.
    pub driver_msi_quarantined_slots: usize,
}

/// Borrowed ReadWindow probe outcome for `driver_domain_roundtrip_probe`.
#[derive(Clone, Copy, Debug)]
pub enum IommuWindowProbeView<'a> {
    /// Window probe executed with structured results.
    Outcome {
        /// Read from mapped window succeeded.
        read_ok: bool,
        /// Write to read-only window was hardware-blocked.
        write_refused: bool,
        /// Window closed cleanly.
        closed: bool,
        /// Read after window close was hardware-blocked.
        read_after_close_refused: bool,
    },
    /// Window probe returned an error message.
    Error(&'a str),
    /// Window probe was not applicable.
    NotRun,
}

/// Borrowed telemetry snapshot for `driver_domain_roundtrip_probe` JSON.
#[derive(Clone, Copy, Debug)]
pub struct IommuDriverProbeView<'a> {
    /// Overall pass/fail verdict.
    pub ok: bool,
    /// Active IOMMU backend string.
    pub backend: &'a str,
    /// Target PCI `(bus, dev, func)`.
    pub bdf: (u8, u8, u8),
    /// Target PCI `(vendor, device)`.
    pub pci_id: (u16, u16),
    /// Target BAR0 MMIO physical base.
    pub bar0: u64,
    /// QEMU `edu` identification register value.
    pub edu_id: u32,
    /// Liveness inversion register verified.
    pub liveness_ok: bool,
    /// Assigned IOMMU domain ID.
    pub domid: u16,
    /// Mapped driver IOVA base address.
    pub iova_base: u64,
    /// Mapped 4 KiB physical page address.
    pub mapped_pa: u64,
    /// Unmapped canary physical page address.
    pub canary_pa: u64,
    /// Host-to-device DMA completed before timeout.
    pub dma_to_dev_ok: bool,
    /// Device-to-host DMA completed before timeout.
    pub dma_from_dev_ok: bool,
    /// Roundtrip DMA payload bytes matched.
    pub mapped_dma_ok: bool,
    /// IOMMU fault count after mapped DMA.
    pub evts_after_mapped: u32,
    /// Out-of-bounds DMA completed idle wait.
    pub oob_dma_idle: bool,
    /// Unmapped canary page remained unmodified.
    pub canary_intact: bool,
    /// Hardware logged an I/O page fault for the target device.
    pub oob_fault_logged: bool,
    /// Optional AMD-Vi ReadWindow probe outcome.
    pub window: IommuWindowProbeView<'a>,
    /// Final IOMMU event count.
    pub evt_count: u32,
    /// First logged 128-bit IOMMU fault event, if any.
    pub first_evt: Option<[u32; 4]>,
    /// Attach completion-wait succeeded.
    pub attach_wait_ok: bool,
    /// Detach completion-wait succeeded.
    pub detach_wait_ok: bool,
    /// PCI Bus-Master quiesce succeeded.
    pub quiesce_ok: bool,
    /// Original PCI command register restored.
    pub cmd_restored: bool,
    /// Backing RAM marked reusable.
    pub ram_reusable: bool,
    /// IOMMU domain quarantine state.
    pub quarantined: bool,
}

/// Borrowed telemetry snapshot for `handoff_gpu_roundtrip` JSON.
#[derive(Clone, Copy, Debug)]
pub struct IommuHandoffView<'a> {
    /// Overall pass/fail verdict.
    pub ok: bool,
    /// Whether GSP was ready prior to handoff.
    pub was_ready: bool,
    /// AMD-Vi MMIO base address.
    pub mmio_base: u64,
    /// Assigned IOMMU domain ID.
    pub domid: u16,
    /// Mapped guest RAM size in MiB.
    pub mapped_mib: usize,
    /// Attached GPU slot PCI requester IDs.
    pub devids: &'a [u16],
    /// Attach completion-wait succeeded.
    pub attach_wait_ok: bool,
    /// Detach completion-wait succeeded.
    pub detach_wait_ok: bool,
    /// PCI Bus-Master quiesce succeeded.
    pub quiesce_ok: bool,
    /// Number of PCI functions on which FLR was attempted.
    pub flr_attempted: usize,
    /// Whether FLR succeeded.
    pub flr_ok: bool,
    /// Whether original PCI command register was restored.
    pub cmd_restored: bool,
    /// Whether guest RAM was marked reusable.
    pub ram_reusable: bool,
    /// Whether IOMMU is quarantined.
    pub quarantined: bool,
    /// Final event log count.
    pub evt_count: u32,
    /// First logged fault event, if any.
    pub first_evt: Option<[u32; 4]>,
    /// GSP unload elapsed milliseconds.
    pub unload_ms: u64,
    /// GSP unload diagnostic message.
    pub unload_note: &'a str,
    /// Primary GPU FLR `(vendor, device)` if FLR succeeded.
    pub flr_id: Option<(u16, u16)>,
    /// FLR elapsed milliseconds.
    pub flr_ms: u64,
    /// Whether `Transactions Pending` cleared before FLR.
    pub flr_tp_cleared: bool,
    /// `NV_PMC_BOOT_0` readback after FLR.
    pub boot0_after_flr: u32,
    /// Whether GFW boot completed after FLR.
    pub gfw_ok: bool,
    /// GFW boot wait milliseconds.
    pub gfw_ms: u64,
    /// Whether GSP re-init succeeded.
    pub reinit_ok: bool,
    /// GSP re-init milliseconds.
    pub reinit_ms: u64,
    /// GSP re-init diagnostic note.
    pub reinit_note: &'a str,
    /// Residual VM arena bytes after teardown.
    pub arena_bytes_after: usize,
}

#[inline]
fn push_active_driver_bdf_json(out: &mut String, active: Option<(u8, u8, u8)>) {
    match active {
        Some((b, d, f)) => {
            out.push('"');
            push_pci_bdf(out, b, d, f);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

/// Appends the Intel VT-d (`DMAR`) JSON object directly onto `out` without `core::fmt`.
pub fn write_iommu_vtd_info_json_into(vtd: &IommuVtdView<'_>, out: &mut String) {
    ensure_spare(out, 256 + vtd.units.len() * 256);
    out.push_str("{\"dmar_len\":");
    push_u64_dec(out, vtd.dmar_len as u64);
    out.push_str(",\"host_addr_width\":");
    push_u64_dec(out, u64::from(vtd.host_addr_width));
    out.push_str(",\"flags\":\"");
    push_hex_prefixed(out, u64::from(vtd.flags));
    out.push_str("\",\"intr_remap\":");
    push_bool(out, vtd.intr_remap);
    out.push_str(",\"x2apic_opt_out\":");
    push_bool(out, vtd.x2apic_opt_out);
    out.push_str(",\"rmrr_count\":");
    push_u64_dec(out, vtd.rmrr_count as u64);
    out.push_str(",\"other_structures\":");
    push_u64_dec(out, vtd.other_structures as u64);
    out.push_str(",\"units\":[");
    for (ui, u) in vtd.units.iter().enumerate() {
        if ui > 0 {
            out.push(',');
        }
        out.push_str("{\"segment\":");
        push_u64_dec(out, u64::from(u.segment));
        out.push_str(",\"register_base\":\"");
        push_hex_prefixed(out, u.register_base);
        out.push_str("\",\"size_bytes\":");
        push_u64_dec(out, u.size_bytes);
        out.push_str(",\"include_pci_all\":");
        push_bool(out, u.include_pci_all);
        out.push_str(",\"ver\":\"");
        push_u64_dec(out, u64::from(u.ver_major));
        out.push('.');
        push_u64_dec(out, u64::from(u.ver_minor));
        out.push_str("\",\"cap\":\"");
        push_hex_prefixed(out, u.cap);
        out.push_str("\",\"ecap\":\"");
        push_hex_prefixed(out, u.ecap);
        out.push_str("\",\"gsts\":\"");
        push_hex_prefixed(out, u64::from(u.gsts));
        out.push_str("\",\"ndoms\":");
        push_u64_dec(out, u64::from(u.ndoms));
        out.push_str(",\"sagaw\":\"");
        push_hex_prefixed(out, u64::from(u.sagaw));
        out.push_str("\",\"mgaw\":");
        push_u64_dec(out, u64::from(u.mgaw));
        out.push_str(",\"qi_sup\":");
        push_bool(out, u.qi_sup);
        out.push_str(",\"ir_sup\":");
        push_bool(out, u.ir_sup);
        out.push_str(",\"pt_sup\":");
        push_bool(out, u.pt_sup);
        out.push_str(",\"translation_enabled\":");
        push_bool(out, u.translation_enabled);
        out.push_str(",\"scopes\":[");
        for (si, s) in u.scopes.iter().enumerate() {
            if si > 0 {
                out.push(',');
            }
            out.push_str("{\"type\":");
            push_u64_dec(out, u64::from(s.scope_type));
            out.push_str(",\"enum_id\":");
            push_u64_dec(out, u64::from(s.enum_id));
            out.push_str(",\"start_bus\":");
            push_u64_dec(out, u64::from(s.start_bus));
            out.push_str(",\"path\":[");
            for (pi, &(d, f)) in s.path.iter().enumerate() {
                if pi > 0 {
                    out.push(',');
                }
                out.push('"');
                push_hex_digits(out, u64::from(d), 2, false);
                out.push('.');
                push_u64_dec(out, u64::from(f));
                out.push('"');
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
}

/// Streams the complete `iommu::status_json()` response directly into `out`.
pub fn write_iommu_status_json_into(
    hdr: &IommuStatusHeaderView,
    amd: Result<&IommuAmdViView<'_>, &str>,
    vtd: Result<&IommuVtdView<'_>, &str>,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 1024);
    match amd {
        Ok(info) => {
            out.push_str("{\"ok\":true,\"backend\":\"amd-vi\",\"amd_vi_present\":true,\"intel_vtd_present\":");
            push_bool(out, vtd.is_ok());
            out.push_str(",\"busy\":");
            push_bool(out, hdr.busy);
            out.push_str(",\"active_driver_bdf\":");
            push_active_driver_bdf_json(out, hdr.active_driver_bdf);
            out.push_str(",\"quarantined\":");
            push_bool(out, hdr.quarantined);
            out.push_str(",\"driver_msi_active_slots\":");
            push_u64_dec(out, hdr.driver_msi_active_slots as u64);
            out.push_str(",\"driver_msi_quarantined_slots\":");
            push_u64_dec(out, hdr.driver_msi_quarantined_slots as u64);
            out.push_str(",\"ivrs_len\":");
            push_u64_dec(out, info.ivrs_len as u64);
            out.push_str(",\"ivhd_type\":\"");
            push_hex_prefixed_width(out, u64::from(info.ivhd_type), 4);
            out.push_str("\",\"devid\":\"");
            push_hex_prefixed_width(out, u64::from(info.devid), 6);
            out.push_str("\",\"cap_off\":\"");
            push_hex_prefixed_width(out, u64::from(info.cap_off), 4);
            out.push_str("\",\"mmio_base\":\"");
            push_hex_prefixed(out, info.mmio_base);
            out.push_str("\",\"va_bits\":");
            push_u64_dec(out, u64::from(info.va_bits));
            out.push_str(",\"pa_bits\":");
            push_u64_dec(out, u64::from(info.pa_bits));
            out.push_str(",\"efr_sup\":");
            push_bool(out, info.efr_supported);
            out.push_str(",\"ctrl\":\"");
            push_hex_prefixed(out, info.ctrl);
            out.push_str("\",\"status\":\"");
            push_hex_prefixed(out, info.status);
            out.push_str("\",\"efr\":\"");
            push_hex_prefixed(out, info.efr);
            out.push_str("\",\"gpu_funcs\":[");
            for (fi, f) in info.gpu_funcs.iter().enumerate() {
                if fi > 0 {
                    out.push(',');
                }
                out.push_str("{\"bdf\":\"");
                push_pci_bdf(out, f.bus, f.dev, f.func);
                out.push_str("\",\"devid\":\"");
                push_hex_prefixed_width(out, u64::from(f.devid), 6);
                out.push_str("\",\"id\":\"");
                push_pci_id(out, f.vendor, f.device);
                out.push_str("\",\"flr\":");
                push_bool(out, f.flr_supported);
                out.push('}');
            }
            out.push_str("],\"intel_vtd\":");
            match vtd {
                Ok(v) => write_iommu_vtd_info_json_into(v, out),
                Err(_) => out.push_str("null"),
            }
            out.push_str("}\n");
        }
        Err(amd_err) => match vtd {
            Ok(v) => {
                out.push_str("{\"ok\":true,\"backend\":\"intel-vtd\",\"amd_vi_present\":false,\"intel_vtd_present\":true,\"busy\":");
                push_bool(out, hdr.busy);
                out.push_str(",\"active_driver_bdf\":");
                push_active_driver_bdf_json(out, hdr.active_driver_bdf);
                out.push_str(",\"quarantined\":");
                push_bool(out, hdr.quarantined);
                out.push_str(",\"driver_msi_active_slots\":");
                push_u64_dec(out, hdr.driver_msi_active_slots as u64);
                out.push_str(",\"driver_msi_quarantined_slots\":");
                push_u64_dec(out, hdr.driver_msi_quarantined_slots as u64);
                out.push_str(",\"intel_vtd\":");
                write_iommu_vtd_info_json_into(v, out);
                out.push_str(",\"amd_error\":\"");
                push_json_sanitized(out, amd_err);
                out.push_str("\"}\n");
            }
            Err(vtd_err) => {
                out.push_str("{\"ok\":false,\"backend\":\"none\",\"amd_vi_present\":false,\"intel_vtd_present\":false,\"busy\":");
                push_bool(out, hdr.busy);
                out.push_str(",\"active_driver_bdf\":");
                push_active_driver_bdf_json(out, hdr.active_driver_bdf);
                out.push_str(",\"quarantined\":");
                push_bool(out, hdr.quarantined);
                out.push_str(",\"driver_msi_active_slots\":");
                push_u64_dec(out, hdr.driver_msi_active_slots as u64);
                out.push_str(",\"driver_msi_quarantined_slots\":");
                push_u64_dec(out, hdr.driver_msi_quarantined_slots as u64);
                out.push_str(",\"intel_vtd\":null,\"error\":\"");
                push_json_sanitized(out, amd_err);
                out.push_str("; ");
                push_json_sanitized(out, vtd_err);
                out.push_str("\"}\n");
            }
        },
    }
}

/// Streams `iommu::driver_domain_roundtrip_probe` JSON directly into `out`.
pub fn write_iommu_driver_probe_json_into(view: &IommuDriverProbeView<'_>, out: &mut String) {
    out.clear();
    ensure_spare(out, 768 + view.backend.len());
    out.push_str("{\"ok\":");
    push_bool(out, view.ok);
    out.push_str(",\"iommu_backend\":\"");
    out.push_str(view.backend);
    out.push_str("\",\"bdf\":\"");
    push_pci_bdf(out, view.bdf.0, view.bdf.1, view.bdf.2);
    out.push_str("\",\"id\":\"");
    push_pci_id(out, view.pci_id.0, view.pci_id.1);
    out.push_str("\",\"bar0\":\"");
    push_hex_prefixed(out, view.bar0);
    out.push_str("\",\"edu_id\":\"");
    push_hex_prefixed_width(out, u64::from(view.edu_id), 10);
    out.push_str("\",\"liveness_ok\":");
    push_bool(out, view.liveness_ok);
    out.push_str(",\"domid\":");
    push_u64_dec(out, u64::from(view.domid));
    out.push_str(",\"iova_base\":\"");
    push_hex_prefixed(out, view.iova_base);
    out.push_str("\",\"mapped_pa\":\"");
    push_hex_prefixed(out, view.mapped_pa);
    out.push_str("\",\"canary_pa\":\"");
    push_hex_prefixed(out, view.canary_pa);
    out.push_str("\",\"dma_to_dev_ok\":");
    push_bool(out, view.dma_to_dev_ok);
    out.push_str(",\"dma_from_dev_ok\":");
    push_bool(out, view.dma_from_dev_ok);
    out.push_str(",\"mapped_dma_ok\":");
    push_bool(out, view.mapped_dma_ok);
    out.push_str(",\"evts_after_mapped\":");
    push_u64_dec(out, u64::from(view.evts_after_mapped));
    out.push_str(",\"oob_dma_idle\":");
    push_bool(out, view.oob_dma_idle);
    out.push_str(",\"canary_intact\":");
    push_bool(out, view.canary_intact);
    out.push_str(",\"oob_fault_logged\":");
    push_bool(out, view.oob_fault_logged);
    out.push_str(",\"window\":");
    match view.window {
        IommuWindowProbeView::Outcome {
            read_ok,
            write_refused,
            closed,
            read_after_close_refused,
        } => {
            out.push_str("{\"read_ok\":");
            push_bool(out, read_ok);
            out.push_str(",\"write_refused\":");
            push_bool(out, write_refused);
            out.push_str(",\"closed\":");
            push_bool(out, closed);
            out.push_str(",\"read_after_close_refused\":");
            push_bool(out, read_after_close_refused);
            out.push('}');
        }
        IommuWindowProbeView::Error(why) => {
            out.push('"');
            out.push_str(why);
            out.push('"');
        }
        IommuWindowProbeView::NotRun => out.push_str("null"),
    }
    out.push_str(",\"evt_count\":");
    push_u64_dec(out, u64::from(view.evt_count));
    out.push_str(",\"first_evt\":");
    push_evt_quad_json(out, view.first_evt);
    out.push_str(",\"attach_wait_ok\":");
    push_bool(out, view.attach_wait_ok);
    out.push_str(",\"detach_wait_ok\":");
    push_bool(out, view.detach_wait_ok);
    out.push_str(",\"quiesce_ok\":");
    push_bool(out, view.quiesce_ok);
    out.push_str(",\"cmd_restored\":");
    push_bool(out, view.cmd_restored);
    out.push_str(",\"ram_reusable\":");
    push_bool(out, view.ram_reusable);
    out.push_str(",\"quarantined\":");
    push_bool(out, view.quarantined);
    out.push_str("}\n");
}

/// Streams `iommu::handoff_gpu_roundtrip` JSON directly into `out`.
pub fn write_iommu_handoff_json_into(view: &IommuHandoffView<'_>, out: &mut String) {
    out.clear();
    ensure_spare(
        out,
        512 + view.devids.len() * 10 + view.unload_note.len() + view.reinit_note.len(),
    );
    out.push_str("{\"ok\":");
    push_bool(out, view.ok);
    out.push_str(",\"was_ready\":");
    push_bool(out, view.was_ready);
    out.push_str(",\"mmio_base\":\"");
    push_hex_prefixed(out, view.mmio_base);
    out.push_str("\",\"domid\":");
    push_u64_dec(out, u64::from(view.domid));
    out.push_str(",\"mapped_mib\":");
    push_u64_dec(out, view.mapped_mib as u64);
    out.push_str(",\"devids\":[");
    for (i, &d) in view.devids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_hex_prefixed_width(out, u64::from(d), 6);
        out.push('"');
    }
    out.push_str("],\"attach_wait_ok\":");
    push_bool(out, view.attach_wait_ok);
    out.push_str(",\"detach_wait_ok\":");
    push_bool(out, view.detach_wait_ok);
    out.push_str(",\"quiesce_ok\":");
    push_bool(out, view.quiesce_ok);
    out.push_str(",\"flr_attempted\":");
    push_u64_dec(out, view.flr_attempted as u64);
    out.push_str(",\"flr_ok\":");
    push_bool(out, view.flr_ok);
    out.push_str(",\"cmd_restored\":");
    push_bool(out, view.cmd_restored);
    out.push_str(",\"ram_reusable\":");
    push_bool(out, view.ram_reusable);
    out.push_str(",\"quarantined\":");
    push_bool(out, view.quarantined);
    out.push_str(",\"evt_count\":");
    push_u64_dec(out, u64::from(view.evt_count));
    out.push_str(",\"first_evt\":");
    push_evt_quad_json(out, view.first_evt);
    out.push_str(",\"unload_ms\":");
    push_u64_dec(out, view.unload_ms);
    out.push_str(",\"unload\":\"");
    push_json_sanitized(out, view.unload_note);
    out.push_str("\",\"flr_done\":");
    push_bool(out, view.flr_id.is_some());
    out.push_str(",\"flr_id\":\"");
    if let Some((v, d)) = view.flr_id {
        push_pci_id(out, v, d);
    }
    out.push_str("\",\"flr_ms\":");
    push_u64_dec(out, view.flr_ms);
    out.push_str(",\"flr_tp_cleared\":");
    push_bool(out, view.flr_tp_cleared);
    out.push_str(",\"boot0_after_flr\":\"");
    push_hex_prefixed_width(out, u64::from(view.boot0_after_flr), 10);
    out.push_str("\",\"gfw_ok\":");
    push_bool(out, view.gfw_ok);
    out.push_str(",\"gfw_ms\":");
    push_u64_dec(out, view.gfw_ms);
    out.push_str(",\"reinit_ok\":");
    push_bool(out, view.reinit_ok);
    out.push_str(",\"reinit_ms\":");
    push_u64_dec(out, view.reinit_ms);
    out.push_str(",\"reinit\":\"");
    push_json_sanitized(out, view.reinit_note);
    out.push_str("\",\"arena_bytes_after\":");
    push_u64_dec(out, view.arena_bytes_after as u64);
    out.push_str("}\n");
}

/// Formats `"{prefix}{bus:02x}:{dev:02x}.{func}{suffix}"` directly into `out`.
pub fn write_pci_bdf_error_into(prefix: &str, bdf: (u8, u8, u8), suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + 10 + suffix.len());
    out.push_str(prefix);
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(suffix);
}

/// Formats `"PCI {bdf} {mid}{bar_index}{suffix}"` directly into `out`.
pub fn write_pci_bar_error_into(
    bdf: (u8, u8, u8),
    mid: &str,
    bar_index: u8,
    suffix: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 20 + mid.len() + suffix.len());
    out.push_str("PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push(' ');
    out.push_str(mid);
    push_u64_dec(out, u64::from(bar_index));
    out.push_str(suffix);
}

/// Formats `"PCI {bdf} MSI-X {label} end {end:#x} exceeds BAR{bir} size {size:#x}"` into `out`.
pub fn write_pci_msix_bounds_err_into(
    bdf: (u8, u8, u8),
    label: &str,
    end: u64,
    bir: u8,
    size: u64,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 96 + label.len());
    out.push_str("PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" MSI-X ");
    out.push_str(label);
    out.push_str(" end ");
    push_hex_prefixed(out, end);
    out.push_str(" exceeds BAR");
    push_u64_dec(out, u64::from(bir));
    out.push_str(" size ");
    push_hex_prefixed(out, size);
}

/// Formats `"map PCI {bdf} MSI-X BAR{bir} @{phys:#x}: {err}"` into `out`.
pub fn write_pci_msix_map_err_into(
    bdf: (u8, u8, u8),
    bir: u8,
    phys: u64,
    err: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 64 + err.len());
    out.push_str("map PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" MSI-X BAR");
    push_u64_dec(out, u64::from(bir));
    out.push_str(" @");
    push_hex_prefixed(out, phys);
    out.push_str(": ");
    out.push_str(err);
}

/// Formats `"PCI {bdf} BAR{bar} invalid geometry base={base:#x} size={size:#x}"` into `out`.
pub fn write_pci_bar_geometry_err_into(
    bdf: (u8, u8, u8),
    bar_index: u8,
    base: u64,
    size: u64,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" BAR");
    push_u64_dec(out, u64::from(bar_index));
    out.push_str(" invalid geometry base=");
    push_hex_prefixed(out, base);
    out.push_str(" size=");
    push_hex_prefixed(out, size);
}

/// Formats `"PCI {bdf} BAR{bar} unsupported MMIO type {bar_type}"` into `out`.
pub fn write_pci_bar_type_err_into(
    bdf: (u8, u8, u8),
    bar_index: u8,
    bar_type: u32,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 64);
    out.push_str("PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" BAR");
    push_u64_dec(out, u64::from(bar_index));
    out.push_str(" unsupported MMIO type ");
    push_u64_dec(out, u64::from(bar_type));
}

/// Formats `"PCI {bdf} is {got}, expected {expected}"` into `out`.
pub fn write_pci_vid_did_mismatch_into(
    bdf: (u8, u8, u8),
    got: (u16, u16),
    expected: (u16, u16),
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 56);
    out.push_str("PCI ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" is ");
    push_pci_id(out, got.0, got.1);
    out.push_str(", expected ");
    push_pci_id(out, expected.0, expected.1);
}

/// Formats `"driver_probe supports QEMU edu (1234:11e8), got {vid:04x}:{did:04x} at {bdf}"`.
pub fn write_pci_edu_mismatch_into(bdf: (u8, u8, u8), vendor: u16, device: u16, out: &mut String) {
    out.clear();
    ensure_spare(out, 80);
    out.push_str("driver_probe supports QEMU edu (1234:11e8), got ");
    push_pci_id(out, vendor, device);
    out.push_str(" at ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
}

/// Formats `"{prefix}{val:#x}{suffix}"` directly into `out`.
pub fn write_iommu_hex_err_into(prefix: &str, val: u64, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + 18 + suffix.len());
    out.push_str(prefix);
    push_hex_prefixed(out, val);
    out.push_str(suffix);
}

/// Formats `"{prefix}{val:#x}: {err}"` directly into `out`.
pub fn write_iommu_map_err_into(prefix: &str, addr: u64, err: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + 20 + err.len());
    out.push_str(prefix);
    push_hex_prefixed(out, addr);
    out.push_str(": ");
    out.push_str(err);
}

/// Formats `"IVHD device {bdf} vendor {vendor:#06x} != 0x1022"` into `out`.
pub fn write_iommu_ivhd_vendor_err_into(bdf: (u8, u8, u8), vendor: u16, out: &mut String) {
    out.clear();
    ensure_spare(out, 56);
    out.push_str("IVHD device ");
    push_pci_bdf(out, bdf.0, bdf.1, bdf.2);
    out.push_str(" vendor ");
    push_hex_prefixed_width(out, u64::from(vendor), 6);
    out.push_str(" != 0x1022");
}

/// Formats `"IVHD cap @{cap_off:#x} id {cap_id:#04x} != 0x0f"` into `out`.
pub fn write_iommu_ivhd_cap_err_into(cap_off: u8, cap_id: u8, out: &mut String) {
    out.clear();
    ensure_spare(out, 48);
    out.push_str("IVHD cap @");
    push_hex_prefixed(out, u64::from(cap_off));
    out.push_str(" id ");
    push_hex_prefixed_width(out, u64::from(cap_id), 4);
    out.push_str(" != 0x0f");
}

/// Formats `"Intel VT-d DRHD @{base:#x} unresponsive (ver={ver:#x} cap={cap:#x})"` into `out`.
pub fn write_iommu_vtd_unresponsive_err_into(base: u64, ver: u32, cap: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("Intel VT-d DRHD @");
    push_hex_prefixed(out, base);
    out.push_str(" unresponsive (ver=");
    push_hex_prefixed(out, u64::from(ver));
    out.push_str(" cap=");
    push_hex_prefixed(out, cap);
    out.push(')');
}

/// Formats `"AMD-Vi guest RAM GPA end ({max_gpa:#x}) exceeds IO page table capacity ({cap:#x})"`.
pub fn write_iommu_gpa_capacity_err_into(max_gpa: u64, max_iopt: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, 112);
    out.push_str("AMD-Vi guest RAM GPA end (");
    push_hex_prefixed(out, max_gpa);
    out.push_str(") exceeds IO page table capacity (");
    push_hex_prefixed(out, max_iopt);
    out.push(')');
}

/// Formats `"{prefix}{val}{suffix}"` directly into `out`.
pub fn write_u64_framed_err_into(prefix: &str, val: u64, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + 20 + suffix.len());
    out.push_str(prefix);
    push_u64_dec(out, val);
    out.push_str(suffix);
}

// ============================================================================
// 4. USB ADB Transport & CLI Formatters
// ============================================================================

/// Formats `"vol{vol_idx}:{suffix}"` directly into `out`.
pub fn write_adb_ext4_vol_path_into(vol_idx: usize, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 24 + suffix.len());
    out.push_str("vol");
    push_u64_dec(out, vol_idx as u64);
    out.push(':');
    out.push_str(suffix);
}

/// Formats `"vol{vol_idx}:/home/{user}/.android/adbkey"` directly into `out`.
pub fn write_adb_home_key_path_into(vol_idx: usize, user: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 48 + user.len());
    out.push_str("vol");
    push_u64_dec(out, vol_idx as u64);
    out.push_str(":/home/");
    out.push_str(user);
    out.push_str("/.android/adbkey");
}

/// Formats `"{prefix}{rest}"` into a 255-byte stack buffer when it fits, returning `None` if
/// longer than 255 bytes.
pub fn format_adb_dest_stack<'a>(
    prefix: &str,
    rest: &str,
    buf: &'a mut [u8; 255],
) -> Option<&'a str> {
    let total = prefix.len().checked_add(rest.len())?;
    if total > buf.len() {
        return None;
    }
    buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
    buf[prefix.len()..total].copy_from_slice(rest.as_bytes());
    core::str::from_utf8(&buf[..total]).ok()
}

/// Formats `"USB ADB read_exact timed out ({got}/{len} bytes)"` into `out`.
pub fn write_adb_read_timeout_err_into(got: usize, len: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("USB ADB read_exact timed out (");
    push_u64_dec(out, got as u64);
    out.push('/');
    push_u64_dec(out, len as u64);
    out.push_str(" bytes)");
}

/// Formats `"ADB CNXN handshake timed out (tokens={tokens} sigs={sigs})"` into `out`.
pub fn write_adb_cnxn_timeout_err_into(tokens: u32, sigs: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("ADB CNXN handshake timed out (tokens=");
    push_u64_dec(out, u64::from(tokens));
    out.push_str(" sigs=");
    push_u64_dec(out, sigs as u64);
    out.push(')');
}

/// Formats `"awaiting USB debugging authorization tap on device (key={src}, tried {sigs} sig(s))"`.
pub fn write_adb_auth_wait_err_into(src: &str, sigs: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 88 + src.len());
    out.push_str("awaiting USB debugging authorization tap on device (key=");
    out.push_str(src);
    out.push_str(", tried ");
    push_u64_dec(out, sigs as u64);
    out.push_str(" sig(s))");
}

/// Formats `"{err} (tokens={tokens} sigs={sigs} sent_pub={sent_pub})"` into `out`.
pub fn write_adb_cnxn_recv_err_into(
    err: &str,
    tokens: u32,
    sigs: usize,
    sent_pub: bool,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 56 + err.len());
    out.push_str(err);
    out.push_str(" (tokens=");
    push_u64_dec(out, u64::from(tokens));
    out.push_str(" sigs=");
    push_u64_dec(out, sigs as u64);
    out.push_str(" sent_pub=");
    push_bool(out, sent_pub);
    out.push(')');
}

/// Formats `"unexpected ADB command {cmd:#010x} during CNXN"` into `out`.
pub fn write_adb_unexpected_cmd_err_into(cmd: u32, out: &mut String) {
    out.clear();
    ensure_spare(out, 52);
    out.push_str("unexpected ADB command ");
    push_hex_prefixed_width(out, u64::from(cmd), 10);
    out.push_str(" during CNXN");
}

/// Formats `adb devices` / `adb status` output directly into `out`.
pub fn write_adb_devices_line_into(
    serial: &str,
    vendor: u16,
    product: u16,
    connected: bool,
    composite_ncm: bool,
    banner: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 96 + serial.len() + banner.len());
    out.push_str("List of devices attached\n");
    if serial.is_empty() {
        push_pci_id(out, vendor, product);
    } else {
        out.push_str(serial);
    }
    out.push('\t');
    out.push_str(if connected { "device" } else { "unauthorized" });
    out.push_str("\tusb:");
    push_pci_id(out, vendor, product);
    out.push_str(" ncm=");
    push_bool(out, composite_ncm);
    out.push(' ');
    out.push_str(banner);
}

/// Formats `"Pushed {bytes} bytes: {src} -> {dst}"` into `out`.
pub fn write_adb_pushed_summary_into(bytes: usize, src: &str, dst: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 44 + src.len() + dst.len());
    out.push_str("Pushed ");
    push_u64_dec(out, bytes as u64);
    out.push_str(" bytes: ");
    out.push_str(src);
    out.push_str(" -> ");
    out.push_str(dst);
}

/// Formats `"Uploaded {bytes} bytes\n{shell_out}"` into `out`.
pub fn write_adb_uploaded_summary_into(bytes: usize, shell_out: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 36 + shell_out.len());
    out.push_str("Uploaded ");
    push_u64_dec(out, bytes as u64);
    out.push_str(" bytes\n");
    out.push_str(shell_out);
}

/// Builds the `adb logcat` shell command directly into `out`.
pub fn write_adb_logcat_cmd_into(rest: &str, out: &mut String) {
    out.clear();
    if rest.is_empty() {
        out.push_str("logcat -d -t 80");
    } else if rest.contains("-d") {
        ensure_spare(out, 7 + rest.len());
        out.push_str("logcat ");
        out.push_str(rest);
    } else {
        ensure_spare(out, 10 + rest.len());
        out.push_str("logcat -d ");
        out.push_str(rest);
    }
}

/// Builds the `adb launch` shell command directly into `out`.
pub fn write_adb_launch_cmd_into(rest: &str, out: &mut String) {
    out.clear();
    if rest.contains('/') {
        ensure_spare(out, 12 + rest.len());
        out.push_str("am start -n ");
        out.push_str(rest);
    } else {
        ensure_spare(out, 52 + rest.len());
        out.push_str("monkey -p ");
        out.push_str(rest);
        out.push_str(" -c android.intent.category.LAUNCHER 1");
    }
}

// ============================================================================
// 5. Silicon Forensics Decoders & Zero-Alloc Report Builders
// ============================================================================

/// Formats the human-readable UEFI BootOrder report directly into `out`.
pub fn write_uefi_boot_entries_report_into<'a>(
    boot_current: u16,
    entries: impl ExactSizeIterator<Item = (u16, bool, &'a str)>,
    out: &mut String,
) {
    out.clear();
    if entries.len() == 0 {
        ensure_spare(out, 64);
        out.push_str("UEFI BootCurrent=");
        push_hex_digits(out, u64::from(boot_current), 4, true);
        out.push_str(" (no BootOrder entries exported)");
        return;
    }
    ensure_spare(out, 64 + entries.len() * 48);
    out.push_str("UEFI Boot Entries (BootCurrent=");
    push_hex_digits(out, u64::from(boot_current), 4, true);
    out.push_str("):\n");
    for (id, active, name) in entries {
        out.push_str("  Boot");
        push_hex_digits(out, u64::from(id), 4, true);
        out.push(if active { '*' } else { ' ' });
        out.push(' ');
        out.push_str(name);
        if id == boot_current {
            out.push_str(" [CURRENT]");
        }
        out.push('\n');
    }
}

/// Decodes a 16-bit x86/AMD MCA error code into its coarse hardware subsystem category.
pub const fn decode_mca_err_code(code: u16) -> &'static str {
    if code == 0 {
        return "none";
    }
    if (code & 0xFF00) == 0x0400 {
        return "internal-timer/unclassified";
    }
    if (code & 0xF800) == 0x0800 {
        return "bus/interconnect";
    }
    if (code & 0xFF80) == 0x0080 {
        return "memory-controller";
    }
    if (code & 0xFF00) == 0x0100 {
        return "cache-hierarchy";
    }
    if (code & 0xFFF0) == 0x0010 {
        return "TLB";
    }
    "hw-error"
}

/// Snapshot of one valid MCA/SMCA crash bank MSR reading.
#[derive(Clone, Copy, Debug)]
pub struct McaBankSample {
    /// MCA bank index (`0..32`).
    pub bank: usize,
    /// Raw `MCi_STATUS` register value.
    pub status: u64,
    /// Raw `MCi_ADDR` register value (used when bit 58 `ADDRV` is set).
    pub addr: u64,
    /// Raw `MCi_MISC` register value (used when bit 59 `MISCV` is set).
    pub misc: u64,
}

/// Writes the MCA crash-bank report header into `out`.
pub fn write_mca_header_into(
    bank_count: usize,
    arch_label: &str,
    mcg_cap: u64,
    mcg_status: u64,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 128 + arch_label.len());
    out.push_str("CPU MCA Crash-Bank Forensics (");
    push_u64_dec(out, bank_count as u64);
    out.push_str(" banks, ");
    out.push_str(arch_label);
    out.push_str(", MCG_CAP=");
    push_hex_prefixed(out, mcg_cap);
    out.push_str(", MCG_STATUS=");
    push_hex_prefixed(out, mcg_status);
    out.push_str("):\n");
}

/// Appends one valid MCA crash bank line onto `out`.
pub fn push_mca_bank_line(sample: McaBankSample, out: &mut String) {
    let st = sample.status;
    let over = (st & (1u64 << 62)) != 0;
    let uc = (st & (1u64 << 61)) != 0;
    let en = (st & (1u64 << 60)) != 0;
    let miscv = (st & (1u64 << 59)) != 0;
    let addrv = (st & (1u64 << 58)) != 0;
    let pcc = (st & (1u64 << 57)) != 0;
    let mca_code = (st & 0xFFFF) as u16;
    let ext_code = ((st >> 16) & 0xFFFF) as u16;

    ensure_spare(out, 160);
    out.push_str("  [bank ");
    if sample.bank < 10 {
        out.push('0');
    }
    push_u64_dec(out, sample.bank as u64);
    out.push_str("] ");
    out.push_str(if uc { "UNCORRECTED" } else { "corrected" });
    out.push_str(" status=");
    push_hex_prefixed_width(out, st, 18);
    out.push_str(" code=");
    push_hex_prefixed_width(out, u64::from(mca_code), 6);
    out.push('(');
    out.push_str(decode_mca_err_code(mca_code));
    out.push_str(") ext=");
    push_hex_prefixed_width(out, u64::from(ext_code), 6);
    out.push_str(" flags=");
    if over {
        out.push_str("OVER ");
    }
    if en {
        out.push_str("EN ");
    }
    if pcc {
        out.push_str("PCC ");
    }
    if addrv {
        out.push_str("ADDRV");
    }
    if addrv {
        out.push_str(" addr=");
        push_hex_prefixed(out, sample.addr);
    }
    if miscv {
        out.push_str(" misc=");
        push_hex_prefixed(out, sample.misc);
    }
    out.push('\n');
}

/// Appends the MCA summary footer onto `out`.
pub fn push_mca_footer(active_lines: usize, valid_cnt: usize, uc_cnt: usize, out: &mut String) {
    if active_lines == 0 {
        out.push_str("  All MCA banks clean (0 logged machine-check errors)\n");
    } else {
        ensure_spare(out, 72);
        out.push_str("  Summary: ");
        push_u64_dec(out, valid_cnt as u64);
        out.push_str(" valid bank(s), ");
        push_u64_dec(out, uc_cnt as u64);
        out.push_str(" uncorrected error(s)\n");
    }
}

/// Maps a PCIe link speed code (`1..=6`) to its human-readable generation label.
pub const fn pcie_gen_str(speed: u8) -> &'static str {
    match speed {
        1 => "Gen1(2.5GT)",
        2 => "Gen2(5GT)",
        3 => "Gen3(8GT)",
        4 => "Gen4(16GT)",
        5 => "Gen5(32GT)",
        6 => "Gen6(64GT)",
        _ => "Gen?",
    }
}

/// Snapshot of one audited PCIe endpoint or flagged bridge.
#[derive(Clone, Copy, Debug)]
pub struct PcieAuditDeviceView<'a> {
    /// Severity tag (`"OK"`, `"DEGRADED"`, or `"ERR"`).
    pub tag: &'a str,
    /// PCI `(bus, dev, func)`.
    pub bdf: (u8, u8, u8),
    /// PCI `(vendor, device)`.
    pub pci_id: (u16, u16),
    /// PCI `(class, subclass)`.
    pub class_sub: (u8, u8),
    /// Current negotiated PCIe speed code.
    pub cur_speed: u8,
    /// Current negotiated PCIe lane width.
    pub cur_width: u8,
    /// Maximum capable PCIe speed code.
    pub max_speed: u8,
    /// Maximum capable PCIe lane width.
    pub max_width: u8,
    /// PCIe `DevStatus` error bits (`0..=0xF`).
    pub dev_err_bits: u16,
    /// Optional Extended Capability AER `(uncorrectable, correctable)` registers.
    pub aer: Option<(u32, u32)>,
}

/// Writes the PCIe link health & AER audit header into `out`.
pub fn write_pcie_audit_header_into(pci_count: usize, ecam_base: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("PCIe Link Health & AER Audit (");
    push_u64_dec(out, pci_count as u64);
    out.push_str(" PCI devices, ECAM=");
    if ecam_base != 0 {
        push_hex_prefixed(out, ecam_base);
    } else {
        out.push_str("none");
    }
    out.push_str("):\n");
}

/// Appends one PCIe audit device line onto `out`, preserving 8-char left-aligned tag padding.
pub fn push_pcie_audit_device_line(dev: &PcieAuditDeviceView<'_>, out: &mut String) {
    ensure_spare(out, 144);
    out.push_str("  [");
    out.push_str(dev.tag);
    for _ in dev.tag.len()..8 {
        out.push(' ');
    }
    out.push_str("] ");
    push_pci_bdf(out, dev.bdf.0, dev.bdf.1, dev.bdf.2);
    out.push(' ');
    push_pci_id(out, dev.pci_id.0, dev.pci_id.1);
    out.push_str(" cls=");
    push_hex_digits(out, u64::from(dev.class_sub.0), 2, false);
    out.push(':');
    push_hex_digits(out, u64::from(dev.class_sub.1), 2, false);
    out.push_str(" link=");
    out.push_str(pcie_gen_str(dev.cur_speed));
    out.push_str(" x");
    push_u64_dec(out, u64::from(dev.cur_width));
    out.push_str(" (max ");
    out.push_str(pcie_gen_str(dev.max_speed));
    out.push_str(" x");
    push_u64_dec(out, u64::from(dev.max_width));
    out.push(')');
    if dev.dev_err_bits != 0 {
        out.push_str(" dev_sta=");
        push_hex_prefixed(out, u64::from(dev.dev_err_bits));
    }
    if let Some((u, c)) = dev.aer
        && (u != 0 || c != 0)
    {
        out.push_str(" AER(uc=");
        push_hex_prefixed(out, u64::from(u));
        out.push_str(",ce=");
        push_hex_prefixed(out, u64::from(c));
        out.push(')');
    }
    out.push('\n');
}

/// Appends the PCIe audit summary footer onto `out`.
pub fn push_pcie_audit_footer(pcie_count: usize, issues: usize, out: &mut String) {
    ensure_spare(out, 72);
    out.push_str("  Summary: ");
    push_u64_dec(out, pcie_count as u64);
    out.push_str(" PCIe device(s) audited, ");
    push_u64_dec(out, issues as u64);
    out.push_str(" link/AER issue(s)\n");
}

/// Looks up the 1-based NUL-terminated SMBIOS string at `idx` inside one SMBIOS structure slice.
pub fn smbios_string(table: &[u8], struct_len: usize, idx: u8) -> &str {
    if idx == 0 || struct_len >= table.len() {
        return "";
    }
    let mut cur = 1u8;
    let mut pos = struct_len;
    while pos < table.len() {
        if table[pos] == 0 {
            break;
        }
        let start = pos;
        while pos < table.len() && table[pos] != 0 {
            pos += 1;
        }
        if cur == idx {
            return core::str::from_utf8(&table[start..pos])
                .unwrap_or("")
                .trim();
        }
        cur = cur.saturating_add(1);
        pos += 1;
    }
    ""
}

/// Maps an SMBIOS Type-17 memory type byte to its DRAM generation label.
pub const fn smbios_mem_type(t: u8) -> &'static str {
    match t {
        0x12 => "DDR",
        0x13 => "DDR2",
        0x18 => "DDR3",
        0x1A => "DDR4",
        0x1B => "LPDDR",
        0x1C => "LPDDR2",
        0x1D => "LPDDR3",
        0x1E => "LPDDR4",
        0x22 => "DDR5",
        0x23 => "LPDDR5",
        _ => "RAM",
    }
}

/// Formats `"SMBIOS: unknown anchor @ {ep_addr:#x}"` directly into `out`.
pub fn write_smbios_unknown_anchor_into(ep_addr: u64, out: &mut String) {
    write_iommu_hex_err_into("SMBIOS: unknown anchor @ ", ep_addr, "", out);
}

/// Parses SMBIOS 2.1/3.0 structure table bytes (Types 0, 1, 2, 17, 127) and formats the hardware
/// and DIMM inventory report directly into `out` with zero intermediate heap allocations.
pub fn parse_smbios_tables_report_into(ver_maj: u8, ver_min: u8, raw: &[u8], out: &mut String) {
    out.clear();
    ensure_spare(out, 512);
    out.push_str("SMBIOS v");
    push_u64_dec(out, u64::from(ver_maj));
    out.push('.');
    push_u64_dec(out, u64::from(ver_min));
    out.push_str(" Hardware & DIMM Inventory:\n");

    let mut dimms_populated = 0usize;
    let mut dimms_total = 0usize;
    let mut off = 0usize;

    while off + 4 <= raw.len() {
        let ty = raw[off];
        let len = raw[off + 1] as usize;
        if len < 4 || off + len > raw.len() {
            break;
        }
        let mut end = off + len;
        while end + 1 < raw.len() {
            if raw[end] == 0 && raw[end + 1] == 0 {
                end += 2;
                break;
            }
            end += 1;
        }
        if end > raw.len() {
            break;
        }
        let entry = &raw[off..end];
        match ty {
            0 if len >= 9 => {
                let vendor = smbios_string(entry, len, entry[4]);
                let ver = smbios_string(entry, len, entry[5]);
                let date = smbios_string(entry, len, entry[8]);
                ensure_spare(out, 28 + vendor.len() + ver.len() + date.len());
                out.push_str("  BIOS: ");
                out.push_str(vendor);
                out.push_str(" ver='");
                out.push_str(ver);
                out.push_str("' date='");
                out.push_str(date);
                out.push_str("'\n");
            }
            1 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                let ver = smbios_string(entry, len, entry[6]);
                ensure_spare(out, 24 + mfg.len() + prod.len() + ver.len());
                out.push_str("  System: ");
                out.push_str(mfg);
                out.push_str(" '");
                out.push_str(prod);
                out.push_str("' (");
                out.push_str(ver);
                out.push_str(")\n");
            }
            2 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                ensure_spare(out, 18 + mfg.len() + prod.len());
                out.push_str("  Board: ");
                out.push_str(mfg);
                out.push_str(" '");
                out.push_str(prod);
                out.push_str("'\n");
            }
            17 if len >= 21 => {
                dimms_total += 1;
                let size_raw = u16::from_le_bytes([entry[12], entry[13]]);
                let size_mib: u64 = if size_raw == 0 || size_raw == 0xFFFF {
                    0
                } else if size_raw == 0x7FFF && len >= 32 {
                    u64::from(u32::from_le_bytes([
                        entry[28], entry[29], entry[30], entry[31],
                    ]))
                } else if (size_raw & 0x8000) != 0 {
                    u64::from(size_raw & 0x7FFF) / 1024
                } else {
                    u64::from(size_raw)
                };
                let loc = smbios_string(entry, len, entry[16]);
                let bank = smbios_string(entry, len, entry[17]);
                let mtype = smbios_mem_type(entry[18]);
                let speed = if len >= 23 {
                    u16::from_le_bytes([entry[21], entry[22]])
                } else {
                    0
                };
                let cfg_speed = if len >= 34 {
                    u16::from_le_bytes([entry[32], entry[33]])
                } else {
                    speed
                };
                let mfg = if len >= 24 {
                    smbios_string(entry, len, entry[23])
                } else {
                    ""
                };
                let part = if len >= 27 {
                    smbios_string(entry, len, entry[26])
                } else {
                    ""
                };
                if size_mib > 0 {
                    dimms_populated += 1;
                    ensure_spare(
                        out,
                        72 + loc.len() + bank.len() + mtype.len() + mfg.len() + part.len(),
                    );
                    out.push_str("  DIMM [");
                    out.push_str(loc);
                    out.push_str(" / ");
                    out.push_str(bank);
                    out.push_str("]: ");
                    push_u64_dec(out, size_mib);
                    out.push_str(" MiB ");
                    out.push_str(mtype);
                    out.push(' ');
                    push_u64_dec(out, u64::from(speed));
                    out.push_str(" MT/s (cfg ");
                    push_u64_dec(out, u64::from(cfg_speed));
                    out.push_str(" MT/s) ");
                    out.push_str(mfg);
                    out.push(' ');
                    out.push_str(part);
                    out.push('\n');
                } else {
                    ensure_spare(out, 24 + loc.len() + bank.len());
                    out.push_str("  DIMM [");
                    out.push_str(loc);
                    out.push_str(" / ");
                    out.push_str(bank);
                    out.push_str("]: empty\n");
                }
            }
            127 => break,
            _ => {}
        }
        off = end;
    }
    ensure_spare(out, 48);
    out.push_str("  Memory slots: ");
    push_u64_dec(out, dimms_populated as u64);
    out.push('/');
    push_u64_dec(out, dimms_total as u64);
    out.push_str(" populated\n");
}

/// Borrowed parameters for formatting the multi-core DDR torture report.
#[derive(Clone, Copy, Debug)]
pub struct RamTortureReportView<'a> {
    /// Tested memory size in MiB.
    pub test_mib: usize,
    /// Starting physical address.
    pub base_phys: u64,
    /// Human-readable arena/scratch region label.
    pub region_label: &'a str,
    /// Number of physical CPU cores tested.
    pub cores: usize,
    /// Total observed memory errors.
    pub errs: u64,
    /// Elapsed milliseconds.
    pub elapsed_ms: u64,
    /// Aggregate bandwidth in tenths of GB/s.
    pub gb_s_x10: u64,
    /// First failing physical address (when `errs > 0`).
    pub first_err_phys: u64,
    /// Expected 64-bit word (when `errs > 0`).
    pub first_err_exp: u64,
    /// Observed 64-bit word (when `errs > 0`).
    pub first_err_got: u64,
}

/// Formats the multi-core DDR torture test report directly into `out`.
pub fn write_ram_torture_report_into(view: &RamTortureReportView<'_>, out: &mut String) {
    out.clear();
    ensure_spare(out, 256 + view.region_label.len());
    out.push_str("Multi-Core DDR Torture (");
    push_u64_dec(out, view.test_mib as u64);
    out.push_str(" MiB @ ");
    push_hex_prefixed(out, view.base_phys);
    out.push_str(", ");
    out.push_str(view.region_label);
    out.push_str(", ");
    push_u64_dec(out, view.cores as u64);
    out.push_str(" physical cores):\n  Result: ");
    out.push_str(if view.errs == 0 { "PASS" } else { "FAIL" });
    out.push_str(" (");
    push_u64_dec(out, view.errs);
    out.push_str(" errors) | 3-pass 6x-traffic in ");
    push_u64_dec(out, view.elapsed_ms);
    out.push_str(" ms | aggregate ");
    push_u64_dec(out, view.gb_s_x10 / 10);
    out.push('.');
    push_u64_dec(out, view.gb_s_x10 % 10);
    out.push_str(" GB/s\n");
    if view.errs > 0 {
        out.push_str("  First bit-flip @ phys ");
        push_hex_prefixed(out, view.first_err_phys);
        out.push_str(": expected=");
        push_hex_prefixed_width(out, view.first_err_exp, 18);
        out.push_str(" got=");
        push_hex_prefixed_width(out, view.first_err_got, 18);
        out.push('\n');
    }
}

/// Borrowed prioritized findings summary for `forensics::build_triage_report`.
#[derive(Clone, Copy, Debug)]
pub struct TriageSummaryView<'a> {
    /// CranOS release string.
    pub release: &'a str,
    /// Optional preformatted CPU thermal finding line.
    pub cpu_line: Option<&'a str>,
    /// Optional GPU temperature in degrees Celsius.
    pub gpu_temp_c: Option<i16>,
    /// Valid MCA crash bank count.
    pub mca_valid: usize,
    /// Uncorrected MCA crash bank count.
    pub mca_uc: usize,
    /// Whether processor clock check passed.
    pub clock_good: bool,
    /// Processor clock diagnostic string.
    pub clock_text: &'a str,
    /// Flagged PCIe link/AER issue count.
    pub pcie_issues: usize,
    /// Whether ACPI table checksums verified cleanly.
    pub acpi_ok: bool,
    /// Whether air-gap mode is active.
    pub airgap: bool,
    /// Optional active Ethernet summary line (when ready and not air-gapped).
    pub net_summary: Option<&'a str>,
    /// FAT32/ESP summary line.
    pub fat32_summary: &'a str,
    /// NTFS summary line.
    pub ntfs_summary: &'a str,
}

/// Streams the prioritized findings header section of `forensics::build_triage_report` into `out`.
pub fn write_triage_summary_into<'a>(
    view: &TriageSummaryView<'a>,
    nvme_alerts: impl Iterator<Item = &'a str>,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 512 + view.release.len() + view.clock_text.len());
    out.push_str("=== ");
    out.push_str(view.release);
    out.push_str(" Autonomous Bare-Metal Triage ===\nPrioritized Findings:\n");
    if let Some(line) = view.cpu_line {
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
    }
    if let Some(gt) = view.gpu_temp_c {
        if gt >= 88 {
            out.push_str("  [WARN] GPU temperature elevated: ");
        } else {
            out.push_str("  [OK] GPU thermal: ");
        }
        push_i64_dec(out, i64::from(gt));
        out.push_str(" C\n");
    }
    for alert in nvme_alerts {
        out.push_str("  ");
        out.push_str(alert);
        out.push('\n');
    }
    if view.mca_uc > 0 {
        out.push_str("  [CRITICAL] CPU MCA logged ");
        push_u64_dec(out, view.mca_uc as u64);
        out.push_str(" uncorrected machine-check bank(s)\n");
    } else if view.mca_valid > 0 {
        out.push_str("  [WARN] CPU MCA logged ");
        push_u64_dec(out, view.mca_valid as u64);
        out.push_str(" corrected error bank(s)\n");
    } else {
        out.push_str("  [OK] CPU MCA crash banks clean\n");
    }
    out.push_str(if view.clock_good {
        "  [OK] Processor clock: "
    } else {
        "  [WARN] Processor clock: "
    });
    out.push_str(view.clock_text);
    out.push('\n');
    if view.pcie_issues > 0 {
        out.push_str("  [WARN] PCIe audit flagged ");
        push_u64_dec(out, view.pcie_issues as u64);
        out.push_str(" link-width or AER error(s)\n");
    } else {
        out.push_str("  [OK] PCIe links and AER error registers clean\n");
    }
    if view.acpi_ok {
        out.push_str("  [OK] ACPI firmware table checksums verified\n");
    } else {
        out.push_str("  [WARN] ACPI table checksum anomaly detected\n");
    }
    if view.airgap {
        out.push_str("  [OK] Security: AIR-GAP MODE active (Ethernet hardware disabled)\n");
    } else if let Some(net_sum) = view.net_summary {
        out.push_str("  [OK] Network: ");
        out.push_str(net_sum);
        out.push('\n');
    } else {
        out.push_str("  [WARN] No active bare-metal Ethernet NIC\n");
    }
    out.push_str("  [OK] Volumes: ");
    out.push_str(view.fat32_summary);
    out.push_str(" | ");
    out.push_str(view.ntfs_summary);
    out.push('\n');
}

// ============================================================================
// 6. Web Client Borrowed URL Parser, HTTP Framing & Search URL Builders
// ============================================================================

/// Zero-allocation borrowed decomposition of an HTTP/HTTPS URL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedHttpUrl<'a> {
    /// `true` for `https://` (or scheme-less default), `false` for `http://`.
    pub https: bool,
    /// Borrowed authority host slice.
    pub host: &'a str,
    /// Resolved TCP port (`443`, `80`, or explicit `:port`).
    pub port: u16,
    /// Borrowed request path (starting with `'/'`).
    pub path: &'a str,
}

/// Error returned by [`parse_http_url`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpUrlError {
    /// Explicit `:port` failed `u16` parsing.
    InvalidPort,
    /// Resolved host component was empty.
    EmptyHost,
}

/// Parses an HTTP/HTTPS URL into borrowed slices with strictly zero heap allocations.
pub fn parse_http_url<'a>(raw: &'a str) -> Result<ParsedHttpUrl<'a>, HttpUrlError> {
    let s = raw.trim();
    let (https, rest) = if let Some(r) = s.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("http://") {
        (false, r)
    } else {
        (true, s)
    };
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let authority = authority.split('@').next_back().unwrap_or(authority);
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let port_n = p.parse::<u16>().map_err(|_| HttpUrlError::InvalidPort)?;
        (h, port_n)
    } else {
        (authority, if https { 443 } else { 80 })
    };
    if host.is_empty() {
        return Err(HttpUrlError::EmptyHost);
    }
    Ok(ParsedHttpUrl {
        https,
        host,
        port,
        path,
    })
}

/// Formats an [`HttpUrlError`] message directly into `out`.
pub fn write_http_url_error_into(err: HttpUrlError, raw: &str, out: &mut String) {
    let prefix = match err {
        HttpUrlError::InvalidPort => "invalid port in URL: ",
        HttpUrlError::EmptyHost => "empty host in URL: ",
    };
    write_storage_text_parts_into(prefix, raw, "", out);
}

/// Resolves an HTTP `Location` redirect target against `base` directly into `out`.
pub fn resolve_http_redirect_into(base: &ParsedHttpUrl<'_>, location: &str, out: &mut String) {
    out.clear();
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        ensure_spare(out, loc.len());
        out.push_str(loc);
        return;
    }
    let scheme = if base.https { "https" } else { "http" };
    if loc.starts_with("//") {
        ensure_spare(out, scheme.len() + 1 + loc.len());
        out.push_str(scheme);
        out.push(':');
        out.push_str(loc);
        return;
    }
    let default_port = if base.https { 443 } else { 80 };
    let dir = if loc.starts_with('/') {
        ""
    } else {
        match base.path.rfind('/') {
            Some(i) => &base.path[..=i],
            None => "/",
        }
    };
    ensure_spare(
        out,
        scheme.len() + 10 + base.host.len() + dir.len() + loc.len(),
    );
    out.push_str(scheme);
    out.push_str("://");
    out.push_str(base.host);
    if base.port != default_port {
        out.push(':');
        push_u64_dec(out, u64::from(base.port));
    }
    out.push_str(dir);
    out.push_str(loc);
}

/// Builds the CranOS HTTP/1.1 GET request headers directly into `out`.
pub fn write_http_get_request_into(path: &str, host: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 224 + path.len() + host.len());
    out.push_str("GET ");
    out.push_str(path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(host);
    out.push_str(
        "\r\nUser-Agent: CranOS/0.17 (+https://github.com/samoylenkodmitry/cranos)\r\nAccept: text/html,application/json,text/plain;q=0.9,*/*;q=0.5\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
    );
}

/// Returns `true` once a raw HTTP/1.x response buffer holds the complete message body according
/// to `Content-Length` or `Transfer-Encoding: chunked` (`0\r\n...\r\n`), with zero allocations.
pub fn http_response_complete(raw: &[u8]) -> bool {
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let hdr_str = core::str::from_utf8(&raw[..hdr_end]).unwrap_or("");
    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    for line in hdr_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim();
            let vv = v.trim();
            if kl.eq_ignore_ascii_case("transfer-encoding")
                && contains_ascii_ignore_case(vv, "chunked")
            {
                chunked = true;
            } else if kl.eq_ignore_ascii_case("content-length") {
                content_len = vv.parse::<usize>().ok();
            }
        }
    }
    let body = &raw[hdr_end + 4..];
    if chunked {
        let mut pos = 0usize;
        while pos < body.len() {
            let Some(rel_end) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
                return false;
            };
            let line = core::str::from_utf8(&body[pos..pos + rel_end]).unwrap_or("");
            let hex = line.split(';').next().unwrap_or("").trim();
            let Ok(sz) = usize::from_str_radix(hex, 16) else {
                return false;
            };
            pos += rel_end + 2;
            if sz == 0 {
                return body.get(pos..pos + 2) == Some(b"\r\n")
                    || body[pos..].windows(4).any(|w| w == b"\r\n\r\n");
            }
            if pos.saturating_add(sz).saturating_add(2) > body.len() {
                return false;
            }
            pos += sz + 2;
        }
        return false;
    }
    if let Some(cl) = content_len {
        return body.len() >= cl;
    }
    false
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` payload directly into reusable `out`.
pub fn decode_chunked_into(raw: &[u8], out: &mut Vec<u8>) {
    out.clear();
    if out.capacity() < raw.len() {
        out.reserve(raw.len() - out.capacity());
    }
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = core::str::from_utf8(&raw[pos..pos + rel_end]).unwrap_or("");
        let hex = line.split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if sz == 0 {
            break;
        }
        let take = sz.min(raw.len().saturating_sub(pos));
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
}

/// Resolves a DuckDuckGo result `href` (extracting `uddg=` or prefixing `https:`) into `out`.
pub fn write_ddg_resolved_url_into(href: &str, out: &mut String) {
    out.clear();
    if let Some(pos) = href.find("uddg=") {
        let tail = &href[pos + 5..];
        let end = tail.find('&').unwrap_or(tail.len());
        let decoded = url_decode_cow(&tail[..end]);
        ensure_spare(out, decoded.len());
        out.push_str(&decoded);
        return;
    }
    if href.starts_with("//") {
        ensure_spare(out, 6 + href.len());
        out.push_str("https:");
        out.push_str(href);
        return;
    }
    ensure_spare(out, href.len());
    out.push_str(href);
}

/// Builds the DuckDuckGo HTML search URL directly into `out`.
pub fn write_ddg_search_url_into(query: &str, out: &mut String) {
    const PREFIX: &str = "https://html.duckduckgo.com/html/?q=";
    out.clear();
    ensure_spare(out, PREFIX.len() + query.len() * 3);
    out.push_str(PREFIX);
    write_url_encoded(out, query);
}

/// Builds the Wikipedia JSON search API URL directly into `out`.
pub fn write_wikipedia_search_url_into(query: &str, limit: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 96 + query.len() * 3);
    out.push_str("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=");
    write_url_encoded(out, query);
    out.push_str("&srlimit=");
    push_u64_dec(out, limit.clamp(1, 10) as u64);
    out.push_str("&format=json&utf8=1");
}

/// Builds a Wikipedia article URL directly into `out`, encoding spaces as `'_'` on the fly with
/// zero intermediate slug `String` allocations.
pub fn write_wikipedia_article_url_into(title: &str, out: &mut String) {
    const PREFIX: &str = "https://en.wikipedia.org/wiki/";
    out.clear();
    ensure_spare(out, PREFIX.len() + title.len() * 3);
    out.push_str(PREFIX);
    let mut start = 0usize;
    let bytes = title.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b' ' {
            if start < i {
                write_url_encoded(out, &title[start..i]);
            }
            out.push('_');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        write_url_encoded(out, &title[start..]);
    }
}

/// Builds the GitHub repository search API URL directly into `out`.
pub fn write_github_search_url_into(query: &str, limit: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 64 + query.len() * 3);
    out.push_str("https://api.github.com/search/repositories?q=");
    write_url_encoded(out, query);
    out.push_str("&per_page=");
    push_u64_dec(out, limit.clamp(1, 10) as u64);
}

/// Formats `"{name} ({stars} stars)"` directly into `out`.
pub fn write_github_repo_title_into(name: &str, stars: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, name.len() + 30);
    out.push_str(name);
    out.push_str(" (");
    push_u64_dec(out, stars);
    out.push_str(" stars)");
}

/// Builds the SearXNG JSON search URL directly into `out`.
pub fn write_searxng_search_url_into(base: &str, query: &str, out: &mut String) {
    let trimmed = base.trim_end_matches('/');
    out.clear();
    ensure_spare(out, trimmed.len() + 24 + query.len() * 3);
    out.push_str(trimmed);
    out.push_str("/search?q=");
    write_url_encoded(out, query);
    out.push_str("&format=json");
}

/// Formats `"{engine} HTTP {status}"` directly into `out`.
pub fn write_web_http_status_err_into(engine: &str, status: u16, out: &mut String) {
    out.clear();
    ensure_spare(out, engine.len() + 12);
    out.push_str(engine);
    out.push_str(" HTTP ");
    push_u64_dec(out, u64::from(status));
}

/// Formats `"DNS resolve failed for {host}: {err}"` directly into `out`.
pub fn write_web_dns_err_into(host: &str, err: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 26 + host.len() + err.len());
    out.push_str("DNS resolve failed for ");
    out.push_str(host);
    out.push_str(": ");
    out.push_str(err);
}

// ============================================================================
// 7. Ring-3 Worker JSON & Diagnostic Streamers
// ============================================================================

/// Formats `"worker initial image ({required} bytes) exceeds memory limit ({limit} bytes)"`.
pub fn write_worker_mem_limit_err_into(required: usize, limit: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("worker initial image (");
    push_u64_dec(out, required as u64);
    out.push_str(" bytes) exceeds memory limit (");
    push_u64_dec(out, limit as u64);
    out.push_str(" bytes)");
}

/// Streams `worker::start_json` receipt JSON directly into `out`.
pub fn write_worker_started_json_into(id: u64, allocated_bytes: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Streams `worker::cancel_json` receipt JSON directly into `out`.
pub fn write_worker_cancelled_json_into(
    id: u64,
    cancelled: bool,
    allocated_bytes: usize,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"cancelled\":");
    push_bool(out, cancelled);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Streams `worker::status_json` unknown-ID error JSON directly into `out`.
pub fn write_worker_unknown_id_json_into(allocated_bytes: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 88);
    out.push_str("{\"ok\":false,\"error\":\"unknown worker id\",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Streams `worker::status_json` running-worker JSON directly into `out`.
pub fn write_worker_running_json_into(
    id: u64,
    polls: u64,
    longest_us: u64,
    allocated_bytes: usize,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 128);
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"running\":true,\"polls\":");
    push_u64_dec(out, polls);
    out.push_str(",\"longest_us\":");
    push_u64_dec(out, longest_us);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Streams `worker::status_json` cancelled-worker JSON directly into `out`.
pub fn write_worker_cancelled_status_json_into(id: u64, allocated_bytes: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 96);
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"running\":false,\"cancelled\":true,\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Formats `"cannot read {path}: {err}"` directly into `out`.
pub fn write_worker_read_elf_err_into(path: &str, err: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 14 + path.len() + err.len());
    out.push_str("cannot read ");
    out.push_str(path);
    out.push_str(": ");
    out.push_str(err);
}

/// Formats `"seed {target} failed: {errno}"` directly into `out`.
pub fn write_worker_seed_err_into(target: &str, errno: i64, out: &mut String) {
    out.clear();
    ensure_spare(out, 36 + target.len());
    out.push_str("seed ");
    out.push_str(target);
    out.push_str(" failed: ");
    push_i64_dec(out, errno);
}

/// Formats `"seed inline {ws_path} failed: {errno}"` directly into `out`.
pub fn write_worker_seed_inline_err_into(ws_path: &str, errno: i64, out: &mut String) {
    out.clear();
    ensure_spare(out, 44 + ws_path.len());
    out.push_str("seed inline ");
    out.push_str(ws_path);
    out.push_str(" failed: ");
    push_i64_dec(out, errno);
}
