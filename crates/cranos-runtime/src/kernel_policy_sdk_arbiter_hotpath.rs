#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path formatters, builders, and JSON streamers for
//! CranOS bare-metal kernel policy, driver SDK, hardware IDs, VRAM arbiter, UEFI event tracing,
//! Cranpose blob path construction, unsaved-file notices, and work-state endpoints.

use alloc::string::String;
use alloc::vec::Vec;

use crate::app_watchdog_policy::{
    APP_WATCHDOG_ABI_VERSION, AppWatchdogSelftestReport, DEFAULT_BG_CPU_THRESHOLD_PERMILLE,
    DEFAULT_BG_THROTTLE_CAP_PERMILLE, DEFAULT_DISK_THRASH_IOPS, DEFAULT_ENERGY_DRAIN_THRESHOLD,
    DEFAULT_EPHEMERAL_HARD_RSS_KIB, DEFAULT_HANG_THRESHOLD_MS, DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE,
    DEFAULT_RUNAWAY_DWELL_SAMPLES, MAX_WATCHED_APPS, RSS_HISTORY_WINDOW,
};
use crate::capture_pipeline::{
    CaptureSaveMode, CaptureSelftestSummary, DEFAULT_MIN_FREE_RESERVE_BYTES, MAX_ARTIFACT_BYTES,
    MAX_CAPTURE_HEIGHT, MAX_CAPTURE_WIDTH, MAX_LEDGER_ENTRIES, MP4_TRAILER_RESERVE_BYTES,
};
use crate::compiler_differential::{
    COMPILER_DIFFERENTIAL_ABI_VERSION, DESKTOP_P99_BUDGET_US, DifferentialAcceptanceReport,
    MAX_CANCEL_REVOCATION_MS, MIN_CANCEL_STRESS_CYCLES, MIN_DIFFERENTIAL_PROGRAMS,
    REQUIRED_CLEAN_BUILDS,
};
use crate::driver_sdk::MAX_DRIVER_DMA_BYTES;
use crate::gpu_driver_sdk::GpuSdkProbeSummary;
use crate::kernel_naga_net_input_pal_hotpath::is_valid_blob_segment;
use crate::kernel_policy_endpoints_hotpath::push_hex_32;
use crate::net_driver_sdk::{
    MAX_ETH_FRAME_BYTES, MAX_MTU, MAX_NAPI_POLL_BUDGET, MAX_RING_DESCRIPTORS, MIN_ETH_FRAME_BYTES,
    MIN_MTU, NET_DRIVER_SDK_VERSION, NetDriverSelftestSummary,
};
use crate::net_route_policy::{
    METRIC_LOOPBACK, METRIC_PHYSICAL_ETHERNET, METRIC_USB_EXPLICIT_UPLINK,
    METRIC_USB_PERIPHERAL_DIRECT, METRIC_WIFI_STATION, NET_ROUTE_POLICY_ABI_VERSION,
    NetRouteSelftestReport,
};
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::package_update_policy::{
    DEFAULT_CACHE_QUOTA_BYTES, MAX_CONCURRENT_TXS, MAX_INSTALLED_PACKAGES, MAX_LAYERS,
    MAX_OFFLINE_CACHE_ENTRIES, PACKAGE_UPDATE_POLICY_ABI_VERSION, PackageUpdateSelftestReport,
};
use crate::proc_macro_sandbox::{
    DEFAULT_MAX_CARGO_DIRECTIVES, DEFAULT_MAX_MEMORY_MIB, DEFAULT_MAX_OUTPUT_KIB,
    DEFAULT_MAX_WALL_MS, DEFAULT_SOURCE_DATE_EPOCH, MAX_EXPANSION_CACHE_ENTRIES,
    PROC_MACRO_SANDBOX_ABI_VERSION, ProcMacroSandboxSelftestReport,
};
use crate::remote_access_policy::{
    DEFAULT_BASE_BACKOFF_MS, DEFAULT_MAX_BACKOFF_MS, DEFAULT_MAX_FAILED_ATTEMPTS,
    DEFAULT_SESSION_IDLE_TIMEOUT_MS, MAX_ALLOWLIST_CIDRS, REMOTE_ACCESS_POLICY_ABI_VERSION,
    RemoteAccessSelftestReport,
};
use crate::secret_vault_policy::{
    DEFAULT_CLIPBOARD_TTL_MS, DEFAULT_IDLE_SEAL_TIMEOUT_MS, DEFAULT_LEASE_TTL_MS,
    DEFAULT_MAX_CONSECUTIVE_FAILURES, SECRET_VAULT_POLICY_ABI_VERSION, VaultSelftestReport,
};
use crate::storage_driver_sdk::{
    MAX_STORAGE_DMA_BYTES, MAX_STORAGE_DMA_LEASES_PER_DRIVER, MAX_STORAGE_GRANTS_PER_DRIVER,
    MAX_STORAGE_IO_SECTORS, MAX_STORAGE_QUEUE_DEPTH, STORAGE_DRIVER_ABI_VERSION,
    STORAGE_PAGE_BYTES, STORAGE_SECTOR_BYTES, StorageSelftestReport,
};
use crate::url_scheme_router::{
    MAX_GROUP_NAME_BYTES, MAX_HOST_SUFFIX_BYTES, MAX_LAUNCHES_PER_WINDOW_LIMIT, MAX_ROUTE_RULES,
    MAX_SCHEME_BYTES, MAX_URL_BYTES, RATE_WINDOW_MS, UrlRouterPolicy, UrlSelftestSummary,
};
use crate::vram_layout::VramAllocError;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u8_0x2(out: &mut String, v: u8) {
    out.push_str("0x");
    push_hex_u8(out, v);
}

#[inline]
fn push_hex_u16_lower4(out: &mut String, v: u16) {
    let buf = [
        HEX_LOWER[((v >> 12) & 0xF) as usize],
        HEX_LOWER[((v >> 8) & 0xF) as usize],
        HEX_LOWER[((v >> 4) & 0xF) as usize],
        HEX_LOWER[(v & 0xF) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u16_0x4(out: &mut String, v: u16) {
    out.push_str("0x");
    push_hex_u16_lower4(out, v);
}

#[inline]
fn push_hex_u32_0x8(out: &mut String, v: u32) {
    out.push_str("0x");
    let mut buf = [0u8; 8];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = HEX_LOWER[((v >> ((7 - i) * 4)) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_0x16(out: &mut String, v: u64) {
    out.push_str("0x");
    let mut buf = [0u8; 16];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = HEX_LOWER[((v >> ((15 - i) * 4)) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_min(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while v > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, v: u64) {
    out.push_str("0x");
    push_hex_u64_min(out, v);
}

#[inline]
fn push_kv_bool(out: &mut String, key: &str, v: bool) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_bool(out, v);
}

#[inline]
fn push_kv_u64(out: &mut String, key: &str, v: u64) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_u64_dec(out, v);
}

#[inline]
fn push_kv_str_lit(out: &mut String, key: &str, v: &str) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":\"");
    out.push_str(v);
    out.push('"');
}

#[inline]
fn push_kv_0x8(out: &mut String, key: &str, v: u32) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":\"");
    push_hex_u32_0x8(out, v);
    out.push('"');
}

#[inline]
fn push_kv_0x16(out: &mut String, key: &str, v: u64) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":\"");
    push_hex_u64_0x16(out, v);
    out.push('"');
}

#[inline]
fn write_unrun_selftest_json(out: &mut String, runs: u64) {
    out.push_str("{\"runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"last\":null}");
}

// ============================================================================
// 1. UEFI Device Trace Ring Helpers (`svm_uefi/device_events.rs`)
// ============================================================================

/// Appends a bounded trace line into `log` reusing evicted `String` capacity in steady state.
#[inline]
pub fn push_capped_trace_line(
    log: &mut Vec<String>,
    cap: usize,
    write_fn: impl FnOnce(&mut String),
) {
    if cap == 0 {
        return;
    }
    while log.len() > cap {
        log.remove(0);
    }
    if log.len() == cap {
        log.rotate_left(1);
        if let Some(slot) = log.last_mut() {
            slot.clear();
            write_fn(slot);
            return;
        }
    }
    let mut line = String::with_capacity(64);
    write_fn(&mut line);
    log.push(line);
}

/// Formats an NVMe INTx trace entry (`e=<exits> irq_intx gsi=<gsi> vec=<#x> lvl=1`) into `out`.
#[inline]
pub fn write_nvme_intx_trace_into(out: &mut String, exits: u64, gsi: u8, vector: u8) {
    out.push_str("e=");
    push_u64_dec(out, exits);
    out.push_str(" irq_intx gsi=");
    push_u64_dec(out, u64::from(gsi));
    out.push_str(" vec=");
    push_hex_u64_prefixed(out, u64::from(vector));
    out.push_str(" lvl=1");
}

/// Formats an NVMe MSI trace entry into `out`.
#[inline]
pub fn write_nvme_msi_trace_into(
    out: &mut String,
    exits: u64,
    vector: u8,
    dest_apic_id: u8,
    dest_logical: bool,
) {
    out.push_str("e=");
    push_u64_dec(out, exits);
    out.push_str(" irq_msi vec=");
    push_hex_u64_prefixed(out, u64::from(vector));
    out.push_str(" dest=");
    push_u64_dec(out, u64::from(dest_apic_id));
    out.push_str(" log=");
    out.push(if dest_logical { '1' } else { '0' });
}

/// Formats an NVMe PCI config write trace entry into `out`.
#[inline]
pub fn write_nvme_pci_write_trace_into(
    out: &mut String,
    exits: u64,
    tag: &str,
    reg: u16,
    width: u8,
    val: u64,
) {
    out.push_str("e=");
    push_u64_dec(out, exits);
    out.push(' ');
    out.push_str(tag);
    out.push_str(" reg=");
    push_hex_u64_prefixed(out, u64::from(reg));
    out.push_str(" w=");
    push_u64_dec(out, u64::from(width));
    out.push_str(" val=");
    push_hex_u64_prefixed(out, val);
}

/// Borrowed snapshot of an NVMe MMIO write trace event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeMmioTraceView<'a> {
    pub exits: u64,
    pub kind: &'a str,
    pub off: u64,
    pub val: u32,
    pub csts: u32,
    pub intms: u32,
    pub irq_pending: bool,
}

/// Formats an NVMe MMIO write trace entry into `out`.
#[inline]
pub fn write_nvme_mmio_write_trace_into(out: &mut String, v: NvmeMmioTraceView<'_>) {
    out.push_str("e=");
    push_u64_dec(out, v.exits);
    out.push(' ');
    out.push_str(v.kind);
    out.push_str(" off=");
    push_hex_u64_prefixed(out, v.off);
    out.push_str(" val=");
    push_hex_u64_prefixed(out, u64::from(v.val));
    out.push_str(" csts=");
    push_hex_u64_prefixed(out, u64::from(v.csts));
    out.push_str(" intms=");
    push_hex_u64_prefixed(out, u64::from(v.intms));
    out.push_str(" irqp=");
    out.push(if v.irq_pending { '1' } else { '0' });
}

// ============================================================================
// 2. VRAM Arbiter Error Formatters (`vram_arbiter.rs`)
// ============================================================================

#[inline]
const fn vram_alloc_error_name(err: VramAllocError) -> &'static str {
    match err {
        VramAllocError::InvalidRequest => "InvalidRequest",
        VramAllocError::OutOfSpace => "OutOfSpace",
    }
}

/// Appends a persistent UI pool allocation error without clearing `out` or using `core::fmt`.
#[inline]
pub fn append_vram_persistent_alloc_err_into(out: &mut String, size: u64, err: VramAllocError) {
    let name = vram_alloc_error_name(err);
    out.reserve(56 + name.len());
    out.push_str("persistent UI pool alloc (");
    push_u64_dec(out, size);
    out.push_str(" B) failed: ");
    out.push_str(name);
}

/// Formats a persistent UI pool allocation error without `core::fmt`.
#[inline]
pub fn write_vram_persistent_alloc_err_into(out: &mut String, size: u64, err: VramAllocError) {
    out.clear();
    append_vram_persistent_alloc_err_into(out, size, err);
}

/// Appends a persistent UI bundle allocation error without clearing `out` or using `core::fmt`.
#[inline]
pub fn append_vram_bundle_alloc_err_into(out: &mut String, err: VramAllocError) {
    let name = vram_alloc_error_name(err);
    out.reserve(36 + name.len());
    out.push_str("persistent UI bundle alloc failed: ");
    out.push_str(name);
}

/// Formats a persistent UI bundle allocation error without `core::fmt`.
#[inline]
pub fn write_vram_bundle_alloc_err_into(out: &mut String, err: VramAllocError) {
    out.clear();
    append_vram_bundle_alloc_err_into(out, err);
}

/// Appends a UI VRAM LLM-loaded capacity limit error without clearing `out` or using `core::fmt`.
#[inline]
pub fn append_vram_llm_cap_err_into(out: &mut String, req_kib: u64, cap_mib: u64) {
    out.reserve(128);
    out.push_str("UI VRAM request ");
    push_u64_dec(out, req_kib);
    out.push_str(" KiB exceeds persistent UI pool and opt-in pool (");
    push_u64_dec(out, cap_mib);
    out.push_str(" MiB) while LLM is loaded");
}

/// Formats a UI VRAM LLM-loaded capacity limit error without `core::fmt`.
#[inline]
pub fn write_vram_llm_cap_err_into(out: &mut String, req_kib: u64, cap_mib: u64) {
    out.clear();
    append_vram_llm_cap_err_into(out, req_kib, cap_mib);
}

// ============================================================================
// 3. Hardware ID Database & PCI BDF Formatters (`hwids.rs`) + Shader Pack Paths
// ============================================================================

/// Canonical CranOS-owned ext4 search paths for `pci.ids`.
pub const PCI_IDS_EXT4_PATHS: &[&str] = &[
    "/cranos/hwdata/pci.ids",
    "/cranos/refs/pci.ids",
    "/cranos/pci.ids",
];

/// Canonical CranOS-owned ESP FAT32 search paths for `pci.ids`.
pub const PCI_IDS_ESP_PATHS: &[&str] = &[
    "/esp/EFI/cranos/hwdata/pci.ids",
    "/esp/EFI/cranos/refs/pci.ids",
    "/esp/EFI/cranos/pci.ids",
];

/// Canonical CranOS-owned ext4 search paths for `usb.ids`.
pub const USB_IDS_EXT4_PATHS: &[&str] = &[
    "/cranos/hwdata/usb.ids",
    "/cranos/refs/usb.ids",
    "/cranos/usb.ids",
];

/// Canonical CranOS-owned ESP FAT32 search paths for `usb.ids`.
pub const USB_IDS_ESP_PATHS: &[&str] = &[
    "/esp/EFI/cranos/hwdata/usb.ids",
    "/esp/EFI/cranos/refs/usb.ids",
    "/esp/EFI/cranos/usb.ids",
];

/// Relative directories probed on removable exFAT and ISO 9660 media for `pci.ids` / `usb.ids`.
pub const HWIDS_MEDIA_DIRS: &[&str] = &["/cranos/hwdata/", "/cranos/refs/", "/cranos/", "/"];

/// Canonical CranOS-owned `(source_label, path)` search order for automatic `CRNP` shader packs.
pub const SHADER_PACK_AUTO_PATHS: &[(&str, &str)] = &[
    ("esp", "/EFI/cranos/SHADERS.CRNP"),
    ("esp", "/EFI/cranos/cranpose_sm75_pack.crnp"),
    ("ext4", "vol0:/cranos/SHADERS.CRNP"),
    ("ext4", "vol0:/cranos/cranpose_sm75_pack.crnp"),
];

/// Converts loaded IDs bytes into `String`, moving directly with zero copy when already valid UTF-8.
pub fn decode_ids_text_utf8_lossy(raw: Vec<u8>) -> String {
    match String::from_utf8(raw) {
        Ok(valid) => valid,
        Err(err) => {
            let bytes = err.as_bytes();
            let mut out = String::with_capacity(bytes.len());
            crate::zim_core::push_utf8_lossy(&mut out, bytes);
            out
        }
    }
}

/// Formats `/<prefix><idx><rel><fname>` into `out` without `core::fmt`.
#[inline]
pub fn write_hwids_fallback_path_into(
    out: &mut String,
    prefix: &str,
    idx: usize,
    rel: &str,
    fname: &str,
) {
    out.clear();
    out.reserve(21 + prefix.len() + rel.len() + fname.len());
    out.push('/');
    out.push_str(prefix);
    push_u64_dec(out, idx as u64);
    out.push_str(rel);
    out.push_str(fname);
}

/// Formats the `not found` hardware IDs status string with debug-quoted `paths` list.
pub fn write_hwids_not_found_into(out: &mut String, label: &str, paths: &[&str]) {
    out.clear();
    out.push_str(label);
    out.push_str(" not found on mounted ext4 volumes (checked [");
    for (i, &p) in paths.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        push_json_escape_loose(out, p);
        out.push('"');
    }
    out.push_str("])");
}

/// Writes `vvvv:dddd = ` or `vvvv = ` prefix for a hardware ID query.
#[inline]
pub fn write_hwids_vendor_prefix_into(out: &mut String, vendor: u16, device: Option<u16>) {
    push_hex_u16_lower4(out, vendor);
    if let Some(d) = device {
        out.push(':');
        push_hex_u16_lower4(out, d);
    }
    out.push_str(" = ");
}

/// Appends ` (source: <src>)` to `out`.
#[inline]
pub fn write_hwids_source_suffix_into(out: &mut String, src: &str) {
    out.push_str(" (source: ");
    out.push_str(src);
    out.push(')');
}

/// Formats `<label> loaded from <src> (<len> bytes)` into `out`.
#[inline]
pub fn write_hwids_loaded_summary_into(out: &mut String, label: &str, src: &str, len: usize) {
    out.clear();
    out.push_str(label);
    out.push_str(" loaded from ");
    out.push_str(src);
    out.push_str(" (");
    push_u64_dec(out, len as u64);
    out.push_str(" bytes)");
}

/// Formats `no PCI function at BB:DD.F` into `out`.
#[inline]
pub fn write_no_pci_function_err_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    out.clear();
    out.push_str("no PCI function at ");
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

/// PCI function identity prefix for `inspect_pci_bdf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciFunctionHeaderView {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub rev: u8,
}

/// Formats `BB:DD.F vvvv:dddd (rev rr) ` into `out`.
#[inline]
pub fn write_pci_bdf_header_into(out: &mut String, v: PciFunctionHeaderView) {
    push_hex_u8(out, v.bus);
    out.push(':');
    push_hex_u8(out, v.dev);
    out.push('.');
    push_u64_dec(out, u64::from(v.func));
    out.push(' ');
    push_hex_u16_lower4(out, v.vendor);
    out.push(':');
    push_hex_u16_lower4(out, v.device);
    out.push_str(" (rev ");
    push_hex_u8(out, v.rev);
    out.push_str(") ");
}

/// PCI function class, command/status, IRQ, and optional subsystem details for `inspect_pci_bdf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciFunctionBodyView {
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub hdr: u8,
    pub cmd: u16,
    pub sts: u16,
    pub irq_line: u8,
    pub irq_pin: u8,
    pub subsys: Option<(u16, u16)>,
}

/// Formats the `class=...`, `irq_line=...`, and optional `subsys=...` lines into `out`.
#[inline]
pub fn write_pci_bdf_body_into(out: &mut String, v: PciFunctionBodyView) {
    out.push_str("\n  class=");
    push_hex_u8(out, v.class);
    out.push('.');
    push_hex_u8(out, v.subclass);
    out.push('.');
    push_hex_u8(out, v.prog_if);
    out.push_str(" hdr=");
    push_u64_dec(out, u64::from(v.hdr));
    out.push_str(" cmd=");
    push_hex_u16_0x4(out, v.cmd);
    out.push_str(" sts=");
    push_hex_u16_0x4(out, v.sts);
    out.push_str(" irq_line=");
    push_u64_dec(out, u64::from(v.irq_line));
    out.push_str(" irq_pin=");
    push_u64_dec(out, u64::from(v.irq_pin));
    out.push('\n');
    if let Some((sv, sd)) = v.subsys {
        out.push_str("  subsys=");
        push_hex_u16_lower4(out, sv);
        out.push(':');
        push_hex_u16_lower4(out, sd);
        out.push('\n');
    }
}

/// Appends one decoded PCI I/O BAR line into `out`.
#[inline]
pub fn write_pci_bar_io_line_into(out: &mut String, idx: usize, addr: u32) {
    out.push_str("  BAR");
    push_u64_dec(out, idx as u64);
    out.push_str(": io ");
    push_hex_u64_prefixed(out, u64::from(addr));
    out.push('\n');
}

/// Appends one decoded PCI 64-bit memory BAR line into `out`.
#[inline]
pub fn write_pci_bar_mem64_line_into(out: &mut String, idx: usize, prefetch: bool, addr: u64) {
    out.push_str("  BAR");
    push_u64_dec(out, idx as u64);
    out.push_str(if prefetch {
        ": mem64 prefetch "
    } else {
        ": mem64 "
    });
    push_hex_u64_prefixed(out, addr);
    out.push('\n');
}

/// Appends one decoded PCI 32-bit memory BAR line into `out`.
#[inline]
pub fn write_pci_bar_mem32_line_into(out: &mut String, idx: usize, addr: u32) {
    out.push_str("  BAR");
    push_u64_dec(out, idx as u64);
    out.push_str(": mem32 ");
    push_hex_u64_prefixed(out, u64::from(addr));
    out.push('\n');
}

/// Appends one decoded PCI capability entry into `out`.
#[inline]
pub fn write_pci_cap_item_into(out: &mut String, first: bool, cid: u8, cap_name: &str, ptr: u8) {
    out.push_str(if first { "  caps: " } else { ", " });
    push_hex_u8_0x2(out, cid);
    out.push(' ');
    out.push_str(cap_name);
    out.push_str(" @");
    push_hex_u8_0x2(out, ptr);
}

// ============================================================================
// 4. Cranpose FAT32 Blob Path & Key Filtering (`cranpose_platform.rs`)
// ============================================================================

/// Validates `namespace` once and constructs `<root>/<namespace>` with a single pre-sized allocation.
pub fn build_blob_namespace_dir(root: &str, namespace: &str) -> Option<String> {
    if !is_valid_blob_segment(namespace) {
        return None;
    }
    let trimmed_root = root.trim_end_matches('/');
    let mut path = String::with_capacity(trimmed_root.len() + 1 + namespace.len());
    path.push_str(trimmed_root);
    path.push('/');
    path.push_str(namespace);
    Some(path)
}

/// Validates `namespace` and `key` once and constructs `<root>/<namespace>/<key>` with a single
/// pre-sized allocation. Returns `Err(true)` for invalid namespace or `Err(false)` for invalid key.
pub fn build_blob_path(root: &str, namespace: &str, key: &str) -> Result<String, bool> {
    if !is_valid_blob_segment(namespace) {
        return Err(true);
    }
    if !is_valid_blob_segment(key) {
        return Err(false);
    }
    let trimmed_root = root.trim_end_matches('/');
    let mut path = String::with_capacity(trimmed_root.len() + 2 + namespace.len() + key.len());
    path.push_str(trimmed_root);
    path.push('/');
    path.push_str(namespace);
    path.push('/');
    path.push_str(key);
    Ok(path)
}

/// Filters directory entries to valid non-directory blob keys and sorts them with one pre-sized `Vec`.
pub fn filter_sort_valid_blob_keys<T>(entries: Vec<(String, bool, T)>) -> Vec<String> {
    let mut keys = Vec::with_capacity(entries.len());
    for (name, is_dir, _) in entries {
        if !is_dir && is_valid_blob_segment(&name) {
            keys.push(name);
        }
    }
    keys.sort();
    keys
}

// ============================================================================
// 5. GPU Driver SDK Probe Error Formatter (`gpu_driver_sdk.rs`)
// ============================================================================

/// Formats GPU driver SDK probe invariant failure message into `out` without `core::fmt`.
#[inline]
pub fn write_gpu_probe_invariant_err_into(out: &mut String, summary: GpuSdkProbeSummary) {
    out.clear();
    out.push_str("gpu driver sdk probe failed invariants: escapes=");
    push_u64_dec(out, summary.unauthorized_succeeded);
    out.push_str(" leaked_vram=");
    push_u64_dec(out, summary.leaked_vram_bytes);
    out.push_str(" leaked_dma=");
    push_u64_dec(out, summary.leaked_dma_bytes);
    out.push_str(" leaked_handles=");
    push_u64_dec(out, summary.leaked_handles as u64);
}

// ============================================================================
// 6. Net & Storage Driver SDK JSON Streamers (`net_driver_sdk.rs`, `storage_driver_sdk.rs`)
// ============================================================================

/// Borrowed view of one PCI network controller entry for `/drivers/net/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciNetControllerView<'a> {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subclass: u8,
    pub class_name: &'a str,
}

/// Snapshot of kernel network driver SDK state for `/drivers/net/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetDriverSdkStatusView {
    pub iommu_hw_present: bool,
    pub iommu_pci_isolatable: bool,
    pub iommu_driver_domain_active: bool,
    pub selftest_runs: u64,
    pub last_summary: Option<NetDriverSelftestSummary>,
}

fn push_net_selftest_fields(out: &mut String, s: NetDriverSelftestSummary) {
    push_kv_u64(out, "tx_packets", s.tx_packets);
    push_kv_u64(out, "rx_packets", s.rx_packets);
    push_kv_u64(out, "blocked_invalid_requests", s.blocked_invalid_requests);
    push_kv_u64(out, "fault_recovery_cycles", s.fault_recovery_cycles);
    push_kv_u64(out, "leaked_dma_bytes", s.leaked_dma_bytes as u64);
    push_kv_u64(out, "active_grants_after", s.active_grants_after as u64);
    push_kv_u64(out, "active_leases_after", s.active_leases_after as u64);
}

/// Streams `GET /drivers/net/status` JSON into `out` in a single pass.
pub fn write_net_driver_sdk_status_json_into<'a>(
    out: &mut String,
    v: &NetDriverSdkStatusView,
    nics: impl Iterator<Item = PciNetControllerView<'a>>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_u64(out, "sdk_version", u64::from(NET_DRIVER_SDK_VERSION));
    push_kv_bool(out, "mediated_ring3_only", true);
    push_kv_bool(out, "iommu_hw_present", v.iommu_hw_present);
    push_kv_bool(out, "iommu_pci_isolatable", v.iommu_pci_isolatable);
    push_kv_bool(
        out,
        "iommu_driver_domain_active",
        v.iommu_driver_domain_active,
    );
    out.push_str(",\"bounds\":{\"max_dma_bytes\":");
    push_u64_dec(out, MAX_DRIVER_DMA_BYTES as u64);
    push_kv_u64(out, "max_ring_descriptors", MAX_RING_DESCRIPTORS as u64);
    push_kv_u64(out, "napi_poll_budget", MAX_NAPI_POLL_BUDGET as u64);
    push_kv_u64(out, "min_mtu", u64::from(MIN_MTU));
    push_kv_u64(out, "max_mtu", u64::from(MAX_MTU));
    push_kv_u64(out, "min_frame_bytes", MIN_ETH_FRAME_BYTES as u64);
    push_kv_u64(out, "max_frame_bytes", MAX_ETH_FRAME_BYTES as u64);
    out.push_str("},\"pci_network_controllers\":[");
    for (i, d) in nics.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":\"");
        push_hex_u8(out, d.bus);
        out.push(':');
        push_hex_u8(out, d.dev);
        out.push('.');
        push_hex_u64_min(out, u64::from(d.func));
        out.push('"');
        push_kv_u64(out, "bus", u64::from(d.bus));
        push_kv_u64(out, "dev", u64::from(d.dev));
        push_kv_u64(out, "func", u64::from(d.func));
        push_kv_u64(out, "vendor_id", u64::from(d.vendor_id));
        push_kv_u64(out, "device_id", u64::from(d.device_id));
        push_kv_u64(out, "subclass", u64::from(d.subclass));
        out.push_str(",\"class_name\":\"");
        push_json_escape_loose(out, d.class_name);
        out.push_str("\"}");
    }
    out.push_str("],\"selftest\":");
    match v.last_summary {
        Some(s) => {
            out.push_str("{\"runs\":");
            push_u64_dec(out, v.selftest_runs);
            push_net_selftest_fields(out, s);
            out.push('}');
        }
        None => write_unrun_selftest_json(out, v.selftest_runs),
    }
    out.push_str("}\n");
}

/// Streams `POST /drivers/net/selftest` JSON into `out` in a single pass.
pub fn write_net_driver_sdk_selftest_json_into(
    out: &mut String,
    runs: u64,
    summary: NetDriverSelftestSummary,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_u64(out, "sdk_version", u64::from(NET_DRIVER_SDK_VERSION));
    push_kv_u64(out, "selftest_runs", runs);
    push_net_selftest_fields(out, summary);
    out.push_str("}\n");
}

/// Snapshot of kernel storage driver SDK state for `/drivers/storage/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageDriverSdkStatusView {
    pub iommu_hw_present: bool,
    pub iommu_pci_isolatable: bool,
    pub iommu_quarantined: bool,
    pub active_driver_domain_bdf: Option<(u8, u8, u8)>,
    pub selftest_runs: u64,
    pub last_selftest: Option<StorageSelftestReport>,
}

fn push_storage_selftest_report(out: &mut String, report: &StorageSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, report.passed);
    push_kv_u64(
        out,
        "iommu_denials_verified",
        u64::from(report.iommu_denials_verified),
    );
    push_kv_u64(
        out,
        "boot_device_denials_verified",
        u64::from(report.boot_device_denials_verified),
    );
    push_kv_u64(
        out,
        "adversarial_requests_tested",
        u64::from(report.adversarial_requests_tested),
    );
    push_kv_u64(
        out,
        "adversarial_requests_denied",
        u64::from(report.adversarial_requests_denied),
    );
    push_kv_u64(out, "unauthorized_accesses", report.unauthorized_accesses);
    push_kv_u64(
        out,
        "power_loss_cycles_completed",
        u64::from(report.power_loss_cycles_completed),
    );
    push_kv_u64(
        out,
        "committed_flushes_verified",
        u64::from(report.committed_flushes_verified),
    );
    push_kv_u64(out, "leaked_grants", report.leaked_grants as u64);
    push_kv_u64(out, "leaked_dma_leases", report.leaked_dma_leases as u64);
    push_kv_u64(out, "leaked_dma_bytes", report.leaked_dma_bytes as u64);
    push_kv_u64(out, "leaked_queue_slots", report.leaked_queue_slots as u64);
    push_kv_u64(out, "final_barrier_seq", report.final_barrier_seq);
    push_kv_u64(
        out,
        "final_committed_crc32",
        u64::from(report.final_committed_crc32),
    );
    out.push('}');
}

/// Streams `GET /drivers/storage/status` JSON into `out` in a single pass.
pub fn write_storage_driver_sdk_status_json_into(out: &mut String, v: &StorageDriverSdkStatusView) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", STORAGE_DRIVER_ABI_VERSION);
    push_kv_bool(out, "iommu_mandatory", true);
    push_kv_bool(out, "boot_critical_denied", true);
    push_kv_bool(out, "iommu_hw_present", v.iommu_hw_present);
    push_kv_bool(out, "iommu_pci_isolatable", v.iommu_pci_isolatable);
    push_kv_bool(out, "iommu_quarantined", v.iommu_quarantined);
    out.push_str(",\"active_driver_domain_bdf\":");
    match v.active_driver_domain_bdf {
        Some((bus, dev, func)) => {
            out.push('"');
            push_hex_u8(out, bus);
            out.push(':');
            push_hex_u8(out, dev);
            out.push('.');
            push_u64_dec(out, u64::from(func));
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"limits\":{\"sector_bytes\":");
    push_u64_dec(out, STORAGE_SECTOR_BYTES as u64);
    push_kv_u64(out, "page_bytes", STORAGE_PAGE_BYTES);
    push_kv_u64(out, "max_queue_depth", MAX_STORAGE_QUEUE_DEPTH as u64);
    push_kv_u64(out, "max_io_sectors", MAX_STORAGE_IO_SECTORS as u64);
    push_kv_u64(out, "max_dma_bytes", MAX_STORAGE_DMA_BYTES as u64);
    push_kv_u64(
        out,
        "max_grants_per_driver",
        MAX_STORAGE_GRANTS_PER_DRIVER as u64,
    );
    push_kv_u64(
        out,
        "max_dma_leases_per_driver",
        MAX_STORAGE_DMA_LEASES_PER_DRIVER as u64,
    );
    out.push('}');
    push_kv_u64(out, "selftest_runs", v.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match v.last_selftest.as_ref() {
        Some(report) => push_storage_selftest_report(out, report),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /drivers/storage/selftest` JSON into `out` in a single pass.
pub fn write_storage_driver_sdk_selftest_json_into(
    out: &mut String,
    runs: u64,
    iommu_hw_present: bool,
    iommu_pci_isolatable: bool,
    report: &StorageSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", runs);
    push_kv_bool(out, "iommu_hw_present", iommu_hw_present);
    push_kv_bool(out, "iommu_pci_isolatable", iommu_pci_isolatable);
    out.push_str(",\"report\":");
    push_storage_selftest_report(out, report);
    out.push_str("}\n");
}

// ============================================================================
// 7. Capture Pipeline & URL Scheme Router JSON Streamers
// ============================================================================

/// Snapshot of capture pipeline state for `GET /capture/pipeline/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturePipelineStatusView {
    pub gop_width: u32,
    pub gop_height: u32,
    pub selftest_runs: u64,
    pub last_summary: Option<CaptureSelftestSummary>,
}

fn push_capture_summary_fields(out: &mut String, s: CaptureSelftestSummary) {
    push_kv_u64(out, "vr_eye_captures", u64::from(s.vr_eye_captures));
    push_kv_u64(out, "desktop_captures", u64::from(s.desktop_captures));
    push_kv_u64(
        out,
        "redaction_masks_verified",
        u64::from(s.redaction_masks_verified),
    );
    push_kv_u64(
        out,
        "low_disk_auto_finalizations",
        u64::from(s.low_disk_auto_finalizations),
    );
    push_kv_u64(
        out,
        "concurrent_recording_screenshots",
        u64::from(s.concurrent_recording_screenshots),
    );
    push_kv_u64(out, "ledger_roundtrips", u64::from(s.ledger_roundtrips));
    push_kv_bool(out, "direct_host_write_only", s.direct_host_write_only);
    push_kv_bool(out, "vr_fallback_blocked", s.vr_fallback_blocked);
}

/// Streams `GET /capture/pipeline/status` JSON into `out`.
pub fn write_capture_pipeline_status_json_into(out: &mut String, v: &CapturePipelineStatusView) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_str_lit(out, "save_mode", CaptureSaveMode::DirectHostWrite.as_str());
    push_kv_bool(
        out,
        "requires_external_permission",
        CaptureSaveMode::DirectHostWrite.requires_external_permission(),
    );
    push_kv_bool(out, "vr_desktop_fallback_blocked", true);
    push_kv_str_lit(out, "ledger_format", "CRNCAP01");
    out.push_str(",\"gop_dims\":[");
    push_u64_dec(out, u64::from(v.gop_width));
    out.push(',');
    push_u64_dec(out, u64::from(v.gop_height));
    out.push_str("],\"bounds\":{\"max_width\":");
    push_u64_dec(out, u64::from(MAX_CAPTURE_WIDTH));
    push_kv_u64(out, "max_height", u64::from(MAX_CAPTURE_HEIGHT));
    push_kv_u64(out, "max_artifact_bytes", MAX_ARTIFACT_BYTES);
    push_kv_u64(out, "max_ledger_entries", MAX_LEDGER_ENTRIES as u64);
    push_kv_u64(
        out,
        "min_free_reserve_bytes",
        DEFAULT_MIN_FREE_RESERVE_BYTES,
    );
    push_kv_u64(out, "mp4_trailer_reserve_bytes", MP4_TRAILER_RESERVE_BYTES);
    out.push_str("},\"selftest\":");
    match v.last_summary {
        Some(s) => {
            out.push_str("{\"runs\":");
            push_u64_dec(out, v.selftest_runs);
            push_capture_summary_fields(out, s);
            out.push('}');
        }
        None => write_unrun_selftest_json(out, v.selftest_runs),
    }
    out.push_str("}\n");
}

/// Streams `POST /capture/pipeline/selftest` JSON into `out`.
pub fn write_capture_pipeline_selftest_json_into(
    out: &mut String,
    runs: u64,
    summary: CaptureSelftestSummary,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_u64(out, "selftest_runs", runs);
    push_capture_summary_fields(out, summary);
    out.push_str("}\n");
}

fn push_url_router_summary_fields(out: &mut String, s: UrlSelftestSummary) {
    push_kv_u64(out, "routed_count", u64::from(s.routed_count));
    push_kv_u64(
        out,
        "blocked_dangerous_and_spoofs",
        u64::from(s.blocked_dangerous_and_spoofs),
    );
    push_kv_u64(
        out,
        "blocked_gates_and_rate",
        u64::from(s.blocked_gates_and_rate),
    );
    push_kv_u64(out, "ledger_checks", u64::from(s.ledger_checks));
}

/// Streams `GET /apps/url-router/policy` JSON into `out`.
pub fn write_url_router_status_json_into(
    out: &mut String,
    defaults: &UrlRouterPolicy,
    runs: u64,
    last_summary: Option<UrlSelftestSummary>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_str_lit(out, "ledger_format", "CRNURL01");
    out.push_str(
        ",\"blocked_schemes\":[\"javascript\",\"vbscript\",\"data\",\"blob\",\"about\",\"shell\"]",
    );
    push_kv_bool(out, "container_file_scheme_blocked", true);
    push_kv_bool(out, "zero_alloc_hot_path", true);
    out.push_str(",\"defaults\":{\"confirm_custom_schemes\":");
    push_bool(out, defaults.confirm_custom_schemes);
    push_kv_bool(out, "block_http_on_airgap", defaults.block_http_on_airgap);
    push_kv_bool(
        out,
        "block_all_while_locked",
        defaults.block_all_while_locked,
    );
    push_kv_u64(
        out,
        "max_launches_per_10s",
        u64::from(defaults.max_launches_per_10s),
    );
    out.push_str("},\"limits\":{\"max_url_bytes\":");
    push_u64_dec(out, MAX_URL_BYTES as u64);
    push_kv_u64(out, "max_scheme_bytes", MAX_SCHEME_BYTES as u64);
    push_kv_u64(out, "max_host_suffix_bytes", MAX_HOST_SUFFIX_BYTES as u64);
    push_kv_u64(out, "max_group_name_bytes", MAX_GROUP_NAME_BYTES as u64);
    push_kv_u64(out, "max_route_rules", MAX_ROUTE_RULES as u64);
    push_kv_u64(out, "rate_window_ms", RATE_WINDOW_MS);
    push_kv_u64(
        out,
        "max_launches_per_window",
        u64::from(MAX_LAUNCHES_PER_WINDOW_LIMIT),
    );
    out.push_str("},\"selftest\":");
    match last_summary {
        Some(s) => {
            out.push_str("{\"runs\":");
            push_u64_dec(out, runs);
            push_url_router_summary_fields(out, s);
            out.push('}');
        }
        None => write_unrun_selftest_json(out, runs),
    }
    out.push_str("}\n");
}

/// Streams `POST /apps/url-router/selftest` JSON into `out`.
pub fn write_url_router_selftest_json_into(
    out: &mut String,
    runs: u64,
    summary: UrlSelftestSummary,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_u64(out, "selftest_runs", runs);
    push_url_router_summary_fields(out, summary);
    out.push_str("}\n");
}

// ============================================================================
// 8. Compiler Differential JSON Streamers (`compiler_differential.rs`)
// ============================================================================

fn push_compiler_differential_report(out: &mut String, r: &DifferentialAcceptanceReport) {
    let crc = r.crc32();
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_str_lit(out, "codec_magic", "CRNDIF01");
    push_kv_0x8(out, "crc32", crc);
    push_kv_u64(out, "programs_tested", u64::from(r.programs_tested));
    push_kv_u64(out, "programs_matched", u64::from(r.programs_matched));
    push_kv_u64(
        out,
        "compile_fail_verified",
        u64::from(r.compile_fail_verified),
    );
    push_kv_u64(
        out,
        "clean_builds_verified",
        u64::from(r.clean_builds_verified),
    );
    push_kv_u64(
        out,
        "worst_perf_ratio_permille",
        u64::from(r.worst_perf_ratio_permille),
    );
    push_kv_u64(out, "total_network_calls", u64::from(r.total_network_calls));
    push_kv_u64(
        out,
        "total_linux_guest_launches",
        u64::from(r.total_linux_guest_launches),
    );
    push_kv_u64(
        out,
        "cancel_cycles_completed",
        u64::from(r.cancel_cycles_completed),
    );
    push_kv_u64(out, "max_revocation_ms", r.max_revocation_ms);
    push_kv_u64(out, "leaked_pages", r.leaked_pages);
    push_kv_u64(out, "leaked_grants", r.leaked_grants as u64);
    push_kv_u64(out, "leaked_fds", r.leaked_fds as u64);
    push_kv_u64(out, "leaked_handles", r.leaked_handles as u64);
    push_kv_u64(out, "latency_samples", r.latency_samples as u64);
    push_kv_u64(out, "latency_p50_us", r.latency_p50_us);
    push_kv_u64(out, "latency_p95_us", r.latency_p95_us);
    push_kv_u64(out, "latency_p99_us", r.latency_p99_us);
    push_kv_u64(out, "latency_max_us", r.latency_max_us);
    push_kv_u64(out, "throttle_events", u64::from(r.throttle_events));
    push_kv_u64(out, "pause_events", u64::from(r.pause_events));
    out.push_str(",\"corpus_digest\":\"");
    push_hex_32(out, &r.corpus_digest);
    out.push_str("\",\"artifact_sha256\":\"");
    push_hex_32(out, &r.artifact_sha256);
    out.push_str("\"}");
}

/// Streams `GET /toolchain/differential/status` JSON into `out` in a single pass.
pub fn write_compiler_differential_status_json_into(
    out: &mut String,
    selftest_runs: u64,
    last_report: Option<&DifferentialAcceptanceReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", COMPILER_DIFFERENTIAL_ABI_VERSION);
    push_kv_str_lit(out, "report_magic", "CRNDIF01");
    out.push_str(",\"gates\":{\"min_differential_programs\":");
    push_u64_dec(out, u64::from(MIN_DIFFERENTIAL_PROGRAMS));
    push_kv_u64(out, "required_clean_builds", REQUIRED_CLEAN_BUILDS as u64);
    push_kv_u64(out, "max_perf_ratio_permille", 1500);
    push_kv_u64(out, "max_cancel_revocation_ms", MAX_CANCEL_REVOCATION_MS);
    push_kv_u64(
        out,
        "min_cancel_stress_cycles",
        u64::from(MIN_CANCEL_STRESS_CYCLES),
    );
    push_kv_u64(out, "desktop_p99_budget_us", DESKTOP_P99_BUDGET_US);
    push_kv_u64(out, "max_network_calls", 0);
    push_kv_u64(out, "max_linux_guest_launches", 0);
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_report\":");
    match last_report {
        Some(r) => push_compiler_differential_report(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /toolchain/differential/selftest` JSON into `out` in a single pass.
pub fn write_compiler_differential_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &DifferentialAcceptanceReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"report\":");
    push_compiler_differential_report(out, report);
    out.push_str("}\n");
}

// ============================================================================
// 9. Unsaved Files & Work State Formatters (`unsaved_files.rs`, `work_state.rs`)
// ============================================================================

/// Formats `<name> could not save` into `out` without `core::fmt`.
#[inline]
pub fn write_unsaved_loss_title_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str(name);
    out.push_str(" could not save");
}

/// Formats `CranOS had to open the disk again. The last changes of <file>[ and other files] can be lost.`
#[inline]
pub fn write_unsaved_loss_body_into(out: &mut String, file: &str, more_files: bool) {
    out.clear();
    out.push_str("CranOS had to open the disk again. The last changes of ");
    out.push_str(file);
    if more_files {
        out.push_str(" and other files");
    }
    out.push_str(" can be lost.");
}

/// Snapshot of native work-state telemetry for `GET /desktop/work_state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkStateStatusView<'a> {
    pub editor_state: &'a str,
    pub editor_rev: u64,
    pub durable_rev: Option<u64>,
    pub volatile_rev: Option<u64>,
    pub volatile_ram: bool,
    pub captures_state: &'a str,
    pub native_state: &'a str,
}

/// Streams `GET /desktop/work_state` JSON into `out` matching kernel format byte-for-byte.
#[inline]
pub fn write_work_state_status_json_into(out: &mut String, v: &WorkStateStatusView<'_>) {
    out.clear();
    out.push_str("{\"editor\":{\"state\":\"");
    out.push_str(v.editor_state);
    out.push('"');
    push_kv_u64(out, "revision", v.editor_rev);
    out.push_str(",\"durable_revision\":");
    push_opt_u64(out, v.durable_rev);
    out.push_str(",\"volatile_revision\":");
    push_opt_u64(out, v.volatile_rev);
    push_kv_bool(out, "volatile_ram", v.volatile_ram);
    out.push('}');
    push_kv_str_lit(out, "captures", v.captures_state);
    push_kv_str_lit(out, "native", v.native_state);
    out.push('}');
}

// ============================================================================
// 10. Six Kernel Policy Endpoints JSON Streamers
// ============================================================================

fn push_net_route_selftest_report(out: &mut String, r: &NetRouteSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(
        out,
        "usb_before_ethernet_verified",
        r.usb_before_ethernet_verified,
    );
    push_kv_bool(
        out,
        "failover_failback_verified",
        r.failover_failback_verified,
    );
    push_kv_bool(
        out,
        "multi_peer_routing_verified",
        r.multi_peer_routing_verified,
    );
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "adversarial_probes_denied",
        u64::from(r.adversarial_probes_denied),
    );
    push_kv_u64(out, "unauthorized_hijacks", r.unauthorized_hijacks);
    push_kv_u64(
        out,
        "hotplug_churn_cycles",
        u64::from(r.hotplug_churn_cycles),
    );
    push_kv_bool(
        out,
        "persistence_roundtrip_verified",
        r.persistence_roundtrip_verified,
    );
    push_kv_bool(
        out,
        "secret_redaction_verified",
        r.secret_redaction_verified,
    );
    out.push('}');
}

/// Streams `GET /net/routes/policy` JSON into `out`.
pub fn write_net_route_policy_status_json_into(
    out: &mut String,
    net_ready: bool,
    airgap_mode: bool,
    selftest_runs: u64,
    last_selftest: Option<&NetRouteSelftestReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", NET_ROUTE_POLICY_ABI_VERSION);
    push_kv_str_lit(out, "profile_store_magic", "CRNNET01");
    push_kv_bool(out, "mac_binding_strict", true);
    push_kv_bool(out, "usb_peripheral_never_default", true);
    push_kv_bool(out, "primary_lan_collision_guard", true);
    push_kv_bool(out, "passphrases_redacted", true);
    push_kv_bool(out, "net_ready", net_ready);
    push_kv_bool(out, "airgap_mode", airgap_mode);
    out.push_str(",\"metrics\":{\"loopback\":");
    push_u64_dec(out, u64::from(METRIC_LOOPBACK));
    push_kv_u64(
        out,
        "physical_ethernet",
        u64::from(METRIC_PHYSICAL_ETHERNET),
    );
    push_kv_u64(out, "wifi_station", u64::from(METRIC_WIFI_STATION));
    push_kv_u64(
        out,
        "usb_explicit_uplink",
        u64::from(METRIC_USB_EXPLICIT_UPLINK),
    );
    push_kv_u64(
        out,
        "usb_peripheral_direct",
        u64::from(METRIC_USB_PERIPHERAL_DIRECT),
    );
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => push_net_route_selftest_report(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /net/routes/policy/selftest` JSON into `out`.
pub fn write_net_route_policy_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    net_ready: bool,
    airgap_mode: bool,
    report: &NetRouteSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    push_kv_bool(out, "net_ready", net_ready);
    push_kv_bool(out, "airgap_mode", airgap_mode);
    out.push_str(",\"report\":");
    push_net_route_selftest_report(out, report);
    out.push_str("}\n");
}

fn push_secret_vault_selftest(out: &mut String, r: &VaultSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(out, "auto_seal_verified", r.auto_seal_verified);
    push_kv_bool(out, "lockout_backoff_verified", r.lockout_backoff_verified);
    push_kv_bool(out, "sign_only_enforced", r.sign_only_enforced);
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "adversarial_probes_denied",
        u64::from(r.adversarial_probes_denied),
    );
    push_kv_u64(out, "unauthorized_disclosures", r.unauthorized_disclosures);
    push_kv_bool(out, "redaction_verified", r.redaction_verified);
    push_kv_bool(out, "codec_roundtrip_verified", r.codec_roundtrip_verified);
    push_kv_bool(out, "audit_chain_verified", r.audit_chain_verified);
    out.push('}');
}

/// Streams `GET /security/vault/policy` JSON into `out`.
pub fn write_secret_vault_status_json_into(
    out: &mut String,
    screen_locked: bool,
    default_crc32: u32,
    selftest_runs: u64,
    last_selftest: Option<&VaultSelftestReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", SECRET_VAULT_POLICY_ABI_VERSION);
    push_kv_str_lit(out, "policy_magic", "CRNVLT01");
    push_kv_0x8(out, "default_policy_crc32", default_crc32);
    push_kv_bool(out, "secrets_redacted", true);
    push_kv_bool(out, "auto_seal_on_lock_screen", true);
    push_kv_bool(out, "auto_seal_on_suspend", true);
    push_kv_bool(out, "screen_locked", screen_locked);
    out.push_str(",\"defaults\":{\"idle_seal_timeout_ms\":");
    push_u64_dec(out, DEFAULT_IDLE_SEAL_TIMEOUT_MS);
    push_kv_u64(out, "clipboard_ttl_ms", DEFAULT_CLIPBOARD_TTL_MS);
    push_kv_u64(out, "lease_ttl_ms", DEFAULT_LEASE_TTL_MS);
    push_kv_u64(
        out,
        "max_consecutive_failures",
        u64::from(DEFAULT_MAX_CONSECUTIVE_FAILURES),
    );
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => push_secret_vault_selftest(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /security/vault/selftest` JSON into `out`.
pub fn write_secret_vault_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    screen_locked: bool,
    report: &VaultSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    push_kv_bool(out, "screen_locked", screen_locked);
    push_kv_bool(out, "secrets_redacted", true);
    out.push_str(",\"report\":");
    push_secret_vault_selftest(out, report);
    out.push_str("}\n");
}

fn push_remote_access_selftest(out: &mut String, r: &RemoteAccessSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(
        out,
        "modes_and_subnets_verified",
        r.modes_and_subnets_verified,
    );
    push_kv_bool(out, "token_rotation_verified", r.token_rotation_verified);
    push_kv_bool(out, "peer_backoff_verified", r.peer_backoff_verified);
    push_kv_bool(
        out,
        "lock_screen_curtain_verified",
        r.lock_screen_curtain_verified,
    );
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "adversarial_probes_denied",
        u64::from(r.adversarial_probes_denied),
    );
    push_kv_u64(out, "unauthorized_allows", u64::from(r.unauthorized_allows));
    push_kv_bool(out, "codec_and_audit_verified", r.codec_and_audit_verified);
    out.push('}');
}

/// Snapshot of kernel remote-access policy status for `GET /security/remote/policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteAccessStatusView {
    pub screen_locked: bool,
    pub airgap_mode: bool,
    pub default_crc32: u32,
    pub selftest_runs: u64,
    pub last_selftest: Option<RemoteAccessSelftestReport>,
}

/// Streams `GET /security/remote/policy` JSON into `out`.
pub fn write_remote_access_status_json_into(out: &mut String, v: &RemoteAccessStatusView) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", REMOTE_ACCESS_POLICY_ABI_VERSION);
    push_kv_str_lit(out, "policy_magic", "CRNRMT01");
    push_kv_0x8(out, "default_policy_crc32", v.default_crc32);
    push_kv_bool(out, "tokens_redacted", true);
    push_kv_bool(out, "constant_time_sha256", true);
    push_kv_bool(out, "lock_screen_curtain", true);
    push_kv_bool(out, "screen_locked", v.screen_locked);
    push_kv_bool(out, "airgap_mode", v.airgap_mode);
    out.push_str(",\"defaults\":{\"mode\":\"token_required_lan\"");
    push_kv_bool(out, "vnc_enabled", false);
    push_kv_u64(
        out,
        "session_idle_timeout_ms",
        DEFAULT_SESSION_IDLE_TIMEOUT_MS,
    );
    push_kv_u64(
        out,
        "max_failed_attempts",
        u64::from(DEFAULT_MAX_FAILED_ATTEMPTS),
    );
    push_kv_u64(out, "base_backoff_ms", DEFAULT_BASE_BACKOFF_MS);
    push_kv_u64(out, "max_backoff_ms", DEFAULT_MAX_BACKOFF_MS);
    push_kv_u64(out, "max_allowlist_cidrs", MAX_ALLOWLIST_CIDRS as u64);
    out.push('}');
    push_kv_u64(out, "selftest_runs", v.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match v.last_selftest.as_ref() {
        Some(r) => push_remote_access_selftest(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /security/remote/selftest` JSON into `out`.
pub fn write_remote_access_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    screen_locked: bool,
    report: &RemoteAccessSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    push_kv_bool(out, "screen_locked", screen_locked);
    push_kv_bool(out, "tokens_redacted", true);
    out.push_str(",\"report\":");
    push_remote_access_selftest(out, report);
    out.push_str("}\n");
}

fn push_proc_macro_sandbox_selftest(out: &mut String, r: &ProcMacroSandboxSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(
        out,
        "fs_and_ring_jail_verified",
        r.fs_and_ring_jail_verified,
    );
    push_kv_bool(
        out,
        "env_scrub_determinism_verified",
        r.env_scrub_determinism_verified,
    );
    push_kv_bool(
        out,
        "bomb_and_quota_reclaim_verified",
        r.bomb_and_quota_reclaim_verified,
    );
    push_kv_bool(out, "expansion_cache_verified", r.expansion_cache_verified);
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "adversarial_probes_denied",
        u64::from(r.adversarial_probes_denied),
    );
    push_kv_u64(
        out,
        "unauthorized_escapes",
        u64::from(r.unauthorized_escapes),
    );
    push_kv_u64(
        out,
        "leaked_invocation_slots",
        r.leaked_invocation_slots as u64,
    );
    push_kv_bool(out, "codec_roundtrip_verified", r.codec_roundtrip_verified);
    out.push('}');
}

/// Streams `GET /toolchain/proc-macro/policy` JSON into `out`.
pub fn write_proc_macro_status_json_into(
    out: &mut String,
    default_crc32: u32,
    selftest_runs: u64,
    last_selftest: Option<&ProcMacroSandboxSelftestReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", PROC_MACRO_SANDBOX_ABI_VERSION);
    push_kv_str_lit(out, "policy_magic", "CRNPMX01");
    push_kv_0x8(out, "default_policy_crc32", default_crc32);
    push_kv_bool(out, "ring3_only", true);
    push_kv_bool(out, "network_forbidden", true);
    push_kv_bool(out, "zero_alloc_hot_path", true);
    push_kv_u64(
        out,
        "expansion_cache_capacity",
        MAX_EXPANSION_CACHE_ENTRIES as u64,
    );
    out.push_str(",\"defaults\":{\"max_wall_ms\":");
    push_u64_dec(out, DEFAULT_MAX_WALL_MS);
    push_kv_u64(out, "max_memory_mib", u64::from(DEFAULT_MAX_MEMORY_MIB));
    push_kv_u64(out, "max_output_kib", DEFAULT_MAX_OUTPUT_KIB as u64);
    push_kv_u64(
        out,
        "max_cargo_directives",
        DEFAULT_MAX_CARGO_DIRECTIVES as u64,
    );
    push_kv_bool(out, "allow_build_script_subproc", true);
    push_kv_bool(out, "strict_env_scrubbing", true);
    push_kv_u64(out, "source_date_epoch", DEFAULT_SOURCE_DATE_EPOCH);
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => push_proc_macro_sandbox_selftest(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /toolchain/proc-macro/selftest` JSON into `out`.
pub fn write_proc_macro_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &ProcMacroSandboxSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    push_kv_bool(out, "ring3_only", true);
    push_kv_bool(out, "network_forbidden", true);
    out.push_str(",\"report\":");
    push_proc_macro_sandbox_selftest(out, report);
    out.push_str("}\n");
}

fn push_package_update_selftest(out: &mut String, r: &PackageUpdateSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(out, "atomic_tx_verified", r.atomic_tx_verified);
    push_kv_bool(out, "offline_cache_verified", r.offline_cache_verified);
    push_kv_bool(out, "layer_ref_guard_verified", r.layer_ref_guard_verified);
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "adversarial_probes_denied",
        u64::from(r.adversarial_probes_denied),
    );
    push_kv_u64(out, "unauthorized_mutations", r.unauthorized_mutations);
    push_kv_u64(
        out,
        "churn_cycles_completed",
        u64::from(r.churn_cycles_completed),
    );
    push_kv_u64(out, "leaked_staging_slots", r.leaked_staging_slots as u64);
    push_kv_bool(
        out,
        "ledger_roundtrip_verified",
        r.ledger_roundtrip_verified,
    );
    out.push('}');
}

/// Streams `GET /packages/tx/policy` JSON into `out`.
pub fn write_package_update_status_json_into(
    out: &mut String,
    airgap_mode: bool,
    selftest_runs: u64,
    last_selftest: Option<&PackageUpdateSelftestReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", PACKAGE_UPDATE_POLICY_ABI_VERSION);
    push_kv_str_lit(out, "ledger_magic", "CRNPKG01");
    push_kv_bool(out, "atomic_staging", true);
    push_kv_bool(out, "anti_downgrade_default", true);
    push_kv_bool(out, "layer_ref_guard", true);
    push_kv_bool(out, "airgap_mode", airgap_mode);
    out.push_str(",\"limits\":{\"max_installed_packages\":");
    push_u64_dec(out, MAX_INSTALLED_PACKAGES as u64);
    push_kv_u64(out, "max_concurrent_txs", MAX_CONCURRENT_TXS as u64);
    push_kv_u64(
        out,
        "max_offline_cache_entries",
        MAX_OFFLINE_CACHE_ENTRIES as u64,
    );
    push_kv_u64(out, "default_cache_quota_bytes", DEFAULT_CACHE_QUOTA_BYTES);
    push_kv_u64(out, "max_layers", MAX_LAYERS as u64);
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => push_package_update_selftest(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /packages/tx/selftest` JSON into `out`.
pub fn write_package_update_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    airgap_mode: bool,
    report: &PackageUpdateSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    push_kv_bool(out, "airgap_mode", airgap_mode);
    out.push_str(",\"report\":");
    push_package_update_selftest(out, report);
    out.push_str("}\n");
}

fn push_app_watchdog_selftest(out: &mut String, r: &AppWatchdogSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    push_kv_bool(out, "energy_scoring_verified", r.energy_scoring_verified);
    push_kv_bool(
        out,
        "app_nap_and_refocus_verified",
        r.app_nap_and_refocus_verified,
    );
    push_kv_bool(
        out,
        "leak_slope_detector_verified",
        r.leak_slope_detector_verified,
    );
    push_kv_bool(
        out,
        "safety_invariants_verified",
        r.safety_invariants_verified,
    );
    push_kv_u64(
        out,
        "adversarial_probes_tested",
        u64::from(r.adversarial_probes_tested),
    );
    push_kv_u64(
        out,
        "forbidden_containment_actions",
        u64::from(r.forbidden_containment_actions),
    );
    push_kv_bool(out, "codec_roundtrip_verified", r.codec_roundtrip_verified);
    out.push('}');
}

/// Streams `GET /system/app-watchdog/policy` JSON into `out`.
pub fn write_app_watchdog_status_json_into(
    out: &mut String,
    default_crc32: u32,
    selftest_runs: u64,
    last_selftest: Option<&AppWatchdogSelftestReport>,
) {
    out.clear();
    out.push_str("{\"ok\":true");
    push_kv_0x16(out, "abi_version", APP_WATCHDOG_ABI_VERSION);
    push_kv_str_lit(out, "policy_magic", "CRNWAT01");
    push_kv_0x8(out, "default_policy_crc32", default_crc32);
    push_kv_bool(out, "zero_alloc_hot_path", true);
    push_kv_u64(out, "max_watched_apps", MAX_WATCHED_APPS as u64);
    push_kv_u64(out, "rss_history_window", RSS_HISTORY_WINDOW as u64);
    out.push_str(",\"defaults\":{\"app_nap_enabled\":true");
    push_kv_bool(out, "battery_strict_mode", true);
    push_kv_u64(
        out,
        "bg_cpu_threshold_permille",
        u64::from(DEFAULT_BG_CPU_THRESHOLD_PERMILLE),
    );
    push_kv_u64(
        out,
        "runaway_dwell_samples",
        u64::from(DEFAULT_RUNAWAY_DWELL_SAMPLES),
    );
    push_kv_u64(
        out,
        "hang_threshold_ms",
        u64::from(DEFAULT_HANG_THRESHOLD_MS),
    );
    push_kv_u64(
        out,
        "leak_slope_kib_per_sample",
        u64::from(DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE),
    );
    push_kv_u64(
        out,
        "bg_throttle_cap_permille",
        u64::from(DEFAULT_BG_THROTTLE_CAP_PERMILLE),
    );
    push_kv_u64(out, "disk_thrash_iops", u64::from(DEFAULT_DISK_THRASH_IOPS));
    push_kv_u64(
        out,
        "energy_drain_threshold",
        u64::from(DEFAULT_ENERGY_DRAIN_THRESHOLD),
    );
    push_kv_u64(
        out,
        "ephemeral_hard_rss_kib",
        DEFAULT_EPHEMERAL_HARD_RSS_KIB,
    );
    out.push('}');
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => push_app_watchdog_selftest(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /system/app-watchdog/selftest` JSON into `out`.
pub fn write_app_watchdog_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &AppWatchdogSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    push_kv_u64(out, "selftest_runs", selftest_runs);
    out.push_str(",\"report\":");
    push_app_watchdog_selftest(out, report);
    out.push_str("}\n");
}
