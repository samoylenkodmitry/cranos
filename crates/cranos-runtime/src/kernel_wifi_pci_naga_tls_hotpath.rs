#![forbid(unsafe_code)]
//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) zero-allocation hot-path helpers
//! shared between `cranos-kernel` and host integration tests across seven kernel subsystems:
//! 1. Inline small-item container (`SmallItemList`) for dialog targets (`native/documents.rs`)
//! 2. PCI passthrough error formatters, primary BAR1 lookup, bit-scan IRQ dispatch, and MSI-X
//!    window bounds (`pci_passthrough.rs`)
//! 3. TLS 1.3 leaf-certificate scratch reset and exact-capacity failure formatter (`tls.rs`)
//! 4. Single-pass native toolchain sysroot asset planner and JSON capacity estimator (`toolchain.rs`)
//! 5. AX200 Wi-Fi redacted profile display, FNV-1a UI digest, and flat rate-table decode
//!    (`wifi/service.rs`, `wifi/rings.rs`)
//! 6. Packed `CRNP_NAGA_V1` structural hashing primitives (`wgpu_naga_hash.rs`)

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};
use core::ops::Range;

use crate::kernel_zim_config_hotpath::{
    SysrootLibKind, ToolchainScanView, classify_sysroot_lib_path,
};
use crate::pci_passthrough::{BarKind, BarMapping, BarSpec};
use crate::shader_handles::{CanonicalHasher, fnv1a64};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_hex_u8_2(out: &mut String, byte: u8) {
    let buf = [
        HEX_LOWER[(byte >> 4) as usize],
        HEX_LOWER[(byte & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u16_04(out: &mut String, val: u16) {
    let buf = [
        b'0',
        b'x',
        HEX_LOWER[((val >> 12) & 0x0F) as usize],
        HEX_LOWER[((val >> 8) & 0x0F) as usize],
        HEX_LOWER[((val >> 4) & 0x0F) as usize],
        HEX_LOWER[(val & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_u8_dec(out: &mut String, val: u8) {
    let mut v = val;
    let mut buf = [0u8; 3];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10);
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

// ---------------------------------------------------------------------------
// 1. Fixed Inline Storage With Heap Spill (`native/documents.rs`)
// ---------------------------------------------------------------------------

/// Stack-inline small vector holding up to `N` non-`Copy` values before spilling to heap `Vec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmallItemList<T, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T, const N: usize> Default for SmallItemList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> SmallItemList<T, N> {
    /// Creates an empty inline-first list with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [const { None }; N],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Appends `item`, keeping up to `N` items inline on the stack before spilling to heap.
    #[inline]
    pub fn push(&mut self, item: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = Some(item);
            self.inline_len += 1;
        } else {
            self.overflow.push(item);
        }
    }

    /// Returns total number of stored items across inline and overflow storage.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    /// Returns `true` when zero items are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    /// Returns `true` when no heap spill allocation was needed.
    #[inline]
    pub fn is_inline_only(&self) -> bool {
        self.overflow.is_empty()
    }

    /// Iterates over all stored items in insertion order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.inline[..self.inline_len]
            .iter()
            .flatten()
            .chain(self.overflow.iter())
    }
}

// ---------------------------------------------------------------------------
// 2. PCIe Passthrough Hot-Path & Diagnostic Helpers (`pci_passthrough.rs`)
// ---------------------------------------------------------------------------

/// Writes `"invalid host PCI BDF {bus:02x}:{dev:02x}.{func}"` directly into `out`.
#[inline]
pub fn write_pci_invalid_bdf_err_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    out.clear();
    out.reserve(32);
    out.push_str("invalid host PCI BDF ");
    push_hex_u8_2(out, bus);
    out.push(':');
    push_hex_u8_2(out, dev);
    out.push('.');
    push_u8_dec(out, func);
}

/// Formats `"invalid host PCI BDF {bus:02x}:{dev:02x}.{func}"` without `core::fmt`.
#[inline]
pub fn format_invalid_host_pci_bdf_err(bus: u8, dev: u8, func: u8) -> String {
    let mut out = String::with_capacity(32);
    write_pci_invalid_bdf_err_into(&mut out, bus, dev, func);
    out
}

/// Writes `"host GPU function {bus:02x}:{dev:02x}.{func} returned invalid vendor {vendor_id:#06x}"`
/// directly into `out`.
#[inline]
pub fn write_pci_invalid_vendor_err_into(
    out: &mut String,
    bus: u8,
    dev: u8,
    func: u8,
    vendor_id: u16,
) {
    out.clear();
    out.reserve(64);
    out.push_str("host GPU function ");
    push_hex_u8_2(out, bus);
    out.push(':');
    push_hex_u8_2(out, dev);
    out.push('.');
    push_u8_dec(out, func);
    out.push_str(" returned invalid vendor ");
    push_hex_u16_04(out, vendor_id);
}

/// Formats the invalid physical PCI vendor error string without `core::fmt`.
#[inline]
pub fn format_invalid_pci_vendor_err(bus: u8, dev: u8, func: u8, vendor_id: u16) -> String {
    let mut out = String::with_capacity(64);
    write_pci_invalid_vendor_err_into(&mut out, bus, dev, func, vendor_id);
    out
}

/// Extracts the active prefetchable BAR1 `(guest_gpa_range, host_hpa)` on GPU function 0 from
/// an existing mapped BAR slice without heap allocations.
#[inline]
pub fn extract_primary_bar1_mapping(mappings: &[BarMapping]) -> Option<(Range<u64>, u64)> {
    for m in mappings {
        if m.guest_addr.func == 0
            && m.bar_index == Some(1)
            && m.prefetchable
            && let Some(end) = m.guest_base.checked_add(m.size)
        {
            return Some((m.guest_base..end, m.host_base));
        }
    }
    None
}

/// Extracts configured prefetchable BAR1 `(host_base, host_base, size)` in O(1) directly from
/// a 6-slot PCI BAR array on GPU function 0.
#[inline]
pub const fn extract_primary_bar1_spec(bars: &[Option<BarSpec>; 6]) -> Option<(u64, u64, u64)> {
    let Some(b) = bars[1] else {
        return None;
    };
    if b.index == 1
        && matches!(
            b.kind,
            BarKind::Mem32 { prefetchable: true } | BarKind::Mem64 { prefetchable: true }
        )
    {
        Some((b.host_base, b.host_base, b.size))
    } else {
        None
    }
}

/// Pops the lowest set bit index (`0..32`) from `mask` in O(1) CPU cycles.
#[inline]
pub const fn pop_next_set_slot(mask: &mut u32) -> Option<usize> {
    if *mask == 0 {
        return None;
    }
    let slot = mask.trailing_zeros() as usize;
    *mask &= *mask - 1;
    Some(slot)
}

/// Finds the lowest pending guest LAPIC interrupt vector (`>= 0x20`) in a 256-bit bitmap.
#[inline]
pub const fn first_pending_guest_vector(bitmap: &[u64; 4]) -> Option<u8> {
    let mut word_idx = 0usize;
    while word_idx < 4 {
        let mut word = bitmap[word_idx];
        if word_idx == 0 {
            word &= !0xFFFF_FFFFu64;
        }
        if word != 0 {
            let bit = word.trailing_zeros() as u8;
            return Some(((word_idx as u8) << 6) | bit);
        }
        word_idx += 1;
    }
    None
}

/// Computes the BAR-relative byte interval `[start, end)` covered by an MSI-X vector table.
#[inline]
pub const fn msix_trap_table_window(table_offset: u32, table_size: u16) -> (u64, u64) {
    let start = table_offset as u64;
    let end = start.saturating_add((table_size as u64) * 16);
    (start, end)
}

// ---------------------------------------------------------------------------
// 3. TLS 1.3 Scratch & Diagnostics (`tls.rs`)
// ---------------------------------------------------------------------------

/// Initial capacity reserved for pooled TLS leaf X.509 DER certificate buffers.
pub const TLS_LEAF_DER_INITIAL_CAP: usize = 2048;

/// Maximum leaf DER buffer capacity retained in `TLS_SCRATCH_POOL` across connections.
pub const TLS_LEAF_DER_MAX_RETAIN_CAP: usize = 16 * 1024;

/// Zeroes, clears, and bounds retained capacity of a pooled TLS certificate buffer before reuse.
#[inline]
pub fn reset_tls_leaf_der(buf: &mut Vec<u8>) {
    buf.fill(0);
    buf.clear();
    if buf.capacity() > TLS_LEAF_DER_MAX_RETAIN_CAP {
        buf.shrink_to(TLS_LEAF_DER_INITIAL_CAP);
    }
}

/// Formats `"TLS 1.3 failed for {host} (aes128={first_err:?}, aes256={second_err:?})"` directly
/// into `out`, reusing `out` capacity.
pub fn write_tls13_failed_err_into(
    out: &mut String,
    host: &str,
    first_err: &dyn fmt::Debug,
    second_err: &dyn fmt::Debug,
) {
    out.clear();
    out.reserve(72 + host.len());
    out.push_str("TLS 1.3 failed for ");
    out.push_str(host);
    out.push_str(" (aes128=");
    let _ = write!(out, "{first_err:?}");
    out.push_str(", aes256=");
    let _ = write!(out, "{second_err:?}");
    out.push(')');
}

/// Formats the TLS 1.3 dual-cipher failure message in a single pre-sized allocation.
pub fn format_tls13_failed_err(
    host: &str,
    first_err: &dyn fmt::Debug,
    second_err: &dyn fmt::Debug,
) -> String {
    let mut out = String::with_capacity(72 + host.len());
    write_tls13_failed_err_into(&mut out, host, first_err, second_err);
    out
}

// ---------------------------------------------------------------------------
// 4. Native Toolchain Single-Pass Planner & JSON Estimator (`toolchain.rs`)
// ---------------------------------------------------------------------------

/// Mirrors kernel `SysrootGrant` selection variants for pure host testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeSysrootGrantKind {
    /// Load only the requested executable (`bin/ld`) with no sysroot files.
    ExecutableOnly,
    /// Mount only `<target>.json` with zero prebuilt `.rlib`/`.rmeta` archives.
    TargetSpecOnly,
    /// Mount `<target>.json` plus `libcore` and `libcompiler_builtins`.
    SandboxOnly,
    /// Mount Rust stdlib while omitting `libcranos_hosted` and `libcranos_runtime`.
    WithoutHostedRuntime,
    /// Mount every target sysroot library beneath `lib/rustlib/<target>/lib/`.
    Full,
}

/// Single-pass resolved indices inside [`crate::toolchain::Catalog::files`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSysrootPlan {
    /// Catalog index of the `libcore-*.rlib` archive.
    pub core_rlib_idx: usize,
    /// Catalog index of the `libcompiler_builtins-*.rlib` archive.
    pub builtins_rlib_idx: usize,
    /// Catalog indices of sysroot library files selected by the active grant.
    pub selected_indices: Vec<usize>,
}

/// Validates tool presence and selects required `core`/`compiler_builtins`/sysroot library
/// indices in a single pass over `paths` (replacing 5 separate catalog searches/scans).
pub fn plan_native_sysroot_paths<'a, I>(
    paths: I,
    target: &str,
    grant: NativeSysrootGrantKind,
) -> Result<NativeSysrootPlan, &'static str>
where
    I: IntoIterator<Item = &'a str>,
{
    let iter = paths.into_iter();
    let (hint_lower, _) = iter.size_hint();
    let collect_libs = !matches!(
        grant,
        NativeSysrootGrantKind::ExecutableOnly | NativeSysrootGrantKind::TargetSpecOnly
    );
    let mut selected_indices = if collect_libs {
        Vec::with_capacity(hint_lower)
    } else {
        Vec::new()
    };
    let mut has_rustc = false;
    let mut has_ld = false;
    let mut core_rlib_idx: Option<usize> = None;
    let mut builtins_rlib_idx: Option<usize> = None;

    for (idx, path) in iter.enumerate() {
        if path == "bin/rustc" {
            has_rustc = true;
            continue;
        }
        if path == "bin/ld" {
            has_ld = true;
            continue;
        }
        let Some(kind) = classify_sysroot_lib_path(path, target) else {
            continue;
        };
        match kind {
            SysrootLibKind::Core { is_rlib: true } if core_rlib_idx.is_none() => {
                core_rlib_idx = Some(idx);
            }
            SysrootLibKind::CompilerBuiltins { is_rlib: true } if builtins_rlib_idx.is_none() => {
                builtins_rlib_idx = Some(idx);
            }
            _ => {}
        }
        if !collect_libs {
            continue;
        }
        let include = match grant {
            NativeSysrootGrantKind::SandboxOnly => matches!(
                kind,
                SysrootLibKind::Core { .. } | SysrootLibKind::CompilerBuiltins { .. }
            ),
            NativeSysrootGrantKind::WithoutHostedRuntime => !matches!(
                kind,
                SysrootLibKind::CranosHosted | SysrootLibKind::CranosRuntime
            ),
            NativeSysrootGrantKind::Full => true,
            NativeSysrootGrantKind::ExecutableOnly | NativeSysrootGrantKind::TargetSpecOnly => {
                false
            }
        };
        if include {
            selected_indices.push(idx);
        }
    }

    if !has_rustc || !has_ld {
        return Err("native compiler or linker missing from toolchain volume");
    }
    let core_rlib_idx = core_rlib_idx.ok_or("missing libcore archive")?;
    let builtins_rlib_idx = builtins_rlib_idx.ok_or("missing libcompiler_builtins archive")?;
    Ok(NativeSysrootPlan {
        core_rlib_idx,
        builtins_rlib_idx,
        selected_indices,
    })
}

/// Formats `"{target}.json"` in a single exact-capacity allocation.
#[inline]
pub fn format_toolchain_target_spec_name(target: &str) -> String {
    let mut out = String::with_capacity(target.len() + 5);
    out.push_str(target);
    out.push_str(".json");
    out
}

/// Computes an exact single-allocation capacity estimate for `write_toolchain_scan_status_json`.
#[inline]
pub fn estimate_toolchain_scan_json_len(view: ToolchainScanView<'_>, target: &str) -> usize {
    match view {
        ToolchainScanView::Running | ToolchainScanView::Cancelled => 48,
        ToolchainScanView::Failed(reason) => 64 + reason.len().saturating_mul(2),
        ToolchainScanView::Verified(cat) => {
            224 + cat.commit.len() + cat.release.len() + target.len()
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Wi-Fi Service Diagnostics & AX200 Rate Decode (`wifi/service.rs`, `wifi/rings.rs`)
// ---------------------------------------------------------------------------

/// Computes a non-zero FNV-1a-64 digest for `Some(text)` or `0` for `None`.
#[inline]
pub fn fnv1a64_opt_nz(s: Option<&str>) -> u64 {
    match s {
        Some(text) => fnv1a64(text.as_bytes()).max(1),
        None => 0,
    }
}

/// Zero-allocation [`fmt::Display`] formatter matching `WifiProfile::redacted_summary`
/// byte-for-byte for kernel log lines without temporary `String` allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedactedWifiProfileDisplay<'a> {
    /// Network SSID.
    pub ssid: &'a str,
    /// Static security policy string (`"open"` / `"wpa2-psk"`).
    pub security: &'a str,
    /// Whether auto-connect is enabled.
    pub auto_connect: bool,
    /// Profile priority rank.
    pub priority: u8,
}

impl fmt::Display for RedactedWifiProfileDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ssid={} security={} auto={} prio={}",
            self.ssid, self.security, self.auto_connect, self.priority
        )
    }
}

static MCS_RATE_MBPS_TABLE: [[u32; 10]; 8] = [
    [7, 13, 20, 26, 39, 52, 59, 65, 78, 87],         // 20 MHz LGI
    [7, 14, 22, 29, 43, 58, 65, 72, 87, 96],         // 20 MHz SGI
    [14, 27, 41, 54, 81, 108, 122, 135, 162, 180],   // 40 MHz LGI
    [15, 30, 45, 60, 90, 120, 135, 150, 180, 200],   // 40 MHz SGI
    [29, 59, 88, 117, 176, 234, 263, 293, 351, 390], // 80 MHz LGI
    [33, 65, 98, 130, 195, 260, 293, 325, 390, 433], // 80 MHz SGI
    [59, 117, 176, 234, 351, 468, 527, 585, 702, 780], // 160 MHz LGI
    [65, 130, 195, 260, 390, 520, 585, 650, 780, 867], // 160 MHz SGI
];
static OFDM_RATE_MBPS_TABLE: [u32; 8] = [6, 9, 12, 18, 24, 36, 48, 54];
static CCK_RATE_MBPS_TABLE: [u32; 4] = [1, 2, 6, 11];

/// Decodes an Intel AX200 `rate_n_flags` word (v1 or v2 format) via flat static lookup tables,
/// matching `wifi/rings.rs::decode_iwl_rate_mbps` across all 32-bit inputs.
#[inline]
pub fn decode_iwl_rate_mbps_flat(rate_n_flags: u32, is_v2: bool) -> Option<u32> {
    let lookup_mcs = |mcs: usize, nss: u32, bw: u32, sgi: bool| -> Option<u32> {
        if mcs >= 10 || nss == 0 || bw >= 4 {
            return None;
        }
        let row = ((bw as usize) << 1) | usize::from(sgi);
        Some(MCS_RATE_MBPS_TABLE[row][mcs] * nss)
    };

    if is_v2 {
        let mod_type = (rate_n_flags >> 8) & 0x7;
        let bw = (rate_n_flags >> 11) & 0x7;
        let sgi = (rate_n_flags & (1 << 20)) != 0;
        match mod_type {
            0 => CCK_RATE_MBPS_TABLE
                .get((rate_n_flags & 0x3) as usize)
                .copied(),
            1 => OFDM_RATE_MBPS_TABLE
                .get((rate_n_flags & 0x7) as usize)
                .copied(),
            2 => {
                let mcs = (rate_n_flags & 0x7) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            3 => {
                let mcs = (rate_n_flags & 0xF) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            _ => None,
        }
    } else {
        let bw = (rate_n_flags >> 11) & 0x3;
        let sgi = (rate_n_flags & (1 << 13)) != 0;
        if (rate_n_flags & (1 << 26)) != 0 {
            let mcs = (rate_n_flags & 0xF) as usize;
            let nss = ((rate_n_flags >> 4) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 8)) != 0 {
            let mcs = (rate_n_flags & 0x7) as usize;
            let nss = ((rate_n_flags >> 3) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 10)) != 0 {
            match rate_n_flags & 0xFF {
                10 => Some(1),
                20 => Some(2),
                55 => Some(6),
                110 => Some(11),
                _ => None,
            }
        } else {
            match rate_n_flags & 0xFF {
                0x0D => Some(6),
                0x0F => Some(9),
                0x05 => Some(12),
                0x07 => Some(18),
                0x09 => Some(24),
                0x0B => Some(36),
                0x01 => Some(48),
                0x03 => Some(54),
                _ => None,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Packed `CRNP_NAGA_V1` Structural Hashing Primitives (`wgpu_naga_hash.rs`)
// ---------------------------------------------------------------------------

/// Mixes `TypeInner::Scalar(Scalar { kind, width })` with packed 16-bit kind/width tail.
#[inline]
pub fn write_naga_type_scalar(h: &mut CanonicalHasher, kind_tag: u8, width: u8) {
    h.write_tag(1);
    h.write_u16(u16::from_le_bytes([kind_tag, width]));
}

/// Mixes `TypeInner::Vector { size, scalar }` in a single 32-bit `CanonicalHasher` word.
#[inline]
pub fn write_naga_type_vector(h: &mut CanonicalHasher, size: u8, kind_tag: u8, width: u8) {
    h.write_u32(u32::from_le_bytes([2, size, kind_tag, width]));
}

/// Mixes `TypeInner::Matrix { columns, rows, scalar }` using one tag byte + one 32-bit word.
#[inline]
pub fn write_naga_type_matrix(
    h: &mut CanonicalHasher,
    columns: u8,
    rows: u8,
    kind_tag: u8,
    width: u8,
) {
    h.write_tag(3);
    h.write_u32(u32::from_le_bytes([columns, rows, kind_tag, width]));
}

/// Mixes `TypeInner::CooperativeMatrix` using packed 32-bit + 16-bit words.
#[inline]
pub fn write_naga_coop_matrix(
    h: &mut CanonicalHasher,
    columns: u8,
    rows: u8,
    kind_tag: u8,
    width: u8,
    role_tag: u8,
) {
    h.write_u32(u32::from_le_bytes([4, columns, rows, kind_tag]));
    h.write_u16(u16::from_le_bytes([width, role_tag]));
}

/// Mixes `Expression::CooperativeLoad` using packed 32-bit header + handles + layout bool.
#[inline]
pub fn write_naga_coop_load(
    h: &mut CanonicalHasher,
    columns: u8,
    rows: u8,
    role_tag: u8,
    pointer: usize,
    stride: usize,
    row_major: bool,
) {
    h.write_u32(u32::from_le_bytes([35, columns, rows, role_tag]));
    h.write_handle(pointer);
    h.write_handle(stride);
    h.write_bool(row_major);
}

/// Mixes a tagged single-handle Naga IR node (`tag`, `handle`).
#[inline]
pub fn write_naga_tagged_handle(h: &mut CanonicalHasher, tag: u8, handle: usize) {
    h.write_tag(tag);
    h.write_handle(handle);
}

/// Mixes a tagged two-handle Naga IR node (`tag`, `a`, `b`).
#[inline]
pub fn write_naga_tagged_handle2(h: &mut CanonicalHasher, tag: u8, a: usize, b: usize) {
    h.write_tag(tag);
    h.write_handle(a);
    h.write_handle(b);
}

/// Mixes a tagged three-handle Naga IR node (`tag`, `a`, `b`, `c`).
#[inline]
pub fn write_naga_tagged_handle3(h: &mut CanonicalHasher, tag: u8, a: usize, b: usize, c: usize) {
    h.write_tag(tag);
    h.write_handle(a);
    h.write_handle(b);
    h.write_handle(c);
}

/// Mixes a tagged `u32` Naga IR field (`tag`, `val`).
#[inline]
pub fn write_naga_tagged_u32(h: &mut CanonicalHasher, tag: u8, val: u32) {
    h.write_tag(tag);
    h.write_u32(val);
}

/// Mixes `Expression::AccessIndex { base, index }` (`tag = 7`).
#[inline]
pub fn write_naga_access_index(h: &mut CanonicalHasher, base: usize, index: u32) {
    h.write_tag(7);
    h.write_handle(base);
    h.write_u32(index);
}

/// Mixes `Expression::Swizzle { size, vector, pattern }` with packed 4-byte pattern.
#[inline]
pub fn write_naga_swizzle(h: &mut CanonicalHasher, size: u8, vector: usize, pattern: [u8; 4]) {
    h.write_u16(u16::from_le_bytes([9, size]));
    h.write_handle(vector);
    h.write_u32(u32::from_le_bytes(pattern));
}

/// Mixes `Expression::Unary { op, expr }` (`tag = 17`) using a packed 16-bit prefix.
#[inline]
pub fn write_naga_unary(h: &mut CanonicalHasher, op_tag: u8, expr: usize) {
    h.write_u16(u16::from_le_bytes([17, op_tag]));
    h.write_handle(expr);
}

/// Mixes `Expression::Binary { op, left, right }` (`tag = 18`) using a packed 16-bit prefix.
#[inline]
pub fn write_naga_binary(h: &mut CanonicalHasher, op_tag: u8, left: usize, right: usize) {
    h.write_u16(u16::from_le_bytes([18, op_tag]));
    h.write_handle(left);
    h.write_handle(right);
}

/// Mixes `Expression::Derivative { axis, ctrl, expr }` (`tag = 20`).
#[inline]
pub fn write_naga_derivative(h: &mut CanonicalHasher, axis_tag: u8, ctrl_tag: u8, expr: usize) {
    h.write_tag(20);
    h.write_u16(u16::from_le_bytes([axis_tag, ctrl_tag]));
    h.write_handle(expr);
}

/// Mixes `Expression::Relational { fun, argument }` (`tag = 21`) using a packed 16-bit prefix.
#[inline]
pub fn write_naga_relational(h: &mut CanonicalHasher, fun_tag: u8, argument: usize) {
    h.write_u16(u16::from_le_bytes([21, fun_tag]));
    h.write_handle(argument);
}

/// Mixes `Expression::Math { fun, arg, arg1, arg2, arg3 }` (`tag = 22`).
#[inline]
pub fn write_naga_math(
    h: &mut CanonicalHasher,
    fun_tag: u8,
    arg: usize,
    arg1: Option<usize>,
    arg2: Option<usize>,
    arg3: Option<usize>,
) {
    h.write_u16(u16::from_le_bytes([22, fun_tag]));
    h.write_handle(arg);
    h.write_opt_handle(arg1);
    h.write_opt_handle(arg2);
    h.write_opt_handle(arg3);
}

/// Mixes `Statement::Emit(start..end)` (`tag = 1`) using a packed 64-bit little-endian interval.
#[inline]
pub fn write_naga_emit_range(h: &mut CanonicalHasher, start: u32, end: u32) {
    h.write_tag(1);
    h.write_u64(u64::from(start) | (u64::from(end) << 32));
}

/// Mixes `Statement::SubgroupCollectiveOperation` (`tag = 23`).
#[inline]
pub fn write_naga_subgroup_collective(
    h: &mut CanonicalHasher,
    op: u8,
    collective_op: u8,
    argument: usize,
    result: usize,
) {
    h.write_tag(23);
    h.write_u16(u16::from_le_bytes([op, collective_op]));
    h.write_handle(argument);
    h.write_handle(result);
}

/// Mixes `Statement::SubgroupBallotFindBit` (`tag = 24`).
#[inline]
pub fn write_naga_subgroup_find_bit(
    h: &mut CanonicalHasher,
    order_tag: u8,
    argument: usize,
    result: usize,
) {
    h.write_u16(u16::from_le_bytes([24, order_tag]));
    h.write_handle(argument);
    h.write_handle(result);
}

/// Mixes `Literal::Bool(value)` (`tag = 10`).
#[inline]
pub fn write_naga_literal_bool(h: &mut CanonicalHasher, val: bool) {
    h.write_u16(u16::from_le_bytes([10, u8::from(val)]));
}

/// Mixes `Literal::U32` / `I32` / `U16` / `I16` / `U64` / `I64` / `F32` / `F64` / `Abstract*` tags.
#[inline]
pub fn write_naga_tagged_tag_bool(h: &mut CanonicalHasher, tag: u8, flag: bool) {
    h.write_u16(u16::from_le_bytes([tag, u8::from(flag)]));
}
