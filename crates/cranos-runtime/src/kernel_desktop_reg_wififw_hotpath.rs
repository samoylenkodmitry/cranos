#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path scanners, formatters, lookup tables,
//! and geometry helpers shared across CranOS bare-metal desktop, app registry, interactive
//! UI, and Intel AX200 firmware modules (`cranpose_host`, `desktop`, `desktop_bridge`,
//! `app_registry`, `interactive`, and `wifi/firmware`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::app_config_bridge_hotpath::{
    is_ignored_windows_exe, score_windows_exe, starts_with_ascii_ignore_case,
};
use crate::app_model::{
    ContainerProfile, DEFAULT_WIN11_IMAGE_PATH, is_windows_vm_profile,
    normalize_windows_image_path_into,
};
use crate::kernel_io_drivers_hotpath::{
    IWL_TLV_HEADER_LEN, for_each_iwl_tlv, validate_iwl_tlv_header,
};
use crate::openai_sse::{push_i32_dec, push_json_escape_loose, push_u64_dec};
use crate::ui_apps_drvhost_hotpath::write_friendly_program_label_into;

// ============================================================================
// Intel AX200 Firmware TLV Single-Pass Pre-Validator & Formatter Helpers
// ============================================================================

/// Intel TLV runtime code/data section record type (`TLV_SEC_RT`).
pub const IWL_TLV_SEC_RT: u32 = 19;
/// Intel TLV PHY SKU record type.
pub const IWL_TLV_PHY_SKU: u32 = 23;
/// Intel TLV firmware API changes bitmask record type.
pub const IWL_TLV_API_CHANGES_SET: u32 = 29;
/// Intel TLV enabled capabilities bitmask record type.
pub const IWL_TLV_ENABLED_CAPABILITIES: u32 = 30;
/// Intel TLV supported scan channels count record type.
pub const IWL_TLV_N_SCAN_CHANNELS: u32 = 31;
/// Intel TLV firmware version triplet record type.
pub const IWL_TLV_FW_VERSION: u32 = 36;
/// Intel TLV firmware command version table record type.
pub const IWL_TLV_CMD_VERSIONS: u32 = 48;

/// Section offset sentinel separating CPU1 (LMAC) and CPU2 (UMAC) firmware sections.
pub const IWL_CPU1_CPU2_SEPARATOR_SECTION: u32 = 0xFFFF_CCCC;
/// Section offset sentinel marking paging sections.
pub const IWL_PAGING_SEPARATOR_SECTION: u32 = 0xAAAA_BBBB;

/// Pre-validated scalar metadata and exact section capacities extracted from an Intel `IWL\n`
/// TLV firmware image in a single zero-allocation linear scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IwlTlvSummary {
    /// Decoded PHY SKU identifier (`0` when absent).
    pub phy_sku: u32,
    /// Decoded scan channel count clamped to `1..=67` (defaults to `67`).
    pub n_scan_channels: u32,
    /// Accumulated ucode API bitmask words.
    pub ucode_api: [u32; 4],
    /// Accumulated firmware capability bitmask words.
    pub enabled_capa: [u32; 4],
    /// Optional firmware `(major, minor, api)` version triplet when `major != 0`.
    pub fw_version_triplet: Option<(u32, u32, u32)>,
    /// Exclusive end byte offset in `raw` (`raw[8..human_version_end]`) of the header human version string.
    pub human_version_end: usize,
    /// Exact count of LMAC runtime sections to reserve upfront.
    pub lmac_count: usize,
    /// Exact count of UMAC runtime sections to reserve upfront.
    pub umac_count: usize,
    /// Exact count of paging sections to reserve upfront.
    pub paging_count: usize,
    /// Exact count of 4-byte command version entries to reserve upfront.
    pub cmd_ver_count: usize,
}

/// Fail-closed validation error returned by [`scan_iwl_tlv_summary`] before any section heap
/// buffers are allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IwlTlvScanError {
    /// Image buffer is shorter than the 88-byte Intel `IWL\n` header.
    TruncatedBeforeHeader,
    /// Header leading zero word or `IWL\n` magic failed validation.
    InvalidMagic,
    /// A TLV record header claims more bytes than remain in the image.
    TruncatedTlv { tlv_type: u32, tlv_len: usize },
    /// Parsed TLV stream lacked LMAC or UMAC firmware sections.
    MissingSections,
}

/// Validates an Intel `IWL\n` TLV firmware image and extracts scalar metadata and exact section
/// capacities in a single zero-allocation pass, rejecting corrupt or incomplete images before
/// allocating section buffers.
pub fn scan_iwl_tlv_summary(raw: &[u8]) -> Result<IwlTlvSummary, IwlTlvScanError> {
    let human_bytes = validate_iwl_tlv_header(raw).map_err(|_| {
        if raw.len() < IWL_TLV_HEADER_LEN {
            IwlTlvScanError::TruncatedBeforeHeader
        } else {
            IwlTlvScanError::InvalidMagic
        }
    })?;

    let mut summary = IwlTlvSummary {
        phy_sku: 0,
        n_scan_channels: 67,
        ucode_api: [0u32; 4],
        enabled_capa: [0u32; 4],
        fw_version_triplet: None,
        human_version_end: 8 + human_bytes.len(),
        lmac_count: 0,
        umac_count: 0,
        paging_count: 0,
        cmd_ver_count: 0,
    };
    let mut phase = 0u8;

    for_each_iwl_tlv(raw, |tlv_type, body| match tlv_type {
        IWL_TLV_SEC_RT if body.len() >= 4 => {
            let sec_off = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            if sec_off == IWL_CPU1_CPU2_SEPARATOR_SECTION {
                phase = 1;
            } else if sec_off == IWL_PAGING_SEPARATOR_SECTION {
                phase = 2;
            } else {
                match phase {
                    0 => summary.lmac_count += 1,
                    1 => summary.umac_count += 1,
                    _ => summary.paging_count += 1,
                }
            }
        }
        IWL_TLV_PHY_SKU if body.len() >= 4 => {
            summary.phy_sku = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
        }
        IWL_TLV_FW_VERSION if body.len() >= 12 => {
            let maj = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            let min = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let api = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
            if maj != 0 {
                summary.fw_version_triplet = Some((maj, min, api));
            }
        }
        IWL_TLV_N_SCAN_CHANNELS if body.len() >= 4 => {
            let n = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            if (1..=67).contains(&n) {
                summary.n_scan_channels = n;
            }
        }
        IWL_TLV_API_CHANGES_SET if body.len() >= 8 => {
            let idx = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
            let bits = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            if idx < summary.ucode_api.len() {
                summary.ucode_api[idx] |= bits;
            }
        }
        IWL_TLV_ENABLED_CAPABILITIES if body.len() >= 8 => {
            let idx = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
            let bits = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            if idx < summary.enabled_capa.len() {
                summary.enabled_capa[idx] |= bits;
            }
        }
        IWL_TLV_CMD_VERSIONS => {
            summary.cmd_ver_count += body.len() / 4;
        }
        _ => {}
    })
    .map_err(|(tlv_type, tlv_len)| IwlTlvScanError::TruncatedTlv { tlv_type, tlv_len })?;

    if summary.lmac_count == 0 || summary.umac_count == 0 {
        return Err(IwlTlvScanError::MissingSections);
    }
    Ok(summary)
}

/// Formats an [`IwlTlvScanError`] message directly into `out`, matching `wifi/firmware.rs`
/// diagnostics byte-for-byte with zero allocations once `out` has capacity.
pub fn write_iwl_tlv_scan_error_into(out: &mut String, err: IwlTlvScanError) {
    out.clear();
    match err {
        IwlTlvScanError::TruncatedBeforeHeader => {
            out.push_str("firmware image truncated before TLV header");
        }
        IwlTlvScanError::InvalidMagic => {
            out.push_str("invalid Intel TLV firmware magic");
        }
        IwlTlvScanError::TruncatedTlv { tlv_type, tlv_len } => {
            out.reserve(56);
            out.push_str("truncated TLV type=");
            push_u64_dec(out, u64::from(tlv_type));
            out.push_str(" len=");
            push_u64_dec(out, tlv_len as u64);
        }
        IwlTlvScanError::MissingSections => {
            out.push_str("firmware missing LMAC or UMAC image sections");
        }
    }
}

/// Writes `base` (with `".zst"` suffix when `compressed`) directly into `out`.
#[inline]
pub fn write_iwl_source_name_into(out: &mut String, base: &str, compressed: bool) {
    out.clear();
    out.reserve(base.len() + if compressed { 4 } else { 0 });
    out.push_str(base);
    if compressed {
        out.push_str(".zst");
    }
}

/// Writes lossy UTF-8 decoded text from `bytes` directly into `out` without allocating an
/// intermediate `Cow<str>` buffer.
pub fn write_lossy_utf8_into(out: &mut String, bytes: &[u8]) {
    out.clear();
    out.reserve(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
}

// ============================================================================
// App Registry Discovery, Deduplication & Placement Helpers (`app_registry`)
// ============================================================================

/// Extracts a non-tool Steam app ID from an `"appmanifest_<id>.acf"` filename, skipping Valve's
/// internal Proton/Redistributables manifests (`250820`, `228980`).
#[inline]
pub fn parse_steam_manifest_app_id(filename: &str) -> Option<&str> {
    let app_id = filename
        .strip_prefix("appmanifest_")
        .and_then(|s| s.strip_suffix(".acf"))?;
    if app_id.is_empty() || app_id == "250820" || app_id == "228980" {
        return None;
    }
    Some(app_id)
}

/// Pushes `candidate` into `list` only if not already present, returning `true` when inserted.
#[inline]
pub fn push_unique_str(list: &mut Vec<String>, candidate: &str) -> bool {
    if list.iter().any(|existing| existing == candidate) {
        false
    } else {
        list.push(String::from(candidate));
        true
    }
}

/// Selects the best Windows executable filename inside a Steam `install_dir` from borrowed
/// `(name, is_dir)` directory entries with zero allocations.
pub fn pick_best_steam_exe<'a, I>(entries: I, install_dir: &str) -> Option<&'a str>
where
    I: IntoIterator<Item = (&'a str, bool)>,
{
    let mut best: Option<&'a str> = None;
    for (name, is_dir) in entries {
        if is_dir || is_ignored_windows_exe(name) {
            continue;
        }
        if best.is_none() || starts_with_ascii_ignore_case(name, install_dir) {
            best = Some(name);
        }
    }
    best
}

/// Selects the highest-scoring Windows executable filename inside a Program Files subdirectory from
/// borrowed `(name, is_dir)` directory entries with zero allocations.
pub fn pick_best_program_files_exe<'a, I>(entries: I, dir_name: &str) -> Option<&'a str>
where
    I: IntoIterator<Item = (&'a str, bool)>,
{
    let mut picked: Option<(i32, &'a str)> = None;
    for (name, is_dir) in entries {
        if is_dir || is_ignored_windows_exe(name) {
            continue;
        }
        let sc = score_windows_exe(name, dir_name);
        if picked.as_ref().is_none_or(|(best, _)| sc > *best) {
            picked = Some((sc, name));
        }
    }
    picked.map(|(_, name)| name)
}

/// Writes `"Dedicated {sanitized_label}"` directly into `out`.
#[inline]
pub fn write_dedicated_windows_label_into(out: &mut String, sanitized_label: &str) {
    out.clear();
    out.reserve(10 + sanitized_label.len());
    out.push_str("Dedicated ");
    out.push_str(sanitized_label);
}

/// Formats `"{FriendlyImage} Container"` directly into `out` using a pre-allocated buffer.
#[inline]
pub fn write_discovered_container_label_into(out: &mut String, image: &str) {
    write_friendly_program_label_into(out, image);
    out.push_str(" Container");
}

/// Probes each unique candidate managed Windows VM image referenced by `profiles` plus
/// [`DEFAULT_WIN11_IMAGE_PATH`], reusing `path_scratch` and existing `String` slots inside `out`
/// for zero steady-state heap allocations across repeated scans.
pub fn probe_windows_vm_images_with_scratch<R>(
    profiles: &[ContainerProfile],
    mut is_readable: R,
    path_scratch: &mut String,
    out: &mut Vec<String>,
) where
    R: FnMut(&str) -> bool,
{
    let mut written = 0usize;
    for prof in profiles {
        if is_windows_vm_profile(prof) {
            normalize_windows_image_path_into(&prof.image, path_scratch);
            if !out[..written]
                .iter()
                .any(|known| known.as_str() == path_scratch.as_str())
                && is_readable(path_scratch.as_str())
            {
                if let Some(slot) = out.get_mut(written) {
                    slot.clear();
                    slot.push_str(path_scratch.as_str());
                } else {
                    out.push(String::from(path_scratch.as_str()));
                }
                written += 1;
            }
        }
    }
    if !out[..written]
        .iter()
        .any(|known| known.as_str() == DEFAULT_WIN11_IMAGE_PATH)
        && is_readable(DEFAULT_WIN11_IMAGE_PATH)
    {
        if let Some(slot) = out.get_mut(written) {
            slot.clear();
            slot.push_str(DEFAULT_WIN11_IMAGE_PATH);
        } else {
            out.push(String::from(DEFAULT_WIN11_IMAGE_PATH));
        }
        written += 1;
    }
    out.truncate(written);
}

/// Probes each unique candidate managed Windows VM image referenced by `profiles` plus
/// [`DEFAULT_WIN11_IMAGE_PATH`], recording readable paths into `out` without materializing a
/// throwaway `RegistryCache` or allocating scratch when no Windows VM profiles are present.
pub fn probe_windows_vm_images<R>(
    profiles: &[ContainerProfile],
    is_readable: R,
    out: &mut Vec<String>,
) where
    R: FnMut(&str) -> bool,
{
    let mut path_buf = String::new();
    probe_windows_vm_images_with_scratch(profiles, is_readable, &mut path_buf, out);
}

// ============================================================================
// Interactive Apps Pure Formatting Helpers (`interactive.rs`)
// ============================================================================

/// Writes `"app:open:{handle}"` directly into `out`.
#[inline]
pub fn write_app_open_tag_into(out: &mut String, handle: u64) {
    out.clear();
    out.reserve(29);
    out.push_str("app:open:");
    push_u64_dec(out, handle);
}

/// Writes `"Rust / {name}"` directly into `out`.
#[inline]
pub fn write_rust_app_window_id_into(out: &mut String, name: &str) {
    out.clear();
    out.reserve(7 + name.len());
    out.push_str("Rust / ");
    out.push_str(name);
}

/// Writes `"Build {build}"` directly into `out`.
#[inline]
pub fn write_rust_app_build_detail_into(out: &mut String, build: u64) {
    out.clear();
    out.reserve(26);
    out.push_str("Build ");
    push_u64_dec(out, build);
}

/// Writes `"removed {name}"` directly into `out`.
#[inline]
pub fn write_removed_app_msg_into(out: &mut String, name: &str) {
    out.clear();
    out.reserve(8 + name.len());
    out.push_str("removed ");
    out.push_str(name);
}

// ============================================================================
// Desktop Bridge Status JSON & Keycode LUT Helpers (`desktop_bridge.rs`)
// ============================================================================

/// Borrowed snapshot of `desktop_bridge` counters for zero-allocation `/vr/desktop/status` JSON
/// serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesktopBridgeStatusView {
    /// Whether an external host desktop capture grant is currently active.
    pub granted: bool,
    /// Active grant ID (or `0` when ungranted).
    pub grant_id: u64,
    /// Monotonic completed framebuffer snapshot sequence.
    pub content_seq: u64,
    /// Monotonic cursor state sequence.
    pub cursor_seq: u64,
    /// Number of tracked windows.
    pub windows: usize,
    /// Total completed snapshots served.
    pub snapshots_served: u64,
    /// Total snapshot checks skipped as unchanged.
    pub snapshots_unchanged: u64,
    /// Total denied unauthorized calls.
    pub denied_calls: u64,
    /// Total mouse packets injected.
    pub mouse_packets: u64,
    /// Total mouse button-down transitions.
    pub mouse_button_downs: u64,
    /// Total mouse button-up transitions.
    pub mouse_button_ups: u64,
    /// Most recent mouse button bitmask.
    pub last_buttons: u8,
}

/// Appends `/vr/desktop/status` JSON directly onto `out` without clearing.
pub fn append_desktop_bridge_status_json_into(out: &mut String, v: &DesktopBridgeStatusView) {
    out.reserve(280);
    out.push_str("{\"granted\":");
    out.push_str(if v.granted { "true" } else { "false" });
    out.push_str(",\"grant_id\":");
    push_u64_dec(out, v.grant_id);
    out.push_str(",\"content_seq\":");
    push_u64_dec(out, v.content_seq);
    out.push_str(",\"cursor_seq\":");
    push_u64_dec(out, v.cursor_seq);
    out.push_str(",\"windows\":");
    push_u64_dec(out, v.windows as u64);
    out.push_str(",\"snapshots_served\":");
    push_u64_dec(out, v.snapshots_served);
    out.push_str(",\"snapshots_unchanged\":");
    push_u64_dec(out, v.snapshots_unchanged);
    out.push_str(",\"denied_calls\":");
    push_u64_dec(out, v.denied_calls);
    out.push_str(",\"mouse_packets\":");
    push_u64_dec(out, v.mouse_packets);
    out.push_str(",\"mouse_button_downs\":");
    push_u64_dec(out, v.mouse_button_downs);
    out.push_str(",\"mouse_button_ups\":");
    push_u64_dec(out, v.mouse_button_ups);
    out.push_str(",\"last_buttons\":");
    push_u64_dec(out, u64::from(v.last_buttons));
    out.push('}');
}

/// Writes `/vr/desktop/status` JSON directly into `out` without reallocating once `out` has
/// capacity (`>= 280` bytes).
pub fn write_desktop_bridge_status_json_into(out: &mut String, v: &DesktopBridgeStatusView) {
    out.clear();
    append_desktop_bridge_status_json_into(out, v);
}

/// Writes `"linux:{idx}"` directly into `out`.
#[inline]
pub fn write_linux_catalog_id_into(out: &mut String, idx: usize) {
    out.clear();
    out.reserve(26);
    out.push_str("linux:");
    push_u64_dec(out, idx as u64);
}

/// Pure representation of a mapped CranVR wire keycode (`0..=74`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CranvrKeySpec {
    /// Printable character.
    Char(char),
    /// Return / Enter key.
    Enter,
    /// Tab key.
    Tab,
    /// Backspace key.
    Backspace,
    /// Forward Delete key.
    Delete,
    /// Escape key.
    Escape,
    /// Left arrow key.
    Left,
    /// Right arrow key.
    Right,
    /// Up arrow key.
    Up,
    /// Down arrow key.
    Down,
    /// Home key.
    Home,
    /// End key.
    End,
    /// PageUp key.
    PageUp,
    /// PageDown key.
    PageDown,
    /// Function key (`1..=13`).
    Func(u8),
    /// PrintScreen key.
    PrintScreen,
}

const CRANVR_SYMBOLS: [(char, char); 11] = [
    ('-', '_'),
    ('=', '+'),
    ('[', '{'),
    (']', '}'),
    ('\\', '|'),
    (';', ':'),
    ('\'', '"'),
    ('`', '~'),
    (',', '<'),
    ('.', '>'),
    ('/', '?'),
];

const CRANVR_DIGITS: [(char, char); 10] = [
    ('0', ')'),
    ('1', '!'),
    ('2', '@'),
    ('3', '#'),
    ('4', '$'),
    ('5', '%'),
    ('6', '^'),
    ('7', '&'),
    ('8', '*'),
    ('9', '('),
];

const CRANVR_SPECIALS: [CranvrKeySpec; 14] = [
    CranvrKeySpec::Enter,
    CranvrKeySpec::Tab,
    CranvrKeySpec::Char(' '),
    CranvrKeySpec::Backspace,
    CranvrKeySpec::Delete,
    CranvrKeySpec::Escape,
    CranvrKeySpec::Left,
    CranvrKeySpec::Right,
    CranvrKeySpec::Up,
    CranvrKeySpec::Down,
    CranvrKeySpec::Home,
    CranvrKeySpec::End,
    CranvrKeySpec::PageUp,
    CranvrKeySpec::PageDown,
];

/// Maps a CranVR wire `code` (`0..=74`) and `shift` state in O(1) via compact static lookup tables.
#[inline]
pub fn map_cranvr_keycode_spec(code: u16, shift: bool) -> Option<CranvrKeySpec> {
    match code {
        0..=25 => {
            let base = if shift { b'A' } else { b'a' };
            Some(CranvrKeySpec::Char((base + code as u8) as char))
        }
        26..=35 => {
            let (unshifted, shifted) = CRANVR_DIGITS[(code - 26) as usize];
            Some(CranvrKeySpec::Char(if shift { shifted } else { unshifted }))
        }
        36..=49 => Some(CRANVR_SPECIALS[(code - 36) as usize]),
        50..=60 => {
            let (unshifted, shifted) = CRANVR_SYMBOLS[(code - 50) as usize];
            Some(CranvrKeySpec::Char(if shift { shifted } else { unshifted }))
        }
        61..=73 => Some(CranvrKeySpec::Func((code - 60) as u8)),
        74 => Some(CranvrKeySpec::PrintScreen),
        _ => None,
    }
}

// ============================================================================
// Desktop State JSON & Terminal Sys-Info Zero-Alloc Formatters (`desktop.rs`)
// ============================================================================

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Appends `"Month YYYY"` directly onto `out` when `1 <= month <= 12`, returning `false` on
/// out-of-range months without allocating or clearing `out`.
#[inline]
pub fn push_calendar_month_title(out: &mut String, year: i32, month: u8) -> bool {
    let Some(idx) = month.checked_sub(1).map(usize::from) else {
        return false;
    };
    let Some(name) = MONTH_NAMES.get(idx) else {
        return false;
    };
    out.push_str(name);
    out.push(' ');
    push_i32_dec(out, year);
    true
}

/// GPU desktop ownership badge matching `gpu_status::GpuStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesktopGpuLabel {
    /// No active GPU client (`"GPU idle"`).
    Idle,
    /// Native compositor active (`"GPU native"`).
    Native,
    /// GPU service booting (`"GPU starting"`).
    Starting,
    /// Venus virtualization ready with `guests` active clients.
    Venus(usize),
    /// GPU service releasing VRAM (`"GPU releasing"`).
    Stopping,
    /// GPU service failed (`"GPU service failed"`).
    Failed,
    /// GPU quarantined after fault (`"GPU quarantined"`).
    Quarantined,
}

/// Appends the human GPU status label directly onto `out` with zero heap allocations.
#[inline]
pub fn push_desktop_gpu_label(out: &mut String, gpu: DesktopGpuLabel) {
    match gpu {
        DesktopGpuLabel::Idle => out.push_str("GPU idle"),
        DesktopGpuLabel::Native => out.push_str("GPU native"),
        DesktopGpuLabel::Starting => out.push_str("GPU starting"),
        DesktopGpuLabel::Venus(0) => out.push_str("Venus ready"),
        DesktopGpuLabel::Venus(1) => out.push_str("Venus 1 guest"),
        DesktopGpuLabel::Venus(n) => {
            out.push_str("Venus ");
            push_u64_dec(out, n as u64);
            out.push_str(" guests");
        }
        DesktopGpuLabel::Stopping => out.push_str("GPU releasing"),
        DesktopGpuLabel::Failed => out.push_str("GPU service failed"),
        DesktopGpuLabel::Quarantined => out.push_str("GPU quarantined"),
    }
}

/// Borrowed scalar/text snapshot for the opening prefix of `/desktop` JSON output.
#[derive(Clone, Copy, Debug)]
pub struct DesktopStatePrefixView<'a> {
    /// Active layout mode string (`"floating"` or `"tiled"`).
    pub layout: &'a str,
    /// 1-based workspace number.
    pub workspace_1based: u8,
    /// Focused dock label (`"none"` when unfocused).
    pub focused: &'a str,
    /// Active text input target string.
    pub active_input: &'a str,
    /// Wi-Fi form SSID input value.
    pub wifi_ssid: &'a str,
    /// Wi-Fi form passphrase character/byte length.
    pub wifi_passphrase_len: usize,
    /// Wi-Fi connection status notice string.
    pub wifi_notice: &'a str,
    /// Whether offline models scan completed.
    pub models_scanned: bool,
    /// Whether the app launcher popover is open.
    pub launcher_open: bool,
    /// Active launcher filter query.
    pub launcher_query: &'a str,
    /// Whether the power menu popover is open.
    pub power_menu_open: bool,
    /// Whether the clipboard history popover is open.
    pub clipboard_open: bool,
    /// Current clock text shown in menu bar.
    pub clock_text: &'a str,
    /// Optional calendar month `(year, month_1based)`.
    pub calendar: Option<(i32, u8)>,
    /// Active keyboard layout identifier.
    pub keyboard_layout: &'a str,
    /// Whether Caps Lock is latched.
    pub caps_lock: bool,
    /// Optional right-click context menu integer coordinates.
    pub context_menu: Option<(i32, i32)>,
    /// GPU ownership badge state.
    pub gpu: DesktopGpuLabel,
}

/// Writes the `/desktop` JSON prefix (stopping right after `"dock_apps":["launcher"`) directly
/// into `out` without intermediate allocations.
pub fn write_desktop_state_prefix_json_into(out: &mut String, v: &DesktopStatePrefixView<'_>) {
    out.clear();
    out.reserve(2048);
    out.push_str("{\"ok\":true,\"layout\":\"");
    out.push_str(v.layout);
    out.push_str("\",\"workspace\":");
    push_u64_dec(out, u64::from(v.workspace_1based));
    out.push_str(",\"focused\":\"");
    out.push_str(v.focused);
    out.push_str("\",\"active_input\":\"");
    out.push_str(v.active_input);
    out.push_str("\",\"wifi_form\":{\"ssid\":\"");
    push_json_escape_loose(out, v.wifi_ssid);
    out.push_str("\",\"passphrase_len\":");
    push_u64_dec(out, v.wifi_passphrase_len as u64);
    out.push_str(",\"notice\":\"");
    push_json_escape_loose(out, v.wifi_notice);
    out.push_str("\"},\"models_scanned\":");
    out.push_str(if v.models_scanned { "true" } else { "false" });
    out.push_str(",\"launcher\":");
    out.push_str(if v.launcher_open { "true" } else { "false" });
    out.push_str(",\"launcher_query\":\"");
    push_json_escape_loose(out, v.launcher_query);
    out.push_str("\",\"power_menu\":");
    out.push_str(if v.power_menu_open { "true" } else { "false" });
    out.push_str(",\"clipboard_open\":");
    out.push_str(if v.clipboard_open { "true" } else { "false" });
    out.push_str(",\"clock\":\"");
    push_json_escape_loose(out, v.clock_text);
    out.push_str("\",\"calendar\":\"");
    if let Some((year, month)) = v.calendar {
        let _ = push_calendar_month_title(out, year, month);
    }
    out.push_str("\",\"keyboard_layout\":\"");
    out.push_str(v.keyboard_layout);
    out.push_str("\",\"caps_lock\":");
    out.push_str(if v.caps_lock { "true" } else { "false" });
    out.push_str(",\"context_menu\":");
    if let Some((cx, cy)) = v.context_menu {
        out.push_str("{\"x\":");
        push_i32_dec(out, cx);
        out.push_str(",\"y\":");
        push_i32_dec(out, cy);
        out.push('}');
    } else {
        out.push_str("null");
    }
    out.push_str(",\"gpu_label\":\"");
    push_desktop_gpu_label(out, v.gpu);
    out.push_str("\",\"dock_apps\":[\"launcher\"");
}

/// Writes the closing `/desktop` JSON suffix (`focused_window_id`, `recovery_desktop`,
/// `managed_windows`, `dock_tasks`, `ui_present`) directly onto `out`.
#[allow(clippy::too_many_arguments)]
pub fn write_desktop_state_suffix_json_into(
    out: &mut String,
    focused_window_id: Option<u64>,
    recovery_desktop: bool,
    managed_windows: &[String],
    dock_tasks: &[String],
    present_mode: &str,
    last_us: u64,
    avg_us: u64,
    gpu_blits: u64,
    cpu_blits: u64,
    total_bytes: u64,
) {
    out.push_str("],\"focused_window_id\":");
    match focused_window_id {
        Some(id) => push_u64_dec(out, id),
        None => out.push_str("null"),
    }
    out.push_str(",\"recovery_desktop\":");
    out.push_str(if recovery_desktop { "true" } else { "false" });
    out.push_str(",\"managed_windows\":[");
    for (i, row) in managed_windows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(row);
    }
    out.push_str("],\"dock_tasks\":[");
    for (i, row) in dock_tasks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(row);
    }
    out.push_str("],\"ui_present\":{\"mode\":\"");
    out.push_str(present_mode);
    out.push_str("\",\"last_us\":");
    push_u64_dec(out, last_us);
    out.push_str(",\"avg_us\":");
    push_u64_dec(out, avg_us);
    out.push_str(",\"gpu_blits\":");
    push_u64_dec(out, gpu_blits);
    out.push_str(",\"cpu_blits\":");
    push_u64_dec(out, cpu_blits);
    out.push_str(",\"total_bytes\":");
    push_u64_dec(out, total_bytes);
    out.push_str("}}\n");
}

/// Borrowed hardware/system readings formatted by the `sys` built-in terminal command.
#[derive(Clone, Copy, Debug)]
pub struct TerminalSysInfoView<'a> {
    /// CranOS release string.
    pub release: &'a str,
    /// Physical CPU core count.
    pub physical_cores: usize,
    /// Total RAM in bytes.
    pub total_bytes: u64,
    /// Allocated kernel RAM in bytes.
    pub allocated_bytes: u64,
    /// Used model arena bytes.
    pub model_arena_used: u64,
    /// Model arena capacity bytes.
    pub model_arena_cap: u64,
    /// Active NVMe controller count.
    pub nvme_disks: usize,
    /// Single-line SATA/AHCI status summary.
    pub ahci_summary: &'a str,
    /// Discovered Kiwix ZIM archive count.
    pub zim_archives: usize,
    /// Optional CPU package temperature in Celsius.
    pub cpu_temp_c: Option<i32>,
    /// Optional GPU die temperature in Celsius.
    pub gpu_temp_c: Option<i32>,
    /// Single-line network status summary.
    pub net_summary: &'a str,
}

#[inline]
fn push_opt_i32_debug(out: &mut String, val: Option<i32>) {
    match val {
        Some(t) => {
            out.push_str("Some(");
            push_i32_dec(out, t);
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

/// Formats the `sys` terminal output line directly into `out`, matching `alloc::format!` output
/// byte-for-byte with zero intermediate allocations.
pub fn write_terminal_sys_info_into(out: &mut String, v: &TerminalSysInfoView<'_>) {
    const MIB: u64 = 1024 * 1024;
    out.clear();
    out.reserve(160 + v.release.len() + v.ahci_summary.len() + v.net_summary.len());
    out.push_str(v.release);
    out.push_str(" | CPU ");
    push_u64_dec(out, v.physical_cores as u64);
    out.push_str("c | RAM ");
    push_u64_dec(out, v.total_bytes / MIB);
    out.push_str(" MiB (used ");
    push_u64_dec(out, v.allocated_bytes / MIB);
    out.push_str(" MiB, arena ");
    push_u64_dec(out, v.model_arena_used / MIB);
    out.push('/');
    push_u64_dec(out, v.model_arena_cap / MIB);
    out.push_str(" MiB) | NVMe ");
    push_u64_dec(out, v.nvme_disks as u64);
    out.push_str(" | SATA: ");
    out.push_str(v.ahci_summary);
    out.push_str(" | Kiwix: ");
    push_u64_dec(out, v.zim_archives as u64);
    out.push_str(" | temp CPU=");
    push_opt_i32_debug(out, v.cpu_temp_c);
    out.push_str("C GPU=");
    push_opt_i32_debug(out, v.gpu_temp_c);
    out.push_str("C | ");
    out.push_str(v.net_summary);
}

// ============================================================================
// Cranpose Host Pure Geometry, Drag/Resize & ASCII Key LUT (`cranpose_host`)
// ============================================================================

/// Pure integer pixel bounding rectangle matching `PixelRect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelBox {
    /// Left pixel coordinate.
    pub x: u32,
    /// Top pixel coordinate.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Clips `[x0..x1, y0..y1]` to `[0..max_w, 0..max_h]`, returning `None` when empty.
#[inline]
pub fn clip_pixel_box(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    max_w: u32,
    max_h: u32,
) -> Option<PixelBox> {
    let cx0 = x0.max(0).min(max_w as i32);
    let cy0 = y0.max(0).min(max_h as i32);
    let cx1 = x1.max(0).min(max_w as i32);
    let cy1 = y1.max(0).min(max_h as i32);
    if cx1 <= cx0 || cy1 <= cy0 {
        None
    } else {
        Some(PixelBox {
            x: cx0 as u32,
            y: cy0 as u32,
            width: (cx1 - cx0) as u32,
            height: (cy1 - cy0) as u32,
        })
    }
}

/// Computes the bounding union of an accumulated optional rectangle and `next`.
#[inline]
pub fn union_pixel_box(acc: Option<PixelBox>, next: PixelBox) -> Option<PixelBox> {
    if next.width == 0 || next.height == 0 {
        return acc;
    }
    match acc {
        None => Some(next),
        Some(cur) => {
            let x0 = cur.x.min(next.x);
            let y0 = cur.y.min(next.y);
            let x1 = cur
                .x
                .saturating_add(cur.width)
                .max(next.x.saturating_add(next.width));
            let y1 = cur
                .y
                .saturating_add(cur.height)
                .max(next.y.saturating_add(next.height));
            Some(PixelBox {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            })
        }
    }
}

/// Computes the intersection of two pixel rectangles, returning `None` when disjoint.
#[inline]
pub fn intersect_pixel_box(a: PixelBox, b: PixelBox) -> Option<PixelBox> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.x.saturating_add(a.width).min(b.x.saturating_add(b.width));
    let y1 =
        a.y.saturating_add(a.height)
            .min(b.y.saturating_add(b.height));
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(PixelBox {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        })
    }
}

/// Computes clipped pixel damage bounds for a window outer rectangle plus optional shadow margins.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_window_damage_box(
    outer_x: f32,
    outer_y: f32,
    outer_w: f32,
    outer_h: f32,
    shadow: bool,
    shadow_l: f32,
    shadow_t: f32,
    shadow_r: f32,
    shadow_b: f32,
    scale: f32,
    screen_px_w: u32,
    screen_px_h: u32,
) -> Option<PixelBox> {
    let mut x0 = libm::floorf(outer_x * scale) as i32;
    let mut y0 = libm::floorf(outer_y * scale) as i32;
    let mut x1 = libm::ceilf((outer_x + outer_w) * scale) as i32;
    let mut y1 = libm::ceilf((outer_y + outer_h) * scale) as i32;
    if shadow {
        x0 -= libm::ceilf(shadow_l * scale) as i32;
        y0 -= libm::ceilf(shadow_t * scale) as i32;
        x1 += libm::ceilf(shadow_r * scale) as i32;
        y1 += libm::ceilf(shadow_b * scale) as i32;
    }
    clip_pixel_box(x0, y0, x1, y1, screen_px_w, screen_px_h)
}

/// Clamps dragged outer window coordinates within visible screen & work-area margins.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn clamp_window_drag_xy(
    x: f32,
    y: f32,
    outer_w: f32,
    decorations: bool,
    normal_level: bool,
    work_area_top: f32,
    work_area_bottom: f32,
    screen_w: f32,
    screen_h: f32,
    decor_title_h: f32,
) -> (f32, f32) {
    let min_y = if !decorations && normal_level {
        work_area_top
    } else {
        0.0
    };
    let max_y = (screen_h - work_area_bottom - decor_title_h).max(min_y);
    let margin = 64.0f32.min(outer_w * 0.5);
    (
        x.clamp(-outer_w + margin, (screen_w - margin).max(0.0)),
        y.clamp(min_y, max_y),
    )
}

/// Pure character-to-Cranpose-`Key` classification produced in O(1) via [`map_cranpose_char_key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CranposeAsciiKey {
    /// Unmapped punctuation/control character (`Key::Unknown`).
    Unknown,
    /// ASCII space `' '`.
    Spacebar,
    /// `'A'` / `'a'`.
    A,
    /// `'B'` / `'b'`.
    B,
    /// `'C'` / `'c'`.
    C,
    /// `'D'` / `'d'`.
    D,
    /// `'E'` / `'e'`.
    E,
    /// `'F'` / `'f'`.
    F,
    /// `'G'` / `'g'`.
    G,
    /// `'H'` / `'h'`.
    H,
    /// `'I'` / `'i'`.
    I,
    /// `'J'` / `'j'`.
    J,
    /// `'K'` / `'k'`.
    K,
    /// `'L'` / `'l'`.
    L,
    /// `'M'` / `'m'`.
    M,
    /// `'N'` / `'n'`.
    N,
    /// `'O'` / `'o'`.
    O,
    /// `'P'` / `'p'`.
    P,
    /// `'Q'` / `'q'`.
    Q,
    /// `'R'` / `'r'`.
    R,
    /// `'S'` / `'s'`.
    S,
    /// `'T'` / `'t'`.
    T,
    /// `'U'` / `'u'`.
    U,
    /// `'V'` / `'v'`.
    V,
    /// `'W'` / `'w'`.
    W,
    /// `'X'` / `'x'`.
    X,
    /// `'Y'` / `'y'`.
    Y,
    /// `'Z'` / `'z'`.
    Z,
    /// `'0'`.
    Zero,
    /// `'1'`.
    One,
    /// `'2'`.
    Two,
    /// `'3'`.
    Three,
    /// `'4'`.
    Four,
    /// `'5'`.
    Five,
    /// `'6'`.
    Six,
    /// `'7'`.
    Seven,
    /// `'8'`.
    Eight,
    /// `'9'`.
    Nine,
    /// `','`.
    Comma,
    /// `'.'`.
    Period,
    /// `'/'`.
    Slash,
    /// `'-'`.
    Minus,
    /// `'='`.
    Equals,
}

const fn build_cranpose_ascii_lut() -> [CranposeAsciiKey; 128] {
    let mut lut = [CranposeAsciiKey::Unknown; 128];
    lut[b' ' as usize] = CranposeAsciiKey::Spacebar;
    lut[b'A' as usize] = CranposeAsciiKey::A;
    lut[b'a' as usize] = CranposeAsciiKey::A;
    lut[b'B' as usize] = CranposeAsciiKey::B;
    lut[b'b' as usize] = CranposeAsciiKey::B;
    lut[b'C' as usize] = CranposeAsciiKey::C;
    lut[b'c' as usize] = CranposeAsciiKey::C;
    lut[b'D' as usize] = CranposeAsciiKey::D;
    lut[b'd' as usize] = CranposeAsciiKey::D;
    lut[b'E' as usize] = CranposeAsciiKey::E;
    lut[b'e' as usize] = CranposeAsciiKey::E;
    lut[b'F' as usize] = CranposeAsciiKey::F;
    lut[b'f' as usize] = CranposeAsciiKey::F;
    lut[b'G' as usize] = CranposeAsciiKey::G;
    lut[b'g' as usize] = CranposeAsciiKey::G;
    lut[b'H' as usize] = CranposeAsciiKey::H;
    lut[b'h' as usize] = CranposeAsciiKey::H;
    lut[b'I' as usize] = CranposeAsciiKey::I;
    lut[b'i' as usize] = CranposeAsciiKey::I;
    lut[b'J' as usize] = CranposeAsciiKey::J;
    lut[b'j' as usize] = CranposeAsciiKey::J;
    lut[b'K' as usize] = CranposeAsciiKey::K;
    lut[b'k' as usize] = CranposeAsciiKey::K;
    lut[b'L' as usize] = CranposeAsciiKey::L;
    lut[b'l' as usize] = CranposeAsciiKey::L;
    lut[b'M' as usize] = CranposeAsciiKey::M;
    lut[b'm' as usize] = CranposeAsciiKey::M;
    lut[b'N' as usize] = CranposeAsciiKey::N;
    lut[b'n' as usize] = CranposeAsciiKey::N;
    lut[b'O' as usize] = CranposeAsciiKey::O;
    lut[b'o' as usize] = CranposeAsciiKey::O;
    lut[b'P' as usize] = CranposeAsciiKey::P;
    lut[b'p' as usize] = CranposeAsciiKey::P;
    lut[b'Q' as usize] = CranposeAsciiKey::Q;
    lut[b'q' as usize] = CranposeAsciiKey::Q;
    lut[b'R' as usize] = CranposeAsciiKey::R;
    lut[b'r' as usize] = CranposeAsciiKey::R;
    lut[b'S' as usize] = CranposeAsciiKey::S;
    lut[b's' as usize] = CranposeAsciiKey::S;
    lut[b'T' as usize] = CranposeAsciiKey::T;
    lut[b't' as usize] = CranposeAsciiKey::T;
    lut[b'U' as usize] = CranposeAsciiKey::U;
    lut[b'u' as usize] = CranposeAsciiKey::U;
    lut[b'V' as usize] = CranposeAsciiKey::V;
    lut[b'v' as usize] = CranposeAsciiKey::V;
    lut[b'W' as usize] = CranposeAsciiKey::W;
    lut[b'w' as usize] = CranposeAsciiKey::W;
    lut[b'X' as usize] = CranposeAsciiKey::X;
    lut[b'x' as usize] = CranposeAsciiKey::X;
    lut[b'Y' as usize] = CranposeAsciiKey::Y;
    lut[b'y' as usize] = CranposeAsciiKey::Y;
    lut[b'Z' as usize] = CranposeAsciiKey::Z;
    lut[b'z' as usize] = CranposeAsciiKey::Z;
    lut[b'0' as usize] = CranposeAsciiKey::Zero;
    lut[b'1' as usize] = CranposeAsciiKey::One;
    lut[b'2' as usize] = CranposeAsciiKey::Two;
    lut[b'3' as usize] = CranposeAsciiKey::Three;
    lut[b'4' as usize] = CranposeAsciiKey::Four;
    lut[b'5' as usize] = CranposeAsciiKey::Five;
    lut[b'6' as usize] = CranposeAsciiKey::Six;
    lut[b'7' as usize] = CranposeAsciiKey::Seven;
    lut[b'8' as usize] = CranposeAsciiKey::Eight;
    lut[b'9' as usize] = CranposeAsciiKey::Nine;
    lut[b',' as usize] = CranposeAsciiKey::Comma;
    lut[b'.' as usize] = CranposeAsciiKey::Period;
    lut[b'/' as usize] = CranposeAsciiKey::Slash;
    lut[b'-' as usize] = CranposeAsciiKey::Minus;
    lut[b'=' as usize] = CranposeAsciiKey::Equals;
    lut
}

const CRANPOSE_ASCII_LUT: [CranposeAsciiKey; 128] = build_cranpose_ascii_lut();

/// Resolves any character `c` to its [`CranposeAsciiKey`] in O(1) without branch trees.
#[inline]
pub fn map_cranpose_char_key(c: char) -> CranposeAsciiKey {
    if c.is_ascii() {
        CRANPOSE_ASCII_LUT[c as usize]
    } else {
        CranposeAsciiKey::Unknown
    }
}
