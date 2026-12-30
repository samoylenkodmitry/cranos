#![forbid(unsafe_code)]
//! Zero-allocation `#![no_std]` hot-path JSON streamers, UI label/tag encoders, NTFS/installer
//! path builders, and Ring-3 driver host response formatters for `ui`, `app_views`,
//! `app_registry`, `app_installer`, and `driver_host`.

use alloc::string::String;

use crate::compose_shell_files_hotpath::{volume_display_name, write_volume_numbered_name_into};
use crate::driver_sdk::{
    DeviceMatch, DriverReceipt, SimFaultMode, UsbEndpointDesc, driver_elf_filename_buf,
};
use crate::kernel_io_fs_xhci_ax200_hotpath::ModelSourcePrefix;
use crate::openai_sse::push_json_escape_loose;
use crate::usb_uvc::{
    UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES, UVC_MAX_LEASE_SLOTS, UvcDeviceDescriptor,
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_i64_dec(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_u64_dec(out, v.unsigned_abs());
}

fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

fn push_u8_hex2(out: &mut String, v: u8) {
    let bytes = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

fn push_u16_hex4(out: &mut String, v: u16) {
    let bytes = [
        HEX_LOWER[((v >> 12) & 0xF) as usize],
        HEX_LOWER[((v >> 8) & 0xF) as usize],
        HEX_LOWER[((v >> 4) & 0xF) as usize],
        HEX_LOWER[(v & 0xF) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

fn push_sha256_hex(out: &mut String, digest: &[u8; 32]) {
    let mut buf = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_json_loose_quoted(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_loose(out, s);
    out.push('"');
}

fn push_json_opt_loose(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_loose_quoted(out, v),
        None => out.push_str("null"),
    }
}

fn push_bytes_text(out: &mut String, bytes: u64) {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0usize);
    let mut tenths = 0u64;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = ((u128::from(value) * 10 + 500) / 1000) as u64;
        value = next / 10;
        tenths = next % 10;
        unit += 1;
    }
    push_u64_dec(out, value);
    if !(unit < 2 || value >= 100 || tenths == 0) {
        out.push('.');
        out.push((b'0' + tenths as u8) as char);
    }
    out.push(' ');
    out.push_str(UNITS[unit]);
}

const fn sim_fault_mode_label(mode: SimFaultMode) -> &'static str {
    match mode {
        SimFaultMode::None => "None",
        SimFaultMode::BusyTimeout => "BusyTimeout",
        SimFaultMode::CorruptStatus => "CorruptStatus",
        SimFaultMode::Disconnected => "Disconnected",
    }
}

// ---------------------------------------------------------------------------
// Generic UI tag, label, and path zero-allocation builders (`ui`, `app_views`,
// `app_registry`, `app_installer`)
// ---------------------------------------------------------------------------

/// Writes `"{prefix}{value}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_prefixed_str_into(out: &mut String, prefix: &str, value: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(value);
}

/// Writes `"{value}{suffix}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_suffixed_str_into(out: &mut String, value: &str, suffix: &str) {
    out.clear();
    out.push_str(value);
    out.push_str(suffix);
}

/// Writes `"{prefix}{id}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_prefixed_u64_into(out: &mut String, prefix: &str, id: u64) {
    out.clear();
    out.push_str(prefix);
    push_u64_dec(out, id);
}

/// Writes `"{a}{sep}{b}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_joined2_into(out: &mut String, a: &str, sep: &str, b: &str) {
    out.clear();
    out.push_str(a);
    out.push_str(sep);
    out.push_str(b);
}

/// Writes `"{prefix}{mid}{suffix}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_wrapped_str_into(out: &mut String, prefix: &str, mid: &str, suffix: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(mid);
    out.push_str(suffix);
}

/// Writes `items` separated by `sep` into `out` with zero heap allocations once `out` has capacity.
pub fn write_joined_slice_into(out: &mut String, items: &[String], sep: &str) {
    out.clear();
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(sep);
        }
        out.push_str(item);
    }
}

/// Writes the Kiwix window subtitle (`"{count} archive(s), {size}"`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_kiwix_subtitle_into(out: &mut String, archive_count: usize, total_bytes: u64) {
    out.clear();
    push_u64_dec(out, archive_count as u64);
    out.push_str(if archive_count == 1 {
        " archive, "
    } else {
        " archives, "
    });
    const GIB: u64 = 1024 * 1024 * 1024;
    if total_bytes >= GIB {
        push_u64_dec(out, total_bytes / GIB);
        out.push_str(" GiB");
    } else {
        push_bytes_text(out, total_bytes);
    }
}

/// Writes `program` with its first Unicode scalar uppercased (or `fallback` when `program` is
/// empty) into `out` with zero heap allocations once `out` has capacity.
pub fn write_discovered_label_into(out: &mut String, program: &str, fallback: &str) {
    out.clear();
    let mut chars = program.chars();
    if let Some(first) = chars.next() {
        for up in first.to_uppercase() {
            out.push(up);
        }
        out.push_str(chars.as_str());
    } else {
        out.push_str(fallback);
    }
}

/// Writes `"{archive}, {path} ({source})"` for an offline library hit into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_library_hit_place_into(out: &mut String, archive: &str, path: &str, source: &str) {
    out.clear();
    out.push_str(archive);
    out.push_str(", ");
    out.push_str(path);
    out.push_str(" (");
    out.push_str(source);
    out.push(')');
}

/// Writes `"{title} ({count})"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_counted_header_into(out: &mut String, title: &str, count: usize) {
    out.clear();
    out.push_str(title);
    out.push_str(" (");
    push_u64_dec(out, count as u64);
    out.push(')');
}

/// Writes `"{start} to {end} of {total}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_article_range_into(out: &mut String, start: usize, end: usize, total: usize) {
    out.clear();
    push_u64_dec(out, start as u64);
    out.push_str(" to ");
    push_u64_dec(out, end as u64);
    out.push_str(" of ");
    push_u64_dec(out, total as u64);
}

/// Writes `"{name} ({human_size})"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_file_size_label_into(out: &mut String, name: &str, bytes: u64) {
    out.clear();
    out.push_str(name);
    out.push_str(" (");
    push_bytes_text(out, bytes);
    out.push(')');
}

/// Writes `"{done_text} of {total_text}, {mb_per_sec} MB/s. {stage}"` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_model_loading_speed_into(
    out: &mut String,
    done_bytes: u64,
    total_bytes: u64,
    mb_per_sec: u64,
    stage: &str,
) {
    out.clear();
    push_bytes_text(out, done_bytes);
    out.push_str(" of ");
    push_bytes_text(out, total_bytes);
    out.push_str(", ");
    push_u64_dec(out, mb_per_sec);
    out.push_str(" MB/s. ");
    out.push_str(stage);
}

/// Writes `"{percent} %"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_percent_label_into(out: &mut String, percent: u64) {
    out.clear();
    push_u64_dec(out, percent);
    out.push_str(" %");
}

/// Writes `"Coming Back: {percent} %"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_coming_back_label_into(out: &mut String, percent: u64) {
    out.clear();
    out.push_str("Coming Back: ");
    push_u64_dec(out, percent);
    out.push_str(" %");
}

/// Writes a plain-language disk and path label for a discovered model into `out`, reusing the
/// disk labels of Files (for example `"Linux Disk: /cranos/model.gguf"`,
/// `"Linux Disk 2: /models/a.gguf"`, `"exFAT Disk: /a.gguf"`, or `"ISO Image: /a.gguf"`).
pub fn write_model_place_into(
    kind: ModelSourcePrefix,
    vol_idx: usize,
    same_kind_count: usize,
    path: &str,
    out: &mut String,
) {
    let base = match kind {
        ModelSourcePrefix::Ext4 => volume_display_name("vol"),
        ModelSourcePrefix::Exfat => volume_display_name("exfat"),
        ModelSourcePrefix::Iso => volume_display_name("iso"),
    };
    write_volume_numbered_name_into(base, same_kind_count, vol_idx, out);
    if !path.is_empty() {
        out.push_str(": ");
        out.push_str(path);
    }
}

/// Writes `"{size_text}, {kind}, {display_path}"` into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_model_detail_into(out: &mut String, size_bytes: u64, kind: &str, display_path: &str) {
    out.clear();
    push_bytes_text(out, size_bytes);
    out.push_str(", ");
    out.push_str(kind);
    out.push_str(", ");
    out.push_str(display_path);
}

/// Writes `"{Saved|Temporary}, session {surface}"` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_guest_session_detail_into(out: &mut String, saved: bool, surface: u64) {
    out.clear();
    out.push_str(if saved {
        "Saved, session "
    } else {
        "Temporary, session "
    });
    push_u64_dec(out, surface);
}

/// Writes `"guest:{kind}:{index}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_guest_action_tag_into(out: &mut String, kind: &str, index: usize) {
    out.clear();
    out.push_str("guest:");
    out.push_str(kind);
    out.push(':');
    push_u64_dec(out, index as u64);
}

// ---------------------------------------------------------------------------
// App registry & installer path/label/catalog builders
// ---------------------------------------------------------------------------

/// Writes `program` with a large first letter into `out` with zero heap allocations once `out` has capacity.
/// This is the label of a program without a desktop entry.
pub fn write_friendly_program_label_into(out: &mut String, program: &str) {
    out.clear();
    let mut chars = program.chars();
    match chars.next() {
        Some(first) => {
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
        }
        None => out.push_str("App"),
    }
}

/// Writes `"/ntfs{vol}/{suffix}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_ntfs_subpath_into(out: &mut String, vol: usize, suffix: &str) {
    out.clear();
    out.push_str("/ntfs");
    push_u64_dec(out, vol as u64);
    out.push('/');
    out.push_str(suffix);
}

/// Writes `"{root}/steamapps/common/{install_dir}"` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_steam_game_dir_into(out: &mut String, root: &str, install_dir: &str) {
    out.clear();
    out.push_str(root);
    out.push_str("/steamapps/common/");
    out.push_str(install_dir);
}

/// Writes `"CRANVR_LAUNCH_APPID={sid}\nCRANVR_LAUNCH_NAME={single_line_label}\n"` into `out` with
/// zero heap allocations once `out` has capacity.
pub fn write_minimal_steam_launch_env_into(out: &mut String, steam_app_id: &str, label: &str) {
    out.clear();
    out.push_str("CRANVR_LAUNCH_APPID=");
    out.push_str(steam_app_id);
    out.push_str("\nCRANVR_LAUNCH_NAME=");
    let mut start = 0usize;
    for (idx, b) in label.bytes().enumerate() {
        if b == b'\n' {
            out.push_str(&label[start..idx]);
            out.push(' ');
            start = idx + 1;
        }
    }
    out.push_str(&label[start..]);
    out.push('\n');
}

/// Writes `"Launching {label} in {profile_label}"` (with optional `" (Linux + Wine)"`) into `out`
/// with zero heap allocations once `out` has capacity.
pub fn write_launching_in_profile_into(
    out: &mut String,
    label: &str,
    profile_label: &str,
    wine: bool,
) {
    out.clear();
    out.push_str("Launching ");
    out.push_str(label);
    out.push_str(" in ");
    out.push_str(profile_label);
    if wine {
        out.push_str(" (Linux + Wine)");
    }
}

/// Writes `"Found {count} Arch/AUR package(s) for '{query}'"` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_installer_found_status_into(out: &mut String, count: usize, query: &str) {
    out.clear();
    out.push_str("Found ");
    push_u64_dec(out, count as u64);
    out.push_str(" Arch/AUR package(s) for '");
    out.push_str(query);
    out.push('\'');
}

/// Writes `"/{out_vol}/cranos/images"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_images_dir_into(out: &mut String, out_vol: &str) {
    out.clear();
    out.push('/');
    out.push_str(out_vol);
    out.push_str("/cranos/images");
}

/// Writes `"/{out_vol}/cranos/images/{image}.img"` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_image_path_into(out: &mut String, out_vol: &str, image: &str) {
    write_images_dir_into(out, out_vol);
    out.push('/');
    out.push_str(image);
    out.push_str(".img");
}

/// Writes `"/{out_vol}/cranos/images/{folder}"` into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_install_folder_path_into(out: &mut String, out_vol: &str, folder: &str) {
    write_images_dir_into(out, out_vol);
    out.push('/');
    out.push_str(folder);
}

/// Writes `"{api_name} API HTTP {status}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_api_http_err_into(out: &mut String, api_name: &str, status: u16) {
    out.clear();
    out.push_str(api_name);
    out.push_str(" API HTTP ");
    push_u64_dec(out, u64::from(status));
}

/// Options controlling `LINUX.CFG` catalog row generation in [`write_installer_catalog_row_into`].
#[derive(Clone, Copy, Debug)]
pub struct InstallerCatalogRowSpec<'a> {
    /// Target container image stem.
    pub image: &'a str,
    /// Executable program name.
    pub program: &'a str,
    /// Display label.
    pub label: &'a str,
    /// Output volume name (used when `persistent_home` is `true`).
    pub out_vol: &'a str,
    /// Enable guest web networking.
    pub web: bool,
    /// Enable guest audio.
    pub audio: bool,
    /// Enable Venus GPU rendering.
    pub gpu: bool,
    /// Enable automatic clipboard sharing.
    pub auto_clipboard: bool,
    /// Bind a persistent home directory on `out_vol`.
    pub persistent_home: bool,
}

/// Writes one `LINUX.CFG` catalog entry line for a newly installed package into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_installer_catalog_row_into(out: &mut String, spec: &InstallerCatalogRowSpec<'_>) {
    out.clear();
    out.push_str(spec.image);
    out.push(' ');
    out.push_str(spec.program);
    if spec.web {
        out.push_str("+web");
    }
    if spec.audio {
        out.push_str("+audio");
    }
    if spec.gpu {
        out.push_str("+render=venus");
    }
    if spec.auto_clipboard {
        out.push_str("+clip=auto");
    }
    if spec.persistent_home {
        out.push_str("+home=dir:/");
        out.push_str(spec.out_vol);
        out.push_str("/cranos/homes/");
        out.push_str(spec.image);
    }
    out.push(' ');
    out.push_str(spec.label);
}

/// Writes `"Installing '{package}' ({source_label}) into {place}...{again}"` into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_installing_status_into(
    out: &mut String,
    package: &str,
    source_label: &str,
    place: &str,
    again: &str,
) {
    out.clear();
    out.push_str("Installing '");
    out.push_str(package);
    out.push_str("' (");
    out.push_str(source_label);
    out.push_str(") into ");
    out.push_str(place);
    out.push_str("...");
    out.push_str(again);
}

/// Writes the completion notice after installing/reinstalling a package into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_install_complete_notice_into(
    out: &mut String,
    label: &str,
    aur_package: Option<&str>,
    kept_existing: bool,
    without_gpu: bool,
) {
    out.clear();
    if kept_existing {
        out.push_str("Reinstalled '");
    } else {
        out.push_str("Installed '");
    }
    out.push_str(label);
    out.push('\'');
    if let Some(pkg) = aur_package {
        out.push_str(" from the AUR package ");
        out.push_str(pkg);
    }
    if kept_existing {
        out.push_str(" with its existing container settings");
    } else if without_gpu {
        out.push_str(" without the GPU, because pkgbuilder.img has no Venus driver");
    } else {
        out.push_str(" — ready to launch in Apps");
    }
}

// ---------------------------------------------------------------------------
// Ring-3 Driver Host JSON streamers (`driver_host.rs`)
// ---------------------------------------------------------------------------

/// Writes `"/esp/EFI/cranos/{<8HEX>.DRV}"` directly from `elf_sha256` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_driver_elf_path_from_sha_into(out: &mut String, elf_sha256: &[u8; 32]) {
    let fname = driver_elf_filename_buf(elf_sha256);
    out.clear();
    out.push_str("/esp/EFI/cranos/");
    if let Ok(s) = core::str::from_utf8(&fname) {
        out.push_str(s);
    }
}

/// Writes `"/esp/EFI/cranos/{name}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_esp_path_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("/esp/EFI/cranos/");
    out.push_str(name);
}

/// Borrowed fields for formatting one Ring-3 single-trial receipt detail string.
#[derive(Clone, Copy, Debug)]
pub struct DriverTrialDetailView {
    /// Ring-3 process exit code.
    pub exit_code: i32,
    /// Optional CPU exception vector if faulted.
    pub fault_vector: Option<u64>,
    /// Total granted capability operations.
    pub granted_ops: u64,
    /// Total denied capability attempts.
    pub unauthorized_attempts: u64,
    /// Total grants revoked on teardown.
    pub total_revoked: u64,
    /// Bytes leaked after teardown.
    pub leaked_bytes: usize,
    /// IOMMU event count observed during the run.
    pub iommu_evts: u32,
}

/// Writes the Ring-3 driver single-trial receipt detail string into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_driver_trial_detail_into(out: &mut String, d: &DriverTrialDetailView) {
    out.clear();
    out.push_str("exit=");
    push_i64_dec(out, i64::from(d.exit_code));
    out.push_str(" fault=");
    match d.fault_vector {
        Some(v) => {
            out.push_str("Some(");
            push_u64_dec(out, v);
            out.push(')');
        }
        None => out.push_str("None"),
    }
    out.push_str(" ops=");
    push_u64_dec(out, d.granted_ops);
    out.push_str(" denied=");
    push_u64_dec(out, d.unauthorized_attempts);
    out.push_str(" revoked=");
    push_u64_dec(out, d.total_revoked);
    out.push_str(" leaked=");
    push_u64_dec(out, d.leaked_bytes as u64);
    out.push_str(" iommu_evts=");
    push_u64_dec(out, u64::from(d.iommu_evts));
}

/// Borrowed fields for formatting one `completed_trial_summary` detail string.
#[derive(Clone, Copy, Debug)]
pub struct CompletedTrialSummaryView<'a> {
    /// Trial job identifier.
    pub id: u64,
    /// Whether the trial passed all isolation checks.
    pub passed: bool,
    /// Ring-3 exit code.
    pub exit_code: i32,
    /// Optional CPU exception vector if faulted.
    pub fault_vector: Option<u64>,
    /// Granted capability operations.
    pub granted_ops: u64,
    /// Bytes leaked after teardown.
    pub leaked_bytes: usize,
    /// Optional kernel error string.
    pub error: Option<&'a str>,
}

/// Writes the `completed_trial_summary` detail string into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_completed_trial_summary_into(out: &mut String, s: &CompletedTrialSummaryView<'_>) {
    out.clear();
    out.push_str("trial id=");
    push_u64_dec(out, s.id);
    if s.passed {
        out.push_str(" passed exit=");
        push_i64_dec(out, i64::from(s.exit_code));
        out.push_str(" ops=");
        push_u64_dec(out, s.granted_ops);
        out.push_str(" leaked=");
        push_u64_dec(out, s.leaked_bytes as u64);
    } else {
        out.push_str(" failed exit=");
        push_i64_dec(out, i64::from(s.exit_code));
        out.push_str(" fault=");
        match s.fault_vector {
            Some(v) => {
                out.push_str("Some(");
                push_u64_dec(out, v);
                out.push(')');
            }
            None => out.push_str("None"),
        }
        out.push(' ');
        if let Some(err) = s.error {
            out.push_str(err);
        }
    }
}

/// Writes `POST /driver/trial` queued JSON line into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_driver_trial_queued_json_into(
    out: &mut String,
    id: u64,
    elf_sha256_hex: &str,
    allocated_bytes: usize,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"elf_sha256\":\"");
    out.push_str(elf_sha256_hex);
    out.push_str("\",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes `POST /driver/cancel` JSON line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_cancel_json_into(
    out: &mut String,
    id: u64,
    cancelled: bool,
    allocated_bytes: usize,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"cancelled\":");
    push_bool(out, cancelled);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes `POST /driver/install` JSON line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_install_json_into(
    out: &mut String,
    name: &str,
    revision: u32,
    elf_file: &str,
    elf_sha256_hex: &str,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"name\":");
    push_json_loose_quoted(out, name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(revision));
    out.push_str(",\"elf_file\":");
    push_json_loose_quoted(out, elf_file);
    out.push_str(",\"elf_sha256\":\"");
    out.push_str(elf_sha256_hex);
    out.push_str("\"}\n");
}

/// Writes `POST /driver/rollback` JSON line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_rollback_json_into(
    out: &mut String,
    name: &str,
    revision: u32,
    elf_sha256: &[u8; 32],
) {
    out.clear();
    out.push_str("{\"ok\":true,\"name\":");
    push_json_loose_quoted(out, name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(revision));
    out.push_str(",\"elf_sha256\":\"");
    push_sha256_hex(out, elf_sha256);
    out.push_str("\"}\n");
}

/// Writes `POST /driver/uninstall` JSON line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_uninstall_json_into(out: &mut String, name: &str, removed_revision: u32) {
    out.clear();
    out.push_str("{\"ok\":true,\"name\":");
    push_json_loose_quoted(out, name);
    out.push_str(",\"removed_revision\":");
    push_u64_dec(out, u64::from(removed_revision));
    out.push_str("}\n");
}

/// Writes `POST /driver/fault` JSON line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_driver_fault_json_into(
    out: &mut String,
    device_id: u32,
    fault_mode: SimFaultMode,
    resets: u64,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"device_id\":");
    push_u64_dec(out, u64::from(device_id));
    out.push_str(",\"fault_mode\":\"");
    out.push_str(sim_fault_mode_label(fault_mode));
    out.push_str("\",\"resets\":");
    push_u64_dec(out, resets);
    out.push_str("}\n");
}

/// Writes the unknown-job response for `driver_host::job_status_json` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_driver_job_unknown_json_into(out: &mut String, allocated_bytes: usize) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"unknown driver job id\",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes the in-progress response for `driver_host::job_status_json` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_driver_job_running_json_into(
    out: &mut String,
    id: u64,
    polls: u64,
    longest_us: u64,
    allocated_bytes: usize,
) {
    out.clear();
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

/// Borrowed view of a completed Ring-3 driver trial report for `driver_host::job_status_json`.
#[derive(Clone, Copy, Debug)]
pub struct DriverJobDoneView<'a> {
    /// Driver job identifier.
    pub id: u64,
    /// Whether the trial was cancelled.
    pub cancelled: bool,
    /// Whether all isolation and recovery assertions passed.
    pub passed: bool,
    /// Driver manifest name.
    pub name: &'a str,
    /// Driver revision number.
    pub revision: u32,
    /// Hex-encoded driver ELF SHA-256 digest.
    pub elf_sha256: &'a str,
    /// Ring-3 exit code.
    pub exit_code: i32,
    /// Optional x86 CPU exception vector if faulted.
    pub fault_vector: Option<u64>,
    /// Faulting instruction pointer.
    pub fault_rip: u64,
    /// Mediated capability operations granted.
    pub granted_ops: u64,
    /// Mediated capability attempts denied.
    pub unauthorized_attempts: u64,
    /// Total grants revoked on teardown.
    pub total_revoked: u64,
    /// Active grants remaining after teardown (must be 0).
    pub active_grants_after: usize,
    /// Bytes leaked after teardown (must be 0).
    pub leaked_bytes: usize,
    /// Fault injection rounds completed.
    pub fault_rounds_completed: u32,
    /// Ring-3 crash recoveries completed.
    pub crash_recoveries: u32,
    /// Simulated device resets performed.
    pub sim_resets: u64,
    /// Whether a hardware IOMMU domain was attached.
    pub iommu_had_domain: bool,
    /// IOMMU fault events recorded during run.
    pub iommu_evt_count: u32,
    /// Whether an IOMMU I/O page fault occurred.
    pub iommu_io_page_fault: bool,
    /// Whether the PCI function was quarantined.
    pub iommu_quarantined: bool,
    /// Whether driver DMA RAM is safe to reuse.
    pub iommu_ram_reusable: bool,
    /// Whether PCI command register was restored.
    pub iommu_cmd_restored: bool,
    /// Number of PCIe FLR resets attempted.
    pub iommu_flr_attempted: usize,
    /// Whether PCIe FLR succeeded.
    pub iommu_flr_ok: bool,
    /// Captured Ring-3 stdout.
    pub stdout: &'a str,
    /// Captured Ring-3 stderr.
    pub stderr: &'a str,
    /// Optional kernel error string.
    pub error: Option<&'a str>,
    /// CPU time consumed in nanoseconds.
    pub cpu_ns: u64,
    /// Total syscalls executed.
    pub syscalls: u64,
    /// Peak memory footprint in bytes.
    pub peak_bytes: usize,
    /// Current process allocator bytes in use.
    pub allocated_bytes: usize,
}

/// Writes the completed response for `driver_host::job_status_json` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_driver_job_done_json_into(out: &mut String, r: &DriverJobDoneView<'_>) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, r.error.is_none());
    out.push_str(",\"id\":");
    push_u64_dec(out, r.id);
    out.push_str(",\"running\":false,\"cancelled\":");
    push_bool(out, r.cancelled);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"name\":");
    push_json_loose_quoted(out, r.name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(r.revision));
    out.push_str(",\"elf_sha256\":");
    push_json_loose_quoted(out, r.elf_sha256);
    out.push_str(",\"exit_code\":");
    push_i64_dec(out, i64::from(r.exit_code));
    out.push_str(",\"fault_vector\":");
    push_opt_u64(out, r.fault_vector);
    out.push_str(",\"fault_rip\":");
    push_u64_dec(out, r.fault_rip);
    out.push_str(",\"granted_ops\":");
    push_u64_dec(out, r.granted_ops);
    out.push_str(",\"unauthorized_attempts\":");
    push_u64_dec(out, r.unauthorized_attempts);
    out.push_str(",\"total_revoked\":");
    push_u64_dec(out, r.total_revoked);
    out.push_str(",\"active_grants_after\":");
    push_u64_dec(out, r.active_grants_after as u64);
    out.push_str(",\"leaked_bytes\":");
    push_u64_dec(out, r.leaked_bytes as u64);
    out.push_str(",\"fault_rounds_completed\":");
    push_u64_dec(out, u64::from(r.fault_rounds_completed));
    out.push_str(",\"crash_recoveries\":");
    push_u64_dec(out, u64::from(r.crash_recoveries));
    out.push_str(",\"sim_resets\":");
    push_u64_dec(out, r.sim_resets);
    out.push_str(",\"iommu_had_domain\":");
    push_bool(out, r.iommu_had_domain);
    out.push_str(",\"iommu_evt_count\":");
    push_u64_dec(out, u64::from(r.iommu_evt_count));
    out.push_str(",\"iommu_io_page_fault\":");
    push_bool(out, r.iommu_io_page_fault);
    out.push_str(",\"iommu_quarantined\":");
    push_bool(out, r.iommu_quarantined);
    out.push_str(",\"iommu_ram_reusable\":");
    push_bool(out, r.iommu_ram_reusable);
    out.push_str(",\"iommu_cmd_restored\":");
    push_bool(out, r.iommu_cmd_restored);
    out.push_str(",\"iommu_flr_attempted\":");
    push_u64_dec(out, r.iommu_flr_attempted as u64);
    out.push_str(",\"iommu_flr_ok\":");
    push_bool(out, r.iommu_flr_ok);
    out.push_str(",\"stdout\":");
    push_json_loose_quoted(out, r.stdout);
    out.push_str(",\"stderr\":");
    push_json_loose_quoted(out, r.stderr);
    out.push_str(",\"error\":");
    push_json_opt_loose(out, r.error);
    out.push_str(",\"cpu_ns\":");
    push_u64_dec(out, r.cpu_ns);
    out.push_str(",\"syscalls\":");
    push_u64_dec(out, r.syscalls);
    out.push_str(",\"peak_bytes\":");
    push_u64_dec(out, r.peak_bytes as u64);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, r.allocated_bytes as u64);
    out.push_str("}\n");
}

/// Appends one [`DriverReceipt`] JSON object into `out` with zero heap allocations once `out` has
/// capacity.
pub fn push_driver_receipt_json_into(out: &mut String, r: &DriverReceipt) {
    out.push_str("{\"action\":");
    push_json_loose_quoted(out, &r.action);
    out.push_str(",\"driver\":");
    push_json_loose_quoted(out, &r.driver);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(r.revision));
    out.push_str(",\"elf_sha256\":\"");
    push_sha256_hex(out, &r.elf_sha256);
    out.push_str("\",\"ok\":");
    push_bool(out, r.ok);
    out.push_str(",\"fault_vector\":");
    push_opt_u64(out, r.fault_vector);
    out.push_str(",\"detail\":");
    push_json_loose_quoted(out, &r.detail);
    out.push('}');
}

/// Header fields for `driver_host::status_json` streaming.
#[derive(Clone, Copy, Debug)]
pub struct DriverStatusHeaderView {
    /// Driver host ABI version constant.
    pub abi_version: u64,
    /// Whether ACPI IOMMU hardware is present.
    pub iommu_hw_present: bool,
    /// Whether PCI DMA isolation is available.
    pub iommu_pci_isolatable: bool,
    /// Whether a per-driver IOMMU domain is currently active.
    pub iommu_driver_domain_active: bool,
    /// Whether a trial job is currently running.
    pub busy: bool,
    /// Running trial job ID, if busy.
    pub running_id: Option<u64>,
    /// Queued one-shot boot probes remaining.
    pub autostart_pending: usize,
    /// Queued persistent driver services pending start.
    pub service_autostart_pending: usize,
    /// Running persistent driver services count.
    pub services_running: usize,
    /// Current process allocator bytes in use.
    pub allocated_bytes: usize,
    /// Monotonic persistent driver store generation.
    pub store_generation: u64,
    /// Active persistent ESP bank index (`0` or `1`), if loaded.
    pub active_bank: Option<usize>,
    /// Current HID report queue length.
    pub hid_queue_len: usize,
    /// Cumulative dropped HID reports.
    pub hid_queue_dropped: u64,
}

/// Writes the `driver_host::status_json` prefix up to `"sim_devices":[` into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_driver_status_header_into(out: &mut String, h: &DriverStatusHeaderView) {
    out.clear();
    out.push_str("{\"ok\":true,\"abi_version\":");
    push_u64_dec(out, h.abi_version);
    out.push_str(",\"iommu_hw_present\":");
    push_bool(out, h.iommu_hw_present);
    out.push_str(",\"iommu_pci_isolatable\":");
    push_bool(out, h.iommu_pci_isolatable);
    out.push_str(",\"iommu_driver_domain_active\":");
    push_bool(out, h.iommu_driver_domain_active);
    out.push_str(",\"busy\":");
    push_bool(out, h.busy);
    out.push_str(",\"running_id\":");
    push_opt_u64(out, h.running_id);
    out.push_str(",\"autostart_pending\":");
    push_u64_dec(out, h.autostart_pending as u64);
    out.push_str(",\"service_autostart_pending\":");
    push_u64_dec(out, h.service_autostart_pending as u64);
    out.push_str(",\"services_running\":");
    push_u64_dec(out, h.services_running as u64);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, h.allocated_bytes as u64);
    out.push_str(",\"store_generation\":");
    push_u64_dec(out, h.store_generation);
    out.push_str(",\"active_bank\":");
    push_opt_u64(out, h.active_bank.map(|b| b as u64));
    out.push_str(",\"hid_queue_len\":");
    push_u64_dec(out, h.hid_queue_len as u64);
    out.push_str(",\"hid_queue_dropped\":");
    push_u64_dec(out, h.hid_queue_dropped);
    out.push_str(",\"sim_devices\":[");
}

/// Appends one simulated peripheral status JSON object into `out` with zero heap allocations once
/// `out` has capacity.
pub fn push_sim_device_json_into(
    out: &mut String,
    device_id: u32,
    fault_mode: SimFaultMode,
    resets: u64,
    reads: u64,
    writes: u64,
) {
    out.push_str("{\"device_id\":");
    push_u64_dec(out, u64::from(device_id));
    out.push_str(",\"fault_mode\":\"");
    out.push_str(sim_fault_mode_label(fault_mode));
    out.push_str("\",\"resets\":");
    push_u64_dec(out, resets);
    out.push_str(",\"reads\":");
    push_u64_dec(out, reads);
    out.push_str(",\"writes\":");
    push_u64_dec(out, writes);
    out.push('}');
}

/// Appends one mediated USB HID device JSON object into `out` with zero heap allocations once
/// `out` has capacity.
pub fn push_usb_hid_device_json_into(out: &mut String, vid: u16, pid: u16, iface: u8, events: u64) {
    out.push_str("{\"vendor_id\":");
    push_u64_dec(out, u64::from(vid));
    out.push_str(",\"product_id\":");
    push_u64_dec(out, u64::from(pid));
    out.push_str(",\"vid_hex\":\"");
    push_u16_hex4(out, vid);
    out.push_str("\",\"pid_hex\":\"");
    push_u16_hex4(out, pid);
    out.push_str("\",\"interface\":");
    push_u64_dec(out, u64::from(iface));
    out.push_str(",\"events\":");
    push_u64_dec(out, events);
    out.push('}');
}

/// Borrowed view of one generic USB interface summary for `driver_host::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct UsbInterfaceDeviceJsonView<'a> {
    /// Host-assigned device instance identifier.
    pub instance_id: u64,
    /// USB vendor ID.
    pub vendor_id: u16,
    /// USB product ID.
    pub product_id: u16,
    /// Interface number.
    pub interface: u8,
    /// Interface class code.
    pub class: u8,
    /// Interface subclass code.
    pub subclass: u8,
    /// Interface protocol code.
    pub protocol: u8,
    /// USB speed enum code.
    pub speed: u8,
    /// Total alt-0 interfaces on this device.
    pub device_interface_count: u8,
    /// Endpoint descriptors on this interface.
    pub endpoints: &'a [UsbEndpointDesc],
}

/// Appends one mediated generic USB interface JSON object (including endpoints) into `out` with
/// zero heap allocations once `out` has capacity.
pub fn push_usb_interface_device_json_into(out: &mut String, u: &UsbInterfaceDeviceJsonView<'_>) {
    out.push_str("{\"instance_id\":");
    push_u64_dec(out, u.instance_id);
    out.push_str(",\"vendor_id\":");
    push_u64_dec(out, u64::from(u.vendor_id));
    out.push_str(",\"product_id\":");
    push_u64_dec(out, u64::from(u.product_id));
    out.push_str(",\"vid_hex\":\"");
    push_u16_hex4(out, u.vendor_id);
    out.push_str("\",\"pid_hex\":\"");
    push_u16_hex4(out, u.product_id);
    out.push_str("\",\"interface\":");
    push_u64_dec(out, u64::from(u.interface));
    out.push_str(",\"class\":");
    push_u64_dec(out, u64::from(u.class));
    out.push_str(",\"subclass\":");
    push_u64_dec(out, u64::from(u.subclass));
    out.push_str(",\"protocol\":");
    push_u64_dec(out, u64::from(u.protocol));
    out.push_str(",\"speed\":");
    push_u64_dec(out, u64::from(u.speed));
    out.push_str(",\"device_interface_count\":");
    push_u64_dec(out, u64::from(u.device_interface_count));
    out.push_str(",\"endpoints\":[");
    for (j, e) in u.endpoints.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        out.push_str("{\"ep_addr\":");
        push_u64_dec(out, u64::from(e.ep_addr));
        out.push_str(",\"ep_hex\":\"0x");
        push_u8_hex2(out, e.ep_addr);
        out.push_str("\",\"attrs\":");
        push_u64_dec(out, u64::from(e.attrs));
        out.push_str(",\"mps\":");
        push_u64_dec(out, u64::from(e.mps));
        out.push_str(",\"burst\":");
        push_u64_dec(out, u64::from(e.burst));
        out.push_str(",\"interval\":");
        push_u64_dec(out, u64::from(e.interval));
        out.push('}');
    }
    out.push_str("]}");
}

/// Borrowed view of one installed persistent driver entry for `driver_host::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct InstalledDriverJsonView<'a> {
    /// Driver name.
    pub name: &'a str,
    /// Active installed revision.
    pub revision: u32,
    /// Optional rollback revision.
    pub previous_revision: Option<u32>,
    /// Launch mode label (`"one_shot"` or `"service"`).
    pub launch_mode: &'a str,
    /// Bound device matcher.
    pub device: DeviceMatch,
    /// SHA-256 digest of installed driver ELF.
    pub elf_sha256: &'a [u8; 32],
    /// Optional SHA-256 digest of driver source.
    pub source_sha256: Option<&'a [u8; 32]>,
}

/// Appends one installed persistent driver JSON object into `out` with zero heap allocations once
/// `out` has capacity.
pub fn push_installed_driver_json_into(out: &mut String, d: &InstalledDriverJsonView<'_>) {
    out.push_str("{\"name\":");
    push_json_loose_quoted(out, d.name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(d.revision));
    out.push_str(",\"previous_revision\":");
    push_opt_u64(out, d.previous_revision.map(u64::from));
    out.push_str(",\"launch_mode\":\"");
    out.push_str(d.launch_mode);
    out.push_str("\",\"device\":\"");
    match d.device {
        DeviceMatch::Sim { device_id } => {
            out.push_str("sim:");
            push_u64_dec(out, u64::from(device_id));
        }
        DeviceMatch::UsbHid {
            vendor_id,
            product_id,
            interface,
        } => {
            out.push_str("usb_hid:");
            push_u16_hex4(out, vendor_id);
            out.push(':');
            push_u16_hex4(out, product_id);
            out.push(':');
            push_u64_dec(out, u64::from(interface));
        }
        DeviceMatch::UsbInterface {
            vendor_id,
            product_id,
            interface,
        } => {
            out.push_str("usb_interface:");
            push_u16_hex4(out, vendor_id);
            out.push(':');
            push_u16_hex4(out, product_id);
            out.push(':');
            push_u64_dec(out, u64::from(interface));
        }
        DeviceMatch::Pci {
            vendor_id,
            device_id,
        } => {
            out.push_str("pci:");
            push_u16_hex4(out, vendor_id);
            out.push(':');
            push_u16_hex4(out, device_id);
        }
    }
    out.push_str("\",\"elf_file\":\"");
    let fname = driver_elf_filename_buf(d.elf_sha256);
    if let Ok(s) = core::str::from_utf8(&fname) {
        out.push_str(s);
    }
    out.push_str("\",\"elf_sha256\":\"");
    push_sha256_hex(out, d.elf_sha256);
    out.push_str("\",\"source_sha256\":");
    match d.source_sha256 {
        Some(h) => {
            out.push('"');
            push_sha256_hex(out, h);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

/// Borrowed view of one boot-restored probe result for `driver_host::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct BootRestoredDriverJsonView<'a> {
    /// Driver name.
    pub name: &'a str,
    /// Restored revision.
    pub revision: u32,
    /// Hex-encoded ELF SHA-256 digest.
    pub elf_sha256: &'a str,
    /// Whether the boot probe passed.
    pub ok: bool,
    /// Ring-3 exit code.
    pub exit_code: i32,
    /// Optional x86 CPU exception vector.
    pub fault_vector: Option<u64>,
    /// Granted capability operations during probe.
    pub granted_ops: u64,
    /// Active grants remaining after teardown.
    pub active_grants_after: usize,
    /// Probe status detail message.
    pub detail: &'a str,
}

/// Appends one boot-restored driver probe JSON object into `out` with zero heap allocations once
/// `out` has capacity.
pub fn push_boot_restored_json_into(out: &mut String, b: &BootRestoredDriverJsonView<'_>) {
    out.push_str("{\"name\":");
    push_json_loose_quoted(out, b.name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(b.revision));
    out.push_str(",\"elf_sha256\":");
    push_json_loose_quoted(out, b.elf_sha256);
    out.push_str(",\"ok\":");
    push_bool(out, b.ok);
    out.push_str(",\"exit_code\":");
    push_i64_dec(out, i64::from(b.exit_code));
    out.push_str(",\"fault_vector\":");
    push_opt_u64(out, b.fault_vector);
    out.push_str(",\"granted_ops\":");
    push_u64_dec(out, b.granted_ops);
    out.push_str(",\"active_grants_after\":");
    push_u64_dec(out, b.active_grants_after as u64);
    out.push_str(",\"detail\":");
    push_json_loose_quoted(out, b.detail);
    out.push('}');
}

/// Appends `],\"receipts_count\":{receipts_count}}\n` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_driver_status_footer_into(out: &mut String, receipts_count: usize) {
    out.push_str("],\"receipts_count\":");
    push_u64_dec(out, receipts_count as u64);
    out.push_str("}\n");
}

/// Writes the `driver_host::camera_status_json` header prefix up to `"cameras":[` into `out` with
/// zero heap allocations once `out` has capacity.
pub fn write_camera_status_header_into(out: &mut String, services_running: usize) {
    out.clear();
    out.push_str("{\"ok\":true,\"mediated_ring3_only\":true,\"services_running\":");
    push_u64_dec(out, services_running as u64);
    out.push_str(",\"lease_pool\":{\"default_slots\":");
    push_u64_dec(out, UVC_DEFAULT_LEASE_SLOTS as u64);
    out.push_str(",\"max_slots\":");
    push_u64_dec(out, UVC_MAX_LEASE_SLOTS as u64);
    out.push_str(",\"max_frame_bytes\":");
    push_u64_dec(out, UVC_MAX_FRAME_BYTES as u64);
    out.push_str("},\"cameras\":[");
}

/// Appends one mediated USB-UVC camera JSON object (including endpoints, formats, and frames)
/// into `out` with zero heap allocations once `out` has capacity.
pub fn push_uvc_camera_json_into(
    out: &mut String,
    instance_id: u64,
    vendor_id: u16,
    product_id: u16,
    speed: u8,
    uvc: &UvcDeviceDescriptor,
) {
    out.push_str("{\"instance_id\":");
    push_u64_dec(out, instance_id);
    out.push_str(",\"vendor_id\":");
    push_u64_dec(out, u64::from(vendor_id));
    out.push_str(",\"product_id\":");
    push_u64_dec(out, u64::from(product_id));
    out.push_str(",\"vid_hex\":\"");
    push_u16_hex4(out, vendor_id);
    out.push_str("\",\"pid_hex\":\"");
    push_u16_hex4(out, product_id);
    out.push_str("\",\"speed\":");
    push_u64_dec(out, u64::from(speed));
    out.push_str(",\"uvc_version\":\"");
    out.push_str(uvc.version.as_str());
    out.push_str("\",\"vc_interface\":");
    push_u64_dec(out, u64::from(uvc.vc_interface));
    out.push_str(",\"vs_interface\":");
    push_u64_dec(out, u64::from(uvc.vs_interface));
    out.push_str(",\"clock_hz\":");
    push_u64_dec(out, u64::from(uvc.clock_hz));
    out.push_str(",\"endpoints\":[");
    for (j, e) in uvc.endpoints.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        out.push_str("{\"ep_addr\":");
        push_u64_dec(out, u64::from(e.ep_addr));
        out.push_str(",\"ep_hex\":\"0x");
        push_u8_hex2(out, e.ep_addr);
        out.push_str("\",\"alt_setting\":");
        push_u64_dec(out, u64::from(e.alt_setting));
        out.push_str(",\"mode\":\"");
        out.push_str(e.mode.as_str());
        out.push_str("\",\"max_packet_size\":");
        push_u64_dec(out, u64::from(e.max_packet_size));
        out.push('}');
    }
    out.push_str("],\"formats\":[");
    for (j, f) in uvc.formats.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        out.push_str("{\"format_index\":");
        push_u64_dec(out, u64::from(f.format_index));
        out.push_str(",\"pixel_format\":\"");
        out.push_str(f.pixel_format.as_str());
        out.push_str("\",\"default_frame_index\":");
        push_u64_dec(out, u64::from(f.default_frame_index));
        out.push_str(",\"frames\":[");
        for (k, fr) in f.frames.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            out.push_str("{\"frame_index\":");
            push_u64_dec(out, u64::from(fr.frame_index));
            out.push_str(",\"width\":");
            push_u64_dec(out, u64::from(fr.width));
            out.push_str(",\"height\":");
            push_u64_dec(out, u64::from(fr.height));
            out.push_str(",\"default_interval_100ns\":");
            push_u64_dec(out, u64::from(fr.default_interval_100ns));
            out.push_str(",\"max_frame_bytes\":");
            push_u64_dec(out, u64::from(fr.max_frame_bytes));
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("]}");
}

/// Borrowed view of one matched UVC camera Ring-3 driver for `camera_status_json`.
#[derive(Clone, Copy, Debug)]
pub struct CameraDriverJsonView<'a> {
    /// Driver name.
    pub name: &'a str,
    /// Active revision.
    pub revision: u32,
    /// Optional rollback revision.
    pub previous_revision: Option<u32>,
    /// Launch mode label (`"one_shot"` or `"service"`).
    pub launch_mode: &'a str,
    /// Matched USB vendor ID.
    pub vendor_id: u16,
    /// Matched USB product ID.
    pub product_id: u16,
    /// Matched USB interface number.
    pub interface: u8,
}

/// Appends one matched UVC camera Ring-3 driver entry JSON object into `out` with zero heap
/// allocations once `out` has capacity.
pub fn push_camera_driver_json_into(out: &mut String, d: &CameraDriverJsonView<'_>) {
    out.push_str("{\"name\":");
    push_json_loose_quoted(out, d.name);
    out.push_str(",\"revision\":");
    push_u64_dec(out, u64::from(d.revision));
    out.push_str(",\"previous_revision\":");
    push_opt_u64(out, d.previous_revision.map(u64::from));
    out.push_str(",\"launch_mode\":\"");
    out.push_str(d.launch_mode);
    out.push_str("\",\"vendor_id\":");
    push_u64_dec(out, u64::from(d.vendor_id));
    out.push_str(",\"product_id\":");
    push_u64_dec(out, u64::from(d.product_id));
    out.push_str(",\"interface\":");
    push_u64_dec(out, u64::from(d.interface));
    out.push('}');
}
