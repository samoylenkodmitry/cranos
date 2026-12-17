//! Storage routing, free-space headroom policy, and FAT32 8.3 short-name disambiguation
//! for durable CranOS user captures (`Pictures/Screenshots` and `Videos/Recordings`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Minimum free space strictly preserved on the boot EFI System Partition so media captures
/// can never starve kernel A/B slots, boot metadata, or rescue configuration files.
pub const ESP_CAPTURE_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;

/// Minimum free space preserved on dedicated CranOS writable FAT32 data volumes.
pub const DATA_VOLUME_HEADROOM_BYTES: u64 = 8 * 1024 * 1024;

/// Relative subdirectory for persistent screenshots and cutouts.
pub const SCREENSHOTS_SUBDIR: &str = "Pictures/Screenshots";

/// Relative subdirectory for persistent video recordings.
pub const RECORDINGS_SUBDIR: &str = "Videos/Recordings";

/// Summary of one mounted writable FAT32 storage volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WritableVolumeInfo {
    pub mount: String,
    pub label: String,
    pub disk_idx: usize,
    pub part_num: usize,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub is_esp: bool,
}

/// Resolved durable destination for one capture file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureTarget {
    pub mount: String,
    pub root_dir: String,
    pub subdir: &'static str,
    pub full_dir: String,
    pub full_path: String,
    pub min_free_reserve: u64,
    pub is_esp: bool,
}

/// Returns `true` when `name` is a safe single-segment capture filename.
pub fn is_safe_capture_filename(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && trimmed == name
        && trimmed.len() <= 120
        && trimmed != "."
        && trimmed != ".."
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains("..")
        && !trimmed.bytes().any(|b| b < 0x20 || b == 0x7F)
}

/// Maps a capture kind (`"video"`, `"screenshot"`, `"cutout"`) to its user-visible subdirectory.
pub fn capture_subdir(kind: &str) -> &'static str {
    if kind.eq_ignore_ascii_case("video") {
        RECORDINGS_SUBDIR
    } else {
        SCREENSHOTS_SUBDIR
    }
}

/// Returns `(kind, content_type)` for a persisted file discovered during storage hydration.
pub fn classify_capture_file(name: &str, from_recordings_dir: bool) -> Option<(&'static str, &'static str)> {
    if !is_safe_capture_filename(name) {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".bak") {
        return None;
    }
    if lower.ends_with(".mp4") {
        Some(("video", "video/mp4"))
    } else if lower.ends_with(".png") {
        let kind = if lower.contains("cutout") {
            "cutout"
        } else {
            "screenshot"
        };
        Some((kind, "image/png"))
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        Some(("screenshot", "image/jpeg"))
    } else if from_recordings_dir && lower.ends_with(".mkv") {
        Some(("video", "video/x-matroska"))
    } else {
        None
    }
}

fn is_preferred_cranos_label(label: &str) -> bool {
    let up = label.trim().to_ascii_uppercase();
    matches!(up.as_str(), "CRANOS" | "CRANOS_DATA" | "CRANOSDATA")
}

/// Chooses the durable storage destination for a capture of `payload_bytes`.
///
/// Selection priority:
/// 1. Dedicated writable non-ESP FAT32 volume labeled `CRANOS` / `CRANOS_DATA` / `CRANOSDATA`
///    with at least `payload_bytes + DATA_VOLUME_HEADROOM_BYTES` free.
/// 2. Any other mounted writable non-ESP FAT32 data volume with the largest free space meeting
///    `payload_bytes + DATA_VOLUME_HEADROOM_BYTES`.
/// 3. Fallback to `/esp/CRANOS/...` ONLY when the boot ESP keeps strictly at least
///    `ESP_CAPTURE_HEADROOM_BYTES` (128 MiB) free after the write.
pub fn choose_capture_target(
    data_volumes: &[WritableVolumeInfo],
    esp_free_bytes: Option<u64>,
    kind: &str,
    file_name: &str,
    payload_bytes: u64,
) -> Result<CaptureTarget, &'static str> {
    if !is_safe_capture_filename(file_name) {
        return Err("invalid capture filename");
    }
    let subdir = capture_subdir(kind);
    let data_need = payload_bytes.saturating_add(DATA_VOLUME_HEADROOM_BYTES);

    let preferred = data_volumes
        .iter()
        .filter(|v| !v.is_esp && is_preferred_cranos_label(&v.label) && v.free_bytes >= data_need)
        .max_by_key(|v| v.free_bytes);

    let chosen_data = preferred.or_else(|| {
        data_volumes
            .iter()
            .filter(|v| !v.is_esp && v.free_bytes >= data_need)
            .max_by_key(|v| v.free_bytes)
    });

    if let Some(vol) = chosen_data {
        let mount = vol.mount.trim_end_matches('/');
        let full_dir = format!("{mount}/{subdir}");
        let full_path = format!("{full_dir}/{file_name}");
        return Ok(CaptureTarget {
            mount: String::from(mount),
            root_dir: String::from(mount),
            subdir,
            full_dir,
            full_path,
            min_free_reserve: DATA_VOLUME_HEADROOM_BYTES,
            is_esp: false,
        });
    }

    let esp_need = payload_bytes.saturating_add(ESP_CAPTURE_HEADROOM_BYTES);
    if esp_free_bytes.is_some_and(|free| free >= esp_need) {
        let root_dir = String::from("/esp/CRANOS");
        let full_dir = format!("{root_dir}/{subdir}");
        let full_path = format!("{full_dir}/{file_name}");
        return Ok(CaptureTarget {
            mount: String::from("/esp"),
            root_dir,
            subdir,
            full_dir,
            full_path,
            min_free_reserve: ESP_CAPTURE_HEADROOM_BYTES,
            is_esp: true,
        });
    }

    Err("no writable CranOS storage with required free headroom")
}

/// Returns `true` if `name` fits strict uppercase/clean FAT32 8.3 naming without LFN entries.
pub fn is_strict_83(name: &str) -> bool {
    if name.is_empty() || name.contains(' ') {
        return false;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => (name, ""),
    };
    !stem.is_empty()
        && stem.len() <= 8
        && ext.len() <= 3
        && !stem.contains('.')
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && ext
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Builds a FAT32 8.3 short name that does not collide with any entry in `existing_short_names`.
pub fn make_unique_short_name(name: &str, existing_short_names: &[[u8; 11]]) -> [u8; 11] {
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => (name, ""),
    };
    let clean_stem: Vec<u8> = stem
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    let mut ext3 = [b' '; 3];
    let mut ei = 0usize;
    for b in ext.bytes() {
        if ei >= 3 {
            break;
        }
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            ext3[ei] = b.to_ascii_uppercase();
            ei += 1;
        }
    }

    if is_strict_83(name) && !clean_stem.is_empty() && clean_stem.len() <= 8 {
        let mut exact = [b' '; 11];
        exact[..clean_stem.len()].copy_from_slice(&clean_stem);
        exact[8..11].copy_from_slice(&ext3);
        if !existing_short_names.contains(&exact) {
            return exact;
        }
    }

    for n in 1u32..=999_999 {
        let mut suffix_buf = [0u8; 8];
        let suffix = format_tilde_suffix(n, &mut suffix_buf);
        let max_prefix = 8usize.saturating_sub(suffix.len());
        let mut cand = [b' '; 11];
        let prefix_len = clean_stem.len().min(max_prefix);
        if prefix_len > 0 {
            cand[..prefix_len].copy_from_slice(&clean_stem[..prefix_len]);
        } else if max_prefix > 0 {
            cand[0] = b'F';
        }
        let start = if prefix_len > 0 { prefix_len } else { max_prefix.min(1) };
        let copy_len = suffix.len().min(8 - start);
        cand[start..start + copy_len].copy_from_slice(&suffix[..copy_len]);
        cand[8..11].copy_from_slice(&ext3);
        if !existing_short_names.contains(&cand) {
            return cand;
        }
    }

    // Fallback (unreachable unless >999,999 colliding entries exist in one directory).
    let mut fallback = [b' '; 11];
    fallback[..8].copy_from_slice(b"CRANOS~9");
    fallback[8..11].copy_from_slice(&ext3);
    fallback
}

fn format_tilde_suffix(mut n: u32, buf: &mut [u8; 8]) -> &[u8] {
    let mut digits = [0u8; 7];
    let mut len = 0usize;
    while n > 0 && len < digits.len() {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    buf[0] = b'~';
    for i in 0..len {
        buf[1 + i] = digits[len - 1 - i];
    }
    &buf[..1 + len]
}
