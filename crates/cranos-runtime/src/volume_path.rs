//! Names of the volumes in a path.

/// Kind of the volume with a file system of its own, like `data` for `/data0/notes`.
///
/// Every other path belongs to a Linux disk. `/database` is a Linux folder, because the whole
/// first part of the path must name the volume.
pub fn volume_kind(path: &str) -> Option<&'static str> {
    let first = path.trim().strip_prefix('/')?.split('/').next()?;
    let kind = first.trim_end_matches(|c: char| c.is_ascii_digit());
    ["ram", "esp", "data", "ntfs", "exfat", "iso", "usb"].into_iter().find(|known| *known == kind)
}
