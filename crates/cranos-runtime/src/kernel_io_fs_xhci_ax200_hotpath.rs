#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path primitives and direct formatters for CranOS's core
//! bare-metal I/O drivers: `ext4`, `ntfs`, `xhci`, `wifi/ax200`, `storage_bridge`, and `hda`.

use alloc::string::String;
use alloc::vec::Vec;

// ============================================================================
// Decimal / Hex Direct Streaming Primitives
// ============================================================================

#[inline]
fn write_u64_dec(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn write_u64_hex_prefixed(out: &mut String, mut val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = HEX[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn write_u8_hex2(out: &mut String, val: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [HEX[(val >> 4) as usize], HEX[(val & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

#[inline]
fn write_u128_hex32(out: &mut String, mut val: u128) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [b'0'; 32];
    let mut i = 32usize;
    while i > 0 {
        i -= 1;
        buf[i] = HEX[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

// ============================================================================
// ext4 Zero-Alloc Directory Streaming, Symlink Rebuild & Error/Path Formatters
// ============================================================================

/// Volume prefix kind matching `ext4::ModelSource` display formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSourcePrefix {
    Ext4,
    Exfat,
    Iso,
}

/// Formats `DiscoveredModel::display_path()` directly into `out`.
#[inline]
pub fn write_model_display_path_into(
    kind: ModelSourcePrefix,
    vol_idx: usize,
    path: &str,
    out: &mut String,
) {
    out.clear();
    out.reserve(16 + path.len());
    match kind {
        ModelSourcePrefix::Ext4 => {
            out.push_str("vol");
            write_u64_dec(out, vol_idx as u64);
            out.push(':');
        }
        ModelSourcePrefix::Exfat => {
            out.push_str("/exfat");
            write_u64_dec(out, vol_idx as u64);
        }
        ModelSourcePrefix::Iso => {
            out.push_str("/iso");
            write_u64_dec(out, vol_idx as u64);
        }
    }
    out.push_str(path);
}

/// Joins an ext4 directory path and child filename into `out` without double leading slashes.
#[inline]
pub fn write_ext4_joined_path_into(dir_path: &str, name: &str, out: &mut String) {
    out.clear();
    if dir_path == "/" {
        out.reserve(1 + name.len());
        out.push('/');
        out.push_str(name);
    } else {
        out.reserve(dir_path.len() + 1 + name.len());
        out.push_str(dir_path);
        out.push('/');
        out.push_str(name);
    }
}

/// Formats `/home/<user><subpath>` directly into `out`.
#[inline]
pub fn write_ext4_home_subpath_into(user: &str, sub: &str, out: &mut String) {
    out.clear();
    out.reserve(6 + user.len() + sub.len());
    out.push_str("/home/");
    out.push_str(user);
    out.push_str(sub);
}

/// Formats `ext4 read <path>: <err>` directly into `out`.
#[inline]
pub fn write_ext4_read_err_into(path: &str, err: &str, out: &mut String) {
    out.clear();
    out.reserve(12 + path.len() + err.len());
    out.push_str("ext4 read ");
    out.push_str(path);
    out.push_str(": ");
    out.push_str(err);
}

/// Formats `<path> exceeds <max_bytes> byte limit (<actual_bytes> bytes)` directly into `out`.
#[inline]
pub fn write_ext4_size_limit_err_into(
    path: &str,
    max_bytes: usize,
    actual_bytes: u64,
    out: &mut String,
) {
    out.clear();
    out.reserve(48 + path.len());
    out.push_str(path);
    out.push_str(" exceeds ");
    write_u64_dec(out, max_bytes as u64);
    out.push_str(" byte limit (");
    write_u64_dec(out, actual_bytes);
    out.push_str(" bytes)");
}

/// Formats `OpenFile::stamp()` directly into `out`.
#[inline]
pub fn write_ext4_openfile_stamp_into(
    uuid_be: u128,
    ino: u32,
    size: u64,
    age: [u32; 5],
    out: &mut String,
) {
    let [generation, changed, changed_fine, written, written_fine] = age;
    out.clear();
    out.reserve(104);
    write_u128_hex32(out, uuid_be);
    out.push(':');
    write_u64_dec(out, u64::from(ino));
    out.push(':');
    write_u64_dec(out, u64::from(generation));
    out.push(':');
    write_u64_dec(out, size);
    out.push(':');
    write_u64_dec(out, u64::from(changed));
    out.push('.');
    write_u64_dec(out, u64::from(changed_fine));
    out.push(':');
    write_u64_dec(out, u64::from(written));
    out.push('.');
    write_u64_dec(out, u64::from(written_fine));
}

/// Rebuilds an ext4 symlink expansion path directly into `out`, matching
/// `Ext4Volume::rebuild_symlink_path` byte-for-byte.
#[inline]
pub fn write_ext4_rebuilt_symlink_into(
    walked: &[&str],
    target: &str,
    rem: &[&str],
    out: &mut String,
) {
    out.clear();
    if target.starts_with('/') {
        out.push_str(target);
    } else {
        out.push('/');
        for w in walked {
            out.push_str(w);
            out.push('/');
        }
        out.push_str(target);
    }
    for part in rem {
        if !out.ends_with('/') {
            out.push('/');
        }
        out.push_str(part);
    }
}

/// Streams valid non-dot ext4 directory entries from `data` without heap allocation, calling
/// `on_entry(inode, name, file_type)` until `on_entry` returns `false` or `data` ends.
#[inline]
pub fn for_each_ext4_dir_entry<F>(data: &[u8], block_size: usize, mut on_entry: F)
where
    F: FnMut(u32, &str, u8) -> bool,
{
    let bs = block_size.max(1024);
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let entry_ino =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let rec_len = u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as usize;
        let name_len = data[pos + 6] as usize;
        let ftype = data[pos + 7];
        if rec_len < 8 || pos + rec_len > data.len() {
            let next_blk = (pos / bs + 1) * bs;
            if next_blk >= data.len() {
                break;
            }
            pos = next_blk;
            continue;
        }
        if entry_ino != 0
            && name_len > 0
            && pos + 8 + name_len <= data.len()
            && let Ok(name) = core::str::from_utf8(&data[pos + 8..pos + 8 + name_len])
            && name != "."
            && name != ".."
            && !on_entry(entry_ino, name, ftype)
        {
            return;
        }
        pos += rec_len;
    }
}

// ============================================================================
// NTFS Zero-Alloc $ATTRIBUTE_LIST Collector & Root Entry Formatter
// ============================================================================

/// Fixed-capacity stack collection of up to 32 deduplicated child MFT record IDs parsed from an
/// NTFS `$ATTRIBUTE_LIST` (`0x20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsExtraRecordIds {
    ids: [u64; 32],
    len: usize,
}

impl Default for NtfsExtraRecordIds {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NtfsExtraRecordIds {
    /// Creates an empty stack record list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ids: [0; 32],
            len: 0,
        }
    }

    /// Clears the list without releasing storage.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns `true` when no extra MFT records were found.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of collected unique extra MFT records.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Slice of collected unique extra MFT record numbers.
    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        &self.ids[..self.len]
    }

    /// Appends `mref` if it differs from `base_num`, is not already present, and capacity allows.
    #[inline]
    pub fn push_unique(&mut self, mref: u64, base_num: u64) {
        if mref == base_num || self.len >= self.ids.len() {
            return;
        }
        if !self.ids[..self.len].contains(&mref) {
            self.ids[self.len] = mref;
            self.len += 1;
        }
    }
}

/// Parses an NTFS `$ATTRIBUTE_LIST` byte buffer into `out`, matching
/// `NtfsVolume::parse_attr_list_bytes` byte-for-byte with zero heap allocations.
#[inline]
pub fn ntfs_parse_attr_list_into(
    list_bytes: &[u8],
    base_num: u64,
    target_type: u32,
    out: &mut NtfsExtraRecordIds,
) {
    let mut o = 0usize;
    while o + 26 <= list_bytes.len() {
        let ety = u32::from_le_bytes([
            list_bytes[o],
            list_bytes[o + 1],
            list_bytes[o + 2],
            list_bytes[o + 3],
        ]);
        let elen = u16::from_le_bytes([list_bytes[o + 4], list_bytes[o + 5]]) as usize;
        if elen < 26 || o + elen > list_bytes.len() {
            break;
        }
        if ety == target_type {
            let mref = u64::from_le_bytes([
                list_bytes[o + 16],
                list_bytes[o + 17],
                list_bytes[o + 18],
                list_bytes[o + 19],
                list_bytes[o + 20],
                list_bytes[o + 21],
                list_bytes[o + 22],
                list_bytes[o + 23],
            ]) & 0x0000_FFFF_FFFF_FFFF;
            out.push_unique(mref, base_num);
        }
        o += elen;
    }
}

/// Formats virtual `/ntfs` root directory entry names (`ntfs{idx}` or `ntfs{idx} ({label})`)
/// directly into `out`.
#[inline]
pub fn write_ntfs_root_entry_name_into(idx: usize, label: &str, out: &mut String) {
    out.clear();
    if label.is_empty() {
        out.reserve(16);
        out.push_str("ntfs");
        write_u64_dec(out, idx as u64);
    } else {
        out.reserve(20 + label.len());
        out.push_str("ntfs");
        write_u64_dec(out, idx as u64);
        out.push_str(" (");
        out.push_str(label);
        out.push(')');
    }
}

// ============================================================================
// xHCI Zero-Alloc Detach Slot Log & Error Formatters
// ============================================================================

/// Stack-allocated bounded list of child xHCI slot IDs detached during port teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciPortSlotList {
    slots: [u8; 32],
    len: usize,
}

impl Default for XhciPortSlotList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl XhciPortSlotList {
    /// Creates an empty slot list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [0; 32],
            len: 0,
        }
    }

    /// Appends one slot ID if capacity allows.
    #[inline]
    pub fn push(&mut self, slot: u8) {
        if self.len < self.slots.len() {
            self.slots[self.len] = slot;
            self.len += 1;
        }
    }

    /// Returns the collected slot IDs in insertion order.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.slots[..self.len]
    }
}

/// Stack-allocated log of `(slot_id, hw_stopped)` results during xHCI device detach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciSlotStopLog {
    entries: [(u8, bool); 32],
    len: usize,
}

impl Default for XhciSlotStopLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl XhciSlotStopLog {
    /// Creates an empty stop log.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [(0, false); 32],
            len: 0,
        }
    }

    /// Records the hardware disable outcome for `slot_id`.
    #[inline]
    pub fn record(&mut self, slot_id: u8, stopped: bool) {
        if self.len < self.entries.len() {
            self.entries[self.len] = (slot_id, stopped);
            self.len += 1;
        }
    }

    /// Looks up the first recorded stop status for `slot_id`.
    #[inline]
    pub fn lookup(&self, slot_id: u8) -> Option<bool> {
        for &(s, stopped) in &self.entries[..self.len] {
            if s == slot_id {
                return Some(stopped);
            }
        }
        None
    }

    /// Returns `true` if `slot_id` was confirmed stopped by hardware (`(slot_id, true)`).
    #[inline]
    pub fn was_stopped(&self, slot_id: u8) -> bool {
        self.entries[..self.len].contains(&(slot_id, true))
    }

    /// Number of recorded slot outcomes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no outcomes were recorded.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Formats `USB ADB IN error cc=<cc>` or `USB ADB OUT error cc=<cc>` directly into `out`.
#[inline]
pub fn write_xhci_adb_err_into(is_in: bool, cc: u32, out: &mut String) {
    out.clear();
    out.reserve(32);
    out.push_str(if is_in {
        "USB ADB IN error cc="
    } else {
        "USB ADB OUT error cc="
    });
    write_u64_dec(out, u64::from(cc));
}

/// Formats `invalid xHCI controller index <ctrl_idx>` directly into `out`.
#[inline]
pub fn write_xhci_ctrl_index_err_into(ctrl_idx: usize, out: &mut String) {
    out.clear();
    out.reserve(40);
    out.push_str("invalid xHCI controller index ");
    write_u64_dec(out, ctrl_idx as u64);
}

/// Formats `invalid root port <port> (max <limit>)` directly into `out`.
#[inline]
pub fn write_xhci_port_range_err_into(port: u8, limit: u8, out: &mut String) {
    out.clear();
    out.reserve(36);
    out.push_str("invalid root port ");
    write_u64_dec(out, u64::from(port));
    out.push_str(" (max ");
    write_u64_dec(out, u64::from(limit));
    out.push(')');
}

/// Formats `port <port> is bound to an active USB device; refusing raw EP0 reset` into `out`.
#[inline]
pub fn write_xhci_port_bound_err_into(port: u8, out: &mut String) {
    out.clear();
    out.reserve(72);
    out.push_str("port ");
    write_u64_dec(out, u64::from(port));
    out.push_str(" is bound to an active USB device; refusing raw EP0 reset");
}

/// Formats `port <port> xHCI setup failed at <step> (info=<detail:#x>)` into `out`.
#[inline]
pub fn write_xhci_setup_err_into(port: u8, step: &str, detail: u32, out: &mut String) {
    out.clear();
    out.reserve(48 + step.len());
    out.push_str("port ");
    write_u64_dec(out, u64::from(port));
    out.push_str(" xHCI setup failed at ");
    out.push_str(step);
    out.push_str(" (info=");
    write_u64_hex_prefixed(out, u64::from(detail));
    out.push(')');
}

/// Formats `USB control transfer failed on ctrl=<ctrl_idx> port=<port>` into `out`.
#[inline]
pub fn write_xhci_xfer_err_into(ctrl_idx: usize, port: u8, out: &mut String) {
    out.clear();
    out.reserve(56);
    out.push_str("USB control transfer failed on ctrl=");
    write_u64_dec(out, ctrl_idx as u64);
    out.push_str(" port=");
    write_u64_dec(out, u64::from(port));
}

// ============================================================================
// Intel AX200 Wi-Fi Zero-Alloc Error Formatters & RX MPDU Exact Sizing
// ============================================================================

/// Error variant for AX200 host command submission/completion formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ax200CmdErrKind {
    ExceedsSlot(usize),
    Rejected,
    TimedOut,
}

/// Formats `DMA alloc failed for AX200 TXQ <qid> <what>` directly into `out`.
#[inline]
pub fn write_ax200_txq_dma_err_into(qid: u16, what: &str, out: &mut String) {
    out.clear();
    out.reserve(36 + what.len());
    out.push_str("DMA alloc failed for AX200 TXQ ");
    write_u64_dec(out, u64::from(qid));
    out.push(' ');
    out.push_str(what);
}

/// Formats `AX200 PCI <bus:02x>:<dev:02x>.<func> <detail> <val:#x>` directly into `out`.
#[inline]
pub fn write_ax200_pci_err_into(
    bus: u8,
    dev: u8,
    func: u8,
    detail: &str,
    val: u64,
    out: &mut String,
) {
    out.clear();
    out.reserve(40 + detail.len());
    out.push_str("AX200 PCI ");
    write_u8_hex2(out, bus);
    out.push(':');
    write_u8_hex2(out, dev);
    out.push('.');
    write_u64_dec(out, u64::from(func));
    out.push(' ');
    out.push_str(detail);
    out.push(' ');
    write_u64_hex_prefixed(out, val);
}

/// Formats `AX200 firmware section count <count> exceeds <max>` directly into `out`.
#[inline]
pub fn write_ax200_fw_sections_err_into(count: usize, max: usize, out: &mut String) {
    out.clear();
    out.reserve(56);
    out.push_str("AX200 firmware section count ");
    write_u64_dec(out, count as u64);
    out.push_str(" exceeds ");
    write_u64_dec(out, max as u64);
}

/// Formats `AX200 firmware ALIVE timeout (rfh_primed=<bool> csr_int=<csr:#x>)` directly into `out`.
#[inline]
pub fn write_ax200_alive_timeout_into(rfh_primed: bool, csr_int: u32, out: &mut String) {
    out.clear();
    out.reserve(72);
    out.push_str("AX200 firmware ALIVE timeout (rfh_primed=");
    out.push_str(if rfh_primed { "true" } else { "false" });
    out.push_str(" csr_int=");
    write_u64_hex_prefixed(out, u64::from(csr_int));
    out.push(')');
}

/// Formats AX200 host command slot-overflow, firmware-rejection, or timeout errors into `out`.
#[inline]
pub fn write_ax200_cmd_err_into(kind: Ax200CmdErrKind, group: u8, opcode: u8, out: &mut String) {
    out.clear();
    out.reserve(72);
    match kind {
        Ax200CmdErrKind::ExceedsSlot(total) => {
            out.push_str("AX200 host command (");
            write_u64_hex_prefixed(out, u64::from(group));
            out.push(':');
            write_u64_hex_prefixed(out, u64::from(opcode));
            out.push_str(") exceeds slot size (");
            write_u64_dec(out, total as u64);
            out.push_str(" B)");
        }
        Ax200CmdErrKind::Rejected => {
            out.push_str("AX200 firmware rejected cmd (");
            write_u64_hex_prefixed(out, u64::from(group));
            out.push(':');
            write_u64_hex_prefixed(out, u64::from(opcode));
            out.push(')');
        }
        Ax200CmdErrKind::TimedOut => {
            out.push_str("AX200 host cmd (");
            write_u64_hex_prefixed(out, u64::from(group));
            out.push(':');
            write_u64_hex_prefixed(out, u64::from(opcode));
            out.push_str(") timed out");
        }
    }
}

/// Formats `<prefix><val>` (decimal) directly into `out`.
#[inline]
pub fn write_ax200_dec_status_err_into(prefix: &str, val: u32, out: &mut String) {
    out.clear();
    out.reserve(prefix.len() + 12);
    out.push_str(prefix);
    write_u64_dec(out, u64::from(val));
}

/// Formats `<prefix><val:#x>` (lowercase `0x`-prefixed hex) directly into `out`.
#[inline]
pub fn write_ax200_hex_status_err_into(prefix: &str, val: u32, out: &mut String) {
    out.clear();
    out.reserve(prefix.len() + 12);
    out.push_str(prefix);
    write_u64_hex_prefixed(out, u64::from(val));
}

/// Formats `AX200 ADD_STA_KEY (<key_kind>) returned truncated status payload (<len> B)` into `out`.
#[inline]
pub fn write_ax200_truncated_key_rsp_err_into(key_kind: &str, len: usize, out: &mut String) {
    out.clear();
    out.reserve(64 + key_kind.len());
    out.push_str("AX200 ADD_STA_KEY (");
    out.push_str(key_kind);
    out.push_str(") returned truncated status payload (");
    write_u64_dec(out, len as u64);
    out.push_str(" B)");
}

/// Computes the exact normalized AX200 RX MPDU byte length produced by
/// `copy_normalized_ax200_mpdu_into` so callers can preallocate once without reallocation.
#[inline]
pub const fn ax200_normalized_mpdu_len(
    raw_len: usize,
    hdr_len: usize,
    pad_pos: Option<usize>,
    strip_ccmp_iv: bool,
) -> usize {
    let skip_bytes = match (strip_ccmp_iv, pad_pos) {
        (true, Some(p)) if p == hdr_len + 8 => 10,
        (true, _) => 8,
        (false, Some(_)) => 2,
        (false, None) => 0,
    };
    raw_len.saturating_sub(skip_bytes)
}

// ============================================================================
// storage_bridge Zero-Alloc GuestFolder & Service Image Path Builders
// ============================================================================

/// Builds `<base_path>/<child_name>` directly into `out` in one reservation (avoiding intermediate
/// `/child` `String` allocation).
#[inline]
pub fn build_guest_folder_child_payload_into(base_path: &str, child_name: &str, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(base_path.len() + 1 + child_name.len());
    out.extend_from_slice(base_path.as_bytes());
    out.push(b'/');
    out.extend_from_slice(child_name.as_bytes());
}

/// Builds `<base_path>/<child_name><dst>` directly into `out` in one reservation and returns the
/// byte length of the source path (`base_path.len() + 1 + child_name.len()`).
#[inline]
pub fn build_guest_folder_rename_payload_into(
    base_path: &str,
    child_name: &str,
    dst: &str,
    out: &mut Vec<u8>,
) -> usize {
    let src_len = base_path.len() + 1 + child_name.len();
    out.clear();
    out.reserve(src_len + dst.len());
    out.extend_from_slice(base_path.as_bytes());
    out.push(b'/');
    out.extend_from_slice(child_name.as_bytes());
    out.extend_from_slice(dst.as_bytes());
    src_len
}

/// Formats `/<vol>/cranos/images/<image>.img` directly into `out`.
#[inline]
pub fn format_storage_service_image_path_into(vol: &str, image: &str, out: &mut String) {
    out.clear();
    out.reserve(20 + vol.len() + image.len());
    out.push('/');
    out.push_str(vol);
    out.push_str("/cranos/images/");
    out.push_str(image);
    out.push_str(".img");
}

// ============================================================================
// Intel HDA Zero-Alloc Stack Connection List, Widget Path & Pin Candidates
// ============================================================================

/// Stack-allocated Intel HDA widget connection list expanded from raw codec verb responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdaConnList {
    nodes: [u8; 256],
    len: u16,
}

impl Default for HdaConnList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HdaConnList {
    /// Creates an empty connection list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            nodes: [0; 256],
            len: 0,
        }
    }

    /// Expands raw HDA connection-list entries (short 7-bit or long 15-bit form, including MSB
    /// range runs) directly into a stack buffer matching `expand_hda_conn_list_into` byte-for-byte.
    #[inline]
    pub fn expand(raw_nodes: &[u16], long_form: bool) -> Self {
        let mut out = Self::new();
        let range_bit: u16 = if long_form { 0x8000 } else { 0x80 };
        let mask: u16 = if long_form { 0x7FFF } else { 0x7F };
        for &entry in raw_nodes {
            let node = (entry & mask) as u8;
            if (entry & range_bit) != 0 && out.len > 0 && node > out.nodes[usize::from(out.len) - 1]
            {
                let prev = out.nodes[usize::from(out.len) - 1];
                for n in (prev + 1)..=node {
                    if usize::from(out.len) >= out.nodes.len() {
                        return out;
                    }
                    out.nodes[usize::from(out.len)] = n;
                    out.len += 1;
                }
            } else if node != 0 {
                if usize::from(out.len) >= out.nodes.len() {
                    return out;
                }
                out.nodes[usize::from(out.len)] = node;
                out.len += 1;
            }
        }
        out
    }

    /// Returns the expanded connection-list NIDs.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.nodes[..usize::from(self.len)]
    }

    /// Number of expanded connection entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Stack-allocated Intel HDA codec routing path (`<= 8` hops, replacing recursive `Vec::insert(0)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdaWidgetPath {
    hops: [(u8, u8); 8],
    len: u8,
}

impl Default for HdaWidgetPath {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl HdaWidgetPath {
    /// Creates an empty widget path.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            hops: [(0, 0); 8],
            len: 0,
        }
    }

    /// Creates a single-hop widget path `[(nid, conn_idx)]`.
    #[inline]
    pub const fn single(nid: u8, conn_idx: u8) -> Self {
        let mut hops = [(0, 0); 8];
        hops[0] = (nid, conn_idx);
        Self { hops, len: 1 }
    }

    /// Prepends `(nid, conn_idx)` to the front of the path without heap allocation.
    /// Returns `false` if already at maximum depth (8 hops).
    #[inline]
    pub fn push_front(&mut self, nid: u8, conn_idx: u8) -> bool {
        let cur = usize::from(self.len);
        if cur >= self.hops.len() {
            return false;
        }
        let mut i = cur;
        while i > 0 {
            self.hops[i] = self.hops[i - 1];
            i -= 1;
        }
        self.hops[0] = (nid, conn_idx);
        self.len += 1;
        true
    }

    /// Returns the hops from root widget to leaf converter/pin.
    #[inline]
    pub fn as_slice(&self) -> &[(u8, u8)] {
        &self.hops[..usize::from(self.len)]
    }

    /// Number of hops in the path.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Stack-allocated prioritized output pin list for Intel HDA codec initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdaPinCandidates {
    items: [(u8, u8, u32); 32],
    len: usize,
}

impl Default for HdaPinCandidates {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HdaPinCandidates {
    /// Creates an empty pin candidate list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [(0, 0, 0); 32],
            len: 0,
        }
    }

    /// Records `(priority, pin_nid, pincap)` if capacity allows.
    #[inline]
    pub fn push(&mut self, prio: u8, nid: u8, pincap: u32) {
        if self.len < self.items.len() {
            self.items[self.len] = (prio, nid, pincap);
            self.len += 1;
        }
    }

    /// Stably sorts recorded candidates by ascending priority byte without allocating.
    #[inline]
    pub fn sort_by_priority(&mut self) {
        // Insertion sort is stable, O(n) on small n <= 32, and strictly zero-allocation.
        for i in 1..self.len {
            let key = self.items[i];
            let mut j = i;
            while j > 0 && self.items[j - 1].0 > key.0 {
                self.items[j] = self.items[j - 1];
                j -= 1;
            }
            self.items[j] = key;
        }
    }

    /// Slice of recorded pin candidates.
    #[inline]
    pub fn as_slice(&self) -> &[(u8, u8, u32)] {
        &self.items[..self.len]
    }
}
