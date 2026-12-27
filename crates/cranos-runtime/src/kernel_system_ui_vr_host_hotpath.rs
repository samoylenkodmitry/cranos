#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers shared by CranOS 60 Hz System UI
//! (`system_ui.rs`) and 120 Hz CranVR host (`vr_host.rs`).
//!
//! Every `append_*_into` function strictly appends to `out` without clearing it, making every
//! helper composable inside larger buffers and JSON payloads.

use alloc::string::String;
use core::fmt::Write as _;

use crate::openai_sse::push_u64_dec;

// ============================================================================
// Stack-First Formatting & Numeric Scratch Primitives
// ============================================================================

/// Fixed-capacity stack buffer that formats arbitrary text with zero heap allocations up to
/// `N` bytes, spilling cleanly to an owned `String` only if exceeded.
pub struct StackOrSpillWriter<const N: usize> {
    stack: [u8; N],
    len: usize,
    spill: Option<String>,
}

impl<const N: usize> StackOrSpillWriter<N> {
    /// Creates an empty stack-first writer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            stack: [0u8; N],
            len: 0,
            spill: None,
        }
    }

    /// Appends `s` directly onto the stack buffer while `len + s.len() <= N`, spilling once if
    /// needed so no bytes are ever truncated.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        if let Some(ref mut spill) = self.spill {
            spill.push_str(s);
            return;
        }
        let bytes = s.as_bytes();
        if self.len + bytes.len() <= N {
            self.stack[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
        } else {
            let mut owned = String::with_capacity(self.len + bytes.len() + 32);
            if let Ok(head) = core::str::from_utf8(&self.stack[..self.len]) {
                owned.push_str(head);
            }
            owned.push_str(s);
            self.spill = Some(owned);
        }
    }

    /// Borrows the accumulated valid UTF-8 text without allocating when within stack capacity.
    #[inline]
    pub fn as_str(&self) -> &str {
        if let Some(ref spill) = self.spill {
            return spill.as_str();
        }
        core::str::from_utf8(&self.stack[..self.len]).unwrap_or("")
    }
}

impl<const N: usize> Default for StackOrSpillWriter<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> core::fmt::Write for StackOrSpillWriter<N> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

/// Formats `prefix + Display(err)` into a stack buffer of `N` bytes (spilling only if exceeded)
/// and passes `&str` to `f` with zero heap allocations on normal error lengths.
#[inline]
pub fn with_display_prefixed<const N: usize, D: core::fmt::Display, R>(
    prefix: &str,
    err: &D,
    f: impl FnOnce(&str) -> R,
) -> R {
    let mut w = StackOrSpillWriter::<N>::new();
    w.push_str(prefix);
    let _ = core::write!(w, "{err}");
    f(w.as_str())
}

/// Formats `left + suffix` into a stack buffer of `N` bytes (spilling only if exceeded) and passes
/// `&str` to `f` with zero heap allocations on normal lengths.
#[inline]
pub fn with_joined_pair_str<const N: usize, R>(
    left: &str,
    suffix: &str,
    f: impl FnOnce(&str) -> R,
) -> R {
    let mut w = StackOrSpillWriter::<N>::new();
    w.push_str(left);
    w.push_str(suffix);
    f(w.as_str())
}

/// Formats `prefix + Debug(err) + suffix` into an exact-capacity `String` without `format!`.
pub fn format_debug_wrapped(prefix: &str, err: &impl core::fmt::Debug, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 32 + suffix.len());
    out.push_str(prefix);
    let _ = core::write!(out, "{err:?}");
    out.push_str(suffix);
    out
}

/// Formats `val` (`u8`) as ASCII decimal into `buf` with zero heap allocations.
#[inline]
pub fn u8_dec_stack(val: u8, buf: &mut [u8; 4]) -> &str {
    let mut n = val;
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10);
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

/// Appends decimal `val` (`i64`) onto `out` without clearing `out`.
#[inline]
pub fn append_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
    }
    push_u64_dec(out, val.unsigned_abs());
}

/// Appends two lowercase hex digits for `byte` onto `out` without clearing `out`.
#[inline]
pub fn append_hex_u8_lower(out: &mut String, byte: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let pair = [HEX[(byte >> 4) as usize], HEX[(byte & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&pair) {
        out.push_str(s);
    }
}

/// Appends lowercase colon-separated MAC `aa:bb:cc:dd:ee:ff` onto `out` without clearing `out`.
pub fn append_mac_lower_into(out: &mut String, mac: [u8; 6]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 17];
    for (i, &b) in mac.iter().enumerate() {
        let base = i * 3;
        buf[base] = HEX[(b >> 4) as usize];
        buf[base + 1] = HEX[(b & 0x0F) as usize];
        if i < 5 {
            buf[base + 2] = b':';
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Appends `"{mib} MB"` below 10 GiB or rounded `"{gb} GB"` at or above 10 GiB without clearing
/// `out`.
pub fn append_gigabytes_into(out: &mut String, mib: u64) {
    if mib < 10 * 1024 {
        push_u64_dec(out, mib);
        out.push_str(" MB");
    } else {
        push_u64_dec(out, mib.saturating_add(512) / 1024);
        out.push_str(" GB");
    }
}

/// Appends `"{val}{suffix}"` onto `out` without clearing `out`.
#[inline]
pub fn append_u64_suffix_into(out: &mut String, val: u64, suffix: &str) {
    push_u64_dec(out, val);
    out.push_str(suffix);
}

// ============================================================================
// System UI (`system_ui.rs`) Appenders & Formatters
// ============================================================================

/// Appends `"After {minutes} minutes"` onto `out` without clearing `out`.
#[inline]
pub fn append_after_minutes_into(out: &mut String, minutes: u64) {
    out.push_str("After ");
    push_u64_dec(out, minutes);
    out.push_str(" minutes");
}

/// Formats `"file:stop:{instance}:{grant}"` directly into a 64-byte stack buffer with zero
/// heap allocations.
#[inline]
pub fn format_file_stop_tag_stack(instance: u64, grant: u64, buf: &mut [u8; 64]) -> &str {
    const PREFIX: &[u8] = b"file:stop:";
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    let mut pos = PREFIX.len();
    pos += write_u64_bytes(instance, &mut buf[pos..]);
    buf[pos] = b':';
    pos += 1;
    pos += write_u64_bytes(grant, &mut buf[pos..]);
    core::str::from_utf8(&buf[..pos]).unwrap_or("")
}

fn write_u64_bytes(mut n: u64, dst: &mut [u8]) -> usize {
    let mut tmp = [0u8; 20];
    let mut idx = tmp.len();
    loop {
        idx -= 1;
        tmp[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let len = tmp.len() - idx;
    dst[..len].copy_from_slice(&tmp[idx..]);
    len
}

/// Appends `"{program} {right}. {path}"` onto `out` without clearing `out`.
pub fn append_open_file_detail_into(out: &mut String, program: &str, right: &str, path: &str) {
    out.reserve(program.len() + 3 + right.len() + path.len());
    out.push_str(program);
    out.push(' ');
    out.push_str(right);
    out.push_str(". ");
    out.push_str(path);
}

/// Appends `"Disk {disk_idx + 1}, partition {part_num}"` (or lowercase `"disk ..."`) onto `out`.
pub fn append_disk_partition_into(
    out: &mut String,
    capitalized: bool,
    disk_idx: usize,
    part_num: usize,
) {
    out.push_str(if capitalized { "Disk " } else { "disk " });
    push_u64_dec(out, (disk_idx + 1) as u64);
    out.push_str(", partition ");
    push_u64_dec(out, part_num as u64);
}

/// Appends `"{gigabytes}, disk {disk + 1}, partition {part}[, {fs}]"` onto `out` in one pass.
pub fn append_partition_detail_into(
    out: &mut String,
    mib: u64,
    disk: usize,
    part: usize,
    esp: bool,
    fs: &str,
) {
    out.reserve(48 + fs.len());
    append_gigabytes_into(out, mib);
    out.push_str(", ");
    append_disk_partition_into(out, false, disk, part);
    if !esp {
        out.push_str(", ");
        out.push_str(fs);
    }
}

/// Appends `"nvme{disk_idx} namespace {nsid}"` onto `out` without clearing `out`.
pub fn append_nvme_namespace_into(out: &mut String, disk_idx: usize, nsid: u32) {
    out.push_str("nvme");
    push_u64_dec(out, disk_idx as u64);
    out.push_str(" namespace ");
    push_u64_dec(out, u64::from(nsid));
}

/// Appends `"{model}, {sector_size} byte sectors, PCI {bus:02x}:{slot:02x}.{function}"` onto
/// `out` without clearing `out`.
pub fn append_nvme_facts_into(
    out: &mut String,
    model_trimmed: &str,
    sector_size: usize,
    bus: u8,
    slot: u8,
    function: u8,
) {
    out.reserve(model_trimmed.len() + 44);
    out.push_str(model_trimmed);
    out.push_str(", ");
    push_u64_dec(out, sector_size as u64);
    out.push_str(" byte sectors, PCI ");
    append_hex_u8_lower(out, bus);
    out.push(':');
    append_hex_u8_lower(out, slot);
    out.push('.');
    push_u64_dec(out, u64::from(function));
}

/// Appends `"{memory}, {cores}, {home_name}"` onto `out` without intermediate `String` allocs.
pub fn append_container_summary_detail_into(
    out: &mut String,
    memory_mib: u32,
    vcpus: u32,
    home_name: &str,
) {
    out.reserve(48 + home_name.len());
    if memory_mib == 0 {
        out.push_str("Automatic memory");
    } else {
        append_gigabytes_into(out, u64::from(memory_mib));
    }
    out.push_str(", ");
    match vcpus {
        0 => out.push_str("automatic cores"),
        1 => out.push_str("1 core"),
        n => append_u64_suffix_into(out, u64::from(n), " cores"),
    }
    out.push_str(", ");
    out.push_str(home_name);
}

/// Appends `"/{vol}/cranos/homes/{program}"` onto `out` without clearing `out`.
pub fn append_home_dir_path_into(out: &mut String, vol: &str, program: &str) {
    out.reserve(15 + vol.len() + program.len());
    out.push('/');
    out.push_str(vol);
    out.push_str("/cranos/homes/");
    out.push_str(program);
}

/// Appends `"Saved on {numbered_vol} ({fs_tag})"` onto `out` without clearing `out`.
pub fn append_saved_home_label_into(out: &mut String, numbered_vol: &str, fs_tag: &str) {
    out.reserve(12 + numbered_vol.len() + fs_tag.len());
    out.push_str("Saved on ");
    out.push_str(numbered_vol);
    out.push_str(" (");
    out.push_str(fs_tag);
    out.push(')');
}

/// Appends `"Saved as {place}[ (read-only)]"` onto `out` without clearing `out`.
pub fn append_saved_as_label_into(out: &mut String, place: &str, read_only: bool) {
    out.reserve(24 + place.len());
    out.push_str("Saved as ");
    out.push_str(place);
    if read_only {
        out.push_str(" (read-only)");
    }
}

/// Appends `"{short_name} ({gigabytes}, {kind})"` onto `out` without clearing `out`.
pub fn append_volume_choice_label_into(
    out: &mut String,
    short_name: &str,
    size_mib: u64,
    kind: &str,
) {
    out.reserve(short_name.len() + 20 + kind.len());
    out.push_str(short_name);
    out.push_str(" (");
    append_gigabytes_into(out, size_mib);
    out.push_str(", ");
    out.push_str(kind);
    out.push(')');
}

/// Appends `"output {out_peak_pct} %, input {mic_peak_pct} %"` onto `out` without clearing.
pub fn append_audio_peak_level_into(out: &mut String, out_peak_pct: u8, mic_peak_pct: u8) {
    out.push_str("output ");
    push_u64_dec(out, u64::from(out_peak_pct));
    out.push_str(" %, input ");
    push_u64_dec(out, u64::from(mic_peak_pct));
    out.push_str(" %");
}

/// Appends `"{packets} packets, {buffered_bytes} bytes"` onto `out` without clearing.
pub fn append_audio_input_buffer_into(out: &mut String, packets: u64, buffered_bytes: usize) {
    push_u64_dec(out, packets);
    out.push_str(" packets, ");
    push_u64_dec(out, buffered_bytes as u64);
    out.push_str(" bytes");
}

/// Appends `"{kind} ({name})"` onto `out` with the first ASCII letter uppercased, without clearing.
pub fn append_iface_title_into(out: &mut String, kind: &str, name: &str) {
    out.reserve(kind.len() + name.len() + 3);
    if let Some((&first, rest)) = kind.as_bytes().split_first() {
        out.push(first.to_ascii_uppercase() as char);
        if let Ok(tail) = core::str::from_utf8(rest) {
            out.push_str(tail);
        }
    }
    out.push_str(" (");
    out.push_str(name);
    out.push(')');
}

/// Appends `"Address {ip}, router {gw}, {speed_mbps} Mbit/s, {driver}, MAC {mac}"` onto `out`.
pub fn append_iface_detail_into(
    out: &mut String,
    ip: &str,
    gw: &str,
    speed_mbps: u32,
    driver: &str,
    mac: &str,
) {
    out.reserve(ip.len() + gw.len() + driver.len() + mac.len() + 44);
    out.push_str("Address ");
    out.push_str(ip);
    out.push_str(", router ");
    out.push_str(gw);
    out.push_str(", ");
    push_u64_dec(out, u64::from(speed_mbps));
    out.push_str(" Mbit/s, ");
    out.push_str(driver);
    out.push_str(", MAC ");
    out.push_str(mac);
}

/// Appends `"Channel {channel}, {freq_mhz} MHz, {rssi_dbm} dBm, {security}"` onto `out`.
pub fn append_wifi_connected_detail_into(
    out: &mut String,
    channel: u8,
    freq_mhz: u16,
    rssi_dbm: i8,
    security: &str,
) {
    out.reserve(38 + security.len());
    out.push_str("Channel ");
    push_u64_dec(out, u64::from(channel));
    out.push_str(", ");
    push_u64_dec(out, u64::from(freq_mhz));
    out.push_str(" MHz, ");
    append_i64_dec(out, i64::from(rssi_dbm));
    out.push_str(" dBm, ");
    out.push_str(security);
}

/// Appends `"Channel {channel}, {2.4|5 GHz}, {rssi_dbm} dBm, {security}"` onto `out`.
pub fn append_wifi_scan_detail_into(
    out: &mut String,
    channel: u8,
    freq_mhz: u16,
    rssi_dbm: i8,
    security: &str,
) {
    let band = if freq_mhz >= 5000 { "5 GHz" } else { "2.4 GHz" };
    out.reserve(36 + security.len());
    out.push_str("Channel ");
    push_u64_dec(out, u64::from(channel));
    out.push_str(", ");
    out.push_str(band);
    out.push_str(", ");
    append_i64_dec(out, i64::from(rssi_dbm));
    out.push_str(" dBm, ");
    out.push_str(security);
}

/// Borrowed telemetry view passed to [`append_wifi_counters_line_into`].
#[derive(Clone, Copy, Debug)]
pub struct WifiCountersView<'a> {
    /// Six-byte MAC address.
    pub mac: [u8; 6],
    /// Loaded firmware version string.
    pub fw_version: &'a str,
    /// Transmitted packets count.
    pub tx_packets: u64,
    /// Received packets count.
    pub rx_packets: u64,
    /// Transmit error count.
    pub tx_errors: u64,
    /// CCMP decryption error count.
    pub rx_ccmp_errors: u64,
    /// Replay drop count.
    pub rx_replays: u64,
}

/// Appends the full Wi-Fi MAC & packet telemetry line onto `out` in one allocation-free pass.
pub fn append_wifi_counters_line_into(out: &mut String, v: &WifiCountersView<'_>) {
    out.reserve(108 + v.fw_version.len());
    out.push_str("MAC ");
    append_mac_lower_into(out, v.mac);
    out.push_str(", firmware ");
    out.push_str(v.fw_version);
    out.push_str(", sent ");
    push_u64_dec(out, v.tx_packets);
    out.push_str(", received ");
    push_u64_dec(out, v.rx_packets);
    out.push_str(", errors ");
    push_u64_dec(out, v.tx_errors);
    out.push_str(", CCMP errors ");
    push_u64_dec(out, v.rx_ccmp_errors);
    out.push_str(", replays ");
    push_u64_dec(out, v.rx_replays);
}

/// Appends `"{width} x {height}"` onto `out` without clearing `out`.
#[inline]
pub fn append_screen_dims_into(out: &mut String, width: u32, height: u32) {
    push_u64_dec(out, u64::from(width));
    out.push_str(" x ");
    push_u64_dec(out, u64::from(height));
}

/// Appends `"{brand}, {logical} threads on {physical} cores, {simd_label}"` onto `out`.
pub fn append_cpu_triage_into(
    out: &mut String,
    brand: &str,
    logical_cores: usize,
    physical_cores: usize,
    simd_label: &str,
) {
    out.reserve(brand.len() + simd_label.len() + 36);
    out.push_str(brand);
    out.push_str(", ");
    push_u64_dec(out, logical_cores as u64);
    out.push_str(" threads on ");
    push_u64_dec(out, physical_cores as u64);
    out.push_str(" cores, ");
    out.push_str(simd_label);
}

/// Appends `"{ram_mib} MiB[, pages of 1 GiB], {arena_mib} MiB for models"` onto `out`.
pub fn append_mem_triage_into(
    out: &mut String,
    ram_mib: usize,
    huge_pages_1g: bool,
    arena_mib: usize,
) {
    out.reserve(56);
    push_u64_dec(out, ram_mib as u64);
    out.push_str(" MiB");
    if huge_pages_1g {
        out.push_str(", pages of 1 GiB");
    }
    out.push_str(", ");
    push_u64_dec(out, arena_mib as u64);
    out.push_str(" MiB for models");
}

// ============================================================================
// CranVR Host (`vr_host.rs`) Appenders & Formatters
// ============================================================================

/// Writes the pairing approval toast into `w` (`StackOrSpillWriter<192>`).
pub fn write_vr_pair_toast_into<const N: usize>(
    w: &mut StackOrSpillWriter<N>,
    client_name: &str,
    code_str: &str,
) {
    w.push_str("CranVR pair '");
    w.push_str(client_name);
    w.push_str("' code: ");
    w.push_str(code_str);
    w.push_str(" (POST /vr/pair/approve)");
}

/// Formats `"Approved '{name}' (code {code_str})"` into a pre-sized `String`.
#[inline]
pub fn format_vr_approved_notice(name: &str, code_str: &str) -> String {
    let mut out = String::with_capacity(18 + name.len() + code_str.len());
    out.push_str("Approved '");
    out.push_str(name);
    out.push_str("' (code ");
    out.push_str(code_str);
    out.push(')');
    out
}

/// Appends `"All {max_slots} lifted VR window slots are in use. Drop one first."` onto `out`.
pub fn append_vr_lifted_slots_full_into(out: &mut String, max_slots: usize) {
    out.push_str("All ");
    push_u64_dec(out, max_slots as u64);
    out.push_str(" lifted VR window slots are in use. Drop one first.");
}

/// Appends `"Floor height set to {cm / 100.0:.2} m."` using exact integer arithmetic without
/// floating-point formatting overhead.
pub fn append_vr_floor_height_cm_notice_into(out: &mut String, cm: i16) {
    out.push_str("Floor height set to ");
    if cm < 0 {
        out.push('-');
    }
    let abs_cm = i32::from(cm).unsigned_abs();
    push_u64_dec(out, u64::from(abs_cm / 100));
    out.push('.');
    let frac = (abs_cm % 100) as u8;
    out.push((b'0' + frac / 10) as char);
    out.push((b'0' + frac % 10) as char);
    out.push_str(" m.");
}

/// Formats `"Recommended settings ready: {reaction_summary} | {clarity_summary}"` in one
/// allocation.
#[inline]
pub fn format_vr_recommend_ready(reaction_summary: &str, clarity_summary: &str) -> String {
    let mut out = String::with_capacity(31 + reaction_summary.len() + clarity_summary.len());
    out.push_str("Recommended settings ready: ");
    out.push_str(reaction_summary);
    out.push_str(" | ");
    out.push_str(clarity_summary);
    out
}

/// Appends `"unsupported eye size {w}x{h} (NVENC requires even 64..=2048 x 64..=4096)"` onto `out`.
pub fn append_vr_unsupported_eye_size_into(out: &mut String, width: u32, height: u32) {
    out.reserve(80);
    out.push_str("unsupported eye size ");
    push_u64_dec(out, u64::from(width));
    out.push('x');
    push_u64_dec(out, u64::from(height));
    out.push_str(" (NVENC requires even 64..=2048 x 64..=4096)");
}
