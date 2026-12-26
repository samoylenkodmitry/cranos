//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) zero-allocation hot-path
//! helpers shared between `cranos-kernel` and host integration tests across ten subsystems:
//! 1. HDA audio stream inline headset batching, packet validation, and timestamping (`hda/stream.rs`)
//! 2. Static store-key ESP paths and read-result mapping (`store_key.rs`)
//! 3. GPU fault-recovery selftest JSON streaming (`gpu_fault_recovery.rs`)
//! 4. DesignWare I2C-HID SSDT matching, command-word encoding, report framing, and touchpad action
//!    planning (`i2c_hid.rs`)
//! 5. PCI class names, CF8 config address calculation, bus-master disable, and cap-list stepping
//!    (`pci.rs`)
//! 6. Desktop built-in window snap/inset/movability geometry helpers (`desktop_apps.rs`)
//! 7. Boot-trace `[BOOT_US]` streaming, loader-timing acceptance, and input latency math
//!    (`boot_trace.rs`)
//! 8. Startup summary text streaming (`startup.rs`)
//! 9. Render benchmark single-buffer JSON and log-line streaming (`render_bench.rs`)
//! 10. Crash-safe `CRNS0001` single-buffer binary codec, zero-alloc validator, and status JSON
//!     streaming (`persist.rs`)

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use cranos_boot_info::timing::elapsed_us;

use crate::audio::PACKET_BYTES;
use crate::block_volume::crc32_ieee;
use crate::lock::File;
use crate::store_keys::Name;
use crate::touchpad::Pointer;

#[inline]
fn push_u64_decimal(out: &mut String, mut val: u64) {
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
fn push_hex_u32_0x(out: &mut String, val: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 10];
    buf[0] = b'0';
    buf[1] = b'x';
    for shift in 0..8 {
        let nibble = ((val >> (28 - shift * 4)) & 0xF) as usize;
        buf[2 + shift] = HEX[nibble];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_bool_json(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

// ---------------------------------------------------------------------------
// 1. HDA audio stream batching & validation (`hda/stream.rs`)
// ---------------------------------------------------------------------------

/// Inline stack capacity (4 packets = 20 ms at 48 kHz) before spilling headset packets to heap.
pub const HEADSET_INLINE_CAP: usize = 4;

/// Bounded-stack headset PCM packet batch that avoids heap allocation during steady-state
/// CranVR audio streaming (`<= HEADSET_INLINE_CAP` packets per poll).
pub struct HeadsetPacketBatch {
    inline: [(usize, [u8; PACKET_BYTES]); HEADSET_INLINE_CAP],
    inline_len: usize,
    overflow: Vec<(usize, [u8; PACKET_BYTES])>,
}

impl HeadsetPacketBatch {
    /// Drains all currently queued headset packets produced by `next_packet` into an inline stack
    /// batch (falling back to heap only past [`HEADSET_INLINE_CAP`]).
    pub fn drain_from(mut next_packet: impl FnMut(&mut [u8; PACKET_BYTES]) -> usize) -> Self {
        let mut inline = [(0usize, [0u8; PACKET_BYTES]); HEADSET_INLINE_CAP];
        let mut inline_len = 0usize;
        while inline_len < HEADSET_INLINE_CAP {
            let len = next_packet(&mut inline[inline_len].1);
            if len == 0 {
                return Self {
                    inline,
                    inline_len,
                    overflow: Vec::new(),
                };
            }
            inline[inline_len].0 = len;
            inline_len += 1;
        }
        let mut overflow = Vec::new();
        let mut extra = [0u8; PACKET_BYTES];
        loop {
            let len = next_packet(&mut extra);
            if len == 0 {
                break;
            }
            overflow.push((len, extra));
        }
        Self {
            inline,
            inline_len,
            overflow,
        }
    }

    /// Returns the total number of queued headset packets.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    /// Returns `true` when zero headset packets were drained.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    /// Invokes `emit(pcm_slice, timestamp_ns)` in chronological order for every packet in the batch.
    pub fn flush_with(&self, now_ns: u64, packet_ns: u64, mut emit: impl FnMut(&[u8], u64)) {
        let count = self.len();
        if count == 0 {
            return;
        }
        let start_ns = now_ns.saturating_sub((count.saturating_sub(1) as u64) * packet_ns);
        for (idx, (len, packet)) in self.inline[..self.inline_len].iter().enumerate() {
            let ts = start_ns + (idx as u64) * packet_ns;
            emit(&packet[..(*len).min(PACKET_BYTES)], ts);
        }
        for (off, (len, packet)) in self.overflow.iter().enumerate() {
            let idx = self.inline_len + off;
            let ts = start_ns + (idx as u64) * packet_ns;
            emit(&packet[..(*len).min(PACKET_BYTES)], ts);
        }
    }
}

/// Validates guest hypercall audio packet byte length against packet cap and frame alignment.
#[inline]
pub const fn validate_guest_audio_len(len: usize, packet_bytes: usize, frame_bytes: usize) -> bool {
    frame_bytes != 0 && len != 0 && len <= packet_bytes && len.is_multiple_of(frame_bytes)
}

/// Computes the presentation timestamp of packet `idx` inside a chronological batch of `count`
/// packets ending at `now_ns`.
#[inline]
pub const fn headset_packet_timestamp_ns(
    now_ns: u64,
    packet_ns: u64,
    count: usize,
    idx: usize,
) -> u64 {
    let start_ns = now_ns.saturating_sub((count.saturating_sub(1) as u64) * packet_ns);
    start_ns + (idx as u64) * packet_ns
}

// ---------------------------------------------------------------------------
// 2. Store key static ESP paths & file mapping (`store_key.rs`)
// ---------------------------------------------------------------------------

/// ESP directory storing sealed memory keys and lock metadata.
pub const STORE_KEY_FOLDER: &str = "/esp/EFI/cranos";

/// Full ESP path of the firmware board-key retirement marker (`BOARDKEY.OLD`).
pub const STORE_KEY_RETIRE_PATH: &str = "/esp/EFI/cranos/BOARDKEY.OLD";

/// Returns the static full ESP path for a store-key [`Name`] without allocating.
#[inline]
pub const fn store_key_path(name: Name) -> &'static str {
    match name {
        Name::StoreKey => "/esp/EFI/cranos/STORE.KEY",
        Name::StoreCopy => "/esp/EFI/cranos/STORE.BAK",
        Name::LockKey => "/esp/EFI/cranos/LOCK.KEY",
        Name::LockCopy => "/esp/EFI/cranos/LOCK.BAK",
    }
}

/// Maps a FAT32 read result into a [`File`] classification for [`crate::store_keys::Keys`].
#[inline]
pub fn map_store_key_read<'a>(
    read: &'a Result<Vec<u8>, &'static str>,
    not_found_err: &str,
) -> File<'a> {
    match read {
        Ok(bytes) => File::Content(bytes),
        Err(err) if *err == not_found_err => File::Missing,
        Err(_) => File::Unreadable,
    }
}

/// Computes saturating elapsed milliseconds between two monotonic nanosecond timestamps.
#[inline]
pub const fn store_key_elapsed_ms(since_ns: u64, now_ns: u64) -> u64 {
    now_ns.saturating_sub(since_ns) / 1_000_000
}

// ---------------------------------------------------------------------------
// 3. GPU fault recovery selftest JSON streaming (`gpu_fault_recovery.rs`)
// ---------------------------------------------------------------------------

/// Counters emitted by the kernel GPU fault-recovery self-test endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFaultSelftestMetrics {
    pub checks_passed: u32,
    pub siblings_preserved: u32,
    pub faults_contained: u64,
    pub quarantined_clients: usize,
    pub watchdog_timeouts: u64,
    pub reclaimed_phys_bytes: u64,
    pub reclaimed_pdbs: u64,
}

/// Streams a passing GPU fault-recovery selftest JSON response directly into `out`.
pub fn write_gpu_fault_selftest_ok_json_into(m: GpuFaultSelftestMetrics, out: &mut String) {
    out.clear();
    out.reserve(256);
    out.push_str(r#"{"ok":true,"checks_passed":"#);
    push_u64_decimal(out, u64::from(m.checks_passed));
    out.push_str(r#","siblings_preserved":"#);
    push_u64_decimal(out, u64::from(m.siblings_preserved));
    out.push_str(r#","faults_contained":"#);
    push_u64_decimal(out, m.faults_contained);
    out.push_str(r#","quarantined_clients":"#);
    push_u64_decimal(out, m.quarantined_clients as u64);
    out.push_str(r#","watchdog_timeouts":"#);
    push_u64_decimal(out, m.watchdog_timeouts);
    out.push_str(r#","reclaimed_phys_bytes":"#);
    push_u64_decimal(out, m.reclaimed_phys_bytes);
    out.push_str(r#","reclaimed_pdbs":"#);
    push_u64_decimal(out, m.reclaimed_pdbs);
    out.push_str(",\"leaked_vases\":0,\"leaked_leases\":0,\"leaked_pdbs\":0}\n");
}

/// Streams a failing GPU fault-recovery selftest JSON response directly into `out`.
pub fn write_gpu_fault_selftest_err_json_into(err: &str, out: &mut String) {
    out.clear();
    out.reserve(32 + err.len());
    out.push_str("{\"ok\":false,\"error\":\"");
    out.push_str(err);
    out.push_str("\"}\n");
}

// ---------------------------------------------------------------------------
// 4. I2C-HID touchpad SSDT matcher, DW I2C word & pointer emit (`i2c_hid.rs`)
// ---------------------------------------------------------------------------

#[inline]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    let Some((&first, rest)) = needle.split_first() else {
        return true;
    };
    if needle.len() > haystack.len() {
        return false;
    }
    let max_start = haystack.len() - needle.len();
    let mut pos = 0usize;
    while pos <= max_start {
        if let Some(rel) = haystack[pos..=max_start].iter().position(|&b| b == first) {
            let start = pos + rel;
            if &haystack[start + 1..start + needle.len()] == rest {
                return true;
            }
            pos = start + 1;
        } else {
            return false;
        }
    }
    false
}

/// Returns `true` when an ACPI SSDT table contains the complete Synaptics `SYNA1202` /
/// `AMDI0010` DesignWare I2C-HID firmware resource match.
pub fn ssdt_matches_synaptics_i2c_hid(table: &[u8]) -> bool {
    contains_subslice(table, b"I2CD\x08_HID\x0dAMDI0010\0\x08_UID\x0a\x03")
        && contains_subslice(table, b"\x86\x09\x00\x01\x00\x50\xdc\xfe\x00\x10\x00\x00")
        && contains_subslice(table, b"\x86\x09\x00\x01\x00\x15\xd8\xfe\x00\x04\x00\x00")
        && contains_subslice(table, b"SYNA1202\0\x08_CID\x0dPNP0C50\0")
        && contains_subslice(
            table,
            b"\xa0\x86\x01\x00\x2c\x00\\_SB.I2CD\0\x8c\x20\0\x01\x00\x01\x00\x12",
        )
        && contains_subslice(table, b"\x10\x00\\_SB.GPIO\0")
        && contains_subslice(table, b"\x70\x0a\x20HID2")
}

/// Encodes one DesignWare I2C `IC_DATA_CMD` FIFO word with write/read, repeated-start, and stop
/// control bits.
#[inline]
pub const fn encode_dw_i2c_cmd_word(
    sent: usize,
    prefix_len: usize,
    total: usize,
    write_byte: u8,
) -> u32 {
    let mut word = if sent < prefix_len {
        write_byte as u32
    } else {
        1u32 << 8
    };
    if sent != 0 && sent == prefix_len {
        word |= 1u32 << 10;
    }
    if sent + 1 == total {
        word |= 1u32 << 9;
    }
    word
}

/// Extracts the validated HID report payload slice (`buf[2..used]`) from a length-prefixed
/// I2C-HID input buffer, returning `None` on truncated or malformed length headers.
#[inline]
pub fn i2c_hid_report_slice(buf: &[u8]) -> Option<&[u8]> {
    if buf.len() < 2 {
        return None;
    }
    let used = usize::from(u16::from_le_bytes([buf[0], buf[1]]));
    buf.get(2..used)
}

/// Single discrete pointer input event emitted from a decoded touchpad report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchpadAction {
    Move { dx: i32, dy: i32 },
    Wheel { delta: i8 },
    Button { button: u8, pressed: bool },
}

/// Stack-allocated batch of up to 6 pointer events produced from one touchpad report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TouchpadEmitBatch {
    actions: [TouchpadAction; 6],
    len: usize,
}

impl TouchpadEmitBatch {
    /// Returns the slice of planned touchpad actions in emission order.
    #[inline]
    pub fn as_slice(&self) -> &[TouchpadAction] {
        &self.actions[..self.len]
    }

    /// Returns `true` when at least one action was produced.
    #[inline]
    pub const fn emitted(&self) -> bool {
        self.len > 0
    }
}

/// Computes the exact pointer/wheel/button/tap events to emit from a touchpad [`Pointer`] delta.
pub const fn plan_touchpad_emit(previous_buttons: u8, e: Pointer) -> TouchpadEmitBatch {
    let mut actions = [TouchpadAction::Move { dx: 0, dy: 0 }; 6];
    let mut len = 0usize;
    if e.dx != 0 || e.dy != 0 {
        actions[len] = TouchpadAction::Move { dx: e.dx, dy: e.dy };
        len += 1;
    }
    if e.wheel != 0 {
        actions[len] = TouchpadAction::Wheel { delta: e.wheel };
        len += 1;
    }
    let mut button = 0u8;
    while button < 2 {
        if ((previous_buttons ^ e.buttons) & (1 << button)) != 0 {
            actions[len] = TouchpadAction::Button {
                button,
                pressed: (e.buttons & (1 << button)) != 0,
            };
            len += 1;
        }
        button += 1;
    }
    if e.tap && previous_buttons == 0 && e.buttons == 0 {
        actions[len] = TouchpadAction::Button {
            button: 0,
            pressed: true,
        };
        len += 1;
        actions[len] = TouchpadAction::Button {
            button: 0,
            pressed: false,
        };
        len += 1;
    }
    TouchpadEmitBatch { actions, len }
}

// ---------------------------------------------------------------------------
// 5. PCI config address, class names & capability-list stepping (`pci.rs`)
// ---------------------------------------------------------------------------

/// Maps a PCI `(class, subclass, prog_if)` triple to its static human-readable class label.
#[inline]
pub const fn pci_class_name(class: u8, subclass: u8, prog_if: u8) -> &'static str {
    match (class, subclass, prog_if) {
        (0x01, 0x08, 0x02) => "NVMe SSD",
        (0x01, 0x06, _) => "SATA AHCI",
        (0x02, 0x00, _) => "Ethernet NIC",
        (0x02, 0x80, _) => "Wi-Fi Controller",
        (0x03, 0x00, _) => "VGA / GPU",
        (0x03, 0x02, _) => "3D GPU",
        (0x04, 0x03, _) => "HD Audio",
        (0x06, 0x00, _) => "Host Bridge",
        (0x06, 0x01, _) => "ISA/LPC Bridge",
        (0x06, 0x04, _) => "PCIe Bridge",
        (0x0C, 0x03, 0x30) => "USB xHCI",
        (0x0C, 0x05, _) => "SMBus",
        _ => "PCI Device",
    }
}

/// Computes the legacy x86 PCI Configuration Mechanism #1 (`0xCF8`) address dword.
#[inline]
pub const fn pci_config_address(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC)
}

/// Clears Bus Master Enable (`bit 2`) and sets INTx Disable (`bit 10`) in a PCI Command word.
#[inline]
pub const fn pci_cmd_disable_bus_master(cmd: u16) -> u16 {
    (cmd & !0x0004) | 0x0400
}

/// Returns `true` when a PCI Status word advertises a Capabilities List (`bit 4`).
#[inline]
pub const fn pci_status_has_capabilities(status: u16) -> bool {
    (status & (1 << 4)) != 0
}

/// Masks a raw PCI capability pointer byte to 4-byte alignment and rejects `< 0x40` or self-loops.
#[inline]
pub const fn pci_next_cap_offset(raw: u8, current: u8) -> Option<u8> {
    let next = raw & 0xFC;
    if next < 0x40 || next == current {
        None
    } else {
        Some(next)
    }
}

// ---------------------------------------------------------------------------
// 6. Desktop built-in window geometry helpers (`desktop_apps.rs`)
// ---------------------------------------------------------------------------

/// Converts physical framebuffer cursor coordinates into logical desktop snap-zone coordinates.
#[inline]
pub fn logical_cursor_for_snap(
    cursor_x: u32,
    cursor_y: u32,
    screen_px_w: u32,
    desktop_w: f32,
) -> (f32, f32) {
    let scale = (screen_px_w as f32 / desktop_w).max(0.5);
    (cursor_x as f32 / scale, cursor_y as f32 / scale)
}

/// Returns the titlebar right-side control inset (`96.0` for Guest, `80.0` for other apps).
#[inline]
pub const fn titlebar_inset_for_guest(is_guest: bool) -> f32 {
    if is_guest { 96.0 } else { 80.0 }
}

/// Returns whether a built-in app window may be dragged or resized.
#[inline]
pub const fn window_is_movable(floating: bool, maximized: bool) -> bool {
    floating && !maximized
}

/// Returns `true` when an optional guest surface binding still matches the active common surface.
#[inline]
pub const fn is_guest_surface_current(surface: Option<u64>, active_surface: u64) -> bool {
    match surface {
        Some(old) => old == active_surface,
        None => true,
    }
}

// ---------------------------------------------------------------------------
// 7. Boot-trace `[BOOT_US]` streaming & timing helpers (`boot_trace.rs`)
// ---------------------------------------------------------------------------

/// Returns `true` when `LoaderTiming` matches the decoded EFI handoff timestamps.
#[inline]
pub const fn should_accept_loader_timing(
    handoff: Option<(u64, u64)>,
    timing_entry: u64,
    timing_exit: u64,
) -> bool {
    match handoff {
        Some((loader, exit)) => timing_entry == loader && timing_exit == exit,
        None => false,
    }
}

/// Computes `(dispatch_to_frame_us, max_dispatch_gap_us)` for the first presented input response.
#[inline]
pub fn compute_boot_input_us(
    started: u64,
    end: u64,
    last_dispatch: u64,
    prev_max_gap: u64,
    hz: u64,
) -> Option<(u64, u64)> {
    let gap = prev_max_gap.max(end.saturating_sub(last_dispatch));
    Some((elapsed_us(started, end, hz)?, elapsed_us(0, gap, hz)?))
}

/// Streams the complete `[BOOT_US] ... pci_buses=...` telemetry line directly into `out`.
pub fn write_boot_us_report_into(
    out: &mut String,
    clock_source: &str,
    hz: u64,
    handoff: Option<(u64, u64)>,
    entry_tsc: u64,
    marks: &[(&str, u64)],
    pci_buses: usize,
) {
    out.clear();
    out.reserve(64 + clock_source.len() + marks.len() * 20);
    out.push_str("[BOOT_US] clock=");
    out.push_str(clock_source);
    out.push_str(" hz=");
    push_u64_decimal(out, hz);

    let base = if let Some((loader, exit)) = handoff {
        if let Some(us) = elapsed_us(loader, exit, hz) {
            out.push_str(" loader=");
            push_u64_decimal(out, us);
        }
        if let Some(us) = elapsed_us(exit, entry_tsc, hz) {
            out.push_str(" entry=");
            push_u64_decimal(out, us);
        }
        exit
    } else {
        entry_tsc
    };

    for &(name, end) in marks {
        if let Some(us) = elapsed_us(base, end, hz) {
            out.push(' ');
            out.push_str(name);
            out.push('=');
            push_u64_decimal(out, us);
        }
    }
    out.push_str(" pci_buses=");
    push_u64_decimal(out, pci_buses as u64);
}

// ---------------------------------------------------------------------------
// 8. Startup device summary streamers (`startup.rs`)
// ---------------------------------------------------------------------------

/// Streams the startup input-device summary line directly into `out`.
pub fn write_startup_input_summary_into(
    scanning_usb: bool,
    controller_count: usize,
    hid_device_count: usize,
    out: &mut String,
) {
    out.clear();
    if scanning_usb {
        out.push_str("Scanning USB + PS/2");
        return;
    }
    out.reserve(48);
    push_u64_decimal(out, controller_count as u64);
    out.push_str(" xHCI ctrl / ");
    push_u64_decimal(out, hid_device_count as u64);
    out.push_str(" USB HID + PS/2");
}

/// Streams the startup storage-volume summary line directly into `out`.
pub fn write_startup_storage_summary_into(
    pending: bool,
    nvme: usize,
    ext4: usize,
    ntfs: usize,
    esp: usize,
    out: &mut String,
) {
    out.clear();
    out.reserve(56);
    push_u64_decimal(out, nvme as u64);
    if pending {
        out.push_str(" NVMe / ");
        push_u64_decimal(out, esp as u64);
        out.push_str(" ESP / scanning volumes");
        return;
    }
    out.push_str(" NVMe / ");
    push_u64_decimal(out, ext4 as u64);
    out.push_str(" ext4 / ");
    push_u64_decimal(out, ntfs as u64);
    out.push_str(" NTFS / ");
    push_u64_decimal(out, esp as u64);
    out.push_str(" ESP");
}

/// Streams the startup audio-device summary line directly into `out`.
pub fn write_startup_audio_summary_into(
    pending: bool,
    audio_ready: bool,
    hda_summary: &str,
    out: &mut String,
) {
    out.clear();
    if pending {
        out.push_str("Checking audio");
    } else if audio_ready {
        out.reserve(12 + hda_summary.len());
        out.push_str("Intel HDA (");
        out.push_str(hda_summary);
        out.push(')');
    } else {
        out.push_str("No HDA audio");
    }
}

// ---------------------------------------------------------------------------
// 9. Render benchmark single-buffer JSON & log streamers (`render_bench.rs`)
// ---------------------------------------------------------------------------

/// Pure-safe per-leg counters mirrored from `cranos-kernel::wgpu_custom::BenchLegStats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderBenchLeg {
    pub frames: u64,
    pub total_ns: u64,
    pub allocs_per_frame: u64,
    pub bytes_per_frame: u64,
    pub passes_per_frame: u64,
    pub draws_per_frame: u64,
    pub pb_words_per_frame: u64,
}

impl RenderBenchLeg {
    /// Returns mean microseconds per frame (`0` when `total_ns == 0`).
    #[inline]
    pub const fn us_per_frame(self) -> u64 {
        let denom = if self.frames == 0 { 1 } else { self.frames };
        self.total_ns / denom / 1_000
    }

    /// Returns mean nanoseconds per frame.
    #[inline]
    pub const fn ns_per_frame(self) -> u64 {
        let denom = if self.frames == 0 { 1 } else { self.frames };
        self.total_ns / denom
    }
}

/// Full 7-leg synthetic render benchmark report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderBenchReport {
    pub hw_0xc597: bool,
    pub keys: usize,
    pub full_cold: RenderBenchLeg,
    pub full_static: RenderBenchLeg,
    pub recompose_anim: RenderBenchLeg,
    pub uniform_anim: RenderBenchLeg,
    pub raw_wgpu: RenderBenchLeg,
    pub raw_wgpu_rebind: RenderBenchLeg,
    pub direct_0xc597: RenderBenchLeg,
}

/// Appends one render-benchmark leg JSON object directly onto `out`.
pub fn append_render_bench_leg_json(s: RenderBenchLeg, out: &mut String) {
    out.push_str(r#"{"frames":"#);
    push_u64_decimal(out, s.frames);
    out.push_str(r#","us_per_frame":"#);
    push_u64_decimal(out, s.us_per_frame());
    out.push_str(r#","ns_per_frame":"#);
    push_u64_decimal(out, s.ns_per_frame());
    out.push_str(r#","allocs_per_frame":"#);
    push_u64_decimal(out, s.allocs_per_frame);
    out.push_str(r#","bytes_per_frame":"#);
    push_u64_decimal(out, s.bytes_per_frame);
    out.push_str(r#","passes_per_frame":"#);
    push_u64_decimal(out, s.passes_per_frame);
    out.push_str(r#","draws_per_frame":"#);
    push_u64_decimal(out, s.draws_per_frame);
    out.push_str(r#","pb_words_per_frame":"#);
    push_u64_decimal(out, s.pb_words_per_frame);
    out.push('}');
}

/// Streams the complete 7-leg render benchmark JSON document into a single buffer `out`.
pub fn write_render_bench_report_json_into(r: &RenderBenchReport, out: &mut String) {
    out.clear();
    out.reserve(1536);
    out.push_str(r#"{"ok":true,"hw_0xc597":"#);
    push_bool_json(out, r.hw_0xc597);
    out.push_str(r#","keys":"#);
    push_u64_decimal(out, r.keys as u64);
    let legs = [
        (",\"full_cold\":", r.full_cold),
        (",\"full_static\":", r.full_static),
        (",\"recompose_anim\":", r.recompose_anim),
        (",\"uniform_anim\":", r.uniform_anim),
        (",\"raw_wgpu\":", r.raw_wgpu),
        (",\"raw_wgpu_rebind\":", r.raw_wgpu_rebind),
        (",\"direct_0xc597\":", r.direct_0xc597),
    ];
    for (prefix, leg) in legs {
        out.push_str(prefix);
        append_render_bench_leg_json(leg, out);
    }
    out.push_str("}\n");
}

/// Streams the compact `[bench] render_keys ...` summary line into a single buffer `out`.
pub fn write_render_bench_log_line_into(r: &RenderBenchReport, out: &mut String) {
    out.clear();
    out.reserve(384);
    out.push_str("[bench] render_keys ok=true hw=");
    push_bool_json(out, r.hw_0xc597);
    out.push_str(" keys=");
    push_u64_decimal(out, r.keys as u64);
    let legs = [
        ("full_cold", r.full_cold),
        ("full_static", r.full_static),
        ("recompose_anim", r.recompose_anim),
        ("uniform_anim", r.uniform_anim),
        ("raw_wgpu", r.raw_wgpu),
        ("raw_rebind", r.raw_wgpu_rebind),
        ("direct_0xc597", r.direct_0xc597),
    ];
    for (name, s) in legs {
        out.push(' ');
        out.push_str(name);
        out.push('=');
        push_u64_decimal(out, s.us_per_frame());
        out.push_str("us(");
        push_u64_decimal(out, s.allocs_per_frame);
        out.push_str("alloc/");
        push_u64_decimal(out, s.bytes_per_frame);
        out.push_str("B/");
        push_u64_decimal(out, s.passes_per_frame);
        out.push_str("p/");
        push_u64_decimal(out, s.draws_per_frame);
        out.push_str("d/");
        push_u64_decimal(out, s.pb_words_per_frame);
        out.push_str("w)");
    }
}

// ---------------------------------------------------------------------------
// 10. Crash-safe `CRNS0001` persistent state codec & status JSON (`persist.rs`)
// ---------------------------------------------------------------------------

/// Magic header identifying a `CRNS0001` persistent RAM/tool store blob.
pub const PERSIST_MAGIC: &[u8; 8] = b"CRNS0001";
/// Maximum serialized byte size of `/esp/CRANOS.DAT` (512 KiB).
pub const PERSIST_MAX_STORE_BYTES: usize = 512 * 1024;
/// Fixed header size (`magic[8] + crc32[4] + n_files[4] + n_tools[4]`).
pub const PERSIST_HEADER_BYTES: usize = 20;
/// Maximum `/ram` files persisted in one `CRNS0001` blob.
pub const PERSIST_MAX_FILES: usize = 64;
/// Maximum custom CranScript tools persisted in one `CRNS0001` blob.
pub const PERSIST_MAX_TOOLS: usize = 16;

/// Fail-closed decode error for `CRNS0001` blobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistDecodeError {
    TooShort,
    MagicMismatch,
    CrcMismatch { expected: u32, actual: u32 },
    CountExceedsLimit,
    TruncatedLength,
    TruncatedString,
    InvalidUtf8,
}

/// Formats a [`PersistDecodeError`] into `out` matching the exact kernel diagnostic strings.
pub fn write_persist_error_into(err: PersistDecodeError, out: &mut String) {
    out.clear();
    match err {
        PersistDecodeError::TooShort => out.push_str("CRANOS.DAT shorter than header"),
        PersistDecodeError::MagicMismatch => out.push_str("CRANOS.DAT magic mismatch"),
        PersistDecodeError::CrcMismatch { expected, actual } => {
            out.reserve(64);
            out.push_str("CRANOS.DAT CRC32 mismatch (expected ");
            push_hex_u32_0x(out, expected);
            out.push_str(", got ");
            push_hex_u32_0x(out, actual);
            out.push(')');
        }
        PersistDecodeError::CountExceedsLimit => {
            out.push_str("CRANOS.DAT entry count exceeds limits")
        }
        PersistDecodeError::TruncatedLength => out.push_str("truncated length field in CRANOS.DAT"),
        PersistDecodeError::TruncatedString => {
            out.push_str("truncated string payload in CRANOS.DAT")
        }
        PersistDecodeError::InvalidUtf8 => out.push_str("invalid UTF-8 in CRANOS.DAT"),
    }
}

#[inline]
fn push_persist_str(out: &mut Vec<u8>, s: &str) -> Result<(), &'static str> {
    let len = u32::try_from(s.len()).map_err(|_| "string length overflow")?;
    if out.len().saturating_add(4).saturating_add(s.len()) > PERSIST_MAX_STORE_BYTES {
        return Err("persistent state exceeds 512 KiB ESP limit");
    }
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Encodes `(files, tools)` directly into a single buffer `out` in `CRNS0001` wire format,
/// computing and patching the IEEE CRC32 in-place without an intermediate payload buffer copy.
pub fn encode_persist_blob_into<'a>(
    files: impl ExactSizeIterator<Item = (&'a str, &'a str)>,
    tools: impl ExactSizeIterator<Item = (&'a str, &'a str, &'a str)>,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    let n_files = u32::try_from(files.len()).map_err(|_| "string length overflow")?;
    let n_tools = u32::try_from(tools.len()).map_err(|_| "string length overflow")?;
    out.clear();
    out.reserve(1024);
    out.extend_from_slice(PERSIST_MAGIC);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&n_files.to_le_bytes());
    out.extend_from_slice(&n_tools.to_le_bytes());
    for (path, body) in files {
        push_persist_str(out, path)?;
        push_persist_str(out, body)?;
    }
    for (name, desc, script) in tools {
        push_persist_str(out, name)?;
        push_persist_str(out, desc)?;
        push_persist_str(out, script)?;
    }
    if out.len() > PERSIST_MAX_STORE_BYTES {
        out.clear();
        return Err("persistent state exceeds 512 KiB ESP limit");
    }
    let crc = crc32_ieee(&out[12..]);
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    Ok(())
}

#[inline]
fn read_persist_str<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a str, PersistDecodeError> {
    if pos.saturating_add(4) > data.len() {
        return Err(PersistDecodeError::TruncatedLength);
    }
    let len =
        u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]) as usize;
    *pos += 4;
    if pos.saturating_add(len) > data.len() {
        return Err(PersistDecodeError::TruncatedString);
    }
    let s = core::str::from_utf8(&data[*pos..*pos + len])
        .map_err(|_| PersistDecodeError::InvalidUtf8)?;
    *pos += len;
    Ok(s)
}

/// Validates a `CRNS0001` blob header (length, magic, IEEE CRC32, and entry count caps) and
/// returns `(payload_slice, file_count, tool_count)` without allocating.
pub fn validate_persist_header(raw: &[u8]) -> Result<(&[u8], usize, usize), PersistDecodeError> {
    if raw.len() < PERSIST_HEADER_BYTES {
        return Err(PersistDecodeError::TooShort);
    }
    if &raw[0..8] != PERSIST_MAGIC {
        return Err(PersistDecodeError::MagicMismatch);
    }
    let expected = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let payload = &raw[12..];
    let actual = crc32_ieee(payload);
    if expected != actual {
        return Err(PersistDecodeError::CrcMismatch { expected, actual });
    }
    let n_files = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let n_tools = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    if n_files > PERSIST_MAX_FILES || n_tools > PERSIST_MAX_TOOLS {
        return Err(PersistDecodeError::CountExceedsLimit);
    }
    Ok((payload, n_files, n_tools))
}

/// Streams all `(path, body)` files and `(name, description, script)` tools out of a
/// header-validated `CRNS0001` payload slice as zero-copy `&str` borrows.
pub fn visit_persist_payload<'a>(
    payload: &'a [u8],
    n_files: usize,
    n_tools: usize,
    mut on_file: impl FnMut(&'a str, &'a str),
    mut on_tool: impl FnMut(&'a str, &'a str, &'a str),
) -> Result<(), PersistDecodeError> {
    let mut pos = 8usize;
    for _ in 0..n_files {
        let p = read_persist_str(payload, &mut pos)?;
        let b = read_persist_str(payload, &mut pos)?;
        on_file(p, b);
    }
    for _ in 0..n_tools {
        let name = read_persist_str(payload, &mut pos)?;
        let desc = read_persist_str(payload, &mut pos)?;
        let script = read_persist_str(payload, &mut pos)?;
        on_tool(name, desc, script);
    }
    Ok(())
}

/// Validates and streams all `(path, body)` files and `(name, description, script)` tools out of
/// a `CRNS0001` blob as zero-copy slices without allocating.
pub fn visit_persist_blob<'a>(
    raw: &'a [u8],
    on_file: impl FnMut(&'a str, &'a str),
    on_tool: impl FnMut(&'a str, &'a str, &'a str),
) -> Result<(usize, usize), PersistDecodeError> {
    let (payload, n_files, n_tools) = validate_persist_header(raw)?;
    visit_persist_payload(payload, n_files, n_tools, on_file, on_tool)?;
    Ok((n_files, n_tools))
}

/// Validates a `CRNS0001` blob (magic, IEEE CRC32, entry caps, and all UTF-8 strings) with zero
/// heap allocations and returns `(file_count, tool_count)`.
#[inline]
pub fn validate_persist_blob(raw: &[u8]) -> Result<(usize, usize), PersistDecodeError> {
    visit_persist_blob(raw, |_, _| {}, |_, _, _| {})
}

/// On-disk status variant for `/persist/status` JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistStatusKind {
    Missing,
    Invalid {
        bytes: usize,
    },
    Valid {
        bytes: usize,
        files: usize,
        tools: usize,
    },
}

/// Streams the `/persist/status` JSON document directly into `out` without `format!` churn.
pub fn write_persist_status_json_into(
    path: &str,
    kind: PersistStatusKind,
    ram_files: usize,
    custom_tools: usize,
    out: &mut String,
) {
    out.clear();
    out.reserve(128 + path.len());
    match kind {
        PersistStatusKind::Valid {
            bytes,
            files,
            tools,
        } => {
            out.push_str(r#"{"exists":true,"valid":true,"path":""#);
            out.push_str(path);
            out.push_str(r#"","bytes":"#);
            push_u64_decimal(out, bytes as u64);
            out.push_str(r#","files":"#);
            push_u64_decimal(out, files as u64);
            out.push_str(r#","tools":"#);
            push_u64_decimal(out, tools as u64);
            out.push_str(r#","ram_files":"#);
            push_u64_decimal(out, ram_files as u64);
            out.push_str(r#","custom_tools":"#);
            push_u64_decimal(out, custom_tools as u64);
            out.push_str("}\n");
        }
        PersistStatusKind::Invalid { bytes } => {
            out.push_str(r#"{"exists":true,"valid":false,"path":""#);
            out.push_str(path);
            out.push_str(r#"","bytes":"#);
            push_u64_decimal(out, bytes as u64);
            out.push_str(r#","ram_files":"#);
            push_u64_decimal(out, ram_files as u64);
            out.push_str(r#","custom_tools":"#);
            push_u64_decimal(out, custom_tools as u64);
            out.push_str("}\n");
        }
        PersistStatusKind::Missing => {
            out.push_str(r#"{"exists":false,"valid":false,"path":""#);
            out.push_str(path);
            out.push_str(r#"","bytes":0,"ram_files":"#);
            push_u64_decimal(out, ram_files as u64);
            out.push_str(r#","custom_tools":"#);
            push_u64_decimal(out, custom_tools as u64);
            out.push_str("}\n");
        }
    }
}
