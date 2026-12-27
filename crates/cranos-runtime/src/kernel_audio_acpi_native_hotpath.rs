#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]` zero-allocation hot-path helpers for bare-metal kernel services and
//! policies: `audio`, `ring0`, `wgpu_wgsl`, `local_time`, `boot_driver_guard`, `acpi`, `native`,
//! `notices`, `links`, `old_memory`, `web`, `memory_pressure_policy`, `cpu_topology_policy`, and
//! `vm_snapshot_store/save`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use sha2::{Digest as _, Sha256};

use crate::audio::{AudioConfig, MicSource, OutputSink};
use crate::boot_driver_guard::{AdmissionOperation, KernelBootGeneration, PlatformDeviceRole};
use crate::intent::MediaType;
use crate::kept_memory;
use crate::kernel_aux_hotpath::contains_ascii_ignore_case;
use crate::linux_app::MAX_ENTRIES;
use crate::linux_base;
use crate::program_note;
use crate::vfs_bridge::visit_readdir_page_refs;
use crate::vm_snapshot::{
    MAX_SNAPSHOT_STORE_SLOTS, SNAPSHOT_STORE_INDEX_BYTES, SnapshotStoreIndex, SnapshotStoreSlot,
};

const MAX_JSON_DEPTH: usize = 32;
const OLD_STORE_SLOTS: usize = 16;
const CLEAN_MAGIC_LEN: usize = 8;
const MAX_CLEAN_MARKS: usize = 2 * MAX_ENTRIES;
const SNAP_MAX_KEY: usize = 128;
const SNAP_INDEX_HEAD: usize = 24;
const SNAP_INDEX_TAIL: usize = 5 + 2 + 32;
const STACK_PREPARED_BYTES: usize = 512;
const STACK_PREPARED_SLOTS: usize = 32;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Converts a 16-bit PCM peak magnitude to an integer percentage in `0..=100`.
#[inline]
pub const fn audio_peak_to_pct(peak: u16) -> u8 {
    let pct = (peak as u32 * 100) / 32_767;
    if pct > 100 { 100 } else { pct as u8 }
}

/// Target audio stream kind decoded from `POST /audio` `stream_gain.kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioStreamGainKind {
    /// VR game audio source (`"vr_game"`).
    VrGame,
    /// Native CranOS process source (`"native"`).
    Native,
    /// Guest container surface source (`"container"`).
    Container,
}

/// Parsed and validated `stream_gain` sub-object from `POST /audio`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStreamGainPatch {
    /// Target stream kind.
    pub kind: AudioStreamGainKind,
    /// Optional numeric stream/surface identifier (defaults to `0`).
    pub id: u64,
    /// Target gain percentage in `0..=100`.
    pub gain_pct: u8,
    /// Target mute flag (defaults to `false`).
    pub muted: bool,
}

/// Requested hardware audio output lifecycle action decoded from `POST /audio` `output_action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioOutputAction {
    /// Cleanly disconnect the active audio output device and quiesce DMA without panicking.
    Disconnect,
    /// Re-initialize the audio output controller, codec verbs, and DMA stream for playback.
    Restart,
}

/// Complete zero-allocation result of parsing a `POST /audio` JSON request body against a baseline
/// [`AudioConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioHttpPatch {
    /// Updated [`AudioConfig`] with all top-level config fields applied.
    pub cfg: AudioConfig,
    /// Whether any top-level config field was present in the JSON payload.
    pub cfg_changed: bool,
    /// Validated `stream_gain` patch (or validation error to propagate after applying `cfg`).
    pub stream_gain: Option<Result<AudioStreamGainPatch, &'static str>>,
    /// Whether `test_tone` was explicitly set to JSON `true`.
    pub test_tone: bool,
    /// Optional validated output disconnect/restart command.
    pub output_action: Option<AudioOutputAction>,
}

#[derive(Clone, Copy)]
enum RawJsonField {
    Bool(bool),
    U64(u64),
    SmallStr { buf: [u8; 32], len: u8 },
    LongStr,
    Other,
}

impl RawJsonField {
    #[inline]
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::SmallStr { buf, len } => core::str::from_utf8(&buf[..usize::from(*len)]).ok(),
            Self::LongStr => Some(""),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RawStreamGainFields {
    is_object: bool,
    kind: Option<RawJsonField>,
    id: Option<RawJsonField>,
    gain_pct: Option<RawJsonField>,
    muted: Option<RawJsonField>,
}

struct AudioJsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> AudioJsonScanner<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        if self.pos + 4 > self.bytes.len() {
            return Err("invalid JSON payload");
        }
        let mut val = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid JSON payload"),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn decode_escape_char(&mut self) -> Result<char, &'static str> {
        let Some(esc) = self.peek() else {
            return Err("invalid JSON payload");
        };
        self.pos += 1;
        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let first = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&first) {
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err("invalid JSON payload");
                    }
                    self.pos += 2;
                    let second = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return Err("invalid JSON payload");
                    }
                    let cp =
                        0x10000 + ((u32::from(first - 0xD800) << 10) | u32::from(second - 0xDC00));
                    char::from_u32(cp).ok_or("invalid JSON payload")
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    Err("invalid JSON payload")
                } else {
                    char::from_u32(u32::from(first)).ok_or("invalid JSON payload")
                }
            }
            _ => Err("invalid JSON payload"),
        }
    }

    fn parse_small_string<const N: usize>(
        &mut self,
    ) -> Result<Option<([u8; N], usize)>, &'static str> {
        if self.peek() != Some(b'"') {
            return Err("invalid JSON payload");
        }
        self.pos += 1;
        let mut buf = [0u8; N];
        let mut len = 0usize;
        let mut overflow = false;
        let mut enc = [0u8; 4];
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return if overflow {
                    Ok(None)
                } else {
                    Ok(Some((buf, len)))
                };
            }
            if b < 0x20 {
                return Err("invalid JSON payload");
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.decode_escape_char()?;
                let s = ch.encode_utf8(&mut enc).as_bytes();
                if !overflow && len + s.len() <= N {
                    buf[len..len + s.len()].copy_from_slice(s);
                    len += s.len();
                } else {
                    overflow = true;
                }
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let chunk = &self.bytes[start..self.pos];
                if !overflow && len + chunk.len() <= N {
                    buf[len..len + chunk.len()].copy_from_slice(chunk);
                    len += chunk.len();
                } else {
                    overflow = true;
                }
            }
        }
        Err("invalid JSON payload")
    }

    fn parse_number(&mut self) -> Result<Option<u64>, &'static str> {
        let start = self.pos;
        let mut negative = false;
        if self.peek() == Some(b'-') {
            negative = true;
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON payload");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON payload"),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON payload");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON payload");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !negative
            && !is_float
            && let Ok(u) = raw.parse::<u64>()
        {
            return Ok(Some(u));
        }
        let f = raw.parse::<f64>().map_err(|_| "invalid JSON payload")?;
        if !f.is_finite() {
            return Err("invalid JSON payload");
        }
        Ok(None)
    }

    fn parse_scalar_field(&mut self, depth: usize) -> Result<RawJsonField, &'static str> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => match self.parse_small_string::<32>()? {
                Some((buf, len)) => Ok(RawJsonField::SmallStr {
                    buf,
                    len: len as u8,
                }),
                None => Ok(RawJsonField::LongStr),
            },
            Some(b'-' | b'0'..=b'9') => Ok(match self.parse_number()? {
                Some(u) => RawJsonField::U64(u),
                None => RawJsonField::Other,
            }),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(RawJsonField::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(RawJsonField::Bool(false))
            }
            _ => {
                self.skip_value(depth)?;
                Ok(RawJsonField::Other)
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("invalid JSON payload");
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_small_string::<1>()?;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number()?;
                Ok(())
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid JSON payload"),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_small_string::<1>()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err("invalid JSON payload");
                    }
                    self.pos += 1;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid JSON payload"),
                    }
                }
            }
            _ => Err("invalid JSON payload"),
        }
    }

    fn parse_stream_gain_value(&mut self) -> Result<RawStreamGainFields, &'static str> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(1)?;
            return Ok(RawStreamGainFields::default());
        }
        self.pos += 1;
        self.skip_ws();
        let mut fields = RawStreamGainFields {
            is_object: true,
            ..RawStreamGainFields::default()
        };
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(fields);
        }
        loop {
            self.skip_ws();
            let key_opt = self.parse_small_string::<32>()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("invalid JSON payload");
            }
            self.pos += 1;
            self.skip_ws();
            let key = match &key_opt {
                Some((buf, len)) => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
                None => "",
            };
            match key {
                "kind" => fields.kind = Some(self.parse_scalar_field(2)?),
                "id" => fields.id = Some(self.parse_scalar_field(2)?),
                "gain_pct" => fields.gain_pct = Some(self.parse_scalar_field(2)?),
                "muted" => fields.muted = Some(self.parse_scalar_field(2)?),
                _ => self.skip_value(2)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(fields);
                }
                _ => return Err("invalid JSON payload"),
            }
        }
    }
}

fn validate_pct(
    raw: Option<RawJsonField>,
    err_msg: &'static str,
    dst: &mut u8,
    changed: &mut bool,
) -> Result<(), &'static str> {
    if let Some(v) = raw {
        let RawJsonField::U64(n) = v else {
            return Err(err_msg);
        };
        if n > 100 {
            return Err(err_msg);
        }
        *dst = n as u8;
        *changed = true;
    }
    Ok(())
}

fn validate_bool(
    raw: Option<RawJsonField>,
    err_msg: &'static str,
    dst: &mut bool,
    changed: &mut bool,
) -> Result<(), &'static str> {
    if let Some(v) = raw {
        let RawJsonField::Bool(b) = v else {
            return Err(err_msg);
        };
        *dst = b;
        *changed = true;
    }
    Ok(())
}

fn validate_stream_gain(raw: RawStreamGainFields) -> Result<AudioStreamGainPatch, &'static str> {
    if !raw.is_object {
        return Err("stream_gain must be JSON object");
    }
    let kind_str = raw
        .kind
        .as_ref()
        .and_then(RawJsonField::as_str)
        .ok_or("stream_gain.kind required")?;
    let id = match raw.id {
        Some(RawJsonField::U64(v)) => v,
        _ => 0,
    };
    let gain_pct = match raw.gain_pct {
        Some(RawJsonField::U64(v)) if v <= 100 => v as u8,
        _ => return Err("stream_gain.gain_pct must be 0..=100"),
    };
    let muted = matches!(raw.muted, Some(RawJsonField::Bool(true)));
    let kind = match kind_str {
        "vr_game" => AudioStreamGainKind::VrGame,
        "native" => AudioStreamGainKind::Native,
        "container" => AudioStreamGainKind::Container,
        _ => return Err("invalid stream_gain.kind"),
    };
    Ok(AudioStreamGainPatch {
        kind,
        id,
        gain_pct,
        muted,
    })
}

/// Validates RFC 8259 JSON and decodes a `POST /audio` update body with zero heap allocations,
/// preserving exact field precedence and error messages of `audio::apply_http_json`.
pub fn parse_audio_http_patch(
    payload: &str,
    base: AudioConfig,
) -> Result<AudioHttpPatch, &'static str> {
    let mut sc = AudioJsonScanner::new(payload);
    sc.skip_ws();
    if sc.peek() != Some(b'{') {
        sc.skip_value(0)?;
        sc.skip_ws();
        if sc.pos != sc.bytes.len() {
            return Err("invalid JSON payload");
        }
        return Ok(AudioHttpPatch {
            cfg: base,
            cfg_changed: false,
            stream_gain: None,
            test_tone: false,
            output_action: None,
        });
    }

    sc.pos += 1;
    sc.skip_ws();

    let mut volume_pct = None;
    let mut muted = None;
    let mut speakers_volume_pct = None;
    let mut speakers_muted = None;
    let mut headset_volume_pct = None;
    let mut headset_muted = None;
    let mut output_sink = None;
    let mut sink = None;
    let mut mic_enabled = None;
    let mut mic_source = None;
    let mut stream_gain = None;
    let mut test_tone = None;
    let mut output_action = None;

    if sc.peek() == Some(b'}') {
        sc.pos += 1;
    } else {
        loop {
            sc.skip_ws();
            let key_opt = sc.parse_small_string::<32>()?;
            sc.skip_ws();
            if sc.peek() != Some(b':') {
                return Err("invalid JSON payload");
            }
            sc.pos += 1;
            sc.skip_ws();
            let key = match &key_opt {
                Some((buf, len)) => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
                None => "",
            };
            match key {
                "volume_pct" => volume_pct = Some(sc.parse_scalar_field(1)?),
                "muted" => muted = Some(sc.parse_scalar_field(1)?),
                "speakers_volume_pct" => speakers_volume_pct = Some(sc.parse_scalar_field(1)?),
                "speakers_muted" => speakers_muted = Some(sc.parse_scalar_field(1)?),
                "headset_volume_pct" => headset_volume_pct = Some(sc.parse_scalar_field(1)?),
                "headset_muted" => headset_muted = Some(sc.parse_scalar_field(1)?),
                "output_sink" => output_sink = Some(sc.parse_scalar_field(1)?),
                "sink" => sink = Some(sc.parse_scalar_field(1)?),
                "mic_enabled" => mic_enabled = Some(sc.parse_scalar_field(1)?),
                "mic_source" => mic_source = Some(sc.parse_scalar_field(1)?),
                "stream_gain" => stream_gain = Some(sc.parse_stream_gain_value()?),
                "test_tone" => test_tone = Some(sc.parse_scalar_field(1)?),
                "output_action" => output_action = Some(sc.parse_scalar_field(1)?),
                _ => sc.skip_value(1)?,
            }
            sc.skip_ws();
            match sc.peek() {
                Some(b',') => sc.pos += 1,
                Some(b'}') => {
                    sc.pos += 1;
                    break;
                }
                _ => return Err("invalid JSON payload"),
            }
        }
    }

    sc.skip_ws();
    if sc.pos != sc.bytes.len() {
        return Err("invalid JSON payload");
    }

    let mut cfg = base;
    let mut cfg_changed = false;
    validate_pct(
        volume_pct,
        "volume_pct must be 0..=100",
        &mut cfg.volume_pct,
        &mut cfg_changed,
    )?;
    validate_bool(
        muted,
        "muted must be boolean",
        &mut cfg.muted,
        &mut cfg_changed,
    )?;
    validate_pct(
        speakers_volume_pct,
        "speakers_volume_pct must be 0..=100",
        &mut cfg.speakers_volume_pct,
        &mut cfg_changed,
    )?;
    validate_bool(
        speakers_muted,
        "speakers_muted must be boolean",
        &mut cfg.speakers_muted,
        &mut cfg_changed,
    )?;
    validate_pct(
        headset_volume_pct,
        "headset_volume_pct must be 0..=100",
        &mut cfg.headset_volume_pct,
        &mut cfg_changed,
    )?;
    validate_bool(
        headset_muted,
        "headset_muted must be boolean",
        &mut cfg.headset_muted,
        &mut cfg_changed,
    )?;
    if let Some(v) = output_sink.or(sink) {
        let s = v.as_str().ok_or("output_sink must be string")?;
        cfg.output_sink =
            OutputSink::parse(s).ok_or("invalid output_sink (auto, speakers, headset, both)")?;
        cfg_changed = true;
    }
    validate_bool(
        mic_enabled,
        "mic_enabled must be boolean",
        &mut cfg.mic_enabled,
        &mut cfg_changed,
    )?;
    if let Some(v) = mic_source {
        let s = v.as_str().ok_or("mic_source must be string")?;
        cfg.mic_source = MicSource::parse(s).ok_or("invalid mic_source (auto, headset, off)")?;
        cfg_changed = true;
    }
    let parsed_output_action = match output_action {
        Some(v) => {
            let s = v.as_str().ok_or("output_action must be string")?;
            let action = match s.trim() {
                "disconnect" => AudioOutputAction::Disconnect,
                "restart" => AudioOutputAction::Restart,
                _ => return Err("invalid output_action (disconnect, restart)"),
            };
            Some(action)
        }
        None => None,
    };

    Ok(AudioHttpPatch {
        cfg,
        cfg_changed,
        stream_gain: stream_gain.map(validate_stream_gain),
        test_tone: matches!(test_tone, Some(RawJsonField::Bool(true))),
        output_action: parsed_output_action,
    })
}

/// Formats `"CPU fault trapped safely: <short_fault>"` directly into `out`.
#[inline]
pub fn write_ring0_fault_err_into(out: &mut String, short_fault: &str) {
    out.clear();
    out.push_str("CPU fault trapped safely: ");
    out.push_str(short_fault);
}

/// Clears `out` and writes `val`'s [`fmt::Display`] representation directly into `out`.
#[inline]
pub fn write_display_into<T: fmt::Display + ?Sized>(out: &mut String, val: &T) {
    out.clear();
    let _ = write!(out, "{val}");
}

/// Formats `val`'s [`fmt::Display`] representation into a pre-reserved `String` without `format!`.
#[inline]
pub fn display_to_string<T: fmt::Display + ?Sized>(val: &T, cap_hint: usize) -> String {
    let mut out = String::with_capacity(cap_hint);
    write_display_into(&mut out, val);
    out
}

/// Formats `"vol<vol>:<link>"` directly into a 64-byte stack buffer with zero heap allocation.
#[inline]
pub fn format_ext4_vol_link_stack<'a>(
    vol: usize,
    link: &str,
    buf: &'a mut [u8; 64],
) -> Option<&'a str> {
    let mut num = [0u8; 20];
    let mut n_pos = num.len();
    let mut v = vol as u64;
    loop {
        n_pos -= 1;
        num[n_pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let num_slice = &num[n_pos..];
    let total = 3usize
        .checked_add(num_slice.len())?
        .checked_add(1)?
        .checked_add(link.len())?;
    if total > buf.len() {
        return None;
    }
    buf[0..3].copy_from_slice(b"vol");
    let after_num = 3 + num_slice.len();
    buf[3..after_num].copy_from_slice(num_slice);
    buf[after_num] = b':';
    buf[after_num + 1..total].copy_from_slice(link.as_bytes());
    core::str::from_utf8(&buf[..total]).ok()
}

/// Writes `"/{volume}{path}"` raw UTF-8 bytes directly into `out` without `format!`.
#[inline]
pub fn write_service_vfs_path_bytes_into(volume: &str, path: &str, out: &mut Vec<u8>) {
    out.clear();
    let needed = 1 + volume.len() + path.len();
    if out.capacity() < needed {
        out.reserve(needed - out.len());
    }
    out.push(b'/');
    out.extend_from_slice(volume.as_bytes());
    out.extend_from_slice(path.as_bytes());
}

/// Extracts only directory entry names from a packed `OP_READDIR` page directly into `out`,
/// skipping all non-directory files without allocating intermediate `VfsDirEntry` structs.
pub fn extract_readdir_dir_names_into(page: &[u8], out: &mut Vec<String>) -> Result<(), i16> {
    out.clear();
    visit_readdir_page_refs(page, |entry| {
        if entry.is_dir {
            out.push(String::from(entry.name));
        }
    })
}

/// Parses a boot-driver admission operation identifier without allocation.
#[inline]
pub fn parse_boot_guard_operation(name: &str) -> Option<AdmissionOperation> {
    match name {
        "driver.trial" => Some(AdmissionOperation::DriverTrial),
        "driver.install" => Some(AdmissionOperation::DriverInstall),
        "kernel.trial" => Some(AdmissionOperation::KernelTrial),
        "kernel.promote" => Some(AdmissionOperation::KernelPromote),
        _ => None,
    }
}

/// Parses a platform device role identifier without allocation.
#[inline]
pub fn parse_boot_guard_platform_role(name: &str) -> PlatformDeviceRole {
    match name {
        "boot_volume_host" => PlatformDeviceRole::BootVolumeHost,
        "esp_or_recovery_host" => PlatformDeviceRole::EspOrRecoveryHost,
        "iommu_hardware" => PlatformDeviceRole::IommuHardware,
        "hardware_watchdog" => PlatformDeviceRole::HardwareWatchdog,
        "platform_interrupt_fabric" => PlatformDeviceRole::PlatformInterruptFabric,
        "secondary_data_storage" => PlatformDeviceRole::SecondaryDataStorage,
        "discrete_accelerator" => PlatformDeviceRole::DiscreteAccelerator,
        "hot_pluggable_usb_peripheral" => PlatformDeviceRole::HotPluggableUsbPeripheral,
        _ => PlatformDeviceRole::General,
    }
}

/// Parses a kernel boot generation label without allocation.
#[inline]
pub fn parse_boot_guard_generation(name: &str) -> KernelBootGeneration {
    match name {
        "candidate" | "B" | "b" => KernelBootGeneration::Candidate,
        "recovery" | "R" | "r" => KernelBootGeneration::Recovery,
        _ => KernelBootGeneration::Stable,
    }
}

/// Formats `"unsupported operation '<op>'"` directly into `out`.
#[inline]
pub fn write_unsupported_operation_err_into(out: &mut String, op: &str) {
    out.clear();
    out.push_str("unsupported operation '");
    out.push_str(op);
    out.push('\'');
}

/// Formats `"ACPI RSDP invalid signature @ 0x<hex>"` directly into `out`, matching `{:#x}` exactly.
#[inline]
pub fn write_acpi_invalid_rsdp_into(out: &mut String, rsdp_addr: u64) {
    out.clear();
    out.push_str("ACPI RSDP invalid signature @ 0x");
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    let mut v = rsdp_addr;
    loop {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    if let Ok(hex) = core::str::from_utf8(&buf[i..]) {
        out.push_str(hex);
    }
}

/// Validates an ACPI table byte slice length (`36..=4 MiB`) and computes its 8-bit wrapping
/// checksum via an auto-vectorizable reduction.
#[inline]
pub fn acpi_table_checksum_valid(bytes: &[u8]) -> bool {
    if bytes.len() < 36 || bytes.len() > 4 * 1024 * 1024 {
        return false;
    }
    bytes.iter().copied().fold(0u8, u8::wrapping_add) == 0
}

/// Clamps and rounds a native application window resize request to valid framebuffer dimensions.
#[inline]
pub fn clamp_native_window_size(w: f32, h: f32, header_h: f32) -> (u32, u32) {
    let clamped_w = (libm::roundf(w) as i64).clamp(300, 1920) as u32;
    let clamped_h = (libm::roundf(h - header_h) as i64).clamp(120, 1080) as u32;
    (clamped_w, clamped_h)
}

/// Returns the user-facing toast message when no handler is installed for a link [`MediaType`].
#[inline]
pub const fn link_missing_handler_note(media: MediaType) -> &'static str {
    match media {
        MediaType::MailLink => {
            "No program here opens mail addresses. App Installer has mail programs."
        }
        _ => "No program here opens web addresses. App Installer has browsers.",
    }
}

/// Computes wrapped text block height for the old-memory dialog using the exact shell formula.
#[inline]
pub fn old_memory_text_height(text_width: f32, panel_width: f32, pad: f32, font_size: f32) -> f32 {
    let usable = (panel_width - 3.0 * pad).max(1.0);
    let lines = 1.0 + libm::floorf(text_width / usable);
    lines * libm::ceilf(font_size * 1.4)
}

/// Zero-copy parsed HTTP/1.x response header fields referencing slices of the raw byte buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpResponseHead<'a> {
    /// Numeric HTTP status code (`0` if missing or non-numeric).
    pub status: u16,
    /// Value of the last `Location` header, if valid UTF-8.
    pub location: Option<&'a str>,
    /// Value of the last `Content-Type` header, if valid UTF-8.
    pub content_type: Option<&'a str>,
    /// Whether any `Transfer-Encoding` header contained `"chunked"` (ASCII case-insensitive).
    pub chunked: bool,
    /// Parsed `Content-Length` byte count, if present and valid.
    pub content_len: Option<usize>,
    /// Byte offset where the response body starts (immediately after `\r\n\r\n`).
    pub body_offset: usize,
}

#[inline]
fn find_crlfcrlf(raw: &[u8]) -> Option<usize> {
    let bytes = raw;
    if bytes.len() < 4 {
        return None;
    }
    let mut i = 0usize;
    let limit = bytes.len() - 3;
    while i < limit {
        if bytes[i] == b'\r'
            && bytes[i + 1] == b'\n'
            && bytes[i + 2] == b'\r'
            && bytes[i + 3] == b'\n'
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Parses an HTTP/1.x status line and headers directly from `raw` with zero heap allocations,
/// returning `None` if no `\r\n\r\n` header terminator is present.
pub fn parse_http_response_head(raw: &[u8]) -> Option<HttpResponseHead<'_>> {
    let hdr_end = find_crlfcrlf(raw)?;
    let head_bytes = &raw[..hdr_end];
    let mut status = 0u16;
    let mut location: Option<&str> = None;
    let mut content_type: Option<&str> = None;
    let mut chunked = false;
    let mut content_len: Option<usize> = None;

    let mut first_line = true;
    for mut line in head_bytes.split(|&b| b == b'\n') {
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        if first_line {
            first_line = false;
            if let Ok(sl) = core::str::from_utf8(line) {
                status = sl
                    .split_whitespace()
                    .nth(1)
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(0);
            }
            continue;
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            continue;
        };
        let key = trim_ascii_bytes(&line[..colon]);
        let val = trim_ascii_bytes(&line[colon + 1..]);
        if key.eq_ignore_ascii_case(b"location") {
            if let Ok(v) = core::str::from_utf8(val) {
                location = Some(v);
            }
        } else if key.eq_ignore_ascii_case(b"content-type") {
            if let Ok(v) = core::str::from_utf8(val) {
                content_type = Some(v);
            }
        } else if key.eq_ignore_ascii_case(b"transfer-encoding") {
            if let Ok(v) = core::str::from_utf8(val)
                && contains_ascii_ignore_case(v, "chunked")
            {
                chunked = true;
            }
        } else if key.eq_ignore_ascii_case(b"content-length")
            && let Ok(v) = core::str::from_utf8(val)
        {
            content_len = v.parse::<usize>().ok();
        }
    }

    Some(HttpResponseHead {
        status,
        location,
        content_type,
        chunked,
        content_len,
        body_offset: hdr_end + 4,
    })
}

/// Extracts a non-chunked HTTP response body in place inside `raw` using `copy_within`, avoiding
/// a duplicate up-to-512 KiB `Vec<u8>` allocation.
#[inline]
pub fn extract_http_body_in_place(
    raw: &mut Vec<u8>,
    body_offset: usize,
    content_len: Option<usize>,
    max_raw: usize,
) {
    if body_offset >= raw.len() {
        raw.clear();
        return;
    }
    let avail = raw.len() - body_offset;
    let body_len = content_len.map_or(avail, |cl| cl.min(avail)).min(max_raw);
    if body_offset > 0 && body_len > 0 {
        raw.copy_within(body_offset..body_offset + body_len, 0);
    }
    raw.truncate(body_len);
}

/// Returns the longest UTF-8 prefix slice of `text` containing at most `max_chars` Unicode scalar
/// values without allocating.
#[inline]
pub fn truncate_utf8_chars_prefix(text: &str, max_chars: usize) -> &str {
    if text.len() <= max_chars {
        return text;
    }
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

#[inline]
fn is_snapshot_image_base(slot: &SnapshotStoreSlot) -> bool {
    slot.app_key.starts_with("base:") && !slot.app_key.starts_with("base:@")
}

#[inline]
const fn snapshot_slot_bytes(key_len: usize) -> usize {
    2 + key_len + 5 * 8 + 2 * 4 + 1
}

fn snapshot_system_mark(key: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(b"used ");
    h.update(key.as_bytes());
    h.finalize()
        .first_chunk()
        .map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

/// Read-only, zero-allocation probe matching `index.clone().free_place(capacity, most_bytes, key,
/// system).is_some()` bit-for-bit without cloning [`SnapshotStoreIndex`].
pub fn snapshot_index_can_free_place(
    index: &SnapshotStoreIndex,
    capacity_bytes: u64,
    most_bytes: u64,
    key: &str,
    system: bool,
) -> bool {
    if key == linux_base::KEY && index.slots.iter().any(is_snapshot_image_base) {
        return false;
    }
    let mut alive_count = 0usize;
    let mut slots_bytes = 0usize;
    for slot in &index.slots {
        if system || slot.app_key != key {
            alive_count += 1;
            slots_bytes +=
                snapshot_slot_bytes(slot.app_key.len()) + program_note::bytes(slot.app_key.len());
        }
    }
    if alive_count >= MAX_SNAPSHOT_STORE_SLOTS {
        return false;
    }
    if alive_count >= OLD_STORE_SLOTS {
        let clean_len = if system {
            let used = snapshot_system_mark(key);
            index
                .clean
                .iter()
                .filter(|&&m| m != used)
                .count()
                .min(MAX_CLEAN_MARKS - 1)
                + 1
        } else if index.clean.is_empty() {
            0
        } else {
            let mark = kept_memory::mark(key);
            index.clean.len() - usize::from(index.clean.contains(&mark))
        };
        let marks = CLEAN_MAGIC_LEN + 2 + clean_len * 8;
        let max_entry = snapshot_slot_bytes(SNAP_MAX_KEY) + program_note::bytes(SNAP_MAX_KEY);
        if marks + slots_bytes + max_entry
            > SNAPSHOT_STORE_INDEX_BYTES - SNAP_INDEX_HEAD - SNAP_INDEX_TAIL
        {
            return false;
        }
    }
    let allow_reuse = (!system).then_some(key);
    index
        .find_free_region(capacity_bytes, most_bytes, allow_reuse)
        .is_some()
}

/// Stack-backed set of prepared snapshot keys avoiding heap `Vec<String>` cloning during
/// `make_room(Rank::Person)` unless total key bytes exceed 512 B or count exceeds 32.
pub struct StackPreparedKeys {
    buf: [u8; STACK_PREPARED_BYTES],
    used: usize,
    spans: [(u16, u16); STACK_PREPARED_SLOTS],
    count: usize,
    overflow: Vec<String>,
}

impl Default for StackPreparedKeys {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StackPreparedKeys {
    /// Creates an empty stack key set with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0; STACK_PREPARED_BYTES],
            used: 0,
            spans: [(0, 0); STACK_PREPARED_SLOTS],
            count: 0,
            overflow: Vec::new(),
        }
    }

    /// Clears all stored keys while retaining any overflow buffer capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.used = 0;
        self.count = 0;
        self.overflow.clear();
    }

    /// Inserts a key string slice into stack storage (or spills cleanly to `overflow`).
    #[inline]
    pub fn push(&mut self, key: &str) {
        let kb = key.as_bytes();
        if self.count < STACK_PREPARED_SLOTS && self.used + kb.len() <= STACK_PREPARED_BYTES {
            let start = self.used;
            self.buf[start..start + kb.len()].copy_from_slice(kb);
            self.spans[self.count] = (start as u16, kb.len() as u16);
            self.used += kb.len();
            self.count += 1;
        } else {
            self.overflow.push(String::from(key));
        }
    }

    /// Returns `true` if `key` is stored in this set.
    #[inline]
    pub fn contains(&self, key: &str) -> bool {
        let kb = key.as_bytes();
        for &(start, len) in &self.spans[..self.count] {
            let s = usize::from(start);
            let l = usize::from(len);
            if &self.buf[s..s + l] == kb {
                return true;
            }
        }
        self.overflow.iter().any(|s| s == key)
    }

    /// Populates `self` from `notes` where `note.prepared` is `true`.
    #[inline]
    pub fn collect_prepared(&mut self, notes: &[program_note::ProgramNote]) {
        self.clear();
        for note in notes {
            if note.prepared {
                self.push(&note.key);
            }
        }
    }
}
