//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers for `cranos-kernel`'s prepared-program,
//! NVMe bulk, snapshot-store, isolated Ring-3 worker, PCI passthrough, HWIDs, USB sticks, TLS 1.3,
//! Wi-Fi service, and native toolchain modules (Stream 313).
//!
//! Every JSON formatter provides a non-clearing `append_*_into` entry point so callers can embed
//! objects inside larger payloads without clobbering existing prefixes.

#![forbid(unsafe_code)]

use alloc::string::String;

use crate::kernel_apps_bridge_hotpath::StickStatusEntry;
use crate::kernel_zim_config_hotpath::{PrepareJobView, parse_toolchain_scan_request_into};
use crate::toolchain::{Id, digest};

const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Inline stack capacity for `app:{slot}` snapshot cache keys (`156` key bytes + `"app:"`).
pub const SNAPSHOT_CACHE_NAME_STACK_CAP: usize = 160;

/// Zero-allocation stack-backed snapshot cache key (`"app:{slot}"` or `"base:..."`), falling back
/// to the heap only for keys exceeding `SNAPSHOT_CACHE_NAME_STACK_CAP` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SnapshotCacheNameBuf {
    /// Key stored inline on the stack with zero heap allocations.
    Stack {
        /// Valid UTF-8 bytes in `0..len`.
        buf: [u8; SNAPSHOT_CACHE_NAME_STACK_CAP],
        /// Active UTF-8 byte length.
        len: usize,
    },
    /// Fallback heap allocation for unusually long snapshot keys.
    Heap(String),
}

impl SnapshotCacheNameBuf {
    /// Builds the exact cache key matching [`crate::vm_snapshot::cache_name`] without heap
    /// allocation whenever the resulting key fits in `SNAPSHOT_CACHE_NAME_STACK_CAP` bytes.
    #[inline]
    pub fn from_slot(slot: &str) -> Self {
        let prefix = if slot.starts_with("base:") {
            ""
        } else {
            "app:"
        };
        let total = prefix.len().saturating_add(slot.len());
        if total <= SNAPSHOT_CACHE_NAME_STACK_CAP {
            let mut buf = [0u8; SNAPSHOT_CACHE_NAME_STACK_CAP];
            buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
            buf[prefix.len()..total].copy_from_slice(slot.as_bytes());
            Self::Stack { buf, len: total }
        } else {
            let mut out = String::with_capacity(total);
            out.push_str(prefix);
            out.push_str(slot);
            Self::Heap(out)
        }
    }

    /// Returns the formatted cache key slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Stack { buf, len } => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
            Self::Heap(s) => s.as_str(),
        }
    }

    /// Returns `true` when stored completely inline on the stack.
    #[inline]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Stack { .. })
    }
}

#[inline]
fn push_dec_u64(out: &mut String, mut val: u64) {
    if val < 10 {
        out.push((b'0' + val as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while val >= 100 {
        let rem = ((val % 100) as usize) * 2;
        val /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if val >= 10 {
        let rem = (val as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + val as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x08 => "\\b",
            0x0C => "\\f",
            0x00..=0x1F => {
                if clean_start < i {
                    out.push_str(&s[clean_start..i]);
                }
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let mut ubuf = *b"\\u0000";
                ubuf[4] = HEX[(b >> 4) as usize];
                ubuf[5] = HEX[(b & 0xF) as usize];
                if let Ok(u) = core::str::from_utf8(&ubuf) {
                    out.push_str(u);
                }
                clean_start = i + 1;
                continue;
            }
            _ => continue,
        };
        if clean_start < i {
            out.push_str(&s[clean_start..i]);
        }
        out.push_str(esc);
        clean_start = i + 1;
    }
    if clean_start < bytes.len() {
        out.push_str(&s[clean_start..]);
    }
    out.push('"');
}

#[inline]
fn push_opt_json_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

/// Appends the complete `prepare::status_json` object into `out` without clearing `out`.
pub fn append_prepare_status_json_into<'a>(
    out: &mut String,
    now: Option<PrepareJobView<'_>>,
    tried: impl Iterator<Item = &'a str>,
) {
    out.push_str("{\"now\":");
    match now {
        None => out.push_str("null"),
        Some(job) => {
            out.push_str("{\"app_key\":");
            push_json_str(out, job.app_key);
            out.push_str(",\"step\":");
            push_json_str(out, job.step);
            out.push_str(",\"surface\":");
            push_dec_u64(out, job.surface);
            out.push('}');
        }
    }
    out.push_str(",\"tried\":[");
    for (i, key) in tried.enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, key);
    }
    out.push_str("]}");
}

/// Clears `out` and writes the complete `prepare::status_json` object.
pub fn write_prepare_status_json_into<'a>(
    out: &mut String,
    now: Option<PrepareJobView<'_>>,
    tried: impl Iterator<Item = &'a str>,
) {
    out.clear();
    append_prepare_status_json_into(out, now, tried);
}

/// Appends a single stick status entry JSON object into `out` (prefixing `,` when `!first`).
pub fn append_stick_status_entry_json_into(
    out: &mut String,
    first: bool,
    e: &StickStatusEntry<'_>,
) {
    if !first {
        out.push(',');
    }
    out.push_str("{\"vol\":");
    push_json_str(out, e.vol);
    out.push_str(",\"title\":");
    push_json_str(out, e.title);
    out.push_str(",\"fs\":");
    push_opt_json_str(out, e.fs);
    out.push_str(",\"mib\":");
    match e.mib {
        Some(v) => push_dec_u64(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"open\":");
    out.push_str(if e.open { "true" } else { "false" });
    out.push_str(",\"ends\":");
    out.push_str(if e.ends { "true" } else { "false" });
    out.push_str(",\"ready\":");
    out.push_str(if e.ready { "true" } else { "false" });
    out.push_str(",\"rw\":");
    out.push_str(if e.rw { "true" } else { "false" });
    out.push_str(",\"why\":");
    push_opt_json_str(out, e.why);
    out.push('}');
}

/// Appends the complete `{"sticks":[...]}` JSON object directly from an iterator without
/// clearing `out` and without allocating an intermediate `Vec<StickStatusEntry>`.
pub fn append_sticks_status_json_stream_into<'a>(
    out: &mut String,
    entries: impl Iterator<Item = StickStatusEntry<'a>>,
) {
    out.push_str("{\"sticks\":[");
    for (i, entry) in entries.enumerate() {
        append_stick_status_entry_json_into(out, i == 0, &entry);
    }
    out.push_str("]}");
}

/// Clears `out` and streams `{"sticks":[...]}` directly from an iterator without allocating
/// an intermediate `Vec<StickStatusEntry>`.
pub fn write_sticks_status_json_stream_into<'a>(
    out: &mut String,
    entries: impl Iterator<Item = StickStatusEntry<'a>>,
) {
    out.clear();
    append_sticks_status_json_stream_into(out, entries);
}

/// Returns `true` when an NVMe bulk transfer must fall back to queue 1 (avoiding premature
/// `Arc<Buffer>` cloning on queue-2 backpressure).
#[inline]
pub const fn nvme_bulk_should_use_first_queue(
    bulk_works: bool,
    has_data: bool,
    has_place: bool,
) -> bool {
    !bulk_works || (has_data && !has_place)
}

/// Returns `true` when queue 2 has room for another bulk command under `share`.
#[inline]
pub const fn nvme_bulk_has_queue_room(in_flight: usize, share: usize) -> bool {
    in_flight < share
}

/// Computes the exact bounded read length for one TLS 1.3 record read so decryption never
/// over-reads past `max_bytes`.
#[inline]
pub const fn tls_bounded_read_cap(out_len: usize, max_bytes: usize, chunk_cap: usize) -> usize {
    let rem = max_bytes.saturating_sub(out_len);
    if rem < chunk_cap { rem } else { chunk_cap }
}

/// Canonical `Debug` label for `embedded_io::ErrorKind` variants used by `tls.rs::TcpIoErr`
/// without invoking `core::fmt::Debug`.
#[inline]
pub const fn tcp_io_error_kind_label(kind_tag: u8) -> &'static str {
    match kind_tag {
        0 => "Other",
        1 => "NotFound",
        2 => "PermissionDenied",
        3 => "ConnectionRefused",
        4 => "ConnectionReset",
        5 => "ConnectionAborted",
        6 => "NotConnected",
        7 => "AddrInUse",
        8 => "AddrNotAvailable",
        9 => "BrokenPipe",
        10 => "AlreadyExists",
        11 => "InvalidInput",
        12 => "InvalidData",
        13 => "TimedOut",
        14 => "Interrupted",
        15 => "Unsupported",
        16 => "OutOfMemory",
        17 => "WriteZero",
        _ => "Other",
    }
}

/// Appends `"tcp io error: <Kind>"` into `out` without clearing `out` or invoking `core::fmt`.
#[inline]
pub fn append_tcp_io_error_into(out: &mut String, kind_tag: u8) {
    out.push_str("tcp io error: ");
    out.push_str(tcp_io_error_kind_label(kind_tag));
}

/// Validates a Ring-3 worker path length before copying user bytes into reusable `io_scratch`.
#[inline]
pub fn validate_worker_path_len(len: u64, max_len: usize, err_too_long: i64) -> Result<usize, i64> {
    let n = usize::try_from(len).map_err(|_| err_too_long)?;
    if n > max_len {
        return Err(err_too_long);
    }
    Ok(n)
}

/// Returns `true` when an HWIDs database has no loaded text so lookups can fail fast with zero
/// heap allocations.
#[inline]
pub const fn hwids_db_is_empty(text: &str) -> bool {
    text.is_empty()
}

/// Parsed toolchain scan request carrying the decoded 32-byte manifest SHA-256 [`Id`] and an
/// optional inline 40-byte commit hash (zero heap allocations when `commit` is absent or stack-fit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolchainScanFast {
    /// Verified 32-byte SHA-256 manifest pin.
    pub pin: Id,
    /// Optional expected commit string, if present in the JSON payload.
    pub commit: Option<String>,
}

/// Parses a `toolchain::start` JSON payload (`{"sha256":"...","commit":"..."}`), using a
/// zero-allocation stack fast path for standard unescaped JSON objects and falling back to
/// [`parse_toolchain_scan_request_into`] for escaped strings or arbitrary extra keys.
pub fn parse_toolchain_scan_request_fast(
    body: &str,
) -> Result<ParsedToolchainScanFast, &'static str> {
    if let Some(fast) = try_parse_toolchain_scan_fast_stack(body) {
        return fast;
    }
    let mut sha = String::with_capacity(64);
    let mut commit_buf = String::new();
    let has_commit = parse_toolchain_scan_request_into(body, &mut sha, &mut commit_buf)?;
    let pin = digest(&sha)?;
    Ok(ParsedToolchainScanFast {
        pin,
        commit: has_commit.then_some(commit_buf),
    })
}

fn try_parse_toolchain_scan_fast_stack(
    body: &str,
) -> Option<Result<ParsedToolchainScanFast, &'static str>> {
    let b = body.as_bytes();
    let mut i = skip_ws_bytes(b, 0);
    if b.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws_bytes(b, i + 1);
    if b.get(i) == Some(&b'}') {
        i = skip_ws_bytes(b, i + 1);
        if i != b.len() {
            return Some(Err("invalid scan request"));
        }
        return Some(Err("missing manifest SHA-256"));
    }

    let mut sha_slice: Option<&str> = None;
    let mut commit_slice: Option<&str> = None;

    loop {
        let (key, next_i) = parse_plain_json_str(body, i)?;
        i = skip_ws_bytes(b, next_i);
        if b.get(i) != Some(&b':') {
            return Some(Err("invalid scan request"));
        }
        i = skip_ws_bytes(b, i + 1);
        match key {
            "sha256" => {
                let (val, after) = parse_plain_json_str(body, i)?;
                sha_slice = Some(val);
                i = after;
            }
            "commit" => {
                let (val, after) = parse_plain_json_str(body, i)?;
                commit_slice = Some(val);
                i = after;
            }
            _ => return None,
        }
        i = skip_ws_bytes(b, i);
        match b.get(i) {
            Some(&b',') => {
                i = skip_ws_bytes(b, i + 1);
            }
            Some(&b'}') => {
                i = skip_ws_bytes(b, i + 1);
                if i != b.len() {
                    return Some(Err("invalid scan request"));
                }
                break;
            }
            _ => return Some(Err("invalid scan request")),
        }
    }

    let Some(sha_str) = sha_slice else {
        return Some(Err("missing manifest SHA-256"));
    };
    let pin = match digest(sha_str) {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    Some(Ok(ParsedToolchainScanFast {
        pin,
        commit: commit_slice.map(String::from),
    }))
}

#[inline]
fn skip_ws_bytes(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline]
fn parse_plain_json_str(body: &str, i: usize) -> Option<(&str, usize)> {
    let b = body.as_bytes();
    if b.get(i) != Some(&b'"') {
        return None;
    }
    let start = i + 1;
    let mut cur = start;
    while cur < b.len() {
        let ch = b[cur];
        if ch == b'"' {
            return Some((&body[start..cur], cur + 1));
        }
        if ch == b'\\' || ch < 0x20 {
            return None;
        }
        cur += 1;
    }
    None
}
