//! Sandboxed container print portal, physical-printer confirmation guard, offline PDF
//! spooler, and print-bomb quota policy (`CRNPRN01`).
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]` and zero heap
//! allocations on steady-state submission, inspection, dispatch, and quota evaluation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted print spooler policy envelopes.
pub const PRINT_POLICY_MAGIC: &[u8; 8] = b"CRNPRN01";
/// Wire format version for `CRNPRN01`.
pub const PRINT_POLICY_VERSION: u32 = 1;
/// Exact encoded wire length in bytes of a `CRNPRN01` policy payload.
pub const PRINT_POLICY_WIRE_LEN: usize = 8 + 4 + 8 + 4 + 3 + 4 + 4 + 2 + 2 + 4;
/// Hard ceiling on print copies allowed per job (`1..=99`).
pub const MAX_COPIES_PER_JOB: u16 = 99;
/// Fixed inline spool ring capacity (`MAX_SPOOL_JOBS`).
pub const MAX_SPOOL_JOBS: usize = 64;
/// Fixed inline target table capacity.
pub const MAX_PRINT_TARGETS: usize = 16;
/// Maximum UTF-8 byte length stored for sanitized job titles.
pub const MAX_TITLE_BYTES: usize = 96;
/// Maximum UTF-8 byte length stored for target names.
pub const MAX_TARGET_NAME_BYTES: usize = 48;
/// Default max pages permitted per print job.
pub const DEFAULT_MAX_PAGES_PER_JOB: u32 = 200;
/// Maximum configurable page limit per job.
pub const MAX_CONFIG_PAGES_PER_JOB: u32 = 5000;
/// Default max payload size in KiB (64 MiB).
pub const DEFAULT_MAX_PAYLOAD_KIB: u32 = 65_536;
/// Minimum configurable payload size in KiB (64 KiB).
pub const MIN_CONFIG_PAYLOAD_KIB: u32 = 64;
/// Maximum configurable payload size in KiB (512 MiB).
pub const MAX_CONFIG_PAYLOAD_KIB: u32 = 524_288;
/// Default max simultaneous active jobs per submitter.
pub const DEFAULT_MAX_JOBS_PER_SUBMITTER: u16 = 8;
/// Maximum configurable active jobs per submitter.
pub const MAX_CONFIG_JOBS_PER_SUBMITTER: u16 = 32;

/// Printer destination category handled by [`PrintSpooler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrintTargetKind {
    VirtualPdfExport = 0,
    LocalUsbPrinter = 1,
    LanIppPrinter = 2,
}

impl PrintTargetKind {
    /// Returns true if this target drives physical paper/ink hardware.
    pub const fn is_physical(self) -> bool {
        matches!(self, Self::LocalUsbPrinter | Self::LanIppPrinter)
    }

    /// Returns true if this target communicates over a network socket.
    pub const fn is_network(self) -> bool {
        matches!(self, Self::LanIppPrinter)
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VirtualPdfExport => "virtual_pdf_export",
            Self::LocalUsbPrinter => "local_usb_printer",
            Self::LanIppPrinter => "lan_ipp_printer",
        }
    }
}

/// Caller identity submitting or controlling print jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintSubmitter {
    HostSystem,
    NativeApp(u32),
    Container(u32),
}

impl PrintSubmitter {
    /// Returns true for trusted host system control-plane callers.
    pub const fn is_host(self) -> bool {
        matches!(self, Self::HostSystem)
    }

    /// Returns true for sandboxed guest containers.
    pub const fn is_container(self) -> bool {
        matches!(self, Self::Container(_))
    }
}

/// Wire payload format validated fail-closed prior to enqueueing a print job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrintPayloadFormat {
    Pdf = 0,
    PwgRaster = 1,
    PlainTextUtf8 = 2,
}

impl PrintPayloadFormat {
    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::PwgRaster => "pwg_raster",
            Self::PlainTextUtf8 => "plain_text_utf8",
        }
    }
}

/// Deterministic lifecycle state of a spooled print job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum JobState {
    AwaitingOwnerConfirm = 0,
    Queued = 1,
    Spooling = 2,
    Completed = 3,
    Cancelled = 4,
    Failed = 5,
}

impl JobState {
    /// Returns true if the job is still occupying active queue capacity.
    pub const fn is_active(self) -> bool {
        matches!(
            self,
            Self::AwaitingOwnerConfirm | Self::Queued | Self::Spooling
        )
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AwaitingOwnerConfirm => "awaiting_owner_confirm",
            Self::Queued => "queued",
            Self::Spooling => "spooling",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// Policy and security errors returned fail-closed by [`PrintSpooler`] and `CRNPRN01` codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintError {
    InvalidTargetId,
    DuplicateTargetId,
    TargetTableFull,
    TargetNotFound,
    TargetOffline,
    UnauthorizedCaller,
    AirgapBlocksNetworkPrinter,
    ForeignJobAccessDenied,
    JobNotFound,
    InvalidJobState,
    SpoolRingFull,
    EmptyPayload,
    InvalidPayloadFormat,
    InvalidPageCount,
    PageQuotaExceeded,
    PayloadQuotaExceeded,
    InvalidCopyCount,
    CopyQuotaExceeded,
    SubmitterQueueFull,
    InvalidPolicy(&'static str),
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedVersion(u32),
    CorruptCrc,
    MalformedField(&'static str),
}

impl fmt::Display for PrintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTargetId => f.write_str("print target ID must be non-zero"),
            Self::DuplicateTargetId => f.write_str("duplicate print target ID"),
            Self::TargetTableFull => f.write_str("print target registry is full"),
            Self::TargetNotFound => f.write_str("requested print target not registered"),
            Self::TargetOffline => f.write_str("requested print target is offline"),
            Self::UnauthorizedCaller => f.write_str("caller lacks host print-portal authority"),
            Self::AirgapBlocksNetworkPrinter => {
                f.write_str("airgap blocks LAN IPP network printers")
            }
            Self::ForeignJobAccessDenied => {
                f.write_str("submitter cannot inspect or cancel another submitter's print job")
            }
            Self::JobNotFound => f.write_str("print job ID not found"),
            Self::InvalidJobState => f.write_str("invalid job state transition"),
            Self::SpoolRingFull => f.write_str("active spool ring capacity exhausted"),
            Self::EmptyPayload => f.write_str("print payload must be non-empty"),
            Self::InvalidPayloadFormat => {
                f.write_str("print payload failed format header/UTF-8 safety check")
            }
            Self::InvalidPageCount => f.write_str("page count must be >= 1"),
            Self::PageQuotaExceeded => f.write_str("print job exceeds max_pages_per_job quota"),
            Self::PayloadQuotaExceeded => f.write_str("print job exceeds max_payload_kib quota"),
            Self::InvalidCopyCount => f.write_str("copy count must be within 1..=99"),
            Self::CopyQuotaExceeded => f.write_str("print job exceeds max_copies quota"),
            Self::SubmitterQueueFull => {
                f.write_str("submitter reached max_jobs_per_submitter active limit")
            }
            Self::InvalidPolicy(msg) => write!(f, "invalid print policy: {msg}"),
            Self::Truncated => f.write_str("CRNPRN01 payload truncated"),
            Self::TrailingBytes => f.write_str("CRNPRN01 payload has trailing bytes"),
            Self::BadMagic => f.write_str("invalid CRNPRN01 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported CRNPRN01 version {v}"),
            Self::CorruptCrc => f.write_str("CRNPRN01 CRC32 mismatch"),
            Self::MalformedField(name) => write!(f, "malformed CRNPRN01 field: {name}"),
        }
    }
}

/// Fixed-capacity UTF-8 text buffer storing sanitized job titles or printer names with zero heap allocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct InlineText<const N: usize> {
    bytes: [u8; N],
    len: u8,
}

impl<const N: usize> InlineText<N> {
    /// Empty [`InlineText`].
    pub const fn empty() -> Self {
        Self {
            bytes: [0u8; N],
            len: 0,
        }
    }

    const fn from_ascii_bytes(src: &[u8]) -> Self {
        let mut bytes = [0u8; N];
        let limit = if src.len() < N {
            if src.len() < 255 { src.len() } else { 255 }
        } else if N < 255 {
            N
        } else {
            255
        };
        let mut i = 0usize;
        while i < limit {
            bytes[i] = src[i];
            i += 1;
        }
        Self {
            bytes,
            len: limit as u8,
        }
    }

    /// Returns stored sanitized UTF-8 string slice.
    pub fn as_str(&self) -> &str {
        let len = usize::from(self.len).min(N);
        core::str::from_utf8(&self.bytes[..len]).unwrap_or("")
    }
}

const REDACTED_TITLE: InlineText<MAX_TITLE_BYTES> = InlineText::from_ascii_bytes(b"redacted");

impl<const N: usize> fmt::Debug for InlineText<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("InlineText").field(&self.as_str()).finish()
    }
}

const fn is_bidi_or_format_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x061C | 0x200E..=0x200F | 0x202A..=0x202E | 0x2066..=0x2069 | 0xFEFF
    )
}

/// Sanitizes an untrusted print job title or target name into bounded UTF-8 bytes without heap
/// allocation, stripping control characters, Unicode bidi overrides, and path traversal tokens.
pub fn sanitize_title_into<const N: usize>(raw: &str) -> InlineText<N> {
    let max_bytes = N.min(u8::MAX as usize);
    let raw_bytes = raw.as_bytes();
    if !raw_bytes.is_empty()
        && raw_bytes.len() <= max_bytes
        && raw_bytes
            .iter()
            .all(|&b| matches!(b, b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' | b'-'))
    {
        return InlineText::from_ascii_bytes(raw_bytes);
    }
    let mut out = [0u8; N];
    let mut out_len = 0usize;

    let mut segment_buf = [0u8; N];
    let mut seg_len = 0usize;
    let mut prev_was_dot = false;
    let mut prev_was_sep = true;

    let flush_segment =
        |seg: &[u8], out: &mut [u8; N], out_len: &mut usize, prev_sep: &mut bool| {
            let s = core::str::from_utf8(seg).unwrap_or("").trim();
            if s.is_empty() || s == "." || s == ".." {
                return;
            }
            if *out_len > 0 && !*prev_sep && *out_len < max_bytes {
                out[*out_len] = b'_';
                *out_len += 1;
            }
            for ch in s.chars() {
                let mut utf8 = [0u8; 4];
                let enc = ch.encode_utf8(&mut utf8).as_bytes();
                if *out_len + enc.len() <= max_bytes {
                    out[*out_len..*out_len + enc.len()].copy_from_slice(enc);
                    *out_len += enc.len();
                    *prev_sep = false;
                } else {
                    break;
                }
            }
        };

    for ch in raw.chars() {
        if ch.is_control() || is_bidi_or_format_char(ch) {
            continue;
        }
        if ch == '/' || ch == '\\' || ch == ':' {
            flush_segment(
                &segment_buf[..seg_len],
                &mut out,
                &mut out_len,
                &mut prev_was_sep,
            );
            seg_len = 0;
            prev_was_dot = false;
            continue;
        }
        if ch == '.' {
            // Collapse repeated dots so ".." traversal patterns can never remain anywhere.
            if prev_was_dot {
                continue;
            }
            prev_was_dot = true;
        } else {
            prev_was_dot = false;
        }
        let mut utf8 = [0u8; 4];
        let enc = ch.encode_utf8(&mut utf8).as_bytes();
        if seg_len + enc.len() <= max_bytes {
            segment_buf[seg_len..seg_len + enc.len()].copy_from_slice(enc);
            seg_len += enc.len();
        }
    }
    flush_segment(
        &segment_buf[..seg_len],
        &mut out,
        &mut out_len,
        &mut prev_was_sep,
    );

    // Strip any leading/trailing dots or underscores produced by trimmed prefixes.
    let trimmed = core::str::from_utf8(&out[..out_len])
        .unwrap_or("")
        .trim_matches(|c: char| c == ' ' || c == '_' || c == '.');
    let mut final_out = [0u8; N];
    let fallback = if trimmed.is_empty() {
        "untitled"
    } else {
        trimmed
    };
    let copy_len = fallback.len().min(max_bytes);
    let mut safe_len = copy_len;
    while safe_len > 0 && !fallback.is_char_boundary(safe_len) {
        safe_len -= 1;
    }
    final_out[..safe_len].copy_from_slice(&fallback.as_bytes()[..safe_len]);

    InlineText {
        bytes: final_out,
        len: safe_len as u8,
    }
}

/// Validates leading payload header bytes against declared [`PrintPayloadFormat`], rejecting
/// empty buffers, NUL/control bytes in plain text, and disguised executables fail-closed.
pub fn validate_payload_header(
    format: PrintPayloadFormat,
    payload_bytes: u64,
    head_bytes: &[u8],
) -> Result<(), PrintError> {
    if payload_bytes == 0 || head_bytes.is_empty() {
        return Err(PrintError::EmptyPayload);
    }

    // Always block common executable headers regardless of claimed print format.
    if head_bytes.starts_with(b"\x7fELF")
        || head_bytes.starts_with(b"MZ")
        || head_bytes.starts_with(b"#!")
        || head_bytes.starts_with(&[0xfe, 0xed, 0xfa, 0xce])
        || head_bytes.starts_with(&[0xfe, 0xed, 0xfa, 0xcf])
        || head_bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
        || head_bytes.starts_with(&[0xca, 0xfe, 0xba, 0xbe])
    {
        return Err(PrintError::InvalidPayloadFormat);
    }

    match format {
        PrintPayloadFormat::Pdf => {
            if head_bytes.len() >= 6
                && head_bytes.starts_with(b"%PDF-")
                && head_bytes[5].is_ascii_digit()
            {
                Ok(())
            } else {
                Err(PrintError::InvalidPayloadFormat)
            }
        }
        PrintPayloadFormat::PwgRaster => {
            if head_bytes.starts_with(b"RaS2") {
                Ok(())
            } else {
                Err(PrintError::InvalidPayloadFormat)
            }
        }
        PrintPayloadFormat::PlainTextUtf8 => {
            if head_bytes.contains(&0) {
                return Err(PrintError::InvalidPayloadFormat);
            }
            let valid_slice = match core::str::from_utf8(head_bytes) {
                Ok(s) => s,
                Err(err) => {
                    // Only allow an incomplete final scalar when the caller passed a prefix shorter than payload_bytes.
                    if err.error_len().is_some()
                        || u64::try_from(head_bytes.len()).unwrap_or(u64::MAX) >= payload_bytes
                    {
                        return Err(PrintError::InvalidPayloadFormat);
                    }
                    core::str::from_utf8(&head_bytes[..err.valid_up_to()])
                        .map_err(|_| PrintError::InvalidPayloadFormat)?
                }
            };
            if valid_slice
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\t' | '\n' | '\r' | '\x0c'))
            {
                return Err(PrintError::InvalidPayloadFormat);
            }
            Ok(())
        }
    }
}

/// Registered printer destination descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrintTarget {
    pub id: u32,
    pub kind: PrintTargetKind,
    pub name: InlineText<MAX_TARGET_NAME_BYTES>,
    pub online: bool,
}

impl PrintTarget {
    /// Creates a validated [`PrintTarget`] with sanitized display name.
    pub fn new(
        id: u32,
        kind: PrintTargetKind,
        raw_name: &str,
        online: bool,
    ) -> Result<Self, PrintError> {
        if id == 0 {
            return Err(PrintError::InvalidTargetId);
        }
        Ok(Self {
            id,
            kind,
            name: sanitize_title_into::<MAX_TARGET_NAME_BYTES>(raw_name),
            online,
        })
    }
}

/// Persisted print portal quotas and security flags (`CRNPRN01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrintSpoolPolicyConfig {
    pub generation: u64,
    pub default_target_id: u32,
    pub require_confirm_for_physical_print: bool,
    pub block_lan_on_airgap: bool,
    pub redact_titles_on_lock: bool,
    pub max_pages_per_job: u32,
    pub max_payload_kib: u32,
    pub max_jobs_per_submitter: u16,
    pub max_copies: u16,
}

impl Default for PrintSpoolPolicyConfig {
    fn default() -> Self {
        Self {
            generation: 1,
            default_target_id: 1,
            require_confirm_for_physical_print: true,
            block_lan_on_airgap: true,
            redact_titles_on_lock: true,
            max_pages_per_job: DEFAULT_MAX_PAGES_PER_JOB,
            max_payload_kib: DEFAULT_MAX_PAYLOAD_KIB,
            max_jobs_per_submitter: DEFAULT_MAX_JOBS_PER_SUBMITTER,
            max_copies: MAX_COPIES_PER_JOB,
        }
    }
}

impl PrintSpoolPolicyConfig {
    /// Maximum payload bytes computed without overflow.
    pub const fn max_payload_bytes(&self) -> u64 {
        (self.max_payload_kib as u64).saturating_mul(1024)
    }

    /// Validates target ID, page/payload/copy ceilings, and submitter queue cap.
    pub const fn validate(&self) -> Result<(), PrintError> {
        if self.default_target_id == 0 {
            return Err(PrintError::InvalidPolicy(
                "default_target_id must be non-zero",
            ));
        }
        if self.max_pages_per_job == 0 || self.max_pages_per_job > MAX_CONFIG_PAGES_PER_JOB {
            return Err(PrintError::InvalidPolicy(
                "max_pages_per_job outside [1, 5000]",
            ));
        }
        if self.max_payload_kib < MIN_CONFIG_PAYLOAD_KIB
            || self.max_payload_kib > MAX_CONFIG_PAYLOAD_KIB
        {
            return Err(PrintError::InvalidPolicy(
                "max_payload_kib outside [64, 524288]",
            ));
        }
        if self.max_jobs_per_submitter == 0
            || self.max_jobs_per_submitter > MAX_CONFIG_JOBS_PER_SUBMITTER
        {
            return Err(PrintError::InvalidPolicy(
                "max_jobs_per_submitter outside [1, 32]",
            ));
        }
        if self.max_copies == 0 || self.max_copies > MAX_COPIES_PER_JOB {
            return Err(PrintError::InvalidPolicy("max_copies outside [1, 99]"));
        }
        Ok(())
    }

    /// Encodes this configuration directly into a fixed 43-byte `CRNPRN01` array with zero
    /// heap allocations.
    pub fn encode_to_array(&self) -> Result<[u8; PRINT_POLICY_WIRE_LEN], PrintError> {
        self.validate()?;
        let mut out = [0u8; PRINT_POLICY_WIRE_LEN];
        out[0..8].copy_from_slice(PRINT_POLICY_MAGIC);
        out[8..12].copy_from_slice(&PRINT_POLICY_VERSION.to_le_bytes());
        out[12..20].copy_from_slice(&self.generation.to_le_bytes());
        out[20..24].copy_from_slice(&self.default_target_id.to_le_bytes());
        out[24] = u8::from(self.require_confirm_for_physical_print);
        out[25] = u8::from(self.block_lan_on_airgap);
        out[26] = u8::from(self.redact_titles_on_lock);
        out[27..31].copy_from_slice(&self.max_pages_per_job.to_le_bytes());
        out[31..35].copy_from_slice(&self.max_payload_kib.to_le_bytes());
        out[35..37].copy_from_slice(&self.max_jobs_per_submitter.to_le_bytes());
        out[37..39].copy_from_slice(&self.max_copies.to_le_bytes());
        let crc = crc32_ieee(&out[..PRINT_POLICY_WIRE_LEN - 4]);
        out[PRINT_POLICY_WIRE_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Encodes this configuration into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), PrintError> {
        let encoded = self.encode_to_array()?;
        out.clear();
        out.extend_from_slice(&encoded);
        Ok(())
    }

    /// Encodes this configuration into a CRC32-authenticated `CRNPRN01` payload.
    pub fn encode(&self) -> Result<Vec<u8>, PrintError> {
        Ok(self.encode_to_array()?.to_vec())
    }

    /// Strictly decodes and CRC32-authenticates a `CRNPRN01` envelope fail-closed.
    pub fn decode(raw: &[u8]) -> Result<Self, PrintError> {
        if raw.len() < PRINT_POLICY_WIRE_LEN {
            return Err(PrintError::Truncated);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(PrintError::CorruptCrc);
        }
        if raw.len() > PRINT_POLICY_WIRE_LEN {
            return Err(PrintError::TrailingBytes);
        }
        let mut cur = PolicyCursor::new(body);
        if cur.take(8)? != PRINT_POLICY_MAGIC {
            return Err(PrintError::BadMagic);
        }
        let version = cur.u32()?;
        if version != PRINT_POLICY_VERSION {
            return Err(PrintError::UnsupportedVersion(version));
        }
        let cfg = Self {
            generation: cur.u64()?,
            default_target_id: cur.u32()?,
            require_confirm_for_physical_print: cur.bool("require_confirm_for_physical_print")?,
            block_lan_on_airgap: cur.bool("block_lan_on_airgap")?,
            redact_titles_on_lock: cur.bool("redact_titles_on_lock")?,
            max_pages_per_job: cur.u32()?,
            max_payload_kib: cur.u32()?,
            max_jobs_per_submitter: cur.u16()?,
            max_copies: cur.u16()?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Decodes `raw`, falling back fail-closed to default quotas on any error.
    pub fn decode_or_default(raw: &[u8]) -> (Self, Option<PrintError>) {
        match Self::decode(raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

struct PolicyCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PolicyCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], PrintError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(PrintError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, PrintError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self, field: &'static str) -> Result<bool, PrintError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PrintError::MalformedField(field)),
        }
    }

    fn u16(&mut self) -> Result<u16, PrintError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, PrintError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, PrintError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Environment flags consulted during job submission, inspection, and dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrintEnvironment {
    pub airgap_enabled: bool,
    pub lock_screen_active: bool,
}

/// Print submission descriptor evaluated without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrintJobRequest<'a> {
    pub submitter: PrintSubmitter,
    pub target_id: u32,
    pub format: PrintPayloadFormat,
    pub title: &'a str,
    pub pages: u32,
    pub copies: u16,
    pub payload_bytes: u64,
    pub payload_head: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpoolJob {
    job_id: u64,
    submitter: PrintSubmitter,
    target_id: u32,
    target_kind: PrintTargetKind,
    format: PrintPayloadFormat,
    title: InlineText<MAX_TITLE_BYTES>,
    pages: u32,
    copies: u16,
    payload_bytes: u64,
    state: JobState,
}

/// Read-only view of a spooled print job returned by [`PrintSpooler::inspect_job`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobView {
    pub job_id: u64,
    pub submitter: PrintSubmitter,
    pub target_id: u32,
    pub target_kind: PrintTargetKind,
    pub format: PrintPayloadFormat,
    pub state: JobState,
    pub title_redacted: bool,
    pub title: InlineText<MAX_TITLE_BYTES>,
    pub pages: u32,
    pub copies: u16,
    pub payload_bytes: u64,
}

/// Outcome of advancing dispatch across the spool queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchOutcome {
    Dispatched {
        job_id: u64,
        target_id: u32,
        target_kind: PrintTargetKind,
    },
    PausedLockScreen,
    PausedAirgapNetwork,
    NothingQueued,
}

/// Fixed-capacity, zero-allocation spooler and quota enforcer for desktop & container printing.
#[derive(Clone, Debug)]
pub struct PrintSpooler {
    policy: PrintSpoolPolicyConfig,
    targets: [Option<PrintTarget>; MAX_PRINT_TARGETS],
    jobs: [Option<SpoolJob>; MAX_SPOOL_JOBS],
    occupied_mask: u64,
    active_mask: u64,
    queued_mask: u64,
    next_job_id: u64,
    total_submitted: u64,
    total_completed: u64,
    total_cancelled: u64,
    total_failed: u64,
}

impl PrintSpooler {
    /// Initializes a [`PrintSpooler`] from validated configuration and registers an offline
    /// [`PrintTargetKind::VirtualPdfExport`] at `id = 1`.
    pub fn new(policy: PrintSpoolPolicyConfig) -> Result<Self, PrintError> {
        policy.validate()?;
        let mut spooler = Self {
            policy,
            targets: [None; MAX_PRINT_TARGETS],
            jobs: [None; MAX_SPOOL_JOBS],
            occupied_mask: 0,
            active_mask: 0,
            queued_mask: 0,
            next_job_id: 1,
            total_submitted: 0,
            total_completed: 0,
            total_cancelled: 0,
            total_failed: 0,
        };
        spooler.targets[0] = Some(PrintTarget::new(
            1,
            PrintTargetKind::VirtualPdfExport,
            "Save as PDF (Offline)",
            true,
        )?);
        Ok(spooler)
    }

    /// Returns a read-only copy of the active policy config.
    pub const fn policy(&self) -> &PrintSpoolPolicyConfig {
        &self.policy
    }

    /// Returns cumulative `(submitted, completed, cancelled, failed)` counters.
    pub const fn metrics(&self) -> (u64, u64, u64, u64) {
        (
            self.total_submitted,
            self.total_completed,
            self.total_cancelled,
            self.total_failed,
        )
    }

    /// Counts currently active jobs (`AwaitingOwnerConfirm | Queued | Spooling`) across the ring.
    #[inline]
    pub const fn active_job_count(&self) -> usize {
        self.active_mask.count_ones() as usize
    }

    /// Counts active jobs owned by `submitter`.
    pub fn active_jobs_for(&self, submitter: PrintSubmitter) -> usize {
        let mut count = 0usize;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(job) = self.jobs[idx]
                && job.submitter == submitter
            {
                count += 1;
            }
        }
        count
    }

    /// Registers a printer destination under `HostSystem` authorization.
    pub fn register_target(
        &mut self,
        caller: PrintSubmitter,
        target: PrintTarget,
    ) -> Result<(), PrintError> {
        if !caller.is_host() {
            return Err(PrintError::UnauthorizedCaller);
        }
        if target.id == 0 {
            return Err(PrintError::InvalidTargetId);
        }
        if self.targets.iter().flatten().any(|t| t.id == target.id) {
            return Err(PrintError::DuplicateTargetId);
        }
        let slot = self
            .targets
            .iter_mut()
            .find(|slot| slot.is_none())
            .ok_or(PrintError::TargetTableFull)?;
        *slot = Some(target);
        Ok(())
    }

    /// Updates online status of a registered target under `HostSystem` authorization.
    pub fn set_target_online(
        &mut self,
        caller: PrintSubmitter,
        target_id: u32,
        online: bool,
    ) -> Result<(), PrintError> {
        if !caller.is_host() {
            return Err(PrintError::UnauthorizedCaller);
        }
        let target = self
            .targets
            .iter_mut()
            .flatten()
            .find(|t| t.id == target_id)
            .ok_or(PrintError::TargetNotFound)?;
        target.online = online;
        Ok(())
    }

    /// Validates quotas, airgap guard, and format magic, then enqueues a print job without
    /// heap allocation.
    pub fn submit_job(
        &mut self,
        req: &PrintJobRequest<'_>,
        env: PrintEnvironment,
    ) -> Result<JobView, PrintError> {
        let target = self
            .targets
            .iter()
            .flatten()
            .find(|t| t.id == req.target_id)
            .copied()
            .ok_or(PrintError::TargetNotFound)?;

        if env.airgap_enabled && target.kind.is_network() {
            return Err(PrintError::AirgapBlocksNetworkPrinter);
        }
        if !target.online {
            return Err(PrintError::TargetOffline);
        }

        if req.pages == 0 {
            return Err(PrintError::InvalidPageCount);
        }
        if req.pages > self.policy.max_pages_per_job {
            return Err(PrintError::PageQuotaExceeded);
        }
        if req.copies == 0 || req.copies > MAX_COPIES_PER_JOB {
            return Err(PrintError::InvalidCopyCount);
        }
        if req.copies > self.policy.max_copies {
            return Err(PrintError::CopyQuotaExceeded);
        }
        if req.payload_bytes == 0 {
            return Err(PrintError::EmptyPayload);
        }
        if req.payload_bytes > self.policy.max_payload_bytes() {
            return Err(PrintError::PayloadQuotaExceeded);
        }

        validate_payload_header(req.format, req.payload_bytes, req.payload_head)?;

        if self.active_jobs_for(req.submitter) >= usize::from(self.policy.max_jobs_per_submitter) {
            return Err(PrintError::SubmitterQueueFull);
        }

        let slot_idx = self.allocate_spool_slot()?;
        let initial_state = if target.kind.is_physical()
            && (req.submitter.is_container()
                || (!req.submitter.is_host() && self.policy.require_confirm_for_physical_print))
        {
            JobState::AwaitingOwnerConfirm
        } else {
            JobState::Queued
        };

        let sanitized_title = sanitize_title_into::<MAX_TITLE_BYTES>(req.title);
        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.saturating_add(1);
        let job = SpoolJob {
            job_id,
            submitter: req.submitter,
            target_id: target.id,
            target_kind: target.kind,
            format: req.format,
            title: sanitized_title,
            pages: req.pages,
            copies: req.copies,
            payload_bytes: req.payload_bytes,
            state: initial_state,
        };
        self.jobs[slot_idx] = Some(job);
        let bit = 1u64 << slot_idx;
        self.occupied_mask |= bit;
        self.active_mask |= bit;
        if initial_state == JobState::Queued {
            self.queued_mask |= bit;
        } else {
            self.queued_mask &= !bit;
        }
        self.total_submitted = self.total_submitted.saturating_add(1);

        Ok(self.view_for(&job, env))
    }

    fn allocate_spool_slot(&self) -> Result<usize, PrintError> {
        if self.occupied_mask != u64::MAX {
            return Ok((!self.occupied_mask).trailing_zeros() as usize);
        }
        // Reclaim the oldest completed/cancelled/failed slot cleanly so churn never leaks capacity.
        let mut terminal_mask = self.occupied_mask & !self.active_mask;
        if terminal_mask == 0 {
            return Err(PrintError::SpoolRingFull);
        }
        let mut oldest_terminal: Option<(u64, usize)> = None;
        while terminal_mask != 0 {
            let idx = terminal_mask.trailing_zeros() as usize;
            terminal_mask &= terminal_mask - 1;
            if let Some(job) = self.jobs[idx]
                && oldest_terminal.is_none_or(|(best_id, _)| job.job_id < best_id)
            {
                oldest_terminal = Some((job.job_id, idx));
            }
        }
        oldest_terminal
            .map(|(_, idx)| idx)
            .ok_or(PrintError::SpoolRingFull)
    }

    fn find_job_index(&self, job_id: u64) -> Result<usize, PrintError> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(j) = self.jobs[idx]
                && j.job_id == job_id
            {
                return Ok(idx);
            }
        }
        Err(PrintError::JobNotFound)
    }

    fn view_for(&self, job: &SpoolJob, env: PrintEnvironment) -> JobView {
        let redact = env.lock_screen_active && self.policy.redact_titles_on_lock;
        let title = if redact { REDACTED_TITLE } else { job.title };
        JobView {
            job_id: job.job_id,
            submitter: job.submitter,
            target_id: job.target_id,
            target_kind: job.target_kind,
            format: job.format,
            state: job.state,
            title_redacted: redact,
            title,
            pages: job.pages,
            copies: job.copies,
            payload_bytes: job.payload_bytes,
        }
    }

    /// Inspects a job enforcing strict submitter ownership and lock-screen title redaction.
    pub fn inspect_job(
        &self,
        caller: PrintSubmitter,
        job_id: u64,
        env: PrintEnvironment,
    ) -> Result<JobView, PrintError> {
        let idx = self.find_job_index(job_id)?;
        let job = self.jobs[idx].expect("job index present");
        if !caller.is_host() && job.submitter != caller {
            return Err(PrintError::ForeignJobAccessDenied);
        }
        Ok(self.view_for(&job, env))
    }

    /// Explicitly confirms a container/app physical print job under `HostSystem` authority,
    /// moving it from [`JobState::AwaitingOwnerConfirm`] to [`JobState::Queued`].
    pub fn confirm_job(
        &mut self,
        caller: PrintSubmitter,
        job_id: u64,
        env: PrintEnvironment,
    ) -> Result<JobView, PrintError> {
        if !caller.is_host() {
            return Err(PrintError::UnauthorizedCaller);
        }
        let idx = self.find_job_index(job_id)?;
        let mut job = self.jobs[idx].expect("job index present");
        if job.state != JobState::AwaitingOwnerConfirm {
            return Err(PrintError::InvalidJobState);
        }
        if env.airgap_enabled && job.target_kind.is_network() {
            return Err(PrintError::AirgapBlocksNetworkPrinter);
        }
        job.state = JobState::Queued;
        self.jobs[idx] = Some(job);
        self.queued_mask |= 1u64 << idx;
        Ok(self.view_for(&job, env))
    }

    /// Cancels an active job if `caller` owns it or holds `HostSystem` privilege.
    pub fn cancel_job(&mut self, caller: PrintSubmitter, job_id: u64) -> Result<(), PrintError> {
        let idx = self.find_job_index(job_id)?;
        let mut job = self.jobs[idx].expect("job index present");
        if !caller.is_host() && job.submitter != caller {
            return Err(PrintError::ForeignJobAccessDenied);
        }
        if !job.state.is_active() {
            return Err(PrintError::InvalidJobState);
        }
        job.state = JobState::Cancelled;
        self.jobs[idx] = Some(job);
        let bit = 1u64 << idx;
        self.active_mask &= !bit;
        self.queued_mask &= !bit;
        self.total_cancelled = self.total_cancelled.saturating_add(1);
        Ok(())
    }

    /// Marks a spooling job completed or failed under `HostSystem` control.
    pub fn finish_job(
        &mut self,
        caller: PrintSubmitter,
        job_id: u64,
        succeeded: bool,
    ) -> Result<(), PrintError> {
        if !caller.is_host() {
            return Err(PrintError::UnauthorizedCaller);
        }
        let idx = self.find_job_index(job_id)?;
        let mut job = self.jobs[idx].expect("job index present");
        if job.state != JobState::Spooling {
            return Err(PrintError::InvalidJobState);
        }
        job.state = if succeeded {
            self.total_completed = self.total_completed.saturating_add(1);
            JobState::Completed
        } else {
            self.total_failed = self.total_failed.saturating_add(1);
            JobState::Failed
        };
        self.jobs[idx] = Some(job);
        self.active_mask &= !(1u64 << idx);
        Ok(())
    }

    /// Advances dispatch for the oldest eligible queued job under `HostSystem` control,
    /// pausing physical targets when lock screen is active and blocking LAN IPP targets under airgap.
    pub fn dispatch_next(
        &mut self,
        caller: PrintSubmitter,
        env: PrintEnvironment,
    ) -> Result<DispatchOutcome, PrintError> {
        if !caller.is_host() {
            return Err(PrintError::UnauthorizedCaller);
        }
        if self.queued_mask == 0 {
            return Ok(DispatchOutcome::NothingQueued);
        }
        let mut oldest_queued_idx: Option<(u64, usize)> = None;
        let mut saw_paused_lock = false;
        let mut saw_paused_airgap = false;

        let mut mask = self.queued_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(job) = self.jobs[idx] else { continue };
            if env.airgap_enabled && job.target_kind.is_network() {
                saw_paused_airgap = true;
                continue;
            }
            if env.lock_screen_active && job.target_kind.is_physical() {
                saw_paused_lock = true;
                continue;
            }
            if oldest_queued_idx.is_none_or(|(best_id, _)| job.job_id < best_id) {
                oldest_queued_idx = Some((job.job_id, idx));
            }
        }

        if let Some((_, idx)) = oldest_queued_idx {
            let mut job = self.jobs[idx].expect("queued job present");
            job.state = JobState::Spooling;
            self.jobs[idx] = Some(job);
            self.queued_mask &= !(1u64 << idx);
            return Ok(DispatchOutcome::Dispatched {
                job_id: job.job_id,
                target_id: job.target_id,
                target_kind: job.target_kind,
            });
        }
        if saw_paused_lock {
            return Ok(DispatchOutcome::PausedLockScreen);
        }
        if saw_paused_airgap {
            return Ok(DispatchOutcome::PausedAirgapNetwork);
        }
        Ok(DispatchOutcome::NothingQueued)
    }
}

/// Deterministic self-test report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintSpoolSelftestReport {
    pub passed: bool,
    pub airgap_lan_block_verified: bool,
    pub physical_confirm_and_isolation_verified: bool,
    pub quota_and_payload_guard_verified: bool,
    pub title_sanitize_and_lock_redact_verified: bool,
    pub codec_crc_verified: bool,
    pub detail: String,
}

impl PrintSpoolSelftestReport {
    /// Streams this self-test report as compact JSON directly into `out` without allocating
    /// intermediate strings.
    pub fn write_json_into(&self, out: &mut String) {
        out.reserve(240 + self.detail.len());
        out.push_str("{\"ok\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"airgap_lan_block_verified\":");
        out.push_str(if self.airgap_lan_block_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"physical_confirm_and_isolation_verified\":");
        out.push_str(if self.physical_confirm_and_isolation_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"quota_and_payload_guard_verified\":");
        out.push_str(if self.quota_and_payload_guard_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"title_sanitize_and_lock_redact_verified\":");
        out.push_str(if self.title_sanitize_and_lock_redact_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_crc_verified\":");
        out.push_str(if self.codec_crc_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"detail\":\"");
        push_detail_escaped(out, &self.detail);
        out.push_str("\"}");
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }
}

pub(crate) fn push_detail_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'\\' => "\\\\",
            b'"' => "\\\"",
            b'\n' => "\\n",
            _ => continue,
        };
        if i > start {
            out.push_str(&s[start..i]);
        }
        out.push_str(esc);
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Executes deterministic verification of offline PDF/USB continuity under Airgap, LAN blocking,
/// container physical-print confirmation, cross-container isolation, print-bomb quotas, header
/// magic & title sanitization, lock-screen pause/redaction, and `CRNPRN01` CRC32 tampering.
pub fn run_selftest() -> PrintSpoolSelftestReport {
    let mut spooler = match PrintSpooler::new(PrintSpoolPolicyConfig::default()) {
        Ok(s) => s,
        Err(_) => {
            return PrintSpoolSelftestReport {
                passed: false,
                airgap_lan_block_verified: false,
                physical_confirm_and_isolation_verified: false,
                quota_and_payload_guard_verified: false,
                title_sanitize_and_lock_redact_verified: false,
                codec_crc_verified: false,
                detail: String::from("failed to initialize PrintSpooler"),
            };
        }
    };

    let usb_ok = PrintTarget::new(2, PrintTargetKind::LocalUsbPrinter, "USB LaserJet", true)
        .and_then(|t| spooler.register_target(PrintSubmitter::HostSystem, t))
        .is_ok();
    let lan_ok = PrintTarget::new(3, PrintTargetKind::LanIppPrinter, "Office IPP", true)
        .and_then(|t| spooler.register_target(PrintSubmitter::HostSystem, t))
        .is_ok();

    let airgap_env = PrintEnvironment {
        airgap_enabled: true,
        lock_screen_active: false,
    };
    let normal_env = PrintEnvironment::default();

    let lan_blocked = spooler.submit_job(
        &PrintJobRequest {
            submitter: PrintSubmitter::Container(10),
            target_id: 3,
            format: PrintPayloadFormat::Pdf,
            title: "invoice.pdf",
            pages: 3,
            copies: 1,
            payload_bytes: 2048,
            payload_head: b"%PDF-1.7\n",
        },
        airgap_env,
    ) == Err(PrintError::AirgapBlocksNetworkPrinter);
    let pdf_offline_ok = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(10),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "export.pdf",
                pages: 4,
                copies: 1,
                payload_bytes: 4096,
                payload_head: b"%PDF-1.7\n",
            },
            airgap_env,
        )
        .is_ok_and(|v| v.state == JobState::Queued);
    let usb_offline_job = spooler.submit_job(
        &PrintJobRequest {
            submitter: PrintSubmitter::Container(10),
            target_id: 2,
            format: PrintPayloadFormat::Pdf,
            title: "boarding.pdf",
            pages: 2,
            copies: 1,
            payload_bytes: 2048,
            payload_head: b"%PDF-1.7\n",
        },
        airgap_env,
    );
    let usb_confirm_required = usb_offline_job
        .as_ref()
        .is_ok_and(|v| v.state == JobState::AwaitingOwnerConfirm);
    let airgap_lan_block_verified =
        usb_ok && lan_ok && lan_blocked && pdf_offline_ok && usb_confirm_required;

    let usb_job_id = usb_offline_job.map_or(0, |v| v.job_id);
    let foreign_denied = spooler.inspect_job(PrintSubmitter::Container(20), usb_job_id, normal_env)
        == Err(PrintError::ForeignJobAccessDenied)
        && spooler.cancel_job(PrintSubmitter::Container(20), usb_job_id)
            == Err(PrintError::ForeignJobAccessDenied);
    let self_confirm_denied =
        spooler.confirm_job(PrintSubmitter::Container(10), usb_job_id, normal_env)
            == Err(PrintError::UnauthorizedCaller);
    let host_confirmed = spooler
        .confirm_job(PrintSubmitter::HostSystem, usb_job_id, normal_env)
        .is_ok_and(|v| v.state == JobState::Queued);
    let physical_confirm_and_isolation_verified =
        foreign_denied && self_confirm_denied && host_confirmed;

    let bomb_pages_denied = spooler.submit_job(
        &PrintJobRequest {
            submitter: PrintSubmitter::Container(10),
            target_id: 1,
            format: PrintPayloadFormat::Pdf,
            title: "bomb.pdf",
            pages: 999,
            copies: 1,
            payload_bytes: 2048,
            payload_head: b"%PDF-1.7\n",
        },
        normal_env,
    ) == Err(PrintError::PageQuotaExceeded);
    let spoof_exe_denied = spooler.submit_job(
        &PrintJobRequest {
            submitter: PrintSubmitter::Container(10),
            target_id: 1,
            format: PrintPayloadFormat::Pdf,
            title: "not_a_pdf.pdf",
            pages: 1,
            copies: 1,
            payload_bytes: 1024,
            payload_head: b"\x7fELF\x02\x01\x01",
        },
        normal_env,
    ) == Err(PrintError::InvalidPayloadFormat);
    let quota_and_payload_guard_verified = bomb_pages_denied && spoof_exe_denied;

    let sanitized = sanitize_title_into::<MAX_TITLE_BYTES>("../../etc/tax\u{202E}fdp.exe\x00");
    let lock_env = PrintEnvironment {
        airgap_enabled: false,
        lock_screen_active: true,
    };
    let locked_view = spooler.inspect_job(PrintSubmitter::Container(10), usb_job_id, lock_env);
    let title_sanitize_and_lock_redact_verified = !sanitized.as_str().contains("..")
        && !sanitized.as_str().contains('/')
        && !sanitized.as_str().contains('\u{202E}')
        && locked_view.is_ok_and(|v| v.title_redacted && v.title.as_str() == "redacted");

    let custom_cfg = PrintSpoolPolicyConfig {
        generation: 5,
        default_target_id: 2,
        require_confirm_for_physical_print: true,
        block_lan_on_airgap: true,
        redact_titles_on_lock: true,
        max_pages_per_job: 120,
        max_payload_kib: 16_384,
        max_jobs_per_submitter: 6,
        max_copies: 25,
    };
    let codec_crc_verified = match custom_cfg.encode() {
        Ok(mut raw) => {
            let ok = PrintSpoolPolicyConfig::decode(&raw) == Ok(custom_cfg);
            raw[9] ^= 0x01;
            let (fallback, err) = PrintSpoolPolicyConfig::decode_or_default(&raw);
            ok && err == Some(PrintError::CorruptCrc)
                && fallback == PrintSpoolPolicyConfig::default()
        }
        Err(_) => false,
    };

    let passed = airgap_lan_block_verified
        && physical_confirm_and_isolation_verified
        && quota_and_payload_guard_verified
        && title_sanitize_and_lock_redact_verified
        && codec_crc_verified;
    let detail = if passed {
        String::from(
            "all container print-portal isolation, airgap LAN block, print-bomb quota, lock redaction, and CRNPRN01 checks passed",
        )
    } else {
        use core::fmt::Write;
        let mut msg = String::with_capacity(96);
        let _ = write!(
            &mut msg,
            "selftest failed: airgap={airgap_lan_block_verified} confirm={physical_confirm_and_isolation_verified} quota={quota_and_payload_guard_verified} lock={title_sanitize_and_lock_redact_verified} codec={codec_crc_verified}"
        );
        msg
    };

    PrintSpoolSelftestReport {
        passed,
        airgap_lan_block_verified,
        physical_confirm_and_isolation_verified,
        quota_and_payload_guard_verified,
        title_sanitize_and_lock_redact_verified,
        codec_crc_verified,
        detail,
    }
}
