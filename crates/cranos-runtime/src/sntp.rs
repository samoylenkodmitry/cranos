//! RFC 4330 SNTPv4 wire codec, the check of an answer, and non-blocking sync scheduler.
//!
//! Hardware RTC stays untouched in UTC. A good answer sets [`crate::unix_clock::UnixClock`].
//! [`NetworkClock`] keeps the facts about that answer.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

/// Standard UDP port for SNTP / NTP servers.
pub const DEFAULT_PORT: u16 = 123;

/// Fixed length of a minimal RFC 4330 SNTPv4 packet in bytes.
pub const PACKET_LEN: usize = 48;

/// Seconds between the NTP epoch (1900-01-01T00:00:00Z) and the Unix epoch (1970-01-01T00:00:00Z).
pub const NTP_UNIX_EPOCH_DELTA: u64 = 2_208_988_800;

/// Earliest Unix timestamp accepted from a network time server (2020-01-01T00:00:00Z).
pub const MIN_PLAUSIBLE_UNIX_SECS: i64 = 1_577_836_800;

/// Latest Unix timestamp accepted from a network time server (2100-01-01T00:00:00Z).
pub const MAX_PLAUSIBLE_UNIX_SECS: i64 = 4_102_444_800;

/// Maximum round-trip latency accepted for a single SNTP sample (5 seconds).
pub const MAX_RTT_NS: u64 = 5_000_000_000;

/// Slow repeat interval after a successful sync (1 hour).
pub const RESYNC_INTERVAL_NS: u64 = 3_600 * 1_000_000_000;

/// Default public SNTP servers used when neither `net.cfg` nor DHCP Option 42 overrides them.
pub const DEFAULT_SERVERS: [&str; 3] = ["time.cloudflare.com", "pool.ntp.org", "time.google.com"];

const NANOS_PER_SEC: i128 = 1_000_000_000;
const FAILURE_BACKOFF_NS: [u64; 4] = [
    15 * 1_000_000_000,
    60 * 1_000_000_000,
    300 * 1_000_000_000,
    1_800 * 1_000_000_000,
];

/// Validated SNTP sample anchored to the local monotonic clock at packet arrival (`mono_ns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SntpSample {
    /// Estimated Unix time in nanoseconds at `mono_ns`.
    pub unix_ns: i64,
    /// Local monotonic clock timestamp in nanoseconds when the reply arrived.
    pub mono_ns: u64,
    /// Estimated network round-trip delay in nanoseconds (excluding server processing time).
    pub delay_ns: u64,
    /// Server stratum (`1..=15`).
    pub stratum: u8,
}

impl SntpSample {
    /// Whole Unix seconds at the instant this sample was taken.
    pub const fn unix_secs(self) -> i64 {
        self.unix_ns.div_euclid(1_000_000_000)
    }
}

/// Reason an incoming SNTP reply datagram was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SntpError {
    InvalidOriginateNonce,
    PacketTooShort,
    ClockReversed,
    Unsynchronized,
    UnsupportedVersion,
    UnexpectedMode,
    KissOfDeath,
    InvalidStratum,
    OriginateMismatch,
    ZeroTransmitTimestamp,
    ExcessiveDelay,
    ImplausibleTime,
}

// A time server that differs more than this from the present time needs a second one that agrees.
const FAR_NS: u64 = 3_600 * 1_000_000_000;
// Two good servers differ less than this.
const AGREE_NS: u64 = 5 * 1_000_000_000;

/// The result of one answer. See [`Judge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Good,
    /// The answer is far from the present time. The next server decides.
    Far,
    /// The time is before the build of this CranOS.
    Old,
}

/// Decides if the answer of a time server counts. The check of certificates depends on the clock, and
/// one wrong server must not move it far. A computer with an empty battery needs two servers.
#[derive(Clone, Debug)]
pub struct Judge {
    // The present time, as the Unix time at the boot in nanoseconds.
    present: Option<i64>,
    built: i64,
    // The person named one server only, so its second answer counts.
    one_server: bool,
    // The servers with far answers, and the Unix time at the boot after each one.
    far: Vec<(Address, i64)>,
}

// IPv4 address and port of a server.
type Address = ([u8; 4], u16);

impl Judge {
    /// `present` is the Unix time at the boot in nanoseconds. `built` is the Unix time of the build.
    pub const fn new(present: Option<i64>, built: i64, one_server: bool) -> Self {
        Self {
            present,
            built,
            one_server,
            far: Vec::new(),
        }
    }

    /// Reinitializes this judge cleanly while retaining its internal `far` vector capacity.
    pub fn reset(&mut self, present: Option<i64>, built: i64, one_server: bool) {
        self.present = present;
        self.built = built;
        self.one_server = one_server;
        self.far.clear();
    }

    /// Number of unconfirmed distant answers currently recorded.
    pub fn far_len(&self) -> usize {
        self.far.len()
    }

    pub fn hear(&mut self, server: Address, sample: &SntpSample) -> Verdict {
        if sample.unix_secs() < self.built {
            return Verdict::Old;
        }
        let at_boot = sample.unix_ns.saturating_sub_unsigned(sample.mono_ns);
        let near = self
            .present
            .is_some_and(|present| present.abs_diff(at_boot) <= FAR_NS);
        let agrees = |(other, time): &(Address, i64)| {
            (self.one_server || *other != server) && time.abs_diff(at_boot) <= AGREE_NS
        };
        if near || self.far.iter().any(agrees) {
            return Verdict::Good;
        }
        self.far.push((server, at_boot));
        Verdict::Far
    }
}

/// Formats the settings time-source line directly into `out` without intermediate allocations.
pub fn write_source_text_into(on: bool, servers: bool, answer: Option<&str>, out: &mut String) {
    out.clear();
    match (on && servers, answer) {
        (true, Some(at)) => {
            out.push_str("Time from the network, last at ");
            out.push_str(at);
        }
        (true, None) => out.push_str("Time from the clock of the computer, no answer yet"),
        (false, Some(at)) => {
            out.push_str("CranOS asks no time server. The last answer came at ");
            out.push_str(at);
            out.push('.');
        }
        (false, None) if on => out.push_str(
            "Time from the clock of the computer. The file NET.CFG turns the time servers off.",
        ),
        (false, None) => out.push_str("Time from the clock of the computer"),
    }
}

/// The line of the settings about the source of the time. `answer` is the local time of the last good
/// answer. `servers` is false when `net.cfg` turns the time servers off.
pub fn source_text(on: bool, servers: bool, answer: Option<&str>) -> String {
    let mut out = String::with_capacity(64);
    write_source_text_into(on, servers, answer, &mut out);
    out
}

/// Borrowed zero-allocation view of one parsed `/EFI/cranos/net.cfg` NTP endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NtpTargetRef<'a> {
    Disabled,
    Ip([u8; 4], u16),
    Host(&'a str, u16),
}

impl NtpTargetRef<'_> {
    pub fn to_owned(self) -> NtpTarget {
        match self {
            Self::Disabled => NtpTarget::Disabled,
            Self::Ip(ip, port) => NtpTarget::Ip(ip, port),
            Self::Host(host, port) => NtpTarget::Host(String::from(host), port),
        }
    }
}

/// Optional `ntp=` configuration override parsed from `/EFI/cranos/net.cfg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NtpTarget {
    Disabled,
    Ip([u8; 4], u16),
    Host(String, u16),
}

/// Writes a 48-byte RFC 4330 SNTPv4 client request packet into `dst`, returning [`PACKET_LEN`].
pub fn build_request_into(orig_secs: u32, orig_frac: u32, dst: &mut [u8]) -> Option<usize> {
    if dst.len() < PACKET_LEN {
        return None;
    }
    dst[..PACKET_LEN].fill(0);
    dst[0] = (4 << 3) | 3; // LI = 0, VN = 4, Mode = 3 (client)
    dst[40..44].copy_from_slice(&orig_secs.to_be_bytes());
    dst[44..48].copy_from_slice(&orig_frac.to_be_bytes());
    Some(PACKET_LEN)
}

/// Builds a 48-byte RFC 4330 SNTPv4 client request packet (LI=0, VN=4, Mode=3).
///
/// The 64-bit `(orig_secs, orig_frac)` nonce is written into the Transmit Timestamp field
/// (bytes 40..48); RFC 4330 requires the server to echo it verbatim in the reply's Originate
/// Timestamp field (bytes 24..32).
pub fn build_request(orig_secs: u32, orig_frac: u32) -> [u8; PACKET_LEN] {
    let mut pkt = [0u8; PACKET_LEN];
    let _ = build_request_into(orig_secs, orig_frac, &mut pkt);
    pkt
}

/// Converts an NTP 64-bit timestamp (era 0: 1970..2036, era 1: 2036..2106) into Unix nanoseconds.
pub fn ntp_to_unix_ns(secs: u32, frac: u32) -> i128 {
    let secs_u64 = secs as u64;
    let unix_secs = if secs_u64 >= NTP_UNIX_EPOCH_DELTA {
        secs_u64 - NTP_UNIX_EPOCH_DELTA
    } else {
        secs_u64 + (1u64 << 32) - NTP_UNIX_EPOCH_DELTA
    };
    let frac_ns = ((frac as u128) * 1_000_000_000u128) >> 32;
    (unix_secs as i128) * NANOS_PER_SEC + (frac_ns as i128)
}

/// Converts Unix seconds and sub-second nanoseconds into a 64-bit NTP timestamp (era 0 or era 1).
pub fn unix_to_ntp(unix_secs: u64, subsec_nanos: u32) -> (u32, u32) {
    let ntp_secs = unix_secs.wrapping_add(NTP_UNIX_EPOCH_DELTA) as u32;
    let clamped_ns = (subsec_nanos as u128).min(999_999_999);
    let frac = ((clamped_ns << 32) / 1_000_000_000u128) as u32;
    (ntp_secs, frac)
}

/// Validates an RFC 4330 SNTP reply packet and computes the synced Unix timestamp at `mono_t4_ns`.
///
/// The math uses monotonic deltas (`mono_t4_ns - mono_t1_ns`) and the server's `T2`/`T3`
/// timestamps so synchronization remains exact even when the hardware RTC is completely wrong.
pub fn parse_reply(
    pkt: &[u8],
    expected_orig_secs: u32,
    expected_orig_frac: u32,
    mono_t1_ns: u64,
    mono_t4_ns: u64,
) -> Result<SntpSample, SntpError> {
    if expected_orig_secs == 0 && expected_orig_frac == 0 {
        return Err(SntpError::InvalidOriginateNonce);
    }
    if pkt.len() < PACKET_LEN {
        return Err(SntpError::PacketTooShort);
    }
    if mono_t4_ns < mono_t1_ns {
        return Err(SntpError::ClockReversed);
    }

    let first = pkt[0];
    let li = first >> 6;
    let vn = (first >> 3) & 0x07;
    let mode = first & 0x07;
    if li == 3 {
        return Err(SntpError::Unsynchronized);
    }
    if !(3..=4).contains(&vn) {
        return Err(SntpError::UnsupportedVersion);
    }
    if mode != 4 {
        return Err(SntpError::UnexpectedMode);
    }

    let stratum = pkt[1];
    if stratum == 0 {
        return Err(SntpError::KissOfDeath);
    }
    if stratum > 15 {
        return Err(SntpError::InvalidStratum);
    }

    let orig_secs = u32::from_be_bytes([pkt[24], pkt[25], pkt[26], pkt[27]]);
    let orig_frac = u32::from_be_bytes([pkt[28], pkt[29], pkt[30], pkt[31]]);
    if orig_secs != expected_orig_secs || orig_frac != expected_orig_frac {
        return Err(SntpError::OriginateMismatch);
    }

    let t2_secs = u32::from_be_bytes([pkt[32], pkt[33], pkt[34], pkt[35]]);
    let t2_frac = u32::from_be_bytes([pkt[36], pkt[37], pkt[38], pkt[39]]);
    let t3_secs = u32::from_be_bytes([pkt[40], pkt[41], pkt[42], pkt[43]]);
    let t3_frac = u32::from_be_bytes([pkt[44], pkt[45], pkt[46], pkt[47]]);
    if t3_secs == 0 && t3_frac == 0 {
        return Err(SntpError::ZeroTransmitTimestamp);
    }

    let raw_rtt_ns = mono_t4_ns - mono_t1_ns;
    if raw_rtt_ns > MAX_RTT_NS {
        return Err(SntpError::ExcessiveDelay);
    }

    let t3_unix_ns = ntp_to_unix_ns(t3_secs, t3_frac);
    let server_proc_ns = if t2_secs != 0 || t2_frac != 0 {
        let t2_unix_ns = ntp_to_unix_ns(t2_secs, t2_frac);
        if t3_unix_ns >= t2_unix_ns && (t3_unix_ns - t2_unix_ns) <= raw_rtt_ns as i128 {
            (t3_unix_ns - t2_unix_ns) as u64
        } else {
            0
        }
    } else {
        0
    };

    let delay_ns = raw_rtt_ns.saturating_sub(server_proc_ns);
    let synced_unix_ns = t3_unix_ns + ((delay_ns / 2) as i128);
    let unix_secs = synced_unix_ns.div_euclid(NANOS_PER_SEC);
    if !(MIN_PLAUSIBLE_UNIX_SECS as i128..=MAX_PLAUSIBLE_UNIX_SECS as i128).contains(&unix_secs) {
        return Err(SntpError::ImplausibleTime);
    }

    Ok(SntpSample {
        unix_ns: synced_unix_ns as i64,
        mono_ns: mono_t4_ns,
        delay_ns,
        stratum,
    })
}

fn parse_strict_ipv4(s: &str) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut parts = s.split('.');
    for slot in &mut out {
        let seg = parts.next()?;
        if seg.is_empty() || seg.len() > 3 || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *slot = seg.parse::<u8>().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

fn valid_hostname(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    let mut any_non_digit = false;
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return false;
        }
        let bytes = label.as_bytes();
        if bytes[0] == b'-' || bytes[bytes.len() - 1] == b'-' {
            return false;
        }
        for &b in bytes {
            if !(b.is_ascii_alphanumeric() || b == b'-') {
                return false;
            }
            if !b.is_ascii_digit() {
                any_non_digit = true;
            }
        }
    }
    any_non_digit
}

/// Returns `true` when `ip` is a routable unicast IPv4 address suitable for an NTP server.
pub const fn is_valid_unicast_ipv4(ip: [u8; 4]) -> bool {
    ip[0] != 0 && ip[0] != 127 && ip[0] < 224
}

/// Parses an NTP server endpoint into a zero-copy borrowed [`NtpTargetRef`].
pub fn parse_ntp_endpoint_ref(spec: &str) -> Result<NtpTargetRef<'_>, &'static str> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty NTP server");
    }
    if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("disabled")
        || trimmed == "0"
    {
        return Ok(NtpTargetRef::Disabled);
    }

    let (host, port) = match trimmed.split_once(':') {
        Some((h, p)) => {
            if p.contains(':') {
                return Err("invalid NTP endpoint port");
            }
            let parsed = p.parse::<u16>().map_err(|_| "invalid NTP port")?;
            if parsed == 0 {
                return Err("NTP port cannot be zero");
            }
            (h, parsed)
        }
        None => (trimmed, DEFAULT_PORT),
    };

    if host.is_empty() {
        return Err("missing NTP host");
    }
    if let Some(ip) = parse_strict_ipv4(host) {
        if !is_valid_unicast_ipv4(ip) {
            return Err("invalid NTP IPv4 address");
        }
        return Ok(NtpTargetRef::Ip(ip, port));
    }
    if valid_hostname(host) {
        return Ok(NtpTargetRef::Host(host, port));
    }
    Err("invalid NTP server host")
}

/// Parses an NTP server endpoint (`off`, `<ipv4>[:port]`, or `<hostname>[:port]`).
pub fn parse_ntp_endpoint(spec: &str) -> Result<NtpTarget, &'static str> {
    parse_ntp_endpoint_ref(spec).map(NtpTargetRef::to_owned)
}

/// Parses all `ntp=...` directives from `/EFI/cranos/net.cfg` into `out` as borrowed targets
/// without allocating on the heap when `out` has capacity.
pub fn parse_net_cfg_ntp_refs_into<'a>(
    cfg_text: &'a str,
    out: &mut Vec<NtpTargetRef<'a>>,
) -> Option<Result<(), &'static str>> {
    out.clear();
    let mut saw_ntp = false;
    for part in cfg_text.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        if let Some((k, v)) = part.split_once('=')
            && k.eq_ignore_ascii_case("ntp")
        {
            saw_ntp = true;
            match parse_ntp_endpoint_ref(v) {
                Ok(NtpTargetRef::Disabled) => out.clear(),
                Ok(server) => out.push(server),
                Err(why) => return Some(Err(why)),
            }
        }
    }
    saw_ntp.then_some(Ok(()))
}

/// Reads the servers of each `ntp=...` in `/EFI/cranos/net.cfg`. The word `off` removes the servers
/// before it. The result is `None` without any entry and an empty list for no time server.
pub fn parse_net_cfg_ntp(cfg_text: &str) -> Option<Result<Vec<NtpTarget>, &'static str>> {
    let mut refs = Vec::new();
    match parse_net_cfg_ntp_refs_into(cfg_text, &mut refs) {
        None => None,
        Some(Err(why)) => Some(Err(why)),
        Some(Ok(())) => {
            let mut owned = Vec::with_capacity(refs.len());
            for target in refs {
                owned.push(target.to_owned());
            }
            Some(Ok(owned))
        }
    }
}

/// The last good answer of a time server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkClock {
    sample: Option<SntpSample>,
    syncs: u32,
    server: String,
}

impl Default for NetworkClock {
    fn default() -> Self {
        Self::new()
    }
}

impl NetworkClock {
    /// Creates an unsynced network clock.
    pub const fn new() -> Self {
        Self {
            sample: None,
            syncs: 0,
            server: String::new(),
        }
    }

    /// Applies a validated SNTP sample from `server`, reusing `self.server` capacity for zero
    /// steady-state heap allocations.
    pub fn apply_sample_str(&mut self, sample: SntpSample, server: &str) {
        self.sample = Some(sample);
        self.syncs = self.syncs.saturating_add(1);
        self.server.clear();
        self.server.push_str(server);
    }

    /// Applies a validated SNTP sample from `server`.
    pub fn apply_sample(&mut self, sample: SntpSample, server: String) {
        self.sample = Some(sample);
        self.syncs = self.syncs.saturating_add(1);
        self.server = server;
    }

    /// Formats clock sync state as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        out.clear();
        out.push_str("{\"synced\":");
        out.push_str(if self.sample.is_some() {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"syncs\":");
        push_u64_dec(out, u64::from(self.syncs));
        out.push_str(",\"server\":\"");
        out.push_str(self.server.as_str());
        out.push('"');
        if let Some(s) = self.sample {
            out.push_str(",\"stratum\":");
            push_u64_dec(out, u64::from(s.stratum));
            out.push_str(",\"delay_ns\":");
            push_u64_dec(out, s.delay_ns);
            out.push_str(",\"unix_secs\":");
            let secs = s.unix_secs();
            if secs < 0 {
                out.push('-');
            }
            push_u64_dec(out, secs.unsigned_abs());
        }
        out.push('}');
    }

    /// Returns the most recently accepted sample, if any.
    pub const fn sample(&self) -> Option<SntpSample> {
        self.sample
    }

    /// Number of successful SNTP synchronizations completed since boot.
    pub const fn sync_count(&self) -> u32 {
        self.syncs
    }

    /// Last server that provided a valid SNTP sample.
    pub fn server(&self) -> Option<&str> {
        self.sample.is_some().then_some(self.server.as_str())
    }
}

/// Non-blocking SNTP sync scheduler: one sync as soon as the network comes up, then a slow repeat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SntpSchedule {
    in_flight: bool,
    synced_once: bool,
    was_online: bool,
    last_iface_rev: u64,
    consecutive_failures: u32,
    next_due_ns: Option<u64>,
    resync_interval_ns: u64,
}

impl Default for SntpSchedule {
    fn default() -> Self {
        Self::new()
    }
}

impl SntpSchedule {
    /// Creates a scheduler with the default 1-hour slow repeat interval.
    pub const fn new() -> Self {
        Self::with_resync_interval(RESYNC_INTERVAL_NS)
    }

    /// Creates a scheduler with an explicit repeat interval after successful sync.
    pub const fn with_resync_interval(resync_interval_ns: u64) -> Self {
        Self {
            in_flight: false,
            synced_once: false,
            was_online: false,
            last_iface_rev: 0,
            consecutive_failures: 0,
            next_due_ns: None,
            resync_interval_ns,
        }
    }

    /// Returns `true` when the desktop loop should launch a non-blocking SNTP sync now.
    pub fn should_start(
        &mut self,
        now_mono_ns: u64,
        online: bool,
        airgap: bool,
        disabled: bool,
        iface_rev: u64,
    ) -> bool {
        if self.in_flight {
            return false;
        }
        if airgap || disabled || !online {
            self.was_online = false;
            return false;
        }
        let just_came_online = !self.was_online;
        let iface_changed = self.last_iface_rev != 0 && self.last_iface_rev != iface_rev;
        self.was_online = true;
        if !self.synced_once && (just_came_online || iface_changed) {
            self.next_due_ns = None;
            self.consecutive_failures = 0;
        }
        self.last_iface_rev = iface_rev;
        match self.next_due_ns {
            None => true,
            Some(due) => now_mono_ns >= due,
        }
    }

    /// Records that a sync attempt has been launched for `iface_rev`.
    pub fn mark_started(&mut self, iface_rev: u64) {
        self.in_flight = true;
        self.last_iface_rev = iface_rev;
    }

    /// Records a successful sync and schedules the next slow repeat.
    pub fn mark_succeeded(&mut self, now_mono_ns: u64) {
        self.in_flight = false;
        self.synced_once = true;
        self.consecutive_failures = 0;
        self.next_due_ns = Some(now_mono_ns.saturating_add(self.resync_interval_ns));
    }

    /// Records a failed sync and schedules an exponential backoff retry.
    pub fn mark_failed(&mut self, now_mono_ns: u64) {
        self.in_flight = false;
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let idx = (self.consecutive_failures as usize)
            .saturating_sub(1)
            .min(FAILURE_BACKOFF_NS.len() - 1);
        self.next_due_ns = Some(now_mono_ns.saturating_add(FAILURE_BACKOFF_NS[idx]));
    }

    /// Formats schedule state as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"in_flight\":");
        out.push_str(if self.in_flight { "true" } else { "false" });
        out.push_str(",\"synced_once\":");
        out.push_str(if self.synced_once { "true" } else { "false" });
        out.push_str(",\"online\":");
        out.push_str(if self.was_online { "true" } else { "false" });
        out.push_str(",\"failures\":");
        crate::notices::push_u64_dec(out, u64::from(self.consecutive_failures));
        out.push('}');
    }
}
