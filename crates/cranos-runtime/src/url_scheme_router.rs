//! Cross-container URL & deep-link scheme router, dangerous-scheme shield, popup-bomb
//! rate limiter, and airgap/lock-screen policy gate (`#![forbid(unsafe_code)]`, `#![no_std]`).
//!
//! All [`UrlSchemeRouter::route_url`] hot-path evaluations perform zero heap allocations, parse
//! RFC 3986 schemes cleanly without lowercasing buffers, block dangerous (`javascript:`,
//! `vbscript:`, `data:`, `blob:`, `about:`, `shell:`) and container `file://` cross-boundary
//! URIs unconditionally, enforce generic host-suffix specificity toward user-defined container
//! groups, and throttle per-caller popup bombs safely.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Maximum URL length permitted by [`UrlSchemeRouter::route_url`].
pub const MAX_URL_BYTES: usize = 2_048;
/// Maximum normalized RFC 3986 scheme length.
pub const MAX_SCHEME_BYTES: usize = 32;
/// Maximum normalized host or `.suffix` pattern length.
pub const MAX_HOST_SUFFIX_BYTES: usize = 128;
/// Maximum length of a user-defined container group name.
pub const MAX_GROUP_NAME_BYTES: usize = 48;
/// Maximum route rules held simultaneously in [`UrlSchemeRouter`].
pub const MAX_ROUTE_RULES: usize = 64;
/// Fixed inline per-caller popup-bomb rate-tracking slots (zero hot-path allocations).
pub const MAX_RATE_SLOTS: usize = 64;
/// Sliding window duration (10 seconds) for popup-bomb launch throttling.
pub const RATE_WINDOW_MS: u64 = 10_000;
/// Maximum allowed `max_launches_per_10s` threshold in policy configuration.
pub const MAX_LAUNCHES_PER_WINDOW_LIMIT: u32 = 64;

const POLICY_MAGIC: &str = "CRNURL01";
const DANGEROUS_SCHEMES: [&str; 6] = ["javascript", "vbscript", "data", "blob", "about", "shell"];

/// Desktop participant initiating a URL or deep-link navigation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UrlCaller {
    /// Host CranOS shell or desktop owner UI.
    HostOwner,
    /// Native CranOS application identified by handle.
    NativeApp(u32),
    /// Isolated Linux or Windows container identified by container ID.
    Container(u32),
}

/// Fixed-capacity lowercase ASCII label for RFC 3986 schemes (`Copy`, zero heap allocation).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SchemeName {
    len: u8,
    bytes: [u8; MAX_SCHEME_BYTES],
}

impl SchemeName {
    /// Parses and lowercases an RFC 3986 scheme (`[a-zA-Z][a-zA-Z0-9+.-]{0,31}`).
    pub fn parse(raw: &str) -> Result<Self, UrlDenyReason> {
        let bytes = raw.as_bytes();
        if bytes.is_empty() || bytes.len() > MAX_SCHEME_BYTES {
            return Err(UrlDenyReason::InvalidSchemeSyntax);
        }
        if !bytes[0].is_ascii_alphabetic() {
            return Err(UrlDenyReason::InvalidSchemeSyntax);
        }
        let mut buf = [0u8; MAX_SCHEME_BYTES];
        for (i, &b) in bytes.iter().enumerate() {
            if !(b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
                return Err(UrlDenyReason::InvalidSchemeSyntax);
            }
            buf[i] = b.to_ascii_lowercase();
        }
        Ok(Self {
            len: bytes.len() as u8,
            bytes: buf,
        })
    }

    /// Returns the canonical lowercase scheme string slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).unwrap_or("")
    }

    /// Returns `true` for unconditionally dangerous active/inline script schemes.
    pub fn is_dangerous(&self) -> bool {
        let s = self.as_str();
        DANGEROUS_SCHEMES.contains(&s)
    }

    /// Returns `true` for external web schemes (`http` or `https`).
    pub fn is_http_family(&self) -> bool {
        matches!(self.as_str(), "http" | "https")
    }

    /// Returns `true` for built-in non-custom standard schemes (`http`, `https`, `mailto`, `file`).
    pub fn is_standard_scheme(&self) -> bool {
        matches!(self.as_str(), "http" | "https" | "mailto" | "file")
    }
}

impl fmt::Debug for SchemeName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fixed-capacity normalized lowercase host or `.suffix` match pattern (`Copy`, zero allocation).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostSuffixPattern {
    len: u8,
    bytes: [u8; MAX_HOST_SUFFIX_BYTES],
}

impl HostSuffixPattern {
    /// Validates and lowercases an exact domain (`"example.com"`) or dot-prefixed subdomain
    /// suffix (`".corp.example"`).
    pub fn parse(raw: &str) -> Result<Self, UrlDenyReason> {
        let bytes = raw.as_bytes();
        if bytes.is_empty() || bytes.len() > MAX_HOST_SUFFIX_BYTES {
            return Err(UrlDenyReason::InvalidRouteConfig);
        }
        if raw.ends_with('.') || raw.contains("..") {
            return Err(UrlDenyReason::InvalidRouteConfig);
        }
        let check_slice = raw.strip_prefix('.').unwrap_or(raw);
        if check_slice.is_empty()
            || !check_slice
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
        {
            return Err(UrlDenyReason::InvalidRouteConfig);
        }
        let mut buf = [0u8; MAX_HOST_SUFFIX_BYTES];
        for (i, &b) in bytes.iter().enumerate() {
            buf[i] = b.to_ascii_lowercase();
        }
        Ok(Self {
            len: bytes.len() as u8,
            bytes: buf,
        })
    }

    /// Returns the normalized lowercase domain or `.suffix` pattern.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).unwrap_or("")
    }

    /// Matches `host` (zero allocations) returning specificity rank (`0` = no match, exact > `.suffix`).
    pub fn match_specificity(&self, host: &str) -> usize {
        let host_clean = host.trim_end_matches('.');
        if host_clean.is_empty() {
            return 0;
        }
        let pat = self.as_str();
        if let Some(suffix) = pat.strip_prefix('.') {
            // Require a true dot boundary so `notcorp.example` never matches `.corp.example`.
            let need = suffix.len() + 1;
            if host_clean.len() >= need {
                let prefix_end = host_clean.len() - suffix.len();
                if host_clean.as_bytes()[prefix_end - 1] == b'.'
                    && host_clean[prefix_end..].eq_ignore_ascii_case(suffix)
                {
                    return 1_000 + pat.len();
                }
            }
            0
        } else if host_clean.eq_ignore_ascii_case(pat) {
            2_000 + pat.len()
        } else {
            0
        }
    }
}

impl fmt::Debug for HostSuffixPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fixed-capacity user-defined container group label (`Copy`, zero hardcoded app names).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerGroupLabel {
    len: u8,
    bytes: [u8; MAX_GROUP_NAME_BYTES],
}

impl ContainerGroupLabel {
    /// Parses a generic container group identifier (`[A-Za-z0-9_-]{1,48}`, normalized lowercase).
    pub fn parse(raw: &str) -> Result<Self, UrlDenyReason> {
        let bytes = raw.as_bytes();
        if bytes.is_empty() || bytes.len() > MAX_GROUP_NAME_BYTES {
            return Err(UrlDenyReason::InvalidRouteConfig);
        }
        let mut buf = [0u8; MAX_GROUP_NAME_BYTES];
        for (i, &b) in bytes.iter().enumerate() {
            if !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')) {
                return Err(UrlDenyReason::InvalidRouteConfig);
            }
            buf[i] = b.to_ascii_lowercase();
        }
        Ok(Self {
            len: bytes.len() as u8,
            bytes: buf,
        })
    }

    /// Returns the normalized lowercase container group label.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).unwrap_or("")
    }
}

impl fmt::Debug for ContainerGroupLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Destination class selected by a matching [`SchemeRouteRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UrlRouteTarget {
    /// Handled inside the host CranOS shell / native prompt handler.
    HostOwnerShell,
    /// Dispatched to a native CranOS application handle.
    NativeApp(u32),
    /// Dispatched to a specific isolated container instance.
    ContainerInstance(u32),
    /// Dispatched to a user-defined container group (for example `"web"`, `"work"`, `"games"`).
    ContainerGroup(ContainerGroupLabel),
}

/// Registered scheme + optional host-suffix route entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchemeRouteRule {
    /// Unique stable route identifier.
    pub rule_id: u32,
    /// Lowercase normalized scheme (`"https"`, `"mailto"`, `"myapp"`, ...).
    pub scheme: SchemeName,
    /// Optional exact domain or `.suffix` matcher (`None` acts as scheme fallback).
    pub host_suffix: Option<HostSuffixPattern>,
    /// Target handler/group for matching URLs.
    pub target: UrlRouteTarget,
    /// Whether URLs matching this rule require external network egress (gated by Airgap mode).
    pub is_external_network: bool,
    /// Forces explicit desktop owner confirmation when policy or rule requests confirmation.
    pub force_owner_confirm: bool,
}

/// Policy configuration governing [`UrlSchemeRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UrlRouterPolicy {
    /// Require desktop owner confirmation when non-host callers invoke custom deep-link schemes.
    pub confirm_custom_schemes: bool,
    /// Block external `http`/`https` (and `is_external_network`) launches when airgap mode is on.
    pub block_http_on_airgap: bool,
    /// Unconditionally reject all URL navigation while the lock screen is active.
    pub block_all_while_locked: bool,
    /// Maximum allowed route approvals per [`UrlCaller`] in a 10-second sliding window (`1..=64`).
    pub max_launches_per_10s: u32,
}

impl Default for UrlRouterPolicy {
    fn default() -> Self {
        Self {
            confirm_custom_schemes: true,
            block_http_on_airgap: true,
            block_all_while_locked: true,
            max_launches_per_10s: 8,
        }
    }
}

impl UrlRouterPolicy {
    /// Fail-closed policy applied after corrupted `CRNURL01` persistence load.
    pub const fn fail_closed() -> Self {
        Self {
            confirm_custom_schemes: true,
            block_http_on_airgap: true,
            block_all_while_locked: true,
            max_launches_per_10s: 2,
        }
    }

    fn validate(&self) -> Result<(), UrlDenyReason> {
        if self.max_launches_per_10s == 0
            || self.max_launches_per_10s > MAX_LAUNCHES_PER_WINDOW_LIMIT
        {
            return Err(UrlDenyReason::InvalidPolicyConfig);
        }
        Ok(())
    }
}

/// Zero-allocation parsed view borrowing slices from a validated URL string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedUrlView<'a> {
    /// Validated RFC 3986 scheme normalized to lowercase.
    pub scheme: SchemeName,
    /// Optional host slice (lowercase check via `eq_ignore_ascii_case`, port & trailing dot stripped).
    pub host: Option<&'a str>,
    /// Remaining URL body after `scheme:`.
    pub remainder: &'a str,
}

/// Zero-allocation routing outcome produced by [`UrlSchemeRouter::route_url`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UrlRouteDecision {
    /// Winning rule ID.
    pub rule_id: u32,
    /// Parsed lowercase scheme.
    pub scheme: SchemeName,
    /// Selected destination app/container/group.
    pub target: UrlRouteTarget,
    /// `true` when the desktop owner must confirm before opening (custom deep links / forced confirm).
    pub require_owner_confirm: bool,
    /// Remaining caller popup budget in the current 10-second window after this request.
    pub remaining_window_budget: u32,
}

/// Fail-closed denial reason returned on rejected URL parse, policy, or rate check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UrlDenyReason {
    /// URL exceeded [`MAX_URL_BYTES`] or was empty.
    UrlLengthInvalid,
    /// URL contained ASCII control bytes, whitespace, backticks, backslashes in authority, or Unicode Bidi overrides.
    UnsafeControlOrBidi,
    /// URL lacked a `:` delimiter separating scheme and body.
    MissingScheme,
    /// Scheme violated RFC 3986 `[a-zA-Z][a-zA-Z0-9+.-]{0,31}` grammar.
    InvalidSchemeSyntax,
    /// Unconditionally blocked active/inline scheme (`javascript`, `vbscript`, `data`, `blob`, `about`, `shell`).
    DangerousSchemeBlocked,
    /// Container requested `file:` URL, blocked unconditionally to prevent host filesystem probing.
    CrossBoundaryFileSchemeForbidden,
    /// Hierarchical authority failed host/port/userinfo validation (e.g. `user@host`, empty host, bad port).
    InvalidAuthority,
    /// Lock screen is active and `block_all_while_locked` is enabled.
    BlockedLockScreen,
    /// External network URL rejected because Airgap mode is enabled.
    BlockedAirgap,
    /// No registered route rule matched `(scheme, host)`.
    UnregisteredScheme,
    /// Caller exhausted `max_launches_per_10s` within the current window (popup-bomb protection).
    PopupRateLimited,
    /// Route registration failed validation or referenced a forbidden scheme.
    InvalidRouteConfig,
    /// Rule table reached [`MAX_ROUTE_RULES`].
    TooManyRoutes,
    /// Policy settings violated hard safety bounds.
    InvalidPolicyConfig,
    /// Persisted `CRNURL01` document failed header, CRC32 checksum, or field checks.
    CorruptLedger,
}

impl fmt::Display for UrlDenyReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UrlLengthInvalid => write!(f, "URL empty or exceeds MAX_URL_BYTES"),
            Self::UnsafeControlOrBidi => {
                write!(f, "URL contains control, whitespace, or bidi spoof chars")
            }
            Self::MissingScheme => write!(f, "URL missing scheme delimiter ':'"),
            Self::InvalidSchemeSyntax => write!(f, "invalid RFC 3986 scheme syntax"),
            Self::DangerousSchemeBlocked => write!(f, "dangerous scheme unconditionally blocked"),
            Self::CrossBoundaryFileSchemeForbidden => {
                write!(f, "file: scheme blocked for isolated containers")
            }
            Self::InvalidAuthority => write!(f, "malformed URL authority or userinfo"),
            Self::BlockedLockScreen => write!(f, "URL launch blocked while lock screen active"),
            Self::BlockedAirgap => write!(f, "external HTTP/HTTPS URL blocked in Airgap mode"),
            Self::UnregisteredScheme => write!(f, "no registered handler for URL scheme/host"),
            Self::PopupRateLimited => {
                write!(f, "caller exceeded per-window popup launch rate limit")
            }
            Self::InvalidRouteConfig => write!(f, "invalid URL route configuration"),
            Self::TooManyRoutes => write!(f, "route table capacity exceeded"),
            Self::InvalidPolicyConfig => write!(f, "invalid URL router policy config"),
            Self::CorruptLedger => write!(f, "corrupt CRNURL01 policy document"),
        }
    }
}

impl core::error::Error for UrlDenyReason {}

/// Persisted `CRNURL01` snapshot restored by [`decode_policy`] and [`decode_or_default`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistedUrlRouterPolicy {
    /// Global security toggles and popup rate cap.
    pub policy: UrlRouterPolicy,
    /// Registered scheme + host-suffix rules.
    pub rules: Vec<SchemeRouteRule>,
}

/// Result returned by [`decode_or_default`] when restoring persisted `CRNURL01` policy state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UrlRecoveryOutcome {
    /// Persisted policy passed CRC32 and schema checks.
    Recovered(PersistedUrlRouterPolicy),
    /// Persisted policy failed checks and fell back fail-closed (`rules` cleared).
    ResetFailClosed {
        /// Failure reason.
        reason: UrlDenyReason,
        /// Safe fail-closed policy applied.
        fallback: PersistedUrlRouterPolicy,
    },
}

/// Telemetry returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UrlSelftestSummary {
    /// Routed `https`/`mailto`/custom deep-link decisions verified.
    pub routed_count: u32,
    /// Dangerous schemes, container `file:`, and Bidi/CRLF injections blocked.
    pub blocked_dangerous_and_spoofs: u32,
    /// Airgap, lock-screen, and popup-bomb denials verified.
    pub blocked_gates_and_rate: u32,
    /// `CRNURL01` encode/decode and tamper recovery verified.
    pub ledger_checks: u32,
}

#[derive(Clone, Copy, Debug)]
struct CallerRateSlot {
    occupied: bool,
    caller: UrlCaller,
    window_start_ms: u64,
    last_seen_ms: u64,
    count: u32,
}

impl CallerRateSlot {
    const fn empty() -> Self {
        Self {
            occupied: false,
            caller: UrlCaller::HostOwner,
            window_start_ms: 0,
            last_seen_ms: 0,
            count: 0,
        }
    }
}

/// Zero-hot-path-allocation cross-container URL & deep-link router.
#[derive(Clone, Debug)]
pub struct UrlSchemeRouter {
    policy: UrlRouterPolicy,
    airgap_enabled: bool,
    lock_screen_active: bool,
    rules: Vec<SchemeRouteRule>,
    rate_slots: [CallerRateSlot; MAX_RATE_SLOTS],
}

impl Default for UrlSchemeRouter {
    fn default() -> Self {
        Self::new(UrlRouterPolicy::default()).expect("default URL router policy is valid")
    }
}

impl UrlSchemeRouter {
    /// Creates an empty fail-closed [`UrlSchemeRouter`] with `policy`.
    pub fn new(policy: UrlRouterPolicy) -> Result<Self, UrlDenyReason> {
        policy.validate()?;
        Ok(Self {
            policy,
            airgap_enabled: false,
            lock_screen_active: false,
            rules: Vec::new(),
            rate_slots: [CallerRateSlot::empty(); MAX_RATE_SLOTS],
        })
    }

    /// Returns the active [`UrlRouterPolicy`].
    pub const fn policy(&self) -> UrlRouterPolicy {
        self.policy
    }

    /// Updates global policy toggles and popup limit after strict validation.
    pub fn set_policy(&mut self, policy: UrlRouterPolicy) -> Result<(), UrlDenyReason> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Toggles system Airgap mode (`block_http_on_airgap` blocks outbound HTTP/HTTPS/external links).
    pub fn set_airgap_enabled(&mut self, enabled: bool) {
        self.airgap_enabled = enabled;
    }

    /// Toggles system Lock Screen state (`block_all_while_locked` rejects all launches while locked).
    pub fn set_lock_screen_active(&mut self, active: bool) {
        self.lock_screen_active = active;
    }

    /// Returns the number of registered scheme routing rules.
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Registers or replaces a generic scheme + optional host-suffix route rule.
    pub fn register_route(&mut self, rule: SchemeRouteRule) -> Result<(), UrlDenyReason> {
        if rule.rule_id == 0 || rule.scheme.is_dangerous() || rule.scheme.as_str() == "file" {
            return Err(UrlDenyReason::InvalidRouteConfig);
        }
        if let Some(existing) = self.rules.iter_mut().find(|r| r.rule_id == rule.rule_id) {
            *existing = rule;
            return Ok(());
        }
        if self.rules.len() >= MAX_ROUTE_RULES {
            return Err(UrlDenyReason::TooManyRoutes);
        }
        self.rules.push(rule);
        Ok(())
    }

    /// Validates, security-filters, rate-limits, and routes `raw_url` for `caller` with **zero
    /// heap allocations**.
    pub fn route_url(
        &mut self,
        caller: UrlCaller,
        raw_url: &str,
        now_ms: u64,
    ) -> Result<UrlRouteDecision, UrlDenyReason> {
        let parsed = parse_url_zero_alloc(raw_url)?;
        if parsed.scheme.is_dangerous() {
            return Err(UrlDenyReason::DangerousSchemeBlocked);
        }
        if parsed.scheme.as_str() == "file" && matches!(caller, UrlCaller::Container(_)) {
            return Err(UrlDenyReason::CrossBoundaryFileSchemeForbidden);
        }
        if self.lock_screen_active && self.policy.block_all_while_locked {
            return Err(UrlDenyReason::BlockedLockScreen);
        }

        let winning = self
            .find_best_rule(&parsed)
            .ok_or(UrlDenyReason::UnregisteredScheme)?;

        if self.airgap_enabled
            && self.policy.block_http_on_airgap
            && (parsed.scheme.is_http_family() || winning.is_external_network)
        {
            return Err(UrlDenyReason::BlockedAirgap);
        }

        let remaining = self.consume_caller_budget(caller, now_ms)?;
        let is_custom = !parsed.scheme.is_standard_scheme();
        let require_confirm = !matches!(caller, UrlCaller::HostOwner)
            && ((is_custom && self.policy.confirm_custom_schemes) || winning.force_owner_confirm);

        Ok(UrlRouteDecision {
            rule_id: winning.rule_id,
            scheme: parsed.scheme,
            target: winning.target,
            require_owner_confirm: require_confirm,
            remaining_window_budget: remaining,
        })
    }

    /// Encodes policy toggles and registered route rules into CRC32-signed `CRNURL01` text
    /// reusing `byte_scratch` and `out` with zero heap allocations once warmed.
    pub fn encode_policy_into(&self, byte_scratch: &mut Vec<u8>, out: &mut String) {
        self.encode_policy_bytes_into(byte_scratch);
        out.clear();
        if let Ok(text) = core::str::from_utf8(byte_scratch) {
            out.reserve(text.len());
            out.push_str(text);
        }
    }

    /// Encodes policy toggles and rules directly into a single CRC32-signed byte buffer with zero
    /// intermediate buffers and zero allocations once `out` has capacity.
    #[inline]
    pub fn encode_policy_bytes_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(32 + self.rules.len() * 48);
        out.extend_from_slice(b"CRNURL01\ncrc32=00000000\n");
        let body_start = out.len();
        out.extend_from_slice(b"POLICY ");
        out.push(bool_byte(self.policy.confirm_custom_schemes));
        out.push(b' ');
        out.push(bool_byte(self.policy.block_http_on_airgap));
        out.push(b' ');
        out.push(bool_byte(self.policy.block_all_while_locked));
        out.push(b' ');
        push_u32_dec_bytes(out, self.policy.max_launches_per_10s);
        out.push(b'\n');
        for r in &self.rules {
            let suffix = r
                .host_suffix
                .as_ref()
                .map_or("-", HostSuffixPattern::as_str);
            out.extend_from_slice(b"RULE ");
            push_u32_dec_bytes(out, r.rule_id);
            out.push(b' ');
            out.extend_from_slice(r.scheme.as_str().as_bytes());
            out.push(b' ');
            out.extend_from_slice(suffix.as_bytes());
            out.push(b' ');
            match r.target {
                UrlRouteTarget::HostOwnerShell => out.extend_from_slice(b"host_owner -"),
                UrlRouteTarget::NativeApp(id) => {
                    out.extend_from_slice(b"native_app ");
                    push_u32_dec_bytes(out, id);
                }
                UrlRouteTarget::ContainerInstance(id) => {
                    out.extend_from_slice(b"container ");
                    push_u32_dec_bytes(out, id);
                }
                UrlRouteTarget::ContainerGroup(lbl) => {
                    out.extend_from_slice(b"group ");
                    out.extend_from_slice(lbl.as_str().as_bytes());
                }
            }
            out.push(b' ');
            out.push(bool_byte(r.is_external_network));
            out.push(b' ');
            out.push(bool_byte(r.force_owner_confirm));
            out.push(b'\n');
        }
        let crc = crc32_ieee(&out[body_start..]);
        let hex = u32_hex8_bytes(crc);
        out[15..23].copy_from_slice(&hex);
    }

    /// Encodes policy toggles and registered route rules into CRC32-signed `CRNURL01` text.
    pub fn encode_policy(&self) -> String {
        let mut bytes = Vec::with_capacity(64 + self.rules.len() * 48);
        self.encode_policy_bytes_into(&mut bytes);
        String::from_utf8(bytes).unwrap_or_default()
    }

    /// Replaces the active policy and route rules with a validated [`PersistedUrlRouterPolicy`].
    pub fn apply_persisted_policy(
        &mut self,
        persisted: &PersistedUrlRouterPolicy,
    ) -> Result<(), UrlDenyReason> {
        persisted.policy.validate()?;
        if persisted.rules.len() > MAX_ROUTE_RULES {
            return Err(UrlDenyReason::TooManyRoutes);
        }
        let mut seen_ids = [0u32; MAX_ROUTE_RULES];
        for (seen_len, r) in persisted.rules.iter().enumerate() {
            if r.rule_id == 0
                || r.scheme.is_dangerous()
                || r.scheme.as_str() == "file"
                || seen_ids[..seen_len].contains(&r.rule_id)
            {
                return Err(UrlDenyReason::InvalidRouteConfig);
            }
            seen_ids[seen_len] = r.rule_id;
        }
        self.policy = persisted.policy;
        self.rules.clear();
        self.rules.extend(persisted.rules.iter().copied());
        Ok(())
    }

    fn find_best_rule(&self, parsed: &ParsedUrlView<'_>) -> Option<SchemeRouteRule> {
        let mut best: Option<(usize, u32, SchemeRouteRule)> = None;
        for &rule in &self.rules {
            if rule.scheme != parsed.scheme {
                continue;
            }
            let score = match rule.host_suffix {
                Some(pattern) => {
                    let host = parsed.host?;
                    let spec = pattern.match_specificity(host);
                    if spec == 0 {
                        continue;
                    }
                    spec
                }
                None => 1,
            };
            let take = match best {
                None => true,
                Some((best_score, best_id, _)) => {
                    score > best_score || (score == best_score && rule.rule_id < best_id)
                }
            };
            if take {
                best = Some((score, rule.rule_id, rule));
            }
        }
        best.map(|(_, _, rule)| rule)
    }

    fn consume_caller_budget(
        &mut self,
        caller: UrlCaller,
        now_ms: u64,
    ) -> Result<u32, UrlDenyReason> {
        let limit = self.policy.max_launches_per_10s;
        let mut empty_or_expired: Option<usize> = None;
        let mut oldest_nonthrottled: Option<(usize, u64)> = None;
        let mut oldest_any: (usize, u64) = (0, u64::MAX);

        for (idx, slot) in self.rate_slots.iter().enumerate() {
            if slot.occupied && slot.caller == caller {
                let s = &mut self.rate_slots[idx];
                if now_ms < s.window_start_ms
                    || now_ms.saturating_sub(s.window_start_ms) >= RATE_WINDOW_MS
                {
                    s.window_start_ms = now_ms;
                    s.count = 0;
                }
                s.last_seen_ms = now_ms;
                if s.count >= limit {
                    return Err(UrlDenyReason::PopupRateLimited);
                }
                s.count += 1;
                return Ok(limit - s.count);
            }
            if empty_or_expired.is_none()
                && (!slot.occupied || now_ms.saturating_sub(slot.window_start_ms) >= RATE_WINDOW_MS)
            {
                empty_or_expired = Some(idx);
            }
            if slot.count < limit && oldest_nonthrottled.is_none_or(|(_, t)| slot.last_seen_ms < t)
            {
                oldest_nonthrottled = Some((idx, slot.last_seen_ms));
            }
            if slot.last_seen_ms < oldest_any.1 {
                oldest_any = (idx, slot.last_seen_ms);
            }
        }

        let target_idx = empty_or_expired
            .or_else(|| oldest_nonthrottled.map(|(idx, _)| idx))
            .unwrap_or(oldest_any.0);

        self.rate_slots[target_idx] = CallerRateSlot {
            occupied: true,
            caller,
            window_start_ms: now_ms,
            last_seen_ms: now_ms,
            count: 1,
        };
        Ok(limit - 1)
    }
}

/// Validates and parses `raw_url` into scheme and host slices with **zero heap allocations**.
pub fn parse_url_zero_alloc<'a>(raw_url: &'a str) -> Result<ParsedUrlView<'a>, UrlDenyReason> {
    if raw_url.is_empty() || raw_url.len() > MAX_URL_BYTES {
        return Err(UrlDenyReason::UrlLengthInvalid);
    }
    if raw_url.is_ascii() {
        for &b in raw_url.as_bytes() {
            if b <= 0x20 || b == 0x7F || b == b'`' {
                return Err(UrlDenyReason::UnsafeControlOrBidi);
            }
        }
    } else {
        for ch in raw_url.chars() {
            if ch.is_control()
                || ch.is_whitespace()
                || matches!(
                    ch,
                    '`' | '\u{061C}'
                        | '\u{200E}'
                        | '\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                        | '\u{FEFF}'
                )
            {
                return Err(UrlDenyReason::UnsafeControlOrBidi);
            }
        }
    }

    let colon = raw_url.find(':').ok_or(UrlDenyReason::MissingScheme)?;
    let scheme = SchemeName::parse(&raw_url[..colon])?;
    let remainder = &raw_url[colon + 1..];

    if let Some(after_slashes) = remainder.strip_prefix("//") {
        let auth_end = after_slashes
            .find(['/', '?', '#'])
            .unwrap_or(after_slashes.len());
        let authority = &after_slashes[..auth_end];
        if authority.contains('\\') {
            return Err(UrlDenyReason::UnsafeControlOrBidi);
        }
        // Reject `@` userinfo in hierarchical URLs (`https://bank.com@evil.com`) for http/https;
        // also require non-empty host on http/https and valid port syntax if `:port` is present.
        if authority.contains('@') {
            return Err(UrlDenyReason::InvalidAuthority);
        }
        let host = extract_validated_host(authority, scheme.is_http_family())?;
        Ok(ParsedUrlView {
            scheme,
            host,
            remainder,
        })
    } else if remainder.is_empty() {
        Err(UrlDenyReason::InvalidAuthority)
    } else {
        let opaque_end = remainder.find(['?', '#']).unwrap_or(remainder.len());
        let opaque = &remainder[..opaque_end];
        if opaque.contains('\\') {
            return Err(UrlDenyReason::UnsafeControlOrBidi);
        }
        let host = if scheme.as_str() == "mailto" {
            opaque
                .rsplit_once('@')
                .map(|(_, domain)| domain.trim_end_matches('.'))
                .filter(|d| !d.is_empty())
        } else {
            None
        };
        Ok(ParsedUrlView {
            scheme,
            host,
            remainder,
        })
    }
}

fn extract_validated_host(
    authority: &str,
    require_non_empty: bool,
) -> Result<Option<&str>, UrlDenyReason> {
    if authority.is_empty() {
        return if require_non_empty {
            Err(UrlDenyReason::InvalidAuthority)
        } else {
            Ok(None)
        };
    }

    let host = if let Some(after_bracket) = authority.strip_prefix('[') {
        let close = after_bracket
            .find(']')
            .ok_or(UrlDenyReason::InvalidAuthority)?;
        let v6_inner = &after_bracket[..close];
        if v6_inner.is_empty() {
            return Err(UrlDenyReason::InvalidAuthority);
        }
        let tail = &after_bracket[close + 1..];
        if !tail.is_empty() {
            let port_str = tail
                .strip_prefix(':')
                .ok_or(UrlDenyReason::InvalidAuthority)?;
            validate_port(port_str)?;
        }
        &authority[..=close + 1]
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        validate_port(port_str)?;
        h
    } else {
        authority
    };

    let host_clean = host.trim_end_matches('.');
    if host_clean.is_empty() || host_clean.contains(':') {
        return Err(UrlDenyReason::InvalidAuthority);
    }
    Ok(Some(host_clean))
}

fn validate_port(port_str: &str) -> Result<(), UrlDenyReason> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(UrlDenyReason::InvalidAuthority);
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| UrlDenyReason::InvalidAuthority)?;
    if port == 0 {
        return Err(UrlDenyReason::InvalidAuthority);
    }
    Ok(())
}

fn split_exact_fields<const N: usize>(line: &str) -> Result<[&str; N], UrlDenyReason> {
    let mut out = [""; N];
    let mut iter = line.split(' ');
    for slot in &mut out {
        *slot = iter.next().ok_or(UrlDenyReason::CorruptLedger)?;
    }
    if iter.next().is_some() {
        return Err(UrlDenyReason::CorruptLedger);
    }
    Ok(out)
}

/// Decodes and validates a CRC32-authenticated `CRNURL01` policy document into `out_rules` with
/// zero heap allocations once `out_rules` has capacity.
pub fn decode_policy_into(
    raw: &str,
    out_rules: &mut Vec<SchemeRouteRule>,
) -> Result<UrlRouterPolicy, UrlDenyReason> {
    out_rules.clear();
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(UrlDenyReason::CorruptLedger);
    };
    if magic != POLICY_MAGIC {
        return Err(UrlDenyReason::CorruptLedger);
    }
    let Some(crc_line) = lines.next() else {
        return Err(UrlDenyReason::CorruptLedger);
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(UrlDenyReason::CorruptLedger);
    };
    if crc_hex.len() != 8
        || !crc_hex
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(UrlDenyReason::CorruptLedger);
    }
    let expected_crc =
        u32::from_str_radix(crc_hex, 16).map_err(|_| UrlDenyReason::CorruptLedger)?;
    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .unwrap_or(raw.len());
    if crc32_ieee(&raw.as_bytes()[body_start..]) != expected_crc {
        return Err(UrlDenyReason::CorruptLedger);
    }

    let Some(policy_line) = lines.next() else {
        return Err(UrlDenyReason::CorruptLedger);
    };
    let pfields = split_exact_fields::<5>(policy_line)?;
    if pfields[0] != "POLICY" {
        return Err(UrlDenyReason::CorruptLedger);
    }
    let policy = UrlRouterPolicy {
        confirm_custom_schemes: parse_bool_bit(pfields[1])?,
        block_http_on_airgap: parse_bool_bit(pfields[2])?,
        block_all_while_locked: parse_bool_bit(pfields[3])?,
        max_launches_per_10s: pfields[4]
            .parse::<u32>()
            .map_err(|_| UrlDenyReason::CorruptLedger)?,
    };
    policy.validate()?;

    let mut seen_ids = [0u32; MAX_ROUTE_RULES];
    let mut seen_len = 0usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let fields = split_exact_fields::<8>(line)?;
        if fields[0] != "RULE" {
            return Err(UrlDenyReason::CorruptLedger);
        }
        if out_rules.len() >= MAX_ROUTE_RULES {
            return Err(UrlDenyReason::TooManyRoutes);
        }
        let rule_id = fields[1]
            .parse::<u32>()
            .map_err(|_| UrlDenyReason::CorruptLedger)?;
        if rule_id == 0 || seen_ids[..seen_len].contains(&rule_id) {
            return Err(UrlDenyReason::CorruptLedger);
        }
        seen_ids[seen_len] = rule_id;
        seen_len += 1;
        let scheme = SchemeName::parse(fields[2]).map_err(|_| UrlDenyReason::CorruptLedger)?;
        if scheme.is_dangerous() || scheme.as_str() == "file" {
            return Err(UrlDenyReason::CorruptLedger);
        }
        let host_suffix = if fields[3] == "-" {
            None
        } else {
            Some(HostSuffixPattern::parse(fields[3]).map_err(|_| UrlDenyReason::CorruptLedger)?)
        };
        let target = match (fields[4], fields[5]) {
            ("host_owner", "-") => UrlRouteTarget::HostOwnerShell,
            ("native_app", val) => UrlRouteTarget::NativeApp(
                val.parse::<u32>()
                    .map_err(|_| UrlDenyReason::CorruptLedger)?,
            ),
            ("container", val) => UrlRouteTarget::ContainerInstance(
                val.parse::<u32>()
                    .map_err(|_| UrlDenyReason::CorruptLedger)?,
            ),
            ("group", val) => UrlRouteTarget::ContainerGroup(
                ContainerGroupLabel::parse(val).map_err(|_| UrlDenyReason::CorruptLedger)?,
            ),
            _ => return Err(UrlDenyReason::CorruptLedger),
        };
        out_rules.push(SchemeRouteRule {
            rule_id,
            scheme,
            host_suffix,
            target,
            is_external_network: parse_bool_bit(fields[6])?,
            force_owner_confirm: parse_bool_bit(fields[7])?,
        });
    }

    Ok(policy)
}

/// Decodes and validates a CRC32-authenticated `CRNURL01` policy document.
pub fn decode_policy(raw: &str) -> Result<PersistedUrlRouterPolicy, UrlDenyReason> {
    let mut rules = Vec::with_capacity(8);
    let policy = decode_policy_into(raw, &mut rules)?;
    Ok(PersistedUrlRouterPolicy { policy, rules })
}

/// Decodes a `CRNURL01` policy store, resetting strictly fail-closed on any corruption.
pub fn decode_or_default(raw: &str) -> UrlRecoveryOutcome {
    match decode_policy(raw) {
        Ok(ok) => UrlRecoveryOutcome::Recovered(ok),
        Err(reason) => UrlRecoveryOutcome::ResetFailClosed {
            reason,
            fallback: PersistedUrlRouterPolicy {
                policy: UrlRouterPolicy::fail_closed(),
                rules: Vec::new(),
            },
        },
    }
}

/// Runs an offline pure-safe self-test covering routing, dangerous-scheme shield, container
/// `file:` rejection, Airgap/Lock-Screen gates, popup rate limiting, and `CRNURL01` codec.
pub fn run_selftest() -> Result<UrlSelftestSummary, UrlDenyReason> {
    let mut router = UrlSchemeRouter::new(UrlRouterPolicy {
        confirm_custom_schemes: true,
        block_http_on_airgap: true,
        block_all_while_locked: true,
        max_launches_per_10s: 2,
    })?;
    let https = SchemeName::parse("https")?;
    let deep = SchemeName::parse("cranos-app")?;
    let default_group = ContainerGroupLabel::parse("web")?;
    let work_group = ContainerGroupLabel::parse("work")?;

    router.register_route(SchemeRouteRule {
        rule_id: 1,
        scheme: https,
        host_suffix: None,
        target: UrlRouteTarget::ContainerGroup(default_group),
        is_external_network: true,
        force_owner_confirm: false,
    })?;
    router.register_route(SchemeRouteRule {
        rule_id: 2,
        scheme: https,
        host_suffix: Some(HostSuffixPattern::parse(".corp.example")?),
        target: UrlRouteTarget::ContainerGroup(work_group),
        is_external_network: true,
        force_owner_confirm: false,
    })?;
    router.register_route(SchemeRouteRule {
        rule_id: 3,
        scheme: deep,
        host_suffix: None,
        target: UrlRouteTarget::ContainerInstance(7),
        is_external_network: false,
        force_owner_confirm: false,
    })?;

    let d1 = router.route_url(
        UrlCaller::Container(1),
        "HTTPS://wiki.corp.example/docs",
        100,
    )?;
    if d1.rule_id != 2 || d1.require_owner_confirm {
        return Err(UrlDenyReason::InvalidRouteConfig);
    }
    let d2 = router.route_url(UrlCaller::Container(1), "cranos-app://open/view", 101)?;
    if d2.rule_id != 3 || !d2.require_owner_confirm {
        return Err(UrlDenyReason::InvalidRouteConfig);
    }
    // 3rd launch inside 10s hits PopupRateLimited (limit=2).
    if router.route_url(UrlCaller::Container(1), "https://example.org/", 102)
        != Err(UrlDenyReason::PopupRateLimited)
    {
        return Err(UrlDenyReason::PopupRateLimited);
    }

    if router.route_url(UrlCaller::Container(2), "javascript:alert(1)", 103)
        != Err(UrlDenyReason::DangerousSchemeBlocked)
    {
        return Err(UrlDenyReason::DangerousSchemeBlocked);
    }
    if router.route_url(UrlCaller::Container(2), "file:///etc/passwd", 104)
        != Err(UrlDenyReason::CrossBoundaryFileSchemeForbidden)
    {
        return Err(UrlDenyReason::CrossBoundaryFileSchemeForbidden);
    }
    if router.route_url(
        UrlCaller::Container(2),
        "https://safe.example/\u{202E}txt.sh",
        105,
    ) != Err(UrlDenyReason::UnsafeControlOrBidi)
    {
        return Err(UrlDenyReason::UnsafeControlOrBidi);
    }

    router.set_airgap_enabled(true);
    if router.route_url(UrlCaller::Container(2), "https://example.org/", 106)
        != Err(UrlDenyReason::BlockedAirgap)
    {
        return Err(UrlDenyReason::BlockedAirgap);
    }
    router.set_airgap_enabled(false);

    router.set_lock_screen_active(true);
    if router.route_url(UrlCaller::HostOwner, "cranos-app://open", 107)
        != Err(UrlDenyReason::BlockedLockScreen)
    {
        return Err(UrlDenyReason::BlockedLockScreen);
    }
    router.set_lock_screen_active(false);

    let encoded = router.encode_policy();
    let decoded = decode_policy(&encoded)?;
    if decoded.rules.len() != 3 {
        return Err(UrlDenyReason::CorruptLedger);
    }

    Ok(UrlSelftestSummary {
        routed_count: 2,
        blocked_dangerous_and_spoofs: 3,
        blocked_gates_and_rate: 3,
        ledger_checks: 1,
    })
}

const fn bool_byte(val: bool) -> u8 {
    if val { b'1' } else { b'0' }
}

fn push_u32_dec_bytes(out: &mut Vec<u8>, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[idx..]);
}

const fn u32_hex8_bytes(v: u32) -> [u8; 8] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 8];
    let mut i = 0usize;
    while i < 8 {
        let shift = (7 - i) * 4;
        out[i] = HEX[((v >> shift) & 0x0F) as usize];
        i += 1;
    }
    out
}

fn parse_bool_bit(raw: &str) -> Result<bool, UrlDenyReason> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(UrlDenyReason::CorruptLedger),
    }
}
