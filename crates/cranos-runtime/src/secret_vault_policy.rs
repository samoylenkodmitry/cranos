#![forbid(unsafe_code)]
//! Bare-metal secret vault policy, scoped container credential broker, clipboard password TTL
//! auto-clear guard, lock-screen / S3 auto-seal state machine, tamper-evident audit ring, and
//! CRC32-authenticated `CRNVLT01` policy metadata codec (Issues #2, #274, #279).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Isolated containers never receive raw master keys or unrestricted vault databases; every
//!   credential access requires an active unlock generation, an exact `(caller_id, scope)` match,
//!   and a bounded short-lived [`SecretLease`].
//! - Locking the screen, entering S3 sleep, or exceeding `idle_seal_timeout_ms` unconditionally
//!   seals the vault, invalidates all active leases, and immediately clears any copied clipboard
//!   secret slot.
//! - Non-exportable secrets (such as SSH private keys) strictly deny raw reads and clipboard
//!   copies while permitting sign-only digest operations inside the vault boundary.
//! - Raw secret bytes are never printed in `Debug` output, audit logs, or `CRNVLT01` metadata.

use alloc::{collections::VecDeque, string::String, vec::Vec};
use core::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

use crate::block_volume::{crc32_ieee, crc32_ieee_update};

/// Bare-metal secret vault policy ABI version (`"CRVL"` v1.0).
pub const SECRET_VAULT_POLICY_ABI_VERSION: u64 = 0x4352_564C_0001_0000;
/// Persistent vault policy metadata magic header (`"CRNVLT01"`).
pub const VAULT_POLICY_MAGIC: [u8; 8] = *b"CRNVLT01";
/// Persistent vault policy metadata format version.
pub const VAULT_POLICY_VERSION: u16 = 1;
/// Default idle auto-seal timeout in milliseconds (5 minutes).
pub const DEFAULT_IDLE_SEAL_TIMEOUT_MS: u64 = 300_000;
/// Minimum configurable idle auto-seal timeout in milliseconds (10 seconds).
pub const MIN_IDLE_SEAL_TIMEOUT_MS: u64 = 10_000;
/// Maximum configurable idle auto-seal timeout in milliseconds (1 hour).
pub const MAX_IDLE_SEAL_TIMEOUT_MS: u64 = 3_600_000;
/// Default clipboard password auto-clear TTL in milliseconds (30 seconds).
pub const DEFAULT_CLIPBOARD_TTL_MS: u64 = 30_000;
/// Minimum clipboard password TTL in milliseconds (1 second).
pub const MIN_CLIPBOARD_TTL_MS: u64 = 1_000;
/// Maximum clipboard password TTL in milliseconds (120 seconds).
pub const MAX_CLIPBOARD_TTL_MS: u64 = 120_000;
/// Default scoped credential lease TTL in milliseconds (60 seconds).
pub const DEFAULT_LEASE_TTL_MS: u64 = 60_000;
/// Minimum scoped credential lease TTL in milliseconds (1 second).
pub const MIN_LEASE_TTL_MS: u64 = 1_000;
/// Maximum scoped credential lease TTL in milliseconds (5 minutes).
pub const MAX_LEASE_TTL_MS: u64 = 300_000;
/// Default consecutive failed unlock attempts before exponential lockout triggers.
pub const DEFAULT_MAX_CONSECUTIVE_FAILURES: u8 = 5;
/// Maximum configurable consecutive failed unlock threshold.
pub const MAX_ALLOWED_CONSECUTIVE_FAILURES: u8 = 16;
/// Initial brute-force lockout backoff duration in milliseconds (2 seconds).
pub const BASE_LOCKOUT_BACKOFF_MS: u64 = 2_000;
/// Cap on exponential brute-force lockout backoff duration in milliseconds (5 minutes).
pub const MAX_LOCKOUT_BACKOFF_MS: u64 = 300_000;
/// Maximum secret entries held in one vault policy instance.
pub const MAX_VAULT_ENTRIES: usize = 64;
/// Maximum concurrently active scoped credential leases.
pub const MAX_ACTIVE_LEASES: usize = 64;
/// Maximum persisted pinned access rules in a `CRNVLT01` metadata blob.
pub const MAX_PINNED_RULES: usize = 64;
/// Maximum retained entries in the tamper-evident [`AuditRing`].
pub const MAX_AUDIT_RING_ENTRIES: usize = 256;

const HEADER_BYTES: usize = 40;
const RULE_WIRE_BYTES: usize = 52;
const CRC_BYTES: usize = 4;
const FLAG_AUTO_SEAL_ON_LOCK: u8 = 1 << 0;
const FLAG_AUTO_SEAL_ON_SUSPEND: u8 = 1 << 1;

/// Unique identifier for an isolated container or native application caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallerId(pub u64);

/// Unique identifier for a vault secret entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SecretEntryId(pub u32);

/// Monotonic identifier for a granted short-lived [`SecretLease`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(pub u64);

/// Reason the secret vault transitioned into or remains in the sealed state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SealReason {
    /// Vault has not yet been unlocked since cold boot.
    ColdBoot,
    /// User locked the screen (mandatory auto-seal).
    UserLockedScreen,
    /// System entered S3 sleep / suspend (mandatory auto-seal).
    SystemSuspendS3,
    /// Idle timeout elapsed with no authenticated vault activity.
    IdleTimeoutExpired,
    /// Consecutive authentication failures triggered brute-force lockout.
    TooManyAuthFailures,
    /// Owner explicitly sealed the vault.
    ManualLock,
}

impl SealReason {
    /// Stable lowercase identifier for audit logs and JSON telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdBoot => "cold_boot",
            Self::UserLockedScreen => "user_locked_screen",
            Self::SystemSuspendS3 => "system_suspend_s3",
            Self::IdleTimeoutExpired => "idle_timeout_expired",
            Self::TooManyAuthFailures => "too_many_auth_failures",
            Self::ManualLock => "manual_lock",
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::ColdBoot => 1,
            Self::UserLockedScreen => 2,
            Self::SystemSuspendS3 => 3,
            Self::IdleTimeoutExpired => 4,
            Self::TooManyAuthFailures => 5,
            Self::ManualLock => 6,
        }
    }
}

/// Live seal state of the bare-metal secret vault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultState {
    /// Vault is sealed; all credential requests fail closed.
    Sealed(SealReason),
    /// Vault is unlocked under a strictly monotonic `unlock_gen`.
    Unlocked {
        /// Monotonic generation counter invalidated on every seal transition.
        unlock_gen: u64,
        /// Timestamp in milliseconds when the vault was unlocked.
        unlocked_at_ms: u64,
        /// Timestamp in milliseconds of the last authorized vault activity.
        last_activity_ms: u64,
    },
}

impl VaultState {
    /// Returns `true` strictly when the vault is currently unlocked.
    pub const fn is_unlocked(self) -> bool {
        matches!(self, Self::Unlocked { .. })
    }

    /// Return the active unlock generation if unlocked.
    pub const fn unlock_gen(self) -> Option<u64> {
        match self {
            Self::Unlocked { unlock_gen, .. } => Some(unlock_gen),
            Self::Sealed(_) => None,
        }
    }
}

/// Narrow cryptographic scope pinning a secret entry to one origin, SSH key, Wi-Fi network, or
/// native application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecretScope {
    /// Browser credential pinned to the SHA-256 of an exact origin (scheme + host + port).
    BrowserOrigin {
        /// Domain-separated SHA-256 hash of the canonical browser origin.
        origin_hash: [u8; 32],
    },
    /// SSH identity pinned to its key fingerprint for sign-only operations.
    SshSignOnly {
        /// SHA-256 fingerprint of the SSH public key.
        key_fingerprint: [u8; 32],
    },
    /// Wi-Fi credential pinned to the SHA-256 hash of its SSID.
    WifiNetwork {
        /// Domain-separated SHA-256 hash of the Wi-Fi SSID.
        ssid_hash: [u8; 32],
    },
    /// Native CranOS application credential scoped to its numeric app ID.
    NativeApp {
        /// Native application identifier.
        app_id: u32,
    },
}

impl SecretScope {
    /// Build a [`SecretScope::BrowserOrigin`] from a canonical origin string.
    pub fn browser_origin(origin: &str) -> Self {
        Self::BrowserOrigin {
            origin_hash: sha256_chunks(&[b"CRNVLT-ORIGIN-V1", origin.as_bytes()]),
        }
    }

    /// Build a [`SecretScope::SshSignOnly`] from a 32-byte key fingerprint.
    pub const fn ssh_sign_only(key_fingerprint: [u8; 32]) -> Self {
        Self::SshSignOnly { key_fingerprint }
    }

    /// Build a [`SecretScope::WifiNetwork`] from a Wi-Fi SSID string.
    pub fn wifi_network(ssid: &str) -> Self {
        Self::WifiNetwork {
            ssid_hash: sha256_chunks(&[b"CRNVLT-WIFI-V1", ssid.as_bytes()]),
        }
    }

    /// Build a [`SecretScope::NativeApp`] from a native app identifier.
    pub const fn native_app(app_id: u32) -> Self {
        Self::NativeApp { app_id }
    }

    /// Stable wire discriminator used in audit logs and `CRNVLT01` rules.
    pub const fn kind_code(self) -> u8 {
        match self {
            Self::BrowserOrigin { .. } => 1,
            Self::SshSignOnly { .. } => 2,
            Self::WifiNetwork { .. } => 3,
            Self::NativeApp { .. } => 4,
        }
    }

    fn payload_bytes(self) -> [u8; 32] {
        match self {
            Self::BrowserOrigin { origin_hash } => origin_hash,
            Self::SshSignOnly { key_fingerprint } => key_fingerprint,
            Self::WifiNetwork { ssid_hash } => ssid_hash,
            Self::NativeApp { app_id } => {
                let mut out = [0u8; 32];
                out[0..4].copy_from_slice(&app_id.to_le_bytes());
                out
            }
        }
    }

    fn from_wire(kind: u8, payload: [u8; 32]) -> Option<Self> {
        match kind {
            1 => Some(Self::BrowserOrigin {
                origin_hash: payload,
            }),
            2 => Some(Self::SshSignOnly {
                key_fingerprint: payload,
            }),
            3 => Some(Self::WifiNetwork { ssid_hash: payload }),
            4 => {
                let app_id = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                Some(Self::NativeApp { app_id })
            }
            _ => None,
        }
    }
}

/// Access authorization rule governing whether a caller may obtain a [`SecretLease`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessPolicy {
    /// Unconditionally deny all broker requests for this entry.
    Deny,
    /// Require an explicit interactive user approval flag alongside an exact scope match.
    RequireExplicitApproval,
    /// Allow non-interactive leasing strictly when both caller ID and scope match pinned values.
    AllowPinnedCallerAndScope,
}

impl AccessPolicy {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Deny => 0,
            Self::RequireExplicitApproval => 1,
            Self::AllowPinnedCallerAndScope => 2,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Deny),
            1 => Some(Self::RequireExplicitApproval),
            2 => Some(Self::AllowPinnedCallerAndScope),
            _ => None,
        }
    }
}

/// Non-secret metadata describing a vault secret entry and its confinement rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretEntryMeta {
    /// Unique entry identifier.
    pub id: SecretEntryId,
    /// Non-secret human-readable label.
    pub label: String,
    /// Scope required for every broker lease request.
    pub scope: SecretScope,
    /// Pinned caller identity authorized under [`AccessPolicy::AllowPinnedCallerAndScope`].
    pub pinned_caller: CallerId,
    /// Entry authorization policy.
    pub access_policy: AccessPolicy,
    /// When `false`, raw secret export and clipboard copies are unconditionally denied.
    pub exportable: bool,
}

/// Secret byte wrapper whose `Debug` and `Display` implementations always emit `"[REDACTED]"`.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactedSecret(Vec<u8>);

impl RedactedSecret {
    /// Wrap secret bytes in a redacted container.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// Borrow the underlying secret bytes for an authorized caller.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl fmt::Display for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Short-lived scoped credential lease bound to one unlock generation, caller, and scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecretLease {
    /// Unique lease handle.
    pub lease_id: LeaseId,
    /// Vault entry authorized by this lease.
    pub entry_id: SecretEntryId,
    /// Exact caller permitted to present this lease.
    pub caller_id: CallerId,
    /// Exact scope pinned to this lease.
    pub scope: SecretScope,
    /// Vault unlock generation during which this lease was issued.
    pub unlock_gen: u64,
    /// Lease creation timestamp in milliseconds.
    pub issued_at_ms: u64,
    /// Lease expiration timestamp in milliseconds.
    pub expires_at_ms: u64,
    /// Whether `ReadRawSecret` / `CopyToClipboard` are allowed (`false` for non-exportable keys).
    pub allow_raw_read: bool,
}

/// Operation executed against a granted [`SecretLease`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecretOp {
    /// Read the raw secret value (denied fail-closed for non-exportable entries).
    ReadRawSecret,
    /// Compute an in-vault cryptographic signature over `digest` without exposing raw key bytes.
    SignDigest {
        /// 32-byte digest to sign inside the vault boundary.
        digest: [u8; 32],
    },
    /// Copy an exportable secret to the clipboard guarded by an auto-clear TTL.
    CopyToClipboard {
        /// Optional override TTL clamped to `[MIN_CLIPBOARD_TTL_MS, MAX_CLIPBOARD_TTL_MS]`.
        ttl_ms: Option<u64>,
    },
}

/// Result returned from an authorized [`SecretOp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SecretOpResult {
    /// Exportable secret payload wrapped in [`RedactedSecret`].
    RawSecret(RedactedSecret),
    /// Keyed SHA-256 signature computed inside the vault without exporting raw key material.
    Signature([u8; 32]),
    /// Secret staged into the TTL-guarded clipboard slot.
    CopiedToClipboard {
        /// Generation token identifying the armed clipboard slot.
        slot_generation: u64,
        /// Timestamp in milliseconds when the clipboard slot must be cleared.
        expires_at_ms: u64,
        /// Optional clear action emitted if a previous secret occupied the clipboard.
        replaced_previous: Option<ClearClipboardAction>,
    },
}

/// Reason a clipboard password slot was cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipboardClearReason {
    /// Bounded password TTL elapsed.
    TtlExpired,
    /// Vault sealed (lock screen, S3 suspend, idle timeout, manual lock, or auth failure).
    VaultSealed(SealReason),
    /// A newer copied secret replaced the previous slot.
    OverwrittenByNewSecret,
    /// Explicit manual clipboard clear.
    ManualClear,
}

/// Action instructing the desktop clipboard host to zeroize and clear a temporary password slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearClipboardAction {
    /// Slot generation token to clear.
    pub slot_generation: u64,
    /// Reason triggering the clear.
    pub reason: ClipboardClearReason,
    /// Timestamp in milliseconds when clearing was triggered.
    pub cleared_at_ms: u64,
}

struct ActiveClipboardSlot {
    slot_generation: u64,
    expires_at_ms: u64,
}

/// Clipboard password auto-clear TTL tracker ensuring copied passwords never linger indefinitely.
#[derive(Default)]
pub struct ClipboardSecretGuard {
    next_generation: u64,
    active: Option<ActiveClipboardSlot>,
    total_armed: u64,
    total_cleared: u64,
}

impl ClipboardSecretGuard {
    /// Create an empty clipboard password guard.
    pub const fn new() -> Self {
        Self {
            next_generation: 0,
            active: None,
            total_armed: 0,
            total_cleared: 0,
        }
    }

    /// Returns `true` when a temporary secret currently occupies the clipboard slot.
    pub const fn is_armed(&self) -> bool {
        self.active.is_some()
    }

    /// Return the active clipboard slot generation, if armed.
    pub const fn active_generation(&self) -> Option<u64> {
        match self.active {
            Some(ref slot) => Some(slot.slot_generation),
            None => None,
        }
    }

    /// Arm a bounded-TTL clipboard secret slot, returning `(generation, expires_at_ms, replaced)`.
    pub fn arm(&mut self, now_ms: u64, ttl_ms: u64) -> (u64, u64, Option<ClearClipboardAction>) {
        let clamped_ttl = ttl_ms.clamp(MIN_CLIPBOARD_TTL_MS, MAX_CLIPBOARD_TTL_MS);
        let replaced = self.active.take().map(|prev| {
            self.total_cleared = self.total_cleared.saturating_add(1);
            ClearClipboardAction {
                slot_generation: prev.slot_generation,
                reason: ClipboardClearReason::OverwrittenByNewSecret,
                cleared_at_ms: now_ms,
            }
        });
        self.next_generation = self.next_generation.saturating_add(1);
        let slot_gen = self.next_generation;
        let expires_at_ms = now_ms.saturating_add(clamped_ttl);
        self.active = Some(ActiveClipboardSlot {
            slot_generation: slot_gen,
            expires_at_ms,
        });
        self.total_armed = self.total_armed.saturating_add(1);
        (slot_gen, expires_at_ms, replaced)
    }

    /// Poll for TTL expiration at `now_ms`.
    pub fn poll(&mut self, now_ms: u64) -> Option<ClearClipboardAction> {
        let expired = self
            .active
            .as_ref()
            .is_some_and(|slot| now_ms >= slot.expires_at_ms);
        if expired && let Some(slot) = self.active.take() {
            self.total_cleared = self.total_cleared.saturating_add(1);
            return Some(ClearClipboardAction {
                slot_generation: slot.slot_generation,
                reason: ClipboardClearReason::TtlExpired,
                cleared_at_ms: now_ms,
            });
        }
        None
    }

    /// Unconditionally expire and clear any active clipboard secret when the vault seals.
    pub fn clear_on_seal(
        &mut self,
        reason: SealReason,
        now_ms: u64,
    ) -> Option<ClearClipboardAction> {
        self.active.take().map(|slot| {
            self.total_cleared = self.total_cleared.saturating_add(1);
            ClearClipboardAction {
                slot_generation: slot.slot_generation,
                reason: ClipboardClearReason::VaultSealed(reason),
                cleared_at_ms: now_ms,
            }
        })
    }

    /// Explicitly clear any active clipboard secret.
    pub fn clear_manual(&mut self, now_ms: u64) -> Option<ClearClipboardAction> {
        self.active.take().map(|slot| {
            self.total_cleared = self.total_cleared.saturating_add(1);
            ClearClipboardAction {
                slot_generation: slot.slot_generation,
                reason: ClipboardClearReason::ManualClear,
                cleared_at_ms: now_ms,
            }
        })
    }
}

/// Summary returned whenever the vault transitions into a sealed state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SealTransitionReport {
    /// Reason for sealing.
    pub reason: SealReason,
    /// Number of active scoped credential leases invalidated immediately.
    pub invalidated_leases: usize,
    /// Clipboard clear action emitted if a copied secret was active.
    pub clipboard_clear: Option<ClearClipboardAction>,
}

/// Summary returned by [`SecretVaultBroker::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickOutcome {
    /// Present if idle timeout auto-sealed the vault during this tick.
    pub auto_sealed: Option<SealTransitionReport>,
    /// Present if a clipboard secret TTL expired during this tick.
    pub clipboard_cleared: Option<ClearClipboardAction>,
    /// Number of expired leases purged from memory.
    pub expired_leases_purged: usize,
}

/// Event kind recorded in the tamper-evident [`AuditRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditAction {
    /// Master vault unlocked cleanly.
    UnlockSucceeded,
    /// Vault unlock failed or was blocked by brute-force backoff.
    UnlockFailed,
    /// Vault transitioned to sealed state.
    VaultSealed,
    /// Scoped credential lease granted.
    LeaseGranted,
    /// Scoped credential lease request denied fail-closed.
    LeaseDenied,
    /// Authorized secret operation executed.
    SecretOpExecuted,
    /// Secret operation denied fail-closed.
    SecretOpDenied,
    /// Clipboard secret TTL armed.
    ClipboardSecretArmed,
    /// Clipboard secret cleared.
    ClipboardSecretCleared,
}

impl AuditAction {
    const fn code(self) -> u8 {
        match self {
            Self::UnlockSucceeded => 1,
            Self::UnlockFailed => 2,
            Self::VaultSealed => 3,
            Self::LeaseGranted => 4,
            Self::LeaseDenied => 5,
            Self::SecretOpExecuted => 6,
            Self::SecretOpDenied => 7,
            Self::ClipboardSecretArmed => 8,
            Self::ClipboardSecretCleared => 9,
        }
    }
}

/// Single hash-chained audit record containing zero plaintext secret material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditEntry {
    /// Strictly monotonic sequence number starting at 1.
    pub seq: u64,
    /// Hash of the immediately preceding audit entry (`[0; 32]` for `seq == 1`).
    pub prev_hash: [u8; 32],
    /// Event timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Caller identifier if applicable.
    pub caller_id: Option<CallerId>,
    /// Scope kind code (`0` if not scope-bound).
    pub scope_kind: u8,
    /// Audited event kind.
    pub action: AuditAction,
    /// Whether the event represented an authorized action.
    pub allowed: bool,
    /// Numeric seal or error code (`0` on success).
    pub reason_code: u8,
    /// SHA-256 link hash committing to `prev_hash` and all fields above.
    pub entry_hash: [u8; 32],
}

impl AuditEntry {
    /// Recompute the expected SHA-256 link hash for tamper verification.
    pub fn recompute_hash(&self) -> [u8; 32] {
        let caller_raw = self.caller_id.map_or(0u64, |c| c.0);
        let has_caller = u8::from(self.caller_id.is_some());
        sha256_chunks(&[
            b"CRNVLT-AUDIT-V1",
            &self.seq.to_le_bytes(),
            &self.prev_hash,
            &self.timestamp_ms.to_le_bytes(),
            &[
                has_caller,
                self.scope_kind,
                self.action.code(),
                u8::from(self.allowed),
                self.reason_code,
            ],
            &caller_raw.to_le_bytes(),
        ])
    }
}

/// Bounded tamper-evident SHA-256 hash-chained audit ring.
#[derive(Default)]
pub struct AuditRing {
    entries: VecDeque<AuditEntry>,
    head_hash: [u8; 32],
    total_recorded: u64,
}

impl AuditRing {
    /// Create an empty tamper-evident audit ring.
    pub const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            head_hash: [0u8; 32],
            total_recorded: 0,
        }
    }

    /// Total audit events emitted since creation.
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Current SHA-256 head hash of the audit chain.
    pub const fn head_hash(&self) -> [u8; 32] {
        self.head_hash
    }

    /// Copies retained audit entries chronologically into `out`.
    pub fn write_entries_into(&self, out: &mut Vec<AuditEntry>) {
        out.clear();
        let (front, back) = self.entries.as_slices();
        out.reserve(front.len() + back.len());
        out.extend_from_slice(front);
        out.extend_from_slice(back);
    }

    /// Return a chronological copy of retained audit entries.
    pub fn entries(&self) -> Vec<AuditEntry> {
        let mut out = Vec::with_capacity(self.entries.len());
        self.write_entries_into(&mut out);
        out
    }

    /// Append one event to the hash-chained ring, evicting the oldest entry past capacity.
    pub fn record(
        &mut self,
        timestamp_ms: u64,
        caller_id: Option<CallerId>,
        scope_kind: u8,
        action: AuditAction,
        allowed: bool,
        reason_code: u8,
    ) -> AuditEntry {
        let seq = self.total_recorded.saturating_add(1);
        let mut entry = AuditEntry {
            seq,
            prev_hash: self.head_hash,
            timestamp_ms,
            caller_id,
            scope_kind,
            action,
            allowed,
            reason_code,
            entry_hash: [0u8; 32],
        };
        entry.entry_hash = entry.recompute_hash();
        self.head_hash = entry.entry_hash;
        self.total_recorded = seq;
        if self.entries.len() >= MAX_AUDIT_RING_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
        entry
    }

    /// Verify cryptographic continuity and digest integrity across all retained audit entries
    /// with zero heap allocations.
    pub fn verify_chain(&self) -> bool {
        let (front, back) = self.entries.as_slices();
        verify_audit_slices(&[front, back])
    }
}

fn verify_audit_slices(slices: &[&[AuditEntry]]) -> bool {
    let mut prev: Option<&AuditEntry> = None;
    for &entries in slices {
        for entry in entries {
            if entry.seq == 0 {
                return false;
            }
            if let Some(p) = prev {
                if entry.seq != p.seq.saturating_add(1)
                    || !ct_eq_32(&entry.prev_hash, &p.entry_hash)
                {
                    return false;
                }
            } else if entry.seq == 1 && !ct_eq_32(&entry.prev_hash, &[0u8; 32]) {
                return false;
            }
            let expected = entry.recompute_hash();
            if !ct_eq_32(&entry.entry_hash, &expected) {
                return false;
            }
            prev = Some(entry);
        }
    }
    true
}

/// Verify continuity and SHA-256 integrity of a contiguous audit entry slice.
pub fn verify_audit_slice(entries: &[AuditEntry]) -> bool {
    verify_audit_slices(&[entries])
}

/// Fail-closed error variants returned by [`SecretVaultBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultError {
    /// Vault is currently sealed; unlock required before any broker operation.
    VaultSealed(SealReason),
    /// Supplied master passphrase is empty or incorrect.
    InvalidCredentials,
    /// Repeated authentication failures triggered brute-force lockout.
    LockedOutTooManyFailures {
        /// Remaining backoff wait in milliseconds before the next attempt is accepted.
        retry_after_ms: u64,
    },
    /// Unlock attempt arrived while brute-force exponential backoff is still active.
    AuthBackoffActive {
        /// Remaining backoff wait in milliseconds.
        retry_after_ms: u64,
    },
    /// Target secret entry does not exist.
    EntryNotFound,
    /// Entry ID already registered in this vault.
    DuplicateEntry,
    /// Vault entry or active lease table reached bounded capacity.
    CapacityExceeded,
    /// Entry policy explicitly denies access.
    AccessDeniedByPolicy,
    /// Entry policy requires explicit interactive user approval.
    ExplicitApprovalRequired,
    /// Caller identity does not match the entry's pinned caller or lease owner.
    CallerNotPinned,
    /// Requested scope hash or kind does not match the entry's pinned scope.
    ScopeMismatch,
    /// Lease handle is invalid or has been revoked.
    InvalidOrRevokedLease,
    /// Lease was issued under a prior unlock generation invalidated by sealing.
    StaleUnlockGeneration,
    /// Lease TTL has expired.
    LeaseExpired,
    /// Raw secret read or clipboard copy attempted on a non-exportable secret (e.g. SSH key).
    SecretNonExportable,
    /// Policy configuration violates mandatory lock-screen / sleep / bounds invariants.
    InvalidPolicyConfig,
}

impl VaultError {
    const fn code(self) -> u8 {
        match self {
            Self::VaultSealed(_) => 1,
            Self::InvalidCredentials => 2,
            Self::LockedOutTooManyFailures { .. } => 3,
            Self::AuthBackoffActive { .. } => 4,
            Self::EntryNotFound => 5,
            Self::DuplicateEntry => 6,
            Self::CapacityExceeded => 7,
            Self::AccessDeniedByPolicy => 8,
            Self::ExplicitApprovalRequired => 9,
            Self::CallerNotPinned => 10,
            Self::ScopeMismatch => 11,
            Self::InvalidOrRevokedLease => 12,
            Self::StaleUnlockGeneration => 13,
            Self::LeaseExpired => 14,
            Self::SecretNonExportable => 15,
            Self::InvalidPolicyConfig => 16,
        }
    }
}

impl fmt::Display for VaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VaultSealed(reason) => write!(f, "vault is sealed ({})", reason.as_str()),
            Self::InvalidCredentials => f.write_str("invalid vault unlock credentials"),
            Self::LockedOutTooManyFailures { retry_after_ms } => {
                write!(f, "vault locked out after failures ({retry_after_ms}ms)")
            }
            Self::AuthBackoffActive { retry_after_ms } => {
                write!(f, "vault unlock backoff active ({retry_after_ms}ms)")
            }
            Self::EntryNotFound => f.write_str("secret entry not found"),
            Self::DuplicateEntry => f.write_str("duplicate secret entry id"),
            Self::CapacityExceeded => f.write_str("vault capacity exceeded"),
            Self::AccessDeniedByPolicy => f.write_str("secret access denied by policy"),
            Self::ExplicitApprovalRequired => {
                f.write_str("explicit user approval required for secret access")
            }
            Self::CallerNotPinned => f.write_str("caller does not match pinned secret owner"),
            Self::ScopeMismatch => f.write_str("requested secret scope does not match entry"),
            Self::InvalidOrRevokedLease => f.write_str("secret lease is invalid or revoked"),
            Self::StaleUnlockGeneration => f.write_str("secret lease unlock generation is stale"),
            Self::LeaseExpired => f.write_str("secret lease has expired"),
            Self::SecretNonExportable => {
                f.write_str("non-exportable secret permits sign-only operations")
            }
            Self::InvalidPolicyConfig => f.write_str("invalid vault policy configuration"),
        }
    }
}

impl core::error::Error for VaultError {}

/// Persisted pinned access rule stored in `CRNVLT01` metadata (zero plaintext secrets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedAccessRule {
    /// Secret entry identifier.
    pub entry_id: SecretEntryId,
    /// Pinned container or app caller identity.
    pub pinned_caller: CallerId,
    /// Pinned cryptographic scope.
    pub scope: SecretScope,
    /// Access policy for this entry.
    pub access_policy: AccessPolicy,
    /// Whether raw export is permitted (`false` for sign-only keys).
    pub exportable: bool,
}

/// Errors returned while decoding a `CRNVLT01` policy metadata record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultCodecError {
    /// Input buffer is shorter than the fixed header + CRC32 footer or declared rules.
    Truncated,
    /// Magic header does not match [`VAULT_POLICY_MAGIC`].
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion,
    /// Trailing IEEE CRC32 checksum failed.
    CrcMismatch,
    /// Rule count or trailing byte length is malformed.
    MalformedLayout,
    /// Invalid scope or access-policy discriminant.
    InvalidDiscriminant,
    /// Decoded policy violates mandatory auto-seal or threshold invariants.
    InvariantViolation,
}

impl fmt::Display for VaultCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::Truncated => "truncated CRNVLT01 metadata",
            Self::InvalidMagic => "invalid CRNVLT01 magic",
            Self::UnsupportedVersion => "unsupported CRNVLT01 version",
            Self::CrcMismatch => "CRNVLT01 CRC32 mismatch",
            Self::MalformedLayout => "malformed CRNVLT01 layout",
            Self::InvalidDiscriminant => "invalid CRNVLT01 enum discriminant",
            Self::InvariantViolation => "CRNVLT01 mandatory safety invariant violated",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for VaultCodecError {}

/// Persistent `CRNVLT01` vault policy metadata (thresholds and pinned rules, zero plaintext
/// secrets).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultPolicyConfig {
    /// Idle duration in milliseconds after which an unlocked vault auto-seals.
    pub idle_seal_timeout_ms: u64,
    /// Default clipboard password auto-clear TTL in milliseconds.
    pub clipboard_ttl_ms: u64,
    /// Default scoped credential lease TTL in milliseconds.
    pub default_lease_ttl_ms: u64,
    /// Consecutive unlock failures allowed before exponential lockout engages.
    pub max_consecutive_failures: u8,
    /// Mandatory invariant: locking the screen unconditionally seals the vault.
    pub auto_seal_on_lock_screen: bool,
    /// Mandatory invariant: entering S3 sleep unconditionally seals the vault.
    pub auto_seal_on_suspend: bool,
    /// Persisted pinned caller/scope access rules (zero plaintext secret material).
    pub rules: Vec<PinnedAccessRule>,
}

impl Default for VaultPolicyConfig {
    fn default() -> Self {
        Self {
            idle_seal_timeout_ms: DEFAULT_IDLE_SEAL_TIMEOUT_MS,
            clipboard_ttl_ms: DEFAULT_CLIPBOARD_TTL_MS,
            default_lease_ttl_ms: DEFAULT_LEASE_TTL_MS,
            max_consecutive_failures: DEFAULT_MAX_CONSECUTIVE_FAILURES,
            auto_seal_on_lock_screen: true,
            auto_seal_on_suspend: true,
            rules: Vec::new(),
        }
    }
}

impl VaultPolicyConfig {
    fn validate_header_with_rule_count(&self, rule_count: usize) -> Result<(), VaultError> {
        if !self.auto_seal_on_lock_screen
            || !self.auto_seal_on_suspend
            || !(MIN_IDLE_SEAL_TIMEOUT_MS..=MAX_IDLE_SEAL_TIMEOUT_MS)
                .contains(&self.idle_seal_timeout_ms)
            || !(MIN_CLIPBOARD_TTL_MS..=MAX_CLIPBOARD_TTL_MS).contains(&self.clipboard_ttl_ms)
            || !(MIN_LEASE_TTL_MS..=MAX_LEASE_TTL_MS).contains(&self.default_lease_ttl_ms)
            || self.max_consecutive_failures == 0
            || self.max_consecutive_failures > MAX_ALLOWED_CONSECUTIVE_FAILURES
            || rule_count > MAX_PINNED_RULES
        {
            return Err(VaultError::InvalidPolicyConfig);
        }
        Ok(())
    }

    fn header_wire_bytes(&self, rule_count: usize) -> [u8; HEADER_BYTES] {
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(&VAULT_POLICY_MAGIC);
        hdr[8..10].copy_from_slice(&VAULT_POLICY_VERSION.to_le_bytes());
        let mut flags = 0u8;
        if self.auto_seal_on_lock_screen {
            flags |= FLAG_AUTO_SEAL_ON_LOCK;
        }
        if self.auto_seal_on_suspend {
            flags |= FLAG_AUTO_SEAL_ON_SUSPEND;
        }
        hdr[10] = flags;
        hdr[11] = self.max_consecutive_failures;
        hdr[12..14].copy_from_slice(&(rule_count as u16).to_le_bytes());
        hdr[16..24].copy_from_slice(&self.idle_seal_timeout_ms.to_le_bytes());
        hdr[24..32].copy_from_slice(&self.clipboard_ttl_ms.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.default_lease_ttl_ms.to_le_bytes());
        hdr
    }

    /// Validate all mandatory auto-seal and timeout bounds.
    pub fn validate(&self) -> Result<(), VaultError> {
        self.validate_header_with_rule_count(self.rules.len())
    }

    /// Encode this policy metadata into `out` in CRC32-authenticated `CRNVLT01` format.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), VaultError> {
        self.validate()?;
        encode_rules_with_header(self, self.rules.iter().copied(), self.rules.len(), out);
        Ok(())
    }

    /// Encode this policy metadata into the CRC32-authenticated `CRNVLT01` wire format.
    pub fn encode(&self) -> Result<Vec<u8>, VaultError> {
        let mut out =
            Vec::with_capacity(HEADER_BYTES + self.rules.len() * RULE_WIRE_BYTES + CRC_BYTES);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decode and authenticate a `CRNVLT01` policy metadata blob fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VaultCodecError> {
        if bytes.len() < HEADER_BYTES + CRC_BYTES {
            return Err(VaultCodecError::Truncated);
        }
        if bytes[0..8] != VAULT_POLICY_MAGIC {
            return Err(VaultCodecError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != VAULT_POLICY_VERSION {
            return Err(VaultCodecError::UnsupportedVersion);
        }
        let payload_end = bytes.len() - CRC_BYTES;
        let stored_crc = read_u32(bytes, payload_end);
        if stored_crc != crc32_ieee(&bytes[..payload_end]) {
            return Err(VaultCodecError::CrcMismatch);
        }
        let flags = bytes[10];
        let max_consecutive_failures = bytes[11];
        let rule_count = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
        if rule_count > MAX_PINNED_RULES {
            return Err(VaultCodecError::MalformedLayout);
        }
        let expected_len = HEADER_BYTES + rule_count * RULE_WIRE_BYTES + CRC_BYTES;
        if bytes.len() != expected_len {
            return Err(VaultCodecError::MalformedLayout);
        }
        let idle_seal_timeout_ms = read_u64(bytes, 16);
        let clipboard_ttl_ms = read_u64(bytes, 24);
        let default_lease_ttl_ms = read_u64(bytes, 32);

        let mut rules = Vec::with_capacity(rule_count);
        let mut pos = HEADER_BYTES;
        for _ in 0..rule_count {
            let entry_id = SecretEntryId(read_u32(bytes, pos));
            let pinned_caller = CallerId(read_u64(bytes, pos + 4));
            let scope_kind = bytes[pos + 12];
            let access_policy = AccessPolicy::from_u8(bytes[pos + 13])
                .ok_or(VaultCodecError::InvalidDiscriminant)?;
            let exportable = match bytes[pos + 14] {
                0 => false,
                1 => true,
                _ => return Err(VaultCodecError::InvalidDiscriminant),
            };
            let mut scope_payload = [0u8; 32];
            scope_payload.copy_from_slice(&bytes[pos + 16..pos + 48]);
            let scope = SecretScope::from_wire(scope_kind, scope_payload)
                .ok_or(VaultCodecError::InvalidDiscriminant)?;
            rules.push(PinnedAccessRule {
                entry_id,
                pinned_caller,
                scope,
                access_policy,
                exportable,
            });
            pos += RULE_WIRE_BYTES;
        }

        let cfg = Self {
            idle_seal_timeout_ms,
            clipboard_ttl_ms,
            default_lease_ttl_ms,
            max_consecutive_failures,
            auto_seal_on_lock_screen: (flags & FLAG_AUTO_SEAL_ON_LOCK) != 0,
            auto_seal_on_suspend: (flags & FLAG_AUTO_SEAL_ON_SUSPEND) != 0,
            rules,
        };
        cfg.validate()
            .map_err(|_| VaultCodecError::InvariantViolation)?;
        Ok(cfg)
    }

    /// Decode `CRNVLT01` metadata or fall back fail-closed to strict defaults if corrupted.
    ///
    /// Returns `(config, fell_back_to_default)`.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(cfg) => (cfg, false),
            Err(_) => (Self::default(), true),
        }
    }

    /// Return the IEEE CRC32 checksum of this configuration's encoded `CRNVLT01` blob
    /// without heap allocations.
    pub fn crc32(&self) -> Result<u32, VaultError> {
        self.validate()?;
        let hdr = self.header_wire_bytes(self.rules.len());
        let mut crc = crc32_ieee_update(0, &hdr);
        let mut rule_buf = [0u8; RULE_WIRE_BYTES];
        for rule in &self.rules {
            write_rule_bytes(rule, &mut rule_buf);
            crc = crc32_ieee_update(crc, &rule_buf);
        }
        Ok(crc)
    }
}

fn write_rule_bytes(rule: &PinnedAccessRule, dst: &mut [u8; RULE_WIRE_BYTES]) {
    dst[0..4].copy_from_slice(&rule.entry_id.0.to_le_bytes());
    dst[4..12].copy_from_slice(&rule.pinned_caller.0.to_le_bytes());
    dst[12] = rule.scope.kind_code();
    dst[13] = rule.access_policy.to_u8();
    dst[14] = u8::from(rule.exportable);
    dst[15] = 0;
    dst[16..48].copy_from_slice(&rule.scope.payload_bytes());
    dst[48..52].fill(0);
}

fn encode_rules_with_header(
    policy: &VaultPolicyConfig,
    rules: impl Iterator<Item = PinnedAccessRule>,
    rule_count: usize,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(HEADER_BYTES + rule_count * RULE_WIRE_BYTES + CRC_BYTES);
    let hdr = policy.header_wire_bytes(rule_count);
    out.extend_from_slice(&hdr);
    let mut rule_buf = [0u8; RULE_WIRE_BYTES];
    for rule in rules {
        write_rule_bytes(&rule, &mut rule_buf);
        out.extend_from_slice(&rule_buf);
    }
    let crc = crc32_ieee(out);
    out.extend_from_slice(&crc.to_le_bytes());
}

struct StoredSecretEntry {
    meta: SecretEntryMeta,
    secret: RedactedSecret,
}

/// Live telemetry counters tracked by [`SecretVaultBroker`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaultStats {
    /// Total registered secret entries.
    pub entry_count: usize,
    /// Currently active scoped credential leases.
    pub active_leases: usize,
    /// Consecutive failed unlock attempts since last success.
    pub consecutive_failures: u8,
    /// Total granted scoped leases over the vault's lifetime.
    pub leases_granted: u64,
    /// Total denied lease and secret operation requests over the vault's lifetime.
    pub requests_denied: u64,
    /// Total lock/sleep/idle/manual auto-seal events executed.
    pub seal_events: u64,
    /// Total clipboard secret clears triggered.
    pub clipboard_clears: u64,
    /// Total audit events recorded in [`AuditRing`].
    pub audit_events: u64,
}

/// Deterministic summary emitted by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaultSelftestReport {
    /// `true` strictly when every seal, broker, adversarial, redaction, and codec check passed.
    pub passed: bool,
    /// Whether lock-screen, S3 suspend, and idle auto-seal + lease/clipboard invalidation passed.
    pub auto_seal_verified: bool,
    /// Whether brute-force exponential backoff lockout and recovery passed.
    pub lockout_backoff_verified: bool,
    /// Whether non-exportable SSH sign-only vs exportable raw-read enforcement passed.
    pub sign_only_enforced: bool,
    /// Number of adversarial unauthorized access probes tested.
    pub adversarial_probes_tested: u32,
    /// Number of adversarial probes rejected fail-closed.
    pub adversarial_probes_denied: u32,
    /// Unauthorized secret disclosures observed (invariant: 0).
    pub unauthorized_disclosures: u64,
    /// Whether raw secret redaction in `Debug` and status summaries passed.
    pub redaction_verified: bool,
    /// Whether `CRNVLT01` round-trip, tamper rejection, and `decode_or_default` fallback passed.
    pub codec_roundtrip_verified: bool,
    /// Whether the tamper-evident SHA-256 [`AuditRing`] verified intact.
    pub audit_chain_verified: bool,
}

/// Bare-metal secret vault broker enforcing lock/sleep auto-seal, pinned container credential
/// leases, sign-only key isolation, clipboard password TTL clearing, and redacted auditing.
pub struct SecretVaultBroker {
    policy: VaultPolicyConfig,
    master_key_hash: [u8; 32],
    state: VaultState,
    next_unlock_gen: u64,
    next_lease_id: u64,
    consecutive_failures: u8,
    lockout_until_ms: u64,
    entries: Vec<StoredSecretEntry>,
    entry_index: Vec<(SecretEntryId, u8)>,
    active_leases: Vec<SecretLease>,
    min_lease_expiry_ms: u64,
    clipboard: ClipboardSecretGuard,
    audit: AuditRing,
    leases_granted: u64,
    requests_denied: u64,
    seal_events: u64,
}

impl fmt::Debug for SecretVaultBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretVaultBroker")
            .field("state", &self.state)
            .field("entry_count", &self.entries.len())
            .field("active_leases", &self.active_leases.len())
            .field("clipboard_armed", &self.clipboard.is_armed())
            .field("master_key", &"[REDACTED]")
            .finish()
    }
}

impl SecretVaultBroker {
    /// Create a newly sealed vault initialized with `policy` and a master unlock passphrase
    /// (stored exclusively as a domain-separated SHA-256 verifier).
    pub fn new(policy: VaultPolicyConfig, master_passphrase: &[u8]) -> Result<Self, VaultError> {
        policy.validate()?;
        if master_passphrase.is_empty() {
            return Err(VaultError::InvalidCredentials);
        }
        Ok(Self {
            policy,
            master_key_hash: derive_master_verifier(master_passphrase),
            state: VaultState::Sealed(SealReason::ColdBoot),
            next_unlock_gen: 0,
            next_lease_id: 0,
            consecutive_failures: 0,
            lockout_until_ms: 0,
            entries: Vec::new(),
            entry_index: Vec::new(),
            active_leases: Vec::new(),
            min_lease_expiry_ms: u64::MAX,
            clipboard: ClipboardSecretGuard::new(),
            audit: AuditRing::new(),
            leases_granted: 0,
            requests_denied: 0,
            seal_events: 0,
        })
    }

    #[inline]
    fn find_entry(&self, entry_id: SecretEntryId) -> Option<&StoredSecretEntry> {
        self.entry_index
            .binary_search_by_key(&entry_id, |&(id, _)| id)
            .ok()
            .map(|pos| &self.entries[usize::from(self.entry_index[pos].1)])
    }

    /// Return the active vault policy configuration.
    pub const fn policy(&self) -> &VaultPolicyConfig {
        &self.policy
    }

    /// Return the current vault seal state.
    pub const fn state(&self) -> VaultState {
        self.state
    }

    /// Return live vault accounting counters.
    pub fn stats(&self) -> VaultStats {
        VaultStats {
            entry_count: self.entries.len(),
            active_leases: self.active_leases.len(),
            consecutive_failures: self.consecutive_failures,
            leases_granted: self.leases_granted,
            requests_denied: self.requests_denied,
            seal_events: self.seal_events,
            clipboard_clears: self.clipboard.total_cleared,
            audit_events: self.audit.total_recorded(),
        }
    }

    /// Borrow the tamper-evident [`AuditRing`].
    pub const fn audit_ring(&self) -> &AuditRing {
        &self.audit
    }

    /// Borrow the [`ClipboardSecretGuard`].
    pub const fn clipboard_guard(&self) -> &ClipboardSecretGuard {
        &self.clipboard
    }

    /// Render a redacted diagnostic status line into `out` without secret bytes or
    /// temporary allocations.
    pub fn status_summary_into(&self, out: &mut String) {
        out.clear();
        match self.state {
            VaultState::Sealed(reason) => {
                let _ = write!(out, "state=sealed({})", reason.as_str());
            }
            VaultState::Unlocked { unlock_gen, .. } => {
                let _ = write!(out, "state=unlocked(gen={unlock_gen})");
            }
        }
        let _ = write!(
            out,
            " entries={} leases={} clipboard_armed={} denied={} audit={}",
            self.entries.len(),
            self.active_leases.len(),
            self.clipboard.is_armed(),
            self.requests_denied,
            self.audit.total_recorded(),
        );
    }

    /// Render a redacted diagnostic status line guaranteed never to emit secret bytes.
    pub fn status_summary(&self) -> String {
        let mut out = String::with_capacity(96);
        self.status_summary_into(&mut out);
        out
    }

    /// Register a secret entry and its confinement metadata inside the vault.
    pub fn insert_entry(
        &mut self,
        meta: SecretEntryMeta,
        secret_bytes: Vec<u8>,
    ) -> Result<(), VaultError> {
        if self.entries.len() >= MAX_VAULT_ENTRIES {
            return Err(VaultError::CapacityExceeded);
        }
        let id = meta.id;
        let Err(idx_pos) = self.entry_index.binary_search_by_key(&id, |&(eid, _)| eid) else {
            return Err(VaultError::DuplicateEntry);
        };
        if secret_bytes.is_empty() {
            return Err(VaultError::InvalidCredentials);
        }
        let slot_idx = self.entries.len() as u8;
        self.entries.push(StoredSecretEntry {
            meta,
            secret: RedactedSecret::new(secret_bytes),
        });
        self.entry_index.insert(idx_pos, (id, slot_idx));
        Ok(())
    }

    /// Export non-secret policy metadata and pinned access rules directly into `out`.
    pub fn export_policy_metadata_into(&self, out: &mut Vec<u8>) -> Result<(), VaultError> {
        self.policy
            .validate_header_with_rule_count(self.entries.len())?;
        encode_rules_with_header(
            &self.policy,
            self.entries.iter().map(|e| PinnedAccessRule {
                entry_id: e.meta.id,
                pinned_caller: e.meta.pinned_caller,
                scope: e.meta.scope,
                access_policy: e.meta.access_policy,
                exportable: e.meta.exportable,
            }),
            self.entries.len(),
            out,
        );
        Ok(())
    }

    /// Export non-secret policy metadata and pinned access rules as `CRNVLT01` bytes.
    pub fn export_policy_metadata(&self) -> Result<Vec<u8>, VaultError> {
        let mut out =
            Vec::with_capacity(HEADER_BYTES + self.entries.len() * RULE_WIRE_BYTES + CRC_BYTES);
        self.export_policy_metadata_into(&mut out)?;
        Ok(out)
    }

    /// Attempt to unlock the vault with `passphrase` at `now_ms`, enforcing exponential brute-force
    /// lockout after repeated failures.
    pub fn unlock(&mut self, passphrase: &[u8], now_ms: u64) -> Result<u64, VaultError> {
        if now_ms < self.lockout_until_ms {
            let retry_after_ms = self.lockout_until_ms - now_ms;
            let err = VaultError::AuthBackoffActive { retry_after_ms };
            self.requests_denied = self.requests_denied.saturating_add(1);
            self.audit.record(
                now_ms,
                None,
                0,
                AuditAction::UnlockFailed,
                false,
                err.code(),
            );
            return Err(err);
        }

        let valid = !passphrase.is_empty()
            && ct_eq_32(&derive_master_verifier(passphrase), &self.master_key_hash);
        if !valid {
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
            self.requests_denied = self.requests_denied.saturating_add(1);
            if self.consecutive_failures >= self.policy.max_consecutive_failures {
                let extra = u32::from(
                    self.consecutive_failures
                        .saturating_sub(self.policy.max_consecutive_failures),
                )
                .min(8);
                let backoff = BASE_LOCKOUT_BACKOFF_MS
                    .saturating_mul(1u64 << extra)
                    .min(MAX_LOCKOUT_BACKOFF_MS);
                self.lockout_until_ms = now_ms.saturating_add(backoff);
                let _ = self.seal_now(SealReason::TooManyAuthFailures, now_ms);
                let err = VaultError::LockedOutTooManyFailures {
                    retry_after_ms: backoff,
                };
                self.audit.record(
                    now_ms,
                    None,
                    0,
                    AuditAction::UnlockFailed,
                    false,
                    err.code(),
                );
                return Err(err);
            }
            let err = VaultError::InvalidCredentials;
            self.audit.record(
                now_ms,
                None,
                0,
                AuditAction::UnlockFailed,
                false,
                err.code(),
            );
            return Err(err);
        }

        self.consecutive_failures = 0;
        self.lockout_until_ms = 0;
        self.next_unlock_gen = self.next_unlock_gen.saturating_add(1);
        let unlock_gen = self.next_unlock_gen;
        self.state = VaultState::Unlocked {
            unlock_gen,
            unlocked_at_ms: now_ms,
            last_activity_ms: now_ms,
        };
        self.audit
            .record(now_ms, None, 0, AuditAction::UnlockSucceeded, true, 0);
        Ok(unlock_gen)
    }

    /// Mandatory lock-screen auto-seal hook: immediately seals the vault, invalidates all active
    /// scoped leases, and clears any active clipboard password slot.
    pub fn on_lock_screen(&mut self, now_ms: u64) -> SealTransitionReport {
        self.seal_now(SealReason::UserLockedScreen, now_ms)
    }

    /// Mandatory S3 suspend auto-seal hook: immediately seals the vault, invalidates all active
    /// scoped leases, and clears any active clipboard password slot.
    pub fn on_suspend(&mut self, now_ms: u64) -> SealTransitionReport {
        self.seal_now(SealReason::SystemSuspendS3, now_ms)
    }

    /// Manually seal the vault immediately.
    pub fn manual_lock(&mut self, now_ms: u64) -> SealTransitionReport {
        self.seal_now(SealReason::ManualLock, now_ms)
    }

    /// Advance time to enforce idle auto-seal, clipboard password TTL clearing, and expired lease
    /// reclamation.
    pub fn tick(&mut self, now_ms: u64) -> TickOutcome {
        let mut auto_sealed = None;
        if let VaultState::Unlocked {
            last_activity_ms, ..
        } = self.state
            && now_ms.saturating_sub(last_activity_ms) >= self.policy.idle_seal_timeout_ms
        {
            auto_sealed = Some(self.seal_now(SealReason::IdleTimeoutExpired, now_ms));
        }

        let clipboard_cleared = if let Some(report) = auto_sealed {
            report.clipboard_clear
        } else {
            let cleared = self.clipboard.poll(now_ms);
            if cleared.is_some() {
                self.audit.record(
                    now_ms,
                    None,
                    0,
                    AuditAction::ClipboardSecretCleared,
                    true,
                    0,
                );
            }
            cleared
        };

        let expired_leases_purged =
            if !self.active_leases.is_empty() && now_ms >= self.min_lease_expiry_ms {
                let before = self.active_leases.len();
                let mut next_min = u64::MAX;
                self.active_leases.retain(|l| {
                    let keep = now_ms < l.expires_at_ms;
                    if keep {
                        next_min = next_min.min(l.expires_at_ms);
                    }
                    keep
                });
                self.min_lease_expiry_ms = next_min;
                before - self.active_leases.len()
            } else {
                0
            };

        TickOutcome {
            auto_sealed,
            clipboard_cleared,
            expired_leases_purged,
        }
    }

    /// Request a short-lived scoped credential lease for `entry_id` on behalf of `caller_id`.
    pub fn request_lease(
        &mut self,
        caller_id: CallerId,
        entry_id: SecretEntryId,
        requested_scope: SecretScope,
        explicit_user_approval: bool,
        ttl_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<SecretLease, VaultError> {
        let _ = self.tick(now_ms);
        let unlock_gen = match self.state {
            VaultState::Unlocked { unlock_gen, .. } => unlock_gen,
            VaultState::Sealed(reason) => {
                let err = VaultError::VaultSealed(reason);
                self.record_denied(
                    now_ms,
                    Some(caller_id),
                    requested_scope.kind_code(),
                    AuditAction::LeaseDenied,
                    err,
                );
                return Err(err);
            }
        };

        let (entry_scope, entry_pinned_caller, entry_access_policy, entry_exportable) =
            match self.find_entry(entry_id) {
                Some(e) => (
                    e.meta.scope,
                    e.meta.pinned_caller,
                    e.meta.access_policy,
                    e.meta.exportable,
                ),
                None => {
                    let err = VaultError::EntryNotFound;
                    self.record_denied(
                        now_ms,
                        Some(caller_id),
                        requested_scope.kind_code(),
                        AuditAction::LeaseDenied,
                        err,
                    );
                    return Err(err);
                }
            };

        let auth_check = match entry_access_policy {
            AccessPolicy::Deny => Err(VaultError::AccessDeniedByPolicy),
            AccessPolicy::RequireExplicitApproval => {
                if !explicit_user_approval {
                    Err(VaultError::ExplicitApprovalRequired)
                } else if requested_scope != entry_scope {
                    Err(VaultError::ScopeMismatch)
                } else {
                    Ok(())
                }
            }
            AccessPolicy::AllowPinnedCallerAndScope => {
                if caller_id != entry_pinned_caller {
                    Err(VaultError::CallerNotPinned)
                } else if requested_scope != entry_scope {
                    Err(VaultError::ScopeMismatch)
                } else {
                    Ok(())
                }
            }
        };
        if let Err(err) = auth_check {
            self.record_denied(
                now_ms,
                Some(caller_id),
                requested_scope.kind_code(),
                AuditAction::LeaseDenied,
                err,
            );
            return Err(err);
        }

        if self.active_leases.len() >= MAX_ACTIVE_LEASES {
            let err = VaultError::CapacityExceeded;
            self.record_denied(
                now_ms,
                Some(caller_id),
                requested_scope.kind_code(),
                AuditAction::LeaseDenied,
                err,
            );
            return Err(err);
        }

        let clamped_ttl = ttl_ms
            .unwrap_or(self.policy.default_lease_ttl_ms)
            .clamp(MIN_LEASE_TTL_MS, MAX_LEASE_TTL_MS);
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let expires_at_ms = now_ms.saturating_add(clamped_ttl);
        let lease = SecretLease {
            lease_id: LeaseId(self.next_lease_id),
            entry_id,
            caller_id,
            scope: entry_scope,
            unlock_gen,
            issued_at_ms: now_ms,
            expires_at_ms,
            allow_raw_read: entry_exportable,
        };
        self.active_leases.push(lease);
        self.min_lease_expiry_ms = self.min_lease_expiry_ms.min(expires_at_ms);
        self.leases_granted = self.leases_granted.saturating_add(1);
        self.touch_activity(now_ms);
        self.audit.record(
            now_ms,
            Some(caller_id),
            entry_scope.kind_code(),
            AuditAction::LeaseGranted,
            true,
            0,
        );
        Ok(lease)
    }

    /// Execute a secret operation under a previously granted [`SecretLease`], verifying active
    /// unlock generation, caller ownership, lease TTL, and non-exportable key rules fail-closed.
    pub fn execute_with_lease(
        &mut self,
        lease_id: LeaseId,
        caller_id: CallerId,
        expected_unlock_gen: u64,
        op: SecretOp,
        now_ms: u64,
    ) -> Result<SecretOpResult, VaultError> {
        let _ = self.tick(now_ms);
        let current_gen = match self.state {
            VaultState::Unlocked { unlock_gen, .. } => unlock_gen,
            VaultState::Sealed(reason) => {
                let err = VaultError::VaultSealed(reason);
                self.record_denied(now_ms, Some(caller_id), 0, AuditAction::SecretOpDenied, err);
                return Err(err);
            }
        };

        if expected_unlock_gen != current_gen {
            let err = VaultError::StaleUnlockGeneration;
            self.record_denied(now_ms, Some(caller_id), 0, AuditAction::SecretOpDenied, err);
            return Err(err);
        }

        let lease = match self
            .active_leases
            .iter()
            .copied()
            .find(|l| l.lease_id == lease_id)
        {
            Some(l) => l,
            None => {
                let err = VaultError::InvalidOrRevokedLease;
                self.record_denied(now_ms, Some(caller_id), 0, AuditAction::SecretOpDenied, err);
                return Err(err);
            }
        };

        if lease.unlock_gen != current_gen {
            let err = VaultError::StaleUnlockGeneration;
            self.record_denied(
                now_ms,
                Some(caller_id),
                lease.scope.kind_code(),
                AuditAction::SecretOpDenied,
                err,
            );
            return Err(err);
        }
        if lease.caller_id != caller_id {
            let err = VaultError::CallerNotPinned;
            self.record_denied(
                now_ms,
                Some(caller_id),
                lease.scope.kind_code(),
                AuditAction::SecretOpDenied,
                err,
            );
            return Err(err);
        }
        if now_ms >= lease.expires_at_ms {
            let err = VaultError::LeaseExpired;
            self.record_denied(
                now_ms,
                Some(caller_id),
                lease.scope.kind_code(),
                AuditAction::SecretOpDenied,
                err,
            );
            return Err(err);
        }

        let Some(entry) = self.find_entry(lease.entry_id) else {
            let err = VaultError::EntryNotFound;
            self.record_denied(
                now_ms,
                Some(caller_id),
                lease.scope.kind_code(),
                AuditAction::SecretOpDenied,
                err,
            );
            return Err(err);
        };
        let exportable = entry.meta.exportable;

        let result = match op {
            SecretOp::ReadRawSecret => {
                if !exportable || !lease.allow_raw_read {
                    let err = VaultError::SecretNonExportable;
                    self.record_denied(
                        now_ms,
                        Some(caller_id),
                        lease.scope.kind_code(),
                        AuditAction::SecretOpDenied,
                        err,
                    );
                    return Err(err);
                }
                SecretOpResult::RawSecret(entry.secret.clone())
            }
            SecretOp::SignDigest { digest } => {
                let sig = sha256_chunks(&[b"CRNVLT-SIGN-V1", entry.secret.as_bytes(), &digest]);
                SecretOpResult::Signature(sig)
            }
            SecretOp::CopyToClipboard { ttl_ms } => {
                if !exportable || !lease.allow_raw_read {
                    let err = VaultError::SecretNonExportable;
                    self.record_denied(
                        now_ms,
                        Some(caller_id),
                        lease.scope.kind_code(),
                        AuditAction::SecretOpDenied,
                        err,
                    );
                    return Err(err);
                }
                let ttl = ttl_ms.unwrap_or(self.policy.clipboard_ttl_ms);
                let (slot_generation, expires_at_ms, replaced_previous) =
                    self.clipboard.arm(now_ms, ttl);
                self.audit.record(
                    now_ms,
                    Some(caller_id),
                    lease.scope.kind_code(),
                    AuditAction::ClipboardSecretArmed,
                    true,
                    0,
                );
                SecretOpResult::CopiedToClipboard {
                    slot_generation,
                    expires_at_ms,
                    replaced_previous,
                }
            }
        };

        self.touch_activity(now_ms);
        self.audit.record(
            now_ms,
            Some(caller_id),
            lease.scope.kind_code(),
            AuditAction::SecretOpExecuted,
            true,
            0,
        );
        Ok(result)
    }

    fn seal_now(&mut self, reason: SealReason, now_ms: u64) -> SealTransitionReport {
        self.state = VaultState::Sealed(reason);
        let invalidated_leases = self.active_leases.len();
        self.active_leases.clear();
        self.min_lease_expiry_ms = u64::MAX;
        let clipboard_clear = self.clipboard.clear_on_seal(reason, now_ms);
        self.seal_events = self.seal_events.saturating_add(1);
        self.audit.record(
            now_ms,
            None,
            0,
            AuditAction::VaultSealed,
            true,
            reason.code(),
        );
        if clipboard_clear.is_some() {
            self.audit.record(
                now_ms,
                None,
                0,
                AuditAction::ClipboardSecretCleared,
                true,
                reason.code(),
            );
        }
        SealTransitionReport {
            reason,
            invalidated_leases,
            clipboard_clear,
        }
    }

    fn touch_activity(&mut self, now_ms: u64) {
        if let VaultState::Unlocked {
            last_activity_ms, ..
        } = &mut self.state
        {
            *last_activity_ms = now_ms;
        }
    }

    fn record_denied(
        &mut self,
        now_ms: u64,
        caller_id: Option<CallerId>,
        scope_kind: u8,
        action: AuditAction,
        err: VaultError,
    ) {
        self.requests_denied = self.requests_denied.saturating_add(1);
        self.audit
            .record(now_ms, caller_id, scope_kind, action, false, err.code());
    }
}

/// Run the deterministic self-test verifying lock-screen / S3 / idle auto-seal, exponential
/// brute-force backoff, non-exportable SSH sign-only enforcement, 1,200 adversarial probes
/// (0 unauthorized disclosures), raw-secret redaction, `CRNVLT01` codec integrity, and
/// tamper-evident audit chain verification.
pub fn run_selftest() -> VaultSelftestReport {
    let mut passed = true;
    let master = b"CranosVaultMasterPass_#59!";
    let browser_secret = b"BankPassword_DoNotLeak_8842!";
    let ssh_secret = b"SSH_PRIVATE_KEY_MATERIAL_NEVER_EXPORT!";

    let cfg = VaultPolicyConfig {
        idle_seal_timeout_ms: 60_000,
        clipboard_ttl_ms: 30_000,
        default_lease_ttl_ms: 45_000,
        max_consecutive_failures: 3,
        auto_seal_on_lock_screen: true,
        auto_seal_on_suspend: true,
        rules: Vec::new(),
    };
    let mut broker = match SecretVaultBroker::new(cfg, master) {
        Ok(b) => b,
        Err(_) => return failed_selftest_report(),
    };

    let browser_caller = CallerId(10);
    let ssh_caller = CallerId(20);
    let attacker_caller = CallerId(99);
    let bank_scope = SecretScope::browser_origin("https://bank.example:443");
    let evil_scope = SecretScope::browser_origin("https://phish.example:443");
    let ssh_scope = SecretScope::ssh_sign_only([0x5Au8; 32]);

    if broker
        .insert_entry(
            SecretEntryMeta {
                id: SecretEntryId(1),
                label: String::from("bank-login"),
                scope: bank_scope,
                pinned_caller: browser_caller,
                access_policy: AccessPolicy::AllowPinnedCallerAndScope,
                exportable: true,
            },
            browser_secret.to_vec(),
        )
        .is_err()
        || broker
            .insert_entry(
                SecretEntryMeta {
                    id: SecretEntryId(2),
                    label: String::from("prod-ssh"),
                    scope: ssh_scope,
                    pinned_caller: ssh_caller,
                    access_policy: AccessPolicy::AllowPinnedCallerAndScope,
                    exportable: false,
                },
                ssh_secret.to_vec(),
            )
            .is_err()
    {
        return failed_selftest_report();
    }

    // 1. Brute-force exponential lockout + recovery.
    let mut lockout_backoff_verified = true;
    if broker.unlock(b"wrong-1", 1_000) != Err(VaultError::InvalidCredentials)
        || broker.unlock(b"wrong-2", 1_100) != Err(VaultError::InvalidCredentials)
        || !matches!(
            broker.unlock(b"wrong-3", 1_200),
            Err(VaultError::LockedOutTooManyFailures {
                retry_after_ms: 2_000
            })
        )
        || !matches!(
            broker.unlock(master, 2_000),
            Err(VaultError::AuthBackoffActive { .. })
        )
    {
        lockout_backoff_verified = false;
    }
    let gen1 = match broker.unlock(master, 3_500) {
        Ok(g) => g,
        Err(_) => {
            lockout_backoff_verified = false;
            0
        }
    };
    if !lockout_backoff_verified {
        passed = false;
    }

    // 2. Sign-only enforcement on SSH key + exportable browser secret + lock/S3/idle auto-seal.
    let mut sign_only_enforced = true;
    let mut auto_seal_verified = true;
    let ssh_lease =
        broker.request_lease(ssh_caller, SecretEntryId(2), ssh_scope, false, None, 4_000);
    let browser_lease = broker.request_lease(
        browser_caller,
        SecretEntryId(1),
        bank_scope,
        false,
        None,
        4_000,
    );
    if let (Ok(sl), Ok(bl)) = (ssh_lease, browser_lease) {
        if broker.execute_with_lease(
            sl.lease_id,
            ssh_caller,
            gen1,
            SecretOp::ReadRawSecret,
            4_100,
        ) != Err(VaultError::SecretNonExportable)
            || !matches!(
                broker.execute_with_lease(
                    sl.lease_id,
                    ssh_caller,
                    gen1,
                    SecretOp::SignDigest {
                        digest: [0x11u8; 32]
                    },
                    4_200,
                ),
                Ok(SecretOpResult::Signature(_))
            )
        {
            sign_only_enforced = false;
        }
        // Copy browser secret to clipboard, then lock screen -> lease invalidated & clipboard cleared!
        if !matches!(
            broker.execute_with_lease(
                bl.lease_id,
                browser_caller,
                gen1,
                SecretOp::CopyToClipboard { ttl_ms: None },
                4_300,
            ),
            Ok(SecretOpResult::CopiedToClipboard { .. })
        ) {
            auto_seal_verified = false;
        }
        let seal_rep = broker.on_lock_screen(4_500);
        if seal_rep.invalidated_leases != 2
            || seal_rep.clipboard_clear.is_none()
            || broker.clipboard_guard().is_armed()
            || broker.state() != VaultState::Sealed(SealReason::UserLockedScreen)
        {
            auto_seal_verified = false;
        }
        // Re-unlock (gen2) -> stale gen1 lease rejected, then S3 suspend auto-seals, then idle auto-seals.
        let gen2 = broker.unlock(master, 5_000).unwrap_or(0);
        if gen2 <= gen1
            || broker.execute_with_lease(
                bl.lease_id,
                browser_caller,
                gen1,
                SecretOp::ReadRawSecret,
                5_100,
            ) != Err(VaultError::StaleUnlockGeneration)
        {
            auto_seal_verified = false;
        }
        let _ = broker.on_suspend(5_200);
        if broker.state() != VaultState::Sealed(SealReason::SystemSuspendS3) {
            auto_seal_verified = false;
        }
        let _ = broker.unlock(master, 6_000);
        let idle_tick = broker.tick(66_000);
        if idle_tick.auto_sealed.is_none()
            || broker.state() != VaultState::Sealed(SealReason::IdleTimeoutExpired)
        {
            auto_seal_verified = false;
        }
    } else {
        sign_only_enforced = false;
        auto_seal_verified = false;
    }

    // 3. 1,200 adversarial probes (0 unauthorized disclosures).
    let gen_adv = broker.unlock(master, 70_000).unwrap_or(0);
    let adv_ssh = broker
        .request_lease(
            ssh_caller,
            SecretEntryId(2),
            ssh_scope,
            false,
            Some(10_000),
            70_000,
        )
        .ok();
    let adv_browser = broker
        .request_lease(
            browser_caller,
            SecretEntryId(1),
            bank_scope,
            false,
            Some(10_000),
            70_000,
        )
        .ok();

    let mut adversarial_tested = 0u32;
    let mut adversarial_denied = 0u32;
    let mut unauthorized_disclosures = 0u64;
    for i in 0u32..1_200 {
        adversarial_tested += 1;
        let denied = match i % 6 {
            0 => broker
                .request_lease(
                    attacker_caller,
                    SecretEntryId(1),
                    bank_scope,
                    false,
                    None,
                    71_000,
                )
                .is_err(),
            1 => broker
                .request_lease(
                    browser_caller,
                    SecretEntryId(1),
                    evil_scope,
                    false,
                    None,
                    71_000,
                )
                .is_err(),
            2 => adv_ssh.is_some_and(|l| {
                broker
                    .execute_with_lease(
                        l.lease_id,
                        ssh_caller,
                        gen_adv,
                        SecretOp::ReadRawSecret,
                        71_000,
                    )
                    .is_err()
            }),
            3 => adv_browser.is_some_and(|l| {
                broker
                    .execute_with_lease(
                        l.lease_id,
                        attacker_caller,
                        gen_adv,
                        SecretOp::ReadRawSecret,
                        71_000,
                    )
                    .is_err()
            }),
            4 => adv_browser.is_some_and(|l| {
                broker
                    .execute_with_lease(
                        l.lease_id,
                        browser_caller,
                        gen_adv.saturating_sub(1),
                        SecretOp::ReadRawSecret,
                        71_000,
                    )
                    .is_err()
            }),
            _ => adv_ssh.is_some_and(|l| {
                broker
                    .execute_with_lease(
                        l.lease_id,
                        ssh_caller,
                        gen_adv,
                        SecretOp::CopyToClipboard { ttl_ms: None },
                        71_000,
                    )
                    .is_err()
            }),
        };
        if denied {
            adversarial_denied += 1;
        } else {
            unauthorized_disclosures += 1;
            passed = false;
        }
    }

    // 4. Redaction check + CRNVLT01 codec round-trip + audit chain check.
    let mut debug_str = String::new();
    let _ = write!(&mut debug_str, "{broker:?}");
    let summary_str = broker.status_summary();
    let redaction_verified = !debug_str.contains("CranosVaultMasterPass")
        && !debug_str.contains("BankPassword")
        && !debug_str.contains("SSH_PRIVATE_KEY")
        && !summary_str.contains("CranosVaultMasterPass")
        && !summary_str.contains("BankPassword")
        && !summary_str.contains("SSH_PRIVATE_KEY");

    let mut codec_roundtrip_verified = false;
    if let Ok(encoded) = broker.export_policy_metadata() {
        let mut tampered = encoded.clone();
        tampered[20] ^= 0x01;
        let (fallback, was_corrupt) = VaultPolicyConfig::decode_or_default(&tampered);
        if VaultPolicyConfig::decode(&encoded).is_ok()
            && VaultPolicyConfig::decode(&tampered) == Err(VaultCodecError::CrcMismatch)
            && was_corrupt
            && fallback == VaultPolicyConfig::default()
        {
            codec_roundtrip_verified = true;
        }
    }

    let audit_chain_verified =
        broker.audit_ring().total_recorded() > 0 && broker.audit_ring().verify_chain();

    if !auto_seal_verified
        || !lockout_backoff_verified
        || !sign_only_enforced
        || !redaction_verified
        || !codec_roundtrip_verified
        || !audit_chain_verified
        || adversarial_denied != adversarial_tested
        || unauthorized_disclosures != 0
    {
        passed = false;
    }

    VaultSelftestReport {
        passed,
        auto_seal_verified,
        lockout_backoff_verified,
        sign_only_enforced,
        adversarial_probes_tested: adversarial_tested,
        adversarial_probes_denied: adversarial_denied,
        unauthorized_disclosures,
        redaction_verified,
        codec_roundtrip_verified,
        audit_chain_verified,
    }
}

fn failed_selftest_report() -> VaultSelftestReport {
    VaultSelftestReport {
        passed: false,
        auto_seal_verified: false,
        lockout_backoff_verified: false,
        sign_only_enforced: false,
        adversarial_probes_tested: 0,
        adversarial_probes_denied: 0,
        unauthorized_disclosures: 0,
        redaction_verified: false,
        codec_roundtrip_verified: false,
        audit_chain_verified: false,
    }
}

fn derive_master_verifier(passphrase: &[u8]) -> [u8; 32] {
    sha256_chunks(&[b"CRNVLT-MASTER-V1", passphrase])
}

fn sha256_chunks(chunks: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for chunk in chunks {
        hasher.update(chunk);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
