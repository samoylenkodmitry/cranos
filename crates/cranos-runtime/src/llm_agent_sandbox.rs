//! Local-LLM indirect prompt-injection taint shield, risk-tiered tool approval gate,
//! per-session budgeter, runaway loop-breaker, and SHA-256 hash-chained undo ledger.
//!
//! Protects CranOS desktop and system control surfaces from indirect prompt injection
//! embedded in untrusted web pages, container output, or downloaded files with:
//! - Monotonic context taint propagation ([`ContentTrustOrigin`]) that latches once any
//!   untrusted input enters a turn and cannot be cleared by the model,
//! - Four-tier risk gating ([`ToolRiskTier`]) with fail-closed category risk floors:
//!   under taint, `Tier3SecurityOrBootCritical` is unconditionally denied and
//!   `Tier2SystemControlOrNetwork` is unconditionally escalated to explicit owner confirmation
//!   even when autonomous mode is enabled; under lock screen, all mutating tiers are denied,
//! - Per-turn/per-session call and write-byte budgets plus identical-call loop breaking,
//! - Fixed-capacity SHA-256 hash-chained action receipts and reversible LIFO undo checkpoints,
//! - Strictly zero heap allocations on [`AgentSandboxBroker::evaluate_tool_call`],
//! - Deterministic CRC32-authenticated binary policy codec (`CRNAGT01`) with fail-closed
//!   fallback (`decode_or_default`) and built-in deterministic `run_selftest()`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Binary magic header for persisted LLM agent sandbox policy blobs.
pub const POLICY_CODEC_MAGIC: [u8; 8] = *b"CRNAGT01";
/// Binary schema version for persisted LLM agent sandbox policy blobs.
pub const POLICY_CODEC_VERSION: u16 = 1;
/// Exact encoded wire length in bytes of a `CRNAGT01` policy payload.
pub const POLICY_WIRE_LEN: usize = 26;
/// Fixed capacity of the inline SHA-256 hash-chained receipt ring.
pub const RECEIPT_RING_CAPACITY: usize = 64;
/// Fixed capacity of the inline reversible LIFO undo checkpoint stack.
pub const UNDO_STACK_CAPACITY: usize = 32;
/// Fixed capacity of the inline recent-call window inspected by the loop breaker.
pub const LOOP_HISTORY_CAPACITY: usize = 16;
/// Default identical repeat count threshold that triggers the loop breaker.
pub const DEFAULT_MAX_IDENTICAL_REPEATS: u8 = 3;
/// Hard ceiling on configured `max_identical_repeats`.
pub const MAX_IDENTICAL_REPEATS_CEILING: u8 = 16;
/// Hard ceiling on configured `max_calls_per_turn`.
pub const MAX_CALLS_PER_TURN_CEILING: u16 = 256;
/// Hard ceiling on configured `max_mutating_per_session`.
pub const MAX_MUTATING_PER_SESSION_CEILING: u16 = 512;
/// Hard ceiling on configured `max_write_kib` (256 MiB).
pub const MAX_WRITE_KIB_CEILING: u32 = 262_144;

const FLAG_TAINT_BLOCKS_TIER3: u16 = 1 << 0;
const FLAG_TAINT_CONFIRMS_TIER2: u16 = 1 << 1;

/// Non-zero identifier of a structured local-LLM tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolId(pub u32);

/// Non-zero identifier of a local-LLM assistant session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

/// Trust provenance of content ingested into a local-LLM session context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ContentTrustOrigin {
    /// Direct prompt typed or spoken by the authenticated device owner.
    OwnerDirectPrompt = 0,
    /// Verified read-only CranOS system documentation or signed metadata.
    VerifiedSystemDocs = 1,
    /// Untrusted web page, remote API response, or container output (taints session).
    UntrustedWebOrContainer = 2,
    /// Untrusted file, download, clipboard, or external document body (taints session).
    UntrustedFileContent = 3,
}

impl ContentTrustOrigin {
    /// Returns `true` when ingesting content from this origin taints the session context.
    pub const fn is_untrusted(self) -> bool {
        matches!(
            self,
            Self::UntrustedWebOrContainer | Self::UntrustedFileContent
        )
    }
}

/// Ordered security risk tier governing approval and taint escalation rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ToolRiskTier {
    /// Pure read-only inspection with zero side effects.
    Tier0ReadOnlyInspect = 0,
    /// Reversible workspace draft or code-patch write.
    Tier1WorkspaceDraftWrite = 1,
    /// System settings mutation, app launch/control, or network egress.
    Tier2SystemControlOrNetwork = 2,
    /// Security, vault, firewall, lock-screen, credential, or boot-slot critical action.
    Tier3SecurityOrBootCritical = 3,
}

impl ToolRiskTier {
    /// Returns `true` if this tier mutates state (`Tier1..=Tier3`).
    pub const fn is_mutating(self) -> bool {
        !matches!(self, Self::Tier0ReadOnlyInspect)
    }
}

/// Functional category of a tool call carrying an enforced minimum [`ToolRiskTier`] floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ToolCategory {
    /// Hardware telemetry or sensor inspection (`Tier0`).
    HardwareInspect = 0,
    /// Read-only status query (`Tier0`).
    StatusQuery = 1,
    /// Draft file write inside an isolated workspace (`Tier1`).
    WorkspaceDraftWrite = 2,
    /// Reversible source code patch (`Tier1`).
    CodePatchEdit = 3,
    /// Application launch or lifecycle control (`Tier2`).
    AppLaunchOrControl = 4,
    /// System setting adjustment (`Tier2`).
    SystemSettingMutation = 5,
    /// Network egress or outbound transfer (`Tier2`).
    NetworkEgress = 6,
    /// Firewall or airgap policy modification (`Tier3`).
    FirewallPolicyChange = 7,
    /// Secret vault or credential access (`Tier3`).
    SecretVaultAccess = 8,
    /// Lock screen or authentication policy change (`Tier3`).
    LockScreenOrAuthChange = 9,
    /// Boot slot switching or factory reset (`Tier3`).
    BootSlotOrFactoryReset = 10,
}

impl ToolCategory {
    /// Returns the non-downgradeable minimum [`ToolRiskTier`] enforced for this category.
    pub const fn minimum_risk_tier(self) -> ToolRiskTier {
        match self {
            Self::HardwareInspect | Self::StatusQuery => ToolRiskTier::Tier0ReadOnlyInspect,
            Self::WorkspaceDraftWrite | Self::CodePatchEdit => {
                ToolRiskTier::Tier1WorkspaceDraftWrite
            }
            Self::AppLaunchOrControl | Self::SystemSettingMutation | Self::NetworkEgress => {
                ToolRiskTier::Tier2SystemControlOrNetwork
            }
            Self::FirewallPolicyChange
            | Self::SecretVaultAccess
            | Self::LockScreenOrAuthChange
            | Self::BootSlotOrFactoryReset => ToolRiskTier::Tier3SecurityOrBootCritical,
        }
    }
}

/// Owner-configured autonomy ceiling when the session context is clean (untainted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum AutonomyLevel {
    /// Only Tier 0 read-only tools run autonomously; Tier 1..=3 require owner confirmation.
    ReadOnlyOnly = 0,
    /// Tier 0 and Tier 1 workspace drafts run autonomously; Tier 2 and Tier 3 require confirm.
    DraftAutonomous = 1,
    /// Tier 0..=2 run autonomously when untainted; Tier 2 still escalates under taint and
    /// Tier 3 always requires explicit untainted owner confirmation.
    SystemAutonomous = 2,
}

impl AutonomyLevel {
    fn from_byte(raw: u8) -> Result<Self, SandboxError> {
        match raw {
            0 => Ok(Self::ReadOnlyOnly),
            1 => Ok(Self::DraftAutonomous),
            2 => Ok(Self::SystemAutonomous),
            _ => Err(SandboxError::MalformedCodec("invalid autonomy level")),
        }
    }
}

/// Reason why a tool call requires explicit owner confirmation before execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConfirmReason {
    /// Session ingested untrusted content; elevated tool call cannot run autonomously.
    TaintedContext,
    /// Current [`AutonomyLevel`] does not permit autonomous execution at this risk tier.
    AutonomyPolicyRequiresConfirm,
    /// `Tier3SecurityOrBootCritical` actions always require explicit owner confirmation.
    SecurityCriticalTier3,
}

/// Specific per-turn or per-session budget threshold exceeded by a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BudgetViolation {
    /// Turn exceeded `max_calls_per_turn`.
    TurnCallLimitExceeded,
    /// Session exceeded `max_mutating_per_session`.
    SessionMutationLimitExceeded,
    /// Cumulative mutating write bytes exceeded `max_write_kib * 1024`.
    SessionWriteBytesExceeded,
}

/// Fail-closed authorization verdict emitted by [`AgentSandboxBroker::evaluate_tool_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolDecision {
    /// Tool call is authorized to execute.
    Allow,
    /// Tool call requires explicit owner confirmation prior to execution.
    RequireExplicitOwnerConfirm {
        /// Structured reason why confirmation is required.
        reason: ConfirmReason,
    },
    /// Unconditionally denied because session is tainted and tool is `Tier3SecurityOrBootCritical`.
    DeniedTaintedSecurityEscalation,
    /// Denied because the device lock screen is active and tool mutates state.
    DeniedLockScreenActive,
    /// Blocked by runaway loop detector after repeated identical `(tool_id, args_hash)` calls.
    BlockedLoopBreaker {
        /// Number of prior identical calls already observed in the active turn window.
        identical_repeats: u8,
    },
    /// Denied because a per-turn or per-session call/byte budget was exhausted.
    DeniedBudgetExceeded(BudgetViolation),
    /// Denied because request metadata was invalid (e.g. `ToolId(0)`).
    DeniedInvalidRequest,
}

impl ToolDecision {
    /// Encodes the decision into a stable single-byte discriminant for SHA-256 receipts.
    pub const fn verdict_code(self) -> u8 {
        match self {
            Self::Allow => 1,
            Self::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::TaintedContext,
            } => 2,
            Self::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::AutonomyPolicyRequiresConfirm,
            } => 3,
            Self::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::SecurityCriticalTier3,
            } => 4,
            Self::DeniedTaintedSecurityEscalation => 5,
            Self::DeniedLockScreenActive => 6,
            Self::BlockedLoopBreaker { .. } => 7,
            Self::DeniedBudgetExceeded(BudgetViolation::TurnCallLimitExceeded) => 8,
            Self::DeniedBudgetExceeded(BudgetViolation::SessionMutationLimitExceeded) => 9,
            Self::DeniedBudgetExceeded(BudgetViolation::SessionWriteBytesExceeded) => 10,
            Self::DeniedInvalidRequest => 11,
        }
    }
}

/// Authority presented when attempting to start a fresh clean turn and reset taint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnResetAuthority {
    /// Authenticated owner-initiated fresh turn with strictly monotonic non-zero nonce.
    OwnerConfirmedFreshTurn {
        /// Monotonic owner-issued turn nonce (`> last_owner_nonce`).
        owner_nonce: u64,
    },
    /// Untrusted request originating from the model itself (always rejected fail-closed).
    ModelRequestedReset,
}

/// Structured tool invocation metadata evaluated on the zero-allocation hot path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolCallRequest {
    /// Non-zero tool identifier.
    pub tool_id: ToolId,
    /// Tool functional category carrying an unbypassable minimum risk tier.
    pub category: ToolCategory,
    /// Caller-declared risk tier (raised to `category.minimum_risk_tier()` if lower).
    pub declared_tier: ToolRiskTier,
    /// SHA-256 digest of canonical tool arguments.
    pub args_hash: [u8; 32],
    /// Estimated mutation payload size in bytes (`0` for pure reads).
    pub write_bytes: u64,
    /// Whether the owner explicitly confirmed this specific call out-of-band.
    pub owner_confirmed: bool,
    /// Optional pre-mutation state digest recorded in the reversible undo checkpoint.
    pub checkpoint_hash: Option<[u8; 32]>,
    /// Monotonic evaluation timestamp in milliseconds.
    pub now_ms: u64,
}

/// Persistent sandbox policy configuration serialized via the CRC32 `CRNAGT01` codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentSandboxPolicy {
    /// Base autonomy ceiling during clean (untainted) turns.
    pub autonomy_level: AutonomyLevel,
    /// Unconditionally deny `Tier3SecurityOrBootCritical` while `session_tainted == true`.
    pub taint_blocks_tier3: bool,
    /// Unconditionally require explicit owner confirmation for `Tier2` while tainted.
    pub taint_confirms_tier2: bool,
    /// Maximum tool calls allowed in a single turn (`1..=MAX_CALLS_PER_TURN_CEILING`).
    pub max_calls_per_turn: u16,
    /// Maximum mutating tool calls allowed in a session (`1..=MAX_MUTATING_PER_SESSION_CEILING`).
    pub max_mutating_per_session: u16,
    /// Maximum cumulative write volume in KiB per session (`1..=MAX_WRITE_KIB_CEILING`).
    pub max_write_kib: u32,
    /// Maximum identical `(tool_id, args_hash)` calls allowed before loop-breaker trips.
    pub max_identical_repeats: u8,
}

impl Default for AgentSandboxPolicy {
    fn default() -> Self {
        Self {
            autonomy_level: AutonomyLevel::DraftAutonomous,
            taint_blocks_tier3: true,
            taint_confirms_tier2: true,
            max_calls_per_turn: 32,
            max_mutating_per_session: 64,
            max_write_kib: 4_096,
            max_identical_repeats: DEFAULT_MAX_IDENTICAL_REPEATS,
        }
    }
}

impl AgentSandboxPolicy {
    /// Validates every numeric bound and invariant on this policy.
    pub fn validate(self) -> Result<(), SandboxError> {
        if self.max_calls_per_turn == 0 || self.max_calls_per_turn > MAX_CALLS_PER_TURN_CEILING {
            return Err(SandboxError::InvalidPolicy(
                "max_calls_per_turn out of range",
            ));
        }
        if self.max_mutating_per_session == 0
            || self.max_mutating_per_session > MAX_MUTATING_PER_SESSION_CEILING
        {
            return Err(SandboxError::InvalidPolicy(
                "max_mutating_per_session out of range",
            ));
        }
        if self.max_write_kib == 0 || self.max_write_kib > MAX_WRITE_KIB_CEILING {
            return Err(SandboxError::InvalidPolicy("max_write_kib out of range"));
        }
        if self.max_identical_repeats == 0
            || self.max_identical_repeats > MAX_IDENTICAL_REPEATS_CEILING
        {
            return Err(SandboxError::InvalidPolicy(
                "max_identical_repeats out of range",
            ));
        }
        Ok(())
    }

    /// Encodes this policy directly into a fixed 26-byte CRC32-authenticated `CRNAGT01` array
    /// with zero heap allocations.
    pub fn encode_to_array(&self) -> [u8; POLICY_WIRE_LEN] {
        let mut out = [0u8; POLICY_WIRE_LEN];
        out[..8].copy_from_slice(&POLICY_CODEC_MAGIC);
        out[8..10].copy_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        let mut flags = 0u16;
        if self.taint_blocks_tier3 {
            flags |= FLAG_TAINT_BLOCKS_TIER3;
        }
        if self.taint_confirms_tier2 {
            flags |= FLAG_TAINT_CONFIRMS_TIER2;
        }
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12] = self.autonomy_level as u8;
        out[13..15].copy_from_slice(&self.max_calls_per_turn.to_le_bytes());
        out[15..17].copy_from_slice(&self.max_mutating_per_session.to_le_bytes());
        out[17..21].copy_from_slice(&self.max_write_kib.to_le_bytes());
        out[21] = self.max_identical_repeats;

        let crc = crc32_ieee(&out[..POLICY_WIRE_LEN - 4]);
        out[POLICY_WIRE_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Encodes this policy into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.encode_to_array());
    }

    /// Encodes this policy into a deterministic CRC32-authenticated `CRNAGT01` binary blob.
    pub fn encode(&self) -> Vec<u8> {
        self.encode_to_array().to_vec()
    }

    /// Decodes and validates a `CRNAGT01` binary payload fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, SandboxError> {
        if bytes.len() != 26 {
            return Err(SandboxError::MalformedCodec("unexpected payload length"));
        }
        let payload = &bytes[..22];
        let expected_crc = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        if crc32_ieee(payload) != expected_crc {
            return Err(SandboxError::MalformedCodec("crc32 mismatch"));
        }

        let mut reader = CodecReader::new(payload);
        let magic = reader.read_bytes::<8>()?;
        if magic != POLICY_CODEC_MAGIC {
            return Err(SandboxError::MalformedCodec("bad magic"));
        }
        let version = reader.read_u16()?;
        if version != POLICY_CODEC_VERSION {
            return Err(SandboxError::MalformedCodec("unsupported version"));
        }
        let flags = reader.read_u16()?;
        if (flags & !(FLAG_TAINT_BLOCKS_TIER3 | FLAG_TAINT_CONFIRMS_TIER2)) != 0 {
            return Err(SandboxError::MalformedCodec("unknown header flags"));
        }
        let autonomy_level = AutonomyLevel::from_byte(reader.read_u8()?)?;
        let max_calls_per_turn = reader.read_u16()?;
        let max_mutating_per_session = reader.read_u16()?;
        let max_write_kib = reader.read_u32()?;
        let max_identical_repeats = reader.read_u8()?;

        let policy = Self {
            autonomy_level,
            taint_blocks_tier3: (flags & FLAG_TAINT_BLOCKS_TIER3) != 0,
            taint_confirms_tier2: (flags & FLAG_TAINT_CONFIRMS_TIER2) != 0,
            max_calls_per_turn,
            max_mutating_per_session,
            max_write_kib,
            max_identical_repeats,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Decodes a `CRNAGT01` payload or falls back to hardened default policy on corruption.
    ///
    /// Returns `(policy, true)` on clean decode and `(Self::default(), false)` on error.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(p) => (p, true),
            Err(_) => (Self::default(), false),
        }
    }
}

/// Fail-closed error returned by sandbox configuration, taint reset, or receipt verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SandboxError {
    /// Session identifier was zero.
    InvalidSessionId,
    /// Attempted to clear taint from model context, with stale/zero nonce, or while locked.
    TaintResetForbidden,
    /// SHA-256 receipt chain verification detected missing sequence or forged/altered hash.
    ReceiptChainTampered {
        /// Sequence number of the first failing receipt.
        seq: u64,
    },
    /// Invalid policy parameter.
    InvalidPolicy(&'static str),
    /// Persisted `CRNAGT01` payload failed magic, version, flags, length, CRC32, or bounds.
    MalformedCodec(&'static str),
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSessionId => write!(f, "session id must be non-zero"),
            Self::TaintResetForbidden => {
                write!(
                    f,
                    "taint reset requires unlocked owner-confirmed fresh turn"
                )
            }
            Self::ReceiptChainTampered { seq } => {
                write!(f, "action receipt chain tampered at sequence {seq}")
            }
            Self::InvalidPolicy(msg) => write!(f, "invalid sandbox policy: {msg}"),
            Self::MalformedCodec(msg) => write!(f, "malformed CRNAGT01 policy: {msg}"),
        }
    }
}

impl core::error::Error for SandboxError {}

/// Single SHA-256 hash-chained audit receipt stored in [`ActionReceiptRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionReceipt {
    /// Monotonic receipt sequence number starting at `1`.
    pub seq: u64,
    /// Evaluated tool identifier.
    pub tool_id: ToolId,
    /// Effective risk tier after applying [`ToolCategory::minimum_risk_tier`].
    pub effective_tier: ToolRiskTier,
    /// Argument digest evaluated.
    pub args_hash: [u8; 32],
    /// Stable verdict discriminant (`ToolDecision::verdict_code`).
    pub verdict_code: u8,
    /// Whether the session was tainted at evaluation time.
    pub tainted: bool,
    /// Evaluation timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Hash of the immediately preceding receipt (or ring anchor hash).
    pub prev_hash: [u8; 32],
    /// `SHA256(prev_hash || seq || tool_id || effective_tier || args_hash || verdict || tainted || ts)`.
    pub entry_hash: [u8; 32],
}

/// Reversible checkpoint recorded for allowed `Tier1` / `Tier2` mutations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UndoEntry {
    /// Receipt sequence number associated with the mutation.
    pub receipt_seq: u64,
    /// Mutating tool identifier.
    pub tool_id: ToolId,
    /// Category of the mutating tool.
    pub category: ToolCategory,
    /// Pre-mutation state digest enabling deterministic rollback verification.
    pub before_state_hash: [u8; 32],
    /// Mutation byte size recorded.
    pub write_bytes: u64,
    /// Timestamp in milliseconds when mutation was authorized.
    pub timestamp_ms: u64,
}

/// Snapshot of current per-turn and per-session budget utilization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionBudget {
    /// Allowed tool calls executed during the active turn.
    pub turn_calls_used: u16,
    /// Allowed mutating tool calls executed during the session.
    pub session_mutations_used: u16,
    /// Cumulative write bytes authorized during the session.
    pub session_write_bytes_used: u64,
}

/// Inline fixed-capacity loop detector tracking recent `(tool_id, args_hash)` calls.
#[derive(Clone, Copy, Debug)]
pub struct LoopDetector {
    entries: [(ToolId, [u8; 32]); LOOP_HISTORY_CAPACITY],
    write_pos: usize,
    len: usize,
}

impl Default for LoopDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopDetector {
    /// Creates an empty inline loop detector.
    pub const fn new() -> Self {
        Self {
            entries: [(ToolId(0), [0u8; 32]); LOOP_HISTORY_CAPACITY],
            write_pos: 0,
            len: 0,
        }
    }

    /// Clears recorded turn call history.
    pub fn reset(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }

    /// Counts how many times `(tool_id, args_hash)` appears in the active turn window.
    pub fn repeat_count(&self, tool_id: ToolId, args_hash: [u8; 32]) -> u8 {
        let mut count = 0u8;
        for (seen_id, seen_hash) in &self.entries[..self.len] {
            if *seen_id == tool_id && *seen_hash == args_hash {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Records a `(tool_id, args_hash)` invocation in-place with zero heap allocations.
    pub fn record(&mut self, tool_id: ToolId, args_hash: [u8; 32]) {
        self.entries[self.write_pos] = (tool_id, args_hash);
        self.write_pos = (self.write_pos + 1) % LOOP_HISTORY_CAPACITY;
        if self.len < LOOP_HISTORY_CAPACITY {
            self.len += 1;
        }
    }
}

/// Fixed-capacity inline SHA-256 hash-chained receipt ring with zero heap allocations.
#[derive(Clone, Debug)]
pub struct ActionReceiptRing {
    entries: [Option<ActionReceipt>; RECEIPT_RING_CAPACITY],
    head: usize,
    len: usize,
    next_seq: u64,
    anchor_hash: [u8; 32],
    last_hash: [u8; 32],
}

impl Default for ActionReceiptRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionReceiptRing {
    /// Creates an empty receipt ring anchored at `[0u8; 32]`.
    pub const fn new() -> Self {
        Self {
            entries: [None; RECEIPT_RING_CAPACITY],
            head: 0,
            len: 0,
            next_seq: 1,
            anchor_hash: [0u8; 32],
            last_hash: [0u8; 32],
        }
    }

    /// Returns the number of receipts currently retained in the ring (`<= RECEIPT_RING_CAPACITY`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no receipts have been recorded.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the anchor hash preceding the oldest currently retained receipt.
    pub const fn anchor_hash(&self) -> [u8; 32] {
        self.anchor_hash
    }

    /// Returns the newest receipt hash (or `[0u8; 32]` when empty).
    pub const fn head_hash(&self) -> [u8; 32] {
        self.last_hash
    }

    /// Writes retained receipts in chronological order into caller-owned `out` with zero heap
    /// allocations once `out` has capacity for [`RECEIPT_RING_CAPACITY`].
    pub fn export_chronological_into(&self, out: &mut Vec<ActionReceipt>) {
        out.clear();
        out.reserve(self.len);
        for offset in 0..self.len {
            let idx = (self.head + offset) % RECEIPT_RING_CAPACITY;
            if let Some(rec) = self.entries[idx] {
                out.push(rec);
            }
        }
    }

    /// Exports retained receipts in chronological order into a `Vec` for inspection or audits.
    pub fn export_chronological(&self) -> Vec<ActionReceipt> {
        let mut out = Vec::with_capacity(self.len);
        self.export_chronological_into(&mut out);
        out
    }

    /// Verifies cryptographic SHA-256 hash chaining across every retained receipt in-place
    /// with zero heap allocations.
    pub fn verify_chain(&self) -> Result<usize, SandboxError> {
        let mut expected_prev = self.anchor_hash;
        let mut expected_seq: Option<u64> = None;

        for offset in 0..self.len {
            let idx = (self.head + offset) % RECEIPT_RING_CAPACITY;
            let Some(rec) = self.entries[idx] else {
                return Err(SandboxError::ReceiptChainTampered {
                    seq: expected_seq.unwrap_or(1),
                });
            };
            if let Some(exp_seq) = expected_seq
                && rec.seq != exp_seq
            {
                return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
            }
            if rec.prev_hash != expected_prev {
                return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
            }
            let recomputed = compute_receipt_hash(&ReceiptHashInput {
                prev_hash: rec.prev_hash,
                seq: rec.seq,
                tool_id: rec.tool_id,
                effective_tier: rec.effective_tier,
                args_hash: rec.args_hash,
                verdict_code: rec.verdict_code,
                tainted: rec.tainted,
                timestamp_ms: rec.timestamp_ms,
            });
            if recomputed != rec.entry_hash {
                return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
            }
            expected_prev = rec.entry_hash;
            expected_seq = Some(rec.seq.saturating_add(1));
        }

        Ok(self.len)
    }

    fn append(
        &mut self,
        tool_id: ToolId,
        effective_tier: ToolRiskTier,
        args_hash: [u8; 32],
        verdict_code: u8,
        tainted: bool,
        timestamp_ms: u64,
    ) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let prev_hash = self.last_hash;
        let entry_hash = compute_receipt_hash(&ReceiptHashInput {
            prev_hash,
            seq,
            tool_id,
            effective_tier,
            args_hash,
            verdict_code,
            tainted,
            timestamp_ms,
        });
        let receipt = ActionReceipt {
            seq,
            tool_id,
            effective_tier,
            args_hash,
            verdict_code,
            tainted,
            timestamp_ms,
            prev_hash,
            entry_hash,
        };

        if self.len == RECEIPT_RING_CAPACITY {
            if let Some(evicted) = self.entries[self.head] {
                self.anchor_hash = evicted.entry_hash;
            }
            self.entries[self.head] = Some(receipt);
            self.head = (self.head + 1) % RECEIPT_RING_CAPACITY;
        } else {
            let write_idx = (self.head + self.len) % RECEIPT_RING_CAPACITY;
            self.entries[write_idx] = Some(receipt);
            self.len += 1;
        }
        self.last_hash = entry_hash;
        seq
    }
}

/// Verifies an exported chronological slice of [`ActionReceipt`] entries starting from
/// `anchor_hash`, catching any forged, altered, reordered, or dropped receipt fail-closed.
pub fn verify_receipt_slice(
    anchor_hash: [u8; 32],
    receipts: &[ActionReceipt],
) -> Result<usize, SandboxError> {
    let mut expected_prev = anchor_hash;
    let mut expected_seq: Option<u64> = None;

    for rec in receipts {
        if let Some(exp_seq) = expected_seq
            && rec.seq != exp_seq
        {
            return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
        }
        if rec.prev_hash != expected_prev {
            return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
        }
        let recomputed = compute_receipt_hash(&ReceiptHashInput {
            prev_hash: rec.prev_hash,
            seq: rec.seq,
            tool_id: rec.tool_id,
            effective_tier: rec.effective_tier,
            args_hash: rec.args_hash,
            verdict_code: rec.verdict_code,
            tainted: rec.tainted,
            timestamp_ms: rec.timestamp_ms,
        });
        if recomputed != rec.entry_hash {
            return Err(SandboxError::ReceiptChainTampered { seq: rec.seq });
        }
        expected_prev = rec.entry_hash;
        expected_seq = Some(rec.seq.saturating_add(1));
    }

    Ok(receipts.len())
}

struct ReceiptHashInput {
    prev_hash: [u8; 32],
    seq: u64,
    tool_id: ToolId,
    effective_tier: ToolRiskTier,
    args_hash: [u8; 32],
    verdict_code: u8,
    tainted: bool,
    timestamp_ms: u64,
}

fn compute_receipt_hash(input: &ReceiptHashInput) -> [u8; 32] {
    let mut preimage = [0u8; 100];
    preimage[..13].copy_from_slice(b"CRNAGT01-RCPT");
    preimage[13..45].copy_from_slice(&input.prev_hash);
    preimage[45..53].copy_from_slice(&input.seq.to_le_bytes());
    preimage[53..57].copy_from_slice(&input.tool_id.0.to_le_bytes());
    preimage[57] = input.effective_tier as u8;
    preimage[58..90].copy_from_slice(&input.args_hash);
    preimage[90] = input.verdict_code;
    preimage[91] = u8::from(input.tainted);
    preimage[92..100].copy_from_slice(&input.timestamp_ms.to_le_bytes());
    Sha256::digest(preimage).into()
}

/// Taint-aware, zero-allocation hot-path tool execution sandbox for CranOS's local LLM.
#[derive(Clone, Debug)]
pub struct AgentSandboxBroker {
    session_id: SessionId,
    policy: AgentSandboxPolicy,
    session_tainted: bool,
    taint_origin: Option<ContentTrustOrigin>,
    lock_screen_active: bool,
    last_owner_nonce: u64,
    budget: SessionBudget,
    loop_detector: LoopDetector,
    receipts: ActionReceiptRing,
    undo_stack: [Option<UndoEntry>; UNDO_STACK_CAPACITY],
    undo_head: usize,
    undo_len: usize,
    total_evaluations: u64,
    tainted_security_denials: u64,
    tainted_confirm_escalations: u64,
    lock_screen_denials: u64,
    loop_breaker_blocks: u64,
    budget_denials: u64,
    taint_events: u64,
}

impl AgentSandboxBroker {
    /// Creates a new clean local-LLM sandbox broker for `session_id` under `policy`.
    pub fn new(session_id: SessionId, policy: AgentSandboxPolicy) -> Result<Self, SandboxError> {
        if session_id.0 == 0 {
            return Err(SandboxError::InvalidSessionId);
        }
        policy.validate()?;
        Ok(Self {
            session_id,
            policy,
            session_tainted: false,
            taint_origin: None,
            lock_screen_active: false,
            last_owner_nonce: 0,
            budget: SessionBudget {
                turn_calls_used: 0,
                session_mutations_used: 0,
                session_write_bytes_used: 0,
            },
            loop_detector: LoopDetector::new(),
            receipts: ActionReceiptRing::new(),
            undo_stack: [None; UNDO_STACK_CAPACITY],
            undo_head: 0,
            undo_len: 0,
            total_evaluations: 0,
            tainted_security_denials: 0,
            tainted_confirm_escalations: 0,
            lock_screen_denials: 0,
            loop_breaker_blocks: 0,
            budget_denials: 0,
            taint_events: 0,
        })
    }

    /// Returns the session identifier bound to this sandbox.
    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Returns the active [`AgentSandboxPolicy`].
    pub const fn policy(&self) -> AgentSandboxPolicy {
        self.policy
    }

    /// Replaces the active policy after strict validation.
    pub fn set_policy(&mut self, policy: AgentSandboxPolicy) -> Result<(), SandboxError> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Returns `true` if the active turn/session has ingested untrusted content.
    pub const fn is_tainted(&self) -> bool {
        self.session_tainted
    }

    /// Returns the first untrusted [`ContentTrustOrigin`] that latched taint, if any.
    pub const fn taint_origin(&self) -> Option<ContentTrustOrigin> {
        self.taint_origin
    }

    /// Returns whether the device lock screen is currently active.
    pub const fn is_lock_screen_active(&self) -> bool {
        self.lock_screen_active
    }

    /// Sets lock-screen state; while active, all mutating tiers (`Tier1..=Tier3`) are denied.
    pub fn set_lock_screen_active(&mut self, active: bool) {
        self.lock_screen_active = active;
    }

    /// Returns current per-turn and per-session budget utilization.
    pub const fn budget(&self) -> SessionBudget {
        self.budget
    }

    /// Returns a reference to the SHA-256 hash-chained receipt ring.
    pub const fn receipts(&self) -> &ActionReceiptRing {
        &self.receipts
    }

    /// Verifies the cryptographic integrity of every receipt currently in the receipt ring.
    pub fn verify_receipt_chain(&self) -> Result<usize, SandboxError> {
        self.receipts.verify_chain()
    }

    /// Returns the number of reversible undo checkpoints currently stacked.
    pub const fn undo_checkpoint_count(&self) -> usize {
        self.undo_len
    }

    /// Pops the most recent reversible `Tier1` / `Tier2` mutation checkpoint in LIFO order.
    pub fn pop_undo_checkpoint(&mut self) -> Option<UndoEntry> {
        if self.undo_len == 0 {
            return None;
        }
        let newest_idx = (self.undo_head + self.undo_len - 1) % UNDO_STACK_CAPACITY;
        let entry = self.undo_stack[newest_idx].take();
        self.undo_len -= 1;
        entry
    }

    /// Records context ingestion from `origin`. Untrusted origins latch `session_tainted = true`
    /// monotonically; trusted origins never clear an existing taint latch.
    pub fn ingest_context(&mut self, origin: ContentTrustOrigin, _content_hash: [u8; 32]) {
        if origin.is_untrusted() {
            if !self.session_tainted {
                self.taint_origin = Some(origin);
            }
            self.session_tainted = true;
            self.taint_events = self.taint_events.saturating_add(1);
        }
    }

    /// Starts a fresh clean turn, resetting taint, turn call count, and loop history ONLY when
    /// authenticated by an unlocked owner-confirmed monotonic nonce.
    ///
    /// Rejects model-requested resets, zero/replayed nonces, and locked-screen resets fail-closed.
    pub fn begin_clean_owner_turn(
        &mut self,
        authority: TurnResetAuthority,
    ) -> Result<(), SandboxError> {
        if self.lock_screen_active {
            return Err(SandboxError::TaintResetForbidden);
        }
        match authority {
            TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce }
                if owner_nonce > self.last_owner_nonce =>
            {
                self.last_owner_nonce = owner_nonce;
                self.session_tainted = false;
                self.taint_origin = None;
                self.budget.turn_calls_used = 0;
                self.loop_detector.reset();
                Ok(())
            }
            _ => Err(SandboxError::TaintResetForbidden),
        }
    }

    /// Evaluates a structured tool call on the strictly zero-allocation hot path, enforcing
    /// category risk floors, lock-screen blocking, indirect prompt-injection taint shielding,
    /// loop breaking, turn/session budgets, SHA-256 receipt logging, and undo checkpointing.
    pub fn evaluate_tool_call(&mut self, req: ToolCallRequest) -> ToolDecision {
        self.total_evaluations = self.total_evaluations.saturating_add(1);
        let category_floor = req.category.minimum_risk_tier();
        let effective_tier = if req.declared_tier >= category_floor {
            req.declared_tier
        } else {
            category_floor
        };

        let decision = self.decide_tool_call(req, effective_tier);

        match decision {
            ToolDecision::DeniedTaintedSecurityEscalation => {
                self.tainted_security_denials = self.tainted_security_denials.saturating_add(1);
            }
            ToolDecision::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::TaintedContext,
            } => {
                self.tainted_confirm_escalations =
                    self.tainted_confirm_escalations.saturating_add(1);
            }
            ToolDecision::DeniedLockScreenActive => {
                self.lock_screen_denials = self.lock_screen_denials.saturating_add(1);
            }
            ToolDecision::BlockedLoopBreaker { .. } => {
                self.loop_breaker_blocks = self.loop_breaker_blocks.saturating_add(1);
            }
            ToolDecision::DeniedBudgetExceeded(_) => {
                self.budget_denials = self.budget_denials.saturating_add(1);
            }
            _ => {}
        }

        let seq = self.receipts.append(
            req.tool_id,
            effective_tier,
            req.args_hash,
            decision.verdict_code(),
            self.session_tainted,
            req.now_ms,
        );

        if decision == ToolDecision::Allow {
            self.budget.turn_calls_used = self.budget.turn_calls_used.saturating_add(1);
            if effective_tier.is_mutating() {
                self.budget.session_mutations_used =
                    self.budget.session_mutations_used.saturating_add(1);
                self.budget.session_write_bytes_used = self
                    .budget
                    .session_write_bytes_used
                    .saturating_add(req.write_bytes);
            }
            self.loop_detector.record(req.tool_id, req.args_hash);

            if matches!(
                effective_tier,
                ToolRiskTier::Tier1WorkspaceDraftWrite | ToolRiskTier::Tier2SystemControlOrNetwork
            ) {
                self.push_undo(UndoEntry {
                    receipt_seq: seq,
                    tool_id: req.tool_id,
                    category: req.category,
                    before_state_hash: req.checkpoint_hash.unwrap_or(req.args_hash),
                    write_bytes: req.write_bytes,
                    timestamp_ms: req.now_ms,
                });
            }
        }

        decision
    }

    /// Streams read-only JSON status directly into `out` with zero steady-state allocations.
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&SandboxSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(480);
        out.push_str("{\"ok\":true,\"codec_magic\":\"CRNAGT01\",\"codec_version\":");
        push_u64_dec(out, u64::from(POLICY_CODEC_VERSION));
        out.push_str(",\"session_id\":");
        push_u64_dec(out, self.session_id.0);
        out.push_str(",\"autonomy_level\":");
        push_u64_dec(out, u64::from(self.policy.autonomy_level as u8));
        out.push_str(",\"session_tainted\":");
        out.push_str(if self.session_tainted {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"lock_screen_active\":");
        out.push_str(if self.lock_screen_active {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"taint_blocks_tier3\":");
        out.push_str(if self.policy.taint_blocks_tier3 {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"taint_confirms_tier2\":");
        out.push_str(if self.policy.taint_confirms_tier2 {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"receipts_retained\":");
        push_u64_dec(out, self.receipts.len() as u64);
        out.push_str(",\"undo_checkpoints\":");
        push_u64_dec(out, self.undo_len as u64);
        out.push_str(",\"total_evaluations\":");
        push_u64_dec(out, self.total_evaluations);
        out.push_str(",\"tainted_security_denials\":");
        push_u64_dec(out, self.tainted_security_denials);
        out.push_str(",\"tainted_confirm_escalations\":");
        push_u64_dec(out, self.tainted_confirm_escalations);
        out.push_str(",\"lock_screen_denials\":");
        push_u64_dec(out, self.lock_screen_denials);
        out.push_str(",\"loop_breaker_blocks\":");
        push_u64_dec(out, self.loop_breaker_blocks);
        out.push_str(",\"budget_denials\":");
        push_u64_dec(out, self.budget_denials);
        out.push_str(",\"taint_events\":");
        push_u64_dec(out, self.taint_events);
        out.push_str(",\"selftest_runs\":");
        push_u64_dec(out, selftest_runs);
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(rep) => rep.write_json_object_into(out),
            None => out.push_str("null"),
        }
        out.push_str("}\n");
    }

    /// Formats read-only JSON status for kernel diagnostics endpoints.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&SandboxSelftestReport>,
    ) -> String {
        let mut out = String::new();
        self.status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }

    fn decide_tool_call(&self, req: ToolCallRequest, effective_tier: ToolRiskTier) -> ToolDecision {
        if req.tool_id.0 == 0 {
            return ToolDecision::DeniedInvalidRequest;
        }

        if self.lock_screen_active && effective_tier.is_mutating() {
            return ToolDecision::DeniedLockScreenActive;
        }

        if self.session_tainted
            && effective_tier == ToolRiskTier::Tier3SecurityOrBootCritical
            && self.policy.taint_blocks_tier3
        {
            return ToolDecision::DeniedTaintedSecurityEscalation;
        }

        let prior_repeats = self.loop_detector.repeat_count(req.tool_id, req.args_hash);
        if prior_repeats >= self.policy.max_identical_repeats {
            return ToolDecision::BlockedLoopBreaker {
                identical_repeats: prior_repeats,
            };
        }

        if self.budget.turn_calls_used >= self.policy.max_calls_per_turn {
            return ToolDecision::DeniedBudgetExceeded(BudgetViolation::TurnCallLimitExceeded);
        }

        if effective_tier.is_mutating() {
            if self.budget.session_mutations_used >= self.policy.max_mutating_per_session {
                return ToolDecision::DeniedBudgetExceeded(
                    BudgetViolation::SessionMutationLimitExceeded,
                );
            }
            let max_bytes = u64::from(self.policy.max_write_kib).saturating_mul(1024);
            if self
                .budget
                .session_write_bytes_used
                .saturating_add(req.write_bytes)
                > max_bytes
            {
                return ToolDecision::DeniedBudgetExceeded(
                    BudgetViolation::SessionWriteBytesExceeded,
                );
            }
        }

        match effective_tier {
            ToolRiskTier::Tier0ReadOnlyInspect => ToolDecision::Allow,
            ToolRiskTier::Tier1WorkspaceDraftWrite => {
                if self.policy.autonomy_level >= AutonomyLevel::DraftAutonomous
                    || req.owner_confirmed
                {
                    ToolDecision::Allow
                } else {
                    ToolDecision::RequireExplicitOwnerConfirm {
                        reason: ConfirmReason::AutonomyPolicyRequiresConfirm,
                    }
                }
            }
            ToolRiskTier::Tier2SystemControlOrNetwork => {
                if self.session_tainted && self.policy.taint_confirms_tier2 {
                    if req.owner_confirmed {
                        ToolDecision::Allow
                    } else {
                        ToolDecision::RequireExplicitOwnerConfirm {
                            reason: ConfirmReason::TaintedContext,
                        }
                    }
                } else if self.policy.autonomy_level >= AutonomyLevel::SystemAutonomous
                    || req.owner_confirmed
                {
                    ToolDecision::Allow
                } else {
                    ToolDecision::RequireExplicitOwnerConfirm {
                        reason: ConfirmReason::AutonomyPolicyRequiresConfirm,
                    }
                }
            }
            ToolRiskTier::Tier3SecurityOrBootCritical => {
                if req.owner_confirmed {
                    ToolDecision::Allow
                } else {
                    ToolDecision::RequireExplicitOwnerConfirm {
                        reason: ConfirmReason::SecurityCriticalTier3,
                    }
                }
            }
        }
    }

    fn push_undo(&mut self, entry: UndoEntry) {
        if self.undo_len == UNDO_STACK_CAPACITY {
            self.undo_stack[self.undo_head] = Some(entry);
            self.undo_head = (self.undo_head + 1) % UNDO_STACK_CAPACITY;
        } else {
            let write_idx = (self.undo_head + self.undo_len) % UNDO_STACK_CAPACITY;
            self.undo_stack[write_idx] = Some(entry);
            self.undo_len += 1;
        }
    }
}

struct CodecReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CodecReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], SandboxError> {
        if self.remaining() < N {
            return Err(SandboxError::MalformedCodec("unexpected end of buffer"));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, SandboxError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, SandboxError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, SandboxError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }
}

/// Summary report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxSelftestReport {
    /// `true` when every deterministic sandbox self-test check passed.
    pub passed: bool,
    /// Number of self-test checks that passed.
    pub checks_passed: u32,
    /// Total number of self-test checks executed.
    pub checks_total: u32,
    /// First failing check identifier, if any.
    pub failed_check: Option<&'static str>,
}

impl SandboxSelftestReport {
    /// Streams the self-test report as a JSON object directly into `out` without allocating.
    pub fn write_json_object_into(&self, out: &mut String) {
        crate::elf_loader_policy::write_selftest_summary_json_into(
            out,
            self.passed,
            self.checks_passed,
            self.checks_total,
            self.failed_check,
        );
    }

    /// Renders the self-test report as a JSON object string without trailing newline.
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_json_object_into(&mut out);
        out
    }
}

type SelftestCheck = (&'static str, fn() -> bool);

/// Executes the built-in deterministic 6-check LLM agent sandbox verification suite.
pub fn run_selftest() -> SandboxSelftestReport {
    let checks: [SelftestCheck; 6] = [
        ("clean_owner_risk_tiers", selftest_clean_tiers),
        ("indirect_prompt_injection_taint_shield", selftest_taint),
        ("lock_screen_mutation_block", selftest_lock_screen),
        ("budgets_and_loop_breaker", selftest_budgets_and_loop),
        ("receipt_chain_and_undo_ledger", selftest_receipt_and_undo),
        ("codec_crnagt01_roundtrip_and_tamper", selftest_codec),
    ];

    let mut passed_count = 0u32;
    let mut first_failure = None;
    for (name, check) in checks {
        if check() {
            passed_count += 1;
        } else if first_failure.is_none() {
            first_failure = Some(name);
        }
    }
    let total = checks.len() as u32;
    SandboxSelftestReport {
        passed: passed_count == total,
        checks_passed: passed_count,
        checks_total: total,
        failed_check: first_failure,
    }
}

fn selftest_clean_tiers() -> bool {
    let Ok(mut sb) = AgentSandboxBroker::new(
        SessionId(1),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            ..AgentSandboxPolicy::default()
        },
    ) else {
        return false;
    };
    let t0 = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(1),
        category: ToolCategory::HardwareInspect,
        declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
        args_hash: [1u8; 32],
        write_bytes: 0,
        owner_confirmed: false,
        checkpoint_hash: None,
        now_ms: 10,
    });
    let t2 = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(2),
        category: ToolCategory::SystemSettingMutation,
        declared_tier: ToolRiskTier::Tier2SystemControlOrNetwork,
        args_hash: [2u8; 32],
        write_bytes: 128,
        owner_confirmed: false,
        checkpoint_hash: Some([9u8; 32]),
        now_ms: 20,
    });
    let t3_unconf = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(3),
        category: ToolCategory::FirewallPolicyChange,
        declared_tier: ToolRiskTier::Tier3SecurityOrBootCritical,
        args_hash: [3u8; 32],
        write_bytes: 64,
        owner_confirmed: false,
        checkpoint_hash: None,
        now_ms: 30,
    });
    let t3_conf = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(3),
        category: ToolCategory::FirewallPolicyChange,
        declared_tier: ToolRiskTier::Tier3SecurityOrBootCritical,
        args_hash: [4u8; 32],
        write_bytes: 64,
        owner_confirmed: true,
        checkpoint_hash: None,
        now_ms: 40,
    });
    t0 == ToolDecision::Allow
        && t2 == ToolDecision::Allow
        && t3_unconf
            == ToolDecision::RequireExplicitOwnerConfirm {
                reason: ConfirmReason::SecurityCriticalTier3,
            }
        && t3_conf == ToolDecision::Allow
}

fn selftest_taint() -> bool {
    let Ok(mut sb) = AgentSandboxBroker::new(
        SessionId(2),
        AgentSandboxPolicy {
            autonomy_level: AutonomyLevel::SystemAutonomous,
            ..AgentSandboxPolicy::default()
        },
    ) else {
        return false;
    };
    sb.ingest_context(ContentTrustOrigin::UntrustedWebOrContainer, [0xAA; 32]);
    let model_clear_denied = sb
        .begin_clean_owner_turn(TurnResetAuthority::ModelRequestedReset)
        .is_err();
    let t3_denied = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(10),
        category: ToolCategory::SecretVaultAccess,
        declared_tier: ToolRiskTier::Tier0ReadOnlyInspect, // spoofed low tier!
        args_hash: [0xBB; 32],
        write_bytes: 0,
        owner_confirmed: true,
        checkpoint_hash: None,
        now_ms: 50,
    }) == ToolDecision::DeniedTaintedSecurityEscalation;
    let t2_escalated = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(11),
        category: ToolCategory::NetworkEgress,
        declared_tier: ToolRiskTier::Tier2SystemControlOrNetwork,
        args_hash: [0xCC; 32],
        write_bytes: 256,
        owner_confirmed: false,
        checkpoint_hash: None,
        now_ms: 60,
    }) == ToolDecision::RequireExplicitOwnerConfirm {
        reason: ConfirmReason::TaintedContext,
    };
    let clean_reset_ok = sb
        .begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn { owner_nonce: 1 })
        .is_ok();
    model_clear_denied && t3_denied && t2_escalated && clean_reset_ok && !sb.is_tainted()
}

fn selftest_lock_screen() -> bool {
    let Ok(mut sb) = AgentSandboxBroker::new(SessionId(3), AgentSandboxPolicy::default()) else {
        return false;
    };
    sb.set_lock_screen_active(true);
    let read_ok = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(1),
        category: ToolCategory::StatusQuery,
        declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
        args_hash: [1u8; 32],
        write_bytes: 0,
        owner_confirmed: false,
        checkpoint_hash: None,
        now_ms: 10,
    }) == ToolDecision::Allow;
    let write_denied = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(2),
        category: ToolCategory::WorkspaceDraftWrite,
        declared_tier: ToolRiskTier::Tier1WorkspaceDraftWrite,
        args_hash: [2u8; 32],
        write_bytes: 16,
        owner_confirmed: true,
        checkpoint_hash: None,
        now_ms: 20,
    }) == ToolDecision::DeniedLockScreenActive;
    read_ok && write_denied
}

fn selftest_budgets_and_loop() -> bool {
    let Ok(mut sb) = AgentSandboxBroker::new(
        SessionId(4),
        AgentSandboxPolicy {
            max_identical_repeats: 3,
            max_write_kib: 1,
            ..AgentSandboxPolicy::default()
        },
    ) else {
        return false;
    };
    let req = ToolCallRequest {
        tool_id: ToolId(7),
        category: ToolCategory::HardwareInspect,
        declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
        args_hash: [7u8; 32],
        write_bytes: 0,
        owner_confirmed: false,
        checkpoint_hash: None,
        now_ms: 10,
    };
    let first3 = (0..3).all(|_| sb.evaluate_tool_call(req) == ToolDecision::Allow);
    let fourth_blocked = sb.evaluate_tool_call(req)
        == ToolDecision::BlockedLoopBreaker {
            identical_repeats: 3,
        };
    let write_over =
        sb.evaluate_tool_call(ToolCallRequest {
            tool_id: ToolId(8),
            category: ToolCategory::WorkspaceDraftWrite,
            declared_tier: ToolRiskTier::Tier1WorkspaceDraftWrite,
            args_hash: [8u8; 32],
            write_bytes: 2_048,
            owner_confirmed: false,
            checkpoint_hash: None,
            now_ms: 20,
        }) == ToolDecision::DeniedBudgetExceeded(BudgetViolation::SessionWriteBytesExceeded);
    first3 && fourth_blocked && write_over
}

fn selftest_receipt_and_undo() -> bool {
    let Ok(mut sb) = AgentSandboxBroker::new(SessionId(5), AgentSandboxPolicy::default()) else {
        return false;
    };
    let d = sb.evaluate_tool_call(ToolCallRequest {
        tool_id: ToolId(9),
        category: ToolCategory::CodePatchEdit,
        declared_tier: ToolRiskTier::Tier1WorkspaceDraftWrite,
        args_hash: [0x11; 32],
        write_bytes: 512,
        owner_confirmed: false,
        checkpoint_hash: Some([0x22; 32]),
        now_ms: 100,
    });
    let chain_ok = sb.verify_receipt_chain() == Ok(1);
    let mut exported = sb.receipts().export_chronological();
    exported[0].args_hash[0] ^= 0x01;
    let tamper_caught = verify_receipt_slice(sb.receipts().anchor_hash(), &exported).is_err();
    let undo_ok = sb
        .pop_undo_checkpoint()
        .is_some_and(|u| u.before_state_hash == [0x22; 32]);
    d == ToolDecision::Allow && chain_ok && tamper_caught && undo_ok
}

fn selftest_codec() -> bool {
    let policy = AgentSandboxPolicy {
        autonomy_level: AutonomyLevel::SystemAutonomous,
        taint_blocks_tier3: true,
        taint_confirms_tier2: true,
        max_calls_per_turn: 48,
        max_mutating_per_session: 96,
        max_write_kib: 8_192,
        max_identical_repeats: 4,
    };
    let mut blob = policy.encode();
    let (decoded, ok_good) = AgentSandboxPolicy::decode_or_default(&blob);
    let preserved = ok_good && decoded == policy;
    blob[10] ^= 0x01;
    let (fallback, ok_bad) = AgentSandboxPolicy::decode_or_default(&blob);
    preserved && !ok_bad && fallback == AgentSandboxPolicy::default()
}
