//! Bare-metal capability delegation tree, monotonic rights & TTL attenuation,
//! instant transitive revocation, and zero-allocation access broker.
//!
//! Enforces least-privilege isolation across CranOS native apps, LLM-generated Ring-3
//! programs, Track F compiler workers, peripheral driver hosts, and container bridges with:
//! - Unforgeable generation-checked and keyed-tag-authenticated [`CapHandle`] values bound
//!   to `(slot, generation, owner, resource, rights, expires_ms)`,
//! - Strict monotonic attenuation on [`CapabilityBroker::delegate`] forbidding privilege
//!   amplification, TTL extension, delegation without [`CapRights::DELEGATE`], depth overflow,
//!   forbidden principal-class rights, and per-principal quota overruns,
//! - O(1) slot-indexed, strictly zero-allocation [`CapabilityBroker::check_access`],
//! - Instant transitive subtree revocation ([`CapabilityBroker::revoke_tree`]) and principal
//!   teardown ([`CapabilityBroker::revoke_principal`]) with generation bumping so reused slots
//!   never resurrect stale handles,
//! - Deterministic CRC32-authenticated binary policy codec (`CRNCAP02`) with fail-closed
//!   fallback (`decode_or_default`) and built-in deterministic `run_selftest()`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{BitAnd, BitOr};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Binary magic header for persisted capability broker policy blobs.
pub const POLICY_CODEC_MAGIC: [u8; 8] = *b"CRNCAP02";
/// Binary schema version for persisted capability broker policy blobs.
pub const POLICY_CODEC_VERSION: u16 = 1;
/// Exact encoded wire length in bytes of a `CRNCAP02` policy payload.
pub const POLICY_WIRE_LEN: usize = 13 + PRINCIPAL_CLASS_COUNT * 15 + 4;
/// Fixed slot capacity pre-allocated per [`CapabilityBroker`] instance.
pub const MAX_CAP_SLOTS: usize = 512;
const OCCUPIED_WORDS: usize = MAX_CAP_SLOTS.div_ceil(64);
/// Hard ceiling on delegation depth (`depth < MAX_DELEGATION_DEPTH`, depths `0..=7`).
pub const MAX_DELEGATION_DEPTH: u8 = 8;
/// Number of distinct [`PrincipalClass`] categories in CranOS.
pub const PRINCIPAL_CLASS_COUNT: usize = 6;

const DEFAULT_SECRET_K0: u64 = 0x736f_6d65_7073_6575;
const DEFAULT_SECRET_K1: u64 = 0x646f_7261_6e64_6f6d;

/// Broad security class of a CranOS principal used for default quotas and forbidden rights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PrincipalClass {
    /// Ring-0 kernel root authority.
    KernelRoot = 0,
    /// Privileged isolated system service.
    SystemService = 1,
    /// Installed native Cranpose application.
    NativeApp = 2,
    /// Untrusted or LLM-generated Ring-3 application.
    GeneratedLlmApp = 3,
    /// Track F native compiler or proc-macro worker.
    CompilerWorker = 4,
    /// Container host bridge.
    ContainerBridge = 5,
}

impl PrincipalClass {
    /// Returns all six principal classes in canonical wire order.
    pub const ALL: [Self; PRINCIPAL_CLASS_COUNT] = [
        Self::KernelRoot,
        Self::SystemService,
        Self::NativeApp,
        Self::GeneratedLlmApp,
        Self::CompilerWorker,
        Self::ContainerBridge,
    ];

    fn from_byte(raw: u8) -> Result<Self, CapError> {
        match raw {
            0 => Ok(Self::KernelRoot),
            1 => Ok(Self::SystemService),
            2 => Ok(Self::NativeApp),
            3 => Ok(Self::GeneratedLlmApp),
            4 => Ok(Self::CompilerWorker),
            5 => Ok(Self::ContainerBridge),
            _ => Err(CapError::MalformedCodec("invalid principal class")),
        }
    }
}

/// Identity of an isolated CranOS execution principal holding or checking capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrincipalId {
    /// Ring-0 kernel root authority.
    KernelRoot,
    /// Isolated system service instance.
    SystemService(u32),
    /// Native Cranpose application instance.
    NativeApp(u32),
    /// LLM-generated Ring-3 application instance.
    GeneratedLlmApp(u32),
    /// Track F compiler worker instance.
    CompilerWorker(u32),
    /// Container bridge instance.
    ContainerBridge(u32),
}

impl PrincipalId {
    /// Returns the [`PrincipalClass`] governing quotas and default rights for this principal.
    pub const fn class(self) -> PrincipalClass {
        match self {
            Self::KernelRoot => PrincipalClass::KernelRoot,
            Self::SystemService(_) => PrincipalClass::SystemService,
            Self::NativeApp(_) => PrincipalClass::NativeApp,
            Self::GeneratedLlmApp(_) => PrincipalClass::GeneratedLlmApp,
            Self::CompilerWorker(_) => PrincipalClass::CompilerWorker,
            Self::ContainerBridge(_) => PrincipalClass::ContainerBridge,
        }
    }

    const fn encode_tag_word(self) -> u64 {
        let (cls, id) = match self {
            Self::KernelRoot => (0u64, 0u64),
            Self::SystemService(v) => (1u64, v as u64),
            Self::NativeApp(v) => (2u64, v as u64),
            Self::GeneratedLlmApp(v) => (3u64, v as u64),
            Self::CompilerWorker(v) => (4u64, v as u64),
            Self::ContainerBridge(v) => (5u64, v as u64),
        };
        (cls << 32) | id
    }
}

/// Scoped kernel or device resource governed by a capability handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceKind {
    /// Content-addressed or canonical filesystem subtree identifier.
    FileSubtree(u64),
    /// Isolated per-client GPU submission channel.
    GpuSubmitChannel(u32),
    /// Mediated audio input/output stream.
    AudioStream(u32),
    /// Mediated container/app network egress profile.
    NetworkEgress(u32),
    /// Mediated Ring-3 USB device interface grant.
    UsbDevice(u32),
    /// Compositor display surface identifier.
    DisplaySurface(u32),
    /// Inter-process communication channel endpoint.
    IpcEndpoint(u32),
    /// Track F isolated native build workspace.
    BuildWorkspace(u32),
}

impl ResourceKind {
    const fn encode_tag_words(self) -> (u64, u64) {
        match self {
            Self::FileSubtree(v) => (1, v),
            Self::GpuSubmitChannel(v) => (2, v as u64),
            Self::AudioStream(v) => (3, v as u64),
            Self::NetworkEgress(v) => (4, v as u64),
            Self::UsbDevice(v) => (5, v as u64),
            Self::DisplaySurface(v) => (6, v as u64),
            Self::IpcEndpoint(v) => (7, v as u64),
            Self::BuildWorkspace(v) => (8, v as u64),
        }
    }
}

/// Validated capability rights bitmask with strict subset and attenuation checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CapRights(u16);

impl CapRights {
    /// Empty rights mask.
    pub const NONE: Self = Self(0);
    /// Permission to read data or state from the resource.
    pub const READ: Self = Self(1 << 0);
    /// Permission to mutate data or submit writes to the resource.
    pub const WRITE: Self = Self(1 << 1);
    /// Permission to execute code, shaders, or build steps on the resource.
    pub const EXECUTE: Self = Self(1 << 2);
    /// Permission to delegate attenuated child handles from this capability.
    pub const DELEGATE: Self = Self(1 << 3);
    /// Administrative control right over the resource.
    pub const ADMIN: Self = Self(1 << 4);
    /// Read-only telemetry and status inspection right.
    pub const INSPECT: Self = Self(1 << 5);
    /// Union of all defined capability rights.
    pub const ALL: Self = Self(0x003F);

    /// Constructs a [`CapRights`] mask from raw bits, rejecting any unknown bits fail-closed.
    pub const fn from_bits(bits: u16) -> Result<Self, CapError> {
        if (bits & !Self::ALL.0) != 0 {
            Err(CapError::InvalidRightsBits(bits))
        } else {
            Ok(Self(bits))
        }
    }

    /// Returns the raw bit representation.
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Returns `true` when no rights bits are set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the union of two rights masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two rights masks.
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `self` with all bits in `other` cleared.
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns `true` if `self` grants every right present in `required`.
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns `true` if every right in `self` is also present in `superset`.
    pub const fn is_subset_of(self, superset: Self) -> bool {
        (self.0 & !superset.0) == 0
    }
}

impl BitOr for CapRights {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitAnd for CapRights {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

/// Unforgeable generation-checked and keyed-tag-authenticated capability handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapHandle {
    /// Fixed slot index inside the broker table.
    pub slot: u16,
    /// Monotonic per-slot generation counter incremented on every revocation.
    pub generation: u64,
    /// Keyed authentication tag binding slot, generation, owner, resource, rights, and expiry.
    pub tag: u64,
}

/// Per-principal-class default quota, depth limit, TTL ceiling, and forbidden rights policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrincipalClassPolicy {
    /// Maximum simultaneous live capability handles owned by one principal of this class.
    pub max_active_caps: u16,
    /// Exclusive delegation depth ceiling (`depth < max_delegation_depth`).
    pub max_delegation_depth: u8,
    /// Optional maximum TTL in milliseconds from mint/delegation time (`None` = unlimited).
    pub max_ttl_ms: Option<u64>,
    /// Rights unconditionally forbidden for any principal of this class.
    pub forbidden_rights: CapRights,
}

/// Policy table persisted via the CRC32-authenticated `CRNCAP02` codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapabilityPolicy {
    classes: [PrincipalClassPolicy; PRINCIPAL_CLASS_COUNT],
}

impl Default for CapabilityPolicy {
    fn default() -> Self {
        Self {
            classes: [
                // KernelRoot
                PrincipalClassPolicy {
                    max_active_caps: MAX_CAP_SLOTS as u16,
                    max_delegation_depth: MAX_DELEGATION_DEPTH,
                    max_ttl_ms: None,
                    forbidden_rights: CapRights::NONE,
                },
                // SystemService
                PrincipalClassPolicy {
                    max_active_caps: 128,
                    max_delegation_depth: MAX_DELEGATION_DEPTH,
                    max_ttl_ms: None,
                    forbidden_rights: CapRights::NONE,
                },
                // NativeApp
                PrincipalClassPolicy {
                    max_active_caps: 64,
                    max_delegation_depth: MAX_DELEGATION_DEPTH,
                    max_ttl_ms: Some(3_600_000),
                    forbidden_rights: CapRights::ADMIN,
                },
                // GeneratedLlmApp
                PrincipalClassPolicy {
                    max_active_caps: 16,
                    max_delegation_depth: 3,
                    max_ttl_ms: Some(300_000),
                    forbidden_rights: CapRights::ADMIN,
                },
                // CompilerWorker
                PrincipalClassPolicy {
                    max_active_caps: 32,
                    max_delegation_depth: 3,
                    max_ttl_ms: Some(600_000),
                    forbidden_rights: CapRights::ADMIN,
                },
                // ContainerBridge
                PrincipalClassPolicy {
                    max_active_caps: 64,
                    max_delegation_depth: 6,
                    max_ttl_ms: Some(1_800_000),
                    forbidden_rights: CapRights::ADMIN,
                },
            ],
        }
    }
}

impl CapabilityPolicy {
    /// Returns the policy governing `class`.
    pub const fn for_class(&self, class: PrincipalClass) -> PrincipalClassPolicy {
        self.classes[class as usize]
    }

    /// Updates the policy for `class` after strict validation.
    pub fn set_class_policy(
        &mut self,
        class: PrincipalClass,
        policy: PrincipalClassPolicy,
    ) -> Result<(), CapError> {
        validate_class_policy(policy)?;
        self.classes[class as usize] = policy;
        Ok(())
    }

    /// Encodes the policy table directly into a fixed 107-byte `CRNCAP02` array with zero
    /// heap allocations.
    pub fn encode_to_array(&self) -> [u8; POLICY_WIRE_LEN] {
        let mut out = [0u8; POLICY_WIRE_LEN];
        out[..8].copy_from_slice(&POLICY_CODEC_MAGIC);
        out[8..10].copy_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        out[10..12].copy_from_slice(&0u16.to_le_bytes());
        out[12] = PRINCIPAL_CLASS_COUNT as u8;

        for (i, class) in PrincipalClass::ALL.iter().enumerate() {
            let p = self.classes[*class as usize];
            let off = 13 + i * 15;
            out[off] = *class as u8;
            out[off + 1..off + 3].copy_from_slice(&p.max_active_caps.to_le_bytes());
            out[off + 3] = p.max_delegation_depth;
            match p.max_ttl_ms {
                Some(ttl) => {
                    out[off + 4] = 1;
                    out[off + 5..off + 13].copy_from_slice(&ttl.to_le_bytes());
                }
                None => {
                    out[off + 4] = 0;
                    out[off + 5..off + 13].copy_from_slice(&0u64.to_le_bytes());
                }
            }
            out[off + 13..off + 15].copy_from_slice(&p.forbidden_rights.bits().to_le_bytes());
        }

        let crc = crc32_ieee(&out[..POLICY_WIRE_LEN - 4]);
        out[POLICY_WIRE_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Encodes the policy table into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.encode_to_array());
    }

    /// Encodes the policy table into a deterministic CRC32-authenticated `CRNCAP02` payload.
    pub fn encode(&self) -> Vec<u8> {
        self.encode_to_array().to_vec()
    }

    /// Decodes and validates a `CRNCAP02` binary payload fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, CapError> {
        if bytes.len() < 17 {
            return Err(CapError::MalformedCodec("buffer too short"));
        }
        let payload_len = bytes.len() - 4;
        let payload = &bytes[..payload_len];
        let expected_crc = u32::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
        ]);
        if crc32_ieee(payload) != expected_crc {
            return Err(CapError::MalformedCodec("crc32 mismatch"));
        }

        let mut reader = CodecReader::new(payload);
        let magic = reader.read_bytes::<8>()?;
        if magic != POLICY_CODEC_MAGIC {
            return Err(CapError::MalformedCodec("bad magic"));
        }
        let version = reader.read_u16()?;
        if version != POLICY_CODEC_VERSION {
            return Err(CapError::MalformedCodec("unsupported version"));
        }
        let flags = reader.read_u16()?;
        if flags != 0 {
            return Err(CapError::MalformedCodec("unknown header flags"));
        }
        let count = usize::from(reader.read_u8()?);
        if count != PRINCIPAL_CLASS_COUNT {
            return Err(CapError::MalformedCodec("unexpected principal class count"));
        }

        let mut policy = Self::default();
        for (expected_idx, class_slot) in policy.classes.iter_mut().enumerate() {
            let class = PrincipalClass::from_byte(reader.read_u8()?)?;
            if class as usize != expected_idx {
                return Err(CapError::MalformedCodec(
                    "principal classes out of canonical order",
                ));
            }
            let max_active_caps = reader.read_u16()?;
            let max_delegation_depth = reader.read_u8()?;
            let has_ttl = reader.read_u8()?;
            let ttl_val = reader.read_u64()?;
            let max_ttl_ms = match has_ttl {
                0 => {
                    if ttl_val != 0 {
                        return Err(CapError::MalformedCodec(
                            "non-zero ttl value while unlimited",
                        ));
                    }
                    None
                }
                1 => Some(ttl_val),
                _ => return Err(CapError::MalformedCodec("invalid ttl flag")),
            };
            let forbidden_rights = CapRights::from_bits(reader.read_u16()?)?;
            let entry = PrincipalClassPolicy {
                max_active_caps,
                max_delegation_depth,
                max_ttl_ms,
                forbidden_rights,
            };
            validate_class_policy(entry)?;
            *class_slot = entry;
        }

        if reader.remaining() != 0 {
            return Err(CapError::MalformedCodec("trailing bytes"));
        }
        Ok(policy)
    }

    /// Decodes a `CRNCAP02` blob or falls back to hardened default policies on corruption.
    ///
    /// Returns `(policy, true)` on verified decode and `(Self::default(), false)` on error.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(p) => (p, true),
            Err(_) => (Self::default(), false),
        }
    }
}

/// Request payload for minting a root capability under [`PrincipalId::KernelRoot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MintRequest {
    /// Caller attempting the mint (must be [`PrincipalId::KernelRoot`]).
    pub caller: PrincipalId,
    /// Initial owner of the minted root handle.
    pub owner: PrincipalId,
    /// Target resource bound to the handle.
    pub resource: ResourceKind,
    /// Rights granted to `owner`.
    pub rights: CapRights,
    /// Optional absolute expiry timestamp in milliseconds.
    pub expires_ms: Option<u64>,
    /// Current monotonic timestamp in milliseconds.
    pub now_ms: u64,
}

/// Request payload for attenuating and delegating a child capability handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelegateRequest {
    /// Principal invoking delegation (must own `parent`).
    pub caller: PrincipalId,
    /// Parent handle carrying [`CapRights::DELEGATE`].
    pub parent: CapHandle,
    /// Principal receiving the attenuated child capability.
    pub recipient: PrincipalId,
    /// Requested rights (must be a non-empty subset of `parent` rights).
    pub rights: CapRights,
    /// Optional absolute expiry timestamp (must not exceed `parent` expiry or recipient limit).
    pub expires_ms: Option<u64>,
    /// Current monotonic timestamp in milliseconds.
    pub now_ms: u64,
}

/// Fail-closed error returned by capability minting, delegation, access checks, revocation,
/// or `CRNCAP02` codec decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapError {
    /// Handle slot, generation, or keyed tag failed validation or was already revoked.
    InvalidOrStaleHandle,
    /// Caller does not own the supplied handle (or an ancestor for revocation).
    UnauthorizedPrincipal,
    /// Operation requires [`PrincipalId::KernelRoot`] authority.
    RootAuthorityRequired,
    /// Attempted to revoke [`PrincipalId::KernelRoot`] itself.
    CannotRevokeKernelRoot,
    /// Handle lease expired (`now_ms >= expires_ms`) or requested expiry was already elapsed.
    HandleExpired,
    /// Requested rights bitmask was empty.
    EmptyRights,
    /// Raw rights bitmask contained undefined high bits.
    InvalidRightsBits(u16),
    /// Handle lacks one or more required rights for the requested operation.
    InsufficientRights {
        /// Rights demanded by the access check.
        required: CapRights,
        /// Rights actually held by the handle.
        granted: CapRights,
    },
    /// Parent handle does not carry [`CapRights::DELEGATE`].
    DelegationForbidden,
    /// Child delegation attempted to grant rights not held by the parent handle.
    PrivilegeAmplificationDenied,
    /// Child delegation or mint attempted to exceed parent expiry or principal-class TTL limit.
    TtlExtensionDenied,
    /// Requested rights include a right forbidden for the target [`PrincipalClass`].
    RightForbiddenForPrincipalClass {
        /// Target principal class.
        class: PrincipalClass,
        /// Disallowed rights intersection.
        forbidden: CapRights,
    },
    /// Delegation would reach or exceed `max_delegation_depth` / [`MAX_DELEGATION_DEPTH`].
    MaxDelegationDepthExceeded,
    /// Recipient principal already holds `max_active_caps` live handles.
    PrincipalQuotaExceeded,
    /// Broker pre-allocated slot table ([`MAX_CAP_SLOTS`]) is full.
    BrokerCapacityExhausted,
    /// Invalid policy configuration parameter.
    InvalidPolicy(&'static str),
    /// Persisted `CRNCAP02` payload failed magic, version, flags, CRC32, length, or schema checks.
    MalformedCodec(&'static str),
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOrStaleHandle => {
                write!(f, "invalid, forged, or revoked capability handle")
            }
            Self::UnauthorizedPrincipal => write!(f, "caller is not authorized for handle"),
            Self::RootAuthorityRequired => write!(f, "operation requires KernelRoot authority"),
            Self::CannotRevokeKernelRoot => write!(f, "cannot revoke KernelRoot principal"),
            Self::HandleExpired => write!(f, "capability handle expired"),
            Self::EmptyRights => write!(f, "capability rights must be non-empty"),
            Self::InvalidRightsBits(bits) => write!(f, "invalid capability rights bits {bits:#x}"),
            Self::InsufficientRights { required, granted } => write!(
                f,
                "insufficient rights: required {:#x}, granted {:#x}",
                required.bits(),
                granted.bits()
            ),
            Self::DelegationForbidden => write!(f, "parent handle lacks DELEGATE right"),
            Self::PrivilegeAmplificationDenied => {
                write!(f, "child rights must be a subset of parent rights")
            }
            Self::TtlExtensionDenied => {
                write!(
                    f,
                    "expiry exceeds parent handle or principal-class TTL ceiling"
                )
            }
            Self::RightForbiddenForPrincipalClass { class, forbidden } => write!(
                f,
                "rights {:#x} forbidden for principal class {:?}",
                forbidden.bits(),
                class
            ),
            Self::MaxDelegationDepthExceeded => write!(f, "delegation depth limit exceeded"),
            Self::PrincipalQuotaExceeded => write!(f, "principal active capability quota exceeded"),
            Self::BrokerCapacityExhausted => write!(f, "capability broker slot table full"),
            Self::InvalidPolicy(msg) => write!(f, "invalid capability policy: {msg}"),
            Self::MalformedCodec(msg) => write!(f, "malformed CRNCAP02 policy: {msg}"),
        }
    }
}

impl core::error::Error for CapError {}

/// Read-only inspection metadata for a live capability handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapInfo {
    /// Owner of the capability handle.
    pub owner: PrincipalId,
    /// Bound resource.
    pub resource: ResourceKind,
    /// Effective rights bitmask.
    pub rights: CapRights,
    /// Optional absolute expiry timestamp in milliseconds.
    pub expires_ms: Option<u64>,
    /// Delegation depth (`0` for root grants).
    pub depth: u8,
}

#[derive(Clone, Copy, Debug)]
struct CapEntry {
    tag: u64,
    owner: PrincipalId,
    resource: ResourceKind,
    rights: CapRights,
    expires_ms: Option<u64>,
    depth: u8,
    parent_slot: Option<u16>,
    first_child: Option<u16>,
    prev_sibling: Option<u16>,
    next_sibling: Option<u16>,
}

#[derive(Clone, Copy, Debug)]
struct CapSlot {
    generation: u64,
    occupied: Option<CapEntry>,
}

/// Zero-allocation hot-path bare-metal capability delegation tree and access broker.
#[derive(Clone, Debug)]
pub struct CapabilityBroker {
    secret_k0: u64,
    secret_k1: u64,
    policy: CapabilityPolicy,
    slots: Vec<CapSlot>,
    occupied_mask: [u64; OCCUPIED_WORDS],
    free_stack: Vec<u16>,
    active_caps: usize,
    total_mints: u64,
    total_delegations: u64,
    total_revocations: u64,
    access_allowed: u64,
    access_denied: u64,
}

impl Default for CapabilityBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl CapabilityBroker {
    /// Creates a capability broker with hardened default policies and deterministic seed.
    pub fn new() -> Self {
        Self::with_policy_and_seed(
            CapabilityPolicy::default(),
            DEFAULT_SECRET_K0,
            DEFAULT_SECRET_K1,
        )
    }

    /// Creates a capability broker with custom policy and domain-authentication secret words.
    pub fn with_policy_and_seed(policy: CapabilityPolicy, secret_k0: u64, secret_k1: u64) -> Self {
        let slots = vec![
            CapSlot {
                generation: 1,
                occupied: None,
            };
            MAX_CAP_SLOTS
        ];
        let mut free_stack = Vec::with_capacity(MAX_CAP_SLOTS);
        for idx in (0..MAX_CAP_SLOTS).rev() {
            free_stack.push(idx as u16);
        }
        Self {
            secret_k0: secret_k0 ^ 0x9E37_79B9_7F4A_7C15,
            secret_k1: secret_k1 ^ 0xBF58_476D_1CE4_E5B9,
            policy,
            slots,
            occupied_mask: [0u64; OCCUPIED_WORDS],
            free_stack,
            active_caps: 0,
            total_mints: 0,
            total_delegations: 0,
            total_revocations: 0,
            access_allowed: 0,
            access_denied: 0,
        }
    }

    /// Returns the active [`CapabilityPolicy`].
    pub const fn policy(&self) -> CapabilityPolicy {
        self.policy
    }

    /// Replaces the active policy table.
    pub fn set_policy(&mut self, policy: CapabilityPolicy) {
        self.policy = policy;
    }

    /// Returns the number of currently live capability slots across all principals.
    pub const fn active_cap_count(&self) -> usize {
        self.active_caps
    }

    /// Returns the number of currently free slots available for minting/delegation.
    pub fn free_slot_count(&self) -> usize {
        self.free_stack.len()
    }

    /// Returns the number of currently live handles owned by `principal`.
    pub fn active_caps_for(&self, principal: PrincipalId) -> usize {
        if self.active_caps == 0 {
            return 0;
        }
        let mut count = 0usize;
        for (word_idx, &word) in self.occupied_mask.iter().enumerate() {
            let mut rem = word;
            let base = word_idx << 6;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if self.slots[base + bit]
                    .occupied
                    .is_some_and(|e| e.owner == principal)
                {
                    count += 1;
                }
            }
        }
        count
    }

    /// Returns cumulative count of allowed `check_access` evaluations.
    pub const fn access_allowed_count(&self) -> u64 {
        self.access_allowed
    }

    /// Returns cumulative count of denied `check_access` evaluations.
    pub const fn access_denied_count(&self) -> u64 {
        self.access_denied
    }

    /// Mints a root capability handle (depth `0`); requires [`PrincipalId::KernelRoot`].
    pub fn mint_root(&mut self, req: MintRequest) -> Result<CapHandle, CapError> {
        if req.caller != PrincipalId::KernelRoot {
            return Err(CapError::RootAuthorityRequired);
        }
        if req.rights.is_empty() {
            return Err(CapError::EmptyRights);
        }

        let owner_policy = self.policy.for_class(req.owner.class());
        let forbidden = req.rights.intersection(owner_policy.forbidden_rights);
        if !forbidden.is_empty() {
            return Err(CapError::RightForbiddenForPrincipalClass {
                class: req.owner.class(),
                forbidden,
            });
        }
        validate_expiry_for_class(req.expires_ms, owner_policy.max_ttl_ms, req.now_ms)?;

        if self.active_caps_for(req.owner) >= usize::from(owner_policy.max_active_caps) {
            return Err(CapError::PrincipalQuotaExceeded);
        }

        let slot_u16 = self
            .free_stack
            .pop()
            .ok_or(CapError::BrokerCapacityExhausted)?;
        let slot_idx = usize::from(slot_u16);
        let generation = self.slots[slot_idx].generation;
        let tag = self.compute_tag(
            slot_u16,
            generation,
            req.owner,
            req.resource,
            req.rights,
            req.expires_ms,
        );

        self.slots[slot_idx].occupied = Some(CapEntry {
            tag,
            owner: req.owner,
            resource: req.resource,
            rights: req.rights,
            expires_ms: req.expires_ms,
            depth: 0,
            parent_slot: None,
            first_child: None,
            prev_sibling: None,
            next_sibling: None,
        });
        self.occupied_mask[slot_idx >> 6] |= 1u64 << (slot_idx & 63);
        self.active_caps += 1;
        self.total_mints = self.total_mints.saturating_add(1);

        Ok(CapHandle {
            slot: slot_u16,
            generation,
            tag,
        })
    }

    /// Derives a strictly attenuated child capability from `req.parent`.
    pub fn delegate(&mut self, req: DelegateRequest) -> Result<CapHandle, CapError> {
        let parent_entry = self.lookup_verified(req.parent)?;
        if parent_entry.owner != req.caller {
            return Err(CapError::UnauthorizedPrincipal);
        }
        if let Some(p_exp) = parent_entry.expires_ms
            && req.now_ms >= p_exp
        {
            return Err(CapError::HandleExpired);
        }
        if !parent_entry.rights.contains(CapRights::DELEGATE) {
            return Err(CapError::DelegationForbidden);
        }
        if req.rights.is_empty() {
            return Err(CapError::EmptyRights);
        }
        if !req.rights.is_subset_of(parent_entry.rights) {
            return Err(CapError::PrivilegeAmplificationDenied);
        }

        let recipient_policy = self.policy.for_class(req.recipient.class());
        let forbidden = req.rights.intersection(recipient_policy.forbidden_rights);
        if !forbidden.is_empty() {
            return Err(CapError::RightForbiddenForPrincipalClass {
                class: req.recipient.class(),
                forbidden,
            });
        }

        // Monotonic TTL attenuation: child cannot outlive parent.
        if let Some(p_exp) = parent_entry.expires_ms {
            match req.expires_ms {
                Some(c_exp) if c_exp <= p_exp => {}
                _ => return Err(CapError::TtlExtensionDenied),
            }
        }
        validate_expiry_for_class(req.expires_ms, recipient_policy.max_ttl_ms, req.now_ms)?;

        let child_depth = parent_entry.depth.saturating_add(1);
        let caller_policy = self.policy.for_class(req.caller.class());
        if child_depth >= MAX_DELEGATION_DEPTH
            || child_depth >= caller_policy.max_delegation_depth
            || child_depth >= recipient_policy.max_delegation_depth
        {
            return Err(CapError::MaxDelegationDepthExceeded);
        }

        if self.active_caps_for(req.recipient) >= usize::from(recipient_policy.max_active_caps) {
            return Err(CapError::PrincipalQuotaExceeded);
        }

        let child_slot_u16 = self
            .free_stack
            .pop()
            .ok_or(CapError::BrokerCapacityExhausted)?;
        let child_idx = usize::from(child_slot_u16);
        let generation = self.slots[child_idx].generation;
        let tag = self.compute_tag(
            child_slot_u16,
            generation,
            req.recipient,
            parent_entry.resource,
            req.rights,
            req.expires_ms,
        );

        let parent_idx = usize::from(req.parent.slot);
        let old_first_child = self.slots[parent_idx].occupied.and_then(|p| p.first_child);
        if let Some(old_first) = old_first_child
            && let Some(old_entry) = self.slots[usize::from(old_first)].occupied.as_mut()
        {
            old_entry.prev_sibling = Some(child_slot_u16);
        }
        if let Some(parent_mut) = self.slots[parent_idx].occupied.as_mut() {
            parent_mut.first_child = Some(child_slot_u16);
        }

        self.slots[child_idx].occupied = Some(CapEntry {
            tag,
            owner: req.recipient,
            resource: parent_entry.resource,
            rights: req.rights,
            expires_ms: req.expires_ms,
            depth: child_depth,
            parent_slot: Some(req.parent.slot),
            first_child: None,
            prev_sibling: None,
            next_sibling: old_first_child,
        });
        self.occupied_mask[child_idx >> 6] |= 1u64 << (child_idx & 63);
        self.active_caps += 1;
        self.total_delegations = self.total_delegations.saturating_add(1);

        Ok(CapHandle {
            slot: child_slot_u16,
            generation,
            tag,
        })
    }

    /// Evaluates capability authorization in O(1) time with strictly zero heap allocations.
    pub fn check_access(
        &mut self,
        caller: PrincipalId,
        handle: CapHandle,
        required_rights: CapRights,
        now_ms: u64,
    ) -> Result<ResourceKind, CapError> {
        let entry = match self.lookup_verified(handle) {
            Ok(e) => e,
            Err(err) => {
                self.access_denied = self.access_denied.saturating_add(1);
                return Err(err);
            }
        };

        if entry.owner != caller {
            self.access_denied = self.access_denied.saturating_add(1);
            return Err(CapError::UnauthorizedPrincipal);
        }
        if let Some(exp) = entry.expires_ms
            && now_ms >= exp
        {
            self.access_denied = self.access_denied.saturating_add(1);
            return Err(CapError::HandleExpired);
        }
        if required_rights.is_empty() {
            self.access_denied = self.access_denied.saturating_add(1);
            return Err(CapError::EmptyRights);
        }
        if !entry.rights.contains(required_rights) {
            self.access_denied = self.access_denied.saturating_add(1);
            return Err(CapError::InsufficientRights {
                required: required_rights,
                granted: entry.rights,
            });
        }

        self.access_allowed = self.access_allowed.saturating_add(1);
        Ok(entry.resource)
    }

    /// Inspects metadata of a live handle if owned by `caller` (or [`PrincipalId::KernelRoot`]).
    pub fn inspect_handle(
        &self,
        caller: PrincipalId,
        handle: CapHandle,
    ) -> Result<CapInfo, CapError> {
        let entry = self.lookup_verified(handle)?;
        if caller != PrincipalId::KernelRoot && entry.owner != caller {
            return Err(CapError::UnauthorizedPrincipal);
        }
        Ok(CapInfo {
            owner: entry.owner,
            resource: entry.resource,
            rights: entry.rights,
            expires_ms: entry.expires_ms,
            depth: entry.depth,
        })
    }

    /// Instantly revokes `target` and every transitive descendant in its delegation subtree,
    /// bumping every freed slot's generation so old handles can never match reused slots.
    pub fn revoke_tree(
        &mut self,
        caller: PrincipalId,
        target: CapHandle,
    ) -> Result<usize, CapError> {
        let entry = self.lookup_verified(target)?;
        if caller != PrincipalId::KernelRoot
            && entry.owner != caller
            && !self.is_ancestor_owner(target.slot, caller)
        {
            return Err(CapError::UnauthorizedPrincipal);
        }
        Ok(self.revoke_slot_subtree(target.slot))
    }

    /// Atomically revokes every handle owned by `principal` plus all transitive descendants
    /// delegated from them; requires [`PrincipalId::KernelRoot`].
    pub fn revoke_principal(
        &mut self,
        caller: PrincipalId,
        principal: PrincipalId,
    ) -> Result<usize, CapError> {
        if caller != PrincipalId::KernelRoot {
            return Err(CapError::RootAuthorityRequired);
        }
        if principal == PrincipalId::KernelRoot {
            return Err(CapError::CannotRevokeKernelRoot);
        }

        if self.active_caps == 0 {
            return Ok(0);
        }
        let mut total_revoked = 0usize;
        for word_idx in 0..OCCUPIED_WORDS {
            let mut pending = self.occupied_mask[word_idx];
            let base = word_idx << 6;
            while pending != 0 {
                let bit = pending.trailing_zeros() as usize;
                pending &= pending - 1;
                let slot_idx = base + bit;
                if self.slots[slot_idx]
                    .occupied
                    .is_some_and(|e| e.owner == principal)
                {
                    total_revoked += self.revoke_slot_subtree(slot_idx as u16);
                    pending &= self.occupied_mask[word_idx];
                }
            }
        }
        Ok(total_revoked)
    }

    /// Streams read-only JSON status directly into `out` with zero steady-state allocations.
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&CapSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(320);
        out.push_str("{\"ok\":true,\"codec_magic\":\"CRNCAP02\",\"codec_version\":");
        push_u64_dec(out, u64::from(POLICY_CODEC_VERSION));
        out.push_str(",\"max_slots\":");
        push_u64_dec(out, MAX_CAP_SLOTS as u64);
        out.push_str(",\"active_caps\":");
        push_u64_dec(out, self.active_caps as u64);
        out.push_str(",\"free_slots\":");
        push_u64_dec(out, self.free_stack.len() as u64);
        out.push_str(",\"max_delegation_depth\":");
        push_u64_dec(out, u64::from(MAX_DELEGATION_DEPTH));
        out.push_str(",\"total_mints\":");
        push_u64_dec(out, self.total_mints);
        out.push_str(",\"total_delegations\":");
        push_u64_dec(out, self.total_delegations);
        out.push_str(",\"total_revocations\":");
        push_u64_dec(out, self.total_revocations);
        out.push_str(",\"access_allowed\":");
        push_u64_dec(out, self.access_allowed);
        out.push_str(",\"access_denied\":");
        push_u64_dec(out, self.access_denied);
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
        last_selftest: Option<&CapSelftestReport>,
    ) -> String {
        let mut out = String::new();
        self.status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }

    fn lookup_verified(&self, handle: CapHandle) -> Result<CapEntry, CapError> {
        let slot_idx = usize::from(handle.slot);
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(CapError::InvalidOrStaleHandle)?;
        let entry = slot.occupied.ok_or(CapError::InvalidOrStaleHandle)?;
        if slot.generation != handle.generation || entry.tag != handle.tag {
            return Err(CapError::InvalidOrStaleHandle);
        }
        let recomputed = self.compute_tag(
            handle.slot,
            slot.generation,
            entry.owner,
            entry.resource,
            entry.rights,
            entry.expires_ms,
        );
        if recomputed != handle.tag {
            return Err(CapError::InvalidOrStaleHandle);
        }
        Ok(entry)
    }

    fn is_ancestor_owner(&self, slot_u16: u16, candidate: PrincipalId) -> bool {
        let mut cursor = self.slots[usize::from(slot_u16)]
            .occupied
            .and_then(|e| e.parent_slot);
        let mut steps = 0usize;
        while let Some(parent_u16) = cursor {
            if steps >= usize::from(MAX_DELEGATION_DEPTH) {
                break;
            }
            steps += 1;
            let Some(parent_entry) = self.slots[usize::from(parent_u16)].occupied else {
                break;
            };
            if parent_entry.owner == candidate {
                return true;
            }
            cursor = parent_entry.parent_slot;
        }
        false
    }

    fn revoke_slot_subtree(&mut self, root_slot: u16) -> usize {
        let Some(root_entry) = self.slots[usize::from(root_slot)].occupied else {
            return 0;
        };

        // Detach root of revoked subtree from its parent's doubly-linked child list in O(1).
        if let Some(parent_u16) = root_entry.parent_slot {
            match root_entry.prev_sibling {
                Some(prev_u16) => {
                    if let Some(prev) = self.slots[usize::from(prev_u16)].occupied.as_mut() {
                        prev.next_sibling = root_entry.next_sibling;
                    }
                }
                None => {
                    if let Some(parent) = self.slots[usize::from(parent_u16)].occupied.as_mut() {
                        parent.first_child = root_entry.next_sibling;
                    }
                }
            }
            if let Some(next_u16) = root_entry.next_sibling
                && let Some(next) = self.slots[usize::from(next_u16)].occupied.as_mut()
            {
                next.prev_sibling = root_entry.prev_sibling;
            }
        }

        // Iteratively revoke every node in the subtree using a stack-resident worklist (0 allocs).
        let mut worklist = [0u16; MAX_CAP_SLOTS];
        let mut work_len = 1usize;
        worklist[0] = root_slot;
        let mut revoked = 0usize;

        while work_len > 0 {
            work_len -= 1;
            let cur_u16 = worklist[work_len];
            let cur_idx = usize::from(cur_u16);
            let Some(entry) = self.slots[cur_idx].occupied.take() else {
                continue;
            };
            self.occupied_mask[cur_idx >> 6] &= !(1u64 << (cur_idx & 63));

            let mut child_opt = entry.first_child;
            while let Some(child_u16) = child_opt {
                let next_sib = self.slots[usize::from(child_u16)]
                    .occupied
                    .and_then(|c| c.next_sibling);
                if work_len < MAX_CAP_SLOTS {
                    worklist[work_len] = child_u16;
                    work_len += 1;
                }
                child_opt = next_sib;
            }

            let next_gen = self.slots[cur_idx].generation.wrapping_add(1).max(1);
            self.slots[cur_idx].generation = next_gen;
            self.free_stack.push(cur_u16);
            self.active_caps = self.active_caps.saturating_sub(1);
            revoked += 1;
        }

        self.total_revocations = self.total_revocations.saturating_add(revoked as u64);
        revoked
    }

    fn compute_tag(
        &self,
        slot: u16,
        generation: u64,
        owner: PrincipalId,
        resource: ResourceKind,
        rights: CapRights,
        expires_ms: Option<u64>,
    ) -> u64 {
        let (res_kind, res_id) = resource.encode_tag_words();
        let (has_exp, exp_val) = match expires_ms {
            Some(v) => (1u64, v),
            None => (0u64, 0u64),
        };
        let meta =
            (u64::from(slot) << 48) | (u64::from(rights.bits()) << 16) | (res_kind << 1) | has_exp;
        siphash24_words(
            self.secret_k0,
            self.secret_k1,
            [meta, generation, owner.encode_tag_word(), res_id, exp_val],
        )
    }
}

fn validate_expiry_for_class(
    expires_ms: Option<u64>,
    max_ttl_ms: Option<u64>,
    now_ms: u64,
) -> Result<(), CapError> {
    if let Some(exp) = expires_ms
        && exp <= now_ms
    {
        return Err(CapError::HandleExpired);
    }
    if let Some(max_ttl) = max_ttl_ms {
        let ceiling = now_ms.saturating_add(max_ttl);
        match expires_ms {
            Some(exp) if exp <= ceiling => {}
            _ => return Err(CapError::TtlExtensionDenied),
        }
    }
    Ok(())
}

fn validate_class_policy(policy: PrincipalClassPolicy) -> Result<(), CapError> {
    if policy.max_active_caps == 0 || usize::from(policy.max_active_caps) > MAX_CAP_SLOTS {
        return Err(CapError::InvalidPolicy(
            "max_active_caps must be in 1..=MAX_CAP_SLOTS",
        ));
    }
    if policy.max_delegation_depth == 0 || policy.max_delegation_depth > MAX_DELEGATION_DEPTH {
        return Err(CapError::InvalidPolicy(
            "max_delegation_depth must be in 1..=MAX_DELEGATION_DEPTH",
        ));
    }
    if matches!(policy.max_ttl_ms, Some(0)) {
        return Err(CapError::InvalidPolicy("max_ttl_ms must be non-zero"));
    }
    Ok(())
}

fn siphash24_words(k0: u64, k1: u64, words: [u64; 5]) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    for m in words {
        v3 ^= m;
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    v2 ^= 0xff;
    for _ in 0..4 {
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}

#[inline]
fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13) ^ *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16) ^ *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21) ^ *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17) ^ *v2;
    *v2 = v2.rotate_left(32);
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

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], CapError> {
        if self.remaining() < N {
            return Err(CapError::MalformedCodec("unexpected end of buffer"));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, CapError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CapError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u64(&mut self) -> Result<u64, CapError> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }
}

/// Summary report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapSelftestReport {
    /// `true` when every deterministic capability broker self-test check passed.
    pub passed: bool,
    /// Number of self-test checks that passed.
    pub checks_passed: u32,
    /// Total number of self-test checks executed.
    pub checks_total: u32,
    /// First failing check identifier, if any.
    pub failed_check: Option<&'static str>,
}

impl CapSelftestReport {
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

/// Executes the built-in deterministic 6-check capability broker verification suite.
pub fn run_selftest() -> CapSelftestReport {
    let checks: [SelftestCheck; 6] = [
        ("mint_delegate_and_check_access", selftest_mint_delegate),
        ("attenuation_and_quota_guards", selftest_attenuation),
        (
            "transitive_revocation_and_generation",
            selftest_transitive_revocation,
        ),
        ("principal_teardown_zero_leak", selftest_principal_teardown),
        ("forged_and_stolen_handle_rejection", selftest_forged_stolen),
        ("codec_crncap02_roundtrip_and_tamper", selftest_codec),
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
    CapSelftestReport {
        passed: passed_count == total,
        checks_passed: passed_count,
        checks_total: total,
        failed_check: first_failure,
    }
}

fn selftest_mint_delegate() -> bool {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(1);
    let app = PrincipalId::NativeApp(7);
    let Ok(root) = broker.mint_root(MintRequest {
        caller: PrincipalId::KernelRoot,
        owner: svc,
        resource: ResourceKind::GpuSubmitChannel(3),
        rights: CapRights::READ | CapRights::WRITE | CapRights::DELEGATE,
        expires_ms: Some(10_000),
        now_ms: 100,
    }) else {
        return false;
    };
    let Ok(child) = broker.delegate(DelegateRequest {
        caller: svc,
        parent: root,
        recipient: app,
        rights: CapRights::READ,
        expires_ms: Some(5_000),
        now_ms: 200,
    }) else {
        return false;
    };
    broker.check_access(app, child, CapRights::READ, 300) == Ok(ResourceKind::GpuSubmitChannel(3))
        && matches!(
            broker.check_access(app, child, CapRights::WRITE, 300),
            Err(CapError::InsufficientRights { .. })
        )
}

fn selftest_attenuation() -> bool {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(2);
    let llm = PrincipalId::GeneratedLlmApp(9);
    let Ok(root) = broker.mint_root(MintRequest {
        caller: PrincipalId::KernelRoot,
        owner: svc,
        resource: ResourceKind::FileSubtree(42),
        rights: CapRights::READ | CapRights::DELEGATE,
        expires_ms: Some(1_000),
        now_ms: 10,
    }) else {
        return false;
    };
    let amp_err = broker.delegate(DelegateRequest {
        caller: svc,
        parent: root,
        recipient: llm,
        rights: CapRights::READ | CapRights::WRITE,
        expires_ms: Some(500),
        now_ms: 20,
    }) == Err(CapError::PrivilegeAmplificationDenied);
    let ttl_err = broker.delegate(DelegateRequest {
        caller: svc,
        parent: root,
        recipient: llm,
        rights: CapRights::READ,
        expires_ms: Some(2_000),
        now_ms: 20,
    }) == Err(CapError::TtlExtensionDenied);
    let Ok(leaf) = broker.delegate(DelegateRequest {
        caller: svc,
        parent: root,
        recipient: llm,
        rights: CapRights::READ,
        expires_ms: Some(500),
        now_ms: 20,
    }) else {
        return false;
    };
    let no_del_err = broker.delegate(DelegateRequest {
        caller: llm,
        parent: leaf,
        recipient: PrincipalId::CompilerWorker(1),
        rights: CapRights::READ,
        expires_ms: Some(400),
        now_ms: 30,
    }) == Err(CapError::DelegationForbidden);
    amp_err && ttl_err && no_del_err
}

fn selftest_transitive_revocation() -> bool {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(1);
    let app = PrincipalId::NativeApp(1);
    let worker = PrincipalId::CompilerWorker(1);
    let Ok(h0) = broker.mint_root(MintRequest {
        caller: PrincipalId::KernelRoot,
        owner: svc,
        resource: ResourceKind::BuildWorkspace(1),
        rights: CapRights::READ | CapRights::WRITE | CapRights::DELEGATE,
        expires_ms: Some(10_000),
        now_ms: 0,
    }) else {
        return false;
    };
    let Ok(h1) = broker.delegate(DelegateRequest {
        caller: svc,
        parent: h0,
        recipient: app,
        rights: CapRights::READ | CapRights::DELEGATE,
        expires_ms: Some(5_000),
        now_ms: 1,
    }) else {
        return false;
    };
    let Ok(h2) = broker.delegate(DelegateRequest {
        caller: app,
        parent: h1,
        recipient: worker,
        rights: CapRights::READ,
        expires_ms: Some(4_000),
        now_ms: 2,
    }) else {
        return false;
    };
    let Ok(revoked) = broker.revoke_tree(svc, h0) else {
        return false;
    };
    revoked == 3
        && broker.active_cap_count() == 0
        && broker.check_access(worker, h2, CapRights::READ, 10)
            == Err(CapError::InvalidOrStaleHandle)
}

fn selftest_principal_teardown() -> bool {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(5);
    let llm = PrincipalId::GeneratedLlmApp(5);
    let Ok(h0) = broker.mint_root(MintRequest {
        caller: PrincipalId::KernelRoot,
        owner: svc,
        resource: ResourceKind::AudioStream(1),
        rights: CapRights::READ | CapRights::DELEGATE,
        expires_ms: Some(5_000),
        now_ms: 0,
    }) else {
        return false;
    };
    let Ok(_) = broker.delegate(DelegateRequest {
        caller: svc,
        parent: h0,
        recipient: llm,
        rights: CapRights::READ,
        expires_ms: Some(4_000),
        now_ms: 1,
    }) else {
        return false;
    };
    broker.revoke_principal(PrincipalId::KernelRoot, svc) == Ok(2)
        && broker.active_cap_count() == 0
        && broker.free_slot_count() == MAX_CAP_SLOTS
}

fn selftest_forged_stolen() -> bool {
    let mut broker = CapabilityBroker::new();
    let owner = PrincipalId::NativeApp(10);
    let thief = PrincipalId::NativeApp(11);
    let Ok(h) = broker.mint_root(MintRequest {
        caller: PrincipalId::KernelRoot,
        owner,
        resource: ResourceKind::DisplaySurface(2),
        rights: CapRights::READ,
        expires_ms: Some(5_000),
        now_ms: 0,
    }) else {
        return false;
    };
    let mut forged = h;
    forged.tag ^= 1;
    broker.check_access(thief, h, CapRights::READ, 10) == Err(CapError::UnauthorizedPrincipal)
        && broker.check_access(owner, forged, CapRights::READ, 10)
            == Err(CapError::InvalidOrStaleHandle)
}

fn selftest_codec() -> bool {
    let mut policy = CapabilityPolicy::default();
    if policy
        .set_class_policy(
            PrincipalClass::GeneratedLlmApp,
            PrincipalClassPolicy {
                max_active_caps: 8,
                max_delegation_depth: 2,
                max_ttl_ms: Some(60_000),
                forbidden_rights: CapRights::ADMIN | CapRights::WRITE,
            },
        )
        .is_err()
    {
        return false;
    }
    let mut blob = policy.encode();
    let (decoded, ok_good) = CapabilityPolicy::decode_or_default(&blob);
    let preserved = ok_good && decoded == policy;
    blob[12] ^= 0x01;
    let (fallback, ok_bad) = CapabilityPolicy::decode_or_default(&blob);
    preserved && !ok_bad && fallback == CapabilityPolicy::default()
}
