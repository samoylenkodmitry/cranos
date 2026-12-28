//! Unified Ring-3 VMM guest profiles for Linux containers, Windows x86-64 (OVMF, ACPI/APIC/PCI,
//! and single-window agent), legacy Android (clean-room Binder IPC shim, HWC 2/3 display compositor
//! shim, and ARM-to-x86-64 binary translation policy), and remote-only Apple targets (macOS/iOS).
//!
//! All data structures are `#![forbid(unsafe_code)]`, `#![no_std]`, and use bounded flat tables so
//! hot-path Binder transactions, HWC layer composition, and ARM ELF validation perform zero heap
//! allocations and fail closed on every policy, isolation, or geometry violation.

#![forbid(unsafe_code)]

use alloc::string::String;

use crate::compositor::PixelRect;
use crate::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_SCI_IRQ};
use crate::guest_tcp::WIN_AGENT_TCP_PORT;
use crate::kernel_gpu_vulkan_livewin_hotpath::{push_bool, write_u64_dec_into};
use crate::quad_compositor::QuadCompositeUniform;
use crate::wgsl_pipeline::json_escape_into;
use crate::win_agent_proto::{AGENT_PROTO_VERSION, CAP_HOST_FILE_GRANTS, FIRST_PROOF_HOST_CAPS};
use crate::windows_container::{CORES_FOR_MORE, DEFAULT_PROCESSORS, MOST_PROCESSORS};

/// Maximum payload size in bytes accepted for a single mediated Android Binder parcel (64 KiB).
pub const MAX_BINDER_PARCEL_BYTES: usize = 64 * 1024;
/// Maximum simultaneous live Binder handles across all active Android guest contexts.
pub const MAX_BINDER_HANDLES: usize = 64;
/// Maximum simultaneously registered capability-scoped Binder system services.
pub const MAX_BINDER_SERVICES: usize = 16;
/// Maximum simultaneously active Android Binder guest contexts.
pub const MAX_BINDER_CONTEXTS: usize = 16;
/// Maximum registered Binder death-recipient links across all active contexts.
pub const MAX_BINDER_DEATH_RECIPIENTS: usize = 32;
/// Maximum embedded handles allowed in a single mediated Binder parcel.
pub const MAX_EMBEDDED_HANDLES_PER_PARCEL: usize = 8;

/// Maximum Android HWC layers accepted in a single composition frame.
pub const MAX_HWC_LAYERS: usize = 32;
/// Maximum simultaneously registered zero-copy Android HWC buffer slots per display.
pub const MAX_HWC_BUFFER_SLOTS: usize = 64;
/// Maximum display width supported by the HWC 2/3 compositor shim (8K ceiling).
pub const MAX_HWC_DISPLAY_W: u32 = 7680;
/// Maximum display height supported by the HWC 2/3 compositor shim (8K ceiling).
pub const MAX_HWC_DISPLAY_H: u32 = 4320;
/// Maximum absolute signed coordinate allowed in an HWC display frame before clipping.
pub const MAX_HWC_COORD_ABS: i32 = 32768;

/// Standard ELF identification magic (`\x7fELF`).
pub const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
/// ELF class value for 32-bit binaries (`armeabi-v7a`).
pub const ELFCLASS32: u8 = 1;
/// ELF class value for 64-bit binaries (`arm64-v8a`).
pub const ELFCLASS64: u8 = 2;
/// ELF data encoding value for little-endian binaries.
pub const ELFDATA2LSB: u8 = 1;
/// ELF type for static/position-dependent executables.
pub const ET_EXEC: u16 = 2;
/// ELF type for shared objects and PIE executables.
pub const ET_DYN: u16 = 3;
/// ELF machine ID for 32-bit ARM (`armeabi-v7a`).
pub const EM_ARM: u16 = 40;
/// ELF machine ID for 64-bit AArch64 (`arm64-v8a`).
pub const EM_AARCH64: u16 = 183;
/// Default guest-private ARM-to-x86-64 translation cache ceiling in MiB.
pub const DEFAULT_TRANSLATION_CACHE_MIB: u32 = 128;
/// Hard upper bound for guest-private ARM-to-x86-64 translation cache size in MiB.
pub const MAX_TRANSLATION_CACHE_MIB: u32 = 512;

/// Remote window/desktop streaming transport identifier used for macOS and iOS targets.
pub const REMOTE_APPLE_TRANSPORT: &str = "crnw_v1_lan_stream";

const PT_LOAD: u32 = 1;
const PT_GNU_STACK: u32 = 0x6474_E551;
const PF_X: u32 = 1 << 0;
const PF_W: u32 = 1 << 1;
const MAX_ARM_ELF_PHNUM: u16 = 64;
const MAX_ARM_ELF_ALIGN: u64 = 65_536;

/// Supported operating-system profiles in the CranOS Ring-3 VMM registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GuestOsProfile {
    /// Standard Linux micro-VM / zygote container guest.
    LinuxContainer = 0,
    /// Windows x86-64 guest booted via OVMF UEFI + ACPI/APIC/PCI + single-window agent.
    WindowsX86_64 = 1,
    /// Legacy Android container guest with Binder/HWC shims and ARM-to-x86-64 native bridge.
    AndroidLegacy = 2,
    /// Remote macOS companion target (local VM launch strictly denied).
    RemoteMacOs = 3,
    /// Remote iOS companion target (local VM launch strictly denied).
    RemoteIos = 4,
}

impl GuestOsProfile {
    /// All canonical profiles in deterministic registry order.
    pub const ALL: [Self; 5] = [
        Self::LinuxContainer,
        Self::WindowsX86_64,
        Self::AndroidLegacy,
        Self::RemoteMacOs,
        Self::RemoteIos,
    ];

    /// Stable wire identifier for HTTP/JSON reporting.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinuxContainer => "linux",
            Self::WindowsX86_64 => "windows_x86_64",
            Self::AndroidLegacy => "android_legacy",
            Self::RemoteMacOs => "macos",
            Self::RemoteIos => "ios",
        }
    }

    /// Parses a profile wire identifier.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "linux" | "linux_container" => Some(Self::LinuxContainer),
            "windows" | "windows_x86_64" | "win11" => Some(Self::WindowsX86_64),
            "android" | "android_legacy" => Some(Self::AndroidLegacy),
            "macos" | "remote_macos" => Some(Self::RemoteMacOs),
            "ios" | "remote_ios" => Some(Self::RemoteIos),
            _ => None,
        }
    }

    /// Execution mode enforced by CranOS policy for this profile.
    pub const fn execution_mode(self) -> GuestExecutionMode {
        match self {
            Self::LinuxContainer | Self::WindowsX86_64 | Self::AndroidLegacy => {
                GuestExecutionMode::LocalRing3Vmm
            }
            Self::RemoteMacOs | Self::RemoteIos => GuestExecutionMode::RemoteStreamOnly,
        }
    }
}

/// Whether a guest profile executes inside a local Ring-3 VMM or strictly via remote streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestExecutionMode {
    /// Runs locally inside an isolated Ring-3 VMM guest.
    LocalRing3Vmm,
    /// Never launches locally; strictly routed through CranOS remote window streaming.
    RemoteStreamOnly,
}

impl GuestExecutionMode {
    /// Stable JSON representation of the execution mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalRing3Vmm => "local_ring3_vmm",
            Self::RemoteStreamOnly => "remote_stream_only",
        }
    }
}

/// Fail-closed reason why a local VM launch request was denied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalExecutionDenied {
    /// Profile is permanently remote-only (macOS and iOS) and must use remote streaming.
    RemoteOnly {
        /// The denied remote-only profile.
        profile: GuestOsProfile,
        /// Recommended remote streaming transport contract.
        recommended_transport: &'static str,
    },
    /// Required UEFI firmware image (`OVMF.fd`) is unavailable on this host.
    MissingFirmware,
    /// Neither AMD SVM nor Intel VT-x/EPT hardware virtualization is active.
    UnsupportedVirtBackend,
}

/// Contract summary for the unified Windows x86-64 guest profile, referencing live CranOS
/// `guest_acpi`, `win_agent_proto`, `guest_tcp`, and `windows_container` constants directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowsProfileSpec {
    /// Live OVMF UEFI + ACPI 2.0+ + xAPIC/x2APIC/IOAPIC + Q35 PCIe engine active in `svm_uefi`.
    pub ovmf_acpi_apic_pci_live: bool,
    /// Q35 PCIe ECAM base GPA exposed through `MCFG`/`DSDT`.
    pub acpi_ecam_base: u64,
    /// Q35 PCIe ECAM aperture size in bytes.
    pub acpi_ecam_size: u64,
    /// ACPI System Control Interrupt line.
    pub acpi_sci_irq: u16,
    /// Single-window/multi-window guest agent wire protocol version (`win_agent_proto`).
    pub agent_proto_version: u16,
    /// VM-private loopback TCP port used by `cranos-win-agent.exe`.
    pub agent_tcp_port: u16,
    /// Default negotiated host capability bitmask for the Windows guest agent.
    pub agent_host_caps: u32,
    /// Whether host file grants are enabled in the default Windows guest contract (`false`).
    pub host_file_grants_enabled: bool,
    /// Default vCPU count for Windows containers.
    pub default_vcpus: usize,
    /// Maximum vCPU count for Windows containers.
    pub max_vcpus: usize,
    /// Minimum host guest cores required before enabling SMP Windows vCPUs.
    pub min_host_cores_for_smp: usize,
}

impl WindowsProfileSpec {
    /// Canonical Windows x86-64 profile derived directly from live runtime constants.
    pub const fn canonical() -> Self {
        Self {
            ovmf_acpi_apic_pci_live: true,
            acpi_ecam_base: ACPI_ECAM_BASE,
            acpi_ecam_size: ACPI_ECAM_SIZE,
            acpi_sci_irq: ACPI_SCI_IRQ,
            agent_proto_version: AGENT_PROTO_VERSION,
            agent_tcp_port: WIN_AGENT_TCP_PORT,
            agent_host_caps: FIRST_PROOF_HOST_CAPS,
            host_file_grants_enabled: (FIRST_PROOF_HOST_CAPS & CAP_HOST_FILE_GRANTS) != 0,
            default_vcpus: DEFAULT_PROCESSORS,
            max_vcpus: MOST_PROCESSORS,
            min_host_cores_for_smp: CORES_FOR_MORE,
        }
    }
}

/// Live host-kernel readiness snapshot for the Windows x86-64 OVMF profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowsLiveReadiness<'a> {
    /// Active hardware virtualization backend (`"amd_svm"`, `"intel_vtx"`, or `"none"`).
    pub hardware_virt_backend: &'a str,
    /// Whether a default OVMF firmware image was discovered on boot volumes.
    pub ovmf_firmware_present: bool,
    /// Resolved OVMF firmware path, if discovered.
    pub ovmf_firmware_path: Option<&'a str>,
    /// Whether a warm stored Windows snapshot is currently available.
    pub stored_snapshot_present: bool,
    /// Whether a UEFI/Windows guest VM is currently running.
    pub uefi_running: bool,
    /// Whether single/multi-window agent mode is enabled on the active UEFI guest.
    pub agent_mode_enabled: bool,
}

/// Static descriptor for a guest profile in [`VmmProfileRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestProfileSpec {
    /// Profile identifier.
    pub profile: GuestOsProfile,
    /// Execution policy (`LocalRing3Vmm` vs `RemoteStreamOnly`).
    pub execution_mode: GuestExecutionMode,
    /// Whether UEFI/OVMF firmware is required to launch locally.
    pub requires_ovmf: bool,
    /// Whether the profile mediates Binder IPC + HWC display layers + ARM translation.
    pub android_shims_enabled: bool,
    /// Default memory quota in MiB when launching locally (`0` for remote-only targets).
    pub default_ram_mib: u32,
    /// Display transport identifier used to present guest windows on the CranOS desktop.
    pub display_transport: &'static str,
}

/// Validated local launch admission plan produced by [`VmmProfileRegistry::admit_local_launch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalLaunchPlan {
    /// Admitted local profile specification.
    pub spec: GuestProfileSpec,
    /// Active Windows specification when `spec.profile == GuestOsProfile::WindowsX86_64`.
    pub windows: Option<WindowsProfileSpec>,
    /// Active ARM translation policy when `spec.profile == GuestOsProfile::AndroidLegacy`.
    pub arm_translation: Option<ArmTranslationProfile>,
}

/// Authoritative registry of CranOS Ring-3 VMM guest profiles and launch-admission rules.
pub struct VmmProfileRegistry;

impl VmmProfileRegistry {
    /// Returns the static profile specification for `profile`.
    pub const fn spec(profile: GuestOsProfile) -> GuestProfileSpec {
        match profile {
            GuestOsProfile::LinuxContainer => GuestProfileSpec {
                profile,
                execution_mode: GuestExecutionMode::LocalRing3Vmm,
                requires_ovmf: false,
                android_shims_enabled: false,
                default_ram_mib: 1024,
                display_transport: "wire_abi_v2_wayland",
            },
            GuestOsProfile::WindowsX86_64 => GuestProfileSpec {
                profile,
                execution_mode: GuestExecutionMode::LocalRing3Vmm,
                requires_ovmf: true,
                android_shims_enabled: false,
                default_ram_mib: 4096,
                display_transport: "wire_abi_v2_win_agent",
            },
            GuestOsProfile::AndroidLegacy => GuestProfileSpec {
                profile,
                execution_mode: GuestExecutionMode::LocalRing3Vmm,
                requires_ovmf: false,
                android_shims_enabled: true,
                default_ram_mib: 2048,
                display_transport: "hwc_v3_quad_compositor",
            },
            GuestOsProfile::RemoteMacOs | GuestOsProfile::RemoteIos => GuestProfileSpec {
                profile,
                execution_mode: GuestExecutionMode::RemoteStreamOnly,
                requires_ovmf: false,
                android_shims_enabled: false,
                default_ram_mib: 0,
                display_transport: REMOTE_APPLE_TRANSPORT,
            },
        }
    }

    /// Evaluates whether `profile` is allowed to launch in a local Ring-3 VMM.
    ///
    /// Fails closed for macOS and iOS (`LocalExecutionDenied::RemoteOnly`) regardless of host
    /// virtualization capabilities.
    pub fn admit_local_launch(
        profile: GuestOsProfile,
        virt_available: bool,
        ovmf_present: bool,
    ) -> Result<LocalLaunchPlan, LocalExecutionDenied> {
        let spec = Self::spec(profile);
        if spec.execution_mode == GuestExecutionMode::RemoteStreamOnly {
            return Err(LocalExecutionDenied::RemoteOnly {
                profile,
                recommended_transport: REMOTE_APPLE_TRANSPORT,
            });
        }
        if !virt_available {
            return Err(LocalExecutionDenied::UnsupportedVirtBackend);
        }
        if spec.requires_ovmf && !ovmf_present {
            return Err(LocalExecutionDenied::MissingFirmware);
        }
        let windows = if profile == GuestOsProfile::WindowsX86_64 {
            Some(WindowsProfileSpec::canonical())
        } else {
            None
        };
        let arm_translation = if profile == GuestOsProfile::AndroidLegacy {
            Some(ArmTranslationProfile::default_android_legacy())
        } else {
            None
        };
        Ok(LocalLaunchPlan {
            spec,
            windows,
            arm_translation,
        })
    }
}

/// Non-zero opaque identifier for an isolated Android guest Binder context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BinderContextId(pub u32);

/// Generation-tagged opaque Binder handle owned exclusively by a single [`BinderContextId`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BinderHandle(pub u32);

impl BinderHandle {
    const fn pack(slot: u16, gen_num: u16) -> Self {
        Self(((gen_num as u32) << 16) | ((slot as u32) + 1))
    }

    const fn slot_index(self) -> Option<usize> {
        let low = (self.0 & 0xFFFF) as u16;
        if low == 0 || (self.0 >> 16) == 0 {
            None
        } else {
            Some((low - 1) as usize)
        }
    }

    const fn generation(self) -> u16 {
        (self.0 >> 16) as u16
    }
}

/// Typed Binder transaction code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinderTxnCode(pub u32);

/// Capability-scoped Android system services mediated by [`BinderIpcBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinderServiceId {
    /// Android display compositor service (`SurfaceFlinger`).
    SurfaceFlinger = 0,
    /// Android application lifecycle coordinator (`activity`).
    ActivityManager = 1,
    /// Android audio mixing service (`media.audio_flinger`).
    AudioFlinger = 2,
    /// Android input dispatcher service (`inputflinger`).
    InputFlinger = 3,
}

impl BinderServiceId {
    /// Capability bit required to register or look up this service.
    pub const fn required_cap(self) -> BinderCapabilityMask {
        match self {
            Self::SurfaceFlinger => BinderCapabilityMask::SURFACE_FLINGER,
            Self::ActivityManager => BinderCapabilityMask::ACTIVITY_MANAGER,
            Self::AudioFlinger => BinderCapabilityMask::AUDIO_FLINGER,
            Self::InputFlinger => BinderCapabilityMask::INPUT_FLINGER,
        }
    }

    /// Canonical Android ServiceManager name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SurfaceFlinger => "SurfaceFlinger",
            Self::ActivityManager => "activity",
            Self::AudioFlinger => "media.audio_flinger",
            Self::InputFlinger => "inputflinger",
        }
    }
}

/// Bitmask of mediated Android Binder service capabilities granted to a guest context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinderCapabilityMask(pub u32);

impl BinderCapabilityMask {
    /// Empty capability set (no Binder services permitted).
    pub const NONE: Self = Self(0);
    /// Capability to access `SurfaceFlinger`.
    pub const SURFACE_FLINGER: Self = Self(1 << 0);
    /// Capability to access `ActivityManager`.
    pub const ACTIVITY_MANAGER: Self = Self(1 << 1);
    /// Capability to access `AudioFlinger`.
    pub const AUDIO_FLINGER: Self = Self(1 << 2);
    /// Capability to access `InputFlinger`.
    pub const INPUT_FLINGER: Self = Self(1 << 3);
    /// Full capability set covering all four mediated system services.
    pub const ALL: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3));

    /// Combines two capability masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when all bits in `required` are set.
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Bounded descriptor for a single mediated Binder IPC parcel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinderParcelMeta {
    /// Serialized parcel payload length in bytes (`<= MAX_BINDER_PARCEL_BYTES`).
    pub payload_bytes: usize,
    /// Number of valid entries populated in `embedded_handles` (`<= MAX_EMBEDDED_HANDLES_PER_PARCEL`).
    pub embedded_handle_count: usize,
    /// Inline array of embedded handles passed along with this parcel.
    pub embedded_handles: [BinderHandle; MAX_EMBEDDED_HANDLES_PER_PARCEL],
    /// Requested maximum reply payload size in bytes (`<= MAX_BINDER_PARCEL_BYTES`).
    pub reply_max_bytes: usize,
}

impl BinderParcelMeta {
    /// Constructs a parcel metadata descriptor with no embedded handles.
    pub const fn plain(payload_bytes: usize, reply_max_bytes: usize) -> Self {
        Self {
            payload_bytes,
            embedded_handle_count: 0,
            embedded_handles: [BinderHandle(0); MAX_EMBEDDED_HANDLES_PER_PARCEL],
            reply_max_bytes,
        }
    }
}

/// Receipt returned by [`BinderIpcBroker::transact`] for an accepted Binder transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinderTxnReceipt {
    /// Monotonic broker transaction sequence number.
    pub txn_seq: u64,
    /// Target mediated service.
    pub service: BinderServiceId,
    /// Echoed transaction code.
    pub code: BinderTxnCode,
    /// Validated request parcel byte length.
    pub payload_bytes: usize,
    /// Validated reply capacity ceiling.
    pub reply_max_bytes: usize,
}

/// Summary returned by [`BinderIpcBroker::teardown_context`] proving zero leaked handles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinderTeardownReport {
    /// Handles owned by the torn-down context that were forcefully released.
    pub handles_released: u32,
    /// Services hosted by the torn-down context that were unregistered.
    pub services_unregistered: u32,
    /// Death-recipient callbacks notified because of dead hosted services.
    pub death_recipients_notified: u32,
    /// Death-recipient registrations owned by the torn-down context that were purged.
    pub own_death_links_purged: u32,
}

/// Fail-closed error returned by [`BinderIpcBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinderError {
    /// Context ID was zero or not registered.
    UnknownContext,
    /// Context ID is already open.
    DuplicateContext,
    /// Context table capacity (`MAX_BINDER_CONTEXTS`) reached.
    ContextTableFull,
    /// Caller lacks the required [`BinderCapabilityMask`] bit.
    CapabilityDenied,
    /// Target service is already registered.
    ServiceAlreadyRegistered,
    /// Target service is not currently registered.
    ServiceNotFound,
    /// Service registry capacity (`MAX_BINDER_SERVICES`) reached.
    ServiceTableFull,
    /// Handle table capacity (`MAX_BINDER_HANDLES`) reached.
    HandleTableFull,
    /// Handle is zero, freed, out-of-range, or generation-mismatched.
    StaleOrInvalidHandle,
    /// Caller attempted to use, acquire, release, or pass a handle owned by another context.
    CrossContextHandleDenied,
    /// Target service host context has already torn down.
    DeadObject,
    /// Parcel payload or reply cap exceeded `MAX_BINDER_PARCEL_BYTES`.
    ParcelTooLarge,
    /// Parcel embedded handle count exceeded `MAX_EMBEDDED_HANDLES_PER_PARCEL`.
    TooManyEmbeddedHandles,
    /// Handle refcount reached `u32::MAX`.
    RefcountOverflow,
    /// Death recipient table capacity (`MAX_BINDER_DEATH_RECIPIENTS`) reached.
    DeathRecipientTableFull,
}

#[derive(Clone, Copy, Default)]
struct ContextSlot {
    active: bool,
    id: BinderContextId,
    caps: BinderCapabilityMask,
}

#[derive(Clone, Copy)]
struct ServiceSlot {
    active: bool,
    service: BinderServiceId,
    owner_ctx: BinderContextId,
    service_gen: u32,
}

impl Default for ServiceSlot {
    fn default() -> Self {
        Self {
            active: false,
            service: BinderServiceId::SurfaceFlinger,
            owner_ctx: BinderContextId(0),
            service_gen: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct HandleSlot {
    active: bool,
    gen_num: u16,
    owner_ctx: BinderContextId,
    service: BinderServiceId,
    service_gen: u32,
    refcount: u32,
}

impl Default for HandleSlot {
    fn default() -> Self {
        Self {
            active: false,
            gen_num: 1,
            owner_ctx: BinderContextId(0),
            service: BinderServiceId::SurfaceFlinger,
            service_gen: 0,
            refcount: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DeathLinkSlot {
    active: bool,
    watcher_ctx: BinderContextId,
    handle: BinderHandle,
    service: Option<BinderServiceId>,
    service_gen: u32,
    cookie: u64,
}

/// Clean-room, zero-allocation Android Binder IPC mediation shim enforcing capability scoping,
/// per-context handle isolation, parcel size bounds, and death-recipient teardown cleanup.
pub struct BinderIpcBroker {
    contexts: [ContextSlot; MAX_BINDER_CONTEXTS],
    services: [ServiceSlot; MAX_BINDER_SERVICES],
    handles: [HandleSlot; MAX_BINDER_HANDLES],
    death_links: [DeathLinkSlot; MAX_BINDER_DEATH_RECIPIENTS],
    next_service_gen: u32,
    next_txn_seq: u64,
    notified_death_cookies: [u64; MAX_BINDER_DEATH_RECIPIENTS],
    notified_death_len: usize,
}

impl Default for BinderIpcBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl BinderIpcBroker {
    /// Creates an empty Binder IPC broker with fixed inline tables.
    pub fn new() -> Self {
        Self {
            contexts: [ContextSlot::default(); MAX_BINDER_CONTEXTS],
            services: [ServiceSlot::default(); MAX_BINDER_SERVICES],
            handles: [HandleSlot::default(); MAX_BINDER_HANDLES],
            death_links: [DeathLinkSlot::default(); MAX_BINDER_DEATH_RECIPIENTS],
            next_service_gen: 1,
            next_txn_seq: 1,
            notified_death_cookies: [0; MAX_BINDER_DEATH_RECIPIENTS],
            notified_death_len: 0,
        }
    }

    fn find_context(&self, id: BinderContextId) -> Option<&ContextSlot> {
        if id.0 == 0 {
            return None;
        }
        self.contexts.iter().find(|c| c.active && c.id == id)
    }

    fn find_service(&self, service: BinderServiceId) -> Option<&ServiceSlot> {
        self.services
            .iter()
            .find(|s| s.active && s.service == service)
    }

    fn resolve_owned_handle_idx(
        &self,
        caller_ctx: BinderContextId,
        handle: BinderHandle,
    ) -> Result<usize, BinderError> {
        let Some(idx) = handle.slot_index() else {
            return Err(BinderError::StaleOrInvalidHandle);
        };
        if idx >= MAX_BINDER_HANDLES {
            return Err(BinderError::StaleOrInvalidHandle);
        }
        let slot = &self.handles[idx];
        if !slot.active || slot.gen_num != handle.generation() {
            return Err(BinderError::StaleOrInvalidHandle);
        }
        if slot.owner_ctx != caller_ctx {
            return Err(BinderError::CrossContextHandleDenied);
        }
        Ok(idx)
    }

    /// Registers an isolated Android guest Binder context with bounded capabilities.
    pub fn open_context(
        &mut self,
        id: BinderContextId,
        caps: BinderCapabilityMask,
    ) -> Result<(), BinderError> {
        if id.0 == 0 {
            return Err(BinderError::UnknownContext);
        }
        if self.find_context(id).is_some() {
            return Err(BinderError::DuplicateContext);
        }
        let Some(slot) = self.contexts.iter_mut().find(|c| !c.active) else {
            return Err(BinderError::ContextTableFull);
        };
        *slot = ContextSlot {
            active: true,
            id,
            caps,
        };
        Ok(())
    }

    /// Registers a capability-scoped Android system service hosted by `owner_ctx`.
    pub fn register_service(
        &mut self,
        owner_ctx: BinderContextId,
        service: BinderServiceId,
    ) -> Result<(), BinderError> {
        let Some(ctx) = self.find_context(owner_ctx) else {
            return Err(BinderError::UnknownContext);
        };
        if !ctx.caps.contains(service.required_cap()) {
            return Err(BinderError::CapabilityDenied);
        }
        if self.find_service(service).is_some() {
            return Err(BinderError::ServiceAlreadyRegistered);
        }
        let Some(slot) = self.services.iter_mut().find(|s| !s.active) else {
            return Err(BinderError::ServiceTableFull);
        };
        let gen_val = self.next_service_gen;
        self.next_service_gen = self.next_service_gen.wrapping_add(1).max(1);
        *slot = ServiceSlot {
            active: true,
            service,
            owner_ctx,
            service_gen: gen_val,
        };
        Ok(())
    }

    /// Looks up a registered service on behalf of `caller_ctx` and issues a context-isolated handle.
    pub fn lookup_service(
        &mut self,
        caller_ctx: BinderContextId,
        service: BinderServiceId,
    ) -> Result<BinderHandle, BinderError> {
        let Some(ctx) = self.find_context(caller_ctx) else {
            return Err(BinderError::UnknownContext);
        };
        if !ctx.caps.contains(service.required_cap()) {
            return Err(BinderError::CapabilityDenied);
        }
        let Some(svc) = self.find_service(service) else {
            return Err(BinderError::ServiceNotFound);
        };
        let service_gen = svc.service_gen;
        for (idx, slot) in self.handles.iter_mut().enumerate() {
            if !slot.active {
                let next_gen = slot.gen_num.wrapping_add(1).max(1);
                *slot = HandleSlot {
                    active: true,
                    gen_num: next_gen,
                    owner_ctx: caller_ctx,
                    service,
                    service_gen,
                    refcount: 1,
                };
                return Ok(BinderHandle::pack(idx as u16, next_gen));
            }
        }
        Err(BinderError::HandleTableFull)
    }

    /// Increments the reference count of a handle owned by `caller_ctx`.
    pub fn acquire_handle(
        &mut self,
        caller_ctx: BinderContextId,
        handle: BinderHandle,
    ) -> Result<u32, BinderError> {
        if self.find_context(caller_ctx).is_none() {
            return Err(BinderError::UnknownContext);
        }
        let idx = self.resolve_owned_handle_idx(caller_ctx, handle)?;
        let next = self.handles[idx]
            .refcount
            .checked_add(1)
            .ok_or(BinderError::RefcountOverflow)?;
        self.handles[idx].refcount = next;
        Ok(next)
    }

    /// Decrements the reference count of a handle owned by `caller_ctx`, freeing the handle and
    /// its death-recipient links when the refcount reaches zero.
    pub fn release_handle(
        &mut self,
        caller_ctx: BinderContextId,
        handle: BinderHandle,
    ) -> Result<u32, BinderError> {
        if self.find_context(caller_ctx).is_none() {
            return Err(BinderError::UnknownContext);
        }
        let idx = self.resolve_owned_handle_idx(caller_ctx, handle)?;
        let next = self.handles[idx].refcount.saturating_sub(1);
        self.handles[idx].refcount = next;
        if next == 0 {
            self.handles[idx].active = false;
            for link in &mut self.death_links {
                if link.active && link.watcher_ctx == caller_ctx && link.handle == handle {
                    link.active = false;
                }
            }
        }
        Ok(next)
    }

    /// Registers a death-recipient notification `cookie` on `handle` owned by `caller_ctx`.
    pub fn link_to_death(
        &mut self,
        caller_ctx: BinderContextId,
        handle: BinderHandle,
        cookie: u64,
    ) -> Result<(), BinderError> {
        if self.find_context(caller_ctx).is_none() {
            return Err(BinderError::UnknownContext);
        }
        let idx = self.resolve_owned_handle_idx(caller_ctx, handle)?;
        let service = self.handles[idx].service;
        let service_gen = self.handles[idx].service_gen;
        let Some(slot) = self.death_links.iter_mut().find(|d| !d.active) else {
            return Err(BinderError::DeathRecipientTableFull);
        };
        *slot = DeathLinkSlot {
            active: true,
            watcher_ctx: caller_ctx,
            handle,
            service: Some(service),
            service_gen,
            cookie,
        };
        Ok(())
    }

    /// Mediates a bounded Binder transaction with strict handle ownership, liveness, and parcel
    /// size validation (zero heap allocations).
    pub fn transact(
        &mut self,
        caller_ctx: BinderContextId,
        handle: BinderHandle,
        code: BinderTxnCode,
        parcel: &BinderParcelMeta,
    ) -> Result<BinderTxnReceipt, BinderError> {
        if self.find_context(caller_ctx).is_none() {
            return Err(BinderError::UnknownContext);
        }
        if parcel.payload_bytes > MAX_BINDER_PARCEL_BYTES
            || parcel.reply_max_bytes > MAX_BINDER_PARCEL_BYTES
        {
            return Err(BinderError::ParcelTooLarge);
        }
        if parcel.embedded_handle_count > MAX_EMBEDDED_HANDLES_PER_PARCEL {
            return Err(BinderError::TooManyEmbeddedHandles);
        }
        let idx = self.resolve_owned_handle_idx(caller_ctx, handle)?;
        let service = self.handles[idx].service;
        let expected_gen = self.handles[idx].service_gen;
        let live_svc = self
            .find_service(service)
            .filter(|s| s.service_gen == expected_gen);
        if live_svc.is_none() {
            return Err(BinderError::DeadObject);
        }
        for &embedded in &parcel.embedded_handles[..parcel.embedded_handle_count] {
            let emb_idx = self.resolve_owned_handle_idx(caller_ctx, embedded)?;
            let emb_svc = self.handles[emb_idx].service;
            let emb_gen = self.handles[emb_idx].service_gen;
            if self
                .find_service(emb_svc)
                .filter(|s| s.service_gen == emb_gen)
                .is_none()
            {
                return Err(BinderError::DeadObject);
            }
        }
        let txn_seq = self.next_txn_seq;
        self.next_txn_seq = self.next_txn_seq.saturating_add(1);
        Ok(BinderTxnReceipt {
            txn_seq,
            service,
            code,
            payload_bytes: parcel.payload_bytes,
            reply_max_bytes: parcel.reply_max_bytes,
        })
    }

    /// Atomically tears down an Android guest context, unregistering its services, notifying
    /// linked death recipients, and freeing every handle owned by `ctx_id`.
    pub fn teardown_context(&mut self, ctx_id: BinderContextId) -> BinderTeardownReport {
        let mut report = BinderTeardownReport::default();
        self.notified_death_len = 0;

        for svc in &mut self.services {
            if svc.active && svc.owner_ctx == ctx_id {
                let dead_service = svc.service;
                let dead_gen = svc.service_gen;
                svc.active = false;
                report.services_unregistered += 1;

                for link in &mut self.death_links {
                    if link.active
                        && link.service == Some(dead_service)
                        && link.service_gen == dead_gen
                    {
                        if link.watcher_ctx != ctx_id
                            && self.notified_death_len < MAX_BINDER_DEATH_RECIPIENTS
                        {
                            self.notified_death_cookies[self.notified_death_len] = link.cookie;
                            self.notified_death_len += 1;
                            report.death_recipients_notified += 1;
                        }
                        link.active = false;
                    }
                }
            }
        }

        for handle in &mut self.handles {
            if handle.active && handle.owner_ctx == ctx_id {
                handle.active = false;
                handle.refcount = 0;
                report.handles_released += 1;
            }
        }

        for link in &mut self.death_links {
            if link.active && link.watcher_ctx == ctx_id {
                link.active = false;
                report.own_death_links_purged += 1;
            }
        }

        for ctx in &mut self.contexts {
            if ctx.active && ctx.id == ctx_id {
                ctx.active = false;
            }
        }

        report
    }

    /// Returns death-recipient cookies notified during the most recent [`Self::teardown_context`].
    pub fn last_notified_death_cookies(&self) -> &[u64] {
        &self.notified_death_cookies[..self.notified_death_len]
    }

    /// Returns the number of currently live Binder handles owned by `ctx_id`.
    pub fn live_handles_for_context(&self, ctx_id: BinderContextId) -> u32 {
        self.handles
            .iter()
            .filter(|h| h.active && h.owner_ctx == ctx_id)
            .count() as u32
    }

    /// Returns the total number of live Binder handles across all contexts.
    pub fn total_live_handles(&self) -> u32 {
        self.handles.iter().filter(|h| h.active).count() as u32
    }

    /// Returns the total number of live registered Binder services.
    pub fn total_live_services(&self) -> u32 {
        self.services.iter().filter(|s| s.active).count() as u32
    }

    /// Returns the total number of active death-recipient registrations.
    pub fn total_death_recipients(&self) -> u32 {
        self.death_links.iter().filter(|d| d.active).count() as u32
    }
}

/// Unique layer identifier within an Android HWC display frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HwcLayerId(pub u32);

/// Zero-copy HWC buffer slot index (`0..MAX_HWC_BUFFER_SLOTS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HwcBufferSlotId(pub u16);

/// Signed display-space rectangle submitted by Android SurfaceFlinger/HWC 2/3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwcRect {
    /// Left display coordinate in pixels (inclusive).
    pub left: i32,
    /// Top display coordinate in pixels (inclusive).
    pub top: i32,
    /// Right display coordinate in pixels (exclusive).
    pub right: i32,
    /// Bottom display coordinate in pixels (exclusive).
    pub bottom: i32,
}

impl HwcRect {
    /// Constructs a signed HWC rectangle.
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }
}

/// Alpha blending mode declared by an Android HWC 2/3 layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum HwcBlendMode {
    /// Opaque replacement (alpha channel ignored).
    #[default]
    None = 0,
    /// Premultiplied SrcOver blending.
    Premultiplied = 1,
    /// Non-premultiplied coverage blending.
    Coverage = 2,
}

/// Geometric orientation transform declared by an Android HWC 2/3 layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum HwcTransform {
    /// No rotation or flip.
    #[default]
    Identity = 0,
    /// Horizontal mirror.
    FlipH = 1,
    /// Vertical mirror.
    FlipV = 2,
    /// 90-degree clockwise rotation.
    Rot90 = 3,
    /// 180-degree rotation.
    Rot180 = 4,
    /// 270-degree clockwise rotation.
    Rot270 = 5,
    /// Horizontal mirror followed by 90-degree rotation.
    FlipHRot90 = 6,
    /// Vertical mirror followed by 90-degree rotation.
    FlipVRot90 = 7,
}

/// HWC 2/3 composition strategy for a layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum HwcCompositionType {
    /// Direct hardware/CranOS quad-compositor scanout layer.
    #[default]
    Device = 0,
    /// Client-composited framebuffer target layer.
    Client = 1,
    /// Solid-color fill layer (no backing buffer slot required).
    SolidColor = 2,
    /// Cursor overlay layer.
    Cursor = 3,
}

/// Zero-copy guest buffer slot tracked by [`HwcDisplayCompositor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwcBufferSlot {
    /// Guest-assigned monotonic buffer handle/ID.
    pub buffer_id: u64,
    /// Backing surface width in pixels.
    pub width: u32,
    /// Backing surface height in pixels.
    pub height: u32,
    /// Row stride in bytes (`>= width * 4`).
    pub stride_bytes: u32,
    /// Whether this buffer carries protected/DRM content requiring redaction from capture.
    pub protected: bool,
}

/// One Android HWC 2/3 display layer submitted for validation and lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwcLayer {
    /// Unique non-zero layer identifier within the frame.
    pub layer_id: HwcLayerId,
    /// Buffer slot index (`ignored` only for [`HwcCompositionType::SolidColor`]).
    pub buffer_slot: HwcBufferSlotId,
    /// Stacking order (lower Z draws first, higher Z draws on top).
    pub z_order: i32,
    /// Destination placement rectangle in display coordinates.
    pub display_frame: HwcRect,
    /// Source crop rectangle inside the backing buffer.
    pub source_crop: PixelRect,
    /// Optional explicit damage rectangle in display coordinates.
    pub damage_rect: Option<PixelRect>,
    /// Blending mode.
    pub blend_mode: HwcBlendMode,
    /// Rotation/flip transform.
    pub transform: HwcTransform,
    /// HWC composition type.
    pub composition: HwcCompositionType,
    /// Plane alpha (`0..=255`).
    pub plane_alpha: u8,
    /// Guest sync acquire fence ID (`0` when already signaled).
    pub acquire_fence: u64,
    /// Protected-content flag (mandatory `true` if backing slot is protected).
    pub protected: bool,
}

/// Validated, CranOS-compositor-ready surface descriptor lowered from an Android [`HwcLayer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CranosHwcSurfaceDesc {
    /// Source Android layer ID.
    pub layer_id: HwcLayerId,
    /// Backing zero-copy buffer slot ID.
    pub buffer_slot: HwcBufferSlotId,
    /// Resolved guest buffer ID (`0` for solid-color layers).
    pub buffer_id: u64,
    /// Validated Z-order.
    pub z_order: i32,
    /// Lowered CranOS GPU textured-quad compositor uniform (`QuadCompositeUniform`).
    pub quad: QuadCompositeUniform,
    /// Clipped display-space damage rectangle.
    pub damage: PixelRect,
    /// Acquire fence waited on before sampling.
    pub acquire_fence: u64,
    /// Monotonic release fence returned to the Android guest.
    pub release_fence: u64,
    /// Blend mode.
    pub blend_mode: HwcBlendMode,
    /// Transform.
    pub transform: HwcTransform,
    /// Plane alpha (`0..=255`).
    pub plane_alpha: u8,
    /// Whether this layer is fully opaque (`blend_mode == None && plane_alpha == 255`).
    pub opaque: bool,
    /// Preserved protected-content flag (blocks host readback / unredacted backdrop sampling).
    pub protected: bool,
}

/// Summary of a validated HWC frame lowered into CranOS compositor descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwcPresentPlan {
    /// Monotonic HWC present sequence number.
    pub frame_seq: u64,
    /// Number of lowered surface descriptors written to the output buffer.
    pub layer_count: usize,
    /// `true` if at least one visible layer in this frame is protected/DRM.
    pub any_protected: bool,
    /// Union of clipped display-space damage across all layers in this frame.
    pub damage_union: PixelRect,
}

/// Fail-closed validation error returned by [`HwcDisplayCompositor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwcError {
    /// Display dimensions were zero or exceeded the 8K ceiling.
    InvalidDisplayDimensions,
    /// Buffer slot index out of range (`>= MAX_HWC_BUFFER_SLOTS`).
    SlotOutOfRange,
    /// Buffer dimensions/stride invalid or overflowing.
    InvalidBufferSpec,
    /// Layer referenced an unregistered buffer slot.
    UnknownBufferSlot,
    /// Frame submitted zero layers or exceeded `MAX_HWC_LAYERS`.
    InvalidLayerCount,
    /// Two layers shared the same `layer_id`, or `layer_id == 0`.
    DuplicateOrZeroLayerId,
    /// Display frame or damage rect was inverted, zero-area, or overflowed coordinate bounds.
    InvalidGeometry,
    /// Layer display frame lay completely outside the active display bounds.
    OutOfDisplayBounds,
    /// Layer source crop was empty or exceeded the backing buffer slot dimensions.
    SourceCropOutOfBounds,
    /// Layer attempted to clear the `protected` flag on a protected backing buffer slot.
    ProtectedFlagMismatch,
}

#[derive(Clone, Copy, Default)]
struct TrackedBufferSlot {
    active: bool,
    spec: HwcBufferSlot,
}

/// Clean-room Android HWC 2/3 display compositor shim validating layer geometry, Z-order,
/// sync fences, damage rects, and protected-surface propagation into CranOS compositor quads.
pub struct HwcDisplayCompositor {
    display_w: u32,
    display_h: u32,
    slots: [TrackedBufferSlot; MAX_HWC_BUFFER_SLOTS],
    frame_seq: u64,
    next_release_fence: u64,
}

impl HwcDisplayCompositor {
    /// Creates a new HWC display compositor bound to a validated display extent.
    pub fn new(display_w: u32, display_h: u32) -> Result<Self, HwcError> {
        if display_w == 0
            || display_h == 0
            || display_w > MAX_HWC_DISPLAY_W
            || display_h > MAX_HWC_DISPLAY_H
        {
            return Err(HwcError::InvalidDisplayDimensions);
        }
        Ok(Self {
            display_w,
            display_h,
            slots: [TrackedBufferSlot::default(); MAX_HWC_BUFFER_SLOTS],
            frame_seq: 0,
            next_release_fence: 1,
        })
    }

    /// Registers or updates a zero-copy guest buffer slot.
    pub fn register_buffer_slot(
        &mut self,
        slot_id: HwcBufferSlotId,
        spec: HwcBufferSlot,
    ) -> Result<(), HwcError> {
        let idx = slot_id.0 as usize;
        if idx >= MAX_HWC_BUFFER_SLOTS {
            return Err(HwcError::SlotOutOfRange);
        }
        let min_stride = spec
            .width
            .checked_mul(4)
            .ok_or(HwcError::InvalidBufferSpec)?;
        if spec.buffer_id == 0
            || spec.width == 0
            || spec.height == 0
            || spec.width > MAX_HWC_DISPLAY_W
            || spec.height > MAX_HWC_DISPLAY_H
            || spec.stride_bytes < min_stride
        {
            return Err(HwcError::InvalidBufferSpec);
        }
        self.slots[idx] = TrackedBufferSlot { active: true, spec };
        Ok(())
    }

    /// Unregisters a single zero-copy guest buffer slot.
    pub fn unregister_buffer_slot(&mut self, slot_id: HwcBufferSlotId) -> Result<(), HwcError> {
        let idx = slot_id.0 as usize;
        if idx >= MAX_HWC_BUFFER_SLOTS {
            return Err(HwcError::SlotOutOfRange);
        }
        self.slots[idx].active = false;
        Ok(())
    }

    /// Releases every tracked zero-copy buffer slot on guest teardown.
    pub fn release_guest_slots(&mut self) -> u32 {
        let mut released = 0u32;
        for slot in &mut self.slots {
            if slot.active {
                slot.active = false;
                released += 1;
            }
        }
        released
    }

    /// Returns the number of currently active tracked buffer slots.
    pub fn active_buffer_slots(&self) -> u32 {
        self.slots.iter().filter(|s| s.active).count() as u32
    }

    /// Validates `layers`, sorts them bottom-to-top by `(z_order, layer_id)`, and lowers them
    /// into CranOS [`CranosHwcSurfaceDesc`] entries inside `out` with zero heap allocations.
    pub fn present_frame(
        &mut self,
        layers: &[HwcLayer],
        out: &mut [CranosHwcSurfaceDesc; MAX_HWC_LAYERS],
    ) -> Result<HwcPresentPlan, HwcError> {
        if layers.is_empty() || layers.len() > MAX_HWC_LAYERS {
            return Err(HwcError::InvalidLayerCount);
        }

        let mut any_protected = false;
        let mut damage_union = PixelRect::default();

        for (i, layer) in layers.iter().enumerate() {
            if layer.layer_id.0 == 0 {
                return Err(HwcError::DuplicateOrZeroLayerId);
            }
            for prev in &layers[..i] {
                if prev.layer_id == layer.layer_id {
                    return Err(HwcError::DuplicateOrZeroLayerId);
                }
            }

            let df = layer.display_frame;
            if df.left >= df.right
                || df.top >= df.bottom
                || df.left < -MAX_HWC_COORD_ABS
                || df.top < -MAX_HWC_COORD_ABS
                || df.right > MAX_HWC_COORD_ABS
                || df.bottom > MAX_HWC_COORD_ABS
            {
                return Err(HwcError::InvalidGeometry);
            }
            let Some(clipped) = PixelRect::clip_signed(
                df.left,
                df.top,
                df.right,
                df.bottom,
                self.display_w,
                self.display_h,
            ) else {
                return Err(HwcError::OutOfDisplayBounds);
            };

            let (buffer_id, src_crop, protected) =
                if layer.composition == HwcCompositionType::SolidColor {
                    (0u64, PixelRect::default(), layer.protected)
                } else {
                    let slot_idx = layer.buffer_slot.0 as usize;
                    if slot_idx >= MAX_HWC_BUFFER_SLOTS || !self.slots[slot_idx].active {
                        return Err(HwcError::UnknownBufferSlot);
                    }
                    let slot = self.slots[slot_idx].spec;
                    if slot.protected && !layer.protected {
                        return Err(HwcError::ProtectedFlagMismatch);
                    }
                    let crop = layer.source_crop;
                    let Some(crop_r) = crop.x.checked_add(crop.width) else {
                        return Err(HwcError::SourceCropOutOfBounds);
                    };
                    let Some(crop_b) = crop.y.checked_add(crop.height) else {
                        return Err(HwcError::SourceCropOutOfBounds);
                    };
                    if crop.is_empty() || crop_r > slot.width || crop_b > slot.height {
                        return Err(HwcError::SourceCropOutOfBounds);
                    }
                    (slot.buffer_id, crop, layer.protected || slot.protected)
                };

            let damage = if let Some(dmg) = layer.damage_rect {
                let Some(dmg_r) = dmg.x.checked_add(dmg.width) else {
                    return Err(HwcError::InvalidGeometry);
                };
                let Some(dmg_b) = dmg.y.checked_add(dmg.height) else {
                    return Err(HwcError::InvalidGeometry);
                };
                if dmg.is_empty() || dmg_r > self.display_w || dmg_b > self.display_h {
                    return Err(HwcError::InvalidGeometry);
                }
                dmg
            } else {
                clipped
            };

            if protected {
                any_protected = true;
            }
            damage_union = damage_union.union(damage);

            let release_fence = self.next_release_fence;
            self.next_release_fence = self.next_release_fence.saturating_add(1);

            out[i] = CranosHwcSurfaceDesc {
                layer_id: layer.layer_id,
                buffer_slot: layer.buffer_slot,
                buffer_id,
                z_order: layer.z_order,
                quad: QuadCompositeUniform {
                    dst_x: clipped.x as i32,
                    dst_y: clipped.y as i32,
                    dst_w: clipped.width,
                    dst_h: clipped.height,
                    src_x: src_crop.x,
                    src_y: src_crop.y,
                    src_w: src_crop.width,
                    src_h: src_crop.height,
                },
                damage,
                acquire_fence: layer.acquire_fence,
                release_fence,
                blend_mode: layer.blend_mode,
                transform: layer.transform,
                plane_alpha: layer.plane_alpha,
                opaque: layer.blend_mode == HwcBlendMode::None && layer.plane_alpha == 255,
                protected,
            };
        }

        // Stable bottom-to-top insertion sort by (z_order, layer_id).
        let count = layers.len();
        for i in 1..count {
            let mut j = i;
            while j > 0 {
                let a = out[j - 1];
                let b = out[j];
                if (a.z_order, a.layer_id.0) > (b.z_order, b.layer_id.0) {
                    out.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }

        self.frame_seq = self.frame_seq.saturating_add(1);
        Ok(HwcPresentPlan {
            frame_seq: self.frame_seq,
            layer_count: count,
            any_protected,
            damage_union,
        })
    }
}

/// ARM guest ABI supported inside the isolated legacy Android Ring-3 VMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmGuestAbi {
    /// 64-bit ARM (`arm64-v8a`, `ELFCLASS64`, `EM_AARCH64 = 183`).
    Arm64V8a,
    /// 32-bit ARM (`armeabi-v7a`, `ELFCLASS32`, `EM_ARM = 40`).
    ArmeabiV7a,
}

impl ArmGuestAbi {
    /// Android NDK ABI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64V8a => "arm64-v8a",
            Self::ArmeabiV7a => "armeabi-v7a",
        }
    }
}

/// Page-size compatibility policy for translating ARM ELF load segments on 4 KiB x86-64 hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmPageCompatMode {
    /// Accepts only 4 KiB aligned ARM segments (`p_align <= 4096`).
    Native4KiB,
    /// Accepts both 4 KiB and Android 15+ 16 KiB aligned ARM segments on 4 KiB EPT/NPT hosts.
    Compat16KiB,
}

impl ArmPageCompatMode {
    /// Stable string label for JSON reporting.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native4KiB => "4k",
            Self::Compat16KiB => "16k_compat",
        }
    }
}

/// Guest-side Android native-bridge implementation bound inside the isolated Ring-3 guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBridgeKind {
    /// Open-source `libndk_translation` native bridge inside the Android guest.
    LibNdkTranslation,
    /// Houdini-compatible native bridge inside the Android guest.
    HoudiniCompat,
}

impl NativeBridgeKind {
    /// Android `ro.dalvik.vm.native.bridge` property value inside the guest.
    pub const fn dalvik_property(self) -> &'static str {
        match self {
            Self::LibNdkTranslation => "libndk_translation.so",
            Self::HoudiniCompat => "libhoudini.so",
        }
    }

    /// Guest-private `binfmt_misc` interpreter path for the given ARM ABI.
    pub const fn binfmt_interpreter(self, abi: ArmGuestAbi) -> &'static str {
        match (self, abi) {
            (Self::LibNdkTranslation, ArmGuestAbi::Arm64V8a) => {
                "/system/bin/ndk_translation_program_runner_binfmt_misc_arm64"
            }
            (Self::LibNdkTranslation, ArmGuestAbi::ArmeabiV7a) => {
                "/system/bin/ndk_translation_program_runner_binfmt_misc"
            }
            (Self::HoudiniCompat, ArmGuestAbi::Arm64V8a) => "/system/bin/houdini64",
            (Self::HoudiniCompat, ArmGuestAbi::ArmeabiV7a) => "/system/bin/houdini",
        }
    }
}

/// Ring-3 guest ARM-to-x86-64 binary translation policy and ELF admission validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmTranslationProfile {
    /// Guest-private native bridge implementation (`libndk_translation` or `houdini`).
    pub bridge: NativeBridgeKind,
    /// Whether `arm64-v8a` (`EM_AARCH64`) binaries are permitted.
    pub allow_arm64: bool,
    /// Whether `armeabi-v7a` (`EM_ARM`) binaries are permitted.
    pub allow_armv7: bool,
    /// Page-alignment compatibility policy (`4 KiB` vs `16 KiB` compat).
    pub page_compat: ArmPageCompatMode,
    /// Hard guest translation-cache memory ceiling in MiB (`1..=MAX_TRANSLATION_CACHE_MIB`).
    pub translation_cache_mib: u32,
    /// Enforces dual-mapped W^X on guest translation caches (must remain `true`).
    pub enforce_guest_wx: bool,
    /// Forbids relaxing any host Ring-0 memory/EPT/NPT protection (must remain `true`).
    pub forbid_ring0_relaxation: bool,
    /// Restricts `binfmt_misc` registration strictly to the guest namespace (must remain `true`).
    pub binfmt_misc_guest_only: bool,
}

/// Validated ARM ELF summary produced by [`ArmTranslationProfile::validate_arm_elf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedArmElf {
    /// Validated ARM ABI (`arm64-v8a` or `armeabi-v7a`).
    pub abi: ArmGuestAbi,
    /// ELF object type (`ET_EXEC` or `ET_DYN`).
    pub elf_type: u16,
    /// Entry-point virtual address (`0` for pure `.so` libraries without an entry).
    pub entry: u64,
    /// Number of program headers validated.
    pub phnum: u16,
    /// Number of `PT_LOAD` segments validated.
    pub load_segments: u16,
    /// Largest `p_align` observed across `PT_LOAD` segments.
    pub max_p_align: u64,
    /// `true` when at least one `PT_LOAD` segment requests `>= 16 KiB` alignment.
    pub requires_16k_compat: bool,
    /// Guest `ro.dalvik.vm.native.bridge` value selected for this binary.
    pub bridge_property: &'static str,
    /// Guest `binfmt_misc` interpreter path selected for this binary.
    pub binfmt_interpreter: &'static str,
}

/// Fail-closed validation error returned by [`ArmTranslationProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmTranslationError {
    /// Policy attempted to relax guest W^X, Ring-0 isolation, or guest-only `binfmt_misc`.
    PolicyRelaxationDenied,
    /// Configured translation cache size was zero or exceeded `MAX_TRANSLATION_CACHE_MIB`.
    TranslationCacheQuotaExceeded,
    /// Input buffer was shorter than a valid ELF32/ELF64 header.
    TruncatedHeader,
    /// Missing `\x7fELF` identification magic.
    BadMagic,
    /// Non-little-endian ELF binary rejected.
    NonLittleEndian,
    /// ELF machine field was neither `EM_ARM` nor `EM_AARCH64`.
    UnsupportedMachine(u16),
    /// `EI_CLASS` did not match `e_machine` (`ELFCLASS64 <-> EM_AARCH64`, `ELFCLASS32 <-> EM_ARM`).
    AbiClassMismatch,
    /// ELF type was neither `ET_EXEC` nor `ET_DYN`.
    UnsupportedElfType(u16),
    /// Detected ARM ABI is disabled in the active policy.
    AbiDisabledByPolicy,
    /// Program header table was missing, malformed, overflowing, or out of bounds.
    InvalidProgramHeaders,
    /// A `PT_LOAD` segment was simultaneously writable and executable, or `PT_GNU_STACK` was executable.
    WxSegmentViolation,
    /// A `PT_LOAD` segment alignment was invalid or exceeded active page-compat policy.
    AlignmentViolation,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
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

impl ArmTranslationProfile {
    /// Canonical fail-closed ARM translation profile for the legacy Android Ring-3 VMM.
    pub const fn default_android_legacy() -> Self {
        Self {
            bridge: NativeBridgeKind::LibNdkTranslation,
            allow_arm64: true,
            allow_armv7: true,
            page_compat: ArmPageCompatMode::Compat16KiB,
            translation_cache_mib: DEFAULT_TRANSLATION_CACHE_MIB,
            enforce_guest_wx: true,
            forbid_ring0_relaxation: true,
            binfmt_misc_guest_only: true,
        }
    }

    /// Validates that the translation policy preserves strict Ring-3 W^X and isolation invariants.
    pub const fn validate_policy(&self) -> Result<(), ArmTranslationError> {
        if !self.enforce_guest_wx || !self.forbid_ring0_relaxation || !self.binfmt_misc_guest_only {
            return Err(ArmTranslationError::PolicyRelaxationDenied);
        }
        if self.translation_cache_mib == 0 || self.translation_cache_mib > MAX_TRANSLATION_CACHE_MIB
        {
            return Err(ArmTranslationError::TranslationCacheQuotaExceeded);
        }
        Ok(())
    }

    /// Zero-copy validates an `arm64-v8a` or `armeabi-v7a` ELF executable or `.so` library against
    /// this policy before handing it to the guest-side native bridge.
    pub fn validate_arm_elf(&self, elf: &[u8]) -> Result<ValidatedArmElf, ArmTranslationError> {
        self.validate_policy()?;
        if elf.len() < 52 {
            return Err(ArmTranslationError::TruncatedHeader);
        }
        if elf[0..4] != ELF_MAGIC {
            return Err(ArmTranslationError::BadMagic);
        }
        let ei_class = elf[4];
        let ei_data = elf[5];
        let ei_version = elf[6];
        if ei_data != ELFDATA2LSB || ei_version != 1 {
            return Err(ArmTranslationError::NonLittleEndian);
        }

        let elf_type = read_u16_le(elf, 16);
        let machine = read_u16_le(elf, 18);
        if elf_type != ET_EXEC && elf_type != ET_DYN {
            return Err(ArmTranslationError::UnsupportedElfType(elf_type));
        }

        let abi = match machine {
            EM_AARCH64 => {
                if ei_class != ELFCLASS64 {
                    return Err(ArmTranslationError::AbiClassMismatch);
                }
                if !self.allow_arm64 {
                    return Err(ArmTranslationError::AbiDisabledByPolicy);
                }
                if elf.len() < 64 {
                    return Err(ArmTranslationError::TruncatedHeader);
                }
                ArmGuestAbi::Arm64V8a
            }
            EM_ARM => {
                if ei_class != ELFCLASS32 {
                    return Err(ArmTranslationError::AbiClassMismatch);
                }
                if !self.allow_armv7 {
                    return Err(ArmTranslationError::AbiDisabledByPolicy);
                }
                ArmGuestAbi::ArmeabiV7a
            }
            other => return Err(ArmTranslationError::UnsupportedMachine(other)),
        };

        let (entry, phoff, phentsize, phnum, expected_phentsize) = match abi {
            ArmGuestAbi::Arm64V8a => (
                read_u64_le(elf, 24),
                read_u64_le(elf, 32),
                read_u16_le(elf, 54),
                read_u16_le(elf, 56),
                56u16,
            ),
            ArmGuestAbi::ArmeabiV7a => (
                u64::from(read_u32_le(elf, 24)),
                u64::from(read_u32_le(elf, 28)),
                read_u16_le(elf, 42),
                read_u16_le(elf, 44),
                32u16,
            ),
        };

        if phnum == 0 || phnum > MAX_ARM_ELF_PHNUM || phentsize != expected_phentsize {
            return Err(ArmTranslationError::InvalidProgramHeaders);
        }
        let table_bytes = u64::from(phentsize)
            .checked_mul(u64::from(phnum))
            .ok_or(ArmTranslationError::InvalidProgramHeaders)?;
        let table_end = phoff
            .checked_add(table_bytes)
            .ok_or(ArmTranslationError::InvalidProgramHeaders)?;
        if table_end > elf.len() as u64 {
            return Err(ArmTranslationError::InvalidProgramHeaders);
        }

        let mut load_segments = 0u16;
        let mut max_p_align = 0u64;
        let mut requires_16k_compat = false;
        let base = phoff as usize;
        let stride = phentsize as usize;

        for idx in 0..(phnum as usize) {
            let off = base + idx * stride;
            let (p_type, p_flags, p_filesz, p_memsz, p_align) = match abi {
                ArmGuestAbi::Arm64V8a => (
                    read_u32_le(elf, off),
                    read_u32_le(elf, off + 4),
                    read_u64_le(elf, off + 32),
                    read_u64_le(elf, off + 40),
                    read_u64_le(elf, off + 48),
                ),
                ArmGuestAbi::ArmeabiV7a => (
                    read_u32_le(elf, off),
                    read_u32_le(elf, off + 24),
                    u64::from(read_u32_le(elf, off + 16)),
                    u64::from(read_u32_le(elf, off + 20)),
                    u64::from(read_u32_le(elf, off + 28)),
                ),
            };

            if p_type == PT_LOAD {
                if p_filesz > p_memsz {
                    return Err(ArmTranslationError::InvalidProgramHeaders);
                }
                if (p_flags & PF_W) != 0 && (p_flags & PF_X) != 0 {
                    return Err(ArmTranslationError::WxSegmentViolation);
                }
                if p_align != 0
                    && (!p_align.is_power_of_two()
                        || !(4096..=MAX_ARM_ELF_ALIGN).contains(&p_align))
                {
                    return Err(ArmTranslationError::AlignmentViolation);
                }
                if p_align >= 16_384 {
                    if self.page_compat == ArmPageCompatMode::Native4KiB {
                        return Err(ArmTranslationError::AlignmentViolation);
                    }
                    requires_16k_compat = true;
                }
                if p_align > max_p_align {
                    max_p_align = p_align;
                }
                load_segments += 1;
            } else if p_type == PT_GNU_STACK && (p_flags & PF_X) != 0 {
                return Err(ArmTranslationError::WxSegmentViolation);
            }
        }

        if load_segments == 0 {
            return Err(ArmTranslationError::InvalidProgramHeaders);
        }

        Ok(ValidatedArmElf {
            abi,
            elf_type,
            entry,
            phnum,
            load_segments,
            max_p_align,
            requires_16k_compat,
            bridge_property: self.bridge.dalvik_property(),
            binfmt_interpreter: self.bridge.binfmt_interpreter(abi),
        })
    }
}

/// Deterministic verification report returned by [`run_vmm_guest_profiles_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmmGuestProfilesSelftestReport {
    /// Binder register/lookup/transact/release lifecycle succeeded.
    pub binder_ops_ok: bool,
    /// Oversized Binder parcel (`MAX_BINDER_PARCEL_BYTES + 1`) was rejected fail-closed.
    pub binder_overflow_denied: bool,
    /// Cross-context handle forgery was rejected fail-closed.
    pub binder_cross_context_denied: bool,
    /// Unprivileged service lookup without capability bit was rejected fail-closed.
    pub binder_cap_denied: bool,
    /// Number of death-recipient notifications delivered on abrupt service owner teardown.
    pub binder_death_notified: u32,
    /// Leaked Binder handles remaining after full teardown (must be `0`).
    pub binder_leaked_handles: u32,
    /// Number of Android HWC layers lowered in the multi-layer composition test.
    pub hwc_layers_composited: u32,
    /// Bottom-to-top Z-order sort and coordinate lowering verified.
    pub hwc_z_order_verified: bool,
    /// Protected-layer flag preservation and protected-slot downgrade rejection verified.
    pub hwc_protected_preserved: bool,
    /// Inverted/out-of-bounds HWC geometry rejected fail-closed.
    pub hwc_invalid_geometry_denied: bool,
    /// Leaked HWC buffer slots remaining after teardown (must be `0`).
    pub hwc_leaked_slots: u32,
    /// Valid `arm64-v8a` (16 KiB `p_align`) ELF admitted cleanly.
    pub arm64_elf_admitted: bool,
    /// Valid `armeabi-v7a` ELF admitted cleanly.
    pub armv7_elf_admitted: bool,
    /// `W+X` ARM `PT_LOAD` and executable `PT_GNU_STACK` rejected fail-closed.
    pub arm_wx_denied: bool,
    /// Non-ARM (`EM_X86_64`) ELF rejected fail-closed.
    pub arm_bad_machine_denied: bool,
    /// Relaxed translation policy (`enforce_guest_wx = false`) rejected fail-closed.
    pub arm_policy_relaxation_denied: bool,
    /// Unified Windows x86-64 OVMF + ACPI/APIC/PCI + `win_agent_proto` descriptor verified.
    pub windows_profile_parity_ok: bool,
    /// Live OVMF/ACPI/APIC/PCI implementation active (historical `svm.rs:100` superseded).
    pub windows_ovmf_acpi_apic_pci_live: bool,
    /// Local VM launch for `macos` rejected with `LocalExecutionDenied::RemoteOnly`.
    pub macos_local_launch_denied: bool,
    /// Local VM launch for `ios` rejected with `LocalExecutionDenied::RemoteOnly`.
    pub ios_local_launch_denied: bool,
    /// Overall deterministic pass flag.
    pub passed: bool,
}

fn build_synthetic_elf64(
    machine: u16,
    p_flags: u32,
    p_align: u64,
    exec_stack: bool,
) -> [u8; 64 + 56 * 2] {
    let mut buf = [0u8; 64 + 56 * 2];
    buf[0..4].copy_from_slice(&ELF_MAGIC);
    buf[4] = ELFCLASS64;
    buf[5] = ELFDATA2LSB;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[24..32].copy_from_slice(&0x1000u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());

    // PHDR 0: PT_LOAD
    let p0 = 64;
    buf[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    buf[p0 + 4..p0 + 8].copy_from_slice(&p_flags.to_le_bytes());
    buf[p0 + 32..p0 + 40].copy_from_slice(&4096u64.to_le_bytes());
    buf[p0 + 40..p0 + 48].copy_from_slice(&8192u64.to_le_bytes());
    buf[p0 + 48..p0 + 56].copy_from_slice(&p_align.to_le_bytes());

    // PHDR 1: PT_GNU_STACK
    let p1 = 64 + 56;
    let stack_flags = if exec_stack { PF_W | PF_X } else { PF_W };
    buf[p1..p1 + 4].copy_from_slice(&PT_GNU_STACK.to_le_bytes());
    buf[p1 + 4..p1 + 8].copy_from_slice(&stack_flags.to_le_bytes());
    buf
}

fn build_synthetic_elf32(machine: u16, p_flags: u32, p_align: u32) -> [u8; 52 + 32] {
    let mut buf = [0u8; 52 + 32];
    buf[0..4].copy_from_slice(&ELF_MAGIC);
    buf[4] = ELFCLASS32;
    buf[5] = ELFDATA2LSB;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[24..28].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[28..32].copy_from_slice(&52u32.to_le_bytes());
    buf[42..44].copy_from_slice(&32u16.to_le_bytes());
    buf[44..46].copy_from_slice(&1u16.to_le_bytes());

    let p0 = 52;
    buf[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    buf[p0 + 16..p0 + 20].copy_from_slice(&4096u32.to_le_bytes());
    buf[p0 + 20..p0 + 24].copy_from_slice(&4096u32.to_le_bytes());
    buf[p0 + 24..p0 + 28].copy_from_slice(&p_flags.to_le_bytes());
    buf[p0 + 28..p0 + 32].copy_from_slice(&p_align.to_le_bytes());
    buf
}

/// Runs the deterministic in-kernel/host self-test exercising Android Binder IPC mediation,
/// HWC 2/3 multi-layer composition, ARM-to-x86-64 ELF validation, Windows x86-64 OVMF profile
/// parity, and macOS/iOS remote-only fail-closed enforcement.
pub fn run_vmm_guest_profiles_selftest() -> VmmGuestProfilesSelftestReport {
    let mut rep = VmmGuestProfilesSelftestReport::default();

    // 1. Binder IPC mediation: register, lookup, transact, overflow, isolation, teardown.
    let mut broker = BinderIpcBroker::new();
    let ctx_sf = BinderContextId(1);
    let ctx_app = BinderContextId(2);
    let ctx_restricted = BinderContextId(3);
    let open_ok = broker
        .open_context(ctx_sf, BinderCapabilityMask::ALL)
        .is_ok()
        && broker
            .open_context(
                ctx_app,
                BinderCapabilityMask::SURFACE_FLINGER.union(BinderCapabilityMask::INPUT_FLINGER),
            )
            .is_ok()
        && broker
            .open_context(ctx_restricted, BinderCapabilityMask::INPUT_FLINGER)
            .is_ok();
    let reg_ok = broker
        .register_service(ctx_sf, BinderServiceId::SurfaceFlinger)
        .is_ok();
    let handle = broker.lookup_service(ctx_app, BinderServiceId::SurfaceFlinger);
    rep.binder_cap_denied = matches!(
        broker.lookup_service(ctx_restricted, BinderServiceId::SurfaceFlinger),
        Err(BinderError::CapabilityDenied)
    );
    if let Ok(h) = handle {
        let tx_ok = broker
            .transact(
                ctx_app,
                h,
                BinderTxnCode(1),
                &BinderParcelMeta::plain(1024, 256),
            )
            .is_ok();
        rep.binder_overflow_denied = matches!(
            broker.transact(
                ctx_app,
                h,
                BinderTxnCode(2),
                &BinderParcelMeta::plain(MAX_BINDER_PARCEL_BYTES + 1, 64),
            ),
            Err(BinderError::ParcelTooLarge)
        );
        rep.binder_cross_context_denied = matches!(
            broker.transact(
                ctx_restricted,
                h,
                BinderTxnCode(3),
                &BinderParcelMeta::plain(64, 64),
            ),
            Err(BinderError::CrossContextHandleDenied)
        );
        let link_ok = broker.link_to_death(ctx_app, h, 0xDEAD_C0DE_0001).is_ok();
        let td_sf = broker.teardown_context(ctx_sf);
        rep.binder_death_notified = td_sf.death_recipients_notified;
        let dead_after = matches!(
            broker.transact(
                ctx_app,
                h,
                BinderTxnCode(4),
                &BinderParcelMeta::plain(64, 64),
            ),
            Err(BinderError::DeadObject)
        );
        let _ = broker.teardown_context(ctx_app);
        let _ = broker.teardown_context(ctx_restricted);
        rep.binder_leaked_handles = broker.total_live_handles();
        rep.binder_ops_ok = open_ok
            && reg_ok
            && tx_ok
            && link_ok
            && dead_after
            && broker.total_live_services() == 0
            && broker.total_death_recipients() == 0;
    }

    // 2. HWC 2/3 display layer validation, Z-order sorting, protected flag, and geometry denial.
    if let Ok(mut hwc) = HwcDisplayCompositor::new(1920, 1080) {
        let s0 = hwc.register_buffer_slot(
            HwcBufferSlotId(0),
            HwcBufferSlot {
                buffer_id: 101,
                width: 1920,
                height: 1080,
                stride_bytes: 1920 * 4,
                protected: false,
            },
        );
        let s1 = hwc.register_buffer_slot(
            HwcBufferSlotId(1),
            HwcBufferSlot {
                buffer_id: 202,
                width: 1280,
                height: 720,
                stride_bytes: 1280 * 4,
                protected: true,
            },
        );
        if s0.is_ok() && s1.is_ok() {
            let layers = [
                HwcLayer {
                    layer_id: HwcLayerId(20),
                    buffer_slot: HwcBufferSlotId(1),
                    z_order: 10,
                    display_frame: HwcRect::new(100, 100, 1380, 820),
                    source_crop: PixelRect::new(0, 0, 1280, 720),
                    damage_rect: Some(PixelRect::new(100, 100, 640, 360)),
                    blend_mode: HwcBlendMode::Premultiplied,
                    transform: HwcTransform::Identity,
                    composition: HwcCompositionType::Device,
                    plane_alpha: 255,
                    acquire_fence: 7,
                    protected: true,
                },
                HwcLayer {
                    layer_id: HwcLayerId(10),
                    buffer_slot: HwcBufferSlotId(0),
                    z_order: 1,
                    display_frame: HwcRect::new(0, 0, 1920, 1080),
                    source_crop: PixelRect::new(0, 0, 1920, 1080),
                    damage_rect: None,
                    blend_mode: HwcBlendMode::None,
                    transform: HwcTransform::Identity,
                    composition: HwcCompositionType::Device,
                    plane_alpha: 255,
                    acquire_fence: 5,
                    protected: false,
                },
            ];
            let mut lowered = [CranosHwcSurfaceDesc::default(); MAX_HWC_LAYERS];
            if let Ok(plan) = hwc.present_frame(&layers, &mut lowered) {
                rep.hwc_layers_composited = plan.layer_count as u32;
                rep.hwc_z_order_verified = plan.layer_count == 2
                    && lowered[0].layer_id == HwcLayerId(10)
                    && lowered[1].layer_id == HwcLayerId(20)
                    && lowered[0].z_order < lowered[1].z_order
                    && lowered[1].quad.dst_w == 1280
                    && lowered[1].quad.dst_h == 720;
                // Attempt protected downgrade on protected slot 1 -> must fail closed.
                let mut downgrade = layers[0];
                downgrade.protected = false;
                let downgrade_denied = matches!(
                    hwc.present_frame(&[downgrade], &mut lowered),
                    Err(HwcError::ProtectedFlagMismatch)
                );
                rep.hwc_protected_preserved = plan.any_protected
                    && !lowered[0].protected
                    && lowered[1].protected
                    && downgrade_denied;
            }
            // Inverted rect must fail closed.
            let bad_layer = HwcLayer {
                layer_id: HwcLayerId(30),
                buffer_slot: HwcBufferSlotId(0),
                z_order: 0,
                display_frame: HwcRect::new(500, 100, 400, 200),
                source_crop: PixelRect::new(0, 0, 100, 100),
                damage_rect: None,
                blend_mode: HwcBlendMode::None,
                transform: HwcTransform::Identity,
                composition: HwcCompositionType::Device,
                plane_alpha: 255,
                acquire_fence: 0,
                protected: false,
            };
            let mut lowered = [CranosHwcSurfaceDesc::default(); MAX_HWC_LAYERS];
            rep.hwc_invalid_geometry_denied = matches!(
                hwc.present_frame(&[bad_layer], &mut lowered),
                Err(HwcError::InvalidGeometry)
            );
            let _ = hwc.release_guest_slots();
            rep.hwc_leaked_slots = hwc.active_buffer_slots();
        }
    }

    // 3. ARM-to-x86-64 ELF validation + W^X / machine / policy enforcement.
    let arm_policy = ArmTranslationProfile::default_android_legacy();
    let arm64_ok = build_synthetic_elf64(EM_AARCH64, PF_X, 16_384, false);
    let armv7_ok = build_synthetic_elf32(EM_ARM, PF_X, 4096);
    let arm64_wx = build_synthetic_elf64(EM_AARCH64, PF_W | PF_X, 4096, false);
    let arm64_exec_stack = build_synthetic_elf64(EM_AARCH64, PF_X, 4096, true);
    let x86_elf = build_synthetic_elf64(62, PF_X, 4096, false);

    rep.arm64_elf_admitted = matches!(
        arm_policy.validate_arm_elf(&arm64_ok),
        Ok(v) if v.abi == ArmGuestAbi::Arm64V8a && v.requires_16k_compat
    );
    rep.armv7_elf_admitted = matches!(
        arm_policy.validate_arm_elf(&armv7_ok),
        Ok(v) if v.abi == ArmGuestAbi::ArmeabiV7a && !v.requires_16k_compat
    );
    rep.arm_wx_denied = matches!(
        arm_policy.validate_arm_elf(&arm64_wx),
        Err(ArmTranslationError::WxSegmentViolation)
    ) && matches!(
        arm_policy.validate_arm_elf(&arm64_exec_stack),
        Err(ArmTranslationError::WxSegmentViolation)
    );
    rep.arm_bad_machine_denied = matches!(
        arm_policy.validate_arm_elf(&x86_elf),
        Err(ArmTranslationError::UnsupportedMachine(62))
    );
    let mut relaxed = arm_policy;
    relaxed.enforce_guest_wx = false;
    rep.arm_policy_relaxation_denied = matches!(
        relaxed.validate_arm_elf(&arm64_ok),
        Err(ArmTranslationError::PolicyRelaxationDenied)
    );

    // 4. Unified Windows x86-64 OVMF + ACPI/APIC/PCI + single-window agent parity.
    let win_plan =
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::WindowsX86_64, true, true);
    let win_no_ovmf =
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::WindowsX86_64, true, false);
    if let Ok(plan) = win_plan
        && let Some(win) = plan.windows
    {
        rep.windows_ovmf_acpi_apic_pci_live = win.ovmf_acpi_apic_pci_live;
        rep.windows_profile_parity_ok = win.ovmf_acpi_apic_pci_live
            && win.acpi_ecam_base == ACPI_ECAM_BASE
            && win.acpi_sci_irq == ACPI_SCI_IRQ
            && win.agent_proto_version == AGENT_PROTO_VERSION
            && win.agent_tcp_port == WIN_AGENT_TCP_PORT
            && !win.host_file_grants_enabled
            && matches!(win_no_ovmf, Err(LocalExecutionDenied::MissingFirmware));
    }

    // 5. macOS & iOS remain strictly remote-only (local launch denied fail-closed).
    rep.macos_local_launch_denied = matches!(
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::RemoteMacOs, true, true),
        Err(LocalExecutionDenied::RemoteOnly {
            profile: GuestOsProfile::RemoteMacOs,
            recommended_transport: REMOTE_APPLE_TRANSPORT,
        })
    );
    rep.ios_local_launch_denied = matches!(
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::RemoteIos, true, true),
        Err(LocalExecutionDenied::RemoteOnly {
            profile: GuestOsProfile::RemoteIos,
            recommended_transport: REMOTE_APPLE_TRANSPORT,
        })
    );

    rep.passed = rep.binder_ops_ok
        && rep.binder_overflow_denied
        && rep.binder_cross_context_denied
        && rep.binder_cap_denied
        && rep.binder_death_notified == 1
        && rep.binder_leaked_handles == 0
        && rep.hwc_layers_composited == 2
        && rep.hwc_z_order_verified
        && rep.hwc_protected_preserved
        && rep.hwc_invalid_geometry_denied
        && rep.hwc_leaked_slots == 0
        && rep.arm64_elf_admitted
        && rep.armv7_elf_admitted
        && rep.arm_wx_denied
        && rep.arm_bad_machine_denied
        && rep.arm_policy_relaxation_denied
        && rep.windows_profile_parity_ok
        && rep.windows_ovmf_acpi_apic_pci_live
        && rep.macos_local_launch_denied
        && rep.ios_local_launch_denied;

    rep
}

/// Appends the live `/vmm/profiles` JSON document into `out` without using `core::fmt`.
pub fn write_vmm_profiles_json_into(
    out: &mut String,
    win_live: &WindowsLiveReadiness<'_>,
    selftest_runs: u64,
    last_selftest_passed: Option<bool>,
) {
    let win_spec = WindowsProfileSpec::canonical();
    let arm = ArmTranslationProfile::default_android_legacy();

    out.push_str("{\"ok\":true,\"hardware_virt_backend\":\"");
    json_escape_into(win_live.hardware_virt_backend, out);
    out.push_str("\",\"selftest_runs\":");
    write_u64_dec_into(out, selftest_runs);
    out.push_str(",\"last_selftest_passed\":");
    match last_selftest_passed {
        Some(v) => push_bool(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"profiles\":[");

    for (idx, profile) in GuestOsProfile::ALL.iter().copied().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let spec = VmmProfileRegistry::spec(profile);
        let remote_only = spec.execution_mode == GuestExecutionMode::RemoteStreamOnly;
        out.push_str("{\"id\":\"");
        out.push_str(profile.as_str());
        out.push_str("\",\"execution_mode\":\"");
        out.push_str(spec.execution_mode.as_str());
        out.push_str("\",\"remote_only\":");
        push_bool(out, remote_only);
        out.push_str(",\"local_launch_allowed\":");
        push_bool(out, !remote_only);
        out.push_str(",\"requires_ovmf\":");
        push_bool(out, spec.requires_ovmf);
        out.push_str(",\"default_ram_mib\":");
        write_u64_dec_into(out, u64::from(spec.default_ram_mib));
        out.push_str(",\"display_transport\":\"");
        out.push_str(spec.display_transport);
        out.push('"');

        if profile == GuestOsProfile::WindowsX86_64 {
            out.push_str(",\"windows\":{\"ovmf_acpi_apic_pci_live\":");
            push_bool(out, win_spec.ovmf_acpi_apic_pci_live);
            out.push_str(",\"ovmf_firmware_present\":");
            push_bool(out, win_live.ovmf_firmware_present);
            out.push_str(",\"ovmf_firmware_path\":");
            match win_live.ovmf_firmware_path {
                Some(path) => {
                    out.push('"');
                    json_escape_into(path, out);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"stored_snapshot_present\":");
            push_bool(out, win_live.stored_snapshot_present);
            out.push_str(",\"uefi_running\":");
            push_bool(out, win_live.uefi_running);
            out.push_str(",\"agent_mode_enabled\":");
            push_bool(out, win_live.agent_mode_enabled);
            out.push_str(",\"agent_proto_version\":");
            write_u64_dec_into(out, u64::from(win_spec.agent_proto_version));
            out.push_str(",\"agent_tcp_port\":");
            write_u64_dec_into(out, u64::from(win_spec.agent_tcp_port));
            out.push_str(",\"host_file_grants_enabled\":");
            push_bool(out, win_spec.host_file_grants_enabled);
            out.push_str(",\"acpi_ecam_base\":");
            write_u64_dec_into(out, win_spec.acpi_ecam_base);
            out.push_str(",\"acpi_sci_irq\":");
            write_u64_dec_into(out, u64::from(win_spec.acpi_sci_irq));
            out.push_str(",\"default_vcpus\":");
            write_u64_dec_into(out, win_spec.default_vcpus as u64);
            out.push_str(",\"max_vcpus\":");
            write_u64_dec_into(out, win_spec.max_vcpus as u64);
            out.push('}');
        } else if profile == GuestOsProfile::AndroidLegacy {
            out.push_str(",\"android\":{\"max_binder_parcel_bytes\":");
            write_u64_dec_into(out, MAX_BINDER_PARCEL_BYTES as u64);
            out.push_str(",\"max_binder_handles\":");
            write_u64_dec_into(out, MAX_BINDER_HANDLES as u64);
            out.push_str(",\"max_binder_services\":");
            write_u64_dec_into(out, MAX_BINDER_SERVICES as u64);
            out.push_str(",\"max_hwc_layers\":");
            write_u64_dec_into(out, MAX_HWC_LAYERS as u64);
            out.push_str(",\"max_hwc_buffer_slots\":");
            write_u64_dec_into(out, MAX_HWC_BUFFER_SLOTS as u64);
            out.push_str(",\"native_bridge\":\"");
            out.push_str(arm.bridge.dalvik_property());
            out.push_str("\",\"page_compat\":\"");
            out.push_str(arm.page_compat.as_str());
            out.push_str("\",\"translation_cache_mib\":");
            write_u64_dec_into(out, u64::from(arm.translation_cache_mib));
            out.push_str(",\"enforce_guest_wx\":");
            push_bool(out, arm.enforce_guest_wx);
            out.push_str(",\"forbid_ring0_relaxation\":");
            push_bool(out, arm.forbid_ring0_relaxation);
            out.push_str(",\"arm64_enabled\":");
            push_bool(out, arm.allow_arm64);
            out.push_str(",\"armv7_enabled\":");
            push_bool(out, arm.allow_armv7);
            out.push('}');
        }
        out.push('}');
    }
    out.push_str("]}\n");
}

/// Appends the `/vmm/profiles/selftest` JSON document into `out` without using `core::fmt`.
pub fn write_vmm_selftest_json_into(
    out: &mut String,
    report: &VmmGuestProfilesSelftestReport,
    win_live: &WindowsLiveReadiness<'_>,
    selftest_runs: u64,
    arena_bytes_before: u64,
    arena_bytes_after: u64,
) {
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"passed\":");
    push_bool(out, report.passed);
    out.push_str(",\"selftest_runs\":");
    write_u64_dec_into(out, selftest_runs);
    out.push_str(",\"hardware_virt_backend\":\"");
    json_escape_into(win_live.hardware_virt_backend, out);
    out.push_str("\",\"ovmf_firmware_present\":");
    push_bool(out, win_live.ovmf_firmware_present);
    out.push_str(",\"stored_snapshot_present\":");
    push_bool(out, win_live.stored_snapshot_present);
    out.push_str(",\"binder_ops_ok\":");
    push_bool(out, report.binder_ops_ok);
    out.push_str(",\"binder_overflow_denied\":");
    push_bool(out, report.binder_overflow_denied);
    out.push_str(",\"binder_cross_context_denied\":");
    push_bool(out, report.binder_cross_context_denied);
    out.push_str(",\"binder_cap_denied\":");
    push_bool(out, report.binder_cap_denied);
    out.push_str(",\"binder_death_notified\":");
    write_u64_dec_into(out, u64::from(report.binder_death_notified));
    out.push_str(",\"binder_leaked_handles\":");
    write_u64_dec_into(out, u64::from(report.binder_leaked_handles));
    out.push_str(",\"hwc_layers_composited\":");
    write_u64_dec_into(out, u64::from(report.hwc_layers_composited));
    out.push_str(",\"hwc_z_order_verified\":");
    push_bool(out, report.hwc_z_order_verified);
    out.push_str(",\"hwc_protected_preserved\":");
    push_bool(out, report.hwc_protected_preserved);
    out.push_str(",\"hwc_invalid_geometry_denied\":");
    push_bool(out, report.hwc_invalid_geometry_denied);
    out.push_str(",\"hwc_leaked_slots\":");
    write_u64_dec_into(out, u64::from(report.hwc_leaked_slots));
    out.push_str(",\"arm64_elf_admitted\":");
    push_bool(out, report.arm64_elf_admitted);
    out.push_str(",\"armv7_elf_admitted\":");
    push_bool(out, report.armv7_elf_admitted);
    out.push_str(",\"arm_wx_denied\":");
    push_bool(out, report.arm_wx_denied);
    out.push_str(",\"arm_bad_machine_denied\":");
    push_bool(out, report.arm_bad_machine_denied);
    out.push_str(",\"arm_policy_relaxation_denied\":");
    push_bool(out, report.arm_policy_relaxation_denied);
    out.push_str(",\"windows_profile_parity_ok\":");
    push_bool(out, report.windows_profile_parity_ok);
    out.push_str(",\"windows_ovmf_acpi_apic_pci_live\":");
    push_bool(out, report.windows_ovmf_acpi_apic_pci_live);
    out.push_str(",\"macos_local_launch_denied\":");
    push_bool(out, report.macos_local_launch_denied);
    out.push_str(",\"ios_local_launch_denied\":");
    push_bool(out, report.ios_local_launch_denied);
    out.push_str(",\"arena_bytes_before\":");
    write_u64_dec_into(out, arena_bytes_before);
    out.push_str(",\"arena_bytes_after\":");
    write_u64_dec_into(out, arena_bytes_after);
    out.push_str(",\"arena_bytes_delta\":");
    write_u64_dec_into(out, arena_bytes_after.saturating_sub(arena_bytes_before));
    out.push_str("}\n");
}
