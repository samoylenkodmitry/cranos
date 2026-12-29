use super::super::disks::read_ext4_range;
use super::consts::{DEFAULT_FIRMWARE_PATH, ESP_FIRMWARE_PATH, UEFI_ACTIVE_BACKING};
use super::control::is_running;
use crate::sync::SpinMutex;
use alloc::string::String;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_managed_image_rev_tag_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_managed_image_missing_err;
use cranos_runtime::win_lifecycle::ActiveWindowsBacking;

/// Resolves the first readable default OVMF firmware image (`vol0:/cranos/OVMF.fd`, then
/// `/esp/EFI/cranos/OVMF.fd`) so availability detection and cold-start loading stay identical.
pub fn resolve_default_firmware_path() -> Option<&'static str> {
    if crate::ext4::OpenFile::open(DEFAULT_FIRMWARE_PATH).is_ok() {
        Some(DEFAULT_FIRMWARE_PATH)
    } else if crate::fat32::read_file(ESP_FIRMWARE_PATH, 16).is_ok() {
        Some(ESP_FIRMWARE_PATH)
    } else {
        None
    }
}

fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

static MANAGED_REV_TAG_CACHE: SpinMutex<Option<(String, String)>> = SpinMutex::new(None);

pub(in crate::svm_uefi) fn managed_image_rev_tag(file: &mut crate::ext4::OpenFile) -> String {
    let stamp = file.stamp().ok();
    if let Some(stamp) = stamp.as_deref()
        && let Some((cached_stamp, cached_tag)) = MANAGED_REV_TAG_CACHE.lock().as_ref()
        && cached_stamp == stamp
    {
        return cached_tag.clone();
    }
    let mut hdr = [0u8; 4096];
    let _ = read_ext4_range(file, 0, &mut hdr);
    let mut out = String::with_capacity(48);
    write_managed_image_rev_tag_into(&mut out, file.size(), fnv1a_64_bytes(&hdr));
    if let Some(stamp) = stamp {
        *MANAGED_REV_TAG_CACHE.lock() = Some((stamp, out.clone()));
    }
    out
}

/// Resolves the live [`ActiveWindowsBacking`] for a managed Windows disk image by probing its
/// actual size and MBR/GPT header fingerprint on storage.
pub fn resolve_managed_image_backing(
    profile_id: &str,
    image_path: &str,
    overlay_id: &str,
    shared: bool,
    agent_enabled: bool,
) -> Result<ActiveWindowsBacking, String> {
    let mut file = crate::ext4::OpenFile::open(image_path)
        .map_err(|_| format_uefi_managed_image_missing_err(image_path))?;
    let rev_tag = managed_image_rev_tag(&mut file);
    Ok(ActiveWindowsBacking::ManagedImage {
        profile_id: String::from(profile_id),
        image_path: String::from(image_path),
        overlay_id: String::from(overlay_id),
        base_rev_tag: rev_tag,
        shared,
        agent_enabled,
    })
}

/// Returns the active backing classification (`ManagedImage(path)` vs `PhysicalOrMixed`) if a
/// UEFI / Windows 11 guest VM is currently running or queued to boot.
pub fn active_backing_mode() -> Option<ActiveWindowsBacking> {
    if !is_running() {
        return None;
    }
    UEFI_ACTIVE_BACKING.lock().clone()
}

/// What a UEFI guest can reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestNetwork {
    /// The network of the computer and the agent endpoint.
    Full,
    /// Only the agent endpoint of CranOS. No packet of the guest leaves the computer.
    AgentOnly,
    /// The guest has no network card.
    NoCard,
}

impl GuestNetwork {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Self::Full),
            "agent" => Some(Self::AgentOnly),
            "none" => Some(Self::NoCard),
            _ => None,
        }
    }
}

/// What a UEFI guest does for CranOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A system with its own desktop.
    Desktop,
    /// An installed Windows that opens the agent and not its desktop. It starts from the copy when one fits.
    Container,
    /// The same Windows without a program. CranOS stores it when it is ready, see [`super::super::windows_base`].
    Preparation,
    /// The same Windows for the programs of a person. It starts only from the copy.
    Programs,
}

/// Launch parameters for a bare-metal AMD SVM UEFI / Windows 11 guest VM.
#[derive(Clone, Debug)]
pub struct UefiVmLaunchConfig {
    pub firmware_path: Option<String>,
    pub disk_spec: Option<String>,
    pub mem_mib: usize,
    pub max_ms: u64,
    pub open_window: bool,
    pub title: Option<String>,
    /// Enables the VM-private `10.77.0.1:47701` Windows multi-window agent endpoint and keeps the
    /// e1000 local link UP offline. Desktop-only VMs leave this `false` to preserve `#327`
    /// host-link-loss semantics unchanged.
    pub agent_mode: bool,
    pub role: Role,
    pub network: GuestNetwork,
    /// A test asks for this number of processors. `None`: the setting of the person counts, see
    /// [`super::super::processors::setting`].
    pub processors: Option<usize>,
    /// Optional explicit backing identity (e.g. dedicated vs profile-scoped managed image)
    /// checked by `check_running_windows_reuse`.
    pub backing_override: Option<ActiveWindowsBacking>,
    /// Optional host-authored container display name for temporary-disk notices and Apps usage.
    pub container_label: Option<String>,
}

impl UefiVmLaunchConfig {
    /// The container for the programs of a person.
    pub fn programs(
        disk: String,
        backing: Option<ActiveWindowsBacking>,
        label: Option<String>,
    ) -> Self {
        Self {
            firmware_path: None,
            disk_spec: Some(disk),
            mem_mib: 4096,
            max_ms: 0,
            open_window: true,
            title: Some(String::from("Windows")),
            agent_mode: true,
            role: Role::Programs,
            network: GuestNetwork::Full,
            processors: None,
            backing_override: backing,
            container_label: label,
        }
    }
}
