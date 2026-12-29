use alloc::string::String;
use alloc::vec::Vec;

use crate::read_later::read_later;
use cranos_runtime::home_mark::Folder;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_vol_rel_path, write_vol_rel_path_into,
};

use super::super::hw::ActiveVrGuestGuard;
use super::super::services::await_gsp_init_idle;

/// The catalog supplies the only launch parameters. The temporary disk has
/// no host inputs unless an explicit single-file intent handoff is supplied.
/// Only an explicit volume grant outlives a session.
/// What a program opens when it starts.
pub enum OpenHandoff {
    /// Legacy copied file injected into `CRWS0001` (`open/<name>`).
    CopiedFile(String, Vec<u8>),
    /// Zero-copy live VFS capability grant mounted at `/grants/1/<name>`.
    LiveGrant(crate::vfs_ro::PendingGrant),
    /// The address of a page or a mail.
    Link(String),
}

/// What stays after the end of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Session {
    /// Its home and its memory.
    Saved,
    /// Nothing. The program goes on with a prepared copy when there is one. This start uses the copy up.
    Temporary,
    /// The copy for the next [`Self::Temporary`] start. CranOS starts the program by itself, see [`crate::prepare`].
    NextTemporary,
    /// Only the compiled shaders. CranOS starts the program by itself, see [`crate::prepare`].
    Clean,
}

impl Session {
    /// A program without a home has nothing that a temporary start could leave out.
    pub fn of(target: &cranos_runtime::linux_app::Entry, temporary: bool) -> Self {
        match cranos_runtime::app_model::is_ephemeral_session(target, temporary) {
            true => Self::Temporary,
            false => Self::Saved,
        }
    }
}

// The names of the files from the clean starts of the programs that can run in this guest. The
// first name belongs to the program that starts now. In a shared container another program can
// join at any time. The graphics driver reads the files only at the start of the container.
pub(super) fn clean_files(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    image: cranos_runtime::vm_snapshot::SnapshotImage,
) -> Vec<String> {
    use cranos_runtime::{
        container_shaders::clean_name, prepare::can_start_clean, system_config::container_key,
    };
    if !image.has_identity() {
        return Default::default();
    }
    let catalog = crate::live_window::catalog();
    let first = crate::zygote_bridge::programs_of(&catalog, id)
        .into_iter()
        .find_map(|(_, _, app)| catalog.get(app?));
    let joins = |entry: &&cranos_runtime::linux_app::Entry| {
        first.is_some_and(|first| {
            first.share_group.is_some() && entry.share_group == first.share_group
        }) && entry.image() == target.image()
            && can_start_clean(entry)
    };
    let mut names = Vec::new();
    for entry in core::iter::once(first.unwrap_or(target)).chain(catalog.iter().filter(joins)) {
        let name = clean_name(&container_key(entry), image.version());
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

pub(super) async fn prepare_direct_gpu_hw()
-> Result<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>), String> {
    if crate::iommu::is_quarantined() {
        return Err(String::from(
            "AMD-Vi GPU domain is quarantined until reboot",
        ));
    }
    let info = crate::iommu::probe_ivrs()?;
    await_gsp_init_idle().await;
    let was_native = crate::nvgpu::is_ready();
    let t_unload = crate::cpu::now_nanos();
    crate::nvgpu_qwen4::unload_active();
    let _ = crate::nvgpu::unload_gsp()?;
    if was_native {
        let unload_ms = crate::cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;
        crate::kprintln!(
            "[gpu-handoff] target=direct native_gsp_unload_ms={}",
            unload_ms
        );
    }
    crate::vram_arbiter::reset_gop_scratch();
    #[cfg(feature = "wgpu-custom")]
    crate::wgpu_custom::reset_gr_fault();
    let funcs = cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(&info.gpu_funcs)?;
    Ok((info, funcs))
}

// Holds per-session RAII leases for an installed Linux guest. Fields are ordered in reverse
// acquisition order so Rust's top-to-bottom struct drop matches local-variable LIFO teardown.
pub(super) struct InstalledLeases {
    _network: Option<crate::net::guest::Lease>,
    _usb_net: Option<crate::net::usb::Lease>,
    _vfs_ro: Option<crate::vfs_ro::Lease>,
    _home_mark: Option<crate::home_mark::Lease>,
    _vr_guest_guard: ActiveVrGuestGuard,
    _audio: Option<crate::hda::stream::Guest>,
    pub(super) home_folder: Option<Folder>,
    pub(super) home_number: Option<u64>,
    pub(super) initial_grant_path: Option<String>,
    pub(super) opened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) snapshot_image: Option<cranos_runtime::vm_snapshot::SnapshotImage>,
}

impl InstalledLeases {
    pub(super) async fn open(
        target: &cranos_runtime::linux_app::Entry,
        id: cranos_runtime::surface::Binding,
        handoff: Option<&OpenHandoff>,
        app_key: &str,
        hidden: bool,
    ) -> Result<Self, String> {
        let audio = if target.audio {
            Some(crate::hda::stream::Guest::open(id).ok_or("Audio output unavailable")?)
        } else if target.vrbus {
            // Auto-started `/mnt/vr_audio --speakers` streams container PCM into the Audio Hub even
            // when the desktop `+audio` toggle wasn't explicitly added to a VR entry.
            crate::hda::stream::Guest::open(id)
        } else {
            None
        };
        let initial_grant = match handoff {
            Some(OpenHandoff::LiveGrant(grant)) => Some(grant.clone()),
            _ => None,
        };
        let vr_guest_guard = ActiveVrGuestGuard::new(target.vrbus);
        let disk_path_check = target.disk();
        // A silent disk ends the start with its name. Programs of the other disks go on.
        for path in [Some(disk_path_check.as_str()), target.home_dir.as_deref()]
            .into_iter()
            .flatten()
        {
            if let Some((vol, _)) = cranos_runtime::vfs_bridge::parse_host_path(path)
                .ok()
                .and_then(|path| path.service_path())
            {
                crate::storage_bridge::disk_answers(&vol).await?;
            }
        }
        let mut opened_blk_ro = None;
        let mut snapshot_image = None;
        let needs_storage_image = if !disk_path_check.is_empty() {
            let direct = read_later(|| {
                crate::ext4::OpenFile::open(&disk_path_check)
                    .ok()
                    .map(|file| {
                        let mut disk =
                            crate::svm_mmio::GuestDiskFile::ext4_with_path(file, &disk_path_check);
                        let image = disk.snapshot_image();
                        (disk, image)
                    })
            })
            .await;
            if let Some((disk, image)) = direct {
                opened_blk_ro = Some(disk);
                snapshot_image = image;
                false
            } else {
                true
            }
        } else {
            false
        };
        let needs_storage_rw = target.writes_to_folders();
        if needs_storage_rw || needs_storage_image {
            let storage_ready = crate::storage_bridge::ensure_service_ready().await;
            if needs_storage_image {
                let error = storage_ready.as_ref().err().map(String::as_str);
                let (disk, image) = read_later(|| {
                    crate::svm_mmio::GuestDiskFile::open_checked(&disk_path_check, error).map(
                        |mut disk| {
                            let image = disk.snapshot_image();
                            (disk, image)
                        },
                    )
                })
                .await?;
                opened_blk_ro = Some(disk);
                snapshot_image = image;
            }
            if needs_storage_rw {
                storage_ready?;
            }
        }
        let mut mount_svc_path = String::new();
        for m in &target.mounts {
            if m.mode == cranos_runtime::vfs_bridge::MountMode::ReadWrite
                && let Ok(parsed) = cranos_runtime::vfs_bridge::parse_host_path(&m.host_path)
                && let Some((vol, rel)) = parsed.service_path()
                && crate::storage_bridge::active_service_vol(&vol).is_some_and(|(_, rw)| rw)
            {
                mount_svc_path.clear();
                write_vol_rel_path_into(&mut mount_svc_path, &vol, &rel);
                let _ = crate::storage_bridge::ensure_dir_all(&vol, &mount_svc_path).await;
            }
        }
        if !hidden {
            crate::prepare::make_way(target, app_key).await;
        }
        let mut home_folder = None;
        let mut home_number = None;
        let dir_home_target = if let Some(ref home_path) = target.home_dir {
            let parsed = cranos_runtime::vfs_bridge::parse_host_path(home_path)
                .map_err(|_| format_joined_3("invalid native home directory '", home_path, "'"))?;
            let Some((vol, rel)) = parsed.service_path() else {
                return Err(format_joined_3(
                    "native home directory '",
                    home_path,
                    "' is not on a physical filesystem",
                ));
            };
            let Some((_, true)) = crate::storage_bridge::active_service_vol(&vol) else {
                return Err(crate::storage_bridge::why_read_only(&vol));
            };
            let svc_path = format_vol_rel_path(&vol, &rel);
            let folder = Folder {
                vol,
                path: svc_path,
            };
            crate::vm_snapshot_store::opened().await;
            if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open()
            {
                crate::boot_trace::record_snapshot_store_ready();
            }
            // A program that keeps no memory has no old one to miss.
            home_number = Some(match target.keep_memory {
                true => crate::home_mark::start(app_key, &folder, &target.label).await,
                false => 0,
            });
            crate::storage_bridge::ensure_dir_all(&folder.vol, &folder.path).await?;
            home_folder = Some(folder);
            Some(parsed)
        } else {
            None
        };
        let home_mark = home_folder
            .as_ref()
            .map(|folder| crate::home_mark::Lease::open(id, folder.clone()));
        let (vfs_ro, initial_grant_path) = if target.vfs_ro
            || target.allow_grants
            || dir_home_target.is_some()
            || !target.mounts.is_empty()
            || initial_grant.is_some()
        {
            let (lease, path) = crate::vfs_ro::Lease::open_scoped_with_home(
                id,
                target.vfs_ro,
                target.allow_grants,
                dir_home_target,
                target.mounts.clone(),
                initial_grant,
            )?;
            (Some(lease), path)
        } else {
            (None, None)
        };
        let usb_net = if target.vr_grant.is_some() {
            crate::net::usb::Lease::open(id).ok()
        } else {
            None
        };
        let network = if target.web || target.vr_grant.is_some() {
            match crate::net::guest::Lease::open_with_grants(
                id,
                target.web,
                target.extra,
                target.vr_grant,
            ) {
                Ok(lease) => Some(lease),
                Err(_) if !target.web && usb_net.is_some() && crate::net::usb::is_attached() => {
                    None
                }
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        Ok(Self {
            _network: network,
            _usb_net: usb_net,
            _vfs_ro: vfs_ro,
            _home_mark: home_mark,
            _vr_guest_guard: vr_guest_guard,
            _audio: audio,
            home_folder,
            home_number,
            initial_grant_path,
            opened_blk_ro,
            snapshot_image,
        })
    }
}
