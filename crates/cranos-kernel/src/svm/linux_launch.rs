use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::mem;
use crate::read_later::read_later;
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_room;
use cranos_runtime::home_mark::Folder;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{BootLinuxJsonView, write_boot_linux_json_into};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    build_guest_launch_scripts, format_fs_read_err, format_joined_3, format_mib_limit_err,
    format_vol_rel_path, with_app_snap_key, write_vol_rel_path_into,
};

use super::guest_run::*;
use super::hw::*;
use super::hypercalls::*;
use super::services::*;
use super::vm_exec::*;
use cranos_runtime::guest::Window;

/// The graphics card of a test guest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TestCard {
    None,
    Given,
    /// The guest can reset the card, for the test of a driver that must survive the loss of its card.
    WithReset,
}

/// Direct-boots a Linux x86-64 `bzImage` (with optional initramfs `initrd_path`) read-only
/// from ext4 into `startup_64` (`0x0100_0200`) inside a disposable upper-arena AMD `SVM`
/// micro-VM, captures `COM1` early console output, and reclaims 100% of guest RAM on return.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel entry called from net.rs, tools.rs, and card_test.rs"
)]
pub fn boot_linux_bzimage_from_ext4(
    path: &str,
    initrd_path: Option<&str>,
    blk_path: Option<&str>,
    mem_mib: usize,
    max_exits: u32,
    cmdline: Option<&str>,
    card: TestCard,
    max_seconds: Option<u64>,
) -> Result<String, String> {
    let gpu_passthrough = card != TestCard::None;
    let baseline = mem::vm_arena_used_bytes();
    const MAX_BLK_BYTES: usize = 64 * 1024 * 1024;
    let _caps = require_svm_caps()?;
    let iommu_info = if gpu_passthrough {
        // The test of the card comes after the end of all programs. Their copies are still in memory.
        let is_idle = card == TestCard::WithReset || mem::vm_arena_used_bytes() == 0;
        if crate::iommu::is_quarantined() || !is_idle {
            return Err("GPU handoff requires an available domain and idle guests".into());
        }
        let info = crate::iommu::probe_ivrs()?;
        crate::nvgpu_qwen4::unload_active();
        let _ = crate::nvgpu::unload_gsp()?;
        crate::vram_arbiter::reset_gop_scratch();
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::reset_gr_fault();
        Some(info)
    } else {
        None
    };
    let read_vm_file = |p: &str, max: usize| -> Result<Vec<u8>, String> {
        if let Some(esp_rel) = p.strip_prefix("esp:").or_else(|| p.strip_prefix("esp0:")) {
            crate::fat32::read_file(esp_rel, max).map_err(|e| format_fs_read_err("fat32", p, e))
        } else if p.contains(':') {
            crate::ext4::read_file_all(p, max)
        } else {
            crate::fat32::read_file(p, max).map_err(|e| format_fs_read_err("fat32", p, e))
        }
    };
    let bzimage = if path == guest_kernel::OWN {
        own_kernel()?
    } else {
        KernelImage::Read(alloc::sync::Arc::new(read_vm_file(
            path,
            MAX_BZIMAGE_BYTES,
        )?))
    };
    let initrd = match initrd_path {
        Some(p) if !p.is_empty() => read_vm_file(p, MAX_INITRD_BYTES)?,
        _ => Vec::new(),
    };
    let fat_blk;
    let blk_backing = match blk_path {
        Some(p) if !p.is_empty() && p.contains(':') => {
            let f = crate::svm_mmio::GuestDiskFile::open(p)?;
            crate::svm_mmio::BlkBacking::File(f)
        }
        Some(p) if !p.is_empty() => {
            fat_blk = crate::fat32::read_file(p, MAX_BLK_BYTES)
                .map_err(|e| format_fs_read_err("fat32", p, e))?;
            crate::svm_mmio::BlkBacking::Slice(&fat_blk)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let blk_bytes = blk_backing.len();
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from(
            "invalid Linux bzImage (missing HdrS signature at 0x202)",
        ));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let boot_proto = u16::from_le_bytes([bzimage[0x206], bzimage[0x207]]);
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from(
            "truncated Linux bzImage protected-mode payload",
        ));
    }
    let payload = &bzimage[payload_off..];
    let min_mib = ((0x0400_0000usize + initrd.len()) >> 20).max(128);
    let mem_mib = mem_mib.clamp(min_mib, 2048);
    let max_exits = max_exits.clamp(64, 4_000_000);
    let given = cmdline.unwrap_or(if gpu_passthrough {
        GPU_SERVICE_LINUX_CMDLINE
    } else {
        DEFAULT_LINUX_CMDLINE
    });
    let command_line = guest_kernel::command_line(path, given)?;
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;

    let passthrough_funcs = match iommu_info.as_ref() {
        Some(info) => Some(cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(
            &info.gpu_funcs,
        )?),
        None => None,
    };
    let mut placed_initrd_gpa = 0u64;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let res = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: payload,
                input_events: &[],
                blk_ro: blk_backing,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits,
                deadline_ns: max_seconds
                    .map(|s| crate::cpu::now_nanos() + s.min(3600) * 1_000_000_000),
                gpu_iommu: iommu_info.as_ref(),
                pci_passthrough: passthrough_funcs
                    .as_deref()
                    .map(if card == TestCard::WithReset {
                        PciPassthroughMode::BareMetalWithReset
                    } else {
                        PciPassthroughMode::BareMetal
                    }),
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, ram_bytes| {
                core::ptr::write_bytes((gbase + BOOT_PARAMS_GPA) as *mut u8, 0, 4096);
                core::ptr::copy_nonoverlapping(
                    hdr_slice.as_ptr(),
                    (gbase + BOOT_PARAMS_GPA + 0x1F1) as *mut u8,
                    hdr_slice.len(),
                );
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x210, 0xFF); // type_of_loader = undefined
                let lf = core::ptr::read_volatile((gbase + BOOT_PARAMS_GPA + 0x211) as *const u8);
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x211, lf | 0x80); // CAN_USE_HEAP
                wr_u16(gbase + BOOT_PARAMS_GPA, 0x224, 0xFE00); // heap_end_ptr
                wr_u32(gbase + BOOT_PARAMS_GPA, 0x228, CMDLINE_GPA as u32);
                if !initrd.is_empty() {
                    let cap =
                        GuestRamLayout::new(ram_bytes)
                            .low_bytes()
                            .min(if initrd_addr_max != 0 {
                                initrd_addr_max + 1
                            } else {
                                0x37FF_FFFF
                            });
                    let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
                    if gpa > LOAD_GPA + payload.len() as u64 {
                        core::ptr::copy_nonoverlapping(
                            initrd.as_ptr(),
                            (gbase + gpa) as *mut u8,
                            initrd.len(),
                        );
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x218, gpa as u32);
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x21C, initrd.len() as u32);
                        wr_u32(gbase + BOOT_PARAMS_GPA, 0x0C0, (gpa >> 32) as u32);
                        wr_u32(
                            gbase + BOOT_PARAMS_GPA,
                            0x0C4,
                            (initrd.len() as u64 >> 32) as u32,
                        );
                        placed_initrd_gpa = gpa;
                    }
                }
                let lin = GuestMemTable::linear(gbase, ram_bytes);
                write_linux_e820(&lin, BOOT_PARAMS_GPA, gpu_passthrough);
                let clen = cmd.len().min(1023);
                core::ptr::copy_nonoverlapping(
                    cmd.as_ptr(),
                    (gbase + CMDLINE_GPA) as *mut u8,
                    clen,
                );
                wr_u8(gbase + CMDLINE_GPA, clen, 0);
            },
            |_, _| {},
        )?
    };
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = !res.serial_out.is_empty()
        && arena_bytes_after == baseline
        && (initrd.is_empty() || placed_initrd_gpa != 0);
    let (iommu_flr_ok, iommu_cmd_restored, iommu_evt_count, iommu_first_evt) =
        match res.iommu_summary.as_ref() {
            Some(s) => (s.flr_ok, s.cmd_restored, s.evt_count, s.first_evt),
            None => (false, false, 0, None),
        };
    let mut out = String::with_capacity(1024 + res.serial_out.len().min(6144));
    write_boot_linux_json_into(
        &mut out,
        &BootLinuxJsonView {
            ok,
            path,
            bzimage_bytes: bzimage.len(),
            initrd_bytes: initrd.len(),
            initrd_gpa: placed_initrd_gpa,
            blk_bytes: blk_bytes as usize,
            blk_reads: u64::from(res.virtio_blk_reads),
            gpu_passthrough,
            iommu_flr_ok,
            iommu_cmd_restored,
            iommu_evt_count: u64::from(iommu_evt_count),
            iommu_first_evt,
            payload_bytes: payload.len(),
            setup_sects,
            boot_protocol: boot_proto,
            mem_mib: res.arena_bytes_during >> 20,
            exit_code: res.exit_code,
            exit_info1: res.exit_info1,
            exit_info2: res.exit_info2,
            guest_rip: res.guest_rip,
            guest_cr2: res.guest_cr2,
            guest_cr3: res.guest_cr3,
            guest_cr4: res.guest_cr4,
            total_exits: u64::from(res.total_exits),
            io_exits: u64::from(res.io_exits),
            msr_exits: u64::from(res.msr_exits),
            cpuid_exits: u64::from(res.cpuid_exits),
            pause_exits: u64::from(res.pause_exits),
            intr_exits: u64::from(res.intr_exits),
            mmio_exits: u64::from(res.mmio_exits),
            virtio_notifies: u64::from(res.virtio_notifies),
            window_presents: u64::from(res.window_presents),
            window_rejected: u64::from(res.window_rejected),
            window_w: res.window_w,
            window_h: res.window_h,
            window_corner: [
                res.window_rgba.first().copied().unwrap_or(0),
                res.window_rgba.get(1).copied().unwrap_or(0),
                res.window_rgba.get(2).copied().unwrap_or(0),
                res.window_rgba.get(3).copied().unwrap_or(0),
            ],
            window_fnv1a64: if res.window_rgba.is_empty() {
                0u64
            } else {
                crate::nvgpu_3d::fnv1a64(&res.window_rgba)
            },
            serial_out: &res.serial_out,
            arena_bytes_after,
        },
    );
    Ok(out)
}

pub(super) fn pack_crws_disk(files: &[(&str, &[u8])], disk: &mut [u8]) -> Result<(), String> {
    cranos_runtime::builder::pack_workspace_into(files, disk)
        .map(|_| ())
        .map_err(String::from)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "wgpu-custom")]
pub fn exec_workspace_in_linux_vm_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job_with_volumes(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
            builder_cache,
            builder_toolchain,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

/// Boots a disposable AMD `SVM` Linux micro-VM with a read-write `CRWS0001` workspace block disk
/// at `0xD000_2000` (IRQ 6), passes `files` into `/work`, executes `/work/.cmd.sh`, collects
/// files written to `/work/out`, and reclaims 100% of guest RAM on return.
#[allow(dead_code)]
pub fn exec_workspace_in_linux_vm(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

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

pub async fn run_installed_with_handoff(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<(), String> {
    run_installed_with_handoff_mode(target, id, handoff, Session::Saved).await
}

/// The names of the files from the clean starts of the programs that can run in this guest. The first name belongs to
/// the program that starts now. In a shared container another program can join at any time. The graphics driver reads
/// the files only at the start of the container.
fn clean_files(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    image: cranos_runtime::vm_snapshot::SnapshotImage,
) -> alloc::vec::Vec<String> {
    use cranos_runtime::{container_shaders::clean_name, prepare::can_start_clean, system_config::container_key};
    if !image.has_identity() {
        return Default::default();
    }
    let catalog = crate::live_window::catalog();
    let first = crate::zygote_bridge::programs_of(&catalog, id)
        .into_iter()
        .find_map(|(_, _, app)| catalog.get(app?));
    let joins = |entry: &&cranos_runtime::linux_app::Entry| {
        first.is_some_and(|first| first.share_group.is_some() && entry.share_group == first.share_group)
            && entry.image() == target.image()
            && can_start_clean(entry)
    };
    let mut names = alloc::vec::Vec::new();
    for entry in core::iter::once(first.unwrap_or(target)).chain(catalog.iter().filter(joins)) {
        let name = clean_name(&container_key(entry), image.version());
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

pub async fn run_installed_with_handoff_mode(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
    session: Session,
) -> Result<(), String> {
    let ephemeral = session != Session::Saved;
    let asked_ns = crate::cpu::now_nanos();
    if !crate::smp::lapic_timer_ready() {
        return Err("Linux applications need the host preemption timer".into());
    }
    crate::vm_snapshot_store::opened().await;
    if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
        crate::boot_trace::record_snapshot_store_ready();
    }
    let app_key = match session {
        Session::Temporary | Session::NextTemporary => crate::session_end::temporary_name(target),
        Session::Saved | Session::Clean => crate::session_end::memory_name(target),
    };
    let hidden = crate::live_window::is_hidden(id.surface);
    let in_ram = || {
        crate::vm_snapshot_host::get_snapshot(&cranos_runtime::vm_snapshot::cache_name(&app_key))
            .is_some()
    };
    if !ephemeral && target.keep_memory && !in_ram() {
        let key = crate::vm_snapshot_store::key_comes(&app_key).await;
        key.inspect_err(|why| crate::old_memory::start_waits(target, &app_key, why))?;
    }
    // The guest continues with its own copy or with a clone of the common system. A copy on the disk
    // needs its place in the memory first.
    let one_start = (session == Session::Temporary && target.keep_memory && target.mounts.is_empty())
        .then(|| crate::prepare::OneStart::claim(&app_key))
        .flatten();
    let goes_on = match session {
        Session::Saved => target.keep_memory && crate::vm_snapshot_host::has_copy(&app_key),
        // Without the key of its copy this start is a new one.
        Session::Temporary => {
            one_start.is_some()
                && crate::vm_snapshot_host::is_prepared(&app_key)
                && (in_ram() || crate::vm_snapshot_store::key_comes(&app_key).await.is_ok())
        }
        Session::NextTemporary | Session::Clean => false,
    };
    let copy = if goes_on {
        app_key.as_str()
    } else {
        cranos_runtime::linux_base::KEY
    };
    let start = guest_room::LINUX_START + crate::vm_snapshot_host::bytes_on_disk(copy);
    let need = guest_room::Need {
        start,
        ..guest_room::Need::LINUX
    };
    // A refusal comes here, before this start changes anything.
    let room = crate::guest_room::claim(id.instance, need, &[copy], !hidden).await?;
    let _audio = if target.audio {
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
    let _vr_guest_guard = ActiveVrGuestGuard::new(target.vrbus);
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
    let needs_storage_image = !disk_path_check.is_empty()
        && read_later(|| crate::ext4::OpenFile::open(&disk_path_check).is_err()).await;
    let needs_storage_rw = target.writes_to_folders();
    if needs_storage_rw || needs_storage_image {
        let storage_ready = crate::storage_bridge::ensure_service_ready().await;
        if needs_storage_image {
            let error = storage_ready.as_ref().err().map(String::as_str);
            read_later(|| crate::svm_mmio::GuestDiskFile::open_checked(&disk_path_check, error))
                .await?;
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
        crate::prepare::make_way(target, &app_key).await;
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
        if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
            crate::boot_trace::record_snapshot_store_ready();
        }
        // A program that keeps no memory has no old one to miss.
        home_number = Some(match target.keep_memory {
            true => crate::home_mark::start(&app_key, &folder, &target.label).await,
            false => 0,
        });
        crate::storage_bridge::ensure_dir_all(&folder.vol, &folder.path).await?;
        home_folder = Some(folder);
        Some(parsed)
    } else {
        None
    };
    let _home_mark = home_folder
        .as_ref()
        .map(|folder| crate::home_mark::Lease::open(id, folder.clone()));
    let (_vfs_ro, initial_grant_path) = if target.vfs_ro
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
    let _usb_net = if target.vr_grant.is_some() {
        crate::net::usb::Lease::open(id).ok()
    } else {
        None
    };
    let _network = if target.web || target.vr_grant.is_some() {
        match crate::net::guest::Lease::open_with_grants(
            id,
            target.web,
            target.extra,
            target.vr_grant,
        ) {
            Ok(lease) => Some(lease),
            Err(_) if !target.web && _usb_net.is_some() && crate::net::usb::is_attached() => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let direct_gpu_lease = if target.render == Some(cranos_runtime::render::Backend::DirectGpu) {
        crate::gpu_bridge::leave_direct_gpu().await;
        Some(crate::gpu_bridge::acquire_direct_gpu(id)?)
    } else {
        None
    };
    let direct_gpu_hw = if direct_gpu_lease.is_some() {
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
        Some((info, funcs))
    } else {
        None
    };
    let (mut opened_blk_ro, snapshot_image) = if direct_gpu_hw.is_none() {
        read_later(|| {
            let mut file = crate::svm_mmio::GuestDiskFile::open(&target.disk()).ok();
            let image = file.as_mut().and_then(|file| file.snapshot_image());
            (file, image)
        })
        .await
    } else {
        (None, None)
    };
    let wants_card = target.render == Some(cranos_runtime::render::Backend::Venus);
    let clean = snapshot_image.map(|image| clean_files(target, id, image)).unwrap_or_default();
    let (container, clean) = match session {
        Session::Clean => (clean.first().map(String::as_str), &[][..]),
        Session::Saved if target.keep_memory => (Some(app_key.as_str()), &clean[..]),
        _ => (None, &clean[..]),
    };
    let new_card = || {
        crate::gpu_bridge::acquire_venus_client(
            id,
            container,
            clean,
            1280,
            720,
            target.nvenc,
            target.vrbus,
        )
    };
    // The program can have its own card from the last time. A Temporary start leaves it to the saved one.
    let copy_has_card = match session {
        Session::Saved => true,
        _ => goes_on,
    } && crate::gpu_bridge::parking::waits_for(&app_key);
    let mut venus_lease =
        if wants_card && !copy_has_card {
            Some(new_card().await?)
        } else {
            None
        };
    let is_gpu_heavy = wants_card || direct_gpu_lease.is_some();
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    let desired_vcpus = if target.vcpus == 0 && target.vrbus {
        // VR game containers (Wine + DXVK + OpenXR + NVENC) benefit directly from full SMP
        // concurrency (clamped to MAX_VM_VCPUS = 8 by auto_guest_resources).
        cranos_runtime::mp_table::MAX_VM_VCPUS as u8
    } else {
        target.vcpus as u8
    };
    let sized = cranos_runtime::frame_pool::auto_guest_resources(
        arena_cap,
        avail_aps,
        is_gpu_heavy,
        target.memory_mib,
        desired_vcpus,
    );
    let guest_kernel = if direct_gpu_hw.is_none() {
        guest_kernel::OWN
    } else {
        GRAPHICS_KERNEL_PATH
    };
    let prior = (sized.virtual_ram_mib, sized.vcpus);
    let layout = crate::tools::template_size();
    // Every new clone has the CPU topology and physical address map of the same system.
    let common = guest_kernel == guest_kernel::OWN && !GUEST_TOOLS.is_empty() && layout.1 >= 2;
    let (guest_mem_mib, requested_vcpus) = if common { layout } else { prior };
    let clone_mem = common.then(|| {
        cranos_runtime::linux_base::resolve_clone_memory_limit(target.memory_mib, guest_mem_mib)
    });
    let open_path_arg = match (&initial_grant_path, &handoff) {
        (Some(p), _) => Some(p.as_str()),
        (None, Some(OpenHandoff::CopiedFile(rel, _))) => Some(rel.as_str()),
        (None, Some(OpenHandoff::Link(address))) => Some(address.as_str()),
        _ => None,
    };
    let disk_mib = if let Some(OpenHandoff::CopiedFile(_, bytes)) = handoff {
        if bytes.len() > cranos_runtime::intent::MAX_INTENT_FILE_BYTES {
            return Err(format_mib_limit_err(
                "open file exceeds ",
                cranos_runtime::intent::MAX_INTENT_FILE_BYTES >> 20,
                " MiB container handoff limit",
            ));
        }
        (bytes.len() >> 20).saturating_add(4).clamp(8, 72)
    } else {
        8
    };
    // An ephemeral Temporary session of a persistent-home app must never delete or overwrite
    // the Saved session's kept memory on Quit or close.
    let _kept_memory =
        (!ephemeral).then(|| crate::session_end::KeptMemory::new(id.surface, &app_key));
    #[cfg(feature = "wgpu-custom")]
    let _shader_surface_guard = crate::wgpu_custom::SurfaceShaderGuard(id.surface);
    // The proof that nobody changed the home since the copy of the memory. 0 never proves it.
    let home_proof = if let Some(home_id) = target.home {
        Some(
            crate::guest_volume::ready(home_id)
                .await?
                .read_fingerprint()
                .await
                .unwrap_or(0),
        )
    } else {
        home_number
    };
    let is_zygote = target.program() == "zygote";
    let is_group = is_zygote && crate::zygote_bridge::has_own_programs(id);
    let saves = !is_zygote || is_group;
    // Mount grants can change between launches. A Temporary start of a program with a saved home never
    // replaces the saved state and leaves no copy. The memory of a program with the switch off never
    // becomes a copy. A copy of one processor has no table of the programs of a group.
    let allow_app_snap = matches!(session, Session::Saved | Session::NextTemporary)
        && target.mounts.is_empty()
        && target.keep_memory
        && (!is_zygote || is_group && requested_vcpus >= 2);
    crate::vm_snapshot_host::make_room(&[copy], room.room).await;
    // A kept program continues with the size that it has, unless its guest gets another chosen size.
    let kept = |(mem_mib, vcpus), is_common| {
        (
            cranos_runtime::vm_snapshot::kept_size(target.memory_mib, mem_mib, is_common),
            vcpus,
        )
    };
    let (size, before) = (
        kept((guest_mem_mib, requested_vcpus), common),
        kept(prior, false),
    );
    let continues = match session {
        Session::Saved => allow_app_snap,
        _ => goes_on,
    };
    let app_snap_candidate = if continues && let Some(image) = snapshot_image {
        crate::vm_snapshot_host::load_or_get_app_snapshot_checked(
            &app_key,
            image,
            home_proof,
            size.0,
            size.1,
            (before != size).then_some(before),
        )
        .await
        .filter(|snap| {
            snap.manifest.platform.as_ref().is_some_and(|p| {
                // The supervisor of a group gets the file with its program.
                p.group.is_some() == is_group
                    && (is_group
                        || p.cookie_gpa == 0
                        || cranos_runtime::vm_snapshot::can_restore_app_cookie(
                            snap.cookie_version(),
                            open_path_arg.unwrap_or(""),
                        ))
            })
        })
    } else {
        None
    };
    // From here on this start uses up the copy of the program, so a refusal comes before.
    crate::vm_snapshot_host::has_room_for_linux(guest_mem_mib)?;
    // The card exists one time, so no other start can use this copy.
    let token = app_snap_candidate
        .as_ref()
        .and_then(|s| s.manifest.card(crate::svm_mmio::RENDER_BASE));
    let nobody_used_it = app_snap_candidate
        .as_ref()
        .is_some_and(|s| s.is_prepared_with_card());
    let kept_card = token.map(|token| {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        if wants_card {
            crate::gpu_bridge::parking::take(id, &token)
        } else {
            Err(String::from(
                "this program does not use the graphics card any more",
            ))
        }
    });
    // The program changes its home without a trace in the proof. After a loss of power the same
    // copy must not continue again. The mark does this work for a home folder. Two Temporary starts
    // never share a copy, because it can hold random numbers and the names of a session.
    // A copy that does not fit this start leaves too, and CranOS makes a new one.
    let one_start = one_start.filter(|_| goes_on);
    let stays = (one_start.is_some() || app_snap_candidate.is_some() && target.home.is_some())
        && !crate::vm_snapshot_store::forget(&app_key).await;
    if let Some(one_start) = &one_start {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        one_start.uses_copy(app_snap_candidate.is_some());
    }
    let mut app_snap_candidate = app_snap_candidate.filter(|_| !stays);
    let kept_card = if stays {
        kept_card.map(|_| Err(String::from("the disk did not remove the old copy")))
    } else {
        kept_card
    };
    if let Some(card) = kept_card {
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
        let lease = match card {
            Ok(card) => card.attach().await,
            Err(why) => Err(why),
        };
        match lease {
            Ok(lease) => venus_lease = Some(lease),
            Err(why) => {
                crate::kprintln!("[kept-card] '{app_key}' starts new: {why}");
                if !nobody_used_it {
                    crate::vm_snapshot_host::tell_lost_card(&app_key);
                }
                if crate::session_end::is_active() {
                    return Err(why);
                }
                app_snap_candidate = None;
            }
        }
    }
    if wants_card && venus_lease.is_none() {
        // Another Temporary start can own the prepared copy and its card.
        if session == Session::Saved || one_start.is_some() {
            crate::gpu_bridge::parking::end(&app_key);
        }
        venus_lease = Some(new_card().await?);
    }
    drop(one_start);
    // This start deletes the saved copy.
    if let (Some(folder), Some(number)) = (&home_folder, home_number) {
        crate::home_mark::forget(number, folder);
    }
    if let (Some(snap), Some(image)) = (app_snap_candidate, snapshot_image) {
        let snap_key = snap.name.clone();
        let snap_vcpus = snap.manifest.vcpus.len();
        if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
            with_app_snap_key(&app_key, |k| {
                let _ = crate::vm_snapshot_host::delete_snapshot(k);
            });
            let _ = crate::vm_snapshot_store::forget(&app_key).await;
        }
        let (blk_ro, smp_vcpus) = if snap_vcpus >= 2
            && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
        {
            let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, snap_vcpus);
            let taken = opened_blk_ro.take();
            let blk = match taken.as_ref() {
                Some(f) => f.proxy(&crate::svm_smp::SMP_APP_BLK_CHANNELS[slot_idx], false),
                None => crate::svm_mmio::BlkBacking::Slice(&[]),
            };
            (blk, Some((reservation, taken)))
        } else {
            let blk = match opened_blk_ro.take() {
                Some(f) => crate::svm_mmio::BlkBacking::File(f),
                None => crate::svm_mmio::BlkBacking::Slice(&[]),
            };
            (blk, None)
        };
        if snap_vcpus == 1 || smp_vcpus.is_some() {
            let mut ws_disk = alloc::vec![0u8; 8 << 20];
            let restore_gen = snap.clones_spawned.load(Ordering::Relaxed) + 1;
            let group = snap
                .manifest
                .platform
                .as_ref()
                .and_then(|p| p.group.as_ref());
            let before = group.and_then(|group| {
                crate::zygote_bridge::continue_from(
                    id,
                    group,
                    snap.prepared.load(Ordering::Acquire),
                )
            });
            if let Some((handoff, path)) = handoff.zip(open_path_arg).filter(|_| !is_group) {
                crate::live_window::expect_kept_open(id, handoff, path);
            }
            // Wait until the calibrated TSC rate is known right before resuming guest clocks.
            crate::cpu::final_rate().await;
            let mut cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, "", "");
            if common {
                let limit = cranos_runtime::linux_base::resolve_clone_memory_limit(
                    target.memory_mib,
                    snap.manifest.mem_mib as usize,
                );
                cranos_runtime::linux_base::write_memory_limit_flag_into(
                    limit,
                    &mut cookie.launch_flags,
                );
            }
            let t_restore0 = crate::cpu::now_nanos();
            let res = unsafe {
                run_guest_sliced_ex(
                    GuestLaunch {
                        mem_mib: snap.manifest.mem_mib as usize,
                        load_gpa: 0x0100_0000,
                        entry_gpa: 0x0100_0200,
                        initial_rdi: 0,
                        initial_rsi: 0,
                        initial_rsp: 0,
                        linux_gdt: true,
                        image: &[],
                        input_events: &[],
                        blk_ro,
                        blk_rw: crate::svm_mmio::BlkBacking::RamRw(&mut ws_disk),
                        console_rx: &[],
                        max_exits: if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
                        deadline_ns: None,
                        gpu_iommu: None,
                        pci_passthrough: None,
                        gpu_service_ctrl: false,
                        direct_gpu: false,
                        dedicated_ap: None,
                        smp_vcpus,
                        venus_lease: venus_lease.take(),
                        local_venus: None,
                    },
                    |_| {},
                    |_| {},
                    true,
                    Some(Window::Application(id, target.render, target.home)),
                    RunGuestExtras {
                        asked_ns,
                        demand_premap: None,
                        storage_service: None,
                        snapshot_capture: None,
                        smp_snapshot_capture: saves.then(|| {
                            crate::svm_smp::SmpSnapshotCaptureCfg {
                                app_key: app_key.clone(),
                                image,
                                copies: allow_app_snap,
                            }
                        }),
                        snapshot_restore: Some((snap, cookie)),
                        ..Default::default()
                    },
                )
                .await
            };
            let total_ms = crate::cpu::now_nanos().saturating_sub(t_restore0) / 1_000_000;
            if session == Session::Temporary
                && !crate::live_window::has_shown(id, None)
                && !crate::ended_programs::is_wanted(id, None)
            {
                crate::prepare::refuse_copies(&app_key, image.version());
            }
            let mut retry_clean_from_cold = false;
            if let Ok(ref r) = res {
                let serial_all = alloc::string::String::from_utf8_lossy(&r.serial_out);
                let poisoned_gpu = serial_all.contains("---[ end trace")
                    || serial_all.contains("minor_leak=1")
                    || serial_all.contains("drm_minor_busy=1")
                    || serial_all.contains("drm_fd_busy=1")
                    || serial_all.contains("on minor 1")
                    || serial_all.contains("on minor 2");
                if poisoned_gpu {
                    with_app_snap_key(&app_key, |app_snap_name| {
                        let _ = crate::vm_snapshot_host::delete_snapshot(app_snap_name);
                        let _ = crate::vm_snapshot_store::delete_slot(&app_key);
                        crate::kprintln!(
                            "[guest-app-snap] invalidated poisoned GPU snapshot '{}' after DRM minor leak/warn (next launch wakes clean from base)",
                            app_snap_name
                        );
                    });
                }
                if serial_all.contains("aborting restore to prevent SwiftShader fallback") {
                    retry_clean_from_cold = true;
                }
                let serial_s = r.serial_out.len().saturating_sub(256);
                let serial_tail = alloc::string::String::from_utf8_lossy(&r.serial_out[serial_s..]);
                crate::kprintln!(
                    "[guest-app-snap] '{}' restored from '{}' ({} vcpus) in {} us fork (session={} ms, cow_faults={} exits={} serial='{}')",
                    target.label,
                    snap_key,
                    snap_vcpus,
                    r.fork_us,
                    total_ms,
                    r.cow_faults,
                    r.total_exits,
                    serial_tail.trim(),
                );
            }
            if !retry_clean_from_cold {
                drop(direct_gpu_lease);
                let res = res?;
                let out_files = workspace_files(&ws_disk, &res, Some(&target.label))?;
                return application_result(
                    target,
                    &out_files,
                    res.exit_code,
                    res.total_exits,
                    &res.serial_out,
                );
            }
            crate::live_window::forget_kept_open(id);
            if let Some(before) = before {
                crate::zygote_bridge::start_again(id, before);
            }
            crate::kprintln!(
                "[guest-app-snap] retrying '{}' cleanly from fresh guest to guarantee Venus GPU",
                target.label
            );
            if wants_card {
                venus_lease = Some(new_card().await?);
            }
        }
    }
    if venus_lease
        .as_ref()
        .is_some_and(|lease| lease.guest_info().kept)
    {
        // No place was free for the copy, so the program starts new with a new card.
        drop(venus_lease.take());
        venus_lease = Some(new_card().await?);
    }
    if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
    }
    let mut raw_script =
        crate::local_time::zone().guest_script(target.script_with_open_file(open_path_arg));
    if let Some(limit) = clone_mem {
        raw_script = cranos_runtime::linux_base::prepend_memory_limit_script(raw_script, limit);
        match limit {
            cranos_runtime::linux_base::CloneMemoryLimit::Capped {
                limit_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' memory limit {} MiB (common={} MiB)",
                    target.label,
                    limit_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::ClampedToCommon {
                requested_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' requested {} MiB clamped to common Linux ceiling {} MiB",
                    target.label,
                    requested_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::Automatic { .. } => {}
        }
    }
    let needs_live_snap = direct_gpu_hw.is_none()
        && target.program() != "zygote"
        && target.program() != "pkgbuilder"
        && target.render != Some(cranos_runtime::render::Backend::DirectGpu)
        && !target.vrbus;
    let ctl_apps = if needs_live_snap {
        crate::app_registry::programs_for_image(target.image()).await
    } else {
        Vec::new()
    };
    let (script, live_snap_script, capture_command) = build_guest_launch_scripts(
        &raw_script,
        common,
        needs_live_snap,
        needs_live_snap.then(|| ctl_apps.iter().map(|(p, _)| p.as_str())),
        is_group,
    );
    let mut ws_files: Vec<(&str, &[u8])> = Vec::with_capacity(2);
    ws_files.push((
        ".cmd.sh",
        live_snap_script.as_deref().unwrap_or(&script).as_bytes(),
    ));
    if let Some(OpenHandoff::CopiedFile(rel, bytes)) = handoff {
        ws_files.push((rel, bytes));
    }
    let smp_snap_cfg = snapshot_image
        .filter(|_| saves && !target.vrbus && target.program() != "pkgbuilder")
        .map(|image| crate::svm_smp::SmpSnapshotCaptureCfg {
            app_key,
            image,
            copies: allow_app_snap,
        });
    let res = workspace_job_with_blk(
        guest_kernel,
        "/EFI/cranos/CRANOSBL.CPO",
        Some(&target.disk()),
        opened_blk_ro.take(),
        guest_mem_mib,
        disk_mib,
        if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
        &ws_files,
        Some(Window::Application(id, target.render, target.home)),
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        common.then_some(prior.1),
        smp_snap_cfg,
        capture_command.as_deref(),
        Some(&target.label),
    )
    .await;
    drop(direct_gpu_lease);
    let result = res?;
    application_result(
        target,
        &result.out_files,
        result.exit_code,
        result.total_exits,
        &result.serial_out,
    )
}

pub(super) fn application_result(
    target: &cranos_runtime::linux_app::Entry,
    out_files: &[(String, Vec<u8>)],
    exit_code: u64,
    total_exits: u32,
    serial_out: &[u8],
) -> Result<(), String> {
    let status = out_files.iter().find(|(path, _)| path == ".vm_status.txt");
    let ok_status = status.is_some_and(|(_, bytes)| bytes.trim_ascii() == b"0");
    if !ok_status {
        let status_txt = status
            .map(|(_, b)| alloc::string::String::from_utf8_lossy(b.trim_ascii()).into_owned())
            .unwrap_or_else(|| alloc::string::String::from("missing"));
        let vm_log = cranos_runtime::builder::log_tail(out_files).unwrap_or_default();
        let serial_s = serial_out.len().saturating_sub(512);
        let serial_tail = alloc::string::String::from_utf8_lossy(&serial_out[serial_s..]);
        crate::kprintln!(
            "[guest-app] label='{}' status={} exits={} exit={:#x} vm_log='{}' serial_tail='{}'",
            target.label,
            status_txt,
            total_exits,
            exit_code,
            vm_log.trim_end(),
            serial_tail.trim_end(),
        );
        if let Some(reason) = cranos_runtime::builder::application_failure(&target.label, out_files)
        {
            return Err(reason);
        }
        if target.has_persistent_home() {
            return Err("Linux session stopped. Check the home volume and guest image.".into());
        }
    }
    Ok(())
}
