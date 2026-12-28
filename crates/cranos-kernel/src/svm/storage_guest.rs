use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::mem;
use crate::ring0;
use crate::storage_bridge::{Service, main_service, stick_service};
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    SnapshotCaptureJsonView, SnapshotRestoreJsonView, SvmStatusView,
    write_snapshot_capture_json_into, write_snapshot_restore_json_into, write_svm_status_json_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_snapshot_missing_err, write_snapshot_capture_cmdline_into,
    write_storage_service_cmdline_into,
};

use super::guest_run::*;
use super::hw::*;
use super::hypercalls::*;
use super::linux_launch::*;
use super::services::*;
use super::vm_exec::*;

pub(super) const STORAGE_GUEST_INITRD_PATH: &str = "vol0:/cranos/initrd-storage.cpio";
pub(super) const STORAGE_GUEST_INITRD_ESP_PATH: &str = "/EFI/cranos/STORAGE.CPO";
pub(super) const STICK_GUEST_MIB: usize = 256;

pub(super) struct StorageSessionGuard(pub(super) &'static Service, pub(super) u64);

impl Drop for StorageSessionGuard {
    fn drop(&mut self) {
        self.0.end(self.1);
    }
}

/// The disks that a storage guest gets.
#[derive(Clone, Copy)]
pub enum StorageGuest {
    /// All disks inside the computer.
    Computer,
    /// The USB disk with this number and nothing else. See [`crate::sticks`].
    Stick { place: usize, number: usize },
}

/// Cooperatively boots the isolated single-owner multi-FS `storage-service` micro-VM on the
/// shared AP vCPU pool, leasing physical partitions exclusively and serving POSIX `VFS2` RPCs.
pub async fn run_storage_service_vm(guest: StorageGuest) -> Result<(), String> {
    if !crate::smp::lapic_timer_ready() {
        return Err(String::from(
            "storage-service requires host LAPIC preemption timer",
        ));
    }
    let (bzimage, k_cached) = read_guest_kernel(guest_kernel::OWN).await?;
    let (initrd, i_cached) =
        match read_vm_boot_asset(STORAGE_GUEST_INITRD_PATH, MAX_INITRD_BYTES).await {
            Ok(b) => b,
            Err(_) => read_vm_boot_asset(STORAGE_GUEST_INITRD_ESP_PATH, MAX_INITRD_BYTES).await?,
        };
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid storage-service bzImage"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated storage-service bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];

    // Demand paging backs only the used part of the memory. The guest of a stick gets a smaller cache,
    // because it holds the files of one slow disk.
    let (service, (generation, slots), mem_mib) = match guest {
        StorageGuest::Computer => (
            main_service(),
            crate::storage_bridge::begin_service_session().await?,
            1024usize,
        ),
        StorageGuest::Stick { place, number } => (
            stick_service(place),
            crate::storage_bridge::begin_stick_session(place, number),
            STICK_GUEST_MIB,
        ),
    };
    let _session_guard = StorageSessionGuard(service, generation);
    if slots.is_empty() {
        return Err(match guest {
            StorageGuest::Computer => {
                String::from("no eligible physical partitions for storage-service")
            }
            StorageGuest::Stick { .. } => String::from("The USB stick is not there any more."),
        });
    }
    let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot() else {
        return Err(String::from("all SMP pool slots are busy"));
    };
    let vcpu_count = 2usize;
    let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, vcpu_count);
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp_tables =
        cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))?;
    crate::cpu::final_rate().await;

    let mut raw_cmdline = String::with_capacity(256);
    write_storage_service_cmdline_into(
        &mut raw_cmdline,
        crate::cpu::tsc_hz() / 1000,
        slots.iter().map(|s| s.mmio_base),
    );
    let command_line = guest_kernel::command_line(guest_kernel::OWN, &raw_cmdline)?;
    crate::kprintln!(
        "[storage-service] launching gen={} parts={} k_cached={} i_cached={} pool_slot={}",
        generation,
        slots.len(),
        k_cached,
        i_cached,
        slot_idx,
    );

    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let ram_bytes = (mem_mib << 20) as u64;
    let initrd_cap = ram_bytes.min(if initrd_addr_max != 0 {
        initrd_addr_max + 1
    } else {
        0x37FF_FFFF
    });
    let initrd_gpa = initrd_cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + payload.len() as u64).then_some((initrd_gpa, initrd.len()));
    let cmd = command_line.as_bytes();

    let res = unsafe {
        run_guest_sliced_ex(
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
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: u32::MAX,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: Some((reservation, None)),
                venus_lease: None,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                if let Some((gpa, _)) = initrd_premap {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                write_mp_tables_to_guest(mem, &mp_tables);
                write_linux_e820(mem, BOOT_PARAMS_GPA, false);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: initrd_premap,
                storage_service: Some((service, slots)),
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: None,
                ..Default::default()
            },
        )
        .await?
    };
    let tail_s = res.serial_out.len().saturating_sub(1024);
    crate::kprintln!(
        "[storage-service] exited gen={} exit={:#x} serial='{}'",
        generation,
        res.exit_code,
        alloc::string::String::from_utf8_lossy(&res.serial_out[tail_s..]).trim_end(),
    );
    Ok(())
}

/// Boots a warm Shared Container Host VM for `share_group` running `/mnt/cranos_zygote`
/// so apps configured with `+share=<group>` spawn via Linux CoW `fork()` in `<50 ms`.
pub async fn run_zygote_group_vm(
    group: &str,
    image: &str,
    use_venus: bool,
    use_web: bool,
    id: cranos_runtime::surface::Binding,
) -> Result<(), String> {
    let entry = cranos_runtime::linux_app::Entry::new(
        String::from(image),
        String::from("zygote"),
        format_joined_3("Shared: ", group, ""),
        use_web,
        false,
        false,
        None,
        if use_venus {
            Some(cranos_runtime::render::Backend::Venus)
        } else {
            None
        },
        false,
        false,
        None,
        None,
        None,
        0, // dynamic auto RAM
        0, // dynamic auto vCPUs
    )
    .and_then(|e| e.with_policy(true, Vec::new(), Some(String::from(group))))
    .map_err(String::from)?;
    let host_caps = cranos_runtime::zygote::ZygoteHostCaps::from_entry(&entry);
    let _guard =
        crate::zygote_bridge::register_group_vm(group, image, id, host_caps, false, false)?;
    run_installed_with_handoff(&entry, id, None).await
}

/// Boots a real 64-bit Linux kernel + initramfs in 1-vCPU sparse mode and captures a
/// SHA-256-verified `CRANSNP2` [`crate::vm_snapshot_host::LiveVmSnapshot`] when guest
/// userspace invokes `VMMCALL(HC_SNAPSHOT_READY)`.
pub async fn capture_linux_snapshot_http(
    name: &str,
    kernel_path: Option<&str>,
    initrd_path: Option<&str>,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    timeout_ms: u64,
) -> Result<String, String> {
    let _caps = require_svm_caps()?;
    let kpath = match kernel_path {
        Some(p) if !p.is_empty() => p,
        _ => guest_kernel::OWN,
    };
    let ipath = match initrd_path {
        Some(p) if !p.is_empty() => p,
        _ => "/EFI/cranos/SNAPINIT.CPO",
    };
    let t_start = crate::cpu::now_nanos();
    let (bzimage, _) = read_guest_kernel(kpath).await?;
    let (initrd, _) = read_vm_boot_asset(ipath, MAX_INITRD_BYTES).await?;
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage for snapshot capture"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated Linux bzImage payload"));
    }
    let payload = &bzimage[payload_off..];
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let blk_ro = match blk_ro_path {
        Some(p) if !p.is_empty() => {
            crate::svm_mmio::BlkBacking::File(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let mem_mib = mem_mib.clamp(192, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB);
    crate::cpu::final_rate().await;
    let calibrated_lpj = (crate::cpu::tsc_hz() / 250).clamp(1_000_000, 100_000_000);
    let mut raw_cmdline = String::with_capacity(256);
    write_snapshot_capture_cmdline_into(
        &mut raw_cmdline,
        calibrated_lpj,
        crate::cpu::tsc_hz() / 1000,
    );
    let command_line = guest_kernel::command_line(kpath, &raw_cmdline)?;
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let ram_bytes_est = (mem_mib << 20).div_ceil(2 << 20) * (2 << 20);
    let cap = GuestRamLayout::new(ram_bytes_est)
        .low_bytes()
        .min(if initrd_addr_max != 0 {
            initrd_addr_max + 1
        } else {
            0x37FF_FFFF
        });
    let initrd_gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + payload.len() as u64).then_some((initrd_gpa, initrd.len()));

    let res = unsafe {
        run_guest_sliced_ex(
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
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 8_000_000,
                deadline_ns: Some(
                    crate::cpu::now_nanos()
                        .saturating_add(timeout_ms.clamp(1_000, 180_000) * 1_000_000),
                ),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                if let Some((gpa, _)) = initrd_premap {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                write_linux_e820(mem, BOOT_PARAMS_GPA, false);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: initrd_premap,
                storage_service: None,
                snapshot_capture: Some(String::from(name)),
                smp_snapshot_capture: None,
                snapshot_restore: None,
                ..Default::default()
            },
        )
        .await?
    };

    let total_ms = crate::cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
    let snap = crate::vm_snapshot_host::get_snapshot(name)
        .ok_or_else(|| format_snapshot_missing_err(name, res.exit_code, &res.serial_out))?;
    let cookie_gpa = snap
        .manifest
        .platform
        .as_ref()
        .map_or(0u64, |p| p.cookie_gpa);
    let vcpu_rip = snap.manifest.vcpus.first().map_or(0u64, |v| v.rip);
    let mut out = String::with_capacity(256 + res.serial_out.len().min(1024));
    write_snapshot_capture_json_into(
        &mut out,
        &SnapshotCaptureJsonView {
            name: &snap.name,
            total_ms,
            capture_us: res.captured_snapshot_us,
            chunks: snap.chunk_frames.len(),
            footprint_mib: snap.chunk_frames.len() * 2,
            ram_mib: snap.manifest.mem_mib as usize,
            cookie_gpa,
            vcpu_rip,
            exits: u64::from(res.total_exits),
            serial_out: &res.serial_out,
        },
    );
    Ok(out)
}

/// Restores a real 64-bit Linux `CRANSNP2` snapshot via sub-millisecond hardware 2 MiB AMD NPT
/// CoW fork (optionally round-tripping through `CRANDSK2` persistent disk format first), injects
/// a fresh per-clone [`cranos_runtime::vm_snapshot::SnapshotCookie`], runs the clone to shutdown,
/// and verifies the original immutable snapshot chunks remain 100% unmodified.
pub async fn restore_linux_snapshot_http(
    name: &str,
    open_url: &str,
    open_file: &str,
    blk_ro_path: Option<&str>,
    disk_roundtrip: bool,
    timeout_ms: u64,
) -> Result<String, String> {
    let orig_snap = crate::vm_snapshot_host::get_snapshot(name)
        .ok_or_else(|| format_joined_3("unknown snapshot '", name, "'"))?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);
    let tsc_to_us = |dt: u64| -> u64 { ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64 };

    let mut disk_bytes_len = 0usize;
    let mut disk_encode_us = 0u64;
    let mut disk_decode_us = 0u64;
    let active_snap = if disk_roundtrip {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        let bytes = orig_snap.to_disk_bytes()?;
        disk_encode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0));
        disk_bytes_len = bytes.len();
        let t1 = unsafe { core::arch::x86_64::_rdtsc() };
        let reloaded = crate::vm_snapshot_host::LiveVmSnapshot::from_disk_bytes(&bytes)?;
        disk_decode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t1));
        reloaded
    } else {
        Arc::clone(&orig_snap)
    };

    // The clone must change no chunk of the snapshot.
    let chunks_before = orig_snap.manifest_with_hashes().chunks;
    let restore_gen = orig_snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, open_url, open_file);
    let blk_ro = match blk_ro_path {
        Some(p) if !p.is_empty() => {
            crate::svm_mmio::BlkBacking::File(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib: active_snap.manifest.mem_mib as usize,
                load_gpa: 0x0100_0000,
                entry_gpa: 0x0100_0200,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0,
                linux_gdt: true,
                image: &[],
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 4_000_000,
                deadline_ns: Some(
                    crate::cpu::now_nanos()
                        .saturating_add(timeout_ms.clamp(1_000, 180_000) * 1_000_000),
                ),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_| {},
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: None,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: Some((Arc::clone(&active_snap), cookie.clone())),
                ..Default::default()
            },
        )
        .await?
    };
    let total_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0));
    if disk_roundtrip {
        orig_snap.clones_spawned.fetch_add(1, Ordering::Relaxed);
        orig_snap.record_cow_faults(res.cow_faults);
    }
    let snapshot_intact = orig_snap.manifest_with_hashes().chunks == chunks_before;

    let ok = res.shutdown == Some(0) && snapshot_intact && !res.timed_out;
    let mut out = String::with_capacity(384 + res.serial_out.len().min(2048));
    write_snapshot_restore_json_into(
        &mut out,
        &SnapshotRestoreJsonView {
            ok,
            name,
            restore_gen,
            fork_us: res.fork_us,
            total_us,
            cow_faults: res.cow_faults,
            demand_faults: res.demand_faults,
            exits: u64::from(res.total_exits),
            shutdown: res.shutdown,
            timed_out: res.timed_out,
            disk_roundtrip,
            disk_bytes: disk_bytes_len,
            disk_encode_us,
            disk_decode_us,
            snapshot_intact,
            epoch_secs: cookie.epoch_secs,
            rng0: cookie.rng64[0],
            serial_out: &res.serial_out,
        },
    );
    Ok(out)
}

pub fn status_json() -> String {
    let c = probe();
    let vendor = core::str::from_utf8(&c.vendor).unwrap_or("unknown");
    let smp_exits = crate::svm_smp::exit_stats_snap();
    let service_exits = service_exit_stats_snap();
    let page_waits = crate::svm_smp::page_waits_snap();
    let vcpu_pool = crate::svm_smp::vcpu_pool_stats_json();
    let storage_service = crate::storage_bridge::status_json();
    let zygote = crate::zygote_bridge::status_json();
    let snapshots = crate::vm_snapshot_host::status_json();
    let cap = 768 + vcpu_pool.len() + storage_service.len() + zygote.len() + snapshots.len();
    let mut out = String::with_capacity(cap);
    write_svm_status_json_into(
        &mut out,
        &SvmStatusView {
            vendor,
            is_amd: c.is_amd,
            svm_supported: c.svm_supported,
            svmdis: c.svmdis,
            svm_lock: c.svm_lock,
            rev: c.rev,
            nasid: c.nasid,
            npt: c.npt,
            lbr_virt: c.lbr_virt,
            nrips: c.nrips,
            vmcb_clean: c.vmcb_clean,
            flush_by_asid: c.flush_by_asid,
            decode_assists: c.decode_assists,
            ready_for_vmrun: c.svm_supported && !c.svmdis && c.npt && c.nasid >= 2,
            vm_arena_used_bytes: mem::vm_arena_used_bytes(),
            sparse_guest_ram_bytes: mem::sparse_guest_ram_bytes(),
            probe_runs: PROBE_RUNS.load(Ordering::Relaxed),
            last_exit_code: LAST_EXIT_CODE.load(Ordering::Relaxed),
            last_guest_rax: LAST_GUEST_RAX.load(Ordering::Relaxed),
            last_window_w: LAST_WINDOW_W.load(Ordering::Relaxed),
            last_window_h: LAST_WINDOW_H.load(Ordering::Relaxed),
            last_window_presents: LAST_WINDOW_PRESENTS.load(Ordering::Relaxed),
            smp_exits,
            service_exits,
            page_waits,
            vcpu_pool_json: &vcpu_pool,
            storage_service_json: &storage_service,
            zygote_json: &zygote,
            vm_snapshots_json: &snapshots,
        },
    );
    out
}
