use alloc::string::String;
use alloc::vec::Vec;

use crate::mem;
use crate::read_later::read_later;
use crate::ring0;
use cranos_runtime::guest::Window;
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::sparse_ram_disk::SparseRamDisk;

use super::super::guest_run::{RunGuestExtras, run_guest_sliced_ex};
use super::super::hw::{
    VmExecOutput, require_svm_caps, write_linux_e820, write_mp_tables_to_guest,
};
use super::super::hypercalls::MAX_INITRD_BYTES;
use super::super::linux_base;
use super::super::vm_exec::{GuestLaunch, PciPassthroughMode};
use super::boot_assets::{GUEST_TOOLS, parse_bzimage, read_guest_kernel, read_vm_boot_asset};
use super::workspace_api::workspace_files;
use super::workspace_smp::{acquire_workspace_smp_reservation, build_workspace_cmdline};

#[allow(clippy::too_many_arguments)]
pub(super) async fn workspace_job_with_blk_and_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    preopened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    mut smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    let _caps = require_svm_caps()?;
    let assets_start_ns = crate::cpu::now_nanos();
    let (bzimage, k_cached) = read_guest_kernel(kernel_path).await?;
    let (mut initrd, i_cached) = read_vm_boot_asset(initrd_path, MAX_INITRD_BYTES).await?;
    let diskless = smp_snapshot_capture
        .as_ref()
        .is_some_and(|cfg| cfg.app_key == cranos_runtime::linux_base::KEY);
    if diskless
        && (window.is_some()
            || blk_ro_path.is_some()
            || direct_gpu_hw.is_some()
            || !files.is_empty()
            || GUEST_TOOLS.is_empty()
            || requested_vcpus < 2
            || kernel_path != guest_kernel::OWN
            || smp_snapshot_capture.as_ref().unwrap().image != linux_base::identity(&initrd).await)
    {
        return Err(String::from(
            "expected an empty Linux guest with matching boot files",
        ));
    }
    // A matching kept program has already had first choice.
    // A common checkpoint has no mounted disk, so it can use the ordinary workspace
    // protocol, including a file, a Wine command or a shared group's first launch.
    let linux_restore = if let Some(allowed) = linux_affinity {
        if !matches!(window, Some(Window::Application(..)))
            || kernel_path != guest_kernel::OWN
            || direct_gpu_hw.is_some()
            || diskless
        {
            return Err(String::from("invalid Linux clone request"));
        }
        Some(linux_base::restore(&initrd, mem_mib, requested_vcpus, allowed).await?)
    } else {
        None
    };
    crate::vm_snapshot_host::has_room_for_linux(mem_mib)?;
    // A build job has no programs. It keeps the files of its image.
    if linux_restore.is_none() && (window.is_some() || diskless) && !GUEST_TOOLS.is_empty() {
        initrd = alloc::sync::Arc::new(GUEST_TOOLS.append_to(&initrd));
    }
    let assets_ms = crate::cpu::now_nanos().saturating_sub(assets_start_ns) / 1_000_000;
    crate::kprintln!(
        "[{}] role=app kernel={} assets_ms={} kernel_cached={} initrd_cached={}",
        if linux_restore.is_some() {
            "guest-restore-ms"
        } else {
            "guest-boot-ms"
        },
        kernel_path,
        assets_ms,
        k_cached,
        i_cached,
    );
    let mut opened_blk_ro = match (preopened_blk_ro, blk_ro_path) {
        (Some(file), _) => Some(file),
        (None, Some(p)) if !p.is_empty() => {
            Some(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        (None, _) => None,
    };
    if let (Some(file), Some(Window::Application(..)), Some(label)) =
        (&mut opened_blk_ro, &window, label)
    {
        file.begin_start(cranos_runtime::start_reads::key(label))
            .await;
    }
    if !diskless && let Some(cfg) = &smp_snapshot_capture {
        let current = match opened_blk_ro.as_mut() {
            Some(file) => read_later(|| file.snapshot_image()).await,
            None => None,
        };
        if !cfg.image.capture_after_open(current, false)? {
            smp_snapshot_capture = None;
        }
    }
    let parsed = parse_bzimage(&bzimage)?;
    let payload = parsed.payload;
    let hdr_slice = parsed.hdr_slice;
    let initrd_addr_max = parsed.initrd_addr_max;
    let min_mib = ((0x0400_0000usize + initrd.len()) >> 20).max(128);
    let mem_mib = mem_mib.clamp(min_mib, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB);
    let max_exits = max_exits.clamp(10_000, 20_000_000);
    let disk_bytes = cranos_runtime::builder::required_workspace_disk_mib(files, disk_mib) << 20;
    let mut ws_disk = SparseRamDisk::new(disk_bytes);
    // Only start the guest snapshot supervisor if the host can capture this image.
    if smp_snapshot_capture.is_some()
        && let Some(cmd) = capture_command
    {
        let mut inputs = files.to_vec();
        let (_, body) = inputs
            .iter_mut()
            .find(|(path, _)| *path == ".cmd.sh")
            .ok_or("missing command for live snapshot")?;
        *body = cmd.as_bytes();
        ws_disk.pack_workspace(&inputs).map_err(String::from)?;
    } else {
        ws_disk.pack_workspace(files).map_err(String::from)?;
    }
    cranos_runtime::checkpoint().await;

    let direct_gpu = direct_gpu_hw.is_some();
    let smp_reservation = acquire_workspace_smp_reservation(
        requested_vcpus,
        direct_gpu,
        linux_restore.is_some(),
        diskless,
    )
    .await;
    let use_smp = smp_reservation.is_some();
    let (blk_ro, smp_vcpus) = if let Some((slot_idx, reservation)) = smp_reservation {
        let blk = match opened_blk_ro.as_ref() {
            Some(f) => f.proxy(&crate::svm_smp::SMP_APP_BLK_CHANNELS[slot_idx], false),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, Some((reservation, opened_blk_ro.take())))
    } else {
        let blk = match opened_blk_ro.take() {
            Some(f) => crate::svm_mmio::BlkBacking::File(f),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, None)
    };
    let smp_vcpu_count = smp_vcpus.as_ref().map_or(1usize, |(r, _)| r.len());
    if (diskless || linux_restore.is_some()) && smp_vcpu_count != requested_vcpus as usize {
        return Err(String::from("no processor slot for the Linux checkpoint"));
    }
    let mp_tables = if linux_restore.is_none() && smp_vcpu_count >= 2 {
        let leaf1 = ring0::cpuid_read(1, 0);
        Some(cranos_runtime::mp_table::build_mp_tables(
            smp_vcpu_count,
            leaf1.0,
            leaf1.3 | (1 << 9),
        )?)
    } else {
        None
    };

    // Match the TSC rate exposed by SVM. Keep Local APIC enabled when booting SMP or Direct-GPU.
    // Force `x2apic_phys` on SMP guests so Linux routes both IPIs and PCI MSIs using direct
    // physical APIC IDs (`DM = 0`) without requiring an emulated IOMMU IRQ-remapping table.
    // Defer clock wait until immediately before emitting TSC/LPJ parameters or resuming a VM.
    crate::cpu::final_rate().await;
    // Each program guest is a copy of the diskless one. Its kernel keeps this command line. Each letter of a
    // message on the serial port is two exits of the guest.
    let is_app = diskless || matches!(window, Some(Window::Application(..)));
    let command_line = build_workspace_cmdline(kernel_path, direct_gpu, use_smp, is_app, diskless)?;
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let initrd_premap = if linux_restore.is_none() && !direct_gpu && !initrd.is_empty() {
        let clamped_bytes = mem_mib.clamp(4, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB) << 20;
        let ram_bytes_est = clamped_bytes.div_ceil(2 << 20) * (2 << 20);
        let cap = GuestRamLayout::new(ram_bytes_est)
            .low_bytes()
            .min(if initrd_addr_max != 0 {
                initrd_addr_max + 1
            } else {
                0x37FF_FFFF
            });
        let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
        (gpa > LOAD_GPA + payload.len() as u64).then_some((gpa, initrd.len()))
    } else {
        None
    };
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
                blk_rw: crate::svm_mmio::BlkBacking::RamRw(&mut ws_disk),
                console_rx: &[],
                max_exits,
                deadline_ns: None,
                gpu_iommu: direct_gpu_hw.as_ref().map(|(info, _)| info),
                pci_passthrough: direct_gpu_hw
                    .as_ref()
                    .map(|(_, funcs)| PciPassthroughMode::BareMetal(funcs.as_slice())),
                gpu_service_ctrl: false,
                direct_gpu,
                dedicated_ap: None,
                smp_vcpus,
                venus_lease,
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
                let cap = mem.layout().low_bytes().min(if initrd_addr_max != 0 {
                    initrd_addr_max + 1
                } else {
                    0x37FF_FFFF
                });
                let gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
                if gpa > LOAD_GPA + payload.len() as u64 {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                if let Some(ref mp) = mp_tables {
                    write_mp_tables_to_guest(mem, mp);
                }
                write_linux_e820(mem, BOOT_PARAMS_GPA, direct_gpu);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            window,
            RunGuestExtras {
                asked_ns: assets_start_ns,
                demand_premap: initrd_premap,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture,
                snapshot_restore: linux_restore,
                builder_cache,
                builder_toolchain,
            },
        )
        .await?
    };
    let out_files = workspace_files(ws_disk.as_written_bytes(), &res, label)?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    Ok(VmExecOutput {
        exit_code: res.exit_code,
        total_exits: res.total_exits,
        blk_reads: res.virtio_blk_reads,
        arena_bytes_after,
        serial_out: res.serial_out,
        out_files,
    })
}
