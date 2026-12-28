use alloc::string::String;
use alloc::vec::Vec;

use crate::mem;
use crate::read_later::read_later;
use crate::ring0;
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    build_linux_workspace_cmdline, format_fs_read_err, format_joined_5,
    format_workspace_decode_err, with_gpu_service_cmdline_bytes,
};

use super::guest_run::*;
use super::hw::*;
use super::hypercalls::*;
use super::linux_base;
use super::linux_launch::*;
use super::vm_exec::*;
use cranos_runtime::guest::Window;

pub(crate) const GRAPHICS_KERNEL_PATH: &str = "vol0:/boot/vmlinuz-linux-lts";

pub(crate) const GRAPHICS_IMAGE: &str = "vol0:/cranos/gpu-service.img";

pub(super) static OWN_KERNEL: &[u8] = include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));

pub(super) const OWN_KERNEL_ID: &str = env!("CRANOS_GUEST_KERNEL_ID");

pub(super) enum KernelImage {
    Own(&'static [u8]),
    Read(alloc::sync::Arc<Vec<u8>>),
}

impl core::ops::Deref for KernelImage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Own(bytes) => bytes,
            Self::Read(bytes) => bytes,
        }
    }
}

pub(super) fn own_kernel() -> Result<KernelImage, String> {
    if OWN_KERNEL.is_empty() {
        Err(guest_kernel::MISSING.into())
    } else {
        Ok(KernelImage::Own(OWN_KERNEL))
    }
}

pub(super) async fn read_guest_kernel(name: &str) -> Result<(KernelImage, bool), String> {
    if name == guest_kernel::OWN {
        return own_kernel().map(|kernel| (kernel, true));
    }
    let (bytes, cached) = read_vm_boot_asset(name, MAX_BZIMAGE_BYTES).await?;
    Ok((KernelImage::Read(bytes), cached))
}

pub(super) struct CachedBootAsset {
    pub(super) path: String,
    pub(super) bytes: alloc::sync::Arc<Vec<u8>>,
}

pub(super) static BOOT_ASSET_CACHE: crate::sync::SpinMutex<Vec<CachedBootAsset>> =
    crate::sync::SpinMutex::new(Vec::new());

pub(super) fn is_cacheable_boot_asset(path: &str) -> bool {
    path == GRAPHICS_KERNEL_PATH || path.ends_with("/CRANOSBL.CPO")
}

pub(super) async fn read_vm_boot_asset(
    path: &str,
    max: usize,
) -> Result<(alloc::sync::Arc<Vec<u8>>, bool), String> {
    let cacheable = is_cacheable_boot_asset(path);
    if cacheable {
        let guard = BOOT_ASSET_CACHE.lock();
        if let Some(hit) = guard
            .iter()
            .find(|e| e.path == path && e.bytes.len() <= max)
        {
            return Ok((alloc::sync::Arc::clone(&hit.bytes), true));
        }
    }
    let esp_path = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"));
    let bytes = if esp_path.is_some() || !path.contains(':') {
        crate::fat32::read_complete_later(esp_path.unwrap_or(path), max)
            .await
            .map_err(|e| format_fs_read_err("fat32", path, e))?
    } else {
        crate::read_later::ext4_file(path, max)
            .await
            .map_err(|e| format_fs_read_err("ext4", path, e))?
    };
    let arc = alloc::sync::Arc::new(bytes);
    if cacheable {
        let mut guard = BOOT_ASSET_CACHE.lock();
        if !guard.iter().any(|e| e.path == path) {
            if guard.len() >= 4 {
                guard.remove(0);
            }
            guard.push(CachedBootAsset {
                path: String::from(path),
                bytes: alloc::sync::Arc::clone(&arc),
            });
        }
    }
    Ok((arc, false))
}

pub(super) const SOFTWARE_GPU_SERVICE: &str = "vol0:/cranos/software-gpu-service.img";

pub(super) async fn await_gsp_init_idle() {
    let deadline = crate::cpu::now_nanos().saturating_add(15_000_000_000);
    while crate::nvgpu::is_initializing() && crate::cpu::now_nanos() < deadline {
        let mut yielded = false;
        core::future::poll_fn(|_| {
            if core::mem::replace(&mut yielded, true) {
                core::task::Poll::Ready(())
            } else {
                core::task::Poll::Pending
            }
        })
        .await;
    }
}

/// Cooperatively boots the single on-demand Linux GPU-service micro-VM owning the physical RTX
/// slot via AMD-Vi + PCIe passthrough + `0xD000_5000` (`virtio-console`, IRQ 3).
pub async fn run_gpu_service_vm(instance_id: u64) -> Result<(), String> {
    if crate::gpu_bridge::is_service_stopping_for(instance_id) {
        return Ok(());
    }
    if !crate::smp::lapic_timer_ready() {
        return Err(String::from(
            "GPU-service micro-VM requires host LAPIC preemption timer",
        ));
    }
    if crate::iommu::is_quarantined() {
        return Err(String::from(
            "AMD-Vi GPU domain is quarantined until reboot",
        ));
    }
    // An image with a processor driver works without a card.
    let software = || crate::ext4::OpenFile::open(SOFTWARE_GPU_SERVICE).ok();
    let (card, software) = match crate::iommu::probe_ivrs() {
        Ok(info) => (Some(info), None),
        Err(why) => (None, Some(software().ok_or(why)?)),
    };
    if card.is_some() {
        await_gsp_init_idle().await;
        let was_native = crate::nvgpu::is_ready();
        let t_unload = crate::cpu::now_nanos();
        crate::nvgpu_qwen4::unload_active();
        let _ = crate::nvgpu::unload_gsp()?;
        if was_native {
            let unload_ms = crate::cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;
            crate::kprintln!(
                "[gpu-handoff] target=gpu-service native_gsp_unload_ms={}",
                unload_ms
            );
        }
        crate::vram_arbiter::reset_gop_scratch();
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::reset_gr_fault();
    }

    let assets_start_ns = crate::cpu::now_nanos();
    let (bzimage, k_cached) = read_guest_kernel(GRAPHICS_KERNEL_PATH).await?;
    let (initrd, i_cached) =
        read_vm_boot_asset("/EFI/cranos/CRANOSBL.CPO", MAX_INITRD_BYTES).await?;
    let assets_ms = crate::cpu::now_nanos().saturating_sub(assets_start_ns) / 1_000_000;
    crate::kprintln!(
        "[guest-boot-ms] role=gpu-service assets_ms={} kernel_cached={} initrd_cached={}",
        assets_ms,
        k_cached,
        i_cached,
    );
    let image = software.map_or_else(
        || {
            crate::ext4::OpenFile::open(GRAPHICS_IMAGE)
                .map_err(|e| format_joined_5("open ", GRAPHICS_IMAGE, ": ", e, ""))
        },
        Ok,
    )?;
    let blk_ro_file = crate::svm_mmio::GuestDiskFile::ext4(image);

    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage"));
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
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let passthrough_funcs = card
        .as_ref()
        .map(|info| cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(&info.gpu_funcs))
        .transpose()?;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
    let arena_cap = crate::mem::model_arena_cap_range().1;
    let service_mem_mib = if arena_cap >= (16 << 30) {
        3072
    } else if arena_cap >= (8 << 30) {
        2048
    } else {
        1024
    };
    let total_aps = crate::svm_smp::shared_pool_capacity_aps();
    let target_svc_vcpus = cranos_runtime::mp_table::gpu_service_vcpu_count(total_aps);
    let _dedicated_claim = if target_svc_vcpus >= 1 {
        Some(crate::svm_smp::reclaim_pool_aps_for_dedicated(target_svc_vcpus).await)
    } else {
        None
    };
    let svc_smp_handles: Vec<crate::smp::ApHandle> = if target_svc_vcpus >= 2
        && crate::svm_smp::try_acquire_smp_slot_for(crate::svm_smp::SmpSlot::GpuService)
    {
        let mut handles = Vec::with_capacity(target_svc_vcpus);
        for _ in 0..target_svc_vcpus {
            if let Some(h) = crate::smp::alloc_dedicated_ap() {
                handles.push(h);
            } else {
                break;
            }
        }
        if handles.len() >= 2 {
            crate::kprintln!(
                "[gpu-service] launching {}-vCPU SMP micro-VM on dedicated APs (vcpu0_apic={}, phys_cores={})",
                handles.len(),
                handles[0].apic_id,
                crate::smp::physical_cores(),
            );
            handles
        } else {
            for h in handles {
                crate::smp::cancel_unstarted_ap(h);
            }
            crate::svm_smp::release_smp_slot_for(crate::svm_smp::SmpSlot::GpuService);
            Vec::new()
        }
    } else {
        Vec::new()
    };
    drop(_dedicated_claim);
    let use_smp = svc_smp_handles.len() >= 2;
    let mp_tables = if use_smp {
        let leaf1 = ring0::cpuid_read(1, 0);
        Some(cranos_runtime::mp_table::build_mp_tables(
            svc_smp_handles.len(),
            leaf1.0,
            leaf1.3 | (1 << 9),
        )?)
    } else {
        None
    };
    crate::cpu::final_rate().await;
    let mut cmd_buf = [0u8; 1024];
    let cmd_len = with_gpu_service_cmdline_bytes(
        GPU_SERVICE_LINUX_CMDLINE,
        use_smp,
        crate::cpu::tsc_hz() / 1000,
        |b| {
            let n = b.len().min(1023);
            cmd_buf[..n].copy_from_slice(&b[..n]);
            n
        },
    );
    let cmd = &cmd_buf[..cmd_len];
    let (blk_ro, dedicated_ap, smp_vcpus) = if use_smp {
        AP_GPU_BLK_CHANNEL.reset();
        (
            blk_ro_file.proxy(&AP_GPU_BLK_CHANNEL, false),
            None,
            Some((
                crate::svm_smp::SmpVcpuReservation::new_for_slot(
                    crate::svm_smp::SmpSlot::GpuService,
                    svc_smp_handles,
                ),
                Some(blk_ro_file),
            )),
        )
    } else if let Some(ap_apic_id) = crate::smp::dedicated_ap_apic_id() {
        AP_GPU_BLK_CHANNEL.reset();
        crate::kprintln!(
            "[gpu-service] launching on dedicated AP core (apic_id={ap_apic_id}, phys_cores={})",
            crate::smp::physical_cores(),
        );
        (
            blk_ro_file.proxy(&AP_GPU_BLK_CHANNEL, true),
            Some((ap_apic_id, blk_ro_file)),
            None,
        )
    } else {
        (crate::svm_mmio::BlkBacking::File(blk_ro_file), None, None)
    };
    if crate::gpu_bridge::is_service_stopping_for(instance_id) {
        return Ok(());
    }
    crate::gpu_bridge::reset_service_serial();
    let res = unsafe {
        run_guest_sliced(
            GuestLaunch {
                mem_mib: service_mem_mib,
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
                deadline_ns: None,
                gpu_iommu: card.as_ref(),
                pci_passthrough: passthrough_funcs
                    .as_ref()
                    .map(|funcs| PciPassthroughMode::BareMetal(funcs)),
                gpu_service_ctrl: true,
                direct_gpu: false,
                dedicated_ap,
                smp_vcpus,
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
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x210, 0xFF);
                let lf = core::ptr::read_volatile((gbase + BOOT_PARAMS_GPA + 0x211) as *const u8);
                wr_u8(gbase + BOOT_PARAMS_GPA, 0x211, lf | 0x80);
                wr_u16(gbase + BOOT_PARAMS_GPA, 0x224, 0xFE00);
                wr_u32(gbase + BOOT_PARAMS_GPA, 0x228, CMDLINE_GPA as u32);
                let cap = GuestRamLayout::new(ram_bytes)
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
                }
                let lin = GuestMemTable::linear(gbase, ram_bytes);
                if let Some(ref mp) = mp_tables {
                    write_mp_tables_to_guest(&lin, mp);
                }
                write_linux_e820(&lin, BOOT_PARAMS_GPA, true);
                let clen = cmd.len().min(1023);
                core::ptr::copy_nonoverlapping(
                    cmd.as_ptr(),
                    (gbase + CMDLINE_GPA) as *mut u8,
                    clen,
                );
                wr_u8(gbase + CMDLINE_GPA, clen, 0);
            },
            |_, _| {},
            true,
            None,
        )
        .await?
    };
    if !crate::gpu_bridge::is_service_stopping() {
        let tail_start = res.serial_out.len().saturating_sub(1024);
        let tail = alloc::string::String::from_utf8_lossy(&res.serial_out[tail_start..]);
        crate::kprintln!(
            "[gpu-service] exited early exit={:#x} total_exits={} serial_tail={}",
            res.exit_code,
            res.total_exits,
            tail.trim_end(),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
        builder_cache,
        builder_toolchain,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
) -> Result<VmExecOutput, String> {
    workspace_job_ex(
        kernel_path,
        initrd_path,
        blk_ro_path,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
    )
    .await
}

pub(super) fn workspace_files(
    ws_disk: &[u8],
    res: &GuestRunResult,
    label: Option<&str>,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if res.captured_snapshot_us > 0 && res.shutdown == Some(0) {
        return Ok(alloc::vec![(
            String::from(".vm_status.txt"),
            b"0\n".to_vec()
        )]);
    }
    match res.exhausted {
        Some(stop) => Err(stop.reason(label, crate::cpu::tsc_hz())),
        None if label.is_some() => cranos_runtime::builder::decode_application(ws_disk, res.shutdown),
        None => cranos_runtime::builder::decode_output(ws_disk, res.shutdown),
    }
    .map_err(|e| {
        let serial_s = res.serial_out.len().saturating_sub(512);
        let serial_tail = alloc::string::String::from_utf8_lossy(&res.serial_out[serial_s..]);
        let trimmed_serial = serial_tail.trim();
        crate::kprintln!(
            "[guest-vm] decode_output err='{e}' exit={:#x} info1={:#x} info2={:#x} rip={:#x} exits={} serial_tail='{}'",
            res.exit_code,
            res.exit_info1,
            res.exit_info2,
            res.guest_rip,
            res.total_exits,
            serial_tail.trim_end(),
        );
        // The desktop shows the first line to the user of an application.
        if label.is_some() {
            return e;
        }
        let arena_after = mem::vm_arena_used_bytes();
        format_workspace_decode_err(e, arena_after, trimmed_serial)
    })
}

/// The guest tools of this kernel. A program guest takes them over the copies in its image.
pub static GUEST_TOOLS: cranos_runtime::guest_tools::GuestTools =
    cranos_runtime::guest_tools::GuestTools::new(include_bytes!(env!("CRANOS_GUEST_TOOLS_FILE")));

#[allow(clippy::too_many_arguments)]
pub(super) async fn workspace_job_ex(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn workspace_job_with_blk(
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
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        preopened_blk_ro,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
        None,
        None,
    )
    .await
}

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
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage"));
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
    let min_mib = ((0x0400_0000usize + initrd.len()) >> 20).max(128);
    let mem_mib = mem_mib.clamp(min_mib, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB);
    let max_exits = max_exits.clamp(10_000, 20_000_000);
    let disk_bytes = cranos_runtime::builder::required_workspace_disk_mib(files, disk_mib) << 20;
    let mut ws_disk = alloc::vec![0u8; disk_bytes];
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
        pack_crws_disk(&inputs, &mut ws_disk)?;
    } else {
        pack_crws_disk(files, &mut ws_disk)?;
    }
    cranos_runtime::checkpoint().await;

    // Non-IOMMU multi-vCPU containers run on the shared preemptive AP vCPU pool across all
    // `MAX_SMP_APP_SLOTS` concurrent containers; Direct-GPU containers reserve pinned APs for
    // physical RTX MSI routing (reclaiming from the pool if needed).
    let direct_gpu = direct_gpu_hw.is_some();
    let _dedicated_claim = if requested_vcpus >= 2 && direct_gpu {
        Some(crate::svm_smp::reclaim_pool_aps_for_dedicated(requested_vcpus as usize).await)
    } else {
        None
    };
    let smp_reservation: Option<crate::svm_smp::SmpVcpuReservation> = if requested_vcpus >= 2
        && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
    {
        if direct_gpu {
            let avail = crate::smp::available_dedicated_aps();
            let target_n =
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, avail);
            let mut handles = Vec::new();
            if target_n >= 2 {
                for _ in 0..target_n {
                    if let Some(h) = crate::smp::alloc_dedicated_ap() {
                        handles.push(h);
                    } else {
                        break;
                    }
                }
            }
            if handles.len() >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} launching {}-vCPU Direct-GPU guest on dedicated APs (vcpu0_apic={})",
                    slot_idx,
                    handles.len(),
                    handles[0].apic_id,
                );
                Some(crate::svm_smp::SmpVcpuReservation::new_for_slot(
                    crate::svm_smp::SmpSlot::App(slot_idx),
                    handles,
                ))
            } else {
                for h in handles {
                    crate::smp::cancel_unstarted_ap(h);
                }
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        } else {
            let pool_cap = crate::svm_smp::shared_pool_capacity_aps();
            // The stored Linux has a fixed number of processors. They can share the cores of the pool.
            let target_n = if (linux_restore.is_some() || diskless) && pool_cap > 0 {
                requested_vcpus as usize
            } else {
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, pool_cap)
            };
            if target_n >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} {} {}-vCPU Linux guest on shared AP pool (pool_cap={})",
                    slot_idx,
                    if linux_restore.is_some() {
                        "restoring"
                    } else {
                        "launching"
                    },
                    target_n,
                    pool_cap,
                );
                Some(crate::svm_smp::SmpVcpuReservation::new_pooled(
                    slot_idx, target_n,
                ))
            } else {
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        }
    } else {
        None
    };
    drop(_dedicated_claim);
    let use_smp = smp_reservation.is_some();
    let (blk_ro, smp_vcpus) = if let Some(reservation) = smp_reservation {
        let crate::svm_smp::SmpSlot::App(slot_idx) = reservation.slot() else {
            unreachable!("app reservation uses App slot");
        };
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
    let calibrated_lpj = (crate::cpu::tsc_hz() / 250).clamp(1_000_000, 100_000_000);
    let base_cmd = if direct_gpu {
        GPU_SERVICE_LINUX_CMDLINE
    } else if use_smp {
        if is_app {
            PROGRAM_LINUX_CMDLINE
        } else {
            "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on"
        }
    } else if is_app {
        PROGRAM_LINUX_CMDLINE_ONE_CPU
    } else {
        WORKSPACE_LINUX_CMDLINE
    };
    let base_cmd = build_linux_workspace_cmdline(
        base_cmd,
        use_smp,
        calibrated_lpj,
        crate::cpu::tsc_hz() / 1000,
    );
    let mut command_line = guest_kernel::command_line(kernel_path, &base_cmd)?;
    if diskless {
        command_line.push_str(" rdinit=/tools/cranos_snap_wait -- --linux-base");
    }
    let cmd = command_line.as_bytes();
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    let hdr_slice = &bzimage[0x1F1..hdr_copy_end];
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
    let out_files = workspace_files(&ws_disk, &res, label)?;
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
