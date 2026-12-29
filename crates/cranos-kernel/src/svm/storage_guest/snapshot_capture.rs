use alloc::string::String;

use cranos_runtime::guest_kernel;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    SnapshotCaptureJsonView, write_snapshot_capture_json_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_snapshot_missing_err, write_snapshot_capture_cmdline_into,
};

use super::super::guest_run::{RunGuestExtras, run_guest_sliced_ex};
use super::super::hw::{require_svm_caps, write_linux_e820};
use super::super::hypercalls::MAX_INITRD_BYTES;
use super::super::services::{read_guest_kernel, read_vm_boot_asset};
use super::super::vm_exec::GuestLaunch;
use super::boot_params::{BOOT_PARAMS_GPA, CMDLINE_GPA, LOAD_GPA, ParsedBzImage};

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
    let parsed = ParsedBzImage::parse(
        &bzimage,
        "invalid Linux bzImage for snapshot capture",
        "truncated Linux bzImage payload",
    )?;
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
    let ram_bytes_est = (mem_mib << 20).div_ceil(2 << 20) * (2 << 20);
    let cap = GuestRamLayout::new(ram_bytes_est)
        .low_bytes()
        .min(if parsed.initrd_addr_max != 0 {
            parsed.initrd_addr_max + 1
        } else {
            0x37FF_FFFF
        });
    let initrd_gpa = cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + parsed.payload.len() as u64).then_some((initrd_gpa, initrd.len()));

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
                image: parsed.payload,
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
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, parsed.hdr_slice);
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
