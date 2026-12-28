use alloc::string::String;
use alloc::vec::Vec;

use crate::mem;
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{BootLinuxJsonView, write_boot_linux_json_into};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_fs_read_err;

use super::super::guest_run::*;
use super::super::hw::*;
use super::super::hypercalls::*;
use super::super::services::*;
use super::super::vm_exec::*;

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
