use alloc::string::String;
use alloc::vec::Vec;

use crate::ring0;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_5, with_gpu_service_cmdline_bytes,
};

use super::super::guest_run::run_guest_sliced;
use super::super::hw::{
    AP_GPU_BLK_CHANNEL, GPU_SERVICE_LINUX_CMDLINE, wr_u8, wr_u16, wr_u32, write_linux_e820,
    write_mp_tables_to_guest,
};
use super::super::hypercalls::MAX_INITRD_BYTES;
use super::super::vm_exec::{GuestLaunch, PciPassthroughMode};
use super::boot_assets::{
    GRAPHICS_IMAGE, GRAPHICS_KERNEL_PATH, SOFTWARE_GPU_SERVICE, await_gsp_init_idle, parse_bzimage,
    read_guest_kernel, read_vm_boot_asset,
};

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

    let parsed = parse_bzimage(&bzimage)?;
    let payload = parsed.payload;
    let hdr_slice = parsed.hdr_slice;
    let initrd_addr_max = parsed.initrd_addr_max;
    const BOOT_PARAMS_GPA: u64 = 0x0001_0000;
    const CMDLINE_GPA: u64 = 0x0002_0000;
    const LOAD_GPA: u64 = 0x0100_0000;
    let passthrough_funcs = card
        .as_ref()
        .map(|info| cranos_runtime::iommu_domain::primary_flr_passthrough_funcs(&info.gpu_funcs))
        .transpose()?;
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
        let mut raw_handles =
            [None::<crate::smp::ApHandle>; cranos_runtime::mp_table::GPU_SERVICE_MAX_VCPUS];
        let claimed = crate::smp::alloc_dedicated_aps_clustered(target_svc_vcpus, &mut raw_handles);
        let handles: Vec<crate::smp::ApHandle> =
            raw_handles[..claimed].iter().flatten().copied().collect();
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
