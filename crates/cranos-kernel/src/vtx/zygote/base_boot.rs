use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{EptPlan, VmcsGuestState, VmxCapabilities};
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_BASE_GPU_COLOR, VTX_LZ2_BASE_SENTINEL, VTX_LZ2_FALLBACK_CHUNKS,
    VTX_LZ2_LINUX_RAM_CHUNKS, VTX_LZ2_READY_BANNER, VTX_LZ2_TOTAL_CHUNKS, VtxLinuxKernelPlan,
    VtxLinuxVirtioBus, VtxLinuxZygoteMeta, VtxPersistedLinuxZygote,
    build_vtx_linux_zygote_initramfs, populate_vtx_linux_fallback_ram,
    vtx_linux_fallback_guest_state,
};
use cranos_runtime::vtx_pci_smp_linux::VtxVirtualIoapic;
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};

use super::super::ept::{EptTable, SparseVmFramesGuard, populate_linux_plan_into_sparse};
use super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::vmx_ops::{
    EMBEDDED_LINUX_KERNEL, VTX_LINUX_VIRTIO_MMIO_GPA, build_vtx_program_zygote_cmdline,
    current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
};

use super::smp_vcpu::{
    Phase20SharedDevices, Phase20WorkerOut, save_smp_lapic_state, syscall_msrs_to_array,
};

pub(in crate::vtx) struct Phase20BaseResult {
    pub(in crate::vtx) real_linux_present: bool,
    pub(in crate::vtx) vcpu_count: u8,
    pub(in crate::vtx) total_chunks: usize,
    pub(in crate::vtx) dma_base_gpa: u64,
    pub(in crate::vtx) vcpu0_host_apic: u32,
    pub(in crate::vtx) vcpu1_host_apic: u32,
    pub(in crate::vtx) both_boot_vcpus_in_vmx: bool,
    pub(in crate::vtx) boot_us: u64,
    pub(in crate::vtx) vcpu0_exits: u32,
    pub(in crate::vtx) vcpu1_exits: u32,
    pub(in crate::vtx) kernel_version: String,
    pub(in crate::vtx) online_cpus: String,
    pub(in crate::vtx) observed_cpu0: u16,
    pub(in crate::vtx) observed_cpu1: u16,
    pub(in crate::vtx) observed_cpu_back: u16,
    pub(in crate::vtx) ready_banner_seen: bool,
    pub(in crate::vtx) ecam_5dev_discovered: bool,
    pub(in crate::vtx) base_console_ok: bool,
    pub(in crate::vtx) base_portal_ok: bool,
    pub(in crate::vtx) base_portal_traversal_blocked: bool,
    pub(in crate::vtx) gpu_crc_base: u32,
    pub(in crate::vtx) console_msix_base: u64,
    pub(in crate::vtx) portal_msix_base: u64,
    pub(in crate::vtx) bundle: Vec<u8>,
    pub(in crate::vtx) persist_us: u64,
    pub(in crate::vtx) persist_compression_ratio_x100: u32,
    pub(in crate::vtx) persist_zero_pages_elided: u32,
    pub(in crate::vtx) persist_nonzero_ram_pages: u32,
}

pub(in crate::vtx) fn boot_and_persist_linux_zygote(
    caps: VmxCapabilities,
    mp_plan: VtxParallelPlan,
) -> Result<Phase20BaseResult, String> {
    let real_linux_present = !EMBEDDED_LINUX_KERNEL.is_empty();
    let vcpu_count: u8 = if real_linux_present { 2 } else { 1 };
    let initrd = if real_linux_present {
        build_vtx_linux_zygote_initramfs()
    } else {
        Vec::new()
    };
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = build_vtx_program_zygote_cmdline(tsc_khz, true);
    let linux_ram_bytes = if real_linux_present {
        VTX_LZ2_LINUX_RAM_CHUNKS * (PAGE_2M as usize)
    } else {
        PAGE_2M as usize
    };
    let kplan = VtxLinuxKernelPlan::plan(
        if real_linux_present {
            Some(EMBEDDED_LINUX_KERNEL)
        } else {
            None
        },
        initrd.len(),
        &cmdline_text,
        linux_ram_bytes,
        vcpu_count,
    )
    .map_err(|e| format!("Phase 20 VtxLinuxKernelPlan failed: {e:?}"))?;

    let total_chunks = if real_linux_present {
        VTX_LZ2_TOTAL_CHUNKS
    } else {
        VTX_LZ2_FALLBACK_CHUNKS
    };
    let sparse = SparseVmFramesGuard::acquire(total_chunks)?;

    let bsp_guest_state = if real_linux_present {
        let bp = kplan
            .boot_plan
            .as_ref()
            .ok_or_else(|| String::from("missing real Linux boot_plan"))?;
        populate_linux_plan_into_sparse(
            bp,
            EMBEDDED_LINUX_KERNEL,
            &initrd,
            &cmdline_text,
            &sparse,
            2,
        )?;
        VmcsGuestState::identity_long_mode_64(
            &caps,
            bp.pml4_gpa,
            bp.gdt_gpa,
            bp.tss_gpa,
            bp.entry_gpa,
            bp.initial_rsp,
        )
        .map_err(|e| format!("Phase 20 BSP Linux VMCS failed: {e:?}"))?
    } else {
        let mut fb = alloc::vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * (PAGE_2M as usize)];
        populate_vtx_linux_fallback_ram(&mut fb, 1)
            .map_err(|e| format!("Phase 20 fallback RAM failed: {e:?}"))?;
        if !sparse.write_gpa(0, &fb) {
            return Err(String::from("Phase 20 failed copying fallback RAM"));
        }
        vtx_linux_fallback_guest_state(&caps)
            .map_err(|e| format!("Phase 20 fallback VMCS failed: {e:?}"))?
    };

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 EPT plan failed: {e:?}"))?;
    let shared_ept = EptTable::from_plan(&caps, &ept_plan)?;
    let shared_eptp = shared_ept.eptp();

    let mut vmod = VtxLinuxVirtioBus::new(
        sparse.total_bytes(),
        kplan.dma_base_gpa,
        [0x52, 0x54, 0x00, 0x20, 0x00, 0x01],
    );
    let (ecam_5dev_discovered, gpu_crc_base) = {
        let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
        let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
        let disc = vmod.configure_all_dma_rings(0, &mut r, &mut w);
        let (crc, _) = vmod
            .submit_gpu_frame_ring(1, true, VTX_LZ2_BASE_GPU_COLOR, &mut r, &mut w)
            .ok_or_else(|| String::from("Phase 20 base VirtIO-GPU frame failed"))?;
        (disc, crc)
    };

    let smp_guest = SpinMutex::new(
        VtxSmpGuest::new(usize::from(vcpu_count))
            .map_err(|e| format!("Phase 20 VtxSmpGuest failed: {e:?}"))?,
    );
    let shared_devs = SpinMutex::new(Phase20SharedDevices {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk_mmio: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        ioapic: VtxVirtualIoapic::new(0),
        vmod,
    });

    let boot_params_gpa = kplan.boot_plan.as_ref().map_or(0, |bp| bp.boot_params_gpa);
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let checkpoint_hit = AtomicBool::new(false);
    let abort_boot = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<Phase20WorkerOut>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let boot_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if real_linux_present && worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_boot.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                host_apic_id,
                exits: 0,
                vcpu_snap: None,
                ckpt: None,
                error: Some(msg),
            });
        };
        if let Err(e) = ensure_current_core_tss_for_vmx() {
            fail(e);
            return;
        }
        if let Err(e) = ensure_ap_vmx_feature_control() {
            fail(e);
            return;
        }
        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(e) => {
                fail(format!("Phase 20 vCPU {vcpu_idx} VMXON failed: {e}"));
                return;
            }
        };
        if real_linux_present {
            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(format!("Phase 20 vCPU {vcpu_idx} VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            both_in_vmx.store(true, Ordering::Release);
        }

        if vcpu_idx == 0 {
            if let Err(e) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
            if real_linux_present {
                core_vcpu.regs.rsi = boot_params_gpa;
            }
        } else {
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if checkpoint_hit.load(Ordering::Acquire) {
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(Phase20WorkerOut {
                        host_apic_id,
                        exits: 0,
                        vcpu_snap: None,
                        ckpt: None,
                        error: Some(String::from(
                            "Linux reached checkpoint without waking CPU 1",
                        )),
                    });
                    return;
                }
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Phase 20 vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(e) => {
                    drop(core_vcpu);
                    fail(format!("Phase 20 AP SIPI state failed: {e:?}"));
                    return;
                }
            };
            if let Err(e) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
        }

        let res = core_vcpu.run_linux_zygote_vcpu(
            vcpu_idx as u8,
            vcpu_count,
            &sparse,
            &smp_guest,
            &shared_devs,
            &checkpoint_hit,
            &abort_boot,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, snap, ckpt)) => {
                *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                    host_apic_id,
                    exits,
                    vcpu_snap: snap,
                    ckpt,
                    error: None,
                });
            }
            Err(e) => fail(e),
        }
    });
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

    let res0 = outcomes[0]
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 20 vCPU 0 produced no outcome"))?;
    if let Some(err) = res0.error {
        let tail = {
            let d = shared_devs.lock();
            let s = String::from_utf8_lossy(d.bus.serial_bytes());
            String::from(&s[s.len().saturating_sub(300)..])
        };
        return Err(format!(
            "Phase 20 vCPU 0 failed: {err}; serial_tail={tail:?}"
        ));
    }
    let ckpt = res0
        .ckpt
        .ok_or_else(|| String::from("Phase 20 vCPU 0 missed CHECKPOINT VMCALL"))?;

    let (vcpu1_host_apic, vcpu1_exits, vcpu1_snap_opt) = if real_linux_present {
        let res1 = outcomes[1]
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 vCPU 1 produced no outcome"))?;
        if let Some(err) = res1.error {
            return Err(format!("Phase 20 vCPU 1 failed: {err}"));
        }
        (res1.host_apic_id, res1.exits, res1.vcpu_snap)
    } else {
        (0, 0, None)
    };

    let (
        ready_banner_seen,
        base_console_ok,
        console_msix_base,
        portal_msix_base,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob,
    ) = {
        let d = shared_devs.lock();
        let serial_str = String::from_utf8_lossy(d.bus.serial_bytes());
        let con_str = String::from_utf8_lossy(d.vmod.console.tx_bytes());
        let ready_str = core::str::from_utf8(VTX_LZ2_READY_BANNER)
            .unwrap_or("")
            .trim();
        let ready_ok = if real_linux_present {
            serial_str.contains(ready_str) && con_str.contains(ready_str)
        } else {
            con_str.contains(ready_str)
        };
        (
            ready_ok,
            con_str.contains(ready_str) && d.vmod.console_msix_deliveries >= 1,
            d.vmod.console_msix_deliveries,
            d.vmod.portal_msix_deliveries,
            d.bus.capture_snapshot().encode(),
            d.bus.pic_uart_extended_state(),
            d.blk_mmio.capture_snapshot().encode(),
            d.vmod.encode_snapshot(),
        )
    };

    let mut vcpu_blobs = Vec::with_capacity(usize::from(vcpu_count));
    let mut lapic_states = Vec::with_capacity(usize::from(vcpu_count));
    vcpu_blobs.push(ckpt.vcpu_snap.encode());
    lapic_states.push(save_smp_lapic_state(0));
    if real_linux_present {
        let snap1 = vcpu1_snap_opt
            .ok_or_else(|| String::from("Phase 20 vCPU 1 missing CRNVTXS1 snapshot"))?;
        vcpu_blobs.push(snap1.encode());
        lapic_states.push(save_smp_lapic_state(1));
    }

    let meta = VtxLinuxZygoteMeta {
        real_linux: real_linux_present,
        kernel_version: ckpt.kernel_version.clone(),
        online_cpus: ckpt.online_cpus.clone(),
        vcpu_blobs,
        lapic_states,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob,
        syscall_msrs: syscall_msrs_to_array(ckpt.syscall_msrs),
        shadow_msrs: ckpt.shadow_msrs,
        checkpoint_buf_va: ckpt.buf_va,
        checkpoint_buf_gpa: ckpt.buf_gpa,
        checkpoint_sentinel: VTX_LZ2_BASE_SENTINEL,
        checkpoint_cpl: ckpt.checkpoint_cpl,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        sparse.total_bytes(),
        kplan.dma_base_gpa,
        |page_idx, dst| sparse.read_gpa(u64::from(page_idx) * PAGE_4K, dst),
    )
    .map_err(|e| format!("Phase 20 CRNVTXL2 encode failed: {e:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    // Destroy ALL base guest frames and EPT tables before returning (caller checks arena_bytes_mid == 0).
    drop(shared_ept);
    drop(shared_devs);
    drop(sparse);

    Ok(Phase20BaseResult {
        real_linux_present,
        vcpu_count,
        total_chunks,
        dma_base_gpa: kplan.dma_base_gpa,
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic,
        both_boot_vcpus_in_vmx: both_in_vmx.load(Ordering::Acquire),
        boot_us,
        vcpu0_exits: res0.exits,
        vcpu1_exits,
        kernel_version: ckpt.kernel_version,
        online_cpus: ckpt.online_cpus,
        observed_cpu0: ckpt.observed_cpu0,
        observed_cpu1: ckpt.observed_cpu1,
        observed_cpu_back: ckpt.observed_cpu_back,
        ready_banner_seen,
        ecam_5dev_discovered,
        base_console_ok,
        base_portal_ok: ckpt.base_portal_ok,
        base_portal_traversal_blocked: ckpt.base_portal_traversal_blocked,
        gpu_crc_base,
        console_msix_base,
        portal_msix_base,
        bundle,
        persist_us,
        persist_compression_ratio_x100: stats.compression_ratio_x100,
        persist_zero_pages_elided: stats.zero_pages_elided,
        persist_nonzero_ram_pages: stats.nonzero_ram_pages,
    })
}
