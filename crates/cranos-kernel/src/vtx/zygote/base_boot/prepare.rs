use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{EptPlan, VmcsGuestState, VmxCapabilities};
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_BASE_GPU_COLOR, VTX_LZ2_FALLBACK_CHUNKS, VTX_LZ2_LINUX_RAM_CHUNKS,
    VTX_LZ2_TOTAL_CHUNKS, VtxLinuxKernelPlan, VtxLinuxVirtioBus, build_vtx_linux_zygote_initramfs,
    populate_vtx_linux_fallback_ram, vtx_linux_fallback_guest_state,
};
use cranos_runtime::vtx_pci_smp_linux::VtxVirtualIoapic;
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};

use crate::cpu;
use crate::sync::SpinMutex;
use crate::vtx::ept::{EptTable, SparseVmFramesGuard, populate_linux_plan_into_sparse};
use crate::vtx::vmx_ops::{
    EMBEDDED_LINUX_KERNEL, VTX_LINUX_VIRTIO_MMIO_GPA, build_vtx_program_zygote_cmdline,
};

use super::super::smp_vcpu::Phase20SharedDevices;

pub(super) struct PreparedZygoteBase {
    pub(super) real_linux_present: bool,
    pub(super) vcpu_count: u8,
    pub(super) total_chunks: usize,
    pub(super) dma_base_gpa: u64,
    pub(super) boot_params_gpa: u64,
    pub(super) sparse: SparseVmFramesGuard,
    pub(super) bsp_guest_state: VmcsGuestState,
    pub(super) shared_ept: EptTable,
    pub(super) ecam_5dev_discovered: bool,
    pub(super) gpu_crc_base: u32,
    pub(super) smp_guest: SpinMutex<VtxSmpGuest>,
    pub(super) shared_devs: SpinMutex<Phase20SharedDevices>,
}

pub(super) fn prepare_zygote_base(caps: &VmxCapabilities) -> Result<PreparedZygoteBase, String> {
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
            caps,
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
        vtx_linux_fallback_guest_state(caps)
            .map_err(|e| format!("Phase 20 fallback VMCS failed: {e:?}"))?
    };

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 EPT plan failed: {e:?}"))?;
    let shared_ept = EptTable::from_plan(caps, &ept_plan)?;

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

    Ok(PreparedZygoteBase {
        real_linux_present,
        vcpu_count,
        total_chunks,
        dma_base_gpa: kplan.dma_base_gpa,
        boot_params_gpa,
        sparse,
        bsp_guest_state,
        shared_ept,
        ecam_5dev_discovered,
        gpu_crc_base,
        smp_guest,
        shared_devs,
    })
}
