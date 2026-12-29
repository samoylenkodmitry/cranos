use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxDeviceBusSnapshot};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VmxCapabilities,
};
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_CLONE_A_BLK_MAGIC, VTX_LZ2_CLONE_A_GPU_COLOR, VTX_LZ2_CLONE_A_ID,
    VTX_LZ2_CLONE_A_NET_TAG, VTX_LZ2_CLONE_B_BLK_MAGIC, VTX_LZ2_CLONE_B_GPU_COLOR,
    VTX_LZ2_CLONE_B_NET_TAG, VtxLinuxVirtioBus, VtxLinuxZygoteMeta,
};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxIrqInjector};
use cranos_runtime::vtx_smp_huge::VtxVirtualLapic;
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk,
};

use super::super::super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{VTX_LINUX_VIRTIO_MMIO_GPA, VmxRootGuard, VtxGuestRegs};
use crate::cpu;

pub(in crate::vtx) struct Phase20CloneOutcome {
    pub(in crate::vtx) host_apic: u32,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) eptp: u64,
    pub(in crate::vtx) fork_us: u64,
    pub(in crate::vtx) exec_us: u64,
    pub(in crate::vtx) exits: u32,
    pub(in crate::vtx) cow_4k_pages: usize,
    pub(in crate::vtx) lazy_splits: usize,
    pub(in crate::vtx) clone_ok: bool,
    pub(in crate::vtx) console_out: String,
    pub(in crate::vtx) portal_isolated: bool,
    pub(in crate::vtx) blk_magic: u64,
    pub(in crate::vtx) net_echo_tag: u32,
    pub(in crate::vtx) gpu_crc32: u32,
    pub(in crate::vtx) err: Option<String>,
}

impl Phase20CloneOutcome {
    pub(super) fn failed(host_apic: u32, msg: String) -> Self {
        Self {
            host_apic,
            vpid: 0,
            eptp: 0,
            fork_us: 0,
            exec_us: 0,
            exits: 0,
            cow_4k_pages: 0,
            lazy_splits: 0,
            clone_ok: false,
            console_out: String::new(),
            portal_isolated: false,
            blk_magic: 0,
            net_echo_tag: 0,
            gpu_crc32: 0,
            err: Some(msg),
        }
    }
}

pub(super) struct CloneDevices {
    pub(super) bus: VtxDeviceBus,
    pub(super) blk_mmio: VtxVirtioBlk,
    pub(super) vmod: VtxLinuxVirtioBus,
    pub(super) lapic: VtxVirtualLapic,
    pub(super) expected_blk_magic: u64,
    pub(super) expected_net_tag: u32,
    pub(super) gpu_color: u32,
    pub(super) blk_magic: u64,
    pub(super) net_echo_tag: u32,
    pub(super) gpu_crc32: u32,
}

impl CloneDevices {
    pub(super) fn restore(
        clone_id: u64,
        meta: &VtxLinuxZygoteMeta,
        dev_bus_snap: &VtxDeviceBusSnapshot,
        blk_mmio_snap: &VtxVirtioBlkSnapshot,
    ) -> Result<Self, String> {
        let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
        bus.restore_snapshot(dev_bus_snap)
            .map_err(|e| format!("Clone {clone_id} device bus restore: {e:?}"))?;
        bus.restore_pic_uart_extended_state(meta.pic_uart_ext);
        let mut blk_mmio = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        blk_mmio
            .restore_snapshot(blk_mmio_snap)
            .map_err(|e| format!("Clone {clone_id} blk_mmio restore: {e:?}"))?;
        let mut vmod = VtxLinuxVirtioBus::decode_snapshot(&meta.virtio_modern_blob)
            .map_err(|e| format!("Clone {clone_id} CRNVTXM2 decode: {e:?}"))?;
        vmod.console.clear_tx_buffer();
        vmod.portal.apply_clone_grants(clone_id);
        let is_a = clone_id == VTX_LZ2_CLONE_A_ID;
        vmod.core.net.mac = if is_a {
            [0x52, 0x54, 0x00, 0x20, 0x41, 0x01]
        } else {
            [0x52, 0x54, 0x00, 0x20, 0x42, 0x02]
        };
        Ok(Self {
            bus,
            blk_mmio,
            vmod,
            lapic: VtxVirtualLapic::new(0),
            expected_blk_magic: if is_a {
                VTX_LZ2_CLONE_A_BLK_MAGIC
            } else {
                VTX_LZ2_CLONE_B_BLK_MAGIC
            },
            expected_net_tag: if is_a {
                VTX_LZ2_CLONE_A_NET_TAG
            } else {
                VTX_LZ2_CLONE_B_NET_TAG
            },
            gpu_color: if is_a {
                VTX_LZ2_CLONE_A_GPU_COLOR
            } else {
                VTX_LZ2_CLONE_B_GPU_COLOR
            },
            blk_magic: 0,
            net_echo_tag: 0,
            gpu_crc32: 0,
        })
    }
}

pub(super) fn create_clone_vcpu(
    caps: VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
    meta: &VtxLinuxZygoteMeta,
    vcpu0_snap: &VtxGuestSnapshot,
    clone_id: u64,
    ap_root: &VmxRootGuard,
) -> Result<(VtxVcpu, u64), String> {
    let clone_ept = build_sparse_linux_cow_ept(&caps, reloaded_frames)?;
    let eptp = clone_ept.eptp();
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = clone_id;
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(ap_root),
    )
    .map_err(|e| format!("Clone {clone_id} VMCS setup failed: {e}"))?;
    if meta.real_linux {
        vcpu.enable_linux_preemption_timer()?;
    }
    Ok((vcpu, eptp))
}

pub(super) fn wait_vmx_barrier(
    clone_id: u64,
    in_vmx_barrier: &AtomicU32,
    clones_simultaneous: &AtomicBool,
    abort: &AtomicBool,
    wait_after_barrier: Option<&AtomicBool>,
) -> Result<(), String> {
    // Atomic VMX rendezvous: BOTH clones run simultaneously on separate physical Intel APs!
    in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000 {
            return Err(format!("Clone {clone_id} simultaneous VMX barrier timeout"));
        }
        core::hint::spin_loop();
    }
    clones_simultaneous.store(true, Ordering::Release);
    if let Some(gate) = wait_after_barrier {
        let gt0 = cpu::now_nanos();
        while !gate.load(Ordering::Acquire) {
            if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
            {
                return Err(format!("Clone {clone_id} post-barrier wait timed out"));
            }
            core::hint::spin_loop();
        }
    }
    Ok(())
}

pub(in crate::vtx) fn build_sparse_linux_cow_ept(
    caps: &VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
) -> Result<EptTable, String> {
    let mut ranges = Vec::with_capacity(reloaded_frames.frames.len());
    for (idx, hpa_opt) in reloaded_frames.frames.iter().enumerate() {
        if let Some(hpa) = *hpa_opt {
            ranges.push(EptRangeRequest {
                guest_gpa: (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RX, // Read-only 2 MiB hugepages for lazy CoW split!
                ignore_pat: false,
            });
        }
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 CoW EPT plan failed: {e:?}"))?;
    EptTable::from_plan(caps, &plan)
}
