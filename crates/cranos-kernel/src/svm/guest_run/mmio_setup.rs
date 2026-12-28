use alloc::string::String;
use alloc::sync::Arc;

use crate::gpu_bridge::{VenusClientLease, VenusGuestInfo};
use crate::guest_volume::Volume;
use crate::storage_bridge::Service;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::Window;

use super::super::vm_exec::LocalVenusPump;

pub(super) type LocalVenusTuple<'a> = (
    cranos_runtime::gpu_service::ClientGrant,
    cranos_runtime::gpu_service::ShmWindow,
    &'a mut cranos_runtime::venus_bridge::VenusBridge,
    &'a mut LocalVenusPump<'a>,
);

pub(super) struct MmioSetupArgs<'a, 'b> {
    pub(super) use_demand_ram: bool,
    pub(super) ram_size: usize,
    pub(super) initial_scrub_bytes: usize,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) window: Option<Window>,
    pub(super) dedicated_ap_apic_id: Option<u32>,
    pub(super) smp_slot: Option<crate::svm_smp::SmpSlot>,
    pub(super) smp_first_apic: Option<u32>,
    pub(super) smp_snapshot_capture: Option<&'b crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(super) snapshot_restore: Option<&'b Arc<crate::vm_snapshot_host::LiveVmSnapshot>>,
    pub(super) storage_service: Option<(
        &'static Service,
        &'b [cranos_runtime::storage_service::LeasedPartitionSlot],
    )>,
    pub(super) builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    pub(super) builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) local_venus: Option<LocalVenusTuple<'a>>,
}

pub(super) struct PreparedMmio<'a> {
    pub(super) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(super) venus_grant: Option<VenusGuestInfo>,
    pub(super) bsp_volume: Option<Volume>,
}

pub(super) async fn configure_mmio_bus<'a>(
    mmio_bus: &mut crate::svm_mmio::MmioBus<'a>,
    dynamic_npt: &mut Option<crate::npt::NptTable>,
    pci_rt: &mut Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    venus_lease: &mut Option<VenusClientLease>,
    args: MmioSetupArgs<'a, '_>,
) -> Result<PreparedMmio<'a>, String> {
    if args
        .smp_snapshot_capture
        .is_some_and(|cfg| cfg.app_key == cranos_runtime::linux_base::KEY)
    {
        mmio_bus.hide_disks_before_fork();
    }
    if args.use_demand_ram {
        mmio_bus.enable_balloon(args.ram_size, args.initial_scrub_bytes);
    }
    let mut local_venus_pump: Option<&mut LocalVenusPump<'_>> = None;
    let venus_grant = venus_lease.as_ref().map(|lease| lease.guest_info());
    let copy_has_card = args
        .snapshot_restore
        .is_some_and(|snap| snap.manifest.card(crate::svm_mmio::RENDER_BASE).is_some());
    if copy_has_card != venus_grant.is_some_and(|client| client.kept) {
        return Err(String::from(
            "the graphics card does not belong to this copy",
        ));
    }
    if let Some(vlease) = venus_lease.as_mut() {
        if let Some(npt) = dynamic_npt.as_mut() {
            vlease.map_kept_pages(npt)?;
        }
        mmio_bus.enable_venus(vlease.grant(), vlease.shm());
        if vlease.nvenc_enabled() {
            mmio_bus.enable_guest_nvenc(vlease.grant());
        }
        if vlease.vrbus_enabled() {
            mmio_bus.enable_guest_vr_bus(vlease.grant());
        }
    } else if let Some((grant, shm, bridge, pump)) = args.local_venus {
        mmio_bus.enable_venus_local(grant, shm, bridge);
        local_venus_pump = Some(pump);
    }
    if let Some((service, slots)) = args.storage_service {
        mmio_bus.attach_storage_partitions(service, slots);
        if let Some(vm_id) = args.sparse_vm_id {
            service.uses_ram(vm_id);
        }
    }
    let mut bsp_volume = None;
    if let Some(Window::Application(owner, render, volume)) = args.window {
        if let Some(backend) = render
            && backend != cranos_runtime::render::Backend::Venus
            && backend != cranos_runtime::render::Backend::DirectGpu
        {
            mmio_bus.enable_render(owner, backend);
        }
        if let Some(id) = volume {
            let vol = crate::guest_volume::ready(id).await?;
            if let Some(crate::svm_smp::SmpSlot::App(slot_idx)) = args.smp_slot {
                mmio_bus
                    .attach_volume_proxy(vol.len, &crate::svm_smp::SMP_APP_VOL_CHANNELS[slot_idx]);
                bsp_volume = Some(vol);
            } else {
                mmio_bus.attach_volume(vol);
            }
        }
    } else if args.window.is_none() {
        if let Some(cache) = args.builder_cache {
            mmio_bus.attach_builder_cache(cache);
        }
        if let Some(tc) = args.builder_toolchain {
            mmio_bus.attach_builder_toolchain(tc);
        }
    }
    if let (Some(ap_apic_id), Some(pci)) = (args.dedicated_ap_apic_id, pci_rt.as_mut()) {
        pci.set_msi_target_apic_id(ap_apic_id);
    } else if let (Some(first_apic), Some(pci)) = (args.smp_first_apic, pci_rt.as_mut()) {
        pci.set_msi_target_apic_id(first_apic);
    }
    Ok(PreparedMmio {
        local_venus_pump,
        venus_grant,
        bsp_volume,
    })
}
