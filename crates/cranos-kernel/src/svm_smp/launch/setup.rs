use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::ap_service::ReplyWait;
use cranos_runtime::cow_in_flight::CowInFlight;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory_wait::ParkedVcpuMask;
use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};
use cranos_runtime::page_change::Changes;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::storage_rpc::PooledVfsChannel;
use cranos_runtime::surface::Binding;
use cranos_runtime::vm_snapshot::SnapshotCookie;

use super::super::channels::{BspVmProxy, VcpuNotify};
use super::super::shared::{SmpDevices, SmpShared};
use super::super::slots::{
    PAGE_WAITS, ReservationMode, SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SMP_EXIT_STATS,
    SMP_SVC_DONE, SMP_SVC_EXIT_STATS, SMP_SVC_STATS_READY, SmpSlot, SmpVcpuReservation,
    ensure_vcpu_dma_pages, release_smp_slot_for,
};
use super::super::snapshot::SmpSnapshotCaptureCfg;
use super::dedicated::{DedicatedLaunchCtx, run_dedicated_guest};
use super::pooled::{PooledLaunchCtx, run_pooled_guest};
use crate::npt::NptTable;
use crate::storage_bridge::Service;
use crate::svm::{SvmProbePages, Window};
use crate::sync::{CachePadded, SpinMutex};

pub(crate) struct SmpRunArgs<'a> {
    // The begin of the work for this guest.
    pub asked_ns: u64,
    pub reservation: SmpVcpuReservation,
    pub pages: &'static SvmProbePages,
    pub mem: Arc<GuestMemTable>,
    pub sparse_vm_id: Option<SparseVmId>,
    pub npt_root_pa: u64,
    pub entry_gpa: u64,
    pub initial_rsi: u64,
    pub initial_rsp: u64,
    pub window: Option<Window>,
    pub surface: Option<Binding>,
    pub direct_gpu: bool,
    pub gpu_service_ctrl: bool,
    pub storage_service: Option<&'static Service>,
    pub venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    pub npt: Option<NptTable>,
    pub devices: SmpDevices<'a>,
    pub bsp_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub bsp_volume: Option<crate::guest_volume::Volume>,
    pub snapshot_capture: Option<SmpSnapshotCaptureCfg>,
    pub snapshot_restore: Option<(Arc<crate::vm_snapshot_host::LiveVmSnapshot>, SnapshotCookie)>,
}

pub(crate) async fn run_smp_guest<'a>(
    mut args: SmpRunArgs<'a>,
) -> Result<(Option<NptTable>, SmpDevices<'a>), String> {
    let slot = args.reservation.slot();
    let vcpu_count = args.reservation.len();
    let max_vcpus = match slot {
        SmpSlot::App(_) => MAX_VM_VCPUS,
        SmpSlot::GpuService => GPU_SERVICE_MAX_VCPUS,
    };
    if !(2..=max_vcpus).contains(&vcpu_count) {
        return Err(String::from("invalid SMP vCPU handle count"));
    }
    let dma_pages = ensure_vcpu_dma_pages(slot)?;
    let mode = args.reservation.take_mode();
    let pooled_slot = match (&mode, slot) {
        (ReservationMode::Pooled { active: true, .. }, SmpSlot::App(i)) => Some(i),
        _ => None,
    };
    if args.direct_gpu || args.gpu_service_ctrl || args.venus_grant.is_some() {
        crate::power::pre_spin_for_gpu_workload();
    }

    match slot {
        SmpSlot::App(i) => {
            SMP_EXIT_STATS.reset();
            PAGE_WAITS.reset();
            SMP_APP_BLK_CHANNELS[i].reset();
            SMP_APP_VOL_CHANNELS[i].reset();
        }
        SmpSlot::GpuService => {
            SMP_SVC_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            SMP_SVC_STATS_READY.store(true, Ordering::Release);
            SMP_SVC_DONE.store(false, Ordering::Release);
        }
    }
    // The console of a storage guest gets a byte only after a wake, so nobody looks at it each millisecond.
    let has_gpu_ctrl = args.devices.mmio_bus.has_gpu_ctrl() && args.storage_service.is_none();
    let start = Arc::new(StartRecord::new(args.asked_ns));
    args.devices.mmio_bus.record(&start);
    let demand_bitmap = args.npt.as_ref().and_then(NptTable::demand_bitmap);
    let cow_bitmap = args.npt.as_ref().and_then(NptTable::cow_bitmap);
    let tsc_hz = crate::cpu::tsc_hz();
    let restore_bundle = args.snapshot_restore.take();
    let capture_cfg = args.snapshot_capture.take();
    let is_cow_restore = restore_bundle.is_some();

    // If restoring a multi-vCPU snapshot, restore platform devices + inject per-clone cookie now.
    let restore_now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    if let Some((ref snap, ref cookie)) = restore_bundle
        && let Some(ref plat) = snap.manifest.platform
    {
        args.devices.pic_imr = snap.manifest.device.pic_master_imr;
        args.devices.pic_vec_base = snap.manifest.device.pic_master_vec;
        args.devices.pic_icw_step = plat.pic_icw_step;
        args.devices.pic_has_icw4 = plat.pic_has_icw4;
        args.devices.uart.restore_state(
            snap.manifest.device.uart_ier,
            snap.manifest.device.uart_lcr,
            plat.uart_mcr,
            plat.uart_scr,
        );
        args.devices.pit.restore_state(
            plat.pit_access,
            plat.pit_periodic,
            plat.pit_period,
            restore_now_tsc,
        );
        args.devices.mmio_bus.restore_virtio(&plat.virtio_devs);
        if plat.cookie_gpa != 0
            && let Some(npt) = args.npt.as_mut()
        {
            crate::vm_snapshot_host::inject_cookie(
                npt,
                &args.mem,
                args.sparse_vm_id,
                plat.cookie_gpa,
                snap.cookie_version(),
                cookie,
                || {},
            )?;
        }
    }

    let shared = Box::new(SmpShared {
        slot,
        pooled_slot,
        mem: args.mem,
        sparse_vm_id: args.sparse_vm_id,
        vcpu_count: vcpu_count as u8,
        npt_root_pa: args.npt_root_pa,
        iopm_pa: args.pages.iopm_pa,
        msrpm_pa: args.pages.msrpm_pa,
        tsc_hz,
        window: args.window,
        surface: args.surface,
        start,
        direct_gpu: args.direct_gpu,
        gpu_service_ctrl: args.gpu_service_ctrl,
        storage_service: args.storage_service,
        has_gpu_ctrl,
        venus_grant: args.venus_grant,
        npt: CachePadded::new(SpinMutex::new(args.npt)),
        demand_bitmap,
        cow_bitmap,
        cow_in_flight: CowInFlight::new(),
        npt_gen: CachePadded::new(Changes::new()),
        has_deferred_frees: AtomicBool::new(false),
        deferred_frees: SpinMutex::new(Vec::new()),
        vcpu0_pit_runs: AtomicBool::new(args.devices.pit_runs()),
        vcpu0_dev_irq_hint: CachePadded::new(AtomicBool::new(true)),
        blk_wait: CachePadded::new(ReplyWait::new()),
        devices: CachePadded::new(SpinMutex::new(args.devices)),
        stop: AtomicBool::new(false),
        memory_wait: AtomicBool::new(false),
        memory_wait_parked: ParkedVcpuMask::new(),
        live_vcpus: AtomicU32::new(vcpu_count as u32),
        cow_active: AtomicBool::new(is_cow_restore),
        snapshot_freeze: AtomicBool::new(false),
        snapshot_req_vcpu: AtomicU32::new(u32::MAX),
        snapshot_req_cookie_gva: AtomicU64::new(0),
        snapshot_req_flags: AtomicU64::new(0),
        snapshot_req_cr3: AtomicU64::new(0),
        snapshot_req_next_rip: AtomicU64::new(0),
        notify: [const { VcpuNotify::new() }; MAX_VM_VCPUS],
        proxy: BspVmProxy::new(slot),
        pooled_vfs: SpinMutex::new(PooledVfsChannel::new()),
        handed_vfs: SpinMutex::new(None),
    });

    if let Some(slot_idx) = pooled_slot {
        return run_pooled_guest(PooledLaunchCtx {
            slot,
            slot_idx,
            vcpu_count,
            dma_pages,
            tsc_hz,
            entry_gpa: args.entry_gpa,
            initial_rsi: args.initial_rsi,
            initial_rsp: args.initial_rsp,
            shared,
            bsp_blk_ro: args.bsp_blk_ro,
            bsp_volume: args.bsp_volume,
            capture_cfg,
            restore_bundle,
        })
        .await;
    }

    let handles = match mode {
        ReservationMode::Dedicated(h) => h,
        ReservationMode::Pooled { .. } => {
            release_smp_slot_for(slot);
            return Err(String::from("invalid dedicated SMP reservation"));
        }
    };

    run_dedicated_guest(DedicatedLaunchCtx {
        slot,
        handles,
        vcpu_count,
        dma_pages,
        entry_gpa: args.entry_gpa,
        initial_rsi: args.initial_rsi,
        initial_rsp: args.initial_rsp,
        shared,
        bsp_blk_ro: args.bsp_blk_ro,
        bsp_volume: args.bsp_volume,
    })
    .await
}
