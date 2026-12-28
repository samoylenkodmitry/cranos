use super::parking;
use crate::vr_runtime::{self};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU64;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_protocol::{NvencInitReq, ServiceBackingRegions};
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::host_nvenc::{HostNvencEvent, write_scatter_gather_rows};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{
    CancelHit, Container, GuestNptAction, RENDERER_DRAIN_TIMEOUT_NS, RendererDrain, VenusBridge,
};

use crate::npt::NptTable;
use crate::sync::SpinMutex;

use super::card_rpc::*;
use super::display::*;
use super::state::*;

/// RAII lease representing one isolated Linux app guest connected to the GPU-service micro-VM.
///
/// Must be declared BEFORE the app guest's `NptTable` so even if the guest future is cancelled
/// mid-flight, its `NptTable` drops first (guaranteeing the guest can never re-enter `VMRUN`)
/// before [`VenusClientLease::drop`] closes the client and decrements the service refcount.
pub struct VenusClientLease {
    pub(super) grant: ClientGrant,
    pub(super) instance_id: u64,
    pub(super) shm: ShmWindow,
    pub(super) nvenc: bool,
    pub(super) vrbus: bool,
    pub(super) kept: bool,
    pub(super) detached: bool,
}

impl VenusClientLease {
    pub const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub const fn shm(&self) -> ShmWindow {
        self.shm
    }

    pub const fn nvenc_enabled(&self) -> bool {
        self.nvenc
    }

    pub const fn vrbus_enabled(&self) -> bool {
        self.vrbus
    }

    pub const fn guest_info(&self) -> VenusGuestInfo {
        VenusGuestInfo {
            grant: self.grant,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            kept: self.kept,
        }
    }

    /// Explicitly unmaps all active Venus blobs from `npt`, flushes the guest TLB, confirms (or
    /// quarantines) every revocation, closes the client in the GPU-service VM, and decrements the
    /// active client refcount (stopping the GPU-service VM when the last client exits).
    pub fn detach_with_npt(&mut self, npt: &mut NptTable, mut flush_tlb: impl FnMut()) {
        if self.detached {
            return;
        }
        self.detached = true;
        let (unmaps, stays) = parking::leave(self.grant);
        let mut diff: Option<NptDiff> = None;
        for action in unmaps {
            if let GuestNptAction::Unmap {
                revocation_id,
                guest_range,
            } = action
            {
                let d = diff.get_or_insert_with(|| NptDiff {
                    unmap_guest_ranges: Vec::with_capacity(1),
                    map_spans: Vec::new(),
                });
                d.unmap_guest_ranges.clear();
                d.unmap_guest_ranges.push(guest_range);
                if npt.apply_diff(d, &mut flush_tlb).is_ok() {
                    confirm_guest_npt_unmapped(revocation_id);
                } else {
                    quarantine_guest_npt_unmap(revocation_id);
                }
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

impl Drop for VenusClientLease {
    fn drop(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        // Cancellation path: guest NptTable has already dropped while guest is halted.
        let (unmaps, stays) = parking::leave(self.grant);
        for action in unmaps {
            if let GuestNptAction::Unmap { revocation_id, .. } = action {
                confirm_guest_npt_unmapped(revocation_id);
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

pub(super) struct AcquireGuard {
    pub(super) active: bool,
    pub(super) instance_id: u64,
    pub(super) grant: Option<ClientGrant>,
}

impl AcquireGuard {
    pub(super) fn disarm(&mut self) {
        self.active = false;
        self.grant = None;
    }
}

impl Drop for AcquireGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(grant) = self.grant.take() {
            let unmaps = close_client_actions(grant);
            for action in unmaps {
                if let GuestNptAction::Unmap { revocation_id, .. } = action {
                    confirm_guest_npt_unmapped(revocation_id);
                }
            }
        }
        release_client_ref_for(self.instance_id);
    }
}

pub(super) fn has_all_clients() -> bool {
    matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.bridge.as_ref().is_some_and(|b| b.active_client_count() >= MAX_VENUS_CLIENTS))
}

pub(super) static CONTAINERS: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
pub(super) static READY_SHADERS: SpinMutex<Vec<(NonZeroU64, Vec<u8>)>> = SpinMutex::new(Vec::new());

pub(super) fn container_number(name: &str) -> Option<NonZeroU64> {
    let mut names = CONTAINERS.lock();
    let place = names
        .iter()
        .position(|known| known == name)
        .unwrap_or_else(|| {
            names.push(String::from(name));
            names.len() - 1
        });
    NonZeroU64::new(place as u64 + 1)
}

/// Forgets the numbers of all other containers.
pub fn retain_containers(keeps: impl Fn(&str) -> bool) {
    CONTAINERS
        .lock()
        .iter_mut()
        .filter(|name| !keeps(name))
        .for_each(String::clear);
}

/// The compiled shaders that a container left in the service.
pub fn take_ready_shaders() -> Option<(String, Vec<u8>)> {
    let (number, set) = READY_SHADERS.lock().pop()?;
    let names = CONTAINERS.lock();
    let name = usize::try_from(number.get() - 1)
        .ok()
        .and_then(|place| names.get(place));
    // A container that is gone has an empty name.
    Some((name.cloned().unwrap_or_default(), set))
}

/// A container runs or its compiled shaders are on their way. A service that ends sends them first.
pub fn waits_for_shaders() -> bool {
    let comes = matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.service_vm_alive && svc.failed.is_none()
            && svc.bridge.as_ref().is_some_and(VenusBridge::waits_for_shaders));
    comes || !READY_SHADERS.lock().is_empty()
}

/// Acquires an isolated Venus client grant, booting the on-demand GPU-service micro-VM first if
/// it is not already running. When `nvenc` is `true`, also registers the guest on `0xD000_5000`;
/// when `vrbus` is `true`, also registers it on the `0xD000_6000` `"CVRB"` VR session bus.
/// The service keeps compiled shaders for the next start of `container`. A temporary start has no name here.
/// `clean` names the files from the clean starts of its programs, see
/// [`cranos_runtime::container_shaders::clean_name`].
pub async fn acquire_venus_client(
    binding: Binding,
    container: Option<&str>,
    clean: &[String],
    scanout_w: u32,
    scanout_h: u32,
    nvenc: bool,
    vrbus: bool,
) -> Result<VenusClientLease, String> {
    let shm = ShmWindow::new(VENUS_SHM_GUEST_BASE, VENUS_SHM_BYTES)?;

    // Wait cooperatively if a prior GPU-service instance is finishing its FLR teardown or slot
    // exit, then reserve a client refcount under the SAME write lock so no concurrent
    // `release_client_ref_for()` can transition the service to `stopping` + `TeardownSuspended`
    // in between and no spawn can race with `BAR1` still in `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc) if svc.stopping && svc.service_vm_alive => None,
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        svc.refcount += 1;
                        Some((false, svc.instance_id))
                    }
                }
                _ => {
                    if crate::tools::is_gpu_service_slot_busy() {
                        None
                    } else if crate::fb::is_bar1_teardown_suspended() {
                        return Err(String::from(
                            "display BAR1 remains suspended after prior GPU teardown",
                        ));
                    } else {
                        let fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        *guard = ServiceState::Active(Box::new(fresh));
                        Some((true, id))
                    }
                }
            }
        };
        if let Some(res) = decision {
            break res;
        }
        cranos_runtime::checkpoint().await;
    };

    let mut rollback = AcquireGuard {
        active: true,
        instance_id,
        grant: None,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    // Wait cooperatively for the GPU-service VM to finish OP_HELLO.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if svc.instance_id != instance_id {
                        return Err(String::from(
                            "GPU-service micro-VM instance replaced during startup",
                        ));
                    }
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from("GPU-service micro-VM exited before handshake"));
                    }
                    svc.bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                }
                ServiceState::Idle => {
                    return Err(String::from(
                        "GPU-service micro-VM became idle during startup",
                    ));
                }
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }
    crate::kept_cards::make_place(has_all_clients).await;
    let number = container.and_then(container_number);
    let files = crate::compiled_shaders::of(container, clean).await;

    // Register isolated client worker (OP_CLIENT_OPEN) and opt-in NVENC side channel.
    let grant = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let bridge = svc
                    .bridge
                    .as_mut()
                    .ok_or_else(|| String::from("GPU-service bridge missing"))?;
                let is_known = number.is_some_and(|number| bridge.knows_container(number));
                let own = files.own.as_ref().zip(container).filter(|_| !is_known);
                let clean = files.clean.iter().map(|(name, set)| (set, name.as_str()));
                for (set, name) in own.into_iter().chain(clean) {
                    crate::kprintln!(
                        "[shaders] '{}' gets {} KiB of compiled shaders from '{name}'",
                        container.unwrap_or("a temporary start"),
                        set.len() >> 10
                    );
                }
                let grant = bridge.register_container(
                    shm,
                    VENUS_CLIENT_QUOTA_BYTES,
                    scanout_w,
                    scanout_h,
                    Container {
                        number,
                        files: Some(&files),
                    },
                )?;
                if nvenc && let Err(err) = svc.nvenc.register_client(grant) {
                    let _ = bridge.close_client(grant);
                    return Err(err);
                }
                if vrbus {
                    if let Err(err) = svc.vr_bus.register_client(grant) {
                        if nvenc {
                            svc.nvenc.close_client(grant);
                        }
                        let _ = bridge.close_client(grant);
                        return Err(format_display_err("VR bus registration failed: ", &err));
                    }
                    svc.vr_bus_peers.push(VrBusPeerState::new(grant));
                }
                svc.client_bindings.retain(|&(b, _)| b != binding);
                svc.client_bindings.push((binding, grant));
                if let Some(slot) = svc.client_slots.iter_mut().find(|s| s.is_none()) {
                    *slot = Some(grant);
                } else {
                    svc.client_slots_overflow = true;
                }
                grant
            }
            ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
        }
    };
    notify_service_tx_ready();
    rollback.grant = Some(grant);

    // Wait cooperatively for isolated client worker fork + Venus renderer init.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from(
                            "GPU-service micro-VM exited during client open",
                        ));
                    }
                    let Some(bridge) = svc.bridge.as_ref() else {
                        return Err(String::from("GPU-service bridge missing"));
                    };
                    if bridge.is_client_dead(grant) {
                        return Err(String::from(
                            "GPU-service Venus worker failed to initialize",
                        ));
                    }
                    bridge.is_client_ready(grant)
                }
                ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }

    rollback.disarm();
    Ok(VenusClientLease {
        grant,
        instance_id,
        shm,
        nvenc,
        vrbus,
        kept: false,
        detached: false,
    })
}

/// RAII lease keeping the on-demand GPU-service micro-VM alive for bare-metal host NVENC
/// encoding even when zero Linux app guests are running.
pub struct HostVrServiceLease {
    pub(super) active: bool,
    pub(super) instance_id: u64,
}

impl Drop for HostVrServiceLease {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        release_host_vr_ref_for(self.instance_id);
    }
}

/// Acquires a host-only VR lease on the stateless GPU-service NVENC co-processor, booting the
/// on-demand GPU-service micro-VM if idle and waiting until `OP_HELLO` confirms NVENC is ready.
pub async fn acquire_host_vr_service() -> Result<HostVrServiceLease, String> {
    // Wait for any stopping service, draining host-NVENC session, or finishing VM slot / BAR1
    // teardown and acquire the lease under the SAME write lock so CranVR can never re-attach to
    // a stopping service whose BAR1 is `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc)
                    if (svc.stopping && svc.service_vm_alive)
                        || (svc.service_vm_alive
                            && svc.host_nvenc.is_draining()
                            && svc.host_nvenc.has_any_live_state()) =>
                {
                    None
                }
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        if svc.host_nvenc.is_draining() {
                            svc.host_nvenc.resume_after_idle_teardown()?;
                        }
                        svc.refcount += 1;
                        svc.host_vr_refs += 1;
                        Some((false, svc.instance_id))
                    }
                }
                _ => {
                    if crate::tools::is_gpu_service_slot_busy() {
                        None
                    } else if crate::fb::is_bar1_teardown_suspended() {
                        return Err(String::from(
                            "display BAR1 remains suspended after prior GPU teardown",
                        ));
                    } else {
                        let mut fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        fresh.host_vr_refs = 1;
                        *guard = ServiceState::Active(Box::new(fresh));
                        Some((true, id))
                    }
                }
            }
        };
        if let Some(res) = decision {
            break res;
        }
        cranos_runtime::checkpoint().await;
    };

    struct HostAcquireRollback {
        active: bool,
        instance_id: u64,
    }
    impl Drop for HostAcquireRollback {
        fn drop(&mut self) {
            if self.active {
                release_host_vr_ref_for(self.instance_id);
            }
        }
    }
    let mut rollback = HostAcquireRollback {
        active: true,
        instance_id,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if svc.instance_id != instance_id {
                        return Err(String::from(
                            "GPU-service micro-VM instance replaced during startup",
                        ));
                    }
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from("GPU-service micro-VM exited before handshake"));
                    }
                    if svc
                        .bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                    {
                        if !svc.host_nvenc.is_nvenc_available() {
                            return Err(String::from(
                                "GPU-service micro-VM reported hardware NVENC unavailable",
                            ));
                        }
                        true
                    } else {
                        false
                    }
                }
                ServiceState::Idle => {
                    return Err(String::from(
                        "GPU-service micro-VM became idle during startup",
                    ));
                }
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }

    rollback.active = false;
    Ok(HostVrServiceLease {
        active: true,
        instance_id,
    })
}

/// Initializes one of the 4 independent host-only NVENC channels (`0..4`).
pub fn host_nvenc_init(channel: usize, req: NvencInitReq) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.init_channel(channel, req);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Requests a long-term pinned shrink-sealed host-RAM pixel slot (`0` or `1`) on `channel`.
pub fn host_nvenc_alloc_slot(channel: usize, slot_id: u32, pitch_bytes: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.alloc_slot(channel, slot_id, pitch_bytes);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Copies packed linear pixel rows into a pinned WB host NVENC slot without holding `GPU_SERVICE`
/// during the copy, guaranteeing writer revocation before `FREE_HOST_SLOT` and before VM RAM
/// reclamation.
pub fn host_nvenc_write_slot_rows(
    channel: usize,
    slot_id: u32,
    src_row_bytes: usize,
    src_stride: usize,
    src: &[u8],
) -> Result<(), String> {
    let mapping = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                let mapping = svc.host_nvenc.begin_slot_write(channel, slot_id)?;
                HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                mapping
            }
            _ => {
                return Err(String::from(
                    "GPU-service micro-VM unavailable for host slot write",
                ));
            }
        }
    };

    struct WriterReleaseGuard {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    }
    impl Drop for WriterReleaseGuard {
        fn drop(&mut self) {
            if let ServiceState::Active(svc) = &mut *lock_state() {
                svc.host_nvenc
                    .end_slot_write(self.channel, self.slot_id, self.slot_generation);
            }
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::Release);
        }
    }
    let _release = WriterReleaseGuard {
        channel: mapping.channel,
        slot_id: mapping.slot_id,
        slot_generation: mapping.slot_generation,
    };

    write_scatter_gather_rows(
        &mapping.host_ranges,
        mapping.pitch_bytes,
        mapping.height,
        src_row_bytes,
        src_stride,
        src,
        |phys_addr, chunk| {
            // SAFETY: `validate_host_slot_pfn_runs` verified every range lies inside identity-mapped
            // WB GPU-service RAM, `_release` keeps `HOST_SLOT_ACTIVE_WRITERS >= 1` so VM RAM cannot
            // be reclaimed until this copy completes, and `begin_slot_write` enforces exclusive
            // write access while no encode/free is active on this slot.
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), phys_addr as *mut u8, chunk.len());
            }
        },
    )
}

/// Submits a ready host NVENC slot (`0` or `1`) on `channel` for hardware encoding.
pub fn host_nvenc_encode_slot(
    channel: usize,
    slot_id: u32,
    frame_index: u64,
    force_idr: bool,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc
                    .host_nvenc
                    .encode_slot(channel, slot_id, frame_index, force_idr);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Explicitly frees a ready or orphan pinned host NVENC slot (`0` or `1`) after all writers stop.
pub fn host_nvenc_free_slot(channel: usize, slot_id: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.free_slot(channel, slot_id);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Shuts down one host NVENC channel (`0..4`). Allocated slots remain pinned as orphans until freed.
pub fn host_nvenc_shutdown(channel: usize) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.shutdown_channel(channel);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    wake = true;
                }
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Pops the oldest completion event across host NVENC channels.
pub fn pop_host_nvenc_event() -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_event(),
        ServiceState::Idle => None,
    }
}

/// Pops the oldest completion event for a specific host NVENC channel (or `ServiceLost`).
#[expect(dead_code)]
pub fn pop_host_nvenc_channel_event(channel: usize) -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_channel_event(channel),
        ServiceState::Idle => None,
    }
}

/// Returns `true` when host NVENC channels are ready for bare-metal encoding.
pub fn is_host_nvenc_available() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.service_vm_alive && svc.host_nvenc.is_nvenc_available()
    )
}

/// RAII guard bound to the GPU-service VM's `GuestRam` lifetime.
///
/// Must be declared AFTER `ram` so dropping it invalidates every host NVENC slot handle and
/// confirms zero active CPU writers BEFORE `ram` is returned to the VM arena.
pub struct ServiceBackingGuard {
    pub(super) active: bool,
}

impl Drop for ServiceBackingGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        invalidate_service_backing();
    }
}

pub(super) fn invalidate_service_backing() {
    let card_held = {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let held = svc.card_link.service_dead();
            svc.host_nvenc.mark_service_dead();
            svc.telemetry.clear_inflight();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.release_all_host_slot_spans();
            }
            svc.service_tx_buf.clear();
            held
        } else {
            Vec::new()
        }
    };
    while HOST_SLOT_ACTIVE_WRITERS.load(Ordering::Acquire) != 0
        || card_held.iter().any(|m| !m.is_free())
    {
        core::hint::spin_loop();
    }
}

/// Initializes the [`VenusBridge`], [`HostNvencPool`], and [`CardLink`] backing once the GPU-service VM has
/// allocated its guest RAM and BAR1, returning an RAII guard that invalidates all host handles
/// before VM RAM is reclaimed.
pub fn attach_service_backing(
    service_ram_hpa: u64,
    service_ram_bytes: u64,
    gpu_bar1: Option<(Range<u64>, u64)>,
) -> Result<ServiceBackingGuard, String> {
    let console_geom = crate::fb::console_geometry();
    let regions = ServiceBackingRegions {
        service_ram_hpa,
        service_ram_bytes,
        gpu_bar1: grantable_service_bar1(gpu_bar1.clone(), console_geom),
    };
    let host_regions = regions.clone();
    let card_regions = regions.clone();
    let mut bridge = VenusBridge::new(regions, MAX_VENUS_CLIENTS)?;
    bridge.set_fence_clock(crate::cpu::now_nanos);
    let service_generation = bridge.service_generation();
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) => {
            svc.console_geom = console_geom;
            svc.raw_bar1 = gpu_bar1;
            svc.host_nvenc
                .attach_backing(host_regions, service_generation);
            svc.card_link.attach(card_regions);
            svc.bridge = Some(bridge);
            crate::nvgpu_card::clear_shared_card_unsupported();
            Ok(ServiceBackingGuard { active: true })
        }
        ServiceState::Idle => Err(String::from("GPU-service state idle during backing attach")),
    }
}

/// Updates the GPU-service VM's live BAR1 mapping after guest PCI BAR enumeration/relocation.
pub fn update_service_bar1(gpu_bar1: Option<(Range<u64>, u64)>) {
    let run_on_bsp = !is_service_dedicated_ap();
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let grantable = grantable_service_bar1(gpu_bar1.clone(), svc.console_geom);
            svc.raw_bar1 = gpu_bar1.clone();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.set_gpu_bar1(grantable);
            }
            if !run_on_bsp {
                svc.pending_bar1_changed = Some(gpu_bar1);
                drop(guard);
                crate::smp::wake_bsp();
                return;
            }
        }
    }
    if run_on_bsp {
        crate::fb::on_service_bar1_changed(gpu_bar1);
    } else {
        crate::smp::wake_bsp();
    }
}

/// Called when the GPU-service micro-VM `instance_id` exits (clean shutdown or fault).
/// Ignores stale exit notifications from an earlier instance and suspends BAR1 atomically
/// inside `GPU_SERVICE -> BAR1_CONSOLE` lock order.
pub fn notify_service_vm_exited_for(instance_id: u64, error: Option<String>) {
    let mut detached_vr_game = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                if svc.service_vm_alive
                    && let Some(generation) = svc
                        .bar1_generation
                        .or_else(crate::fb::active_service_bar1_generation)
                {
                    crate::fb::suspend_bar1_for_teardown_generation(generation);
                }
                svc.service_vm_alive = false;
                svc.stopping = true;
                svc.raw_bar1 = None;
                if let Some(err) = error {
                    svc.failed = Some(err);
                }
                if let Some(bridge) = svc.bridge.as_mut() {
                    bridge.release_all_host_slot_spans();
                    bridge.mark_service_dead();
                }
                parking::service_ended(svc);
                let outcome = match svc.bridge.as_ref().map(VenusBridge::renderer_drain) {
                    Some(RendererDrain::Confirmed) => "confirmed",
                    Some(RendererDrain::Rejected) => "rejected",
                    Some(RendererDrain::TimedOut) => "timeout",
                    Some(RendererDrain::Legacy) => "legacy",
                    _ => "interrupted",
                };
                *LAST_RENDERER_DRAIN.lock() = outcome;
                let _ = svc.card_link.service_dead();
                if svc.card_ref_held {
                    svc.card_ref_held = false;
                    svc.refcount = svc.refcount.saturating_sub(1);
                }
                svc.host_nvenc.mark_service_dead();
                svc.nvenc.mark_service_dead();
                svc.telemetry.clear_inflight();
                if svc.vr_bus_attached.take().is_some() {
                    detached_vr_game = true;
                }
                for peer in svc.vr_bus_peers.drain(..) {
                    svc.vr_bus.close_client(peer.grant);
                }
                svc.client_bindings.clear();
                svc.service_tx_buf.clear();
                svc.invalidated_scratch.clear();
                svc.refcount == 0
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
}

/// Read the service and its client count under the same lock. A reservation
/// alone does not mean the worker has completed the HELLO handshake.
pub fn desktop_status() -> crate::gpu_status::GpuStatus {
    use crate::gpu_status::GpuStatus;

    let guard = lock_state_ro();
    if crate::iommu::is_quarantined() {
        return GpuStatus::Quarantined;
    }
    match &*guard {
        ServiceState::Idle if crate::nvgpu::is_ready() => GpuStatus::Native,
        ServiceState::Idle => GpuStatus::Idle,
        ServiceState::Active(svc) => GpuStatus::service(
            svc.service_vm_alive,
            svc.failed.is_some(),
            svc.stopping,
            svc.bridge
                .as_ref()
                .filter(|b| b.is_service_ready())
                .map(|b| b.active_client_count() - b.parked_count()),
        ),
    }
}

/// Returns `true` once the GPU-service VM completed its `OP_HELLO` handshake.
#[inline]
pub fn is_service_ready() -> bool {
    SERVICE_READY_HINT.load(Ordering::Acquire)
}

/// The number of programs that can still get the graphics card. A service that does not run has no place.
pub fn free_client_places() -> usize {
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) if is_service_ready() && !svc.stopping => {
            // The model holds the service, not a place.
            MAX_VENUS_CLIENTS.saturating_sub(svc.refcount - usize::from(svc.card_ref_held))
        }
        _ => 0,
    }
}

/// Returns `true` while the GPU-service VM has at least one active Venus or host-VR lease.
#[inline]
pub fn has_active_clients() -> bool {
    SERVICE_ACTIVE_CLIENTS_HINT.load(Ordering::Acquire)
}

/// Lock-free count of currently open Venus graphics clients (including parked renderer workers
/// that still hold VRAM, excluding the LLM compute worker itself).
#[inline]
pub fn active_venus_client_count() -> usize {
    SERVICE_VENUS_CLIENT_COUNT.load(Ordering::Acquire)
}

/// The dedicated GPU VM reads this port on VM exits, including timer wakes
/// from HLT. It can issue a due poll itself while the desktop is drawing.
/// No wake IPI is needed here. This CPU is about to consume the request.
pub fn service_port_ready() -> bool {
    if SERVICE_TX_HINT.load(Ordering::SeqCst) {
        return true;
    }
    if !SERVICE_WAITING_FENCES_HINT.load(Ordering::Acquire) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let quiet_until = FENCE_POLL_QUIET_UNTIL_NS.load(Ordering::Acquire);
    if quiet_until != 0 && now_ns < quiet_until {
        return false;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.service_tx_buf.is_empty()
        || svc.card_link.has_message()
        || svc.host_nvenc.has_service_tx()
        || svc.nvenc.has_service_tx()
        || svc.telemetry.has_tx()
    {
        return true;
    }
    let Some(bridge) = svc.bridge.as_mut() else {
        return false;
    };
    if svc.service_vm_alive
        && !svc.stopping
        && is_service_dedicated_ap()
        && bridge.has_waiting_fences()
    {
        let ready = bridge
            .prepare_service_read(now_ns)
            .unwrap_or_else(|_| bridge.has_service_tx());
        if !ready {
            FENCE_POLL_QUIET_UNTIL_NS.store(now_ns.saturating_add(100_000), Ordering::Release);
        }
        return ready;
    }
    bridge.has_service_tx()
}

/// Returns `true` when framed request bytes are queued for the GPU-service VM (`0xD000_5000`).
#[inline]
pub fn has_service_tx() -> bool {
    SERVICE_TX_HINT.load(Ordering::SeqCst)
}

/// Returns `true` when the GPU-service VM has queued RPC requests or teardown work waiting.
pub fn has_urgent_service_work() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && (svc.stopping
                    || !svc.service_tx_buf.is_empty()
                    || svc.card_link.pending_message()
                    || svc.host_nvenc.has_service_tx()
                    || svc.nvenc.has_service_tx()
                    || svc.telemetry.has_tx()
                    || svc.bridge.as_ref().is_some_and(VenusBridge::has_service_tx))
    )
}

/// Monotonic counter bumped whenever an app guest enqueues new GPU/NVENC service work.
pub fn service_tx_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.service_tx_epoch,
        ServiceState::Idle => 0,
    }
}

/// Monotonic counter bumped whenever the GPU-service VM delivers a ready Venus or NVENC reply.
pub fn guest_reply_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.guest_reply_epoch,
        ServiceState::Idle => 0,
    }
}

/// Returns `true` when the app guest bound to `binding` must not idle-sleep because it has
/// ready Venus completions, queued NVENC reply bytes, or an active hardware NVENC session.
pub fn guest_needs_wakeup(binding: Binding) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge
        .as_ref()
        .is_some_and(|b| b.has_guest_ready_completions(grant))
        || svc.nvenc.has_guest_tx(grant)
        || svc.nvenc.has_active_session(grant)
}

/// Returns `(has_active_session, completed_frames)` for an opt-in NVENC app guest.
pub fn nvenc_budget_state(grant: ClientGrant) -> (bool, u64) {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return (false, 0);
    };
    (
        svc.nvenc.has_active_session(grant),
        svc.nvenc.completed_frames(grant),
    )
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DisplayCancel {
    pub(super) id: Binding,
    pub(super) generation: u64,
    pub(super) seq: u64,
    pub(super) copies: u64,
    pub(super) renderer_pending: bool,
}

/// The guest cannot nominate another instance or supply a grant.
pub fn arm_cancel_probe(binding: Binding, display: bool) -> bool {
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge.as_mut().is_some_and(|b| {
        if display {
            b.arm_display_probe(grant)
        } else {
            b.arm_unmap_probe(grant)
        }
    })
}

/// Return a snapshot. Dropping the guest re-enters this lock to close the client.
pub fn pending_cancel_probe(instance: u64) -> Option<(Binding, ClientGrant, CancelHit)> {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return None;
    };
    let &(id, grant) = svc
        .client_bindings
        .iter()
        .find(|&&(id, _)| id.instance == instance)?;
    Some((id, grant, svc.bridge.as_ref()?.pending_probe(grant)?))
}

pub fn record_probe_cancel((id, grant, hit): (Binding, ClientGrant, CancelHit)) {
    if let ServiceState::Active(svc) = &mut *lock_state() {
        match hit {
            CancelHit::Unmap(rev) => svc.last_unmap_cancel = Some((id, rev)),
            CancelHit::Display {
                seq,
                copies,
                renderer_pending,
            } => {
                svc.last_display_cancel = Some(DisplayCancel {
                    id,
                    generation: grant.client_generation,
                    seq,
                    copies,
                    renderer_pending,
                });
            }
        }
    }
}

/// Returns `true` when the app guest running `instance` has a completed Venus or NVENC reply ready.
pub fn guest_has_ready_reply_for_instance(instance: u64) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    svc.client_bindings
        .iter()
        .filter(|&&(b, _)| b.instance == instance)
        .any(|&(_, grant)| {
            svc.bridge
                .as_ref()
                .is_some_and(|b| b.has_guest_ready_completions(grant))
                || svc.nvenc.has_guest_tx(grant)
        })
}

/// Stop VMRUN only after host NVENC pins free and the negotiated renderer drain or its deadline.
/// The stopping flag already excludes new leases during this interval.
#[inline]
pub fn is_service_stopping() -> bool {
    if !SERVICE_STOPPING_HINT.load(Ordering::SeqCst) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.stopping {
        return false;
    }
    if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
        if svc.host_nvenc.has_any_live_state() {
            svc.host_nvenc.advance_teardown();
        }
        if !svc.card_link.is_closed() {
            svc.card_link.leave();
            let _ = svc.card_link.has_message();
        }
        let start = *svc.host_teardown_start_ns.get_or_insert(now_ns);
        return now_ns.saturating_sub(start) >= RENDERER_DRAIN_TIMEOUT_NS;
    }
    if svc.service_vm_alive
        && let Some(bridge) = svc.bridge.as_mut()
    {
        if bridge.renderer_drain() == RendererDrain::Available {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
        return !bridge.waiting_for_renderers(now_ns);
    }
    true
}
