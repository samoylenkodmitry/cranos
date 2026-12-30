use super::super::{
    LEASES, LeasedPartitionSlot, OP_SYNC_UNMOUNT, Ordering, RESTART_NS, Service, String,
    UI_CHANGED, UNMOUNT, Vec, all, main_service, stick_service, unsaved_files, user_message,
    wait_for_rpc_async,
};
use super::discovery::{disk_name, look_for_linux, look_or_silence, take_looks};
use super::identities::flush_volume_identities;

pub(crate) fn begin_stick_session(place: usize, number: usize) -> (u64, Vec<LeasedPartitionSlot>) {
    let disk = crate::block::usb_disk(number);
    let (generation, slots) = LEASES
        .lock()
        .claim_partitions_for_service(|index| index == disk);
    stick_service(place).begin(generation, &slots, &[]);
    (generation, slots)
}

pub(crate) async fn begin_service_session() -> Result<(u64, Vec<LeasedPartitionSlot>), String> {
    let disks = 0..crate::block::inside_count();
    let looks = all(disks.map(look_or_silence)).await;
    // The person can restart the computer during the looks.
    crate::session_end::may_use_disks()?;
    let mut silent = Vec::new();
    let mut present = Vec::with_capacity(looks.len());
    for (disk, look) in looks.into_iter().enumerate() {
        match look {
            Some(look) => present.push(look),
            None => silent.push(disk),
        }
    }
    flush_volume_identities().await;
    let named = take_looks(present);
    crate::ext4::add_volumes(named.ext4);
    crate::ntfs::add_volumes(named.ntfs);
    crate::exfat::add_volumes(named.exfat);
    for &disk in &silent {
        LEASES.lock().note_silence(disk);
        let text = user_message::silent_disk(&disk_name(disk));
        crate::kprintln!("[storage] {text}");
        crate::zygote_bridge::set_notice(text);
    }
    look_for_linux();
    flush_volume_identities().await;
    let mut leases = LEASES.lock();
    let only_reads = leases.closed.is_closed();
    let (generation, slots) =
        leases.claim_partitions_for_service(|index| index < crate::block::inside_count());
    drop(leases);
    main_service()
        .only_reads
        .store(only_reads, Ordering::Relaxed);
    main_service().begin(generation, &slots, &silent);
    Ok((generation, slots))
}

impl Service {
    fn begin(&self, generation: u64, slots: &[LeasedPartitionSlot], silent: &[usize]) {
        self.ready.store(false, Ordering::Release);
        self.stopping.store(false, Ordering::Release);
        self.eject_received.store(false, Ordering::Release);
        self.slow.store(false, Ordering::Release);
        self.disks.open(generation, slots, silent);
        self.bell.reset();
        self.rpc.start(generation);
        self.began_ns
            .store(crate::cpu::now_nanos(), Ordering::Relaxed);
        self.generation.store(generation, Ordering::Release);
        UI_CHANGED.store(true, Ordering::Release);
    }

    pub(crate) fn disconnect(&self) {
        // A guest that still loads its kernel has no number. A later call ends it.
        if self.generation() == 0 || self.is_stopping() {
            return;
        }
        self.stopped();
        self.stopping.store(true, Ordering::Release);
        self.wake();
    }

    pub(crate) fn has_volumes(&self) -> bool {
        LEASES.lock().has_mounted(self.generation())
    }

    pub(crate) async fn eject_later(&self) -> Result<(), String> {
        let generation = self.generation();
        self.may_eject()?;
        self.begin_unmount(generation);
        let ticket = self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, u64::MAX);
        let reply = match ticket {
            Ok(ticket) => wait_for_rpc_async(ticket).await,
            Err(status) => Err(status),
        };
        self.end_eject(generation, reply, true)
    }

    pub(in crate::storage_bridge) fn note_end(&self, generation: u64) {
        let mut leases = LEASES.lock();
        if generation == 0 || self.ended.swap(generation, Ordering::AcqRel) == generation {
            return;
        }
        self.ready.store(false, Ordering::Release);
        let asked = leases.is_asked_to_end(generation);
        leases.service_ended(generation, unsaved_files::time(crate::cpu::now_nanos()));
        // CranOS only reads a stick, so its service leaves no open change.
        if core::ptr::eq(self, main_service()) && leases.needs_mount() {
            crate::unsaved_files::look_for_losses();
            if !asked {
                self.plan_restart();
            }
        }
        drop(leases);
        if asked {
            self.rpc.forget_hung();
        }
    }

    /// Linux hangs in the request that the service took last, so the service ends.
    pub(crate) fn request_hangs(&self) {
        // A service for a stick starts only when the person opens a stick, and that can be another one.
        if core::ptr::eq(self, main_service()) && self.rpc.hangs() {
            crate::kprintln!("[storage-service] a request hangs, no later service gets it");
        }
    }

    fn plan_restart(&self) {
        let now = crate::cpu::now_nanos();
        let next = self.restarts.lock().after_crash(now);
        crate::kprintln!(
            "[storage-service] ended without an unmount, starts again: {}",
            next.is_some()
        );
        self.restart_ns.store(next.unwrap_or(0), Ordering::Release);
        self.back_until_ns.store(
            next.map_or(0, |at| at.saturating_add(RESTART_NS)),
            Ordering::Release,
        );
        if next.is_none() {
            crate::unsaved_files::disks_stay_closed();
        }
    }

    pub(in crate::storage_bridge) fn poll_restart(&self) {
        let now = crate::cpu::now_nanos();
        let next = self.restart_ns.load(Ordering::Acquire);
        // The place of the ended guest is free one moment later.
        if next != 0 && now >= next && !crate::tools::is_storage_service_running() {
            self.restart_ns.store(0, Ordering::Release);
            if let Err(why) = crate::tools::start_storage_service_vm() {
                crate::kprintln!("[storage-service] no start after the crash: {why}");
                self.back_until_ns.store(0, Ordering::Release);
            }
        }
        let until = self.back_until_ns.load(Ordering::Acquire);
        if until != 0 && (self.is_ready() || now >= until) {
            self.back_until_ns.store(0, Ordering::Release);
            if !self.is_ready() {
                crate::unsaved_files::disks_stay_closed();
            }
        }
    }

    pub(crate) fn end(&self, generation: u64) {
        self.note_end(generation);
        self.close_volumes();
        self.stopping.store(false, Ordering::Release);
        self.set_polling(false);
        self.set_pooled_slot(None);
        self.disks.abort();
        self.rpc.abort(generation);
        LEASES
            .lock()
            .release_service_generation(generation, unsaved_files::time(crate::cpu::now_nanos()));
        let _ =
            self.generation
                .compare_exchange(generation, 0, Ordering::AcqRel, Ordering::Acquire);
        UI_CHANGED.store(true, Ordering::Release);
    }
}
