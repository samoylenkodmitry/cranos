use super::*;

/// Returns `Some((generation, rw))` if `vol_name` is actively mounted by `storage-service`.
pub fn active_service_vol(vol_name: &str) -> Option<(u64, bool)> {
    let found = LEASES.lock().active_service_vol(vol_name)?;
    service_with(found.0)?.is_ready().then_some(found)
}

/// The volumes that the running service can write.
pub fn writable_volumes() -> Vec<String> {
    let volumes = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(volumes.len());
    for (disk, owner) in volumes {
        if !disk.is_esp
            && matches!(
                owner,
                PartitionOwner::StorageService {
                    rw: true,
                    mounted: true,
                    ..
                }
            )
        {
            out.push(disk.vol_name);
        }
    }
    out
}

/// If CranOS may go past the service to the disk of a volume.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direct {
    Now,
    /// The service writes its last changes, or it starts again after a crash.
    Later,
    /// The journal of the disk has changes, and no service brings them to their place.
    Never,
}

pub fn direct_read(vol_name: &str) -> Direct {
    match LEASES.lock().direct_read(vol_name) {
        DirectRead::Allowed => Direct::Now,
        DirectRead::AfterUnmount => Direct::Later,
        DirectRead::AfterMount if main_service().back_until_ns.load(Ordering::Acquire) != 0 => {
            Direct::Later
        }
        DirectRead::AfterMount => Direct::Never,
    }
}

/// The service starts again after a crash, so this volume is there in a moment.
pub fn comes_back(vol_name: &str) -> bool {
    let leases = LEASES.lock();
    leases.direct_read(vol_name) == DirectRead::AfterMount
        && main_service().back_until_ns.load(Ordering::Acquire) != 0
}

/// A crash of the service can have taken one of these changes.
pub fn lost_changes(vol_name: &str, unsaved: Unsaved) -> bool {
    unsaved != Unsaved::NONE && LEASES.lock().lost_changes(vol_name, unsaved)
}

pub fn last_crash(vol_name: &str) -> Option<unsaved_files::Time> {
    LEASES.lock().last_crash(vol_name)
}

/// ext4 gets its names to the disk each second. See `storage_svc.c`.
pub fn names_after(vol_name: &str) -> unsaved_files::Time {
    let ext4 = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .is_some_and(|(desc, _)| desc.fs_kind == FsKind::Ext4);
    if ext4 {
        unsaved_files::EXT4_NAMES_AFTER
    } else {
        unsaved_files::WRITTEN_AFTER
    }
}

/// The volumes that the running service mounted, with their file systems.
pub fn service_volumes() -> Vec<(String, FsKind)> {
    let volumes = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(volumes.len());
    for (desc, owner) in volumes {
        if matches!(owner, PartitionOwner::StorageService { mounted: true, .. }) {
            out.push((desc.vol_name, desc.fs_kind));
        }
    }
    out
}

/// The number that the format of this volume gave to it, or nothing. It stays when the disks change
/// their order.
pub fn volume_id(vol_name: &str) -> Vec<u8> {
    LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(desc, _)| desc.volume_id.clone())
        .unwrap_or_default()
}

/// Why nobody may write to a disk: a Linux sleeps there, or nobody can know.
pub fn closed_by_linux() -> Option<&'static str> {
    LEASES.lock().closed.why()
}

/// Current read-only lock state and user-facing explanation (naming the affected disk or PCI place).
pub fn closed_state() -> (Closed, Option<String>) {
    let closed = LEASES.lock().closed;
    (closed, closed.tell(disk_name))
}

/// Explicitly acknowledges currently unreadable or unstarted disks so healthy disks can be
/// remounted read-write without physically unplugging failed hardware.
///
/// Fails closed if an actual hibernated Linux was detected or if an unrefuted UEFI
/// `HibernateLocation` variable is present.
pub fn allow_writes_with_faulted_disk() -> Result<bool, String> {
    let places = crate::block::not_started_places();
    let changed = {
        let mut leases = LEASES.lock();
        leases
            .acknowledge_unreadable_disks(
                crate::boot_slots::hibernate_location(),
                crate::block::inside_count(),
                &places,
            )
            .map_err(String::from)?
    };
    if changed {
        crate::kprintln!(
            "[storage] user acknowledged unreadable/unstarted disk(s); unlocking healthy disks"
        );
        main_service().late_ns.store(0, Ordering::Relaxed);
        UI_CHANGED.store(true, Ordering::Release);
        crate::smp::wake_bsp();
    }
    Ok(changed)
}

/// Returns the registered partition descriptor and current [`cranos_runtime::storage_service::FileMap`]
/// for `vol_name`, refreshing partition discovery once if needed.
pub fn vol_file_map(
    vol_name: &str,
) -> Option<(PartitionDesc, cranos_runtime::storage_service::FileMap)> {
    LEASES.lock().file_map_by_vol(vol_name)
}

/// Why a file of this volume cannot open now, when its disk gives no answer.
pub fn why_silent(vol_name: &str) -> Option<String> {
    let disk_idx = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(part, _)| part.disk_idx)?;
    let silent = nvme::is_silent(disk_idx) || main_service().opens_late(disk_idx);
    silent.then(|| user_message::silent_disk(&disk_name(disk_idx)))
}

/// Waits for a short time until the disk of this volume answers and the service opened the volume.
pub async fn disk_answers(vol_name: &str) -> Result<(), String> {
    let limit = crate::cpu::now_nanos().saturating_add(nvme::RECOVERY_WAIT);
    while let Some(why) = why_silent(vol_name) {
        if crate::cpu::now_nanos() >= limit {
            return Err(why);
        }
        cranos_runtime::checkpoint().await;
    }
    Ok(())
}

/// Says why the service cannot write to this volume.
pub fn why_read_only(vol: &str) -> String {
    if let Some(why) = why_silent(vol) {
        return why;
    }
    let leases = LEASES.lock();
    if let Some(why) = leases.closed.tell(disk_name) {
        return why;
    }
    if let Some(why) = leases.closed_by_faulted_disk(vol) {
        return String::from(why);
    }
    if sticks::is_stick(vol) {
        return String::from("CranOS only reads USB sticks.");
    }
    if let Some(why) = leases.closed_by_windows(vol) {
        return String::from(why);
    }
    let mut out = String::new();
    write_storage_ro_reason_into(vol, &mut out);
    out
}

/// Says why a program cannot have its home in this folder, when the service only reads there.
pub fn why_home_is_closed(folder: &str) -> Option<String> {
    let mut svc_path = String::with_capacity(folder.len().saturating_add(4));
    let (vol_len, writes) = parse_live_service_target_into(folder, &mut svc_path)?;
    let (vol, _) = split_normalized_service_path(&svc_path, vol_len)?;
    (!writes).then(|| why_read_only(vol))
}

/// Returns true when the running service follows no link that a guest made.
pub fn guests_stay_in_folder() -> bool {
    main_service().stays_in_folder()
}

/// Like [`guests_stay_in_folder`] for the service of this volume.
pub fn requests_stay_inside(vol: &str) -> bool {
    service_for_volume(vol).is_some_and(Service::stays_in_folder)
}

/// Returns true when the service knows [`cranos_runtime::home_mark`].
pub fn marks_homes() -> bool {
    main_service().marks_homes.load(Ordering::Acquire)
}

/// Returns true when the service can compare the files of a home with their state at the close.
pub fn sums_homes() -> bool {
    main_service().sums_homes.load(Ordering::Acquire)
}

/// Returns true when the running service can replace a document in one step (`OP_REPLACE`).
pub fn can_replace() -> bool {
    main_service().can_replace.load(Ordering::Acquire)
}

/// Asks the service to bring all changes of the volume to the disk. The same number asks for the answer.
pub fn sync_volume(vol: &str, number: u64) -> Result<RpcTicket, Refusal> {
    let service = service_for_volume(vol).filter(|service| service.generation() != 0);
    let Some(service) = service else {
        return Err(match direct_read(vol) {
            Direct::Now => Refusal::Unmounted,
            Direct::Later => Refusal::Later,
            Direct::Never => Refusal::Unknown,
        });
    };
    if !service.is_ready() {
        return Err(Refusal::Later);
    }
    if !service.syncs_volumes.load(Ordering::Acquire) {
        return Err(Refusal::Unknown);
    }
    let mut payload = Vec::with_capacity(1 + vol.len());
    payload.push(b'/');
    payload.extend_from_slice(vol.as_bytes());
    submit_vfs2_rpc(vol, false, OP_SYNC_VOLUME, number, 0, 0, 0, payload)
        .map_err(|_| Refusal::Later)
}

pub(crate) fn note_page_fault(fault: PageFault) {
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let count = FAULTS.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        crate::kprintln!(
            "[storage-service] page fault {count} in a hypercall: address={:#x} error={:#x}",
            fault.address,
            fault.error_code
        );
    }
}

impl Service {
    pub(crate) fn handle_hello(&self, report: &[u8]) -> u64 {
        let generation = self.generation();
        if generation == 0 {
            return u64::MAX;
        }
        let mut volumes = Vec::new();
        let Some(feats) = parse_storage_hello(report, |vol, rw| {
            volumes.push((String::from(vol), rw));
        }) else {
            return u64::MAX;
        };
        let confirmed = volumes.len() as u64;
        if !feats.guests_stay_in_folder {
            crate::kprintln!(
                "[storage] STORAGE.CPO is too old. A guest can leave its granted folder through a link."
            );
        }
        self.guests_stay_in_folder
            .store(feats.guests_stay_in_folder, Ordering::Release);
        if !feats.marks_homes {
            crate::kprintln!(
                "[storage] STORAGE.CPO is too old. A program with a home folder starts fresh after each close."
            );
        }
        self.marks_homes.store(feats.marks_homes, Ordering::Release);
        self.sums_homes.store(feats.sums_homes, Ordering::Release);
        self.can_replace.store(feats.can_replace, Ordering::Release);
        self.syncs_volumes
            .store(feats.syncs_volumes, Ordering::Release);
        self.opens_volumes
            .store(feats.opens_volumes, Ordering::Release);
        self.gives_cache.store(feats.gives_cache, Ordering::Release);
        self.limits_cache
            .store(feats.limits_cache, Ordering::Release);
        self.mounted(generation, feats.protects_files, volumes);
        confirmed
    }

    pub(super) fn mounted(&self, generation: u64, protects: bool, volumes: Vec<(String, bool)>) {
        let mut opening = self.opening.lock();
        let now = self.time();
        *opening = Some(Opening::new(
            &mut self.broker.lock(),
            generation,
            protects,
            volumes,
            now,
        ));
        drop(opening);
        self.open_volumes();
    }

    pub(super) fn opens_late(&self, disk: usize) -> bool {
        // The work itself holds the lock while it runs.
        let works = || self.late.try_lock().is_none_or(|late| late.is_some());
        self.disks.late().any(|(_, late)| late == disk)
            || self.disks.opens(disk) && self.is_ready() && works()
    }

    pub(super) fn poll_late(&'static self) {
        let mut late = self.late.lock();
        if let Some(work) = late.as_mut() {
            if let Poll::Ready(is_done) = nvme::poll_for(work, 0) {
                *late = None;
                let pause = if is_done { LATE_NS } else { LATE_FAULT_NS };
                self.late_ns.store(
                    crate::cpu::now_nanos().saturating_add(pause),
                    Ordering::Relaxed,
                );
            }
            return;
        }
        let is_busy =
            !self.is_ready() || self.is_stopping() || self.is_ejecting() || self.eject_received();
        if is_busy || crate::cpu::now_nanos() < self.late_ns.load(Ordering::Relaxed) {
            return;
        }
        self.late_ns.store(
            crate::cpu::now_nanos().saturating_add(LATE_NS),
            Ordering::Relaxed,
        );
        let generation = self.generation();
        let (is_closed, unknown) = {
            let leases = LEASES.lock();
            (
                leases.closed.is_closed(),
                leases.unacknowledged_unknown_disk(crate::block::inside_count()),
            )
        };
        if self.only_reads.load(Ordering::Relaxed) && !is_closed {
            *late = Some(Box::pin(self.start_again(generation)));
            return;
        }
        // An older STORAGE.CPO mounts nothing after its start.
        let opens = self.opens_volumes.load(Ordering::Acquire);
        let mut disks = unknown
            .into_iter()
            .chain(self.disks.late().map(|(_, disk)| disk).filter(|_| opens));
        if let Some(disk) = disks.find(|&disk| !nvme::is_silent(disk)) {
            *late = Some(Box::pin(self.open_late(generation, disk)));
        }
    }

    pub(super) async fn open_late(&'static self, generation: u64, disk: usize) -> bool {
        let Some(look) = look_or_silence(disk).await else {
            return true;
        };
        if self.generation() != generation {
            return true;
        }
        flush_volume_identities().await;
        let named = take_looks(vec![look]);
        crate::ext4::add_volumes(named.ext4);
        crate::ntfs::add_volumes(named.ntfs);
        crate::exfat::add_volumes(named.exfat);
        look_for_linux();
        flush_volume_identities().await;
        let (is_closed, unknown) = {
            let leases = LEASES.lock();
            (
                leases.closed.is_closed(),
                leases.unacknowledged_unknown_disk(crate::block::inside_count()),
            )
        };
        if self.only_reads.load(Ordering::Relaxed) && !is_closed {
            // The next turn starts the service again, and it opens all volumes.
            return true;
        }
        let mut is_done = unknown != Some(disk);
        if !self.opens_volumes.load(Ordering::Acquire) {
            return is_done;
        }
        let mut slots: SmallItemList<usize, 16> = SmallItemList::new();
        for (slot, of) in self.disks.late() {
            if of == disk {
                slots.push(slot);
            }
        }
        for &slot in slots.iter() {
            let Some((vol, serial)) = LEASES.lock().open_late(generation, slot) else {
                is_done = false;
                continue;
            };
            self.disks.open_again(slot);
            let payload = serial.into_bytes();
            let request = VfsMessage {
                status: STATUS_OK,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload,
            };
            let deadline = self.time_limit();
            let reply = match self.enqueue(generation, OP_OPEN_VOLUME, request, deadline) {
                Ok(ticket) => wait_for_rpc_async(ticket).await,
                Err(status) => Err(status),
            };
            if self.generation() != generation {
                return true;
            }
            let mut vol_buf = [0u8; 64];
            let vol_log = copy_utf8_prefix_into(&vol, &mut vol_buf);
            match reply {
                Ok(reply) if reply.status == STATUS_OK => {
                    let protects = LEASES.lock().protects_files(generation);
                    self.mounted(generation, protects, vec![(vol, reply.aux0 != 0)]);
                }
                Ok(VfsMessage { status, .. }) | Err(status) => {
                    crate::kprintln!(
                        "[storage] the service did not open {vol_log}: status {status}"
                    );
                    // The guest can still finish the mount after the limit. It gets the same request again.
                    self.disks.still_late(slot);
                    is_done = false;
                    continue;
                }
            }
            while self.opening.lock().is_some() {
                if self.generation() != generation {
                    return true;
                }
                self.pump();
                cranos_runtime::checkpoint().await;
            }
            crate::kprintln!("[storage] {vol_log} is open, its disk answers again");
        }
        // The launcher can show the programs of this disk.
        crate::disk_look::start();
        crate::program_icons::retry();
        is_done
    }

    pub(super) async fn start_again(&'static self, generation: u64) -> bool {
        crate::kprintln!("[storage] all disks answered. The service starts again and can write.");
        if self.eject_later().await.is_err() {
            return false;
        }
        while self.generation() == generation {
            cranos_runtime::checkpoint().await;
        }
        self.restart_ns
            .store(crate::cpu::now_nanos(), Ordering::Release);
        true
    }

    pub(super) fn open_volumes(&self) {
        let mut opening = self.opening.lock();
        if opening
            .as_mut()
            .is_some_and(|new| new.poll(&mut self.broker.lock()))
            && let Some(new) = opening.take()
        {
            new.finish();
            for slot in LEASES.lock().mounted_slots(self.generation()) {
                self.disks.opened(slot);
            }
            self.ready.store(true, Ordering::Release);
            let (began, now) = (
                self.began_ns.load(Ordering::Relaxed),
                crate::cpu::now_nanos(),
            );
            crate::kprintln!(
                "[storage-service] ready {} ms after its start, {} ms after the power-on",
                now.saturating_sub(began) / 1_000_000,
                now / 1_000_000
            );
            UI_CHANGED.store(true, Ordering::Release);
            crate::smp::wake_bsp();
        }
    }

    pub(super) fn close_volumes(&self) {
        let mut opening = self.opening.lock();
        self.ready.store(false, Ordering::Release);
        if let Some(new) = opening.take() {
            new.cancel(&mut self.broker.lock());
        }
    }

    pub(crate) fn handle_recv<E>(
        &self,
        max_buf: usize,
        deliver: impl FnOnce(&[u8; HEADER_BYTES], &[u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        let max_pay = max_buf
            .saturating_sub(HEADER_BYTES)
            .min(MAX_VFS_BULK_PAYLOAD_BYTES);
        let received = self.rpc.receive(|op, frame| {
            let payload = &frame.payload[..frame.payload.len().min(max_pay)];
            let hdr = cranos_runtime::vfs_bridge::encode_reply_header_v2(
                cranos_runtime::vfs_bridge::VfsReplyHeader {
                    magic: VFS2_MAGIC,
                    op,
                    status: frame.status,
                    arg0: frame.arg0,
                    arg1: frame.arg1,
                    payload_len: payload.len(),
                    aux0: frame.aux0,
                    aux1: frame.aux1,
                },
            );
            deliver(&hdr, payload)?;
            // The mailbox is locked here, so a request that is out of time is never marked.
            if op == OP_SYNC_UNMOUNT {
                self.eject_received.store(true, Ordering::Release);
            }
            Ok(HEADER_BYTES + payload.len())
        })?;
        Ok(received.unwrap_or(0))
    }

    pub(crate) fn stopped(&self) {
        let generation = self.generation();
        self.note_end(generation);
        self.close_volumes();
        self.broker.lock().abort_generation(generation);
        self.rpc.abort(generation);
    }

    pub(crate) fn handle_send(&self, reply: Option<([u8; HEADER_BYTES], Vec<u8>)>) -> bool {
        let message = reply.and_then(|(hdr, payload)| {
            let decoded = decode_vfs2_reply_header(&hdr)?;
            let data = VfsMessage {
                status: decoded.status,
                arg0: decoded.arg0,
                arg1: decoded.arg1,
                aux0: decoded.aux0,
                aux1: decoded.aux1,
                payload,
            };
            Some((decoded.op, data))
        });
        let accepted = self.rpc.complete(message);
        self.next_request.replied();
        crate::smp::wake_bsp();
        accepted
    }
}
