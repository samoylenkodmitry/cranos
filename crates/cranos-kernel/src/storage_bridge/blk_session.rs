use super::*;
use crate::start_reads::Bytes;

pub(super) const OPENS: u8 = 0;
pub(super) const OPEN: u8 = 1;
pub(super) const LATE: u8 = 2;
pub(super) const LATE_NS: u64 = 1_000_000_000;
pub(super) const LATE_FAULT_NS: u64 = 30_000_000_000;

pub(super) struct Part {
    pub(super) channel: ApBlkChannel,
    pub(super) state: AtomicU8,
    pub(super) disk: SpinMutex<Option<OpenDisk>>,
    pub(super) usb: SpinMutex<Option<crate::xhci::Reply>>,
}

/// The requests of the storage guest to its partitions. [`StorageLeaseTable`] checks the bounds.
pub struct StoragePartBlkChannel {
    pub(super) generation: AtomicU64,
    pub(super) parts: [Part; MAX_STORAGE_PARTITIONS],
}

impl StoragePartBlkChannel {
    pub const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            parts: [const {
                Part {
                    channel: ApBlkChannel::new(),
                    state: AtomicU8::new(OPENS),
                    disk: SpinMutex::new(None),
                    usb: SpinMutex::new(None),
                }
            }; MAX_STORAGE_PARTITIONS],
        }
    }

    pub fn abort(&self) {
        for part in &self.parts {
            part.channel.abort();
        }
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_pending())
    }

    #[inline]
    pub(crate) fn has_reply(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_reply())
    }

    pub(crate) fn part(&self, slot: usize) -> Option<&ApBlkChannel> {
        self.parts.get(slot).map(|part| &part.channel)
    }

    pub(super) fn open(&self, generation: u64, slots: &[LeasedPartitionSlot], silent: &[usize]) {
        self.generation.store(generation, Ordering::Release);
        for (index, part) in self.parts.iter().enumerate() {
            part.channel.reset();
            *part.usb.lock() = None;
            let disk = slots
                .iter()
                .find(|slot| slot.slot == index)
                .map(|slot| slot.desc.disk_idx);
            let is_silent = disk.is_some_and(|disk| silent.contains(&disk));
            part.state
                .store(if is_silent { LATE } else { OPENS }, Ordering::Relaxed);
            // Another drive than NVMe has no entry.
            *part.disk.lock() = disk.and_then(|disk| OpenDisk::new(disk).ok());
        }
    }

    pub(super) fn late(&self) -> impl Iterator<Item = (usize, usize)> {
        let late = self
            .parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.state.load(Ordering::Relaxed) == LATE);
        late.filter_map(|(slot, part)| Some((slot, part.disk.lock().as_ref()?.index)))
    }

    pub(super) fn open_again(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            let mut disk = part.disk.lock();
            *disk = disk.and_then(|disk| OpenDisk::new(disk.index).ok());
            part.state.store(OPENS, Ordering::Relaxed);
        }
    }

    pub(super) fn opens(&self, disk: usize) -> bool {
        let opens = |part: &Part| part.state.load(Ordering::Relaxed) == OPENS;
        self.parts
            .iter()
            .any(|part| opens(part) && part.disk.lock().is_some_and(|of| of.index == disk))
    }

    pub(super) fn still_late(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(LATE, Ordering::Relaxed);
        }
    }

    pub(super) fn opened(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(OPEN, Ordering::Relaxed);
        }
    }

    pub(crate) fn step(&self) -> bool {
        let generation = self.generation.load(Ordering::Acquire);
        let mut ended = false;
        for (slot, part) in self.parts.iter().enumerate() {
            ended |= part.channel.step(|request, job| {
                let mut disk = part.disk.lock();
                let mut usb = part.usb.lock();
                if part.state.load(Ordering::Relaxed) == OPENS
                    && disk.is_some_and(|disk| nvme::is_silent(disk.index))
                {
                    crate::kprintln!("[storage] the disk of partition {slot} gives no answer. The service goes on without it.");
                    part.state.store(LATE, Ordering::Relaxed);
                }
                if part.state.load(Ordering::Relaxed) == LATE {
                    return Some(Err(()));
                }
                if let Some(request) = request {
                    *usb = None;
                    match start(generation, slot, request, *disk) {
                        Ok(Started::Nvme(started)) => *job = Some(started),
                        Ok(Started::Usb(reply)) => *usb = Some(reply),
                        Err(reply) => return Some(reply),
                    }
                }
                if let Some(reply) = &*usb {
                    let data = reply.take()?;
                    *usb = None;
                    return Some(data.map(Bytes::from).map_err(|_| ()));
                }
                let Some(job) = job else {
                    return Some(Err(()));
                };
                let (opened, result) = job.poll()?;
                *disk = Some(opened);
                Some(result.map(Bytes::from).map_err(|_| ()))
            });
        }
        ended
    }
}

pub(super) enum Started {
    Nvme(Job),
    Usb(crate::xhci::Reply),
}

pub(super) fn start(
    generation: u64,
    slot: usize,
    request: Request,
    disk: Option<OpenDisk>,
) -> Result<Started, Reply> {
    let (offset, len) = match &request {
        Request::Read(offset, len) => (*offset, *len),
        Request::Write(offset, data) => (*offset, data.len()),
        Request::Flush => (0, 512),
    };
    let changes = !matches!(request, Request::Read(..));
    let (index, offset) = LEASES
        .lock()
        .bounds_check_io(generation, slot, offset, len, changes)
        .map_err(|error| {
            if error == CLAIMED_WRITE {
                crate::kprintln!("[storage] fault: {error}. Partition {slot} is read-only now.");
            }
            Err(())
        })?;
    let Some(disk) = disk else {
        if let (Request::Read(..), Some(number)) = (&request, crate::block::usb_number(index)) {
            return Ok(Started::Usb(crate::xhci::read(number, offset, len)));
        }
        // Only NVMe disks accept writes.
        return Err(match request {
            Request::Read(..) => {
                let mut data = vec![0; len];
                let result = crate::block::read_bytes(index, offset, &mut data);
                result.map(|_| data.into()).map_err(|_| ())
            }
            Request::Write(..) => Err(()),
            Request::Flush => Ok(Bytes::new()),
        });
    };
    Ok(Started::Nvme(match request {
        Request::Read(..) => Job::read(disk, vec![(offset, len)]),
        Request::Write(_, data) => Job::write(disk, vec![(offset, len)], data),
        Request::Flush => Job::flush(disk),
    }))
}

impl Service {
    pub(super) const fn new(index: usize) -> Self {
        Self {
            generation: AtomicU64::new(0),
            began_ns: AtomicU64::new(0),
            ready: AtomicBool::new(false),
            guests_stay_in_folder: AtomicBool::new(false),
            marks_homes: AtomicBool::new(false),
            sums_homes: AtomicBool::new(false),
            can_replace: AtomicBool::new(false),
            syncs_volumes: AtomicBool::new(false),
            opens_volumes: AtomicBool::new(false),
            gives_cache: AtomicBool::new(false),
            limits_cache: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            eject_received: AtomicBool::new(false),
            slow: AtomicBool::new(false),
            restarts: SpinMutex::new(Restarts::new()),
            ended: AtomicU64::new(0),
            restart_ns: AtomicU64::new(0),
            back_until_ns: AtomicU64::new(0),
            eject_gen: AtomicU64::new(0),
            unmount_gen: AtomicU64::new(0),
            polling: AtomicBool::new(false),
            pooled_slot: AtomicU32::new(u32::MAX),
            disks: StoragePartBlkChannel::new(),
            broker: SpinMutex::new(StorageRpcBroker::numbered(index)),
            rpc: RpcMailbox::new(),
            bell: GuestBell::new(),
            next_request: NextRequest::new(),
            opening: SpinMutex::new(None),
            late: SpinMutex::new(None),
            late_ns: AtomicU64::new(0),
            only_reads: AtomicBool::new(false),
            user_eject: SpinMutex::new(None),
            last_eject: SpinMutex::new(None),
            ram: AtomicU64::new(0),
            cache: SpinMutex::new(CacheRequests::new()),
            cache_limit: SpinMutex::new(CacheLimit::new()),
            clock: PausedClock::new(),
            pause_turn: SpinMutex::new(()),
            told_wait: AtomicU8::new(0),
        }
    }

    pub(crate) fn uses_ram(&self, id: SparseVmId) {
        self.ram.store(id.0, Ordering::Release);
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(super) fn stays_in_folder(&self) -> bool {
        self.guests_stay_in_folder.load(Ordering::Acquire)
    }

    pub(super) fn eject_received(&self) -> bool {
        self.eject_received.load(Ordering::Acquire)
    }

    pub(super) fn is_ejecting(&self) -> bool {
        let generation = self.generation();
        generation != 0 && self.eject_gen.load(Ordering::Acquire) == generation
    }

    pub(super) fn view(&self) -> ServiceView {
        ServiceView {
            generation: self.generation(),
            ready: self.is_ready(),
            stopping: self.is_stopping(),
            eject_received: self.eject_received(),
        }
    }

    pub(super) fn wake(&self) {
        if self.polling.load(Ordering::SeqCst) {
            return;
        }
        let pooled = self.pooled_slot.load(Ordering::Acquire);
        if pooled != u32::MAX {
            crate::svm_smp::wake_app_vcpu0(pooled as usize);
        }
    }

    pub(crate) fn set_pooled_slot(&self, slot: Option<usize>) {
        self.pooled_slot
            .store(slot.map_or(u32::MAX, |slot| slot as u32), Ordering::Release);
    }

    pub(crate) fn set_polling(&self, polling: bool) {
        self.polling.store(polling, Ordering::SeqCst);
    }

    pub(crate) fn waits_for_next(&self) -> bool {
        self.next_request.waits()
    }

    #[inline]
    pub(crate) fn has_news(&self) -> bool {
        self.rpc.pending() || self.is_stopping()
    }

    pub(crate) fn may_sleep(&self) -> bool {
        self.bell.sleep(|| self.rpc.pending())
    }

    #[inline]
    pub(crate) fn must_ring(&self) -> bool {
        self.bell.must_ring(self.rpc.pending())
    }

    pub(crate) fn ring(&self, write: impl FnOnce() -> bool) -> bool {
        self.bell.ring(self.rpc.pending(), write)
    }

    #[inline]
    pub(crate) fn keeps_awake(&self) -> bool {
        self.bell.keeps_awake(self.rpc.pending())
    }

    #[inline]
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    pub(crate) fn needs_poll(&self) -> bool {
        self.disks.has_pending()
            || !self.is_ready()
            || self.is_stopping()
            || self.is_ejecting()
            || self.eject_received()
            || self.tells_memory_wait()
    }

    pub(crate) fn serve_disks(&self) -> bool {
        let ended = self.disks.step();
        if ended {
            self.wake();
        }
        ended
    }
}

/// Returns true when the service with the disks of the computer takes requests.
#[inline]
pub fn is_service_ready() -> bool {
    main_service().is_ready()
}

pub(super) struct DiskLook {
    pub(super) disk: usize,
    pub(super) found: Look,
    pub(super) windows: Vec<(u64, WindowsDisk)>,
}

pub(super) fn look_at(disk: usize, with_windows: bool) -> DiskLook {
    let found = crate::block::disk_info(disk).map_or(
        Look {
            parts: Vec::new(),
            memory: None,
        },
        |info| {
            let size = info.total_sectors.saturating_mul(info.sector_size as u64);
            let read = |at, bytes: &mut [u8]| crate::block::read_bytes(disk, at, bytes).is_ok();
            disk_look::look(
                crate::boot_slots::hibernate_location(),
                info.sector_size,
                size,
                read,
            )
        },
    );
    let mut windows = Vec::new();
    if with_windows && crate::block::is_writable(disk) {
        for (part, probe) in &found.parts {
            if probe.kind() == FsKind::Ntfs {
                windows.push((
                    part.byte_start,
                    crate::ntfs::windows_disk(disk, part.part_num, part.byte_start),
                ));
            }
        }
    }
    DiskLook {
        disk,
        found,
        windows,
    }
}

const VOLUMES_MAP_MAX_BYTES: usize = 32 * 1024;
const VOLUMES_MAP_WAIT_NS: u64 = 3_000_000_000;
static IDENTITIES_LOADED: AtomicBool = AtomicBool::new(false);
static PENDING_IDENTITIES_SAVE: SpinMutex<Option<(u64, u64)>> = SpinMutex::new(None);

async fn wait_identities_ticket(ticket: u64, rev: u64) {
    let deadline = crate::cpu::now_nanos().saturating_add(VOLUMES_MAP_WAIT_NS);
    loop {
        if let Some(outcome) = crate::fat32::result(ticket) {
            if outcome.is_ok() {
                LEASES.lock().mark_volume_identities_persisted(rev);
            }
            return;
        }
        if crate::cpu::now_nanos() >= deadline {
            *PENDING_IDENTITIES_SAVE.lock() = Some((ticket, rev));
            return;
        }
        cranos_runtime::checkpoint().await;
    }
}

pub(super) fn init_volume_identities() {
    if IDENTITIES_LOADED.load(Ordering::Acquire) || crate::fat32::esp_count() == 0 {
        return;
    }
    IDENTITIES_LOADED.store(true, Ordering::Release);
    match crate::fat32::read_complete(VOLUMES_MAP_PATH, VOLUMES_MAP_MAX_BYTES) {
        Ok(bytes) => {
            let mut leases = LEASES.lock();
            leases.load_volume_identities(&bytes);
            crate::kprintln!(
                "[storage] loaded {} volume identity binding(s) from {}",
                leases.volume_identities().bindings().len(),
                VOLUMES_MAP_PATH
            );
        }
        Err(_) => {
            LEASES.lock().enable_identity_store();
        }
    }
}

pub(super) fn poll_pending_identities_save() {
    let mut pending = PENDING_IDENTITIES_SAVE.lock();
    let Some((ticket, rev)) = *pending else {
        return;
    };
    if let Some(outcome) = crate::fat32::result(ticket) {
        *pending = None;
        drop(pending);
        if outcome.is_ok() {
            LEASES.lock().mark_volume_identities_persisted(rev);
        }
    }
}

pub(super) fn queue_volume_identities_save() {
    poll_pending_identities_save();
    if crate::fat32::esp_count() == 0 || PENDING_IDENTITIES_SAVE.lock().is_some() {
        return;
    }
    let dirty = {
        let leases = LEASES.lock();
        if leases.closed == Closed::Asleep {
            None
        } else {
            leases.encode_dirty_volume_identities()
        }
    };
    let Some((rev, bytes)) = dirty else {
        return;
    };
    match crate::fat32::replace_only_later(VOLUMES_MAP_PATH, Arc::new(bytes)) {
        Ok(ticket) => {
            *PENDING_IDENTITIES_SAVE.lock() = Some((ticket, rev));
        }
        Err(why) => {
            crate::kprintln!("[storage] could not queue {}: {why}", VOLUMES_MAP_PATH);
        }
    }
}

pub(super) async fn flush_volume_identities() {
    init_volume_identities();
    if crate::fat32::esp_count() == 0 {
        return;
    }
    let pending = PENDING_IDENTITIES_SAVE.lock().take();
    if let Some((ticket, rev)) = pending {
        wait_identities_ticket(ticket, rev).await;
    }
    if PENDING_IDENTITIES_SAVE.lock().is_some() {
        return;
    }
    let dirty = {
        let leases = LEASES.lock();
        if leases.closed == Closed::Asleep {
            None
        } else {
            leases.encode_dirty_volume_identities()
        }
    };
    let Some((rev, bytes)) = dirty else {
        return;
    };
    match crate::fat32::replace_only_later(VOLUMES_MAP_PATH, Arc::new(bytes)) {
        Ok(ticket) => wait_identities_ticket(ticket, rev).await,
        Err(why) => {
            crate::kprintln!("[storage] could not save {}: {why}", VOLUMES_MAP_PATH);
        }
    }
}

/// Looks at the disks in the computer after the power-on. A disk without an answer gives no partitions. Returns the
/// newly named ext4, NTFS, and exFAT volumes so kernel direct readers use the exact same numbering as `storage-service`.
/// [`crate::sticks`] does the same for USB sticks, because they come and go.
pub fn refresh_partitions() -> NamedVolumes {
    init_volume_identities();
    poll_pending_identities_save();
    let count = crate::block::inside_count();
    let mut looks = Vec::with_capacity(count);
    for disk in 0..count {
        let look = look_at(disk, false);
        if !nvme::is_silent(look.disk) {
            looks.push(look);
        }
    }
    let named = take_looks(looks);
    queue_volume_identities_save();
    named
}

/// The first number that no ext4 volume of the computer has. `None`: a disk gave no answer yet, and its volumes can
/// need the next numbers.
pub fn free_ext4_number() -> Option<usize> {
    let leases = LEASES.lock();
    let number = leases.free_number(FsKind::Ext4);
    number.filter(|_| leases.unknown_disk(crate::block::inside_count()).is_none())
}

/// The first number that no exFAT volume of the computer has. `None`: an internal disk gave no answer yet.
pub fn free_exfat_number() -> Option<usize> {
    let leases = LEASES.lock();
    let number = leases.free_number(FsKind::Exfat);
    number.filter(|_| leases.unknown_disk(crate::block::inside_count()).is_none())
}

/// Safe starting index for removable USB exFAT volumes when an internal disk is still silent so
/// USB/Ventoy scanning never collides with low internal `exfat0..15` numbers.
pub fn safe_usb_exfat_start() -> usize {
    LEASES
        .lock()
        .free_number(FsKind::Exfat)
        .unwrap_or(0)
        .max(16)
}

pub(super) fn take_looks(looks: Vec<DiskLook>) -> NamedVolumes {
    let identities = crate::block::inside_identities();
    let mut guard = LEASES.lock();
    let mut named = NamedVolumes::default();
    for DiskLook { disk, found, .. } in &looks {
        if let Some(info) = crate::block::disk_info(*disk) {
            let (disk_id, unique_serial) = identities
                .get(*disk)
                .map(|(id, unique)| (id.clone(), *unique))
                .unwrap_or_else(|| (crate::block::disk_identity(*disk), false));
            named.extend(guard.name_volumes_with_identity(
                *disk,
                &disk_id,
                unique_serial,
                found,
                info.sector_size,
                crate::block::is_writable(*disk),
            ));
        }
    }
    for look in looks {
        for (vol, state) in guard.looked_at(look.disk, look.found.memory, &look.windows) {
            crate::kprintln!("[storage] {vol} is {state:?}, so the service only reads there");
        }
    }
    named
}

pub(super) fn disk_name(disk: usize) -> String {
    let model = nvme::disk_info(disk).map(|info| String::from(info.model.trim()));
    model.filter(|model| !model.is_empty()).unwrap_or_else(|| {
        let mut out = String::new();
        write_disk_fallback_name_into(disk, &mut out);
        out
    })
}

pub(super) fn look_for_linux() {
    let places = crate::block::not_started_places();
    let (is_new, closed) = {
        let mut leases = LEASES.lock();
        let (variable, disks) = (
            crate::boot_slots::hibernate_location(),
            crate::block::inside_count(),
        );
        (
            leases.look_for_linux_places(variable, disks, &places),
            leases.closed,
        )
    };
    if let (true, Some(text)) = (is_new, closed.tell(disk_name)) {
        crate::kprintln!("[storage] {text}");
        crate::zygote_bridge::set_notice(text);
    }
}

/// Reserves a legacy `CRANVOL1` byte range against `StorageLeaseTable` so dual-mount cannot occur.
pub fn claim_legacy_range(
    disk_idx: usize,
    byte_start: u64,
    byte_len: u64,
) -> Result<(), &'static str> {
    LEASES
        .lock()
        .claim_legacy_range(disk_idx, byte_start, byte_len)
}

/// Releases a previously reserved legacy `CRANVOL1` byte range.
pub fn release_legacy_range(disk_idx: usize, byte_start: u64, byte_len: u64) {
    LEASES
        .lock()
        .release_legacy_range(disk_idx, byte_start, byte_len);
}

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

pub(super) async fn look_or_silence(disk: usize) -> Option<DiskLook> {
    if nvme::is_silent(disk) {
        return None;
    }
    let look = look_later(|| look_at(disk, true)).await;
    (!nvme::is_silent(disk)).then_some(look)
}

impl Service {
    pub(super) fn begin(&self, generation: u64, slots: &[LeasedPartitionSlot], silent: &[usize]) {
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

    pub(super) fn note_end(&self, generation: u64) {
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
    }

    pub(super) fn plan_restart(&self) {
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

    pub(super) fn poll_restart(&self) {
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
