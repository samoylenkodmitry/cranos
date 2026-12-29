use super::super::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, CacheLimit, CacheRequests, GuestBell, NextRequest,
    Ordering, PausedClock, Restarts, RpcMailbox, Service, ServiceView, SparseVmId, SpinMutex,
    StoragePartBlkChannel, StorageRpcBroker, main_service,
};

impl Service {
    pub(in crate::storage_bridge) const fn new(index: usize) -> Self {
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

    pub(in crate::storage_bridge) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(in crate::storage_bridge) fn stays_in_folder(&self) -> bool {
        self.guests_stay_in_folder.load(Ordering::Acquire)
    }

    pub(in crate::storage_bridge) fn eject_received(&self) -> bool {
        self.eject_received.load(Ordering::Acquire)
    }

    pub(in crate::storage_bridge) fn is_ejecting(&self) -> bool {
        let generation = self.generation();
        generation != 0 && self.eject_gen.load(Ordering::Acquire) == generation
    }

    pub(in crate::storage_bridge) fn view(&self) -> ServiceView {
        ServiceView {
            generation: self.generation(),
            ready: self.is_ready(),
            stopping: self.is_stopping(),
            eject_received: self.eject_received(),
        }
    }

    pub(in crate::storage_bridge) fn wake(&self) {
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
