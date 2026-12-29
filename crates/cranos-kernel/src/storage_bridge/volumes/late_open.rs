use super::super::{
    Box, LATE_FAULT_NS, LATE_NS, LEASES, OP_OPEN_VOLUME, Ordering, Poll, STATUS_OK, Service,
    SmallItemList, UI_CHANGED, VfsMessage, copy_utf8_prefix_into, flush_volume_identities,
    look_for_linux, look_or_silence, nvme, take_looks, vec, wait_for_rpc_async,
};

impl Service {
    pub(in crate::storage_bridge) fn opens_late(&self, disk: usize) -> bool {
        // The work itself holds the lock while it runs.
        let works = || self.late.try_lock().is_none_or(|late| late.is_some());
        self.disks.late().any(|(_, late)| late == disk)
            || self.disks.opens(disk) && self.is_ready() && works()
    }

    pub(in crate::storage_bridge) fn poll_late(&'static self) {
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

    pub(in crate::storage_bridge) async fn open_late(
        &'static self,
        generation: u64,
        disk: usize,
    ) -> bool {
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

    pub(in crate::storage_bridge) async fn start_again(&'static self, generation: u64) -> bool {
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

    pub(in crate::storage_bridge) fn open_volumes(&self) {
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

    pub(in crate::storage_bridge) fn close_volumes(&self) {
        let mut opening = self.opening.lock();
        self.ready.store(false, Ordering::Release);
        if let Some(new) = opening.take() {
            new.cancel(&mut self.broker.lock());
        }
    }
}
