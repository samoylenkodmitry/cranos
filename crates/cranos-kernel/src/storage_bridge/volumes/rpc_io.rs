use super::super::{
    AtomicU64, HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_SYNC_UNMOUNT, Opening, Ordering,
    PageFault, Service, String, VFS2_MAGIC, Vec, VfsMessage, decode_vfs2_reply_header,
    parse_storage_hello,
};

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

    pub(in crate::storage_bridge) fn mounted(
        &self,
        generation: u64,
        protects: bool,
        volumes: Vec<(String, bool)>,
    ) {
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
