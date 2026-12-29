use super::super::{Arc, AtomicBool, Closed, LEASES, Ordering, SpinMutex, VOLUMES_MAP_PATH};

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

pub(in crate::storage_bridge) async fn flush_volume_identities() {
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
