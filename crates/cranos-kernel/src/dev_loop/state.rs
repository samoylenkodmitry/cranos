use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::AtomicU64;
use std::sync::Mutex;

use cranos_runtime::builder::BuildBackend;
use cranos_runtime::dev_loop::{
    DevCaller, DevLedger, DevStoreIo, MAX_DEV_STORE_BYTES, SourceSnapshotStore,
};

use crate::build_job::Slot;
use crate::fat32;
use crate::sync::SpinMutex;

pub(super) const MAX_TRACKED_JOBS: usize = 16;
pub(super) const MAX_VERIFIED_TRIAL_RECEIPTS: usize = 16;

pub(super) struct Fat32DevStoreIo;

impl DevStoreIo for Fat32DevStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, MAX_DEV_STORE_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

#[derive(Clone, Debug)]
pub(super) struct DevBuildReport {
    pub(super) build_id: u64,
    pub(super) snapshot_id: u64,
    pub(super) source_sha256: [u8; 32],
    pub(super) backend: BuildBackend,
    pub(super) caller: DevCaller,
    pub(super) parent_receipt_id: Option<u64>,
    pub(super) ok: bool,
    pub(super) artifact_name: Option<String>,
    pub(super) artifact_sha256: Option<[u8; 32]>,
    pub(super) receipt_id: Option<u64>,
    pub(super) receipt_error: Option<String>,
    pub(super) metrics: String,
    pub(super) log: String,
    pub(super) error: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct DevTestReport {
    pub(super) test_id: u64,
    pub(super) kind: &'static str,
    pub(super) artifact_sha256: [u8; 32],
    pub(super) caller: DevCaller,
    pub(super) parent_receipt_id: Option<u64>,
    pub(super) ok: bool,
    pub(super) exit_code: i32,
    pub(super) fault_vector: Option<u64>,
    pub(super) receipt_id: Option<u64>,
    pub(super) receipt_error: Option<String>,
    pub(super) stdout: String,
    pub(super) stderr: String,
    pub(super) error: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct PendingDriverTrialLink {
    pub(super) job_id: u64,
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) caller: DevCaller,
    pub(super) source_sha256: Option<[u8; 32]>,
    pub(super) parent_receipt_id: Option<u64>,
    pub(super) commit_failed_once: bool,
}

pub(super) type TrialIdentityKey = (String, u32, [u8; 32], Option<[u8; 32]>);

pub(super) struct DevLoopState {
    pub(super) ledger: DevLedger,
    pub(super) active_bank: Option<usize>,
    pub(super) store_unavailable: Option<String>,
    pub(super) snapshots: SourceSnapshotStore,
    pub(super) builds: Vec<(u64, DevBuildReport)>,
    pub(super) tests: Vec<(u64, DevTestReport)>,
    pub(super) pending_build: Option<(u64, u64, [u8; 32], BuildBackend)>,
    pub(super) pending_test: Option<(u64, [u8; 32])>,
    pub(super) pending_driver_trial: Option<PendingDriverTrialLink>,
    pub(super) verified_trial_receipts: Vec<(TrialIdentityKey, u64)>,
    pub(super) verified_worker_test_receipts: Vec<([u8; 32], u64)>,
    pub(super) verified_kernel_guest_receipts: Vec<([u8; 32], u64)>,
    pub(super) last_build_id: Option<u64>,
    pub(super) last_test_id: Option<u64>,
}

impl DevLoopState {
    const fn new() -> Self {
        Self {
            ledger: DevLedger::new(),
            active_bank: None,
            store_unavailable: None,
            snapshots: SourceSnapshotStore::new(),
            builds: Vec::new(),
            tests: Vec::new(),
            pending_build: None,
            pending_test: None,
            pending_driver_trial: None,
            verified_trial_receipts: Vec::new(),
            verified_worker_test_receipts: Vec::new(),
            verified_kernel_guest_receipts: Vec::new(),
            last_build_id: None,
            last_test_id: None,
        }
    }
}

pub(super) static DEV_STATE: SpinMutex<DevLoopState> = SpinMutex::new(DevLoopState::new());
pub(super) static DEV_PERSIST_LOCK: Mutex<()> = Mutex::new(());
pub(super) static DEV_BUILD_SLOT: Mutex<Slot<DevBuildReport>> = Mutex::new(Slot::new());
pub(super) static DEV_TEST_SLOT: Mutex<Slot<DevTestReport>> = Mutex::new(Slot::new());
pub(super) static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn build_slot() -> std::sync::MutexGuard<'static, Slot<DevBuildReport>> {
    DEV_BUILD_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn test_slot() -> std::sync::MutexGuard<'static, Slot<DevTestReport>> {
    DEV_TEST_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn persist_lock() -> std::sync::MutexGuard<'static, ()> {
    DEV_PERSIST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
