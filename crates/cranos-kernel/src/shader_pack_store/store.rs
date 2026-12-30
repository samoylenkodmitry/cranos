use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::join_strs_into;
use cranos_runtime::shader_pack_store::{
    MAX_SHADER_STORE_BYTES, ShaderPackStore, ShaderStoreIo, restore_store_from,
};

use crate::fat32;
use crate::kprintln;

const fn parse_u64_const(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut acc = 0u64;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u64;
        }
        i += 1;
    }
    acc
}

pub(super) const PINNED_COMPILER_ID: u64 = parse_u64_const(env!("CRANOS_PINNED_COMPILER_ID"));

pub(super) struct Fat32ShaderStoreIo;

impl ShaderStoreIo for Fat32ShaderStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, MAX_SHADER_STORE_BYTES) {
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

pub(super) struct KernelStoreState {
    pub(super) store: ShaderPackStore,
    pub(super) active_bank: Option<usize>,
    pub(super) unreadable_banks: usize,
    pub(super) corrupt_banks: usize,
    pub(super) store_unavailable: Option<String>,
    pub(super) warnings: Vec<String>,
}

impl KernelStoreState {
    const fn new() -> Self {
        Self {
            store: ShaderPackStore::new(PINNED_COMPILER_ID),
            active_bank: None,
            unreadable_banks: 0,
            corrupt_banks: 0,
            store_unavailable: None,
            warnings: Vec::new(),
        }
    }
}

pub(super) static STORE_STATE: Mutex<KernelStoreState> = Mutex::new(KernelStoreState::new());
pub(super) static STORE_IO_LOCK: Mutex<()> = Mutex::new(());

/// Restores the persistent two-bank shader pack provenance store from ESP FAT32 at boot.
pub fn restore() {
    let _io_guard = STORE_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let restored = restore_store_from(&Fat32ShaderStoreIo, PINNED_COMPILER_ID);
    for warn in &restored.warnings {
        kprintln!("[shader-store] warning: {warn}");
    }
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[shader-store] restored CRANSHD bank={bank} gen={} entries={} compiler={:#018x}",
            restored.store.generation,
            restored.store.total_provenance_entries(),
            restored.store.pinned_compiler_id
        );
    }
    let suspend = restored.should_suspend_store();
    let mut st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.store = restored.store;
    st.active_bank = restored.active_bank;
    st.unreadable_banks = restored.unreadable_banks;
    st.corrupt_banks = restored.corrupt_banks;
    st.warnings = restored.warnings;
    st.store_unavailable = if suspend {
        let cap: usize = st.warnings.iter().map(|w| w.len() + 2).sum();
        let mut s = String::with_capacity(cap);
        join_strs_into(&mut s, &st.warnings, "; ");
        Some(s)
    } else {
        None
    };
}

/// Returns compact JSON describing the multi-SM shader pack matrix and provenance store state.
pub fn status_json() -> String {
    let st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::with_capacity(1024);
    st.store.write_status_json(
        st.active_bank,
        st.unreadable_banks,
        st.corrupt_banks,
        st.store_unavailable.as_deref(),
        &st.warnings,
        &mut out,
    );
    out
}
