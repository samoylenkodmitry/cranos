use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_sdk::{
    DriverRegistry, DriverStoreIo, hex_decode_into, persist_registry_to,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::hex_encode_lower;

use crate::fat32;
use crate::sync::SpinMutex;

use super::host::HOST;

pub(in super::super) fn bytes_into_utf8_string(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes)
        .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
}

const MAX_SYSCALL_RX_SCRATCH_CAP: usize = 64 * 1024;
static SYSCALL_RX_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());

pub(in super::super) struct SyscallRxScratch(pub(in super::super) Vec<u8>);

impl SyscallRxScratch {
    pub(in super::super) fn take() -> Self {
        let mut buf = core::mem::take(&mut *SYSCALL_RX_SCRATCH.lock());
        buf.clear();
        Self(buf)
    }
}

impl Drop for SyscallRxScratch {
    fn drop(&mut self) {
        self.0.clear();
        if self.0.capacity() > MAX_SYSCALL_RX_SCRATCH_CAP {
            self.0.shrink_to(MAX_SYSCALL_RX_SCRATCH_CAP);
        }
        let buf = core::mem::take(&mut self.0);
        let mut slot = SYSCALL_RX_SCRATCH.lock();
        if slot.capacity() < buf.capacity() {
            *slot = buf;
        }
    }
}

pub(in super::super) struct Fat32DriverStoreIo;

impl DriverStoreIo for Fat32DriverStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, max_bytes) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

pub(in super::super) fn hex_encode(bytes: &[u8]) -> String {
    hex_encode_lower(bytes)
}

pub(in super::super) fn hex_decode_32(text: &str) -> Result<[u8; 32], String> {
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        return Err(String::from("expected 64-character hex SHA-256 digest"));
    }
    let mut out = [0u8; 32];
    match hex_decode_into(trimmed, &mut out) {
        Some(32) => Ok(out),
        _ => Err(String::from("invalid hex digit in SHA-256 digest")),
    }
}

pub(in super::super) fn persist_staged_registry(
    mut staged_registry: DriverRegistry,
    clear_pending_for: Option<&str>,
) -> Result<(), String> {
    let active_bank = HOST.lock().active_bank;
    let mut io = Fat32DriverStoreIo;
    let new_bank = persist_registry_to(&mut io, active_bank, &mut staged_registry)?;
    let mut host = HOST.lock();
    host.registry = staged_registry;
    host.active_bank = Some(new_bank);
    if let Some(name) = clear_pending_for {
        host.remove_pending_trial(name);
    }
    Ok(())
}
