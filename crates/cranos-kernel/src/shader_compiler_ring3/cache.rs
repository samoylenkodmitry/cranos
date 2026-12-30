use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_CANDIDATE_PATHS, RING3_NAK_MAX_ELF_BYTES, Ring3CompilerPolicy,
    Ring3CompilerStatusView, write_ring3_compiler_status_json_into,
};
use cranos_runtime::shader_handles::fnv1a64;
use cranos_runtime::worker::worker_image;

use crate::sync::SpinMutex;
use crate::{build_service, process};

struct CachedCompilerElf {
    source_path: &'static str,
    bytes: Arc<[u8]>,
    fnv1a64: u64,
}

static COMPILER_ELF_CACHE: SpinMutex<Option<CachedCompilerElf>> = SpinMutex::new(None);
pub(super) static RING3_NAK_RUNS: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_NAK_SUCCEEDED: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_NAK_FAULTS: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_NAK_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_NAK_LAST_CPU_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_NAK_LAST_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
pub(super) static RING3_NAK_LAST_SYSCALLS: AtomicU64 = AtomicU64::new(0);

fn read_candidate_elf(path: &str) -> Result<Vec<u8>, String> {
    if path.contains(':') {
        crate::ext4::read_file_all(path, RING3_NAK_MAX_ELF_BYTES)
    } else {
        crate::fat32::read_file(path, RING3_NAK_MAX_ELF_BYTES).map_err(|e| {
            let mut msg = String::with_capacity(14 + path.len() + 24);
            msg.push_str("fat32 read ");
            msg.push_str(path);
            msg.push_str(": ");
            let _ = core::fmt::write(&mut msg, format_args!("{e}"));
            msg
        })
    }
}

pub(super) fn load_or_probe_compiler_elf() -> Option<(&'static str, Arc<[u8]>, u64)> {
    {
        let guard = COMPILER_ELF_CACHE.lock();
        if let Some(cached) = guard.as_ref() {
            return Some((
                cached.source_path,
                Arc::clone(&cached.bytes),
                cached.fnv1a64,
            ));
        }
    }
    for path in RING3_NAK_CANDIDATE_PATHS {
        let Ok(raw) = read_candidate_elf(path) else {
            continue;
        };
        if worker_image(&raw).is_err() {
            crate::kprintln!("[ring3-nak] rejecting invalid ELF at {}", path);
            continue;
        }
        let digest = fnv1a64(&raw);
        let shared: Arc<[u8]> = Arc::from(raw);
        let mut guard = COMPILER_ELF_CACHE.lock();
        let entry = guard.get_or_insert_with(|| CachedCompilerElf {
            source_path: path,
            bytes: Arc::clone(&shared),
            fnv1a64: digest,
        });
        return Some((entry.source_path, Arc::clone(&entry.bytes), entry.fnv1a64));
    }
    None
}

#[cfg(feature = "wgpu-custom")]
pub fn is_installed() -> bool {
    load_or_probe_compiler_elf().is_some()
}

pub fn status_json() -> String {
    let (installed, source_path, elf_bytes, elf_fnv1a64) = match load_or_probe_compiler_elf() {
        Some((path, elf, digest)) => (true, path, elf.len(), digest),
        None => (false, "", 0, 0),
    };
    let policy = Ring3CompilerPolicy::default();
    let mut out = String::with_capacity(420);
    write_ring3_compiler_status_json_into(
        &mut out,
        &Ring3CompilerStatusView {
            installed,
            source_path,
            elf_bytes,
            elf_fnv1a64,
            runs: RING3_NAK_RUNS.load(Ordering::Relaxed),
            succeeded: RING3_NAK_SUCCEEDED.load(Ordering::Relaxed),
            faults: RING3_NAK_FAULTS.load(Ordering::Relaxed),
            timeouts: RING3_NAK_TIMEOUTS.load(Ordering::Relaxed),
            last_cpu_ns: RING3_NAK_LAST_CPU_NS.load(Ordering::Relaxed),
            last_peak_bytes: RING3_NAK_LAST_PEAK_BYTES.load(Ordering::Relaxed),
            last_syscalls: RING3_NAK_LAST_SYSCALLS.load(Ordering::Relaxed),
            linux_guest_boots: build_service::linux_guest_boots(),
            ring3_allocated_bytes: process::allocated(),
            memory_limit: policy.memory_limit,
            timeout_ms: policy.timeout_ns / 1_000_000,
        },
    );
    out
}
