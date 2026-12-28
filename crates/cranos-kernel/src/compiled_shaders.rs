//! Keeps the compiled shaders of the containers over a power-off, see [`cranos_runtime::container_shaders`].
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::container_shaders::{MOST_IN_ALL, RECORD, ShaderSets, clean_program};
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::store_keys::Kind;

use crate::cpu::now_nanos;
use crate::kprintln;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::pack::Bytes;
use crate::vm_snapshot_store::save::{self, System};
use crate::vm_snapshot_store::system::{self, Missing};
use crate::{gpu_bridge, session_end, store_key, vm_snapshot_store};

/// Programs often end together, and one save has all of them.
const QUIET_NS: u64 = 2_000_000_000;
/// A start does not wait longer for the record. The driver then compiles again.
const START_WAIT_NS: u64 = 300_000_000;
/// The end of a session does not wait longer. Only the next start of a program gets slower.
const END_WAIT_NS: u64 = 3_000_000_000;

/// The clean starts with a complete first picture. Their files can still be on their way.
static COMPLETE: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

type Load = Pin<Box<dyn Future<Output = Result<ShaderSets, Missing>> + Send>>;

static SETS: SpinMutex<ShaderSets> = SpinMutex::new(ShaderSets::new());
/// `SETS` has the record from the disk, or the disk has none.
static IS_LOADED: AtomicBool = AtomicBool::new(false);
static LOAD: SpinMutex<Option<Load>> = SpinMutex::new(None);
/// The time of the last change that the disk does not have, or 0.
static CHANGED_NS: AtomicU64 = AtomicU64::new(0);
/// The end of a session waits since this time, or 0.
static WAITS_SINCE_NS: AtomicU64 = AtomicU64::new(0);

/// The stored set for the first start of a container after a power-on, with its name. The first one of `names`
/// with a set gives it.
pub async fn of<'a>(names: &[&'a str]) -> Option<(&'a str, Arc<[u8]>)> {
    let limit = now_nanos() + START_WAIT_NS;
    while !IS_LOADED.load(Ordering::Acquire) && vm_snapshot_store::is_open() && now_nanos() < limit {
        checkpoint().await;
    }
    let mut sets = SETS.lock();
    names.iter().find_map(|name| Some((*name, sets.start(name)?)))
}

/// CranOS has no set from a clean start with this name.
pub fn needs(clean: &str) -> bool {
    IS_LOADED.load(Ordering::Acquire) && !SETS.lock().has(clean)
}

/// The clean start with this name is complete, so its files stay after its end.
pub fn keep_clean(clean: String) {
    COMPLETE.lock().push(clean);
}

/// A clean start that ended early has only a part of the files. The next one makes all of them.
fn is_whole(name: &str) -> bool {
    let mut complete = COMPLETE.lock();
    let at = complete.iter().position(|clean| clean == name);
    at.map(|at| complete.swap_remove(at)).is_some() || clean_program(name).is_none()
}

fn changed() {
    CHANGED_NS.store(now_nanos().max(1), Ordering::Release);
}

/// Removes the sets of all other containers.
pub fn retain(keeps: impl Fn(&str) -> bool) {
    if SETS.lock().retain(&keeps) {
        changed();
    }
    gpu_bridge::retain_containers(keeps);
}

/// Runs in the main loop.
pub fn step() {
    if !IS_LOADED.load(Ordering::Acquire) {
        step_load();
    }
    while let Some((container, set)) = gpu_bridge::take_ready_shaders() {
        let bytes = set.len();
        if vm_snapshot_store::wipe::allows(&container) && is_whole(&container) && SETS.lock().put(&container, set) {
            kprintln!("[shaders] '{container}' has {} KiB of compiled shaders", bytes >> 10);
            changed();
        }
    }
    let since = CHANGED_NS.load(Ordering::Acquire);
    if since != 0 && can_save() && (session_end::is_active() || now_nanos() >= since + QUIET_NS) {
        CHANGED_NS.store(0, Ordering::Release);
        store();
    }
}

fn step_load() {
    // Before that the disk seems to have no record.
    if !vm_snapshot_store::is_open() || !store_key::is_settled() {
        return;
    }
    // The load looks at the store, so it runs without a lock.
    let mut load = LOAD.lock().take().unwrap_or_else(|| Box::pin(load()));
    let Poll::Ready(result) = load.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        *LOAD.lock() = Some(load);
        return;
    };
    match result {
        Ok(older) => {
            let mut sets = SETS.lock();
            sets.add_older(older);
            if sets.retain(vm_snapshot_store::wipe::allows) {
                changed();
            }
        }
        Err(Missing::NoCopy) => {}
        Err(why) => kprintln!("[shaders] no compiled shaders from the disk: {}", why.text()),
    }
    IS_LOADED.store(true, Ordering::Release);
}

async fn load() -> Result<ShaderSets, Missing> {
    let check = async |_: &[u8], bytes: usize| {
        if bytes > MOST_IN_ALL + 2 * CHUNK {
            return Err(Missing::Useless("it is too large"));
        }
        crate::vm_snapshot_host::has_room(bytes).map_err(|_| Missing::NotNow("the memory is full"))
    };
    let loaded = system::load(RECORD, check, || true).await?;
    let mut bytes = Vec::with_capacity(loaded.frames.len() * CHUNK);
    for &frame in &loaded.frames {
        // SAFETY: the frame belongs to `loaded.owner`, and nobody else knows it.
        bytes.extend_from_slice(unsafe { core::slice::from_raw_parts(frame as *const u8, CHUNK) });
        checkpoint().await;
    }
    crate::mem::release_all_sparse_guest_frames(loaded.owner);
    ShaderSets::from_bytes(&bytes).ok_or(Missing::Useless("another version of CranOS wrote it"))
}

/// The sets of programs lie on the disk like the started systems. After the first password the store first
/// overwrites the record with the key of the firmware.
fn can_save() -> bool {
    IS_LOADED.load(Ordering::Acquire)
        && vm_snapshot_store::is_open()
        && store_key::can_save(Kind::Systems)
        && !store_key::has_old_system()
}

fn store() {
    let sets = SETS.lock();
    if sets.is_empty() {
        drop(sets);
        vm_snapshot_store::delete_slot(RECORD);
        return;
    }
    let bytes = Bytes::new(sets.to_bytes());
    drop(sets);
    save::start_system(System {
        mem_mib: bytes.mib(),
        memory: Arc::new(bytes),
        key: RECORD,
        label: "Compiled shaders",
        about: Vec::new(),
        vcpus: 1,
        only_free: true,
        ends_first: true,
    });
}

/// The end of a session waits for the sets of the programs that ended last.
pub fn is_busy() -> bool {
    let comes = gpu_bridge::waits_for_shaders()
        || CHANGED_NS.load(Ordering::Acquire) != 0 && can_save()
        || save::time_left_ns(RECORD).is_some();
    if !comes {
        WAITS_SINCE_NS.store(0, Ordering::Release);
        return false;
    }
    let now = now_nanos();
    let since = match WAITS_SINCE_NS.compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => now,
        Err(since) => since,
    };
    now < since + END_WAIT_NS
}

/// The name of the wait in the panel of the session.
pub fn title() -> String {
    String::from("The compiled shaders")
}
