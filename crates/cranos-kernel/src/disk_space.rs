//! Tells the person that a disk is almost full and that a program could not save. The limits are in
//! the runtime.
//!
//! A look at the free space needs one request to the storage service. It happens after a write only,
//! so a desktop without work sends none. The disks with FAT32 are not in this list, because CranOS
//! must read their whole table for the free space. A capture checks these disks before it writes.

use alloc::{string::String, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::disk_space::DiskSpace;
use cranos_runtime::storage_fs_hotpath::{
    write_disk_full_message_into, write_disk_low_space_message_into,
};
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{OP_STATFS, STATUS_OK, VfsStatFs};

use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{files_ui, live_window, storage_bridge, zygote_bridge};

/// The time between two looks while programs write.
const LOOK_NS: u64 = 5_000_000_000;
/// Failed saves that wait for the desktop.
const MAX_FAILED: usize = 8;

/// `true` at the start, so CranOS looks once when the disks are ready.
static WRITTEN: AtomicBool = AtomicBool::new(true);
static HAS_FAILED: AtomicBool = AtomicBool::new(false);
static LOOK_BUSY: AtomicBool = AtomicBool::new(false);
static FAILED: SpinMutex<Vec<(Binding, String)>> = SpinMutex::new(Vec::new());
static LOOK: SpinMutex<Look> = SpinMutex::new(Look { space: DiskSpace::new(), next_ns: 0, open: None, left: Vec::new() });

struct Look {
    space: DiskSpace,
    next_ns: u64,
    open: Option<(String, RpcTicket)>,
    left: Vec<String>,
}

/// A request that can change the free space of a disk is on its way.
pub fn written() {
    WRITTEN.store(true, Ordering::Release);
}

/// The disk had no space for a request of this guest. Every core can call it.
pub fn failed(guest: Binding, vol: &str) {
    let mut failed = FAILED.lock();
    if failed.len() < MAX_FAILED && failed.iter().all(|(known, _)| *known != guest) {
        failed.push((guest, vol.into()));
        HAS_FAILED.store(true, Ordering::Release);
    }
}

/// Returns `true` when the desktop has a new message.
pub fn poll(shared: &Shared) -> bool {
    let mut changed = false;
    let now = if HAS_FAILED.swap(false, Ordering::AcqRel) {
        let now = now_nanos();
        let failed = core::mem::take(&mut *FAILED.lock());
        for (guest, vol) in failed {
            if LOOK.lock().space.is_failure_news(guest, now) {
                let mut title = name_of(guest);
                title.push_str(" could not save");
                tell(shared, &vol, title, |disk| {
                    let mut out = String::with_capacity(disk.len() + 48);
                    write_disk_full_message_into(disk, &mut out);
                    out
                });
                changed = true;
            }
        }
        now
    } else if !LOOK_BUSY.load(Ordering::Acquire) && !WRITTEN.load(Ordering::Acquire) {
        return false;
    } else {
        now_nanos()
    };
    let Some((vol, free, total)) = look(now) else { return changed };
    if !LOOK.lock().space.is_news(&vol, free, total) {
        return changed;
    }
    let text = |disk: &str| {
        let mut out = String::with_capacity(disk.len() + 64);
        write_disk_low_space_message_into(disk, free, &mut out);
        out
    };
    tell(shared, &vol, "A disk is almost full".into(), text);
    true
}

pub(crate) fn tell(shared: &Shared, vol: &str, title: String, text: impl Fn(&str) -> String) {
    let mut s = shared.borrow_mut();
    let (disk, folder) = files_ui::disk_of(files_ui::disks(&s), vol);
    let text = text(&disk);
    crate::kprintln!("[disk] {title}: {text}");
    s.desktop.notices.list.add_disk(title, text, folder, now_nanos());
    s.notify();
}

/// The guest names no program in a request, so a shared guest with several programs has the name of
/// the group.
pub(crate) fn name_of(guest: Binding) -> String {
    match zygote_bridge::programs_of(&live_window::catalog(), guest).as_slice() {
        [(launch, ..)] => live_window::trusted_label(guest, *launch),
        _ => live_window::trusted_label(guest, 0),
    }
}

/// Asks the storage service for the free space of one disk after the other. Returns one answer.
fn look(now: u64) -> Option<(String, u64, u64)> {
    let mut look = LOOK.lock();
    let result = if let Some((vol, ticket)) = look.open.take() {
        match storage_bridge::poll_vfs2_rpc(ticket) {
            None => {
                look.open = Some((vol, ticket));
                None
            }
            Some(reply) => reply
                .ok()
                .and_then(|msg| space(&msg))
                .map(|(free, total)| (vol, free, total)),
        }
    } else if let Some(vol) = look.left.pop() {
        let mut path = Vec::with_capacity(1 + vol.len());
        path.push(b'/');
        path.extend_from_slice(vol.as_bytes());
        if let Ok(ticket) =
            storage_bridge::submit_vfs2_rpc(&vol, false, OP_STATFS, 0, 0, 0, 0, path)
        {
            look.open = Some((vol, ticket));
        }
        None
    } else {
        if now >= look.next_ns
            && storage_bridge::is_service_ready()
            && WRITTEN.swap(false, Ordering::AcqRel)
        {
            look.next_ns = now + LOOK_NS;
            look.left = storage_bridge::writable_volumes();
        }
        None
    };
    LOOK_BUSY.store(look.open.is_some() || !look.left.is_empty(), Ordering::Release);
    result
}

fn space(reply: &VfsMessage) -> Option<(u64, u64)> {
    let disk = VfsStatFs::from_le_bytes(&reply.payload).filter(|_| reply.status == STATUS_OK)?;
    Some((disk.bavail.saturating_mul(disk.bsize), disk.blocks.saturating_mul(disk.bsize)))
}
