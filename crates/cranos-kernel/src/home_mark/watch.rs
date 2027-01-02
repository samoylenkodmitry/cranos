use alloc::vec::Vec;

use cranos_runtime::home_mark::{Folder, Homes, Kept, Save, WATCH_NS, Watch};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::surface::Binding;

use crate::storage_bridge;
use crate::sync::SpinMutex;

use super::orders::{order, save_order, write_files};
use super::rpc::{send, submit};

static HOMES: SpinMutex<Homes> = SpinMutex::new(Homes::new());

/// A running program with a home folder.
pub struct Lease(Binding);

impl Lease {
    pub fn open(id: Binding, folder: Folder) -> Self {
        let lasts =
            storage_bridge::vol_file_map(&folder.vol).is_some_and(|(part, _)| match part.fs_kind {
                FsKind::Ext4 => true,
                FsKind::Ntfs => storage_bridge::sums_homes(),
                _ => false,
            });
        HOMES.lock().open(id, folder, lasts);
        Self(id)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some((request, ticket)) = HOMES.lock().close(self.0) else {
            return;
        };
        if let Some(ticket) = ticket {
            storage_bridge::leave_rpc(ticket);
        }
        send(request);
    }
}

/// CranOS can keep a copy of the memory of this program now, and the program comes back from it.
pub fn can_keep(surface: u64) -> bool {
    why_not(surface).is_none()
}

/// The reason against a copy of the memory, for the log.
pub fn why_not(surface: u64) -> Option<&'static str> {
    if !crate::live_window::keeps_memory(surface) {
        Some("its switch \"Keep programs after a close\" is off")
    } else if !save_order(surface).is_some_and(|order| order.copies()) {
        Some(
            "it has a folder of the computer, holds the graphics card or started with the switch off",
        )
    } else if !crate::live_window::comes_back_whole(surface) {
        Some("its image has an older display program")
    } else if !HOMES.lock().can_watch(surface) {
        Some("the storage service does not watch its home folder")
    } else {
        None
    }
}

/// The same, and the copy still has a use after a restart of the computer.
pub fn can_keep_over_restart(surface: u64) -> bool {
    can_keep(surface) && HOMES.lock().lasts(surface)
}

/// Tells the program to save its memory. A program with a home folder gets the order after the
/// service watches the folder. Returns false for a program that cannot save. A program that should end
/// runs on in this case.
pub fn save(surface: u64, exit_after: bool) -> bool {
    if exit_after && save_order(surface).is_some_and(|order| !order.copies()) {
        return write_files(surface);
    }
    let save = Save {
        surface,
        exit_after,
    };
    let number = getrandom::u64().unwrap_or(0);
    let step = HOMES.lock().watch(save, number);
    match step {
        Watch::Send(request) => {
            if number != 0
                && let Ok(ticket) = submit(request)
            {
                HOMES
                    .lock()
                    .sent(save, number, ticket, crate::cpu::now_nanos());
                return true;
            }
            HOMES.lock().refused(surface);
            !exit_after && order(save)
        }
        Watch::Wait => true,
        Watch::Ready => order(save),
    }
}

/// The time that a program can still wait for its order to save.
pub fn wait_ns() -> u64 {
    if HOMES.lock().is_waiting() {
        WATCH_NS
    } else {
        0
    }
}

/// Gives the waiting orders. Returns the surfaces of programs that should end and cannot save. A copy
/// without a watch is worthless, so such a program gets no order.
pub fn poll(now_ns: u64) -> Vec<u64> {
    storage_bridge::pump_left_rpcs();
    if !HOMES.lock().is_waiting() {
        return Vec::new();
    }
    let mut ends = Vec::new();
    HOMES.lock().poll_into(
        now_ns,
        |ticket| {
            Some(
                storage_bridge::poll_vfs2_rpc(ticket)?
                    .map_or_else(|status| status, |reply| reply.status),
            )
        },
        &mut ends,
    );
    let mut stuck = Vec::new();
    for end in ends {
        let (save, ok) = (end.save, end.ok());
        if !ok {
            crate::kprintln!(
                "[home-mark] The storage service watches no home folder: status {:?}",
                end.status
            );
        }
        if let Some(ticket) = end.left {
            storage_bridge::leave_rpc(ticket);
        }
        if save.exit_after && !(ok && order(save)) {
            stuck.push(save.surface);
        } else if !save.exit_after {
            order(save);
        }
    }
    stuck
}

/// The program on this surface stands still and the desktop copies its memory. Returns the number for
/// the copy, `None` for a program without a home folder and 0 for a worthless copy.
pub fn keep(surface: u64) -> Option<u64> {
    let kept = HOMES.lock().keep(surface)?;
    match kept {
        Kept::Valid(request) => {
            let number = request.number;
            send(request);
            Some(number)
        }
        Kept::Worthless => Some(0),
    }
}
