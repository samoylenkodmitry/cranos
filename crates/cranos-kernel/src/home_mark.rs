//! Connects the programs with a home folder to the storage service. See
//! [`cranos_runtime::home_mark`] for the order of the steps.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::close_wait::{Order, SaveOrder, cannot_save_text};
use cranos_runtime::home_mark::{
    ASK_AGAIN_NS, Folder, Homes, Kept, Question, Request, STEP_ASK, STEP_FORGET, STEP_WATCH, Save,
    Start, WATCH_NS, Watch, compared_into,
};
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{OP_HOME_MARK, STATUS_ENOSYS};
use cranos_runtime::vm_snapshot::{SNAP_ASKS_FOR_CARD, SNAPSHOT_GOES_ON, SNAPSHOT_KEEPS_CARD};

use crate::storage_bridge;
use crate::sync::SpinMutex;

static HOMES: SpinMutex<Homes> = SpinMutex::new(Homes::new());

fn submit(request: Request) -> Result<RpcTicket, i16> {
    if !storage_bridge::marks_homes() {
        return Err(STATUS_ENOSYS);
    }
    let writes = request.step == STEP_WATCH;
    let message = VfsMessage {
        status: request.origin as i16,
        arg0: request.number,
        arg1: request.step,
        // The desktop asks again after `STATUS_EAGAIN`.
        aux0: (request.step == STEP_ASK) as u32,
        aux1: 0,
        payload: request.folder.path.into_bytes(),
    };
    storage_bridge::submit_message(&request.folder.vol, writes, OP_HOME_MARK, message)
}

fn send(request: Request) {
    if let Ok(ticket) = submit(request) {
        storage_bridge::leave_rpc(ticket);
    }
}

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

fn order(save: Save) -> bool {
    give(
        save.surface,
        if save.exit_after {
            Order::SaveAndEnd
        } else {
            Order::Checkpoint
        },
    )
}

/// Tells the program to write its files and to end. CranOS keeps no copy of its memory.
pub fn write_files(surface: u64) -> bool {
    give(surface, Order::WriteAndEnd)
}

fn give(surface: u64, order: Order) -> bool {
    crate::svm_smp::give_order(surface, order) || crate::svm::give_order(surface, order)
}

pub fn save_order(surface: u64) -> Option<&'static SaveOrder> {
    crate::svm_smp::save_order(surface).or_else(|| crate::svm::save_order(surface))
}

fn has_place(surface: u64) -> bool {
    let takes = crate::kept_cards::takes_prepared();
    if !takes {
        crate::prepare::note_no_place(surface);
    }
    takes
}

/// Answers [`cranos_runtime::vm_snapshot::HC_SNAPSHOT_POLL`]. A guest asks for its order, or it reports
/// that it cannot save. Its programs then go on, and [`crate::live_window::poll_pending_closes`] asks
/// them to close. So a program can show its question about unsaved work.
pub fn guest_asks(
    id: Option<Binding>,
    order: Option<&SaveOrder>,
    reason: u64,
    process: u64,
) -> u64 {
    if let Some(id) = id {
        crate::live_window::note_snapshot_poll(id);
    }
    let Some(order) = order else { return 0 };
    if reason == SNAP_ASKS_FOR_CARD {
        // The card does not survive the end of the session.
        let stays = order.ends_with_copy()
            && !crate::session_end::is_active()
            && id.is_some_and(|id| {
                crate::gpu_bridge::parking::may_keep(id)
                    && (!crate::live_window::is_hidden(id.surface) || has_place(id.surface))
            });
        return if stays { SNAPSHOT_KEEPS_CARD } else { 0 };
    }
    if reason == 0 && id.is_some_and(|id| crate::zygote_bridge::saved(id).is_err()) {
        // The order waits until the table of the group has all its programs.
        return 0;
    }
    if reason == 0 || !order.refuse() {
        return order.take();
    }
    let label = id.map_or_else(String::new, crate::live_window::guest_label);
    crate::kprintln!("[close] {}", cannot_save_text(&label, process));
    SNAPSHOT_GOES_ON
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

/// Decides before the program starts and before anything touches the folder. `slot` names the copy.
/// Returns the number that the copy must have. No copy has 0.
pub async fn start(slot: &str, folder: &Folder, label: &str) -> u64 {
    let number = crate::vm_snapshot_host::saved_home_seq(slot);
    let answer = match number {
        None | Some(0) => None,
        Some(number) => Some(ask(number, folder, Some(label)).await),
    };
    let start = Start::decide(number, answer);
    // Nothing of the person is in a prepared copy.
    if !crate::vm_snapshot_host::is_prepared(slot) {
        let mut notice = String::new();
        if start.notice_into(label, &mut notice) {
            crate::kprintln!("[home-mark] {notice}");
            crate::zygote_bridge::set_notice(notice);
        }
    }
    match start {
        Start::Continue(number) => number,
        _ => 0,
    }
}

/// Returns false when somebody changed the home of a copy with this number. An unknown answer counts as
/// no change.
pub async fn may_continue(number: u64, home: Option<&str>) -> bool {
    let path = home.and_then(|path| cranos_runtime::vfs_bridge::parse_host_path(path).ok());
    let Some((vol, rel)) = path.and_then(|path| path.service_path()) else {
        return true;
    };
    let mut full_path = String::with_capacity(1 + vol.len() + rel.len());
    full_path.push('/');
    full_path.push_str(&vol);
    full_path.push_str(&rel);
    let folder = Folder {
        path: full_path,
        vol,
    };
    number != 0
        && Start::decide(Some(number), Some(ask(number, &folder, None).await)) != Start::Changed
}

async fn ask(number: u64, folder: &Folder, label: Option<&str>) -> i16 {
    let mut question = Question::new(crate::cpu::now_nanos());
    let mut msg = String::new();
    loop {
        let ticket = match submit(request(STEP_ASK, number, folder)) {
            Ok(ticket) => ticket,
            Err(status) => return status,
        };
        let reply = match storage_bridge::wait_for_rpc_async(ticket).await {
            Ok(reply) => reply,
            Err(status) => return status,
        };
        if !Question::goes_on(reply.status) {
            if compared_into(label.unwrap_or("A prepared program"), &reply, &mut msg) {
                crate::kprintln!("[home-mark] {msg}");
            }
            return reply.status;
        }
        let now = crate::cpu::now_nanos();
        if let Some(label) = label
            && question.notice_into(label, now, &mut msg)
        {
            crate::kprintln!("[home-mark] {msg}");
            crate::zygote_bridge::set_notice(core::mem::take(&mut msg));
        }
        while crate::cpu::now_nanos() < now + ASK_AGAIN_NS {
            cranos_runtime::checkpoint().await;
        }
    }
}

/// The copy with this number is gone.
pub fn forget(number: u64, folder: &Folder) {
    if number != 0 {
        send(request(STEP_FORGET, number, folder));
    }
}

fn request(step: u32, number: u64, folder: &Folder) -> Request {
    Request {
        step,
        number,
        origin: 0,
        folder: folder.clone(),
    }
}
