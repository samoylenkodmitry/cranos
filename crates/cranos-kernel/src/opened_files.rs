//! The files that a person opened in each program. A program with a saved home finds them again after
//! its next start, for reading only. The rules are in the runtime.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::opened_files::{MAX_BYTES, OpenedFile, OpenedFiles, STORE_FILE_NAME};
use cranos_runtime::storage_rpc::RpcTicket;
use cranos_runtime::surface::Binding;
use cranos_runtime::system_config::container_key;
use cranos_runtime::vfs_bridge::{OP_STAT, STAT_MARK, STATUS_OK, parse_host_path};

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;
use crate::{fat32, kprintln, live_window, local_time, storage_bridge};

/// The storage service starts together with the program that opens the file.
const LIMIT_NS: u64 = 60_000_000_000;
const MAX_WAITING: usize = 32;

/// A file whose mark the storage service has to tell.
struct Look {
    programs: Vec<String>,
    vol: String,
    /// The path on the volume. It starts with "/".
    path: String,
    number: u64,
    /// The program saved the file. The person did not open it.
    saved: bool,
    until_ns: u64,
}

struct State {
    files: OpenedFiles,
    waiting: VecDeque<Look>,
    ticket: Option<RpcTicket>,
}

/// The processors of guests take this lock too. Its holder takes no other lock and uses no disk.
static STATE: SpinMutex<State> = SpinMutex::new(State {
    files: OpenedFiles::new(),
    waiting: VecDeque::new(),
    ticket: None,
});
static BUSY: AtomicBool = AtomicBool::new(false);

/// A write keeps the earlier list in this file.
const COPY_PATH: &str = "/esp/EFI/cranos/OPENLIST.BAK";

fn store_path() -> String {
    format!("/esp/EFI/cranos/{STORE_FILE_NAME}")
}

/// Reads the list from the boot volume. The desktop calls this once, before the first program starts.
pub fn restore() {
    if let Ok(bytes) = fat32::read_file(&store_path(), MAX_BYTES + 1) {
        STATE.lock().files = OpenedFiles::decode(&bytes);
    }
}

fn with<T>(work: impl FnOnce(&mut OpenedFiles) -> T) -> T {
    work(&mut STATE.lock().files)
}

/// Changes the list, and writes it when `work` returns `true`.
fn change(work: impl FnOnce(&mut OpenedFiles) -> bool) {
    if let Some(bytes) = with(|files| work(files).then(|| files.encode())) {
        save(&store_path(), &bytes);
    }
}

/// Changes the list. The copy of the earlier list goes too, because it still has the names.
fn take_out(work: impl FnOnce(&mut OpenedFiles) -> bool) {
    if let Some(bytes) = with(|files| work(files).then(|| files.encode())) {
        save(&store_path(), &bytes);
        save(COPY_PATH, &bytes);
    }
}

fn save(path: &str, bytes: &[u8]) {
    if let Err(reason) = fat32::save(path, bytes) {
        kprintln!("[opened-files] the list is not on the disk: {reason}");
    }
}

fn now() -> u64 {
    local_time::unix_now()
        .and_then(|now| u64::try_from(now).ok())
        .unwrap_or(0)
}

/// The person opened this file in this program.
pub fn opened(program: &str, host_path: &str, number: u64) {
    look(Vec::from([program.into()]), host_path, number, false);
}

/// A guest saved a file through a new one. The person opened it in these programs. The processor of the
/// guest can call this.
pub fn saved(programs: Vec<String>, host_path: &str, number: u64) {
    look(programs, host_path, number, true);
}

fn look(programs: Vec<String>, host_path: &str, number: u64, saved: bool) {
    let Some((vol, path)) = parse_host_path(host_path)
        .ok()
        .and_then(|target| target.service_path())
    else {
        return;
    };
    let mut state = STATE.lock();
    if state.waiting.len() < MAX_WAITING {
        let until_ns = now_nanos().saturating_add(LIMIT_NS);
        state.waiting.push_back(Look {
            programs,
            vol,
            path,
            number,
            saved,
            until_ns,
        });
        BUSY.store(true, Ordering::Release);
    }
}

/// Asks the storage service for one mark at a time. The desktop loop calls this.
pub fn poll() {
    if !BUSY.load(Ordering::Acquire) {
        return;
    }
    let (look, ticket) = {
        let mut state = STATE.lock();
        let ticket = state.ticket.take();
        let Some(look) = state.waiting.pop_front() else {
            return BUSY.store(false, Ordering::Release);
        };
        (look, ticket)
    };
    let answer = match ticket.map(storage_bridge::poll_vfs2_rpc) {
        Some(Some(Ok(answer))) => answer,
        Some(None) => return keep(look, ticket),
        // The service is not there yet, or it ended before its answer.
        None | Some(Some(Err(_))) => {
            let ticket = ask(&look);
            if ticket.is_some() || now_nanos() < look.until_ns {
                keep(look, ticket);
            }
            return;
        }
    };
    if answer.status != STATUS_OK || answer.payload.is_empty() {
        return;
    }
    if look.saved {
        let mark = answer.payload;
        // Each program has its own entry.
        return change(|files| {
            look.programs.iter().fold(false, |changed, program| {
                files.saved(program, look.number, mark.clone()) | changed
            })
        });
    }
    let volume = storage_bridge::volume_id(&look.vol);
    let file = OpenedFile {
        volume,
        path: look.path,
        mark: answer.payload,
        number: look.number,
        opened_at: now(),
    };
    let Some(program) = look.programs.first() else {
        return;
    };
    change(|files| files.opened(program, file));
}

fn ask(look: &Look) -> Option<RpcTicket> {
    storage_bridge::active_service_vol(&look.vol)?;
    let path = format!("/{}{}", look.vol, look.path).into_bytes();
    let base = path.len() as u32;
    storage_bridge::submit_vfs2_rpc(&look.vol, false, OP_STAT, 0, STAT_MARK, 0, base, path).ok()
}

/// The person removed this program. A new program with its name starts with an empty list.
pub fn removed(program: &str) {
    take_out(|files| files.remove_program(program));
}

/// The settings of a program gave it a new key.
pub fn renamed(old: &str, new: &str) {
    change(|files| files.rename_program(old, new));
}

fn keep(look: Look, ticket: Option<RpcTicket>) {
    let mut state = STATE.lock();
    state.waiting.push_front(look);
    state.ticket = ticket;
}

/// The file with this number that the person opened before in a program of this guest.
pub fn find(guest: Binding, number: u64) -> Option<OpenedFile> {
    let programs = live_window::containers_of(guest, 0);
    let now = now();
    with(|files| files.find(&programs, number, now).cloned())
}

/// A program with its files, for the person.
pub struct ProgramFiles {
    pub key: String,
    pub label: String,
    pub files: Vec<OpenedFile>,
}

pub fn list() -> Vec<ProgramFiles> {
    let (catalog, now) = (live_window::catalog(), now());
    let label = |key: &str| {
        let entry = catalog.iter().find(|entry| container_key(entry) == key)?;
        Some(entry.label.clone())
    };
    with(|files| {
        let programs = files.programs().into_iter();
        programs
            .filter_map(|key| {
                let files: Vec<_> = files.of(key, now).cloned().collect();
                (!files.is_empty()).then(|| {
                    Some(ProgramFiles {
                        key: key.into(),
                        label: label(key)?,
                        files,
                    })
                })?
            })
            .collect()
    })
}

/// The person takes this file away from the program, also from one that runs and only reads it.
pub fn forget(program: &str, number: u64) {
    take_out(|files| files.forget(program, number));
    crate::vfs_ro::take_back(number, |guest| {
        live_window::containers_of(guest, 0)
            .iter()
            .any(|key| key == program)
    });
}
