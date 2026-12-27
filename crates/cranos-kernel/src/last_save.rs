//! Brings the files of a program to the disk when it ends. The rules are in the runtime.

use alloc::{string::String, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    classify_last_save_reply, write_last_save_late_body_into, write_last_save_late_title_into,
    write_last_save_refused_body_into, write_last_save_refused_title_into,
};
use cranos_runtime::last_save::{LastSaves, Outcome, Refusal, Saved, Service};
use cranos_runtime::storage_rpc::RpcTicket;
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::end_of;

use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{disk_space, live_window, storage_bridge, unsaved_files, zygote_bridge};

static SAVES: SpinMutex<LastSaves<RpcTicket>> = SpinMutex::new(LastSaves::new());
static IS_BUSY: AtomicBool = AtomicBool::new(false);

struct Disks;

impl Service for Disks {
    type Ticket = RpcTicket;

    fn ask(&mut self, vol: &str, number: u64) -> Result<RpcTicket, Refusal> {
        storage_bridge::sync_volume(vol, number)
    }

    fn answer(&mut self, ticket: RpcTicket) -> Option<Result<bool, i16>> {
        let status = storage_bridge::poll_vfs2_rpc(ticket)?.map(|reply| reply.status);
        Some(classify_last_save_reply(status))
    }

    fn leave(&mut self, ticket: RpcTicket) {
        storage_bridge::leave_rpc(ticket);
    }

    fn lost_before(&mut self, vol: &str) -> u64 {
        storage_bridge::last_crash(vol).map_or(0, end_of)
    }
}

/// The service has a request of this guest that changes the volume. Every core can call it.
pub fn changed(guest: Binding, vol: &str) {
    let mut saves = SAVES.lock();
    saves.changed(guest, vol, now_nanos());
    IS_BUSY.store(saves.is_busy(), Ordering::Release);
}

/// One program of a shared guest ended. Every core can call it.
pub fn launch_ended(guest: Binding, launch: u32) {
    let Some(program) = zygote_bridge::app_label_for_launch(guest, launch) else {
        return;
    };
    let hidden = live_window::is_hidden(guest.surface);
    let mut saves = SAVES.lock();
    saves.program_ended(guest, &program, hidden, now_nanos());
    IS_BUSY.store(saves.is_busy(), Ordering::Release);
}

/// The guest ended, also after an error or a stop by CranOS. It sends no more requests.
pub fn guest_ended(guest: Binding) {
    let hidden = live_window::is_hidden(guest.surface);
    let mut programs: Vec<String> = Vec::new();
    // A shared guest without an end of its programs crashed.
    for (_, name, _) in zygote_bridge::programs_of(&live_window::catalog(), guest) {
        programs.push(name);
    }
    if programs.is_empty() {
        programs.push(disk_space::name_of(guest));
    }
    let mut saves = SAVES.lock();
    saves.guest_ended(guest, &programs, hidden, now_nanos());
    IS_BUSY.store(saves.is_busy(), Ordering::Release);
}

/// True until the disk has the files of an ended program.
pub fn is_saving(program: &str) -> bool {
    if !IS_BUSY.load(Ordering::Acquire) {
        return false;
    }
    SAVES.lock().is_saving(program)
}

/// The names of the ended programs with files on their way to the disk.
pub fn programs() -> Vec<String> {
    if !IS_BUSY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let saves = SAVES.lock();
    let names = saves.programs();
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        out.push(String::from(name));
    }
    out
}

/// Returns `true` when the desktop shows something new.
pub fn poll(shared: &Shared) -> bool {
    if !IS_BUSY.load(Ordering::Acquire) {
        return false;
    }
    let mut saves = SAVES.lock();
    if !saves.is_busy() {
        IS_BUSY.store(false, Ordering::Release);
        return false;
    }
    let done = saves.poll(now_nanos(), &mut Disks);
    IS_BUSY.store(saves.is_busy(), Ordering::Release);
    drop(saves);
    for saved in &done {
        report(shared, saved);
    }
    if !done.is_empty() {
        shared.borrow_mut().notify();
    }
    !done.is_empty()
}

fn report(shared: &Shared, saved: &Saved) {
    let Saved {
        program,
        vol,
        hidden,
        took_ns,
        began_ns,
        outcome,
    } = saved;
    let ms = took_ns / 1_000_000;
    let (title, text): (String, fn(&str) -> String) = match outcome {
        Outcome::Saved => {
            unsaved_files::volume_saved(vol, *began_ns);
            crate::kprintln!("[last-save] '{program}': {vol} has its files after {ms} ms");
            return;
        }
        Outcome::Crashed | Outcome::Unknown => {
            let why = if *outcome == Outcome::Crashed {
                "the storage service ended"
            } else {
                "STORAGE.CPO is too old"
            };
            crate::kprintln!(
                "[last-save] '{program}': no proof that {vol} has its files, because {why}"
            );
            return;
        }
        Outcome::Refused(status) => {
            crate::kprintln!("[last-save] '{program}': {vol} refused changes with status {status}");
            let mut title = String::with_capacity(program.len() + 32);
            write_last_save_refused_title_into(&mut title, program);
            let text = |disk: &str| {
                let mut body = String::with_capacity(disk.len() + 64);
                write_last_save_refused_body_into(&mut body, disk);
                body
            };
            (title, text)
        }
        Outcome::Late => {
            crate::kprintln!("[last-save] '{program}': {vol} still writes after {ms} ms");
            let mut title = String::with_capacity(program.len() + 32);
            write_last_save_late_title_into(&mut title, program);
            let text = |disk: &str| {
                let mut body = String::with_capacity(disk.len() + 64);
                write_last_save_late_body_into(&mut body, disk);
                body
            };
            (title, text)
        }
    };
    if !hidden {
        disk_space::tell(shared, vol, title, text);
    }
}
