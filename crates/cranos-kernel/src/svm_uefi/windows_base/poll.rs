use cranos_runtime::kernel_cfg_winbase_hotpath::format_too_few_cores_reason;

use crate::cpu;
use crate::kprintln;
use crate::store_key::{self, Kind};

use super::super::api::{Role, UEFI_ROLE, is_running, request_stop, spawn_background};
use super::super::processors;
use super::super::stored;
use super::disk_load::{is_loading, start_load, step_load};
use super::state::{BASE, FIRST_NS, LOOK_NS, STOP_LOOK_NS, ended, into_preparation, preparation};

pub fn poll() {
    step_load();
    if is_loading() {
        return;
    }
    let now = cpu::now_nanos();
    let mut base = BASE.lock();
    if now < base.next_look_ns {
        return;
    }
    base.next_look_ns = now + LOOK_NS;
    if base.next_try_ns == 0 && base.wanted.is_none() {
        base.next_try_ns = now + FIRST_NS;
    }
    stored::disk::save();
    stored::disk::save_pages();
    if stored::is_there() {
        base.disk_asked = false;
        // A program can need the memory of the copy. Its start comes before the next load.
        base.next_load_ns = now + FIRST_NS;
    }
    let (wanted, guest_aps, count) = processors::poll_core_policy();
    let next_key = (count != wanted).then_some((wanted, guest_aps));
    if base.too_few_key != next_key {
        if let Some(why) = format_too_few_cores_reason(wanted, guest_aps) {
            kprintln!("[windows-base] {why}");
        }
        base.too_few_key = next_key;
    }
    if is_running() {
        let role = *UEFI_ROLE.lock();
        let ends = || crate::win_agent_host::is_waited_for() || base.prepared_for != count;
        if role == Role::Programs {
            base.end_when_empty(now);
        } else if role == Role::Preparation && stored::is_there() && ends() {
            // The program opens from the copy that is there, or the person changed the number of processors again.
            request_stop();
            base.next_look_ns = now + STOP_LOOK_NS;
        }
        return;
    }
    base.take_end(now);
    if crate::session_end::may_start().is_err() {
        return;
    }
    match (crate::win_agent_host::is_waited_for(), &base.wanted) {
        (true, None) => {
            crate::win_agent_host::drop_waiting("no Windows 11 VM is currently running")
        }
        (false, Some(_)) => base.wanted = None,
        _ => {}
    }
    if !stored::is_there() && !base.disk_asked && stored::disk::waits_for_key() {
        // The start of another Windows would take longer than the password.
        if store_key::state() == store_key::State::Locked && base.wanted.take().is_some() {
            crate::win_agent_host::drop_waiting(cranos_runtime::user_message::MEMORY_LOCKED);
        }
        return;
    }
    if !stored::is_there() && !base.disk_asked && store_key::can_save(Kind::Systems) {
        // The programs of the person come first after a power-on.
        if base.wanted.is_none()
            && (now < base.next_load_ns || !crate::vm_snapshot_store::prefetch_is_done())
        {
            return;
        }
        let candidate = base
            .wanted
            .as_ref()
            .or(base.last.as_ref())
            .map(preparation)
            .or_else(|| crate::app_registry::first_windows_container().map(into_preparation));
        match candidate {
            Some(prep) => {
                base.disk_asked = true;
                start_load(prep);
            }
            None => base.next_load_ns = now + FIRST_NS,
        }
        return;
    }
    let next = match &base.wanted {
        Some(container) if stored::is_there() => container.clone(),
        Some(container) => preparation(container),
        None if stored::is_current(count) || now < base.next_try_ns => return,
        None => match base
            .last
            .as_ref()
            .filter(|_| stored::is_there())
            .map(preparation)
            .or_else(|| crate::app_registry::first_windows_container().map(into_preparation))
        {
            Some(prep) => prep,
            None => {
                base.next_try_ns = now + FIRST_NS;
                return;
            }
        },
    };
    let role = next.role;
    if role == Role::Preparation {
        base.prepared_for = count;
    }
    drop(base);
    if let Err(why) = spawn_background(next) {
        ended(role, Err(why));
    }
}
