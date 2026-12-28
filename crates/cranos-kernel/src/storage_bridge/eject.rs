//! Non-blocking manual eject state and its handoff to shutdown (`LastEject`).

use alloc::string::String;
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    check_may_eject, select_last_eject_generation,
};
use cranos_runtime::session_end::Disks;
use cranos_runtime::storage_rpc::{Eject, RpcTicket, VfsMessage, eject_result};

/// Live state snapshot of one storage service inspected during eject transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceView {
    pub generation: u64,
    pub ready: bool,
    pub stopping: bool,
    pub eject_received: bool,
}

/// Active manual eject started by the UI button or `POST /storage/service/stop`.
pub struct PendingEject<H> {
    pub generation: u64,
    pub ticket: RpcTicket,
    pub notify_ui: bool,
    pub http: Option<H>,
}

/// Resolution of an `OP_SYNC_UNMOUNT` reply for one generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EjectFinish {
    pub result: Result<(), String>,
    /// Undo `begin_unmount` on `generation` so volumes remain mounted.
    pub cancel_unmount: bool,
    /// Tell the currently active `generation` to exit now.
    pub stop_service: bool,
}

/// The last eject for a restart or shutdown. The desktop runs on while a slow disk saves.
pub struct LastEject {
    pub generation: u64,
    pub ticket: Option<RpcTicket>,
    /// Why some changes are not saved.
    pub fault: Option<String>,
}

/// Generation that a newly started [`LastEject`] tracks: the live generation when running,
/// or the unreaped manual eject's generation when the guest exited earlier in the same pass.
pub const fn last_eject_generation(live_generation: u64, pending_user_eject_gen: u64) -> u64 {
    select_last_eject_generation(live_generation, pending_user_eject_gen)
}

/// Checks whether a new eject RPC may be submitted for `view`.
pub fn may_eject(view: ServiceView, user_eject_gen: u64) -> Result<(), String> {
    check_may_eject(
        view.ready,
        view.stopping,
        view.eject_received,
        view.generation,
        user_eject_gen,
    )
    .map_err(String::from)
}

/// Resolves an `OP_SYNC_UNMOUNT` reply for `generation` against the live `view`.
///
/// A delayed completion for an older generation never alters a newly started service, while a
/// fatal save failure still propagates into `last_eject` if shutdown is waiting on that same
/// generation (even if the guest exited before the manual eject was reaped).
pub fn finish_eject(
    generation: u64,
    view: ServiceView,
    reply: Result<VfsMessage, i16>,
    last_eject: Option<&mut LastEject>,
) -> EjectFinish {
    let same_gen = view.generation == generation;
    let received = same_gen && view.eject_received;
    let runs = same_gen && view.ready;
    match eject_result(reply, runs, received) {
        Eject::Pending(why) => EjectFinish {
            result: Err(String::from(why)),
            cancel_unmount: same_gen && !received,
            stop_service: false,
        },
        Eject::Ended(result) => {
            if let Err(ref why) = result
                && let Some(last) = last_eject
                && last.generation == generation
                && last.fault.is_none()
            {
                last.fault = Some(why.clone());
            }
            EjectFinish {
                result,
                cancel_unmount: false,
                stop_service: same_gen,
            }
        }
    }
}

/// Next step of [`LastEject`] on one desktop pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LastStep {
    /// Return this status to `session_end` without changing `ticket`.
    Status(Disks),
    /// Begin unmount and enqueue `OP_SYNC_UNMOUNT` for `generation`.
    Submit(u64),
    /// Poll `ticket` for `generation`.
    Poll { generation: u64, ticket: RpcTicket },
    /// Pump the service while waiting for startup or an existing eject.
    Pump,
}

/// Decides the next non-blocking step of `last_eject`.
pub fn step_last_eject(
    last: &mut LastEject,
    view: ServiceView,
    user_eject_pending: bool,
    saves_home: bool,
) -> LastStep {
    if view.generation == 0 {
        if user_eject_pending || saves_home {
            return LastStep::Status(Disks::Saving);
        }
        return LastStep::Status(last.fault.clone().map_or(Disks::Clean, Disks::Failed));
    }
    if last.generation != view.generation {
        // The service that had the eject has ended. This one started later.
        *last = LastEject {
            generation: view.generation,
            ticket: None,
            fault: None,
        };
    }
    match last.ticket {
        None if !user_eject_pending
            && check_may_eject(
                view.ready,
                view.stopping,
                view.eject_received,
                view.generation,
                0,
            )
            .is_ok() =>
        {
            LastStep::Submit(view.generation)
        }
        None => LastStep::Pump,
        Some(ticket) => LastStep::Poll {
            generation: view.generation,
            ticket,
        },
    }
}
