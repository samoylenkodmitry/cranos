use cranos_runtime::vfs_bridge::OP_SYNC_UNMOUNT;

use super::super::{Disks, LastEject, LastStep, Service, eject, main_service, save};
use super::broker::VFS2_RPC_TIMEOUT_NS;
use super::execute::keep_power;
use super::submit::{leave_rpc, poll_vfs2_rpc};
use super::unmount::UNMOUNT;

/// Starts the service again after a crash. The desktop loop calls this.
pub fn poll_restart() {
    main_service().poll_restart();
    main_service().poll_late();
}

/// Starts the last eject. [`poll_last_eject`] tells how it goes.
pub fn begin_last_eject() {
    main_service().begin_last_eject();
}

/// Returns true while the shutdown/restart last-eject sequence is active.
pub fn is_last_eject_active() -> bool {
    main_service().last_eject.lock().is_some()
}

/// Returns the state of the disks for [`cranos_runtime::session_end`].
pub fn poll_last_eject() -> Disks {
    main_service().poll_last_eject()
}

/// Forgets the last eject, because the restart is cancelled.
pub fn forget_last_eject() {
    main_service().forget_last_eject();
}

impl Service {
    fn begin_last_eject(&self) {
        let pending_gen = self
            .user_eject
            .lock()
            .as_ref()
            .map_or(0, |eject| eject.generation);
        let generation = eject::last_eject_generation(self.generation(), pending_gen);
        *self.last_eject.lock() = Some(LastEject {
            generation,
            ticket: None,
            fault: None,
        });
    }

    fn poll_last_eject(&self) -> Disks {
        let view = self.view();
        let saves_home = crate::guest_volume::is_closing();
        let user_eject_pending = self.user_eject.lock().is_some();
        let mut guard = self.last_eject.lock();
        let Some(eject) = guard.as_mut() else {
            return if view.generation == 0 && !saves_home {
                Disks::Clean
            } else {
                Disks::InUse
            };
        };
        // The memory of a closed program can go into a file of a volume, so the eject comes after it.
        if eject.ticket.is_none() || view.generation == 0 {
            let holds = save::holds(view.generation != 0);
            if !holds.is_empty() {
                return Disks::Held(holds);
            }
        }
        match eject::step_last_eject(eject, view, user_eject_pending, saves_home) {
            LastStep::Status(status) => return status,
            LastStep::Submit(generation) => {
                self.begin_unmount(generation);
                eject.ticket = self
                    .enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, u64::MAX)
                    .ok();
            }
            LastStep::Pump => self.pump(),
            LastStep::Poll { generation, ticket } => {
                if let Some(reply) = poll_vfs2_rpc(ticket) {
                    eject.fault = self.end_eject(generation, reply, false).err();
                    if !self.is_stopping() {
                        eject.ticket = None;
                    }
                }
            }
        }
        Disks::Saving
    }

    fn forget_last_eject(&self) {
        if let Some(LastEject {
            ticket: Some(ticket),
            ..
        }) = self.last_eject.lock().take()
        {
            leave_rpc(ticket);
        }
    }
}

/// Ejects all volumes before a restart. A slow disk gets more time than one request, but the
/// computer restarts in every case.
pub fn unmount_before_restart() {
    const START_NS: u64 = 5_000_000_000;
    let start = crate::cpu::now_nanos();
    let mut last_power_ns = start;
    let service = main_service();
    while service.eject().is_err() && !service.is_stopping() {
        let _ = service.poll_user_eject();
        if service.is_stopping() || service.generation() == 0 {
            break;
        }
        // A service that still starts can have mounted its volumes already.
        let limit = if service.is_ready() {
            2 * VFS2_RPC_TIMEOUT_NS
        } else {
            START_NS
        };
        if crate::cpu::now_nanos() >= start.saturating_add(limit) {
            break;
        }
        service.pump();
        keep_power(&mut last_power_ns);
        core::hint::spin_loop();
    }
}
