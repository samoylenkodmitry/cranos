use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::vfs_bridge::{OP_SYNC_UNMOUNT, STATUS_OK};

use super::super::{
    EJECT_STILL_SAVES, LEASES, PendingEject, Service, eject, main_service, status_json,
    write_storage_eject_json_into,
};
use super::execute::wait_for_rpc;
use super::submit::poll_vfs2_rpc;

/// Outcome of a finished non-blocking user or HTTP eject.
pub struct EjectOutcome {
    pub notify_ui: bool,
    pub result: Result<(), String>,
}

/// Formats the desktop toast text for a finished manual eject.
pub fn eject_toast(result: Result<(), String>) -> String {
    match result {
        Ok(()) => String::from("All disks of the storage service are ejected"),
        Err(why) => why,
    }
}

/// Starts a non-blocking eject for the System Settings button.
/// Returns `Some(result)` when resolved immediately (already stopped or busy), or `None` when
/// running in the background and delivered later via [`poll_user_eject`].
pub fn start_ui_eject() -> Option<Result<(), String>> {
    main_service().start_user_eject(true, None)
}

/// Starts a non-blocking eject for `POST /storage/service/stop`.
pub fn start_http_eject(client: crate::net::HttpClient) {
    let _ = main_service().start_user_eject(false, Some(client));
}

/// Advances any in-flight UI or HTTP eject without blocking the desktop core.
pub fn poll_user_eject() -> Option<EjectOutcome> {
    main_service().poll_user_eject()
}

fn finish_http_eject(client: crate::net::HttpClient, result: &Result<(), String>) {
    let service = status_json();
    let mut body = String::new();
    write_storage_eject_json_into(
        result.as_ref().err().map(String::as_str),
        &service,
        &mut body,
    );
    client.answer(&body);
}

fn finish_immediate_eject(
    http_client: Option<crate::net::HttpClient>,
    result: Result<(), String>,
) -> Option<Result<(), String>> {
    if let Some(client) = http_client {
        finish_http_eject(client, &result);
    }
    Some(result)
}

pub(in crate::storage_bridge) const UNMOUNT: VfsMessage = VfsMessage {
    status: STATUS_OK,
    arg0: 0,
    arg1: 0,
    aux0: 0,
    aux1: 0,
    payload: Vec::new(),
};

impl Service {
    pub(super) fn eject(&self) -> Result<(), String> {
        let generation = self.generation();
        if generation == 0 {
            return Ok(());
        }
        self.may_eject()?;
        self.begin_unmount(generation);
        let deadline_ns = self.time_limit();
        let reply = self
            .enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, deadline_ns)
            .and_then(wait_for_rpc);
        self.end_eject(generation, reply, true)
    }

    pub(super) fn start_user_eject(
        &self,
        notify_ui: bool,
        http_client: Option<crate::net::HttpClient>,
    ) -> Option<Result<(), String>> {
        let generation = self.generation();
        if generation == 0 {
            return finish_immediate_eject(http_client, Ok(()));
        }
        if let Err(why) = self.may_eject() {
            return finish_immediate_eject(http_client, Err(why));
        }
        let mut guard = self.user_eject.lock();
        if guard.is_some() {
            let why = if self.eject_received() {
                String::from(EJECT_STILL_SAVES)
            } else {
                String::from("The storage service is ejecting already.")
            };
            drop(guard);
            return finish_immediate_eject(http_client, Err(why));
        }
        self.begin_unmount(generation);
        let deadline_ns = self.time_limit();
        match self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, deadline_ns) {
            Ok(ticket) => {
                self.eject_gen.store(generation, Ordering::Release);
                *guard = Some(PendingEject {
                    generation,
                    ticket,
                    notify_ui,
                    http: http_client,
                });
                None
            }
            Err(status) => {
                drop(guard);
                let result = self.end_eject(generation, Err(status), true);
                finish_immediate_eject(http_client, result)
            }
        }
    }

    pub(super) fn poll_user_eject(&self) -> Option<EjectOutcome> {
        let ticket = self.user_eject.lock().as_ref()?.ticket;
        let reply = poll_vfs2_rpc(ticket)?;
        let eject = self.user_eject.lock().take()?;
        let _ = self.eject_gen.compare_exchange(
            eject.generation,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let result = self.end_eject(eject.generation, reply, true);
        if let Some(client) = eject.http {
            finish_http_eject(client, &result);
        }
        Some(EjectOutcome {
            notify_ui: eject.notify_ui,
            result,
        })
    }

    pub(in crate::storage_bridge) fn begin_unmount(&self, generation: u64) {
        let _ = LEASES.lock().begin_unmount(generation);
        self.unmount_gen.store(generation, Ordering::Release);
    }

    // The service writes its last changes. It can use the memory for programs that end, see
    // `cranos_runtime::guest_memory_wait`.
    pub(crate) fn closes_volumes(&self) -> bool {
        let generation = self.unmount_gen.load(Ordering::Acquire);
        generation != 0 && generation == self.generation()
    }

    pub(in crate::storage_bridge) fn may_eject(&self) -> Result<(), String> {
        eject::may_eject(self.view(), self.eject_gen.load(Ordering::Acquire))
    }

    pub(in crate::storage_bridge) fn end_eject(
        &self,
        generation: u64,
        reply: Result<VfsMessage, i16>,
        update_last_eject: bool,
    ) -> Result<(), String> {
        let done = if update_last_eject {
            let mut last = self.last_eject.lock();
            eject::finish_eject(generation, self.view(), reply, last.as_mut())
        } else {
            eject::finish_eject(generation, self.view(), reply, None)
        };
        if done.cancel_unmount {
            LEASES.lock().cancel_unmount(generation);
            self.unmount_gen.store(0, Ordering::Release);
        }
        if done.result.is_ok() {
            LEASES.lock().unmounted(generation);
        }
        if done.stop_service {
            self.stopping.store(true, Ordering::Release);
            self.wake();
        }
        if let Err(ref why) = done.result {
            crate::kprintln!("[storage] {why}");
        }
        done.result
    }
}
