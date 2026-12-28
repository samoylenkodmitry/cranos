use super::*;

pub(crate) const VFS2_RPC_TIMEOUT_NS: u64 = 15_000_000_000;

impl Service {
    pub(crate) fn pump(&self) {
        while self.serve_disks() {}
        let need_wake = self
            .broker
            .lock()
            .advance(self.time(), &self.rpc);
        if need_wake {
            self.wake();
        }
        self.open_volumes();
    }

    /// The time for the limits of the requests, see [`PausedClock`].
    pub(super) fn time(&self) -> u64 {
        self.clock.time(crate::cpu::now_nanos())
    }

    pub(super) fn time_limit(&self) -> u64 {
        self.time().saturating_add(VFS2_RPC_TIMEOUT_NS)
    }

    pub(super) fn enqueue(
        &self,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<RpcTicket, i16> {
        let sent = self.put(
            &mut self.broker.lock(),
            generation,
            op,
            request,
            deadline_ns,
        );
        self.wake_for(sent)
    }

    pub(super) fn put(
        &self,
        broker: &mut StorageRpcBroker,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<(RpcTicket, bool), i16> {
        let ticket = broker.enqueue(generation, op, request, deadline_ns)?;
        Ok((ticket, broker.advance(self.time(), &self.rpc)))
    }

    pub(super) fn wake_for(&self, sent: Result<(RpcTicket, bool), i16>) -> Result<RpcTicket, i16> {
        let (ticket, need_wake) = sent?;
        if need_wake {
            self.wake();
        }
        Ok(ticket)
    }
}

pub(crate) fn leave_message(generation: u64, op: u16, request: VfsMessage) -> bool {
    let Some(service) = service_with(generation) else {
        return false;
    };
    let now = service.time();
    let (sent, need_wake) = {
        let mut broker = service.broker.lock();
        let ticket = broker.enqueue(
            generation,
            op,
            request,
            now.saturating_add(VFS2_RPC_TIMEOUT_NS),
        );
        if let Ok(ticket) = ticket {
            broker.leave(ticket);
        }
        (ticket.is_ok(), broker.advance(now, &service.rpc))
    };
    if need_wake {
        service.wake();
    }
    sent
}

/// Enqueues one host-validated `VFS2` POSIX RPC on the single-owner storage broker without blocking
/// BSP or holding any spinlock across yields.
#[allow(clippy::too_many_arguments)]
pub fn submit_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<RpcTicket, i16> {
    let request = VfsMessage {
        status: STATUS_OK,
        arg0,
        arg1,
        aux0,
        aux1,
        payload,
    };
    submit_message(vol_name, require_rw, op, request)
}

/// Like [`submit_vfs2_rpc`]. The status of a request names the guest behind it, see
/// [`cranos_runtime::home_mark::origin`]. An older service ignores it.
pub fn submit_message(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
) -> Result<RpcTicket, i16> {
    submit_while(vol_name, require_rw, op, request, None).unwrap_or(Err(STATUS_EIO))
}

/// Like [`submit_message`]. The processor of a guest gives `go_on`, because another core can hold the
/// broker. Returns `None` without a request when `go_on` ends the wait.
pub fn submit_while(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
    go_on: Option<&mut dyn FnMut() -> bool>,
) -> Option<Result<RpcTicket, i16>> {
    let generation = match generation_for(vol_name, require_rw) {
        Ok(generation) => generation,
        Err(status) => return Some(Err(status)),
    };
    let Some(service) = service_with(generation) else {
        return Some(Err(STATUS_EIO));
    };
    let mut broker = match go_on {
        None => service.broker.lock(),
        Some(go_on) => loop {
            if let Some(broker) = service.broker.try_lock() {
                break broker;
            }
            if !go_on() {
                return None;
            }
            core::hint::spin_loop();
        },
    };
    let deadline_ns = service.time_limit();
    // An eject on the desktop core closes the volume first and sends its request after that. This looks
    // at the volume again under the lock of the broker, so no request of a guest comes behind the eject.
    let sent = match generation_for(vol_name, require_rw) {
        Ok(now) if now == generation => {
            service.put(&mut broker, generation, op, request, deadline_ns)
        }
        Ok(_) => Err(STATUS_EIO),
        Err(status) => Err(status),
    };
    drop(broker);
    Some(service.wake_for(sent))
}

pub(super) fn generation_for(vol_name: &str, require_rw: bool) -> Result<u64, i16> {
    let (generation, rw) = active_service_vol(vol_name).ok_or(STATUS_EIO)?;
    if require_rw && !rw {
        return Err(STATUS_EROFS);
    }
    if require_rw {
        crate::disk_space::written();
    }
    Ok(generation)
}

/// Returns true when the service of this request waits for a disk. Only the desktop core reads it.
/// Without a ticket this is the service with the disks in the computer.
pub fn disks_have_work(ticket: Option<RpcTicket>) -> bool {
    ticket
        .map_or(main_service(), service_for)
        .disks
        .has_pending()
}

/// Looks for the answer to `ticket` from the processor of a guest. Unlike [`poll_guest_rpc`] it waits
/// for no lock and does nothing for the disks of the service, because only the desktop core uses them.
pub fn try_take_reply(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    let mut broker = service.broker.try_lock()?;
    let need_wake = broker.advance(service.time(), &service.rpc);
    let reply = broker.take_completed(ticket);
    drop(broker);
    if need_wake {
        service.wake();
    }
    reply
}

/// Advances the service of the request, returning `Some(result)` once `ticket` resolves.
pub fn poll_vfs2_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let sent = |status| {
        if status == STATUS_NOT_SENT {
            STATUS_EIO
        } else {
            status
        }
    };
    poll_guest_rpc(ticket).map(|result| result.map_err(sent))
}

/// Like [`poll_vfs2_rpc`] for the request of a guest, which can go to the next service after
/// [`STATUS_NOT_SENT`].
pub fn poll_guest_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    service.pump();
    service.broker.lock().take_completed(ticket)
}

/// Cancels a pending or completed non-blocking storage RPC ticket without corrupting the mailbox.
pub fn cancel_vfs2_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().cancel(ticket);
}

/// The service gets the request and nobody waits for the reply.
pub fn leave_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().leave(ticket);
}

/// Sends the next request when nobody waits for one.
pub fn pump_left_rpcs() {
    for service in &SERVICES {
        let opens = service.opening.lock().is_some();
        if opens || service.broker.lock().has_pending() {
            service.pump();
        }
    }
}

pub(super) struct PendingRpcTicket {
    pub(super) ticket: RpcTicket,
    pub(super) completed: bool,
}

impl Drop for PendingRpcTicket {
    fn drop(&mut self) {
        if !self.completed {
            cancel_vfs2_rpc(self.ticket);
        }
    }
}

/// Asynchronous version of [`execute_vfs2_rpc`] that yields on BSP between polls so concurrent
/// pooled guests and desktop ticks continue making progress on small core counts.
#[allow(clippy::too_many_arguments)]
pub async fn execute_vfs2_rpc_async(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    wait_for_rpc_async(submit_vfs2_rpc(
        vol_name, require_rw, op, arg0, arg1, aux0, aux1, payload,
    )?)
    .await
}

/// Lets the desktop run while it waits. See [`execute_vfs2_rpc_async`].
pub async fn wait_for_rpc_async(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let mut guard = PendingRpcTicket {
        ticket,
        completed: false,
    };
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Executes one host-validated `VFS2` POSIX RPC on `storage-service`, pumping
/// the requests to the disks and the broker of the service on BSP while waiting so neither
/// cache-miss disk I/O nor concurrent non-blocking pooled callers can deadlock.
#[allow(clippy::too_many_arguments)]
pub fn execute_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    let mut payload = Some(payload);
    // A reader that runs beside the desktop only reads.
    if !require_rw
        && matches!(op, OP_READ | OP_READDIR | OP_STAT | OP_STATFS)
        && let Some(reply) = crate::read_later::ask(|| Question {
            vol: vol_name.into(),
            op,
            arg0,
            arg1,
            aux0,
            aux1,
            payload: payload.take().unwrap_or_default(),
        })
    {
        return reply;
    }
    wait_for_rpc(submit_vfs2_rpc(
        vol_name,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1,
        payload.unwrap_or_default(),
    )?)
}

pub(super) const STICK_WAIT_NS: u64 = 3_000_000_000;
/// The desktop waits this long for a service without memory. Only the desktop can close a program.
const MEMORY_WAIT_NS: u64 = 3_000_000_000;

/// Waits on the desktop core. See [`execute_vfs2_rpc`].
pub fn wait_for_rpc(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let _wait = crate::pass_time::disk_wait();
    let mut guard = PendingRpcTicket {
        ticket,
        completed: false,
    };
    let begin = crate::cpu::now_nanos();
    let mut last_power_ns = begin;
    // The guest of a stick waits for blocks, and only the desktop core reads them from USB.
    let reads_usb = ticket.broker() != 0 && crate::core_tls::is_bsp();
    let service = service_for(ticket);
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        let now = crate::cpu::now_nanos();
        // A service that closes its volumes can use the last memory and soon goes on.
        if service.clock.stands_ns(now).is_some_and(|ns| ns > MEMORY_WAIT_NS)
            && (!service.closes_volumes() || now.saturating_sub(begin) > MEMORY_WAIT_NS)
        {
            return Err(STATUS_EIO);
        }
        if reads_usb {
            let slow = &service.slow;
            if slow.load(Ordering::Acquire)
                || crate::cpu::now_nanos().saturating_sub(begin) > STICK_WAIT_NS
            {
                slow.store(true, Ordering::Release);
                return Err(STATUS_EIO);
            }
            crate::xhci::poll_transfers_only();
        }
        keep_power(&mut last_power_ns);
        core::hint::spin_loop();
    }
}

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

pub(super) fn finish_http_eject(client: crate::net::HttpClient, result: &Result<(), String>) {
    let service = status_json();
    let mut body = String::new();
    write_storage_eject_json_into(
        result.as_ref().err().map(String::as_str),
        &service,
        &mut body,
    );
    client.answer(&body);
}

pub(super) fn finish_immediate_eject(
    http_client: Option<crate::net::HttpClient>,
    result: Result<(), String>,
) -> Option<Result<(), String>> {
    if let Some(client) = http_client {
        finish_http_eject(client, &result);
    }
    Some(result)
}

pub(super) const UNMOUNT: VfsMessage = VfsMessage {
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

    pub(super) fn begin_unmount(&self, generation: u64) {
        let _ = LEASES.lock().begin_unmount(generation);
        self.unmount_gen.store(generation, Ordering::Release);
    }

    /// The service writes its last changes. It can use the memory for programs that end, see
    /// [`cranos_runtime::guest_memory_wait`].
    pub(crate) fn closes_volumes(&self) -> bool {
        let generation = self.unmount_gen.load(Ordering::Acquire);
        generation != 0 && generation == self.generation()
    }

    pub(super) fn may_eject(&self) -> Result<(), String> {
        eject::may_eject(self.view(), self.eject_gen.load(Ordering::Acquire))
    }

    pub(super) fn end_eject(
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
    pub(super) fn begin_last_eject(&self) {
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

    pub(super) fn poll_last_eject(&self) -> Disks {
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

    pub(super) fn forget_last_eject(&self) {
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

pub(super) fn keep_power(last_ns: &mut u64) {
    let now = crate::cpu::now_nanos();
    if now.saturating_sub(*last_ns) >= 250_000_000 {
        let _ = crate::power::tick(true);
        *last_ns = now;
    }
}
