use crate::{cpu, idt, sandbox};
use core::arch::asm;
use cranos_runtime::kernel_net_process_hotpath::{
    copy_frame_slice_into, write_budget_fault_error_into, write_user_fault_error_into,
};
use cranos_runtime::process::{self as abi, FRAME_CAP};
use cranos_runtime::{audio, files, service, service_ipc};

use super::pages::{EXCHANGE, EXIT, STACK, STACK_LEN, current_root};
use super::runner::Process;

impl Process {
    /// One dispatch runs up to the next eligible timer tick, the end of the
    /// frame, or a service request. The next dispatch can select another app.
    pub fn advance(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let mut frame = Vec::new();
        Ok(self.advance_into(&mut frame)?.map(|(w, h)| (w, h, frame)))
    }

    /// Zero-allocation variant of [`Self::advance`] that writes rendered frame bytes into reusable `frame_out`.
    pub fn advance_into(&mut self, frame_out: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        let work = self.work.as_mut().ok_or("process has no pending frame")?;
        if let Some((started, request)) = work.io.as_mut() {
            use core::task::{Context, Poll, Waker};
            let start = cpu::now_nanos();
            let result = request
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()));
            let end = cpu::now_nanos();
            self.stats.io_polls += 1;
            self.stats.service_ns = self
                .stats
                .service_ns
                .saturating_add(end.saturating_sub(start));
            if let Poll::Ready(reply) = result {
                self.stats.io_ns = self
                    .stats
                    .io_ns
                    .saturating_add(end.saturating_sub(*started));
                work.io = None;
                work.event = match reply {
                    Ok((event, data)) => {
                        self.space.region_bytes_mut(self.output)[..files::FRAME]
                            .copy_from_slice(&data);
                        event
                    }
                    Err(error) => error,
                };
            }
            return Ok(None);
        }
        let _owner = sandbox::Invocation::acquire().map_err(|_| "runner unavailable")?;
        let context = work.context.get_or_insert_with(|| {
            let stack = self.space.region_bytes_mut(self.stack);
            stack[STACK_LEN - 8..].copy_from_slice(&EXIT.to_ne_bytes());
            let fresh = idt::UserContext::new(
                self.entry,
                STACK + STACK_LEN as u64 - 8,
                [
                    abi::VERSION,
                    cpu::now_nanos(),
                    work.event,
                    self.first as u64,
                    EXCHANGE,
                    FRAME_CAP as u64,
                ],
            );
            if let Some(mut ctx) = self.spare_context.take() {
                *ctx = fresh;
                ctx
            } else {
                Box::new(fresh)
            }
        });
        self.first = false;
        let root = current_root();
        let start = cpu::now_nanos();
        // No Rust reference into the exchange is live across a dispatch.
        // A paused process never leaves its page table installed.
        let result = unsafe {
            asm!("mov cr3, {}", in(reg) self.space.root_address(), options(nostack, preserves_flags));
            let result = context.slice();
            asm!("mov cr3, {}", in(reg) root, options(nostack, preserves_flags));
            result
        };
        let elapsed = cpu::now_nanos().saturating_sub(start);
        if self.stats.turns == 0 {
            self.stats.first_turn_ns = start;
        }
        self.stats.last_turn_ns = start;
        self.stats.turns += 1;
        self.stats.longest_ns = self.stats.longest_ns.max(elapsed);
        self.stats.cpu_ns = self.stats.cpu_ns.saturating_add(elapsed);
        let result = result.map_err(|f| {
            let mut msg = String::with_capacity(40);
            write_user_fault_error_into(&mut msg, f.vector, f.rip);
            msg
        })?;
        if !work.budget.charge(elapsed) {
            let mut msg = String::with_capacity(96);
            write_budget_fault_error_into(
                &mut msg,
                context.instruction(),
                u64::from(work.budget.yields),
                work.budget.charged_ns,
                work.budget.longest_ns,
            );
            return Err(msg);
        }
        let Some(reply) = result else {
            self.stats.yields += 1;
            work.budget.yields += 1;
            return Ok(None);
        };
        self.spare_context = work.context.take();
        let op = reply & !service::LENGTH;
        let buffer = self.space.region_bytes_mut(self.output);
        if matches!(
            op,
            files::READ
                | files::WRITE
                | files::WRITE_LATER
                | files::DELETE
                | files::READ_SELECTED
                | audio::PLAY
                | audio::STREAM
                | audio::STOP
                | service_ipc::EXCHANGE_CALL
        ) {
            if !work.budget.request() {
                return Err("too many service requests in one frame".into());
            }
            let start = cpu::now_nanos();
            let len = (reply & service::LENGTH) as usize;
            let is_file = matches!(
                op,
                files::READ
                    | files::WRITE
                    | files::WRITE_LATER
                    | files::DELETE
                    | files::READ_SELECTED
            );
            if is_file && !self.save.is_none() {
                work.event = files::BUSY;
            } else if op == files::WRITE_LATER {
                work.event = match self.services.file_request(files::WRITE, len, buffer) {
                    Ok(request) => {
                        self.save = files::Save::Runs(request);
                        files::OK
                    }
                    Err(error) => error,
                };
            } else if is_file {
                match self.services.file_request(op, len, buffer) {
                    Ok(request) => work.io = Some((start, request)),
                    Err(error) => work.event = error,
                }
            } else if op == service_ipc::EXCHANGE_CALL {
                work.event = self.services.ipc_request(len, buffer);
            } else {
                work.event = self.services.audio_request(op, len, buffer);
            }
            self.stats.service_ns = self
                .stats
                .service_ns
                .saturating_add(cpu::now_nanos().saturating_sub(start));
            return Ok(None);
        }
        let (w, h, n, adaptive) = abi::window_size(reply).ok_or("invalid user frame")?;
        if self.stats.frames != 0 && self.adaptive != adaptive {
            return Err("changed window protocol during a run".into());
        }
        copy_frame_slice_into(&buffer[..n], frame_out);
        self.adaptive = adaptive;
        self.animate = abi::requests_frame(reply);
        self.stats.frames += 1;
        self.work = None;
        Ok(Some((w, h)))
    }
}
