use alloc::{boxed::Box, string::String, vec::Vec};
use core::arch::asm;

use cranos_runtime::worker::{
    EACCES, EFAULT, EINVAL, ELOOP, ENOENT, ENOMEM, ENOSPC, MAX_SPAWN_DEPTH, SPAWN_REPLY_HEADER,
    WORKER_STACK_LEN, Workspace, decode_spawn_request_ref, encode_spawn_reply,
};

use crate::idt::SliceStop;
use crate::{cpu, process, sandbox};

use super::process::{
    DriverRunOutcome, ExecutionBudget, HeadlessProcess, MACRO_CHILD_MEMORY_LIMIT,
    MACRO_CHILD_TIME_BUDGET_NS, MAX_SPAWN_REQ_BYTES, MAX_SYSCALLS_PER_SLICE, PendingChild,
    WORKER_SLICE_MS, WorkerConfig, WorkerOutcome,
};

impl HeadlessProcess {
    /// Runs one bounded slice of the worker (or its active child). Fast syscalls batch inside the
    /// slice deadline so syscall-heavy tools do not stall one desktop frame per syscall. Returns
    /// `Some(outcome)` on exit, fault, or time-budget exhaustion; `None` yields back to the desktop.
    pub fn step(
        &mut self,
        workspace: &mut Workspace,
        slice_ms: u64,
    ) -> Result<Option<(i32, Option<u64>, u64)>, String> {
        if let Some(child_state) = self.child.as_mut() {
            let child_step = child_state.process.step(workspace, slice_ms)?;
            if let Some((exit_code, fault_vector, fault_rip)) = child_step {
                let completed = self.child.take().expect("active child");
                let child_out = completed.process.finish(exit_code, fault_vector, fault_rip);
                self.cpu_ns = self.cpu_ns.saturating_add(child_out.cpu_ns);
                self.slices = self.slices.saturating_add(child_out.slices);
                self.syscalls = self.syscalls.saturating_add(child_out.syscalls);
                self.peak_bytes = self
                    .peak_bytes
                    .max(self.space.bytes().saturating_add(child_out.peak_bytes));
                let reply = if completed.out_cap < SPAWN_REPLY_HEADER {
                    ENOSPC
                } else {
                    let needed = SPAWN_REPLY_HEADER
                        .saturating_add(child_out.stdout.len())
                        .saturating_add(child_out.stderr.len());
                    let buf_len = completed.out_cap.min(needed);
                    self.io_scratch.resize(buf_len, 0);
                    let res = match encode_spawn_reply(
                        child_out.exit_code,
                        child_out.fault_vector.unwrap_or(0) as u32,
                        &child_out.stdout,
                        &child_out.stderr,
                        &mut self.io_scratch,
                    ) {
                        Ok(n) => {
                            if self
                                .space
                                .write_user(completed.out_ptr, &self.io_scratch[..n])
                            {
                                n as i64
                            } else {
                                EFAULT
                            }
                        }
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                };
                self.context.set_syscall_return(reply);
            }
            return Ok(None);
        }

        let _owner = sandbox::Invocation::acquire().map_err(|_| "runner unavailable")?;
        let host_root = process::current_root();
        let slice_deadline = cpu::now_nanos().saturating_add(slice_ms.saturating_mul(1_000_000));
        self.yield_slice = false;
        self.slices += 1;

        for _ in 0..MAX_SYSCALLS_PER_SLICE {
            let start = cpu::now_nanos();
            let rem_ms = slice_deadline
                .saturating_sub(start)
                .div_ceil(1_000_000)
                .max(1);
            let stop = unsafe {
                asm!("mov cr3, {}", in(reg) self.space.root_address(), options(nostack, preserves_flags));
                let res = self.context.step_worker(rem_ms);
                asm!("mov cr3, {}", in(reg) host_root, options(nostack, preserves_flags));
                res
            };
            let now = cpu::now_nanos();
            self.cpu_ns = self.cpu_ns.saturating_add(now.saturating_sub(start));

            match stop {
                Err(fault) => {
                    crate::kprintln!(
                        "[worker] fault={} rip={:#x} cr2={:#x} err={:#x} rsp={:#x}",
                        fault.vector,
                        fault.rip,
                        fault.cr2,
                        fault.error_code,
                        fault.rsp
                    );
                    return Ok(Some((-1, Some(fault.vector), fault.rip)));
                }
                Ok(SliceStop::Exited(code)) => return Ok(Some(((code & 0xff) as i32, None, 0))),
                Ok(SliceStop::Preempted) => {
                    return if self.budget.exhausted(self.cpu_ns) {
                        Ok(Some((-1, Some(0x40), self.context.instruction())))
                    } else {
                        Ok(None)
                    };
                }
                Ok(SliceStop::Syscall) => {
                    self.syscalls += 1;
                    let exited = self.handle_syscall(workspace);
                    let after_sys = cpu::now_nanos();
                    self.cpu_ns = self.cpu_ns.saturating_add(after_sys.saturating_sub(now));
                    if let Some(code) = exited {
                        return Ok(Some((code, None, 0)));
                    }
                    if self.budget.exhausted(self.cpu_ns) {
                        return Ok(Some((-1, Some(0x40), self.context.instruction())));
                    }
                    if self.yield_slice || self.child.is_some() || after_sys >= slice_deadline {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(None)
    }

    pub(super) fn start_child(
        &mut self,
        workspace: &Workspace,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> Option<i64> {
        let Ok(req_len) = usize::try_from(req_len) else {
            return Some(EINVAL);
        };
        if req_len == 0 || req_len > MAX_SPAWN_REQ_BYTES {
            return Some(EINVAL);
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return Some(EINVAL);
        };
        if out_cap < SPAWN_REPLY_HEADER {
            return Some(ENOSPC);
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return Some(EFAULT);
        }
        struct ChildSpawnParams {
            args: Vec<String>,
            envs: Vec<(String, String)>,
            is_macro_worker: bool,
        }
        // Validate spawn request, depth, workspace ELF, and remaining budgets zero-copy BEFORE
        // allocating any owned args/env vectors or strings.
        let spawn_result: Result<ChildSpawnParams, i64> = (|| {
            let req = decode_spawn_request_ref(&self.io_scratch)?;
            if self.depth + 1 >= MAX_SPAWN_DEPTH {
                return Err(ELOOP);
            }
            if workspace.get(req.elf_path).is_none() {
                return Err(ENOENT);
            }
            let ExecutionBudget::BoundedNs(limit_ns) = self.budget else {
                return Err(EACCES);
            };
            if limit_ns.saturating_sub(self.cpu_ns) == 0 {
                return Err(EACCES);
            }
            let is_macro_worker = req.elf_path.starts_with("macros/");
            let mut args = Vec::with_capacity(req.iter_args().count());
            for a in req.iter_args() {
                args.push(String::from(a));
            }
            let mut envs = Vec::with_capacity(req.iter_envs().count());
            for (k, v) in req.iter_envs() {
                envs.push((String::from(k), String::from(v)));
            }
            self.path_scratch.clear();
            self.path_scratch.push_str(req.elf_path);
            Ok(ChildSpawnParams {
                args,
                envs,
                is_macro_worker,
            })
        })();
        self.trim_io_scratch();
        let ChildSpawnParams {
            args,
            envs,
            is_macro_worker,
        } = match spawn_result {
            Ok(v) => v,
            Err(e) => return Some(e),
        };
        let Some(elf_bytes) = workspace.get(&self.path_scratch) else {
            return Some(ENOENT);
        };
        let remaining_mem = self.memory_limit.saturating_sub(self.space.bytes());
        let ExecutionBudget::BoundedNs(limit_ns) = self.budget else {
            return Some(EACCES);
        };
        let remaining_time = limit_ns.saturating_sub(self.cpu_ns);
        let child_cfg = WorkerConfig {
            args,
            env: envs,
            stdin: Vec::new(),
            memory_limit: if is_macro_worker {
                remaining_mem.min(MACRO_CHILD_MEMORY_LIMIT)
            } else {
                remaining_mem
            },
            stack_len: WORKER_STACK_LEN,
            time_budget_ns: if is_macro_worker {
                remaining_time.min(MACRO_CHILD_TIME_BUDGET_NS)
            } else {
                remaining_time
            },
            depth: if is_macro_worker {
                MAX_SPAWN_DEPTH - 1
            } else {
                self.depth + 1
            },
        };
        let mut child = match HeadlessProcess::load(elf_bytes, child_cfg) {
            Ok(proc) => proc,
            Err(msg) => {
                crate::kprintln!("[worker] child load '{}' failed: {msg}", self.path_scratch);
                return Some(if msg.contains("memory") {
                    ENOMEM
                } else {
                    EINVAL
                });
            }
        };
        child.readonly = is_macro_worker;
        self.peak_bytes = self
            .peak_bytes
            .max(self.space.bytes().saturating_add(child.bytes()));
        self.child = Some(PendingChild {
            process: Box::new(child),
            out_ptr,
            out_cap,
        });
        None
    }
}

/// Runs an already-loaded headless native worker asynchronously, yielding between bounded
/// CPU slices so the desktop stays responsive. Dropping the future frees the entire tree.
pub async fn run_loaded_worker(
    mut proc: HeadlessProcess,
    mut workspace: Workspace,
) -> Result<(WorkerOutcome, Workspace), String> {
    loop {
        if let Some((auth, out_ptr, out_cap)) = proc.take_pending_tls() {
            let ret = match crate::services::execute_pending_tls_http(auth) {
                Ok(reply) if reply.len() <= out_cap => {
                    if proc.write_user_reply(out_ptr, &reply) {
                        reply.len() as i64
                    } else {
                        EFAULT
                    }
                }
                Ok(_) => ENOSPC,
                Err(err) => err.as_errno(),
            };
            proc.complete_pending_tls(ret);
        }
        if let Some((exit_code, fault_vector, fault_rip)) =
            proc.step(&mut workspace, WORKER_SLICE_MS)?
        {
            let outcome = proc.finish(exit_code, fault_vector, fault_rip);
            return Ok((outcome, workspace));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Runs an already-loaded isolated Ring-3 driver process asynchronously, revoking every capability
/// grant before returning (and on drop/cancellation).
pub async fn run_loaded_driver(
    mut proc: HeadlessProcess,
    mut workspace: Workspace,
) -> Result<DriverRunOutcome, String> {
    loop {
        if let Some((exit_code, fault_vector, fault_rip)) =
            proc.step(&mut workspace, WORKER_SLICE_MS)?
        {
            return Ok(proc.finish_driver(exit_code, fault_vector, fault_rip));
        }
        cranos_runtime::checkpoint().await;
    }
}
