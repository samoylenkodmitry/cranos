use cranos_runtime::cranos_abi::{UI_IPC_HEADER_LEN, UI_IPC_MAX_FRAME};
use cranos_runtime::kernel_aux_hotpath::{encode_environ_into, format_cwd_stack};
use cranos_runtime::service_ipc::{SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME};
use cranos_runtime::worker::{
    EACCES, EAGAIN, EBADF, EFAULT, EINVAL, ENOENT, ENOMEM, ENOSPC, ENOSYS, FD_STDERR, FD_STDIN,
    FD_STDOUT, MAX_STDIO_BYTES, O_APPEND, O_CREAT, O_EXCL, O_RDONLY, O_TRUNC, SYS_ARGC, SYS_ARGV,
    SYS_CHDIR, SYS_CLOCK_NANOS, SYS_CLOSE, SYS_DRV_OP, SYS_ENVIRON, SYS_EXIT, SYS_FSTAT,
    SYS_GETCWD, SYS_GETENV, SYS_LIST, SYS_METADATA, SYS_MKDIR, SYS_MMAP, SYS_MUNMAP, SYS_OPEN,
    SYS_RANDOM, SYS_READ, SYS_READDIR, SYS_REMOVE, SYS_RENAME, SYS_RMDIR, SYS_SEEK,
    SYS_SERVICE_IPC, SYS_SET_TLS, SYS_SPAWN_WAIT, SYS_STAT, SYS_UI_IPC, SYS_WRITE, WORKER_MMAP_END,
    WORKER_PAGE, Workspace, append_bounded_stdio, is_valid_rel_path, is_valid_tls_base,
};

use crate::cpu;

use super::process::{
    HeadlessProcess, MAX_IO_CHUNK, STACK_RANDOM_BUF_LEN, STACK_READ_BUF_LEN, write_sized_reply,
};

impl HeadlessProcess {
    pub(super) fn handle_syscall(&mut self, workspace: &mut Workspace) -> Option<i32> {
        let regs = *self.context.regs();
        let nr = regs.rax;
        let a0 = regs.rdi;
        let a1 = regs.rsi;
        let a2 = regs.rdx;
        let a3 = regs.r10;

        let reply: i64 = match nr {
            SYS_EXIT => return Some((a0 & 0xff) as i32),
            SYS_WRITE => {
                let len = match usize::try_from(a2) {
                    Ok(n) => n.min(MAX_IO_CHUNK),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                if !self.space.read_user_into(a1, len, &mut self.io_scratch) {
                    EFAULT
                } else {
                    let res = match a0 {
                        FD_STDOUT => append_bounded_stdio(
                            &mut self.stdout,
                            &self.io_scratch,
                            MAX_STDIO_BYTES,
                        ) as i64,
                        FD_STDERR => append_bounded_stdio(
                            &mut self.stderr,
                            &self.io_scratch,
                            MAX_STDIO_BYTES,
                        ) as i64,
                        FD_STDIN => EBADF,
                        fd => match self.fds.write(workspace, fd, &self.io_scratch) {
                            Ok(n) => n as i64,
                            Err(e) => e,
                        },
                    };
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_READ => {
                let cap = match usize::try_from(a2) {
                    Ok(n) => n.min(MAX_IO_CHUNK),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                match a0 {
                    FD_STDIN => {
                        let avail = self.stdin.get(self.stdin_cursor..).unwrap_or(&[]);
                        let take = avail.len().min(cap);
                        if self.space.write_user(a1, &avail[..take]) {
                            self.stdin_cursor += take;
                            take as i64
                        } else {
                            EFAULT
                        }
                    }
                    FD_STDOUT | FD_STDERR => EBADF,
                    fd => {
                        if cap <= STACK_READ_BUF_LEN {
                            let mut tmp = [0u8; STACK_READ_BUF_LEN];
                            match self.fds.read(workspace, fd, &mut tmp[..cap]) {
                                Ok(n) => {
                                    if self.space.write_user(a1, &tmp[..n]) {
                                        n as i64
                                    } else {
                                        EFAULT
                                    }
                                }
                                Err(e) => e,
                            }
                        } else {
                            self.io_scratch.resize(cap, 0);
                            let res = match self.fds.read(workspace, fd, &mut self.io_scratch) {
                                Ok(n) => {
                                    if self.space.write_user(a1, &self.io_scratch[..n]) {
                                        n as i64
                                    } else {
                                        EFAULT
                                    }
                                }
                                Err(e) => e,
                            };
                            self.trim_io_scratch();
                            res
                        }
                    }
                }
            }
            SYS_OPEN => {
                if self.readonly
                    && ((a2 & 3) != O_RDONLY || (a2 & (O_CREAT | O_EXCL | O_TRUNC | O_APPEND)) != 0)
                {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match self.fds.open(workspace, &self.path_scratch, a2) {
                            Ok(fd) => fd as i64,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_CLOSE => match self.fds.close(a0) {
                Ok(()) => 0,
                Err(e) => e,
            },
            SYS_SEEK => match self.fds.seek(workspace, a0, a1 as i64, a2) {
                Ok(pos) => pos as i64,
                Err(e) => e,
            },
            SYS_STAT => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) if is_valid_rel_path(&self.path_scratch) => {
                    match workspace.get(&self.path_scratch) {
                        Some(data) => data.len() as i64,
                        None => ENOENT,
                    }
                }
                Ok(()) => EINVAL,
                Err(e) => e,
            },
            SYS_REMOVE => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.remove(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_LIST => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    self.io_scratch.clear();
                    let res = match workspace
                        .list_matching_into(&self.path_scratch, &mut self.io_scratch)
                    {
                        Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            SYS_ARGC => self.args.len() as i64,
            SYS_ARGV => match usize::try_from(a0).ok().and_then(|i| self.args.get(i)) {
                Some(arg) => write_sized_reply(&mut self.space, arg.as_bytes(), a1, a2),
                None => ENOENT,
            },
            SYS_GETENV => match self.read_path_into_io_scratch(a0, a1) {
                Ok(()) => {
                    let res = match core::str::from_utf8(&self.io_scratch) {
                        Ok(key) => match self.env.iter().find(|(k, _)| k == key) {
                            Some((_, val)) => {
                                write_sized_reply(&mut self.space, val.as_bytes(), a2, a3)
                            }
                            None => ENOENT,
                        },
                        Err(_) => EINVAL,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            SYS_CLOCK_NANOS => cpu::now_nanos() as i64,
            SYS_MMAP => self.handle_mmap(a0),
            SYS_MUNMAP => match usize::try_from(a1) {
                Ok(pages) => match self.space.unmap_dynamic(a0, pages) {
                    Ok(()) => {
                        if let Some(end) = pages
                            .checked_mul(WORKER_PAGE)
                            .and_then(|len| a0.checked_add(len as u64))
                            && end == self.next_mmap_va
                        {
                            self.next_mmap_va = a0;
                        }
                        0
                    }
                    Err(()) => EINVAL,
                },
                Err(_) => EINVAL,
            },
            SYS_SET_TLS => {
                if is_valid_tls_base(a0) {
                    self.context.set_fs_base(a0);
                    0
                } else {
                    EINVAL
                }
            }
            SYS_SPAWN_WAIT => {
                // Child is now active on `None`; parent `rax` will be populated when child completes.
                self.start_child(workspace, a0, a1, a2, a3)?
            }
            SYS_DRV_OP => match self.driver_grants.as_mut() {
                Some(grants) => crate::driver_host::handle_syscall(
                    grants,
                    self.pci_binding.as_mut(),
                    self.service_ipc.as_mut(),
                    &mut self.yield_slice,
                    &mut self.space,
                    a0,
                    a1,
                    a2,
                    a3,
                ),
                None => EACCES,
            },
            SYS_SERVICE_IPC => self.handle_service_ipc(a0, a1, a2, a3)?,
            SYS_UI_IPC => self.handle_ui_ipc(a0, a1, a2, a3),
            SYS_FSTAT => match self.fds.fstat(workspace, a0) {
                Ok(info) => {
                    if self.space.write_user(a1, &info.encode()) {
                        0
                    } else {
                        EFAULT
                    }
                }
                Err(e) => e,
            },
            SYS_METADATA => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => match workspace.metadata(&self.path_scratch) {
                    Ok(info) => {
                        if self.space.write_user(a2, &info.encode()) {
                            0
                        } else {
                            EFAULT
                        }
                    }
                    Err(e) => e,
                },
                Err(e) => e,
            },
            SYS_MKDIR => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.mkdir(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_RMDIR => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.rmdir(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_RENAME => {
                if self.readonly {
                    EACCES
                } else {
                    match (
                        self.read_scoped_path_into_scratch(a0, a1, false),
                        self.read_scoped_path_into_scratch(a2, a3, true),
                    ) {
                        (Ok(()), Ok(())) => {
                            match workspace.rename(&self.path_scratch, &self.rename_scratch) {
                                Ok(()) => 0,
                                Err(e) => e,
                            }
                        }
                        (Err(e), _) | (_, Err(e)) => e,
                    }
                }
            }
            SYS_GETCWD => {
                let mut stack_buf = [0u8; 256];
                if let Some(cwd_wire) = format_cwd_stack(&self.cwd, &mut stack_buf) {
                    write_sized_reply(&mut self.space, cwd_wire, a0, a1)
                } else {
                    self.io_scratch.clear();
                    self.io_scratch.reserve(1 + self.cwd.len());
                    self.io_scratch.push(b'/');
                    self.io_scratch.extend_from_slice(self.cwd.as_bytes());
                    let res = write_sized_reply(&mut self.space, &self.io_scratch, a0, a1);
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_CHDIR => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    if workspace.is_dir(&self.path_scratch) {
                        self.cwd.clear();
                        self.cwd.push_str(&self.path_scratch);
                        0
                    } else if workspace.get(&self.path_scratch).is_some() {
                        cranos_runtime::worker::ENOTDIR
                    } else {
                        ENOENT
                    }
                }
                Err(e) => e,
            },
            SYS_ENVIRON => {
                let total: usize = self.env.iter().map(|(k, v)| k.len() + v.len() + 2).sum();
                self.io_scratch.clear();
                self.io_scratch.reserve(total);
                encode_environ_into(
                    self.env.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                    &mut self.io_scratch,
                );
                let res = write_sized_reply(&mut self.space, &self.io_scratch, a0, a1);
                self.trim_io_scratch();
                res
            }
            SYS_RANDOM => {
                let len = match usize::try_from(a1) {
                    Ok(n) => n.min(64 * 1024),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                if len <= STACK_RANDOM_BUF_LEN {
                    let mut buf = [0u8; STACK_RANDOM_BUF_LEN];
                    match crate::pal::fill_random(&mut buf[..len]) {
                        Err(_) => EAGAIN,
                        Ok(()) if self.space.write_user(a0, &buf[..len]) => len as i64,
                        Ok(()) => EFAULT,
                    }
                } else {
                    self.io_scratch.resize(len, 0);
                    let res = match crate::pal::fill_random(&mut self.io_scratch) {
                        Err(_) => EAGAIN,
                        Ok(()) if self.space.write_user(a0, &self.io_scratch) => len as i64,
                        Ok(()) => EFAULT,
                    };
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_READDIR => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    self.io_scratch.clear();
                    let res = match workspace.readdir_into(&self.path_scratch, &mut self.io_scratch)
                    {
                        Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            _ => ENOSYS,
        };
        self.context.set_syscall_return(reply);
        None
    }

    fn handle_service_ipc(
        &mut self,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> Option<i64> {
        let Ok(req_len) = usize::try_from(req_len) else {
            return Some(EINVAL);
        };
        if !(SERVICE_IPC_HEADER_LEN..=SERVICE_IPC_MAX_FRAME).contains(&req_len) {
            return Some(EINVAL);
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return Some(EINVAL);
        };
        if out_ptr == 0 || out_cap < SERVICE_IPC_HEADER_LEN {
            return Some(ENOSPC);
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(SERVICE_IPC_MAX_FRAME))
        {
            return Some(EFAULT);
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return Some(EFAULT);
        }
        let step = match crate::services::dispatch_ring3_ipc_step(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(step) => {
                self.trim_io_scratch();
                step
            }
            Err(err) => {
                self.trim_io_scratch();
                return Some(err.as_errno());
            }
        };
        match step {
            crate::services::Ring3IpcStep::Reply(reply) => {
                if reply.len() > out_cap {
                    return Some(ENOSPC);
                }
                if !self.space.write_user(out_ptr, &reply) {
                    return Some(EFAULT);
                }
                Some(reply.len() as i64)
            }
            crate::services::Ring3IpcStep::PendingTls(auth) => {
                self.pending_tls = Some((auth, out_ptr, out_cap));
                self.yield_slice = true;
                None
            }
        }
    }

    fn handle_ui_ipc(&mut self, req_ptr: u64, req_len: u64, out_ptr: u64, out_cap: u64) -> i64 {
        let Ok(req_len) = usize::try_from(req_len) else {
            return EINVAL;
        };
        if !(UI_IPC_HEADER_LEN..=UI_IPC_MAX_FRAME).contains(&req_len) {
            return EINVAL;
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return EINVAL;
        };
        if out_ptr == 0 || out_cap < UI_IPC_HEADER_LEN {
            return ENOSPC;
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(UI_IPC_MAX_FRAME))
        {
            return EFAULT;
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return EFAULT;
        }
        let reply = match crate::ring3_ui_host::dispatch_ring3_ui_ipc(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(reply) => {
                self.trim_io_scratch();
                reply
            }
            Err(errno) => {
                self.trim_io_scratch();
                return errno;
            }
        };
        if reply.len() > out_cap {
            return ENOSPC;
        }
        if !self.space.write_user(out_ptr, &reply) {
            return EFAULT;
        }
        reply.len() as i64
    }

    fn handle_mmap(&mut self, pages: u64) -> i64 {
        let Ok(pages) = usize::try_from(pages) else {
            return EINVAL;
        };
        let Some(len) = pages.checked_mul(WORKER_PAGE).filter(|&n| n > 0) else {
            return EINVAL;
        };
        let va = self.next_mmap_va;
        let Some(next) = va.checked_add(len as u64) else {
            return ENOMEM;
        };
        if next > WORKER_MMAP_END {
            return ENOMEM;
        }
        match self.space.map_dynamic(va, pages, self.memory_limit) {
            Ok(()) => {
                self.next_mmap_va = next;
                self.peak_bytes = self.peak_bytes.max(self.bytes());
                va as i64
            }
            Err(_) => ENOMEM,
        }
    }
}
