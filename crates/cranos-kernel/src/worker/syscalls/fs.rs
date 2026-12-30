use cranos_runtime::kernel_aux_hotpath::format_cwd_stack;
use cranos_runtime::worker::{
    EACCES, EBADF, EFAULT, EINVAL, ENOENT, ENOTDIR, FD_STDERR, FD_STDIN, FD_STDOUT,
    MAX_STDIO_BYTES, O_APPEND, O_CREAT, O_EXCL, O_RDONLY, O_TRUNC, Workspace, append_bounded_stdio,
    is_valid_rel_path,
};

use super::super::process::{HeadlessProcess, MAX_IO_CHUNK, STACK_READ_BUF_LEN, write_sized_reply};

impl HeadlessProcess {
    pub(super) fn sys_write(
        &mut self,
        workspace: &mut Workspace,
        a0: u64,
        a1: u64,
        a2: u64,
    ) -> i64 {
        let Ok(len) = usize::try_from(a2) else {
            return EINVAL;
        };
        let len = len.min(MAX_IO_CHUNK);
        if !self.space.read_user_into(a1, len, &mut self.io_scratch) {
            return EFAULT;
        }
        let res = match a0 {
            FD_STDOUT => {
                append_bounded_stdio(&mut self.stdout, &self.io_scratch, MAX_STDIO_BYTES) as i64
            }
            FD_STDERR => {
                append_bounded_stdio(&mut self.stderr, &self.io_scratch, MAX_STDIO_BYTES) as i64
            }
            FD_STDIN => EBADF,
            fd => match self.fds.write(workspace, fd, &self.io_scratch) {
                Ok(n) => n as i64,
                Err(e) => e,
            },
        };
        self.trim_io_scratch();
        res
    }

    pub(super) fn sys_read(&mut self, workspace: &mut Workspace, a0: u64, a1: u64, a2: u64) -> i64 {
        let Ok(cap) = usize::try_from(a2) else {
            return EINVAL;
        };
        let cap = cap.min(MAX_IO_CHUNK);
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

    pub(super) fn sys_open(&mut self, workspace: &mut Workspace, a0: u64, a1: u64, a2: u64) -> i64 {
        if self.readonly
            && ((a2 & 3) != O_RDONLY || (a2 & (O_CREAT | O_EXCL | O_TRUNC | O_APPEND)) != 0)
        {
            return EACCES;
        }
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => match self.fds.open(workspace, &self.path_scratch, a2) {
                Ok(fd) => fd as i64,
                Err(e) => e,
            },
            Err(e) => e,
        }
    }

    pub(super) fn sys_stat(&mut self, workspace: &Workspace, a0: u64, a1: u64) -> i64 {
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) if is_valid_rel_path(&self.path_scratch) => {
                match workspace.get(&self.path_scratch) {
                    Some(data) => data.len() as i64,
                    None => ENOENT,
                }
            }
            Ok(()) => EINVAL,
            Err(e) => e,
        }
    }

    pub(super) fn sys_remove(&mut self, workspace: &mut Workspace, a0: u64, a1: u64) -> i64 {
        if self.readonly {
            return EACCES;
        }
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => match workspace.remove(&self.path_scratch) {
                Ok(()) => 0,
                Err(e) => e,
            },
            Err(e) => e,
        }
    }

    pub(super) fn sys_list(
        &mut self,
        workspace: &Workspace,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
    ) -> i64 {
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => {
                self.io_scratch.clear();
                let res =
                    match workspace.list_matching_into(&self.path_scratch, &mut self.io_scratch) {
                        Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                        Err(e) => e,
                    };
                self.trim_io_scratch();
                res
            }
            Err(e) => e,
        }
    }

    pub(super) fn sys_fstat(&mut self, workspace: &Workspace, a0: u64, a1: u64) -> i64 {
        match self.fds.fstat(workspace, a0) {
            Ok(info) => {
                if self.space.write_user(a1, &info.encode()) {
                    0
                } else {
                    EFAULT
                }
            }
            Err(e) => e,
        }
    }

    pub(super) fn sys_metadata(&mut self, workspace: &Workspace, a0: u64, a1: u64, a2: u64) -> i64 {
        match self.read_scoped_path_into_scratch(a0, a1, false) {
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
        }
    }

    pub(super) fn sys_mkdir(&mut self, workspace: &mut Workspace, a0: u64, a1: u64) -> i64 {
        if self.readonly {
            return EACCES;
        }
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => match workspace.mkdir(&self.path_scratch) {
                Ok(()) => 0,
                Err(e) => e,
            },
            Err(e) => e,
        }
    }

    pub(super) fn sys_rmdir(&mut self, workspace: &mut Workspace, a0: u64, a1: u64) -> i64 {
        if self.readonly {
            return EACCES;
        }
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => match workspace.rmdir(&self.path_scratch) {
                Ok(()) => 0,
                Err(e) => e,
            },
            Err(e) => e,
        }
    }

    pub(super) fn sys_rename(
        &mut self,
        workspace: &mut Workspace,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
    ) -> i64 {
        if self.readonly {
            return EACCES;
        }
        match (
            self.read_scoped_path_into_scratch(a0, a1, false),
            self.read_scoped_path_into_scratch(a2, a3, true),
        ) {
            (Ok(()), Ok(())) => match workspace.rename(&self.path_scratch, &self.rename_scratch) {
                Ok(()) => 0,
                Err(e) => e,
            },
            (Err(e), _) | (_, Err(e)) => e,
        }
    }

    pub(super) fn sys_getcwd(&mut self, a0: u64, a1: u64) -> i64 {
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

    pub(super) fn sys_chdir(&mut self, workspace: &Workspace, a0: u64, a1: u64) -> i64 {
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => {
                if workspace.is_dir(&self.path_scratch) {
                    self.cwd.clear();
                    self.cwd.push_str(&self.path_scratch);
                    0
                } else if workspace.get(&self.path_scratch).is_some() {
                    ENOTDIR
                } else {
                    ENOENT
                }
            }
            Err(e) => e,
        }
    }

    pub(super) fn sys_readdir(
        &mut self,
        workspace: &Workspace,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
    ) -> i64 {
        match self.read_scoped_path_into_scratch(a0, a1, false) {
            Ok(()) => {
                self.io_scratch.clear();
                let res = match workspace.readdir_into(&self.path_scratch, &mut self.io_scratch) {
                    Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                    Err(e) => e,
                };
                self.trim_io_scratch();
                res
            }
            Err(e) => e,
        }
    }
}
