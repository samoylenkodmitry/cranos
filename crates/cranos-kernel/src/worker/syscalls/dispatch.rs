use cranos_runtime::worker::{
    ENOSYS, SYS_ARGC, SYS_ARGV, SYS_CHDIR, SYS_CLOCK_NANOS, SYS_CLOSE, SYS_DRV_OP, SYS_ENVIRON,
    SYS_EXIT, SYS_FSTAT, SYS_GETCWD, SYS_GETENV, SYS_LIST, SYS_METADATA, SYS_MKDIR, SYS_MMAP,
    SYS_MUNMAP, SYS_OPEN, SYS_RANDOM, SYS_READ, SYS_READDIR, SYS_REMOVE, SYS_RENAME, SYS_RMDIR,
    SYS_SEEK, SYS_SERVICE_IPC, SYS_SET_TLS, SYS_SPAWN_WAIT, SYS_STAT, SYS_UI_IPC, SYS_WRITE,
    Workspace,
};

use crate::cpu;

use super::super::process::HeadlessProcess;

impl HeadlessProcess {
    pub(in crate::worker) fn handle_syscall(&mut self, workspace: &mut Workspace) -> Option<i32> {
        let regs = *self.context.regs();
        let nr = regs.rax;
        let a0 = regs.rdi;
        let a1 = regs.rsi;
        let a2 = regs.rdx;
        let a3 = regs.r10;

        let reply: i64 = match nr {
            SYS_EXIT => return Some((a0 & 0xff) as i32),
            SYS_WRITE => self.sys_write(workspace, a0, a1, a2),
            SYS_READ => self.sys_read(workspace, a0, a1, a2),
            SYS_OPEN => self.sys_open(workspace, a0, a1, a2),
            SYS_CLOSE => match self.fds.close(a0) {
                Ok(()) => 0,
                Err(e) => e,
            },
            SYS_SEEK => match self.fds.seek(workspace, a0, a1 as i64, a2) {
                Ok(pos) => pos as i64,
                Err(e) => e,
            },
            SYS_STAT => self.sys_stat(workspace, a0, a1),
            SYS_REMOVE => self.sys_remove(workspace, a0, a1),
            SYS_LIST => self.sys_list(workspace, a0, a1, a2, a3),
            SYS_ARGC => self.args.len() as i64,
            SYS_ARGV => self.sys_argv(a0, a1, a2),
            SYS_GETENV => self.sys_getenv(a0, a1, a2, a3),
            SYS_CLOCK_NANOS => cpu::now_nanos() as i64,
            SYS_MMAP => self.handle_mmap(a0),
            SYS_MUNMAP => self.sys_munmap(a0, a1),
            SYS_SET_TLS => self.sys_set_tls(a0),
            SYS_SPAWN_WAIT => {
                // Child is now active on `None`; parent `rax` will be populated when child completes.
                self.start_child(workspace, a0, a1, a2, a3)?
            }
            SYS_DRV_OP => self.sys_drv_op(a0, a1, a2, a3),
            SYS_SERVICE_IPC => self.handle_service_ipc(a0, a1, a2, a3)?,
            SYS_UI_IPC => self.handle_ui_ipc(a0, a1, a2, a3),
            SYS_FSTAT => self.sys_fstat(workspace, a0, a1),
            SYS_METADATA => self.sys_metadata(workspace, a0, a1, a2),
            SYS_MKDIR => self.sys_mkdir(workspace, a0, a1),
            SYS_RMDIR => self.sys_rmdir(workspace, a0, a1),
            SYS_RENAME => self.sys_rename(workspace, a0, a1, a2, a3),
            SYS_GETCWD => self.sys_getcwd(a0, a1),
            SYS_CHDIR => self.sys_chdir(workspace, a0, a1),
            SYS_ENVIRON => self.sys_environ(a0, a1),
            SYS_RANDOM => self.sys_random(a0, a1),
            SYS_READDIR => self.sys_readdir(workspace, a0, a1, a2, a3),
            _ => ENOSYS,
        };
        self.context.set_syscall_return(reply);
        None
    }
}
