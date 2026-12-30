use cranos_runtime::kernel_aux_hotpath::encode_environ_into;
use cranos_runtime::worker::{
    EAGAIN, EFAULT, EINVAL, ENOENT, ENOMEM, WORKER_MMAP_END, WORKER_PAGE, is_valid_tls_base,
};

use super::super::process::{HeadlessProcess, STACK_RANDOM_BUF_LEN, write_sized_reply};

impl HeadlessProcess {
    pub(super) fn sys_argv(&mut self, a0: u64, a1: u64, a2: u64) -> i64 {
        match usize::try_from(a0).ok().and_then(|i| self.args.get(i)) {
            Some(arg) => write_sized_reply(&mut self.space, arg.as_bytes(), a1, a2),
            None => ENOENT,
        }
    }

    pub(super) fn sys_getenv(&mut self, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
        match self.read_path_into_io_scratch(a0, a1) {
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
        }
    }

    pub(super) fn sys_environ(&mut self, a0: u64, a1: u64) -> i64 {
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

    pub(super) fn sys_random(&mut self, a0: u64, a1: u64) -> i64 {
        let Ok(len) = usize::try_from(a1) else {
            return EINVAL;
        };
        let len = len.min(64 * 1024);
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

    pub(super) fn handle_mmap(&mut self, pages: u64) -> i64 {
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

    pub(super) fn sys_munmap(&mut self, a0: u64, a1: u64) -> i64 {
        match usize::try_from(a1) {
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
        }
    }

    pub(super) fn sys_set_tls(&mut self, a0: u64) -> i64 {
        if is_valid_tls_base(a0) {
            self.context.set_fs_base(a0);
            0
        } else {
            EINVAL
        }
    }
}
