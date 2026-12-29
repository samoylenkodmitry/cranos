use alloc::vec::Vec;

use cranos_runtime::worker::{EFAULT, EINVAL, ENAMETOOLONG, ENOSPC, resolve_scoped_path_into};

use crate::process::Space;

use super::types::HeadlessProcess;

const IO_SCRATCH_RETAIN_CAP: usize = 64 * 1024;

pub(crate) fn write_sized_reply(space: &mut Space, data: &[u8], out_ptr: u64, out_cap: u64) -> i64 {
    if out_ptr == 0 && out_cap == 0 {
        return data.len() as i64;
    }
    let Ok(cap) = usize::try_from(out_cap) else {
        return EINVAL;
    };
    if cap < data.len() {
        return ENOSPC;
    }
    if !space.write_user(out_ptr, data) {
        return EFAULT;
    }
    data.len() as i64
}

impl HeadlessProcess {
    pub(in crate::worker) fn read_path_into_io_scratch(
        &mut self,
        ptr: u64,
        len: u64,
    ) -> Result<(), i64> {
        let len = cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::validate_worker_path_len(
            len,
            240,
            ENAMETOOLONG,
        )?;
        if !self.space.read_user_into(ptr, len, &mut self.io_scratch) {
            return Err(EFAULT);
        }
        Ok(())
    }

    #[inline]
    pub(in crate::worker) fn trim_io_scratch(&mut self) {
        if self.io_scratch.capacity() > IO_SCRATCH_RETAIN_CAP {
            self.io_scratch = Vec::new();
        } else {
            self.io_scratch.clear();
        }
    }

    pub(in crate::worker) fn read_scoped_path_into_scratch(
        &mut self,
        ptr: u64,
        len: u64,
        secondary: bool,
    ) -> Result<(), i64> {
        self.read_path_into_io_scratch(ptr, len)?;
        let res = match core::str::from_utf8(&self.io_scratch) {
            Ok(raw_str) => {
                let dst = if secondary {
                    &mut self.rename_scratch
                } else {
                    &mut self.path_scratch
                };
                resolve_scoped_path_into(&self.cwd, raw_str, dst)
            }
            Err(_) => Err(EINVAL),
        };
        self.trim_io_scratch();
        res
    }
}
