use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::sync::atomic::Ordering;

use cranos_runtime::file_ops::rules::Hiberfile;
use cranos_runtime::file_ops::{Claim, Fault, Progress, Request, Storage, Volume};
use cranos_runtime::sticks::is_stick;
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::vfs_bridge::{STATUS_EIO, STATUS_EROFS, STATUS_OK};

use crate::storage_bridge as bridge;
use crate::sync::SpinMutex;

use super::policy::{claims, volumes};
use super::state::{PROGRESS, STOP};

const PULL_NS: u64 = 1_000_000_000;

pub(super) struct Live {
    runs: SpinMutex<Vec<(String, u64)>>,
    shown: bool,
}

impl Live {
    pub(super) fn new(shown: bool) -> Self {
        Self {
            runs: SpinMutex::new(Vec::new()),
            shown,
        }
    }

    fn same_run(&self, vol: &str) -> bool {
        let Some((now, _)) = bridge::active_service_vol(vol) else {
            return false;
        };
        let mut runs = self.runs.lock();
        if let Some((_, first)) = runs.iter().find(|(known, _)| known == vol) {
            return *first == now;
        }
        runs.push((vol.into(), now));
        true
    }
}

fn gone(vol: &str) -> Option<Fault> {
    is_stick(vol)
        .then(|| crate::sticks::why_gone(vol))
        .flatten()
        .map(Fault::Refused)
}

impl Storage for Live {
    async fn call(&self, request: Request) -> Result<VfsMessage, Fault> {
        if !self.same_run(&request.vol) {
            return Err(gone(&request.vol).unwrap_or(Fault::Lost));
        }
        let Request {
            vol,
            write,
            op,
            arg0,
            arg1,
            aux0,
            aux1,
            payload,
        } = request;
        match bridge::execute_vfs2_rpc_async(&vol, write, op, arg0, arg1, aux0, aux1, payload).await
        {
            Ok(reply) if reply.status == STATUS_OK => Ok(reply),
            Ok(reply) => {
                // The last read of a stick can fail before CranOS sees that the port is empty.
                let end = crate::cpu::now_nanos() + PULL_NS;
                while reply.status == STATUS_EIO
                    && is_stick(&vol)
                    && gone(&vol).is_none()
                    && crate::cpu::now_nanos() < end
                {
                    cranos_runtime::checkpoint().await;
                }
                Err(gone(&vol).unwrap_or(Fault::Status(reply.status)))
            }
            // The bridge refuses a write to a read-only volume before it sends anything.
            Err(STATUS_EROFS) => Err(Fault::Status(STATUS_EROFS)),
            // Every other error of the bridge is no answer of the disk.
            Err(_) => Err(gone(&vol).unwrap_or(Fault::Lost)),
        }
    }

    fn volumes(&self) -> Vec<Volume> {
        volumes()
    }

    fn hiberfile(&self, vol: &str) -> impl Future<Output = Hiberfile> + Send {
        let part = bridge::partitions()
            .into_iter()
            .find(|part| part.vol == vol)
            .map(|part| (part.disk, part.part));
        async move {
            let Some((disk, part)) = part else {
                return Hiberfile::Unknown;
            };
            // The disk can still write for another program. The desktop goes on during this read.
            crate::read_later::read_later(|| crate::ntfs::hiberfile(disk, part)).await
        }
    }

    fn claims(&self) -> Vec<Claim> {
        claims()
    }

    fn cancelled(&self) -> bool {
        self.shown && STOP.load(Ordering::Acquire)
    }

    fn progress(&self, progress: Progress) {
        if self.shown {
            *PROGRESS.lock() = progress;
        }
    }
}
