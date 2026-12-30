use core::future::poll_fn;
use core::task::Poll;
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::validate_nvme_page_transfer;
use cranos_runtime::nvme_recovery::Health;
use std::sync::{Arc, OnceLock};

use super::super::disk::{OpenDisk, locate};
use super::super::{NVME_CTRLS, cpu};
use super::state::{Reply, Request, Result, WAIT};

pub(in super::super) async fn command(
    disk: &mut OpenDisk,
    request: Request<'_>,
) -> Result<Vec<u8>> {
    let mut reply = Reply::default();
    let mut submitted = false;
    let mut limit = None;
    poll_fn(|_| {
        if !submitted {
            let (controller, nsid, sector) = locate(disk.index, 0, 0)?;
            if controller.background.command.is_some() {
                // The bound of the other command also limits this wait.
                return Poll::Pending;
            }
            if controller.progress_admin() {
                if !controller.recovery.is_ready() || controller.has_fault() {
                    let now = cpu::now_nanos();
                    let wait = now < *limit.get_or_insert(now + WAIT);
                    return if wait {
                        Poll::Pending
                    } else {
                        Poll::Ready(Err("the NVMe controller is in recovery"))
                    };
                }
            } else if let Err(error) = controller.recover() {
                let now = cpu::now_nanos();
                let wait = controller.recovery.health() == Health::Recovering
                    && now < *limit.get_or_insert(now + WAIT);
                return if wait {
                    Poll::Pending
                } else {
                    Poll::Ready(Err(error))
                };
            }
            disk.check_at(controller.epoch())?;
            controller.begin_io(nsid, sector, &request, Arc::clone(&reply))?;
            if let Request::Write { flush: false, .. } = request {
                disk.wrote(controller.epoch());
            }
            submitted = true;
        }
        // The driver drops its part of the reply after the end of the command.
        match Arc::get_mut(&mut reply).and_then(OnceLock::take) {
            Some(result) => Poll::Ready(result),
            None => Poll::Pending,
        }
    })
    .await
}

pub(crate) async fn transfer(
    disk: &OpenDisk,
    offset: usize,
    data: &mut [u8],
    write: bool,
) -> Result<()> {
    let mut disk = *disk;
    let (controller, _, sector) = locate(disk.index, offset as u64, data.len() as u64)?;
    let chunk = validate_nvme_page_transfer(sector, offset, data.len(), controller.max_xfer_bytes)?;
    for (i, part) in data.chunks_mut(chunk).enumerate() {
        let offset = (offset + i * chunk) as u64;
        if write {
            let request = Request::Write {
                offset,
                data: part,
                flush: true,
            };
            command(&mut disk, request).await?;
        } else {
            let request = Request::Read {
                offset,
                len: part.len(),
            };
            part.copy_from_slice(&command(&mut disk, request).await?);
        }
    }
    Ok(())
}

#[allow(dead_code)] // Used by kernel health queries and host driver tests.
pub(in super::super) async fn admin_log(ctrl_idx: usize, lid: u8, len: usize) -> Result<Vec<u8>> {
    let mut reply = Reply::default();
    let mut submitted = false;
    poll_fn(|_| {
        if !submitted {
            let ptr = &raw mut NVME_CTRLS;
            let ctrls = unsafe { &mut *ptr };
            let Some(controller) = ctrls.get_mut(ctrl_idx) else {
                return Poll::Ready(Err("invalid NVMe controller"));
            };
            if controller.background.has_admin()
                || controller.background.io_is_slow(cpu::now_nanos())
            {
                return Poll::Pending;
            }
            if let Err(error) = controller.begin_admin_log(lid, len, Arc::clone(&reply)) {
                return Poll::Ready(Err(error));
            }
            submitted = true;
        }
        match Arc::get_mut(&mut reply).and_then(OnceLock::take) {
            Some(result) => Poll::Ready(result),
            None => Poll::Pending,
        }
    })
    .await
}
