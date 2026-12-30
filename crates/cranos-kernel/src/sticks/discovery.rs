use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};

use cranos_runtime::kernel_boot_s3_search_hotpath::{StickNotice, write_stick_notice_into};
use cranos_runtime::stick::{Blocks, Volume, volumes};
use cranos_runtime::sticks::Sticks;
use cranos_runtime::storage_service::PartitionDesc;

use crate::storage_bridge::{self as bridge, LEASES};
use crate::xhci;

use super::state::{HAS_JOBS, HAS_LOOKS, JOBS, Look, REVISION, WORK, Work, say};

struct Disk(usize);

impl Blocks for Disk {
    fn read(&self, offset: u64, len: usize) -> impl Future<Output = Option<Vec<u8>>> {
        let reply = xhci::read(self.0, offset, len);
        async move {
            loop {
                if let Some(outcome) = reply.take() {
                    return outcome.ok();
                }
                cranos_runtime::checkpoint().await;
            }
        }
    }
}

/// Runs in each pass of the main loop. Returns true when the rows changed.
pub fn poll() -> bool {
    if HAS_JOBS.load(Ordering::Acquire) {
        let jobs = {
            let mut guard = JOBS.lock();
            if guard.is_empty() {
                HAS_JOBS.store(false, Ordering::Release);
                None
            } else {
                Some(core::mem::take(&mut *guard))
            }
        };
        if let Some(mut jobs) = jobs {
            jobs.retain_mut(|job| {
                job.as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            });
            let mut guard = JOBS.lock();
            if !jobs.is_empty() {
                guard.append(&mut jobs);
            }
            HAS_JOBS.store(!guard.is_empty(), Ordering::Release);
        }
    }
    look();
    let mut work = WORK.lock();
    let Work {
        sticks,
        shown,
        scratch_rows,
        ..
    } = &mut *work;
    sticks.write_rows_into(scratch_rows);
    let changed = scratch_rows != shown;
    if changed {
        core::mem::swap(shown, scratch_rows);
        REVISION.fetch_add(1, Ordering::Relaxed);
    }
    changed
}

fn look() {
    let mut work = WORK.lock();
    let started = core::mem::replace(&mut work.started, true);
    if xhci::attached_count() == 0 && work.known.is_empty() && work.sticks.is_empty() {
        return;
    }
    drop_gone(&mut work);
    for place in work.sticks.unwanted() {
        bridge::stick_service(place).disconnect();
    }
    for number in xhci::numbers() {
        if !work.known.contains(&number)
            && let Some(disk) = xhci::disk_info(number)
        {
            let size = disk.total_sectors.saturating_mul(disk.sector_size as u64);
            let look =
                Box::pin(async move { volumes(&Disk(number), disk.sector_size, size).await });
            work.known.push(number);
            work.looks.push(Look {
                number,
                product: disk.vendor_product,
                work: look,
            });
            if !started {
                // Nobody waits for a message about a stick that was there before CranOS.
                work.quiet.push(number);
            }
        }
    }
    let Work {
        sticks,
        looks,
        quiet,
        scratch_done,
        ..
    } = &mut *work;
    scratch_done.clear();
    looks.retain_mut(|look| {
        let Poll::Ready(found) = look
            .work
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            return true;
        };
        scratch_done.push((look.number, core::mem::take(&mut look.product), found));
        false
    });
    HAS_LOOKS.store(!looks.is_empty(), Ordering::Release);
    for (number, product, found) in scratch_done.drain(..) {
        let speaks = !quiet.contains(&number);
        add(sticks, number, product.trim(), found, speaks);
    }
}

fn drop_gone(work: &mut Work) {
    let there = |number: usize| xhci::disk_info(number).is_some();
    work.known.retain(|number| there(*number));
    work.looks.retain(|look| there(look.number));
    work.sticks.keep_into(there, &mut work.scratch_gone);
    for &number in &work.scratch_gone {
        LEASES.lock().remove_disk(crate::block::usb_disk(number));
        crate::kprintln!("[sticks] usb disk {number} is gone");
    }
}

fn add(
    sticks: &mut Sticks,
    number: usize,
    product: &str,
    found: Option<Vec<Volume>>,
    speaks: bool,
) {
    let Some(volumes) = found else {
        let mut msg = String::with_capacity(40 + product.len());
        write_stick_notice_into(&mut msg, StickNotice::Unreadable { product });
        say(msg);
        return;
    };
    if volumes.is_empty() && speaks {
        let mut msg = String::with_capacity(64 + product.len());
        write_stick_notice_into(&mut msg, StickNotice::NoVolume { product });
        say(msg);
    }
    let disk = crate::block::usb_disk(number);
    let sector_size = xhci::disk_info(number).map_or(512, |info| info.sector_size);
    let stick = sticks.add(number, volumes);
    let mut leases = LEASES.lock();
    for named in &stick.volumes {
        let volume = &named.volume;
        crate::kprintln!(
            "[sticks] {} is '{}' ({}, {} MiB) on usb disk {number}, partition {}",
            named.name,
            named.title,
            volume.fs.label(),
            volume.len >> 20,
            volume.part
        );
        let _ = leases.register_partition(PartitionDesc {
            vol_name: named.name.clone(),
            disk_idx: disk,
            part_num: volume.part,
            byte_start: volume.start,
            byte_len: volume.len,
            sector_size,
            fs_kind: volume.fs,
            is_esp: false,
            // The driver for USB disks only reads.
            writable_backing: false,
            volume_id: volume.id.clone(),
        });
    }
}
