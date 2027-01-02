use alloc::string::String;

use crate::{kprintln, mem};

use super::super::controller::{self, NvmeController};
use super::super::state::MOST_NAMESPACES;
use super::hardware::{NO_MEMORY, did_not_start};

pub(super) fn finish_nvme_setup(mut ctrl: NvmeController) -> Result<NvmeController, &'static str> {
    let (bus, dev, func) = ctrl.pci_loc;
    // 4. Identify Controller
    let identify = ctrl.setup_command(controller::IDENTIFY);
    ctrl.admin_q.submit_and_wait(identify, 3_000)?;
    (ctrl.serial, ctrl.model) = controller::identity(ctrl.admin_reply());
    let id_bytes = ctrl.admin_reply();
    let firmware = String::from(cranos_runtime::storage_fs_hotpath::trim_nvme_ascii(
        &id_bytes[64..72],
    ));
    let mdts = id_bytes[77];
    let max_xfer_bytes = if mdts > 0 {
        (4096usize << (mdts.min(8) as usize)).min(512 * 1024)
    } else {
        256 * 1024
    };
    let nn =
        u32::from_le_bytes(id_bytes[516..520].try_into().unwrap()).clamp(1, MOST_NAMESPACES as u32);
    ctrl.firmware = firmware;
    // Keep the old maximum read size when possible. A smaller allocation
    // still supports every sector size on machines with fragmented memory.
    (ctrl.max_xfer_bytes, ctrl.bounce_phys) = match mem::alloc_dma_zeroed(max_xfer_bytes, 4096) {
        Some(buffer) => (max_xfer_bytes, buffer),
        None if max_xfer_bytes > 128 * 1024 => (
            128 * 1024,
            mem::alloc_dma_zeroed(128 * 1024, 4096).ok_or(NO_MEMORY)?,
        ),
        None => return Err(NO_MEMORY),
    };

    // 5. Set the number of queues, then create the completion queue and the submission queue
    let queues = ctrl.setup_command(controller::QUEUE_COUNT);
    let count = ctrl.admin_q.submit_and_wait(queues, 2_000);
    ctrl.check_second_queue(controller::QUEUE_COUNT, count);
    for step in [controller::COMPLETION_QUEUE, controller::SUBMISSION_QUEUE] {
        let create = ctrl.setup_command(step);
        ctrl.admin_q.submit_and_wait(create, 3_000)?;
    }
    for step in [controller::BULK_COMPLETIONS, controller::BULK_SUBMISSIONS] {
        if ctrl.bulk.works {
            let create = ctrl.setup_command(step);
            let created = ctrl.admin_q.submit_and_wait(create, 3_000);
            ctrl.check_second_queue(step, created);
        }
    }

    // 6. Identify active Namespaces (1..=nn)
    let id_buf = ctrl.admin_buf_phys;
    for nsid in 1..=nn {
        ctrl.admin_q.prepare()?;
        unsafe { core::ptr::write_bytes(id_buf as *mut u8, 0, 4096) };
        let identify = ctrl.identify_namespace(nsid);
        let answer = ctrl.admin_q.submit_and_wait(identify, 2_000);
        let (sector_size, nsze) = match controller::namespace(answer, ctrl.admin_reply()) {
            Ok(Some(found)) => found,
            Ok(None) => continue,
            Err(why) => {
                did_not_start(ctrl.pci_loc, why);
                continue;
            }
        };
        let size_gib = (nsze as u128 * sector_size as u128) / (1024 * 1024 * 1024);
        kprintln!(
            "[nvme] {:02x}:{:02x}.{} '{}' NS{} ({} GiB, {}B sectors, max_xfer={}KiB)",
            bus,
            dev,
            func,
            ctrl.model,
            nsid,
            size_gib,
            sector_size,
            ctrl.max_xfer_bytes / 1024
        );
        ctrl.namespaces.push((nsid, sector_size, nsze));
    }

    Ok(ctrl)
}
