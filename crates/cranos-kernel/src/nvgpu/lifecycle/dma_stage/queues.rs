use alloc::string::String;
use core::ptr::write_volatile;

use crate::mem;
use crate::nvgpu::mmio::{align_up_usize, flush_dma_range};
use crate::nvgpu::types::{GSP_PAGE_SIZE, GspArgumentsCached, MsgqTxHeader, QUEUE_SIZE};

pub(super) struct StagedQueues {
    pub(super) shm_phys: u64,
    pub(super) cmdq_phys: u64,
    pub(super) msgq_phys: u64,
    pub(super) msgq_count: u32,
    pub(super) rm_args_phys: u64,
}

pub(super) fn stage_rpc_queues_and_rm_args() -> Result<StagedQueues, String> {
    // 6. Allocate shared RPC queues (PTE table + 256 KiB cmdq + 256 KiB msgq).
    let q_pages = (QUEUE_SIZE * 2) / GSP_PAGE_SIZE;
    let pte_cnt = q_pages + (q_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let pt_size = align_up_usize(pte_cnt * 8, GSP_PAGE_SIZE);
    let shm_size = pt_size + QUEUE_SIZE * 2;
    let shm_phys = mem::alloc_dma_zeroed(shm_size, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc GSP shm DMA failed"))?;
    unsafe {
        let ptes = core::slice::from_raw_parts_mut(shm_phys as *mut u64, pte_cnt);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = shm_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    let cmdq_phys = shm_phys + pt_size as u64;
    let msgq_phys = cmdq_phys + QUEUE_SIZE as u64;
    let msgq_count = ((QUEUE_SIZE - GSP_PAGE_SIZE) / GSP_PAGE_SIZE) as u32;
    let cmdq_tx = MsgqTxHeader {
        version: 0,
        size: QUEUE_SIZE as u32,
        msg_size: GSP_PAGE_SIZE as u32,
        msg_count: msgq_count,
        write_ptr: 0,
        flags: 1,
        rx_hdr_off: core::mem::size_of::<MsgqTxHeader>() as u32,
        entry_off: GSP_PAGE_SIZE as u32,
    };
    unsafe {
        write_volatile(cmdq_phys as *mut MsgqTxHeader, cmdq_tx);
    }
    flush_dma_range(shm_phys, shm_size);

    // 7. Allocate RMARGS (r570 GSP_ARGUMENTS_CACHED).
    let rm_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc rm_args DMA failed"))?;
    let rm_args = GspArgumentsCached {
        shared_mem_phys_addr: shm_phys,
        page_table_entry_count: pte_cnt as u32,
        _pad0: 0,
        cmd_queue_offset: pt_size as u64,
        stat_queue_offset: (pt_size + QUEUE_SIZE) as u64,
        sr_old_level: 0,
        sr_flags: 0,
        sr_in_pm_transition: 0,
        _pad1: [0; 3],
        gpu_instance: 0,
        b_dmem_stack: 1,
        _pad2: [0; 7],
        profiler_pa: 0,
        profiler_size: 0,
    };
    unsafe {
        write_volatile(rm_args_phys as *mut GspArgumentsCached, rm_args);
    }
    flush_dma_range(rm_args_phys, GSP_PAGE_SIZE);

    Ok(StagedQueues {
        shm_phys,
        cmdq_phys,
        msgq_phys,
        msgq_count,
        rm_args_phys,
    })
}
