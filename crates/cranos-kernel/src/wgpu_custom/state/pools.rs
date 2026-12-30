use alloc::vec;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::ByteBufferPool;
use cranos_runtime::wgpu_batch::PassBatchScratch;

use crate::wgpu_custom::encoder::{PassCmd, RecordedOp};

pub(in crate::wgpu_custom) fn block_ready<F: core::future::Future>(fut: F) -> F::Output {
    use core::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = core::pin::pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("CranosInstance futures resolve immediately"),
    }
}

const MAX_POOLED_CMD_VECS: usize = 8;
const MAX_POOLED_CMD_CAP: usize = 4096;
const MAX_POOLED_OPS_CAP: usize = 256;
static CMD_VEC_POOL: Mutex<Vec<Vec<PassCmd>>> = Mutex::new(Vec::new());
static OPS_VEC_POOL: Mutex<Vec<Vec<RecordedOp>>> = Mutex::new(Vec::new());
static PB_VEC_POOL: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());
static BATCH_SCRATCH_POOL: Mutex<Vec<PassBatchScratch>> = Mutex::new(Vec::new());
static BYTE_SCRATCH_POOL: Mutex<ByteBufferPool<6, 16_777_216>> = Mutex::new(ByteBufferPool::new());

pub(in crate::wgpu_custom) fn take_ops_vec() -> Vec<RecordedOp> {
    OPS_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(8))
}

pub(in crate::wgpu_custom) fn recycle_ops_vec(mut ops: Vec<RecordedOp>) {
    if ops.capacity() > MAX_POOLED_OPS_CAP {
        return;
    }
    ops.clear();
    if let Ok(mut pool) = OPS_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(ops);
    }
}

pub(in crate::wgpu_custom) fn take_batch_scratch() -> PassBatchScratch {
    BATCH_SCRATCH_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_default()
}

pub(in crate::wgpu_custom) fn recycle_batch_scratch(mut scratch: PassBatchScratch) {
    if !scratch.should_retain() {
        return;
    }
    scratch.clear_for_recycle();
    if let Ok(mut pool) = BATCH_SCRATCH_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(scratch);
    }
}

pub(in crate::wgpu_custom) fn take_cmd_vec() -> Vec<PassCmd> {
    CMD_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(64))
}

pub(in crate::wgpu_custom) fn recycle_cmd_vec(mut cmds: Vec<PassCmd>) {
    if cmds.capacity() > MAX_POOLED_CMD_CAP {
        return;
    }
    cmds.clear();
    if let Ok(mut pool) = CMD_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(cmds);
    }
}

pub(in crate::wgpu_custom) fn take_byte_scratch(len: usize, zero: bool) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        return pool.take(len, zero);
    }
    vec![0u8; len]
}

pub(in crate::wgpu_custom) fn recycle_byte_scratch(buf: Vec<u8>) {
    if buf.capacity() == 0 {
        return;
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        pool.put(buf);
    }
}

pub(in crate::wgpu_custom) fn take_pb_vec() -> Vec<u32> {
    PB_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(2048))
}

pub(in crate::wgpu_custom) fn recycle_pb_vec(mut pb: Vec<u32>) {
    if pb.capacity() > 32_768 {
        return;
    }
    pb.clear();
    if let Ok(mut pool) = PB_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(pb);
    }
}
