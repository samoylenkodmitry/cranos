use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    BufferInterface, BufferMapCallback, BufferMappedRangeInterface, DispatchBufferMappedRange,
    QueueWriteBufferInterface,
};

use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};

use super::super::bench::DRY_RUN_PB_ENCODE;
use super::super::state::{recycle_byte_scratch, take_byte_scratch};

#[inline]
pub(in crate::wgpu_custom) fn buffer_gpu_span(
    vram: Option<UiVramSlice>,
    size: u64,
) -> Option<(u64, u64)> {
    vram.map(|v| (v.gpu_va, v.size)).or_else(|| {
        DRY_RUN_PB_ENCODE
            .load(Ordering::Relaxed)
            .then_some((0x1000_0000, size))
    })
}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct BufferInner {
    pub(in crate::wgpu_custom) size: u64,
    pub(in crate::wgpu_custom) usage: wgpu::BufferUsages,
    pub(in crate::wgpu_custom) vram: Option<UiVramSlice>,
    pub(in crate::wgpu_custom) shadow: Mutex<Vec<u8>>,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Some(v) = self.vram
            && v.pool_alloc_id != 0
        {
            // Free ONLY this buffer's generation-checked allocation without touching any
            // unrelated retired spans in the shared persistent UI pool.
            vram_arbiter::free_persistent_ui_slice(v);
        }
    }
}

#[derive(Debug, Clone)]
pub(in crate::wgpu_custom) struct CranosBuffer(pub(in crate::wgpu_custom) Arc<BufferInner>);

#[derive(Debug)]
struct CranosMappedRange {
    buf: Arc<BufferInner>,
    offset: usize,
    data: Vec<u8>,
    dirty: bool,
}

impl Drop for CranosMappedRange {
    fn drop(&mut self) {
        if self.dirty {
            if let Ok(mut sh) = self.buf.shadow.lock() {
                let end = (self.offset + self.data.len()).min(sh.len());
                if end > self.offset {
                    sh[self.offset..end].copy_from_slice(&self.data[..end - self.offset]);
                }
            }
            if let Some(v) = self.buf.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + self.offset as u64, &self.data)
                });
            }
        }
        recycle_byte_scratch(core::mem::take(&mut self.data));
    }
}

impl BufferMappedRangeInterface for CranosMappedRange {
    unsafe fn read_slice(&self) -> &[u8] {
        &self.data
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        self.dirty = true;
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.data.as_mut_slice())) }
    }
}

#[derive(Debug)]
pub(in crate::wgpu_custom) struct CranosStaging(pub(in crate::wgpu_custom) Vec<u8>);

impl Drop for CranosStaging {
    fn drop(&mut self) {
        recycle_byte_scratch(core::mem::take(&mut self.0));
    }
}

impl QueueWriteBufferInterface for CranosStaging {
    fn len(&self) -> usize {
        self.0.len()
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.0.as_mut_slice())) }
    }
}

impl BufferInterface for CranosBuffer {
    fn map_async(&self, _mode: wgpu::MapMode, _range: Range<u64>, callback: BufferMapCallback) {
        callback(Ok(()));
    }
    fn get_mapped_range(
        &self,
        sub_range: Range<u64>,
    ) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        let start = sub_range.start as usize;
        let end = (sub_range.end as usize).min(self.0.size as usize);
        let len = end.saturating_sub(start);
        let mut data = take_byte_scratch(len, false);
        if let Some(v) = self.0.vram
            && vram_arbiter::can_submit_ui_gpu()
            && nvgpu_exec::with_compute(|st| {
                st.download_bytes_from_vram(v.gpu_va + start as u64, &mut data)
            })
            .is_ok()
        {
            return Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
                buf: Arc::clone(&self.0),
                offset: start,
                data,
                dirty: false,
            }));
        }
        let mut copied_shadow = false;
        if let Ok(sh) = self.0.shadow.lock()
            && start + len <= sh.len()
        {
            data.copy_from_slice(&sh[start..start + len]);
            copied_shadow = true;
        }
        if !copied_shadow {
            data.fill(0);
        }
        Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
            buf: Arc::clone(&self.0),
            offset: start,
            data,
            dirty: false,
        }))
    }
    fn unmap(&self) {}
    fn destroy(&self) {}
    fn size(&self) -> u64 {
        self.0.size
    }
    fn usage(&self) -> wgpu::BufferUsages {
        self.0.usage
    }
}
