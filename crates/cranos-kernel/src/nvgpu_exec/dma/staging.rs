use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use super::super::mmu::{
    NVC5B5_LAUNCH_DMA, NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE, NVC5B5_OFFSET_IN_UPPER,
    NVC5B5_SET_REMAP_CONST_A, NVC5B5_SET_SEMAPHORE_A, nvm_hdr,
};
use super::super::state::{ComputeBackend, ComputeState};
use crate::nvgpu::flush_dma_pub;

impl ComputeState {
    /// Convert a packed little-endian BGRX surface using the C5B5 copy engine.
    /// Both addresses belong to the driver. No guest memory is mapped for DMA.
    pub fn import_xrgb(
        &mut self,
        pixels: &mut [u8],
        width: u32,
        height: u32,
        verify: bool,
    ) -> Result<bool, String> {
        if !self.is_copy_idle() {
            return Ok(false);
        }
        let n = self.native_mut()?;
        let half = n.stage_bytes / 2;
        if n.remap_failed
            || !(1..=1920).contains(&width)
            || !(1..=1080).contains(&height)
            || pixels.len() != width as usize * height as usize * 4
            || pixels.len() > half
        {
            return Ok(false);
        }
        let src = n.stage_sys_va;
        let dst = src + half as u64;
        let out = (n.stage_sys_pa + half as u64) as *mut u8;
        // The staging area is shared with the model uploader. Never publish
        // bytes left by another use if a transfer completes short.
        unsafe {
            core::ptr::copy_nonoverlapping(
                pixels.as_ptr(),
                n.stage_sys_pa as *mut u8,
                pixels.len(),
            );
            core::ptr::write_bytes(out, 0, pixels.len());
        }
        flush_dma_pub(n.stage_sys_pa, pixels.len());
        flush_dma_pub(out as u64, pixels.len());

        // NVC5B5_SET_REMAP_COMPONENTS: four one-byte components in and out.
        // Select Z,Y,X,CONST_A. In remap mode LINE_LENGTH_IN counts pixels.
        let components = (3 << 24) | (3 << 20) | (4 << 12) | (1 << 4) | 2;
        let pitch = width * 4;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem = n.copy_ch.sem_va;
        let pb = [
            nvm_hdr(4, NVC5B5_SET_REMAP_CONST_A, 3),
            u32::MAX,
            0,
            components,
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src >> 32) as u32,
            src as u32,
            (dst >> 32) as u32,
            dst as u32,
            pitch,
            pitch,
            width,
            height,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | (1 << 7) | (1 << 8) | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE | (1 << 10),
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem >> 32) as u32,
            sem as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ];
        n.remap_failed = true;
        n.copy_ch.submit(n.bar0, &pb);
        n.copy_ch.wait_sem(n.bar0, target, 100, "xrgb")?;
        fence(Ordering::Acquire);
        let result = unsafe { core::slice::from_raw_parts(out, pixels.len()) };
        if verify && !cranos_runtime::surface::matches_xrgb(pixels, result) {
            return Err("XRGB copy engine readback mismatch".into());
        }
        pixels.copy_from_slice(result);
        n.remap_failed = false;
        Ok(true)
    }

    pub fn upload_bytes_to_vram(&mut self, dst_va: u64, src: &[u8]) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.upload_bytes_to_vram(dst_va, src),
            ComputeBackend::Native(n) => {
                let stage_bytes = n.stage_bytes;
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                let mut off = 0usize;
                while off < src.len() {
                    let chunk = (src.len() - off).min(stage_bytes);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr().add(off),
                            stage_pa as *mut u8,
                            chunk,
                        );
                    }
                    flush_dma_pub(stage_pa, chunk);
                    self.dma_copy_sync(dst_va + off as u64, stage_va, chunk)?;
                    off += chunk;
                }
                Ok(())
            }
        }
    }

    pub fn download_bytes_from_vram(&mut self, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Shared(s) => s.download_bytes_from_vram(src_va, dst),
            ComputeBackend::Native(n) => {
                let stage_bytes = n.stage_bytes;
                let stage_pa = n.stage_sys_pa;
                let stage_va = n.stage_sys_va;
                let mut off = 0usize;
                while off < dst.len() {
                    let chunk = (dst.len() - off).min(stage_bytes);
                    self.dma_copy_sync(stage_va, src_va + off as u64, chunk)?;
                    fence(Ordering::Acquire);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            stage_pa as *const u8,
                            dst.as_mut_ptr().add(off),
                            chunk,
                        );
                    }
                    off += chunk;
                }
                Ok(())
            }
        }
    }
}
