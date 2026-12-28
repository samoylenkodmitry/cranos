use crate::nvgpu::{flush_dma_pub, pramin_read};
use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::nvgpu_host_hotpath::{PteDiagKind, write_pte_diag_into};
use cranos_runtime::vram_layout::{C5B5_MAX_COPY_CHUNK, push_c5b5_copy_cmd, push_c5b5_sem_release};

use super::channel::fb_flush;
use super::mmu::{
    NVC5B5_LAUNCH_DMA, NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE, NVC5B5_OFFSET_IN_UPPER,
    NVC5B5_SET_REMAP_CONST_A, NVC5B5_SET_SEMAPHORE_A, nvm_hdr,
};
use super::state::{ComputeBackend, ComputeState};

#[derive(Clone, Copy)]
struct BlCopyGeom {
    bl_row_stride_bytes: u32,
    pitch_bytes: u32,
    line_bytes: u32,
    height: u32,
}

impl ComputeState {
    pub fn dma_copy_sync(&mut self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_sync(dst_va, src_va, len),
            ComputeBackend::Native(n) => n,
        };
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        let mut pb = [0u32; 64];
        let mut pb_len = 0usize;
        let mut chunk_copies = 0usize;
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
            let pushed = push_c5b5_copy_cmd(
                &mut pb,
                &mut pb_len,
                dst_va + off as u64,
                src_va + off as u64,
                chunk as u32,
            );
            debug_assert!(pushed);
            chunk_copies += 1;
            off += chunk;
            if chunk_copies == 6 && off < len {
                n.copy_ch.submit(n.bar0, &pb[..pb_len]);
                pb_len = 0;
                chunk_copies = 0;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);

        n.copy_ch.submit(n.bar0, &pb[..pb_len]);
        n.copy_ch.wait_sem(n.bar0, target, 4000, "dma_copy")
    }

    /// Queues one or more `(dst_va, src_va, len)` copies on `TURING_DMA_COPY_A (0xC5B5)`
    /// asynchronously (auto-chunked to fit pushbuffer slots) with zero steady-state allocations.
    pub fn dma_copy_batch_async(&mut self, copies: &[(u64, u64, usize)]) -> Result<u32, String> {
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_batch_async(copies),
            ComputeBackend::Native(n) => n,
        };
        const MAX_PER_SUB: usize = 100; // 100 * 9 + 6 = 906 <= 1024 dwords
        const PB_CAP: usize = MAX_PER_SUB * 9 + 6;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        if n.copy_pb_scratch.len() < PB_CAP {
            n.copy_pb_scratch.resize(PB_CAP, 0);
        }
        let mut pb_len = 0usize;
        let mut batch_copies = 0usize;
        for &(dst_va, src_va, len) in copies {
            let mut off = 0usize;
            while off < len {
                if batch_copies == MAX_PER_SUB {
                    n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
                    pb_len = 0;
                    batch_copies = 0;
                }
                let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
                let pushed = push_c5b5_copy_cmd(
                    &mut n.copy_pb_scratch,
                    &mut pb_len,
                    dst_va + off as u64,
                    src_va + off as u64,
                    chunk as u32,
                );
                debug_assert!(pushed);
                batch_copies += 1;
                off += chunk;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut n.copy_pb_scratch, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);
        n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
        Ok(target)
    }

    /// Non-blocking check whether all submitted Copy Engine transfers have finished.
    #[inline]
    pub fn is_copy_idle(&mut self) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let seq = n.copy_ch.sem_seq;
                self.poll_copy_sem(seq)
            }
            ComputeBackend::Shared(s) => s.is_copy_idle(),
        }
    }

    /// Waits for all in-flight copy and compute work to drain cleanly.
    pub fn drain_idle(&mut self, timeout_ms: u64) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if let Some((target, _)) = n.model_fence.pending() {
                    n.compute_ch.wait_sem_at(
                        n.bar0,
                        n.model_fence.cpu_pa,
                        target,
                        timeout_ms,
                        "native_model_drain",
                    )?;
                }
                let c_seq = n.compute_ch.sem_seq;
                if c_seq != 0 {
                    n.compute_ch
                        .wait_sem(n.bar0, c_seq, timeout_ms, "native_compute_drain")?;
                }
                let d_seq = n.copy_ch.sem_seq;
                if d_seq != 0 {
                    n.copy_ch
                        .wait_sem(n.bar0, d_seq, timeout_ms, "native_copy_drain")?;
                }
                Ok(())
            }
            ComputeBackend::Shared(s) => s.drain_idle(timeout_ms),
        }
    }

    /// Flushes GPU L2/write pipelines to GDDR6 framebuffer memory for display scanout visibility.
    #[inline]
    pub fn fb_flush(&self) {
        if let ComputeBackend::Native(n) = &self.backend {
            fb_flush(n.bar0);
        }
    }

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

    /// Executes a single-command 2D-pitch hardware DMA copy via `TURING_DMA_COPY_A (0xC5B5)`
    /// with zero heap allocation on the UI present path.
    pub fn dma_copy_2d_sync(
        &mut self,
        dst_va: u64,
        dst_pitch: u32,
        src_va: u64,
        src_pitch: u32,
        line_bytes: u32,
        line_count: u32,
    ) -> Result<(), String> {
        if line_bytes == 0 || line_count == 0 {
            return Ok(());
        }
        if line_count == 1 || (dst_pitch == line_bytes && src_pitch == line_bytes) {
            return self.dma_copy_sync(
                dst_va,
                src_va,
                (line_bytes as usize).saturating_mul(line_count as usize),
            );
        }
        let n = self.native_mut()?;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        // Methods 0x0400..=0x041C are 8 contiguous dwords:
        // OFFSET_IN_UPPER/LOWER, OFFSET_OUT_UPPER/LOWER, PITCH_IN, PITCH_OUT, LINE_LENGTH_IN, LINE_COUNT.
        let pb = [
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src_va >> 32) as u32,
            src_va as u32,
            (dst_va >> 32) as u32,
            dst_va as u32,
            src_pitch,
            dst_pitch,
            line_bytes,
            line_count,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | (1 << 7) | (1 << 8) | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE,
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem_va >> 32) as u32,
            sem_va as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ];
        n.copy_ch.submit(n.bar0, &pb);
        n.copy_ch.wait_sem(n.bar0, target, 2000, "dma_copy_2d")
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    #[cold]
    pub fn dump_pte(&self, va: u64) -> String {
        let mut out = String::with_capacity(48);
        let Ok(n) = self.native() else {
            write_pte_diag_into(&mut out, va, PteDiagKind::Shared);
            return out;
        };
        let rd64 = |pa: u64| {
            let mut b = [0u8; 8];
            pramin_read(n.bar0, pa, &mut b);
            u64::from_le_bytes(b)
        };
        let i0 = (va >> 47) & 0x3;
        let i1 = (va >> 38) & 0x1FF;
        let i2 = (va >> 29) & 0x1FF;
        let i3 = (va >> 21) & 0xFF;
        let i4 = (va >> 12) & 0x1FF;
        let p0 = rd64(n.mmu.root.vram_paddr + i0 * 8);
        if ((p0 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL0(p0));
            return out;
        }
        let p1 = rd64(((p0 & !0xFFu64) << 4) + i1 * 8);
        if ((p1 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL1(p1));
            return out;
        }
        let p2 = rd64(((p1 & !0xFFu64) << 4) + i2 * 8);
        if ((p2 >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL2(p2));
            return out;
        }
        let d_lo = rd64(((p2 & !0xFFu64) << 4) + i3 * 16);
        let d_hi = rd64(((p2 & !0xFFu64) << 4) + i3 * 16 + 8);
        if (d_lo & 1) != 0 {
            write_pte_diag_into(&mut out, va, PteDiagKind::Leaf2M(d_lo));
            return out;
        }
        if ((d_hi >> 1) & 3) != 1 {
            write_pte_diag_into(&mut out, va, PteDiagKind::MissingL3(d_lo, d_hi));
            return out;
        }
        let pte = rd64(((d_hi & !0xFFu64) << 4) + i4 * 8);
        write_pte_diag_into(&mut out, va, PteDiagKind::Leaf4K(pte));
        out
    }

    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    fn dma_copy_bl_pitch_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        geom: BlCopyGeom,
        to_bl: bool,
    ) -> Result<(), String> {
        let BlCopyGeom {
            bl_row_stride_bytes,
            pitch_bytes,
            line_bytes,
            height,
        } = geom;
        const SET_DST_BLOCK_SIZE: u32 = 0x070C;
        const SET_DST_ORIGIN: u32 = 0x0720;
        const SET_SRC_BLOCK_SIZE: u32 = 0x0728;
        const SRC_ORIGIN_X: u32 = 0x0744;
        if line_bytes == 0 || height == 0 {
            return Ok(());
        }
        let n = self.native_mut()?;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        let (blk_mthd, pitch_in, pitch_out, layout_bit, tag) = if to_bl {
            (
                SET_DST_BLOCK_SIZE,
                pitch_bytes,
                bl_row_stride_bytes,
                1 << 7,
                "dma_copy_pitch_to_bl",
            )
        } else {
            (
                SET_SRC_BLOCK_SIZE,
                bl_row_stride_bytes,
                pitch_bytes,
                1 << 8,
                "dma_copy_bl_to_pitch",
            )
        };
        let mut pb = [0u32; 28];
        let mut pb_len = 0usize;
        let mut push_slice = |words: &[u32]| {
            pb[pb_len..pb_len + words.len()].copy_from_slice(words);
            pb_len += words.len();
        };
        push_slice(&[
            nvm_hdr(4, blk_mthd, 5),
            1 << 12, // ONE_GOB W/H/D | GOB_HEIGHT_FERMI_8
            bl_row_stride_bytes,
            height,
            1, // depth
            0, // layer
        ]);
        if to_bl {
            push_slice(&[nvm_hdr(4, SET_DST_ORIGIN, 1), 0]);
        } else {
            push_slice(&[nvm_hdr(4, SRC_ORIGIN_X, 2), 0, 0]);
        }
        push_slice(&[
            nvm_hdr(4, NVC5B5_OFFSET_IN_UPPER, 8),
            (src_va >> 32) as u32,
            src_va as u32,
            (dst_va >> 32) as u32,
            dst_va as u32,
            pitch_in,
            pitch_out,
            line_bytes,
            height,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            2 | (1 << 2) | layout_bit | NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE,
            nvm_hdr(4, NVC5B5_SET_SEMAPHORE_A, 3),
            (sem_va >> 32) as u32,
            sem_va as u32,
            target,
            nvm_hdr(4, NVC5B5_LAUNCH_DMA, 1),
            (1 << 2) | (1 << 3),
        ]);
        n.copy_ch.submit(n.bar0, &pb[..pb_len]);
        n.copy_ch.wait_sem(n.bar0, target, 2000, tag)
    }

    /// Detiles a Turing `1x1x1` GOB (`GOB_HEIGHT_FERMI_8`) block-linear 2D VRAM surface into a
    /// pitch-linear VRAM buffer via `TURING_DMA_COPY_A` (`0xC5B5`). Width and line lengths are bytes.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn dma_copy_bl_to_pitch_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        src_row_stride_bytes: u32,
        dst_pitch_bytes: u32,
        line_bytes: u32,
        height: u32,
    ) -> Result<(), String> {
        self.dma_copy_bl_pitch_sync(
            dst_va,
            src_va,
            BlCopyGeom {
                bl_row_stride_bytes: src_row_stride_bytes,
                pitch_bytes: dst_pitch_bytes,
                line_bytes,
                height,
            },
            false,
        )
    }

    /// Tiles a pitch-linear 2D VRAM buffer into a Turing `1x1x1` GOB block-linear VRAM surface
    /// via `TURING_DMA_COPY_A` (`0xC5B5`). Width and line lengths are bytes.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn dma_copy_pitch_to_bl_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        dst_row_stride_bytes: u32,
        src_pitch_bytes: u32,
        line_bytes: u32,
        height: u32,
    ) -> Result<(), String> {
        self.dma_copy_bl_pitch_sync(
            dst_va,
            src_va,
            BlCopyGeom {
                bl_row_stride_bytes: dst_row_stride_bytes,
                pitch_bytes: src_pitch_bytes,
                line_bytes,
                height,
            },
            true,
        )
    }

    /// Non-blocking poll of an async copy-engine semaphore target.
    #[inline]
    pub fn poll_copy_sem(&mut self, target: u32) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                cur.wrapping_sub(target) < 0x8000_0000
            }
            ComputeBackend::Shared(s) => s.poll_copy_sem(target),
        }
    }

    /// Non-blocking single poll of an async copy-engine semaphore against `deadline`.
    pub fn poll_copy_sem_with_deadline(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                if cur.wrapping_sub(target) < 0x8000_0000 {
                    return Ok(true);
                }
                if crate::cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                n.copy_ch.wait_sem(n.bar0, target, 0, label)?;
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.poll_copy_sem_with_deadline(target, deadline, label),
        }
    }

    /// Blocks until the given async copy-engine semaphore target has completed.
    pub fn wait_copy_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.copy_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_copy_sem(target, timeout_ms, label),
        }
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
