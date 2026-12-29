use alloc::string::String;

use cranos_runtime::nvgpu_host_hotpath::{PteDiagKind, write_pte_diag_into};

use super::super::mmu::{
    NVC5B5_LAUNCH_DMA, NVC5B5_LAUNCH_DMA_MULTI_LINE_ENABLE, NVC5B5_OFFSET_IN_UPPER,
    NVC5B5_SET_SEMAPHORE_A, nvm_hdr,
};
use super::super::state::ComputeState;
use crate::nvgpu::pramin_read;

#[derive(Clone, Copy)]
struct BlCopyGeom {
    bl_row_stride_bytes: u32,
    pitch_bytes: u32,
    line_bytes: u32,
    height: u32,
}

impl ComputeState {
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
}
