use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::gpu_vas::{GpuMemAperture, TuringPte};
use cranos_runtime::vram_layout::encode_turing_pte_run;

use crate::nvgpu::pramin_write;

use super::alloc::{GpuMmu, PtNode, PteFlags};
use super::consts::align_up;

impl GpuMmu {
    #[inline]
    pub(in super::super) fn write_u64_vram(bar0: u64, pa: u64, val: u64) {
        pramin_write(bar0, pa, &val.to_le_bytes());
    }

    #[inline]
    pub(in super::super) fn write_u128_vram(bar0: u64, pa: u64, lo: u64, hi: u64) {
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&lo.to_le_bytes());
        buf[8..].copy_from_slice(&hi.to_le_bytes());
        pramin_write(bar0, pa, &buf);
    }

    pub(in super::super) fn ensure_top3(&mut self, va: u64) -> Result<[u64; 3], String> {
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let bar0 = self.bar0;
        let r_pa = self.root.vram_paddr;

        if self.root.find_mut(i0).is_none() {
            let pa = self.alloc_pt_page()?;
            // NV_MMU_VER2_PDE: aperture=1 (VID_MEM), address = pa >> 4
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(bar0, r_pa + (i0 as u64) * 8, pde);
            self.root.children.push((i0, Box::new(PtNode::new(pa))));
        }
        let l1_pa = self.root.find_mut(i0).unwrap().vram_paddr;
        let need_l2 = self.root.find_mut(i0).unwrap().find_mut(i1).is_none();
        if need_l2 {
            let pa = self.alloc_pt_page()?;
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(bar0, l1_pa + (i1 as u64) * 8, pde);
            self.root
                .find_mut(i0)
                .unwrap()
                .children
                .push((i1, Box::new(PtNode::new(pa))));
        }
        let l2_pa = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .vram_paddr;
        let _ = i2;
        Ok([r_pa, l1_pa, l2_pa])
    }

    pub(in super::super) fn ensure_pd0(&mut self, va: u64) -> Result<u64, String> {
        let [_, _, l2_pa] = self.ensure_top3(va)?;
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let need_l3 = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .is_none();
        if need_l3 {
            let pa = self.alloc_pt_page()?;
            let pde = (pa >> 4) | (1u64 << 1);
            Self::write_u64_vram(self.bar0, l2_pa + (i2 as u64) * 8, pde);
            self.root
                .find_mut(i0)
                .unwrap()
                .find_mut(i1)
                .unwrap()
                .children
                .push((i2, Box::new(PtNode::new(pa))));
        }
        Ok(self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .vram_paddr)
    }

    pub(in super::super) fn ensure_spt(&mut self, va: u64) -> Result<u64, String> {
        let l3_pa = self.ensure_pd0(va)?;
        let i0 = ((va >> 47) & 0x3) as u16;
        let i1 = ((va >> 38) & 0x1FF) as u16;
        let i2 = ((va >> 29) & 0x1FF) as u16;
        let i3 = ((va >> 21) & 0xFF) as u16;
        let need_l4 = self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .find_mut(i3)
            .is_none();
        if need_l4 {
            let pa = self.alloc_pt_page()?;
            // DUAL_PDE small 4 KiB PT lives in upper 64 bits: aperture_small=1, addr=pa>>4.
            let hi = (pa >> 4) | (1u64 << 1);
            Self::write_u128_vram(self.bar0, l3_pa + (i3 as u64) * 16, 0, hi);
            self.root
                .find_mut(i0)
                .unwrap()
                .find_mut(i1)
                .unwrap()
                .find_mut(i2)
                .unwrap()
                .children
                .push((i3, Box::new(PtNode::new(pa))));
        }
        Ok(self
            .root
            .find_mut(i0)
            .unwrap()
            .find_mut(i1)
            .unwrap()
            .find_mut(i2)
            .unwrap()
            .find_mut(i3)
            .unwrap()
            .vram_paddr)
    }

    #[inline]
    pub(in super::super) fn make_pte_kind(
        paddr: u64,
        sysmem: bool,
        uncached: bool,
        priv_bit: bool,
        ro_bit: bool,
        kind: u8,
    ) -> u64 {
        // NV_MMU_VER2_PTE: valid=1, aper=0(VID)/2(SYS_COH), vol, priv(5), ro(6), kind(63:56).
        TuringPte {
            phys_addr: paddr & !0xFFFu64,
            aperture: if sysmem {
                GpuMemAperture::SysmemCoherent
            } else {
                GpuMemAperture::Vram
            },
            volatile: sysmem || uncached,
            privileged: priv_bit,
            read_only: ro_bit,
            atomic_disable: false,
            kind,
        }
        .encode()
        .expect("TuringPte encoding must succeed for 4 KiB-aligned GPU physical addresses")
    }

    pub(in super::super) fn map_range_kind(
        &mut self,
        va_start: u64,
        pa_start: u64,
        size: u64,
        flags: PteFlags,
        kind: u8,
    ) -> Result<(), String> {
        let len = align_up(size.max(1), 0x1000);
        let mut off = 0u64;
        const HUGE_2M: u64 = 2 << 20;
        while off < len {
            let va = va_start + off;
            let pa = pa_start + off;
            let rem = len - off;
            if rem >= HUGE_2M && (va & (HUGE_2M - 1)) == 0 && (pa & (HUGE_2M - 1)) == 0 {
                let l3_pa = self.ensure_pd0(va)?;
                let i3_start = ((va >> 21) & 0xFF) as usize;
                let max_run = (256 - i3_start).min((rem / HUGE_2M) as usize);
                let base_pte = Self::make_pte_kind(
                    pa,
                    flags.sysmem,
                    flags.uncached,
                    flags.priv_bit,
                    flags.ro_bit,
                    kind,
                );
                let batch_len =
                    encode_turing_pte_run(&mut self.pte_batch, base_pte, max_run, HUGE_2M, 16)
                        .ok_or_else(|| String::from("2 MiB Turing PTE batch overflow"))?;
                pramin_write(
                    self.bar0,
                    l3_pa + (i3_start as u64) * 16,
                    &self.pte_batch[..batch_len],
                );
                off += (max_run as u64) * HUGE_2M;
            } else {
                let spt_pa = self.ensure_spt(va)?;
                let i4_start = ((va >> 12) & 0x1FF) as usize;
                let max_run = (512 - i4_start).min((rem / 0x1000) as usize).max(1);
                let base_pte = Self::make_pte_kind(
                    pa,
                    flags.sysmem,
                    flags.uncached,
                    flags.priv_bit,
                    flags.ro_bit,
                    kind,
                );
                let batch_len =
                    encode_turing_pte_run(&mut self.pte_batch, base_pte, max_run, 0x1000, 8)
                        .ok_or_else(|| String::from("4 KiB Turing PTE batch overflow"))?;
                pramin_write(
                    self.bar0,
                    spt_pa + (i4_start as u64) * 8,
                    &self.pte_batch[..batch_len],
                );
                off += (max_run as u64) * 0x1000;
            }
        }
        Ok(())
    }

    pub(in super::super) fn map_range(
        &mut self,
        va_start: u64,
        pa_start: u64,
        size: u64,
        flags: PteFlags,
    ) -> Result<(), String> {
        self.map_range_kind(va_start, pa_start, size, flags, 0)
    }
}
