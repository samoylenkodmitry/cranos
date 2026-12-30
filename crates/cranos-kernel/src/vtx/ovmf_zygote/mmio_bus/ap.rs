use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioOp};
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;

use super::super::smp_mem::{FrameBackedGuestMem, OvmfSmpCoord, route_icr_action_smp};
use super::linear::LinearPaging;

pub(in crate::vtx::ovmf_zygote) struct ParallelOvmfApMmioBus<'a> {
    pub(in crate::vtx::ovmf_zygote) mem: FrameBackedGuestMem<'a>,
    pub(in crate::vtx::ovmf_zygote) lapic: &'a mut VirtualLapic,
    pub(in crate::vtx::ovmf_zygote) irr: &'a mut [u64; 4],
    pub(in crate::vtx::ovmf_zygote) coord: &'a OvmfSmpCoord,
    pub(in crate::vtx::ovmf_zygote) cr0: u64,
    pub(in crate::vtx::ovmf_zygote) cr3: u64,
    pub(in crate::vtx::ovmf_zygote) cr4: u64,
    pub(in crate::vtx::ovmf_zygote) efer: u64,
    pub(in crate::vtx::ovmf_zygote) now_tsc: u64,
}

impl ParallelOvmfApMmioBus<'_> {
    fn paging(&self) -> LinearPaging {
        LinearPaging {
            cr0: self.cr0,
            cr3: self.cr3,
            cr4: self.cr4,
            efer: self.efer,
        }
    }
}

impl UefiMmioBus for ParallelOvmfApMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        match op {
            UefiMmioOp::Read(addr, _) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    Some(u64::from(self.lapic.read32(
                        (addr - VTX_LAPIC_MMIO_BASE) as u32,
                        self.now_tsc,
                        self.irr,
                    )))
                } else {
                    Some(0xFFFF_FFFF)
                }
            }
            UefiMmioOp::Read64(_) => Some(0),
            UefiMmioOp::Write(addr, _, val) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let act =
                        self.lapic
                            .write32((addr - VTX_LAPIC_MMIO_BASE) as u32, val, self.now_tsc);
                    route_icr_action_smp(1, act, self.coord, self.lapic, self.irr);
                }
                Some(0)
            }
            UefiMmioOp::Write64(_, _) => Some(0),
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.paging().translate(&self.mem, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        self.paging().read_ram(&self.mem, gva, dst)
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        self.paging().can_write_ram(&self.mem, gva, len)
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        let paging = self.paging();
        paging.write_ram(&mut self.mem, gva, src)
    }
}
