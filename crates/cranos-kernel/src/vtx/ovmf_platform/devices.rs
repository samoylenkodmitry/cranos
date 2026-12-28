use crate::mem;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_e1000::{VIRTUAL_E1000_GSI, VIRTUAL_E1000_IO_SIZE, VirtualE1000};
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::{NvmeIrqUpdate, VirtualPciBus};
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_ept::{EptMemoryType, EptPageSize, EptPermissions, EptSpan};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_OVMF_DEBUGCON_PORT, VtxLegacyPcPorts, VtxShadowMtrrs, VtxUefiBootDisk,
};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_SIZE, BochsVbe, FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT,
    FW_CFG_SEL_PORT, FwCfg, Ps2Controller, RtcUtc, VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT,
    VirtualCmos, VirtualHpet,
};

use super::super::vcpu::VtxVcpu;

use super::uefi_vcpu::VtxVcpuNvmeMem;

// ============================================================================
// Intel VT-x Phase 17: Real `OVMF.4m.fd` UEFI Firmware Boot + Virtual PCIe
// xHCI HID Tablet (`00:04.0`) + Virtual PCIe E1000 NIC (`00:05.0`) + PE32+
// `\EFI\BOOT\BOOTX64.EFI` + `CRNVTXW1` Sub-Millisecond CoW Fork
// ============================================================================

pub(in crate::vtx) const VTX_OVMF_RAM_CHUNKS: usize = 128; // 256 MiB RAM (128 x 2 MiB EPT hugepages)
pub(super) const VTX_OVMF_RAM_BYTES: usize = VTX_OVMF_RAM_CHUNKS * (PAGE_2M as usize);
pub(in crate::vtx) const VTX_OVMF_FB_CHUNKS: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize; // 8 x 2 MiB = 16 MiB
pub(in crate::vtx) const VTX_OVMF_MAX_EXITS: u32 = 2_000_000;
pub(in crate::vtx) const VTX_OVMF_WALL_TIMEOUT_NS: u64 = 25_000_000_000;

pub(super) enum PlatformLoopStop {
    Checkpoint {
        exits: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        nvme_readback: u64,
    },
}

pub(super) struct RealOvmfOutcome {
    pub(super) present: bool,
    pub(super) bootx64_executed: bool,
    pub(super) fw_bytes: usize,
    pub(super) exits: u32,
    pub(super) boot_us: u64,
    pub(super) nvme_reads: u64,
    pub(super) vbe_enabled: bool,
    pub(super) vbe_width: u16,
    pub(super) vbe_height: u16,
    pub(super) efi_revision: u32,
    pub(super) efi_signature_ok: bool,
    pub(super) debugcon_marker_seen: bool,
    pub(super) debugcon_tail: String,
    pub(super) arena_bytes_after: usize,
    pub(super) error: Option<String>,
}

impl RealOvmfOutcome {
    pub(super) fn absent() -> Self {
        Self {
            present: false,
            bootx64_executed: false,
            fw_bytes: 0,
            exits: 0,
            boot_us: 0,
            nvme_reads: 0,
            vbe_enabled: false,
            vbe_width: 0,
            vbe_height: 0,
            efi_revision: 0,
            efi_signature_ok: false,
            debugcon_marker_seen: false,
            debugcon_tail: String::new(),
            arena_bytes_after: mem::vm_arena_used_bytes(),
            error: None,
        }
    }
}

pub(in crate::vtx) struct VtxOvmfDevices {
    pub(in crate::vtx) pci: VirtualPciBus,
    pub(in crate::vtx) vbe: BochsVbe,
    pub(in crate::vtx) nvme: VirtualNvme,
    pub(in crate::vtx) disk: VtxUefiBootDisk,
    pub(in crate::vtx) xhci: VirtualXhci,
    pub(in crate::vtx) e1000: VirtualE1000,
    pub(in crate::vtx) ioapic: VirtualIoapic,
    pub(in crate::vtx) hpet: VirtualHpet,
    pub(in crate::vtx) acpi_pm: AcpiPm,
    pub(in crate::vtx) cmos: VirtualCmos,
    pub(in crate::vtx) fw_cfg: FwCfg,
    pub(in crate::vtx) lapic: VirtualLapic,
    pub(in crate::vtx) irr: [u64; 4],
    pub(in crate::vtx) apic_base: u64,
    pub(in crate::vtx) mtrrs: VtxShadowMtrrs,
    pub(in crate::vtx) legacy: VtxLegacyPcPorts,
    pub(in crate::vtx) ps2: Ps2Controller,
    pub(in crate::vtx) uart_ier: u8,
    pub(in crate::vtx) uart_lcr: u8,
    pub(in crate::vtx) uart_mcr: u8,
    pub(in crate::vtx) uart_scr: u8,
    pub(in crate::vtx) debug_log: Vec<u8>,
    pub(in crate::vtx) bochs_fb_gpa: u64,
    pub(in crate::vtx) fb_frames: Vec<u64>,
    pub(in crate::vtx) utc: RtcUtc,
}

impl VtxOvmfDevices {
    #[inline]
    pub(in crate::vtx) fn set_irr(&mut self, vec: u8) {
        self.irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
    }

    pub(in crate::vtx) fn apply_pci_irq_update(&mut self, gsi: u8, upd: NvmeIrqUpdate) {
        if let Some(deliv) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            self.set_irr(deliv.vector);
        }
        if let Some(msi) = upd.msi {
            self.set_irr(msi.vector);
        }
    }

    pub(in crate::vtx) fn apply_e1000_irq(&mut self) {
        let level = self.pci.recompute_e1000_irq(self.e1000.irq_asserted());
        if let Some(deliv) = self.ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
            self.set_irr(deliv.vector);
        }
    }

    pub(in crate::vtx) fn sync_pci_device_bars(&mut self, vcpu: &mut VtxVcpu) {
        let new_fb = self.pci.bochs_fb_bar();
        let ecam_hit = self
            .pci
            .pciexbar()
            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
        if !ecam_hit
            && new_fb != self.bochs_fb_gpa
            && new_fb != 0
            && new_fb.is_multiple_of(PAGE_2M)
            && self.fb_frames.len() == VTX_OVMF_FB_CHUNKS
        {
            let mut ok = true;
            for idx in 0..VTX_OVMF_FB_CHUNKS {
                let old_gpa = self.bochs_fb_gpa + (idx as u64) * PAGE_2M;
                let _ = vcpu.ept.unmap_2m(old_gpa);
            }
            for (idx, &hpa) in self.fb_frames.iter().enumerate() {
                if vcpu
                    .ept
                    .map_span(EptSpan {
                        guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                        host_hpa: hpa,
                        page_size: EptPageSize::Page2M,
                        page_count: 1,
                        memory_type: EptMemoryType::WriteBack,
                        permissions: EptPermissions::RWX,
                        ignore_pat: false,
                    })
                    .is_err()
                {
                    ok = false;
                }
            }
            if ok {
                self.bochs_fb_gpa = new_fb;
                let _ = vcpu.invalidate_ept();
            }
        }
        let bm = self.pci.e1000_bus_master();
        let mut mem_bridge = VtxVcpuNvmeMem {
            vcpu,
            allow_cow: false,
        };
        self.e1000.set_bus_master(bm, &mut mem_bridge, |_| {});
        self.apply_e1000_irq();
    }

    pub(in crate::vtx) fn push_debug_byte(&mut self, b: u8) {
        if self.debug_log.len() >= 16_384 {
            let drain = self.debug_log.len() - 8_192;
            self.debug_log.drain(..drain);
        }
        self.debug_log.push(b);
    }

    pub(in crate::vtx) fn pio_read(&mut self, port: u16, width: u8, now_ns: u64) -> u32 {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let off = port - e1000_io;
            let shift = ((off & 3) * 8) as u32;
            let v = self.e1000.io_read32(off) >> shift;
            self.apply_e1000_irq();
            return v;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => 0,
            0x03F9 => u32::from(self.uart_ier),
            0x03FA => 0x01, // no interrupt pending
            0x03FB => u32::from(self.uart_lcr),
            0x03FC => u32::from(self.uart_mcr),
            0x03FD => 0x60, // THRE | TEMT
            0x03FE => 0xB0, // DCD | DSR | CTS
            0x03FF => u32::from(self.uart_scr),
            p if p == VTX_OVMF_DEBUGCON_PORT => 0xE9,
            0x0060 => u32::from(self.ps2.read_data()),
            0x0064 => u32::from(self.ps2.read_status()),
            0x0071 => u32::from(self.cmos.answer(Some(self.utc))),
            0x0CF8 => self.pci.read_cf8(),
            0x0CFC..=0x0CFF => self.pci.read_cfc(port - 0x0CFC, width),
            p if p == VBE_DISPI_DATA_PORT => u32::from(self.vbe.read_data()),
            p if p == FW_CFG_DATA_PORT => u32::from(self.fw_cfg.read_data_byte()),
            p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.read_dma_sig(port)
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.read_offset(p - pm, now_ns)
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => u32::from(self.legacy.read_port(port, now_ns)),
            p if p == ACPI_RESET_PORT => u32::from(self.legacy.read_port(p, now_ns)),
            _ => 0xFFFF_FFFF,
        }
    }

    pub(in crate::vtx) fn pio_write(&mut self, port: u16, width: u8, val: u32, vcpu: &mut VtxVcpu) {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let mut mem_bridge = VtxVcpuNvmeMem {
                vcpu,
                allow_cow: false,
            };
            self.e1000
                .io_write32(port - e1000_io, val, &mut mem_bridge, |_| {});
            self.apply_e1000_irq();
            return;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.push_debug_byte(val as u8);
                }
            }
            0x03F9 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.uart_ier = val as u8;
                }
            }
            0x03FB => self.uart_lcr = val as u8,
            0x03FC => self.uart_mcr = val as u8,
            0x03FF => self.uart_scr = val as u8,
            p if p == VTX_OVMF_DEBUGCON_PORT => self.push_debug_byte(val as u8),
            0x0060 => {
                self.ps2.write_data(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0064 => {
                self.ps2.write_cmd(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0070 => self.cmos.write_index(val as u8),
            0x0071 => self.cmos.write_data(val as u8),
            0x0CF8 => self.pci.write_cf8(val),
            0x0CFC..=0x0CFF => {
                self.pci.write_cfc(port - 0x0CFC, width, val);
                self.sync_pci_device_bars(vcpu);
            }
            p if p == VBE_DISPI_INDEX_PORT => self.vbe.write_index(val as u16),
            p if p == VBE_DISPI_DATA_PORT => self.vbe.write_data(val as u16),
            p if p == FW_CFG_SEL_PORT => self.fw_cfg.write_selector(val as u16),
            p if p == FW_CFG_DMA_HI_PORT => self.fw_cfg.write_dma_hi(val),
            p if p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.execute_dma(
                    val,
                    |gpa, dst| vcpu.read_guest_gpa_slice(gpa, dst),
                    |gpa, src| vcpu.write_guest_gpa_slice(gpa, src),
                );
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.write_offset(p - pm, val);
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => self.legacy.write_port(port, val as u8),
            p if p == ACPI_RESET_PORT => self.legacy.write_port(p, val as u8),
            _ => {}
        }
    }
}

pub(in crate::vtx) fn read_ovmf_firmware_from_esp() -> Option<Vec<u8>> {
    crate::fat32::read_file("/esp/EFI/cranos/OVMF.fd", 8 << 20)
        .or_else(|_| crate::fat32::read_file("/EFI/cranos/OVMF.fd", 8 << 20))
        .ok()
        .filter(|b| b.len() >= 0x20000 && b.len().is_multiple_of(4096))
}
