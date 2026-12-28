use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::time_zone::Zone;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_SIZE, BochsVbe, FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT,
    FW_CFG_SEL_PORT, FwCfg, RtcUtc, VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT, VirtualCmos,
};

use super::super::api::*;
use super::super::disks::*;
use super::super::platform::*;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::Uart16550;

pub(super) fn clock_zone(role: Role) -> Zone {
    if role == Role::Desktop {
        crate::local_time::zone()
    } else {
        Zone::UTC
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uefi_io_read(
    port: u16,
    width: u8,
    now_ns: u64,
    clock_zone: Zone,
    uart: &mut Uart16550,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &AcpiPm,
    legacy: &mut LegacyPcState,
) -> u32 {
    match port {
        0x03F8..=0x03FF => uart.read_port(port) as u32,
        0x0402 => 0xE9, // QEMU/OVMF debugcon presence probe!
        0x0071 => u32::from(cmos.answer(
            crate::local_time::unix_now().map(|unix| RtcUtc::from_local(unix, clock_zone)),
        )),
        0x0CF8 => pci.read_cf8(),
        0x0CFC..=0x0CFF => pci.read_cfc(port - 0x0CFC, width),
        p if p == VBE_DISPI_DATA_PORT => u32::from(vbe.read_data()),
        p if p == FW_CFG_DATA_PORT => u32::from(fw_cfg.read_data_byte()),
        p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => fw_cfg.read_dma_sig(port),
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.read_offset(port - pci.pmbase(), now_ns)
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => u32::from(legacy.read_port(port, now_ns)),
        p if p == ACPI_RESET_PORT => u32::from(legacy.read_port(p, now_ns)),
        _ => 0xFFFF_FFFF,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uefi_io_write(
    port: u16,
    width: u8,
    val: u32,
    uart: &mut Uart16550,
    serial_out: &mut Vec<u8>,
    debug_out: &mut Vec<u8>,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &mut AcpiPm,
    legacy: &mut LegacyPcState,
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    bochs_fb_gpa: &mut u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> bool {
    let mut fb_remapped = false;
    match port {
        0x03F8..=0x03FF => uart.write_port(port, val as u8, serial_out),
        0x0402 => push_capped_log(debug_out, val as u8),
        0x0070 => cmos.write_index(val as u8),
        0x0071 => cmos.write_data(val as u8),
        0x0CF8 => pci.write_cf8(val),
        0x0CFC..=0x0CFF => {
            pci.write_cfc(port - 0x0CFC, width, val);
            let new_fb = pci.bochs_fb_bar();
            let ecam_hit = pci
                .pciexbar()
                .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
            if !ecam_hit
                && new_fb != *bochs_fb_gpa
                && new_fb != 0
                && new_fb.is_multiple_of(PAGE_2M)
                && remap_bochs_fb(npt, *bochs_fb_gpa, new_fb, fb_frames).is_ok()
            {
                *bochs_fb_gpa = new_fb;
                fb_remapped = true;
            }
        }
        p if p == VBE_DISPI_INDEX_PORT => vbe.write_index(val as u16),
        p if p == VBE_DISPI_DATA_PORT => vbe.write_data(val as u16),
        p if p == FW_CFG_SEL_PORT => fw_cfg.write_selector(val as u16),
        p if p == FW_CFG_DMA_HI_PORT => fw_cfg.write_dma_hi(val),
        p if p == FW_CFG_DMA_LO_PORT => {
            let npt_cell = core::cell::RefCell::new(npt);
            fw_cfg.execute_dma(
                val,
                |gpa, dst| {
                    let _ =
                        npt_cell
                            .borrow_mut()
                            .ensure_ram_range_mapped_with(gpa, dst.len(), || {
                                mem::alloc_sparse_guest_frame(vm_id)
                            });
                    unsafe { guest_mem.read_bytes(gpa, dst) }
                },
                |gpa, src| write_guest(&mut npt_cell.borrow_mut(), guest_mem, vm_id, gpa, src),
            );
        }
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.write_offset(port - pci.pmbase(), val);
            UEFI_ACPI_POWER_BUTTON_READY.store(acpi_pm.power_button_enabled(), Ordering::Release);
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => legacy.write_port(port, val as u8),
        p if p == ACPI_RESET_PORT => legacy.write_port(p, val as u8),
        _ => {}
    }
    fb_remapped
}
