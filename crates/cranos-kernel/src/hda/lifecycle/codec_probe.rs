use cranos_runtime::kernel_io_drivers_hotpath::HdaVisitedSet;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::HdaPinCandidates;

use crate::cpu;
use crate::kprintln;

use super::super::codec::HdaController;

pub(super) fn probe_codec(mut ctrl: HdaController) -> Option<HdaController> {
    let cad = ctrl.codec_addr;
    let (bus, dev, func) = ctrl.pci_loc;

    let vendor_id = match ctrl.verb(0, 0xF0000) {
        Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
        corb_res => {
            // Try Immediate Command transport fallback
            ctrl.use_immediate = true;
            match ctrl.verb(0, 0xF0000) {
                Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
                imm_res => {
                    kprintln!(
                        "[hda] cad={} vendor probe failed corb={:?} imm={:?}",
                        cad,
                        corb_res,
                        imm_res
                    );
                    return None;
                }
            }
        }
    };
    ctrl.codec_vendor = vendor_id;

    // Discover Audio Function Group (AFG, type 0x01)
    let root_nodes = ctrl.get_param(0, 0x04);
    let start_fg = ((root_nodes >> 16) & 0xFF) as u8;
    let count_fg = (root_nodes & 0xFF) as u8;
    let mut afg_nid = None;
    for fg in start_fg..start_fg.saturating_add(count_fg) {
        let fg_type = ctrl.get_param(fg, 0x05) & 0xFF;
        if fg_type == 0x01 {
            afg_nid = Some(fg);
            break;
        }
    }
    let Some(afg) = afg_nid else {
        kprintln!(
            "[hda] cad={} vendor={:#x} no AFG (root_nodes={:#x})",
            cad,
            vendor_id,
            root_nodes
        );
        return None;
    };

    // Power AFG to D0 without resetting vendor BIOS pin configs
    ctrl.set(afg, 0x70500);
    cpu::busy_wait_us(1_000);

    // Scan AFG widgets for connected output pins (Speaker=1, LineOut=0, HPOut=2)
    let sub = ctrl.get_param(afg, 0x04);
    let w_start = ((sub >> 16) & 0xFF) as u8;
    let w_count = (sub & 0xFF) as u8;
    let mut candidate_pins = HdaPinCandidates::new();
    for nid in w_start..w_start.saturating_add(w_count) {
        let wcaps = ctrl.get_param(nid, 0x09);
        let wtype = (wcaps >> 20) & 0xF;
        if wtype != 0x4 {
            continue;
        }
        let pincap = ctrl.get_param(nid, 0x0C);
        if (pincap & (1 << 4)) == 0 {
            continue; // Not output capable
        }
        let cfg = ctrl.verb(nid, 0xF1C00).unwrap_or(0);
        let port_conn = (cfg >> 30) & 0x3;
        let def_dev = (cfg >> 20) & 0xF;
        if port_conn == 1 {
            continue; // No physical connection
        }
        let prio = match def_dev {
            0x1 => 0u8, // Speaker (top priority)
            0x0 => 1u8, // Line Out (QEMU hda-duplex)
            0x2 => 2u8, // Headphone Out
            _ => continue,
        };
        candidate_pins.push(prio, nid, pincap);
    }
    candidate_pins.sort_by_priority();

    for &(_, pin_nid, pincap) in candidate_pins.as_slice() {
        let mut visited = HdaVisitedSet::new();
        if let Some(path) = ctrl.find_dac_path(pin_nid, 0, &mut visited)
            && let Some((dac, nsteps)) =
                ctrl.configure_output_path(pin_nid, pincap, path.as_slice())
        {
            if !ctrl.pin_nids.contains(&pin_nid) {
                ctrl.pin_nids.push(pin_nid);
            }
            if !ctrl.dac_nids.contains(&dac) {
                ctrl.dac_nids.push(dac);
                ctrl.dac_amps.push((dac, nsteps));
            }
        }
    }

    if !ctrl.dac_nids.is_empty() {
        ctrl.init_mic_path(afg, w_start, w_count);
        let (dma_ok, lpib) = ctrl.verify_dma_silent();
        ctrl.dma_verified = dma_ok;
        kprintln!(
            "[hda] Ready {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} codec={:#010x} pins={:?} dacs={:?} mic_pins={:?} adcs={:?} mic_ch={} mode={} dma_ok={} lpib={}",
            bus,
            dev,
            func,
            ctrl.vendor,
            ctrl.device,
            ctrl.bar0,
            vendor_id,
            ctrl.pin_nids,
            ctrl.dac_nids,
            ctrl.mic_pin_nids,
            ctrl.adc_nids,
            ctrl.mic_channels,
            if ctrl.use_immediate { "IMM" } else { "CORB" },
            dma_ok,
            lpib
        );
        Some(ctrl)
    } else {
        kprintln!(
            "[hda] cad={} vendor={:#x} afg={} sub={:#x} found 0 DAC paths",
            cad,
            vendor_id,
            afg,
            sub
        );
        None
    }
}
