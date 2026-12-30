use cranos_runtime::kernel_io_drivers_hotpath::HdaVisitedSet;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::HdaWidgetPath;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::hda_dac_volume_gain_step;

use super::super::regs::{FMT_48KHZ_16BIT_STEREO, STREAM_TAG};
use super::controller::HdaController;

impl HdaController {
    pub(in super::super) fn find_dac_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<HdaWidgetPath> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let wcaps = self.param(nid, 0x09);
        let wtype = (wcaps >> 20) & 0xF;
        if wtype == 0x0 && depth > 0 {
            return Some(HdaWidgetPath::empty());
        }
        let conns = self.conn_list(nid);
        let mut child_types = [0xFFu8; 32];
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.param(child, 0x09);
            let c_type = ((c_wcaps >> 20) & 0xF) as u8;
            if idx < child_types.len() {
                child_types[idx] = c_type;
            }
            if c_type == 0x0 {
                // Direct Audio Output DAC (prefer analog over digital if possible)
                if (c_wcaps & (1 << 9)) == 0 {
                    return Some(HdaWidgetPath::single(child, idx as u8));
                }
            }
        }
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_type = if idx < child_types.len() && child_types[idx] != 0xFF {
                child_types[idx]
            } else {
                ((self.param(child, 0x09) >> 20) & 0xF) as u8
            };
            // Recurse through Audio Mixers (0x2) and Audio Selectors (0x3)
            if matches!(c_type, 0x2 | 0x3)
                && let Some(mut sub) = self.find_dac_path(child, depth + 1, visited)
                && sub.push_front(child, idx as u8)
            {
                return Some(sub);
            }
        }
        None
    }

    pub(in super::super) fn configure_output_path(
        &mut self,
        pin_nid: u8,
        pincap: u32,
        path: &[(u8, u8)],
    ) -> Option<(u8, u32)> {
        // Power pin to D0
        self.set(pin_nid, 0x70500);
        if let Some(&(_, first_idx)) = path.first() {
            let pin_conns = self.conn_list(pin_nid);
            if pin_conns.len() > 1 {
                self.set(pin_nid, 0x70100 | (first_idx as u32));
            }
        }
        // Enable Pin Widget OUT (+ HP amp if supported) and EAPD (critical for laptop speaker amps!)
        let mut pin_ctl = 0x40u32; // OUT_EN
        if (pincap & 0x08) != 0 {
            pin_ctl |= 0x80; // HP_EN
        }
        self.set(pin_nid, 0x70700 | pin_ctl);
        if (pincap & (1 << 16)) != 0 {
            self.set(pin_nid, 0x70C02); // EAPD enable
        }
        // Unmute pin output amplifier
        self.set(pin_nid, 0x3B000);

        let mut dac_info = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                // Select connection on selector & unmute input amp on mixer/selector
                if wtype == 0x3 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                self.set(nid, 0x37000 | ((next_idx as u32) << 8));
                // Also unmute output amp if mixer/selector has one
                self.set(nid, 0x3B000);
            }
            if wtype == 0x0 {
                // Configure Audio Output DAC: Stream 1, Channel 0, 48 kHz 16-bit stereo
                // Set the format first. QEMU ends the clock of a converter that
                // receives a format while its stream runs.
                self.set(nid, 0x20000 | (FMT_48KHZ_16BIT_STEREO as u32));
                self.set(nid, 0x70600 | (STREAM_TAG << 4));
                // Set DAC hardware amp to 0 dB / max clean step; software mixer scales live volume
                // and `set_hw_volume` tracks user Master Volume + Mute on hardware DAC amps.
                let amp_cap = self.param(nid, 0x12);
                let nsteps = (amp_cap >> 8) & 0x7F;
                let init_vol = crate::audio::config().volume_pct as u32;
                let gain = hda_dac_volume_gain_step(nsteps, init_vol);
                self.set(nid, 0x3B000 | gain);
                dac_info = Some((nid, nsteps));
            }
        }
        dac_info
    }
}
