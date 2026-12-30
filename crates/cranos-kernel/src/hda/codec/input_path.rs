use cranos_runtime::kernel_io_drivers_hotpath::HdaVisitedSet;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::HdaWidgetPath;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::hda_amp_gain_step_from_cap;

use crate::mem;

use super::super::regs::{
    FMT_48KHZ_16BIT_MONO, FMT_48KHZ_16BIT_STEREO, MIC_BUF_BYTES, MIC_STREAM_TAG,
};
use super::controller::HdaController;

impl HdaController {
    fn find_input_pin_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<(u8, HdaWidgetPath)> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let conns = self.conn_list(nid);
        let mut best: Option<(u8, HdaWidgetPath)> = None;
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.param(child, 0x09);
            let c_type = (c_wcaps >> 20) & 0xF;
            let candidate = if c_type == 0x4 {
                let pincap = self.param(child, 0x0C);
                if (pincap & (1 << 5)) == 0 {
                    None
                } else {
                    let cfg = self.verb(child, 0xF1C00).unwrap_or(0);
                    let port_conn = (cfg >> 30) & 0x3;
                    let def_dev = (cfg >> 20) & 0xF;
                    if port_conn == 1 {
                        None
                    } else {
                        let prio = match (def_dev, port_conn) {
                            (0xA, 2) => Some(0u8), // Integrated/fixed mic
                            (0xA, _) => Some(1u8), // Mic-in jack
                            (0x8, _) => Some(2u8), // Line-in (QEMU hda-duplex)
                            (0x9, _) => Some(3u8), // Aux-in
                            _ => None,
                        };
                        prio.map(|p| (p, HdaWidgetPath::single(child, idx as u8)))
                    }
                }
            } else if matches!(c_type, 0x2 | 0x3) {
                self.find_input_pin_path(child, depth + 1, visited)
                    .and_then(|(p, mut sub)| sub.push_front(child, idx as u8).then_some((p, sub)))
            } else {
                None
            };
            if let Some((prio, path)) = candidate
                && best.as_ref().is_none_or(|(bp, _)| prio < *bp)
            {
                best = Some((prio, path));
            }
        }
        visited.remove(nid);
        best
    }

    fn amp_gain_step(
        &mut self,
        afg_nid: u8,
        nid: u8,
        wcaps: u32,
        is_input: bool,
        prefer_mid: bool,
    ) -> u32 {
        let present = if is_input {
            (wcaps & (1 << 1)) != 0
        } else {
            (wcaps & (1 << 2)) != 0
        };
        if !present {
            return 0;
        }
        let param = if is_input { 0x0D } else { 0x12 };
        let cap_nid = if (wcaps & (1 << 7)) != 0 {
            nid
        } else {
            afg_nid
        };
        let amp_cap = self.param(cap_nid, param);
        hda_amp_gain_step_from_cap(amp_cap, prefer_mid)
    }

    fn configure_input_path(
        &mut self,
        afg_nid: u8,
        adc_nid: u8,
        path: &[(u8, u8)],
    ) -> Option<(u8, u8, u16)> {
        let &(_, first_idx) = path.first()?;
        self.set(adc_nid, 0x70500); // Power ADC to D0
        let adc_wcaps = self.param(adc_nid, 0x09);
        let stereo = (adc_wcaps & 1) != 0;
        let channels = if stereo { 2u8 } else { 1u8 };
        let fmt = if stereo {
            FMT_48KHZ_16BIT_STEREO
        } else {
            FMT_48KHZ_16BIT_MONO
        };
        if self.conn_list(adc_nid).len() > 1 {
            self.set(adc_nid, 0x70100 | (first_idx as u32));
        }
        if (adc_wcaps & (1 << 1)) != 0 {
            let gain = self.amp_gain_step(afg_nid, adc_nid, adc_wcaps, true, true);
            self.set(adc_nid, 0x37000 | ((first_idx as u32) << 8) | gain);
        }
        // Set format before stream tag while the input stream is stopped.
        self.set(adc_nid, 0x20000 | (fmt as u32));
        self.set(adc_nid, 0x70600 | (MIC_STREAM_TAG << 4));

        let mut pin_nid = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                if wtype == 0x3 && self.conn_list(nid).len() > 1 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | ((next_idx as u32) << 8) | gain);
                }
                if (wcaps & (1 << 2)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, false, false);
                    self.set(nid, 0x3B000 | gain);
                }
            } else {
                let pincap = self.param(nid, 0x0C);
                let cfg = self.verb(nid, 0xF1C00).unwrap_or(0);
                let def_dev = (cfg >> 20) & 0xF;
                let mut pin_ctl = 0x20u32; // IN_EN
                if def_dev == 0xA {
                    if (pincap & (1 << 12)) != 0 {
                        pin_ctl |= 0x04; // 80% VREF bias
                    } else if (pincap & (1 << 10)) != 0 {
                        pin_ctl |= 0x01; // 50% VREF bias
                    } else if (pincap & (1 << 13)) != 0 {
                        pin_ctl |= 0x05; // 100% VREF bias
                    }
                }
                self.set(nid, 0x70700 | pin_ctl);
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | gain);
                }
                pin_nid = Some(nid);
            }
        }
        pin_nid.map(|pin| (pin, channels, fmt))
    }

    pub(in super::super) fn init_mic_path(&mut self, afg_nid: u8, w_start: u8, w_count: u8) {
        if self.sd_in_base.is_none() {
            return;
        }
        let mut best: Option<(u8, u8, HdaWidgetPath)> = None;
        for nid in w_start..w_start.saturating_add(w_count) {
            let wcaps = self.param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if wtype != 0x1 || (wcaps & (1 << 9)) != 0 {
                continue; // Not an analog Audio Input (ADC)
            }
            let mut visited = HdaVisitedSet::new();
            if let Some((prio, path)) = self.find_input_pin_path(nid, 0, &mut visited)
                && best.as_ref().is_none_or(|(bp, _, _)| prio < *bp)
            {
                best = Some((prio, nid, path));
            }
        }
        let Some((_, adc_nid, path)) = best else {
            return;
        };
        let (Some(bdl_phys), Some(pcm_phys)) = (
            mem::alloc_dma_zeroed(4096, 4096),
            mem::alloc_dma_zeroed(MIC_BUF_BYTES, 4096),
        ) else {
            return;
        };
        if let Some((pin_nid, channels, fmt)) =
            self.configure_input_path(afg_nid, adc_nid, path.as_slice())
        {
            self.mic_bdl_phys = bdl_phys;
            self.mic_pcm_phys = pcm_phys;
            self.mic_channels = channels;
            self.mic_fmt = fmt;
            self.adc_nids.push(adc_nid);
            self.mic_pin_nids.push(pin_nid);
        }
    }
}
