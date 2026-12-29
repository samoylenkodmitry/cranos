use super::super::*;

impl Ax200Hw {
    pub fn abort_scan_if_active(&mut self) {
        if !self.fw_scan_active {
            return;
        }
        let abort = [0u8; 4];
        let _ = self.send_cmd_sync(LONG_GROUP, CMD_SCAN_ABORT_UMAC, 0, &abort);
        let start = cpu::now_nanos();
        let limit = SCAN_ABORT_TIMEOUT_MS * 1_000_000;
        while self.fw_scan_active && cpu::now_nanos().saturating_sub(start) < limit {
            self.poll_hw_internal();
            cpu::busy_wait_us(200);
        }
        self.fw_scan_active = false;
    }

    pub fn start_scan(&mut self, channels: &[u8]) -> Result<(), String> {
        // Never overlap firmware UMAC scans; cleanly abort any stale/timed-out scan first.
        self.abort_scan_if_active();

        let mut cmd = unsafe { core::mem::zeroed::<ScanReqUmacV14>() };
        cmd.uid = 0;
        cmd.ooc_priority = SCAN_PRIORITY_EXT_6.to_le();

        let bgscan = self.associated;
        let gen_flags = UMAC_SCAN_GEN_V2_PASS_ALL
            | UMAC_SCAN_GEN_V2_NTFY_ITER_COMPLETE
            | UMAC_SCAN_GEN_V2_ADAPTIVE_DWELL
            | UMAC_SCAN_GEN_V2_FORCE_PASSIVE;
        cmd.general_params.flags = gen_flags.to_le();
        cmd.general_params.scan_start_mac_id = 0;
        cmd.general_params.active_dwell = [10, 10];
        cmd.general_params.passive_dwell = [120, 120];
        cmd.general_params.adwell_default_2g = 2;
        cmd.general_params.adwell_default_5g = 8;
        cmd.general_params.adwell_default_social_chn = 10;
        cmd.general_params.adwell_max_budget = if bgscan { 100u16 } else { 300u16 }.to_le();
        cmd.general_params.scan_priority = SCAN_PRIORITY_EXT_6.to_le();
        if bgscan {
            cmd.general_params.max_out_of_time = [120u32.to_le(), 120u32.to_le()];
            cmd.general_params.suspend_time = [120u32.to_le(), 120u32.to_le()];
        }

        cmd.periodic_params.schedule[0].interval = 0;
        cmd.periodic_params.schedule[0].iter_count = 1;

        self.fill_probe_req(&mut cmd.probe_params.preq);

        cmd.channel_params.flags = SCAN_CHANNEL_FLAG_ENABLE_CHAN_ORDER;
        cmd.channel_params.n_aps_override = [10, 2];
        let ext_chan = self.has_api(API_SCAN_EXT_CHAN_VER);
        let max_ch = (self.n_scan_channels as usize).min(67);
        let mut count = 0usize;
        for &ch in channels {
            if count >= max_ch {
                break;
            }
            let Some(freq) = channel_to_freq_mhz(ch) else {
                continue;
            };
            let band = if freq < 5000 { PHY_BAND_24 } else { PHY_BAND_5 };
            let entry = &mut cmd.channel_params.channel_config[count];
            // Passive scan dwell covers DFS channels (e.g., 5 GHz UNII-2e ch 100).
            entry.flags = 0;
            entry.channel_num = ch;
            if ext_chan {
                entry.band = band;
                entry.iter_count = 1;
                entry.iter_interval = 0;
            } else {
                entry.band = 1; // v1 layout puts iter_count in byte 5
                entry.iter_count = 0;
                entry.iter_interval = 0;
            }
            count += 1;
        }
        cmd.channel_params.count = count as u8;

        self.send_cmd_sync(LONG_GROUP, CMD_SCAN_REQ_UMAC, 0, as_bytes(&cmd))?;
        self.fw_scan_active = true;
        Ok(())
    }

    fn fill_probe_req(&self, preq: &mut ScanProbeReq) {
        if let Some(segs) = ax200_build_scan_probe_req_into(
            self.mac,
            self.has_capa(CAPA_DS_PARAM_SET_IE_SUPPORT),
            &mut preq.buf,
        ) {
            preq.mac_header = ScanProbeSegment {
                offset: 0,
                len: segs.mac_header_len.to_le(),
            };
            preq.band_data[0] = ScanProbeSegment {
                offset: segs.band_2g_off.to_le(),
                len: segs.band_2g_len.to_le(),
            };
            preq.band_data[1] = ScanProbeSegment {
                offset: segs.band_5g_off.to_le(),
                len: segs.band_5g_len.to_le(),
            };
            preq.common_data = ScanProbeSegment {
                offset: segs.common_off.to_le(),
                len: 0,
            };
        }
    }
}
