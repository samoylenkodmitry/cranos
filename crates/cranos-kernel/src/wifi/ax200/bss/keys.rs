use super::super::*;

impl Ax200Hw {
    fn uses_sec_key_cmd(&self) -> bool {
        let ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SEC_KEY);
        ver != 0 && ver != FW_CMD_VER_UNKNOWN
    }

    pub fn install_pairwise_key(&mut self, tk: [u8; 16]) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from(
                "AX200 install_pairwise_key without active STA",
            ));
        }
        // On Gen2 (22000 / AX200), firmware owns TX CCMP PN incrementing and IV insertion
        // starting from tx_seq=0 (verified against OpenBSD if_iwx.c iwx_tx / Linux iwlwifi).
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = 0;
            cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (PTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 0;
            cmd.key_flags = (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP).to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("PTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (PTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_ptk();
        Ok(())
    }

    pub fn install_group_key(
        &mut self,
        key_id: u8,
        gtk: [u8; 16],
        rsc: [u8; 6],
    ) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from("AX200 install_group_key without active STA"));
        }
        let kid = key_id & 3;
        let rx_seq_u64 = u64::from_le_bytes([rsc[0], rsc[1], rsc[2], rsc[3], rsc[4], rsc[5], 0, 0]);
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = (kid as u32).to_le();
            cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            cmd.rx_seq = rx_seq_u64.to_le();
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (GTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 1;
            let kid_bits = ((kid as u16) << STA_KEY_FLG_KEYID_POS) & STA_KEY_FLG_KEYID_MSK;
            cmd.key_flags =
                (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP | STA_KEY_MULTICAST | kid_bits).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("GTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (GTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_gtk(kid, rsc);
        Ok(())
    }

    pub fn clear_keys(&mut self) {
        if self.sta_active
            && (self.ccmp_replay.is_ptk_installed() || self.ccmp_replay.is_gtk_installed())
        {
            if self.uses_sec_key_cmd() {
                if self.ccmp_replay.is_ptk_installed() {
                    let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                    cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                    cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                    cmd.key_id = 0;
                    cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
                    let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                }
                for kid in 0u8..4 {
                    if self.ccmp_replay.is_gtk_key_id_installed(kid) {
                        let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                        cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                        cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                        cmd.key_id = (kid as u32).to_le();
                        cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
                        let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                    }
                }
            } else {
                for offset in [0u8, 1u8] {
                    let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
                    cmd.sta_id = AP_STA_ID;
                    cmd.key_offset = offset;
                    cmd.key_flags =
                        (STA_KEY_NOT_VALID | STA_KEY_FLG_NO_ENC | STA_KEY_FLG_WEP_KEY_MAP).to_le();
                    let _ = self.send_cmd_async(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd));
                }
            }
        }
        self.ccmp_replay.clear();
    }
}
