use super::super::*;

impl Ax200Hw {
    fn send_cmd_inner(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
        wait_resp: bool,
    ) -> Result<&[u8], String> {
        let hdr_len = size_of::<CmdHeaderWide>();
        let total = hdr_len + payload.len();
        if total > TX_SLOT_SIZE {
            let mut msg = String::with_capacity(80);
            write_ax200_cmd_err_into(Ax200CmdErrKind::ExceedsSlot(total), group, opcode, &mut msg);
            return Err(msg);
        }

        // Firmware API >= 50 rejects group 0; route legacy commands via LONG_GROUP (1).
        let wire_group = if group == LEGACY_GROUP {
            LONG_GROUP
        } else {
            group
        };

        // Drain any pending completions before checking Q0 slot availability.
        if self.cmd_ring.queued() > 0 || self.cmd_ring.quarantined() > 0 {
            self.poll_hw_internal();
        }
        let idx = self
            .cmd_ring
            .alloc_slot(wire_group, opcode, wait_resp)
            .map_err(String::from)?;
        let slot_phys = self.txq[0].slot_phys(idx);
        {
            let buf = self.txq[0].slot_bytes_mut(idx);
            let hdr = CmdHeaderWide {
                opcode,
                group_id: wire_group,
                idx: idx as u8,
                qid: CMD_QUEUE_ID,
                length: (payload.len() as u16).to_le(),
                reserved: 0,
                version,
            };
            buf[..hdr_len].copy_from_slice(as_bytes(&hdr));
            buf[hdr_len..total].copy_from_slice(payload);
        }

        let desc = self.txq[0].desc_mut(idx);
        *desc = unsafe { core::mem::zeroed() };
        let tb0_len = total.min(FIRST_TB_SIZE);
        desc.tbs[0] = TfhTb {
            tb_len: (tb0_len as u16).to_le(),
            addr: slot_phys.to_le(),
        };
        if total > FIRST_TB_SIZE {
            desc.tbs[1] = TfhTb {
                tb_len: ((total - FIRST_TB_SIZE) as u16).to_le(),
                addr: (slot_phys + FIRST_TB_SIZE as u64).to_le(),
            };
            desc.num_tbs = 2u16.to_le();
        } else {
            desc.num_tbs = 1u16.to_le();
        }

        if wait_resp {
            self.pending_cmd = Some((wire_group, opcode, idx as u8));
            self.pending_cmd_failed = None;
        }

        fence(Ordering::SeqCst);
        let wrptr = ((CMD_QUEUE_ID as u32) << 16) | (self.cmd_ring.cur() as u32);
        w32(self.mmio, HBUS_TARG_WRPTR, wrptr);

        if !wait_resp {
            return Ok(&[]);
        }

        let start = cpu::now_nanos();
        let limit = CMD_TIMEOUT_MS * 1_000_000;
        loop {
            self.poll_hw_internal();
            if let Some(failed) = self.pending_cmd_failed.take() {
                self.pending_cmd = None;
                if failed {
                    let mut msg = String::with_capacity(64);
                    write_ax200_cmd_err_into(
                        Ax200CmdErrKind::Rejected,
                        wire_group,
                        opcode,
                        &mut msg,
                    );
                    return Err(msg);
                }
                return Ok(self.cmd_reply_scratch.as_slice());
            }
            if cpu::now_nanos().saturating_sub(start) >= limit {
                self.pending_cmd = None;
                // Quarantine the timed-out slot so its DMA buffer is never overwritten until
                // firmware delivers its late completion or the device resets.
                self.cmd_ring.quarantine(idx);
                let mut msg = String::with_capacity(64);
                write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, wire_group, opcode, &mut msg);
                return Err(msg);
            }
            cpu::busy_wait_us(100);
        }
    }

    pub(in super::super) fn send_cmd_sync(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<&[u8], String> {
        self.send_cmd_inner(group, opcode, version, payload, true)
    }

    pub(in super::super) fn send_cmd_async(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<(), String> {
        self.send_cmd_inner(group, opcode, version, payload, false)
            .map(|_| ())
    }
}
