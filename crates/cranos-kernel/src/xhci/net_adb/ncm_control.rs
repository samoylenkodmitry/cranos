use super::super::types::*;

pub(super) struct NcmNegotiated {
    pub(super) params: cranos_runtime::usb_ncm::NtbParams,
    pub(super) in_ntb_size: u32,
    pub(super) mac: [u8; 6],
}

impl XhciController {
    pub(super) fn negotiate_ncm_control(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        desc_buf: u64,
        ncm: &cranos_runtime::usb_ncm::NcmConfig,
        (vendor, product): (u16, u16),
    ) -> Option<NcmNegotiated> {
        // CDC-NCM 1.0 §7.2: put Data interface into alt 0 before querying/setting NTB parameters.
        if ncm.data_alt != 0 {
            let _ = self.control_transfer(
                slot_id,
                ep0_ring,
                make_setup(0x01, 0x0B, 0, ncm.data_iface as u16, 0),
                None,
            );
        }

        let params = if self.control_transfer_len(
            slot_id,
            ep0_ring,
            make_setup(0xA1, 0x80, 0, ncm.comm_iface as u16, 28),
            Some((desc_buf, 28, true)),
        ) == Some(28)
        {
            let raw = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 28) };
            cranos_runtime::usb_ncm::NtbParams::parse(raw).unwrap_or_default()
        } else {
            cranos_runtime::usb_ncm::NtbParams::default()
        };

        // CDC-NCM 1.0 §6.2.4: only issue SET_NTB_FORMAT(NTB16 = 0) when NTB32 is also supported.
        if params.supports_ntb32 {
            let _ = self.control_transfer(
                slot_id,
                ep0_ring,
                make_setup(0x21, 0x84, 0, ncm.comm_iface as u16, 0),
                None,
            );
        }
        let in_ntb_size = params.negotiated_in_size(NCM_SLOT_BYTES);
        unsafe {
            core::ptr::copy_nonoverlapping(
                in_ntb_size.to_le_bytes().as_ptr(),
                desc_buf as *mut u8,
                4,
            );
        }
        let _ = self.control_transfer(
            slot_id,
            ep0_ring,
            make_setup(0x21, 0x86, 0, ncm.comm_iface as u16, 4),
            Some((desc_buf, 4, false)),
        );

        // Activate CDC Data alternate setting carrying the Bulk IN/OUT endpoints.
        if !self.control_transfer(
            slot_id,
            ep0_ring,
            make_setup(0x01, 0x0B, ncm.data_alt as u16, ncm.data_iface as u16, 0),
            None,
        ) && ncm.data_alt != 0
        {
            return None;
        }

        // Enable promiscuous + all-multicast + directed + broadcast + multicast so IPv6 NDP
        // and ff02::1 link-local discovery flow transparently to the VR guest TAP interface.
        let _ = self.control_transfer(
            slot_id,
            ep0_ring,
            make_setup(0x21, 0x43, 0x001F, ncm.comm_iface as u16, 0),
            None,
        );

        let mut mac = [
            0x02,
            0x43,
            0x52,
            0x4E,
            (vendor & 0xFF) as u8,
            (product & 0xFF) as u8,
        ];
        if ncm.mac_string_idx != 0
            && let Some(got) = self.control_transfer_len(
                slot_id,
                ep0_ring,
                make_setup(0x80, 6, 0x0300 | (ncm.mac_string_idx as u16), 0x0409, 64),
                Some((desc_buf, 64, true)),
            )
            && got >= 26
        {
            let s = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, got) };
            if let Some(parsed) = cranos_runtime::usb_ncm::parse_mac_utf16le(s) {
                mac = parsed;
            }
        }

        Some(NcmNegotiated {
            params,
            in_ntb_size,
            mac,
        })
    }
}
