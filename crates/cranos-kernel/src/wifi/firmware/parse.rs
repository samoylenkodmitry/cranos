use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    IWL_CPU1_CPU2_SEPARATOR_SECTION, IWL_PAGING_SEPARATOR_SECTION, IWL_TLV_CMD_VERSIONS,
    IWL_TLV_SEC_RT, IwlTlvScanError, scan_iwl_tlv_summary, write_iwl_tlv_scan_error_into,
    write_lossy_utf8_into,
};
use cranos_runtime::kernel_io_drivers_hotpath::{for_each_iwl_tlv, write_fw_version_into};

use super::types::{FwCmdVersion, FwSection, ParsedFirmware};

const CPU1_CPU2_SEPARATOR_SECTION: u32 = IWL_CPU1_CPU2_SEPARATOR_SECTION;
const PAGING_SEPARATOR_SECTION: u32 = IWL_PAGING_SEPARATOR_SECTION;
const TLV_SEC_RT: u32 = IWL_TLV_SEC_RT;
const TLV_CMD_VERSIONS: u32 = IWL_TLV_CMD_VERSIONS;

pub(super) fn parse_tlv_firmware(
    source_name: String,
    raw: &[u8],
) -> Result<ParsedFirmware, String> {
    let summary = scan_iwl_tlv_summary(raw).map_err(|err| {
        let mut msg = String::with_capacity(64);
        write_iwl_tlv_scan_error_into(&mut msg, err);
        msg
    })?;

    let mut cmd_versions = Vec::with_capacity(summary.cmd_ver_count);
    let mut lmac_sections = Vec::with_capacity(summary.lmac_count);
    let mut umac_sections = Vec::with_capacity(summary.umac_count);
    let mut paging_sections = Vec::with_capacity(summary.paging_count);
    let mut phase = 0u8;

    for_each_iwl_tlv(raw, |tlv_type, body| match tlv_type {
        TLV_SEC_RT if body.len() >= 4 => {
            let sec_off = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            if sec_off == CPU1_CPU2_SEPARATOR_SECTION {
                phase = 1;
            } else if sec_off == PAGING_SEPARATOR_SECTION {
                phase = 2;
            } else {
                let sec = FwSection {
                    offset: sec_off,
                    data: body[4..].to_vec(),
                };
                match phase {
                    0 => lmac_sections.push(sec),
                    1 => umac_sections.push(sec),
                    _ => paging_sections.push(sec),
                }
            }
        }
        TLV_CMD_VERSIONS => {
            let (chunks, _) = body.as_chunks::<4>();
            for chunk in chunks {
                cmd_versions.push(FwCmdVersion {
                    cmd: chunk[0],
                    group: chunk[1],
                    cmd_ver: chunk[2],
                    notif_ver: chunk[3],
                });
            }
        }
        _ => {}
    })
    .map_err(|(tlv_type, tlv_len)| {
        let mut msg = String::with_capacity(64);
        write_iwl_tlv_scan_error_into(
            &mut msg,
            IwlTlvScanError::TruncatedTlv { tlv_type, tlv_len },
        );
        msg
    })?;

    let fw_version_str = if let Some((maj, min, api)) = summary.fw_version_triplet {
        let mut s = String::with_capacity(32);
        let _ = write_fw_version_into(&mut s, maj, min, api);
        s
    } else {
        let human_bytes = &raw[8..summary.human_version_end];
        let mut s = String::with_capacity(human_bytes.len());
        write_lossy_utf8_into(&mut s, human_bytes);
        s
    };

    Ok(ParsedFirmware {
        source_name,
        version_str: fw_version_str,
        phy_sku: summary.phy_sku,
        n_scan_channels: summary.n_scan_channels,
        lmac_sections,
        umac_sections,
        paging_sections,
        ucode_api: summary.ucode_api,
        enabled_capa: summary.enabled_capa,
        cmd_versions,
    })
}
