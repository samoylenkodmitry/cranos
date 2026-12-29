use core::mem::size_of;

use super::csr::MAX_DRAM_ENTRY;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoVersion {
    pub mac_id: u16,
    pub version: u16,
    pub size_dws: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoControl {
    pub control_flags: u32,
    pub reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoRbdCfg {
    pub free_rbd_addr: u64,
    pub used_rbd_addr: u64,
    pub status_wr_ptr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoHcmdCfg {
    pub cmd_queue_addr: u64,
    pub cmd_queue_size: u8,
    pub reserved: [u8; 7],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoDram {
    pub umac_img: [u64; MAX_DRAM_ENTRY],
    pub lmac_img: [u64; MAX_DRAM_ENTRY],
    pub virtual_img: [u64; MAX_DRAM_ENTRY],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfo {
    pub version: ContextInfoVersion,
    pub control: ContextInfoControl,
    pub reserved0: u64,
    pub rbd_cfg: ContextInfoRbdCfg,
    pub hcmd_cfg: ContextInfoHcmdCfg,
    pub reserved1: [u32; 4],
    pub dump_cfg: [u8; 16],
    pub edbg_cfg: [u8; 16],
    pub pnvm_cfg: [u8; 16],
    pub reserved2: [u32; 16],
    pub dram: ContextInfoDram,
    pub reserved3: [u32; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TfhTb {
    pub tb_len: u16,
    pub addr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TfhTfd {
    pub num_tbs: u16,
    pub tbs: [TfhTb; 25],
    pub pad: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CmdHeader {
    pub code: u8,
    pub flags: u8,
    pub idx: u8,
    pub qid: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CmdHeaderWide {
    pub opcode: u8,
    pub group_id: u8,
    pub idx: u8,
    pub qid: u8,
    pub length: u16,
    pub reserved: u8,
    pub version: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RxMpduDescV1 {
    pub mpdu_len: u16,
    pub mac_flags1: u8,
    pub mac_flags2: u8,
    pub amsdu_info: u8,
    pub phy_info: u16,
    pub mac_phy_idx: u8,
    pub raw_csum: u16,
    pub l3l4_flags: u16,
    pub status: u32,
    pub reorder_data: u32,
    pub rss_hash: u32,
    pub filter_match: u32,
    pub rate_n_flags: u32,
    pub energy_a: u8,
    pub energy_b: u8,
    pub channel: u8,
    pub mac_context: u8,
    pub gp2_on_air_rise: u32,
    pub tsf_on_air_rise0: u32,
    pub tsf_on_air_rise1: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TxCmdGen2 {
    pub len: u16,
    pub offload_assist: u16,
    pub flags: u32,
    pub pn_low: u32,
    pub pn_high: u16,
    pub aux_info: u16,
    pub rate_n_flags: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RbStatus {
    pub closed_rb_num: u16,
    pub closed_fr_num: u16,
    pub finished_rb_num: u16,
    pub finished_fr_num: u16,
}

#[inline]
pub const fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}
