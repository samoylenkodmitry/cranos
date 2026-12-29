use alloc::string::String;

use cranos_runtime::vtx_ept::{VmcallArgs, VmcsField};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, PORTAL_STATUS_OK, VTX_LZ2_CLONE_A_BANNER, VTX_LZ2_CLONE_A_ID,
    VTX_LZ2_CLONE_A_TOKEN_DATA, VTX_LZ2_CLONE_B_BANNER, VTX_LZ2_CLONE_B_TOKEN_DATA,
    VtxLinuxZygoteMeta, expected_lz2_mutated_sentinel,
};

use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::vmread;
use super::ept::CloneDevices;

pub(super) fn verify_clone_completion(
    vcpu: &VtxVcpu,
    devs: &CloneDevices,
    meta: &VtxLinuxZygoteMeta,
    clone_id: u64,
    da: VmcallArgs,
) -> (bool, bool) {
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let rw_va = da.arg2;
    let mut p_res = [0u8; 24];
    let mut tok_buf = [0u8; 32];
    let read_ok = vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x270, &mut p_res);
    let own_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
    let sib_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
    let trav_ret = u64::from_le_bytes(p_res[16..24].try_into().unwrap());
    let own_len = ((own_ret & 0xFFFF_FFFF) as usize).min(tok_buf.len());
    let tok_ok =
        own_len > 0 && vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x300, &mut tok_buf[..own_len]);
    let expected_tok = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_TOKEN_DATA
    } else {
        VTX_LZ2_CLONE_B_TOKEN_DATA
    };
    let portal_isolated = read_ok
        && tok_ok
        && (own_ret >> 32) == u64::from(PORTAL_STATUS_OK)
        && &tok_buf[..own_len] == expected_tok
        && (sib_ret >> 32) == u64::from(PORTAL_STATUS_EACCES)
        && (trav_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

    let expected_banner = if clone_id == VTX_LZ2_CLONE_A_ID {
        core::str::from_utf8(VTX_LZ2_CLONE_A_BANNER)
            .unwrap_or("")
            .trim()
    } else {
        core::str::from_utf8(VTX_LZ2_CLONE_B_BANNER)
            .unwrap_or("")
            .trim()
    };
    let con_str = String::from_utf8_lossy(devs.vmod.console.tx_bytes());
    let ser_str = String::from_utf8_lossy(devs.bus.serial_bytes());
    let banner_ok = con_str.contains(expected_banner)
        && (!meta.real_linux || ser_str.contains(expected_banner));
    let clone_ok = da.arg0 == clone_id
        && da.arg1 == expected_lz2_mutated_sentinel(clone_id)
        && banner_ok
        && portal_isolated;
    (portal_isolated, clone_ok)
}
