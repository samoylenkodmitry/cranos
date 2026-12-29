use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::kprintln;

use super::super::mmio::{rd_u32_le, wr_u32_le, wr_u64_le};
use super::super::types::{
    GPU_STATE, RPC_EV_MMU_FAULT_QUEUED, RPC_EV_OS_ERROR_LOG, RPC_EV_PERF_BRIDGELESS_INFO_UPDATE,
    RPC_EV_RC_TRIGGERED, RPC_EV_UCODE_LIBOS_PRINT, RPC_FN_FREE, RPC_FN_GSP_RM_ALLOC,
    RPC_FN_GSP_RM_CONTROL, RPC_FN_SET_PAGE_DIRECTORY,
};

fn rpc_rm_alloc_inner(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
    keep_resp: bool,
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 32];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, parent);
    wr_u32_le(&mut hdr, 8, obj);
    wr_u32_le(&mut hdr, 12, h_class);
    wr_u32_le(&mut hdr, 16, 0); // status
    wr_u32_le(&mut hdr, 20, params.len() as u32);
    wr_u32_le(&mut hdr, 24, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_ALLOC, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_ALLOC, 32, 8000)?;
    let status = rd_u32_le(&resp, 16)?;
    if status != 0 {
        return Err(format!(
            "RM_ALLOC(client={:#x} parent={:#x} obj={:#x} class={:#x}) status={:#x}",
            client, parent, obj, h_class, status
        ));
    }
    if keep_resp && resp.len() > 32 {
        let keep = resp.len() - 32;
        resp.copy_within(32.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_rm_alloc_resp(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, true)
}

pub(crate) fn rpc_rm_alloc(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<(), String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, false).map(|_| ())
}

pub(crate) fn rpc_rm_control(
    client: u32,
    obj: u32,
    cmd: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 24];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, obj);
    wr_u32_le(&mut hdr, 8, cmd);
    wr_u32_le(&mut hdr, 12, 0); // status
    wr_u32_le(&mut hdr, 16, params.len() as u32);
    wr_u32_le(&mut hdr, 20, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_CONTROL, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_CONTROL, 24 + params.len(), 8000)?;
    let status = rd_u32_le(&resp, 12)?;
    if status != 0 {
        return Err(format!(
            "RM_CONTROL(client={:#x} obj={:#x} cmd={:#x}) status={:#x}",
            client, obj, cmd, status
        ));
    }
    if resp.len() > 24 {
        let keep = resp.len() - 24;
        resp.copy_within(24.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_set_page_directory(
    client: u32,
    device: u32,
    h_vaspace: u32,
    pdir_paddr: u64,
    num_entries: u32,
) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    // rpc_set_page_directory_v1E_05 (48 bytes)
    let mut payload = [0u8; 48];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, device);
    wr_u32_le(&mut payload, 8, 0xFFFF_FFFF); // pasid
    // params at +16: NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05 (32 bytes)
    wr_u64_le(&mut payload, 16, pdir_paddr);
    wr_u32_le(&mut payload, 16 + 8, num_entries);
    wr_u32_le(&mut payload, 16 + 12, 0x8); // ALL_CHANNELS
    wr_u32_le(&mut payload, 16 + 16, h_vaspace);
    wr_u32_le(&mut payload, 16 + 20, 0); // chId
    wr_u32_le(&mut payload, 16 + 24, 1); // subDeviceId
    wr_u32_le(&mut payload, 16 + 28, 0xFFFF_FFFF); // pasid
    st.send_rpc(RPC_FN_SET_PAGE_DIRECTORY, &payload)?;
    let _ = st.wait_rpc(RPC_FN_SET_PAGE_DIRECTORY, 0, 5000)?;
    Ok(())
}

pub(crate) fn rpc_free_client(client: u32) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut payload = [0u8; 16];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, client);
    wr_u32_le(&mut payload, 8, client);
    st.send_rpc(RPC_FN_FREE, &payload)?;
    let _ = st.wait_rpc(RPC_FN_FREE, 0, 5000)?;
    Ok(())
}

pub(crate) fn drain_gsp_events() -> Vec<String> {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }) else {
        return Vec::new();
    };
    while st.msgq_rptr() != st.msgq_wptr() {
        let Ok((func, _res, payload)) = st.recv_one_elem(50) else {
            break;
        };
        if func == RPC_EV_OS_ERROR_LOG {
            let mb = payload.get(12..).unwrap_or(&[]);
            let end = mb.iter().position(|&b| b == 0).unwrap_or(mb.len());
            let s = core::str::from_utf8(&mb[..end]).unwrap_or("<non-utf8>");
            kprintln!("[nvgpu] GSP OS_ERROR_LOG: {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(String::from(s));
            }
        } else if func == RPC_EV_MMU_FAULT_QUEUED || func == RPC_EV_RC_TRIGGERED {
            let s = format!("event {:#x} len={}", func, payload.len());
            kprintln!("[nvgpu] GSP {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(s);
            }
        } else if func == RPC_EV_UCODE_LIBOS_PRINT {
            let text = core::str::from_utf8(&payload).unwrap_or("<bin>").trim();
            if !text.is_empty() && st.last_errors.len() < 16 {
                st.last_errors.push(format!("libos:{text}"));
            }
        } else if func != RPC_EV_PERF_BRIDGELESS_INFO_UPDATE && st.last_errors.len() < 16 {
            st.last_errors
                .push(format!("ev {:#x} len={}", func, payload.len()));
        }
    }
    st.last_errors.clone()
}
