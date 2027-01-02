use alloc::string::String;

use crate::nvgpu;

use super::super::super::mmu::{CMD_DMA_UNSET_PAGE_DIRECTORY, NV01_ROOT, wr32_le};

pub(in crate::nvgpu_exec) fn gen_h(next: &mut u32) -> u32 {
    let h = *next;
    *next = next.wrapping_add(1);
    h
}

pub(in crate::nvgpu_exec::init) fn alloc_rm_client(client: u32) -> Result<(), String> {
    let mut p = [0u8; 120]; // NV0000_ALLOC_PARAMETERS (r570_gsp_client_ctor)
    wr32_le(&mut p, 0, client); // hClient
    wr32_le(&mut p, 4, 0xFFFF_FFFF); // processID = ~0
    nvgpu::rpc_rm_alloc(client, 0, client, NV01_ROOT, &p)
}

pub(in crate::nvgpu_exec::init) fn unset_page_dir(client: u32, dev: u32, vas: u32) {
    let mut p = [0u8; 8];
    wr32_le(&mut p, 0, vas);
    wr32_le(&mut p, 4, 1); // subDeviceId
    let _ = nvgpu::rpc_rm_control(client, dev, CMD_DMA_UNSET_PAGE_DIRECTORY, &p);
}
