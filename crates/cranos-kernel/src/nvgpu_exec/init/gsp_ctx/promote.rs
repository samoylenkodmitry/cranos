use alloc::string::String;
use alloc::vec::Vec;

use crate::nvgpu;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_nvexec_promote_fail_err_into, write_nvexec_promote_missing_err_into,
};

use super::super::super::mmu::{CMD_GPU_PROMOTE_CTX, GpuMmu, wr16_le, wr32_le, wr64_le};
use super::types::{GrCtxDesc, PromoteChan};

pub(in crate::nvgpu_exec::init) fn promote_ctx(
    label: &str,
    mmu: &mut GpuMmu,
    chan: PromoteChan,
    golden: bool,
    descs: &[GrCtxDesc],
    golden_bufs: Option<&[(u16, u64, u64)]>,
) -> Result<Vec<(u16, u64, u64)>, String> {
    let PromoteChan {
        client,
        subdev,
        ch_obj,
    } = chan;
    // Matches nouveau r535_gr_promote_ctx (upstream TU106 r570 flow):
    // - golden=true initializes all buffers; bufferId 10 (PRIV_ACCESS_MAP) has bNonmapped=1.
    // - golden=false allocates fresh MAIN(0) and PATCH(2), skips 11 (UNRESTRICTED_PRIV_ACCESS_MAP),
    //   and promotes the already-mapped global VAs (3,4,5,6,9,10) with bInitialize=0.
    let mut params = [0u8; 560]; // NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS
    wr32_le(&mut params, 0, 1); // engineType = GRAPHICS
    wr32_le(&mut params, 12, client); // hChanClient
    wr32_le(&mut params, 16, ch_obj); // hObject
    let mut out = Vec::with_capacity(descs.len());
    let mut count = 0u32;
    for d in descs {
        if d.size == 0 {
            continue;
        }
        let alloc = golden || !d.global;
        if !alloc && d.id == 11 {
            // Skip UNRESTRICTED_PRIV_ACCESS_MAP on non-golden channels.
            continue;
        }
        let b_init = d.init && alloc;
        let b_nonmapped = alloc && d.id == 10;
        let (va, pa) = if alloc {
            let align = if d.id == 5 {
                d.size.next_power_of_two().max(2 << 20)
            } else {
                0x1000
            };
            mmu.valloc_vram_flags(d.size, align, true, false, true, d.ro)?
        } else {
            let prev = golden_bufs
                .and_then(|s| s.iter().find(|e| e.0 == d.id))
                .ok_or_else(|| {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_promote_missing_err_into(label, d.id, &mut msg);
                    msg
                })?;
            (prev.1, prev.2)
        };
        let off = 48 + (count as usize) * 32;
        wr64_le(&mut params, off, if b_init { pa } else { 0 });
        wr64_le(&mut params, off + 8, if !b_nonmapped { va } else { 0 });
        wr64_le(&mut params, off + 16, if b_init { d.size } else { 0 });
        wr32_le(&mut params, off + 24, if b_init { 0x4 } else { 0 }); // physAttr = VID_MEM
        wr16_le(&mut params, off + 28, d.id);
        params[off + 30] = if b_init { 1 } else { 0 }; // bInitialize
        params[off + 31] = if b_nonmapped { 1 } else { 0 }; // bNonmapped
        out.push((d.id, va, pa));
        count += 1;
    }
    wr32_le(&mut params, 40, count);
    mmu.flush_tlb();
    nvgpu::rpc_rm_control(client, subdev, CMD_GPU_PROMOTE_CTX, &params).map_err(|e| {
        let mut msg = String::with_capacity(label.len() + e.len() + 32);
        write_nvexec_promote_fail_err_into(label, count, &e, &mut msg);
        msg
    })?;
    Ok(out)
}
