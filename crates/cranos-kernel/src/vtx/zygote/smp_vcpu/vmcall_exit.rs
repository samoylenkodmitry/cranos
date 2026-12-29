use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vtx_ept::{VmcallArgs, VmcsField, advance_guest_rip};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, PORTAL_STATUS_OK, VTX_LZ2_SHARED_WELCOME_DATA, VTX_LZ2_VMCALL_CHECKPOINT,
    VTX_LZ2_VMCALL_CONSOLE_TX, VTX_LZ2_VMCALL_PORTAL_OP, VTX_PORTAL_MAX_PATH,
};

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{GuestSyscallMsrGuard, ShadowMsrMap, vmread, vmwrite};
use super::state::{Phase20BootCheckpoint, Phase20SharedDevices};

pub(super) struct VmcallExitCtx<'a> {
    pub(super) apic_id: u8,
    pub(super) guest_rip: u64,
    pub(super) inst_len: u32,
    pub(super) sparse: &'a SparseVmFramesGuard,
    pub(super) devs: &'a SpinMutex<Phase20SharedDevices>,
    pub(super) syscall_msrs: &'a GuestSyscallMsrGuard,
    pub(super) shadow_msrs: &'a mut ShadowMsrMap,
    pub(super) checkpoint_hit: &'a AtomicBool,
}

pub(super) fn handle_vmcall_exit(
    vcpu: &mut ParallelSmpCoreVcpu,
    ctx: VmcallExitCtx<'_>,
) -> Result<Option<Phase20BootCheckpoint>, String> {
    let args = VmcallArgs::from_regs(vcpu.regs.rax, vcpu.regs.rdi, vcpu.regs.rsi, vcpu.regs.rdx);
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    match args.nr {
        VTX_LZ2_VMCALL_CONSOLE_TX => {
            let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
            let mut buf = [0u8; 256];
            let n = ctx
                .sparse
                .read_gva_slice(guest_cr3, args.arg0, &mut buf[..len]);
            let mut d = ctx.devs.lock();
            let mut r = |g: u64, dst: &mut [u8]| ctx.sparse.read_gpa(g, dst);
            let mut w = |g: u64, src: &[u8]| ctx.sparse.write_gpa(g, src);
            let ok = d
                .vmod
                .submit_console_tx_ring(&buf[..n], &mut r, &mut w)
                .is_some();
            vcpu.regs.rax = u64::from(ok);
            Ok(None)
        }
        VTX_LZ2_VMCALL_PORTAL_OP => {
            let plen = usize::try_from(args.arg1)
                .unwrap_or(0)
                .min(VTX_PORTAL_MAX_PATH);
            let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
            let pn = ctx
                .sparse
                .read_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen]);
            let mut out_buf = [0u8; 64];
            let res = {
                let mut d = ctx.devs.lock();
                let mut r = |g: u64, dst: &mut [u8]| ctx.sparse.read_gpa(g, dst);
                let mut w = |g: u64, src: &[u8]| ctx.sparse.write_gpa(g, src);
                d.vmod
                    .submit_portal_read_ring(&pbuf[..pn], &mut out_buf, &mut r, &mut w)
            };
            if let Some((st, n, _)) = res {
                if n > 0
                    && args.arg2 != 0
                    && let Some(out_gpa) = ctx.sparse.translate_gva(guest_cr3, args.arg2)
                {
                    let _ = ctx.sparse.write_gpa(out_gpa, &out_buf[..n]);
                }
                vcpu.regs.rax = (u64::from(st) << 32) | (n as u64);
            } else {
                vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
            }
            Ok(None)
        }
        VTX_LZ2_VMCALL_CHECKPOINT => {
            let apic_id = ctx.apic_id;
            let next_rip = advance_guest_rip(ctx.guest_rip, ctx.inst_len).ok_or_else(|| {
                format!("vCPU {apic_id} bad CHECKPOINT inst_len={}", ctx.inst_len)
            })?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(Rip): {err:?}"))?;
            let buf_va = args.arg0;
            let buf_gpa = ctx
                .sparse
                .translate_gva(guest_cr3, buf_va)
                .ok_or_else(|| format!("failed translating Phase 20 buf_va={buf_va:#x}"))?;
            let ver_len = ((args.arg2 & 0xFFFF_FFFF) as usize).min(96);
            let onl_len = ((args.arg2 >> 32) as usize).min(16);
            let mut ver_buf = [0u8; 96];
            let mut onl_buf = [0u8; 16];
            let vn = ctx
                .sparse
                .read_gva_slice(guest_cr3, buf_va + 0x100, &mut ver_buf[..ver_len]);
            let on = ctx
                .sparse
                .read_gva_slice(guest_cr3, buf_va + 0x180, &mut onl_buf[..onl_len]);
            let kernel_version = String::from_utf8_lossy(&ver_buf[..vn]).trim().into();
            let online_cpus = String::from_utf8_lossy(&onl_buf[..on]).trim().into();

            let mut cpu_bytes = [0u8; 6];
            let _ = ctx
                .sparse
                .read_gva_slice(guest_cr3, buf_va + 0x220, &mut cpu_bytes);
            let observed_cpu0 = u16::from_le_bytes([cpu_bytes[0], cpu_bytes[1]]);
            let observed_cpu1 = u16::from_le_bytes([cpu_bytes[2], cpu_bytes[3]]);
            let observed_cpu_back = u16::from_le_bytes([cpu_bytes[4], cpu_bytes[5]]);

            let mut p_res = [0u8; 16];
            let _ = ctx
                .sparse
                .read_gva_slice(guest_cr3, buf_va + 0x228, &mut p_res);
            let w_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
            let t_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
            let mut w_data = [0u8; 32];
            let wn = ((w_ret & 0xFFFF_FFFF) as usize).min(w_data.len());
            let _ = ctx
                .sparse
                .read_gva_slice(guest_cr3, buf_va + 0x300, &mut w_data[..wn]);
            let base_portal_ok = (w_ret >> 32) == u64::from(PORTAL_STATUS_OK)
                && &w_data[..wn] == VTX_LZ2_SHARED_WELCOME_DATA;
            let base_portal_traversal_blocked = (t_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

            let cs_sel = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
            let checkpoint_cpl = (cs_sel & 3) as u8;
            let snap = vcpu.capture_snapshot_shared(ctx.sparse.total_bytes())?;
            ctx.checkpoint_hit.store(true, Ordering::Release);
            let shadow_msrs = core::mem::replace(ctx.shadow_msrs, ShadowMsrMap::new()).into_vec();
            Ok(Some(Phase20BootCheckpoint {
                vcpu_snap: snap,
                syscall_msrs: ctx.syscall_msrs.export_guest(),
                shadow_msrs,
                checkpoint_cpl,
                buf_va,
                buf_gpa,
                kernel_version,
                online_cpus,
                observed_cpu0,
                observed_cpu1,
                observed_cpu_back,
                base_portal_ok,
                base_portal_traversal_blocked,
            }))
        }
        _ => {
            vcpu.regs.rax = 0;
            Ok(None)
        }
    }
}
