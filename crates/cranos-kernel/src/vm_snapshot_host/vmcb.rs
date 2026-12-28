use crate::mem;
use crate::npt::NptTable;
use crate::svm::{
    EFER_SVME, GuestRegs, SAVE_CPL, SAVE_CR0, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_CSTAR,
    SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_G_PAT, SAVE_GDTR, SAVE_GS,
    SAVE_IDTR, SAVE_KERNEL_GS_BASE, SAVE_LDTR, SAVE_LSTAR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP,
    SAVE_RSP, SAVE_SFMASK, SAVE_SS, SAVE_STAR, SAVE_TR, XsaveState, rd_u64, read_seg, wr_u8,
    wr_u64, write_seg,
};
use alloc::string::String;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_cookie_inject_err_into;
use cranos_runtime::vm_snapshot::{SnapshotCookie, VcpuSnapshot};

pub(crate) unsafe fn capture_vcpu_from_vmcb(
    v: u64,
    regs: &GuestRegs,
    guest_fx: &XsaveState,
    guest_xcr0: u64,
    next_pc: u64,
    resume_rax: u64,
) -> VcpuSnapshot {
    unsafe { capture_vcpu_from_vmcb_id(0, v, regs, guest_fx, guest_xcr0, next_pc, resume_rax) }
}

pub(crate) unsafe fn capture_vcpu_from_vmcb_id(
    vcpu_id: u8,
    v: u64,
    regs: &GuestRegs,
    guest_fx: &XsaveState,
    guest_xcr0: u64,
    next_pc: u64,
    resume_rax: u64,
) -> VcpuSnapshot {
    unsafe {
        VcpuSnapshot {
            vcpu_id,
            rax: resume_rax,
            rbx: regs.rbx,
            rcx: regs.rcx,
            rdx: regs.rdx,
            rsi: regs.rsi,
            rdi: regs.rdi,
            rbp: regs.rbp,
            rsp: rd_u64(v, SAVE_RSP),
            r8: regs.r8,
            r9: regs.r9,
            r10: regs.r10,
            r11: regs.r11,
            r12: regs.r12,
            r13: regs.r13,
            r14: regs.r14,
            r15: regs.r15,
            rip: next_pc,
            rflags: rd_u64(v, SAVE_RFLAGS),
            cr0: rd_u64(v, SAVE_CR0),
            cr2: rd_u64(v, SAVE_CR2),
            cr3: rd_u64(v, SAVE_CR3),
            cr4: rd_u64(v, SAVE_CR4),
            efer: rd_u64(v, SAVE_EFER),
            g_pat: rd_u64(v, SAVE_G_PAT),
            star: rd_u64(v, SAVE_STAR),
            lstar: rd_u64(v, SAVE_LSTAR),
            cstar: rd_u64(v, SAVE_CSTAR),
            sfmask: rd_u64(v, SAVE_SFMASK),
            kernel_gs_base: rd_u64(v, SAVE_KERNEL_GS_BASE),
            dr6: rd_u64(v, SAVE_DR6),
            dr7: rd_u64(v, SAVE_DR7),
            es: read_seg(v, SAVE_ES),
            cs: read_seg(v, SAVE_CS),
            ss: read_seg(v, SAVE_SS),
            ds: read_seg(v, SAVE_DS),
            fs: read_seg(v, SAVE_FS),
            gs: read_seg(v, SAVE_GS),
            gdtr: read_seg(v, SAVE_GDTR),
            idtr: read_seg(v, SAVE_IDTR),
            ldtr: read_seg(v, SAVE_LDTR),
            tr: read_seg(v, SAVE_TR),
            xcr0: guest_xcr0,
            xsave: guest_fx.as_bytes().to_vec(),
        }
    }
}

pub(super) unsafe fn restore_vcpu_to_vmcb(v: u64, vc: &VcpuSnapshot, regs: &mut GuestRegs) {
    regs.rbx = vc.rbx;
    regs.rcx = vc.rcx;
    regs.rdx = vc.rdx;
    regs.rsi = vc.rsi;
    regs.rdi = vc.rdi;
    regs.rbp = vc.rbp;
    regs.r8 = vc.r8;
    regs.r9 = vc.r9;
    regs.r10 = vc.r10;
    regs.r11 = vc.r11;
    regs.r12 = vc.r12;
    regs.r13 = vc.r13;
    regs.r14 = vc.r14;
    regs.r15 = vc.r15;
    let cpl = ((vc.cs.attrib >> 5) & 3) as u8;
    unsafe {
        write_seg(
            v,
            SAVE_ES,
            vc.es.selector,
            vc.es.attrib,
            vc.es.limit,
            vc.es.base,
        );
        write_seg(
            v,
            SAVE_CS,
            vc.cs.selector,
            vc.cs.attrib,
            vc.cs.limit,
            vc.cs.base,
        );
        write_seg(
            v,
            SAVE_SS,
            vc.ss.selector,
            vc.ss.attrib,
            vc.ss.limit,
            vc.ss.base,
        );
        write_seg(
            v,
            SAVE_DS,
            vc.ds.selector,
            vc.ds.attrib,
            vc.ds.limit,
            vc.ds.base,
        );
        write_seg(
            v,
            SAVE_FS,
            vc.fs.selector,
            vc.fs.attrib,
            vc.fs.limit,
            vc.fs.base,
        );
        write_seg(
            v,
            SAVE_GS,
            vc.gs.selector,
            vc.gs.attrib,
            vc.gs.limit,
            vc.gs.base,
        );
        write_seg(
            v,
            SAVE_GDTR,
            vc.gdtr.selector,
            vc.gdtr.attrib,
            vc.gdtr.limit,
            vc.gdtr.base,
        );
        write_seg(
            v,
            SAVE_IDTR,
            vc.idtr.selector,
            vc.idtr.attrib,
            vc.idtr.limit,
            vc.idtr.base,
        );
        write_seg(
            v,
            SAVE_LDTR,
            vc.ldtr.selector,
            vc.ldtr.attrib,
            vc.ldtr.limit,
            vc.ldtr.base,
        );
        write_seg(
            v,
            SAVE_TR,
            vc.tr.selector,
            vc.tr.attrib,
            vc.tr.limit,
            vc.tr.base,
        );
        wr_u8(v, SAVE_CPL, cpl);
        wr_u64(v, SAVE_EFER, vc.efer | EFER_SVME);
        wr_u64(v, SAVE_CR4, vc.cr4);
        wr_u64(v, SAVE_CR3, vc.cr3);
        wr_u64(v, SAVE_CR0, vc.cr0);
        wr_u64(v, SAVE_CR2, vc.cr2);
        wr_u64(v, SAVE_DR7, vc.dr7);
        wr_u64(v, SAVE_DR6, vc.dr6);
        wr_u64(v, SAVE_RFLAGS, vc.rflags);
        wr_u64(v, SAVE_RIP, vc.rip);
        wr_u64(v, SAVE_RSP, vc.rsp);
        wr_u64(v, SAVE_RAX, vc.rax);
        wr_u64(v, SAVE_G_PAT, vc.g_pat);
        wr_u64(v, SAVE_STAR, vc.star);
        wr_u64(v, SAVE_LSTAR, vc.lstar);
        wr_u64(v, SAVE_CSTAR, vc.cstar);
        wr_u64(v, SAVE_SFMASK, vc.sfmask);
        wr_u64(v, SAVE_KERNEL_GS_BASE, vc.kernel_gs_base);
    }
}

pub(crate) unsafe fn restore_vcpu_to_vmcb_full(
    v: u64,
    vc: &VcpuSnapshot,
    regs: &mut GuestRegs,
    guest_fx: &mut XsaveState,
    guest_xcr0: &mut u64,
) {
    unsafe { restore_vcpu_to_vmcb(v, vc, regs) };
    if !vc.xsave.is_empty() {
        guest_fx.load_bytes(&vc.xsave);
    }
    *guest_xcr0 = vc.xcr0.max(1);
}

pub(crate) fn make_fresh_cookie(
    restore_gen: u64,
    open_url: &str,
    open_file: &str,
) -> SnapshotCookie {
    let epoch_secs = crate::local_time::unix_or_built();
    let seed: [u8; 32] = crate::pal::random();
    let rng64 = core::array::from_fn(|i| {
        u64::from_le_bytes(core::array::from_fn(|byte| seed[i * 8 + byte]))
    });
    SnapshotCookie {
        flags: 0,
        restore_gen,
        epoch_secs,
        rng64,
        launch_program: String::new(),
        launch_home: String::new(),
        launch_flags: String::new(),
        open_url: String::from(open_url),
        open_file: String::from(open_file),
        launch_mounts: String::new(),
        launch_share_group: String::new(),
        zone: Some(crate::local_time::zone()),
    }
}

pub(crate) fn inject_cookie(
    npt: &mut NptTable,
    mem_table: &GuestMemTable,
    sparse_vm_id: Option<SparseVmId>,
    cookie_gpa: u64,
    guest_cookie_version: u32,
    cookie: &SnapshotCookie,
    flush_tlb: impl FnMut(),
) -> Result<(), String> {
    if cookie_gpa == 0 {
        return Ok(());
    }
    let encoded = cookie
        .encode_for_version(guest_cookie_version)
        .map_err(|e| format_display_err("encode snapshot cookie failed: ", &e))?;
    npt.ensure_ram_range_writable_with(
        cookie_gpa,
        encoded.len(),
        || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
        flush_tlb,
    )?;
    if !unsafe { mem_table.write_bytes(cookie_gpa, &encoded) } {
        let mut msg = String::with_capacity(64);
        write_cookie_inject_err_into(&mut msg, cookie_gpa);
        return Err(msg);
    }
    Ok(())
}
