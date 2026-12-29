use super::instr::{vmread, vmwrite};
use crate::mem;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::naked_asm;
use core::mem::offset_of;
use cranos_runtime::svm_msrpm::{GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE};
use cranos_runtime::vtx_ept::VmcsField;
use cranos_runtime::vtx_mmio::{MmioReg, VtxArchRegs};

// ============================================================================
// Ring-0 Intel VT-x vCPU (`VtxVcpu`), `vmlaunch`/`vmresume` & Exit Dispatch
// ============================================================================

/// Guest general-purpose register bank saved and restored across `VMLAUNCH` / `VMRESUME`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGuestRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

const _: () = {
    assert!(offset_of!(VtxGuestRegs, rax) == 0x00);
    assert!(offset_of!(VtxGuestRegs, rbx) == 0x08);
    assert!(offset_of!(VtxGuestRegs, rcx) == 0x10);
    assert!(offset_of!(VtxGuestRegs, rdx) == 0x18);
    assert!(offset_of!(VtxGuestRegs, rsi) == 0x20);
    assert!(offset_of!(VtxGuestRegs, rdi) == 0x28);
    assert!(offset_of!(VtxGuestRegs, rbp) == 0x30);
    assert!(offset_of!(VtxGuestRegs, r8) == 0x38);
    assert!(offset_of!(VtxGuestRegs, r9) == 0x40);
    assert!(offset_of!(VtxGuestRegs, r10) == 0x48);
    assert!(offset_of!(VtxGuestRegs, r11) == 0x50);
    assert!(offset_of!(VtxGuestRegs, r12) == 0x58);
    assert!(offset_of!(VtxGuestRegs, r13) == 0x60);
    assert!(offset_of!(VtxGuestRegs, r14) == 0x68);
    assert!(offset_of!(VtxGuestRegs, r15) == 0x70);
};

impl VtxGuestRegs {
    pub(in crate::vtx) fn read_mmio_reg(&self, reg: MmioReg) -> u64 {
        match reg {
            MmioReg::Rax => self.rax,
            MmioReg::Rcx => self.rcx,
            MmioReg::Rdx => self.rdx,
            MmioReg::Rbx => self.rbx,
            MmioReg::Rsp => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            MmioReg::Rbp => self.rbp,
            MmioReg::Rsi => self.rsi,
            MmioReg::Rdi => self.rdi,
            MmioReg::R8 => self.r8,
            MmioReg::R9 => self.r9,
            MmioReg::R10 => self.r10,
            MmioReg::R11 => self.r11,
            MmioReg::R12 => self.r12,
            MmioReg::R13 => self.r13,
            MmioReg::R14 => self.r14,
            MmioReg::R15 => self.r15,
        }
    }

    pub(in crate::vtx) fn write_mmio_reg(&mut self, reg: MmioReg, val: u64) {
        match reg {
            MmioReg::Rax => self.rax = val,
            MmioReg::Rcx => self.rcx = val,
            MmioReg::Rdx => self.rdx = val,
            MmioReg::Rbx => self.rbx = val,
            MmioReg::Rsp => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            MmioReg::Rbp => self.rbp = val,
            MmioReg::Rsi => self.rsi = val,
            MmioReg::Rdi => self.rdi = val,
            MmioReg::R8 => self.r8 = val,
            MmioReg::R9 => self.r9 = val,
            MmioReg::R10 => self.r10 = val,
            MmioReg::R11 => self.r11 = val,
            MmioReg::R12 => self.r12 = val,
            MmioReg::R13 => self.r13 = val,
            MmioReg::R14 => self.r14 = val,
            MmioReg::R15 => self.r15 = val,
        }
    }

    pub(in crate::vtx) fn to_arch_regs(self) -> VtxArchRegs {
        VtxArchRegs {
            rax: self.rax,
            rbx: self.rbx,
            rcx: self.rcx,
            rdx: self.rdx,
            rsi: self.rsi,
            rdi: self.rdi,
            rbp: self.rbp,
            r8: self.r8,
            r9: self.r9,
            r10: self.r10,
            r11: self.r11,
            r12: self.r12,
            r13: self.r13,
            r14: self.r14,
            r15: self.r15,
        }
    }

    pub(in crate::vtx) fn from_arch_regs(r: VtxArchRegs) -> Self {
        Self {
            rax: r.rax,
            rbx: r.rbx,
            rcx: r.rcx,
            rdx: r.rdx,
            rsi: r.rsi,
            rdi: r.rdi,
            rbp: r.rbp,
            r8: r.r8,
            r9: r.r9,
            r10: r.r10,
            r11: r.r11,
            r12: r.r12,
            r13: r.r13,
            r14: r.r14,
            r15: r.r15,
        }
    }
}

#[derive(Clone, Default)]
pub(in crate::vtx) struct ShadowMsrMap {
    pub(in crate::vtx) entries: Vec<(u32, u64)>,
}

impl ShadowMsrMap {
    /// The values of a guest before its start.
    pub(in crate::vtx) fn new() -> Self {
        Self::from_slice(&[(MSR_MTRR_DEF_TYPE, GUEST_MTRR_DEF_TYPE)])
    }

    pub(in crate::vtx) fn from_slice(src: &[(u32, u64)]) -> Self {
        let mut entries = Vec::with_capacity(src.len());
        entries.extend_from_slice(src);
        entries.sort_unstable_by_key(|&(k, _)| k);
        entries.dedup_by_key(|&mut (k, _)| k);
        Self { entries }
    }

    pub(in crate::vtx) fn get(&self, msr: &u32) -> Option<&u64> {
        self.entries
            .binary_search_by_key(msr, |&(k, _)| k)
            .ok()
            .map(|idx| &self.entries[idx].1)
    }

    pub(in crate::vtx) fn insert(&mut self, msr: u32, val: u64) {
        match self.entries.binary_search_by_key(&msr, |&(k, _)| k) {
            Ok(idx) => self.entries[idx].1 = val,
            Err(idx) => self.entries.insert(idx, (msr, val)),
        }
    }

    pub(in crate::vtx) fn into_vec(self) -> Vec<(u32, u64)> {
        self.entries
    }
}

pub(in crate::vtx) fn merge_json_object(dst: &mut serde_json::Value, src: serde_json::Value) {
    if let (Some(dst_map), serde_json::Value::Object(src_map)) = (dst.as_object_mut(), src) {
        dst_map.extend(src_map);
    }
}

fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = core::fmt::write(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(in crate::vtx) fn format_vtx_probe_err_fields(
    supported: bool,
    false_fields: &[&str],
    error: &str,
) -> String {
    let arena = mem::vm_arena_used_bytes();
    let mut out = String::with_capacity(112 + false_fields.len() * 32 + error.len());
    let _ = core::fmt::write(
        &mut out,
        format_args!("{{\"supported\":{supported},\"ok\":false,"),
    );
    for field in false_fields {
        out.push('"');
        out.push_str(field);
        out.push_str("\":false,");
    }
    let _ = core::fmt::write(
        &mut out,
        format_args!("\"arena_bytes_after\":{arena},\"error\":"),
    );
    push_json_escaped_str(&mut out, error);
    out.push_str("}\n");
    out
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct ZygoteStageConfig {
    pub(in crate::vtx) stop_vmcall: u64,
    pub(in crate::vtx) allow_cow: bool,
    pub(in crate::vtx) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct ContainerStageConfig {
    pub(in crate::vtx) stop_vmcall: u64,
    pub(in crate::vtx) allow_cow: bool,
    pub(in crate::vtx) inject_pre_fork_events_on_net_recv: bool,
    pub(in crate::vtx) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct OvmfCowEptLayout {
    pub(in crate::vtx) ram_chunks: usize,
    pub(in crate::vtx) fb_start: usize,
    pub(in crate::vtx) fb_chunks: usize,
    pub(in crate::vtx) bochs_fb_gpa: u64,
    pub(in crate::vtx) fw_start: usize,
    pub(in crate::vtx) fw_chunks: usize,
    pub(in crate::vtx) flash_gpa: u64,
}

// System V x86-64 trampoline: enters VMX non-root mode (`VMLAUNCH` if `launched == 0`,
// `VMRESUME` otherwise), saves/restores all callee-saved & guest GPRs, and returns:
//   0 => clean VM-exit occurred
//   1 => VMfailInvalid (CF = 1)
//   2 => VMfailValid   (ZF = 1; inspect `VmcsField::VmInstructionError`)
//   3 => unexpected entry fallthrough
#[unsafe(naked)]
pub(in crate::vtx) unsafe extern "sysv64" fn vtx_enter_guest(
    _regs: *mut VtxGuestRegs,
    _launched: u64,
) -> u64 {
    naked_asm!(
        "push rbp",
        "push rbx",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "pushfq",
        "push rdi",
        // Program VMCS HostRsp (0x6C14) = current RSP (pointing at saved `regs` pointer)
        // and HostRip (0x6C16) = VM-exit landing pad label `2f`.
        "mov rax, 0x6C14",
        "vmwrite rax, rsp",
        "jc 3f",
        "jz 3f",
        "lea rdx, [rip + 2f]",
        "mov rax, 0x6C16",
        "vmwrite rax, rdx",
        "jc 3f",
        "jz 3f",
        // Set ZF = (launched == 0); `mov` instructions never modify RFLAGS.
        "test rsi, rsi",
        "mov rax, [rdi + 0x00]",
        "mov rbx, [rdi + 0x08]",
        "mov rcx, [rdi + 0x10]",
        "mov rdx, [rdi + 0x18]",
        "mov rsi, [rdi + 0x20]",
        "mov rbp, [rdi + 0x30]",
        "mov r8,  [rdi + 0x38]",
        "mov r9,  [rdi + 0x40]",
        "mov r10, [rdi + 0x48]",
        "mov r11, [rdi + 0x50]",
        "mov r12, [rdi + 0x58]",
        "mov r13, [rdi + 0x60]",
        "mov r14, [rdi + 0x68]",
        "mov r15, [rdi + 0x70]",
        "mov rdi, [rdi + 0x28]",
        "jnz 1f",
        "vmlaunch",
        "jmp 3f",
        "1:",
        "vmresume",
        "3:",
        "setc al",
        "setz dl",
        "movzx eax, al",
        "test dl, dl",
        "jz 4f",
        "mov eax, 2",
        "4:",
        "test eax, eax",
        "jnz 5f",
        "mov eax, 3",
        "5:",
        "pop rdi",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
        "2:",
        "push rdi",
        "mov rdi, [rsp + 8]",
        "mov [rdi + 0x00], rax",
        "mov [rdi + 0x08], rbx",
        "mov [rdi + 0x10], rcx",
        "mov [rdi + 0x18], rdx",
        "mov [rdi + 0x20], rsi",
        "mov [rdi + 0x30], rbp",
        "mov [rdi + 0x38], r8",
        "mov [rdi + 0x40], r9",
        "mov [rdi + 0x48], r10",
        "mov [rdi + 0x50], r11",
        "mov [rdi + 0x58], r12",
        "mov [rdi + 0x60], r13",
        "mov [rdi + 0x68], r14",
        "mov [rdi + 0x70], r15",
        "pop rax",
        "mov [rdi + 0x28], rax",
        "add rsp, 8",
        "xor eax, eax",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
    );
}

/// Summary produced by executing one isolated 64-bit guest probe inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxProbeReport {
    pub supported: bool,
    pub ok: bool,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_out: String,
    pub vmcall_arg: Option<u64>,
    pub halted: bool,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
}
