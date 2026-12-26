//! Pure-safe Intel VT-x Linux userspace zygote checkpoint, `CRNVTXZ1` snapshot codec,
//! and dual-clone EPT CoW isolation verifier (`#![forbid(unsafe_code)]`, `#![no_std]`).
//!
//! Coordinates the warm Linux userspace fork lifecycle on Intel VT-x + EPT:
//! 1. An embedded static 64-bit ELF `/init` boots inside Linux, initializes a private RW page
//!    with [`VTX_ZYGOTE_SENTINEL`], prints [`VTX_ZYGOTE_CHECKPOINT_BANNER`], drains `ttyS0`,
//!    and traps into the hypervisor via `VMCALL` ([`VTX_ZYGOTE_VMCALL_READY`]).
//! 2. The hypervisor freezes base guest RAM read-only in EPT and serializes the complete
//!    warm Linux guest state (`CRNVTXS1` vCPU + `CRNVTXD1` device bus + extended PIC/16550A
//!    state + `CRNVTXV1` virtio-blk + `SYSCALL`/shadow MSRs) into a CRC32-protected
//!    [`VtxZygoteSnapshot`] (`CRNVTXZ1`).
//! 3. Multiple CoW clones restore directly into Ring-3 Linux userspace without rebooting,
//!    receive distinct clone IDs in `RAX`, mutate their own private CoW copy of the buffer,
//!    print `CRANOS_VTX_CLONE_OK=<clone_id>:<mutated>` to `ttyS0`, and finish via
//!    [`VTX_ZYGOTE_VMCALL_DONE`].

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::npt_plan::PAGE_4K;
use crate::vtx_devices::{VtxDeviceBusSnapshot, VtxDeviceSnapshotError, VtxPicUartExtState};
use crate::vtx_mmio::{VtxGuestSnapshot, VtxSnapshotError, crc32_ieee};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_virtio::{VtxVirtioBlkSnapshot, VtxVirtioSnapshotError};

/// `VMCALL` hypercall number issued by Ring-3 `/init` once Linux userspace is warm and ready
/// for zygote checkpointing (`rdi = buf_va`, `rsi = sentinel`).
pub const VTX_ZYGOTE_VMCALL_READY: u64 = 0xC4A0_0100;

/// `VMCALL` hypercall number issued by a resumed Ring-3 clone after mutating its private CoW
/// buffer and flushing its banner (`rdi = clone_id`, `rsi = mutated`, `rdx = observed_before`).
pub const VTX_ZYGOTE_VMCALL_DONE: u64 = 0xC4A0_0101;

/// Initial 64-bit sentinel written into the Ring-3 RW page before checkpointing.
pub const VTX_ZYGOTE_SENTINEL: u64 = 0x5A59_4730;

/// Virtual address of the private Ring-3 RW page mapped by the embedded zygote `/init` ELF.
pub const VTX_ZYGOTE_BUF_VA: u64 = 0x0040_1000;

/// Deterministic clone tag delivered in `RAX` to CoW Clone A upon resume.
pub const VTX_ZYGOTE_CLONE_A_ID: u32 = 0x4141_4141;

/// Deterministic clone tag delivered in `RAX` to CoW Clone B upon resume.
pub const VTX_ZYGOTE_CLONE_B_ID: u32 = 0x4242_4242;

/// Banner emitted to `/dev/console` immediately before the Ring-3 zygote checkpoint `VMCALL`.
pub const VTX_ZYGOTE_CHECKPOINT_BANNER: &str = "CRANOS_VTX_ZYGOTE_CHECKPOINT\n";

/// Prefix emitted by each resumed CoW clone before `<clone_id_hex>:<mutated_hex>\n`.
pub const VTX_ZYGOTE_CLONE_PREFIX: &str = "CRANOS_VTX_CLONE_OK=";

/// Binary magic header for [`VtxZygoteSnapshot`] (`CRNVTXZ1`).
pub const VTX_ZYGOTE_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXZ1";

/// Binary format version for [`VtxZygoteSnapshot`].
pub const VTX_ZYGOTE_SNAPSHOT_VERSION: u32 = 1;

/// Maximum number of guest shadow MSR entries stored in a [`VtxZygoteSnapshot`].
pub const VTX_ZYGOTE_MAX_SHADOW_MSRS: usize = 256;

/// Computes the expected mutated buffer value (`sentinel ^ clone_id`) for a resumed clone.
pub const fn expected_clone_mutated(sentinel: u64, clone_id: u32) -> u64 {
    sentinel ^ (clone_id as u64)
}

/// Formats the exact line each resumed CoW clone prints to `ttyS0`.
pub fn expected_clone_banner(clone_id: u32, mutated: u64) -> String {
    format!(
        "{}{:08x}:{:08x}\n",
        VTX_ZYGOTE_CLONE_PREFIX, clone_id, mutated as u32
    )
}

// ============================================================================
// Static 64-bit Ring-3 Linux Zygote `/init` ELF & Newc CPIO Initramfs Builder
// ============================================================================

/// Builds a tiny static x86-64 Linux ELF `/init` executable implementing the two-phase
/// Ring-3 zygote checkpoint and dual-clone CoW mutation protocol.
pub fn build_vtx_zygote_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let ckpt_msg = VTX_ZYGOTE_CHECKPOINT_BANNER.as_bytes();
    let clone_prefix = VTX_ZYGOTE_CLONE_PREFIX.as_bytes();
    let clone_line_len = (clone_prefix.len() + 8 + 1 + 8 + 1) as u32;

    let mut code = Vec::with_capacity(320);

    // 1. Pre-checkpoint: initialize `[0x0040_1000] = VTX_ZYGOTE_SENTINEL` and touch format buffer
    //    so Linux allocates & maps the private anonymous RW page before the checkpoint trap.
    code.push(0xBB);
    code.extend_from_slice(&(VTX_ZYGOTE_BUF_VA as u32).to_le_bytes()); // mov ebx, 0x00401000
    code.extend_from_slice(&[0x48, 0xC7, 0x03]); // mov qword ptr [rbx], imm32 (sign-ext)
    code.extend_from_slice(&(VTX_ZYGOTE_SENTINEL as u32).to_le_bytes());
    code.extend_from_slice(&[0xC6, 0x43, 0x20, 0x00]); // mov byte ptr [rbx + 0x20], 0

    // SYS_write(1, ckpt_msg, ckpt_msg.len())
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (SYS_write)
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1 (stdout)
    code.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]); // lea rsi, [rip+disp32]
    let ckpt_lea_disp = code.len() - 4;
    let ckpt_lea_next = code.len();
    code.push(0xBA);
    code.extend_from_slice(&(ckpt_msg.len() as u32).to_le_bytes()); // mov edx, len
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    // SYS_ioctl(1, TCSBRK=0x5409, 1) -> drain ttyS0 before checkpointing
    code.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 16 (SYS_ioctl)
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]); // mov esi, 0x5409 (TCSBRK)
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    // Checkpoint VMCALL: rax = VTX_ZYGOTE_VMCALL_READY, rdi = buf_va, rsi = [buf_va], rdx = 0
    code.push(0xB8);
    code.extend_from_slice(&(VTX_ZYGOTE_VMCALL_READY as u32).to_le_bytes()); // mov eax, READY
    code.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    code.extend_from_slice(&[0x48, 0x8B, 0x33]); // mov rsi, qword ptr [rbx]
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall

    // 2. Post-resume inside each forked CoW clone:
    //    `eax` carries the hypervisor-injected 32-bit `clone_id`.
    code.extend_from_slice(&[0x41, 0x89, 0xC4]); // mov r12d, eax  (clone_id, zero-extended)
    code.extend_from_slice(&[0x4C, 0x8B, 0x2B]); // mov r13, qword ptr [rbx] (observed pre-write)
    code.extend_from_slice(&[0x4D, 0x89, 0xEE]); // mov r14, r13
    code.extend_from_slice(&[0x4D, 0x31, 0xE6]); // xor r14, r12   (mutated = sentinel ^ clone_id)
    code.extend_from_slice(&[0x4C, 0x89, 0x33]); // mov qword ptr [rbx], r14 (triggers EPT CoW!)
    code.extend_from_slice(&[0x4C, 0x8B, 0x33]); // mov r14, qword ptr [rbx] (readback private page)

    // Format "CRANOS_VTX_CLONE_OK=<r12d:08x>:<r14d:08x>\n" at [rbx + 0x20..].
    code.extend_from_slice(&[0x48, 0x8D, 0x7B, 0x20]); // lea rdi, [rbx + 0x20]
    code.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]); // lea rsi, [rip+disp32]
    let pfx_lea_disp = code.len() - 4;
    let pfx_lea_next = code.len();
    code.push(0xB9);
    code.extend_from_slice(&(clone_prefix.len() as u32).to_le_bytes()); // mov ecx, 20
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb

    code.extend_from_slice(&[0x44, 0x89, 0xE0]); // mov eax, r12d
    code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]); // call write_hex8
    let call1_disp = code.len() - 4;
    let call1_next = code.len();

    code.extend_from_slice(&[0xC6, 0x07, b':']); // mov byte ptr [rdi], ':'
    code.extend_from_slice(&[0x48, 0xFF, 0xC7]); // inc rdi

    code.extend_from_slice(&[0x44, 0x89, 0xF0]); // mov eax, r14d
    code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]); // call write_hex8
    let call2_disp = code.len() - 4;
    let call2_next = code.len();

    code.extend_from_slice(&[0xC6, 0x07, b'\n']); // mov byte ptr [rdi], '\n'

    // SYS_write(1, rbx + 0x20, clone_line_len)
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (SYS_write)
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0x48, 0x8D, 0x73, 0x20]); // lea rsi, [rbx + 0x20]
    code.push(0xBA);
    code.extend_from_slice(&clone_line_len.to_le_bytes()); // mov edx, 38
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    // SYS_ioctl(1, TCSBRK=0x5409, 1) -> drain ttyS0 before DONE VMCALL
    code.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // mov eax, 16 (SYS_ioctl)
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]); // mov esi, 0x5409 (TCSBRK)
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0x0F, 0x05]); // syscall

    // Completion VMCALL: rax = DONE, rdi = clone_id, rsi = mutated, rdx = observed_before
    code.push(0xB8);
    code.extend_from_slice(&(VTX_ZYGOTE_VMCALL_DONE as u32).to_le_bytes()); // mov eax, DONE
    code.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
    code.extend_from_slice(&[0x4C, 0x89, 0xF6]); // mov rsi, r14
    code.extend_from_slice(&[0x4C, 0x89, 0xEA]); // mov rdx, r13
    code.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    code.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    // Helper subroutine `write_hex8`: formats `eax` as 8 lowercase hex ASCII bytes at `[rdi]`.
    let write_hex8_off = code.len();
    code.extend_from_slice(&[0xB9, 0x08, 0x00, 0x00, 0x00]); // mov ecx, 8
    let loop_start = code.len();
    code.extend_from_slice(&[0xC1, 0xC0, 0x04]); // rol eax, 4
    code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
    code.extend_from_slice(&[0x83, 0xE2, 0x0F]); // and edx, 0x0F
    code.extend_from_slice(&[0x80, 0xFA, 0x0A]); // cmp dl, 10
    code.extend_from_slice(&[0x72, 0x03]); // jb +3
    code.extend_from_slice(&[0x80, 0xC2, 0x27]); // add dl, 'a' - 10 - '0'
    code.extend_from_slice(&[0x80, 0xC2, 0x30]); // add dl, '0'
    code.extend_from_slice(&[0x88, 0x17]); // mov byte ptr [rdi], dl
    code.extend_from_slice(&[0x48, 0xFF, 0xC7]); // inc rdi
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_next = code.len() + 2;
    let jnz_rel = ((loop_start as isize) - (jnz_next as isize)) as i8;
    code.extend_from_slice(&[0x75, jnz_rel as u8]); // jnz .loop
    code.push(0xC3); // ret

    // Read-only strings appended after `write_hex8`.
    let ckpt_msg_off = code.len();
    code.extend_from_slice(ckpt_msg);
    let clone_prefix_off = code.len();
    code.extend_from_slice(clone_prefix);

    // Patch RIP-relative string references and relative calls.
    let patch_rel32 = |buf: &mut [u8], disp_off: usize, next_ip: usize, target: usize| {
        let rel = ((target as isize) - (next_ip as isize)) as i32;
        buf[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    };
    patch_rel32(&mut code, ckpt_lea_disp, ckpt_lea_next, ckpt_msg_off);
    patch_rel32(&mut code, pfx_lea_disp, pfx_lea_next, clone_prefix_off);
    patch_rel32(&mut code, call1_disp, call1_next, write_hex8_off);
    patch_rel32(&mut code, call2_disp, call2_next, write_hex8_off);

    let total_len = (CODE_OFF + code.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // 64-byte ELF64 header (ET_EXEC, EM_X86_64, entry = BASE_VADDR + CODE_OFF).
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    elf.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes()); // e_entry
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes()); // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes()); // e_phnum
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx

    // PT_LOAD #0: RX code + read-only strings at 0x0040_0000.
    elf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&total_len.to_le_bytes()); // p_filesz
    elf.extend_from_slice(&total_len.to_le_bytes()); // p_memsz
    elf.extend_from_slice(&PAGE_4K.to_le_bytes()); // p_align

    // PT_LOAD #1: zero-initialized RW page at VTX_ZYGOTE_BUF_VA (0x0040_1000..0x0040_2000).
    elf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf.extend_from_slice(&6u32.to_le_bytes()); // p_flags = PF_R | PF_W
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset (aligned mod 4K with p_vaddr)
    elf.extend_from_slice(&VTX_ZYGOTE_BUF_VA.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&VTX_ZYGOTE_BUF_VA.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_filesz = 0 (BSS)
    elf.extend_from_slice(&PAGE_4K.to_le_bytes()); // p_memsz = 4096
    elf.extend_from_slice(&PAGE_4K.to_le_bytes()); // p_align

    elf.extend_from_slice(&code);
    elf
}

/// Builds a minimal SVR4 `070701` newc CPIO initramfs containing `/dev`, `/dev/console` (`c 5 1`),
/// and the static x86-64 zygote `/init` ELF built by [`build_vtx_zygote_init_elf`].
pub fn build_vtx_zygote_initramfs() -> Vec<u8> {
    build_vtx_initramfs_with_init(&build_vtx_zygote_init_elf())
}

// ============================================================================
// CRC32-Verified Full Warm Linux Zygote Snapshot (`CRNVTXZ1`)
// ============================================================================

/// Guest `SYSCALL`/`SYSRET` and `SWAPGS` MSRs not automatically stored in the Intel VMCS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxSyscallMsrState {
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub kernel_gs_base: u64,
}

/// Error decoding or validating a [`VtxZygoteSnapshot`] (`CRNVTXZ1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VtxZygoteSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    TooManyShadowMsrs(usize),
    InvalidCheckpointCpl(u8),
    InvalidVcpuSnapshot(VtxSnapshotError),
    InvalidDeviceBusSnapshot(VtxDeviceSnapshotError),
    InvalidVirtioSnapshot(VtxVirtioSnapshotError),
}

/// Decoded nested sub-snapshots produced by [`VtxZygoteSnapshot::validate_sub_blobs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxZygoteDecodedParts {
    pub vcpu: VtxGuestSnapshot,
    pub device_bus: VtxDeviceBusSnapshot,
    pub virtio_blk: VtxVirtioBlkSnapshot,
}

/// Complete CRC32-protected snapshot (`CRNVTXZ1`) of a warm Ring-3 Linux Intel VT-x zygote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxZygoteSnapshot {
    pub vcpu_snapshot_blob: Vec<u8>,
    pub device_bus_blob: Vec<u8>,
    pub pic_uart_ext: VtxPicUartExtState,
    pub virtio_blk_blob: Vec<u8>,
    pub syscall_msrs: VtxSyscallMsrState,
    pub shadow_msrs: Vec<(u32, u64)>,
    pub checkpoint_buf_va: u64,
    pub checkpoint_buf_gpa: u64,
    pub checkpoint_sentinel: u64,
    pub checkpoint_cpl: u8,
}

impl VtxZygoteSnapshot {
    /// Serializes this zygote snapshot into the `CRNVTXZ1` wire format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let cap = 160
            + self.vcpu_snapshot_blob.len()
            + self.device_bus_blob.len()
            + self.virtio_blk_blob.len()
            + self.shadow_msrs.len() * 12;
        let mut payload = Vec::with_capacity(cap);
        let push_blob = |dst: &mut Vec<u8>, blob: &[u8]| {
            dst.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            dst.extend_from_slice(blob);
        };

        push_blob(&mut payload, &self.vcpu_snapshot_blob);
        push_blob(&mut payload, &self.device_bus_blob);
        push_blob(&mut payload, &self.virtio_blk_blob);

        payload.push(self.pic_uart_ext.master_icw_total);
        payload.push(self.pic_uart_ext.slave_icw_total);
        payload.push(self.pic_uart_ext.master_vec_base);
        payload.push(self.pic_uart_ext.slave_vec_base);
        payload.extend_from_slice(&self.pic_uart_ext.pic_irr.to_le_bytes());
        payload.extend_from_slice(&self.pic_uart_ext.pic_isr.to_le_bytes());
        payload.push(u8::from(self.pic_uart_ext.uart_fifo_enabled));
        payload.push(u8::from(self.pic_uart_ext.uart_thr_irq_pending));
        payload.push(self.checkpoint_cpl);
        payload.push(0); // reserved padding

        for v in [
            self.syscall_msrs.star,
            self.syscall_msrs.lstar,
            self.syscall_msrs.cstar,
            self.syscall_msrs.fmask,
            self.syscall_msrs.kernel_gs_base,
            self.checkpoint_buf_va,
            self.checkpoint_buf_gpa,
            self.checkpoint_sentinel,
        ] {
            payload.extend_from_slice(&v.to_le_bytes());
        }

        payload.extend_from_slice(&(self.shadow_msrs.len() as u32).to_le_bytes());
        for &(msr, val) in &self.shadow_msrs {
            payload.extend_from_slice(&msr.to_le_bytes());
            payload.extend_from_slice(&val.to_le_bytes());
        }

        let mut out = Vec::with_capacity(20 + payload.len() + 4);
        out.extend_from_slice(&VTX_ZYGOTE_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_ZYGOTE_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved flags
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXZ1` binary zygote snapshot fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxZygoteSnapshotError> {
        if bytes.len() < 24 {
            return Err(VtxZygoteSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_ZYGOTE_SNAPSHOT_MAGIC {
            return Err(VtxZygoteSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_ZYGOTE_SNAPSHOT_VERSION {
            return Err(VtxZygoteSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if bytes.len() != 20 + payload_len + 4 {
            return Err(VtxZygoteSnapshotError::LengthMismatch);
        }
        let expected_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        let actual_crc = crc32_ieee(&bytes[..bytes.len() - 4]);
        if expected_crc != actual_crc {
            return Err(VtxZygoteSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let p = &bytes[20..20 + payload_len];
        let mut cur = 0usize;
        let read_u8 = |cur: &mut usize| -> Result<u8, VtxZygoteSnapshotError> {
            let b = *p.get(*cur).ok_or(VtxZygoteSnapshotError::LengthMismatch)?;
            *cur += 1;
            Ok(b)
        };
        let read_u16 = |cur: &mut usize| -> Result<u16, VtxZygoteSnapshotError> {
            let s = p
                .get(*cur..*cur + 2)
                .ok_or(VtxZygoteSnapshotError::LengthMismatch)?;
            *cur += 2;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        };
        let read_u32 = |cur: &mut usize| -> Result<u32, VtxZygoteSnapshotError> {
            let s = p
                .get(*cur..*cur + 4)
                .ok_or(VtxZygoteSnapshotError::LengthMismatch)?;
            *cur += 4;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |cur: &mut usize| -> Result<u64, VtxZygoteSnapshotError> {
            let s = p
                .get(*cur..*cur + 8)
                .ok_or(VtxZygoteSnapshotError::LengthMismatch)?;
            *cur += 8;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let read_blob = |cur: &mut usize| -> Result<Vec<u8>, VtxZygoteSnapshotError> {
            let len = read_u32(cur)? as usize;
            let s = p
                .get(*cur..*cur + len)
                .ok_or(VtxZygoteSnapshotError::LengthMismatch)?;
            *cur += len;
            Ok(s.to_vec())
        };

        let vcpu_snapshot_blob = read_blob(&mut cur)?;
        let device_bus_blob = read_blob(&mut cur)?;
        let virtio_blk_blob = read_blob(&mut cur)?;

        let master_icw_total = read_u8(&mut cur)?;
        let slave_icw_total = read_u8(&mut cur)?;
        let master_vec_base = read_u8(&mut cur)?;
        let slave_vec_base = read_u8(&mut cur)?;
        let pic_irr = read_u16(&mut cur)?;
        let pic_isr = read_u16(&mut cur)?;
        let uart_fifo_enabled = read_u8(&mut cur)? != 0;
        let uart_thr_irq_pending = read_u8(&mut cur)? != 0;
        let checkpoint_cpl = read_u8(&mut cur)?;
        let _reserved = read_u8(&mut cur)?;
        if checkpoint_cpl > 3 {
            return Err(VtxZygoteSnapshotError::InvalidCheckpointCpl(checkpoint_cpl));
        }

        let syscall_msrs = VtxSyscallMsrState {
            star: read_u64(&mut cur)?,
            lstar: read_u64(&mut cur)?,
            cstar: read_u64(&mut cur)?,
            fmask: read_u64(&mut cur)?,
            kernel_gs_base: read_u64(&mut cur)?,
        };
        let checkpoint_buf_va = read_u64(&mut cur)?;
        let checkpoint_buf_gpa = read_u64(&mut cur)?;
        let checkpoint_sentinel = read_u64(&mut cur)?;

        let msr_count = read_u32(&mut cur)? as usize;
        if msr_count > VTX_ZYGOTE_MAX_SHADOW_MSRS {
            return Err(VtxZygoteSnapshotError::TooManyShadowMsrs(msr_count));
        }
        let mut shadow_msrs = Vec::with_capacity(msr_count);
        for _ in 0..msr_count {
            let msr = read_u32(&mut cur)?;
            let val = read_u64(&mut cur)?;
            shadow_msrs.push((msr, val));
        }
        if cur != p.len() {
            return Err(VtxZygoteSnapshotError::LengthMismatch);
        }

        Ok(Self {
            vcpu_snapshot_blob,
            device_bus_blob,
            pic_uart_ext: VtxPicUartExtState {
                master_icw_total,
                slave_icw_total,
                master_vec_base,
                slave_vec_base,
                pic_irr,
                pic_isr,
                uart_fifo_enabled,
                uart_thr_irq_pending,
            },
            virtio_blk_blob,
            syscall_msrs,
            shadow_msrs,
            checkpoint_buf_va,
            checkpoint_buf_gpa,
            checkpoint_sentinel,
            checkpoint_cpl,
        })
    }

    /// Decodes and CRC32-verifies all three nested sub-snapshots (`CRNVTXS1`, `CRNVTXD1`,
    /// and `CRNVTXV1`), rejecting any inner corruption fail-closed.
    pub fn validate_sub_blobs(&self) -> Result<VtxZygoteDecodedParts, VtxZygoteSnapshotError> {
        let vcpu = VtxGuestSnapshot::decode(&self.vcpu_snapshot_blob)
            .map_err(VtxZygoteSnapshotError::InvalidVcpuSnapshot)?;
        let device_bus = VtxDeviceBusSnapshot::decode(&self.device_bus_blob)
            .map_err(VtxZygoteSnapshotError::InvalidDeviceBusSnapshot)?;
        let virtio_blk = VtxVirtioBlkSnapshot::decode(&self.virtio_blk_blob)
            .map_err(VtxZygoteSnapshotError::InvalidVirtioSnapshot)?;
        Ok(VtxZygoteDecodedParts {
            vcpu,
            device_bus,
            virtio_blk,
        })
    }
}

// ============================================================================
// Dual-Clone EPT CoW Isolation Verdict
// ============================================================================

/// Per-clone execution telemetry collected when resuming a CoW fork from [`VtxZygoteSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxZygoteCloneOutcome {
    pub clone_id: u32,
    pub vpid: u16,
    pub done_cpl: u8,
    pub reported_clone_id: u64,
    pub reported_mutated: u64,
    pub observed_before: u64,
    pub resume_us: u64,
    pub exits: u32,
    pub cow_pages: usize,
    pub serial_out: String,
}

/// Verified isolation verdict over two CoW clones forked from the same warm Linux zygote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxZygoteIsolationVerdict {
    pub clone_a_ok: bool,
    pub clone_b_ok: bool,
    pub base_sentinel_preserved: bool,
    pub clone_b_observed_base_sentinel: bool,
    pub clone_a_isolated_from_b: bool,
    pub distinct_vpids: bool,
    pub all_passed: bool,
}

impl VtxZygoteIsolationVerdict {
    /// Evaluates end-to-end CoW memory isolation across `clone_a`, `clone_b`, and base RAM.
    pub fn evaluate(
        sentinel: u64,
        base_vpid: u16,
        base_sentinel_after_a: u64,
        base_sentinel_after_b: u64,
        clone_a: &VtxZygoteCloneOutcome,
        clone_b: &VtxZygoteCloneOutcome,
    ) -> Self {
        let exp_a = expected_clone_mutated(sentinel, clone_a.clone_id);
        let exp_b = expected_clone_mutated(sentinel, clone_b.clone_id);
        let banner_a = expected_clone_banner(clone_a.clone_id, exp_a);
        let banner_b = expected_clone_banner(clone_b.clone_id, exp_b);

        let clone_a_ok = clone_a.done_cpl == 3
            && clone_a.reported_clone_id == u64::from(clone_a.clone_id)
            && clone_a.reported_mutated == exp_a
            && clone_a.observed_before == sentinel
            && clone_a.cow_pages >= 1
            && clone_a.serial_out.contains(banner_a.trim_end());

        let clone_b_ok = clone_b.done_cpl == 3
            && clone_b.reported_clone_id == u64::from(clone_b.clone_id)
            && clone_b.reported_mutated == exp_b
            && clone_b.observed_before == sentinel
            && clone_b.cow_pages >= 1
            && clone_b.serial_out.contains(banner_b.trim_end());

        let base_sentinel_preserved =
            base_sentinel_after_a == sentinel && base_sentinel_after_b == sentinel;
        let clone_b_observed_base_sentinel = clone_b.observed_before == sentinel;
        let clone_a_isolated_from_b = clone_a.clone_id != clone_b.clone_id
            && clone_a.reported_mutated != clone_b.reported_mutated
            && clone_b.observed_before != clone_a.reported_mutated
            && clone_b_observed_base_sentinel
            && base_sentinel_preserved;

        // When VPID is supported (`!= 0`), require all three vCPUs to use distinct VPIDs.
        let distinct_vpids = if base_vpid == 0 && clone_a.vpid == 0 && clone_b.vpid == 0 {
            true
        } else {
            clone_a.vpid != 0
                && clone_b.vpid != 0
                && clone_a.vpid != clone_b.vpid
                && clone_a.vpid != base_vpid
                && clone_b.vpid != base_vpid
        };

        let all_passed = clone_a_ok
            && clone_b_ok
            && base_sentinel_preserved
            && clone_b_observed_base_sentinel
            && clone_a_isolated_from_b
            && distinct_vpids;

        Self {
            clone_a_ok,
            clone_b_ok,
            base_sentinel_preserved,
            clone_b_observed_base_sentinel,
            clone_a_isolated_from_b,
            distinct_vpids,
            all_passed,
        }
    }
}
