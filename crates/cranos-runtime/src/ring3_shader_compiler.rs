//! Standalone Ring-3 trusted shader compiler contract, policy bounds, static fault/isolation
//! ELF64 probe builders, and zero-`format!` telemetry encoders.
//!
//! Replaces the ephemeral Linux `CRWS0001` NAK builder guest with a standalone Ring-3 native
//! `HeadlessProcess` (`x86_64-unknown-cranos`, `INT 0x81`) running the pinned Mesa `26.0.1`
//! `cranos-nak-compile.elf` behind the unchanged `/gpu/compile_wgsl` and `/gpu/compile_spirv`
//! endpoints with zero Linux guest boots and bit-exact `CRNP` v2 hash parity.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::kernel_gpu_vulkan_livewin_hotpath::{push_bool, push_hex_u64_0x16, write_u64_dec_into};
use crate::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, fnv1a64, is_supported_sm, parse_crnv,
};
use crate::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, WgslPipelineError, json_escape_into,
    validate_entry_identifier, validate_spirv_binary,
};
use crate::worker::{
    MAX_SPAWN_DEPTH, WORKER_IMAGE_START, WORKER_PAGE, WORKER_STACK_LEN, encode_spawn_request,
};

/// Default dynamic memory ceiling for one standalone Ring-3 NAK compilation (128 MiB).
pub const RING3_NAK_DEFAULT_MEMORY_LIMIT: usize = 128 << 20;
/// Minimum allowed Ring-3 NAK memory limit (32 MiB — covers ELF + stack + NIR/NAK heap).
pub const RING3_NAK_MIN_MEMORY_LIMIT: usize = 32 << 20;
/// Maximum allowed Ring-3 NAK memory limit (256 MiB).
pub const RING3_NAK_MAX_MEMORY_LIMIT: usize = 256 << 20;
/// Default CPU/wall timeout for one standalone Ring-3 NAK compilation (15 seconds).
pub const RING3_NAK_DEFAULT_TIMEOUT_NS: u64 = 15_000_000_000;
/// Minimum allowed timeout (50 ms — also used by the infinite-loop preemption self-test).
pub const RING3_NAK_MIN_TIMEOUT_NS: u64 = 50_000_000;
/// Maximum allowed timeout (60 seconds).
pub const RING3_NAK_MAX_TIMEOUT_NS: u64 = 60_000_000_000;
/// Maximum files inside the isolated in-memory compiler workspace (`stage.spv` + `stage.crnv`).
pub const RING3_NAK_MAX_WS_FILES: usize = 8;
/// Maximum aggregate byte size of the isolated in-memory compiler workspace (16 MiB).
pub const RING3_NAK_MAX_WS_BYTES: usize = 16 << 20;
/// Maximum accepted SPIR-V input size (4 MiB).
pub const RING3_NAK_MAX_SPIRV_BYTES: usize = 4 << 20;
/// Maximum accepted compiled `CRNV` output size (4 MiB).
pub const RING3_NAK_MAX_CRNV_BYTES: usize = 4 << 20;
/// Maximum accepted standalone Ring-3 compiler ELF size on disk (64 MiB).
pub const RING3_NAK_MAX_ELF_BYTES: usize = 64 << 20;
/// Bounded cooperative slice duration per kernel step (20 ms).
pub const RING3_NAK_SLICE_MS: u64 = 20;
/// Spawn depth passed to `HeadlessProcess` so `SYS_SPAWN_WAIT` fails closed with `-ELOOP`.
pub const RING3_NAK_NO_SPAWN_DEPTH: u8 = MAX_SPAWN_DEPTH - 1;
/// In-memory workspace relative path for the read-only SPIR-V input.
pub const RING3_NAK_INPUT_PATH: &str = "stage.spv";
/// In-memory workspace relative path for the compiled `CRNV` output.
pub const RING3_NAK_OUTPUT_PATH: &str = "stage.crnv";

/// Ordered offline artifact locations probed for the standalone Ring-3 Mesa `26.0.1` compiler ELF.
/// Staging the ELF on the ESP or offline shader/toolchain volume keeps `cranos.efi` unbloated.
pub const RING3_NAK_CANDIDATE_PATHS: [&str; 5] = [
    "/EFI/cranos/NAK_COMP.ELF",
    "vol0:/boot/cranos-nak-compile.elf",
    "vol1:/boot/cranos-nak-compile.elf",
    "vol0:/usr/bin/cranos-nak-compile.elf",
    "vol1:/usr/bin/cranos-nak-compile.elf",
];

/// Resource isolation policy for a standalone Ring-3 NAK shader compilation run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3CompilerPolicy {
    pub memory_limit: usize,
    pub stack_len: usize,
    pub timeout_ns: u64,
    pub max_ws_files: usize,
    pub max_ws_bytes: usize,
    pub max_spirv_bytes: usize,
    pub max_crnv_bytes: usize,
}

impl Default for Ring3CompilerPolicy {
    fn default() -> Self {
        Self {
            memory_limit: RING3_NAK_DEFAULT_MEMORY_LIMIT,
            stack_len: WORKER_STACK_LEN,
            timeout_ns: RING3_NAK_DEFAULT_TIMEOUT_NS,
            max_ws_files: RING3_NAK_MAX_WS_FILES,
            max_ws_bytes: RING3_NAK_MAX_WS_BYTES,
            max_spirv_bytes: RING3_NAK_MAX_SPIRV_BYTES,
            max_crnv_bytes: RING3_NAK_MAX_CRNV_BYTES,
        }
    }
}

impl Ring3CompilerPolicy {
    /// Returns a clamped copy obeying all hard upper and lower safety ceilings.
    pub const fn clamped(self) -> Self {
        let mem = if self.memory_limit < RING3_NAK_MIN_MEMORY_LIMIT {
            RING3_NAK_MIN_MEMORY_LIMIT
        } else if self.memory_limit > RING3_NAK_MAX_MEMORY_LIMIT {
            RING3_NAK_MAX_MEMORY_LIMIT
        } else {
            self.memory_limit
        };
        let timeout = if self.timeout_ns < RING3_NAK_MIN_TIMEOUT_NS {
            RING3_NAK_MIN_TIMEOUT_NS
        } else if self.timeout_ns > RING3_NAK_MAX_TIMEOUT_NS {
            RING3_NAK_MAX_TIMEOUT_NS
        } else {
            self.timeout_ns
        };
        let ws_files = if self.max_ws_files < 2 {
            2
        } else if self.max_ws_files > RING3_NAK_MAX_WS_FILES {
            RING3_NAK_MAX_WS_FILES
        } else {
            self.max_ws_files
        };
        let ws_bytes = if self.max_ws_bytes < (1 << 20) {
            1 << 20
        } else if self.max_ws_bytes > RING3_NAK_MAX_WS_BYTES {
            RING3_NAK_MAX_WS_BYTES
        } else {
            self.max_ws_bytes
        };
        Self {
            memory_limit: mem,
            stack_len: WORKER_STACK_LEN,
            timeout_ns: timeout,
            max_ws_files: ws_files,
            max_ws_bytes: ws_bytes,
            max_spirv_bytes: RING3_NAK_MAX_SPIRV_BYTES,
            max_crnv_bytes: RING3_NAK_MAX_CRNV_BYTES,
        }
    }
}

/// Validated standalone Ring-3 NAK compiler invocation arguments and workspace contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring3CompilerInvocationPlan {
    pub target_sm: u32,
    pub stage: ShaderStage,
    pub args: Vec<String>,
    pub policy: Ring3CompilerPolicy,
}

impl Ring3CompilerInvocationPlan {
    /// Validates `target_sm`, `stage`, `entry`, and `spirv`, producing canonical `argv` for
    /// `cranos-nak-compile.elf` operating strictly inside the in-memory `Workspace`.
    pub fn plan(
        target_sm: u32,
        stage: ShaderStage,
        entry: &str,
        spirv: &[u8],
        policy: Ring3CompilerPolicy,
    ) -> Result<Self, WgslPipelineError> {
        if !is_supported_sm(target_sm) {
            return Err(WgslPipelineError::UnsupportedSm(target_sm));
        }
        validate_entry_identifier(entry)?;
        let clamped = policy.clamped();
        if spirv.len() > clamped.max_spirv_bytes {
            return Err(WgslPipelineError::InvalidSpirvLength { bytes: spirv.len() });
        }
        validate_spirv_binary(spirv, None, None, ShaderCompilePolicy::Standard)?;

        let mut sm_str = String::with_capacity(4);
        write_u64_dec_into(&mut sm_str, u64::from(target_sm));
        let args = vec![
            String::from("cranos-nak-compile"),
            String::from("--sm"),
            sm_str,
            String::from("--stage"),
            String::from(stage.nak_arg()),
            String::from("--entry"),
            String::from(entry),
            String::from("--crnv"),
            String::from(RING3_NAK_OUTPUT_PATH),
            String::from(RING3_NAK_INPUT_PATH),
        ];
        Ok(Self {
            target_sm,
            stage,
            args,
            policy: clamped,
        })
    }
}

/// Deterministic `CRNV` v1 + `CRNP` v2 hash digest for bit-exact differential verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnpParityDigest {
    pub crnv_bytes: usize,
    pub crnv_fnv1a64: u64,
    pub crnp_bytes: usize,
    pub crnp_fnv1a64: u64,
}

/// Computes the exact `CRNV` v1 and `CRNP` v2 archive digests matching `bind_session_shader_into`.
pub fn compute_session_crnp_digest(
    target_sm: u32,
    compiler_id: u64,
    wgsl_hash: u64,
    naga_hash: Option<u64>,
    entry: &str,
    crnv: &[u8],
) -> Option<CrnpParityDigest> {
    let parsed = parse_crnv(crnv)?;
    if parsed.sm != target_sm {
        return None;
    }
    let entry_hash = fnv1a64(entry.as_bytes());
    let primary_key = CrnpStageKey {
        source_hash: wgsl_hash,
        overrides_hash: 0,
        entry_hash,
    };
    let mut entries = [(primary_key, crnv); 2];
    let mut count = 1usize;
    if let Some(nh) = naga_hash
        && nh != wgsl_hash
    {
        entries[1] = (
            CrnpStageKey {
                source_hash: nh,
                overrides_hash: 0,
                entry_hash,
            },
            crnv,
        );
        count = 2;
    }
    let crnp = encode_crnp_v2_pack(target_sm, compiler_id, &entries[..count]);
    Some(CrnpParityDigest {
        crnv_bytes: crnv.len(),
        crnv_fnv1a64: fnv1a64(crnv),
        crnp_bytes: crnp.len(),
        crnp_fnv1a64: fnv1a64(&crnp),
    })
}

/// Categories of standalone Ring-3 isolation, fault, and timeout recovery probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ring3FaultProbeKind {
    /// Executes `ud2` (`#UD`, vector 6) and verifies clean fault capture with 0 leaked pages.
    Ud2,
    /// Dereferences address `0` (`#PF`, vector 14) and verifies clean fault capture with 0 leaks.
    NullDeref,
    /// Spins in `jmp $` and verifies LAPIC preemption timeout (vector `0x40`) with 0 leaks.
    InfiniteLoop,
    /// Calls `SYS_OPEN("../etc/passwd")` and verifies kernel denies path escape (`< 0`).
    PathEscapeOpen,
    /// Calls `SYS_DRV_OP` without driver grants and verifies kernel denies with `-EACCES`.
    ForbiddenDrvOp,
    /// Calls `SYS_SPAWN_WAIT` at `RING3_NAK_NO_SPAWN_DEPTH` and verifies kernel denies with `-ELOOP`.
    ForbiddenSpawn,
}

impl Ring3FaultProbeKind {
    /// All six fault/timeout/isolation probe variants in canonical execution order.
    pub const ALL: [Self; 6] = [
        Self::Ud2,
        Self::NullDeref,
        Self::InfiniteLoop,
        Self::PathEscapeOpen,
        Self::ForbiddenDrvOp,
        Self::ForbiddenSpawn,
    ];

    /// Stable machine-readable probe name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ud2 => "ud2_fault",
            Self::NullDeref => "null_deref_pf",
            Self::InfiniteLoop => "infinite_loop_timeout",
            Self::PathEscapeOpen => "path_escape_open_denied",
            Self::ForbiddenDrvOp => "forbidden_drv_op_denied",
            Self::ForbiddenSpawn => "forbidden_spawn_denied",
        }
    }
}

/// Builds a minimal, static, strict-`W^X`, 2-segment `x86_64-unknown-cranos` ELF64 binary at
/// `WORKER_IMAGE_START` exercising `kind` inside `HeadlessProcess`.
pub fn build_ring3_fault_elf(kind: Ring3FaultProbeKind) -> Vec<u8> {
    const CODE_FILE_OFF: usize = WORKER_PAGE;
    const DATA_FILE_OFF: usize = 2 * WORKER_PAGE;
    const CODE_VA: u64 = WORKER_IMAGE_START;
    const DATA_VA: u64 = WORKER_IMAGE_START + (2 * WORKER_PAGE as u64);
    const PAYLOAD_OFF: usize = 0x100;

    let mut elf = vec![0u8; 3 * WORKER_PAGE];

    // ELF64 header (64 bytes): ET_EXEC, EM_X86_64, entry = CODE_VA, 2 PHDRs at offset 64.
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&CODE_VA.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

    // PHDR 0: RX code/rodata segment at CODE_VA (1 page).
    write_phdr(
        &mut elf[64..120],
        5, // PF_R | PF_X
        CODE_FILE_OFF as u64,
        CODE_VA,
        WORKER_PAGE as u64,
        WORKER_PAGE as u64,
    );
    // PHDR 1: RW NX data segment at DATA_VA (1 page, separated by 1 unmapped guard page).
    write_phdr(
        &mut elf[120..176],
        6, // PF_R | PF_W
        DATA_FILE_OFF as u64,
        DATA_VA,
        WORKER_PAGE as u64,
        WORKER_PAGE as u64,
    );

    let code = &mut elf[CODE_FILE_OFF..CODE_FILE_OFF + WORKER_PAGE];
    match kind {
        Ring3FaultProbeKind::Ud2 => {
            // ud2
            code[..2].copy_from_slice(&[0x0F, 0x0B]);
        }
        Ring3FaultProbeKind::NullDeref => {
            // xor eax, eax; mov rax, [rax]; ret
            code[..6].copy_from_slice(&[0x31, 0xC0, 0x48, 0x8B, 0x00, 0xC3]);
        }
        Ring3FaultProbeKind::InfiniteLoop => {
            // jmp $
            code[..2].copy_from_slice(&[0xEB, 0xFE]);
        }
        Ring3FaultProbeKind::PathEscapeOpen => {
            let path = b"../etc/passwd";
            code[PAYLOAD_OFF..PAYLOAD_OFF + path.len()].copy_from_slice(path);
            let insns: [u8; 44] = [
                // 00: lea rdi, [rip + 0xF9] -> CODE_VA + 0x100
                0x48, 0x8D, 0x3D, 0xF9, 0x00, 0x00, 0x00, // 07: mov esi, 13
                0xBE, 0x0D, 0x00, 0x00, 0x00, // 0C: xor edx, edx (O_RDONLY)
                0x31, 0xD2, // 0E: mov eax, 4 (SYS_OPEN)
                0xB8, 0x04, 0x00, 0x00, 0x00, // 13: int 0x81
                0xCD, 0x81, // 15: test rax, rax
                0x48, 0x85, 0xC0, // 18: sets dil (1 when rax < 0, i.e., denied)
                0x40, 0x0F, 0x98, 0xC7, // 1C: movzx edi, dil
                0x40, 0x0F, 0xB6, 0xFF,
                // 20: xor edi, 1 (exit 0 when denied, 1 if unexpectedly allowed)
                0x83, 0xF7, 0x01, // 23: mov eax, 1 (SYS_EXIT)
                0xB8, 0x01, 0x00, 0x00, 0x00, // 28: int 0x81
                0xCD, 0x81, // 2A: ud2
                0x0F, 0x0B,
            ];
            code[..insns.len()].copy_from_slice(&insns);
        }
        Ring3FaultProbeKind::ForbiddenDrvOp => {
            let insns: [u8; 42] = [
                // 00: mov eax, 18 (SYS_DRV_OP)
                0xB8, 0x12, 0x00, 0x00, 0x00,
                // 05: xor edi, edi; xor esi, esi; xor edx, edx; xor r10d, r10d
                0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x45, 0x31, 0xD2,
                // 0E: int 0x81 -> expects -EACCES (-13 = 0xF3)
                0xCD, 0x81, // 10: cmp rax, -13
                0x48, 0x83, 0xF8, 0xF3, // 14: sete dil
                0x40, 0x0F, 0x94, 0xC7, // 18: movzx edi, dil
                0x40, 0x0F, 0xB6, 0xFF,
                // 1C: xor edi, 1 (exit 0 when denied with -EACCES)
                0x83, 0xF7, 0x01, // 1F: mov eax, 1 (SYS_EXIT)
                0xB8, 0x01, 0x00, 0x00, 0x00, // 24: int 0x81
                0xCD, 0x81, // 26: ud2
                0x0F, 0x0B, // padding
                0x90, 0x90,
            ];
            code[..insns.len()].copy_from_slice(&insns);
        }
        Ring3FaultProbeKind::ForbiddenSpawn => {
            let req = encode_spawn_request("stage.spv", &[], &[]);
            let req_len = req.len() as u32;
            code[PAYLOAD_OFF..PAYLOAD_OFF + req.len()].copy_from_slice(&req);
            // DATA_VA is CODE_VA + 0x2000 -> RIP-relative from after 12-byte sequence (`0x13`):
            // Let's compute exact RIP-relative offsets cleanly:
            // 00..07 (7B): lea rdi, [rip + 0xF9] -> 0x07 + 0xF9 = 0x100 (req bytes)
            // 07..0C (5B): mov esi, req_len
            // 0C..13 (7B): lea rdx, [rip + 0x1FED] -> 0x13 + 0x1FED = 0x2000 (DATA_VA)
            // 13..19 (6B): mov r10d, 256 (41 BA 00 01 00 00)
            // 19..1E (5B): mov eax, 17 (SYS_SPAWN_WAIT)
            // 1E..20 (2B): int 0x81 -> expects -ELOOP (-40 = 0xD8)
            // 20..24 (4B): cmp rax, -40
            // 24..28 (4B): sete dil
            // 28..2C (4B): movzx edi, dil
            // 2C..2F (3B): xor edi, 1
            // 2F..34 (5B): mov eax, 1 (SYS_EXIT)
            // 34..36 (2B): int 0x81
            // 36..38 (2B): ud2
            let len_bytes = req_len.to_le_bytes();
            let insns: [u8; 56] = [
                0x48,
                0x8D,
                0x3D,
                0xF9,
                0x00,
                0x00,
                0x00,
                0xBE,
                len_bytes[0],
                len_bytes[1],
                len_bytes[2],
                len_bytes[3],
                0x48,
                0x8D,
                0x15,
                0xED,
                0x1F,
                0x00,
                0x00,
                0x41,
                0xBA,
                0x00,
                0x01,
                0x00,
                0x00,
                0xB8,
                0x11,
                0x00,
                0x00,
                0x00,
                0xCD,
                0x81,
                0x48,
                0x83,
                0xF8,
                0xD8,
                0x40,
                0x0F,
                0x94,
                0xC7,
                0x40,
                0x0F,
                0xB6,
                0xFF,
                0x83,
                0xF7,
                0x01,
                0xB8,
                0x01,
                0x00,
                0x00,
                0x00,
                0xCD,
                0x81,
                0x0F,
                0x0B,
            ];
            code[..insns.len()].copy_from_slice(&insns);
        }
    }

    elf
}

fn write_phdr(dst: &mut [u8], flags: u32, offset: u64, vaddr: u64, filesz: u64, memsz: u64) {
    dst[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    dst[4..8].copy_from_slice(&flags.to_le_bytes());
    dst[8..16].copy_from_slice(&offset.to_le_bytes());
    dst[16..24].copy_from_slice(&vaddr.to_le_bytes());
    dst[24..32].copy_from_slice(&vaddr.to_le_bytes());
    dst[32..40].copy_from_slice(&filesz.to_le_bytes());
    dst[40..48].copy_from_slice(&memsz.to_le_bytes());
    dst[48..56].copy_from_slice(&(WORKER_PAGE as u64).to_le_bytes());
}

/// Borrowed telemetry snapshot for `GET /gpu/compiler/status`.
#[derive(Clone, Copy, Debug)]
pub struct Ring3CompilerStatusView<'a> {
    pub installed: bool,
    pub source_path: &'a str,
    pub elf_bytes: usize,
    pub elf_fnv1a64: u64,
    pub runs: u64,
    pub succeeded: u64,
    pub faults: u64,
    pub timeouts: u64,
    pub last_cpu_ns: u64,
    pub last_peak_bytes: usize,
    pub last_syscalls: u64,
    pub linux_guest_boots: u64,
    pub ring3_allocated_bytes: usize,
    pub memory_limit: usize,
    pub timeout_ms: u64,
}

/// Writes `GET /gpu/compiler/status` JSON into `out` without `format!`.
pub fn write_ring3_compiler_status_json_into(out: &mut String, v: &Ring3CompilerStatusView<'_>) {
    out.clear();
    out.reserve(384 + v.source_path.len());
    out.push_str("{\"ok\":true,\"backend\":\"ring3_nak\",\"installed\":");
    push_bool(out, v.installed);
    out.push_str(",\"source_path\":\"");
    json_escape_into(v.source_path, out);
    out.push_str("\",\"elf_bytes\":");
    write_u64_dec_into(out, v.elf_bytes as u64);
    out.push_str(",\"elf_fnv1a64\":\"");
    push_hex_u64_0x16(out, v.elf_fnv1a64);
    out.push_str("\",\"runs\":");
    write_u64_dec_into(out, v.runs);
    out.push_str(",\"succeeded\":");
    write_u64_dec_into(out, v.succeeded);
    out.push_str(",\"faults\":");
    write_u64_dec_into(out, v.faults);
    out.push_str(",\"timeouts\":");
    write_u64_dec_into(out, v.timeouts);
    out.push_str(",\"last_cpu_ns\":");
    write_u64_dec_into(out, v.last_cpu_ns);
    out.push_str(",\"last_peak_bytes\":");
    write_u64_dec_into(out, v.last_peak_bytes as u64);
    out.push_str(",\"last_syscalls\":");
    write_u64_dec_into(out, v.last_syscalls);
    out.push_str(",\"linux_guest_boots\":");
    write_u64_dec_into(out, v.linux_guest_boots);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(out, v.ring3_allocated_bytes as u64);
    out.push_str(",\"memory_limit\":");
    write_u64_dec_into(out, v.memory_limit as u64);
    out.push_str(",\"timeout_ms\":");
    write_u64_dec_into(out, v.timeout_ms);
    out.push_str("}\n");
}

/// Summary view for `POST /gpu/compiler/selftest` Ring-3 fault/timeout/isolation containment proof.
#[derive(Clone, Copy, Debug)]
pub struct Ring3CompilerSelftestView {
    pub ok: bool,
    pub probes_passed: u32,
    pub probes_total: u32,
    pub ud2_vector: u64,
    pub pf_vector: u64,
    pub timeout_vector: u64,
    pub path_escape_denied: bool,
    pub drv_op_denied: bool,
    pub spawn_denied: bool,
    pub allocated_before: usize,
    pub allocated_after: usize,
    pub linux_guest_boots_before: u64,
    pub linux_guest_boots_after: u64,
}

/// Writes `POST /gpu/compiler/selftest` JSON into `out` without `format!`.
pub fn write_ring3_selftest_json_into(out: &mut String, v: &Ring3CompilerSelftestView) {
    out.clear();
    out.reserve(320);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"probes_passed\":");
    write_u64_dec_into(out, u64::from(v.probes_passed));
    out.push_str(",\"probes_total\":");
    write_u64_dec_into(out, u64::from(v.probes_total));
    out.push_str(",\"ud2_vector\":");
    write_u64_dec_into(out, v.ud2_vector);
    out.push_str(",\"pf_vector\":");
    write_u64_dec_into(out, v.pf_vector);
    out.push_str(",\"timeout_vector\":");
    write_u64_dec_into(out, v.timeout_vector);
    out.push_str(",\"path_escape_denied\":");
    push_bool(out, v.path_escape_denied);
    out.push_str(",\"drv_op_denied\":");
    push_bool(out, v.drv_op_denied);
    out.push_str(",\"spawn_denied\":");
    push_bool(out, v.spawn_denied);
    out.push_str(",\"allocated_before\":");
    write_u64_dec_into(out, v.allocated_before as u64);
    out.push_str(",\"allocated_after\":");
    write_u64_dec_into(out, v.allocated_after as u64);
    out.push_str(",\"zero_leaked_pages\":");
    push_bool(out, v.allocated_before == v.allocated_after);
    out.push_str(",\"linux_guest_boots_before\":");
    write_u64_dec_into(out, v.linux_guest_boots_before);
    out.push_str(",\"linux_guest_boots_after\":");
    write_u64_dec_into(out, v.linux_guest_boots_after);
    out.push_str(",\"zero_guest_boots\":");
    push_bool(out, v.linux_guest_boots_before == v.linux_guest_boots_after);
    out.push_str("}\n");
}
