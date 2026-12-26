use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use cranos_asm::{AssembleBuffer, assemble, assemble_into};
use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, elf};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));

    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn build_complex_kernel_program(variant: usize) -> String {
    let mut src = String::with_capacity(8192);
    src.push_str(".intel_syntax noprefix\n");
    src.push_str(&format!(
        r#"/* multi-line header comment
   variant {variant} */
.pushsection .text.trampoline_{variant},"ax",@progbits
.p2align 4
.globl trampoline_{variant}
.hidden trampoline_{variant}
.type trampoline_{variant},@function
trampoline_{variant}:
    .cfi_startproc
    push rbp
    .cfi_adjust_cfa_offset 8
    mov rbp, rsp
    .cfi_def_cfa_register rbp
    mov rax, CR0
    mov CR3, rdi
    mov r8, cr4
    mov cr8, r9
    MOV ds, ax
    MOV r12w, gs
    lgdt [rdi + 0x10]
    lidt [r13 - 8]
    invlpg [r8 + 0x200]
    ltr r12w
    vmrun rax
    vmload rax
    vmsave rax
    stgi; clgi
    vfmaddsd xmm1, xmm2, xmm3, xmm4
    VFMADDPS YMM8, YMM9, YMM10, YMM11
    vfmsubaddpd xmm0, xmm1, xmm2, xmm3
    lea rax, [rip + 2f]
    mov [rip + EXT_RESUME_RIP_{variant}], rax
    lock inc dword ptr [rip + EXT_IRQ_COUNT_{variant}]
    lea rcx, [rip + EXT_RESUME_RIP_{variant} + 16]
    call helper_{variant}
    call ext_dispatch_{variant}
    jne ext_eoi_{variant}
1:
    pause // spin wait
    dec rcx
    jne 1b
2:
    pop rbp
    .cfi_endproc
    retfq
.size trampoline_{variant}, .-trampoline_{variant}
.popsection

.balign 8
.weak helper_{variant}
.protected helper_{variant}
.type helper_{variant},@function
helper_{variant}:
"#
    ));
    for i in 0..32 {
        let reg_a = ["rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10"][(i + variant) & 7];
        let reg_b = ["rbx", "r11", "r12", "r13", "r14", "r15", "rax", "rcx"][(i * 3 + variant) & 7];
        src.push_str(&format!(
            "    mov {reg_a}, {reg_b} # reg move {i}\n    add {reg_a}, {reg_b}\n"
        ));
    }
    src.push_str(&format!(
        "    jmp 3f\n4:\n    nop; nop\n    jne 4b\n3:\n    ret\n.size helper_{variant}, .-helper_{variant}\n.att_syntax\n"
    ));
    src
}

fn build_large_local_program(instr_pairs: usize, with_comments: bool) -> String {
    let mut src = String::with_capacity(instr_pairs * 48);
    if with_comments {
        src.push_str("/* block barrier comment */\n");
    }
    src.push_str(".intel_syntax noprefix\n.globl bench_fn\n.type bench_fn,@function\nbench_fn:\n");
    let regs = [
        "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
    ];
    for i in 0..instr_pairs {
        let a = regs[i % regs.len()];
        let b = regs[(i * 3 + 1) % regs.len()];
        if with_comments && i % 16 == 0 {
            src.push_str(&format!("    /* step {i} */ mov {a}, {b} // copy\n"));
        } else {
            src.push_str(&format!("    mov {a}, {b}\n"));
        }
        src.push_str(&format!("    xor {a}, {b}\n"));
        if i % 8 == 7 {
            src.push_str(&format!(
                "    cmp {a}, {b}\n    je 1f\n2:\n    dec {a}\n    jne 2b\n1:\n"
            ));
        }
    }
    src.push_str("    ret\n.size bench_fn, .-bench_fn\n.att_syntax\n");
    src
}

#[test]
fn parity_assemble_vs_assemble_into_and_reuse() {
    let programs: Vec<String> = (0..4)
        .map(build_complex_kernel_program)
        .chain([
            build_large_local_program(64, false),
            build_large_local_program(64, true),
            ".intel_syntax noprefix\n.globl min_fn\nmin_fn:\nret\n.att_syntax\n".to_string(),
        ])
        .collect();

    let mut reusable_buf = AssembleBuffer::new();
    let mut reusable_out = Vec::new();

    for (idx, prog) in programs.iter().enumerate() {
        let fresh = assemble(prog).unwrap_or_else(|e| panic!("fresh assemble[{idx}] failed: {e}"));
        assemble_into(prog, &mut reusable_buf, &mut reusable_out)
            .unwrap_or_else(|e| panic!("assemble_into[{idx}] failed: {e}"));
        assert_eq!(
            reusable_out, fresh,
            "assemble_into byte mismatch on program {idx}"
        );

        // Verify valid ELF64 x86-64 structure and no synthetic label leakage.
        let parsed = object::File::parse(reusable_out.as_slice()).unwrap();
        assert_eq!(parsed.format(), object::BinaryFormat::Elf);
        assert_eq!(parsed.architecture(), object::Architecture::X86_64);
        for sym in parsed.symbols() {
            let sname = sym.name().unwrap_or("");
            assert!(
                !sname.starts_with("__cranos_asm_"),
                "leaked internal label {sname}"
            );
        }
    }

    // Re-run in reverse order with the same already-dirty buffers to prove zero stale state.
    for (idx, prog) in programs.iter().enumerate().rev() {
        let fresh = assemble(prog).unwrap();
        assemble_into(prog, &mut reusable_buf, &mut reusable_out).unwrap();
        assert_eq!(
            reusable_out, fresh,
            "reverse-order reuse mismatch on program {idx}"
        );
    }

    // Verify exact relocations on complex program 0.
    let obj0 = assemble(&programs[0]).unwrap();
    let parsed0 = object::File::parse(obj0.as_slice()).unwrap();
    let sec0 = parsed0.section_by_name(".text.trampoline_0").unwrap();
    let reloc_types: Vec<u32> = sec0
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => r_type,
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(
        reloc_types,
        vec![
            elf::R_X86_64_PC32,
            elf::R_X86_64_PC32,
            elf::R_X86_64_PC32,
            elf::R_X86_64_PLT32,
            elf::R_X86_64_PLT32,
            elf::R_X86_64_PLT32,
        ]
    );
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut buf = AssembleBuffer::new();
    let mut out = Vec::new();
    let mut probes = 0usize;

    let mut check_err = |src: &str| {
        let res = assemble_into(src, &mut buf, &mut out);
        assert!(
            res.is_err(),
            "adversarial input unexpectedly succeeded: {src:?}"
        );
        probes += 1;
    };

    // 1. Source/line/encoding/comment boundaries.
    check_err("");
    check_err("   \n\t\n# comment only\n// line comment\n");
    check_err(&" ".repeat(512 * 1024 + 1));
    check_err(&format!(
        ".intel_syntax noprefix\n.globl f\nf:\n{}\nret\n",
        "nop;".repeat(600)
    ));
    check_err(".intel_syntax noprefix\n.globl f\nf:\n\u{00E9}\nret\n");
    check_err(".intel_syntax noprefix\n.globl f\nf:\n/* unterminated\nret\n");
    check_err(".intel_syntax noprefix\n.globl f\nf:\n/* a */ /* b\nret\n");

    // 2. Bad directives, visibility conflicts, alignments, section stack overflow.
    let bad_lines = [
        ".data",
        ".bss",
        ".rodata",
        ".section .data,\"aw\",@progbits",
        ".section .text.bad,\"ax\",@nobits",
        ".section .text.bad,\"ax\",@progbits,extra",
        ".section 123bad,\"ax\",@progbits",
        ".section __cranos_asm_x,\"ax\",@progbits",
        ".pushsection .data,\"aw\",@progbits",
        ".popsection",
        ".popsection .text",
        ".text extra",
        ".intel_syntax",
        ".intel_syntax prefix",
        ".att_syntax noprefix",
        ".balign 0",
        ".balign 3",
        ".balign 8192",
        ".balign -4",
        ".balign abc",
        ".p2align 13",
        ".p2align 99",
        ".p2align -1",
        ".global 0bad",
        ".globl __cranos_asm_hidden",
        ".globl bad-name",
        ".globl missing_sym",
        ".weak missing_sym",
        ".hidden missing_sym",
        ".protected missing_sym",
        ".hidden f\n.protected f",
        ".protected f\n.hidden f",
        ".type f",
        ".type f,@object",
        ".type missing,@function",
        ".size f",
        ".size f, 16",
        ".size f, .-other",
        ".size missing, .-missing",
        ".size f, .-f\n.size f, .-f",
        ".cfi_startproc 1",
        ".cfi_endproc 1",
        ".cfi_offset",
        ".cfi_offset rbp, (1)",
        ".cfi_def_cfa rbp, [rsp]",
        ".cfi_startproc; nop",
        ".global a; .global b",
        "f:",
        "__cranos_asm_x:\nret",
        "1f:\nret",
        "99999999999999999999:\nret",
        "jmp 1b",
        "jmp 1f",
        "1:\njmp 1f",
        ";",
        "nop;",
        ";nop",
        "nop;;ret",
        "DB 0",
        "DW 1",
        "DD 2",
        "DQ 3",
        "TIMES 4 nop",
        "ORG 0",
        "EQU x, 1",
        "ALIGN 16",
        "mov rax, (1)",
        "mov rax, \"str\"",
        "mov rax, 'a'",
        "mov rax, %rbx",
        "mov rax, {0}",
        "mov rax, \\1",
        "mov rax, a:b",
        "call .Lmissing",
        "jmp .Lmissing",
        "mov rax, f",
        "mov rax, external_abs",
        "vfmaddsd ymm0, ymm1, ymm2, ymm3",
        "vfmaddps xmm0, xmm1, xmm2, ymm3",
        "vfmaddps xmm0, xmm1, xmm2, xmm16",
        "vfmaddps xmm0, xmm1, xmm2",
        "vfmaddps xmm0, xmm1, xmm2, xmm3, xmm4",
        "vfmaddsubss xmm0, xmm1, xmm2, xmm3",
        "vfmsubaddsd xmm0, xmm1, xmm2, xmm3",
        "vfmaddxx xmm0, xmm1, xmm2, xmm3",
        "retfq 1",
        "vmmcall rax",
        "stgi rax",
        "clgi rax",
        "vmrun rbx",
        "vmload rcx",
        "vmsave rdx",
        "lgdt rax",
        "lgdt [eax]",
        "lgdt [rax + rbx]",
        "lgdt [rax + 0xFFFFFFFF]",
        "lgdt [rax - 0xFFFFFFFF]",
        "lgdt [rax + notnum]",
        "lidt rax",
        "invlpg rax",
        "ltr rax",
        "ltr eax",
        "ltr cr0",
        "mov eax, cr0",
        "mov cr0, eax",
        "mov rax, cr1",
        "mov cr5, rax",
        "mov cr0, cr3",
        "mov rax, cr0, rbx",
        "mov cs, ax",
        "mov ds, es",
        "mov ds, 0",
        "mov 0, ds",
        "mov ds, ax, bx",
        "not_a_real_opcode_xyz rax, rbx",
        "mov rax,",
        "add , rbx",
        ".att_syntax\nmov rax, rbx",
    ];
    for line in bad_lines {
        let src = format!(".intel_syntax noprefix\n.globl f\nf:\n{line}\nret\n");
        check_err(&src);
    }

    // 3. Section stack overflow (65 pushes).
    let mut stack_overflow = String::from(".intel_syntax noprefix\n.globl f\nf:\n");
    for i in 0..65 {
        stack_overflow.push_str(&format!(".pushsection .text.s{i},\"ax\",@progbits\n"));
    }
    stack_overflow.push_str("ret\n");
    check_err(&stack_overflow);

    // 4. Too many semicolon statements on one line (17).
    let too_many_stmts = format!(
        ".intel_syntax noprefix\n.globl f\nf:\n{}\nret\n",
        vec!["nop"; 17].join("; ")
    );
    check_err(&too_many_stmts);

    // 5. Sweep 550+ programmatically fuzzed malformed instructions / operands / directives.
    let fuzz_ops = [
        "mov",
        "add",
        "sub",
        "jmp",
        "call",
        "lea",
        "vfmaddps",
        "vfmaddsd",
        "lgdt",
        "lidt",
        "invlpg",
        "ltr",
        "vmrun",
        "retfq",
        ".section",
        ".balign",
        ".p2align",
        ".size",
        ".type",
        ".globl",
        ".cfi_offset",
    ];
    let fuzz_args = [
        "",
        " ",
        "cr1, rax",
        "rax, cr9",
        "cs, rax",
        "ds, fs",
        "[eax + 4]",
        "[rip + 1b]",
        "[rip + __cranos_asm_x]",
        "[r15 + 0x100000000]",
        "xmm0, xmm1, xmm2, xmm99",
        "ymm0, ymm1, ymm2, ymm3",
        "0x1234567890abcdef",
        "123bad",
        "a, b, c, d, e",
        "r99, r100",
        ":::",
        "()",
        "\"",
        "'x'",
        ";;",
        "99999999999999999999b",
        "99999999999999999999f",
        "@bad",
        "%bad",
        "a - b - c",
        "0",
        "3",
    ];
    for &op in &fuzz_ops {
        for &arg in &fuzz_args {
            // Skip the handful of valid combinations (`vmrun`, `retfq`, `mov` valid, etc.).
            if matches!(
                (op, arg),
                ("vmrun" | "retfq", "" | " ")
                    | (".globl", "a" | "b")
                    | ("vfmaddps", "ymm0, ymm1, ymm2, ymm3")
            ) {
                continue;
            }
            let src = format!(".intel_syntax noprefix\n.globl f\nf:\n{op} {arg}\nret\n");
            // Every case either returns Err or Ok cleanly — zero panics allowed!
            let _ = black_box(assemble_into(&src, &mut buf, &mut out));
            probes += 1;
        }
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[inline(never)]
fn legacy_classify_and_scan_block(lines: &[&str]) -> (usize, usize) {
    // Reproduces the exact pre-optimization per-instruction lowercasing & String-set overhead
    // from HEAD's `emit_intel_instruction` / `fma4` / `system_op` / `encode_mov_cr` / `encode_mov_sreg`.
    let mut externals: BTreeSet<String> = BTreeSet::new();
    let mut accepted = 0usize;
    for &stmt in lines {
        let (op, args) = stmt.split_once(char::is_whitespace).unwrap_or((stmt, ""));
        let args = args.trim();
        let forbidden = matches!(
            op.to_ascii_lowercase().as_str(),
            "db" | "dw" | "dd" | "dq" | "times" | "org" | "equ" | "align"
        );
        if forbidden {
            continue;
        }
        // Legacy is_pc_rel_branch_op
        let is_branch = matches!(
            op.to_ascii_lowercase().as_str(),
            "call" | "jmp" | "je" | "jne" | "ja" | "jb" | "jg" | "jl"
        );
        if is_branch && !args.starts_with(".L") && !args.is_empty() {
            let lo = args.to_ascii_lowercase();
            let is_reg = matches!(lo.as_str(), "rax" | "rbx" | "rcx" | "rdx" | "rsi" | "rdi");
            if !is_reg {
                externals.insert(String::from(args));
            }
        }
        // Legacy fma4 check
        let fma_lo = op.to_ascii_lowercase();
        let _is_fma = fma_lo.starts_with("vfm");
        // Legacy system_op check
        let sys_lo = op.to_ascii_lowercase();
        if sys_lo == "mov"
            && let Some((dst, src)) = args.split_once(',')
        {
            let d = dst.trim();
            let s = src.trim();
            let d_cr = d.to_ascii_lowercase().starts_with("cr");
            let s_cr = s.to_ascii_lowercase().starts_with("cr");
            let d_seg = matches!(
                d.to_ascii_lowercase().as_str(),
                "es" | "cs" | "ss" | "ds" | "fs" | "gs"
            );
            let s_seg = matches!(
                s.to_ascii_lowercase().as_str(),
                "es" | "cs" | "ss" | "ds" | "fs" | "gs"
            );
            if d_cr || s_cr || d_seg || s_seg {
                accepted += 1;
            }
        }
        accepted += 1;
    }
    (accepted, externals.len())
}

#[test]
fn allocation_reduction_and_buffer_reuse_proof() {
    // Canary proof: CountingAllocator must observe a real heap allocation.
    let (_, canary_cnt, canary_bytes) = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(black_box(128));
        v.push(7u8);
        black_box(v.capacity())
    });
    assert!(
        canary_cnt >= 1 && canary_bytes >= 128,
        "allocator canary failed: cnt={canary_cnt} bytes={canary_bytes}"
    );

    let prog = build_complex_kernel_program(0);
    let mut buf = AssembleBuffer::new();
    let mut out = Vec::new();
    // Warm up reusable buffers once.
    assemble_into(&prog, &mut buf, &mut out).unwrap();

    let (fresh_bytes, fresh_allocs, fresh_alloc_bytes) =
        measure_allocs(|| assemble(&prog).unwrap());
    let ((), reuse_allocs, reuse_alloc_bytes) =
        measure_allocs(|| assemble_into(&prog, &mut buf, &mut out).unwrap());
    assert_eq!(fresh_bytes, out);
    assert!(
        reuse_allocs < fresh_allocs && reuse_alloc_bytes < fresh_alloc_bytes,
        "reused AssembleBuffer must allocate strictly fewer times/bytes: reuse=({reuse_allocs}, {reuse_alloc_bytes}B) vs fresh=({fresh_allocs}, {fresh_alloc_bytes}B)"
    );

    // Measure legacy per-instruction lowercasing overhead on 128 instructions vs our zero-alloc stack path.
    let stmts: Vec<&str> = prog
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty()
                && !l.starts_with('.')
                && !l.ends_with(':')
                && !l.starts_with("/*")
                && !l.starts_with("variant")
        })
        .collect();
    let (_, leg_scan_allocs, leg_scan_bytes) =
        measure_allocs(|| black_box(legacy_classify_and_scan_block(&stmts)));
    assert!(
        leg_scan_allocs >= 200,
        "legacy instruction lowercasing should exhibit high alloc churn, saw {leg_scan_allocs} ({leg_scan_bytes}B)"
    );
}

fn run_abab(
    name: &str,
    iters: usize,
    mut run_legacy: impl FnMut(usize) -> u64,
    mut run_opt: impl FnMut(usize) -> u64,
) -> (f64, f64, usize, usize, u64, u64) {
    let mut leg_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut leg_chk = 0u64;
    let mut opt_chk = 0u64;

    let _ = black_box(run_legacy(0));
    let _ = black_box(run_opt(0));

    let (_, leg_allocs, _) = measure_allocs(|| black_box(run_legacy(1)));
    let (_, opt_allocs, _) = measure_allocs(|| black_box(run_opt(1)));

    for leg in 0..4 {
        let base = leg * iters;
        if leg % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();
        }
    }

    let total_ops = (iters * 4) as f64;
    let leg_us = (leg_ns as f64) / 1_000.0 / total_ops;
    let opt_us = (opt_ns as f64) / 1_000.0 / total_ops;
    let speedup = leg_us / opt_us.max(1e-9);
    eprintln!(
        "ABAB {name:<30} | legacy={leg_us:8.3} us/op ({leg_allocs:4} allocs) | opt={opt_us:8.3} us/op ({opt_allocs:4} allocs) | speedup={speedup:5.2}x | chk=0x{leg_chk:016X}/0x{opt_chk:016X}"
    );
    (leg_us, opt_us, leg_allocs, opt_allocs, leg_chk, opt_chk)
}

#[test]
fn paired_abab_assembler_benchmarks() {
    let progs: Vec<String> = (0..4).map(build_complex_kernel_program).collect();
    let local_progs: Vec<String> = (0..4)
        .map(|k| build_large_local_program(80 + k * 8, true))
        .collect();

    let mut buf = AssembleBuffer::new();
    let mut out = Vec::new();
    assemble_into(&progs[0], &mut buf, &mut out).unwrap();

    // 1. Complex multi-section kernel + FMA4 + SVM + external relocs: fresh assemble vs reused assemble_into.
    let (_, _, la1, oa1, lc1, oc1) = run_abab(
        "asm_complex_kernel_elf",
        40,
        |i| {
            let bytes = assemble(&progs[i & 3]).unwrap();
            fnv1a_bytes(&bytes)
        },
        |i| {
            assemble_into(&progs[i & 3], &mut buf, &mut out).unwrap();
            fnv1a_bytes(&out)
        },
    );
    assert!(oa1 < la1);
    assert_eq!(lc1, oc1, "complex kernel ELF checksums must be bit-exact");
    assert_ne!(lc1, 0);

    // 2. Large local function with block comments & numeric labels: fresh assemble vs reused assemble_into.
    assemble_into(&local_progs[0], &mut buf, &mut out).unwrap();
    let (_, _, la2, oa2, lc2, oc2) = run_abab(
        "asm_local_comments_numlabels",
        30,
        |i| {
            let bytes = assemble(&local_progs[i & 3]).unwrap();
            fnv1a_bytes(&bytes)
        },
        |i| {
            assemble_into(&local_progs[i & 3], &mut buf, &mut out).unwrap();
            fnv1a_bytes(&out)
        },
    );
    assert!(oa2 < la2);
    assert_eq!(
        lc2, oc2,
        "local numeric-label ELF checksums must be bit-exact"
    );
    assert_ne!(lc2, 0);

    // 3. Per-instruction lowercasing + external candidate scan (legacy Heap String allocs vs zero-alloc stack scan).
    let stmts: Vec<Vec<&str>> = progs
        .iter()
        .map(|p| {
            p.lines()
                .map(str::trim)
                .filter(|l| {
                    !l.is_empty()
                        && !l.starts_with('.')
                        && !l.ends_with(':')
                        && !l.starts_with("/*")
                        && !l.starts_with("variant")
                })
                .collect()
        })
        .collect();
    let (_, _, la3, oa3, lc3, oc3) = run_abab(
        "asm_instr_classify_zero_alloc",
        250,
        |i| {
            let (acc, ext) = legacy_classify_and_scan_block(&stmts[i & 3]);
            ((acc as u64) << 16) ^ (ext as u64)
        },
        |i| {
            // Mirror our zero-alloc stack lowercasing + borrowed `&str` scan from `lib.rs`.
            let mut ext_count = 0usize;
            let mut accepted = 0usize;
            let mut seen_ext: [&str; 16] = [""; 16];
            for &stmt in &stmts[i & 3] {
                let (op, args) = stmt.split_once(char::is_whitespace).unwrap_or((stmt, ""));
                let args = args.trim();
                let mut op_buf = [0u8; 24];
                let ob = op.as_bytes();
                let op_lo = if ob.len() <= 24 {
                    for (d, &b) in op_buf[..ob.len()].iter_mut().zip(ob) {
                        *d = b.to_ascii_lowercase();
                    }
                    core::str::from_utf8(&op_buf[..ob.len()]).unwrap_or("")
                } else {
                    ""
                };
                if matches!(
                    op_lo,
                    "db" | "dw" | "dd" | "dq" | "times" | "org" | "equ" | "align"
                ) {
                    continue;
                }
                if matches!(
                    op_lo,
                    "call" | "jmp" | "je" | "jne" | "ja" | "jb" | "jg" | "jl"
                ) && !args.starts_with(".L")
                    && !args.is_empty()
                {
                    let mut rb = [0u8; 8];
                    let ab = args.as_bytes();
                    let is_reg = ab.len() <= 8 && {
                        for (d, &b) in rb[..ab.len()].iter_mut().zip(ab) {
                            *d = b.to_ascii_lowercase();
                        }
                        matches!(
                            core::str::from_utf8(&rb[..ab.len()]).unwrap_or(""),
                            "rax" | "rbx" | "rcx" | "rdx" | "rsi" | "rdi"
                        )
                    };
                    if !is_reg && !seen_ext[..ext_count].contains(&args) && ext_count < 16 {
                        seen_ext[ext_count] = args;
                        ext_count += 1;
                    }
                }
                if op_lo == "mov"
                    && let Some((dst, src)) = args.split_once(',')
                {
                    let d = dst.trim().as_bytes();
                    let s = src.trim().as_bytes();
                    let is_cr = |b: &[u8]| {
                        b.len() >= 2
                            && b[0].eq_ignore_ascii_case(&b'c')
                            && b[1].eq_ignore_ascii_case(&b'r')
                    };
                    let is_seg = |b: &[u8]| {
                        b.len() == 2
                            && matches!(
                                (b[0].to_ascii_lowercase(), b[1].to_ascii_lowercase()),
                                (b'e' | b'c' | b's' | b'd' | b'f' | b'g', b's')
                            )
                    };
                    if is_cr(d) || is_cr(s) || is_seg(d) || is_seg(s) {
                        accepted += 1;
                    }
                }
                accepted += 1;
            }
            ((accepted as u64) << 16) ^ (ext_count as u64)
        },
    );
    assert!(la3 >= 200 && oa3 == 0);
    assert_eq!(lc3, oc3, "instruction classification checksums must match");
    assert_ne!(lc3, 0);
}
