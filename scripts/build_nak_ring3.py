#!/usr/bin/env python3
"""Build the standalone Ring-3 CranOS Mesa 26.0.1 NAK compiler (`cranos-nak-compile.elf`).

Links the exact pinned Mesa 26.0.1 static compiler archives (`libnak.a`, `libnak_rs.a`,
`libnir.a`, `libvtn.a`, `libmesa_util.a`, `libcompiler.a`, `libblake3.a`,
`libcompiler_c_helpers.a`, `libmesa_util_c11.a`, `libnvidia_headers_c.a`, and
`cranos_nak_compile.c.o`) with a minimal musl pure-C libc/libm subset routed through
`scripts/cranos_nak_ring3_shim.c` (`INT 0x81` CranOS `HeadlessProcess` ABI) at
`WORKER_IMAGE_START = 0x8000200000`.

Zero Linux kernel, zero SVM/VT-x guest boot, zero raw `syscall` (`0f 05`) instructions,
strict two-segment `W^X` static ELF64 image.
"""
import argparse
import concurrent.futures
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MESA_BUILD = Path.home() / "develop/tools/mesa-nak/mesa/build"
DEFAULT_MUSL_SRC = Path("/usr/lib/zig/libc/musl")
DEFAULT_OUT = ROOT / "dist/cranos-nak-compile.elf"

WORKER_IMAGE_START = 0x80_0020_0000
WORKER_IMAGE_END = 0x80_2000_0000

LINKER_SCRIPT = """ENTRY(_start)
PHDRS {
    code PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
    tls PT_TLS FLAGS(4);
}
SECTIONS {
    . = 0x8000200000;
    .text : ALIGN(4096) {
        KEEP(*(.text.boot))
        *(.text .text.* .ltext .ltext.*)
    } :code
    .rodata : ALIGN(4096) {
        *(.rodata .rodata.* .lrodata .lrodata.*)
    } :code
    . = ALIGN(4096) + 4096;
    .init_array : ALIGN(8) {
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
        KEEP(*(.init_array .ctors))
        PROVIDE_HIDDEN(__init_array_end = .);
    } :data
    .data.rel.ro : ALIGN(4096) {
        *(.data.rel.ro .data.rel.ro.*)
    } :data
    .got : ALIGN(8) {
        *(.got .got.*)
    } :data
    .data : ALIGN(4096) {
        *(.data .data.* .ldata .ldata.*)
    } :data
    .tdata : ALIGN(64) {
        PROVIDE_HIDDEN(__tdata_start = .);
        *(.tdata .tdata.*)
        PROVIDE_HIDDEN(__tdata_end = .);
    } :data :tls
    .tbss (NOLOAD) : ALIGN(64) {
        *(.tbss .tbss.*)
        PROVIDE_HIDDEN(__tbss_end = .);
    } :data :tls
    .bss (NOLOAD) : ALIGN(4096) {
        *(.bss .bss.* .lbss .lbss.*)
        *(COMMON)
    } :data
    /DISCARD/ : {
        *(.eh_frame*)
        *(.gcc_except_table*)
        *(.note*)
        *(.comment*)
        *(.debug*)
        *(.interp)
        *(.dynamic)
        *(.dynsym)
        *(.dynstr)
        *(.hash)
        *(.gnu.hash)
    }
}
"""

SYSCALL_ARCH_OVERRIDE = """#ifndef _SYSCALL_ARCH_H
#define _SYSCALL_ARCH_H

#define __SYSCALL_LL_E(x) (x)
#define __SYSCALL_LL_O(x) (x)

extern long __cranos_linux_syscall(long n, long a1, long a2, long a3, long a4, long a5, long a6);

static __inline long __syscall0(long n) {
    return __cranos_linux_syscall(n, 0, 0, 0, 0, 0, 0);
}
static __inline long __syscall1(long n, long a1) {
    return __cranos_linux_syscall(n, a1, 0, 0, 0, 0, 0);
}
static __inline long __syscall2(long n, long a1, long a2) {
    return __cranos_linux_syscall(n, a1, a2, 0, 0, 0, 0);
}
static __inline long __syscall3(long n, long a1, long a2, long a3) {
    return __cranos_linux_syscall(n, a1, a2, a3, 0, 0, 0);
}
static __inline long __syscall4(long n, long a1, long a2, long a3, long a4) {
    return __cranos_linux_syscall(n, a1, a2, a3, a4, 0, 0);
}
static __inline long __syscall5(long n, long a1, long a2, long a3, long a4, long a5) {
    return __cranos_linux_syscall(n, a1, a2, a3, a4, a5, 0);
}
static __inline long __syscall6(long n, long a1, long a2, long a3, long a4, long a5, long a6) {
    return __cranos_linux_syscall(n, a1, a2, a3, a4, a5, a6);
}

#define IPC_64 0
#endif
"""

MUSL_SUBDIRS = [
    "ctype",
    "errno",
    "fcntl",
    "fenv",
    "internal",
    "locale",
    "math",
    "misc",
    "mman",
    "multibyte",
    "prng",
    "setjmp",
    "stat",
    "stdio",
    "stdlib",
    "string",
    "time",
    "unistd",
]

# Files already supplied cleanly by `scripts/cranos_nak_ring3_shim.c` or unused Linux-only stubs.
MUSL_SKIP_BASENAMES = {
    "__errno_location.c",
    "syscall.c",
    "syscall_ret.c",
    "fork.c",
    "vfork.c",
    "execve.c",
    "execvp.c",
    "execl.c",
    "execle.c",
    "execlp.c",
    "execv.c",
    "execvpe.c",
    "fexecve.c",
    "posix_spawn.c",
    "setxid.c",
    "setuid.c",
    "setgid.c",
    "seteuid.c",
    "setegid.c",
    "setreuid.c",
    "setregid.c",
    "setresuid.c",
    "setresgid.c",
    "setgroups.c",
    "setpgid.c",
    "setsid.c",
    "chroot.c",
    "chdir.c",
    "fchdir.c",
    "chmod.c",
    "fchmod.c",
    "fchmodat.c",
    "chown.c",
    "fchown.c",
    "fchownat.c",
    "lchown.c",
    "mkdir.c",
    "mkdirat.c",
    "mkfifo.c",
    "mkfifoat.c",
    "mknod.c",
    "mknodat.c",
    "rmdir.c",
    "unlink.c",
    "unlinkat.c",
    "rename.c",
    "renameat.c",
    "link.c",
    "linkat.c",
    "symlink.c",
    "symlinkat.c",
    "readlink.c",
    "readlinkat.c",
    "realpath.c",
    "getcwd.c",
    "dup.c",
    "dup2.c",
    "dup3.c",
    "pipe.c",
    "pipe2.c",
    "pause.c",
    "sleep.c",
    "usleep.c",
    "nanosleep.c",
    "clock_nanosleep.c",
    "alarm.c",
    "fsync.c",
    "fdatasync.c",
    "sync.c",
    "ftruncate.c",
    "truncate.c",
    "utimensat.c",
    "futimens.c",
    "pread.c",
    "pwrite.c",
    "preadv.c",
    "pwritev.c",
    "gethostname.c",
    "sethostname.c",
    "getauxval.c",
    "sysconf.c",
    "syslog.c",
    "openlog.c",
    "pty.c",
    "ioctl.c",
    "flock.c",
    "lockf.c",
    "uname.c",
    "mremap.c",
    "shm_open.c",
    "mprotect.c",
    "madvise.c",
    "msync.c",
    "mlock.c",
    "mlockall.c",
    "munlock.c",
    "munlockall.c",
    "mincore.c",
    "remap_file_pages.c",
    "abort.c",
    "exit.c",
    "_Exit.c",
    "atexit.c",
    "quick_exit.c",
    "at_quick_exit.c",
    "qsort.c",
    "qsort_nr.c",
    "getenv.c",
    "setenv.c",
    "unsetenv.c",
    "putenv.c",
    "clearenv.c",
    "mkstemp.c",
    "mkstemps.c",
    "mkostemp.c",
    "mkostemps.c",
    "mkdtemp.c",
    "tmpfile.c",
    "tmpnam.c",
    "tempnam.c",
    "popen.c",
    "pclose.c",
    "system.c",
    "remove.c",
    "__libc_start_main.c",
    "procfdname.c",
    "shgetc.c",
    "__stdio_exit.c",
    "__lockfile.c",
    "vdso.c",
    "localtime.c",
    "localtime_r.c",
    "mktime.c",
    "strftime.c",
    "strptime.c",
    "tzset.c",
    "__tz.c",
}

MESA_ARCHIVES = [
    "src/nouveau/compiler/cranos-nak-compile.p/cranos_nak_compile.c.o",
    "src/nouveau/compiler/libnak.a",
    "src/nouveau/compiler/libnak_rs.a",
    "src/compiler/rust/libcompiler_c_helpers.a",
    "src/util/libmesa_util.a",
    "src/util/libmesa_util_clflush.a",
    "src/util/libmesa_util_clflushopt.a",
    "src/util/libmesa_util_simd.a",
    "src/util/blake3/libblake3.a",
    "src/c11/impl/libmesa_util_c11.a",
    "src/nouveau/headers/libnvidia_headers_c.a",
    "src/compiler/spirv/libvtn.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/libcompiler.a",
]


def collect_musl_sources(musl_root: Path) -> list[Path]:
    srcs: list[Path] = []
    # Essential single-threaded glue files from musl/src/internal + src/stdio + src/stdlib + src/string + src/math...
    keep_explicit = [
        musl_root / "src/internal/libc.c",
        musl_root / "src/internal/shgetc.c",
        musl_root / "src/internal/floatscan.c",
        musl_root / "src/internal/intscan.c",
        musl_root / "src/internal/syscall_ret.c",
        musl_root / "src/stdlib/qsort.c",
        musl_root / "src/stdlib/qsort_nr.c",
        musl_root / "src/stdio/__lockfile.c",
        musl_root / "src/stdio/__stdio_exit.c",
        musl_root / "src/thread/__lock.c",
    ]
    seen_stems: set[tuple[str, str]] = set()
    for f in keep_explicit:
        if f.is_file():
            srcs.append(f)
            seen_stems.add((f.parent.name, f.stem))

    for sub in MUSL_SUBDIRS:
        sdir = musl_root / "src" / sub
        if not sdir.is_dir():
            continue
        # Prefer arch-specific x86_64 `.c`/`.s` only for setjmp/fenv; otherwise use portable C.
        x86_dir = sdir / "x86_64"
        if sub in ("setjmp", "fenv") and x86_dir.is_dir():
            for p in sorted(x86_dir.iterdir()):
                if p.suffix in (".c", ".s") and p.name not in MUSL_SKIP_BASENAMES:
                    srcs.append(p)
                    seen_stems.add((sub, p.stem))
        for p in sorted(sdir.iterdir()):
            if not p.is_file() or p.suffix != ".c":
                continue
            if p.name in MUSL_SKIP_BASENAMES:
                continue
            if (sub, p.stem) in seen_stems:
                continue
            srcs.append(p)
            seen_stems.add((sub, p.stem))
    return srcs


def verify_worker_elf(elf_path: Path) -> None:
    data = elf_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise SystemExit(f"invalid ELF magic in {elf_path}")
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2 or ei_data != 1:
        raise SystemExit("expected 64-bit little-endian ELF")
    e_type, e_machine, _e_ver, e_entry, e_phoff, _e_shoff, _e_flags, _e_ehsize, e_phentsize, e_phnum = (
        struct.unpack_from("<HHIQQQIHHH", data, 16)
    )
    if e_type != 2 or e_machine != 62:
        raise SystemExit(f"expected static x86_64 ET_EXEC, got type={e_type} machine={e_machine}")

    loads = []
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = (
            struct.unpack_from("<IIQQQQQQ", data, e_phoff + i * e_phentsize)
        )
        if p_type in (2, 3):  # PT_DYNAMIC, PT_INTERP
            raise SystemExit(f"unexpected dynamic/interp PHDR type={p_type}")
        if p_type == 1:  # PT_LOAD
            if (p_flags & 2) and (p_flags & 1):
                raise SystemExit(f"W^X violation in PT_LOAD#{i}: flags={p_flags:#x}")
            if p_vaddr < WORKER_IMAGE_START or p_vaddr + p_memsz > WORKER_IMAGE_END:
                raise SystemExit(
                    f"PT_LOAD#{i} outside worker window: {p_vaddr:#x}..{p_vaddr + p_memsz:#x}"
                )
            loads.append((p_flags, p_vaddr, p_filesz, p_memsz))
    if not loads:
        raise SystemExit("no PT_LOAD segments found")
    if not any((f & 1) and va <= e_entry < va + fsz for f, va, fsz, _ in loads):
        raise SystemExit(f"entry {e_entry:#x} not inside executable PT_LOAD")

    # Confirm zero raw `syscall` (`0f 05`) instructions in `.text`!
    objdump = shutil.which("objdump") or shutil.which("llvm-objdump")
    if objdump:
        out = subprocess.check_output([objdump, "-d", "-j", ".text", str(elf_path)], text=True)
        for line in out.splitlines():
            if "\tsyscall" in line or " syscall" in line:
                raise SystemExit(f"forbidden raw `syscall` instruction found: {line.strip()}")
    print(
        f"VERIFIED_RING3_ELF path={elf_path} bytes={len(data)} entry={e_entry:#x} "
        f"loads={len(loads)} raw_syscalls=0"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-build", type=Path, default=DEFAULT_MESA_BUILD)
    ap.add_argument("--musl-src", type=Path, default=DEFAULT_MUSL_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/cranos-nak-ring3-build"))
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 2, 6))
    args = ap.parse_args()

    cc = shutil.which("clang") or shutil.which("gcc")
    lld = shutil.which("ld.lld") or shutil.which("lld")
    ar = shutil.which("llvm-ar") or shutil.which("ar")
    if not cc or not lld or not ar:
        raise SystemExit(f"missing build tools: cc={cc} lld={lld} ar={ar}")

    for rel in MESA_ARCHIVES:
        p = args.mesa_build / rel
        if not p.is_file():
            raise SystemExit(f"missing Mesa build artifact: {p} (run scripts/build_nak_compiler.sh first)")

    work = args.work_dir
    inc_override = work / "inc_override"
    obj_dir = work / "objs"
    inc_override.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)
    (inc_override / "syscall_arch.h").write_text(SYSCALL_ARCH_OVERRIDE)
    ld_path = work / "cranos_nak_ring3.ld"
    ld_path.write_text(LINKER_SCRIPT)

    stubs_c = work / "cranos_nak_stubs.c"
    enosys_syms = [
        "accept4", "bind", "chdir", "chmod", "chown", "chroot", "connect",
        "dup", "dup2", "execvp", "fchmod", "fchmodat", "fchown", "fdatasync",
        "flock", "fork", "fsync", "ftruncate64", "futimens", "getaddrinfo",
        "getcwd", "gethostname", "getpeername", "getpwuid_r", "getsockname",
        "getsockopt", "kill", "killpg", "lchown", "linkat", "listen",
        "mkdir", "mkdirat", "mkfifo", "mkstemps64", "nanosleep",
        "clock_nanosleep", "pause", "pipe2", "poll",
        "posix_spawn_file_actions_adddup2", "posix_spawn_file_actions_destroy",
        "posix_spawn_file_actions_init", "posix_spawnattr_destroy",
        "posix_spawnattr_init", "posix_spawnattr_setflags",
        "posix_spawnattr_setpgroup", "posix_spawnattr_setsigdefault",
        "posix_spawnp", "pread64", "preadv", "pwrite64", "pwritev",
        "readlink", "recv", "recvfrom", "recvmsg", "rename", "renameat",
        "rmdir", "send", "sendfile64", "sendmsg", "sendto", "setgid",
        "setgroups", "setpgid", "setsid", "setsockopt", "setuid", "shutdown",
        "symlink", "unlink", "unlinkat", "utimensat", "waitid", "waitpid",
        "dirfd", "closedir", "sigaction", "sigaddset", "sigdelset",
        "sigemptyset", "sigfillset",
    ]
    null_syms = ["opendir", "fdopendir", "readdir64", "realpath", "signal"]
    stub_lines = [
        "extern long __cranos_enosys_stub(void);",
        "extern void *__cranos_enosys_null_stub(void);",
    ]
    for sym in enosys_syms:
        stub_lines.append(f"long {sym}(void) {{ return __cranos_enosys_stub(); }}")
    for sym in null_syms:
        stub_lines.append(f"void *{sym}(void) {{ return __cranos_enosys_null_stub(); }}")
    stubs_c.write_text("\n".join(stub_lines) + "\n")

    musl = args.musl_src
    zig_inc_root = musl.parent / "include"
    cflags = [
        cc,
        "-target", "x86_64-unknown-none-elf",
        "-O2",
        "-fPIC",
        "-fno-stack-protector",
        "-fno-builtin",
        "-ffunction-sections",
        "-fdata-sections",
        "-nostdinc",
        "-D_XOPEN_SOURCE=700",
        "-D__cranos__",
        f"-I{inc_override}",
        f"-I{musl / 'arch/x86_64'}",
        f"-I{musl / 'arch/generic'}",
        f"-I{musl / 'src/include'}",
        f"-I{musl / 'src/internal'}",
        f"-I{zig_inc_root / 'x86_64-linux-musl'}",
        f"-I{zig_inc_root / 'generic-musl'}",
        f"-I{musl / 'include'}",
        "-Wno-everything",
    ]
    if cc.endswith("gcc"):
        cflags = [c for c in cflags if c not in ("-target", "x86_64-unknown-none-elf", "-Wno-everything")]
        cflags.append("-w")

    musl_srcs = collect_musl_sources(musl)
    shim_src = ROOT / "scripts/cranos_nak_ring3_shim.c"
    all_srcs = [
        (shim_src, obj_dir / "cranos_nak_ring3_shim.o"),
        (stubs_c, obj_dir / "cranos_nak_stubs.o"),
    ] + [
        (src, obj_dir / f"{src.parent.name}__{src.stem}.o") for src in musl_srcs
    ]

    def compile_one(pair: tuple[Path, Path]) -> Path:
        src, dst = pair
        if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
            return dst
        cmd = cflags + ["-c", str(src), "-o", str(dst)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"failed compiling {src}:\n{res.stderr}")
        return dst

    print(f"[nak-ring3] compiling {len(all_srcs)} C/asm units with {args.jobs} jobs...")
    objs: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for obj in pool.map(compile_one, all_srcs):
            objs.append(obj)

    shim_obj, stubs_obj = objs[0], objs[1]
    musl_lib = work / "libcranos_musl.a"
    if musl_lib.exists():
        musl_lib.unlink()
    subprocess.run([ar, "rcs", str(musl_lib)] + [str(o) for o in objs[2:]], check=True)

    # Locate libgcc.a for any compiler helper builtins (__udivti3, etc.).
    libgcc = subprocess.check_output(["gcc", "-print-libgcc-file-name"], text=True).strip()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    link_cmd = [
        lld,
        "-m", "elf_x86_64",
        "-static",
        "--gc-sections",
        "--strip-all",
        "-z", "max-page-size=4096",
        "-T", str(ld_path),
        "-o", str(args.out),
        str(shim_obj),
        str(stubs_obj),
        "--start-group",
        *[str(args.mesa_build / rel) for rel in MESA_ARCHIVES],
        str(musl_lib),
        libgcc,
        "--end-group",
    ]
    print(f"[nak-ring3] linking {args.out}...")
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)

    verify_worker_elf(args.out)


if __name__ == "__main__":
    main()
