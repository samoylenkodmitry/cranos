# Offline build inputs

The build volume holds a Rust sysroot for `x86_64-unknown-cranos`. The packer selects target outputs from one Cargo invocation. Each archive has a matching metadata file. The volume also contains the target specification and two linker scripts. The `cranos-hosted` library gives a standalone Rust program the headless process entry point and syscall wrappers.

The kernel reads the volume through the asynchronous NVMe queue. A scan hashes one file at a time in chunks of at most 128 KiB. A large sysroot consumes disk space outside the 16 MiB application scratch store. A worker receives only selected files. Ordinary grants count toward the 128 MiB workspace limit.

The native compiler mounts its verified target libraries and target specification once.
The mount has a separate 128 MiB limit. The build keeps its 128 MiB allowance for
source files, intermediate files and outputs. Both sets share the 1,024-file limit.
The compiler cannot write to the mount or use its spare capacity. Each compiler step
drops scratch files and keeps only its declared output alongside the read-only inputs.
The linker reuses the same mount. A collision or a quota error discards the entire grant.

## Build and test

The example uses an installed nightly toolchain with rust-src and cached Cargo dependencies. The host uses its own rustc and rust-lld for this test. The target libraries come from the verified volume. The host compiler must match the exact commit in the manifest.

```sh
bash scripts/build.sh
work=$(mktemp -d)
channel=nightly
export CARGO_NET_OFFLINE=true
pin=$(python3 scripts/pack_toolchain.py "$work/tools.img" --toolchain "$channel")
python3 scripts/check_toolchain.py "$work/tools.img" "$pin" "$work/probe.elf" --toolchain "$channel"
python3 scripts/test_toolchain_boot.py --efi dist/cranos.efi --volume "$work/tools.img" \
    --pin "$pin" --worker "$work/probe.elf"
```

The packer refuses an existing output path. It prints a manifest pin to standard output. The caller stores this pin with the build configuration outside the volume. The pin identifies the content. It does not establish the author's identity.

The boot test attaches disposable NVMe images to QEMU. The test uses a restricted control connection and no Linux builder disk. The worker reads an archive header and copies all its metadata into a growing heap. The allocator requests writable pages through the worker ABI. An explicit 16 MiB process limit forces a recoverable allocation failure. The default limit permits the full read. It tries to truncate an input and remove another. It checks that the linker script remains invisible. The test cancels requests and retries them. Separate boots cover duplicate volumes and a modified final metadata byte.

The packer accepts optional native executables via `--compiler` and `--linker`. It adds each `--object name.o` as `link/name.o`. The loader checks each executable against the worker ELF contract before launch. The boot test accepts `--link-and-run link/name.o --expect "expected child output"` for a volume with a native `cranos-ld` and a standalone object. A package can carry files before the corresponding programs work on CranOS. The [native compilation gate](https://github.com/samoylenkodmitry/cranos/issues/173) requires compilation and execution under CranOS with networking disabled.

## Compiler queries from a hosted worker

A build script can ask the compiler for its version through `Command::output`. The
compiler answers `-vV` and `--verbose --version` with its linked Cranelift backend.
Those queries run before the ordinary compiler callbacks. They need only a grant
for `bin/rustc`. A compile still needs its target specification and libraries.

The compiler's hosted standard library uses the existing synchronous
`SYS_SPAWN_WAIT` call. The worker supplies an explicit workspace path such as
`/bin/rustc` in `RUSTC`. The child shares the worker's workspace and remaining
resource budget. The kernel checks the executable in that workspace. The call
does not search the host or grant any extra files. The parent receives the exit
code and up to 4 MiB per output stream. A missing executable returns
`ENOENT`. The child starts at the workspace root with empty input. The adapter
rejects other working directories and unsupported stream redirections.
Asynchronous process creation remains unsupported. The application sysroot
packaged by `pack_toolchain.py` still uses its existing standard library.

## Assembly in the hosted compiler

Cranelift emits assembly for Rust `global_asm!` and for wrappers around inline
`asm!`. The hosted compiler encodes these functions in its own worker. The
assembler writes a relocatable x86-64 ELF object to the compiler workspace.
The usual archive and link steps consume that object. The worker needs no
additional executable grant. Existing volumes retain their original compiler.
A new compiler volume has a new manifest pin. Frozen builds need that new pin.

The assembler accepts Intel instructions in text sections (with `//`, `#`, and
`/* ... */` comments). It supports named labels, GNU numeric local labels (`N:`, `Nb`, `Nf`), local
relative branches, semicolon-separated Intel instructions on a single line
(for example `cli; hlt` or `pushfq; pop rax; cli`), and cross-section or
external PC-relative references (`[rip + sym]`, `call`/`jmp`/`jcc sym`)
emitted as ELF `R_X86_64_PC32` / `R_X86_64_PLT32` relocations. The ELF
directives include `.text`, `.section`/`.pushsection .text.name,"ax",@progbits`
with `.popsection`, `.balign` / `.p2align` (power-of-two up to 4096), `.global`
or `.globl`, `.weak`, `.hidden`, `.protected`, function `.type`,
`.size name, .-name` (with optional spaces around `-`), and no-op DWARF `.cfi_*`
unwind annotations (discarded on CranOS `panic=abort` targets). The encoder uses `asm-kit`
with AVX and adds four-register FMA4 forms plus x86-64 system and AMD SVM
instructions (`retfq`, `lgdt`, `lidt`, `invlpg`, `ltr`, `mov` to/from
`cr0`/`cr2`/`cr3`/`cr4`/`cr8`, segment register `mov` to/from `es`/`cs`/`ss`/`ds`/`fs`/`gs`,
`vmrun`, `vmmcall`, `vmload`, `vmsave`, `stgi`,
`clgi`). The assembler rejects AT&T instructions, absolute symbol fixups,
undefined `.L*` local labels, and semicolons on directive or label lines. It
enforces limits of 512 KiB of source and 1 MiB of text per compilation unit.
Unsupported input produces a compiler diagnostic.

The host test runs with
`cargo +nightly test --locked --manifest-path tools/native-rustc/assembler/Cargo.toml`.
The boot test exercises an exported function and an inline square root. It also
compiles the FMA forms without executing them. The test checks that a failed
assembly leaves the previous pinned executable runnable.

## Building and testing the compiler volume

The following test uses a fresh disposable Rust checkout at
`0abfedbc7cd4e725f126913880c95800394f7c37` with its library sources available.
The patcher checks that revision and refuses unrelated changes. Run the
commands from the CranOS checkout with `RUST_TREE` set to the disposable
checkout. The example needs the cached dependencies and rust-src for the
pinned nightly. The compiler also needs the dependencies from
`tools/native-rustc/assembler/Cargo.lock` in its Cargo cache.

```sh
set -eu
work=$(mktemp -d)
export CARGO_NET_OFFLINE=true
bash scripts/build.sh
bash scripts/build_user.sh
for mode in smoke rustc; do
    python3 scripts/build_native_rustc.py --mode "$mode" --rust-dir "$RUST_TREE" \
        --work-dir "$work" --out "$work/$mode.elf"
done
llvm-strip -o "$work/compiler.elf" "$work/rustc.elf"
pin=$(python3 scripts/pack_toolchain.py "$work/tools.img" --toolchain nightly-2026-10-03 \
    --compiler "$work/compiler.elf" --linker dist/cranos-ld.elf)
python3 scripts/test_native_compiler_boot.py --efi dist/cranos.efi --volume "$work/tools.img" \
    --pin "$pin" --smoke "$work/smoke.elf"
```

The test checks the child environment and both output streams with a worker
that exits 17. A second child raises a divide error. The parent must detect
the fault even though x86 assigns it vector zero. The test also checks that
both version and target queries reject an unsupported backend. It then checks the denial of an ungranted compiler. A second
worker receives the compiler grant and must match the direct version query
with a successful exit. The linker stays unavailable to that worker. A version
prefix alone can survive an error later in the compiler's startup.

## Native builds without networking

Ctrl+Alt+T opens Terminal. COM1 accepts Ctrl+T for the same shortcut. Terminal uses the existing toolchain scanner and build queue. A local build needs no model or network connection. The compiler volume must include the native compiler and linker.

The following commands use a trusted manifest pin from the packer. The scan returns an ID. The example assumes ID 1. The caller can stop a running scan with `toolchain cancel 1`.

```text
toolchain verify <manifest-sha256> [rustc-commit]
toolchain status 1
```

The scanner reports `verified` after it checks the manifest and all files. The backend report must include `native_process(available)`. Terminal accepts the JSON arguments for [rust_app](rust-apps.md#tool-interface) and vm_exec on one line with an explicit action. The build runs between desktop updates. Terminal shows its ID and prints the result when the build finishes. The app and workspace commands use the same build IDs. The caller can cancel an active build with `vm_exec {"action":"cancel","build_id":1}` using its actual ID.

```text
vm_exec {"action":"backends"}
rust_app {"action":"build","name":"Counter","backend":"native_process","source":"Add: count+=7;"}
rust_app {"action":"press","name":"Counter","button":"Add"}
rust_app {"action":"save","name":"Counter"}
```

The following KVM test uses a disposable ESP with the air gap enabled. QEMU omits all network adapters and disables nested virtualization. The test checks the stored count after a failed upgrade. A second boot uses only the ESP. The saved program must open and double the count from 7 to 14 with the same code digest.

```sh
python3 scripts/test_native_offline_boot.py --efi dist/cranos.efi \
    --volume "$compiler_volume" --pin "$compiler_pin"
```

## Isolated procedural macro expansion

The [worker builder](../scripts/build_macro_worker.py) takes a standalone Rust
2024 proc-macro crate. The host compiles the crate to an object and metadata.
The builder obtains the registration symbol from the metadata. It checks the
order and arity of each function in the expanded compiler registration table.
The linker combines the object with the matching Rust token bridge and the
rust-analyzer SpanId server in one static worker. The build uses the Rust
revision from the compiler volume recipe above. The builder enables dynamic
linking in a temporary target description for the proc-macro crate type.
CranOS loads only the resulting static ELF.

The following test needs the pinned nightly with rust-src. The offline command
uses a populated Cargo cache and the pinned Rust sources. The `--fetch` option
can replace `--rust-dir "$RUST_TREE"` on a connected build host. That option
downloads five files from the pinned Rust revision and allows Cargo downloads.
Both modes check the same SHA-256 values and Cargo.lock.

```sh
work=$(mktemp -d)
python3 -B scripts/test_macro_worker.py
python3 -B scripts/build_macro_worker.py --rust-dir "$RUST_TREE" \
    --source tools/native-rustc/macro-worker/examples.rs --out "$work/macro.elf"
python3 -B scripts/test_macro_worker_boot.py --efi dist/cranos.efi \
    --worker "$work/macro.elf" --volume "$compiler_volume" --pin "$compiler_pin"
```

Each expansion gets a fresh process with a 32 MiB limit and a ten-second CPU
budget in the boot test. Its workspace contains only a UTF-8 file named
`request`. Three newline-terminated fields precede the input. They contain
`CRNMAC1`, the Rust function name and the attribute byte count. The worker
splits the remaining bytes at that UTF-8 boundary. Function and derive
macros require zero attribute bytes. The entire request fits in 8192 bytes.

A successful worker exits with code zero. Its stdout contains `CRNMAC1` and
a decimal byte count on separate lines followed by exactly that many UTF-8
bytes. The output limit is 16384 bytes plus the header. The reader must
reject a fault, a cancelled request or a malformed reply. The test checks
all three macro forms and the result after a panic and cancellation.

The test can omit both compiler arguments for the expansion checks. With a
verified compiler volume, the test exercises both standalone client-scheduled
expansion and an end-to-end `v3` frozen build (`build --frozen PIN --exec`)
that executes pinned `macros/*.elf` workers directly inside CranOS before
loading `bin/rustc`. In a `v3` frozen plan, each unit may declare up to eight
`macro:<worker_path> <request_path> <output_path>` records (at most 32 total):
`worker_path` must be a `755` ELF under `macros/` verified against the
`CRANSRC1` volume pin and kept outside the `rustc` workspace, `request_path`
must be a verified `cranos/` or `vendor/` file within 8192 bytes, and
`output_path` must be a unique `.rs` path under `gen/`. Each expansion runs in
a fresh 32 MiB / 10 s isolated worker containing only `request`, fails closed
on any fault, non-zero exit, stderr output, or malformed `CRNMAC1` frame, and
seals the verified token stream read-only into the compiler workspace at
`output_path` (dropping pre-pass-only macro worker binaries before `rustc` loads).

In a `v4` frozen plan, each unit may also declare inline compiler-invoked proc-macro
dependencies via `proc-macro:<alias> <worker_path>`. Each unit receives deterministic
`CARGO_MANIFEST_DIR`, `CARGO_PKG_NAME`, and (when verified regular files exist under
`<manifest_dir>/out/`) `OUT_DIR=/<manifest_dir>/out` in its compiler environment. Each worker built by
`scripts/build_macro_worker.py` embeds its crate metadata in a non-`SHF_ALLOC` `.rustc`
ELF section (outside every `PT_LOAD` segment, adding zero worker RAM). The build service
grants referenced inline `macros/*.elf` binaries read-only into the compiler workspace and
passes `--extern=<alias>=/<worker_path>` and `-Ldependency=/macros` (including for
downstream units that transitively depend on a re-exported proc-macro). When `cranos-rustc`
expands a `#[proc_macro]`, `#[proc_macro_attribute]`, or `#[proc_macro_derive]` item, it
reads `.rustc` metadata directly without `dlopen` and dispatches the expansion via
`SYS_SPAWN_WAIT` to the verified worker binary. The kernel confines every `macros/*` child
to a fresh Ring-3 address space with read-only workspace access, no nested child spawning,
a 64 MiB memory ceiling, and a 10 s CPU limit. Inline workers speak `CRNMAC2` (up to
512 KiB request / 4 MiB reply), transporting a structured UTF-8 token tree tagged with
distinct `call_site`, `def_site`, `mixed_site`, and caller-input spans (with automatic
`CRNMAC1` fallback for legacy workers) so cross-edition procedural macros preserve
hygiene and stability attributes; compiler diagnostic/file-tracking callbacks remain open.
Large multi-unit builds (such as full-kernel and Stage 6 self-hosted compiler builds)
provision a 64 MiB Ring-3 worker stack (`WORKER_STACK_MAX_LEN`, vs 8 MiB default), up to
6 GiB worker memory ceiling, 5 ms cooperative slices, and a 10 GiB kernel heap tier on
hosts with at least 20 GiB RAM.

The build service keeps the verified toolchain pin on the immutable `CRANBLD1`
volume. For Stage 6 self-hosting compiler and linker bootstrap without mutating
that volume, any native `build` command may also pass `--compiler-build ID`
and/or `--linker-build ID` referencing a deliberately pinned `native_process`
build's `app.elf` artifact; the kernel loads the candidate compiler or linker in
the same isolated Ring-3 worker sandbox, mounts only the verified target sysroot
without reading `CRANBLD1`'s `bin/rustc` when `--compiler-build` is active,
records `compiler_build=ID compiler_sha256=HEX` and/or
`linker_build=ID linker_sha256=HEX` in the build metrics, and keeps the
immutable `bin/rustc` and `bin/ld` intact for immediate recovery if a candidate
fails. All `NativeLayout::Kernel` compilations pass `-Cno-redzone=yes` so
Ring-0 interrupts never clobber the x86-64 red zone.
Frozen plans may also compile their own `core`, `compiler_builtins`, and Rust
`std` sysroot crates from source (recording `sysroot=self-hosted`, mounting only
the target specification from `CRANBLD1` with zero prebuilt `.rlib`/`.rmeta`
archives, supporting `priv:` and `noprelude:` dependency bindings, key-value
`cargo:rustc-cfg=KEY="VAL"`, `cargo:rustc-check-cfg=cfg(KEY, values(...))`,
immutable package/stdlib metadata env vars, and linking the natively built
`core` and `compiler_builtins` archives after reclaiming intermediate `.rlib`
files before `cranos-ld` runs) or compile `cranos_hosted` from source (recording
`runtime=self-hosted` and excluding prebuilt `libcranos_hosted` and
`libcranos_runtime` from the mounted sysroot). A `v5` self-hosted sysroot plan
may also declare `target:x86_64-cranos-none-elf` before its first unit to
compile the `cranos_rustc` compiler host target (`os = "cranos"`) using the
kernel's deterministic built-in target specification with zero `CRANBLD1`
target libraries mounted.

## Request contract

A client sends `POST /build/toolchain/verify` with a JSON object. The required `sha256` field holds the manifest pin. An optional `commit` field pins the rustc revision. The response contains an integer `id`. The client polls `GET /build/toolchain/status?id=N` or sends `POST /build/toolchain/cancel?id=N`. A scan ends in `verified`, `failed` or `cancelled`. A second start fails while a scan runs. A stale ID cannot cancel a later scan.

A client can pass a `toolchain` object to `POST /worker/start`. The object requires `sha256`, `commit` and a nonempty `files` array of exact manifest paths. The worker keeps those relative paths. A child shares the same workspace. A request can select an ESP worker such as `PROBE.ELF` or name a granted executable as `elf` with the value `bin/ld` or `bin/rustc`. The latter paths never fall back to the ESP.

The kernel opens the pinned volume for each job and rechecks every selected file during the copy. A prior scan confers no authority. A cancelled job drops its partial workspace. A failed grant prevents process creation. A worker can create writable outputs alongside its inputs.

## Run a built executable in a fresh workspace

A client can submit a successful `vm_exec` output to `POST /worker/start`.
The request identifies the exact executable through its positive `build_id`
and `artifact` name. A later build replaces the current outputs. A pin keeps
an earlier build available.

```json
{"build_id":7,"artifact":"app.elf","args":["app"]}
```

The worker service copies the executable before queueing the job. The loader
checks the worker ABI and the memory budget as usual. The new workspace starts
empty. The request can supply its own inputs and toolchain grants. For example,
a build script can receive just `bin/rustc` and a `RUSTC` environment value of
`/bin/rustc`. The source tree and compiler grants from the build stay private
to that build.

The service rejects a missing selector field or a request that also sets `elf`.
It rejects stale IDs and kernel outputs. The default ESP worker remains available
when the request omits all executable selectors.

## Volume format

The image occupies one complete raw namespace. Every region starts at a 4096-byte boundary. The first page contains the eight bytes `CRANBLD1`, a little-endian u32 manifest length and a 32-byte SHA-256 digest of the unpadded manifest. The remaining header bytes are zero. The next pages hold the manifest. Its first four lines hold `rustc=`, `commit=`, `target=` and `abi=`. The ABI value uses 16 hexadecimal digits. Each remaining line holds the file SHA-256 in hex, decimal byte length and relative path with one space between fields. Paths follow strict ascending byte order. The payloads follow that order with page padding after each file. Hashes cover the exact file bytes. The reader rejects a volume with extra or missing pages. The manifest has a 128 KiB limit and a maximum of 1024 entries.
