# Pinned source snapshots

A source store shares file contents across revisions. The publisher exports one Git commit with its tracked Cargo.lock. It ignores the developer's working files. The snapshot contains the workspace under `cranos/`, the vendored packages under `vendor/` and a copy of the standard library lockfile under `rust-src.lock`. The file `snapshot.json` identifies the Git commit and rustc revision.

The publisher uses the installed rust-src manifest as a second input to Cargo. A workspace and its standard library can require different versions of a crate. A workspace-only export of revision `6458bf9` missed the `cfg-if` version required by the standard library. Both versions can coexist in the versioned vendor directory.

Cargo places packages in `vendor/crates/packages`. A package in a Git workspace can read files outside its own directory. Cargo omits those files during vendoring. The workspace declares these inputs under `[workspace.metadata.cranos.git-inputs]` in `Cargo.toml`. Each key selects one Git package. Each path starts at that package's manifest directory. The publisher copies regular data files from the locked Git revision and preserves their relative locations within `vendor/`. It rejects links and conflicting contents.

The application build needs these inputs even when Cargo metadata succeeds. Cranpose reads a guide during its build. A second package embeds shared chat assets. CI restores a snapshot into an empty directory and runs `scripts/build_user.sh` with an empty Cargo home in offline mode. Earlier snapshots without these declarations can still build the default kernel. They may lack application inputs.

## Publish and restore

The host needs a nightly compiler with rust-src. A publisher can fetch missing packages. The following example uses cached packages. The caller supplies an existing lockfile for a revision without a committed one. A tracked lockfile takes precedence and a conflicting input fails.

```sh
set -e
channel=nightly-2026-10-03
store=$(mktemp -d)
export CARGO_NET_OFFLINE=true
pin=$(python3 -B scripts/pack_source_store.py "$store" --toolchain "$channel" --lockfile Cargo.lock)
cargo +"$channel" run --offline -p cranos-runtime --example unpack_source_store -- "$store" "$pin"
cargo +"$channel" run --offline -p cranos-runtime --example unpack_source_store -- "$store" "$pin" "$store/tree"
cd "$store/tree/cranos"
export CARGO_HOME="$(mktemp -d)"
cargo +"$channel" metadata --all-features --frozen --format-version 1 >/dev/null
cargo +"$channel" build --frozen --release -p cranos-runtime
```

The caller keeps the pin outside the store and selects it explicitly on each restore. A digest verifies bytes relative to that pin. The publisher prints a pin only after it has checked every object. A failed export can leave unreferenced objects. It cannot replace a prior object with different bytes. The reader needs a new destination under a trusted parent. It stages a complete tree before publishing it. A failed read leaves the destination absent.

Rust metadata can contain both the canonical vendor path and the literal Cargo directory with `..`. These flags gave matching release archives for the same host target across two checkout locations with the example layout.

```sh
export RUSTFLAGS="--remap-path-prefix=$PWD=/cranos --remap-path-prefix=$(cd ../vendor && pwd -P)=/vendor --remap-path-prefix=$PWD/../vendor=/vendor"
cargo +"$channel" build --release --frozen -p cranos-runtime
```

## Format and limits

Each regular file occupies `objects/<lowercase SHA-256>`. The index is another object. Its digest is the snapshot pin. It contains UTF-8 records in strict path order. A record contains the digest, octal mode, decimal byte count and relative path. One space separates fields. A newline ends each record. A path can contain spaces. Directories are implicit. The format accepts only modes 644 and 755. It excludes symlinks. The index limit is 16 MiB and 65,536 files. The host extractor limits each file to 128 MiB and the total output to 4 GiB.

The runtime reader checks each payload again before use. A worker can receive a selection of read-only files through `Index::grant`. A selection must fit the existing workspace quota. Cancellation discards the partial workspace. The host checkout uses the same reader for the complete tree.

The [build volume](build-volume.md) holds compiled target libraries separately. This source store supplies build inputs. The native compiler consumes selected source files through a frozen build volume. Arbitrary workspaces still require build isolation. The [roadmap](https://github.com/samoylenkodmitry/cranos/issues/173) tracks those gates.

## Native compilation from a frozen graph

The publisher restores the selected snapshot under a new temporary directory. Cargo resolves one binary or example with an empty cache and the frozen lockfile. Its unit graph supplies the active features and the dependency names for the hosted target. The exporter converts Cargo paths to snapshot-relative paths. It sorts edges by their imported name and emits the dependencies before each consumer.

The host performs dependency resolution. Each compiler invocation runs in its own CranOS worker. The final worker links a static executable. The kernel reports the source snapshot and the exact compiler manifest in the build result. The source volume pin covers the plan and every selected input. The snapshot ID in the plan records the publisher's provenance. The reader verifies the selected bytes against the volume pin. It does not reconstruct the publisher's full Cargo graph.

The following example uses a [compiler volume](build-volume.md) that contains both bin/rustc and bin/ld. The caller supplies its manifest digest in COMPILER_PIN.

```sh
set -eu
channel=nightly-2026-10-03
store=$(mktemp -d)
pin=$(python3 -B scripts/pack_source_store.py "$store" --toolchain "$channel")
cargo +"$channel" build --locked -p cranos-runtime --example unpack_source_store
frozen=$(python3 -B scripts/freeze_build.py "$store/source.img" \
    --toolchain "$channel" --extractor target/debug/examples/unpack_source_store \
    --store "$store" --snapshot "$pin" --compiler "$COMPILER_PIN" \
    --package cranos-boot-info --example sha256)
python3 -B scripts/test_frozen_boot.py --efi dist/cranos.efi \
    --compiler "$COMPILER_IMAGE" --compiler-pin "$COMPILER_PIN" \
    --source "$store/source.img" --pin "$frozen"
```

A running system needs the source and compiler images as separate NVMe namespaces. The caller verifies the compiler volume through `/build/toolchain/verify`. The `vm_exec` tool accepts `backend=native_process` and `cmd="build --frozen SHA256"`. The caller substitutes the source volume pin for SHA256. The optional `--exec` suffix runs the executable. Frozen builds import no RAM files. A request that adds RAM inputs fails. Each successful compiler step seals its output read-only and drops scratch files. Cancellation discards the workspace. Pinned artifacts survive a later failure.

### Current scope

The root uses the hosted worker ABI and the supplied cranos_hosted library. Dependencies use ordinary target libraries. The example computes a SHA-256 digest with cranos-boot-info and the vendored hex crate. Its desktop build reads stdin. The native test runs with empty stdin. The test checks its output against Python hashlib and compares three clean ELF hashes. QEMU permits loopback control through a restricted virtual NIC. The test attaches no Linux builder disk.

The publisher rejects build scripts and procedural macros. The first format covers Rust sources under each package's src directory plus the entry point. A main.rs outside src also brings its sibling modules. The reader grants these files to the whole build. Cargo package environment variables and custom compiler flags have no representation in this version. The worker uses the platform's fixed compiler settings. The plan supports up to 32 units with 32 feature and dependency arguments per unit. The publisher limits the projection to 960 input files and 16 MiB. The combined workspace also needs space for the sysroot and intermediate artifacts.

### Source volume format

The first 4096-byte page holds `CRANSRC1`, a little-endian u32 index length and the index SHA-256. The remaining header bytes are zero. The next pages contain a source index in the format above. Versions 1 through 4 allow 128 KiB for the index. Version 5 allows 2 MiB. Each distinct object starts on a page boundary in order of first appearance. The reader derives offsets from the verified index. The final page ends at the namespace boundary.

The `plan` object starts with `v1 COMPILER_PIN SNAPSHOT_PIN`. Each subsequent row contains a crate name, edition and source path. Optional fields use `+feature` or `alias=earlier_unit_number` with zero-based indices. Every dependency must contribute to the last unit. The kernel constructs the compiler arguments from these typed fields.

### Per-unit files

The `--scoped` option on `scripts/freeze_build.py` selects version 5. The
default publisher still writes version 1. The same command works for the
SHA-256 example above. The publisher includes each package manifest and
its source directory. It includes the package README.md when present.
It stops at nested package manifests. A separate publisher can select
extra files such as generated modules through `write_inputs`.

The header uses `v5 COMPILER_PIN SNAPSHOT_PIN`. Each unit has one
non-executable file named `inputs/N`. N is its zero-based decimal position
in dependency order. The index pins each list along with the plan.
Each line contains one UTF-8 path under `cranos/` or `vendor/` with
a final LF. Paths follow strict byte order. Each list must include the
unit entry point. A list cannot grant the plan or a worker executable.
Version 5 accepts typed `cargo:` settings, explicit `generated:<path> <sha256>`
input pins, and inline `proc-macro:` dependencies (`proc-macro:priv:<alias> <worker>`
for stage-local macros reclaimed on seal, or `proc-macro:<alias> <worker>` for
re-exported macros visible to downstream dependents). Version 3 or 4 handles
pre-expansion through `macro:`.

Before compiling unit 0, the kernel runs a pre-flight closure check across all
units: every `inputs/N` list must cover the unit entry point, all non-executable
generated files under its `OUT_DIR` or `ISLE_DIR`, and any declared `generated:`
entries (whose on-disk SHA-256 payloads are verified up front). Before each
compiler invocation, the kernel re-reads and verifies `inputs/N` and grants the
selected files plus the inline macro workers live for that unit. Sealing the
declared output revokes both the scoped sources and live macro workers, keeping
stage-boundary macro residency strictly bounded while preserving sealed archives
and mounted sysroot libraries. A failed read or cancellation drops the entire
workspace.

Version 5 accepts up to 256 units with a 256 KiB plan and a 4 MiB index. The
plan and sources share 256 MiB on disk. Each list can occupy 256 KiB and select
up to 960 files and 32 MiB of source data (up to 192 verified `cargo:` settings
and 64 `generated:` inputs per unit). The volume can store up to 24 macro
workers (16 MiB per worker, 64 MiB combined on disk), while standard hosted
builds enforce the 32 MiB combined live macro-worker limit at every compilation
stage via stage-boundary reclamation (self-hosted `x86_64-cranos-none-elf`
compiler bootstrap plans retain the 64 MiB ceiling). A stage budget tracker
accounts for live and peak intermediate archives across units and reclaims
intermediate `.rlib`s and unused sysroot metadata via `prune_for_link` without
leaking mounted sysroot capacity into the writable linker budget.

### Frozen compiler settings

A publisher can use `v2 COMPILER_PIN SNAPSHOT_PIN` for a graph with previously
verified build script output. Each compiler record follows its owning unit.
The next unit starts with fresh settings. Existing v1 plans keep their original
syntax.

```text
library 2021 vendor/library/src/lib.rs +std
cargo:rustc-check-cfg=cfg(fast_path)
cargo:rustc-cfg=fast_path
cargo:rustc-env=CFG_LABEL=sample value=1
app 2024 cranos/main.rs library=0
```

The publisher checks the script exit status and fault status first. It passes
the exact stdout bytes to `freeze_build.verified_settings` with the expected
SHA-256 from an independent reference and the frozen package directory.
The function accepts at most 32 KiB of complete ASCII lines. Each
`cargo:rerun-if-changed` line must name a regular file in that directory.
The publisher includes those files in the source projection. The function
returns only compiler records. The publisher appends them to the unit before
`write_volume` computes the volume pin.

The runtime validates up to 32 records per unit within the existing 32 KiB
plan limit. A cfg name starts with a lowercase ASCII letter. It can contain
up to 64 ASCII letters, digits or underscores. The reader reserves `feature`,
`test`, `debug_assertions` and `proc_macro`. A check accepts the single-name
form `cfg(name)`. A configuration variable uses the `CFG_` prefix with one
to 60 uppercase ASCII letters, digits or underscores. Its value can contain
up to 256 printable ASCII bytes. Spaces and equals signs remain part of the
value. The reader rejects duplicate records of the same kind and name.
It rejects raw compiler flags and linker arguments.

The source volume pin covers the final plan. The runtime trusts the publisher
for the association between a script result and its unit. The Cargo exporter
still rejects host steps. Automatic script execution needs a separate scheduler.
The [frozen boot test](../scripts/test_frozen_boot.py) compiles one library
source twice with distinct settings. The root checks for leaks at compile time.

## Native compiler comparison

The [differential test](../scripts/test_native_differential.py) compares
program output against the pinned x86-64 Linux rustc. The Linux host needs
the toolchain from `scripts/build_native_rustc.py` and QEMU with OVMF.
The [compiler volume](build-volume.md) and the reference compiler must
use the same pinned Rust commit. Both compilers use Rust 2024 with
optimization level 2 and panic abort.

```bash
python3 -B scripts/test_compiler_cases.py
python3 -B scripts/test_native_differential.py --efi dist/cranos.efi \
  --volume "$COMPILER_IMAGE" --pin "$COMPILER_PIN"
```

One CranOS session compiles and runs 1,000 separate programs. Each case
uses one of ten Rust functions with two transformations of its integer
values. The functions cover arithmetic and control flow as well as
collections and formatting. Each case uses identical function source on
both targets. Linux prints the result through its standard library.
CranOS writes the result through the hosted worker ABI. QEMU exposes
only a restricted loopback control connection. The guest boots from
a temporary ESP with a copy of the compiler volume.

The test compares exact results and checks worker memory after each build.
The error report gives the case number. The options `--first 33 --count 1`
select a single case. The option `--repeat 40` runs 40 clean native builds
of each selected case and requires identical ELF hashes within each case.
A failure after several builds can depend on heap reuse. Replay the full
sequence when a single case succeeds in isolation.

The comparison covers the generated programs. The frozen package test
above checks a separate path for dependency builds.
