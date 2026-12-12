# Independent Cranpose processes

CranOS can run a separately compiled Cranpose app on the desktop. The [sample entry point](../crates/cranos-user/src/main.rs) calls the existing `desktop_app::app::composition_local_example` from the pinned Cranpose source. The compiler links that code and the pixel renderer into the user executable. The kernel reads the executable at launch. The app needs neither a model nor a Linux guest.

The [desktop test](../scripts/test_process_boot.py) installs two copies with the same title. It clicks the first copy and compares the pixels in both counter labels. A third program presents a frame and deliberately stalls on input. The test checks that the original still responds. Hide and reopen retain its state. Stop and restart reset it. The final memory check counts the private pages that remain after each exit.

## Build and run

The kernel and application have separate linker scripts. Both builds use the repository's nightly toolchain.

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_process_boot.py --efi dist/cranos.efi \
    --app dist/cranos-user.elf --stalled dist/stalled.elf --capture dist/process-test
```

The test creates a temporary EFI disk. The stalled program serves only as a test fixture. The kernel requires NX and a preemption timer.

An installation places a trusted ELF in the EFI partition under `EFI/cranos`. The launcher reads `EFI/cranos/APPS.TXT` as UTF-8. Each line has an uppercase 8.3 filename followed by a space and a title. A sample entry uses the following format.

```text
CRANPOSE.ELF Cranpose sample
```

The launcher reads at most four distinct filenames. The manifest limit is 4096 bytes. The filename stem accepts uppercase ASCII letters, digits and underscores. A file can change while an app runs. The current activation keeps its existing pages. A fresh start reads the new file. The manifest carries no publisher signature.

The [application tool](architecture.md#application-routing) exposes the same registrations as the launcher. The `kind` for a standalone executable is `Process`. The host validates the surface ID before delivery. A process receives mouse input through the same bounded queue as a guest window. Hide drops the view and queued events. Stop releases the address space.

## Process contract

The loader accepts static little-endian x86-64 ELF images up to 24 MiB. Load segments occupy disjoint pages inside the [application range](../crates/cranos-runtime/src/process.rs). The entry point must fall inside file-backed executable bytes. Writable memory cannot contain executable pages. A private page table retains supervisor-only mappings for kernel entry and interrupt handling.

The process exports a System V entry point. The host calls it at launch and on each input event. Each new call begins with a new stack frame. A timer resume restores the interrupted stack. The process keeps its heap between calls. The first call initializes a private 16 MiB heap in the sample. The startup budget is 350 ms. Later calls have a 50 ms budget. Each interrupt checks the deadline. The [scheduler](scheduling.md) suspends long entries between desktop turns. Service calls still use synchronous I/O. A client waits for `metrics.published` before it expects pixels from a newly opened window.

| Register | Input |
| --- | --- |
| RDI | Protocol version |
| RSI | Frame time in nanoseconds |
| RDX | A [packed input event](../crates/cranos-runtime/src/surface.rs), a service reply or zero |
| RCX | One on the first call and zero thereafter |
| R8 | Address of the process-owned RGBA output buffer |
| R9 | Buffer capacity in bytes |

A process can request [private file access](private-files.md) or [audio output](audio.md) before it submits a frame. A frame reply encodes the version and dimensions. The host validates it before copying a frame from the fixed buffer. A malformed response terminates the run. The compositor accepts at most 1920 by 1080 pixels. The page counter includes the process page tables and frame buffer. It excludes compositor allocations and file caches.

The current shell provides a fixed-size surface with pointer input. It has no keyboard service or autonomous animation ticks. The next service work covers continuous playback and shared file selection. The [architecture](architecture.md) tracks the separate personal data volume and recovery tests.
