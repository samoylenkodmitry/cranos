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

## Launch and cancellation

The launcher reserves a run before it reads the executable. A second open of the same registration reuses that run. The [metrics](scheduling.md) report `loading` until the program and its grants are ready. A bad image retires the run. A stop discards pending work. The driver keeps any submitted DMA transfer until completion. A replacement has a different run and a separate reply.

The [directory snapshot](../crates/cranos-kernel/src/fat32/snapshot.rs) reads a FAT page at a time. It groups adjacent clusters into reads of at most 128 KiB. The scheduler yields while the disk is busy. A malformed chain fails the read. The loader accepts the image and access policies only if the FAT revision stayed constant through the last read. A concurrent save forces a fresh attempt. Three interrupted attempts retire the run. Missing or malformed policies grant no access.

The [boot test](../scripts/test_launch_boot.py) limits a disposable boot disk to 4 MiB per second. It cancels a launch while the first window continues to animate. It then saves a separate file during the next load. The test checks the revision retry and the saved bytes. A truncated image must fail without affecting the other process.

```sh
python3 scripts/test_launch_boot.py --efi dist/cranos.efi \
    --app dist/cranos-user.elf --clock dist/cadence.elf --capture dist/launch
```

## Process contract

The loader accepts static little-endian x86-64 ELF images up to 24 MiB. Load segments occupy disjoint pages inside the [application range](../crates/cranos-runtime/src/process.rs). The entry point must fall inside file-backed executable bytes. Writable memory cannot contain executable pages. A private page table retains supervisor-only mappings for kernel entry and interrupt handling.

The process exports a System V entry point. The host calls it at launch. It also sends input events, requested animation ticks and service replies. Each new call begins with a new stack frame. A timer resume restores the interrupted stack. The process keeps its heap between calls. The first call initializes a private 16 MiB heap in the sample. The startup budget is 350 ms. Later calls have a 50 ms budget. Each interrupt checks the deadline. The [scheduler](scheduling.md) suspends long entries between desktop turns. The scheduler polls private file requests between turns. Image loading and policy reads follow the same scheduling rule. The `metrics.published` counter reports a new image. A client waits for `metrics.presented` before it expects that image in the framebuffer.

| Register | Input |
| --- | --- |
| RDI | Protocol version |
| RSI | Frame time in nanoseconds |
| RDX | A [packed input event](../crates/cranos-runtime/src/surface.rs), a service reply or zero |
| RCX | One on the first call and zero thereafter |
| R8 | Address of the process-owned RGBA output buffer |
| R9 | Buffer capacity in bytes |

A process can request [private file access](private-files.md) or [audio output](audio.md) before it submits a frame. A frame reply encodes the version and dimensions. The host validates it before copying a frame from the fixed buffer. A malformed response terminates the run. The compositor accepts at most 1920 by 1080 pixels. The page counter includes the process page tables and frame buffer. It excludes compositor allocations and file caches.

The current shell uses [keyboard and resizing](#keyboard-and-resizing). A running animation requests [another frame](scheduling.md#frame-delivery) without waiting for input. The next service work covers continuous playback and shared file selection. The [architecture](architecture.md) tracks the separate personal data volume and recovery tests.

## Keyboard and resizing

The [window reply](../crates/cranos-runtime/src/process.rs) opts an executable into resize and keyboard events for the duration of a run. The original frame type preserves the fixed-size pointer interface. A process cannot switch between a fixed and an adaptive window during a run. An adaptive window can change its animation request on every frame.

A press inside the content area requests keyboard focus. The active Cranpose surface routes each event to the binding of that view. The [window adapter](../crates/cranos-window/src/lib.rs) packs one Unicode scalar in the first 24-bit field. Zero means no text. The upper byte of the low 16 bits of the second field carries the physical keyboard usage. The low five bits encode press and the Shift, Control, Alt and Meta flags. Supported physical keys include letters and digits. The adapter also maps editing and navigation keys. A committed character can lack a physical key. The current service has no composition or shared clipboard protocol.

A drag on the lower right corner requests a new content size. Consecutive pending resize events coalesce. The process updates the existing shell's viewport and drawing buffer. It keeps the composition and the field state. The publisher enforces the 1920 by 1080 limit. Metrics report the dimensions of the last frame for the attached surface.

The [input test](../scripts/test_input_boot.py) opens two standard Cranpose fields under the same title. It compares the rendered text before and after Backspace. It sends text to the second window and verifies the original. A resize and a fresh view must retain the first document. This executable exercises memory within a run. It has no file persistence.

```sh
cargo +nightly test -p cranos-window -p cranos-runtime
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_input_boot.py --efi dist/cranos.efi \
    --app dist/input.elf --capture dist/input-test
```
