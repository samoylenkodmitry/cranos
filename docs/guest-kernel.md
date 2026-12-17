# Optional Linux kernel for application guests

CranOS owns the devices and starts the [Linux application guest](linux-window.md).
This experiment builds a separate x86-64 Linux 6.18.65 kernel. The builder
leaves the installed LTS kernel, app catalog and boot files unchanged.
The GPU service and guests with physical PCI devices still need their own kernels.

## Build

An x86-64 Linux build host needs Python 3.11 or later and a Linux kernel
toolchain. The build uses GCC, binutils, GNU make, flex, bison, bc, Perl,
OpenSSL and libelf development files, GNU tar, xz, lz4 and kmod.
These commands run from the repository root without root privileges.

```sh
out="$PWD/dist/linux-app-6.18.65"
python3 -B scripts/guest_kernel/build.py --out "$out" --jobs 4
modinfo -b "$out" -k 6.18.65-cranos-app -F filename virtio_mmio
```

The builder checks the upstream [source checksum](https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc)
before extraction. The option `--archive /path/to/linux-6.18.65.tar.xz`
uses a local copy with the same check. Each run requires a new output directory.
The builder publishes the directory after it verifies the resolved configuration,
x86-64 boot header and built-in driver index. The directory contains
`bzImage`, the resolved `config`, a private `lib/modules` tree and
`manifest.json` with source and artifact hashes. The example query returns
`(builtin)`. The index contains metadata only.

The fragment in `scripts/guest_kernel/app.config` uses Linux defaults for
unspecified options. The kernel includes the six VirtIO MMIO mappings from
`scripts/cranos_builder_init.c` because a built-in driver needs the addresses
before guest init runs. The launcher uses debugfs to distinguish two VirtIO
console ports on Linux 6.18. It mounts debugfs read-only for that lookup.
The kernel includes the ALSA loopback device and keeps 32-bit execution for
Wine. The kernel omits module loading and physical bus discovery.

## Test a disposable guest

The smoke test requires KVM access, QEMU with the x86 microvm machine,
a static C toolchain, GNU cpio and e2fsprogs. The test creates a temporary
read-only ext4 image. The VM has no network interface or host mounts.

```sh
python3 -B scripts/guest_kernel/test_builder.py
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage"
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage" --invalid
```

The probe checks block read-only status and writes through a temporary overlay.
It checks the virtual GPU, two distinct console numbers, FUSE, TUN and ALSA
device nodes. The negative test requires the specific missing app marker error.
A kernel panic or timeout fails the test.

The optional Chrome comparison requires the x86-64 Arch packages from the
[application image build](linux-window.md), including Chrome and Xvfb.
The comparison uses the matching stock kernel and module tree. The example
assumes an extracted Arch Linux LTS package with `lib` pointing to `usr/lib`
inside the temporary tree. An installed module tree uses the default root `/`.
The test copies dependencies from `modprobe --show-depends` into a private
initramfs. Compressed Arch modules require zstd.

```sh
stock=/path/to/extracted-root
release=6.18.65-1-lts
depmod -b "$stock" "$release"
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage" \
  --chrome --runs 6 --compare-kernel "$stock/lib/modules/$release/vmlinuz" \
  --modules-root "$stock" --compare-release "$release"
```

Each pair uses the same disk with a fresh home in each VM. The order reverses
after each pair. Host elapsed times start at QEMU launch. The serial records
mark guest init and driver readiness. The Chrome test runs the regular launch
and session scripts under Xvfb. A test client samples eight adjacent pixels
every 10 ms in place of the CranOS X11 bridge. The first matching color marks
`paint_ms`. A second color from the local page marks `changed_ms`.
The host page cache can stay warm across launches.

## Chrome audio in a packaged image

The stereo test uses a trusted application image with Chrome and the
`--audio` option. Each kernel needs its own matching image. The builder
accepts a private module tree for both built-in and loadable drivers.
The stock example uses the extracted package and index from the previous
section. The test host also needs the ALSA and XTest development files.

```sh
python3 -B scripts/linux_app/build.py --out "$out/browser" \
  --modules-root "$out" --audio 6.18.65-cranos-app
python3 -B scripts/linux_app/build.py --out "$stock/browser" \
  --modules-root "$stock" --audio "$release"
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage" \
  --chrome-audio "$out/browser/desktop.img" --runs 6 \
  --compare-kernel "$stock/lib/modules/$release/vmlinuz" \
  --modules-root "$stock" --compare-release "$release" \
  --compare-chrome-audio "$stock/browser/desktop.img"
```

A single run needs only `--kernel` and `--chrome-audio` for a built-in
kernel. A modular kernel also needs `--release` and its module tree.
QEMU attaches the application disk read-only. Guest init grants speaker
access for this test. The regular launcher loads the packaged audio drivers.
The observer clicks the page after both colors appear. Web Audio sends
1 kHz to the left channel and 500 Hz to the right. The capture helper
reports `audio_ms` after 100 matching five-millisecond periods.
The measurement ends at the speaker hypercall boundary. CranOS still
needs a separate check of the catalog grant and physical speaker output.
The local page excludes DNS and network time.

## CranOS integration

The QEMU probe replaces guest PID 1 and uses QEMU's virtual devices.
The results cover Linux startup and software rendering. A separate CranOS
trial needs a matching initramfs. These commands prepare a private copy
of the regular CranOS guest init without stock kernel modules.

```sh
trial=$(mktemp -d)
cc -Os -ffreestanding -fno-stack-protector -static -nostdlib -mstackrealign \
  scripts/cranos_builder_init.c -o "$trial/init"
python3 -B scripts/build_guest_initramfs.py --init-bin "$trial/init" --out "$trial/CRANOSBL.CPO"
```

The trial still needs a disposable CranOS boot with matching app images and
render hooks for built-in drivers. The stock render initramfs loads modules
from its own kernel release. The installed configuration must stay intact.
[Issue 5](https://github.com/samoylenkodmitry/cranos/issues/5) tracks
the remaining hardware measurements from UEFI to fresh Chrome pixels on
`google.com`, including networking and GPU presentation.
