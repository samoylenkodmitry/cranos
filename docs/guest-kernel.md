# Linux kernel of the guests

`cranos.efi` holds one Linux 6.18.65 kernel. Each container, each build job and the
[storage service](private-files.md) start with it. An installed Linux system supplies no
part of it. A [host test](../crates/cranos-runtime/tests/own_system.rs) finds a new path to
such a system in the kernel sources. It lists the readers that still exist.

The [graphics service](venus-guest.md) and a container with a graphics card of its own have
NVIDIA modules in their images. The modules fit only to the kernel of their build, so these
guests still read `vol0:/boot/vmlinuz-linux-lts`. Point 104 of
[issue 415](https://github.com/samoylenkodmitry/cranos/issues/415) removes this.

CranOS does not read `/cranos/vmlinuz-cranos-app` and `/cranos/vmlinuz-cranos-storage`
any more. An older CranOS still needs these files.

- The drivers are part of the kernel. It loads no modules and has no PCI bus.
- [CranOS names the devices](../crates/cranos-runtime/src/guest_kernel.rs) on the command line at each start.
  A container has seven of them. The storage service has one for each partition.
- The [stored Linux](architecture.md#the-container-model) for all programs has this kernel in its
  memory. A checksum from the build is a part of its identity, so an update with another kernel
  prepares it again one time.
- A program from its kept memory comes back as it was after an update. It runs on with its old kernel
  and its old memory size until the person quits it. A size from the settings counts only for a guest
  of its own. A clone of the stored Linux always has the automatic size.
- An idle processor of a guest sleeps until its next timer. It does not wake 250 times in a second.
- A request can name another kernel as a file. The name `cranos` means this one.

## Build

`scripts/build.sh` builds the kernel on x86-64 Linux. The first build takes some minutes. The
result goes into `~/.cache/cranos/guest-kernel`, so each checkout reuses it until the
[configuration](../scripts/guest_kernel/linux.config), a patch or the
[builder](../scripts/guest_kernel/build.py) changes. The build needs Python 3.11 or later, GCC,
binutils, GNU make, patch, flex, bison, bc, Perl, the development files of OpenSSL and libelf, GNU tar, xz, lz4 and kmod.

Another system cannot build it. Set `CRANOS_GUEST_KERNEL` to the `bzImage` from the CI artifact
`guest-kernel` there. The value `none` makes an EFI without a Linux kernel for tests of the desktop.

The builder also works alone:

```sh
out="$PWD/dist/guest-kernel"
python3 -B scripts/guest_kernel/build.py --out "$out" --jobs 4
modinfo -b "$out" -k 6.18.65-cranos-app -F filename virtio_mmio
```

It checks the source before it unpacks it:

| File | SHA-256 |
| --- | --- |
| [`linux-6.18.65.tar.xz`](https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.18.65.tar.xz) | `c92606f956f09dc50b5a0e2af9e86763fce27ada1647de97f8d1ac8cfc95801d` |

kernel.org publishes [this checksum](https://cdn.kernel.org/pub/linux/kernel/v6.x/sha256sums.asc). The
option `--archive /path/to/linux-6.18.65.tar.xz` uses a local copy with the same check. The output
has `bzImage`, the resolved `config`, `manifest.json` with the checksums, the folder `source` and a
private `lib/modules` tree. The query above returns `(builtin)`. The tree has only this list of drivers.

The configuration uses the Linux defaults for each option without a line. The launcher uses debugfs to
distinguish two VirtIO console ports on Linux 6.18. It mounts debugfs read-only for that lookup. The
kernel has the ALSA loopback device, and it runs 32-bit programs for Wine.

## Patches

The builder applies each `*.patch` of its folder. A patch that does not fit stops the build.

| Patch | Reason |
| --- | --- |
| [`ext4_orphan_file.patch`](../scripts/guest_kernel/ext4_orphan_file.patch) | A mount read each block of the orphan file and waited for it. An image of 700 MiB has 43 such blocks, one of 3 GiB has 192. The kernel now asks for all of them at once. |
| [`fuse_old_page.patch`](../scripts/guest_kernel/fuse_old_page.patch) | A second open during a write could leave a reader with zeros at the end of a file. A shared mapping could then overwrite the first change on disk. |
| [`ntfs_packed_files.patch`](../scripts/guest_kernel/ntfs_packed_files.patch) | A read of a packed file on NTFS never ended. The reader had locked the next pages for its read-ahead, and the driver waited for these locks. The storage service has one thread, so one such file stopped all disks. The driver now takes a temporary page in place of a locked one. |
| [`program_read_around.patch`](../scripts/guest_kernel/program_read_around.patch) | One touch of a page in a mapped library read 8 MiB around it. A program start touches a large library at about twenty places, so all of it came into memory. The limit is now 512 KiB. |

FUSE can replace a cached page while a write waits for a reply from the file server.
The guest copies only the bytes accepted by the server into the replacement page under its lock.
The merge preserves edits outside that range on a dirty page. The guest drops clean pages
without writing them back so a reader can see changes from another guest.

One timing window remains. A writeback of the old data could finish after the server accepts
the write but before the writer checks the replacement page. The page then looks clean.
The guest cannot tell whether the server still has the accepted bytes.

Linux takes the size of its read-ahead from the disk, and the disk of CranOS asks for large
requests. The limit counts for each open file with a mapping of code. The loader maps the tables
of a library from the same open file, so they get it too. All other files keep 8 MiB. A plain read
of a large file needs this size for its speed.

On an RTX 2070 computer the first start of an OpenGL program over X11 reads 85 MiB instead of 196 MiB.
Its first picture comes after 374 ms instead of 446 ms. A GTK 4 dialog needs 480 ms instead of 549 ms.
Each of the two needs about 116 MiB less memory. Limits of 1 MiB and 2 MiB gave a smaller gain.

## License

Linux has the license GPL-2.0, and so have the patches. The CI artifact `guest-kernel-source` has the source archive, the
configuration, the patches and the build script. The artifact with the EFI names it in `dist/linux-source.txt`.
Give both to a person who gets a copy of the EFI from you.

## Test a disposable guest

The smoke test requires KVM access, QEMU with the x86 microvm machine,
a static C toolchain, GNU cpio and e2fsprogs. The test creates a temporary
read-only ext4 image. The VM has no network interface or host mounts.

```sh
python3 -B scripts/guest_kernel/test_builder.py
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage"
python3 -B scripts/guest_kernel/test_boot.py --kernel "$out/bzImage" --invalid
python3 -B scripts/guest_kernel/test_late_disks.py --kernel "$out/bzImage"
python3 -B scripts/guest_kernel/test_old_page.py --kernel "$out/bzImage"
python3 -B scripts/guest_kernel/test_mapped_code.py --kernel "$out/bzImage"
python3 -B scripts/guest_kernel/test_packed_files.py --kernel "$out/bzImage"
```

The probe checks block read-only status and writes through a temporary overlay.
It checks the virtual GPU, two distinct console numbers, FUSE, TUN and ALSA
device nodes. The negative test requires the specific missing app marker error.
A kernel panic or timeout fails the test.

The third test stores a running guest without a disk and wakes copies of it with their own disks.
It uses one, two and three processors. A sleep from before the wake must end after it. The guest must
keep the TSC as its clock, and an idle processor must have less than 50 ticks in a second.

The fourth test holds each write until a second program reads the old text. The reader must see
the accepted bytes after the reply. The test also changes a separate byte through a shared mapping
before the reply. It checks the result on disk and after a new open, even when the server accepts
only part of the write or rejects it. A six-byte write at offset 4094 crosses a page boundary.
The test edits both pages and checks short writes that stop before or after the boundary
as well as one that stops exactly there.

The fifth test touches one page of a file with 32 MiB and counts the pages in memory. A mapping of code
and the tables beside it bring at most 512 KiB. A mapping of plain data brings 8 MiB. A plain read
has several MiB ahead.

The sixth test writes a file of 24 MiB to an NTFS disk that packs each new file. It compares all bytes
after a read, through a mapping, through a pipe and after a request to read ahead. Two processes also
read different pages of the same 64 KiB at the same time. The disk is mounted again before each part,
so no page is in memory. The test needs `mkntfs` of ntfs-3g.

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

## Limits of these tests

The QEMU probe replaces the first program of the guest and uses the virtual devices of QEMU.
The results cover the start of Linux and software rendering. A test inside CranOS needs a
processor with AMD SVM. [Issue 5](https://github.com/samoylenkodmitry/cranos/issues/5) tracks
the remaining hardware measurements from UEFI to fresh Chrome pixels on
`google.com`, including networking and GPU presentation.
