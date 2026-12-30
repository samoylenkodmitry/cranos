# Kernel updates

CranOS keeps Recovery in the distributed EFI executable. The loader selects
other kernels only from its own EFI partition. A failed trial can return to
the last working installation without replacing the EFI executable.

| Role | Files in EFI/cranos | Selection |
| --- | --- | --- |
| Recovery A | Embedded kernel in the loader | Explicit clear or no usable disk image |
| Candidate B | `CRANOS_B.ELF` and `SLOTB.MET` | Verified image with a confirmed trial debit |
| Stable | `STABLE0.ELF` and `STABLE0.MET`, or the corresponding pair with index 1 | Highest valid generation with a matching bootable image |

## Trial

The kernel accepts a named build artifact through `boot_slots` with action
`arm_last`. The kernel copies the bytes to new clusters and verifies them
before it arms B. The loader and kernel accept images from 256 KiB through
128 MiB. The ordinary ESP rescue writer retains its 512 KiB limit.

The build writes two files. `cranos-kernel` has a symbol table. The EFI and a
new slot B hold `cranos-kernel.elf`, the loaded parts of the same kernel. The
EFI holds it packed with LZ4, because the firmware reads the whole EFI at each
power-on. The loader unpacks it to its final place. The slots stay unpacked,
and the hash of a kernel always belongs to the unpacked file.

Keep `cranos-kernel` of an installed build. Only this file gives the function
at a fault address. CI has it in the artifact `kernel-symbols`.

An installer can prepare a trial with `scripts/offline_rebuild_slot_b.sh`.
The installer must preserve an existing promoted B before replacing any
files. The managed staging path does this automatically. A direct overwrite
of the only promoted B outside CranOS would lose the previous image.

The loader accepts existing single-digit attempt counts. The kernel mirrors
new counts, for example `tries=2/2`. Both digits must match. The loader
changes the count in place before starting B. It checks the position and
exact write length. It requires successful flush and close operations.
It opens the file again and checks the entire record. An unconfirmed debit
can cost an attempt. It cannot start a trial. The loader keeps a verified
Stable image in memory in case the firmware stops reading after a failed write.

## Health and commitment

The [V2 handoff](boot-timing.md#clock-and-compatibility) identifies the
running kernel and the boot partition. The kernel resolves that partition by
its GPT identifier from the
[firmware partition protocol](https://github.com/tianocore/edk2/blob/master/MdePkg/Include/Protocol/PartitionInfo.h).
A missing or duplicate mounted identifier disables slot writes. CranOS
currently mounts NVMe EFI partitions. Recovery still works without a mount.

The kernel records trial health in memory after startup and a desktop input
pass. It requires a mounted boot partition and successful CPU worker checks.
A failed or cancelled model load withholds health. Manual model selection
does not require a model. A reboot discards this health record.

| Request | Effect |
| --- | --- |
| `GET /boot/slots` | Reports the booted slot and generation with the active image digest. The response also describes the trial and the newest intact Stable record. |
| `POST /boot/arm_b?tries=1` | Arms an existing B for one to five attempts. The next boot must establish health. |
| `POST /boot/promote` | Requires the current healthy trial. The kernel checks the live image against the boot digest and the exact post-debit metadata. A failed check returns HTTP 422. |
| `POST /boot/clear_b` | Requests Recovery A. The Stable banks remain on disk. A new arm replaces the clear record. |

The kernel preserves the newest bank with a verified payload. It writes the
other bank on promotion. The kernel verifies the payload before it publishes
the 88-byte record. The record contains the magic `CRANST01`, a little-endian
64-bit generation and a little-endian 64-bit byte count. Two SHA-256 digests
cover the image and the first 56 record bytes respectively. A matching
commit supersedes unused attempts. The loader skips a torn commit or a
damaged image. The checksums detect corruption. They provide no proof of
publisher identity.

The first managed update copies a legacy promoted B into Stable before
replacing B. An older loader can still pass the original boot structure.
It cannot supply the identity that promotion requires. An older kernel
can read the original prefix. It retains its own update behavior.

## Verification

The [EFI test](../scripts/test_efi_slots.py) uses disposable GPT disks only.
The test boots the release image under QEMU. Distinct trailers give the
candidates different SHA-256 digests without changing executable code.
The test changes B during a live trial and fills the volume before a
promotion. It also checks a read-only disk and a damaged commit. The
optional boundary case uses a 128 MiB ELF.

```sh
cargo test -p cranos-boot-info
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_efi_slots.py --efi dist/cranos.efi --app dist/cadence.elf \
  --kernel target/x86_64-cranos/release/cranos-kernel.elf --boundary
```

The kernel replaces a file on a FAT volume in a fixed order. It writes the
contents and both copies of the allocation table. A flush follows. Then it
writes the directory entry. A second flush follows. The kernel reports
success after this flush. It marks the old clusters as free at the end. This
mark has no flush of its own. A power loss before the next flush of the drive
can leave these clusters without a file. A folder that needs another cluster
gets it after the contents of this cluster are durable.

Settings and other small files go to the disk in the background. The desktop
core hands the contents over and goes on. It polls the writer once in each
pass. The [queue](../crates/cranos-runtime/src/write_queue.rs) keeps the order
of the changes, because a later file can name an earlier one. Several changes
of the same file in a row become one write. All readers get the new contents
from the queue. The writer tries a change a second time after an error. After
the second error the desktop shows a message. A restart waits for the queue.
The answer to a remote request waits for the change that the request made. Kernel updates
run cooperatively through the same background write queue (with chunked SHA-256 verification
and without stalling the desktop core); a driver and a stored tool still write while the
desktop core waits.

A [host test](../crates/cranos-fs/tests/esp_volume.rs) runs this code on
a model of a drive with a write cache. It cuts the power before each command.
It tries 12 results of the cache for each cut. The name must have its old
contents or its new ones. The [boot test](../scripts/test_esp_power_boot.py)
does the same with a running kernel and checks the disk with `fsck.fat`. The
[settings test](../scripts/test_settings_save_boot.py) uses a disk that needs
two seconds for each flush. It changes the volume 50 times, restarts directly
after a change and cuts the power inside of a change. CI runs the host test and
the settings test. No test cuts the power of a real drive. The
[self-hosting roadmap](https://github.com/samoylenkodmitry/cranos/issues/173)
tracks power interruption and watchdog expiry separately.

The [builder integration test](../scripts/test_kernel_staging.py) requires
nested SVM and `debugfs`. The test copies a prebuilt ELF into a disposable
copy of the Linux builder disk. The guest returns it through `vm_exec`.
CranOS rejects a different artifact name and stages the declared output.
The next two boots verify the exact candidate digest and rollback to the
previous installation. This test covers artifact delivery. Native kernel
compilation remains a separate milestone.

```sh
python3 scripts/test_kernel_staging.py --efi dist/cranos.efi \
  --kernel target/x86_64-cranos/release/cranos-kernel.elf \
  --guest-kernel /path/to/vmlinuz-linux-lts --builder /path/to/slotb_builder.img \
  --initrd /path/to/CRANOSBL.CPO
```
