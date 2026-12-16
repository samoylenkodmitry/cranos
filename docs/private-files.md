# Private files for independent programs

CranOS grants access to one directory per installation. A process keeps that grant until exit. A fresh launch checks the current executable against the trusted installation policy. Hiding a window leaves its process alive. A missing grant leaves a program free to draw and handle input.

The [test](../scripts/test_storage_boot.py) uses an extra NVMe image in QEMU. All four boots use fresh EFI disks. Two installations of the same executable write the same name. Each sees an empty directory first. Both read the expected bytes after restart. The third registration has the wrong hash. A missing disk yields an unavailable result. The last boot revokes the first grant and confirms the second still works. The test compares the disk contents after each read-only session.

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_storage_boot.py --efi dist/cranos.efi \
    --app dist/private.elf --capture dist/private-test
```

## Provisioning in QEMU

The [image creator](../scripts/make_data_volume.py) creates a new regular file and refuses to replace an existing path. It prints a random 16-byte ID in hexadecimal. QEMU attaches this file as an additional raw NVMe device. A trusted installer writes the ID on line one of `EFI/cranos/DATA.CFG`. Each following line has a decimal slot number from 0 to 15, a registered uppercase ELF filename and the SHA-256 digest of the executable. Whitespace separates fields. The policy limit is 4096 bytes. Duplicate slots or names invalidate the policy. The [launcher](processes.md) reads its own manifest.

The kernel requires one matching NVMe namespace with the expected size and header. The kernel checks the header again on each request. The volume has no partition table. The service has no formatter or EFI fallback. A snapshot records its slot and installed filename. A new release can read earlier data after a trusted update of the digest for that filename. Reassigning an occupied slot to a different name fails.

The policy assumes a trusted boot disk. The checksum detects damage. Anyone with direct access to the disk can read the contents or replace the policy. The service has no encryption or authenticated publisher identity. The backup procedure below uses independent disposable disks. Personal data migration remains untested. Existing saved handlers retain their EFI records.

## Process protocol

The [constants](../crates/cranos-runtime/src/files.rs) define the wire values. A program places a zero-padded name in the first 32 bytes of its output buffer. A name contains 1 to 32 ASCII letters, digits, dots, underscores or hyphens. A leading dot is invalid. A write places up to 16 KiB immediately after this field. The process returns `READ` or `WRITE | length` in place of a frame. The host restores its own page table before it accesses the device.

The next entry receives a service result in RDX. A successful read returns `OK | length` with the bytes after the name. A successful write returns `OK`. Failure values distinguish missing files and unavailable volumes. They also cover denial, invalid messages, full storage and I/O errors. The [fixture](../crates/cranos-user/src/bin/private.rs) illustrates the continuation. Each frame permits four requests in total. All entries share the original user CPU budget. The scheduler returns to the desktop while the controller works. The [loader](processes.md#launch-and-cancellation) reads the executable and its grant policies in a single FAT revision.

## Recovery

Each slot holds two 68 KiB snapshots. Each snapshot fits eight files with at most 64 KiB of combined content. Writes replace one whole file. The service validates both snapshots and selects the highest complete generation. It writes the next generation to the other bank. It waits for the NVMe flush and compares the bytes after readback. A flush error leaves the final state uncertain. An application should read the file again before it retries.

Two zero banks mean an empty directory. The reader refuses a nonempty slot with no valid copy. A checksummed unknown format also blocks writes. The [runtime tests](../crates/cranos-runtime/tests/files.rs) inject partial writes and flush failures. They also test replacement at the quota and rejection of a reassigned directory. The prototype supports whole-file reads and replacement. Deletion remains open.

## Device ownership and cancellation

Each application holds a file grant. Each file request takes an owned copy of its message. The scheduler polls the request between desktop updates. The driver checks the completion queue once per desktop turn. A pending operation releases the CPU immediately. Each controller accepts one asynchronous command at a time. Another file request retries on its next turn. A synchronous caller drains the current command before it reuses the queue. A save can still wait for that command. The completed reply stays with its original owner. The test volume has a dedicated controller.

The [driver](../crates/cranos-kernel/src/nvme/background.rs) uses its own DMA buffer. Each command owns a separate reply. Only a live request can copy its response into an application. A stop drops the request and cancels future transfers. The controller completes an already submitted write and its flush even if the receiver exits. A later read may therefore see a committed update.

The [command queue](../crates/cranos-kernel/src/nvme/queue.rs) holds the DMA buffer after a read timeout. A new request checks for a successful completion with the original command ID. The driver discards the late result before it starts the new request. An absent completion blocks reuse. An unexpected ID or a failed late completion retires the queue until reset. A timed-out write or flush also requires reset because its commit status remains unknown. The driver never retries that write.

The [synchronous path](../crates/cranos-kernel/src/nvme/io.rs) uses the same controller-owned DMA region as the cooperative path. This includes aligned reads for Linux home volumes. The driver copies the data into the caller's memory after a successful completion. Large aligned reads incur an extra copy. The controller reserves up to 512 KiB for each synchronous transfer. The cooperative path retains its 128 KiB limit. An unplugged controller or an uncertain write still needs a reset. A namespace can return on the same running controller.

The [host tests](../crates/cranos-runtime/tests/nvme_queue.rs) simulate queue memory and time. Run them with `cargo +nightly test -p cranos-runtime --test nvme_queue`.

The [slow disk test](../scripts/test_io_boot.py) limits a disposable NVMe drive to 256 KiB per second. A moving window must complete two updates while a reader still waits for its initial reply. The test ends the run, opens a different installation and restarts the first. Both installations save data. The test checks the contents of both directories and rejects the stale run.

```sh
python3 scripts/test_io_boot.py --efi dist/cranos.efi --app dist/cadence.elf \
    --store dist/private.elf --capture dist/delayed
```

## Delayed read and live namespace replacement

The [recovery test](../scripts/test_nvme_recovery.py) uses fresh files in a temporary directory. It needs QEMU with KVM and hotplug support for `nvme-ns`. The test ran on QEMU 11.1.3. The monitor listens on a private Unix socket.

The test delays the second read past the five-second command timeout. It releases the throttle and waits for the late completion. A fresh instance saves a file and opens it again. The test then removes the virtual namespace while the desktop runs. It attaches a different volume of the same size. The application rejects its ID. The test checks the bytes of both volumes after the original returns. This covers the native private file service. A live Linux guest with a mounted filesystem needs separate testing.

```sh
bash scripts/build_user.sh
python3 scripts/test_nvme_recovery.py --efi dist/cranos.efi --app dist/private.elf
```

## Select a file for another process

The desktop shows **Files** in the title bar after the loader verifies the installation against DATA.CFG. Open two registered programs. The owner can select a name with **Next file** and choose **Allow** for a running recipient. The dialog identifies installations by registered ELF filename because different applications can have the same display title. The trusted desktop can replace the one selection for each recipient. No program request or application tool argument can mint a grant. Anyone with full desktop input access can operate the picker. The remote console must therefore be trusted.

The receiver gets a `SELECTION_CHANGED` event. A `READ_SELECTED` request takes no length or input path. The service reads the current contents of that single file and returns a fresh frame with the name in the first 32 bytes and the payload after it. Private writes continue to address the receiver's own slot. The owner can open **Files** again and choose **Revoke**. An outstanding read checks the grant on each poll. Revocation prevents delivery of a pending reply. It cannot erase previously delivered bytes. Closing a view preserves its process. Stopping either process retires access. A new run needs a fresh selection.

## Independent document recovery

The trusted installer creates a second volume with `scripts/make_data_volume.py` and writes its distinct 32-digit hexadecimal identifier into `EFI/cranos/BACKUP.ID` on the boot disk. The loader reads this optional file with the installation policy. A missing, zero, malformed or identical ID disables backup controls.

1. The owner selects **Files** and the desired document, then **Back up**. The service copies just that name to the matching installation and slot on the backup disk. It verifies the flushed bank and retrieves the file through the normal directory reader.
2. The installer provisions an empty replacement data volume. DATA.CFG must identify that volume with the original slot and registered name. The backup disk retains its own ID.
3. The owner chooses **Show backup**, selects the document and chooses **Restore**. A repeated copy with the same bytes succeeds. A different existing document blocks the transfer in either direction. Programs that automatically create a default file on startup need an installation that leaves that name free for recovery.

This operation makes one verified copy per name. Updating a backup of changed content requires a new destination. Closing the dialog cancels outstanding work. An already submitted write can complete. The operator can repeat the copy to check the bytes. The two private volumes must remain attached during each transfer. The process file service does not interpret Linux guest home filesystems.

The [desktop test](../scripts/test_shared_boot.py) uses separate disposable NVMe images. It detaches the original before restore. The last boot checks the file from the replacement with the backup disk absent. KVM also exercises revocation during a throttled transfer. The host tests suspend the reader immediately before delivery.

```sh
python3 scripts/test_shared_boot.py --efi dist/cranos.efi --app dist/private.elf \
    --reader dist/selected.elf --capture dist/shared
```
