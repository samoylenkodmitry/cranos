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

The policy assumes a trusted boot disk. The checksum detects damage. Anyone with direct access to the disk can read the contents or replace the policy. The service has no encryption or authenticated publisher identity. The operating system still needs a backup and restore path before personal use. Existing saved handlers retain their EFI records.

## Process protocol

The [constants](../crates/cranos-runtime/src/files.rs) define the wire values. A program places a zero-padded name in the first 32 bytes of its output buffer. A name contains 1 to 32 ASCII letters, digits, dots, underscores or hyphens. A leading dot is invalid. A write places up to 16 KiB immediately after this field. The process returns `READ` or `WRITE | length` in place of a frame. The host restores its own page table before it accesses the device.

The next entry receives a service result in RDX. A successful read returns `OK | length` with the bytes after the name. A successful write returns `OK`. Failure values distinguish missing files and unavailable volumes. They also cover denial, invalid messages, full storage and I/O errors. The [fixture](../crates/cranos-user/src/bin/private.rs) illustrates the continuation. Each frame permits four requests in total. All entries share the original user CPU budget. The current synchronous driver can delay the desktop during a device operation.

## Recovery

Each slot holds two 68 KiB snapshots. Each snapshot fits eight files with at most 64 KiB of combined content. Writes replace one whole file. The service validates both snapshots and selects the highest complete generation. It writes the next generation to the other bank. It waits for the NVMe flush and compares the bytes after readback. A flush error leaves the final state uncertain. An application should read the file again before it retries.

Two zero banks mean an empty directory. The reader refuses a nonempty slot with no valid copy. A checksummed unknown format also blocks writes. The [runtime tests](../crates/cranos-runtime/tests/files.rs) inject partial writes and flush failures. They also test replacement at the quota and rejection of a reassigned directory. The prototype supports whole-file reads and replacement. Shared file selection and deletion remain open.
