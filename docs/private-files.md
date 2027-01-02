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

A program that plays sound or draws can save without a wait. It returns `WRITE_LATER | length` with the same buffer as for `WRITE`. CranOS copies the message and returns `OK` at once. This `OK` does not say that the file is on the disk. The program runs on, and a later entry has the event `SAVED` with the result. `files::saved` reads it. A program has one such save at a time. Each other file request gets `BUSY` until the program has the event. A stop of the program drops the save, like that of a `WRITE`. The [stream probe](../crates/cranos-user/src/bin/stream.rs) plays its tone during the save. The [music program](../crates/cranos-user/src/bin/music.rs) saves once more after a change that came during a save.

## Recovery

Each slot holds two 68 KiB snapshots. Each snapshot fits eight files with at most 64 KiB of combined content. Writes replace one whole file. The service validates both snapshots and selects the highest complete generation. It writes the next generation to the other bank. It waits for the NVMe flush and compares the bytes after readback. A flush error leaves the final state uncertain. An application should read the file again before it retries.

Two zero banks mean an empty directory. The reader refuses a nonempty slot with no valid copy. A checksummed unknown format also blocks writes. The [runtime tests](../crates/cranos-runtime/tests/files.rs) inject partial writes and flush failures. They also test replacement at the quota and rejection of a reassigned directory. The prototype supports whole-file reads and replacement. Deletion remains open.

## Device ownership and cancellation

Each application holds a file grant. Each file request takes an owned copy of its message. The scheduler polls the request between desktop updates. The driver checks the completion queue once per desktop turn. A pending operation releases the CPU immediately. Each controller accepts one asynchronous command at a time. Another file request retries on its next turn. A synchronous caller drains the current command before it reuses the queue. A save can still wait for that command. The completed reply stays with its original owner. The test volume has a dedicated controller.

The [driver](../crates/cranos-kernel/src/nvme/background/mod.rs) uses its own DMA buffer. Each command owns a separate reply. Only a live request can copy its response into an application. A stop drops the request and cancels future transfers. The controller completes an already submitted write and its flush even if the receiver exits. A later read may therefore see a committed update.

The [command queue](../crates/cranos-kernel/src/nvme/queue.rs) keeps the DMA buffer after a timeout. The driver reuses the buffer only after one of these events: the completion of the lost command arrives, a disabled controller reports `CSTS.RDY = 0`, or the device leaves the bus. Command identifiers continue after a reset. An old completion never ends a new command. The driver never repeats a failed write.

The [synchronous path](../crates/cranos-kernel/src/nvme/io.rs) uses the same controller-owned DMA region as the cooperative path. This includes aligned reads for Linux home volumes. The driver copies the data into the caller's memory after a successful completion. Large aligned reads incur an extra copy. The controller reserves up to 512 KiB for each synchronous transfer. The cooperative path retains its 128 KiB limit. A namespace can return on the same running controller.

The host tests use the source files of the driver. The [queue test](../crates/cranos-runtime/tests/nvme_queue.rs) covers the rings. The [driver test](../crates/cranos-runtime/tests/nvme_driver.rs) uses a model of a controller. The model checks the buffer of each lost command until the end of that command. Run them with `cargo +nightly test -p cranos-runtime --test nvme_queue --test nvme_driver --test nvme_recovery`.

The [slow disk test](../scripts/test_io_boot.py) limits a disposable NVMe drive to 256 KiB per second. A moving window must complete two updates while a reader still waits for its initial reply. The test ends the run, opens a different installation and restarts the first. Both installations save data. The test checks the contents of both directories and rejects the stale run.

```sh
python3 scripts/test_io_boot.py --efi dist/cranos.efi --app dist/cadence.elf \
    --store dist/private.elf --capture dist/delayed
```

## A disk that stops answering or leaves

A command has a limit of 5 s. A flush has a limit of 3 s. The driver reads the status register 10 ms after the start of a command and then every 10 ms. A fatal status or a removed device ends the request at that point. An idle controller gets one look per second.

The [recovery](../crates/cranos-runtime/src/nvme_recovery.rs) advances by one step in each desktop turn. No step waits.

1. The driver sends an Abort for the lost command and waits 25 s for its completion. A slow drive needs no reset.
2. The driver then resets the controller. A fatal status causes the reset at once. The reset covers every partition of the drive. It sends no write. It clears the queues after the controller reports that it stopped. It creates the I/O queue again and compares the serial number, the model and the size of each namespace.
3. A controller that does not stop or start gets no bus access. The disk counts as failed. The same happens after four lost commands in a row. The driver tries again after 5 s. The interval doubles up to 60 s.
4. A removed disk can return to the same slot. The driver restores its address and its payload size. Another disk in that slot gets no request.

New requests wait at most 5 s for a reset. They fail immediately with a failed or removed disk. The kernel log and the SMART report show the state.

A reset can drop the write cache of the drive. A guest or a store that wrote data without a flush gets an error for its next request. A guest that used a removed disk gets an error too. Both must open the disk again. A private file needs no such step because each request checks the volume and each save ends with a flush.

A disk counts as silent when it owes an answer for 2 s. The start of the storage service looks at all disks at the same time and does not wait for a silent one. The desktop goes on during these looks. The service gets an error for each request to the partitions of a silent disk, so it opens the other volumes and takes requests. CranOS shows the name of the silent disk. When the disk answers, CranOS looks at it again and the running service opens its volumes. An older `STORAGE.CPO` opens them at its next start.

A Linux in hibernation can have its memory on one disk and its files on another one. CranOS looks for this memory on each disk. A look counts until the power goes off, because no Linux falls asleep while CranOS runs. After the power-on a disk without any answer can still hold such a memory, so the service opens all volumes only for reading. The message gives this reason. CranOS still writes into the fixed blocks of its own files, the store of saved memory and the homes in image files, while the journal of their volume is empty. A Linux that sleeps with this volume open for writing leaves its journal open, and then nobody writes there. A Linux can also empty the journal before it sleeps. Then the place of each file is on the disk, so these blocks still belong to CranOS. When the disk answers and no Linux sleeps there, the service ends and starts again with its usual rights.

A look counts only when each of its reads got an answer. A failed read of the partition table or of the start of a partition leaves the disk unknown. CranOS then looks again and opens the readable partitions until that time.

CranOS cannot look at a disk whose controller, namespace or SATA port did not start. It cannot start one after the power-on either, so all volumes stay open only for reading until the next power-on. The message names the place of the disk on the PCI bus. The kernel log has the reason. CranOS wakes a SATA connection that saves power before it judges the port. An empty namespace, an empty SATA port and an optical drive are no disks. CranOS has no driver for a SATA controller in RAID mode, so it sees no disk there.

The names of the volumes follow the order of the disks that answer at the power-on. A silent disk in front of a named one would have taken an earlier name. The same is true for a partition without an answer. So a program can now find another volume behind the name of its home. In this case all volumes stay open only for reading until the next power-on, and the message asks for it.

The first look after the power-on gives each ext4 volume its number. The reader in the kernel takes its volumes from this look and makes no scan of its own, so `vol0` is the same volume for the kernel and for the service. The kernel reads no ext4 volume of a disk that answers later. The service does.

The [test of a silent disk](../scripts/test_silent_disk_boot.py) has a disk that is silent before the service starts, one that is silent from the power-on, one in front of the disk with the programs and one that never answers. Two other disks do not start. It needs nested AMD SVM.

A disk can also stop its answers after its volume is open. The service then waits for this disk as long as the driver does, and requests to other volumes can wait with it.

The [fault test](../scripts/test_disk_faults_boot.py) runs six cases with KVM: a lost read, a lost write, a slow read, a fatal status, a disk removed during a save and another disk in the slot. Each case checks the answer time of the desktop, the saved file and a new save. The [namespace test](../scripts/test_nvme_namespace_boot.py) replaces a namespace of a running controller. The test ran on QEMU 11.1.3. No case ran on real hardware. A Linux guest and the storage guest wait for their disk without the desktop. The [request](../crates/cranos-kernel/src/nvme/job.rs) of a guest owns a copy of its data. The desktop core looks at it in each turn, at first for up to 1 ms and later for up to 0.05 ms. A stopped guest drops its request. The driver keeps its buffer until the controller finishes the command. The desktop core closes the home of a stopped guest without a wait. A home with new data stays reserved until its last flush ends. A new program for this home waits up to 10 s for this flush. Then its start ends with a message.

A CPU of a guest does not wait for a slow disk either. It leaves the request in a [channel](../crates/cranos-kernel/src/blk_channel.rs). It waits for the reply for at most 2 ms and returns to the guest. A fast disk answers in this time, so the program that reads needs no extra wake. The CPU holds no lock during the wait. The wait counts against its time slice. It ends when the guest closes or when a snapshot starts. Another guest gets the CPU after the wait. After a reply that comes later the next requests get no wait, until one reply comes in time again. The time until the guest takes the reply does not count. The [block device](../crates/cranos-kernel/src/svm_mmio/blk/mod.rs) of the guest takes one request at a time in the order of its queue, so a write ends before the next flush starts. One request can hold 62 pieces of memory. The queue holds four of these requests. The reads of an image use one buffer again and again, but the guest gets only the bytes of its own read. The desktop core puts the reply into the memory of the guest. CPU 0 of the guest does this when another CPU holds the devices. Both leave the reply to a CPU that waits for it. A guest can reset its device while a request runs. The disk then finishes the request, but the guest gets no answer to it. A snapshot waits for the running request and for a flush of the home. The other requests stay in the queue of the guest. The [wait test](../scripts/test_guest_disk_wait_boot.py) checks a clock on each CPU of a guest with a slow disk. It also closes a guest while its disk gives no answer.

Settings and other small files go to the FAT boot partition in the [background](kernel-updates.md#verification). The look at the disks for the settings and for the launcher runs in the [background](../crates/cranos-kernel/src/read_later.rs) too. The Files window opens a folder and shows a file in the same way. The reader of a file system stays a plain function there. A read without an answer gives an error to the reader. A job gets the data without a wait and runs the reader again. The last run finds all data in the memory. A changed setting shows at once. New programs show when the look ends. Pictures and recordings go to a FAT volume through the same queue. The message "Saved" comes after the last flush. A picture that no disk takes stays in the memory until a restart.

The start of a program reads its image, its kernel, its guest tools and its home in this way too. The load of a saved memory has its own [steps](#the-memory-of-stored-programs), but the search in its store still waits. Captures, a system update and the programs that open a file of the Files window also use a synchronous path. This path blocks the desktop for up to 5 s when a command gets no answer. Such a request fails at once while a recovery runs. A read of a guest image is different. The desktop core repeats it until the recovery ends, for up to 5 s. No one changes the image, so the read can run again. An image from the storage service has no such repeat.

The [home test](../scripts/test_home_faults_boot.py) resets the controller below a Linux guest with a saved home. In the first case the home has its own disk. The guest wrote data to it without a flush. The guest gets an error from its `fsync`. In the second case one disk holds the EFI system partition, the guest image and the folder of the home. The fault comes between a write and its flush. The guest gets an error here too. It still starts a program and reads its image during the recovery. A new guest then reads each confirmed file and saves a new one. This test needs nested AMD SVM and Arch Linux packages. CI does not run it.

The [power loss test](../scripts/test_home_power_boot.py) stops the machine and the disk during a save of a Linux guest. It does this in 12 stages, first before request 1 of the save, then before request 2 and so on. The disk loses its write cache. In each second stage a random half of the cached sectors reaches the disk. Then the machine starts again. The guest must find its last confirmed save as a whole file. `e2fsck` checks the file system. The test covers a home on its own disk and a home in a folder of the disk with the guest image. It has the same needs as the home test. The disk is a program on the host. No drive lost its power.

```sh
bash scripts/build_user.sh
python3 scripts/test_home_faults_boot.py --efi dist/cranos.efi --app-kernel vmlinuz-cranos-app \
    --storage-kernel vmlinuz-cranos-storage --capture dist/home-faults
python3 scripts/test_disk_faults_boot.py --efi dist/cranos.efi --app dist/private.elf \
    --capture dist/disk-faults
python3 scripts/test_nvme_namespace_boot.py --efi dist/cranos.efi --app dist/private.elf
```

The last test needs QEMU 11. An older version cannot remove a namespace. The test then ends with exit code 77 and CI reports SKIP.

## The memory of stored programs

The saved memory of programs can have some GiB. A [second queue](../crates/cranos-kernel/src/nvme/bulk/mod.rs) of the controller reads and writes it. The driver sends up to 16 requests of 512 KiB at one time. A start that a person waits for can use all of them. When the drive is otherwise idle, background loads use up to twelve and saves use up to half of the buffers, leaving four immediately free for an urgent start. While a guest or a file uses the drive, they use one, so they never stop. The first queue stays free for these users. A controller with one queue gets one request after the other in the first queue. The log says so.

The driver owns a buffer for each request. It can be used again when the drive has answered or the reset has ended, and when no core reads the data. A load that ends early leaves its requests to the driver. Each command has a number of its own, also after a cancel. A command without an answer after 5 s ends all requests of this queue with an error, and the recovery begins. The recovery makes both queues again.

A save that ends early can leave writes in the drive. They can still change the disk. The second queue takes no new write before their end. The zeros of a wipe go through the first queue, and they wait too. So an old write never lands on a newer copy or on the zeros. A save takes at most half of the buffers, so a start always finds one. The data is safe only after a flush. A reset between a write and its flush ends the save.

The [reader](../crates/cranos-kernel/src/chunk_reader/mod.rs) sends the requests on the desktop core. A processor without other work copies the data and compares the SHA-256 of each block of 2 MiB. It does this in [pieces](../crates/cranos-kernel/src/spare_work.rs) of less than 1 ms. A computer without a free processor does the pieces on the desktop core. The memory goes to a program only after all sums are right.

The [driver test](../crates/cranos-runtime/tests/nvme_driver.rs) has a drive that answers in any order, loses commands, leaves the bus and stops during a load. The [store test](../crates/cranos-runtime/tests/vm_snapshot_store.rs) ends a load while a processor still works on its data. The [boot test](../scripts/test_stored_memory_boot.py) loads 518 MiB from a disk with 10 ms for each read. The log line `prefetched` names the time and the number of requests.

### Saved memory with a password

A computer without a password saves the memory of closed programs without encryption. The prepared Windows has the [key of the firmware](windows.md). A password for the [lock screen](architecture.md) changes this for each copy:

- A copy gets a [random key of its own](../crates/cranos-runtime/src/sealed.rs) at each save, also after a cancelled save. AES-256 encrypts each block of 2 MiB. The head of the copy has the SHA-256 of each encrypted block. AES-GCM protects the head.
- A main key encrypts the key of the copy. [Two random main keys](../crates/cranos-runtime/src/store_keys.rs) exist, one for the programs and one for Windows. The head names its main key by a random number that says nothing about the key.
- The file `EFI/cranos/STORE.KEY` has the main keys. The password opens them: PBKDF2 with a salt of its own makes a key, and this key encrypts the main keys. So a change of the password writes small files and no copy of a program. The file also says which main keys lay open one time. AES-GCM protects this mark, so nobody without the password can bring such a key back for new copies.
- The common Linux has no data of a person. Its copy stays without encryption, so it loads before the password.

**Two files.** `STORE.BAK` is a second `STORE.KEY`. Each one ends with a SHA-256 of its whole contents. A file with a wrong sum counts as missing, and the other one opens. CranOS writes `STORE.BAK`, then a flush, then `STORE.KEY` and a flush. When only one of them was good at the start, CranOS writes the other one first. So a power cut always leaves a good file.

**A change of the password** has these steps. Each one ends with a flush:

1. `STORE.BAK` and `STORE.KEY` get the main keys for the new password beside those for the old one.
2. `LOCK.BAK` gets the old state, `LOCK.KEY` gets the new password, and `LOCK.BAK` gets it too.
3. `STORE.BAK` and `STORE.KEY` lose the entry for the old password. After a power cut the next unlock does this.

The first password and a removal have the same steps. The first password also makes the main keys and asks the loader for another key of the firmware. After a removal the main key of the programs lies in the file without encryption, so the kept programs go on. The next password makes a new main key.

**Copies from before the password.** After the first password some copies of programs still lie open. After a removal and a new password some copies have a main key that lay open. [CranOS closes both](../crates/cranos-kernel/src/vm_snapshot_store/close/mod.rs) while no program starts and no other copy is on its way:

1. It reads one copy, encrypts it with a new key and the present main key, and writes it to a free place. Then comes a flush.
2. The index names the new place, and a flush follows. A power cut before this step leaves the old copy. The copy keeps its age and its program.
3. After the last copy zeros go to all free blocks of the store.

A copy without a free place stays open. CranOS tries it again after each change of the store. A prepared program gives its place away, because CranOS can prepare it again. A damaged copy stays too, and its next close replaces it. Settings > Lock Screen shows the number of these copies, and `/vm/snapshots` has it as `open_copies`.

A copy also loses its head when it leaves the store. The head has the key, so nobody opens the rest of the old copy, also with the password. A power cut in the same moment can leave the head on the disk.

**A start before the unlock.** Programs that start with CranOS wait for the password. Another start of a program with saved memory ends with a message, and the memory stays. After the password CranOS still calculates the key for the main keys. A free processor does this at the same time as the check of the password. A start waits for it, at most 15 seconds.

**A restart into another kernel without the firmware.** The main keys never move to the next kernel. The running kernel [removes them from its memory](../crates/cranos-runtime/src/store_keys.rs), and the next kernel reads `STORE.KEY` itself. So a person with a password types it again after such a restart. Only a computer without a password gives the key of the firmware to the next kernel, because the firmware gives it to each CranOS at a cold start too.

**No free processor.** The desktop core then does both calculations one after the other. It takes at most 4 ms of a pass for the check and 2 ms of a pass for the second key. The desktop opens after the check.

**A copy without its key.** Somebody can remove `LOCK.KEY` with another system, or `STORE.KEY` is lost or damaged. The memory of a closed program can hold the text of a person, so CranOS deletes no such copy by itself. No other program takes its place, and its program does not start. The [question](../crates/cranos-runtime/src/old_memory.rs) comes one time after the start of the computer, for all these programs together:

- **Type Old Password…** opens the lock screen as a page. `STORE.KEY` still has the entry of the older password. The keys behind it move to the entry of the present password, and the entry of the older one goes away. These keys close no new copy, and CranOS closes the old copies with the present key. On a computer without a password the keys then lie open like the memory of each program. Five wrong passwords are free. Then the page waits like the lock screen, with a count of its own.
- **Delete Memory…** asks a second time with the names. Then the copies leave the index, and their heads get zeros. The entry of the older password leaves `STORE.KEY` when no other copy needs it. It stays while the disk does not give the start of a copy, because this copy can need it. A power cut in the middle leaves an entry without a copy. The next deletion or the next password from before removes it. The same is true for a power cut during the first password. The programs start new, and their files stay.
- **Later**, Escape and a click beside the question change nothing. The question comes again after the next start of the computer. Settings > Lock Screen has the same buttons.

The start of such a program brings the question for this program. **Start New…** deletes only its copy, also with a second question. Without the file no password can help, and the question says so. CranOS prepares a prepared program and a stored system again, so they get no question. When CranOS only cannot read the file in this run, the program does not start, and the person can try again.

For the move of a key CranOS needs the key from the present password. It stays in the RAM beside the main keys. A change or a removal of the password overwrites it. It does not go to the next kernel.

Limits:

- The homes, the images, the files and the names and sizes of the programs have no encryption.
- The first password does not close the older copies at once. A person who takes the disk before the end of this work can read the rest of them.
- An SSD can keep old blocks after each overwrite. No system can address them, but a laboratory can perhaps read them. So the old memory is not certainly gone.
- An older CranOS does not know encrypted copies of programs. After a return to an older version the program starts new, and its next close replaces the copy. Its files in the home stay.
- An update and the installer leave the folder `EFI/cranos` as it is. A new image for a stick replaces the whole partition with all its keys.
- The keys are in the RAM from the unlock to the power-off, also while the desktop is locked and while the computer sleeps.
- A person who can change the boot partition can replace CranOS with a program that asks for the password.

The [store test](../crates/cranos-runtime/tests/vm_snapshot_store.rs) searches the disk for readable memory. The [test of the keys](../crates/cranos-runtime/tests/store_keys.rs) cuts the power before, inside and after each write. The [boot test](../scripts/test_password_memory_boot.py) closes two programs, sets, changes and removes a password, starts the computer again after each step and takes the files with the keys away.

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
