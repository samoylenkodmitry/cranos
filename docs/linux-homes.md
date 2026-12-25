# Linux application homes

A trusted catalog entry can grant one writable block volume to an installed guest. The Containers window shows **Open Saved** and **Open Temporary** for that entry. A saved launch mounts the volume under a root-only directory. The guest sees its files at `/tmp/home`. A temporary launch receives a fresh directory without the disk. An entry without a grant keeps its original temporary behavior.

The guest reads UTC from the host before it mounts a saved home. This works without a web grant. Linux uses the host TSC rate for elapsed time. Each cooperative Linux guest programs channel zero of its own interval timer. CranOS measures the deadline in host TSC cycles. A device interrupt can wake an idle guest before the timer expires. A timer interrupt remains pending until the guest can accept it. The scheduler combines missed periodic ticks into one interrupt after a pause. This lets applications commit delayed writes while the desktop receives no input.

A group shares one guest account. The group needs its own volume. The individual launch entries keep their own grants. Every group member can read and change the shared home. The launcher rejects a missing or ambiguous volume.

The [dual GPU build](windows.md#one-image-with-two-gpu-modes) accepts one `--home "steam=$STEAM_ID"` binding. The builder adds the same volume ID to both Steam entries. A saved launch in either mode reserves the volume. The other entry then offers only **Open Temporary**. Closing the saved session releases the volume for either mode. A different program or image needs a separate volume ID.

The system disk and the temporary compiler workspace never become part of the home.

## The files at the end of a program

A close asks the program to end, so it can write its files. The disk gets these files too. Rules: `cranos_runtime::last_save`.

- **Folder home**: Linux in the guest keeps a write for [1.5 s at most](architecture.md#6-storage-host-vfs-grants--clipboard-gate). It sends the rest when a program closes a file or ends. The storage service answers a write when its Linux has it in the memory. CranOS notes which volumes each guest changed. At the end of the guest, or of one program in a shared container, it asks the service to bring all changes of these volumes to the disk. This also holds for mounted folders, for opened documents and for a guest that crashed or that CranOS stopped. Such a guest can lose the changes of its last 1.5 s in files that were still open. A volume without a change gets no request. A guest ends about one second after the last window of its program. Until then CranOS shows the program as running.
- **Home on its own volume**: Linux in the guest writes the changes of the home before the guest ends. Only a guest with one program can have such a home. A guest that crashed can lose the changes of its last three seconds.
- **No wait**: The window is gone at once, and the program can start again. Its icon in the dock keeps the mark of a running program until the disk has the files. `saving` in `GET /storage/service` has the names of these programs. A restart and a shutdown wait for the disk.
- **Other programs**: One request serves all programs that ended before it. A thread of the service waits for the disk, so the requests of other programs go on.
- **Errors**: The person reads a message when the disk refuses a change, and also when the disk needs more than a minute.

A program can still have changes in its own memory when it crashes or when it ignores the order to end. No system can save these changes. A program that saves a file to the drive (`fsync`) has the promise of the drive before its end, as in Linux.

The [test](../scripts/test_program_end_boot.py) copies the disk without its write cache at the moment of the end. It compares each file of the home in this copy. It has the same needs as the [home test](private-files.md#a-disk-that-stops-answering-or-leaves).

## Provision a test installation

The following example uses disposable QEMU NVMe namespaces. It needs the Arch Linux packages listed in the [launcher guide](linux-window.md) and e2fsprogs. Each volume needs its own namespace. A path on an existing mounted filesystem does not give a physical machine a separate namespace. The kernel never creates a filesystem on an attached drive.

```sh
mkdir -p dist/homes
python3 scripts/make_guest_volume.py dist/homes/browser.img --mib 1024
python3 scripts/make_guest_volume.py dist/homes/calculator.img --mib 256
```

Each command prints a new `+home=` suffix. Use the 32 hex digits after the equals sign for the corresponding variable below. A catalog update must preserve the association between a stable installation and its existing ID. Keep the volume files outside the app bundle.

```sh
bash scripts/linux_app/render_initrd.sh "$KERNEL_RELEASE" dist/homes/CRANOSBL.CPO
python3 scripts/linux_app/build.py --out dist/homes/apps --calculator \
  --home "chrome=$BROWSER_ID" --home "calc=$CALCULATOR_ID"
```

The builder accepts `--home shared=ID` for an explicit trusted group. A saved launch needs the current initramfs and system image. Put the new catalog and initramfs on the test ESP beside the launcher configuration. Attach the private volumes to the CranOS machine as separate raw NVMe drives. QEMU disk ordering does not determine the grant.

```sh
-drive if=none,id=browser,format=raw,file=dist/homes/browser.img -device nvme,drive=browser,serial=BROWSER \
-drive if=none,id=calculator,format=raw,file=dist/homes/calculator.img -device nvme,drive=calculator,serial=CALCULATOR
```

The 4096-byte header contains a magic value and the volume ID followed by the little-endian payload length. The header can declare a smaller payload than the namespace. The host excludes the header and any unused tail. The guest sees only the ext4 payload through a third virtio-blk device at `0xd0004000` on IRQ 3. The host checks every request against the assigned range. A flush of the guest becomes a flush of the drive. The guest identifies storage by the virtual device serial. A failed host write blocks further writes for that session.

## Privacy and verification

The volume ID selects a disk. It provides no authentication or encryption. The guest owns its filesystem. The boot catalog and system image must come from trusted storage. Keep saved profiles private. Use a fresh HTTP token and `--no-vnc` on a trusted network for private sessions. The HTTP token alone leaves VNC open. Check that `/health` returns `vnc_port` zero before signing in.

The [guest test](../scripts/test_linux_homes.py) uses its own new volumes. It modifies a copy of an image containing Chrome and XCalc. A test server inside the guest serves one page on loopback. Chrome has no external network grant. The page checks localStorage and a strict IndexedDB transaction. The test waits for the transaction to complete and for the localStorage value to reach the disk. The optional `--power-cuts` flag repeats the check with five different shutdown delays. The test stops QEMU with Chrome running and swaps the drive order for the next boot. The test clicks the launcher buttons to start Chrome. The launcher hides XCalc, so the test starts the saved XCalc through `POST /vr/menu/request`. The test runs XCalc alongside saved Chrome. It also opens a temporary Chrome session while the saved session is still active. It then closes every session and deletes the warm snapshots, so the next Chrome start reads the profile from the disk. Missing volumes and duplicate IDs must prevent launch. An injected NVMe write failure must prevent a silent fallback. The final boot uses the original disks.

```sh
python3 scripts/test_guest_volume.py
python3 scripts/test_linux_homes.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd dist/homes/CRANOSBL.CPO \
  --bundle dist/homes/apps --capture dist/homes/test
```

The Wine test needs a [Wine image](windows.md) built with the same version of the launcher. The first boot runs Windows cmd.exe and creates a file on drive C. The next boot writes a second marker only if cmd.exe finds the first file. Both boots must show Wine configuration.

```sh
python3 scripts/test_linux_homes.py --wine --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd dist/homes/CRANOSBL.CPO \
  --bundle dist/linux/wine --capture dist/homes/wine
```


## A prepared folder from the image

An image can bring a folder of the home that is ready to use. It lies in `/prefix` of the image, and the program sees it as `prefix` in its home. The images with Wine use it for drive C. The builder has run the setup of Wine, so the program does not wait for it.

The [start script](../scripts/linux_app/launch.sh) looks only for the folder. It does not look at the name of a program. Linux puts the changes of the home on top of the folder of the image with overlayfs.

- **New home**: The folder is there at once. The home needs disk space only for the changes.
- **Home that has files already**: Each file of the home stays and wins over the image. The home also shows the files that only the image has.
- **Update of the image**: The home shows the new files. A file that the home changed or deleted stays so.
- **Registry of Wine**: Wine renews the registry of a home when the image has another version of Wine. The script keeps the version of the first start in the home for this comparison. This first start after an update takes as long as a setup of Wine.
- **Home with `.wine`**: A home that uses the default folder of Wine keeps it.

A folder home shows the changes as normal files in Files. Overlayfs needs two marks, and the [folder service](../scripts/linux_app/vfs_ro.c) stores them in a way that each copy of the home keeps. A deleted file of the image is a link to `/dev/null/removed-by-cranos`. A new folder with the name of a deleted one has the small file `.cran-own-folder`. A volume without links cannot hold them. The program then starts as before and fills its own folder.

A copy of a home folder on another computer has only the changes. It needs the same image there.

### Way back to an older CranOS

This part is only for a return to a CranOS from before this layer (#582). Such a version gives the folder of the home to Wine without the image.

- **Home that Wine filled itself**: The program starts. The files and the registry of the person stay.
- **Home that was first used with the layer**: Each file of the person stays, but the program does not start. The home holds only the changes, and it has the version of Wine from the image. Wine then believes that its folder is complete. The program starts again after a return to a version with the layer.
- **Way out by hand**: Close the program. Choose Show Hidden Files in Files. Delete `prefix/.update-timestamp` and the folder `prefix/dosdevices` in this home. Wine fills the rest itself in the next start. The files and the registry of the person stay.
- **Files of the image**: The home does not show the files that only the image has.
- **Name of a deleted file of the image**: A program cannot save a file with this name, because the link of the mark is there. A person can delete the link in Files. The file of the image then comes back in a version with the layer.

The [host test](../scripts/linux_app/test_vfs_layers.c) mounts the overlay of Linux on the folder service. The [boot test](../scripts/test_prepared_home_boot.py) runs the same steps in a guest. With `--wine` it starts Wine Notepad in a new home, in a home that Wine filled itself and after an update of the image.

## Single-vCPU X11 startup

The X11 bridge drains input before it waits for one millisecond inside
Linux. An empty input poll can suspend the entire virtual CPU in CranOS.
The guest wait lets Linux schedule its other threads after the CPU resumes.
The Wayland bridge already polls from a timer.

Run the browser test above without moving the pointer. Input keeps the
virtual CPU active and can hide delays during profile creation. The X11
bridge ships inside the application image. Rebuild the bundle in a new
directory to include a bridge change. Keep the saved home volume intact.

## Guest clock test

The [Linux timer driver](https://github.com/torvalds/linux/blob/master/drivers/clocksource/i8253.c) programs a periodic counter or a one-shot deadline. The CranOS timer handles the binary channel zero modes used by that driver. The implementation leaves the channel two calibration path unchanged.

The following test uses a disposable CranOS boot disk under KVM with nested AMD SVM. It needs the same desktop image and Linux kernel as the application tests. It compares an idle three-second sleep inside a Linux job with host elapsed time. It subtracts startup cost and checks the number of VM exits. The final job checks reuse after the sleep.

```bash
python3 scripts/test_guest_clock.py --efi dist/cranos.efi \
  --image "$BUNDLE/desktop.img" --initrd "$INITRD" --kernel /boot/vmlinuz-linux-lts
```

## Persisted system configuration and volume inventory

**System Settings** has a page for each area. **Containers & Storage** shows the storage and the default launch of each container. **Displays** lists the screens and opens **CranVR**. **Diagnostics** shows the report about the hardware.

- **Containers & Storage** lists all detected NVMe namespaces alongside verified primary+backup GPT and raw `CRANVOL1` home volumes (UUID, size, duplicate warnings, and bound `LINUX.CFG` apps). For any container with a bound `CRANVOL1` volume, users can persist its default launch mode (`Saved` or `Temporary`), reflected in both the desktop `GuestView` and the headset CranVR lobby.
- **CranVR** persists the preferred OpenVR runtime (`Direct OpenXR` or `SteamVR`), stream refresh rate (`72`/`90`/`120` Hz), render scale (`60`/`70`/`85`/`100`%), bitrate preset (`Auto` or `40`–`150` Mbps), codec (`HEVC`/`H.264`), pose prediction toggle, and standing floor height offset (`-1000`..`+1000` mm).
- Settings persist atomically to `/esp/CRANCFG.DAT` via copy-on-write ESP writes with `.BAK` backup, readback verification, and an IEEE CRC32 integrity check; a missing or corrupted file falls back cleanly to defaults. The same settings and live volume inventory are exposed over `GET /config` and `POST /config`.
- A line with a key that this version does not know stays in the file unchanged, so an older version keeps the settings of a newer one. Versions from before this rule drop the whole file. A known key with a wrong value makes the whole file invalid.

```sh
python3 scripts/test_system_config_boot.py --efi dist/cranos.efi
```
