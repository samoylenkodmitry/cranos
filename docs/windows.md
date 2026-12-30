# Windows applications under CranOS

The [container model](architecture.md#the-container-model) applies to Windows programs. CranOS restores [one signed-in Windows](#the-stored-windows) from NVMe after power-on. The system prepares a replacement in the background if the copy is missing or no longer fits. An early launch waits for a ready copy. A program that uses Wine runs in a Linux container under the same [launch rules](architecture.md#the-container-model).

The [Linux launcher](linux-window.md) starts an AMD SVM guest, the container of the program. Wine runs inside that guest as UID 1000. The Wine configuration tool and the Steam client use the same X11 and input path as Chrome. The guest mounts a writable overlay on a read-only Wine prefix. A temporary launch discards its files on close. A [saved launch](linux-homes.md#a-prepared-folder-from-the-image) keeps the upper layer on the application's private volume or in its home folder. Each boot creates a clean overlay work directory. The base Wine example uses Mesa software rendering. A [Venus guest](venus-guest.md) can use the host GPU through the CranOS GPU service.

## Wine

The [image builder](../scripts/linux_app/build.py) runs on x86-64 Arch Linux as a regular user with UID 1000. The builder requires the Linux launcher packages plus Wine with WoW64 support, bubblewrap, Mesa, mesa-utils, libglvnd, glu, vulkan-icd-loader, modinfo and zstd. The Linux guest kernel needs a matching overlay module. The examples use the installed LTS kernel release. Replace it with the exact release of the guest kernel.

```sh
mkdir -p dist/linux
python3 scripts/linux_app/build.py --out dist/linux/wine --wine 6.18.65-1-lts --no-chrome
```

The builder creates an empty prefix in a private mount namespace with no network. It runs the 64-bit and 32-bit Windows command interpreters before it imports any client. The initialization step has its own display. The image holds the prefix in the folder `/prefix`. CranOS gives a program from a Windows disk only to an image with this folder. The name of a program has no meaning here. The [boot instructions](linux-window.md#installed-linux-applications) describe installation of the image and catalog.

## The stored Windows

Windows takes minutes to start and to sign in. So CranOS prepares one Windows in the background and stores it in this state. Each container is a clone of it. A click on a program makes a clone and never starts Windows. The program waits while CranOS still prepares Windows, and the desktop says so. The copy also lies encrypted on the NVMe disk. After a power-on CranOS reads it from there, and no Windows starts. [Point 102](https://github.com/samoylenkodmitry/cranos/issues/415) lists the open steps.

- **Preparation.** [CranOS](../crates/cranos-kernel/src/svm_uefi/windows_base/mod.rs) begins 20 seconds after its own start, when the catalog has a Windows program that uses the shared Windows. It stores Windows after the sign-in, when Windows does no more work for five seconds. Windows can restart itself before the sign-in, so CranOS also waits until the clock service asked for the time in the last five seconds. A Windows that always works is stored 15 minutes after the sign-in. When a program already waits, CranOS stores Windows as soon as the clock service works after the sign-in. This early copy still has work of the start before it, and each clone repeats this work. In the emulator a program of an early copy had its first picture after 17 to 30 seconds, and a program of a quiet copy after 3 to 5 seconds. So CranOS prepares Windows again when no Windows program is open. The new copy takes the place of the early one. A click ends this second preparation, and the program opens from the early copy. When Windows does nothing for a minute and its agent does not answer, CranOS ends it and starts it one more time. The program goes on waiting. After a second stop the desktop names the fault. A Windows that needs a password for the sign-in cannot be prepared today. [The processors of Windows run in the same pool of cores as the processors of the Linux containers](../crates/cranos-kernel/src/svm_smp/pool/mod.rs). The pool takes one more free core for each of them. When no core is free, the processors take turns of two milliseconds. A preparation goes after all others until a program waits for it. The desktop core only [reads the disk for Windows](../crates/cranos-kernel/src/own_core.rs), opens its network and makes its copy. A computer without a second core has no pool. Windows then has one processor that takes turns with the desktop. The preparation stands still while a program of the person starts, until this program has a window, for 30 seconds at most. A preparation needs free memory for the whole Windows and for one container. Without it CranOS waits and tries again.
- **Settings.** The installed Windows stays as it is. CranOS writes [some settings](../crates/cranos-runtime/src/windows_container.rs) into the changed blocks above its disk, before Windows starts. Windows opens the agent of CranOS after the sign-in and not its desktop, so no task bar appears and no program starts with it. The agent lies on a small disk of its own, and Windows cannot write to it. A service corrects the clock. Windows installs no updates on its own and runs no automatic scheduled maintenance (`MaintenanceDisabled = 1`) in a container. System Settings lists these changes under the row of Windows. CranOS switches no protection program off. CranOS changes only bytes inside the files `SOFTWARE` and `SYSTEM`. These files keep their place and their size.
- **A Windows that is not shut down.** CranOS refuses a disk of a sleeping Windows, a volume that Windows did not close and a settings file with open changes. The message says what to do.
- **Content of the copy.** The copy has the memory, the processor, the clocks, the state of each emulated device, the picture and the changed blocks of the disk. CranOS makes it between two instructions, when no request of a device is open. The stored guest ends there. Its memory and its disk layer become the copy, so the store needs no second place in the RAM.
- **Clone.** A container reads the memory and the blocks of the copy. It gets private pages before its first write to them. One copy has [four pages of 4 KiB](../crates/cranos-runtime/src/page_copies.rs). It has more pages when private pages lie directly before them, because a program fills its memory in order. A piece of 2 MiB with many private pages becomes one private piece, because the processor finds an address there with fewer steps. Writes of CranOS into the memory of the guest follow the same rule. `/vm/uefi/status` tells the memory of these copies in `memory_copied_mib`.
- **Known pages.** Each container goes on with the same work of Windows, so two containers change about 90 % of the same pages, also with different programs. One second after the first picture of a program CranOS reads in the tables of the processor which pages the guest changed. It does this 30 s after the start of a container without a picture. A program that a person closes earlier counts at its end. The next container gets private copies of the pages that the last two containers changed, at most 1 GiB, before Windows runs. `start_pages` in `/vm/uefi/stored` tells their number. The list goes to the disk as a small encrypted copy of its own, so the first program after a power-on has it too. CranOS writes it again when more than an eighth of the pages is new or gone.
- **Clock.** The clocks for the measurement of time go on where they stopped. The clock on the wall would show the time of the copy. [The service](../tools/cranos-win-agent/src/clock.rs) of the agent reads the time of CranOS once in a second from a CPUID page and corrects a difference of half a second. The agent waits for this correction before it opens a program.
- **Programs come first.** The clock of an old copy moves forward by hours at the start of a container, and Windows then does the work of these hours. With one processor this work held up the program. In the emulator the first picture of a small program came after 25 to 38 seconds with a copy from two hours before, and after 4 to 7 seconds with a new copy. So [the agent](../tools/cranos-win-agent/src/win32.rs) gives each process of a program the priority above normal once. A program can choose another priority. The clock service and the thread of the agent for CranOS come before the program. The work of Windows goes on when the program waits.
- **Number of processors.** Windows has from one to four processors. System Settings has the choice under Applications, and `windows_processors` in `/config` sets it too. The number counts for all Windows programs, because all of them use the same stored Windows. Without a choice Windows has two processors. More processors serve programs with several busy threads and shorten Windows starts on multi-core hardware (in a paired bare-metal test on a 16-core host, four processors with scheduled maintenance disabled reached first picture in `528–547 ms` and `0.58 s` wall both solo and beside a loaded GPU model). A computer with fewer than four cores for containers gives Windows one, and the log and the settings say so. The core of the desktop does not count. A stored Windows keeps its number. After another choice CranOS prepares Windows again while no Windows program is open. Programs open from the old copy until the new one is complete, also after a power-off. A click ends the preparation, and CranOS begins again later. When a preparation fails, the old copy stays in use. The store on the disk keeps the old copy until the new one is written. In the emulator one copy took about 2300 MiB there. In a store without a place for both the old one leaves first. A power cut during this write leaves no copy, and CranOS prepares Windows once more. A CranOS from before this setting cannot read a copy with more than one processor and prepares Windows again. `processors` in `/vm/uefi/status` tells the number of the running container, of the stored copy and of the next one, and how the last preparation ended.
- **Two processors in the pool.** The pool can take the core of one processor while it holds a lock of Windows. Windows tells CranOS about a long wait for a lock with a call of Hyper-V. The waiting processor then gives its core away at once. In the emulator two busy threads did 2.4 times the work of one processor in the same time. One processor has the other work of Windows too, so the gain is more than two. The first picture of a small program came after 2.6 seconds with two processors and after 3.4 seconds with one. When the containers had only two cores and the model used them, a second processor gave no gain. Windows at rest used 0.8 and 1.5 cores with two processors, and 0.7 and 0.9 cores with one. Each number belongs to another copy.
- **Window at rest.** A program draws its whole window for each picture that the agent takes. Thirty pictures in a second took a third of the processor for a small window at rest. So [the agent](../tools/cranos-win-agent/src/pace.rs) looks up to 30 times in a second only after an input and while the window changes. It goes down to four times in a second for a window at rest.
- **Look.** Windows programs are dark or light like the desktop, also while they run. CranOS tells [the agent](../tools/cranos-win-agent/src/look.rs) its look before the first program starts and at each change. The agent sets the two values for the color mode of the person in this container. The installed Windows keeps its own values. A program with a choice of its own keeps this choice.
- **Edge.** Windows gives a window an invisible strip on three sides, about 7 pixels wide, that takes the mouse. It is black in a picture. [The agent](../tools/cranos-win-agent/src/seen.rs) cuts it off, and all sizes and places of the desktop mean the part without it.
- **First picture.** Windows can give a black picture of a new window before it has put the window together. The agent then waits for the next turn of the screen and takes the picture again, at most three times. A program that is really black opens this much later.
- **Restart inside a clone.** The firmware starts and the disk layer of the container stays.
- **End.** The container ends one minute after the last window of its programs closed. Its changes are gone then.
- **Dropped blocks.** Windows tells its disk which blocks it needs no more. The container gives their memory back.
- **Validity.** The memory of a system holds parts of its file system, so a copy fits only an unchanged disk. CranOS compares the disk, the firmware and the size of the memory before each start. A disk image must have the same volume, file number, size, change time and modification time. A whole disk must have the same table of partitions and the same first pages in the log of each NTFS volume. After a change of the disk CranOS drops the copy and prepares Windows again. The status of the guest names the reason. The times of an image come from the disk. They can be late while another system has the same volume mounted for writing.
- **Copy on the disk.** [CranOS](../crates/cranos-kernel/src/svm_uefi/stored/disk/mod.rs) writes only a quiet copy to the disk, in the background. It lies in the store of the saved programs. It takes only free space and the places of prepared programs. A program kept for a person can take its place, and CranOS then prepares Windows again. After a power-on the saved programs of the person come into the RAM first and Windows next. A click on a Windows program reads the copy at once. CranOS checks the disk of Windows, the firmware, the processor and the size of the memory before it reads the copy. It checks the hash of each part before a guest reads it. When a program needs the memory, the copy leaves the RAM and comes back from the disk later. An update of CranOS keeps the copy when the agent and the devices for Windows stay the same.
- **Privacy.** A signed-in Windows holds logins, so the copy on the disk is [encrypted](../crates/cranos-runtime/src/sealed.rs) with AES-256. Each save has a new key. A main key encrypts this key. Without a password for CranOS the main key lies in [one variable of the firmware](../crates/cranos-boot-info/src/board_key.rs). The boot loader makes the variable once and gives it to the kernel in the memory. The drive alone does not open the copy. A person with the whole computer can start another system there, read the variable and open the copy. With a password for CranOS another main key encrypts the copy, and only the [password opens this key](private-files.md#saved-memory-with-a-password). Before the unlock no Windows program starts, and CranOS prepares no second Windows. When a person sets the first password, CranOS overwrites the old copy, asks the loader for a new key and writes the copy again behind the password. The drive can still hold old blocks of an SSD that no system can address. These blocks have no key any more after the next start. When the person removes the password, the copy in the RAM stays until the next start. This start prepares Windows one time with the key of the firmware. The chip of the firmware can hold the bytes of the old key until the firmware cleans it. The homes are not encrypted.
- **No key.** CranOS keeps the copy only in the RAM when the firmware refuses the variable or gives no good random numbers and the computer has no password.
- **Network.** Windows has no network while CranOS prepares it, only the connection to its agent. So the copy holds no open connection to another computer. A container has the full network. Each guest has a network of its own behind CranOS, so clones with the same name and address never meet there. A service on the internet sees the same computer two times.

The [boot test](../scripts/test_stored_uefi_boot.py) of the store uses a [small UEFI guest](../scripts/uefi_stored_probe.rs) that counts, waits for a timer and writes a block. The [disk test](../scripts/test_stored_uefi_disk_boot.py) turns the computer off between the store and the container. It also takes the drive to a computer without the key. It sets a password, starts the guest behind it and removes the password. With `--two` a guest with two processors goes to the disk, and the power fails during a save. The [processor test](../scripts/test_stored_uefi_processors_boot.py) compares the memory, the interrupts and the clocks of two processors. The [settings test](../scripts/test_windows_settings_boot.py) makes a small disk with settings files of its own. The [network test](../scripts/test_uefi_network_boot.py) counts the packets that leave CranOS. All need KVM with nested AMD SVM.

```sh
python3 scripts/test_stored_uefi_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd
python3 scripts/test_stored_uefi_disk_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd
python3 scripts/test_stored_uefi_processors_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd
python3 scripts/test_windows_settings_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd
python3 scripts/test_uefi_network_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd
```

The [Windows test](../scripts/test_windows_start_boot.py) opens a program of an installed Windows three times, as a person does. It opens the disk image only for reading and prints only numbers. The changes stay in the RAM, and no packet of Windows leaves the computer.

```sh
python3 scripts/test_windows_start_boot.py --efi dist/cranos.efi --ovmf /path/to/OVMF.fd \
    --disk /path/to/windows.img --programs
```

`--power-off --hours-later 14` turns the computer off and starts it with a clock that is 14 hours ahead. This is the start after a night. `--power-off --two` chooses two processors for a stored Windows with one.

## Remote access

VNC allows unauthenticated viewing and input by default, even with an HTTP bearer token. A private sign-in should use both a fresh random token in `/EFI/cranos/token` and the `/EFI/cranos/no_vnc` marker. The image builder accepts `--token` and `--no-vnc` together. CranOS does not show the token file to containers, to the HTTP file requests or to the tools of the model, and they cannot change it. Change it from another system. The health response reports `auth_required: true` and `vnc_port: 0`. The HTTP console still uses plaintext. Use a trusted network and stop all capture tools before any sign-in.

## Private Steam client

The builder requires an updated Windows Steam installation with a Win64 package manifest. Use a trusted installation. Close Steam before exporting it. The exporter checks file sizes and CRCs against the local manifest. Those checks cannot authenticate a publisher. The exporter accepts the original Valve helper from a CranVR installation if its checksum matches. It preserves empty package directories. It excludes the host profile, account configuration and saved logins.

```sh
python3 scripts/linux_app/steam_client.py /path/to/Steam dist/linux/client
python3 scripts/linux_app/build.py --out dist/linux/apps \
    --web 6.18.65-1-lts --url https://www.chromium.org/ --calculator \
    --steam dist/linux/client --wine-font /path/to/arial.ttf \
    --wine-font /path/to/segoeui.ttf
```

The `--wine-font` option adds a trusted TrueType font before Wine registers fonts. Use local fonts with appropriate licenses. Steam showed empty labels with the base DejaVu set. The test with Arial, Segoe UI and other Windows fonts registered at setup showed readable labels. The same Steam build crashed with its internal browser sandbox active even with the fonts installed.

The second command accepts the original Steam directory directly. A separate export helps when the installation lives on another machine. The optional `--game /path/to/steamapps/appmanifest_620980.acf` adds one installed Windows game. The builder copies the entire corresponding game directory. Use a clean copy without personal files or mods. The builder retains installation and depot metadata. It omits the owner and launch options. Keep these files and the whole image private. Steam controls game ownership and launch. A successful image build only proves that the files were packaged.

The optional `--lavapipe /path/to/vulkan-swrast/usr` includes the CPU Vulkan driver. The machine needs vulkan-tools and matching Mesa dependencies. The catalog gives Steam 3072 MiB and public TCP and UDP ports 27015 through 27050 in addition to web access. The [Valve port list](https://help.steampowered.com/en/faqs/view/2ea8-4d75-da21-31eb) covers other services. The Steam grant leaves local network access disabled.

Wine 11.22 crashed in Steam's embedded browser helper during the initial tests. The optional `--steam-no-cef-sandbox` build flag disables the Chromium Embedded Framework sandbox inside Steam. This reduces isolation between web content and other processes in the guest. The launcher labels that session **Steam (CEF sandbox off)**. The flag leaves Chrome and other guests unchanged. Treat this mode as a short compatibility test. Avoid entering a password or storing a login in it. Use the [Steam mobile app](https://store.steampowered.com/mobile/?show=steamapp) for any owner-approved sign-in. Keep the QR code and account screens out of recordings. A temporary launch discards the login and local saves on close.

## One image with two GPU modes

The builder accepts `--direct-gpu` for exclusive NVIDIA access. The `--venus` option selects the shared GPU service. Both flags together add two Steam entries to `LINUX.CFG`. Both entries use the same `desktop.img`. Direct mode needs exclusive use of the GPU. Venus lets Chrome and Steam share the GPU across guests.

The Arch builder needs matching kernel headers and NVIDIA modules for the **guest** kernel. The driver libraries and GSP firmware must match the module version. The builder compiles the local encoder with the FFmpeg NVENC headers. The optional `--nvenc-worker FILE` supplies a trusted prebuilt worker. The optional `--wineserver FILE` replaces the guest server before Wine creates the prefix. The server must match the Wine installation.

The following command uses a private Steam export and an existing [home volume](linux-homes.md). The VR peer variable names one private IPv4 address. The game and SteamVR variables point to local app manifests.

```sh
python3 scripts/linux_app/build.py --out dist/linux/gpu-apps \
    --web "$KERNEL_RELEASE" --steam dist/linux/client --no-chrome \
    --direct-gpu --venus "$VENUS_DIR" --ram 6144 --vcpus 6 --home "steam=$STEAM_ID" \
    --dxvk "$DXVK_DIR" --game "$STEAMVR_MANIFEST" --game "$GAME_MANIFEST" \
    --steamvr-driver "$DRIVER_DIR" --cranvr-vk-layer "$LAYER_DIR" \
    --cranvr-nvenc-host "$NVENC_HOST" --vr-peer "$VR_PEER"
cargo +nightly run -q -p cranos-runtime --example linux_catalog < dist/linux/gpu-apps/LINUX.CFG
```

The last command checks the catalog with the CranOS parser and prints the startup scripts. The direct entry uses a local encoder socket. The Venus entry requests the GPU service encoder through `+nvenc`. The VR peer grant applies only to Steam in this example. The Wine configuration tool keeps one entry. The catalog accepts eight entries. The builder checks that limit before copying any packages.

The `--direct-gpu` option takes its kernel release from `--web`, `--wine` or `--vr-net`. A local browser image can use `--direct-gpu "$KERNEL_RELEASE"` without a network grant. The `--vcpus` option accepts 1 through 8. The `--ram` option sets the memory limit for each entry in even MiB from 256 through 8192. Both options preserve the existing defaults when omitted.

## SteamVR capture

The VR launcher starts the CranVR encoder in the guest before Steam. The SteamVR driver creates stereo textures in `vrserver.exe`. The CranVR Vulkan layer recognizes the slot names on those textures. The layer stays enabled for the Wine session because its manifest uses an environment variable shared by the child processes.

The launcher appends `[vrserver.exe];dxvk.enableDebugUtils=True` to `DXVK_CONFIG`. DXVK 3.2.1 forwards image names for that process. Other programs keep their own settings. The Windows build ignores configuration strings of 260 characters or more. The launcher keeps the original string and falls back to the previous global markers setting if the added section would reach that limit. An explicit `DXVK_DEBUG` setting remains in effect.

## Boot test

The example with Chrome and XCalc supports a repeatable Wine test under KVM with nested AMD SVM. The test checks a public page and verifies that the next applications have no network grant. It clicks the Graphics tab in Wine and checks for the font sample. It checks the guest memory counter after each close. It does not submit credentials or start Steam.

```sh
python3 scripts/test_linux_app.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd /path/to/CRANOSBL.CPO \
  --bundle dist/linux/apps --capture dist/linux/check-wine --web --wine
```

## Direct3D 11 test

The [Win64 test](../scripts/linux_app/d3dcheck.c) clears one render target twice. Each pass compares all 76800 pixels against the expected color. A CPU driver can pass this test. It measures neither GPU throughput nor game performance.

```sh
x86_64-w64-mingw32-gcc -Wall -Werror -Os -s scripts/linux_app/d3dcheck.c \
  -ld3d11 -o dist/linux/d3dcheck.exe
```

Add `--d3d11 dist/linux/d3dcheck.exe` to the boot test. GNU cpio adds the program to a temporary copy of the uncompressed newc initramfs. The original image stays unchanged. The boot test runs the probe in a separate Wine session before it starts the browser.
