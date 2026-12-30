# Linux applications on the CranOS desktop

The [container model](architecture.md#the-container-model) applies to every Linux app. The launcher shows installed apps in **Containers**. Each app runs in a dedicated or shared AMD SVM guest. CranOS can reuse a running group, fork the shared Linux snapshot or resume a kept program. Some launches still require a [cold guest boot](architecture.md#implementation-gaps).

CranOS manages the windows. Minimizing a window keeps the app running. Closing one app leaves the other apps in its group running. A temporary container discards its temporary files when it ends. An app can use a saved home without keeping its memory. A language model is optional.

## Installed Linux applications

The CranOS [App Installer](#installing-a-package-inside-cranos) is the primary way to create Linux container images: it downloads packages from Arch mirrors into an isolated sysroot and needs no installed Arch host system.

For test images and offline workflows, [mirror_sysroot.py](../scripts/linux_app/mirror_sysroot.py) stages official Arch packages directly from mirrors (verifying package SHA-256 hashes and optional GnuPG signatures) into an isolated sysroot that both [arch_pkg.py](../scripts/linux_app/arch_pkg.py) (`--mirror` / `--sysroot`) and [build.py](../scripts/linux_app/build.py) (`--mirror` / `--sysroot`) consume without reading host Arch packages. Host-filesystem copying (`--from-host-for-tests`) remains in `build.py` and `arch_pkg.py` for tests only.

The [image builder](../scripts/linux_app/build.py) can also assemble test bundles (for example with optional Kiwix ZIM serving or XCalc) from a staged `--sysroot` / `--mirror` or, for test hosts, an installed x86-64 Arch system (`--from-host-for-tests`). The builder leaves the host browser profile and display alone. Keep the resulting image private.

```sh
mkdir -p dist/linux
python3 scripts/linux_app/build.py --out dist/linux/apps \
  --from-host-for-tests \
  --zim /path/to/archlinux_en_all_maxi_2026-10.zim --article Steam --calculator
```

The [Linux builder setup](generated-tasks.md#live-compiler-test) supplies the initramfs. The [Linux kernel](guest-kernel.md) is in the EFI. The application image replaces the compiler disk for this launch. The boot volume needs `/EFI/cranos/CRANOSBL.CPO` and the generated `/EFI/cranos/LINUX.CFG`. The first ext4 volume needs the generated `/cranos/desktop.img`. The catalog selects one application per line.

```text
desktop chrome Google Chrome
desktop calc Calculator
```

The first field selects `vol0:/cranos/<image>.img`. The second field selects `/mnt/apps/<program>.sh` inside the guest. The optional `+web` suffix grants network access. The optional `+home=ID` suffix binds one installed entry to a private block volume. The optional `+ram=M` suffix sets guest memory in MiB. The parser accepts even values from 256 through 8192. Each identifier starts with an ASCII letter or digit and allows letters, digits, underscores and hyphens up to 48 bytes. The remaining text supplies a display label of up to 36 characters. A catalog holds up to 32 distinct entries in 8192 bytes. Duplicate labels or targets invalidate the catalog. The boot loader and image require trusted storage.

## Packaging any Arch or AUR application

Use the in-CranOS [App Installer](#installing-a-package-inside-cranos) to build and update application images directly from Arch mirrors. Outside CranOS, [arch_pkg.py](../scripts/linux_app/arch_pkg.py) uses the same isolated sysroot pipeline via `--mirror` (staging packages through [mirror_sysroot.py](../scripts/linux_app/mirror_sysroot.py) with zero host Arch dependency) or `--sysroot <dir>`; host-filesystem copying (`--from-host-for-tests`) is for tests only.

```sh
python3 scripts/linux_app/arch_pkg.py \
  --mirror 'https://geo.mirror.pkgbuild.com/$repo/os/$arch' \
  --pkg galculator \
  --out dist/linux/galculator \
  --merge-catalog dist/linux/existing/LINUX.CFG
```

The packager reads the package's `.desktop` metadata for the default display name and executable (overridable via `--label` and `--exec`), walks the transitive `pacman` runtime closure (including virtual `Provides` providers), strips host state (`/etc`, `/home`, `/root`, `/var`, docs, locales, and any symlink chain resolving outside allowed paths), and writes an isolated per-app ext4 image. Pass `--web <kernel-release>`, `--venus <mesa-dir>`, `--home <32-hex-uuid>`, `--ram <MiB>`, `--vcpus <1..8>`, or `--x11` to grant explicit capabilities per container. Use `--replace` to update an existing entry with the same `(image, program, render, vrbus, openvr)` identity; an existing `+home=<id>` binding is preserved on `--replace` unless explicitly changed with `--home` or removed with `--clear-home`.

CranOS also shows the programs of an installed image without a catalog row. Such a program has the `Name=` of the desktop entry that starts the same command. A program without an entry shows its own name with a large first letter.

The desktop draws the title bar with its three buttons for each program, also for one that draws a bar of its own. The guest gives each program the default "no buttons" for its own bar. Chrome and GTK 3 read the GSettings key `org.gnome.desktop.wm.preferences button-layout`. GTK 4 reads this key only from a desktop portal. It gets the same value from the [service for the look](#light-and-dark). Without a portal GTK 4 takes `gtk-decoration-layout` from its file `settings.ini`. [cranos_root](../scripts/linux_app/cranos_root.c) sets both defaults at the start of each guest, so an image from an older builder has them too. The files come with the [guest tools](#guest-tools). Both builders also put the defaults into a new image. A value in a saved home stays in effect. The builder needs `glib-compile-schemas` from the glib2 package for this step.

Both builders write the picture of each program to `apps/<program>.icon` in the image. The picture comes from the `Icon=` line of the `.desktop` file. The builder prefers a PNG of 128 pixels, then a larger PNG, then an SVG, then a smaller PNG. The file holds the text `CRANICO1`, the width and the height as two 32-bit little-endian numbers, then 128 rows of 128 pixels with four bytes for red, green, blue and alpha. A picture with another shape keeps its shape and gets clear borders. A small picture keeps its size. `rsvg-convert` from the librsvg package draws the picture. It gets the file through its input, so the file cannot name other files. It has a limit of 10 seconds and 1 GiB. A missing tool or a bad picture gives an image without this file. The build goes on.

The dock, the launcher and the page Containers show the picture. The kernel checks the length of the file, the text and both sizes before it takes a pixel. A program without a correct file shows the first letter of its name. An image from an older builder has no picture until the next install.

The builder needs `update-mime-database` from the shared-mime-info package when an image contains MIME definitions. pacman creates `mime.cache` in a hook, so no package contains the file. GTK applications cannot load images without it. The build stops when the tool is missing or fails.

The [first step of the start](../scripts/linux_app/cranos_root.c) replaces the initramfs root with a tmpfs root. It is one process, because each new process costs time in a guest. It also sets up the folders, the devices and the environment. Then the [start script](../scripts/linux_app/launch.sh) or the native session starts the application. The new root mounts `/usr` from the image. `/bin` and `/lib64` are relative links into `/usr`. The bwrap sandbox needs this layout. GTK starts bwrap for each image.

### Installing a package inside CranOS

The App Installer runs [pkgbuilder.sh](../scripts/linux_app/pkgbuilder.sh) in a disposable guest. The guest downloads the package with pacman and builds the new image. Build its image on an x86-64 Arch Linux machine. The builder also needs fakeroot and the archlinux-keyring package.

```sh
python3 scripts/linux_app/build_pkgbuilder.py --out dist/linux/pkgbuilder --krel 6.18.65-1-lts --venus "$VENUS"
```

Set `VENUS` to a folder with the extracted Arch package vulkan-virtio. Without `--venus` the new programs get no graphics card.

pacman requires a valid Arch signature on every downloaded package. Arch does not sign its package databases. The builder makes a new GnuPG home from the public Arch keyring and copies only its public files into the image. It does not read `/etc/pacman.d/gnupg`. The installer rejects a package after any signature failure. It then writes no image. The receipt and the App Installer show the error from pacman.

The image is the only source of keys. A package from a new Arch packager fails with `required key missing from keyring` until you rebuild `pkgbuilder.img` with a current archlinux-keyring package.

The builder guest reaches the internet and one empty folder, `/<volume>/cranos/images/job-<number>`. It cannot read the volumes, the boot partition or another image. CranOS takes the result after the guest ends:

- It reads the receipt `CRANINST.OK`. The program must be a plain name, because a catalog row can also hold rights.
- It writes the new image to the disk and moves it over the old one. No application starts from this image between the start of the install and its catalog entry.
- It adds the entry to `LINUX.CFG` and removes each `job-` folder, also one from an install that a power loss stopped. A folder with more than 4096 files stays. The kernel log names it.

The new image has the programs of each entry that used the old one. The entries therefore work before and after the move.

The App Installer can add a package to a container that it built earlier. Each image holds a list of its packages in `/cran-packages-v1`. The installer builds all of them again together with the new one, so every package of the container gets its current version. CranOS reads the list and sends it with the job. A `pkgbuilder.img` without `/cran-install-list-v1` can only build new containers. An image from an older installer has no list. Install its own package again first. The choice of the container counts for one install. The next install starts with a new container again. A package from the AUR always starts with a new container. The page asks once more, with the names of the programs, before it joins a container.

- The new application gets the settings of the container. Adding an application to a container with a folder home promotes an unshared container to a shared group so both applications share one session and one home. See [one home for a group](#one-home-for-a-group).
- Adding an application to a temporary container without mounts shares its container profile and session without a saved home; a running group host starts the application in its guest, and without a host it starts in a separate guest.
- A container with a legacy home volume, or with a mounted folder and no folder home, cannot take another application until its home is switched to a folder in System Settings.
- The installer refuses an image from a host build, an image in use and an unknown container before it starts the builder.
- A package without an application, such as a dictionary, adds no entry to the launcher.

#### Packages from the AUR

The [AUR](https://aur.archlinux.org) holds build scripts of its users. Arch does not check them. [aur.py](../scripts/linux_app/aur.py) runs these scripts in the builder guest:

- It reads `.SRCINFO` of the package and of each AUR package that it needs. It builds them in order. It takes all other packages from the signed Arch mirrors.
- The build has a root folder of its own with `base-devel`. `makepkg` runs there as an unprivileged user. Each build has its own process list, home folder and output folder. The kernel ends all its processes together with `makepkg`.
- The build script can reach the internet. The guest gives it one empty folder and no file of the owner.
- `makepkg` compares the checksums in the build script. It skips the PGP signatures of source files, because the image has no keys of their authors. It also skips the tests of the package.
- pacman runs the install script of the finished package as root in the builder guest. The author can therefore change every program in the image of this container, also the official ones. Without a shared home these programs still have homes of their own, but the changed program can read its own home. The author can also choose the name and the report of the new application. The result message shows the AUR package next to the name. Use a container of its own for a package without a known author.

Each install builds the AUR packages of the container again. The image list `/cran-packages-v1` marks them with `aur`. The installer needs a `pkgbuilder.img` with `/cran-install-aur-v1` and a `STORAGE.CPO` that keeps a guest inside its granted folder. It refuses an AUR package without them. The [host test](../scripts/linux_app/test_aur.py) builds packages from a local copy of the AUR. This part needs an Arch Linux machine with user namespaces.

The [host test](../scripts/linux_app/test_pkgbuilder.py) runs the installer script against a local mirror with altered and unsigned packages. The [boot test](../scripts/test_app_installer.py) needs KVM with nested AMD SVM. It offers an altered Arch package to the installer inside CranOS and then installs a package from the public mirrors. It also needs the [CranOS guest kernel](guest-kernel.md). The storage service cannot use the stock Arch kernel because that kernel builds `virtio_mmio` as a module.

```sh
bash scripts/linux_app/render_initrd.sh 6.18.65-1-lts dist/linux/CRANOSBL.CPO
bash scripts/storage_service/build_storage_initrd.sh dist/linux/STORAGE.CPO
python3 scripts/test_app_installer.py --efi dist/cranos.efi --kernel dist/linux-app-6.18.65/bzImage \
  --initrd dist/linux/CRANOSBL.CPO --storage-initrd dist/linux/STORAGE.CPO \
  --builder dist/linux/pkgbuilder/pkgbuilder.img --capture dist/linux/installer-test \
  --altered /var/cache/pacman/pkg/adwaita-cursors-51.0-1-any.pkg.tar.zst
```

### Guest sessions

The guest mounts the image read-only and receives an empty workspace. The default session starts the selected application as UID 1000. It uses the [X server of the common Linux](#the-x-server-of-the-common-linux). Chrome uses its normal sandbox flags. The launcher offers a [saved home](linux-homes.md) when the catalog binds a private volume. The [bridge](../scripts/linux_app/x11.c) sends changed frames to CranOS and forwards keyboard input and primary clicks through XTest. The pointer handler forwards wheel events from a mouse or [touchpad](touchpad.md) in both directions. The keyboard bridge preserves US punctuation and modifier chords. The image uses a fixed 1120 by 700 software display. The window of the program starts with this size. If the size of the window and of the display differ for 0.7 seconds, the window takes the size of the display. A size chosen by the user stays, and the desktop then stretches the picture. An entry without `+ram` receives a [memory limit scaled to the host](architecture.md). The guest takes physical memory in 2 MiB frames on first use. Two application sessions can run alongside a workspace job if physical memory permits. Installed applications keep separate state from compiler jobs. Opening an application preserves the last build result. The compiler cannot cancel the application through a build ID. This default configuration uses software rendering.

In a container without a graphics card, GTK 4 draws with [its own renderer for the processor](../scripts/linux_app/gtk_renderer.h) (`GSK_RENDERER=cairo`). The software drivers for OpenGL start slower and need more work for each picture. An OpenGL area of a program works with this renderer too. A value of the image or the program stays.

The host timer interrupts the guest between desktop updates. Each installed client needs to deliver its first valid frame within the startup budget. The budget limits the time and the VM exits. An empty event poll after that frame yields the guest to the desktop and renews the allowance. A guest that stops polling can exhaust its remaining time or VM exits. A compiler job keeps its original finite allowance even when it has a window. Closing the active surface drops the session between slices.

The kernel names the application and the limit when a guest with one virtual processor ends at its budget: `Linux container 'Chrome' used its startup budget of 34 s without a frame`. The session script ends the guest with status 14 when a client fails before any frame and no other client is starting. The guest log then holds the last lines of the client. The desktop shows the reason, such as `chrome ended with status 137 before a frame`. A client that ends normally before any frame leaves the session open. After the first frame the session ends when no window is there and no program runs for 150 ms. A program can ask the message bus for the process with its next window and end at once, so the session waits for this start. A program that failed can leave processes that never end. Such a session ends after one second without a window. The display process writes `/tmp/cranos-no-window` while no window is there. The session looks for the processes, because a start script can end before its program. The shell version `session.sh` checks four times a second. It ends at the second check. The status of the session is the one of the last client. The [boot test](../scripts/test_linux_start_errors.py) runs a client that never draws and a client that fails.

The [boot test](../scripts/test_linux_app.py) needs KVM with nested AMD SVM and the example image. It tests scrolling through the Steam article in ArchWiki, address bar input, guest memory release and rejection of stale window commands after a new launch. It also checks input in XCalc and the original job receipt after both applications close. The launcher hides XCalc and program groups, so the test starts each catalog entry through `POST /vr/menu/request`. A closed application leaves a warm snapshot for its next start. The test compares the memory still in use with the snapshot size in `GET /vm/snapshots`. It then deletes the snapshot and expects zero. The optional `--browse-seconds 230` setting exercises repeated navigation before teardown.

```sh
python3 scripts/test_linux_app.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd /path/to/CRANOSBL.CPO \
  --bundle dist/linux/apps --capture dist/linux/test
```

## Guest tools

CranOS runs a few programs of its own in each Linux guest: the start scripts, the X11 bridge, the Wayland server, the network program, the folder service and the snapshot helper. An image holds a copy of them from its builder. The kernel holds the current ones in [one archive](../scripts/linux_app/guest_tools.py) and adds the archive to the start disk of each program guest. So an update of CranOS reaches the programs in every installed image, and each boot slot has its own tools. The image on the disk does not change.

The first program of the guest [puts the tools over the copies](../scripts/linux_app/guest_tools.c) below `/mnt` before the start script runs.

- A guest gets a tool only when its image has the same tool. An image without the folder service stays without it. The service for messages is new. It goes into each image that has `dbus-daemon`. The service for the look goes into each image with the GIO library.
- The X11 bridge and the Wayland server use libraries of the image. The guest starts each one once with `--self-test`. A tool that does not start within three seconds leaves the copy of the image in its place, together with the markers of its abilities. The log of a cold start names this tool. CranOS [remembers](../crates/cranos-runtime/src/guest_tools.rs) an image in which all tools started, until the computer turns off. The next guest with the same libraries has no test. The guest names its libraries by the file system of the image, the folder of the libraries and the list of the loader, so a change leads to a new test.
- The start scripts can call a command that an image from an early builder lacks, for example `insmod`. The archive has [these commands](../scripts/linux_app/cranos_commands.c), and `launch.sh` looks for a command in the image first. A [host test](../scripts/linux_app/test_script_commands.py) reads the scripts. It fails for a command that neither the first images nor the archive have. A new command for a script goes into the archive.
- An image from an earlier builder has no font rules for `sans-serif`, `serif` and `monospace`. It gets the [current rules](../scripts/linux_app/fonts.conf). Other font settings stay.
- The builder writes the caches of the fonts and the icon themes into the image. An image from an earlier builder has none, so a program reads every font file at each start in a new container. A new install of the package with a current builder ends this.
- An image with the file `etc/cran-own-tools` keeps all its tools. A developer can test an image in this way.
- The package builder keeps its tools too. It copies them into the images that it makes.
- The X11 bridge, the Wayland server and the network program ask the desktop for input and packets, because the desktop cannot wake them. They ask each millisecond while something happens. After two seconds without an input or a packet they ask each 16 ms, or each 4 ms while the program draws. So the first key or the first packet from outside can wait for one frame. A packet of the guest itself never waits.
- A program from its kept memory keeps the tools that it had. It gets the new ones after a quit and a new start.
- The [common system](architecture.md#how-cranos-shares-linux) contains the guest tools. An update to those tools replaces one checkpoint before the first new app starts. The first click can wait for that work. The checkpoint has no dependency on the set of installed apps.
- The common system fixes the virtual RAM map and processor count at preparation time. The checkpoint includes up to eight virtual CPUs. The first process sets its CPU affinity from the launch profile. A six-CPU game and a two-CPU calculator can inherit different CPU masks from the same checkpoint. The guest still sees the full online CPU count. The `+ram` setting cannot shrink the address map of a managed clone. Each VM allocates private pages on demand. A saved session can still resume with its previous settings.

The archive needs a compiler for x86-64 Linux, so `scripts/build.sh` makes it on Linux only. An EFI from another system has no tools, and each image then uses its own. The CI run of a pull request has the archive as the artifact `guest-tools`. The [boot test](../scripts/test_guest_tools_boot.py) starts one disk with two sets of tools and with a set that does not start. Its image has none of the commands from the archive.

### The X server of the common Linux

The [common Linux](architecture.md#how-cranos-shares-linux) starts an X server before CranOS stores it. So the X server already runs in each copy, and an X11 program connects at once. No start reads the server or its libraries from the image.

The archive has a [small server](../scripts/x_server/build.py) of 3 MB without libraries. The build takes the unchanged sources of X.Org and checks their hashes. Three files change parts of it:

- The [picture formats](../scripts/x_server/glx_formats.c) for OpenGL are a fixed list. An OpenGL program sees the same formats as with the X server of Arch Linux. The program draws with the drivers of its image.
- The [first paint](../scripts/x_server/first_paint.c) of the empty screen uses no memory. The screen has 3840x2160 pixels, the largest size of a window.
- The server reads the [font folders](../scripts/x_server/font_folders.c) of the image at the first request for a font. Most programs draw their letters without the server.

[The server](../scripts/linux_app/x_server.h) runs as UID 1000 below its own root folder. The first program of a guest shows it `/usr` of the image, so it has the fonts and the keyboard layouts of the image. The server belongs to the memory limit of the container. A session ends when the server ends, as with any other X server.

These sessions end this server first and work as before:

- a session with Wayland
- a [group](#running-applications-together), which starts Xwayland for its programs
- a session that needs the start script in Bash
- an image that keeps its own tools, or one without `libXrandr`

A copy without a running server starts the Xvfb of its image. An EFI from a build without the server works in the same way. Three helpers make this Xvfb faster:

- An X server compiles its first keyboard table at each start with `xkbcomp`. The archive has the [finished table](../scripts/linux_app/xkbcomp_cache.c) for an image from a builder without one. All other calls go to the `xkbcomp` of the image. In a container with the graphics card, Xwayland runs above the Wayland server of CranOS. The X11 bridge brings the keys, so this Wayland server offers no keyboard (`CRANOS_WL_KEYBOARD=0`). Xwayland would compile a second table for it.
- An X server paints its whole screen black at its start. The screen has 3840x2160 pixels, the largest size of a window. A [library of CranOS](../scripts/linux_app/fresh_screen.c) in this server leaves the unused pages out of the first paint, because Linux gives a page of zeros at the first use. The server starts sooner, and each X11 program needs about 30 MB less memory.
- The GLX part of an X server asks EGL for picture formats. EGL loads the drivers of Mesa and LLVM, about 160 MiB of files. Then it fails, because the server cannot open the card. CranOS starts an X server [without a driver for EGL](../scripts/linux_app/child_exec.h). The server then takes the fixed list of Mesa at once. The clients see the same formats and keep their drivers. `scripts/test_x11_card_boot.py` checks the reads of the first start.

The [server test](../scripts/x_server/test_x_server.py) runs on a normal Linux. It starts the server from the archive, changes the keyboard layout, reads the fonts and ends the server. It also starts a broken server. The [session test](../scripts/linux_app/test_launch.py) ends the server during a program and before it.

## Speaker output

The image builder accepts `--audio KERNEL_RELEASE`. The release must match the guest kernel. The build host needs ALSA development files and the guest snd-aloop module. The builder adds `+audio` to local entries and installs the capture helper. Existing catalogs retain their previous settings. For example, this pair grants local playback only to the browser.

```text
desktop chrome+web+audio Google Chrome
desktop calc Calculator
```

A shared guest has one output grant for all its clients. Separate guests have independent queues in the [CranOS mixer](audio.md#continuous-speaker-output). Headset entries use their own transport. The parser rejects a local speaker grant with `+vrbus` or `+vr=`. The guest requires an audio-capable image and a working HDA device for a local speaker grant.

The builder can read a matching guest module tree from `--modules-root DIR`.
The directory must contain an indexed `lib/modules/KERNEL_RELEASE` tree.
The direct NVIDIA build still uses the installed module tree.
The [packaged image test](guest-kernel.md#chrome-audio-in-a-packaged-image)
checks Chrome stereo playback inside a Linux guest. An upgrade needs
both the audio helper in the image and an explicit `+audio` grant.
The existing home identifiers and other grants stay unchanged.

## Running applications together

The Containers window also lists the running sessions. **Open Temporary** and **Open Saved** start an isolated guest. **Show** resumes a running session. Both guests keep running while you switch. A program with windows of its own has them on the desktop. All other programs share one window. It shows the last used one of them and stays open beside the other windows. Closing the selected session returns to the other one. Each isolated session has separate temporary storage. A headless workspace can run at the same time. The sketch pad and remote display still require an empty Guest window.

The image builder can also install a group of trusted programs. The group shares one guest account. Its home remains temporary unless the installer assigns a volume to the group. The programs can see each other's files and input. The group has a single network policy. The builder requires an explicit `--share-web` grant for group web access. Individual grants stay with the individual entries. A group with Steam can also use `--share-steam-ports` to grant every member access to ports 27015 through 27050. A web grant alone leaves those ports closed. The default group uses Xfwm4 for window management. Alt+Tab switches between programs inside the group. Closing one client leaves the other running. The CranOS close control ends the entire session.

An image with [Venus](venus-guest.md) can run native Wayland clients and X11 programs in the same group. The guest compositor displays one maximized window at a time. Left Alt+Tab cycles through native windows and the X11 desktop. An `apps/<program>.x11` file marks an X11 client. The builder marks XCalc this way. The launcher starts Xwayland with a shared memory window only when a group needs it. Xfwm4 manages the X11 clients. The last X11 client closes its X server. Chrome uses its own Wayland surface. A native Wine client starts without `DISPLAY`. All members still share the same home and network grants.

The following test uses Arch packages for Xfwm4 and Xfconf. It also needs D-Bus and xprop. The example adds a third entry to the catalog. The existing individual entries remain available. The guest disk contains each installed program only once.

```sh
python3 scripts/linux_app/build.py --out dist/linux/group --calculator \
  --web "$KERNEL_RELEASE" --url https://www.chromium.org/ \
  --share chrome,calc --share-web
python3 scripts/test_linux_app.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd /path/to/CRANOSBL.CPO \
  --bundle dist/linux/group --capture dist/linux/group-test --web --parallel --shared
```

The test gives QEMU 8 GiB. It checks input after a focus change and cancellation of a third guest. It closes the oldest guest first and verifies that the surviving program accepts more input. It prints the guest memory after each step.

The `--parallel --shared` test keeps the dedicated XCalc open while Chrome and a second XCalc share one guest. It uses Alt+Tab inside that guest. It closes Chrome and switches between the calculators. Each calculator must keep its own value. Only the shared guest has web access. The dedicated calculator must accept keyboard input after the shared guest closes. The `--shared` option alone tests the group in one guest.

### One home for a group

One home folder is open in one guest at a time. Two guests cannot see the file locks of each other.

- The first launch starts one guest for the group. Each other application of the group starts in this guest. The guest ends after its last application.
- An image without a Wayland compositor shows all windows on one X11 screen. The control `Next Window` brings the lowest covered program to the top.
- On this screen the X11 bridge does the work of a window manager for the [keyboard](../scripts/linux_app/x11_front.h). Only the window in front gets the keys. A new window comes to the front. A click chooses the window below the pointer. A dialog stays with its program. After the end of a window the keys go to the window that had them before. A program behind another one cannot take the keyboard with `XSetInputFocus`. A program that grabs the whole keyboard of the X server still gets each key. X11 programs that share one Xwayland window on the graphics card do not have these rules yet.
- A click on a program that runs already brings its window to the front, also behind another program of the same picture. The launcher, the dock, the Window menu, a message, a file and a link use [one function](../crates/cranos-kernel/src/live_window/mod.rs) (`show_program`). The bridge asks the X server for the process of each window. It compares the cgroup of the launch, without cgroups the session and the parents of the process.
- The bridge tells CranOS which program is in front. The title of the window has this name. A second click on its icon in the dock hides the window. A guest from the kept memory of an older version does not tell it. There a click shows the window and never hides it.
- The close control of the window keeps the memory of the guest with all its applications. The next launch of one application brings the guest back as it was, also after a restart. An application that did not run then starts in it.
- CranOS cannot keep the guest while an application starts or ends. The close waits for it. After its limit it asks the applications to end.
- Quit asks all applications to end and keeps nothing. After 10 seconds it stops the guest.
- A container ends as a logout does, also with one application. The programs end first. Then the services of the session get SIGTERM and time for their files, because a service can hold a change in its memory. The display ends last. A service that writes nothing for half a second does not hold the end. [One file](../scripts/linux_app/session_services.h) has the rule. A process is a part of the session when its environment has the number of the session or the address of its message bus.
- A container ends by itself after its last window and its last program. `any_program_runs` in the [start script](../scripts/linux_app/session.sh) tells a program from a service.
  - A process from the message bus counts while it writes a file.
  - A program can ask the bus for the process with its next window and end at once. So a new process from the bus also counts for 30 seconds when it has a library for windows.
  - After a Quit no later window is wanted. Then only the writes count.
  - A program can start a service without the bus, for example a sound server. Nothing tells this service from a program, so the script has a short list of names. [Issue 415](https://github.com/samoylenkodmitry/cranos/issues/415) names this gap.
- A launch fails with a message when the guest has other settings, takes no more applications or closes at this moment. It never starts a second guest with the same home.
- A guest gets a live grant for a file from Files. It cannot open a copy of a file.
- A dedicated launch and a temporary launch do not use the home of the group. A program with a headset and a container with one application keep their own guest.
- An older image has no file `/cran-group-home-v1`. Its applications run one at a time until the installer builds the image again.

`LINUX.CFG` holds the home in one row. The line `#group-home` before another row of the group gives it the same home. An older CranOS version skips this line. It starts the application from Files and at boot with a temporary home.

## Files and links between programs

A program that already runs gets a file or a link in the same session and home. The guest starts the command of the program once more with the new target. The program decides if it opens a tab or one more window. The builder keeps the place of `%f`, `%F`, `%u` or `%U` from the desktop entry of the package. It writes the MIME types of the package into `apps/<program>.open`. The desktop reads them for **Open With** and for links.

A program opens an `http`, `https` or `mailto` address with `xdg-open` or its own system call for links. The [request](../crates/cranos-runtime/src/guest_request.rs) goes from the guest to the desktop. The desktop opens it in the default program for this kind of address. This program can run in another container.

- The desktop takes an address only after a recent click or key in the window of the sender. It limits the rate and the length of the address. It refuses every other scheme, control characters and an address with an unclear host. A user name before the host is no part of the shown host.
- The desktop asks when the sender has no network permission and the target has one. It shows the sender, the target, the host and the whole address. The person can allow this pair of programs for the rest of the session. The question comes right after a click in the sender. So it takes no answer in its first second. **Cancel** works at once.
- A mail address can name more receivers, also hidden ones. The question shows the first receiver and the number of the others.
- A link waits while a menu or a dialog of the desktop is open. After 30 seconds it ends.
- The grants of a container stay the same. A sender without a network permission gets no answer from the page.

A closed program can come back from its kept memory. The page of the container in Settings has the switch "Keep programs after a close". It is on for each new container. With the switch off a closed program ends, and CranOS never saves its memory. The desktop gives it the file or the link after its guest runs again. A program that was closed under an older image cannot take one more item. The desktop waits five seconds for it. Then it shows a message with the name of the program and of the file. The program needs a fresh start for this file.

CranOS reads the file types of an older image from the desktop entries in its folder `/usr/share/applications`. The entry with the command of the start script counts. A program without such an entry never becomes a default by itself. The person can still choose it in **Open With** behind **Other Programs**. This second menu holds the programs that do not name the kind of the file.

An image from an older builder gets a link as a small page and a file as before. An older desktop refuses the request, so `xdg-open` ends with an error. The [boot test](../scripts/test_guest_links_boot.py) runs three guests with new and old images. It needs KVM with nested AMD SVM. The option `--old-desktop` checks a new image on an older desktop.

## Documents that a program can change

**Open With** gives a program one file. The program can change a text, a document or a picture until its session ends. It can only read programs, disk images, sound and video. The message after the open says which case holds and why. **Settings**, **Applications**, **Open Files** lists each open file with its program. **Make Read-Only** takes the right back at once.

- The program sees a folder with this file and with the files that it makes there. It sees no other file of the real folder. Its new files have hidden names with the start `.cran-save-` in the real folder.
- A program can write into the file, or make a new file and rename it over the old one. It can also keep a backup file. The [rules](../crates/cranos-runtime/src/document.rs) hold the document under its real name at every moment. The storage service replaces it in one step after the new content is on the disk. The new file gets the owner and the mode of the old one.
- The first program with a file can change it. Another container can only read it until the first session ends. The message names the first program.
- An older `STORAGE.CPO`, a volume that is read-only and a document that is a link give a file for reading only.
- The file bridge in the guest says with each request that it can save a document. A program from kept memory can still have an older bridge. The desktop then takes the right back and tells the person to quit the program and to open the file again.
- A power cut can leave hidden files. The next open of the same document deletes them when the document is there and no other session uses them.

The [boot test](../scripts/test_guest_documents_boot.py) covers a full volume, a power cut in the middle of a save, two programs with one file and a volume that is read-only.

## Files of earlier sessions

A program with a folder home can read a file again after its next start, for example for a restored tab or for its list of recent files. CranOS keeps the last 50 files that the person opened in each program, for 30 days after the last open. The program gets such a file for reading only. The right to change it needs a new open.

- The address `/grants/<number>/<name>` stays the same. The number is a hash of the volume and the path with a secret of this installation.
- The file must still be the same one. The storage service tells its number in the file system and the time of its birth. A new file with the old name needs a new open. A save by the program itself keeps the file in the list.
- FAT and exFAT give a file another number after each mount, so these files need a new open after a restart of the computer.
- A program that comes back from its saved memory can hold such a file open. Its next read gets the file in the same way. It cannot save a document until the person opens it again.
- A temporary session and a home in an image get no file and add none. A folder that the person opened is not in the list. A file of a mounted folder has no entry either.
- **Settings**, **Applications**, **Files of Earlier Sessions** shows the files of each program. **Forget** takes a file away at once. A document that the program can change stays open until the end of the session.
- The list is `EFI/cranos/OPENLIST.DAT` on the boot volume. Programs and the HTTP service cannot read it. The list of a program ends when the person removes the program.
- An older `STORAGE.CPO` tells no mark, so CranOS remembers nothing.

The [boot test](../scripts/test_opened_files_boot.py) covers a missing disk, a new file with an old name, the Trash and a program from its saved memory.

## Messages of programs

A program sends a message with `org.freedesktop.Notifications`, for example with `notify-send`. The guest has a session bus for its programs. The daemon of the bus starts with the first program that connects. The service [`cranos_notify`](../scripts/linux_app/cranos_notify.c) starts with the first message. It sends the title, the text and a small picture to the desktop as a [request](../crates/cranos-runtime/src/guest_request.rs).

- The desktop shows its own name for the program. The name in the message has no effect.
- A banner stays for 7 seconds. A click brings the program to the front and tells it which message the person clicked. At most three banners show at a time.
- The bell in the menu bar opens the list. It keeps the last 60 messages of programs and of CranOS. One program can have 20 of them. The list lives until the next start of CranOS.
- A program can send six messages at once and then one every two seconds. A title has at most 100 letters and a text 500. Marks, control characters and letters that change the direction of a line go away. An address in a text is plain text.
- The switch **Show messages** of a container in **Containers & Storage** turns the banners off. The messages stay in the list.

The service is one of the [guest tools](#guest-tools). An installed program from an older builder gets it when its image has `dbus-daemon`. An image without this program has no bus, as before. An older desktop refuses the request. The service then ends, so a program that can show its own message does this. The [boot test](../scripts/test_guest_notices_boot.py) covers both. It needs KVM with nested AMD SVM.

## Light and dark

A program follows the look of the desktop, also while it runs. The first process of a guest asks CranOS for the look in the same wake in which it [corrects the clock](../scripts/linux_app/guest_tools.c). It writes one digit to `/tools/look` when the look changes, so a change takes up to one second. A program from its kept memory gets the look of now in the same way.

The service [`cranos_look`](../scripts/linux_app/cranos_look.c) starts with the first question of a program. It waits for a change of the file and has no timer. It answers `org.freedesktop.portal.Settings` on the session bus and sends `SettingChanged`. GTK 4.20, Qt 6, Firefox and Chromium read the color scheme there.

- GTK 4 takes all its settings from a portal when one answers. The service gives it the values that it would have without a portal: those of GSettings and those of the person in `gtk-4.0/settings.ini`.
- A choice of the person stays. A `color-scheme` in the GSettings of the home comes before the look of the desktop. A theme chosen in a program is a matter of this program.
- An image can have the real `xdg-desktop-portal`. It keeps its name on the bus. `cranos_look --backend` then gives it the settings through `org.freedesktop.impl.portal.Settings`. The portal finds it through `XDG_DATA_DIRS` and `XDG_CONFIG_DIRS`. Versions before 1.20 look only into their own folder and do not find it.
- GTK 3 asks no portal. It follows the key `gtk-theme` of dconf. The first process of the guest puts the theme `Adwaita-dark` or `Adwaita` into the database `cranos_look`, and `cranos_look --changed` tells the programs. The [profile of dconf](../scripts/linux_app/guest_tools.py) reads the home first, so a theme of the person stays. This way needs dconf in the image and the Wayland display.
- A GTK 3 program on the X11 display stays light. A program that reads neither the portal nor dconf stays light too. This holds for Wine. [Windows programs](windows.md#the-stored-windows) follow the look in another way.

[test_cranos_look.py](../scripts/linux_app/test_cranos_look.py) tests the service with a real bus. [test_program_look_boot.py](../scripts/test_program_look_boot.py) changes the look while programs with GTK 3, GTK 4 and Qt, Firefox and Chromium run, and compares the color of their windows.

## Public web access

A catalog row can grant web access to one application. A row without the suffix retains loopback access only. The label has no effect on permissions.

```text
desktop chrome+web Google Chrome (Web)
desktop calc Calculator
```

The image builder needs modinfo and zstd. The Linux kernel release must match the guest image at `/boot/vmlinuz-linux-lts`. The example uses an installed Arch Linux LTS kernel. The build also copies the local CA bundle. The guest uses the host RTC for certificate checks.

```sh
python3 scripts/linux_app/build.py --out dist/linux/online \
  --web 6.18.65-1-lts --url https://www.chromium.org/ --calculator
python3 scripts/test_linux_app.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd /path/to/CRANOSBL.CPO \
  --bundle dist/linux/online --capture dist/linux/check-web --web
```

The explicit test flag enables QEMU user networking. Other boot tests retain the default network restriction. The live test checks the rendered Chromium header and traffic counters. The second launch checks that XCalc has no web grant. The live page can change independently of CranOS.

The guest loads its own Linux TUN module. The [packet bridge](../scripts/linux_app/net.c) sets up a point-to-point interface and drops its privileges. The [host router](../crates/cranos-runtime/src/guest_net.rs) translates guest IPv4 connections onto the CranOS network interface. It permits TCP ports 80 and 443 to public addresses. It forwards UDP DNS queries only to the configured resolver. The host drops packets to its own subnet and special address ranges. Linux handles retransmission. Chrome handles TLS. The router does not inspect URLs or limit domains.

Each active grant uses a separate external port range. Each grant owns up to 128 mappings and a queue of 2048 packets. Incoming traffic wakes an idle guest before the next display poll. The host accepts replies only for a matching flow. A change to the host IP configuration invalidates the route on the next transfer. Closing the window drops the mappings and queued packets. The next guest receives cleared memory. The airgap setting prevents a web launch. The VM command interface cannot request this grant.

The `sessions` array of an active `GET /vm/window` response lists the current surface IDs and focus state. The `web` field reports the selected session’s packet counters or null. The router counts allowed outgoing packets as sent. The dropped counter includes packets that could not enter the transmit queue. The current interface lacks IPv6 and handling of IP fragments. Temporary profiles discard logins when the window closes.

## Extra ports and Windows applications

A row with `+web` can add one `+ports=FIRST-LAST` range. A range covers up to 64 consecutive TCP and UDP destination ports from 1024 through 65535. It permits outbound traffic to any public IPv4 address on those ports. The same checks on incoming replies and local addresses still apply. The parser rejects repeated or unknown options. A catalog with an invalid row cannot launch any application.

```text
desktop wine Wine configuration
desktop steam+web+ports=27015-27050+ram=3072 Steam for Windows
```

The [Windows guest guide](windows.md) covers Wine and Steam. The current guest uses software rendering. Wine keeps a saved overlay on the same volume as the guest home. A temporary launch discards the overlay on close.

## Compiler fixture

The Containers window offers **Start Linux** when the catalog has no entries. This button compiles the [sketch pad](../scripts/linux_sketch.rs) inside the builder VM. The same workspace slot accepts a compiler job or an interactive job. Each accepted job invalidates the previous transient ELF selection.

The mouse paints tiles. The bottom row selects the color. Keys 1 through 8 select the same colors. The arrow keys move the cursor. Space paints the selected tile. Escape exits the sketch pad. Closing the Guest window cancels the whole job. Both actions discard the drawing. Minimizing the window keeps the VM alive.

## Launch from chat or HTTP

The HTTP and VNC listeners share cumulative TCP counters in `GET /health`
under `tcp_rx`. A repeated handshake increments `syn_retries`. A SYN on
a live stream increments `late_syns`. A segment that extends previously
accepted bytes increments `overlaps`. A segment that starts beyond the
next expected byte increments `gaps`. A new connection without a free slot
increments `full`. Compare snapshots across a test. These counters cover
all clients. A timeout can occur after an input event took effect. Check
the guest event count before sending more input.

A local model can call `vm_exec` with action `window`. The following request to `POST /tool` opens the sketch pad.

```json
{"name":"vm_exec","args":{"action":"window"}}
```

The receipt includes a `build_id` and a `surface_id`. The caller supplies the build ID for `status` or `cancel`. An explicit `cmd` replaces the example. Window jobs start with an empty input selection unless the request supplies `inputs`. The command runs in the existing builder environment. A custom program must implement the display protocol below. A regular command with no frames exits without a persistent view. The `start` action still runs background commands without a window.

`GET /vm/window` reports the instance and surface ID of the last used guest. The desktop API requires that surface ID or the surface ID of the guest in the shared window for operations on an active guest. A `focus` request can also name another surface ID from the `sessions` list. That guest then becomes the current one. An expired ID returns HTTP 409. A request to `POST /desktop` can resize the window. The example assumes a surface ID of 7.

```json
{"action":"focus","app":"guest","surface_id":7,"x":100,"y":72,"w":624,"h":398}
```

## Display protocol

A Linux program uses the existing x86-64 `vmmcall` interface. The program puts the operation in RAX. The guest must make the source pages resident before submitting a frame.

| RAX | Operation |
| --- | --- |
| `0xc4a00004` | RBX holds the guest virtual address of RGBA8 pixels. The high 32 bits of RCX hold the width. The low 32 bits hold the height. RDX holds the byte stride. |
| `0xc4a00008` | An installed application can submit little-endian XRGB8888 pixels with the same dimensions and stride as the RGBA call. The byte order is blue, green, red and padding. |
| `0xc4a00001` | The same operation uses a guest physical address in RBX. |
| `0xc4a00002` | RAX returns one input event. An empty queue returns zero and yields the guest to the desktop. |

The maximum frame size is 3840 by 2160. A successful copy returns zero. A failed copy returns all ones and keeps the previous image. The host displays the newest complete frame. It scales that image to the client area and maps pointer coordinates back to the source pixels. The guest can use the resize event to change resolution.

Each input event uses the high 16 bits for the kind. The next 24 bits hold A. The low 24 bits hold B. The queue holds 128 events. Consecutive motion samples coalesce. A loss of focus clears old input.

| Kind | A | B |
| --- | --- | --- |
| 1 | X pixel | Y pixel |
| 2 | Primary button code 272 | 1 for press or 0 for release |
| 3 | Linux key code for a supported US key | 1 for press or 0 for release |
| 4 | Wheel button 4 up, 5 down, 6 left or 7 right | Count from 1 to 32 |
| 5 | Client width in logical pixels | Client height in logical pixels |
| 6 | 1 for focus or 0 for blur | 0 |

The host handles window controls. Closing the foreground surface cancels Linux even when the program has stopped polling. The runtime retains the existing guest execution limits.

The display server of the guest tells each Wayland program that the desktop draws the title bar. It uses the protocol `xdg-decoration` and the one of KDE, `org_kde_kwin_server_decoration`, which GTK 3 and GTK 4 read. Each window has the state "tiled" at all four sides, so a program draws square corners and no shadow. The desktop shows the picture inside of the window geometry only. It cuts off a shadow outside of it. A window of a Windows program keeps the title bar of Windows.

A Wayland program can also have buttons of its own or a bar that moves its window. The `set_minimized` request moves its window into the dock. The `set_maximized` and `unset_maximized` requests change its size. The desktop answers with the new states. This needs a Linux image and a desktop that both know the requests. An older desktop rejects them and the program keeps its window.

The first picture of a program gives its window the size. Some programs show a placeholder of at most 64 x 64 points before their first real picture. The window does not open for it, and the program gets no answer to it. A very small program gets its window after five seconds. A program that comes back as a flat strip with its smallest size gets the usual size. **Zoom** in the menu **Window** fills the desktop with the window or gives it its size back. The window follows when the program changes its size later. The desktop stretches the picture only while the program answers a new size from the user. Each request for a size has a number. Each picture names the newest request that it answers, so a late picture does not move the window. A Linux image without these numbers still works. There the desktop compares the sizes. It closes an old request after 30 pictures of the same size. The user cannot make a window smaller than the smallest size of the program. A program that sets the same smallest and largest size keeps this size, and its window has no zoom button. A dialog opens in the upper middle of its owner. The desktop tells each program the size of the work area and the place of its windows. The program then opens its menus inside of the work area.

The desktop copies most pictures of the program in front straight into its window and to the screen. The scene of the desktop then still has an older picture. When the desktop must draw such a window again, for example with another size, it first puts the newest picture into the scene. The [boot test](../scripts/test_newest_picture_boot.py) covers it.

The CRNW client uses the same frame handoff for `POST /remote/pull?present=1`. It accepts remote input through `POST /remote/input`. The desktop does not send keystrokes to the remote peer automatically. A broken connection retires the remote surface. The remote client and Linux share one display slot.

### Scale of the screen

The desktop counts in points. A screen with at least 3000 pixels in a row has 1.75 pixels for one point. Every other screen has one. The loader takes the mode 1920 by 1080 when the firmware offers it, so most screens have one pixel for one point.

A Wayland program learns this scale and draws its text with the pixels of the screen. The display server asks CranOS with the operation `0xc4a00005` and 3 in RCX. The answer counts in parts of 120, so 210 stands for 1.75. The server asks at its start, when a program looks for the screen and when a window gets a new place. A program from saved memory therefore learns the scale of another screen.

- A program with the protocol `fractional-scale-v1` draws with 1.75. The desktop copies its picture to the screen without a change.
- A program that knows whole numbers only, for example one with GTK 3, draws with 2. The display server makes this picture smaller. The text gets a little softer.
- A program that knows no scale keeps one pixel for one point. This is also true for X11 programs and Windows programs. The desktop makes their picture larger and mixes the pixels next to each other.

A picture names its size in pixels and in points. The places of windows, menus and the mouse always count in points. With 1.75 a picture needs three times the memory. The limit for the pictures of one guest grows by the same factor, from 128 to 392 MiB.

## Verification

The [live test](../scripts/test_live_guest.py) requires an idle test machine with a floating desktop. The optional `--chat` flag sends one prompt to a loaded model. The optional `--remote-ip` flag serves synthetic frames on the specified local IPv4 address and cuts the connection during the second frame. The test reads `CRANOS_TOKEN` from the environment.

```sh
python3 scripts/test_live_guest.py HOST --capture NEW_DIRECTORY --chat
```

The test measures the interval from host input routing to the end of the first focused compositor presentation with a corresponding guest frame. The reported p95 covers 20 arrow keys. It excludes network transit and physical scanout. The `max_tick_us` statistic measures the largest interval between desktop passes during the session. That interval includes time spent in HTTP handlers and inference.

### Guest tests on GitHub

The workflow [Guest test](../.github/workflows/guest-test.yml) runs one test with real Linux programs in CranOS on a GitHub runner. It starts only by hand. The branch can have no pull request.

```sh
gh workflow run guest-test.yml -f branch=my-branch -f test=test_guest_windows_boot.py
gh run list --workflow guest-test.yml --limit 1
gh run download RUN_ID --dir result
```

The workflow builds the EFI from the branch. A second run of the same commit takes the EFI of the first one. The results are the output of the test, the log of CranOS and the pictures. GitHub keeps them for three days.

| Path for the arguments | Content |
| :--- | :--- |
| `dist/cranos.efi` | EFI of the branch |
| `guest/desktop.img` | Image with the GTK 3 and GTK 4 demos, KeePassXC, Firefox and Chromium. The folder `guest` serves as `--bundle`. |
| `guest/vmlinuz`, `guest/CRANOSBL.CPO` | Guest kernel `linux-lts` of Arch Linux and the initial file system from the branch |
| `result/` | Everything in this folder comes back as a result. |

The default arguments are `--efi dist/cranos.efi --kernel guest/vmlinuz --initrd guest/CRANOSBL.CPO --bundle guest --capture result/pictures`. Another test gets its own arguments with `-f args='...'`. Spaces separate the arguments, and quotes have no meaning.

The image comes from a cache. The source of `main` builds a new one each week. A test of the image builder needs another way.

CranOS starts guests only on an AMD processor with SVM. A runner has AMD or Intel by chance. A job on Intel ends after some seconds, and the workflow starts it again at most four times. At most four runs work at a time. The next ones wait.

These runs are emulator results. They cannot do the following:

- They measure no times, because CranOS and its guests run inside of a virtual machine of GitHub.
- They have no graphics card. A program draws with the processor. A test must start the display server with `--no-vulkan --drm /dev/null`, as `test_guest_windows_boot.py` does.
- They have 4 processors and 15 GB of memory for everything.


## Steam VR through the CranOS host

The image builder accepts `--vr-bus` with `--steam`, `--venus` and a compatible
`--cranvr-nvenc-host` executable. The VR guest also needs the Vulkan layer
(`--cranvr-vk-layer`) and at least one OpenVR runtime: `--openxr-direct`
(BasaltVR OpenXR with `CRANVR_DXVK_SLOTS=1` and OpenComposite, running games
directly without SteamVR) or `--steamvr-driver` (Valve SteamVR with
`driver_cranvr.dll`). When both runtimes are installed, the builder emits two
Steam entries sharing the same `--home` volume (`+openvr=opencomposite` and
`+openvr=steamvr`) and `steam.sh` selects the requested runtime via
`CRANVR_OPENVR=auto|opencomposite|steamvr` (defaulting `auto` to Direct OpenXR
when present). The builder adds `+render=venus+nvenc+vrbus` to the Steam
entry and to a shared Venus entry that includes Steam. The `--web` option
grants Steam its own network access for sign-in and downloads. A build without
guest networking takes the guest kernel release from `--wine`. The headset
uses the host connection in both cases. The `--vr-peer` option selects the
separate guest server and excludes `--vr-bus`.

The guest launcher resolves the encoder at `0xd0005000` and the VR bus at
`0xd0006000` before it grants access to the application user. Linux 6.18 can
expose parentless HVC terminals. The launcher then matches platform resources
in `/proc/iomem` to virtio ports. It reads the console numbers from a temporary
read-only debugfs mount. This fallback requires exactly two live terminals.
The launcher exits with status 76 on missing or ambiguous device assignments.
The client waits for the host to accept the game before opening the encoder.

### Video measurements

The headset menu and `GET /vr/status` report host rates for the eye stream
during a game. They report the combined desktop channels when no game runs.
The `refresh` value gives the negotiated headset rate. The `game_fps` value
counts eye frames per second at the input of the packetizer. The `fps` value
counts frames per second after successful packetization. The `mbps` value
includes protocol overhead and parity. The receiver measures delivery and
decode rates separately.

Each session tracks `eye_frames_sent` and `display_frames_sent` at the same
packetization boundary. Their sum gives `frames_sent`. The session reports
`eye_packetization_errors` and `display_packetization_errors` separately.
The `vr_runtime` object tracks queue overflows and UDP counts since
boot. The `eye_queue_overflows` counter records discarded eye frames.
The `ipv4_udp_attempted` and `ipv4_udp_rejected` counters cover local
CranVR datagrams at the Ethernet driver. The `usb_udp_attempted` and
`usb_udp_rejected` counters cover USB IPv6 datagrams at the local queue.
The IPv6 stack can move queued frames into the USB bridge once during a
burst. The stack retains blocked frames for the next poll. A full queue
rejects new datagrams. These counters include discovery and media traffic.
A receiver can still lose packets
after the network driver accepts them. Compare counter differences over
the same interval as the receiver capture.

USB normally sends video over TCP and audio over UDP. The
`usb_tcp_rejected` and `ipv4_tcp_rejected` counters count refused TCP writes
since boot. Both stacks reclaim acknowledged bytes before applying the
4 MiB limit. A refused write breaks the sequence of sealed records. The host
closes that connection and retires the matching session on the next poll.

## Graphics checks

The launcher advertises native XRGB support through `CRANOS_XRGB=1`. Older images still send RGBA. A new image keeps the RGBA path when an older host launches it. The X11 bridge uses XDamage notifications and periodically checks for missing updates.

The X11 bridge and native Wayland compositor limit desktop updates to two per second during a VR stream. A guest with `CRANOS_VR_BUS_DEVICE` or `CRANOS_VR_PORT` tracks the encoder session. The listening server alone leaves the display at its usual rate.

The native Wayland compositor selects each new VR window when its first content becomes visible. A launcher can repaint in the background without covering the companion window. Left Alt+Tab cycles through visible windows. The compositor restores another window when the active one closes. A client can draw the entire window in a child surface. A synchronized child waits for its parent commit. This selection policy applies before the encoder connects and when pacing is disabled. The X11 bridge captures the window order inside the X server.

The shared GPU path watches the dedicated `CRANOS_NVENC_DEVICE` with inotify. The encoder opens the device after a client connects. Its last close restores normal capture.

The direct GPU path uses `CRANOS_NVENC_SOCKET` when the guest has no encoder device. The encoder client connects once per streaming session. The bridge checks Linux's `/proc/net/unix` for a connected stream with that exact socket path. The check runs at most once per 100 ms while the desktop has work. The bridge never connects to the encoder. A disconnect or a failed observation restores normal capture.

X11 checks the deadline before `XGetImage`. Wayland checks before Vulkan readback and desktop composition. A new Wayland commit can replace an older queued image. The compositor releases the older buffer and lets any submitted transfer finish. The input timer revisits pending work even when a client stops drawing.

Each desktop event allows 500 ms of normal updates. The limit covers the desktop of the streaming guest. The stereo encoder and separate guests keep their own schedules. A launcher can set `CRANOS_VR_MIRROR_FPS` before `/mnt/session.sh` to choose a rate from 1 to 1000 or use 0 to disable pacing. Invalid values disable pacing.

The Xvfb test in `scripts/venus_test/x11_mirror_test.c` counts reads directly. The Wayland test in `scripts/venus_test/wl_commit_test.c` checks submission and buffer release order. Host import counters only count submitted frames. The bridge skips submission when the pixels match the previous frame.

CranOS validates each guest page and copies the rows into host memory. The NVIDIA copy engine converts the channels and sets alpha to 255 in a pair of bounded host buffers. The first transfer of each surface must match a CPU reference for every pixel. A busy or unavailable device uses the CPU path. A failed transfer disables the conversion until driver reinitialization. The guest receives no DMA address.

The `/vm/window` response reports `gpu_imports` and `cpu_imports`. The `import_us` field measures the last conversion in microseconds. The `--expect-import cpu` test option checks fallback on KVM. A hardware test can pass `expect_import="gpu"` to `check` to require a GPU conversion for each client.

The default Xvfb session allows Chrome to probe for a GPU. The optional [Linux render device](linux-render.md) supports texture clears. The [Venus checks](venus-guest.md) cover hardware graphics in Linux KVM. A physical CranOS run still needs to verify that path. The web test scrolls the Chromium page in both directions. It sends Ctrl+L and types `chrome://gpu`. The test saves the feature status page for inspection. The offline test scrolls a longer article. A working desktop copy engine only verifies the final display transfer.

The hardware test in `scripts/test_demo_button.py` requires a disposable desktop at 1920 by 1080 with no active guest. The test uses the `CRANOS_TOKEN` environment variable and accepts `--host`. The dock opens Demo with the desktop pixel renderer. The explicit GPU demo endpoint remains available for driver testing.

A guest yields to the desktop after polling an empty input queue. The host waits 16 ms before resuming an idle guest. It skips that delay during startup and for 250 ms after input. The normal execution budget still applies.

## Experimental Venus frame import

The disposable guest's `gpudirect` entry enables `CRANOS_WL_DIRECT=1`.
The compositor starts with the normal canvas. It can then present a
full-size root or a single opaque covering subsurface after the Vulkan
transfer fence completes. Two coherent transfer buffers keep the previous
frame available. A popup or a resize restores those pixels to the software
compositor. A rejected import disables the experiment for that session.

The optional `0xc4a0000d` call accepts a user virtual address in RBX.
RCX contains width and height in the high and low 32 bits. RDX selects
little-endian XRGB8888 (0) or XBGR8888 (1). Rows are tightly packed.
The host checks each guest translation and nested page table entry. All
bytes must belong to one active mapping of the calling Venus client in
service RAM. The call rejects BAR1 and pending revocations. The host
keeps the allocation pinned until the snapshot completes. A zero return
indicates publication. All ones requests the regular canvas fallback.

The `venus_imports` field in `/vm/window` counts successful direct imports.
These imports also count toward `cpu_imports`. The GPU transfers the image
into mapped memory. The host CPU still copies pixels into a private desktop
frame and converts the channels. A rising count proves use of the direct
path. It cannot establish GPU scanout.

Compare `gpuprobe` and `gpudirect` from the same staged image with
`scripts/capture_venus_input.py --stages`. Verify that the import count
advances during every sample on the direct path. Compare desktop pixels
and test a popup before accepting a timing improvement.
