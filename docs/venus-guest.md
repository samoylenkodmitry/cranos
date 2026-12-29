# Linux guest graphics comparison

`scripts/test_venus_guest.py` boots a disposable Linux VM under QEMU KVM. The VM loads
the kernel virtio_gpu driver and mounts the supplied desktop image read-only. The
test uses no network or saved application home. The guest runs the image's launch
and session scripts as usual. Under `--wayland`, `wl_headless` runs the native
pure-Vulkan Wayland compositor and `venus_gbm.so` (`GBM_BACKEND=venus`) while a
Wayland observer inspects its PPM canvas and injects packed CranOS input events.
Without `--wayland`, an X11 observer replaces the CranOS hypercall bridge.

This test measures the Linux application stack. CranOS boots its own GPU service
and implements its own device. A CranOS hardware run must verify the same workloads
before the roadmap can count them as working under CranOS.

The compositor retries Vulkan instance creation only when Venus returns
`VK_ERROR_INCOMPATIBLE_DRIVER` at startup. It waits 50 ms before the second
attempt and 200 ms before the last attempt. Each retry appears in the guest log.
Other errors stop startup immediately. The session requires a live display
server and its socket within 100 waits of 30 ms each. It exits with status 12
for Wayland or 10 for X11 if the check fails. The retry test injects errors.
The cause of the intermittent error after a service restart remains unverified.

## Setup

The test uses x86-64 Arch Linux with the LTS kernel and matching modules. The kernel
needs built-in virtio PCI, virtio block and ext4. The host needs KVM and render node
access. QEMU needs EGL headless support and a Venus-capable virglrenderer. The
test builds its initramfs with a static C toolchain, kmod, cpio and zstd.
The probes use the Vulkan loader and headers plus libX11 and libXtst.

The image builder needs the installed applications and their dependencies
(including `wayland-protocols`, `libxkbcommon`, `vulkan-headers`, and Mesa's
`/usr/include/gbm_backend_abi.h` for `wl_headless` and `venus_gbm.so`).
Use a fresh test directory. Set `VENUS` to the extracted Arch vulkan-virtio package
and `DXVK` to the DXVK 3.2.1 directory with x64 and x32 subdirectories.
Use the exact kernel release under /usr/lib/modules for `RELEASE`.

```bash
python3 scripts/linux_app/build.py --out ./venus-comparison \
  --venus "$VENUS" --venus-check --wine "$RELEASE" --dxvk "$DXVK"

guest=(python3 scripts/test_venus_guest.py ./venus-comparison/desktop.img
       --kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070')

# Native Wayland + pure Venus (zero Xwayland, zero VirGL; matches CranOS render=venus)
"${guest[@]}" --wayland --app venuscheck
"${guest[@]}" --wayland --app share
"${guest[@]}" --wayland --app chrome
"${guest[@]}" --wayland --app wine

# Optional Xwayland comparison
"${guest[@]}" --app venuscheck
"${guest[@]}" --app share
"${guest[@]}" --app chrome --virgl-xwayland
"${guest[@]}" --app wine --virgl-xwayland
```

The Wine test builds the textured quad with MinGW. A separate build machine can
supply the executable through `--quad`.

```bash
x86_64-w64-mingw32-gcc -O2 scripts/venus_test/quad.c -o quad.exe \
  -ld3d11 -ld3dcompiler -ldxguid
```

## GPU service frame transfer

The sharing test also runs the display worker from the GPU service image
build. A producer exports a linear B8G8R8A8 image and a sync file. The worker
imports both into its own Vulkan device and waits for the producer fence.
It copies the entire image into a new device-local allocation with
`vkCmdCopyImage`. A second fence holds both allocations through completion.
The worker exports the result as a new DMA-BUF with its own sync file.
It never maps the pixels. A separate consumer reads back the result for
verification. The same worker copies two different 1024 by 640 patterns
and then a 485 by 319 pattern with padded rows. The test rejects a returned
source descriptor and checks all 1,465,435 pixels.

The worker accepts a private Unix `SOCK_SEQPACKET` socket on standard input.
Each packet contains four native 32-bit unsigned integers. The fields are
version 1, width and height in pixels, then row pitch in bytes. The maximum
frame size is 4096 by 2160. Rows start at offset zero. Each row contains four
bytes per pixel plus optional padding to a multiple of four bytes. The pitch
limit is 65536 bytes. A DMA-BUF and a sync file accompany each packet in
that order via `SCM_RIGHTS`. The reply reports the target allocation's pitch.
The worker can change dimensions without recreating its Vulkan device.
The producer keeps the source
unchanged until completion. The launcher must discard a failed connection.
A worker belongs to one client. A peer close releases that worker's state.

The following commands run the same check on a Linux host. The worker
and test endpoints select the device matching `renderD128` across all Vulkan
drivers. A software driver may appear first in the list.

```bash
cc -O2 -Wall -Wextra -Werror scripts/gpu_service/cranos_display_worker.c -lvulkan -o display-worker
cc -O2 -Wall -Wextra -Werror scripts/venus_test/share.c -lvulkan -o share
python3 scripts/gpu_service/test_display_worker.py ./display-worker
./share host-display ./display-worker
./share host-display ./display-worker 17 &
first=$!
./share host-display ./display-worker 23
wait "$first"
```

### Reusable display targets

The launcher can start one worker per client with `--client GENERATION`.
The launcher supplies a nonzero 32-bit generation and a private socket.
Only the trusted consumer holds the peer socket. Each request starts with
the original frame header. The next two native 32-bit fields contain the
generation and a reserved zero. Two native 64-bit fields follow. The first
is a strictly increasing nonzero frame ID. The second names one earlier
frame that the consumer has finished reading. Zero requests a vacant slot.
The reply echoes these fields and reports the target pitch. Both directions
still carry the DMA-BUF and sync file. A worker without arguments accepts
only the original packet and allocates a fresh target for each frame.

The worker keeps at most two output images. The consumer releases a target
only after the final reader finishes and returns ownership to the external
queue family. The producer fence covers the source image only. The next
write acquires ownership of the released target. A resize replaces only
that target. A stale release, a full pool or a generation mismatch ends the
connection. A launcher must give a new client a fresh socket and process.
The generation check cannot authenticate an untrusted socket holder.

The sharing test starts two independent clients with different patterns.
Each reader defers access until the next output arrives. It checks every
pixel after the delay. The reader returns ownership before it acknowledges
the frame. Each client checks that the third frame uses the first target
again. It then repeats the check at 485 by 319. The test runs inside a
single Linux KVM guest. It covers the private worker protocol.

The worker has no display control API. It leaves the firmware display alone.
The normal service startup leaves the worker dormant. The KVM test runs the
three processes inside a disposable Linux guest. Only that test build accepts
the Mesa Venus driver reporting a render device number of 0:0. The packaged
worker requires the actual device number of renderD128. The desktop still
uses the CPU snapshot from #92.
The worker waits for completion before it replies. Its fence covers the
copy. The display reader must separately release the previous target.

### Guest page flips and display handback

The optional `--app share --wayland --test-flips` comparison also needs
libdrm development headers on the build host and libdrm in the image.
QEMU must support the VirtIO GPU blob creation, scanout and flush trace
events. The guest init starts a separate display owner on its sole
VirtIO GPU. The producer receives a socket. The display owner retains
the guest primary device descriptor. The test never opens a host KMS
device. The worker exports two alternating linear 1280 by 800 targets.

The display owner waits for a successful sync file before importing
each target. It requests an event for every page flip. It checks the
active framebuffer on the CRTC after the event. It then removes the
previous framebuffer and acknowledges that frame to the producer.
A missing event or an ambiguous result blocks reuse of both targets.
The test checks invalid strides, wrong fence types and stale serials.
The normal run submits six frames. A second producer closes its write
side after two frames. The owner restores the original framebuffer by
a final flip in both cases. The test also restores an initially disabled
output after removal of its temporary console.

The trace check requires a full `RESOURCE_FLUSH` for each
`SET_SCANOUT_BLOB`. It verifies two alternating resources per run
and the return to the same console. The test checks virtual output
ownership. It does not exercise a physical connector or verify the
pixels on a monitor.

### Live compositor output

The optional virtual output mirrors eligible Wayland frames. The kernel
build flag `CRANOS_FEATURES=venus-output` advertises one output to
service-backed Venus guests. The local render device stays headless.
The Linux image builder accepts `--venus-output` with `--venus`.
An ordinary build keeps both options off. Existing homes need no changes.

The launcher passes a guest primary descriptor to an unprivileged display
owner. The owner checks the VirtIO driver and the single connector. It
starts the session with a private socket. The session closes its copy of
the socket before it starts the clients. The compositor blits the imported
image to a dedicated linear target in the same Vulkan submission as the
existing desktop readback. It exports the target only after the local fence
signals. The owner checks the sync file and presents the target. The owner
restores the original framebuffer on disconnect. A previously inactive
output returns to the disabled state instead.

The compositor can mirror one opaque surface at the origin. A smaller
window gets the same background as the CPU canvas. Shared sessions can
retain an extra target for a static window across a focus switch. The
producer skips a new copy while it awaits the previous flip. The virtual
output can keep the last eligible image during a popup or a more complex
layout. The ordinary desktop still handles the complete composition.
This option adds a GPU copy and keeps the existing host snapshot.

The KVM comparison builds the same compositor and owner in a temporary
initramfs. It mounts the launch scripts over the read-only guest image.
The comparison samples five pixels directly from the GPU target after
scaling. Ordinary sessions omit the samples. The checks require matching
serials, complete flushes and console recovery. The Chrome test requires
the WebGPU result and the wheel transition. The Wine test checks all four
quad colours and the background. The shared image must contain the
`chrome,wine` group. The `--idle-output` option tests the initial modeset
and the final disable without a guest framebuffer console.

~~~sh
options=(--kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070' --wayland --test-output)
python3 scripts/test_venus_guest.py desktop.img "${options[@]}" --app chrome
python3 scripts/test_venus_guest.py desktop.img "${options[@]}" --app wine --idle-output
python3 scripts/test_venus_guest.py native.img "${options[@]}" --app shared-wine
~~~

## Copying a Venus image in its renderer

The bridge accepts a full origin-aligned `SET_SCANOUT_BLOB` for virtual
output zero. The guest selects a shareable HOST3D blob with one linear
BGRA8 or BGRX8 plane at offset zero. A zero resource ID removes the
binding. The producer must release the dedicated image to the external
queue family and publish its write fence before `RESOURCE_FLUSH`.
The bridge checks the damage rectangle. Each flush copies the whole image.

The bridge records the creation sequence of the current resource within
the guest grant. An unref removes the binding. A flush holds subsequent
state changes until the renderer replies. The client worker checks its
generation and the creation sequence stored on the live virgl resource.
The worker exports the DMA-BUF and obtains its reservation fence. The
common Vulkan transfer code waits for the producer and checks the fence
status. It copies the image into a private target and waits for completion.
The control channel carries no pixel data or file descriptors. The kernel
counts successful replies in `display_copies`. Each worker keeps two targets.
The default launcher keeps these targets private. The optional display
owner reads them through a private socket.

The default device still advertises zero scanouts. The optional live
output needs a test of the guest and service together under CranOS.
Physical handback to the firmware console remains unverified.

### GPU service display owner

The service reads the cached connectors and modes of the primary card
that shares the device of `renderD128`. The probe opens the card read-only.
It never requests a mode change or forces a connector rescan.
`GET /gpu/service/status` returns this startup snapshot in
`display_outputs`. A missing report gives `null`. An empty list with
`total: 0` means the card reported no connectors. Consumers can use the
same snapshot for display settings and for a VR mirror target.

```json
{"total":1,"items":[{"id":8,"type":14,"name":"eDP-1","connected":true,"crtc":7,"current":[1920,1080,60000,0],"mode_count":1,"modes":[[1920,1080,60000,1]]}]}
```

The list holds up to eight connectors and sixteen modes per connector.
`total` and `mode_count` include omitted entries. A mode contains width,
height, refresh in millihertz and flags. Bit 0 marks a preferred mode.
Bit 1 marks interlacing. Zero refresh means unknown. A connector can have
unknown connection state (`null`) or no current mode (`null`). The numeric
ID belongs to this card during this boot. The snapshot grants no control
over the display. A hotplug can make the snapshot stale.

The host requests the snapshot with a four-byte `DSP1` payload on its
initial HELLO. The daemon appends the fixed 2376-byte report from
`display_inventory.h` only to the matching solicited reply. Startup
notifications and legacy replies keep the original 16 bytes. An older
service ignores the request payload. A failed probe leaves rendering
available without an inventory.

A trusted service launch can use
`cranos_display_owner [--connector ID] CARD GENERATION PROGRAM [ARGS...]`.
The launcher selects the sole active controller automatically. Multiple
active controllers require an explicit connector ID. The launcher rejects
cloned routes. Each active controller needs its own return framebuffer.
The renderer output must match the selected dimensions. The launcher keeps
the primary descriptor and gives the GPU daemon a private socket. The daemon
passes that socket only to the selected client generation. The default
boot script leaves this launcher inactive. A firmware framebuffer alone
cannot supply the KMS return framebuffer.

The image builder accepts `--check-console` for a diagnostic boot. The
startup script matches the primary card to the device of `renderD128`.
It runs `cranos_display_owner --check-console CARD` before the daemon.
The service keeps `modeset=1 fbdev=0`. The check never enables a panel
or launches a renderer. The ordinary service starts even if the check fails.

The diagnostic also accepts `--connector ID` before `--check-console`.
The owner requires a free DRM master. The selected primary plane must show
an uncropped XRGB8888 framebuffer at native scale.
The check rejects a second active plane on that controller. The driver must accept the
current framebuffer on that plane with `DRM_MODE_ATOMIC_TEST_ONLY`.
The owner repeats these checks before it confirms restoration. The
owner checks every active controller before each frame and after recovery.
A sibling change stops presentation. The owner attempts to restore its
own target if the original connection still exists. It withholds the
receipt unless all original routes, modes, offsets and framebuffers match.

The physical test uses a separate service image. Record the serial result
at startup and check the normal desktop after guest cancellation. A
`return=unavailable` result leaves scanout blocked. A `return=test-only`
result gives the candidate dimensions. A live flip still needs a matching
renderer target and a separate test of firmware recovery after GPU reset.

The renderer sends a completed target and its fence as file descriptors.
The owner waits for a successful fence and verifies the live framebuffer
after each page flip. The reply identifies the submitted serial and the
previous target. The worker can then reuse the previous target. A timeout
or a mismatched reply ends that worker. The owner restores the console
when the worker disconnects. A separate pipe confirms restoration to
the supervisor even if the worker died. The terminal renderer drain
allows 350 ms for this receipt. A missing receipt fails the drain.

The owner imports the target directly. This path has no CPU frame copy.
The ordinary CranOS desktop still takes its own snapshot. The next
physical test needs a verified return framebuffer and a way to suspend
the desktop snapshot while a guest controls the output.

The following test uses a private Linux VM with an active `vkms` console.
The commands assume the virtual card is the VM's only card and the
caller has DRM master access. The producer uses two DRM buffers in place
of the renderer's two Vulkan targets. It checks six flips and restoration.
The final two invocations must reject the selected stream. The owner
must report `restored=1` in all four runs.

~~~sh
cd scripts/gpu_service
cc -Wall -Wextra -Werror -O2 cranos_display_owner.c $(pkg-config --cflags --libs libdrm) -o owner
cc -Wall -Wextra -Werror -O2 test_display_kms.c $(pkg-config --cflags --libs libdrm) -o producer
card=/dev/dri/card0
test "$(basename "$(readlink -f /sys/class/drm/card0/device)")" = vkms || exit 1
./owner --check-console "$card" || exit 1
./owner "$card" 77 ./producer "$card" normal
./owner "$card" 77 ./producer "$card" cancel
! ./owner "$card" 77 ./producer "$card" stale
! ./owner "$card" 77 ./producer "$card" size
~~~

A second test uses a fresh disposable Linux VM with no graphics card.
The kernel needs configfs support in vkms and an active framebuffer
console. The VM must have configfs mounted at `/sys/kernel/config`.
The following commands use the same owner and producer binaries.

~~~sh
modprobe vkms create_default_dev=0
bash test_dual_kms.sh
~~~

The script creates two virtual outputs with independent controllers.
It checks that automatic selection fails. Each explicit selection runs
the four cases above. The producer checks the other controller after
each flip. The script compares the original inventory after every run.
The VM owns the test device until shutdown. This test uses Linux KMS.
Physical console recovery under CranOS remains open.

### GPU service image

The image builder compiles virglrenderer 1.3.0 with the upstream
[queue fence fix](https://gitlab.freedesktop.org/virgl/virglrenderer/-/commit/9dd172116e7939ebb570b2b2f32633c968ca35e3).
The renderer waits locally on its private queue fences. A request for
exportable fences added about 10 ms to these waits on NVIDIA 620.73.04.
The patch removes that request. Guest applications retain fence export.
The build stages the matching library and render server together. The
server can include the queue implementation in its own executable.

The x86-64 Arch Linux build needs the target kernel headers and matching
NVIDIA modules with their userspace libraries. The renderer build uses
Meson, Ninja and GNU patch. The compiler needs pkg-config with libepoxy,
GBM, libdrm and Vulkan headers. The image builder uses e2fsprogs.

~~~sh
python3 scripts/gpu_service/build.py --kernel-release "$release" --out gpu-service.img
~~~

The builder fetches the [GitLab archive](https://gitlab.freedesktop.org/virgl/virglrenderer/-/archive/virglrenderer-1.3.0/virglrenderer-virglrenderer-1.3.0.tar.gz).
A network error triggers one attempt at the [Gentoo mirror](https://distfiles.gentoo.org/distfiles/bb/virglrenderer-virglrenderer-1.3.0.tar.bz2).
Both archives contain the same tar stream. The builder checks the archive
SHA-256 before extraction and the patched queue source SHA-256 before
compilation. A checksum mismatch stops the build. The `--virgl-archive PATH`
option accepts either pinned archive without a network request.
The `--system-virgl` option selects the installed distribution pair for
comparison. The builder leaves the host installation unchanged.

### Ready processes for the next contexts

The renderer runs each context in its own process. The first Vulkan
instance of a process takes about 160 ms on an RTX 2070 with the driver
620.73.04. A second instance in the same process takes 4 ms. The driver
does not support a `fork` after its setup, so no process can hand its
setup to a child.

A second [patch](../scripts/gpu_service/virgl-ready-instance.patch) lets
the render server start processes before the request for a context. Each
one makes an instance in a thread, keeps it and waits. A new context takes
such a process and answers at once. Only its own first instance waits for
the thread. A small program needs two: one for its window server and one for
itself. A large program needs [more](#several-contexts-at-one-start). After
them one process waits. It starts 250 ms after the last context, because two
setups at once take longer. A context without a ready process starts one as
before. A waiting process holds 22 MiB of the service memory and ends with
its program.

The first device of a process takes longer, see [below](#a-ready-device).
[This test](../scripts/gpu_service/test_ready_instance.py) checks the
order and the end of the processes with any Vulkan driver.

### A ready worker

A worker that starts with its program makes its processes too late. The
first context comes about 70 ms after the click, and the instance needs more
time. So the service keeps one worker without a program. Its renderer and its
six processes are ready before the click. The next program takes this
worker, also when it is the first start of a container.

Measured under Linux on an RTX 2070, the time from the request for a worker
to an instance:

| | Worker and context | Instance |
| --- | --- | --- |
| The worker starts with the program | 4 ms | 218 to 266 ms |
| Ready worker | 1 ms | 6 ms |

The program sends its first command without a pause here. In a guest the
window server and the program need some time before it, so a start gains
less.

The first ready worker starts together with the service. This also brings
the files of the driver from the disk to the memory. The next one starts
half a second after a program took the last one. Each new context of a
starting program moves this time, because two setups at once take longer.
The end of a program does not move it: a person often closes one program and
opens another one. A program that comes earlier starts its own worker as
before. The waiting worker holds 125 MiB of the service memory and 3 MiB of
the card memory. It uses no processor time. It ends when the service gives
the card back. A ready worker without its render server gives no answer to a
program, and the service starts a new worker for it.

A worker cannot change its user later. So the ready worker takes the user of
an empty folder for compiled shaders from the start. At the start of a
program the service moves the files of the container to this folder: the old
user reads them, and the ready worker writes them. The old folder gets empty
and serves another ready worker. A temporary start also uses the folder. The
service removes the files after its end.

The driver reads the files at the first instance after it learned the
folder. The first instance of a ready worker comes before the files. So the
renderer hides the folder from this instance and names it before the
instance of the program (`VIRGL_RENDER_CACHE_HOME`).
[This test](../scripts/gpu_service/test_ready_worker.py) checks the users,
the files and the end of the ready worker with any Vulkan driver.

### A ready device

A device takes the driver 70 to 190 ms. The time depends on its queues. A
second device in the same process takes as long as the first one. A device
belongs to its instance and to its features, so no other program can use
it. But a program asks for the same device at each start.

A third [patch](../scripts/gpu_service/virgl-ready-device.patch) uses this.
The renderer keeps the parameters of the first device of each context in
the folder of the container. At the next start the waiting process of this
context makes the instance and the device at once, while the program still
loads. The program gets both when it asks for exactly the same. Else it
gets new ones, and the renderer ends the device that nobody took.

The renderer compares the encoded parameters byte by byte. A text fills a
multiple of four bytes there. The guest does not set the unused bytes, so
they differ at every start. The renderer sets them to zero in its copy
before it compares or stores it. Without this step a program with such a
name never got its ready device. The renderer removes the file before it
makes the device. The program writes it again with its own device. So a
program that makes no device leaves no file, and a driver that ends at a
parameter does not end at the next start too. A temporary start finds no
file from an earlier temporary start. It can find the one of a
[clean start](#a-clean-start). The first start after a power-on finds the file
with the compiled shaders.

A ready device holds 8 MiB of the card memory until the program takes it.
The log of the service names the time that the driver needed and how long
the device waited.
[This test](../scripts/gpu_service/test_ready_device.py) checks the use, a
change of the parameters and damaged files with any Vulkan driver.

### Several contexts at one start

A large program opens the card in several processes. One test program opens
it six times at one start: its window server, two short checks and three
connections of its graphics process. Each context makes its own instance and
its own device. With two ready processes the other contexts wait.

A fourth [patch](../scripts/gpu_service/virgl-ready-contexts.patch) prepares
up to eight contexts of a start. A ready worker has six processes, because
it does not know its program yet. A worker that starts with its program has
as many as the last start of the container needed, at least two and at most
six.

The driver makes one device after the other. One device takes 85 to 95 ms,
and four at once take 330 to 370 ms each. So the processes work in the order
of the contexts: each one waits until the process before it is ready. A
request ends this wait, so the program goes first.

Measured under Linux on an RTX 2070 with two processors, the sum of the waits
for six instances and six devices in the later starts:

| | Two ready processes | Six in order |
| --- | --- | --- |
| Ready worker | 766 to 846 ms | 14 to 19 ms |
| The worker starts with the program | 956 to 1,118 ms | 537 to 649 ms |

The first start of a container has no parameters. It waits 583 to 615 ms
with a ready worker in place of 1,050 to 1,100 ms.

The start of a program ends when no context came for five seconds. Then the
unused processes end, except one. A device that nobody took ends after ten
seconds. A context after the start depends on what a person does, so the
next start does not prepare it.
[This test](../scripts/gpu_service/test_ready_contexts.py) checks the use of
each process, the end of the unused ones and the end of a process before its
turn with any Vulkan driver.

### The end of a device

The driver takes 26 to 30 ms to end a device, and 22 to 34 ms to end the last
instance of a process. The driver of the guest waits for both when a program
ends its instance. The large program checks the card in two short processes
at its start, so it waits twice.

A fifth [patch](../scripts/gpu_service/virgl-end-thread.patch) gives this
work to a thread of the renderer. The thread ends the device first and the
instance after it, and the program goes on at once. The next instance or
device of the same context waits for the thread, because it can need the
memory. A short check with a ready device takes 15 to 16 ms in place of 41 to
44 ms, measured under Linux on an RTX 2070.
[This test](../scripts/gpu_service/test_end_thread.py) puts a slow driver
before the real one and checks the time and the order of the calls.

### Compiled shaders

The driver compiles the shaders of a program at its start. It can keep the
result in files, but a worker had no place for them. So each start compiled
the same shaders again. Now each container has a folder in the memory of the
service ([shader_store.h](../scripts/gpu_service/shader_store.h)). The next
start of the container reads the files of the last one. The caches in the
home of a program do not replace them.

Measured under Linux on an RTX 2070, through the same renderer: a GTK 4
program with the Vulkan renderer needs 1.68 s for a picture without the files
and 0.49 s with them. A browser engine needs 1.63 s and 1.19 s for one page.
The files of each one have less than 420 KiB, and a later start changes none
of them.

The kernel names a container by a number when it opens a worker. A temporary
start and a program that keeps no memory have no number, so they leave
nothing. They begin with the files of a [clean start](#a-clean-start). Each
folder has a user of its own, and the worker of the container
gets this user. No other worker can list, read or change the files. A second
worker of the same container at the same time gets no files and leaves none.

The folders use at most a tenth of the service memory. The service empties
the folder with the longest wait when less than a quarter of this place is
free, or when the 33rd container needs one.

The files also stay over a power-off
([container_shaders.rs](../crates/cranos-runtime/src/container_shaders.rs)).
The kernel asks for them after the end of the last worker of a container.
Then no driver writes, so no file is half complete. A process with the user
of the folder reads them. The kernel stores the files of all containers as
one record beside the started systems, with the same encryption. After the
next power-on the kernel sends the files before the first worker of the
container starts, and this worker writes them into its empty folder. The
kernel never looks into the files.

One container stores at most 32 MiB and all containers at most 64 MiB. The
container with the longest wait goes first. A restart waits up to three
seconds for the files of the programs that end last. The record loses a
container when its entry goes from the list of containers, or when the
person switches "Keep programs after a close" off for it. It loses all
containers when the person deletes all saved memory.

[This test](../scripts/gpu_service/test_shader_store.py) checks the use, the
limits and the users with any Vulkan driver.

### A clean start

A temporary start, a new container and a program that keeps no memory have no
files of their own. With an empty folder a large test program needs 1,514 ms
for its first picture. With the compiled shaders and the
[device](#a-ready-device) of an earlier start it needs 1,010 ms. This is the
median of six starts under Linux on an RTX 2070.

The files of another container are no help here, because a container never
gets something of another one. So CranOS makes the files itself. It starts
the program once in a quiet moment, like a
[prepared program](architecture.md#how-cranos-prepares-a-program). This start
has an empty home, no folder of the person, no window, no sound and no
network. After its first complete picture the program ends, and CranOS keeps
only the files of the driver. One set belongs to one program and one version
of its image. An update of the image makes the next clean start and removes
the old set. A clean start that ends early leaves nothing.

Each start gets this set. A container keeps only what the driver adds. For a
start without a number the kernel gives the files with the number 0. The
service puts them into the folder of this start and empties the folder after
its end. An older service refuses these files, and the start goes on without
them.

CranOS makes a clean start for a program that a person used or that starts
Temporary by default. It makes none while the graphics service is off or has
less than two free places. The set goes away with the entry of the program
and with all saved memory.
[This test](../scripts/test_clean_start_boot.py) checks the files, an early
end, the home and a power-off in an emulator.

### The files of several programs

A shared container gets the sets of all its programs at its start, because
another program can join at any time. The set of the program that starts
first comes first, and the container gets the device of this set.

The sets need names of their own. The NVIDIA driver locks one pair of files
for each process, and it reads only this pair. The next process takes the
next number. So a program that joined did not find its shaders in the pair
of the first program. A program that started again in a running container
compiled its shaders again too.

The driver also reads a list of pairs. It neither locks nor changes them. The
service names the pairs in two variables before the driver starts
([shader_files.h](../scripts/gpu_service/shader_files.h)):

* `__GL_SHADER_DISK_CACHE_APP_NAME` is `container`. The driver writes its
  pairs with this name and a number.
* `__GL_SHADER_DISK_CACHE_READ_ONLY_APP_NAME` has `clean0` to `clean15` for
  the sets of clean starts and `container0` to `container7` for the pairs of
  this container.

NVIDIA does not document the second variable. A driver without it compiles
the shaders as before. Other drivers find all files by their contents.

The service writes the sets again at each start, because the programs of the
container can change. It never gives them back to the kernel. So a set has
nothing of a container, and a container gets nothing of another one.

Measured under Linux on an RTX 2070, through one renderer with a running
browser engine. Each number is the median of three starts:

| | GTK 4 program joins | Second browser joins |
| --- | --- | --- |
| One pair for each process | 1,567 ms | 1,317 ms |
| The pairs of this container in the list | 1,567 ms | 866 ms |
| The sets of both programs in the list | 415 ms | 916 ms |

[The test of the service](../scripts/gpu_service/test_shader_store.py) checks
the names, the order and the limits of the sets with any Vulkan driver.

### Users in the service

The service runs one worker for each program. A program sends commands and
shader code to its worker, so a fault in the renderer or in the driver can
give a program control of this worker. Each worker has its own user without
rights ([worker_user.h](../scripts/gpu_service/worker_user.h)). It cannot
read, trace or stop another worker or the service. The processes that a
worker starts get the same user. Each session of the video encoder has a
user too. The service itself stays root, because it reads the page numbers
of shared memory. If the change of the user fails, the program does not get
the card.

The NVIDIA driver refuses a high or realtime queue priority
(`VK_KHR_global_priority`) to a user without rights. A program in a
container gets the low and the medium priority, as on a Linux desktop.

### Renderer integration tests

The image test builds the service with its pinned renderer. It checks
the staged files and runs the worker tests with those binaries on Linux.
It also accepts `--virgl-archive PATH`.

~~~sh
python3 scripts/gpu_service/test_virgl_image.py
~~~

The following Linux tests require a Vulkan render device with DMA-BUF
support and a Venus build of virglrenderer.

~~~sh
python3 scripts/gpu_service/test_gpu_service.py
python3 scripts/gpu_service/test_venus_display.py
~~~

The first test exercises the supervisor with live clients. The second
test imports producer images into two isolated virgl renderers. It cancels
one group while both hold a target. It verifies every pixel from the
survivor and a new renderer after cancellation. The test uses the same
resource export and transfer code as the service. The runtime bridge
test supplies simulated service replies. A CranOS test must still verify
the full path from a guest allocation through a physical display flip.

## Checks and limits

* The default check requires DRI3 on the live X server and Zink over Venus on
  the requested adapter. A working GLX context alone cannot prove presentation.
* The sharing test starts separate producer and consumer processes for each
  Linux memory handle type. Each pair exchanges an image and a SYNC_FD fence via
  SCM_RIGHTS. The receiver verifies all 4096 pixels after the fence wait. The
  tested device accepts a linear DRM format modifier with a 256-byte row pitch.
  Optimal tiling returned VK_ERROR_FORMAT_NOT_SUPPORTED for both handles.
  The test reports semaphore capabilities for both SYNC_FD and OPAQUE_FD.
  The image transfer exercises fence synchronization. Memory and semaphore
  file descriptors have independent capabilities.
* The Chrome 158 check uses the English GPU report download button. It checks
  the ANGLE renderer and requires hardware compositing, rasterization, WebGL
  and WebGPU. A page verifies WebGL 2 readback. It requests a core WebGPU
  adapter first and tries compatibility mode if the browser returns no adapter.
  The probe requires a hardware adapter and compares all 65,536 matrix entries
  against the CPU result. The observer checks the green canvas on the active
  display. The test checks the sandbox page and injects wheel events through
  the compositor input queue or XTest.
  The page fixture checks a vertical edge across 240 rows before the scroll.
  The original 1120-pixel window skewed text despite correct solid colors.
  The Venus launcher uses a 1024 by 640 window and the bundled Vulkan loader.
  The launcher keeps Chrome's GPU blocklist and renderer sandbox settings.
  The physical #94 test reported `Sandboxed: false` for Chrome's GPU process.
  The renderer checks below cover separate processes.
* The Wine check uses a windowed DXGI swapchain. It presents a D3D11 textured
  quad five times and requires an exact pixel match for all 76,800 pixels.
  This check covers the graphics path before Steam or a VR runtime starts.

The optional `--virgl-xwayland` wrapper selects VirGL for the X server only.
Applications still use the Venus Vulkan driver. QEMU offers this additional
capability. The CranOS service exposes only Venus (`VIRGL_RENDERER_NO_VIRGL`).
Without `--wayland` or `--virgl-xwayland`, the tested Zink X server rejects
DRI3 `PixmapFromBuffers` with `BadAlloc`, and Wine reports
`VK_ERROR_INITIALIZATION_FAILED` at presentation. The default X11 comparison
keeps that failure visible. Under `--wayland` (and on CranOS `render=venus`,
which sets `CRANOS_WAYLAND=1`), `wl_headless` dynamically queries Vulkan DRM
format modifiers (`vkGetPhysicalDeviceFormatProperties2`), imports and detiles
client `dmabuf`s directly via Vulkan, and `venus_gbm.so` (`GBM_BACKEND=venus`)
allocates Venus Vulkan `DMA_BUF` images for Ozone/Wayland Chrome without
Xwayland or VirGL.

A program with the mark `apps/<program>.x11` uses X11 also in an image with Venus. The X server of a guest has
no DRI3, so it cannot take a picture from the card. CranOS starts these programs with `MESA_VK_WSI_DEBUG=sw`.
Mesa then draws with the card and copies each picture into shared memory. The GLX library of Mesa refuses the card
on a server without DRI3, so an OpenGL program found no picture format. CranOS sets `LIBGL_KOPPER_DRI2=1` against
this. A program can set another value for both.
`scripts/test_x11_card_boot.py` checks a Vulkan program and an OpenGL program.

A program also maps memory of the card into its own memory. The graphics service names the memory type. Linux
maps cached memory outside of its RAM only when the register `IA32_MTRR_DEF_TYPE` allows it. CranOS answers "on,
cached" for this register. With the answer 0 the program got uncached memory with 155 MB/s for reads in the
emulator, and cached memory gave 14 GB/s. `scripts/test_kept_card_boot.py` checks the time of these reads.

## Shared guest

The shared test needs XCalc and the [Xfwm4 dependencies](linux-window.md#running-applications-together). The image builder installs the same individual entries alongside the group.

```bash
python3 scripts/linux_app/build.py --out ./mixed-comparison \
  --venus "$VENUS" --calculator --share chrome,calc
mixed=(python3 scripts/test_venus_guest.py ./mixed-comparison/desktop.img
       --kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070'
       --wayland --app shared)
"${mixed[@]}" --close-first chrome
"${mixed[@]}" --close-first calc
```

Chrome runs on Wayland with the Venus Vulkan driver. XCalc uses an Xwayland shared memory window. The X11 driver cannot present the Chrome swapchain on the tested Venus device. Both windows can open with a white browser page in that configuration.

The observer repeats the Chrome GPU checks. It sends Left Alt+Tab to reach XCalc and checks the change in displayed digits after keyboard input. A second switch must restore the scrolled page. One run closes Chrome and verifies a second digit in XCalc. The other closes XCalc and sends a packed wheel event to Chrome without a pointer move. Both tests use fresh homes.

## Two native GPU clients

The comparison uses 1344 MiB for an individual app. It uses 2048 MiB for each group. These limits match the default catalog entries without Steam. The test keeps the Windows swapchain open until the observer finishes the Chrome checks.

```bash
python3 scripts/linux_app/build.py --out ./native-comparison \
  --venus "$VENUS" --wine "$RELEASE" --dxvk "$DXVK" --share chrome,wine
python3 scripts/test_venus_guest.py ./native-comparison/desktop.img \
  --kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070' \
  --wayland --app shared-wine
```

The `--quad` option accepts a build of the current Windows test. Older executables exit before the second pixel check. The observer checks that no X11 socket exists. It verifies the Direct3D texture before and after the Chrome test. The Windows program then closes its window. Chrome must receive a packed wheel event on the restored surface. The verifier checks the GPU name in both application logs.


## Core WebGPU on Venus

The stock image selects the OpenGL ES compatibility adapter. The optional
64-bit guest driver supports binary OPAQUE_FD semaphores through the Linux
DRM sync object provider. A temporary import restores the permanent payload
after its wait. Export preserves the referenced object across subsequent
signals. Simulated synchronization and timeline semaphores omit this capability.
The patch also forwards Vulkan optimal image queries for opaque handles to
the renderer. A dma-buf scanout still needs an explicit modifier.

The Wayland compositor opens the display socket at once. A thread makes the
Vulkan device in the same time, because the first instance and the first
device of a process take 200 ms and more on a graphics card. A program
connects, loads its parts and shows a picture from ordinary memory in this
time. A request for the formats of the card waits for the device. The
compositor ends with status 1 if the card fails.
[This test](../scripts/test_card_start.py) uses a driver that answers late.

The thread also checks import and export of binary OPAQUE_FD semaphores and
optimal BGRA8 images with the usage flags from the `share optimal` test. The
file `venus-opaque-fd` in the runtime folder says yes. Its absence says no
after the file `venus-opaque-fd.later` is gone. The session gives the answer
to a start script that reads `CRANOS_VENUS_OPAQUE_FD`. Only such a script
waits for it.

Chrome uses the OpenGL ES compatibility adapter over ANGLE and Venus
when either capability is missing. An Intel UHD 730 KVM comparison
reproduced a blank canvas despite a successful core WebGPU matrix readback.
The compatibility path passed the visible canvas and scroll checks.
The `--require-core` test still rejects compatibility mode.

Chrome selects GL compositing with Vulkan WebGPU interop when the patched
driver and both capabilities are present. Chrome 158 needs the explicit
`ForceEnableWebGpuInterop` feature on Venus. It opts into this specific
interop path despite Chrome's automatic restriction on the virtual adapter.
The launcher leaves the other GPU blocklist checks intact. Forcing Vulkan
compositing instead failed the visible canvas check. The installed X11 path
keeps the compatibility adapter.

The builder uses a fresh temporary tree. It needs Meson, Ninja, Git,
curl, patch and Mesa's Vulkan, DRM, X11 and Wayland build dependencies.
It checks the Mesa 26.3.1 archive digest and the Venus protocol revision.
The optional second argument supplies a local archive.

```bash
bash scripts/linux_app/build_venus.sh "$PWD/venus-core.so"
# Add --venus-core-driver "$PWD/venus-core.so" to the build.py command above.
# Or stage a new test copy of a trusted existing image with matching libraries.
python3 scripts/venus_test/stage_scroll.py desktop.img core.img --venus-core-driver "$PWD/venus-core.so"
compare=(python3 scripts/test_venus_guest.py core.img --kernel /boot/vmlinuz-linux-lts
         --release "$RELEASE" --gpu 'RTX 2070' --wayland)
"${compare[@]}" --app share --require-opaque
"${compare[@]}" --app share --test-flips
"${compare[@]}" --staged --app chrome --require-core
"${compare[@]}" --staged --app busy
```

The animated test resizes the guest to 896 by 645 after the first WebGPU
frame. The observer waits for cyan at the new size and then checks 120
distinct frame dumps for the same color before testing the four key presses.
A Linux KVM run with the old launcher first showed black at sample 24.
The previous 16 samples missed that failure.
Input timing probes keep their original size and event order.

The Chrome launcher requests double buffering with Venus on Wayland.
A rotating third buffer sometimes read back as black at the smaller size
even when the optional display mirror was off. The default 1024 by 640
test missed the fault. The launcher change avoids that buffer. The cause
of the empty image remains open. Older images keep their installed launcher
when staged without a driver update. A new Chrome image built with
`scripts/linux_app/build.py` includes the new launcher. The saved home
volume remains separate.

The independent sharing probe exports two binary semaphores before their first
signal. The receiver tests temporary import, invalid descriptor rejection
and reuse over six cycles. The optimal image test checks every pixel after
transfer between processes. Run the same probes on the original image for
a negative control. The stock driver lacks opaque semaphore handles.

## GPU work during scrolling

The optional guest probe counts command buffers accepted by a Venus Vulkan
queue. The test uses a temporary profile. The Chrome launcher retains its
sandbox and GPU blocklist. These commands use the comparison setup above.

```bash
"${guest[@]}" --wayland --app chrome --queue-counts
"${guest[@]}" --wayland --app wine --queue-counts
"${guest[@]}" --wayland --app chrome --require-core
```

The [WebGPU feature check](https://developer.chrome.com/blog/new-in-webgpu-139)
requires a core request and `core-features-and-limits` on both the adapter and
the device. The last command fails when only compatibility mode works. A
positive GPU report or matrix output alone cannot pass it.

The stock Linux KVM comparison on the RTX 2070 produced a compatibility device.
The sharing test reported SYNC_FD semaphore import and export. It reported
neither for OPAQUE_FD. The same guest transferred an OPAQUE_FD image with a
SYNC_FD fence. These results distinguish two different uses of file descriptors.
[Chromium checks external texture support](https://chromium.googlesource.com/chromium/src/+/HEAD/gpu/config/gpu_info_collector.cc).
[Dawn checks external image support](https://github.com/google/dawn/blob/main/src/dawn/native/vulkan/PhysicalDeviceVk.cpp)
and [checks opaque semaphore import and export on desktop Linux](https://github.com/google/dawn/blob/main/src/dawn/native/vulkan/external_semaphore/SemaphoreServiceImplementationFD.cpp).
The capability result alone cannot identify every reason for adapter rejection
in a particular Chrome build.

The explicit test layer observes the original Vulkan submission calls and
both versions of Submit2. The observer reads the application log separately
from compositor output. The layer skips empty submissions and driver errors.
It limits each process to 16,384 records. The Chrome test compares a static
page with eight wheel events over equal nominal intervals of 1.24 seconds.
It requires a rise in command buffer count and a visible orange to blue change.
Wine uses the same layer for the DXVK quad and checks the displayed pixels.
The counts describe submissions accepted by the driver. They cannot measure
physical instruction counts or the time to fence completion.

## CranOS scroll test

The staging tool rebuilds the compositor on Linux. It needs the Wayland scanner
and protocol files, the Vulkan and xkbcommon development files, and e2fsprogs.
The source must be a trusted Chrome Venus image. The tool writes only to a new file. Use
a disposable installation with one guest and no saved home or network grant.

```bash
python3 scripts/venus_test/stage_scroll.py desktop.img scrolltest.img
python3 scripts/test_venus_guest.py scrolltest.img --staged --app chrome --wayland \
  --kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070'
```

The second command tests the exact copy under KVM. The installed test opens
the matrix and scroll pages as tabs. It selects them with Ctrl+1 and Ctrl+2.
The browser keeps its original GPU and sandbox settings. Only the Chrome
launcher enables the layer in the installed test. The observer reads the
ANGLE Venus renderer from the WebGL context on the matrix page. It requires
a live renderer and checks each renderer for a nested PID namespace, a seccomp
filter and the no-new-privileges flag in Linux procfs. The standard KVM
comparison checks the Chrome sandbox page and downloads the Chrome GPU
report. The installed test avoids both address bar completion and the download
popup while measuring input.

Install the copy at `/cranos/scrolltest.img` on the test volume. Save the
original catalog and use this entry in the temporary `LINUX.CFG` file.

```text
scrolltest chrometest+render=venus Chrome scroll test
```

Start the capture on the test controller before opening the entry in CranOS.
Use a new capture directory. The screenshots contain the whole desktop.

```bash
python3 scripts/capture_venus_scroll.py "$CRANOS_HOST" ./scroll-results
```

The guest observer supplies wheel events through the Wayland input queue.
The result page displays the guest counts for 15 seconds. The controller
records the desktop framebuffer copies in `copies.json` from the first
stationary orange sample through one second after the blue sample. The
desktop counters cover that wider interval and all windows. The CPU and GPU
import counts cover only the guest surface. The capture rejects a changed
guest or a counter reset. Restore the original catalog after the test.

The compositor checks the implicit dma-buf fence without blocking. The
Wayland event loop watches a busy buffer for the original timeout plus two
seconds. The trace marks a late buffer even if it becomes ready during that
grace period. Each surface can queue one unsubmitted buffer. A newer buffer
replaces that pending buffer. Ready surfaces share one Vulkan transfer in
arrival order.

The event loop checks the transfer fence on a one millisecond timer. Input
continues during both waits. A timeout discards the frame. The compositor
then checks the fence every 16 milliseconds until it can reuse the staging
allocation. It holds the imported image through completion even if the
client closes its window. An unmap or a newer shared-memory image cancels
presentation of the old transfer. A device error stops the compositor.

The guest measures the first successful Vulkan submission after the first
wheel event. It samples the client log before it waits for a late frame.
The compositor records the implicit dma-buf wait and the Vulkan readback
from queue submission through fence completion. The submit interval measures
the compositor's call to `vkQueueSubmit`. The fence interval ends when the
compositor observes completion. It includes scheduling delay. The two maxima
can come from different frames. Canvas time includes the
PPM snapshot and any CranOS display call. Each row shows the maximum
duration across the run and the maximum for phases started during the
wheel interval. All guest timestamps use the guest monotonic clock.
An incomplete trace or a failed wheel phase fails the test. A late blue
frame produces a separate diagnostic page. The controller saves that page
as `late.bmp` and reports failure.

The staged wheel test requires 64 valid timestamp bits and calibrated
Vulkan timestamps for the device and guest monotonic clock. Only that test
adds the query pool. The transfer records the GPU interval between the
top and bottom of its command buffer. The observer pairs the longest wheel
fence with its own GPU interval. Post time starts at the later of submit
return and the GPU end marker. It ends at the first successful fence check.
The reported error uses the calibration deviation. Post time includes fence
propagation and polling. Timer lateness counts only the interval after
both the last timer deadline and the latest possible GPU end, up to the
start of that poll. Earlier polls and time inside the driver do not count
toward this lower bound. The GPU end marker precedes the fence signal.

The `FENCE_POLLS` line describes that same transfer. First measures time
from submit return to the first GPU marker. The observer clips overlap
with submission to zero. Call measures total time inside fence checks.
Final measures the last check alone. Timer measures accumulated lateness
across all checks after submission. Negative gives a lower bound on how
long a check still returned `VK_NOT_READY` after the GPU end marker. It
uses the start of the last unsuccessful call and subtracts calibration
uncertainty. These intervals overlap. A negative result after the marker
can include GPU work outside the measured commands or delayed signal
delivery. The trace alone cannot separate those causes.

The CranOS service port checks for due fence polls on the dedicated CPU
before it reads the next request. This path can make progress during a
long desktop pass. The desktop and the service share one outstanding poll
and one millisecond retry spacing per client. The negotiated client flags
control the first poll. The `service_fence_polls` counter records polls issued by the
service CPU. It does not count replies or measure elapsed time.

The optional `--trace-fences` switch on the staged Chrome KVM run requires
QEMU with timestamped VirtIO GPU log events. The test pairs submit requests
with replies by fence ID. It reports the request count and latency range
for the compositor context across the entire run. It rejects missing
replies. The virtual device response interval includes renderer work.
The guest wheel sample covers only the longest fence during scrolling.
The two statistics cover different intervals. The temporary directory
holds the raw trace until the test exits.

## Renderer fence notifications

The host requests `FENCE_READY` during `CLIENT_OPEN`. The supervisor
confirms support in the open reply. Older peers continue to use explicit
polls. Each participating worker enables virglrenderer thread sync and
watches its own context descriptors alongside its command socket. The
renderer owns the descriptors. The worker removes each watch before
context destruction.

A readable descriptor triggers a context poll in the worker. The worker
writes complete batches to its own nonblocking pipe. The supervisor
derives the generation from that pipe and forwards at most one batch
per client before handling a ready host request. The bridge accepts
notifications on sequence zero for a live negotiated generation. A
notification never acknowledges a pending poll. The fence ledger
suppresses duplicate completions. The kernel counts accepted batches
in `fence_notifications`.

A worker that accepts both `FENCE_READY` (2) and `EVENT_FIRST` (8) gets
one interval for notification. The first scheduled check starts the
one millisecond timer. Later submissions cannot extend the wait. The
next check after expiry sends a poll if any fences still need retirement.
Older peers keep the immediate first poll. The timer provides a fallback
for missing descriptors and lost notifications. Scheduling can delay a check.
A full pipe leaves the batch in the worker for a subsequent poll.
The host test exercises the packaged service on Linux with two live
Venus contexts.

~~~sh
python3 scripts/gpu_service/test_fence_wakeup.py ./cranos_gpu_service
~~~

The test measures first delivery of ring zero CPU fences. It keeps the
same initial poll in both modes and drains its reply even if an event
arrives first. The test also pauses a sibling worker for one delivery
and disables renderer threading in a separate run. GPU queue latency
needs a physical run with the matching service image and EFI.

## Fenced command transport and latency

The client and worker negotiate `SUBMIT_FENCED` (4) independently
during `CLIENT_OPEN`. Opcode 28 carries the 24-byte `CREATE_FENCE`
payload followed by a nonempty array of command words. The worker
submits the commands before it creates the fence. A rejection fails the
descriptor. A successful reply can include completed fences. The guest
receives success only after retirement. Empty submissions still use
`CREATE_FENCE` alone. Older peers and commands too large for the combined
frame use the ordered `SUBMIT_CMD` and `CREATE_FENCE` sequence.

The GPU status field `fence_clients` reports counters per live generation.
The counts `fused`, `split` and `empty` separate submission types. The
`polls` field includes both CPUs. The `notifications` field counts batches.
Two samples of the same generation give interval means. Divide the change
in each time sum by the change in the matching count. Skip a zero count.

| Time sum | Count | Interval in host nanoseconds |
| --- | --- | --- |
| `ack_ns` | `acks` | Bridge dispatch to successful fence reply, including any split submission |
| `retire_ns` | `retired` | Bridge dispatch to observed retirement |
| `dequeue_ns` | `dequeued` | Observed retirement to kernel removal of the ready response |

The first two intervals overlap. The fields `max_retire_ns` and
`max_dequeue_ns` cover the whole generation. The last observation
precedes the VirtIO reply. These counters omit guest thread wakeup
and do not measure GPU execution time.

The Linux socket test compares all four combinations of command fusion
and first-poll timing. The optional baseline supplies the old service
for the split, immediate-poll case. Each sample submits a Venus version
query and a ring-zero CPU fence.

~~~sh
python3 scripts/gpu_service/test_fenced_submit.py ./cranos_gpu_service --baseline ./old-daemon --count 1500
~~~

The Vulkan test compares a native device with a disposable Linux KVM
Venus guest. Both runs use empty queue submissions. The test alternates
fence and timeline waits for 20 warmup pairs and 200 measured pairs.
A separate thread then waits for each of 200 signals. The submitter
sleeps for 500 microseconds before each signal. The `early` count records
how often the waiter started first. The `timeouts` count records the
first 10 ms wait expiring. A bounded retry checks eventual completion.
The reported wake times exclude the deliberate delay.

~~~sh
cc -O2 -Wall -Wextra -Werror -pthread scripts/venus_test/share.c -lvulkan -o share
./share host-timeline
python3 scripts/test_venus_guest.py "$image" --kernel "$kernel" --release "$release" --gpu "$gpu" --wayland --app timeline
~~~

Neither Linux comparison exercises the CranOS scheduler. A shared GPU
test on CranOS needs the matching EFI and GPU service image.

## Concurrent guest input

Use a disposable catalog with the same staged image and no home or network.
A second launch of the busy entry creates an independent temporary guest.

```text
core chrometest+render=venus WebGPU scroll
core gpubusy+render=venus WebGPU input
```

Open WebGPU input. Wait for the cyan canvas with the moving band. Run the
first command. Open Apps and start another WebGPU input session. Keep the
second session focused for the second command.

```bash
python3 scripts/capture_venus_input.py "$CRANOS_HOST" ./single --guests 1
python3 scripts/capture_venus_input.py "$CRANOS_HOST" ./pair --guests 2
```

The controller sends 20 X keys through CranOS. Each key alternates the
rendered colour between cyan and magenta. The output directory contains full
desktop captures at quarter scale and per-key results. The kernel reports
time from input queueing to the first desktop presentation after consumption.
An animated frame may precede the app's response. The separate colour
measurement bounds the response from above. It includes the HTTP request
and screenshot transfer. The controller rejects competing input, a focus
change or a background guest with no frame progress across two consecutive
samples. Close the temporary guests and restore the original catalog.

### Timing the response frame

The two diagnostic launchers use the same staged image and GPU workload.
The reference forces scalar buffer reads. The automatic path uses SSE4.1
streaming loads for complete aligned cache lines on supported x86 CPUs.
Both paths apply the same alpha and channel conversions. The scalar code
handles the tail and unaligned input. The Vulkan fence and invalidation
rules apply to both paths.

The Linux KVM comparison checks four real key transitions in each mode.
The guest prints one set of stage times per response through the console.

```bash
for mode in scalar auto; do
  python3 scripts/test_venus_guest.py core.img --kernel /boot/vmlinuz-linux-lts \
    --release "$RELEASE" --gpu 'RTX 2070' --app busy --wayland --staged --probe "$mode"
done
```

The physical test needs a kernel with the frame marker call and a fresh
staged guest. The original `gpubusy` launcher still works without markers.
The temporary catalog for the staged image contains these entries.

```text
core gpuref+render=venus Scalar readback
core gpuprobe+render=venus Automatic readback
```

Run one copy of the reference workload. Run the first command. Open another
copy of the same workload and leave the second guest focused. Run the second
command. Close both and repeat the procedure with automatic readback and
new output directories.

```bash
python3 scripts/capture_venus_input.py "$HOST" ref-one --guests 1 --stages
python3 scripts/capture_venus_input.py "$HOST" ref-two --guests 2 --stages
```

The bridge watches a fixed pixel in the test's solid colour region. The
first change after key down marks the response. The controller leaves the
machine alone for two seconds after each key. It verifies the desktop
colour separately after the time measurement. A missing mark fails the
test. The desktop can show an earlier animation before the response.

CranOS measures delivery from input queueing until the guest reads the
event. The guest measures five cumulative intervals on its own monotonic
clock. They end at the client flush, receipt of the changed buffer at
Wayland commit, return from Vulkan submission, successful fence check
and completion of the CPU copy and composition. The submit phase includes
producer availability and any earlier transfer. X11 uses the start of
XGetImage for both commit and submission. The X11 readback ends when
XGetImage returns.

The updated disposable WebGPU page also records browser timing. The
controller accepts `--browser` in place of `--stages` for that page. The
shader writes a strip above the response pixel on the first draw after
each key. The strip holds the event sequence and two intervals rounded
to milliseconds. The controller reads the existing quarter-size screenshot
after the two-second wait. It checks the sequence and checksum. It rejects
mixed frames and intervals outside the encoding range of 0 to 4094 ms.

* `event_age_us` measures the DOM event timestamp to the key handler.
* `animation_wait_us` measures the handler to the next animation callback.
* `client_remainder_us` subtracts both values from `client_us`. This signed
  estimate includes other browser work and delivery of the new buffer.
  The DOM timestamp can differ from the Wayland flush time. The remainder
  cannot isolate GPU execution.

The optional window call `0xc4a00009` passes six unsigned 32-bit values.
Each of RBX, RCX and RDX contains the earlier value in the high half.
The first value is the one-based index of the consumed input event.
The next five values are guest durations in microseconds. CranOS accepts
one mark per press for the next frame of the same application instance.
The mark expires on focus loss or a rejected frame. A superseding frame
does not inherit it. The guest supplies no keys or pixels in this call.

The host measures time from the marker to publication and from
publication to desktop presentation. The total response uses only the
host clock. The signed residual `guest_gap_us` compares elapsed times on
the two clocks. It includes call overhead and any delay before the guest
begins measurement. Stage data comes from the guest and cannot control
scheduling. The endpoint reports desktop presentation. Panel scanout
remains unmeasured.

## Installed shared groups

The test needs a source image with the shared launcher and both members.
The Wine group needs DXVK and a MinGW compiler or the compiled quad from
the same revision via `--quad`. These commands create two disposable copies.

```bash
python3 scripts/venus_test/stage_scroll.py desktop.img mixed.img --group calc
python3 scripts/venus_test/stage_scroll.py desktop.img native.img --group wine
options=(--staged --wayland --kernel /boot/vmlinuz-linux-lts --release "$RELEASE" --gpu 'RTX 2070')
for first in calc chrome; do
  python3 scripts/test_venus_guest.py mixed.img "${options[@]}" --app shared --close-first "$first"
done
for first in wine chrome; do
  python3 scripts/test_venus_guest.py native.img "${options[@]}" --app shared-wine --close-first "$first"
done
```

The same copies accept these temporary catalog entries.

```text
mixed closepeer+ram=2048+render=venus Close Calculator
mixed closechrome+ram=2048+render=venus Close Chrome before Calculator
native closepeer+ram=2048+render=venus Close Wine
native closechrome+ram=2048+render=venus Close Chrome before Wine
```

The observer checks Chrome's WebGPU matrix and the renderer sandbox.
It switches to the other member and checks its pixels. The observer waits
for the first launcher to exit. The surviving window must accept input
without another focus switch. Chrome changes tabs. Calculator takes a
digit. The Wine test changes its D3D11 texture on a keypress. The observer
checks all 76,800 pixels. Each run needs a fresh temporary session.

## Last client shutdown

A successful `CLIENT_OPEN` reply advertises support for renderer shutdown
in bit zero of the flags field. Older service images keep the previous exit
path. CranOS blocks new leases when the last client leaves. The host keeps
the service VM runnable for up to one second so its supervisor can process
the final close and revocation requests. A successful late map reply needs
a revocation even if its client has already closed.

The host appends `RENDERER_DRAIN` (opcode 25) after those requests. The
supervisor rejects a request while any renderer slot or pinned buffer remains.
The supervisor also refuses an active encoder owner. A disconnected encoder
can still hold imported surfaces. The single-threaded encoder must finish
cleanup before it accepts a new connection. The supervisor uses that
connection to confirm release within 350 ms after an unconfirmed disconnect.
Only an empty success reply with the requested sequence and generation zero
confirms release. The host records a timeout if the deadline expires first.
The device still needs DMA drain and reset for every outcome. Renderer
shutdown alone gives no assurance about display ownership.

The `last_renderer_drain` field in `/gpu/service/status` reports the previous
service exit. A physical test needs a rebuilt service image and matching EFI.
Close one of two Venus clients and verify that the other still accepts input.
Close the last one and check for `confirmed` with no active spans or pending
unmaps. Check the restored console pixels independently. The Linux supervisor
test in `scripts/gpu_service/test_gpu_service.py` also holds a pin across the
final close and checks that only revocation permits a successful reply.

## Cancellation during a pending unmap

The disposable image supports a physical test on CranOS with two clients.
A temporary catalog can use the same staged image for both entries.

```text
core gpuprobe+render=venus Rendering sibling
core gpuunmap+render=venus Cancel during UNMAP
```

Start the first guest. Record its instance, surface and advancing frame
count from `/vm/window`. Record the baseline span count and the previous
`last_unmap_cancel` from `/gpu/service/status`. Start the second guest.
Its observer uses `0xc4a0000c` before Chrome starts. The call takes no
arguments. It can arm only the calling Venus guest without a home volume.
The bridge requires a live sibling at both arm and trigger time.

The next valid RESOURCE_UNMAP_BLOB from that guest moves its mapping to
pending revocation. The bridge withholds the reply. The scheduler cancels
the suspended job after its poll returns. The ordinary drop path retires
the guest page table before the client lease confirms the revocation.
An implicit unmap on resource release cannot trigger this test.

A pass requires a new `last_unmap_cancel` with the second guest's instance
and surface plus the revocation ID. A window disappearing alone fails
the test. Check that only the first client remains, its frames advance
and its input works. Check for zero pending unmaps and a return to the
baseline span count. Close the first guest and check that all spans
retire and the host recovers its display. Linux KVM can run the ordinary
rendering workloads. The cancellation call requires the CranOS host.

## Cancellation during a display copy

The desktop build needs the `venus-output` feature. Both entries use one
disposable staged image with the output owner. Each entry starts a separate
guest without a home volume or network access.

```text
core gpubusy+render=venus Display survivor
core gpucancel+render=venus Cancel on display copy
```

Start the animated guest first. Record its instance and generation under
`display_clients` in `/gpu/service/status`. Wait for its `copies` count to
advance. Record the previous `last_display_cancel` before starting the
second guest. Its observer calls `0xc4a0000e` on CranOS to arm cancellation
for its own instance. Both guests must complete at least one display copy.

The scheduler checks the next display FLUSH after the guest poll returns.
A new `last_display_cancel` identifies the cancelled guest and the service
sequence number. A true `renderer_pending` means the bridge still awaited
the service reply at that check. A false value means the bridge held a
successful reply before delivery to the guest. Neither result establishes
the exact time of GPU execution or physical flip retirement.

Check that only the original generation remains. Record two more samples
of its copy count and check that it increases. Check input and advancing
frames on that guest. Verify zero pending unmaps. Close the last guest
and verify confirmed renderer drain and restoration of the console.
