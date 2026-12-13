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

## Checks and limits

* The default check requires DRI3 on the live X server and Zink over Venus on
  the requested adapter. A working GLX context alone cannot prove presentation.
* The sharing test starts separate producer and consumer processes for each
  Linux memory handle type. Each pair exchanges an image and a SYNC_FD fence via
  SCM_RIGHTS. The receiver verifies all 4096 pixels after the fence wait. The
  tested device accepts a linear DRM format modifier with a 256-byte row pitch.
  Optimal tiling returned VK_ERROR_FORMAT_NOT_SUPPORTED for both handles.
  The test reports semaphore capabilities. It exercises fence synchronization.
* The Chrome 158 check uses the English GPU report download button. It checks
  the ANGLE renderer and requires hardware compositing, rasterization, WebGL
  and WebGPU. A page verifies WebGL 2 readback and requests a hardware WebGPU
  adapter at the compatibility feature level. Its matrix product must match
  all 65,536 CPU results. The observer checks the WebGPU canvas on the active display.
  Chrome uses the OpenGL ES WebGPU backend over ANGLE Vulkan. The default
  adapter request failed despite a positive GPU report. Core WebGPU remains
  unverified. The test reads the sandbox page. It injects wheel events through the compositor input queue or XTest.
  The page fixture checks a vertical edge across 240 rows before the scroll.
  The original 1120-pixel window skewed text despite correct solid colors.
  The Venus launcher uses a 1024 by 640 window and the bundled Vulkan loader.
  Chrome keeps its GPU blocklist and sandbox enabled.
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
