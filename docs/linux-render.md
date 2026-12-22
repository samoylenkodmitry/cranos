# Linux render device

CranOS can expose a headless virtio GPU to an installed Linux application. The stock Linux driver creates `/dev/dri/renderD128`. The device accepts one [VirGL texture operation](https://github.com/chaotic-cx/mesa-mirror/blob/main/src/gallium/drivers/virgl/virgl_encode.c) through DRM. It clears a complete two-dimensional RGBA8 texture. The host returns pixels on a separate readback request. The device advertises no GL or Vulkan capability sets. Chrome still renders in software.

## Guest configuration

The [application image](linux-window.md) needs `insmod` and `setpriv`. The builder includes both. The matching Arch Linux kernel needs the virtio MMIO module with command line devices and the virtio GPU module. The following example uses a test initramfs. The optional check needs the libdrm development headers and pkg-config.

```sh
bash scripts/linux_app/render_initrd.sh 6.18.65-1-lts dist/linux/render.cpo --check
```

The release argument must match the guest kernel. The script refuses an existing output. A normal image omits `--check`. The catalog in the test bundle can grant the CPU reference to two applications.

```text
desktop chrome+web+render=cpu Google Chrome (Web)
desktop calc+render=cpu Calculator
```

The following command uses a network-enabled application image with the calculator. The [web test](linux-window.md#public-web-access) describes the required site and network grant.

```sh
python3 scripts/test_linux_app.py --efi dist/cranos.efi \
  --kernel /boot/vmlinuz-linux-lts --initrd dist/linux/render.cpo \
  --bundle dist/linux/online --capture dist/linux/check-render \
  --web --expect-render cpu --expect-import cpu
```

A hardware test uses `+render=gpu` in the selected rows and `expect_render="gpu"` in the test function. The boot volume supplies the matching initramfs as `EFI/cranos/CRANOSBL.CPO`. The host needs an initialized Turing driver. The GPU option has no software fallback. A row without a render option receives no device. A stock installation can retain its previous catalog and initramfs.

## Evidence

The [DRM client](../scripts/linux_app/rendercheck.c) runs as UID 1000 before the selected application. It fills the guest buffer with the inverse of the expected color. It submits a texture clear and waits on a Linux fence file descriptor. It then requests readback and waits for the buffer. It checks every pixel of a 64 by 64 texture and a 128 by 96 texture with different colors. A failure stops the test before the application starts.

The `render` field of `GET /vm/window` reports the selected backend and command counts after the first request. Each test client must complete two clears and two readbacks. The fence count also includes fenced resource creation. The test rejects any device errors. The separate `gpu_imports` counter measures window conversion.

## Ownership

The [host queue](../crates/cranos-kernel/src/svm_mmio/render_queue.rs) implements device 16 at `0xd0003000` on IRQ 7. It uses the [virtio GPU control protocol](https://docs.oasis-open.org/virtio/virtio/v1.3/virtio-v1.3.html). The host copies command bytes before it writes a reply or pixels. The [decoder](../crates/cranos-runtime/src/render.rs) bounds each VM to eight contexts and eight textures. Each texture holds at most 256 KiB. The decoder accepts only a full level-zero clear on a texture attached to the caller.

The queue uses guest physical addresses for both contiguous and sparse guest RAM. The host makes the used ring and the reply buffer private before it runs the command. A readback resolves every texture page against the current mappings before it writes the first pixel. A failed page allocation returns an error with the original fence if the reply buffer is writable.

The driver owns a 256 KiB VRAM allocation. The guest supplies no GPU addresses or native command buffers. The driver waits for the graphics semaphore and downloads the result. A failed comparison stops further submissions and readback on that device. Closing the guest drops its resource table. The desktop keeps the physical display.
