# CranOS

CranOS is a personal operating system for the post-ASI era. The goal is to let you write your own apps and run them on bare metal with full hardware acceleration. Native CranOS apps come first. Legacy Linux and Windows apps fill gaps until a native app exists.

CranOS boots from UEFI on x86_64 hardware into a native [Cranpose](https://github.com/samoylenkodmitry/Cranpose) desktop. The loader and kernel in `dist/cranos.efi` use Rust and assembly. CranOS runs local models and [CranVR](https://github.com/samoylenkodmitry/cranvr) directly on the hardware.

## How legacy apps start

**Each legacy app has a dedicated container or shares one with other apps.** CranOS gives each app its own windows. The same desktop controls apply to native and legacy apps. The design forbids special cases based on app names or window titles. Closing an editor leaves a viewer in the same container running.

The design borrows the idea of Android's Zygote. CranOS should keep one booted Linux and one booted Windows on disk. Every app gets an isolated fork of that common system. An empty container is ready for its first app. A launch reuses a compatible running container or creates an instance from stored state. The app then starts or resumes its saved session. The goal is an instant first launch even after a complete power-off.

The design allows an installed Windows system to supply storage and serve as a prewarmed Windows container. CranOS must never mount the user's installed Arch Linux system as the runtime or enter it with `chroot`. The partition can still store CranOS files in its `cranos` folder. A disk supplies files. A container runs the app.

The [container model](docs/architecture.md#the-container-model) describes the lifecycle and [remaining gaps](docs/architecture.md#implementation-gaps). CranOS prepares one Linux snapshot on NVMe for managed apps. The snapshot contains no app disk. A newly installed app can use it on its first launch. The host can release the cached pages under memory pressure. A fast fork still leaves work before the first window appears. CranOS does this work in quiet moments before the click. It starts each program without a window, waits for its first picture and keeps its memory on NVMe. CranOS prepares Windows 11 in the background after each power-on. Its copy is not on the disk yet.

```mermaid
flowchart TB
    HW["Bare-Metal x86_64 Hardware<br/>AMD Zen SMP · RTX Turing GPU · NVMe/SATA · Ethernet/Wi-Fi · HDA · xHCI"]
    BOOT["Stage 1 UEFI Loader (cranos-boot)<br/>1 GiB/2 MiB Page Tables · ACPI/SMBIOS/GOP Handoff"]
    KERN["CranOS Ring-0 Kernel (cranos-kernel + cranos-runtime)<br/>FramePool 2 MiB · SMP vcpu_pool · AMD SVM/NPT · AMD-Vi IOMMU · NVMe/ext4/NTFS · TCP/TLS 1.3/Wi-Fi"]

    subgraph NATIVE["Native Execution"]
        UI["Cranpose Desktop & Built-in Apps<br/>AI Chat · Files · Kiwix · Models · CranVR · System Settings"]
        PROC["Isolated User Processes<br/>Ring-3 W^X+NX · Preemptive Scheduler · Private Storage"]
        LLM["Native GGUF LLM Engine<br/>Bare-Metal GSP-RM 570.144 · sm_75 SASS · DFlash2 · 16c AVX2"]
        VR["Bare-Metal CranVR Host<br/>UDP/Wi-Fi/USB · Virtual Desktop · Stereo Stream"]
    end

    subgraph COMPAT["Legacy app model under CranOS"]
        GSVC["GPU-Service Micro-VM (AMD-Vi)<br/>RTX Passthrough · Mesa Venus · NVENC · KMS"]
        BASE["Stored prewarmed container<br/>Linux or Windows"]
        READY["Ready container<br/>Dedicated or shared"]
        APPS["Start or resume an app"]
    end

    HW --> BOOT --> KERN
    KERN --> UI
    KERN --> PROC
    KERN --> LLM
    KERN --> VR
    KERN --> GSVC
    KERN --> BASE
    BASE --> READY
    UI -->|"Reuse a running group"| READY
    READY --> APPS
    APPS -->|"App windows"| UI
    GSVC <-->|"Venus for supported guests"| READY
```

## The offline model and app windows

The [shared GPU design](docs/architecture.md#shared-gpu) gives windows priority for the next frame. The offline model can use the remaining capacity. Launch order and the last session must never decide who gets the card.

CranOS runs the offline model beside accelerated Venus windows on one GPU. The graphics service owns the card while those windows run. The model stays in CranOS and submits work through its own queues. A [physical RTX 2070 test](https://github.com/samoylenkodmitry/cranos/issues/415) covered both launch orders. The first move from the native driver to the service requires a model upload. An ordinary pause keeps the model cache.

## Desktop

![Files with a selected document and the page Appearance of System Settings](docs/screenshots/desktop.png)
*Files and System Settings in QEMU with KVM at 1920x1080. Alt+Space opens the search of the launcher. The page Appearance offers a light and a dark look with eight accent colors.*

## Screenshots (Bare Metal, Native `1920x1080`)

### Chrome session restore on AMD SVM with RTX 2070 Venus
![Google Chrome restored in 60.8 ms with RTX 2070 Venus GPU and live TLS networking](docs/screenshots/chrome_instant_60ms.png)
*Live `Google Chrome (Web)` restored in `60.8 ms` (`64.7 ms` first click after cold reboot) from a persistent `CRANDSK2` snapshot via `27–28 us` AMD SVM NPT CoW fork, running on RTX 2070 Venus Vulkan with saved ext4 home and live TLS networking.*

### Beat Saber on Quest 3 via RTX 2070 Venus + Bare-Metal CranVR
![Beat Saber running inside CranOS Steam VR container streaming to Quest 3](docs/screenshots/beatsaber_venus_cranvr.png)
*Beat Saber running inside an isolated Wine + DXVK + OpenComposite/BasaltVR container on RTX 2070 Venus, mirrored to the native CranOS desktop and streamed via NVENC to Quest 3 through CranOS's bare-metal CranVR host.*

### Bare-Metal `Qwen4-35B-A3B` (`183.6 tok/s` Peak / `156.6 tok/s` Chat) & RTX 2070 DMA UI
![CranOS bare-metal desktop with Qwen4-35B-A3B and RTX 2070 DMA telemetry](docs/screenshots/desktop_v020_qwen4_156tps.png)
*Native tiled Cranpose desktop running `Qwen4-35B-A3B` directly on bare-metal RTX 2070 GSP-RM (`sm_75` SASS, zero Linux/CUDA) with `64 us` 2D-pitch GPU DMA dirty-rect presentation.*

### Direct `sm_75` Compute Shader (`76 us` / `13,128 FPS`) & Offline 102 GB Wikipedia
![Live sm_75 ui_aurora_1080p GDDR6 shader rendered into UEFI GOP VRAM](docs/screenshots/desktop_v019_rtx_aurora.png)
![Rich Markdown split with AI Chat and 102 GB offline Wikipedia](docs/screenshots/desktop_v018_markdown_tiled.png)
*Left: `2,176 B` `sm_75` SASS compute shader rendering `1920x1080` directly into GOP VRAM in `76 us` (`108.8 GB/s`). Right: AI Chat beside offline `102 GB` Wikipedia (`14.0 ms` Zstd article load).*

## Hardware measurements

Measured on bare-metal reference hardware: AMD Ryzen 9 3950X (`16c`, `64 GiB` DDR4), NVIDIA RTX 2070 Mobile (`TU106M`, `8 GiB` GDDR6, `352 GB/s`), Gen4 `4 TB` NVMe + `4 TB` SATA SSD, Intel AX200 Wi-Fi + RTL8168 GbE.

### System, Boot, Containers & Snapshots

| Metric | Measured value | Mechanism |
| :--- | ---: | :--- |
| UEFI → interactive desktop frame | **`74–99 ms`** | Deferred USB/Wi-Fi/storage discovery (`1,115–1,229 ms` full `CRANOS_READY`) |
| 16-core physical SMP spin barrier | **`1.42 us`** | Dual-CCD cache-line spin barrier (`MONITOR`/`MWAIT` C1 idle) |
| Chrome warm restore → first frame | **`60.8 ms`** | AMD SVM NPT CoW fork (**`28 us`**) + `SIGHUP` cached canvas + Venus rebind |
| Chrome cold-reboot first click → frame | **`64.7 ms`** | Post-boot background `vol0:/cranos/snapshots.img` prefetch (`589 ms`, 16c SHA-256 `63.8 ms`) |
| Chrome cold launch (warm Venus) | **`1,677 ms`** | NVMe writeback + `VIRTIO_BLK_T_FLUSH` + trimmed guest kernel |
| Close a window and keep its session | **`14–23 ms`** | The window closes before the background save finishes. |
| Read a stored container | **`1,615 ms`** | 808 MiB at about 500 MiB/s in the [storage measurements](https://github.com/samoylenkodmitry/cranos/issues/415) for point 106 |
| Save a container | **`1,379 ms`** | 816 MiB at about 590 MiB/s in the same test |
| 1-vCPU app restore (`Calculator`) | **`96.7 ms`** | **`8 us`** CoW fork + `x11` `SIGHUP` repaint (`19.6 ms` capture) |
| Direct `1920x1080` `sm_75` shader | **`76 us`** (`13,128 FPS`) | `TURING_COMPUTE_A` into GOP VRAM (`0 MiB` model VRAM) |
| Desktop dirty-rect present | **`58–64 us`** (DMA) / **`449 us`** (AVX2) | `TURING_DMA_COPY_A` (`12.88 GB/s`) / AVX2 WC fallback |

### Bare-Metal Local LLM Inference (Exact `moe_spec=0`, Zero Linux/CUDA)

| Model | Quant / Size | Backend | Workload | Decode (`tok/s`) | Effective BW | vs 16c CPU |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | `Q2_K` (`25.1 GiB`) | RTX 2070 + 3950X (`40L` cache + `DFlash2 Q4_0`) | Math / Rust edit / JSON / Code | **183.6** / **151.3** / **118.6** / **104.5** | **456.4 GB/s** | **20.4x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25.1 GiB`) | RTX 2070 + 3950X (`12K` ctx, `94.9%` cache hit) | 12K Needle (`EXACT`) | **72.5** | — | **8.1x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35.6 GiB`) | RTX 2070 + 3950X (`DFlash2 Q4_0` / lossless `Q8_0`) | Math | **83.5** / **54.0** | **261.9 GB/s** | **9.3x** |
| **ZeroApp-2B** | `Q8_0` (`2.56 GiB`) | RTX 2070 (`100%` VRAM) | Greedy | **92.9** | **222.1 GB/s** | **6.5x** |
| **Peak `sm_75` kernel** | `Q8_0` / `Q4_0` `lm_head` | RTX 2070 (`TU106M`) | `B=1` GEMV | — | **338.8 GB/s** (`96.3%` peak) | — |

### Storage, Offline Knowledge & Networking

| Metric | Measured value | Notes |
| :--- | ---: | :--- |
| Pure-Rust `ext4` NVMe sequential read | **`2.9–3.1 GiB/s`** | `35.6 GiB` GGUF read in `11.5–12.0 s` |
| Offline `102 GB` Wikipedia search / read | **`66.4 ms`** / **`14.0 ms`** | `24.5M` entries, Xapian Glass + `ruzstd` |
| Offline `79.4 GB` StackOverflow search / read | **`92.4 ms`** / **`10.4 ms`** | `65.5M` entries, 64-bit Xapian Glass |
| RAM file search (trigram / Okapi BM25) | **`38 us`** / **`174 us`** | Read-only `ext4` + Windows `NTFS` |
| Verified TLS 1.3 fetch / OpenAI SSE cached TTFT | **`142 ms`** / **`106 ms`** | Pure-Rust TLS 1.3 (`webpki-roots`), `14.5x` KV prefix hit |

## Architecture & Guides

- **[System Architecture (`docs/architecture.md`)](docs/architecture.md)** — Full layer diagrams, memory/CPU scheduling, GPU arbitration, container snapshots, storage/VFS, CranVR streaming, and self-hosting roadmap.
- **[Boot Timing (`docs/boot-timing.md`)](docs/boot-timing.md)** · **[Venus GPU Guests (`docs/venus-guest.md`)](docs/venus-guest.md)** · **[Linux Containers (`docs/linux-window.md`)](docs/linux-window.md)** · **[Native Processes (`docs/processes.md`)](docs/processes.md)** · **[Kernel A/B Updates (`docs/kernel-updates.md`)](docs/kernel-updates.md)** · **[Offline Source Store (`docs/source-store.md`)](docs/source-store.md)**

## Build, Boot & Remote Control

> **Warning for a computer with Windows: shut Windows down completely before you start CranOS.** Hold Shift and click Shut down, or run `shutdown /s /t 0`. Restart also ends Windows completely.
>
> The usual Shut down uses Fast Startup on many computers. Windows then only sleeps and keeps a part of its disks in a file. A change from outside in this time can damage files of Windows. Each CranOS before 24 December 2026 (#502) changes the NTFS disks of a sleeping Windows at the start of its file service. A newer CranOS opens these disks for reading only until Windows was shut down completely. The same holds for a disk that Windows did not close, for example after a power cut.

The local EFI and user app builds default to `nightly`. CI pins both builds to the same dated nightly in [cranos.yml](.github/workflows/cranos.yml). You can reproduce that compiler selection locally by exporting `CRANOS_BUILD_TOOLCHAIN` with the workflow value. The toolchain needs `rust-src` and the `x86_64-unknown-uefi` target.

On x86-64 Linux the build also compiles the [guest tools](docs/linux-window.md#guest-tools). It needs a C compiler, `wayland-scanner` and the development files of libX11, libXtst, libXdamage, Wayland, wayland-protocols, xkbcommon, Vulkan, ALSA, D-Bus, libpng and GLib. On another system the EFI has no guest tools. Set `CRANOS_GUEST_TOOLS` to the archive from the CI artifact `guest-tools` there.

The EFI also holds the [Linux kernel of the guests](docs/guest-kernel.md). The build makes it on x86-64 Linux. On another system set `CRANOS_GUEST_KERNEL` to the `bzImage` from the CI artifact `guest-kernel`.

The EFI also holds the agent that shows the windows of a Windows guest. The build compiles it when MinGW-w64 (`x86_64-w64-mingw32-gcc`) and the Rust target `x86_64-pc-windows-gnu` are present. Without them the EFI has no agent. `CRANOS_WINDOWS_AGENT` can name `cranos-win-agent.exe` from the same CI artifact.

```bash
# Build single-binary UEFI image (dist/cranos.efi)
bash scripts/build.sh

# Build with Cranpose GPU desktop-demo (wgpu::custom)
CRANOS_FEATURES=desktop-demo,wgpu-custom bash scripts/build.sh

# Boot in QEMU + OVMF + KVM
CRANOS_QEMU_RAM=8192 CRANOS_QEMU_CPUS=6 bash scripts/run-qemu.sh /path/to/model.gguf

# Create bootable UEFI USB image
python3 scripts/make_usb_image.py dist/cranos.efi dist/cranos-usb.img /path/to/model.gguf

# Verify embedded sm_75 SASS scoreboards, barriers, alignment, and bounds
python3 scripts/audit_sass.py
```

- **Guest tests**: A [workflow by hand](docs/linux-window.md#guest-tests-on-github) starts Linux programs in CranOS on a GitHub runner.
- **Remote Control**: HTTP API & browser KVM (`:8080/kvm`), OpenAI-compatible SSE (`POST /v1/chat/completions`), VNC (`:5900`, optional `/EFI/cranos/no_vnc`), optional Bearer auth (`/EFI/cranos/token`), CLI (`scripts/cranos_ctl.py`), and MCP server (`scripts/cranos_mcp.py`).
  CranOS handles F10 and Shift+F10 as ordinary keys. The fullscreen desktop demo uses Shift+F10 to return to the shell. The browser KVM asks for confirmation when you click Reboot.
- **Key Endpoints**: `GET /health`, `GET/POST /desktop`, `GET /desktop/controls`, `GET /screen.bmp`, `GET /triage`, `GET /models`, `POST /models/{load,unload}`, `GET /vm/{status,window,snapshots}`, `POST /vm/snapshot/app`, `DELETE /vm/snapshots`, `GET/POST /config/{system,containers}`, `GET/POST /wifi/{status,scan,connect}`, `GET /zim/{list,search,read}`, `POST /v1/chat/completions`, `GET/POST /reboot`, `POST /poweroff`.

## License

CranOS is available under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT). You choose one of them.

Some files come from other projects or belong to the Linux kernel. They keep the license that stands in the file or beside it, for example the kernel modules in `scripts/gpu_service`, the fonts in `crates/cranos-shell/fonts` and the Venus driver in `scripts/linux_app`.
