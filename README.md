# CranOS

CranOS is a bare-metal x86_64 operating system written in Rust and assembly. The goal for the post-ASI era is personal software that runs directly on the hardware. Native apps come first. Legacy Linux and Windows apps fill gaps until a native app exists.

The UEFI image (`dist/cranos.efi`) starts the [Cranpose](https://github.com/samoylenkodmitry/Cranpose) desktop. CranOS runs the offline model itself. One driver serves the model and accelerated windows on the [same GPU](docs/architecture.md#shared-gpu). Either can start first. A pause must keep the display and the conversation alive.

## The container model

CranOS adapts Android's Zygote approach to whole guest systems. **An app launch must never boot Linux or Windows.** This rule includes the first click after a cold power-on and the first launch of a new app.

- **One stored system per OS.** CranOS prepares one booted Linux (`base:@linux`) and one signed-in Windows (`base:@windows`) on NVMe. Each snapshot can be empty of apps. Neither needs to stay in RAM. An app install or update leaves the common snapshot valid.
- **Dedicated or shared containers.** Every legacy app runs in a container. CranOS reuses a compatible group or forks the stored system with copy-on-write memory. The container attaches the app image and home as needed. The app then starts or resumes. Separate containers have private changes. Apps in one group share a guest and its permissions.
- **Native window controls.** CranOS owns the frame and tracks each window separately. Closing an editor keeps a viewer in the same group responsive. A cancelled restore preserves the last usable session.
- **Storage boundaries.** An installed Windows system may supply storage and the prewarmed guest. Guest writes go to a separate layer. A Linux partition may hold CranOS files under `cranos/`. CranOS must never use the installed Arch Linux root as an app runtime through a mount or `chroot`.

The launcher must report a failed restore. The system repairs a missing or incompatible base in the background. The [architecture](docs/architecture.md#the-container-model) defines the rules. The [cold power-on tests](docs/architecture.md#cold-power-on-test) and [implementation gaps](docs/architecture.md#implementation-gaps) distinguish the target from current support.

```mermaid
flowchart TB
    HW["Bare-Metal x86_64 Silicon — AMD Zen SMP / Intel Core · RTX GPU · NVMe / SATA · RTL8168 / AX200 · HDA · xHCI"]
    BOOT["Stage-1 UEFI Loader (cranos-boot) — 1 GiB / 2 MiB Page Tables · Recovery / Stable / Candidate CRANST01"]
    KERN["Bare-Metal Kernel (cranos-kernel + cranos-runtime) — FramePool 2 MiB · vcpu_pool · SVM/NPT + VT-x/EPT · IOMMU · Pure-Rust FS · MSI 0x43"]

    subgraph NATIVE["Native Hardware-Accelerated Execution"]
        UI["Cranpose Desktop — Files · AI Chat · Kiwix · Models · CranVR · Triage"]
        PROC["Ring-3 User Processes and Drivers — W^X+NX · Preemptive LAPIC · driver_host IOMMU"]
        SELF["Track F Self-Hosting — cargo_pipeline · Ring-3 build.rs Sandbox · cranos-ld · CRNART01"]
        LLM["Bare-Metal GGUF LLM — GSP-RM 570.144 sm_75 SASS · Qwen4-35B MoE + DFlash2 · Bf16_V21"]
        VR["Bare-Metal CranVR Host — Protocol v26 · Wi-Fi / USB · NVENC + Desktop/Stereo VR"]
    end

    subgraph ZYGOTE["Isolated Zygote Containers (Legacy Linux and Windows)"]
        GSVC["GPU-Service Micro-VM (AMD-Vi) — Mesa Venus Vulkan · NVENC · KMS Display"]
        BASE["Prewarmed NVMe Snapshots — base:@linux (CRANSNP1) · base:@windows (AES-256)"]
        INST["Active Containers — CoW Fork or Shared Group · Dynamic vcpu_pool + Balloon"]
        WINS["Independent Per-App Windows — Scoped VFS2 Grants · Manual Clipboard · DND / URL Gates"]
    end

    HW --> BOOT --> KERN
    KERN --> UI & PROC & SELF & LLM & VR
    KERN --> GSVC & BASE
    BASE -->|"CoW fork"| INST
    INST -->|"Separate window per app"| WINS
    WINS --> UI
    GSVC <-->|"Venus / NVENC"| INST
    GSVC <-->|"Shared compute queue"| LLM
```

## Measurements

The AMD tests ran on a Ryzen 9 3950X with 64 GiB of RAM and an RTX 2070 Mobile with 8 GiB of VRAM. The Intel VT-x tests used nested KVM on a Core i5-12400. The rows below cover different builds and workloads.

### System, Boot, Containers & Snapshots

| Subsystem | Measured Result | Mechanism / Notes |
| :--- | ---: | :--- |
| UEFI to first desktop frame (`desktop_interactive`) | **`193 ms`** (`54 ms`) | Full cold-boot path; `315.4 ms` snapshot store ready, `903.0 ms` ready (`74–99 ms` fast deferred desktop path) |
| Clean menu restart (2 saved Linux apps) | **`2.32 s`** | Cooperative app hibernate + `CRANDSK3` flush + clean ACPI reboot (`0` hangs) |
| 16-core physical SMP spin barrier | **`1.42 us`** | Dual-CCD cache-line barrier with `MONITOR`/`MWAIT` C1 idle |
| [Offline 2B model and a Linux Venus window](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088752745) | **87.12 tokens/s** | The model started first on `9755465c`. The window recorded 112 commits during 260 tokens. Both launch orders kept the longest desktop pause below 11 ms. |
| `Qwen4-35B-A3B` (`Q2_K`, `25.1 GiB`, `moe_spec=0`) | **`156.6`–`183.6 tok/s`** | RTX 2070 `sm_75` + 40L LFU-LRU expert cache + `DFlash2 Q4_0` (`456.4 GB/s` effective BW, `20.4x` vs 16c CPU) |
| `Qwen4-35B-A3B` (`Q4_K_M`, `35.6 GiB` / 12K Needle) | **`83.5 tok/s`** / **`72.5 tok/s`** | `DFlash2 Q4_0` (`54.0 tok/s` lossless `Q8_0`); `ZeroApp-2B Q8_0` GPU `92.9 tok/s` (`338.8 GB/s` peak GEMV) |
| Windows 11 from a stored copy aged 5 to 7 hours | **1.50 s** median | [The shared CPU pool](https://github.com/samoylenkodmitry/cranos/pull/806) served 12 starts. The first launches on two boots took 2.06 and 2.29 s to show a picture. |
| Windows 11 during GPU inference | **1.742 and 2.049 s** | [The merged build](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088752745) restored the stored copy twice. The model continued writing through both launches. Cooling later reduced the 750-token average to 35.65 tokens/s. |
| Google Chrome session restore (`CRANDSK`) | **`60.8 ms`** (`64.7 ms` cold) | `28 us` AMD SVM NPT CoW fork + `SIGHUP` cached canvas (`14–23 ms` hibernate close, `96.7 ms` Calculator) |
| Bare-metal PCI MSI `0x43` NAPI networking | **`-0.075 ms`** / **`+0.304 ms`** | Idle vs active ping delta: RTL8168 GbE (`3.313 vs 3.388 ms`) and AX200 Wi-Fi 6 (`3.992 vs 3.688 ms`, `64 us` coalescing) |
| Intel VT-x + EPT multi-core & `VtxVirtioBalloon` | **`103 us`** fork / **`9.26x`** bundle | Simultaneous dual-AP 2-vCPU Linux `6.18.65` SMP; `CRNVTXP1` cold reload (`128 -> 13.8 MiB`); `16 MiB` reclaimed in `256 us`; 2 MiB EPT CoW split (`137.1x` setup) |
| Track F native Ring-3 build & driver isolation | **`3.72x`** dispatch / **`0`** Linux builds | Offline `cargo_pipeline` + `cranos-ld` + `CRNART01` cache; `driver_host` (`16x` fewer GPU traps/frame, `1,600+` fault probes blocked) |
| Pure-Rust NVMe storage & offline OpenZIM | **`2.9–3.1 GiB/s`** / **`14.0 ms`** | `ext4` sequential read; `102 GB` Wikipedia search `66.4 ms` / read `14.0 ms`; `79.4 GB` StackOverflow search `92.4 ms` / read `10.4 ms` |
| Direct `1920x1080` `sm_75` UI / DMA copy present | **`76 us`** / **`58–64 us`** | `13,128 FPS` compute into GOP VRAM / `TURING_DMA_COPY_A` (`12.88 GB/s`) |

## Screenshots (Bare Metal, Native `1920x1080`)

### Native Desktop, `Qwen4-35B-A3B` (`156.6 tok/s`) & RTX 2070 DMA Telemetry
![CranOS bare-metal desktop running Qwen4-35B-A3B and RTX 2070 telemetry](docs/screenshots/desktop_v020_qwen4_156tps.png)
*Tiled native Cranpose desktop running `Qwen4-35B-A3B` (`Q2_K`, `156.6 tok/s`, `389.5 GB/s`, `TTFT 208 ms`) on bare-metal RTX 2070 GSP-RM alongside live hardware telemetry (`UI Present: RTX 2070 DMA avg 64 us`, `Realtek RTL8168 1000Mbps`).*

### Instant Chrome Restore (`60.8 ms`) & SteamVR / Beat Saber Streaming
![Google Chrome restored in 60.8 ms with RTX 2070 Venus GPU and live TLS](docs/screenshots/chrome_instant_60ms.png)
![Beat Saber running inside CranOS Steam VR container streaming to Quest 3](docs/screenshots/beatsaber_venus_cranvr.png)
*Top: `Google Chrome (Web)` restored in `60.8 ms` (`64.7 ms` after cold reboot) via AMD SVM NPT CoW fork on RTX 2070 Venus with saved ext4 home and manual clipboard gate. Bottom: `Beat Saber` inside an isolated Wine + DXVK + BasaltVR container streamed via bare-metal CranVR + NVENC.*

### Direct `sm_75` Compute Shader & Tiled `AI Chat` + `102 GB` Offline Wikipedia
![Live sm_75 ui_aurora_1080p GDDR6 shader rendered into UEFI GOP VRAM](docs/screenshots/desktop_v019_rtx_aurora.png)
![Rich Markdown split with AI Chat and 102 GB offline Wikipedia](docs/screenshots/desktop_v018_markdown_tiled.png)
![Offline tool calling into Wikipedia and StackOverflow OpenZIM archives](docs/screenshots/qwen4_35b_v016_kiwix_offline.png)
*Direct `sm_75` compute shader rendering into GOP VRAM, native `AI Chat` + offline `102 GB` Wikipedia (`14.0 ms` Zstd article read), and tool-calling queries over `wikipedia_en_all_maxi` and `stackoverflow.com_en_all`.*

### Native Desktop Settings, File Preview & Hybrid GPU/CPU Inference
![Files with selected Markdown document and System Settings Appearance](docs/screenshots/desktop.png)
![Hybrid RTX 2070 + 16-core Ryzen Qwen4-35B-A3B inference](docs/screenshots/qwen4_35b_hybrid_gpu.png)

## Architecture & Documentation Map

| Guide | Scope |
| :--- | :--- |
| **[System Architecture (`docs/architecture.md`)](docs/architecture.md)** | Full-stack diagrams, GPU arbitration, Zygote container lifecycle, SVM + VT-x hypervisor, VFS/storage boundary, CranVR, Track F |
| **[Boot Timing (`docs/boot-timing.md`)](docs/boot-timing.md)** · **[Kernel A/B Updates (`docs/kernel-updates.md`)](docs/kernel-updates.md)** · **[Running Check (`docs/running-check.md`)](docs/running-check.md)** | `CRANTSC2` boot stages, PCI/TSC telemetry, `Recovery A / Stable / Candidate B` (`CRANST01`) rollback |
| **[Linux Containers (`docs/linux-window.md`)](docs/linux-window.md)** · **[Homes (`docs/linux-homes.md`)](docs/linux-homes.md)** · **[Windows (`docs/windows.md`)](docs/windows.md)** | Arch/AUR/Chrome/Steam packaging (`arch_pkg.py`), `home_mark` caching, encrypted `base:@windows` |
| **[Venus GPU Guests (`docs/venus-guest.md`)](docs/venus-guest.md)** · **[Guest Kernel (`docs/guest-kernel.md`)](docs/guest-kernel.md)** | `gpu-service` Venus Vulkan + Wine/DXVK + KMS path and embedded guest kernel builds |
| **[Native Processes (`docs/processes.md`)](docs/processes.md)** · **[Rust Apps (`docs/rust-apps.md`)](docs/rust-apps.md)** · **[Scheduling (`docs/scheduling.md`)](docs/scheduling.md)** | Ring-3 `W^X+NX` apps, `rust_app` live sandbox/undo (`CRAPP`/`CRDAT`), presentation scheduling |
| **[Source Store (`docs/source-store.md`)](docs/source-store.md)** · **[Build Volume (`docs/build-volume.md`)](docs/build-volume.md)** | Content-addressed `CRANSRC1` snapshots, `x86_64-unknown-cranos` sysroot, `cranos-ld`, inline assembly |
| **[Private Files (`docs/private-files.md`)](docs/private-files.md)** · **[Audio (`docs/audio.md`)](docs/audio.md)** · **[Touchpad (`docs/touchpad.md`)](docs/touchpad.md)** · **[Tasks (`docs/generated-tasks.md`)](docs/generated-tasks.md)** | Encrypted memory, disk fault isolation, Intel HDA + container audio, touchpad gestures, live tasks |

## Build, Boot & Remote Control

> **Dual-boot Windows safety warning**: Shut Windows down completely (`Shift + Shut down` or `shutdown /s /t 0`) before booting CranOS. Windows Fast Startup leaves dirty state on NTFS/exFAT/FAT volumes; CranOS inspects `hiberfil.sys`, volume dirty flags, and `$LogFile` (`windows_disk.rs`) and mounts unclosed Windows volumes **read-only** to prevent data loss.

- **Toolchain**: `.github/workflows/cranos.yml` pins `CRANOS_BUILD_TOOLCHAIN` (nightly with `rust-src` and `x86_64-unknown-uefi`). On x86_64 Linux, `scripts/build.sh` compiles embedded guest tools (`CRANOS_GUEST_TOOLS`) with their X server (`CRANOS_X_SERVER`), the Linux guest kernel (`CRANOS_GUEST_KERNEL`), and the Windows guest agent (`CRANOS_WINDOWS_AGENT` via MinGW-w64); on other hosts, pass those prebuilt CI artifacts via environment variables.

```bash
# Build single-binary UEFI image (dist/cranos.efi)
bash scripts/build.sh

# Build with Cranpose GPU desktop-demo (wgpu::custom)
CRANOS_FEATURES=desktop-demo,wgpu-custom bash scripts/build.sh

# Boot under QEMU + OVMF + KVM
CRANOS_QEMU_RAM=8192 CRANOS_QEMU_CPUS=6 bash scripts/run-qemu.sh /path/to/model.gguf

# Create bootable UEFI USB image
python3 scripts/make_usb_image.py dist/cranos.efi dist/cranos-usb.img /path/to/model.gguf

# Audit embedded sm_75 SASS scoreboards, barriers, alignment, and register bounds
python3 scripts/audit_sass.py
```

- **Remote control & diagnostics**: HTTP/REST + browser KVM (`:8080/kvm`), OpenAI-compatible SSE (`POST /v1/chat/completions`), optional VNC (`:5900`, disable via `/EFI/cranos/no_vnc`), bearer token (`/EFI/cranos/token`), CLI (`scripts/cranos_ctl.py`), and MCP server (`scripts/cranos_mcp.py`).
- **Key endpoints**: `GET /health`, `GET/POST /desktop`, `GET /screen.bmp`, `GET /triage`, `GET /models`, `POST /models/{load,unload,cancel}`, `GET /vm/{status,window,snapshots,virt/status}`, `GET/POST /vm/uefi/{status,store,launch_app}`, `GET /gpu/{service/status,hal/status}`, `GET/POST /config/{system,containers}`, `GET /storage/service`, `POST /build/cargo_pipeline/probe`, `GET/POST /wifi/{status,scan,connect}`, `GET /zim/{list,search,read}`, `GET/POST /boot/{slots,arm_b,promote}`, `GET/POST /reboot`, `POST /poweroff`.

## License

Dual-licensed under [Apache License 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option. External guest components retain their original file/directory licenses (`scripts/gpu_service`, `scripts/linux_app`, `crates/cranos-shell/fonts`).
