# CranOS

CranOS is a bare-metal x86_64 operating system written in Rust and assembly for the post-ASI era. Everything native executes directly on hardware with full GPU and CPU acceleration: a Stage-1 UEFI loader and monolithic kernel (`dist/cranos.efi`) boot straight into a native [Cranpose](https://github.com/samoylenkodmitry/Cranpose) desktop, bare-metal local GGUF LLM inference (`nvgpu` GSP-RM `570.144` `sm_75` + AVX2/AVX-VNNI), [CranVR](https://github.com/samoylenkodmitry/cranvr) streaming, capability-isolated Ring-3 applications/drivers, and an offline native Rust toolchain (`cargo_pipeline` + `cranos-ld`).

Legacy Linux and Windows software runs strictly inside **isolated Zygote containers** to fill remaining gaps until native replacements exist.

## Non-Negotiable Zygote Container Architecture

- **Prewarmed base snapshots on NVMe**: CranOS boots one common Linux guest (`base:@linux`, `CRANSNP1` / `CRANDSK3`) and prepares one signed-in Windows guest (`base:@windows`) in the background, persisting state to NVMe so cold launches fork existing memory instead of booting a guest OS.
- **Instant CoW fork or compatible group reuse**: Every legacy launch either attaches to a compatible running container group or forks copy-on-write 2 MiB frames (`8–28 us` under AMD SVM/NPT, `103 us` Ring-3 fork under Intel VT-x/EPT).
- **Per-app windows regardless of container sharing**: Even when multiple apps share a container group, CranOS draws independent native desktop windows for each app (`app_catalog_policy`); closing an editor keeps sibling windows alive and responsive.
- **Dynamic CPU and RAM pools**: Containers scale across the shared `FramePool` (reclaimed via `virtio-balloon`) and shared AP `vcpu_pool` with zero hardcoded static core counts or fixed RAM allocations by default.
- **Zero host-Linux chroot/mount runtime**: CranOS must never mount or `chroot` into an installed host Linux distribution (such as Arch Linux) as its container runtime (`own_system` enforces this rule). An installed Windows partition may supply file storage and a prewarmed container backing image (opened strictly read-only whenever hibernation, Fast Startup, or an unclean log is detected).

See [`docs/architecture.md`](docs/architecture.md#the-container-model) for the full lifecycle and [`#implementation-gaps`](docs/architecture.md#implementation-gaps).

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

## Verified SOTA Hardware Numbers

Measured on bare-metal reference hardware (**AMD Ryzen 9 3950X** 16c / 64 GiB DDR4, **NVIDIA RTX 2070 Mobile** 8 GiB GDDR6 `352 GB/s`, Gen4 NVMe + SATA SSD, Realtek RTL8168 GbE + Intel AX200 Wi-Fi 6) and **12th-Gen Intel Core i5-12400** (nested KVM for Intel VT-x/EPT).

### System, Boot, Containers & Snapshots

| Subsystem | Measured Result | Mechanism / Notes |
| :--- | ---: | :--- |
| UEFI to first desktop frame (`desktop_interactive`) | **`193 ms`** (`54 ms`) | Full cold-boot path; `315.4 ms` snapshot store ready, `903.0 ms` ready (`74–99 ms` fast deferred desktop path) |
| Clean menu restart (2 saved Linux apps) | **`2.32 s`** | Cooperative app hibernate + `CRANDSK3` flush + clean ACPI reboot (`0` hangs) |
| 16-core physical SMP spin barrier | **`1.42 us`** | Dual-CCD cache-line barrier with `MONITOR`/`MWAIT` C1 idle |
| Shared-GPU `Bf16_V21` (`Q8_0`) dense LLM decode | **`56.90 tok/s`** | Non-blocking dense token fence beside two moving WebGL windows (`12.3 ms` median max desktop pause) |
| `Qwen4-35B-A3B` (`Q2_K`, `25.1 GiB`, `moe_spec=0`) | **`156.6`–`183.6 tok/s`** | RTX 2070 `sm_75` + 40L LFU-LRU expert cache + `DFlash2 Q4_0` (`456.4 GB/s` effective BW, `20.4x` vs 16c CPU) |
| `Qwen4-35B-A3B` (`Q4_K_M`, `35.6 GiB` / 12K Needle) | **`83.5 tok/s`** / **`72.5 tok/s`** | `DFlash2 Q4_0` (`54.0 tok/s` lossless `Q8_0`); `ZeroApp-2B Q8_0` GPU `92.9 tok/s` (`338.8 GB/s` peak GEMV) |
| Windows 11 launch in shared core pool (`vcpu_pool`) | **`1.50 s`** median | `1.4955 s` vs `2.4430 s` single-core baseline (**`-38.78%` / `1.63x`**, 4-boot ABBA) |
| Windows 11 launch beside active `56.9 tok/s` GPU LLM | **`1.64 s`** | Cooperative BSP disk service (`0.10–0.11 ms` NVMe reads, **`137x`** faster reads than blocking decode) |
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
| **[Boot Timing (`docs/boot-timing.md`)](docs/boot-timing.md)** · **[Kernel A/B Updates (`docs/kernel-updates.md`)](docs/kernel-updates.md)** | `CRANTSC2` boot stages, PCI/TSC telemetry, `Recovery A / Stable / Candidate B` (`CRANST01`) rollback |
| **[Linux Containers (`docs/linux-window.md`)](docs/linux-window.md)** · **[Homes (`docs/linux-homes.md`)](docs/linux-homes.md)** · **[Windows (`docs/windows.md`)](docs/windows.md)** | Arch/AUR/Chrome/Steam packaging (`arch_pkg.py`), `home_mark` caching, encrypted `base:@windows` |
| **[Venus GPU Guests (`docs/venus-guest.md`)](docs/venus-guest.md)** · **[Guest Kernel (`docs/guest-kernel.md`)](docs/guest-kernel.md)** | `gpu-service` Venus Vulkan + Wine/DXVK + KMS path and embedded guest kernel builds |
| **[Native Processes (`docs/processes.md`)](docs/processes.md)** · **[Rust Apps (`docs/rust-apps.md`)](docs/rust-apps.md)** · **[Scheduling (`docs/scheduling.md`)](docs/scheduling.md)** | Ring-3 `W^X+NX` apps, `rust_app` live sandbox/undo (`CRAPP`/`CRDAT`), presentation scheduling |
| **[Source Store (`docs/source-store.md`)](docs/source-store.md)** · **[Build Volume (`docs/build-volume.md`)](docs/build-volume.md)** | Content-addressed `CRANSRC1` snapshots, `x86_64-unknown-cranos` sysroot, `cranos-ld`, inline assembly |
| **[Private Files (`docs/private-files.md`)](docs/private-files.md)** · **[Audio (`docs/audio.md`)](docs/audio.md)** · **[Touchpad (`docs/touchpad.md`)](docs/touchpad.md)** · **[Tasks (`docs/generated-tasks.md`)](docs/generated-tasks.md)** | Encrypted memory, disk fault isolation, Intel HDA + container audio, touchpad gestures, live tasks |

## Build, Boot & Remote Control

> **Dual-boot Windows safety warning**: Shut Windows down completely (`Shift + Shut down` or `shutdown /s /t 0`) before booting CranOS. Windows Fast Startup leaves dirty state on NTFS/exFAT/FAT volumes; CranOS inspects `hiberfil.sys`, volume dirty flags, and `$LogFile` (`windows_disk.rs`) and mounts unclosed Windows volumes **read-only** to prevent data loss.

- **Toolchain**: `.github/workflows/cranos.yml` pins `CRANOS_BUILD_TOOLCHAIN` (nightly with `rust-src` and `x86_64-unknown-uefi`). On x86_64 Linux, `scripts/build.sh` compiles embedded guest tools (`CRANOS_GUEST_TOOLS`), the Linux guest kernel (`CRANOS_GUEST_KERNEL`), and the Windows guest agent (`CRANOS_WINDOWS_AGENT` via MinGW-w64); on other hosts, pass those prebuilt CI artifacts via environment variables.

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
