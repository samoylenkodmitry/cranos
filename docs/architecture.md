# CranOS Architecture

CranOS owns x86_64 bare metal from UEFI onward for the post-ASI era: native applications execute directly on the hardware with full CPU/GPU acceleration, while legacy Linux and Windows programs run inside isolated Zygote containers governed by [the container model](#the-container-model).

## 1. System Layer Overview

```mermaid
flowchart TB
    subgraph L0["1. Firmware and Silicon"]
        UEFI["UEFI Firmware (GOP · ACPI · SMBIOS)"]
        BOOT["cranos-boot (ELF64 · Recovery A / Stable / Candidate B CRANST01)"]
        HW["x86_64 Silicon — AMD Zen / Intel Core · RTX GPU · NVMe/SATA · RTL8168/AX200 MSI · HDA · xHCI · IOMMU"]
    end

    subgraph L1["2. Bare-Metal Rust Kernel and Runtime (cranos-kernel + cranos-runtime)"]
        MEM["Unified FramePool (2 MiB) — Upward Model Arena · Top-Down CoW and Balloon VMs"]
        SCHED["Schedulers — Preemptive Ring-3 Processes · Elastic Shared AP vcpu_pool"]
        HV["Dual-Vendor Hypervisor — AMD SVM + NPT · Intel VT-x + 2 MiB EPT CoW · VirtIO-MMIO"]
        DRV["Pure-Rust Drivers and FS — NVMe/AHCI/xHCI/HDA · NAPI MSI 0x43 TCP/TLS 1.3 · ext4/NTFS/exFAT/FAT32/ISO 9660/OpenZIM"]
    end

    subgraph L2["3. Native Domains and Isolated Zygote Containers"]
        DESK["Native Cranpose Desktop — Files · AI Chat · Kiwix · Hardware Triage · Scoped Portals"]
        USER["Ring-3 User Processes and Drivers — W^X+NX · driver_host + driver_sdk · IOMMU Domains"]
        SELF["Track F Offline Self-Hosting — cargo_pipeline · Ring-3 build.rs Sandbox · cranos-ld · CRNART01"]
        LLM["Native GGUF LLM Engine — GSP-RM 570.144 sm_75 SASS · Qwen4-35B MoE + DFlash2 · AVX2/VNNI"]
        VR["Bare-Metal CranVR Host (v26) — NVENC Video · Stereo OpenXR · Dual Audio"]
        CONT["Zygote Containers (Linux and Windows) — base:@linux / base:@windows · Per-App Windows · CoW Snapshots"]
    end

    UEFI --> BOOT --> HW
    HW <--> MEM & SCHED & HV & DRV
    MEM & SCHED & DRV --> DESK & USER & SELF & LLM & VR & CONT
```

### Boot Pipeline, Clock Calibration & Three-Generation Recovery

CranOS separates interactive desktop readiness (`193 ms` UEFI to first frame on cold hardware boot, `54 ms` kernel interactive phase, `315.4 ms` snapshot store ready; `74–99 ms` fast deferred desktop variant) from secondary discovery (`xHCI`, Wi-Fi firmware, archive scans up to `1.0–1.2 s` `CRANOS_READY`). See [boot timing](boot-timing.md) and [kernel updates](kernel-updates.md).

- **Three-Generation Kernel Safety (`cranos-boot`, `cranos-boot-info`)**:
  - **Recovery A**: immutable kernel embedded inside `dist/cranos.efi`.
  - **Stable**: `STABLE0.{ELF,MET}` / `STABLE1.{ELF,MET}` dual A/B verified banks (`CRANST01` magic + 64-bit generation + image/header SHA-256).
  - **Candidate B**: `CRANOS_B.ELF` + `SLOTB.MET` trial slot debited atomically before entry (`tries=N/N`, up to 128 MiB ELF) and promoted via `POST /boot/promote` only after startup health verification. Failed trials fall back automatically to Stable or Recovery A.
- **Clocks, Timezones & SNTP (`clock_rate.rs`, `unix_clock.rs`, `sntp.rs`, `time_sync_policy.rs`, `time_zone.rs`)**:
  - Core BSP calibrates TSC against the ACPI PM timer to ~20 ppm without discontinuous jumps; saved container VMs carry their snapshot TSC and use hardware TSC scaling (`guest_clock.rs`).
  - `unix_clock` reads RTC read-only (never mutating another OS's hardware clock); `time_sync_policy` enforces monotonic build-time lower bounds, multi-peer SNTP median filtering, smooth `±500 ppm` slew for offsets `<= 500 ms`, airgap NTP blocking, and container resume modes (`FollowHostSmoothSlew`, `ImmediateHostSync`, `FrozenDeterministic`).
  - Default timezone guesses `/etc/localtime` once across ext4/Btrfs/XFS/F2FS if unset and renders against the compiled `time_zones.txt` database without network calls.

### Unified Memory (`FramePool`), Bad-Page Quarantine & Dynamic CPU Pool (`vcpu_pool`)

- **Physical Memory Arena (`frame_pool.rs`, `guest_room.rs`)**:
  - All 2 MiB frames belong to one physical pool: model weights and KV cache grow upward from base, while sparse demand-paged containers, CoW forks, and contiguous IOMMU DMA regions allocate top-down.
  - Default containers specify `ram=0` and `vcpus=0` (`frame_pool::auto_guest_resources`): CranOS assigns a host-scaled virtual E820 ceiling (`(arena / 2).clamp(1 GiB, 8 GiB)`) backed only by an initial `128 MiB` boot window, fault-allocating remaining 2 MiB frames lazily on `VMEXIT_NPF` / EPT violations and reclaiming freed guest memory via `virtio-balloon` (`CRNVTXB1` / VM balloon unmap).
  - Start admission checks active open reserves (`guest_room.rs`), evicts disk-backed prepared copies first, preserves `CRANDSK3` user sessions when possible, and caps concurrent guest tables at 32 running programs (up to 8 with accelerated GPU contexts).
- **Elastic Shared CPU Pool (`vcpu_sched.rs`, `svm_smp/pool.rs`)**:
  - Both Linux and Windows containers execute as preemptive time slices inside `vcpu_pool` across available physical AP cores, never pinning idle physical cores (`1.50 s` aged Windows first frame vs `2.44 s` dedicated-core baseline, `-38.78%`).
  - Idle vCPUs park cleanly; one core holds the next-timer alarm while others sleep on core affinity to keep L1/L2 caches warm.
  - Hybrid GPU+CPU LLM turns reclaim only *idle* AP workers non-blockingly (`LlmComputePoolClaim`) and yield cores immediately when live container demand rises (`#715`).
- **Idle Memory Diagnostics (`memory_check.rs`, `bad_memory.rs`)**:
  - Ten seconds after boot, idle cores test free 2 MiB frames with cache-bypassing patterns (pausing immediately on guest, disk, audio, VR, or battery activity). Faulty pages are excluded for the session and logged by SMBIOS DIMM identity in `CRANMEM.DAT` (up to 64 ranges / 4,096 pages) so `cranos-boot` withholds them before handoff on subsequent boots.

## 2. Shared GPU Arbiter & Concurrent Acceleration

### Shared GPU

CranOS must run bare-metal local LLM inference simultaneously beside accelerated Venus/Vulkan Linux containers, Windows containers, CranVR streaming, and native desktop composition without rebooting or memorizing a "last GPU user" preference (`gpu_startup_policy.rs`, `gsp_autostart.rs`).

```mermaid
flowchart LR
    UI["Cranpose Desktop — DMA Dirty-Rect / Aurora"] --> ARB
    VENUS["Container Venus Clients — Per-App Vulkan Contexts"] --> ARB
    VR["CranVR Host — Hardware NVENC Streams"] --> ARB
    LLM["Native Local LLM — Qwen4-35B + DFlash2 / Bf16_V21 · Non-Blocking Fence Poll"] --> ARB

    ARB["GPU Mode and Queue Arbiter (gpu_startup_policy · gpu_queue_arbiter · shared_gpu_service / native_gsp · Thermal Hold 88C)"]

    ARB -->|"Shared AMD-Vi gpu-service (KMS + Venus + NVENC + cranos_compute_worker)"| GPU["Physical GPU — RTX 2070 sm_75 · HAL sm_86/sm_89 Ready"]
    ARB -->|"Native-Only / Recovery: Bare-Metal GSP-RM 570.144"| GPU
```

- **Capability-Driven Ownership (`gpu_startup_policy.rs`, `gsp_autostart.rs`)**:
  - On hosts with `>= 16 GiB` RAM, AMD-Vi IVRS, and verified `gpu-service` assets, CranOS brings up `gpu-service` asynchronously off Core 0 (`0 ms` desktop frame block). `gpu-service` owns KMS display scanout, Venus Vulkan contexts for containers, and hardware NVENC for CranVR, while [`cranos_compute_worker.c`](../scripts/gpu_service/cranos_compute_worker.c) grants CranOS an isolated compute+copy channel over AMD-Vi-mapped model weights (`nvgpu_card.rs`).
  - On hosts lacking `gpu-service` or AMD-Vi (or configured `NativeOnly`), bare-metal `nvgpu` boots GSP-RM `570.144` directly (`GSP.TRY` crash guard) and runs `sm_75` compute and 2D-pitch DMA copy into GOP VRAM.
  - Launching a Venus app when native GSP holds the card migrates inference transparently to `shared_gpu_service`; neither launch order is privileged.
- **Non-Blocking Dense Inference & Frame Deadlines (`llm_session.rs`, `nvgpu_llm.rs`, `nvgpu_qwen4.rs`, `nvgpu_dflash2.rs`)**:
  - Dense models (`Bf16_V21` `Q8_0`, `ZeroApp-2B` `Q8_0`) and hybrid `Qwen4-35B-A3B` (`40`-layer LFU-LRU expert cache + `DFlash2` drafter + AVX2/AVX-VNNI CPU workers) submit bounded work chains and poll fences asynchronously across desktop passes (`9755465cc` / `#813`).
  - Result: Core 0 services desktop UI (`12.3 ms` median max frame pause alongside two moving WebGL windows) and guest NVMe reads (`0.10–0.11 ms/read`, `1.64 s` concurrent Windows launch) without stalling on multi-millisecond GPU waits.
  - Async model unload (`SharedCardLeaveJob`) keeps `MODEL_ARENA` pages locked until both GPU unmap and AMD-Vi `ReadWindow` teardown confirm.
- **Thermal Protection & Parked GPU Workers (`power.rs`, `gpu_bridge/parking.rs`)**:
  - EC/GPU thermal polling pauses new model compute submissions at `>= 88 C` and resumes at `<= 85 C` without suspending interactive UI or container Vulkan queues (`inference.gpu_cooling` telemetry).
  - Closed Venus apps can park their Vulkan worker in `gpu-service` with a single-use host token (never exposed to the guest) so restoring the app reattaches live GPU objects until LRU eviction or service shutdown.
- **Multi-Arch HAL (`gpu_hal_arch.rs`, `gpu_hal.rs`)**:
  - Pure-safe `cranos_runtime::gpu_hal_arch` validates and encodes `QMD v03_00` (`sm_86` Ampere `0xC7C0`, `sm_89` Ada `0xC9C0`), `0xC7B5` DMA copy streams, and `0xC56F` GPFIFO packets alongside Turing `sm_75` (`QMD v02_03`, `0xC5C0`), audited via `scripts/audit_sass.py` and `GET /gpu/hal/status`.

## 3. Zygote Container Model & Session Lifecycle

### The container model

CranOS adapts Android's Zygote model to x86_64 virtualization: **an empty container is a valid starting point**, booted and checkpointed once on NVMe so every legacy app click skips guest OS boot.

```mermaid
flowchart TD
    PREP["Cold Boot Once per Guest Update — base:@linux (CRANSNP1) · base:@windows (AES-256 sealed.rs)"]
    STORE["Persistent NVMe Store — vol0:/cranos/snapshots.img (CRANDSK3 + A/B CRANIDX1)"]
    REQ["App Launch Request (app_catalog_policy)"]
    FORK["CoW VM Fork (8–28 us SVM / 103 us VT-x) — Attach RO App Image + Scoped Home"]
    GROUP["Compatible Running Group (NamedGroup or Shared Pool)"]
    WINS["Separate Native Desktop Window per App — Unified Chrome · VFS2 / Clipboard / DND / URL"]
    HIB["Close Window (14–23 ms) — Hibernate App + Container (CRANDSK3 LZ4)"]
    QUIT["Quit App — End Process · Preserve Persistent Home"]

    PREP --> STORE
    STORE -->|"Fork new instance"| FORK
    STORE -->|"Resume kept session"| WINS
    FORK --> WINS
    REQ -->|"DedicatedIsolated / No Match"| FORK
    REQ -->|"Reuse Compatible Group"| GROUP
    GROUP -->|"Spawn app with own WindowSlot"| WINS
    WINS -->|"Close one sibling"| GROUP
    WINS -->|"Close last normal window"| HIB
    HIB --> STORE
    WINS -->|"Quit"| QUIT
```

| State | Lifetime & Scope | Key Code |
| :--- | :--- | :--- |
| Container | Dedicated per app or shared user group; binds runtime, image, home, and explicit grants (zero app-name special cases). | [`app_catalog_policy.rs`](../crates/cranos-runtime/src/app_catalog_policy.rs), [`app_model.rs`](../crates/cranos-runtime/src/app_model.rs) |
| Common Base Snapshot | Single booted Linux (`base:@linux`) and encrypted Windows (`base:@windows`) stored on NVMe; zero app images attached. | [`linux_base.rs`](../crates/cranos-kernel/src/svm/linux_base.rs), [`windows_base.rs`](../crates/cranos-kernel/src/svm_uefi/windows_base.rs) |
| Background Prepared App | Headless pre-launch to first painted pixel during idle intervals; silent (no window, audio, mic, or network). | [`prepare.rs`](../crates/cranos-kernel/src/prepare.rs) |
| Kept App Session | Hibernated app + container state packed into `CRANDSK3` (`LZ4` + SHA-256) for `60–97 ms` warm resume across reboots. | [`vm_snapshot_host.rs`](../crates/cranos-kernel/src/vm_snapshot_host.rs), [`vm_snapshot_store.rs`](../crates/cranos-kernel/src/vm_snapshot_store.rs) |

**Non-Negotiable Architecture Rules:**

1. **Native first**: CranOS native apps (`cranos-user`, `rust_app`, Cranpose UI) execute directly on hardware; containers exist purely for legacy Linux and Windows compatibility.
2. **Every legacy app runs in a container**: Linux apps, AUR/Arch packages, Steam/Wine prefixes, and Windows apps each execute inside a Zygote-forked VM (`DedicatedIsolated`, `NamedGroup`, `AnyRunningCompatible`, or `EphemeralDisposable`).
3. **Every launch starts from a ready state**: Launches reuse a compatible running group, fork `base:@linux` / `base:@windows`, or resume a kept session — never cold-booting a guest OS on user click when a valid base exists.
4. **Background preparation precedes the click**: Common bases rebuild once per guest kernel/tools update; individual installed apps pre-prepare silently while the user is idle (`>= 10 s` idle, sufficient free RAM).
5. **Independent per-app lifecycle and windows**: Closing an editor in a shared container leaves sibling viewers active; closing the last window hibernates (`Continues later`) in `14–23 ms` while `Quit` discards RAM snapshots (`Keep memory off` wipes freed blocks). Homes survive both unless temporary.
6. **Zero host-Linux runtime dependency (`own_system`)**: CranOS must never mount an installed host Linux distribution (e.g., Arch Linux) as container root or enter it with `chroot`. Installed Linux partitions may only store CranOS files under `cranos/`, plus a one-time `/etc/localtime` and keyboard-layout hint at initial setup.
7. **Windows storage and prewarmed base alignment**: An installed Windows volume may supply storage and read-only base backing for `base:@windows` (CoW writes kept in a separate ephemeral/encrypted layer), subject to hibernation/Fast Startup read-only safety checks.
8. **Symmetric Linux & Windows lifecycle**: Both container OS families honor unified window controls, `vcpu_pool` slicing, and stored-template validation rules.
9. **Strictly app-agnostic controls**: Window chrome, tiling, resize, clipboard policy, file intents, and container grouping derive strictly from declared capabilities (`ContainerIsolationSpec`, `AppDescriptor`) — never from binary names, package names, or window titles.

### Application routing

The desktop treats container and native windows uniformly via [`applications.rs`](../crates/cranos-kernel/src/applications.rs), [`zygote_bridge.rs`](../crates/cranos-kernel/src/zygote_bridge.rs), and [`win_agent_host.rs`](../crates/cranos-kernel/src/win_agent_host.rs):

- Each running app receives a distinct `WindowSlotId` and input/presentation stream even when sharing a `ContainerInstanceId`.
- Focus, minimize, close, quit, clipboard gate, and drag-and-drop grants bind to immutable launch/window IDs rather than mutable titles.
- Background preparation (`prepare.rs`) intercepts clicks mid-prepare cleanly if settings match, or tears down and launches cleanly under updated grants.

#### How CranOS shares Linux

[`base:@linux`](../crates/cranos-kernel/src/svm/linux_base.rs) boots the embedded guest kernel + [`cranos_snap_wait.c`](../scripts/linux_app/cranos_snap_wait.c) once and freezes prior to mounting any app disk or host home. Each fork maps read-only 2 MiB leaves (copying only written pages), reseeds guest entropy via CPU/firmware/event timing (`entropy.rs`), attaches the app's read-only ext4 image + scoped workspace/home, and launches `/mnt/apps/<program>.sh` inside a fresh container namespace. Changing the guest kernel or tools invalidates and rebuilds `base:@linux`; adding or updating user apps leaves it intact.

### How container memory persists (`CRANSNP1` / `CRANDSK3` / `CRANIDX1`)

```mermaid
sequenceDiagram
    participant U as User / Cranpose
    participant H as Hypervisor Host (svm_smp / vtx)
    participant S as Store (vol0:/cranos/snapshots.img)
    participant G as Guest (cranos_snap_wait + wl_headless/x11)

    Note over U,G: Hibernate on Close (14–23 ms UI disappearance)
    U->>H: Close last app window
    H->>G: HC_SNAPSHOT_POLL -> hibernate
    G->>G: SIGSTOP app -> SIGKILL gpu child -> unbind virtio_gpu -> sync()
    G->>H: VMMCALL HC_SNAPSHOT_READY
    H->>H: Quiesce vCPUs (preserve VMCB_EVENTINJ), take ownership of 2 MiB chunks
    H-->>S: Multi-core LZ4 pack (8 x 256 KiB) + SHA-256 -> NVMe write -> A/B CRANIDX1 flip

    Note over U,G: Instant Resume (60.8 ms warm / 64.7 ms post-reboot)
    U->>H: Launch app
    H->>H: Verify image fingerprint, vCPU count, and home_mark digest
    H->>H: Fork RO leaves (8–28 us), re-inject VMCB_EXITINTINFO on CoW faults
    G->>U: SIGHUP -> HC_PRESENT_XRGB cached frame -> SIGCONT app
```

- **Formats & Integrity**:
  - `CRANSNP1` v4/v5 manifests bind exact ext4 image UUID/superblock SHA-256, memory size, vCPU count, shared-group app table, and `home_mark` fingerprint (forcing a safe cold launch if an external OS touched a home folder).
  - `CRANDSK3` packs 2 MiB frames as eight `256 KiB` LZ4 sub-chunks (eliding zero sub-chunks) authenticated per chunk by SHA-256 inside alternating atomic `CRANIDX1` A/B directory banks on `vol0:/cranos/snapshots.img`.
  - When a CranOS lock-screen password is set, `CRANDSK3` and stored Windows (`sealed.rs` AES-256) encrypt payloads on disk and scrub unencrypted old free blocks (`wipe.rs`).
- **Architectural Hypervisor Correctness Invariants**:
  - **`VMCB_EXITINTINFO` re-injection**: Any CoW write `VMEXIT_NPF` occurring while hardware event delivery hits a read-only guest stack re-injects `VMCB_EXITINTINFO` (`0x088`) into `VMCB_EVENTINJ`.
  - **Pre-DMA/hypercall privatization**: Host-to-guest copies (`HC_NET_RECV`, `HC_VFS_RO`, `HC_CLIPBOARD_GET`, `HC_ZYGOTE_RECV`) privatize target CoW chunks before writing.

## Implementation gaps

Tracked on [Issue #415](https://github.com/samoylenkodmitry/cranos/issues/415) (`own_system` left entries track remaining host fallbacks):

- **GPU-service guest kernel & asset independence**: `gpu-service` and direct-GPU passthrough guests still fall back to `/boot/vmlinuz-linux-lts` when embedded service assets or firmware files (`cranos-kernel/src/{svm.rs, ring0.rs, wifi/firmware.rs, hwids.rs, wgpu_custom.rs}`) are not self-contained.
- **Cold-read latency & auto-grow limits**: Automatic `snapshots.img` creation caps initial creation at 8 GiB (`snapshot_store_init.rs`, extended cooperatively via `grow.rs`); cold template loading from disk targets `< 200 ms`.
- **Windows multi-session parity**: Only one Windows container runs concurrently today (`base:@windows`), container delta layers discard on close unless persisted, and Windows prepares again after clean restart or firmware-key transitions without a password.
- **Apps with arbitrary mounts or unparkable GPUs**: Containers using arbitrary granted host folders, unsupported Btrfs/XFS/F2FS persistent `home_mark` restarts, or apps keeping active unparkable GPU handles fall back to fresh cold launch instead of full snapshot hibernate.
- **Hardware TPM binding**: Without a CranOS user password, the stored Windows AES key resides in a UEFI firmware variable (`board_key.rs`); TPM PCR sealing is the remaining hardware hardening step (`measured_boot_policy.rs`).
- **Title-less close & metadata hygiene**: Client-drawn in-app close buttons bypass desktop hibernate prompts (`Continues later`) and behave as immediate exits; legacy `build.py` host-scraping helpers remain for developer convenience while `arch_pkg.py` and in-OS `App Installer` build clean standalone packages.

## 4. Dual-Vendor Hypervisor (AMD SVM + Intel VT-x) & Interrupt Networking

CranOS executes bare-metal Type-1 VMs natively on both major x86_64 virtualization extensions:

| Feature | AMD SVM + NPT (`svm.rs`, `svm_smp.rs`, `npt.rs`) | Intel VT-x + EPT (`vtx.rs`, `vtx_ept.rs`, `vtx_*.rs`) |
| :--- | :--- | :--- |
| CPU Virtualization | `VMRUN`, `VMCB` state/MSR/IO bitmaps, `VMCB_EXITINTINFO` re-injection | Fault-safe `VMXON`/`VMCS` (`IA32_VMX_TRUE_*`), per-AP `VPID` isolation, preemption timer |
| Paging & CoW | 4-level Nested Page Tables, 2 MiB leaves, `8–28 us` CoW fork | 4-level `EptTable`, 2 MiB hugepages (`137.1x` setup speedup, lazy 2M->4K CoW split), `103 us` fork |
| SMP & Interrupts | Multi-core `vcpu_pool` for Linux and Windows containers | `VtxVirtualLapic` + `VtxVirtualIoapic` (24 pins) + `VtxAcpiTables` + simultaneous dual-AP 2-vCPU Linux SMP |
| VirtIO & Persistence | VirtIO-MMIO blk/net/console/balloon/vsock, `CRANSNP1`/`CRANDSK3` | `VtxVirtio{Blk,Net,Input,Fs,Snd,Gpu,Balloon}`, `VtxPciEcam`, `CRNVTXP1` cold reload (`9.26x`), `CRNVTXB1` (`16 MiB` reclaim in `256 us`) |
| IOMMU Passthrough | AMD-Vi (`iommu.rs`) device quarantine & `ReadWindow` guards | VT-d reserved PCI domain validation (`iommu_domain.rs`) |

- **Zero-Poll Interrupt-Driven Networking (`net_irq.rs`, `idt.rs`, `net.rs`, `wifi/ax200.rs`)**:
  - Wired **Realtek RTL8168**, **Intel E1000e**, and wireless **Intel Wi-Fi 6 AX200** share host IDT vector `0x43` (`NET_RX_IRQ_VECTOR`) via PCI MSI (`cap_id = 0x05`, disabling MSI-X and setting PCI `INTx Disable`).
  - During active traffic and bursts, hardware RX interrupts stay **masked** (`0` IRQ storms). Right before Core 0 sleeps (`HLT`/CC6), `arm_for_idle` unmasks RX (with `64 us` hardware coalescing on AX200) and double-checks RX descriptor/ring state to catch packets arriving inside the race window — cutting idle wakeup deltas to **`-0.075 ms`** (RTL8168) and **`+0.304 ms`** (AX200) with clean ACPI S3 restore.

## 5. CranVR Streaming & Capability-Isolated Desktop Policies

```mermaid
flowchart LR
    Q3["Meta Quest 3 Client — CranVR Protocol v26 (Wi-Fi / USB)"] <-->|"UDP Video · Dual Audio · 6DoF Pose/Haptics"| HOST["CranOS CranVR Host — vr_host.rs · capture_pipeline.rs"]
    HOST <-->|"VR-Bus + Hardware NVENC"| GSVC["gpu-service (RTX GPU) — Venus Vulkan + NVENC Encoder"]
    GSVC <-->|"Venus + Shared dmabuf"| GAME["Steam / Wine + DXVK Container — BasaltVR OpenXR / OpenComposite"]
```

- **CranVR Streaming & Captures (`vr_host.rs`, `capture_pipeline.rs`)**: Bare-metal CranVR `v26` streams virtual desktops and OpenXR/SteamVR games with DXVK shared-buffer/image-name hooks, while `capture_pipeline` binds VR captures directly to HMD eye views (`VrEyeView`) with hardware redaction masks and CRC32 `CRNCAP01` persistence (`Pictures/Screenshots`, `Videos/Recordings`).
- **Pure-Safe Security & Routing Brokers (`cranos-runtime` `#![forbid(unsafe_code)]`)**:
  - **`container_mount_policy.rs`**: Default-deny canonicalizer for bind mounts and single-file/dir portals (`/run/cranos/portals/<id>`), blocking traversal, symlink escape, and prefix collisions.
  - **`dnd_transfer_policy.rs` (`CRNDRG01`) & `url_scheme_router.rs` (`CRNURL01`)**: Generation-checked hovered-only DND grants with ELF/PE/shebang magic-byte vs MIME verification and Bidi RLO guards; lock-screen/airgap-gated URL routing blocking `file:`/`javascript:`/`data:`/`vbscript:` and popup bombs.
  - **`usb_device_policy.rs` (`CRNUSB01`)**: Lock-screen BadUSB quarantine for newly attached untrusted USB devices, exclusive single-owner container passthrough leases (forbidding `HidKeyboard`/`Hub` capture), and camera/mic kill-switches.
  - **`llm_agent_sandbox.rs`**: Monotonic prompt-injection taint latching preventing untrusted web/file content from invoking security-critical tools without owner confirmation.

## 6. Storage, Host VFS Grants & Clipboard Gate

```mermaid
flowchart LR
    APPS["Containers and Native Apps — Scoped VFS2 · USB Files · Open File Intents"]
    GATE["Host Policy Gate — vfs_bridge · container_mount_policy · home_mark · windows_disk · clipboard"]

    subgraph ISO["Storage Isolation Domains"]
        KERN_FS["Kernel Pure-Rust Read/Boot Paths — NVMe Writeback · FAT32 Write Queue · ext4 / NTFS / exFAT / ISO 9660 / OpenZIM"]
        SVC["storage-service Micro-VM — Cooperative Bell Wait · Write FUSE Homes · Multi-FS Journal"]
        STICKS["Per-Stick Isolated VM (<=256 MiB) — No Network · Single-USB Block Access Only"]
    end

    HW["NVMe · AHCI SATA · USB Mass Storage"]

    APPS <-->|"HC_VFS_RO / 0-Alloc VFS2"| GATE
    GATE <--> ISO
    ISO <--> HW
```

- **Pure-Rust NVMe & Boot Atomics (`nvme.rs`, `fat32.rs`, `write_queue.rs`)**:
  - Direct NVMe writeback (`2.9–3.1 GiB/s` `ext4` read) honors `VIRTIO_BLK_F_FLUSH` barriers, coalesces Core 0 writes, and serializes ESP mutations (data + both FAT tables + flush + directory update + flush) so power loss never leaves half-written boot or settings state.
  - Claimed blocks for `snapshots.img` and loop home images cannot be rewritten through `storage-service` (`fault` read-only protection prevents journal/raw-extent corruption).
- **Cooperative Storage Service & Folder Homes (`storage_bridge.rs`, `vfs_bridge.rs`, `vfs_ro.c`, `guest_bell.rs`)**:
  - Starts on demand without slowing desktop frame readiness; sleeps via `/dev/hvc0` doorbell wakeups (`0` idle spin), recovers transparently up to 3 crashes in 10 minutes (`EIO` on un-synced dirty file descriptors), and executes direct guest-core RPCs with Core 0 fallback for slow disks.
  - Folder homes use a bounded `1.5 s` FUSE write cache inside single-writer containers while `fsync`, `close`, hibernate, and app exit (`OP_SYNC_VOLUME`) flush durably to disk (`home_mark` validates directory digests on resume).
  - Unlinked-while-open files persist cleanly via `.cran-save-open` inside homes/mounts without exposing host paths.
- **Windows Disk Safety & USB Stick Isolation (`windows_disk.rs`, `sticks.rs`, `clipboard.rs`)**:
  - Inspects `hiberfil.sys`, dirty flags, and `$LogFile` before mounting NTFS/exFAT/FAT; hibernated/Fast-Startup/unclean volumes stay strictly **read-only**, and homes residing on them fail closed with a clear plain-language prompt offering a temporary session.
  - Each USB flash drive opens on demand inside its own networkless `<= 256 MiB` storage VM (max 4 active; hub hotplug events run asynchronously without blocking desktop frames).
  - Clipboard history flows Container -> CranOS automatically, while CranOS -> Container paste defaults to explicit manual **Paste Clip** confirmation unless toggled per container.

## 7. Native Applications, Track F Self-Hosting & Ring-3 Isolation

```mermaid
flowchart TB
    SRC["CRANSRC1 Offline Source Store + build-volume Sysroot"] -->|"Verified SHA-256"| PLAN["cargo_graph Planner — Host/Target Split · Topological Waves"]
    PLAN -->|"Build scripts / proc-macros"| SB["ProcMacroSandbox (Ring-3) — Strict Directive Filter · Quotas"]
    PLAN & SB -->|"rustc x86_64-unknown-cranos + asm-kit"| OBJ["Object and Archive Layer — elf_archive (.rlib/.a)"]
    OBJ -->|"cranos-ld / elf_link + CRNART01 Cache"| ELF["Linked Static ELF64 Binary"]
    ELF -->|"elf_loader_policy (W^X · Guard Pages · ASLR)"| EXEC["Isolated Ring-3 Execution"]
    EXEC --> UAPP["Ring-3 User Apps — cranos-user · cranos-hosted · rust_app"]
    EXEC --> UDRV["Ring-3 Driver Host (driver_host + driver_sdk) — IOMMU Domains · GrantTable · 0-Alloc Syscalls"]
```

- **Ring-3 User Processes (`cranos-user`, `cranos-hosted`, `rust_app`)**:
  - Separate ELF64 binaries execute inside private PML4 `W^X+NX` spaces over `INT 0x81`, with preemptive LAPIC slicing, bounded input/audio queues, capability-scoped storage grants, and Cranpose surface bindings (`cranos-window`).
  - `rust_app` (`generated-tasks.md`, `rust-apps.md`) stages LLM-generated or edited Rust mini-apps in an isolated Ring-3 sandbox (parse + preview + schema migration check), commits code+state atomically (`CRAPP`/`CRDAT`), and supports 1-step `Undo` restoring both prior code and data.
- **Track F Linux-Free Toolchain (`cargo_pipeline.rs`, `cargo_graph.rs`, `proc_macro_sandbox.rs`, `elf_archive.rs`, `elf_link.rs`, `elf_loader_policy.rs`, `tools/native-rustc`)**:
  - Plans offline multi-crate workspaces from `Cargo.lock`/`Cargo.toml`, isolates `build.rs` and proc-macros in Ring-3 with allowlisted `cargo::` directives, archives/links `.rlib` objects natively via pure-Rust `elf_link` (`cranos-ld`) with zero `ld`/`lld`/`gcc`, validates `W^X`/guard pages/ASLR via `elf_loader_policy`, caches outputs under SHA-256 + CRC32-verified `CRNART01`, and executes the resulting binary directly in Ring-3 with **`0` Linux guest launches** (`POST /build/cargo_pipeline/probe`).
- **Capability-Isolated Ring-3 Drivers (`driver_host.rs`, `driver_sdk.rs`, `iommu_domain.rs`)**:
  - Native user-space PCI/USB/block/GPU/network drivers (`virtio_blk_driver`, `virtio_gpu_driver`, `igb_driver`) run in Ring-3 with kernel-mediated `GrantTable` capabilities revoked unconditionally on exit, fault, or timeout.
  - PCI DMA capabilities fail closed unless backed by a hardware IOMMU isolation domain (`iommu_domain.rs`). Inline `PciBarTable`, stack `INT 0x81` `SYS_DRV_OP` buffers, and `4 KiB` batched VirtIO-GPU uploads deliver `3.72x` syscall speedup (`0` steady-state heap allocations) and `16x` fewer Ring-3 traps per frame.

## 8. Workspace Crates, Tools & Key Scripts

| Path | Responsibility |
| :--- | :--- |
| `crates/cranos-boot` | Stage-1 UEFI loader, 1 GiB / 2 MiB identity+high-half mapping, Slot A/B/Recovery (`CRANST01`) |
| `crates/cranos-boot-info` | Shared boot ABI structs (`CRANTSC2`, `CRANPCI1`), `bad_memory`, `board_key`, A/B slot digests |
| `crates/cranos-runtime` | `#![no_std]` pure-safe OS logic: `frame_pool`, `vcpu_sched`, `vm_snapshot`, `gpu_hal_arch`, `cargo_pipeline`, `driver_sdk`, `iommu_domain`, `net_irq`, `vfs_bridge`, `capture_pipeline`, `vtx_*`, policy brokers |
| `crates/cranos-kernel` | Ring-0 bare-metal OS: `svm`/`svm_smp`/`npt`/`iommu`, `vtx`, `nvgpu*`, `gpu_bridge`, `nvme`/`ext4`/`ntfs`/`exfat`/`fat32`/`iso9660`/`zim`, `net`/`wifi`/`vr_host`, `driver_host`, `build_service`, Cranpose desktop/shell |
| `crates/cranos-llm` | `#![no_std]` GGUF v2/v3 parser, tokenizers, AVX2/AVX-VNNI CPU kernels, RoPE/quantization math |
| `crates/cranos-user` & `crates/cranos-hosted` | Ring-3 user-space PAL (`INT 0x81`), drivers (`virtio_*`, `igb_driver`), `cranos-ld`, standalone test apps |
| `crates/cranos-window` & `crates/cranos-shell` & `crates/cranos-web-time` | Cranpose window/input/surface ABI, fonts/desktop shell assets, `no_std` monotonic web-time shim |
| `tools/` | `cranos-win-agent` (Windows seamless window/clock/look agent), `native-rustc` (hosted compiler/assembler), `wgsl2spv` |
| `scripts/linux_app/` & `scripts/gpu_service/` & `scripts/storage_service/` | Isolated Zygote guest builders (`build.py`, `arch_pkg.py`, `pkgbuilder.sh`, `wl_headless.c`, `x11.c`, `vfs_ro.c`), `gpu-service`, `storage-service` |
| `scripts/*.sh` & `scripts/*.py` | `build.sh`, `run-qemu.sh`, `make_usb_image.py`, `audit_sass.py`, `check_kernel_atomics.py`, `test_vtx_boot.py`, `test_native_linker_boot.py` |
