# CranOS Architecture

CranOS owns the x86_64 hardware from UEFI onward. The goal for the post-ASI era is to let each person write native software that uses the hardware directly. Legacy Linux and Windows apps fill gaps until a native app exists. The [container model](#the-container-model) applies to every legacy app. The [shared GPU](#shared-gpu) serves the offline model and accelerated windows.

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
  - Default containers specify `ram=0` and `vcpus=0` (`frame_pool::auto_guest_resources`): CranOS assigns a host-scaled virtual E820 ceiling (`(arena / 2).clamp(1 GiB, 8 GiB)`) backed only by the 2 MiB frames of its start tables, kernel and first files, fault-allocating remaining 2 MiB frames lazily on `VMEXIT_NPF` / EPT violations and reclaiming freed guest memory via `virtio-balloon` (`CRNVTXB1` / VM balloon unmap).
  - Start admission checks active open reserves (`guest_room.rs`), evicts disk-backed prepared copies first, preserves `CRANDSK3` user sessions when possible, and caps concurrent guest tables at 32 running programs (up to 8 with accelerated GPU contexts).
  - A Linux program that needs a block [stands still](../crates/cranos-runtime/src/guest_memory_wait.rs) when less than 64 MiB are free. The devices of the programs and the services of CranOS use this reserve. A disk request without memory for its answer stays in the queue. A call into CranOS runs again after the wait. The desktop names the program after half a second and offers "End It". The program goes on by itself as soon as 80 MiB are free. A program that the person ends can use the first half of the reserve, because its end frees memory. A program that CranOS only prepares ends instead.
  - The storage service stands still when less than 48 MiB are free. It then keeps its volumes and the open files of the programs, and its [clock for the time limits](../crates/cranos-runtime/src/guest_memory_wait.rs) stops in this time. Its processors look for memory each 5 ms, because the desktop can wait for an answer of the service. A request that holds a processor of CranOS until its answer fails when the pause is 3 s old. A program that runs on its own processors asks in this way. All other requests wait. After 3 s CranOS tells the person that the memory is full. An eject and a restart do not wait for the end of the pause, because the service then uses the memory down to 32 MiB. The service leaves the last 48 MiB to the programs that end and to the graphics service. "End It" takes 0.2 s in the pause. A normal Quit takes 30 s, with and without this pause (emulator only, `scripts/test_storage_rest_boot.py`, cases `full` and `eject`). The graphics service still ends without a free block.
- **Elastic Shared CPU Pool (`vcpu_sched.rs`, `svm_smp/pool/`)**:
  - Both Linux and Windows containers execute as preemptive time slices inside `vcpu_pool` across available physical AP cores, never pinning idle physical cores (`1.50 s` aged Windows first frame vs `2.44 s` dedicated-core baseline, `-38.78%`).
  - Idle vCPUs park cleanly; one core holds the next-timer alarm while others sleep on core affinity to keep L1/L2 caches warm.
  - Hybrid GPU+CPU LLM turns reclaim only *idle* AP workers non-blockingly (`LlmComputePoolClaim`) and yield cores immediately when live container demand rises (`#715`).
### Memory with a fault

The [memory check](../crates/cranos-kernel/src/memory_check/mod.rs) starts ten seconds after boot. An idle core tests free memory in blocks of up to 2 MiB. The check yields to guest work, disk access, audio and VR. It pauses on battery power. The [test logic](../crates/cranos-runtime/src/memory_check.rs) requires a mismatch on two passes before it marks a page bad. The guest allocator excludes the whole affected frame for this boot.

The [fault list](../crates/cranos-boot-info/src/bad_memory.rs) in `CRANMEM.DAT` identifies the memory modules and holds up to 64 ranges and 4,096 pages. The loader tries to reserve the listed pages before loading the kernel. It ignores a damaged list or a different set of modules. Diagnostics and `GET /health` report faults and any listed pages still in use. The [emulator test](../scripts/test_bad_memory_boot.py) changes a bit from outside the guest.

**Limits.** The check misses pages already in use by the firmware, loader, kernel or an app. An intermittent fault can pass. The firmware may refuse a reservation. A full list cannot record an additional range or pages beyond its capacity. CranOS excludes those extra bad pages only until the next power-on.

## 2. Shared GPU Arbiter & Concurrent Acceleration

### Shared GPU

One driver must serve the offline model and accelerated windows on the same card. CranOS keeps the model engine on the host. The user can launch either client first without a reboot. The [startup policy](../crates/cranos-runtime/src/gpu_startup_policy.rs) uses current capabilities and the user's explicit setting. It must never choose an owner from the last use of the card.

```mermaid
flowchart LR
    Desktop["Desktop and display"] --> Driver["One driver and one VRAM budget"]
    Apps["Container graphics contexts"] --> Driver
    Video["CranVR video encoder"] --> Driver
    Model["CranOS offline model"] --> Compute["Private compute and copy queues"]
    Compute --> Driver
    Driver --> GPU["Physical GPU"]
```

**Scheduling.** The driver must reserve time and memory for the display and active windows. The model can use spare capacity. The host must bound outstanding compute work and release cached experts only after their copy and compute fences complete. A pause must preserve the conversation and let windows keep drawing. The driver must never reset the card to pause the model.

### Current GPU support

The automatic policy prefers `shared_gpu_service` on supported hosts with at least 16 GiB of RAM, the service image and IOMMU support for passthrough. The service runs the NVIDIA driver for KMS display, Venus graphics and NVENC. The [compute worker](../scripts/gpu_service/cranos_compute_worker.c) gives the [host](../crates/cranos-kernel/src/nvgpu_card/mod.rs) private queues. The IOMMU grants read access to the model weights. Asynchronous unload keeps those pages reserved until the GPU and IOMMU confirm removal of the mappings.

The native path (`native_gsp`, GSP-RM 570.144) supports local compute and desktop composition on the RTX 2070. The native path also serves machines without the shared service. Venus still requires the service. A change of driver can require a new model upload. CranOS refuses to stop a service that owns the display because a PCI function reset can blank the panel. The [GPU command formats](../crates/cranos-runtime/src/gpu_hal_arch.rs) cover more architectures than the hardware tests below.

The [model session](../crates/cranos-kernel/src/llm_session/mod.rs) submits dense model work and checks completion on later desktop passes. The desktop can serve guest disk reads between checks. Cancellation retains the in-flight graph until the GPU finishes. The native compositor and model have separate completion words. [PR #813](https://github.com/samoylenkodmitry/cranos/pull/813) covers the dense path. Hybrid inference and draft decoding need separate measurements.

A normal pause retains the model cache. A loss of GPU state may require a rebuild from the exact committed token IDs and pending sample. Replay must never send text twice or repeat a tool call. A session that requires the GPU must report an error if it loses acceleration. A session that allows CPU fallback can rebuild on the CPU.

The thermal guard pauses new model batches at 90 °C and clears the hold at 85 °C. The controller of a laptop gives the temperature, a new value each 5 s. Under Linux the driver of NVIDIA reduces the clock from 87 °C on. With quiet fans it held the test laptop between 88 and 90 °C. CranOS keeps the clock and lets the model rest for some milliseconds between two tokens instead. Each value of 89 °C takes 15 % from its share of the time, and a value of 90 °C takes 30 %. The share stays at 88 °C, and a cooler value gives 5 % back. The share stays between 20 and 100 %. The sensor in the card itself misses the fast part of the heat. On the test laptop it gave 4 °C less than the controller at rest and 11 °C less at full work. So CranOS uses it only in a computer without a controller, and adds 11 °C. A missing reading keeps the previous state. A manual pause stays in effect until the user resumes. The desktop still accepts input and cancellation. The health endpoint reports `inference.gpu_cooling`, `model_share_percent` and `model_rests_ms`. An in-flight batch can raise the temperature after a sample. The log names the begin and the end of each pause.

### GPU state in a stored container

A portable snapshot contains no live GPU addresses. An app must release its GPU objects before a save that has to survive power loss. The [graphics bridge](../crates/cranos-kernel/src/gpu_bridge/parking.rs) can retain a worker and its Vulkan objects in a running service after all fences complete. A single-use host token binds one saved session to that worker. Eviction or a service restart invalidates the token. Neither common guest snapshot may depend on a parked worker.

### Shared GPU verification

The [hardware run at `9755465c`](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088752745) used one RTX 2070. The shared service ran a 2B model and a moving Linux Venus window in both launch orders. The window recorded 112 and 210 commits during the respective replies. The longest desktop pause was 10.85 ms. A new question succeeded after cancellation. A separate native boot completed 284 tokens during window movement. The [earlier switch test](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088323884) measured peak desktop pauses of 10.888 and 7.191 ms during unload. These times measure desktop responsiveness. Full resource release can take longer.

The following probes start new conversations on a physical CranOS test machine. The tester uses disposable sessions and moving windows. The tester takes model indices from `/models` and surface IDs from `/vm/window`.

```sh
python3 scripts/capture_shared_gpu.py HOST --surface 9 --surface 11
python3 scripts/capture_prompt_parity.py HOST 0 --source 1 --interlude 3 --surface 9 --surface 11
```

- The [streaming probe](../scripts/capture_shared_gpu.py) needs a loaded model. It checks the GPU backend and samples inside the reply. Each V2 window must advance its commit count and the matching client's retired fences. A CPU fallback or a client change invalidates the result. Cooling counters cover adjacent samples during a hold. A run without a hold gives no evidence about cooling.
- The [prompt comparison](../scripts/capture_prompt_parity.py) starts with no loaded model. The example compares model 0 on CPU and GPU after source model 1 and CPU interlude 3. The probe checks draft decoding on and off. It fails on a reply mismatch or a desktop pause of at least 150 ms. Each read of `/desktop/pause` resets the maximum. Only this probe should read the counter during the test. The optional `--trace PATH` writes private replies and diagnostics. The tester must choose a path outside the repository.
- The reload test keeps the window open after a failed request. One run replaces the failed session directly. Another unloads it first. Both must recover on the original window without a restart. An unavailable GPU must produce an error when the request requires acceleration.
- The full comparison measures each client alone and both together at matched temperatures. It checks memory pressure, cancellation and recovery of throughput after graphics work stops. The [open measurements](https://github.com/samoylenkodmitry/cranos/issues/415) include points 117 and 127.

## 3. Containers and app sessions

### The container model

CranOS adapts Android's Zygote approach to whole guest systems. The system prepares an empty guest before any app needs it. One booted Linux (`base:@linux`) serves all Linux containers. One signed-in Windows (`base:@windows`) serves all Windows containers. Both survive a cold power-off on NVMe. RAM is an optional cache.

```mermaid
flowchart TD
    Prep["Background preparation without an app"] --> Base["One stored system per OS on NVMe"]
    Request["Launch or restore"] --> Route{"Compatible state?"}
    Route -->|"Running group"| Group["Reuse group"]
    Route -->|"Saved session or prepared app"| Restore["Validate and resume"]
    Route -->|"Ready base"| Fork["Fork with private writes"]
    Base --> Fork
    Route -->|"Missing or invalid base"| Wait["Report the cause and wait for preparation"]
    Wait -->|"Base ready"| Route
    Fork --> Attach["Attach app image, home and grants"]
    Attach --> Start["Start app"]
    Group --> Start
    Start --> Window["CranOS window for this app"]
    Restore --> Window
    Window -->|"Close one app"| Siblings["Keep siblings running"]
    Window -->|"Keep last session"| Save["Save app and container together"]
    Window -->|"Quit"| Quit["Discard app memory and keep persistent home"]
```

These rules define the target. The [gap table](#implementation-gaps) records exceptions in current builds.

1. **Native apps come first.** CranOS runs its own software directly on the hardware. Legacy programs fill gaps until a native app exists.
2. **Every legacy app runs in a container.** A person can choose a dedicated container or share a compatible group. A Windows executable can run in a Windows container or through Wine in a Linux container. Separate containers have private writes to memory and disk. Apps in one container share its guest and grants. Only separate containers provide isolation between apps.
3. **No launch may boot a guest system.** The first click after a cold power-on follows the same path even for a new app. CranOS reuses a compatible running group or forks the stored system. The instance receives its app image, home and file grants. The app starts or resumes. A compatible saved session can restore both the app and its container in one step. A failed restore must report the cause to the caller. The launcher must never start another kernel to hide a failure.
4. **The stored system belongs to the guest OS.** It contains no app image state, user home or live GPU objects. Adding or updating an app must leave the common base valid on both systems. A change to guest boot files or the device layout can invalidate it. CranOS records the cause and prepares a replacement in the background. An early click waits for a ready copy. A cancelled request must leave the last usable saved session intact.
5. **Each app has its own lifecycle.** Closing one app leaves its siblings responsive. Closing the last normal window can keep the app and container together. Quit discards saved app memory. A persistent home survives both actions. Restore must never reopen a discarded window. The target is one memory setting per container. It defaults to keeping sessions and encrypts every saved session.
6. **CranOS must work without an installed Linux system.** A Linux partition can hold CranOS files under `cranos/`. CranOS must never mount the installed Arch Linux root for an app or enter it with `chroot`. The [guest script](../scripts/linux_app/launch.sh) can change root inside the guest to its own managed image. A one-time setup hint for time zone or keyboard layout gives no runtime access.
7. **Installed Windows can supply the prewarmed guest and storage.** The guest reads the original system image and writes to a separate layer. A file grant on that volume still requires a container to run a Windows program. CranOS refuses a hibernated or unclean system disk as a guest source.
8. **Both guest systems have the same launch requirements.** A new container type must support a stored form before the launcher offers it. A firmware boot or a sign-in screen proves no app is ready.
9. **CranOS owns window controls.** A button, shortcut or menu item for the same action must have the same effect across native and legacy windows. The desktop uses declared capabilities and container settings. It must never choose behavior by app name, executable name or window title.

### Application routing

The [catalog](../crates/cranos-runtime/src/app_catalog_policy.rs) selects a compatible group from the [app and container profiles](../crates/cranos-runtime/src/app_model.rs). The [application interface](../crates/cranos-kernel/src/applications.rs) tracks each run by handle. The desktop routes input to the focused window and preserves the app identity in the dock. The [Linux bridge](../crates/cranos-kernel/src/zygote_bridge/mod.rs) tracks each launch in a running group. The [Windows adapter](../crates/cranos-kernel/src/win_agent_host/mod.rs) waits for the matching guest desktop before dispatch.

#### Cold power-on test

Each guest system needs its own results on bare metal. The test starts with the machine off and no guest in RAM. It records background prefetch separately. The clock starts at the launch request. The test records guest readiness, the first visible app picture and the first window that accepts input. A fork time or launch ID alone cannot establish any of these milestones.

| Case | Required result |
| --- | --- |
| First launch after power-on | A new app with no prepared or kept session uses the existing empty base. No guest kernel boots. A missing base makes the request wait or report the cause. |
| Restore after power-off | The app resumes its saved draft. A cancelled restore leaves the draft available for a retry. A discarded window stays closed. |
| Two dedicated containers from one base | Writes to private memory and disk in one instance leave the other instance and the base unchanged. |
| Two apps in a shared container | The second app reuses the running group. Closing the first leaves the second responsive. |
| A live GPU context prevents a portable save | The desktop preserves unsaved work and offers the user a chance to save or cancel the close. |

The [Linux power-cycle test](../scripts/test_linux_base_boot.py) adds an app after the first shutdown and checks the saved generation. The [template test](../scripts/test_base_template_boot.py) exercises separate groups. The [Windows test](../scripts/test_windows_start_boot.py) checks `started_from="copy"` and a decoded window. These emulator tests cover parts of the table. Hardware results must identify the build and guest system.

#### How CranOS shares Linux

The [Linux base](../crates/cranos-kernel/src/svm/linux_base.rs) boots the embedded guest kernel during preparation. The [first guest process](../scripts/linux_app/cranos_snap_wait.c) stops before it sees an app disk or a writable home. CranOS stores the used pages and virtual CPU and device state in `/cranos/snapshots.img`. The [identity check](../crates/cranos-runtime/src/linux_base.rs) covers the kernel, initial RAM disk and guest tools. An unused base can leave RAM after a successful save.

An [X server](linux-window.md#the-x-server-of-the-common-linux) runs in the stored Linux, so each copy has one from its first moment. It knows no app and no image.

The fork maps 2 MiB pages read-only. A write gives that container a private page. The clone reseeds Linux before it probes its own devices. CranOS supplies a read-only app image and a private workspace. A compatible running group can accept another program without a new fork.

The first start after a power-on finds no file of the app image in memory. CranOS keeps a [list of the parts](../crates/cranos-runtime/src/start_reads.rs) that a start reads until one second after its first picture. The list of `NAME.img` is the text file `NAME.img.reads` beside the image. The next start [reads these parts ahead](../crates/cranos-kernel/src/start_reads/mod.rs) in pieces of up to 1 MiB. Twelve pieces are on their way at one time, or four when the storage service reads the image. The guest gets its data from the memory of CranOS. The core of the guest copies this data itself, so such a read does not wait for the desktop core. One read can take its data from several pieces. A list has at most 1 GiB. At most an eighth of the free memory holds its pieces, with a lower limit of 64 MiB. A list is only a hint. The data always comes from the open image, so an old or broken list costs some reads and never gives wrong data. This also works for an image that CranOS reads without the storage service. Only the service writes a list, so without a writable volume the list lives until the power-off. An image on a disk without NVMe has no list.

The storage service reads one part at a time for all programs. It holds the volume with the images of the App Installer. CranOS asks it for the [places of such an image](../crates/cranos-kernel/src/file_claim/mod.rs) on the disk and reads these places itself. All programs of one image share the answer. Until the last of them ends, the service lets others read the file and refuses each change. A new start of the service must give the same places again. With another answer the programs go on, and the service reads the image for them. This also happens with an older `STORAGE.CPO`, with a packed or encrypted file on NTFS and on a volume without ext4 or NTFS. The log line `[start] the storage service reads` names the reason. The [emulator test](../scripts/test_image_places_boot.py) compares each block, also in parts of the image without data.

CranOS takes the storage service from `/cranos/initrd-storage.cpio` on the Linux volume and only without this file from `/EFI/cranos/STORAGE.CPO`. An old file there hides an update of the other one. The log line `[storage-service] uses` names the file and the first 8 digits of its SHA-256 sum.

#### How CranOS shares Windows

The [Windows base](../crates/cranos-kernel/src/svm_uefi/windows_base/mod.rs) waits for sign-in and a ready agent. The [disk store](../crates/cranos-kernel/src/svm_uefi/stored/disk/mod.rs) saves a quiet copy. CranOS checks the backing disk and virtual hardware before reuse after power-on. Each clone gets private writes. Windows runs one or two virtual processors in the shared pool. The number belongs to the stored Windows and to all its containers. The [Windows guide](windows.md#the-stored-windows) covers early copies and invalidation.

The [hardware tests for point 102](https://github.com/samoylenkodmitry/cranos/issues/415) measured a median of 1.50 s to the first picture across 12 starts from a copy aged five to seven hours. Four starts during GPU generation took 1.64 to 2.05 s across the [comparison build](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088323884) and the [merged build](https://github.com/samoylenkodmitry/cranos/issues/415#issuecomment-8088752745). These results cover the first picture. Windows GPU rendering and overnight restore time require separate tests.

#### How CranOS prepares a program

The [Linux preparation worker](../crates/cranos-kernel/src/prepare/mod.rs) can also start an app from the common base before a click. A prepared app contains no work by the user. A kept session can contain unsaved work. The [store](../crates/cranos-kernel/src/vm_snapshot_store/mod.rs) must never evict a kept session to make room for a prepared app.

- **Eligibility.** The [policy](../crates/cranos-runtime/src/prepare.rs) considers only apps installed through CranOS or opened by a person. Discovery alone never starts an app. The most recently used app goes first. Preparation requires memory retention. It skips folder grants, headset use and direct GPU access. Shared GPU preparation needs a running service with two free places.
- **Timing.** One app can start after ten seconds without input with at least 4 GiB free and two guest slots. Preparation pauses during a launch, install, build, file operation, full-screen session or VR use. It also pauses from a CPU temperature of 95 °C, where the quiet fans get loud, and goes on below 94 °C. A lower target temperature lowers both limits. The worker can discard its guest when a foreground request needs its resources.
- **Visibility.** The guest has no visible window, notifications, sound, microphone or network traffic. The worker waits for a quiet picture. A continuously drawing app has a 15-second limit after its first picture. A network request shortens that limit to five seconds.
- **A click during preparation.** Matching settings bring the existing guest to the foreground. Different settings end preparation first. A shared home has one prepared guest. A sibling can reuse that guest and start its own program.
- **Graphics card.** Some apps hold the card in a process that cannot give it back. Up to three prepared apps leave this card in the [running graphics service](#gpu-state-in-a-stored-container), so a click goes on without a new card. [CranOS](../crates/cranos-kernel/src/kept_cards.rs) ends these apps without a question when something needs the card: the local model, a start without a free place, a full-screen app, VR, direct GPU access or the end of the session. They go before each closed app with a card. The model gets no smaller budget because of them. No prepared app keeps a card while the model holds it. Such a copy stays in the RAM only, because its card dies with the power. After a power-on CranOS prepares the app again. The [card test](../scripts/test_kept_card_boot.py) covers these cases with a software renderer.
- **Reuse.** A prepared copy can occupy free space or replace another prepared copy. A kept session takes priority. A changed home, app image or container setting invalidates the affected preparation. An app without a home can reuse its copy. The [index](../crates/cranos-runtime/src/program_note.rs) remembers a failed attempt for that image version and OS build. The [preparation test](../scripts/test_prepare_boot.py) includes a power-off before the click.
- **Temporary by default.** An app that starts Temporary by default gets a copy with a new home. The copy never touches the saved home and has a name of its own. It serves one start. It leaves the RAM and the disk before the app runs, so two sessions never share random numbers or a sign-in. The session leaves no copy. CranOS prepares the next copy in the next quiet moment. A start before that is a new one.
- **Clean start.** Other temporary starts and a new container use no prepared copy. For an app that uses the graphics card CranOS makes one start with an empty home for each image version. It keeps only the [files of the graphics driver](venus-guest.md#a-clean-start). These starts then compile no shaders again.

### How container memory persists

This sequence covers a kept Linux app on AMD SVM. The [Chrome measurements](../README.md#system-boot-containers--snapshots) time the first picture of a saved session. Input readiness and the first launch of a new app require separate measurements.

```mermaid
sequenceDiagram
    participant U as User / Cranpose
    participant H as AMD SVM host (svm_smp)
    participant S as Store (vol0:/cranos/snapshots.img)
    participant G as Guest (cranos_snap_wait + wl_headless/x11)

    Note over U,G: Hibernate on Close (14–23 ms UI disappearance)
    U->>H: Close last app window
    H->>G: HC_SNAPSHOT_POLL -> hibernate
    G->>G: SIGSTOP app -> SIGKILL gpu child -> unbind virtio_gpu -> sync()
    G->>H: VMMCALL HC_SNAPSHOT_READY
    H->>H: Quiesce vCPUs (preserve VMCB_EVENTINJ), take ownership of 2 MiB chunks
    H-->>S: Multi-core LZ4 pack (8 x 256 KiB) + SHA-256 -> NVMe write -> A/B CRANIDX1 flip

    Note over U,G: Chrome first picture (60.8 ms warm / 64.7 ms after reboot)
    U->>H: Launch app
    H->>H: Verify image fingerprint, vCPU count, and home_mark digest
    H->>H: Fork RO leaves (8–28 us), re-inject VMCB_EXITINTINFO on CoW faults
    G->>U: SIGHUP -> HC_PRESENT_XRGB cached frame -> SIGCONT app
```

The first picture after the wake is the last one from before the copy. The [Wayland window server](../scripts/linux_app/wl_headless.c) and the [X11 bridge](../scripts/linux_app/x11.c) hold it in their own memory. They go on before the X server and the programs and show it at once. The bridge asks the X server for a new picture after that. A letter that a person types before the program goes on waits in the queue of the window.

The [snapshot manifest](../crates/cranos-runtime/src/vm_snapshot.rs) records the image identity and guest layout. A saved app also depends on its group and the home write history. The [host](../crates/cranos-kernel/src/vm_snapshot_host/mod.rs) must refuse stale app state after an external change to the home. That change leaves the common system independent of the app.

The store packs 2 MiB frames into `CRANDSK3` as eight 256 KiB LZ4 pieces and skips zero pieces. SHA-256 checks detect damaged chunks. Alternating `CRANIDX1` index banks publish completed saves. The [saved memory guide](private-files.md#saved-memory-with-a-password) explains password changes and the limits of encryption.

Two invariants protect a copy-on-write fork. An AMD nested page fault during event delivery to a read-only stack requires reinjection of `VMCB_EXITINTINFO` into `VMCB_EVENTINJ`. The host must also give a guest a private page before any host or device write to shared memory. This includes network receive, file reads, clipboard delivery and messages to a running group. The [table of the guest memory](../crates/cranos-runtime/src/guest_mem.rs) refuses a write into a shared block.

## Implementation gaps

[Issue 415](https://github.com/samoylenkodmitry/cranos/issues/415) tracks each point below. The rule numbers refer to [the container model](#the-container-model). A remaining cold guest boot is a defect.

| Current limit | Rule | Point |
| --- | --- | --- |
| Direct GPU passthrough, a single virtual CPU or missing managed boot files can bypass the [common Linux path](../crates/cranos-kernel/src/svm/mod.rs). Accelerated games need their own power-cycle tests. | 3, 8 | 101, 112 |
| An early click can wait for a disk read or base preparation. A hot CPU can prevent app preparation. The app still needs time to draw after a fork. | 3, 4 | 106, 112 |
| A changed Windows disk or incompatible guest devices require a new copy. Only one Windows container runs at once. Its changed blocks disappear when it ends. The overnight test and the measurement of two virtual processors on hardware remain open. | 2, 3, 5, 8 | 102, 133 |
| [Automatic growth](../crates/cranos-kernel/src/vm_snapshot_store/grow.rs) can expand an older store in 128 MiB steps up to 8 GiB. A full store can still lose the Windows base to a kept app. A RAM-only copy cannot survive power loss. | 3, 4 | 103, 112 |
| The graphics service and direct GPU guests still depend on an installed Linux kernel in some configurations. [Managed app guests](guest-kernel.md) use the kernel in the EFI. | 6 | 104 |
| `build.py` and `arch_pkg.py` now share the mirror-sysroot pipeline ([mirror_sysroot.py](../scripts/linux_app/mirror_sysroot.py), `--mirror` / `--sysroot`) alongside the CranOS App Installer; host-filesystem copying (`--from-host-for-tests`) stays for tests only. | 6 | 105 |
| A granted folder can prevent a saved session. Some folder homes on Btrfs, XFS or F2FS lack the change tracking needed for restore after power-off. | 3, 5 | 87 |
| An app can end itself through its own close button before CranOS keeps the session. | 5, 9 | 108 |
| The page for VR games finds its running container by words in the title. | 9 | 109 |
| A machine without a password saves ordinary app memory without encryption. The [first password](private-files.md#saved-memory-with-a-password) starts migration and a wipe of free store space. Older data can remain readable until this finishes. The protection excludes app names, images and homes. | 5 | 110 |
| The stored Windows copy uses a [firmware key](../crates/cranos-boot-info/src/board_key.rs) without a password. Another OS on the same machine can read it. A password requires unlock before restore. CranOS preserves saved work pending key recovery. | 4, 5, 7 | 110 |
| A [parked GPU worker](#gpu-state-in-a-stored-container) cannot survive power loss. A program with live graphics objects can still need a prompt to save its work before shutdown. | 4, 5, 9 | 111 |

## 4. Dual-Vendor Hypervisor (AMD SVM + Intel VT-x) & Interrupt Networking

CranOS executes bare-metal Type-1 VMs natively on both major x86_64 virtualization extensions:

| Feature | AMD SVM + NPT (`svm/`, `svm_smp/`, `npt.rs`) | Intel VT-x + EPT (`vtx/`, `vtx_ept.rs`, `vtx_*.rs`) |
| :--- | :--- | :--- |
| CPU Virtualization | `VMRUN`, `VMCB` state/MSR/IO bitmaps, `VMCB_EXITINTINFO` re-injection | Fault-safe `VMXON`/`VMCS` (`IA32_VMX_TRUE_*`), per-AP `VPID` isolation, preemption timer |
| Paging & CoW | 4-level Nested Page Tables, 2 MiB leaves, `8–28 us` CoW fork | 4-level `EptTable`, 2 MiB hugepages (`137.1x` setup speedup, lazy 2M->4K CoW split), `103 us` fork |
| SMP & Interrupts | Multi-core `vcpu_pool` for Linux and Windows containers | `VtxVirtualLapic` + `VtxVirtualIoapic` (24 pins) + `VtxAcpiTables` + simultaneous dual-AP 2-vCPU Linux SMP |
| VirtIO & Persistence | VirtIO-MMIO blk/net/console/balloon/vsock, `CRANSNP1`/`CRANDSK3` | `VtxVirtio{Blk,Net,Input,Fs,Snd,Gpu,Balloon}`, `VtxPciEcam`, `CRNVTXP1` cold reload (`9.26x`), `CRNVTXB1` (`16 MiB` reclaim in `256 us`) |
| IOMMU Passthrough | AMD-Vi (`iommu.rs`) device quarantine & `ReadWindow` guards | VT-d reserved PCI domain validation (`iommu_domain.rs`) |

- **Zero-Poll Interrupt-Driven Networking (`net_irq.rs`, `idt.rs`, `net.rs`, `wifi/ax200/mod.rs`)**:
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
- **Cooperative Storage Service & Folder Homes (`storage_bridge/mod.rs`, `vfs_bridge.rs`, `vfs_ro.c`, `guest_bell.rs`)**:
  - Starts on demand without slowing desktop frame readiness; sleeps via `/dev/hvc0` doorbell wakeups (`0` idle spin), waits inside CranOS for at most 1 ms after a reply because the next request often follows at once (`NextRequest`), recovers transparently up to 3 crashes in 10 minutes (`EIO` on un-synced dirty file descriptors), ends itself as after a crash when Linux stands still in one request for 10 s and no disk has work (`stuck_request.h`), never gives that request to a service again before the volumes were closed in order (`HungRequests`), and executes direct guest-core RPCs with Core 0 fallback for slow disks.
  - The guest of the service gives a large file cache back. Linux there keeps each file that it read, up to 1 GiB, although the programs keep the same files in their own guests. A thread looks 60 s after the first request that follows the last look. With more than 64 MiB of files it drops the clean ones, and the balloon returns the memory in pieces of 2 MiB. Data that waits for a disk stays, and a service without requests makes no wake for it. After a read of 256 MiB the service falls from about 410 to 190 MiB (emulator only, `scripts/test_storage_rest_boot.py --case cache`). CranOS [asks for this memory](../crates/cranos-runtime/src/storage_cache.rs) before that time when less than 512 MiB are free, when a start misses memory or when a program waits for memory. The service then writes its waiting data to the disk and drops the clean files. The memory comes back in parts of about 256 MiB, one part each two seconds. A start waits while the parts come, 12 s at most. A service with less than 192 MiB gets no request. Two requests have at least 5 s between them. An early request that brought nothing holds the next early one back for 60 s. A `STORAGE.CPO` of an earlier version gets no request (emulator only, cases `ask` and `room`).
  - The file cache has a limit of 24 MiB while memory is short. A program that reads files would fill the cache again, so the service would take the last free memory and stand still. CranOS sets the limit below 512 MiB of free memory and ends it at 1 GiB. The service enters its own memory group of Linux at the first limit, so the start takes the same time as before. At the limit Linux drops old files for new ones. In a test two programs held all memory down to 62 MiB, and one of them read a file of 600 MiB. The service took 10 MiB more at most in five runs. In four runs the read ended after 1.5 to 2.5 s. In the fifth run the program needed a block for itself and stood still until the other one ended. Without the limit the service stands still in this test. A write of 512 MiB under a limit of 24 MiB took 2.1 to 2.2 s in place of 1.8 to 2.0 s. The longest write of 1 MiB took 0.1 s. A service that cannot enter the group works without a limit. The same is true for a `STORAGE.CPO` of an earlier version (emulator only, case `limit`).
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
