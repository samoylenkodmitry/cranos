# CranOS Architecture

CranOS owns the x86_64 hardware from UEFI boot onward. The goal for the post-ASI era is to let each person write their own native software and run it with full hardware acceleration. Legacy Linux and Windows apps fill gaps until the person has a native app for the task. The [container model](#the-container-model) governs every legacy app.

## 1. System Layer Overview

```mermaid
flowchart LR
    subgraph L0["1. Boot & Hardware"]
        UEFI["UEFI Firmware<br/>GOP · ACPI · SMBIOS"]
        BOOT["cranos-boot<br/>ELF64 + Slot A/B/Recovery"]
        HW["Silicon<br/>AMD Zen · RTX Turing · AMD-Vi<br/>NVMe · SATA · GbE · AX200 · HDA · xHCI"]
    end

    subgraph L1["2. Ring-0 Micro-Kernel & Runtime"]
        MEM["FramePool (2 MiB)<br/>Upward Model Arena<br/>Top-Down Sparse/Contig VMs"]
        SCHED["Preemptive Schedulers<br/>Native Ring-3 Processes<br/>Elastic AP vcpu_pool"]
        SVM["AMD SVM + NPT Hypervisor<br/>Demand Paging · CoW Fork<br/>VirtIO-MMIO · Hypercalls"]
        IO["Pure-Rust Drivers & FS<br/>NVMe Writeback · ext4/NTFS/exFAT/FAT32<br/>TCP/TLS 1.3 · Wi-Fi · HDA · xHCI"]
    end

    subgraph L2["3. Execution Domains"]
        DESK["Native Cranpose Desktop<br/>Floating/Tiled WM · Clipboard Gate<br/>Intents · Hardware Triage"]
        USER["Native User Processes<br/>Ring-3 W^X+NX · Private Files"]
        LLM["Native GGUF LLM Engine<br/>GSP-RM 570.144 + sm_75 SASS<br/>40L MoE Cache + DFlash2 + 16c AVX2"]
        VR["Bare-Metal CranVR Host<br/>Proto v26 · Wi-Fi/USB<br/>Desktop + Stereo VR"]
        CONT["Legacy app containers<br/>Linux or Windows · Dedicated or shared<br/>Stored templates · App sessions"]
    end

    UEFI --> BOOT --> HW
    HW <--> MEM & SCHED & SVM & IO
    MEM & SCHED & IO --> DESK & USER & LLM & VR
    MEM & SCHED & SVM & IO --> CONT
```

## 2. Boot Pipeline & Deferred Readiness

CranOS separates **interactive desktop readiness (`74–99 ms`)** from slow peripheral enumeration (`xHCI`, Wi-Fi firmware, archive scans).

```mermaid
sequenceDiagram
    participant FW as UEFI Firmware
    participant B as cranos-boot (Slot A/B)
    participant K as cranos-kernel (BSP)
    participant AP as AP Cores (SMP)
    participant BG as Deferred / Prefetch

    FW->>B: Load dist/cranos.efi (~154 ms)
    B->>B: Verify Recovery/Stable/Candidate slot, map 1 GiB/2 MiB pages, ExitBootServices
    B->>K: Jump to kernel entry (T = 0 ms)
    K->>AP: SIPI bring-up + 1.42 us spin barrier (~33 ms)
    K->>K: PCI, NVMe, ESP, Catalog, Cranpose UI, First Frame (~74–99 ms)
    Note over K: Desktop interactive, mouse & keyboard live
    K->>BG: Async core volumes, HDA, Ethernet DHCP (~125 ms)
    K->>BG: Async xHCI HID, Intel AX200 Wi-Fi fw (~1.0–1.2 s -> CRANOS_READY)
    K->>BG: Idle incremental prefetch vol0:/cranos/snapshots.img (short steps, 0 boot delay)
```

- **Clock**: The time since the boot comes from the TSC. The first rate comes from the hypervisor, the table of the processor or a measurement of 2 ms. The nominal rate of a processor can be 0.2 % wrong. The short measurement in a loaded virtual machine was up to 1.6 % wrong. The firmware or the host can also stop the processor during it, and one such result was 35 % too high. A stop makes a result higher. A short measurement thus counts when it is the lowest one and a second one agrees with it. CranOS then [measures the rate](../crates/cranos-runtime/src/clock_rate.rs) against the ACPI timer until its readings allow an error of 20 ppm. This takes about 0.1 s on hardware and 1 s in QEMU. The quartz of the timer adds up to about 50 ppm. The clock goes on at the same value with the new rate, so it never jumps. A result more than 5 % away from the first rate needs a second measurement of at least four times the length. When both agree, the new rate counts. CranOS keeps the first rate when no two results agree or when the timer is missing. `GET /health` shows both rates and their source in `clock`. The Diagnostics page has a line for them.
  - A guest takes the rate at its start, so each guest waits for the end of the measurement. It ends about 2 s after the boot at the latest, then with a larger error if necessary. When the results do not agree, it can take 12 s. A program from a saved memory still knows the rate of its own boot. The processor then [scales the TSC](../crates/cranos-kernel/src/guest_clock.rs) of this guest. The [boot test](../scripts/test_clock_rate_boot.py) compares the clocks of CranOS and of such a program with the clock of the host.
  - [One clock](../crates/cranos-runtime/src/unix_clock.rs) gives the date and the time to the desktop, the Linux guests, the storage service and the check of certificates. It starts with the hardware clock. [Time servers](../crates/cranos-runtime/src/sntp.rs) correct it. CranOS never writes the hardware clock, because another system on the same computer can use it. One module reads it. A [host test](../crates/cranos-runtime/tests/unix_clock.rs) finds any other reader. Without a time server CranOS looks at the hardware clock every ten minutes.
  - An answer of a time server never counts when it is before the last change of this CranOS. `scripts/build.sh` takes this day from Git or from `CRANOS_BUILD_TIME`. One answer is enough when it is less than one hour from the present time. A second server must agree within five seconds otherwise. CranOS keeps its time until then and asks again after 15 seconds, later after longer pauses. `net.cfg` can name servers with several `ntp=` entries. When it names one server, this server must give the same time two times. The entry `ntp=off` removes the servers before it. System Settings names the source of the time and has a switch for the time servers. `GET /time` shows the present state.
  - Linux reads its first time from the [clock registers](../crates/cranos-runtime/src/win_platform.rs) of the computer. CranOS answers with its own time in UTC. A program also asks CranOS for the time at its start and when it continues from its memory. The storage service asks again before each request that changes a file. A small process of the [guest tools](../scripts/linux_app/guest_tools.c) asks once in a second. Both [correct their clock](../scripts/linux_app/host_clock.h) at a difference of half a second. The time jumps for a program that runs, as it does after a wake of a computer. While CranOS does not know the time, a program that asks gets the day of the build, and the registers are zero. Linux then starts in 1999. The [date test](../scripts/test_file_dates_boot.py) makes files in each way.
  - The hardware clock has the UTC time. The desktop takes the time zone from the choice of the person. Without a choice it makes one guess: it [reads the link](../crates/cranos-runtime/src/zone_search.rs) `/etc/localtime` of each Linux system on the disks of the computer and writes the zone into its settings. A later start does not read these files again. The kernel reads ext4. The storage service reads Btrfs, XFS and F2FS, also inside the subvolumes in the top folder of a Btrfs disk. CranOS does not start the service for this search. It sends nothing over the network. The keyboard layouts get their first value once too, from the ext4 disk of a Linux system. Two systems with different zones give no zone. The desktop then shows UTC and asks for the city once after each start. It does not ask behind the lock screen. The [local time test](../scripts/test_local_time_boot.py) covers ext4 and the question. The [disk test](../scripts/test_zone_disks_boot.py) covers Btrfs and XFS.
  - The desktop, the dates in Files and each guest use one [table of time zones](../crates/cranos-runtime/src/time_zones.txt). A [script](../scripts/make_time_zones.py) writes it from the public zone data. The table has the present rule of a zone and at most one rule before it. A date under an older law can thus be an hour off. This is the case for Cuba in the winter before March 2026 and for Morocco in the month of Ramadan.
- **Three-generation kernel safety**: Immutable embedded **Recovery** + **Stable** (last-known-good) + **Candidate** (trial with durable debit counter and hardware watchdog). Failed trial automatically rolls back to Stable; failed Stable boots Recovery.

## 3. Unified Physical Memory (`FramePool`) & Dynamic CPU Pool (`vcpu_pool`)

No Linux container hardcodes fixed physical RAM or dedicated physical cores by default. Both memory and CPU are elastic host-wide pools.

```mermaid
flowchart TB
    subgraph ARENA["Physical MODEL_ARENA (60+ GiB on 64 GiB Host, 2 MiB Frame Granule)"]
        direction LR
        M["GGUF Weights & KV Cache<br/>Grows Upward from 0"]
        F["Free 2 MiB Frames<br/>Shared Dynamic Headroom"]
        S["Sparse Demand-Paged & CoW VMs<br/>Allocated Top-Down on VMEXIT_NPF<br/>Reclaimed via virtio-balloon"]
        C["Contiguous IOMMU Leases<br/>gpu-service / direct-gpu<br/>Quarantined on DMA Fault"]
        M --- F --- S --- C
    end

    subgraph CPUS["Physical CPU Cores (16c Zen 2)"]
        BSP["Core 0 (BSP)<br/>Cranpose UI · Input · Network<br/>NVMe Coalescer · Hypercall Proxy"]
        DED["Dedicated APs (On-Demand)<br/>gpu-service Micro-VM (when active)"]
        POOL["Elastic Shared AP Pool (vcpu_pool)<br/>Preemptive Round-Robin over ALL App VMs<br/>Idle vCPUs Park in HLT (0 Core Cost)"]
    end
```

- **Dynamic container sizing (`frame_pool::auto_guest_resources`)**: Every container with `ram=0` / `vcpus=0` (default) receives a host-scaled virtual E820 ceiling (`(arena/2).clamp(1 GiB, 8 GiB)`) backed by **zero** upfront physical frames beyond the initial `128 MiB` boot window, plus dynamic vCPUs up to `min(pool_aps, MAX_VM_VCPUS)` multiplexed across `vcpu_pool`.
- **Timers of idle guests**: One idle core has the alarm for the next timer of all sleeping vCPUs. Each other idle core sleeps until a timer of a vCPU that ran on it before. So one timer wakes one core, and the vCPU continues with a warm cache. `vcpu_pool` in `GET /vm/status` counts the sleeps of the cores (`empty_looks`), their time in guests (`guest_us`) and their time awake without a guest (`look_us`). The [idle test](../scripts/test_idle_guests_boot.py) measures five programs that do nothing.
- **Rest of the storage service**: The service asks for a request with a hypercall. It asks again for 0.1 s after each request, because the next one often follows at once. Then it says that it goes to sleep and reads its console `/dev/hvc0`. CranOS writes one byte to this console for the next request ([`guest_bell`](../crates/cranos-runtime/src/guest_bell.rs)). A processor that waits inside the hypercall would keep the timer of Linux at 250 alarms in a second, so the service sleeps in Linux. Linux still sends its journals to the disks at its own times. A service of an earlier version asks each 2 ms as before. A new service in an earlier CranOS finds no console and does the same. The [boot test](../scripts/test_storage_rest_boot.py) counts the stops of the guest and ejects a disk during a rest.
- **Room for a start**: A guest takes its memory in small parts, so the free memory of one moment is not free for a new guest. Each running program holds a [reserve](../crates/cranos-runtime/src/guest_room.rs) for its growth after the first picture. The reserve shrinks by the growth that the guest already took. A stored Windows container holds a quarter of its memory. A new program starts only when the free memory has the size of its start, its own reserve and the reserves of all others. A copy of a closed program counts as free after its last block is on the disk. Its blocks that belong to the common Linux too do not count. An unused stored Windows counts as free too, because CranOS can prepare it again. The check comes before the program gets its graphics card, and a refusal ends nothing. A program that CranOS prepares in the background gives its memory first. The desktop then shows the missing size and the list of the open programs with a Quit for each. The list also has each closed program whose memory has no place on a disk, because only a Quit gives this memory back. The [boot test](../scripts/test_memory_room_boot.py) opens programs with 4 GiB until the refusal, lets all of them grow, quits some and starts the refused one.
- **Limits**: CranOS runs 32 programs at one time, eight of them with the graphics card. The tables have a fixed size. A guest whose window has no place does not start, with the same message for Linux and Windows. A second program in a shared guest starts out of the reserve of this guest. A Linux program that finds no free block still ends. A Windows container stands still in this case and goes on later.
- **Reclamation**: `virtio-balloon` free-page reporting unmaps freed 2 MiB chunks back into `FramePool` (skipping immutable shared CoW snapshot frames).

### Memory with a fault

Ten seconds after the start, CranOS checks the free memory one time. The desktop loop gives one block of 2 MiB to a core without work. The core writes patterns past the cache and reads them back. It leaves the block when somebody needs this memory or this core. The check stands still while a guest, a disk, the sound or a VR game has work. It also waits while a laptop runs on its battery. The [rules](../crates/cranos-runtime/src/memory_check.rs) have no hardware access. The [kernel part](../crates/cranos-kernel/src/memory_check.rs) has the hand-over between the cores.

- A page with a wrong word in two passes is bad. CranOS never gives it out again. In the memory of the guests its whole frame of 2 MiB goes out of use until the next start.
- The addresses go to `CRANMEM.DAT` on the EFI partition. The [file](../crates/cranos-boot-info/src/bad_memory.rs) has a checksum and at most 64 ranges with 4096 pages. It names the memory modules by a number from their SMBIOS records, so a list of other modules has no effect.
- The loader reads the list and takes these pages from the firmware before it loads anything else. It marks them in the memory map. The kernel joins the memory at both sides of such a page, so one bad page does not cut the memory of the guests in two. The loader ignores a damaged list and each page that the firmware refuses.
- A page of the list can lie in the kernel, or a program can have it before the kernel reads the list. Then the notice and Diagnostics say that this page is still in use. A page that the firmware keeps for itself does not count, because CranOS never gets it.
- A notice comes for a new bad page and for a page that is in use for the first time. `CRANMEMU.DAT` has the pages named by a notice, so the next start does not repeat it.
- Diagnostics shows the numbers and the addresses at any time. `GET /health` has them in `memory_check`.

Limits: The check does not see memory that is in use. The firmware, the loader and the kernel can lie on a bad page. A bit that fails rarely can pass. A list with more than 64 ranges or 4096 pages drops the new pages, and they stay out of use until the next start only. The [boot test](../scripts/test_bad_memory_boot.py) clears a bit in the memory of the emulator from outside.

## 4. GPU Ownership & Acceleration Architecture

### Shared GPU

A person can ask the offline model a question while using accelerated windows. This is a design requirement for native apps and for apps in containers. The order of launches must make no difference. CranOS must never save the last user of the card as a boot preference.

The design gives one driver control of the display and the physical card. The model stays in CranOS. Each container has its own graphics context.

```mermaid
flowchart TD
    UI["Cranpose windows"] --> Frames["Display and rendering queues"]
    Guest["Container graphics contexts"] --> Frames
    LLM["Native offline model"] --> Compute["Private compute and copy queues"]
    Frames --> Driver["One driver and one VRAM budget"]
    Compute --> Driver
    Driver --> GPU["Physical GPU and display"]
```

**Scheduling.** The driver sets the time slices and priorities for its queues. The GPU divides execution time between them. CranOS protects frame deadlines by limiting the length and number of outstanding compute chains from the model. A long prompt can use spare capacity. CranOS pauses new submissions under load. The model resumes with its cache intact when the pressure drops. A pause never resets the card or closes a window.

**Memory.** The driver reserves space for the display and active windows. The model uses spare memory for cached experts. It returns cold blocks after their last copy and compute fences complete. A loss of the model cache requires a separate recovery path. The host keeps the exact committed token IDs and the pending sample. It can rebuild attention and recurrent state in ordinary prefill batches. A replay never emits earlier text or executes a tool again. Cancellation discards the partial cache.

### Current GPU support

The native driver (`nvgpu.rs`, GSP-RM 570.144) runs supported GGUF models on the RTX 2070. CranOS already reserves separate desktop surfaces and uses the native GPU between inference batches. A Venus app currently needs the Linux graphics service. The service owns the card through AMD-Vi and runs the NVIDIA driver for Vulkan and NVENC. Its display path uses KMS. A PCI function reset on this Turing laptop can blank the panel until the next power-on. CranOS keeps that driver alive while it owns the display.

The [compute worker](../scripts/gpu_service/cranos_compute_worker.c) gives CranOS its own address space under the service driver. The [host](../crates/cranos-kernel/src/nvgpu_card.rs) submits the model kernels through private compute and copy queues. Each Venus client keeps its own graphics context. The IOMMU grants the worker read access to the weight ranges. CranOS must keep those pages reserved until the IOMMU confirms removal of the mapping.

The model can start on the native driver first. The first Venus app then moves the card to the service. CranOS uploads the model again through the shared driver. The [session](../crates/cranos-kernel/src/llm_session.rs) starts that work in the background and raises its priority when a prompt arrives. A model loaded after the app can use the service directly. Both orders keep inference in CranOS.

A normal pause drains the queues and keeps the cache. The default session can rebuild on the CPU after loss of GPU state. A model that requires a GPU reports an error if it loses acceleration. A CPU-only session stays on the CPU. These rules apply to desktop chat and HTTP requests.

CranOS checks the raw GPU temperature on supported machines at each active power tick (about 200 ms). A reading of 88 °C or more pauses new GPU model batches. A reading of 85 °C or less clears the thermal pause. A missing sample preserves the previous state. A manual pause stays in effect until the user resumes compute. The desktop still accepts input and cancellation. Accelerated windows keep their queues. The menu bar shows the wait during a reply. The health endpoint reports `inference.gpu_cooling` for the attached model. An in-flight batch can still raise the temperature after the last sample.

### GPU state in a stored container

A portable snapshot contains no live GPU addresses. CranOS can save a container for a later power-on only after every app releases its GPU objects. A running Venus app can exit or stop drawing if it loses those objects. A fresh context cannot restore them.

The [graphics bridge](https://github.com/samoylenkodmitry/cranos/pull/533) can keep a worker and its Vulkan objects in the running graphics service after all commands and fences finish. CranOS can then associate the saved memory of one app with that worker. A single-use token identifies the exact copy and worker. The token expires when the worker exits or the service restarts. [Kernel integration](https://github.com/samoylenkodmitry/cranos/pull/547) tracks this same-session restore. The shared Linux and Windows base snapshots must remain independent of any worker.

### Shared GPU verification

The [hardware run for point 117](https://github.com/samoylenkodmitry/cranos/issues/415) on an RTX 2070 at `6a55a4c1` covered both launch orders. The 35B model produced 42.7 tokens per second alone and 33.9 beside a drawing browser. The first upload after the driver change delayed the next answer on that build. Points 117 and 127 track the measurements.

The [hardware probe](../scripts/capture_shared_gpu.py) needs one moving Venus app and a loaded model in a disposable chat session. The command `python3 scripts/capture_shared_gpu.py HOST` starts a fresh conversation. It checks for an active GPU backend and samples the window between streamed text chunks. A V2 window reports changes to its commit sequence. The probe also requires completed fences for the matching service client. The original window protocol reports direct Venus imports and presentation counters. A CPU fallback or a change of client invalidates the run.

The probe reports `cooling` when the kernel exposes the thermal hold. Its counters include only adjacent samples that both show a hold during the reply. The `resumes` count covers observed releases before further text. Short pauses between samples can escape detection. A test with no hold gives no evidence about cooling.

The [prompt comparison](../scripts/capture_prompt_parity.py) checks the first reply after a model switch. The tester starts moving temporary Venus windows on a physical CranOS machine with no loaded model. The tester takes the model indices from `/models` and the surface IDs from `/vm/window`. This example compares model 0 on CPU and GPU. Model 1 runs on GPU before each GPU comparison. Model 3 runs on CPU between the two GPU loads.

```sh
python3 scripts/capture_prompt_parity.py HOST 0 --source 1 --interlude 3 --surface 9 --surface 11
```

Each comparison starts fresh conversations. The probe runs the same prompts with draft decoding enabled and disabled. It restores the original draft settings after the run. The probe checks window progress across each request and reads `/desktop/pause` before and after each prompt. Each read resets the maximum. The probe needs exclusive use of that counter. It reports a failure for a reply mismatch or a pause of at least 150 ms, the limit used by the CPU prompt test.

A non-streaming request to `POST /v1/chat/completions` can set `return_token_ids` to `true`. The response includes `choices[0].token_ids` for the generated output of that turn before text trimming. The comparison reports the first differing index from zero. A difference at index zero precedes draft verification. A later difference alone cannot establish its cause. The optional `--trace PATH` writes reply text and IDs with driver diagnostics to a new private file. Keep that file outside the repository.

The reload test keeps the moving window open after a failed compute request. The tester records the uptime and the window identity before retrying a model load with GPU required. One run replaces the failed session directly. Another run unloads it before the retry. Both paths must return a result without a restart. An unavailable card must produce a load error. A successful retry must pass the same streaming probe on the original window.

The full test must also compare model results with CPU inference and measure frame intervals with each client alone and both together. It must cover memory pressure and cancellation. It must confirm that inference speeds up again when the window goes idle. The long-term driver belongs in CranOS. It must serve these same queues through the native Vulkan and compute paths.

## 5. Containers and app sessions

### The container model

CranOS borrows the principle of Android's Zygote. The system prepares a runtime before a program needs it. CranOS stores that ready state on disk so the first launch after a complete power-off can be instant. **An empty container is a valid starting point.** The guest has initialized its operating system. No user app needs to have run yet.

```mermaid
flowchart TD
    SYS["Guest kernel and tools of CranOS<br/>or the installed Windows"] -->|"Boot one time after an update"| BASE["Common stored system<br/>No app image or home attached"]
    BASE -->|"Copy-on-write fork, then attach the app image and home"| READY["Ready container"]
    GROUP["Compatible running group"] -->|"Reuse"| READY
    READY -->|"Start app"| APP["App with its own windows"]
    KEPT["Stored container with a saved app session"] -->|"Resume"| APP
    APP -->|"Close one app in a group"| OTHERS["Other apps keep running"]
    APP -->|"Keep a session on close"| KEPT
    APP -->|"Quit"| QUIT["App ends and its saved session is discarded"]
```

| State | Lifetime | Linux implementation |
| --- | --- | --- |
| Container | One app owns a dedicated instance or a group shares an instance. The profile supplies its image and permissions. | [`ContainerProfile` and `AppRecord`](../crates/cranos-runtime/src/app_model.rs) |
| Common stored system | One booted Linux serves every Linux app. One booted Windows serves every Windows app. The copy survives power-off on the NVMe disk. A launch forks it and attaches the app image, the home and the file grants to the new instance. | The managed Linux guest uses [`base:@linux`](../crates/cranos-kernel/src/svm/linux_base.rs). The Windows guest uses [`base:@windows`](windows.md#the-stored-windows). |
| Prepared program | CranOS starts a program before a person opens it and keeps its memory. The first click continues it. | [`prepare.rs`](../crates/cranos-kernel/src/prepare.rs) |
| Kept program | A saved session contains the app and its container together. One restore can make the guest ready and resume the app. | [`app:<key>`](../crates/cranos-kernel/src/vm_snapshot_host.rs) |

These rules define the target for every change.

1. **Native apps come first.** CranOS runs its own software directly on the machine. Users can choose a legacy app for a capability they still need.
2. **Every legacy app runs in a container.** A person can give an app its own container or assign it to a shared group. A Windows executable can use Wine inside a Linux container or run inside a Windows container.
3. **A launch begins with a ready container.** All Linux apps share one common stored system. All Windows apps share another. The stored memory holds nothing from an app image, a home or the graphics card. Containers stay isolated because each fork has its own copy of every page and disk block changed by it. CranOS reuses a compatible running group or creates an instance from stored state. No launch may boot a guest system. The app then starts or resumes its saved session. The first click after a cold power-on must follow the same path, even for a new app.
4. **CranOS prepares the stored system before the first launch.** An update of the guest kernel or the guest tools rebuilds it. A new app or a changed app image must leave it valid. CranOS reads it from the NVMe disk after a power-on. The RAM holds it as a cache that CranOS can drop. A missing or incompatible stored system may force a cold guest boot today. CranOS must record the cause and rebuild the stored system.
   CranOS also prepares each program whose next start would be new. This happens while the person does not need the computer, never at a click.
5. **Each app has its own lifecycle.** The desktop tracks each launch and its windows. Closing the last normal window keeps the session when the container allows it. Quit ends the app and discards its saved memory. A persistent home survives either action. A cancelled launch must preserve the last usable saved session. An editor can close without interrupting a viewer in the same container. The target is one memory setting per container, on by default, with encryption for every session saved to disk.
6. **CranOS must work without an installed Linux system.** CranOS must never mount the user's Arch Linux installation as a system root or enter it with `chroot`. The installation supplies no kernel or runtime libraries. Its partition can store CranOS images and homes under `cranos`, including the stored containers. CranOS can read the keyboard and the time zone of an installed system once as a first guess. A user can still open a document or grant a folder to an app.
7. **An installed Windows system can provide a prewarmed container and storage.** The guest reads the installed system image and keeps its changes in a separate layer. The storage service can grant access to data folders on the volume. Mounting that volume gives access to files. The Windows app still needs a container.
8. **Linux and Windows follow the same rules.** A new container type needs a stored form before the launcher offers it. A Windows firmware boot alone cannot demonstrate a ready app.
9. **Window controls mean the same thing in every app.** CranOS draws the frame and buttons around each app window. A menu item, shortcut or button for the same action must give the same result. The desktop uses declared capabilities and standard metadata. It must never infer behavior from an app name, executable name or window title. A container profile can declare a runtime such as Wine. Any setting for that runtime must be available to every compatible app.

The [guest startup script](../scripts/linux_app/launch.sh) can use `chroot` inside a Linux guest to enter the root of its own managed image. This step never targets the installed Arch Linux system.

### Application routing

The desktop must handle legacy windows like native windows. The launcher and Files select the app. The desktop routes input to the focused window of that app. The dock shows the app's identity. The desktop must respect an app's request to discard a window. A restore must never reopen a window that the user discarded. The container remains visible in settings because it governs sharing and permissions.

The [native application tool](../crates/cranos-kernel/src/applications.rs) lists app handles. A caller opens an app by handle and requests `metrics` with its handle and current run. A launch ID alone says nothing about the first usable frame. The [Linux bridge](../crates/cranos-kernel/src/zygote_bridge.rs) tracks each launch in a warm group. The [Windows agent adapter](../crates/cranos-kernel/src/win_agent_host.rs) waits for the matching guest desktop to be ready before it dispatches a launch.

#### Cold power-on test

A hardware test starts with the machine off and no guest in RAM. The test measures the time from the launch request to container readiness and to the first window that accepts input. It records background prefetch separately.

| Case | Expected result |
| --- | --- |
| First launch after power-on | An empty stored template supplies the ready guest. The app opens without a guest OS boot. |
| Restore after power-off | The app resumes with its saved draft. Cancelling the restore leaves that draft available at the next launch. |
| Two dedicated containers from one template | A change to one app's private state leaves the other instance unchanged. |
| Two apps in one shared container | The second launch reuses the running group. Closing the first app leaves the second window responsive. |
| A guest cannot save a session with the GPU active | The app keeps its unsaved work available. The desktop offers a chance to save it or cancel the close. |

Each guest system needs its own results. The [Linux template test](../scripts/test_base_template_boot.py) exercises separate groups from one template. The [Windows boot test](../scripts/test_uefi_vm_boot.py) exercises the guest platform.

#### How CranOS shares Linux

The desktop prepares one [Linux guest](../crates/cranos-kernel/src/svm/linux_base.rs) when the app catalog becomes available. The [first process](../scripts/linux_app/cranos_snap_wait.c) stops before the guest sees an app disk or a writable workspace. CranOS saves the used memory pages and the state of the virtual processors and devices in `/cranos/snapshots.img`. A full store keeps the user's saved programs. CranOS can still use the new checkpoint in RAM for that boot.

The next power-on loads the same slot. CranOS checks the [boot files and layout](../crates/cranos-runtime/src/linux_base.rs). A change to the kernel, initial RAM disk or guest tools requires a new capture. A new program or a change to its disk leaves the system copy valid. The desktop can evict an unused copy from RAM after a successful save. An early launch waits for preparation. A failed restore reports the problem to the caller. The launcher must never start another kernel to hide the failure.

Each new VM maps the saved pages read-only. A write gives the VM a private page. Each clone reseeds Linux before it probes its own devices. The launch supplies a read-only app image and a private workspace. The container profile controls access to a home and files. The same process handles Wine and a new shared group. A compatible live group can accept another app without a VM fork. A compatible saved program can resume directly.

The [power-cycle test](../scripts/test_linux_base_boot.py) publishes another app after the first machine stops. It checks the same NVMe generation across launches. It also checks the window of the second program after the first one closes. The test records the time to visible app pixels separately from the fork time. The option `--service` starts a graphics service on two cores before the first program. The stored system keeps its processors, because its size comes from the cores of the computer. The cores that are free at a start do not change it. The [image of this service](../scripts/gpu_service/build_software.py) draws with the processor and works in the emulator.

#### How CranOS prepares a program

A fork of the common Linux takes less than 50 ms. The program then needs some seconds until its first window has a picture. CranOS does this work before the click. It does so only for a program that a person installed with CranOS or opened before. A program that CranOS found on a disk or in a list never starts by itself. It prepares a program after its install, after an update of its image, after a change of its home and after Quit. The program used last comes first.

- **Time**: One program starts at a time, 10 seconds after the last input. It needs 4 GiB of free memory and two free places for guests. No preparation starts during an install, a file operation or a full screen window, or while the processor is hot. Its guest gets only the processor time left over by the others. Its processors stand still while a person starts a program or fills the screen, during an install and while the processor is hot. They go on after it. CranOS ends the guest when somebody needs its home, its place, its memory or its share of the card.
- **Nothing of it is visible**: The program has no window on the desktop, no notice, no sound and no microphone. CranOS drops each packet of its network, so a program cannot send or load anything before a person opens it. A program that asks for a name or a server is kept 5 seconds after its first picture. Its lookup would leave an error in the window after 10 seconds. The program sends its question again after the click.
- **End**: CranOS waits until the program rests after its last picture. It then keeps the memory like at a close. A program that draws without an end is kept 15 seconds after its first picture. A question of the first start stays open and waits for the person.
- **A click during the preparation** shows the window of this guest. A start with other settings ends the guest first.
- **Store**: The [index](../crates/cranos-runtime/src/program_note.rs) marks a prepared copy. Such a copy takes only free space or the place of another prepared copy. The memory of a closed program takes the place of a prepared one first. Nobody loses unsaved work with a prepared copy, so the desktop says nothing when one goes.
- **Program without a copy**: A program that cannot be kept gets one try for each version of its image. The index remembers it. Another build of CranOS tries again.
- **Shared container**: Programs with one home share one guest, so they have one copy. CranOS prepares the program used last. A click on another program of the container continues this guest too. The new program starts in it. The prepared one ends without a trace, because nobody used it.
- **One home, one start**: A home goes on after the start of its program. The prepared copy is then worthless, so CranOS makes the next one after Quit. A program without a home can use one copy for many starts. A change of the container settings makes its prepared copy worthless too.

The [rules](../crates/cranos-runtime/src/prepare.rs) have host tests. The [boot test](../scripts/test_prepare_boot.py) turns the computer off between the preparation and the click. A program that shares the graphics card gets its preparation only while the graphics service runs and has two free places. CranOS does not start this service for a preparation, because the service takes the screen and ends a loaded language model. A program that starts Temporary by default gets no preparation, because it would change the saved home. A container with granted folders, with a headset or with a graphics card of its own gets no preparation yet.

## Implementation gaps

[Issue 415](https://github.com/samoylenkodmitry/cranos/issues/415) tracks the remaining work against these rules.

| Gap | Rule | Point |
| --- | --- | --- |
| The common Linux checkpoint removes the kernel boot. Each fork still has to attach devices and prepare the display. The disk read can delay an early click. The store needs free space to survive power-off. | 3, 4 | 112 |
| CranOS prepares a program before the click only after an install through CranOS or a first start by a person. It skips programs with granted folders, a headset or a graphics card of their own. Such a first start took about 0.6 s for a calculator and 3.6 s for Wine Notepad in the emulator. | 3, 4 | 112 |
| Direct GPU passthrough requires its own device setup. Guests with only one processor or without the managed kernel or guest tools still use the old boot path. Hardware tests must cover accelerated games. | 3, 8 | 101, 112 |
| A click on a Windows program waits while CranOS has no stored Windows. This happens after an update of CranOS or after a start of the installed Windows. The changes of a container are gone after its last program closes. Only one Windows container runs at a time. | 3, 4, 5 | 102 |
| With a password for CranOS a click before the unlock starts no program with saved memory. After a removal of the password CranOS prepares Windows one more time. | 3, 4 | 110 |
| Apps with mounted folders skip app snapshots. An app with a home on btrfs, XFS or F2FS starts new after a restart. | 3 | 87 |
| Without a password the store holds the memory of apps without encryption. Memory from the time before the first password stays readable on the disk, also after the app replaced it. The homes, the images and the names of the apps have no encryption at all. | 5 | 110 |
| Without a password the key of the stored Windows lies in a variable of the firmware. A person with the drive alone cannot read this Windows. A person with the whole computer can start another system and read the key. A TPM could give the key only to an unchanged CranOS. | 5 | 110 |
| A close button drawn by an app can end the app without keeping its session. | 5, 9 | 108 |
| Some paths still infer file types or display names from the program name. | 9 | 109 |
| A closed program keeps its [graphics card](../crates/cranos-kernel/src/gpu_bridge/parking.rs) only until the graphics service ends. CranOS wakes it before a restart and asks it to close. After a power cut it starts new. CranOS does not see yet that the memory of the card becomes short. | 5, 9 | 111 |
| A cold read of 808 MiB took 1,615 ms. The target for a 390 MiB template is under 200 ms. | 3 | 106 |
| Automatic [store creation](../crates/cranos-runtime/src/snapshot_store_init.rs) caps the file at 8 GiB. CranOS can use a larger existing file. The store cannot grow automatically. | 4 | 103 |
| The graphics service and a container with a graphics card of its own take their kernel from `/boot` of an installed Linux system. All other guests start with the [Linux kernel in the EFI](guest-kernel.md). | 6 | 104 |
| `build.py` and `arch_pkg.py` copy programs from an Arch system. The App Installer in CranOS does not need them. | 6 | 105 |

### How the memory of a container is kept

The sequence below shows how CranOS resumes a saved Linux app session. The [Chrome measurements](../README.md#system-boot-containers--snapshots) cover the first frame of that session. A fresh launch and a Windows restore need separate measurements.

```mermaid
sequenceDiagram
    participant U as User / Desktop
    participant H as AMD SVM Host (svm_smp / svm)
    participant S as Store (vol0:/cranos/snapshots.img)
    participant G as Guest (cranos_snap_wait + wl_headless/x11)

    Note over U,G: Hibernate on Close (×) — Window closes in 14–23 ms
    U->>H: Close app window
    H->>G: HC_SNAPSHOT_POLL returns 2 (hibernate)
    G->>G: SIGSTOP app -> SIGKILL gpu-process -> SIGUSR1 wl_headless -> unbind virtio_gpu -> sync()
    G->>H: VMMCALL(HC_SNAPSHOT_READY, cookie_gva, LIVE_SESSION|EXIT)
    H->>H: Quiesce all vCPUs (defer if VMCB_EVENTINJ armed), the snapshot takes over the populated 2 MiB chunks
    H-->>S: In steps of the main loop: remove the old entry, pack each chunk, SHA-256 and write it, flush, flip A/B CRANIDX1 bank

    Note over U,G: Chrome first frame in 60.8 ms warm or 64.7 ms after reboot
    U->>H: Click app in Launcher
    H->>H: Check the guest image fingerprint and home write sequence before restore
    H->>H: Fork read-only 2 MiB NPT leaves (8–28 us), restore all vCPUs/LAPIC/VirtIO, inject fresh cookie
    H->>G: Resume vCPUs (rax = 1)
    H->>H: Re-inject VMCB_EXITINTINFO on CoW NPF stack faults
    G->>U: SIGHUP wl_headless/x11 -> immediate HC_PRESENT_XRGB cached frame (<20 ms)
    G->>G: Rebind virtio_gpu -> SIGUSR2 vk_init -> SIGCONT app -> dispatch open_file/open_url
```

- **Snapshot container format**:
  - The `CRANSNP1` v4 manifest records the guest image size and the SHA-256 digest of its 1 KiB ext4 superblock. Each image build creates a filesystem UUID. The digest also covers the write time. Image builders must issue a new UUID when replacing content outside the filesystem.
  - The host checks the container key and image identity before any base or application restore. It also checks guest memory, vCPU count and the home volume fingerprint. A mismatch or an unreadable image identity forces a cold launch. The decoder still accepts v1 through v3 manifests. Installed guests cold start once because those manifests lack an image fingerprint. The slot index and home volume formats stay unchanged.
  - The manifest v5 holds the programs of a shared guest: number, name, process and settings of each one. The [list](../crates/cranos-runtime/src/zygote.rs) of the host continues from it, so the supervisor in the guest and the host use the same numbers. A single program still gets v4. An earlier CranOS starts such a shared guest new.
  - Each start from a copy gives its Linux new random numbers before a program goes on. So two starts from one copy make different keys. CranOS mixes them from the [processor, the firmware and the times of events](../crates/cranos-runtime/src/entropy.rs), because one source can repeat itself.
  - A program with a host folder as its home continues only when nobody changed that folder. The storage service watches the folder from the click on the close button. The copy of the memory holds a random number. The service forgets the number at the first change. The [rules](../crates/cranos-runtime/src/home_mark.rs) describe the three steps. The [boot test](../scripts/test_home_mark_boot.py) changes the home in each way that a person can use. The marks exist on ext4, btrfs, XFS, F2FS and NTFS. NTFS can find one folder under several spellings, so the service compares the numbers of the folders there. Volumes with ext4 and NTFS keep the marks across an eject. When another system mounted the ext4 volume for writing, and after each restart on NTFS, the service compares a sum over the home with the sum from the close. The [sum](../scripts/storage_service/home_sum.h) holds the path, the size, the inode number and the change time of each entry. Linux reads each record of an NTFS file alone, so the service first asks the disk for [all records of a folder](../scripts/storage_service/file_table.h) together. A program waits for this check. A home that the service cannot read completely counts as changed. So does a home on a volume that another system did not unmount. On btrfs, XFS and F2FS the marks end with the storage service, so a restart makes no copy of these programs. With exFAT, FAT or an older `STORAGE.CPO` such a program starts fresh after each close. `/logs` has a `[close]` line with the reason each time when CranOS keeps no memory.
  - **`CRANDSK3` + `CRANIDX1` persistent store**: Raw verified non-sparse NVMe extents inside `vol0:/cranos/snapshots.img` with alternating power-loss-atomic A/B SHA-256 index banks, 16-core SHA-256 verification, and incremental post-boot background prefetch in short steps. The first save creates the file with the size from [`snapshot_store_init.rs`](../crates/cranos-runtime/src/snapshot_store_init.rs). [`grow.rs`](../crates/cranos-kernel/src/vm_snapshot_store/grow.rs) enlarges a smaller file of an older CranOS in pieces of 128 MiB. It works from one minute after the power-on while no program starts. The store closes for one piece and keeps its copies.
  - **Packed copies**: The memory of a guest contains many empty and similar pages. A save packs each block of 2 MiB with LZ4 in [8 parts of 256 KiB](../crates/cranos-runtime/src/packed_chunk.rs). A core without work packs the parts. A part without a gain stays as it is, and an empty part takes no space. The SHA-256 covers the packed bytes, so a load checks them before it unpacks them. The entry starts with `CRANDSK3`. Entries with `CRANDSK2` from an earlier CranOS still load, and the next save replaces them. A CranOS before this format starts such a program new.
  - **Space**: CranOS can prepare a program again, so prepared programs leave the store first. The common Linux is small, and each program starts from it. It leaves only when this saves the memory of a person or when nothing else is left. The oldest memory of a person leaves last.
- **Graphics card of a closed program**: The worker of a program in the graphics service holds its Vulkan objects. The worker [stays](../crates/cranos-kernel/src/gpu_bridge/parking.rs) after the close when the guest asks for it. The old guest loses all pages of the worker first.
  - The copy of the program names its worker with a token. A guest never sees the token. It works one time and dies with the worker, the service or the copy.
  - The next start takes the worker, maps its pages at the same addresses and wakes the guest. A failed page gets a second chance. Then CranOS deletes the copy, tells the person and starts the program new.
  - A waiting program has a place on the card. When all places are full, CranOS wakes the program with the longest wait and asks it to close. A program that does not close stays open, and CranOS asks the next one. Settings lists the waiting programs with an **End** button. A local model takes no place. It computes beside open and waiting programs.
  - `GET /gpu/service/status` lists the waiting programs in `kept`. The [emulator test](../scripts/test_kept_card_boot.py) draws with a [service image](../scripts/gpu_service/build_software.py) that needs no card.
- **Memory of a closed program**: The guest never runs again after a close, so its snapshot takes over its 2 MiB blocks. No copy happens in the RAM. A block can belong to several snapshots after a restore. [`FramePool`](../crates/cranos-runtime/src/frame_pool.rs) counts them. A guest with a passed-through device and a snapshot of a running guest still need a copy.
  - The way to the disk is a [job](../crates/cranos-kernel/src/vm_snapshot_store/save.rs) of the main loop. A core without work packs and hashes a block. The drive works on up to four parts of 512 KiB at a time. The packed size is known only at the end. So the copy goes to free space that holds its full size, and each block is packed once. Without such space a first pass finds the packed size, and older copies can leave. The older copy of a started system stays valid until the new one is complete. The index names a copy only after the flush of all its chunks. A power cut or a failed write thus leaves no half copy. The load checks each hash. A restart first completes the jobs.
  - A start of the program uses the copy in the RAM and ends the job. `GET /vm/snapshots` lists the running jobs in `saving`. The list `only_in_ram` has the closed programs that a restart starts new, for example without a `snapshots.img`.
  - The Linux base and a saved program share unchanged frames. Each copy includes those frames in its `footprint_mib`. The field `snapshot_bytes` in `GET /vm/snapshots` counts each physical frame once. The difference between `vm_arena_used_bytes` and `snapshot_bytes` in that reply gives the memory outside snapshots.
  - A start of another program can need the memory of a copy. A copy on the disk then leaves the RAM first. The start waits up to 5 seconds for an unfinished copy. A copy without a place on the disk stays, and the start gets a refusal when the memory is not enough without it. Running guests can leave less than 128 MiB free. Then such a copy leaves last, and the desktop names its program.
  - A start can need a memory that is only on the disk. The [load](../crates/cranos-kernel/src/vm_snapshot_store.rs) reads it in steps of the main loop. A step reads some chunks and checks their hashes on all processors. It takes about 2 ms or one chunk. No step waits for a slow disk: the desktop core gives a new request 1 ms, and the answer can come in a later step. The search for the store file, its index and a removal from the index work in the same way. A program with a home of its own starts after the flush of the removal. After an error the load reads the memory a second time. The window shows the percentage. A person can close the window in that time, and the copy stays on the disk for the next start. A new copy waits for the end of the load before it takes the place of an old one.
  - The switch "Keep programs after a close" of a container decides if CranOS keeps the memory of its programs. It is on for each new container, and no program is an exception. All programs of a shared container have one switch. `LINUX.CFG` has a line `#keep-memory=off` before a row with the switch off. An older version skips the line. A program with the switch off gives no copy to the RAM or to the disk. A close is then a Quit. The [wipe](../crates/cranos-kernel/src/vm_snapshot_store/wipe.rs) removes the old copies of this program from the index and writes zeros into all free blocks of the store, because a replaced copy leaves its blocks there. The index has a mark for each program after the wipe, so the next boot has no work. A new copy of another program goes first. A restart ends the wipe, and the next boot begins it again. `GET /vm/snapshots` has `wipes` until the end. An SSD can keep old data in blocks that no program can read. The [boot test](../scripts/test_keep_memory_boot.py) searches the raw disks for a text from the memory of a program.
  - `GET /desktop/pause` returns the longest time between two passes of the main loop since the last call. The [boot test](../scripts/test_close_copy_boot.py) uses it as a limit for a close and for a start. It also checks `disk_us` with a disk that needs 100 ms for each request. `disk_us` is the longest wait for the disks and for the storage service in one pass. `saving` is true while a changed setting is not on the boot partition yet.
- **Hardware correctness invariants**:
  - `VMCB_EXITINTINFO` (`0x088`) is re-injected into `VMCB_EVENTINJ` whenever a CoW write `VMEXIT_NPF` interrupts event delivery onto a read-only kernel stack (AMD APM §15.20).
  - Every guest-RAM-writing hypercall (`HC_NET_RECV`, `HC_VFS_RO`, `HC_OPEN_INBOX_*`, `HC_CLIPBOARD_GET`, `HC_ZYGOTE_RECV`) privatizes CoW chunks before DMA/host writes.

## 6. Storage, Host VFS Grants & Clipboard Gate

- **NVMe I/O**: Writeback mode (`nvme::OpenDisk::write`) with advertised `VIRTIO_BLK_F_FLUSH` honoring explicit guest `VIRTIO_BLK_T_FLUSH` barriers and BSP contiguous write coalescing.
- **Flush**: A writable partition of the storage guest offers `VIRTIO_BLK_F_FLUSH`. An fsync in a folder home becomes an NVMe flush. A failed flush makes the volume read-only until the storage guest starts again. The [boot test](../scripts/test_storage_faults_boot.py) drops the write cache of a [test disk](../scripts/fault_disk.py) after a clean stop. It also lets the disk refuse each flush. An eject syncs each volume, and the desktop names the volumes that did not save every change. A slow disk may need more than the 15 s of a request. The storage guest then keeps running until everything is saved.
- **Start of the storage service**: CranOS starts the service one time after a power-on, when a Linux program has a folder home or a folder that it can change. The desktop is on the screen before that, and the store of the closed programs is open. So the first click does not wait for the service. A computer without such a program keeps its disks closed until somebody needs the service. The log has the time of each start. After a failed early start, the next program tries it again. The [boot test](../scripts/test_storage_start_boot.py) covers a computer without a disk, a disk with a fault and a restart during the start.
- **Crash of the storage service**: CranOS starts the service again by itself, three times in ten minutes at most. A disk that lost its service needs a mount, because its last changes are only in the journal. Until then no reader of CranOS uses the disk, and the requests of programs wait. The answer to a change of a file has a [time](../crates/cranos-runtime/src/unsaved_files.rs). The file bridge in the guest sends the time of the last change without an fsync with each request for the open file. When a crash can have taken this change, the program gets EIO until it closes the file, because the name can lead to another file now. The desktop names each program that can have lost something. A test build of the service can [end in the middle of its work](../scripts/test_home_files_boot.py).
- **End of a program**: The disk has the files of a program before CranOS says that the program has ended. CranOS sends `OP_SYNC_VOLUME` for each volume that the guest changed. The rule is the same for each program and for each kind of end. The window does not wait for it. See [the files at the end of a program](linux-homes.md#the-files-at-the-end-of-a-program).
- **Text files over the network interface**: `POST /storage/vfs` with the action `write` makes a new file beside the old one. `OP_REPLACE` then gives it the name in one step. After a loss of power the name has the old or the new text. A new name has its whole text, or it does not exist. The service writes the text before it changes the name, because ext4 alone does not keep this order. On ext4 with a journal the answer does not wait for a flush, so a loss of power in the next second can bring the old state back. Another volume gets an fsync before the answer. The file keeps its owner and its permissions. A full volume and a link give an error, and the old text stays. A request above 1 MiB closes the connection. The desktop goes on during the write. The case `text` of the [boot test](../scripts/test_storage_faults_boot.py) checks it.
- **Silent disks**: A disk without an answer never stops the desktop or the files on another disk. The storage service starts without its volumes and [opens them later](private-files.md). The service opens all volumes only for reading until each disk answered one time since the power-on, because a Linux in hibernation can have its memory there. A disk that did not start keeps them so until the next power-on. The desktop names the disk and this reason. The store of saved memory and the homes in image files follow the rule for files on one partition: CranOS writes into their fixed blocks while the journal of the volume is empty. A Windows guest waits alone for a slow read of its image. The desktop core looks again for the answer every 100 us and does its other work between the looks.
- **Writes in a folder home**: Linux in the guest keeps the writes of the programs in its memory for 1.5 s at most and sends them together. This holds for each home that nothing else in a guest can change. CranOS answers this question when the guest starts. The [file bridge](../scripts/linux_app/vfs_ro.c) then mounts the home a second time with the write cache of FUSE. Documents, mounted folders and shared homes send each write at once. So does a home on top of a folder of the image, because overlayfs cannot take a new number for a file.
  - An fsync, a close, the end of a mapping and the end of a program send the writes and wait for the answer. A full disk gives its error there. A write before that can succeed. The storage service keeps a change for 28 s instead of 30 s, so a power cut takes no more than the 35 s of a normal Linux.
  - The guest sends all writes before a copy of its memory and before its end. A disk that does not take them in 5 s gives no copy, and the program goes on.
  - Linux trusts its own size and time of a file. The bridge compares them with the disk at each search for the name, and at each open without a search just before it. After a change by CranOS or by another guest the name gets a new number. Linux then reads the file again. An open sees such a change at once, and a question for the size sees it after one second at the latest. A program that keeps the file open does not see its new size. A read that meets the new end of the file gives an error. The same holds for a read at the very moment of the change. Without the error the program would get zeros or a part of the text. The program opens the file again and gets the new text.
  - Limits: Linux sends the time of each closed new file and of each deleted file as one more request, so many small files take longer. The bridge accepts the time of a deleted file. An error would come back from the next `syncfs` of a program. CranOS stops a guest by force with a loss of 1.5 s at most. A change with the same size in the same second keeps the old number, but an open reads the new text.
  - The [host test](../scripts/linux_app/test_vfs_layers.c) uses the real cache of Linux. The [boot test](../scripts/test_home_cache_boot.py) covers a power cut, a full disk, a copy of the memory, a guest that ends without a word, changes by the person and by a second guest, and a read of files with writes that the disk does not have yet.
- **Files on one partition**: CranOS writes the snapshot store and the homes in image files past their file system, as Linux writes a swap file. The storage service can have the same partition mounted for other files. CranOS claims the blocks of each such file. The service tells the blocks when it has the volume. Without the service CranOS reads them itself, but only while the journal is empty. The service refuses each request that reads, changes or moves a claimed file. CranOS refuses a write of the service into claimed blocks. That volume is read-only from then on, and the log has a line with `fault`. After a start the service gets the open claims first and compares the blocks. The EFI image and `STORAGE.CPO` belong together: an older `STORAGE.CPO` gets a partition with a claimed file only for reading, so its home folders stay closed. The [boot test](../scripts/test_shared_partition_boot.py) covers an eject, a disk reset and a loss of power with open claims.
- **Open files without a name**: A program can delete or replace a file while it has this file open or mapped. The guest then keeps the content in the hidden folder `.cran-save-open` at the top of the home or of the mounted folder. It deletes the content after the last use, and the folder with the last content in it. No program of the guest sees this folder. A replaced name leads to the old or to the new file at every moment. After a loss of power at this moment, the old content can stay under the name of the temporary file. The next guest with the same home deletes content that a stopped guest left there. A mounted folder can belong to more than one guest. There a guest deletes only content that is older than 30 days. A guest that continues from its saved memory still has its files. Limits: a full disk can refuse the hidden folder, so the content goes at once. A guest does not learn that Files or another guest deleted a file. An installed program gets this behaviour with a new image. The [boot test](../scripts/test_home_files_boot.py) runs the [checks](../scripts/test_home_files.c) in a home and in a mounted folder.
- **Disk faults**: The driver ends a lost command with an abort or a controller reset. See [private files](private-files.md#a-disk-that-stops-answering-or-leaves).
- **Filesystems**: Pure-Rust `ext4`, `NTFS`, `exFAT`, `FAT32`, and `ISO 9660` drivers plus a host-mediated read-only/overlay-CoW VFS hypercall (`HC_VFS_RO`) that mounts host files, directories, and Windows Steam NTFS libraries directly into containers without copying.
- **Persistence**: Per-container dedicated ext4 volumes (`home=<uuid>`), host directories (`home=dir:/...`), or ephemeral tmpfs overlays (`Temporary`), configurable live via `/EFI/cranos/LINUX.CFG` or `POST /config/containers`.
- **Granted folders**: A program in a guest can send file requests without the kernel of its guest. CranOS sends the length of the granted folder with each request. The storage service follows no link after it. The guest kernel reads a link with `OP_READLINK` and resolves it in its own tree. A `STORAGE.CPO` without `guest-base-v1` follows such links. The kernel log and `guest_folders` in `/storage/service` report it.
- **File requests without the desktop core**: The processor of a program guest sends its file request to the storage service itself and waits up to 3 ms for the answer. The desktop core continues with a request that needs longer, for example for a disk. It also does the requests for a disk without the storage service. Only the desktop core uses the disk drivers. `GET /storage/service` counts how the requests ended. Code: `svm_smp/direct_vfs.rs` and `storage_rpc.rs`.
- **USB sticks**: Each open stick has its own storage guest with 256 MiB at most. The guest gets the blocks of this stick only. It has no network and no other volume. So a damaged file system or a slow stick never stops the disks of the computer. At most four sticks are open at a time. CranOS looks at a new stick with a few reads of the desktop core and gives its volumes the names `usb1`, `usb2` and so on. A name and the number of a disk never come back in a session, so an old request never reaches another stick. The guest starts when a person or a program opens the stick for the first time. A guest that ends by itself gets one more try, and after that the stick stays closed until it is plugged in again. Files shows a stick only for reading now, and CranOS writes no byte to it. The driver does its work in small steps beside the desktop. Code: `sticks.rs` (runtime and kernel) and `xhci/storage.rs`. The [boot test](../scripts/test_usb_files_boot.py) covers a pull during a copy and under a program, two sticks that change their places, the fifth stick, a guest that ends and a slow stick. Limits: a stick behind a USB hub does not appear. CranOS notices a card that leaves its reader at the next request.
- **USB hubs**: The driver keeps each hub open and listens to its report about changed ports. So a device can come and go at a hub or a dock at any time, also behind a second hub. The reset and the settling of a new plug take no time of the desktop core. The address and the first questions to a device still do. A hub that cannot report gets a look at its ports once per second. Rules: `cranos_runtime::usb_hub`. The case `hub` of the [boot test](../scripts/test_usb_stick_boot.py) covers empty hubs, a hub behind a hub and pulls.
- **Windows disks**: The storage service opens NTFS with the driver `ntfs3` of Linux 6.18. This driver does not look for `hiberfil.sys`. A mount for writing fills the log of the volume with ones, and only after that the driver looks at the mark of an unclean volume. So CranOS looks at each NTFS volume before the service mounts it. It reads the hibernation file, the flags of the volume and the state of the log. A sleeping Windows closes NTFS, exFAT and FAT volumes for changes, because Windows keeps parts of them in its memory. Fast Startup is such a sleep. A volume that Windows did not close stays read-only too. The same holds for a volume after a power cut in the middle of a change and for a volume that CranOS cannot read. A program whose home is on such a volume does not start. A panel gives the reason and offers a temporary session. The storage service is the only part of CranOS that mounts NTFS for writing. Code: `windows_disk.rs`. The [boot test](../scripts/test_ntfs_boot.py) needs the tools of `ntfsprogs`.
- **Owner of new files**: The storage service runs as root. A new file, folder or link gets the user and the group of its folder, so a person can change it in another system on the same disk. An existing file keeps its owner. FAT and NTFS volumes keep no owner.
- **Clipboard**: Container → CranOS history updates immediately; CranOS → container requires explicit manual approval (`Paste Clip`) unless set to `Auto` per container.

## 7. CranVR Bare-Metal Streaming & Game Compatibility

```mermaid
flowchart LR
    Q3["Meta Quest 3<br/>CranVR Client (Wi-Fi / USB)"]
    HOST["CranOS Bare-Metal CranVR Host<br/>Proto v26 · Pose/Haptics · Audio · Virtual Desktop"]
    GSVC["gpu-service (RTX 2070)<br/>Venus Vulkan + Hardware NVENC"]
    GAME["Steam / Wine Container<br/>DXVK + BasaltVR OpenXR / OpenComposite<br/>Host NTFS Steam Library (Overlay CoW)"]

    Q3 <-->|"UDP Video/Audio/Pose/Input"| HOST
    HOST <-->|"VR-Bus (0xD000_6000) + NVENC (0xD000_5000)"| GSVC
    GSVC <-->|"Venus + Shared dmabuf"| GAME
```

- **Shared CranVR integration**: CranOS runs the bare-metal CranVR protocol (`v26`) for both virtual desktop streaming and stereo VR games (`OpenXR Direct` via BasaltVR + OpenComposite, and `SteamVR`).
- **Wine/DXVK patch alignment**: `cranvr` maintains 14 Wine 11.10 patches (8 macOS/MoltenVK/Rosetta2-specific, 6 cross-platform game/SteamVR fixes) plus `dxvk-3.2.1-venus-shared-buffer.patch`. CranOS should build its Linux Wine container DLLs directly from `cranvr`'s shared cross-platform patchset (`0001` HLSL `isnan`, `0004` `wininet` lock, `0006` `wtsapi32`, `0007` `user32` `DwmGetDxSharedSurface`, `0013` `opengl32` shared `GLsync`) rather than maintaining separate clean-room shims.

## 8. Native Applications, Isolation & Self-Hosting

- **Native Cranpose processes**: Independently compiled ELF binaries (`cranos-user`) run in isolated Ring-3 `W^X+NX` address spaces with preemptive scheduling, generation-checked surface bindings (`Binding`), bounded audio queues, and revocable per-app private file grants.
- **Native self-hosting roadmap**: Offline content-addressed source/sysroot store (`source-store.md`), frozen dependency graphs (`build-volume.md`), isolated Ring-3 proc-macro workers, hosted `x86_64-unknown-cranos` PAL + native `rustc` (Cranelift/LLVM) toolchain, capability-based Ring-3 driver SDK with IOMMU isolation, and autonomous LLM driver generation/verification loop.
- **End of a session**: Restart and Shut Down end every program in order before the computer stops. The [rules](../crates/cranos-runtime/src/session_end.rs) are a state machine without hardware access.
  - A program that can keep its memory asks nothing. The rules are the same as for a close: its guest saves its files and a copy of its memory, so the program comes back with its unsaved work. The [boot test](../scripts/test_group_copy_boot.py) restarts the computer with two open programs.
  - Each window of another Linux program gets a close request, so the program can show its own question. An X11 program that does not know this request ends at once, as with a window manager on Linux. It stays open when one of its windows knows the request. After its last window the guest ends its programs, writes its files and stops. The X11 bridge of an older image does not know this order, so CranOS ends that guest itself after the last window. The guest writes its files first. The person decides about a guest that takes no close request.
  - Before a guest without a copy ends, a supervisor in the guest stops the programs and writes the files. It also stops the programs that [open_again.sh](../scripts/linux_app/open_again.sh) started for a later file.
  - A program that got the signal to end has time as long as its guest writes to a disk or to a folder of the host. After 5 seconds without a write the guest ends the rest by force. [files_written.h](../scripts/linux_app/files_written.h) counts the writes.
  - A panel names each program and each disk that still holds the restart. **Cancel** keeps everything that still runs. Each click on **Restart Anyway** allows one step for a program. First it gets the signal to end. After 10 seconds the next click stops the program, but its guest still writes its files. After 10 more seconds a click stops the guest. CranOS uses force without a click only for a guest without any sign of life. After 30 seconds the guest gets the order to write its files, because it can wait for a slow disk. After 30 more seconds without a sign of life it stops. The time in which the desktop stood still does not count. The panel shows each guest that does not answer.
  - A program that still runs 3 seconds after a request can have a question. Its window comes to the front one time, and the panel moves beside it. The button **Show** brings the window back. A program without a new picture for 10 seconds has the line "does not answer". A shared guest with an older display program gets no request, because its programs cannot take one. The panel names all its programs, and the click sends them the signal to end. The [boot test](../scripts/test_session_panel_boot.py) checks each case.
  - A close of one program keeps a copy of its memory, so the program comes back where it was. CranOS asks first whether a copy has a use. It has none when the storage service cannot watch the home folder, and when the display server of the guest cannot show its windows again. Such a program ends by the rules of a quit. A program that holds the graphics card in its main process cannot be copied either. Its guest learns this only when it begins with the copy. The guest then goes on, tells CranOS the reason and the name of the process, and the program gets the request to close. `/logs` has a line `[close]` with the reason.
  - The red button of a window means a close of this window. The last ordinary window of a program closes the program, and the memory rule above applies. A dialog, a tool window and a menu do not count. Any other window gets a request to close. The windows of a closed program go away at once and keep their places until its guest ends, because a program without a copy comes back with its question. A start during the save waits for the end of the guest, and the program then continues. `Quit` ends the program without a copy. A start during its end waits, and the program then starts new. The menus name the difference: `Continues later` and `Starts new`. The desktop draws this button for each window, so it works the same for each program. A program can still draw a close button of its own. CranOS does not see a click there, and the program then ends by its own rules.
  - A program that hangs would hang again at each start from its memory. So CranOS asks a program before the copy if it answers. The guest declares that it knows this question. The display program of a Wayland guest sends the ping of `xdg_wm_base`, and the X11 program sends `_NET_WM_PING`. A program without support for the ping counts as answering. After 4 seconds without an answer a panel says that the program does not answer. **Wait** changes nothing. **End** stops the program and deletes its memory. A program from its memory gets the same question at its start, and its panel has **Start New**. The [rules](../crates/cranos-runtime/src/silence.rs) are the same for each program.
  - A program can also end by its own menu. Its guest then ends too, because the next start would bring back a guest without a window. The guest ends one second after the last window and the last program. Services do not count as programs: the sound program and other processes that are older than the session, and processes of the message bus. The message bus can also start the process with the window of a program, so such a process gets 30 seconds for its window. Such a process can also copy files without a window. The guest stays while such a process opens files for writing or moves in them, and 10 seconds longer. CranOS does not see a process that writes only through mapped memory or at fixed places of a file. Some programs stay without a window, for example with a symbol in a tray. CranOS has no tray, so the red button of such an empty guest works as `Quit`. The [rule](../crates/cranos-runtime/src/silence.rs) needs the exact number of windows from the guest. A window without a frame counts, for example a splash screen. A shared container keeps its memory also without a window, because its next program starts there.
  - A quit asks the windows, ends the program in order and deletes the copy, so the next start is fresh. A panel with **Cancel** and **Force Quit** appears after 8 seconds. CranOS forgets the wish after one minute, because the person can answer the question of the program with "Cancel". In a guest with several programs only this program ends. The [boot test](../scripts/test_close_boot.py) closes, quits and forces programs, also one that hangs.
  - A program can end without a wish of the person. A panel then names the program and stays until a click. **Open Again** starts the program without its kept memory. The empty window goes away. A program that ends before its first window has its own message. The [boot test](../scripts/test_ended_program_boot.py) crashes a program, a guest and one of two programs in a guest.
  - A guest takes its memory when it uses it. CranOS starts no guest with too little free memory. The message names the missing size. The copies of closed programs on a disk leave the RAM first. A Windows guest needs room for its whole memory. A Linux guest needs room for 1152 MiB. Nine of ten programs stayed below this size in the [day test](../scripts/test_work_day_boot.py). Each running program keeps 384 MiB of this room for its growth. A program can still take more. A Windows guest then stands still before the step that needs memory, and it loses nothing. A panel says so. The guest goes on when another program closes, and **End It** ends it. A Linux guest without memory still ends. The [boot test](../scripts/test_guest_memory_boot.py) refuses a guest, starves one and ends one by a click.
  - The storage service writes and unmounts the volumes after the last guest has ended and the memory of each closed program is on the disk. The panel names these programs. It also says when CranOS saves its list of these programs, deletes old memory from the disk, makes the file for the copies or ends a program of its own. **Restart Anyway** then ends only this work. The panel also shows a slow disk.
  - `POST /reboot` and `POST /poweroff` do the same for a remote caller. The answer has the names in `waiting_for`. `GET /reboot` returns the state. The body `{"cancel":true}` stops the request. The computer keeps running when nothing closes and no person uses it for 75 seconds. `gives_up_in_s` has the rest of this time. A message on the desktop then names the open programs, and `outcome` is `out_of_time`. The body `{"force":true}` does not wait for programs.
  - Shut Down uses the ACPI state S5. The [boot test](../scripts/test_shell_boot.py) proves it in QEMU.
- **Battery**: The menu bar and Control Center show the battery of a laptop. CranOS warns at 10 and at 5 percent. The [reader](../crates/cranos-runtime/src/battery.rs) finds the registers by their names in the ACPI tables. It only reads them.
  - CranOS knows the names of Clevo laptops. A computer without these names shows no battery.
  - The [boot test](../scripts/test_battery_boot.py) gives QEMU an ACPI table with a battery in memory.
- **Brightness**: Control Center has a slider for the brightness of a laptop display. The brightness keys do the same. The [mailbox](../crates/cranos-runtime/src/brightness.rs) in the PCI configuration of an NVIDIA GPU takes the value, as the firmware does it.
  - CranOS uses the mailbox only when the ACPI tables name it and the GPU has it at the same place. It asks the GPU for the first time when a person looks at the slider or presses a key.
  - The slider ends at 5 percent, because the display is black at 0.
- **Buttons of the computer**: CranOS switches the computer to ACPI mode and takes the power button from the firmware. A press asks for a shutdown in the same panel as the menu. A long press still turns the computer off, because the hardware does that.
  - The [events](../crates/cranos-runtime/src/acpi_events.rs) of the controller get their meaning from the ACPI tables of the computer. CranOS does nothing for the sleep key and the lid.
- **Lock screen**: A password closes the desktop at each start, with the menu item **Lock Screen** and with the shortcut Super+L. The [rules](../crates/cranos-runtime/src/lock.rs) are a state machine without hardware access.
  - The lock screen is a second user interface over the whole picture. The desktop draws nothing behind it, so `/screen.bmp` and a headset show the lock screen too. Open programs continue.
  - A person types a password only at this computer. Keys and clicks from the network do not reach the lock screen. The same screen sets, changes and removes the password.
  - A locked computer answers a remote caller only with its token. Without a configured token only `/health` and `GET /reboot` answer.
  - `EFI/cranos/LOCK.KEY` holds a salt and the result of PBKDF2 with HMAC-SHA256. One check takes about 0.3 seconds. `LOCKTRY.DAT` counts the wrong attempts before each check, so a restart gives no new attempt. When the disk does not take the number, the check begins 30 seconds after the key. A power cut then gives no fast attempts, and a bad disk does not lock the person out. After five wrong attempts the wait grows from 30 seconds to 15 minutes.
  - A damaged password file uses its copy `LOCK.BAK`. Without a good copy the computer stays locked. The person starts another system and removes `LOCK.KEY`. The memory of the programs behind the password does not open then. These programs start new, and their files stay.
  - The display can turn off after 2 to 30 minutes without a key or a movement of the mouse. This is a black picture with the lowest brightness. The desktop locks then. Sound, a full screen program and an active headset keep the display on. CranOS cannot recognize a film without sound in a window, so a new installation has this setting on **Never**. Programs, installs and copies of memory go on behind the black picture. The first key or click only turns the display on. The [boot test](../scripts/test_idle_boot.py) closes a program behind it.
  - The password encrypts the saved memory of programs, see [saved memory with a password](private-files.md#saved-memory-with-a-password). It does not encrypt the files. Another system on this computer can read them.
  - The [boot test](../scripts/test_lock_boot.py) presses real keys in QEMU.

## 9. Crate & Module Map

| Path | Responsibility |
| :--- | :--- |
| `crates/cranos-boot` | Stage-1 UEFI loader, 1 GiB/2 MiB identity+high-half page tables, Slot A/B/Recovery selection |
| `crates/cranos-boot-info` | Shared ABI structs, trial watchdog, slot metadata, power-loss-safe generation commit |
| `crates/cranos-runtime` | `#![no_std]` pure logic: `frame_pool`, `vcpu_sched`, `vlapic`, `vm_snapshot` (`CRANSNP1`/`CRANDSK2`/`CRANDSK3`/`CRANIDX1`), `npt_plan`, `gpu_service`, `system_config`, `clipboard`, `audio`, `block_volume` |
| `crates/cranos-kernel` | Bare-metal OS: `svm`/`svm_smp`/`npt`/`iommu`, `vm_snapshot_host`/`vm_snapshot_store`, `nvgpu*`, `gpu_bridge`, `nvme`/`ext4`/`ntfs`/`zim`, `net`/`tls`/`wifi`, `vr_host`, `desktop`/`ui` |
| `crates/cranos-llm` | `#![no_std]` GGUF v2/v3 parser, tokenizers, AVX2/AVX-VNNI CPU kernels, KV prefix cache |
| `crates/cranos-window` | Native Cranpose window/input/framebuffer contract |
| `scripts/linux_app/` | Guest container builder (`build.py`), `wl_headless.c`, `cranos_snap_wait.c`, `x11.c`, `vfs_ro.c`, `net.c`, `vr_audio.c` |
| `scripts/gpu_service/` | AMD-Vi `gpu-service` image builder, Venus/NVENC daemon, KMS display owner |
