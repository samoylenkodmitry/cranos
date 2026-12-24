# CranOS Architecture

CranOS is a bare-metal x86_64 Rust operating system designed for full software ownership: native Cranpose desktop and isolated processes, direct bare-metal GPU compute for local LLMs, hardware-accelerated isolated Linux/Wine/SteamVR containers with `<80 ms` persistent CoW snapshots, bare-metal CranVR headset streaming, and an offline self-hosting compiler/driver path.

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
        CONT["Linux / Wine / SteamVR Containers<br/>Dynamic vCPUs & RAM · Mesa Venus<br/>Live Snapshots · Host VFS Grants"]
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
  - Linux reads its first time from the [clock registers](../crates/cranos-runtime/src/win_platform.rs) of the computer. CranOS answers with the hardware clock in UTC. The storage service has no other source of the time, so this gives the dates of new files. A program also asks CranOS for the time after its start. Neither gets the time from the network. While CranOS does not know the time, the registers are zero. Linux then starts in 1999. The [date test](../scripts/test_file_dates_boot.py) makes files in each way.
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

A single physical RTX Turing GPU (`TU106M`) currently serves two acceleration domains with automatic activation and zero manual UI toggles:

```mermaid
flowchart TB
    GPU["Physical NVIDIA RTX GPU (TU106M, 8 GiB GDDR6)"]

    subgraph MODE1["Mode A: Bare-Metal Native Compute (Default for LLMs)"]
        GSP["Direct GSP-RM 570.144 (Ring-0 nvgpu.rs)<br/>5-Level MMU · 54 Audited sm_75 SASS Kernels<br/>40L LFU-LRU MoE Cache + DFlash2 Q4_0"]
        DMA["TURING_DMA_COPY_A (64 us UI Blit)<br/>GOP BAR1 [0..16 MiB) Preserved"]
    end

    subgraph MODE2["Mode B: Virtualized Graphics (AMD-Vi GPU-Service)"]
        IOMMU["AMD-Vi Hardware IOMMU Isolation"]
        SVC["gpu-service Micro-VM (nvidia.ko + virglrenderer)"]
        VENUS["Mesa Venus (capset 4) · Two-Phase NPT Blob Revocation"]
        NVENC["Hardware NVENC + KMS Multi-Display"]
    end

    GPU <-->|"Auto on Model Load<br/>Clean booter_unload on Release"| GSP
    GSP --- DMA
    GPU <-->|"Auto on Venus/VR Launch<br/>Resident once Display Owned"| IOMMU --> SVC
    SVC --> VENUS & NVENC
```

- **Automatic GPU ownership**:
  - Loading a GGUF model automatically activates bare-metal GSP-RM (`nvgpu::init_gsp()`) when the GPU is idle (`RTX 2070 · Auto`), runs inference at up to **183.6 tok/s**, and cleanly releases GSP (`booter_unload`, keeping GOP BAR1 intact) on model unload.
  - Launching any Venus/VR container automatically unloads bare-metal GSP if active, binds the GPU behind AMD-Vi into `gpu-service`, and exposes isolated Mesa Venus Vulkan + hardware NVENC to any number of concurrent Linux/Wine/SteamVR containers.
  - **Hardware constraint on Turing**: Once `gpu-service` owns the physical display GPU, tearing it down via PCIe FLR resets `PDISP` (blanking eDP/HDMI until reboot), so `gpu-service` stays resident for the rest of the session (LLMs loaded afterward fall back cleanly to 16-core AVX2 CPU).
  - **Target unification**: Replace the `gpu-service` Linux VM with a single native CranOS GPU/Vulkan driver owning display scanout, native Cranpose shaders, bare-metal LLM compute, and guest Venus queues simultaneously under one VRAM arbiter with zero mode switching.

## 5. Isolated Containers & Instant (`<80 ms`) Live Snapshots

### The container model

CranOS writes its own software for bare metal and runs it with full acceleration. A program for Linux or Windows is legacy software from somebody else. CranOS runs it only while its own program for this work does not exist. Each such program runs in a container. This model works like the zygote of Android.

```mermaid
flowchart LR
    IMG["Image<br/>one program or a group"] -->|"install or update"| STORED["Stored container<br/>started once, no program, no home"]
    STORED -->|"kept on the disk<br/>over a power off"| STORED
    STORED -->|"click: copy-on-write fork"| RUN["Running container"]
    KEPT["Kept program<br/>memory of its container"] -->|"click: copy-on-write fork"| RUN
    RUN -->|"close"| KEPT
    RUN -->|"quit"| GONE["Container ends<br/>the home stays"]
```

| Word | Meaning | Name in the code |
| --- | --- | --- |
| Container | An AMD SVM guest with its own image, home and permissions. One program has it alone, or a group shares it. | `Entry`, `share_group` |
| Stored container | The memory of a container that has started and waits for a program. It holds no program and no home. | `base:<image>` |
| Kept program | The memory of a container at the close of its program. | `app:<key>` |

These rules hold for each change:

1. **Our own software comes first.** A container is for a program that CranOS does not have yet.
2. **Each foreign program runs in a container.** It has its own container, or a person puts it into a shared one. No foreign program runs beside the kernel or in the desktop.
3. **A click never waits for the start of an operating system.** The container comes from a stored container or from a kept program. This is also true for the first click after a cold power on. It is true for a program that nobody opened before. An empty container appears at once. The program then starts in it.
4. **The stored container is there before the click.** The install of an image makes it. An update of the image or of the guest tools makes it again. It stays on the disk while the computer is off. A cold start is the work that makes a stored container. For a person it is a fault. The log must name the reason.
5. **The life of a program is the life of its container.** A fork gives a clean container. It gets the home, the files and the permissions of this start. The program starts, or the kept program continues. The red button of its last window keeps it. Quit ends it and deletes its memory. A person can switch the keeping off for a container. The kept memory is on the disk, so it is encrypted. After the end of a container only its home stays.
6. **An installed Linux system is legacy and no part of CranOS.** CranOS starts no program from its root folder. It makes no `chroot` into it and mounts no part of it into a container as the system. It takes no kernel, library or package from it while it runs. CranOS must work on a computer without a Linux system. The partition of such a system can still serve as plain storage. CranOS keeps its own files there in the folder `cranos`: images, stored containers and homes. It uses no other file of that system by itself. A person can open files there or grant a folder to a container.
7. **An installed Windows can be a container and a storage.** As a container CranOS boots it in a guest. The guest only reads the real disks. Its changes go into a layer of the container, so the installed system stays as it is. As storage its volumes can hold a game library or a home folder. A container gets such a folder through a grant. The storage service does the reads and writes. CranOS starts no program of that Windows outside of a container.
8. **The same rules hold for Linux and Windows.** A new kind of container gets a stored form before a person sees it in the launcher.
9. **Each program behaves in the same way.** The desktop draws the same frame with the same buttons around each window. A button, a key and a menu entry do the same for each program. No code asks for the name of a program or guesses from its title what it is. CranOS uses what each program can say through a standard: the desktop entry with its name, icon and file types, the package, and the Wayland protocols. A program that needs help gets a change of the general rule, or a setting that each container has. The kind of a container, for example Wine, is a field of the image.

The `chroot` in [`launch.sh`](../scripts/linux_app/launch.sh) is not against rule 6. The guest moves there from its start disk to the root of its own image.

#### What is not there yet

The rules are the goal for each change. The code does not reach them all today. The [list of faults](https://github.com/samoylenkodmitry/cranos/issues/415) has the state and the owner of each point.

| Gap | Rule | Point |
| --- | --- | --- |
| Only the first image of the catalog gets a stored container without a request of a person. | 3, 4 | 85 |
| A Windows program that Wine starts from its own file, Steam VR, video encoding and a container with a graphics card of its own start cold. | 3, 8 | 101 |
| Windows 11 starts cold. Its changes stay in the RAM and are gone after the stop. | 3, 5, 8 | 102 |
| A shared container and a program with a mounted folder do not become kept programs. A program with a home on NTFS always starts new. | 3 | 84, 87 |
| Nobody can switch the keeping off for a container. The kept memory is not encrypted. | 5 | 88, 110 |
| The red button ends a program that draws its own title bar. | 5, 9 | 108 |
| Some code still asks for the name of a program, for example for its file types and its display name. | 9 | 109 |
| The store has at most 8 GiB and never grows. It cannot hold the containers of many images. | 4 | 103 |
| The graphics service, a container with a graphics card of its own and the compiler guest take their kernel from `/boot` of an installed Linux system. Other guests do it when `/cranos` has no kernel for them. | 6 | 104 |
| `build.py` and `arch_pkg.py` copy programs from an Arch system. The App Installer in CranOS does not need them. | 6 | 105 |

### How the memory of a container is kept

Every Linux/Wine/AUR container shares the same generic snapshot pipeline — zero per-app hardcoding.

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
    H-->>S: In steps of the main loop: remove the old entry, SHA-256 and write each chunk, flush, flip A/B CRANIDX1 bank

    Note over U,G: Instant Restore — 60.8 ms warm / 64.7 ms post-reboot first click
    U->>H: Click app in Launcher
    H->>H: Check the guest image fingerprint and home write sequence before restore
    H->>H: Fork read-only 2 MiB NPT leaves (8–28 us), restore all vCPUs/LAPIC/VirtIO, inject fresh cookie
    H->>G: Resume vCPUs (rax = 1); re-inject VMCB_EXITINTINFO on CoW NPF stack faults
    G->>U: SIGHUP wl_headless/x11 -> immediate HC_PRESENT_XRGB cached frame (<20 ms)
    G->>G: Rebind virtio_gpu -> SIGUSR2 vk_init -> SIGCONT app -> dispatch open_file/open_url
```

- **Snapshot container format**:
  - The `CRANSNP1` v4 manifest records the guest image size and the SHA-256 digest of its 1 KiB ext4 superblock. Each image build creates a filesystem UUID. The digest also covers the write time. Image builders must issue a new UUID when replacing content outside the filesystem.
  - The host checks the container key and image identity before any base or application restore. It also checks guest memory, vCPU count and the home volume fingerprint. A mismatch or an unreadable image identity forces a cold launch. The decoder still accepts v1 through v3 manifests. Installed guests cold start once because those manifests lack an image fingerprint. The slot index and home volume formats stay unchanged.
  - A program with a host folder as its home continues only when nobody changed that folder. The storage service watches the folder from the click on the close button. The copy of the memory holds a random number. The service forgets the number at the first change. The [rules](../crates/cranos-runtime/src/home_mark.rs) describe the three steps. The [boot test](../scripts/test_home_mark_boot.py) changes the home in each way that a person can use. The marks exist on ext4, btrfs, XFS and F2FS. An ext4 volume keeps them across an eject, unless another system mounted it for writing. With another file system or an older `STORAGE.CPO` such a program starts fresh after each close.
  - **`CRANDSK2` + `CRANIDX1` persistent store**: Raw verified non-sparse NVMe extents inside `vol0:/cranos/snapshots.img` with alternating power-loss-atomic A/B SHA-256 index banks, 16-core SHA-256 verification, and incremental post-boot background prefetch in short steps.
- **Memory of a closed program**: The guest never runs again after a close, so its snapshot takes over its 2 MiB blocks. No copy happens in the RAM. A block can belong to several snapshots after a restore. [`FramePool`](../crates/cranos-runtime/src/frame_pool.rs) counts them. A guest with a passed-through device and a snapshot of a running guest still need a copy.
  - The way to the disk is a [job](../crates/cranos-kernel/src/vm_snapshot_store/save.rs) of the main loop. A step hashes at most 512 KiB and gives it to the drive. The index names a copy only after the flush of all its chunks. A power cut or a failed write thus leaves no half copy. The load checks each hash. A restart first completes the jobs.
  - A start of the program uses the copy in the RAM and ends the job. `GET /vm/snapshots` lists the running jobs in `saving`. The list `only_in_ram` has the closed programs that a restart starts new, for example without a `snapshots.img`.
  - A start of another program can need the memory of a copy. A copy on the disk then leaves the RAM first. The start waits up to 5 seconds for an unfinished copy. A copy without a place on the disk leaves last, and the desktop names its program. The same order applies when running guests leave less than 128 MiB free.
  - A start can need a memory that is only on the disk. The [load](../crates/cranos-kernel/src/vm_snapshot_store.rs) reads it in steps of the main loop. A step reads some chunks and checks their hashes on all processors. It takes about 2 ms or one chunk. No step waits for a slow disk: the desktop core gives a new request 1 ms, and the answer can come in a later step. The search for the store file, its index and a removal from the index work in the same way. A program with a home of its own starts after the flush of the removal. After an error the load reads the memory a second time. The window shows the percentage. A person can close the window in that time, and the copy stays on the disk for the next start. A new copy waits for the end of the load before it takes the place of an old one.
  - `GET /desktop/pause` returns the longest time between two passes of the main loop since the last call. The [boot test](../scripts/test_close_copy_boot.py) uses it as a limit for a close and for a start. It also checks `disk_us` with a disk that needs 100 ms for each request. `disk_us` is the longest wait for the disks and for the storage service in one pass. `saving` is true while a changed setting is not on the boot partition yet.
- **Hardware correctness invariants**:
  - `VMCB_EXITINTINFO` (`0x088`) is re-injected into `VMCB_EVENTINJ` whenever a CoW write `VMEXIT_NPF` interrupts event delivery onto a read-only kernel stack (AMD APM §15.20).
  - Every guest-RAM-writing hypercall (`HC_NET_RECV`, `HC_VFS_RO`, `HC_OPEN_INBOX_*`, `HC_CLIPBOARD_GET`, `HC_ZYGOTE_RECV`) privatizes CoW chunks before DMA/host writes.

## 6. Storage, Host VFS Grants & Clipboard Gate

- **NVMe I/O**: Writeback mode (`nvme::OpenDisk::write`) with advertised `VIRTIO_BLK_F_FLUSH` honoring explicit guest `VIRTIO_BLK_T_FLUSH` barriers and BSP contiguous write coalescing.
- **Flush**: A writable partition of the storage guest offers `VIRTIO_BLK_F_FLUSH`. An fsync in a folder home becomes an NVMe flush. A failed flush makes the volume read-only until the storage guest starts again. The [boot test](../scripts/test_storage_faults_boot.py) drops the write cache of a [test disk](../scripts/fault_disk.py) after a clean stop. It also lets the disk refuse each flush. An eject syncs each volume, and the desktop names the volumes that did not save every change. A slow disk may need more than the 15 s of a request. The storage guest then keeps running until everything is saved.
- **Files on one partition**: CranOS writes the snapshot store and the homes in image files past their file system, as Linux writes a swap file. The storage service can have the same partition mounted for other files. CranOS claims the blocks of each such file. The service tells the blocks when it has the volume. Without the service CranOS reads them itself, but only while the journal is empty. The service refuses each request that reads, changes or moves a claimed file. CranOS refuses a write of the service into claimed blocks. That volume is read-only from then on, and the log has a line with `fault`. After a start the service gets the open claims first and compares the blocks. The EFI image and `STORAGE.CPO` belong together: an older `STORAGE.CPO` gets a partition with a claimed file only for reading, so its home folders stay closed. The [boot test](../scripts/test_shared_partition_boot.py) covers an eject, a disk reset and a loss of power with open claims.
- **Open files without a name**: A program can delete or replace a file while it has this file open or mapped. The guest then keeps the content in the hidden folder `.cran-save-open` at the top of the home or of the mounted folder. It deletes the content after the last use, and the folder with the last content in it. No program of the guest sees this folder. A replaced name leads to the old or to the new file at every moment. After a loss of power at this moment, the old content can stay under the name of the temporary file. The next guest with the same home deletes content that a stopped guest left there. A mounted folder can belong to more than one guest. There a guest deletes only content that is older than 30 days. A guest that continues from its saved memory still has its files. Limits: a full disk can refuse the hidden folder, so the content goes at once. A guest does not learn that Files or another guest deleted a file. An installed program gets this behaviour with a new image. The [boot test](../scripts/test_home_files_boot.py) runs the [checks](../scripts/test_home_files.c) in a home and in a mounted folder.
- **Disk faults**: The driver ends a lost command with an abort or a controller reset. See [private files](private-files.md#a-disk-that-stops-answering-or-leaves).
- **Filesystems**: Pure-Rust `ext4`, `NTFS`, `exFAT`, `FAT32`, and `ISO 9660` drivers plus a host-mediated read-only/overlay-CoW VFS hypercall (`HC_VFS_RO`) that mounts host files, directories, and Windows Steam NTFS libraries directly into containers without copying.
- **Persistence**: Per-container dedicated ext4 volumes (`home=<uuid>`), host directories (`home=dir:/...`), or ephemeral tmpfs overlays (`Temporary`), configurable live via `/EFI/cranos/LINUX.CFG` or `POST /config/containers`.
- **Granted folders**: A program in a guest can send file requests without the kernel of its guest. CranOS sends the length of the granted folder with each request. The storage service follows no link after it. The guest kernel reads a link with `OP_READLINK` and resolves it in its own tree. A `STORAGE.CPO` without `guest-base-v1` follows such links. The kernel log and `guest_folders` in `/storage/service` report it.
- **File requests without the desktop core**: The processor of a program guest sends its file request to the storage service itself and waits up to 3 ms for the answer. The desktop core continues with a request that needs longer, for example for a disk. It also does the requests for a disk without the storage service. Only the desktop core uses the disk drivers. `GET /storage/service` counts how the requests ended. Code: `svm_smp/direct_vfs.rs` and `storage_rpc.rs`.
- **USB sticks**: Each open stick has its own storage guest with 256 MiB at most. The guest gets the blocks of this stick only. It has no network and no other volume. So a damaged file system or a slow stick never stops the disks of the computer. At most four sticks are open at a time. CranOS looks at a new stick with a few reads of the desktop core and gives its volumes the names `usb1`, `usb2` and so on. A name and the number of a disk never come back in a session, so an old request never reaches another stick. The guest starts when a person or a program opens the stick for the first time. A guest that ends by itself gets one more try, and after that the stick stays closed until it is plugged in again. Files shows a stick only for reading now, and CranOS writes no byte to it. The driver does its work in small steps beside the desktop. Code: `sticks.rs` (runtime and kernel) and `xhci/storage.rs`. The [boot test](../scripts/test_usb_files_boot.py) covers a pull during a copy and under a program, two sticks that change their places, the fifth stick, a guest that ends and a slow stick. Limits: a stick behind a USB hub does not appear. CranOS notices a card that leaves its reader at the next request.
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
- **End of a session**: Restart and Shut Down ask every program to close before the computer stops. The [rules](../crates/cranos-runtime/src/session_end.rs) are a state machine without hardware access.
  - Each window of a Linux program gets a close request, so the program can show its own question. An X11 program that does not know this request ends at once, as with a window manager on Linux. It stays open when one of its windows knows the request. After its last window the guest ends its programs, writes its files and stops. The X11 bridge of an older image does not know this order, so CranOS ends that guest itself after the last window. The guest writes its files first. A guest that takes no close request saves its files and a copy of its memory. It continues from this copy when the copy is on the disk. Otherwise the person decides.
  - Before a guest without a copy ends, a supervisor in the guest stops the programs and writes the files. It also stops the programs that [open_again.sh](../scripts/linux_app/open_again.sh) started for a later file.
  - A program that got the signal to end has time as long as its guest writes to a disk or to a folder of the host. After 5 seconds without a write the guest ends the rest by force. [files_written.h](../scripts/linux_app/files_written.h) counts the writes.
  - A panel names each program and each disk that still holds the restart. **Cancel** keeps everything that still runs. Each click on **Restart Anyway** allows one step for a program. First it gets the signal to end. After 10 seconds the next click stops the program, but its guest still writes its files. After 10 more seconds a click stops the guest. CranOS uses force without a click only for a guest without any sign of life. After 30 seconds the guest gets the order to write its files, because it can wait for a slow disk. After 30 more seconds without a sign of life it stops. The time in which the desktop stood still does not count. The panel shows each guest that does not answer.
  - A program that still runs 3 seconds after a request can have a question. Its window comes to the front one time, and the panel moves beside it. The button **Show** brings the window back. A program without a new picture for 10 seconds has the line "does not answer". A shared guest with an older display program gets no request, because its programs cannot take one. The panel names all its programs, and the click sends them the signal to end. The [boot test](../scripts/test_session_panel_boot.py) checks each case.
  - A close of one program keeps a copy of its memory, so the program comes back where it was. CranOS asks first whether a copy has a use. It has none when the storage service cannot watch the home folder, and when the display server of the guest cannot show its windows again. Such a program ends by the rules of a quit.
  - A quit asks the windows, ends the program in order and deletes the copy, so the next start is fresh. A panel with **Cancel** and **Force Quit** appears after 8 seconds. CranOS forgets the wish after one minute, because the person can answer the question of the program with "Cancel". In a guest with several programs only this program ends. The [boot test](../scripts/test_close_boot.py) closes, quits and forces programs, also one that hangs.
  - A program can end without a wish of the person. A panel then names the program and stays until a click. **Open Again** starts the program without its kept memory. The empty window goes away. A program that ends before its first window has its own message. The [boot test](../scripts/test_ended_program_boot.py) crashes a program, a guest and one of two programs in a guest.
  - The storage service writes and unmounts the volumes after the last guest has ended and the memory of each closed program is on the disk. The panel names these programs. **Restart Anyway** then drops only these copies. The panel also shows a slow disk.
  - `POST /reboot` and `POST /poweroff` do the same for a remote caller. The answer has the names in `waiting_for`. `GET /reboot` returns the state. The body `{"cancel":true}` stops the request. The computer keeps running when a program stays open for 75 seconds. The body `{"force":true}` does not wait for programs.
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
  - A damaged password file uses its copy `LOCK.BAK`. Without a good copy the computer stays locked. The person starts another system and removes `LOCK.KEY`.
  - The display can turn off after 2 to 30 minutes without a key or a movement of the mouse. This is a black picture with the lowest brightness. The desktop locks then. Sound, a full screen program and an active headset keep the display on. CranOS cannot recognize a film without sound in a window, so a new installation has this setting on **Never**. Programs, installs and copies of memory go on behind the black picture. The first key or click only turns the display on. The [boot test](../scripts/test_idle_boot.py) closes a program behind it.
  - The password does not encrypt the disk. Another system on this computer can read the files.
  - The [boot test](../scripts/test_lock_boot.py) presses real keys in QEMU.

## 9. Crate & Module Map

| Path | Responsibility |
| :--- | :--- |
| `crates/cranos-boot` | Stage-1 UEFI loader, 1 GiB/2 MiB identity+high-half page tables, Slot A/B/Recovery selection |
| `crates/cranos-boot-info` | Shared ABI structs, trial watchdog, slot metadata, power-loss-safe generation commit |
| `crates/cranos-runtime` | `#![no_std]` pure logic: `frame_pool`, `vcpu_sched`, `vlapic`, `vm_snapshot` (`CRANSNP1`/`CRANDSK2`/`CRANIDX1`), `npt_plan`, `gpu_service`, `system_config`, `clipboard`, `audio`, `block_volume` |
| `crates/cranos-kernel` | Bare-metal OS: `svm`/`svm_smp`/`npt`/`iommu`, `vm_snapshot_host`/`vm_snapshot_store`, `nvgpu*`, `gpu_bridge`, `nvme`/`ext4`/`ntfs`/`zim`, `net`/`tls`/`wifi`, `vr_host`, `desktop`/`ui` |
| `crates/cranos-llm` | `#![no_std]` GGUF v2/v3 parser, tokenizers, AVX2/AVX-VNNI CPU kernels, KV prefix cache |
| `crates/cranos-window` | Native Cranpose window/input/framebuffer contract |
| `scripts/linux_app/` | Guest container builder (`build.py`), `wl_headless.c`, `cranos_snap_wait.c`, `x11.c`, `vfs_ro.c`, `net.c`, `vr_audio.c` |
| `scripts/gpu_service/` | AMD-Vi `gpu-service` image builder, Venus/NVENC daemon, KMS display owner |
