# CranOS

CranOS (**v0.13**) is a bare-metal x86_64 operating system written in Rust and assembly. It boots directly from UEFI into a [Cranpose](https://github.com/samoylenkodmitry/Cranpose) framebuffer UI and runs local LLMs directly on hardware with **zero Linux kernel, zero `nvidia.ko`, and zero CUDA runtime**.

Supported model families include **`Qwen4-35B-A3B`** (`qwen4exp`, hybrid RTX 2070 + CPU MoE offload), **`ZeroApp-2B`** (`Q8_0`, 100% bare-metal RTX 2070 compute), **`Inkling-2-Mini`** (`inkling2_loop`, looped MoE with `LoopCD` and `RouteCrack 2.0`), and dense **`Qwen3` / `Qwen2` / `Llama-3`** models. Beyond inference, CranOS acts as a self-contained hardware rescue and forensics OS with NVMe SMART/error-log auditing, read-only NTFS and ext4 access, backup-first FAT32 ESP repair, a hardware-enforced Ring-3 `W^X+NX` sandbox, bare-metal Gigabit Ethernet, HTTP KVM, VNC (`:5900`), an OpenAI-compatible LAN API, CLI tooling, and an MCP server.

<img width="4080" height="3072" alt="CranOS running bare metal on a Clevo Ryzen 9 3950X laptop" src="https://github.com/user-attachments/assets/4428a3a0-dd12-422d-b397-8b6b81de3f61" />

https://github.com/user-attachments/assets/ff6946e1-d90a-491f-a782-d7b3f6d4dc53

## Speed Benchmarks

### End-to-End LLM Inference

All `samarch` numbers were measured on **real bare metal** (Clevo laptop, AMD Ryzen 9 3950X 16-core Zen 2 at `3500 MHz` P0, 64 GiB DDR4, NVIDIA GeForce RTX 2070 Mobile `TU106M` 8 GiB GDDR6, Samsung 9100 PRO 4TB NVMe, zero OS underneath). `samarch-1` numbers were measured in QEMU + OVMF + KVM on an Intel Core i5-12400 (`AVX-VNNI + AVX2`).

| Model | Quant / Size | Arch | Host & Mode | Backend | Decode (`tok/s`) | Effective BW | TTFT (cold / KV hit) | Load / Parse / Upload | Speedup vs CPU |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| **ZeroApp-2B** (`Bf16_V21`) | `Q8_0` (`2,555 MiB`) | `llama` (`42L`) | `samarch` bare metal | **RTX 2070** (`100%` VRAM, 550 QMDs) | **92.9** greedy / **83.9** sampled | **222.1 GB/s** | `644 ms` / `386 ms` | `915 ms` / `224 ms` / `1,791 ms` | **6.5x** (`9` vs `68 ms` 1-tok) |
| **ZeroApp-2B** (`Bf16_V21`) | `Q8_0` (`2,555 MiB`) | `llama` (`42L`) | `samarch` bare metal | Ryzen 9 3950X (`16c` AVX2+FMA) | `14.2` | `34.0 GB/s` | `941 ms` | `881 ms` / `225 ms` / — | `1.0x` |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | `samarch` bare metal | **Hybrid RTX 2070 + 3950X (`16c`)** (`12L` `Q4_K` + all dense in VRAM, 1,120 QMDs) | **31.8** greedy / **31.4** sampled | **99.7 GB/s** | `2,498 ms` / `824 ms` | `12,022 ms` / `402 ms` / `2,065 ms` | **3.5x** (`32` vs `111 ms` 1-tok) |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | `samarch` bare metal | Hybrid RTX 2070 + 3950X (`8c`) | `31.3` greedy / `30.7` sampled | `98.4 GB/s` | `2,594 ms` / `843 ms` | `11,474 ms` / `397 ms` / `2,057 ms` | `3.6x` (`32` vs `114 ms` 1-tok) |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | `samarch` bare metal | Ryzen 9 3950X (`16c` AVX2+FMA, 1-tok parity) | `9.0` (`111 ms/tok`) | — | — | `12,022 ms` / `402 ms` / — | `1.0x` |
| **Inkling-2-Mini-V3** (`26.07B`) | `14,685 MiB` | `inkling2_loop` (`24P/48L`, `8/128` MoE) | `samarch-1` QEMU+KVM | Core i5-12400 (`6c` AVX-VNNI + `RouteCrack 2.0`, 89% accept) | `10.64` | — | — | — / `544 ms` / — | — |
| **Qwen3-4B** | `Q4_K_M` (`2,375 MiB`) | `qwen3` | `samarch-1` QEMU+KVM | Core i5-12400 (`6c` AVX-VNNI) | `14.9` | `37.1 GB/s` | `4,527 ms` | — | — |
| **Qwen3-0.6B** | `Q8_0` (`603 MiB`) | `qwen3` | `samarch-1` QEMU+KVM | Core i5-12400 (`6c` AVX-VNNI) | `58.3` | `36.9 GB/s` | — | — | — |

> Parity verified on every bare-metal GPU load: `ZeroApp-2B` BOS max logit diff `0.0152` (exact top-1 match `5 == 5`); `Qwen4-35B-A3B` 2-token max logit diff `0.2014` at `pos=0` (`25 == 25`) and `0.2898` at `pos=1` (`271 == 271`). Both hybrid `Qwen4-35B-A3B` legs settled at `86 C` CPU / `86 C` GPU (`3500 MHz` P0).

### Bare-Metal RTX 2070 (`TU106M`, `sm_75`) & System Microbenchmarks

| Metric | Measured on `samarch` | Notes |
| :--- | ---: | :--- |
| UEFI to Kernel Ready (`CRANOS_READY`) | `1,115 ms` | 16 physical cores, 3 xHCI, 2 NVMe, HDA, GbE, ext4 / FAT32 / NTFS |
| 16-Core Physical SMP Spin Barrier | `1,420–1,433 ns` | 200-barrier calibration across dual CCDs (`mask=0xffff`) |
| NVMe Sequential Read (`ext4 vol0`) | `2.9–3.1 GiB/s` | `35,579 MiB` streamed in `11,474–12,022 ms` (`Samsung 9100 PRO 4TB`) |
| GSP-RM `570.144` Cold Init | `1,286–1,297 ms` | 5 firmware blobs (`136 ms`), FWSEC-FRTS, SEC2 `booter_load`, GOP BAR1 preserved |
| PCIe Gen3 x16 DMA (`H2D` / `D2H`) | `12.8 GB/s` / `13.2 GB/s` | `TURING_DMA_COPY_A` (`0xC5B5`) |
| GDDR6 Read Kernel (`bw_read`) | `288.5 GB/s` | `TURING_COMPUTE_A` (`0xC5C0`), P-state `0x1` (`P0` boost) |
| Single `matvec_q8_0_dp4a` | `293.8 GB/s` | Zero-relocation precompiled `sm_75` SASS |
| 16-Chained `matvec_q8_0_dp4a` | **`338.1 GB/s`** | **96.1%** of `352 GB/s` GDDR6 peak bandwidth |
| `Qwen4-35B-A3B` VRAM Packing | `7,920 / 7,952 MiB` | `2,441 MiB` dense + `228 MiB` state/KV + `5,184 MiB` `12L` `Q4_K` (`32 MiB` free) |
| `ZeroApp-2B` VRAM Packing | `3,306 / 7,951 MiB` | All 42 `Q8_0` layers + `ctx=8192` KV cache (`4,645 MiB` free) |

## Screenshots

All bare-metal captures below were taken live at native **`1920x1080`** lossless resolution (`GET /screen.bmp?scale=1`, `0.13 s` per `6.2 MB` frame) from **CranOS v0.13** over its built-in Gigabit TCP stack. Click any image to view pixel-exact `1920x1080`.

### `Qwen4-35B-A3B` — Hybrid Bare-Metal RTX 2070 + CPU (`1920x1080`)
![Qwen4-35B-A3B running hybrid bare metal on RTX 2070 and Ryzen 9 3950X](docs/screenshots/qwen4_35b_hybrid_gpu.png)
*3-turn chat with incremental KV prefix reuse: `12` native `Q4_K` routed-expert layers (`blk.10..=21`) + all `40` always-active layers in `7,920 MiB` VRAM, async GPU shared expert overlap across `28` CPU routed-expert layers. Shown here during a hot back-to-back session (`30.0` / `29.7 tok/s`, `89 C` CPU / `88 C` GPU); isolated steady runs reach **`31.8 tok/s`** greedy / **`31.4 tok/s`** sampled (`99.7 GB/s`).*

### `ZeroApp-2B` — 100% Bare-Metal RTX 2070 GDDR6 (`1920x1080`)
![ZeroApp-2B Q8_0 running 100% on bare-metal RTX 2070](docs/screenshots/zeroapp_2b_rtx2070.png)
*All 42 `Q8_0` layers (`550` hardware-chained `QMDV02_03` descriptors) running directly on `TU106M` with zero Linux, `nvidia.ko`, or CUDA. Shown here during a hot back-to-back session (`86.5` / `86.2 tok/s`, `206.8 GB/s`); isolated runs reach **`92.9 tok/s`** greedy (`222.1 GB/s`).*

### Hardware Triage & Silicon Forensics — `F9` (`1920x1080`)
![F9 Hardware Triage UI catching NVMe media errors](docs/screenshots/triage_f9_bare_metal.png)
*Live NVMe SMART audit flagging `[CRITICAL] media_err=49 err_log=935` on `nvme1`, GPT/NTFS/ESP volumes, AMD SMCA crash banks, PCIe ECAM/AER links, and ACPI table checksums (SSD serial numbers masked).*

### Bare-Metal NVMe/ext4 Model Chooser — `F7` (`1920x1080`)
![Bare-metal NVMe Model Chooser over HTTP KVM](docs/screenshots/model_chooser_nvme.png)
*Discovers `.gguf` files directly on NVMe ext4 above 4 GiB (`Qwen4-35B-A3B`, `ZeroApp-2B`, `Qwen3-4B`, `Inkling-2-Mini-V3`) with 16-core SMP barrier, Gigabit Ethernet, and Intel HDA status.*

### `ZeroApp-2B` CPU Baseline & Ring-3 `W^X+NX` Sandbox (`1920x1080`)
![ZeroApp-2B 16-core CPU baseline and exec_sandbox tool call](docs/screenshots/zeroapp_2b_cpu_sandbox.png)
*`14.2 tok/s` (`34.1 GB/s`) on 16 Ryzen 9 3950X cores, followed by a native XML tool call assembling and executing x86_64 machine code inside the hardware Ring-3 `W^X+NX` sandbox (`RAX=42` in `2995 ns`).*

### `Qwen3-4B` CPU `AVX-VNNI + AVX2` (`1280x800`, QEMU+KVM)
![Qwen3-4B Q4_K_M on 6 Intel P-cores with AVX-VNNI](docs/screenshots/qwen3_4b_avx_vnni.png)
*`14.9 tok/s` (`37.1 GB/s`) on 6 Intel Core i5-12400 P-cores with 1 GiB huge pages.*

## Architecture

- **`crates/cranos-boot`** (`x86_64-unknown-uefi`): Pure-Rust UEFI Stage 1 loader. Picks a linear 32-bit GOP framebuffer (preferring `1920x1080`), locates ACPI RSDP, optionally preloads a GGUF file (>4 GiB supported via FAT32 or 64-bit ext4 extent reader with `IoAlign`), embeds and maps the higher-half kernel ELF, builds 1 GiB/2 MiB 4-level page tables below 4 GiB, exits UEFI Boot Services, enables SSE/AVX, and jumps to the kernel.
- **`crates/cranos-kernel`** (`x86_64-cranos.json`): Higher-half x86_64 kernel hosting Cranpose directly on hardware:
  - **Direct NVIDIA Turing GPU Compute (`nvgpu*.rs`)**: Boots GSP-RM `570.144` bare metal via VBIOS FWSEC-FRTS/SB and SEC2 `booter_load` / `booter_unload` while preserving UEFI GOP BAR1. Implements 5-level Turing MMU VER2 (48-bit VA, 2 MiB huge + 4 KiB pages), `TURING_CHANNEL_GPFIFO_A` (`0xC46F`), `TURING_DMA_COPY_A` (`0xC5B5`), and `TURING_COMPUTE_A` (`0xC5C0`) `QMDV02_03` execution with `P0` boost and clean WPR2 teardown on unload/reboot. Embeds 11 zero-relocation `sm_75` SASS kernels for dense `Q8_0` (`nvgpu_kernels.rs`) and 19 zero-relocation `sm_75` SASS kernels (`75,904` bytes, zero `.nv.constant2`) for hybrid `qwen4exp` including native zero-repack `Q4_K` MoE `dp4a` (`nvgpu_qwen4_kernels.rs`). Gracefully falls back to CPU-only on non-Turing hardware.
  - **Core CPU, SMP & Isolation (`gdt.rs`, `idt.rs`, `mem.rs`, `smp.rs`, `ring0.rs`, `sandbox.rs`)**: 512 GiB identity mapping in 1 GiB huge pages with PAT Write-Combining for GOP, calibrated RDTSC nanosecond clock + CMOS RTC, ACPI MADT parser with AP trampoline (`INIT`/`SIPI`), lock-free atomic spin barriers with `MONITOR`/`MWAIT` C1 idle sleep, fault-trapping Ring-0 JIT arena, and hardware-enforced **Ring-3 `W^X+NX` sandbox** (verified `#PF`/`#GP`/timeout preemption traps on every boot).
  - **Storage & Forensics (`nvme.rs`, `ext4.rs`, `fat32.rs`, `ntfs.rs`, `forensics.rs`)**: Multi-controller PCIe NVMe driver streaming `>35 GiB` GGUF models above 4 GiB, ext4 reader, Windows NTFS reader, FAT32 ESP reader + backup-first writer, NVMe SMART & error logs (`0x01`), AMD SMCA/MCA crash banks, PCIe ECAM link/AER audit, and ACPI table checksum checks.
  - **Networking & Remote KVM (`net.rs`, `kvm.rs`)**: Bare-metal Realtek RTL8168/RTL8411B Gigabit Ethernet with sliding-window TCP, optional Bearer auth (`/EFI/cranos/token`), UDP `:9999` auto-discovery, RFB 3.8 VNC (`:5900`), browser HTTP KVM (`:8080/kvm`, `/screen.bmp`, `/input`), Wireshark `.pcap` capture, and OpenAI-compatible `/v1/chat/completions`.
  - **Power, Thermal, Input & Audio (`power.rs`, `xhci.rs`, `ps2.rs`, `serial.rs`, `hda.rs`, `cranscript.rs`)**: AMD Zen P-states & SMN `Tctl`, Intel DTS, Clevo `NH5xAx` ACPI EC dual-fan curve with guaranteed auto-duty rollback on reboot/panic, multi-controller USB xHCI with hot-plug HID keyboard/mouse, PS/2 & COM1 input, Intel HDA audio synth, and the CranScript VM.
  - **UI & Native Tools (`ui.rs`, `tools.rs`, `llm_session.rs`)**: Scrollable Cranpose chat UI, `F7` NVMe Model Chooser, `F9` Hardware Triage dashboard, and built-in rescue/system tools (`triage`, `esp_rescue`, `nvme_smart`, `hw_diag`, `grep_files`, `net_diag`, `exec_sandbox`, and more).
- **`crates/cranos-llm`** (`#![no_std]` + `alloc`): Zero-copy GGUF v2/v3 parser (including `I64`/`U64` arrays), byte-level BPE tokenizer (`Qwen4`, `Qwen3` ChatML, `Inkling-2`, and XML tool formats with incremental delta encoding), dense transformer (`Qwen3`/`Qwen2`/`Llama-3`), **`qwen4exp`** (40 trunk layers, Hyper-Connections, PLE `Q5_0` n-gram + gated dilated causal conv1d, Gated DeltaNet with modulo head mapping and sigmoid gate, QSA attention with IMRoPE and pooled sparse indexer, 256-expert top-8 MoE with dual-CCD 16c split), looped MoE **`inkling2_loop`** (Block Attention Residuals, SWA + full attention, `LoopCD`, lossless draftless `RouteCrack 2.0`), and AVX2 + FMA + F16C + AVX-VNNI kernels for `IQ4_NL`, `MXFP4`, `IQ4_XS`, `Q8_0`, `Q4_K`, `Q6_K`, `Q5_K`, `Q5_0`, `Q4_0`, `BF16`, `F16`, and `F32`.

## Prerequisites and Build

CranOS builds against upstream `Cranpose` `main` using its `framebuffer`, `embedded-default-font`, and `host-timers` features.

```bash
# Build dist/cranos.efi (embeds cranos-kernel inside cranos-boot)
bash scripts/build.sh

# Boot in QEMU + OVMF + KVM with a GGUF model
CRANOS_QEMU_RAM=8192 CRANOS_QEMU_CPUS=6 \
  bash scripts/run-qemu.sh /path/to/Qwen3-4B-Q4_K_M.gguf

# Verify ext4 NVMe BlockIo boot and model loading in QEMU + OVMF + KVM
python3 scripts/test_ext4_boot.py /path/to/Qwen3-0.6B-Q8_0.gguf

# Optional: regenerate and CUDA-verify sm_75 SASS kernels on a Turing Linux host
python3 scripts/compile_nv_kernels.py
python3 scripts/compile_nv_qwen4_kernels.py
```

## Bootable USB Flash Drive

```bash
# Create a GPT + FAT32 UEFI USB image containing /EFI/BOOT/BOOTX64.EFI and /model.gguf
python3 scripts/make_usb_image.py dist/cranos.efi dist/cranos-usb.img /path/to/Qwen3-4B-Q4_K_M.gguf

# Write to a USB flash drive (replace /dev/sdX with the removable disk)
sudo dd if=dist/cranos-usb.img of=/dev/sdX bs=4M status=progress conv=fsync
```

## Independent UEFI Entry on Arch UKI Hosts

`scripts/install-samarch-uefi.sh` installs `cranos.efi` into `/boot/efi/EFI/cranos/cranos.efi`, stages a GGUF model in `/cranos/`, and registers an independent `efibootmgr` entry while leaving the primary `BootOrder` entry and `/boot/efi/EFI/Linux/` untouched. To enable bare-metal RTX 2070 (`TU106M`) compute, stage the 5 NVIDIA GSP-RM `570.144` firmware blobs under `/cranos/nvfw/*.bin`.

```bash
sudo bash scripts/install-samarch-uefi.sh dist/cranos.efi /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

## Remote Rescue API, CLI & MCP

CranOS exposes HTTP on `:8080` and VNC on `:5900` (protect with an optional Bearer token file at `/EFI/cranos/token`). Zero-dependency Python clients live in `scripts/`:

- **CLI (`scripts/cranos_ctl.py`)**: `discover`, `health`, `triage`, `logs`, `boot`, `models`, `load`, `unload`, `bundle`, `pcap`, `screen`, `bench`, `ntfs-ls`, `esp-ls`, `esp-read`, `esp-write`, `pull`, `image`, `tool`, `script`, `sandbox`, and `reboot`.
- **MCP server (`scripts/cranos_mcp.py`)**: Stdio MCP server configured with `CRANOS_HOST`, `CRANOS_PORT` (default `8080`), and optional `CRANOS_TOKEN`.
- **Key HTTP routes**: `GET /health`, `GET /kvm`, `GET /screen.bmp`, `GET /triage`, `GET /bundle.json`, `GET /capture.pcap`, `GET /models`, `POST /models/load`, `GET /gpu/probe`, `POST /gpu/init`, `POST /gpu/bench`, `POST /gpu/unload`, `POST /sandbox`, `POST /tool`, `POST /v1/chat/completions`, `POST /reboot`.

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `F1` | Toggle thinking / reasoning mode |
| `F2` | Run speed benchmark |
| `F3` / `Ctrl+L` | Clear chat |
| `F4` | Cycle `LoopCD` (`OFF` / `Hidden` / `Adaptive`) on looped models |
| `F5` | Cycle power & fan profile (`Auto` / `Quiet` / `Turbo`) |
| `F6` | Toggle native LLM tool calling |
| `F7` | Open / close NVMe Model Chooser (`1`–`9` load, `R` rescan) |
| `F8` | Toggle Ring-0 JIT lock |
| `F9` | Toggle Hardware Triage & Silicon Forensics UI (`R` refresh) |
| `F10` / `Ctrl+Alt+Del` | Clean GPU teardown, EC fan auto rollback, and reboot |
| `Esc` / `Ctrl+C` | Stop generation (or close Triage / Model Chooser) |
| `PgUp` / `PgDn` / wheel | Scroll chat or triage report |
