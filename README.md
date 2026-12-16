# CranOS

CranOS is my experiment in building a **post-ASI operating system**. I want owning a computer to mean owning every layer of software that runs on it, down to the code that talks to the hardware. The goal is to run **no third-party software at all**.

That includes drivers. If I connect a new device to the CPU, I want to be able to give the machine the device specification and tell it what I want to do. A local language model should be able to write the driver, build the tools to test it, and write the application that uses it. All of that should happen inside CranOS, on the machine the code is for.

In this design the model runs on bare metal, ready at boot. It manages the system on your behalf. You can inspect the code it writes, ask it to change any layer, and keep using the hardware for as long as you own it.

## What runs today

CranOS (`v0.22`) is a bare-metal x86_64 operating system written in Rust and assembly (`dist/cranos.efi`). It boots from UEFI into a native [Cranpose](https://samoylenkodmitry.github.io/Cranpose/) desktop on the GOP framebuffer. A configured image loads a local model at boot.

Inference runs on the CPU and on NVIDIA Turing GPUs. CranOS brings up the GPU with its own driver and runs compute kernels without a Linux host, `nvidia.ko`, or the CUDA runtime. It still loads NVIDIA firmware. The model can already [create and edit small tasks](docs/generated-tasks.md) using a limited language. Generating arbitrary drivers and applications on the running system is the goal.

The CranOS launcher can also start [independently compiled Cranpose applications](docs/processes.md). The sample runs in a separate address space on the physical desktop. The [scheduler](docs/scheduling.md) can interrupt long computations. Windows support keyboard input and resizing. A running animation can request another frame without user input.

The [private file service](docs/private-files.md) and [audio output](docs/audio.md) use per-installation grants. The boot tests use disposable virtual disks and recorded clips. Personal file recovery and continuous playback still need verification. The [daily driver plan](docs/architecture.md) sets out the steps toward a SteamVR session on a Quest through CranVR. The headset path remains unimplemented.

## Building software from inside CranOS

I develop [Cranpose](https://github.com/samoylenkodmitry/Cranpose) alongside CranOS as its Rust app framework. Today I compile the built-in apps with the OS. I want the model to be able to write a new composable, compile and register it locally, then open a window without rebuilding CranOS. A background task could run without ever opening one.

The compiler itself is a good measure of how far there is to go. For now, CranOS runs `rustc` in a disposable Linux VM. Isolation also gives us a way to accommodate software that requires a particular vendor’s client, such as Steam, while keeping it outside the native system.

The local model can now [build an interactive timer or counter](docs/rust-apps.md) from a chat request. Linux compiles the Rust button handlers. CranOS runs them in its native sandbox and keeps the clock active while the model revises the controls. Saved apps reopen from the CranOS menu after reboot without Linux or a model.

The [Guest launcher](docs/linux-window.md) starts installed Linux applications in a disposable AMD SVM virtual machine. Google Chrome can browse public HTTPS sites with a web grant or open a local ZIM archive through Kiwix. CranOS owns the display and routes input. The launcher can run two sessions or a trusted group. Each installation can use a [saved home](docs/linux-homes.md) or a temporary profile. The current guest uses software rendering. The network defaults to loopback. The [Windows guest guide](docs/windows.md) covers Wine and the experimental Steam client.

[Daily driver architecture and acceptance tests](docs/architecture.md)

[Build and test a standalone Cranpose process](docs/processes.md)

[Follow the roadmap](https://github.com/samoylenkodmitry/cranos/issues/1)

## Screenshots

Every desktop capture comes from real bare-metal hardware at native `1920x1080` (`GET /screen.bmp?scale=1`, lossless PNG) over the built-in Gigabit TCP stack.

<img width="4080" height="3072" alt="CranOS running bare metal on a Clevo Ryzen 9 3950X laptop" src="https://github.com/user-attachments/assets/4428a3a0-dd12-422d-b397-8b6b81de3f61" />

https://github.com/user-attachments/assets/ff6946e1-d90a-491f-a782-d7b3f6d4dc53

### AI Chat (`Qwen4-35B-A3B`) and Live RTX 2070 DMA Presentation
![CranOS bare-metal desktop with Qwen4-35B-A3B at 156.6 tok/s and RTX 2070 DMA telemetry](docs/screenshots/desktop_v020_qwen4_156tps.png)
*Tiled `1920x1080` UEFI GOP desktop (`87 C` CPU, `89 C` GPU): `AI Chat` decodes `Qwen4-35B-A3B` (`Q2_K`, exact `moe_spec=0`, `5,432` cached expert slots) at `156.6 tok/s` (`389.5 GB/s`, `208 ms` TTFT, `DF2 70%`) beside `Models & GPU` reporting `RTX 2070 DMA` blits (`64 us` avg, `0 MiB` model VRAM).*

### Rich Markdown Split: AI Chat and Offline 102 GB Wikipedia
![Rich Markdown rendering in tiled AI Chat and 102 GB offline Wikipedia](docs/screenshots/desktop_v018_markdown_tiled.png)
*50/50 tiled workspace: `AI Chat` renders bold-lead lists and a syntax-tinted `RUST` fenced code card with an `Open in Code` button beside `Kiwix Library` displaying `Rust (programming language)` (`14.0 ms` Zstd load from `102.0 GB` Wikipedia across `46` offline `.zim` archives totaling `723 GiB`).*

### Code Studio, Workspace 2, Edge Snap, and Context Menu
![Code Studio snapped left on Workspace 2 with Nebula wallpaper, Terminal, toast, and context menu](docs/screenshots/desktop_v018_code_studio.png)
*Workspace 2 with the `Nebula` wallpaper: `Code Studio` snapped to the left half editing `x86_64` assembly with syntax tinting and `/ram/` persistence, `Terminal` running Ring-3 `W^X` assembly (`RAX=42` in `1,563 ns`) and `CranScript` (`4 us`), snap toast, and right-click menu.*

### Floating Windows, App Launcher, and Offline StackOverflow Search
![Floating multi-window desktop with App Launcher, Files, Kiwix StackOverflow search, and Terminal](docs/screenshots/desktop_v017_floating.png)
*Floating layout with the App Launcher popover, `Files & Search` browsing a `4 TB` SATA SSD, `Kiwix Library` querying a `79.4 GB` StackOverflow Xapian Glass index, top telemetry panel with UTC clock, and bottom glass dock.*

### Direct RTX 2070 `sm_75` GDDR6 Shader (`76 us` / `13,128 FPS`)
![Live sm_75 ui_aurora_1080p GDDR6 shader rendered into UEFI GOP VRAM on RTX 2070](docs/screenshots/desktop_v019_rtx_aurora.png)
*Embedded `2,176 B` `ui_aurora_1080p` `sm_75` SASS compute shader (`18` registers, `0 B` spill) drawing `1920x1080` straight into UEFI GOP VRAM via `TURING_COMPUTE_A` (`0xC5C0`) in `76 us` (`108.8 GB/s`).*

### Hardware Triage and Silicon Forensics (`F9`)
![Hardware Triage UI catching NVMe media errors](docs/screenshots/triage_f9_bare_metal.png)
*Live NVMe SMART audit flagging `media_err=49` and `err_log=935` on `nvme1`, GPT/NTFS/ESP volumes, AMD SMCA crash banks, PCIe AER links, and ACPI table checksums (serial numbers masked).*

<details>
<summary>More captures (offline agent tools, 12K needle, Rust edit, lossless Q4_K_M, ZeroApp-2B, CPU)</summary>

- **RTX 2070 DMA + Quick Settings** (`docs/screenshots/desktop_v019_rtx_ui.png`)
  ![Desktop with RTX 2070 DMA, Models and GPU, and Quick Settings RTX Shader chip](docs/screenshots/desktop_v019_rtx_ui.png)
- **Offline Multi-Hop Kiwix Tool Calls (`102 GB` Wikipedia + `79 GB` StackOverflow)**
  ![Qwen4-35B-A3B querying offline Wikipedia and StackOverflow over SATA AHCI](docs/screenshots/qwen4_35b_v016_kiwix_offline.png)
- **Native NVMe Index (`51 us`) + Verified TLS 1.3 Web Search**
  ![Qwen4-35B-A3B invoking search_index and GitHub web_search over TLS 1.3](docs/screenshots/qwen4_35b_v015_agent_tools.png)
- **12,090-Token Sparse QSA Needle Retrieval (`EXACT`)**
  ![Qwen4-35B-A3B retrieving exact needle at 12,090 tokens context](docs/screenshots/qwen4_35b_q2k_12k_needle.png)
- **Rust Struct Editing (`151.3 tok/s` exact, `DF2 95%`)**
  ![Qwen4-35B-A3B refactoring Rust code at 151.3 tok/s](docs/screenshots/qwen4_35b_q2k_rust_edit.png)
- **`Q4_K_M` Lossless `dense=Q8_0` Rust Code**
  ![Qwen4-35B-A3B Q4_K_M exact lossless running on RTX 2070](docs/screenshots/qwen4_35b_q4km_exact.png)
- **`ZeroApp-2B` 100% in RTX 2070 VRAM**
  ![ZeroApp-2B Q8_0 running 100% on bare-metal RTX 2070](docs/screenshots/zeroapp_2b_rtx2070.png)
- **NVMe/ext4 Model Chooser (`F7`)**
  ![Bare-metal NVMe Model Chooser over HTTP KVM](docs/screenshots/model_chooser_nvme.png)
- **`ZeroApp-2B` CPU Baseline + Ring-3 `W^X+NX` Sandbox**
  ![ZeroApp-2B 16-core CPU baseline and exec_sandbox tool call](docs/screenshots/zeroapp_2b_cpu_sandbox.png)
- **`Qwen3-4B` CPU `AVX-VNNI + AVX2` (QEMU+KVM)**
  ![Qwen3-4B Q4_K_M on 6 Intel P-cores with AVX-VNNI](docs/screenshots/qwen3_4b_avx_vnni.png)

</details>

## User-Facing Features

- **Mouse-first desktop environment**: Runs on UEFI GOP (`1920x1080` and narrow displays) with floating and master-stack tiled modes, 2 virtual workspaces, titlebar drag with live edge-snap previews (Left, Right, Quarters, Maximize), corner resize, double-click maximize, right-click desktop menu, auto-fading toast notifications, top telemetry panel (`tok/s`, `GB/s`, `CTX`, thermals, fan duty, CMOS RTC UTC clock), layered App Launcher (Native Applications, Linux Containers, System, Tools), Quick Settings popover, and a 4-anchor dynamic bottom dock with overflow menu.
- **8 built-in windowed apps**:
  - `AI Chat` (streaming local chat, rich Markdown, native tool calling, thinking toggle)
  - `Kiwix Library` (offline `.zim` encyclopedia/Q&A reader with Back history)
  - `Files & Search` (NVMe + SATA volume browser, trigram/BM25 search, click-to-open `.zim`)
  - `Code Studio` (line-numbered syntax-tinted editor for `CranScript` and Ring-3 `x86_64` assembly with `/ram/` persistence, templates, live output console, and `Ask AI Review` / `Ask AI Fix`)
  - `Web Search` (verified HTTPS search and Markdown page reader)
  - `Models & GPU` (GGUF loader, GPU/DMA telemetry, `RTX Shader` and `UI Bench` controls)
  - `System & Triage` (SMART diagnostics, crash banks, PCIe/ACPI checks)
  - `Terminal` (interactive shell, `CranScript`, Ring-3 sandbox assembly execution)
- **Rich Markdown and cross-app AI actions**: `AI Chat`, `Kiwix Library`, and `Web Search` render underlined headings, highlighted lists, blockquotes, aligned tables, and syntax-tinted fenced code cards with clickable `Run` and `Open in Code` buttons. Every reader includes a one-click `Ask AI` action.
- **Local GGUF (`v2`/`v3`) LLM inference**: Supports `Qwen4-35B-A3B` (`qwen4exp`, hybrid RTX 2070 + CPU MoE offload + GPU `DFlash2` adaptive speculative decoding), `ZeroApp-2B` (100% VRAM), `Inkling-2-Mini` (`inkling2_loop` with `LoopCD` and `RouteCrack 2.0`), and dense `Qwen3`, `Qwen2`, and `Llama-3` models. Falls back cleanly to CPU on non-Turing hardware.
- **27 native agent tools**: Models can chain offline Kiwix search/read (`zim_list`, `zim_search`, `zim_read`), live HTTPS web access (`web_search`, `web_fetch`), NVMe indexed search (`index_files`, `search_index`, `grep_files`), hardware diagnostics (`triage`, `nvme_smart`, `hw_diag`, `net_diag`), ESP backup/repair (`esp_rescue`), and hardware-isolated `x86_64` code execution (`exec_sandbox`).
- **Offline knowledge (`Kiwix OpenZIM`)**: Auto-discovers `.zim` archives (`v5.0`, `v6.0`, `v6.1`) across mounted NVMe and SATA drives (`ext4` and `NTFS`), searches via single-file Xapian Glass B-trees or `O(log N)` title binary search, decompresses Zstd and XZ/LZMA2 articles directly to Markdown, and serves a browser UI at `GET /zim/browse`.
- **Verified HTTPS and microsecond file search**: Pure-Rust TLS 1.3 client verified against Mozilla root CAs and RTC UTC time (`auto`, `wikipedia`, `github`, `ddg`, optional `searxng`). RAM-resident 24-bit ASCII trigram and Okapi BM25 search across read-only `ext4` and Windows `NTFS`.
- **Hardware rescue and forensics**: NVMe and SATA SMART/error-log auditing, read-only `ext4`/`NTFS` access, backup-first FAT32 ESP writer, AMD SMCA crash banks, PCIe AER links, ACPI checksum checks, USB xHCI hot-plug HID, PS/2 and COM1 serial input, Intel HDA audio, and clean ACPI reboot.
- **OpenAI API and remote control**: Serves `POST /v1/chat/completions` over Gigabit Ethernet (chunked SSE streaming, `tools`/`tool_calls`, `stop` sequences, client-disconnect cancellation, incremental KV prefix cache), browser HTTP KVM (`:8080/kvm`), unauthenticated VNC (`:5900` by default), Wireshark `.pcap` capture, UDP `:9999` discovery, optional Bearer token (`/EFI/cranos/token`), CLI (`scripts/cranos_ctl.py`), and stdio MCP server (`scripts/cranos_mcp.py`).

## Benchmarks (Latest SOTA)

- **Bare metal (`samarch`)**: Clevo laptop, AMD Ryzen 9 3950X (`16c`, `64 GiB` DDR4 at `34.1 GB/s`), NVIDIA GeForce RTX 2070 Mobile (`TU106M`, `8 GiB` GDDR6 at `352 GB/s`), Samsung 9100 PRO `4 TB` NVMe, Samsung 860 EVO `4 TB` SATA SSD.
- **QEMU+KVM (`samarch-1`)**: Intel Core i5-12400 (`6c`, `AVX-VNNI + AVX2`).

### LLM Inference (Exact `moe_spec=0`)

| Model | Quant / Size | Backend & Config | Workload | Decode (`tok/s`) | Effective BW | Speedup vs CPU |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `5,477` slots, `ctx=16384`) | Math (`df_adapt=0` cold / `df_adapt=1` warm) | **183.6** / **182.4** | **456.4 GB/s** | **20.4x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 k=7`, `DF2 95%`) | Rust edit | **151.3** | **376.2 GB/s** | **16.8x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `df_adapt=0`) | JSON edit | **118.6** | **295.0 GB/s** | **13.2x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `df_adapt=1`) | Rust code | **104.5** | **259.9 GB/s** | **11.6x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `dflash=off`, `92.3%` hit) | Math (`B=1`) | **67.1** | **166.8 GB/s** | **7.5x** |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | RTX 2070 + 3950X (`12,091` tok, `188.8 tok/s` prefill, `94.9%` hit) | 12K needle (`EXACT`) | **72.5** | — | **8.1x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `3,239` slots, `ctx=16384`) | Math (cold) | **83.5** | **261.9 GB/s** | **9.3x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `df_adapt=0`) | Rust code (warm) | **42.9** | **134.5 GB/s** | **4.8x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | RTX 2070 + 3950X (`dense=Q4_0`, `8,071` tok, `124.3 tok/s` prefill) | 8K needle (`EXACT`) | **33.7** | — | **3.7x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | RTX 2070 + 3950X (`dense=Q8_0` lossless, `2,569` slots) | Math | **54.0** | **169.6 GB/s** | **6.0x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | Ryzen 9 3950X CPU-only (`16c` AVX2+FMA) | Baseline | `9.0` | — | `1.0x` |
| **ZeroApp-2B** | `Q8_0` (`2,555 MiB`) | RTX 2070 (`100%` VRAM, `550` QMDs) | Greedy / sampled | **92.9** / `83.9` | **222.1 GB/s** | **6.5x** |
| **ZeroApp-2B** | `Q8_0` (`2,555 MiB`) | Ryzen 9 3950X CPU-only (`16c` AVX2+FMA) | Baseline | `14.2` | `34.0 GB/s` | `1.0x` |
| **Inkling-2-Mini-V3** | `14,685 MiB` | `samarch-1` QEMU+KVM (`6c` AVX-VNNI + `RouteCrack 2.0`, `89%` accept) | Decode | `10.64` | — | — |
| **Qwen3-4B** | `Q4_K_M` (`2,375 MiB`) | `samarch-1` QEMU+KVM (`6c` AVX-VNNI) | Decode | `14.9` | `37.1 GB/s` | — |
| **Qwen3-0.6B** | `Q8_0` (`603 MiB`) | `samarch-1` QEMU+KVM (`6c` AVX-VNNI) | Decode | `58.3` | `36.9 GB/s` | — |

- **Thermal note**: `samarch` core clocks throttle between `84 C` and `89 C` while GDDR6 stays at `5501 MHz`. In `v0.22` warm paired AB runs at `89 C`, `df_adapt=1` beat `df_adapt=0` on both `rust_code` (`88.4` vs `79.0 tok/s`, `rb=0`) and `json_edit` (`112.5` vs `103.3 tok/s`).
- **Approximate opt-in (`POST /gpu/config?moe_spec=16`, off by default)**: Non-exact expert capping reaches `189.7 tok/s` (`471.8 GB/s`) on `Q2_K` math, `162.7 tok/s` on `Q2_K` Rust edit, and `73.0 tok/s` on `Q4_K_M` math.
- **Parity**: `Q4_K_M dense=Q4_0` matches CPU top-1 (`25 == 25`, `271 == 271`, max logit diff `1.34` / `1.91`). `Q2_K dense=Q4_0` matches `pos=1` (`271 == 271`, diff `1.54`) with a documented `pos=0` tie (`25` vs `198`, diff `1.59`). Lossless `dense=Q8_0` matches top-1 with max diff `0.26–0.36`. `ZeroApp-2B` BOS diff is `0.0152` (`5 == 5`).

### System, Storage, Knowledge, API, and UI

| Metric | Measured (`samarch`) | Notes |
| :--- | ---: | :--- |
| UEFI to kernel ready (`CRANOS_READY`) | **`1,115 ms`** | `3,668 ms` full boot with 46-archive ZIM discovery (`7.45 TiB` total `ext4`) |
| 16-core physical SMP spin barrier | **`1,420–1,433 ns`** | Dual CCDs (`mask=0xffff`) |
| NVMe sequential read (`ext4`) | **`2.9–3.1 GiB/s`** | `35,579 MiB` in `11.5–12.0 s` (`Samsung 9100 PRO 4TB`) |
| GSP-RM `570.144` cold init | **`1,286–1,297 ms`** | 5 firmware blobs, FWSEC-FRTS, SEC2 `booter_load`, GOP BAR1 kept intact |
| PCIe Gen3 x16 DMA (`H2D` / `D2H`) | **`12.8` / `13.2 GB/s`** | `TURING_DMA_COPY_A` (`0xC5B5`) |
| Peak `sm_75` GDDR6 kernel BW (`lm_head`) | **`338.8` / `336.6` / `297.4 GB/s`** | `Q8_0 B=1` (`96.3%` peak) / `Q4_0 B=1` / `Q4_0 B=8` (`961.7 us`) |
| `Qwen4-35B-A3B` VRAM packing | **`7,936 / 7,952 MiB`** | `16 MiB` free; `5,921 MiB` 40L cache (`5,477` `Q2_K` / `3,239` `Q4_K_M` slots) + `174 MiB` `DFlash2 Q4_0` + `0 MiB` UI |
| `1920x1080` `ui_aurora_1080p` shader | **`76 us` (`13,128 FPS`)** | `108.8 GB/s`, `2,176 B` SASS, `0 MiB` model VRAM |
| `1920x1080` RTX 2070 2D-pitch DMA blit | **`643 us` (`12.88 GB/s`)** | `58–64 us` live desktop dirty-rect avg (`< 32 KiB` stays CPU AVX2 WC) |
| Offline `102 GB` Wikipedia search / read | **`66.4 ms`** warm / **`14.0 ms`** | `24.5M` entries, `3.35 GB` Xapian Glass, Zstd via `ruzstd` |
| Offline `79.4 GB` StackOverflow search / read | **`92.4 ms`** cold / **`10.4 ms`** | `65.5M` entries, `11.2 GB` 64-bit Xapian Glass, Zstd |
| Offline `7.8 GB` Math SE prefix / read | **`33.3 ms`** / **`26.7 ms`** | `O(log N)` title binary search, XZ/LZMA2 via `lzma-rust2` |
| RAM NVMe index trigram / BM25 query | **`38 us`** / **`174 us`** | `392` files indexed in `915 ms` |
| OpenAI SSE turn-2 TTFT (KV prefix hit) | **`106 ms`** (**`14.5x`**) | `394/417` tokens cached vs `1,534 ms` turn 1 |
| Verified TLS 1.3 fetch / Wikipedia API | **`142 ms`** / **`564 ms`** | Pure-Rust TLS 1.3 + Mozilla `webpki-roots` |

### Live GPU Kernel Profile (`v0.22` `RELEASE1` Timestamps)

Captured via `GET /gpu/qmd_prof` (`16` batches, `125` tokens, `367,478 us` summed GPU time = `22.97 ms/batch` at `1.0 ns/tick`, `0` host syncs, down `4.32 ms/batch` from `27.29 ms/batch` in `v0.21`). Physical GDDR6 roofline for one `B=8` `Q2_K dense=Q4_0` verify + draft step (`~3.40 GB` across `352 GB/s`) is `9.7 ms`.

| Kernel | Calls | Total GPU Time | Avg / Call | Share | Role |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `moe_q2_k_gu_slot` | `1,088` | `79,382 us` | `72.9 us` | `21.6%` | Grouped cached `Q2_K` gate + up |
| `moe_q2_k_dn_slot` | `576` | `49,159 us` | `85.3 us` | `13.3%` | Grouped cached `Q2_K` down |
| `matmul_q4_0_dp4a_b` | `496` | `46,035 us` | `92.8 us` | `12.5%` | `32R` IMMA (`gdn_qkvz`, `lm_head`) |
| `matmul_q4_0_dp4a_b_16r` | `2,112` | `36,417 us` | `17.2 us` | `9.9%` | `16R` IMMA (`out`, `wo`, `wqkv`, `hc_up`, `shexp_gu`) |
| `q4_gdn_step_b` | `480` | `29,672 us` | `61.8 us` | `8.0%` | Batched Gated DeltaNet + fused `Q8_0` quant epilogue |
| `moe_q4_k_gu_slot` | `192` | `22,217 us` | `115.7 us` | `6.0%` | Grouped cached `Q4_K` edge layers |
| `matmul_q4_0_dp4a_b_8r` | `1,280` | `15,855 us` | `12.3 us` | `4.3%` | `8R` 8-warp `hc_di` |
| `q4_hc_norm_quant_b` | `1,296` | `14,374 us` | `11.0 us` | `3.9%` | Fused RMSNorm + `Q8_0` quant |
| `matmul_bf16_b_sk4` | `1,296` | `11,954 us` | `9.2 us` | `3.2%` | Two-tier `BF16` split-K (`0.75 ms/step`, down from `4.25 ms/step` `f32+bf16`) |
| `q4_swiglu_interleaved_quant` | `640` | `2,234 us` | `3.4 us` | `0.6%` | Fused SwiGLU + `Q8_0` quant + `block_out` `v4.u32` zeroing (`-40` drains) |
| `q4_quant_q8_0_rows` | `16` | `147 us` | `9.2 us` | `0.0%` | Standalone quant (`1` call/step, layer-1 PLE only) |

## Architecture Decisions

- **Single UEFI binary + single-threaded `std` kernel (`crates/cranos-boot`, `crates/cranos-kernel`, `crates/cranos-llm`)**: Stage 1 embeds the kernel ELF, configures `1 GiB` / `2 MiB` 4-level page tables, exits UEFI Boot Services, and jumps into `cranos-kernel` compiled with `x86_64-cranos.json` (`-Z build-std=std,panic_abort`). Keeping `cranos-llm` `#![no_std] + alloc` decouples GGUF parsing, tokenization, and CPU SIMD kernels from OS hardware state.
- **Direct GSP-RM `570.144` bring-up with clean host handoff (`nvgpu*.rs`)**: Boots NVIDIA firmware directly via VBIOS `FWSEC-FRTS` and `SEC2` `booter_load`, runs a 5-level Turing MMU VER2 (`48-bit` VA, `2 MiB` huge + `4 KiB` pages), and feeds `TURING_CHANNEL_GPFIFO_A` (`0xC46F`), `TURING_DMA_COPY_A` (`0xC5B5`), and `TURING_COMPUTE_A` (`0xC5C0`) with `QMDV02_03` chains. Leaves `[0 .. 16 MiB)` UEFI GOP BAR1 intact and executes `booter_unload` (`wpr2_hi=0x00000000`) on unload/reboot so Linux `nvidia.ko` resumes without a cold power cycle.
- **Embedded zero-relocation `sm_75` SASS (`nvgpu_qwen4_*_kernels.rs`, `nvgpu_kernels.rs`, `nvgpu_ui_kernels.rs`)**: `42` Qwen4/`DFlash2` kernels (`257,024 B`), `11` dense `Q8_0` kernels, and `ui_aurora_1080p` (`2,176 B`) compile offline from PTX. Build scripts assert zero `.nv.constant2` relocations and zero local-memory spills (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`). `scripts/audit_sass.py` statically checks `sm_75` 128-bit control words across all `54` embedded kernels (`17,864` instructions: barrier allocation/wait pairing, reserved slot checks, `128 B` alignment, `EXIT` presence, and `cbuf0` bounds). `upload_kernel` pads every shader with a `16 KiB` trailing zero guard to prevent SM instruction-prefetch faults past page edges.
- **Bit-exact `BF16` packing of zero-padded `F32` weights (`nvgpu_qwen4.rs`, `compile_nv_qwen4_v2_kernels.py`)**: All `112/112` `F32` `ffn_gate_inp` (`router`), `ffn_gate_inp_shexp`, and `ssm_beta_alpha` tensors across both `Q2_K` and `Q4_K_M` GGUFs have zero lower 16 mantissa bits. Storing them as `BF16` saves `47.66 MiB` of VRAM (`+45` `Q2_K` and `+27` `Q4_K_M` expert slots) and halves their traffic with zero rounding error. Two-tier `2`-row/warp `BF16` kernels (`matmul_bf16_b_sk4` 4-way split-K + `matmul_bf16_b` direct, unrolled branchless `B=8`/`5`/`1` paths) cut combined `f32+bf16` GPU time `5.4x` (`4.25` to `0.78 ms/step`).
- **Quad-interleaved `v4.u32` `Q4_0` IMMA with 3-tier dispatch (`compile_nv_qwen4_v2_kernels.py`)**: Packing 4 interleaved `Q4_0` blocks lets `mma.sync.aligned.m8n8k16` load full `32 B` GDDR6 sectors via `ld.global.cs.v4.u32` (`LDG.E.128`) and `.nc` `f16` scales. Selecting `8R` (8-warp narrow rows like `hc_di 288x8192`, `4.25x` faster), `16R` (`.minnctapersm 8`), `32R`, or `B=1` `dp4a` GEMV (`336.6 GB/s`) cuts total dense `Q4_0` `B=8` time from `12.66` to `6.92 ms`. Streaming `.cs` weight loads protect L2 activation reuse (`-5.8%` on `Q4_K` MoE).
- **Operator fusion targeting `DEPENDENT_QMD` grid drains (`785` per step)**: On Turing, hardware-chained QMD grids drain the whole GPU per dependency edge. Fusing QSA `wqkv`, DeltaNet `conv+L2`, `shexp_gu`/`ffn_gu` SwiGLU + `block_out` `v4.u32` zeroing (`-40`), `shexp_inp` inside `router` (`-40`), `DFlash2` `wqkv` (sharing a zero-copy `512`-row `inject` prefix) + `conv`, and bit-exact `Q8_0` quantization epilogues (`q4_gdn_step_b`, `q4_qsa_attn_f16_hd256_b`, `q4_dflash2_attn_f16`) removes `255` serial drains per step, shrinks `q4_quant_q8_0_rows` from `41` to `1` call/step, and drops `256 KiB` of intermediate buffers.
- **Zero-VRAM-cost multi-slot `QMD` graph caching (`nvgpu_qwen4.rs`, `nvgpu_dflash2.rs`)**: Switching batch shapes across prefill chunks, tail, `B=1`, and adaptive draft depths forces descriptor rebuilds without caching. `nvgpu_qwen4.rs` keeps a 6-slot LRU `CachedGraph` pool (`5.27 MiB` inside the existing `40 MiB` `act` slab) and `nvgpu_dflash2.rs` keeps direct-indexed 8-slot `inject` and 8-slot `draft` caches (`582 KiB` inside `2 MiB` `scr`), reaching `rb=0` in steady state with zero lost MoE cache slots.
- **40/40-layer LFU-LRU MoE VRAM cache + `Q4_0` `DFlash2` drafter (`nvgpu_qwen4_cache.rs`, `nvgpu_dflash2.rs`)**: A zero-hash-table bucketed LFU-LRU slot array spans all 40 layers (`5,477` `Q2_K` or `3,239` `Q4_K_M` slots in `5,921 MiB`) with async Copy Engine promotion from RAM; misses execute on L1D-tiled disjoint cache-line AVX2 worker threads across 16 physical cores (`MONITOR`/`MWAIT` C1 idle, `_MM_HINT_NTA` prefetch verified faster than `_MM_HINT_T0` at `33.45` vs `32.85 GB/s` on Zen 2 DDR4). Quantizing `DFlash2` to `Q4_0` (`174 MiB` vs `296 MiB` `Q8_0`) adds `+113` cached expert slots. Adaptive two-level hysteresis (`df_adapt=1`) switches between `k=7`, `k=4`, and pause cooldown over a 20-token acceptance window.
- **Zero-sync 4-word `RELEASE1` GPU profiling (`nvgpu_exec.rs`)**: Uses `QMDV02_03` `RELEASE1` (separate from `RELEASE0` sync semaphores) to stamp `[tag, 0, ptimer_ns]` at `1.0 ns/tick` into coherent sysmem when `qmd_prof=1`, with zero overhead when off.
- **Zero-model-VRAM UI presentation (`nvgpu_ui.rs`, `fb.rs`)**: Maps only the `[0 .. 16 MiB)` UEFI GOP region (validated with 4-pixel readback + 1-corner XOR). Dirty rectangles `>= 32 KiB` dispatch via `TURING_DMA_COPY_A` 2D-pitch DMA when the copy engine is idle; smaller rects use CPU AVX2 `vpshufb` + `vmovntdq` Write-Combining (`2.2x` faster than scalar in QEMU).
- **Hardware isolation and DMA-safe shutdown (`sandbox.rs`, `acpi.rs`, `power.rs`)**: Agent-submitted machine code runs in a Ring-3 `W^X+NX` sandbox (`#PF`, `#GP`, and timeout preemption verified at every boot). Rebooting quiesces all PCIe DMA (`net`, `hda`, `nvgpu`, `xhci`, `ahci`, NVMe `CC.SHN=1`), restores Clevo EC fan auto control, and writes ACPI FADT `RESET_REG`.
- **Zero C dependencies across storage, compression, and TLS**: Pure-Rust `ext4` (32-slot LRU extent cache verified on `>140 GiB` files), `NTFS`, `FAT32`, OpenZIM (`ruzstd`, `lzma-rust2`, `miniz_oxide`), Xapian Glass B-tree, and TLS 1.3 (`embedded-tls`, `rustls-webpki`, `webpki-roots`) keep the build a single self-contained Rust invocation.
- **Rejected experiments (kept out on measured evidence)**:
  - `Q4_0` quantization of DeltaNet `ssm_beta_alpha.weight` produced `11.5–15.4%` relative error (`max 0.3934`) on real `F32` weights (`Q8_0` is `0.7–0.8%` and remains a future option).
  - Dual-output `moe_q2k_gu_fused` hit `80` registers and regressed `83.90` to `97.28 us/layer` (`+16%`).
  - Hand-assembled SASS stays out of the repo; PTX + `libnvidia-ptxjitcompiler` keeps code maintainable while holding `0 B` spills and `96%` GDDR6 efficiency.

<details>
<summary>Kernel module map (<code>crates/cranos-kernel/src/</code>)</summary>

- **GPU & LLM**: `nvgpu.rs`, `nvgpu_exec.rs`, `nvgpu_llm.rs`, `nvgpu_qwen4.rs`, `nvgpu_qwen4_cache.rs`, `nvgpu_dflash2.rs`, `nvgpu_ui.rs`, `nvgpu_*kernels.rs`, `llm_session.rs`
- **CPU, SMP & Isolation**: `gdt.rs`, `idt.rs`, `mem.rs`, `smp.rs`, `cpu.rs`, `acpi.rs`, `ring0.rs`, `sandbox.rs`
- **Storage, Search & Forensics**: `nvme.rs`, `ahci.rs`, `block.rs`, `ext4.rs`, `fat32.rs`, `ntfs.rs`, `zim.rs`, `xapian.rs`, `search_index.rs`, `forensics.rs`
- **Network & API**: `net.rs`, `tls.rs`, `web.rs`, `openai.rs`, `kvm.rs`
- **Desktop & I/O**: `desktop.rs`, `desktop_apps.rs`, `desktop_md.rs`, `ui.rs`, `fb.rs`, `tools.rs`, `cranscript.rs`, `xhci.rs`, `ps2.rs`, `serial.rs`, `input.rs`, `hda.rs`, `power.rs`

</details>

## Build, Boot, and Remote API

CranOS builds against upstream [Cranpose](https://github.com/samoylenkodmitry/Cranpose) `main` (`framebuffer`, `embedded-default-font`, `host-timers`).

```bash
# Build dist/cranos.efi
bash scripts/build.sh

# Boot in QEMU + OVMF + KVM
CRANOS_QEMU_RAM=8192 CRANOS_QEMU_CPUS=6 \
  bash scripts/run-qemu.sh /path/to/Qwen3-4B-Q4_K_M.gguf

# Run automated ext4 NVMe boot test in QEMU
python3 scripts/test_ext4_boot.py

# Create a bootable FAT32 UEFI USB image
python3 scripts/make_usb_image.py dist/cranos.efi dist/cranos-usb.img /path/to/model.gguf
sudo dd if=dist/cranos-usb.img of=/dev/sdX bs=4M status=progress conv=fsync

# Install as an independent UEFI entry on an Arch UKI host
# (stage 5 GSP-RM 570.144 blobs in /cranos/nvfw/*.bin for RTX 2070 compute)
sudo bash scripts/install-samarch-uefi.sh dist/cranos.efi /path/to/Qwen4-35B-A3B-Q4_K_M.gguf

# Verify embedded sm_75 SASS scoreboards, barriers, alignment, and bounds
python3 scripts/audit_sass.py

# Optional: regenerate sm_75 SASS kernels on a Turing Linux host
python3 scripts/compile_nv_kernels.py
python3 scripts/compile_nv_qwen4_b_kernels.py
python3 scripts/compile_nv_qwen4_v2_kernels.py
python3 scripts/compile_nv_ui_kernels.py
```

- **HTTP (`:8080`) & VNC (`:5900`)**: A nonempty `/EFI/cranos/token` protects HTTP requests except health checks. VNC allows anyone who can reach port 5900 to view the screen and send input, even when HTTP requires a token. The image builder option `--no-vnc` or a marker file at `/EFI/cranos/no_vnc` disables VNC. The `/health` response reports `vnc_port` as 5900 or 0. HTTP uses plaintext. Keep remote control on a trusted network. Clients include `scripts/cranos_ctl.py` (CLI) and `scripts/cranos_mcp.py` (stdio MCP using `CRANOS_HOST`, `CRANOS_PORT`, `CRANOS_TOKEN`).
- **Key endpoints**: `GET /health`, `GET/POST /desktop`, `GET /kvm`, `GET /screen.bmp`, `GET /triage`, `GET /bundle.json`, `GET /capture.pcap`, `GET /models`, `POST /models/{load,unload}`, `GET /gpu/probe`, `POST /gpu/{init,unload,bench,ui_bench}`, `GET/POST /gpu/config`, `GET /gpu/qmd_prof`, `POST /sandbox`, `POST /tool`, `GET /search/{web,fetch,files,status}`, `GET/POST /search/config`, `POST /search/index`, `GET /zim/{list,search,read,browse}`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /reboot`.

### Active inference status

`GET /health` and `GET /models` return the same `inference` object. A successful `POST /models/load` includes it too. The value is `null` when no model is loaded. A CPU session in QEMU reports the following fields.

```json
{"inference":{"backend":"cpu","supports_tools":false,"fallback_reason":"gpu_compute_unavailable"}}
```

The backend identifies the active session. A fully offloaded session reports `gpu`. A split CPU and GPU session reports `hybrid`. Both report a null fallback reason. The `supports_tools` flag describes the model's built-in tool protocol. Each chat request controls whether to use tools.

| CPU fallback reason | Meaning |
| --- | --- |
| `gpu_compute_unavailable` | The compute driver was unavailable during model activation. |
| `unsupported_model` | The driver declined the model format or configuration. |
| `gpu_upload_failed` | The GPU upload returned an error. The serial log contains the details. |
| `gpu_unloaded` | The session lost its GPU allocation after activation. |

<details>
<summary>Optional keyboard shortcuts (for keyboard-only and serial rescue)</summary>

| Key | Action |
| :--- | :--- |
| `F1` | Toggle reasoning mode |
| `F2` | Run speed benchmark |
| `F3` / `Ctrl+L` | Clear chat |
| `F4` | Cycle `LoopCD` (`OFF` / `Hidden` / `Adaptive`) |
| `F5` | Cycle power & fan profile (`Auto` / `Quiet` / `Turbo`) |
| `F6` | Toggle native LLM tool calling |
| `F7` | Toggle NVMe Model Chooser (`1`–`9` load, `R` rescan) |
| `F8` | Toggle Ring-0 JIT lock |
| `F9` | Toggle Hardware Triage UI (`R` refresh) |
| `F10` / `Ctrl+Alt+Del` | Clean GPU teardown, EC fan auto rollback, and reboot |
| `Esc` / `Ctrl+C` | Stop generation or close modal |
| `PgUp` / `PgDn` / wheel | Scroll chat or triage report |

</details>
