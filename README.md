# CranOS

CranOS (**v0.21**) is a bare-metal x86_64 operating system written in Rust and assembly. It boots directly from UEFI into a native [Cranpose](https://github.com/samoylenkodmitry/Cranpose) **Desktop Environment** on the GOP framebuffer and runs local LLMs directly on hardware with **zero Linux kernel, zero X11/Wayland, zero `nvidia.ko`, and zero CUDA runtime**.

In **v0.21**, CranOS removes **45 more lossless serial `DEPENDENT_QMD` grid drains per step (`910 -> 865`)**, adds **zero-VRAM-cost multi-slot `QMD` graph caching**, widens the SM instruction-prefetch code guard (`4 -> 16 KiB`), and adds **opt-in 4-word `RELEASE1` hardware GPU nanosecond timestamps** (`POST /gpu/config?qmd_prof=0|1`, `GET /gpu/qmd_prof`, zero overhead when off): **bit-exact fused `Q8_0` quantization epilogues** in `q4_gdn_step_b` (`-30` drains), `q4_qsa_attn_f16_hd256_b` (`-10` drains, looped 2-pass sub-warp butterfly), and `q4_dflash2_attn_f16` (`-5` drains), shrinking standalone `q4_quant_q8_0_rows` from `41` calls/step to **`1` call/step (`0.0%` GPU time)** and dropping dead `ssm_out`/`attn_out` buffers (`43` Qwen4/`DFlash2` `sm_75` SASS kernels, `238,336 B`, `0 B` local spills); a **4-slot LRU target `QMD` graph cache** (`nvgpu_qwen4.rs`, inside the existing `40 MiB` `act` slab) plus an **8-slot `inject` + 8-slot `draft` `DFlash2` graph cache** (`nvgpu_dflash2.rs`, inside the existing `2 MiB` `scr` slab), cutting `Q2_K` warm `rust_code` rebuilds from **`15` to `2`** (`7.5x` fewer) with **`0` expert slots lost** (`5,432` `Q2_K` / `3,212` `Q4_K_M`, `16 MiB` free VRAM); and live bare-metal `RELEASE1` profiling exposing `matmul_f32_b` (`110` calls/step, `3.72 ms/step`, **`13.6%`** of total GPU time) as the #2 bottleneck for v0.22. (`Q4_0` `beta_alpha` fusion was skipped after measuring `11.5–15.4%` relative error on real `Qwen4` `F32` weights vs `0.7%` for `Q8_0`.)

In **v0.20**, CranOS pushes bare-metal **RTX 2070 (`TU106M`, `sm_75`) `Qwen4-35B-A3B` decode** to **`175.2 tok/s` (`435.5 GB/s`, `19.5x` vs CPU)** on `Q2_K` math exact and **`80.4 tok/s` (`252.2 GB/s`, `8.9x` vs CPU, `+27.2%` vs v0.14)** on `Q4_K_M` math exact (`90.9 tok/s` warm `Q2_K` `rust_code` [`+31.7%` vs v0.19 warm], `113.6 tok/s` `Q2_K` `json_edit` [`+24.8%` vs v0.19], `67.1 tok/s` `Q2_K` `B=1`): **4-block quad-interleaved 128-bit `v4.u32` (`LDG.E.128`) `Q4_0` IMMA** (`ld.global.cs.v4.u32` weights + `.nc` `f16` scales) with **3-tier geometry dispatch** (`8R` 8-warp `256`-thr for narrow-row GEMMs, `16R` 4-warp `.minnctapersm 8`, `32R` 4-warp, plus `B=1` `v4.u32` `dp4a` GEMV at **`336.6 GB/s`**), cutting `hc_di 288x8192` (`x80/step`) **`4.25x`** (`3.70 -> 0.87 ms/step`), `lm_head B=8` cold CUDA Graph to **`961.7 us` (`297.4 GB/s`)**, and total dense `Q4_0` per `B=8` step from **`12.66` to `6.92 ms` (`1.83x`)**; **four new operator fusions** removing **`85` more serial `DEPENDENT_QMD` grid drains per step** (`995 -> 910`): fused QSA `wqkv` (`9216` rows, `-20`), fused DeltaNet `conv+L2` (`-30`), fused `DFlash2` `wqkv` (`[wk; wv; wq]` `2560` rows sharing a zero-copy `512`-row `inject` prefix, `-15`), and fused `DFlash2` `q4_dflash2_conv` `Q8_0` quant + in-place residual add (`-20`); and **adaptive `DFlash2` draft depth** (`df_adapt=1` default, runtime `GET/POST /gpu/config?df_adapt=0|1`, two-level hysteresis between `k=4` and `k=7`). All **43** Qwen4/`DFlash2` `sm_75` SASS kernels (`228,096 B`) pass strict `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

In **v0.19**, CranOS accelerates both **RTX 2070 (`TU106M`, `sm_75`) LLM inference** and **bare-metal UI presentation** without taking a single byte from the `[48 MiB .. 8,000 MiB)` model VRAM arena: **interleaved-pair `Q4_0` IMMA** (`matmul_q4_0_dp4a_b` + `repack_q8_0_to_q4_0` loading full 32B GDDR6 sectors via `ld.global.nc.v2.u32`, **`+17.8%`** on `6144x2048 B=8` and **`+9.3%`** on `lm_head B=8`, peak `B=1` `335.0 GB/s` preserved, `0 B` local spills asserted on every kernel), **`.cs` streaming weight loads** for `Q4_K` / `Q5_K` grouped MoE (**`-5.8%`** warm 40-layer `B=8` under CUDA events), **fused contiguous `gate+up` projections** (`shexp_gu` across 40 `Qwen4` layers + `ffn_gu` across 5 `DFlash2` layers via `q4_swiglu_interleaved_quant`, removing **45 serial `DEPENDENT_QMD` grid drains per step**), **`DFlash2` `Q4_0` weight quantization** (`df_q4=1` default, runtime `POST /gpu/config?df_q4=0|1`, shrinking drafter VRAM from `296` to **`174 MiB`**, freeing **`+113` cached MoE slots** for `5,432` total / `5,873 MiB`), a **non-interleaved AVX2 `vpshufb` + `vmovntdq` Write-Combining framebuffer blit** (`fb.rs`, **`2.2x`** faster in QEMU `554 -> 252 us`), **zero-alloc `TURING_DMA_COPY_A` (`0xC5B5`) 2D-pitch GOP DMA** (`nvgpu_ui.rs`, mapping UEFI GOP VRAM `[0 .. 16 MiB)` with 4-pixel readback + 1-corner XOR verification, **`643 us` / `12.88 GB/s`** at `1920x1080`), an embedded **`sm_75` `ui_aurora_1080p` GDDR6 shader** (`nvgpu_ui_kernels.rs`, `2,176 B` SASS tucked inside pre-arena alignment padding, **`76 us` / `13,128 FPS` / `108.8 GB/s`** bare metal), **`POST /gpu/ui_bench`**, live `UI Present` telemetry in `Models & GPU` / `Quick Settings` / `GET /desktop`, and clickable `RTX Shader` (`rtxdemo`) and `UI Bench` (`uibench`) chips.

In **v0.18**, CranOS upgrades its bare-metal Desktop Environment with a **pure-Rust rich Markdown renderer** (`desktop_md.rs`: underlined headings, highlighted bold-lead bullet and numbered lists, blockquotes, aligned tables, and syntax-tinted fenced code cards with one-click **`Run`** and **`Open in Code`** buttons across `AI Chat`, `Kiwix Library`, and `Web Search`), **`Code Studio`** (`AppId::Editor`, the 8th built-in app: line-numbered syntax-tinted editor for `CranScript` and hardware-isolated Ring-3 `W^X+NX` `x86_64` assembly with `/ram/` persistence, built-in templates, live output console, and `Ask AI Review` / `Ask AI Fix`), **virtual workspaces** (`1` | `2` top-bar switcher with independent tiled/floating layouts and `Move WS`), **window edge snapping** (Left/Right/Quarter/Maximize with live translucent ghost preview while dragging), a **right-click desktop context menu**, **4 wallpaper themes** (`Midnight`, `Emerald`, `Nebula`, `Slate`), **auto-fading toast notifications**, **`Kiwix` Back reading history**, and **ACPI FADT `RESET_REG` + full PCIe DMA teardown** (`acpi.rs`, `cpu.rs`, quiescing `net`, `hda`, `nvgpu`, `xhci`, `ahci`, and NVMe `CC.SHN=1` before resetting via firmware `RESET_REG` — verified live on `samarch`'s Clevo SMM port `0xB0 <- 0xFB`).

In **v0.17**, CranOS ships a mouse-first **bare-metal Desktop Environment** (`desktop.rs`, `desktop_apps.rs`, `ui.rs`, `GET/POST /desktop`) with **7 built-in windowed applications** (`AI Chat`, `Kiwix Library`, `Files & Search`, `Web Search`, `Models & GPU`, `System & Triage`, and `Terminal`). Every window supports Z-order focus, titlebar drag-to-move, double-click maximize/restore, bottom-right corner resize, and minimize/maximize/close controls in both **Floating** and automatic **Tiled** (master-left + stacked-right) layout modes. A 38 px top panel hosts the clickable `CranOS` App Launcher popover, active app and model status, live `tok/s | GB/s | CTX` telemetry, `Float`/`Tile` layout toggle, thermal/fan status, live CMOS RTC UTC clock, and Quick Settings & Power popover above a centered floating glass bottom dock with running/focused window indicators. Clicking any `.zim` archive in `Files & Search` opens it directly in `Kiwix Library`, and every reader window (`Kiwix`, `Files`, `Web`) includes a one-click `Ask AI` action. Existing keyboard shortcuts stay active quietly for rescue/serial workflows without cluttering the UI.

In **v0.16**, CranOS adds a **bare-metal PCIe SATA AHCI 1.3 driver** (`ahci.rs`, 48-bit LBA `READ DMA EXT` for >2 TiB drives, ATA SMART temperature/health auditing, unified NVMe + SATA block layer `block.rs`, cached random-access `ext4::OpenFile` extent trees for >100 GiB files) and a **pure-Rust offline Kiwix OpenZIM (`v5.0` / `v6.0` / `v6.1`) + Xapian Glass B-tree reader** (`zim.rs`, `xapian.rs`, pure-Rust Zstd via `ruzstd`, XZ/LZMA2 via `lzma-rust2`, raw deflate via `miniz_oxide`, zero C dependencies). On bare metal, CranOS mounts a 4 TB `Samsung SSD 860 EVO` SATA SSD (`7.45 TiB` total `ext4` with NVMe), discovers **46 offline Kiwix archives (`723 GiB` / `777.1 GB`)**, searches **`102 GB` Wikipedia (`24.5M` entries)** in `66–83 ms` and **`79.4 GB` StackOverflow (`65.5M` entries, `11.2 GB` Xapian index)** in `92 ms`, decompresses Zstd articles in `10–14 ms` and XZ articles in `27 ms`, exposes a browser launcher at `GET /zim/browse`, and lets `Qwen4-35B-A3B` chain `zim_list` / `zim_search` / `zim_read` completely offline.

In **v0.15**, CranOS becomes a live bare-metal agent runtime with a **full OpenAI-compatible agent API** (`POST /v1/chat/completions` with multi-turn `messages`, chunked **SSE token streaming** `stream: true` and `stream_options.include_usage`, external **`tools` / `tool_choice` / `tool_calls`** JSON schemas matching `Qwen4-35B-A3B`'s native XML format and ChatML JSON, `stop` sequences, client-disconnect cancellation, and **exact token-ID incremental KV prefix caching** with `usage.prompt_tokens_details.cached_tokens`), a **pure-Rust verified TLS 1.3 HTTPS client** (`embedded-tls` + `rustls-webpki` + Mozilla `webpki-roots`, zero C/OpenSSL, CMOS RTC UTC certificate validity checks, `RDRAND`+`RDTSC` SHA-256 CSPRNG, live `web_search` and HTML-to-Markdown `web_fetch`), and a **RAM-resident 24-bit ASCII trigram + Okapi BM25 NVMe search index** spanning read-only `ext4` and Windows `NTFS` partitions.

In **v0.14**, bare-metal **`Qwen4-35B-A3B`** inference adds a unified `B=1..=8` batched hardware-chained `QMDV02_03` pipeline, 42 custom zero-relocation **`sm_75` Turing INT8 Tensor Core** (`mma.sync.aligned.m8n8k16`) SASS kernels, a zero-hash-table per-expert LFU-LRU VRAM slot cache covering **all 40/40 layers** (`Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) with async Copy Engine promotion, L1D-tiled zero-alloc batched CPU MoE, and a native `#![no_std]` 5-layer GPU **`DFlash2`** block-diffusion speculative drafter with cached narrow-patched QMD chains and adaptive low-acceptance cooldown.

Supported model families include **`Qwen4-35B-A3B`** (`qwen4exp`, hybrid RTX 2070 + CPU MoE offload + GPU `DFlash2`), **`ZeroApp-2B`** (`Q8_0`, 100% bare-metal RTX 2070 compute), **`Inkling-2-Mini`** (`inkling2_loop`, looped MoE with `LoopCD` and `RouteCrack 2.0`), and dense **`Qwen3` / `Qwen2` / `Llama-3`** models. Beyond inference, CranOS acts as a self-contained hardware rescue and forensics OS with NVMe SMART/error-log auditing, read-only NTFS and ext4 access, backup-first FAT32 ESP repair, a hardware-enforced Ring-3 `W^X+NX` sandbox, bare-metal Gigabit Ethernet, HTTP KVM, VNC (`:5900`), an OpenAI-compatible LAN API, CLI tooling, and an MCP server.

<img width="4080" height="3072" alt="CranOS running bare metal on a Clevo Ryzen 9 3950X laptop" src="https://github.com/user-attachments/assets/4428a3a0-dd12-422d-b397-8b6b81de3f61" />

https://github.com/user-attachments/assets/ff6946e1-d90a-491f-a782-d7b3f6d4dc53

## Speed Benchmarks

### End-to-End LLM Inference

All `samarch` numbers were measured on **real bare metal** (Clevo laptop, AMD Ryzen 9 3950X 16-core Zen 2, 64 GiB DDR4 at `34.1 GB/s`, NVIDIA GeForce RTX 2070 Mobile `TU106M` 8 GiB GDDR6 at `5501 MHz` = `352 GB/s`, Samsung 9100 PRO 4TB NVMe, zero OS underneath). `samarch-1` numbers were measured in QEMU + OVMF + KVM on an Intel Core i5-12400 (`AVX-VNNI + AVX2`).

| Model | Quant / Size | Arch | Version & Backend | Exact Decode (`tok/s`) | Effective BW | Speedup vs CPU |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.20** RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `ctx=16384`) | **175.2** math / **113.6** JSON / **90.9** code | **435.5 GB/s** | **19.5x** (vs `9.0`) |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.14** RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 k=7`, `ctx=16384`) | **163.0** math / **151.3** edit | **405.2 GB/s** | **18.1x** (vs `9.0`) |
| **Qwen4-35B-A3B** | `Q2_K` (`25,105 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.14** RTX 2070 + 3950X (`dense=Q8_0`, `DFlash2 k=7`, `ctx=16384`) | **122.9** math / **91.5** code | **305.7 GB/s** | **13.7x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.20** RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 Q4_0`, `ctx=16384`) | **80.4** math / **42.9** code | **252.2 GB/s** | **8.9x** (vs `9.0`) |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.14** RTX 2070 + 3950X (`dense=Q4_0`, `DFlash2 k=7`, `ctx=16384`) | **63.2** math / **49.5** code | **198.5 GB/s** | **7.0x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | **v0.14** RTX 2070 + 3950X (`dense=Q8_0` lossless, `DFlash2 k=7`) | **54.0** math / **47.6** code | **169.6 GB/s** | **6.0x** |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | v0.13 RTX 2070 + 3950X (`12L` static `Q4_K`, `B=1`) | `31.8` greedy / `31.4` sampled | `99.7 GB/s` | `3.5x` |
| **Qwen4-35B-A3B** | `Q4_K_M` (`35,579 MiB`) | `qwen4exp` (`40L`, `8/256` MoE) | Ryzen 9 3950X CPU-only (`16c` AVX2+FMA, 1-tok parity) | `9.0` (`111 ms/tok`) | — | `1.0x` |
| **ZeroApp-2B** (`Bf16_V21`) | `Q8_0` (`2,555 MiB`) | `llama` (`42L`) | **RTX 2070** (`100%` VRAM, 550 QMDs) | **92.9** greedy / **83.9** sampled | **222.1 GB/s** | **6.5x** |
| **ZeroApp-2B** (`Bf16_V21`) | `Q8_0` (`2,555 MiB`) | `llama` (`42L`) | Ryzen 9 3950X CPU-only (`16c` AVX2+FMA) | `14.2` | `34.0 GB/s` | `1.0x` |
| **Inkling-2-Mini-V3** (`26.07B`) | `14,685 MiB` | `inkling2_loop` (`24P/48L`, `8/128` MoE) | `samarch-1` QEMU+KVM (`6c` AVX-VNNI + `RouteCrack 2.0`, 89% accept) | `10.64` | — | — |
| **Qwen3-4B** | `Q4_K_M` (`2,375 MiB`) | `qwen3` | `samarch-1` QEMU+KVM (`6c` AVX-VNNI) | `14.9` | `37.1 GB/s` | — |
| **Qwen3-0.6B** | `Q8_0` (`603 MiB`) | `qwen3` | `samarch-1` QEMU+KVM (`6c` AVX-VNNI) | `58.3` | `36.9 GB/s` | — |

### `Qwen4-35B-A3B` v0.14 Real-Task Matrix (Exact `moe_spec=0`, `ctx=16384`, `DFlash2 k=7`)

Every row below runs **exact routed MoE (`moe_spec=0`)** with companion `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (`296 MiB` VRAM, 5 layers). Laptop core clock throttles between `84 C` and `89 C` under continuous load while GDDR6 stays fixed at `5501 MHz`; both thermal states are shown where measured (`@ 84 C` / `@ 89 C`).

| Config | VRAM Expert Cache | Math (`tok/s`) | Rust Edit (`tok/s`) | Rust Code Cold / Warm | JSON (`tok/s`) | Open Prose (Cooldown) | Sampled Code | `B=1` (`df=off`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q2_K`, `dense=Q4_0` | `5,319` slots (`40/40L`, `5,751 MiB`) | **163.0** (`84 C`) / `127.5` (`89 C`) | **151.3** (`DF2 95%`, cold `150.2`) | `107.5` / **68.5** | **111.9** / `100.5` | **53.8** (was `49.1`) | **60.5** | `61.8` (`84 C`) / `52.4` (`89 C`) |
| `Q2_K`, `dense=Q8_0` | `4,421` slots (`4,697 MiB`) | **122.9** (`DF2 79%`) | — | `91.5` / `65.8` | `73.8` | `42.4` (pre-cooldown) | — | — |
| `Q4_K_M`, `dense=Q4_0` | `3,146` slots (`40/40L`, `5,751 MiB`) | **63.2** (`DF2 83%`, `198.5 GB/s`) | — | `49.5` / `41.4` | `37.1` | **31.5** (was `20.4`, `+54%`) | — | `31.0` |
| `Q4_K_M`, `dense=Q8_0` *(lossless)* | `2,569` slots (`40/40L`, `4,697 MiB`) | **54.0** (`DF2 86%`, `169.6 GB/s`) | — | `47.6` / `43.3` | `39.8` | **23.3** (was `16.5`, `+41%`) | — | `26.6` |

> Parity verified on every bare-metal GPU load: `Q4_K_M dense=Q8_0` max logit diff `0.2755` (`pos=0`, top-1 `25 == 25`) and `0.3432` (`pos=1`, top-1 `271 == 271`); `Q2_K dense=Q8_0` `0.2561` / `0.3626` (`25 == 25`, `271 == 271`); `Q4_K_M dense=Q4_0` `1.3116` / `1.8794` (`25 == 25`, `271 == 271`); `Q2_K dense=Q4_0` `1.4001` / `1.5647` (`pos=0` tie `25` vs `198`, `pos=1` `271 == 271`). Frozen-cache greedy `commit_batch` zero-copy rollback verified exact (`code-1`, 64 tokens). `ZeroApp-2B` BOS max logit diff `0.0152` (`5 == 5`).

### Long-Context Sparse QSA & Needle Retrieval (`ctx=16384`, Exact `moe_spec=0`)

Every long-context run embeds `CRITICAL_NODE_KEY=CRAN-7741-OMEGA in rack B14 port 9.` inside a structured telemetry archive, activates pooled sparse QSA indexing (`top-512` pools past `2K` tokens), generates a 96-token JSON health summary, and retrieves the **exact key, rack, and port**.

| Config | Context (Prompt + Gen) | Prefill Time / Speed | GPU Cache Hit (`all-GPU` layers) | Decode (`tok/s`) | `DF2` Accept | Needle |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `Q2_K`, `dense=Q4_0` (`40/40L`, `89 C`) | `3,850` (`3,754 + 96`) | `20.88 s` (`179.8 tok/s`) | **90.5%** (`15%`) | **83.2** | `58%` | EXACT |
| `Q2_K`, `dense=Q4_0` (`84 C`) | `3,849` (`3,754 + 96`) | **19.13 s** (**196.3 tok/s**) | `87.9%` (`15%`) | `82.1` | `50%` | EXACT |
| `Q2_K`, `dense=Q4_0` (`40/40L`, `89 C`) | `8,071` (`7,975 + 96`) | `44.10 s` (`180.8 tok/s`) | **96.9%** (**52%**) | `72.7` | `46%` | EXACT |
| `Q2_K`, `dense=Q4_0` (`84 C`) | `8,071` (`7,975 + 96`) | **41.76 s** (**191.0 tok/s**) | `93.2%` (`45%`) | **79.2** | `49%` | EXACT |
| `Q2_K`, `dense=Q4_0` (`40/40L`, `89 C`) | `12,090` (`11,995 + 96`) | `64.11 s` (`187.1 tok/s`) | **97.7%** (**64%**) | `64.3` | `44%` | EXACT |
| `Q2_K`, `dense=Q4_0` (`84 C`) | `12,091` (`11,995 + 96`) | **63.55 s** (**188.8 tok/s**) | `94.9%` (`66%`) | **72.5** | `47%` | EXACT |
| `Q2_K`, `dense=Q8_0` | `3,850` (`3,754 + 96`) | `20.95 s` (`179.2 tok/s`) | `83.0%` (`7%`) | `63.9` | `44%` | EXACT |
| `Q4_K_M`, `dense=Q4_0` (`40/40L`) | `3,850` (`3,754 + 96`) | **30.77 s** (**122.0 tok/s**) | **79.3%** (`3%`) | `37.3` (`43.6` @ `68%` DF2) | `59%` | EXACT |
| `Q4_K_M`, `dense=Q4_0` | `8,071` (`7,975 + 96`) | **64.16 s** (**124.3 tok/s**) | **85.4%** (`9%`) | `33.7` | `54%` | EXACT |
| `Q4_K_M`, `dense=Q8_0` *(lossless)* | `3,850` (`3,754 + 96`) | **36.72 s** (**102.2 tok/s**) | **71.4%** (`1%`) | `27.6` (`28.8` prior) | `50%` | EXACT |

### Approximate `MoE-Spec` Opt-In (Non-Exact, Kept Separate from Lossless Tables)

Setting `POST /gpu/config?moe_spec=N` (`N > 0`, default `0` = off) caps the number of unique routed experts evaluated per layer during speculative `B=8` verification batches by dropping the lowest-weight tail misses. This trades mathematical exactness for speed and is disabled by default.

| Config | `moe_spec` Budget | Math (`tok/s`) | Effective BW | Rust Edit (`tok/s`) | JSON (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Q2_K`, `dense=Q4_0` | `24` | **175.5** (`84 C`) / `136.6` (`89 C`) | `436.3 GB/s` | — | **139.0** (`DF2 65%`) |
| `Q2_K`, `dense=Q4_0` | `16` | **189.7** (`84 C`) / `143.6` (`89 C`) | **471.8 GB/s** | **162.7** (`89 C`, `DF2 92%`) | `130.9` (`DF2 55%`) |
| `Q4_K_M`, `dense=Q4_0` | `24` | **56.6** (`DF2 83%`) | `177.6 GB/s` | — | — |
| `Q4_K_M`, `dense=Q4_0` | `16` | **73.0** (`DF2 71%`) / `69.0` (`88 C`) | `229.1 GB/s` | — | — |

> **Physical roofline note (`352 GB/s` GDDR6, `8 GiB` VRAM):** One `B=8` `Q2_K dense=Q4_0` verify + draft step transfers roughly `3.45 GB` across GDDR6 (`982 MB` dense + `160 MB` shared experts + `1,024 MB` cached routed MoE + `254 MB` target `lm_head` + `550 MB` `DFlash2` + `~320 MB` DeltaNet state, KV, and commit), giving a `9.8 ms` ideal (`10.3 ms` at `336.6 GB/s`) hardware floor vs `~33–38 ms` measured (`~175.2 tok/s` exact math in v0.20). The remaining gap to `300 tok/s` comes from `Q4_0` IMMA throughput (`248–301 GB/s` at `B=8` in v0.20, up from `193–207 GB/s` in v0.19 and `165–189 GB/s` in v0.14), roughly `865` serial `DEPENDENT_QMD` grid drains per step (down `45` from `910` in v0.20, `130` from `995` in v0.19, and `175` from `1,040` in v0.14), DDR4 `34.1 GB/s` CPU expert misses when working sets spill outside `8 GiB` VRAM, `DFlash2` draft time (`~2.6–3.0 ms` in v0.20–v0.21, down from `~3.8–3.9 ms` in v0.19), and laptop core-clock thermal throttling at `82–89 C`.

### Live Bare-Metal `RELEASE1` Hardware GPU Profile & Multi-Slot QMD Caches (`v0.21`, `samarch`)

Measured live on bare-metal `samarch` immediately post-CI (`cpu=91 C`, `gpu=83–89 C`, `12,373,504 B` `dist/cranos.efi`, exact `moe_spec=0`, `0` expert slots lost: `5,432` `Q2_K` / `3,212` `Q4_K_M` slots in `5,873 MiB`, `7,936 / 7,952 MiB` VRAM). Target graph rebuilds (`rb`) dropped sharply (`Q2_K` `rust_code` cold `9 -> 1`, pass 1 `df_adapt=1` `16 -> 4`, warm `df_adapt=0` `10 -> 3`, warm `df_adapt=1` `15 -> 2`, `json_edit` `df_adapt=0` `4 -> 1–2`, `df_adapt=1` `8 -> 4–5`), and under hot `89 C` post-CI throttling `df_adapt=1` beat `df_adapt=0` on both `json_edit` runs (`104.8` vs `102.2 tok/s` pass 1, `91.6` vs `88.1 tok/s` warm pass 2; `Q2_K` cold `math` `160.7 tok/s`, `pre=1,643 us` vs v0.20 `1,665 us`; `Q4_K_M` cold `math` `79.6 tok/s`, exact top-1 parity `25 == 25` [`1.3471`] and `271 == 271` [`1.9181`]).

Opt-in 4-word `QMDV02_03` `RELEASE1` GPU timestamps (`GET /gpu/qmd_prof`, `14` batches, `106` tokens, `382,037 us` summed GPU kernel time = `27.3 ms/batch`, matching CPU RDTSC at `1.0 ns/tick`, zero host syncs):

| Kernel | Calls (`14` batches) | Total GPU Time | Avg / Call | Share | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `moe_q2_k_gu_slot` | `952` | `68,140 us` | `71.5 us` | `17.8%` | Grouped cached `Q2_K` gate + up |
| **`matmul_f32_b`** | `1,540` | **`52,117 us`** | **`33.8 us`** | **`13.6%`** | **#2 hotspot (`3.72 ms/step`): `30` `beta_alpha` + `40` `router` + `40` 1-row `shexp_inp` (scalar `f32`)** |
| `matmul_q4_0_dp4a_b` | `434` | `41,937 us` | `96.6 us` | `10.9%` | `32R` IMMA (`gdn_qkvz` + `lm_head`) |
| `moe_q2_k_dn_slot` | `504` | `41,045 us` | `81.4 us` | `10.7%` | Grouped cached `Q2_K` down |
| `matmul_q4_0_dp4a_b_16r` | `2,408` | `40,420 us` | `16.7 us` | `10.5%` | `16R` IMMA (`out`, `wo`, `wqkv`, `hc_up`, `shexp_gu`) |
| `q4_gdn_step_b` | `420` | `27,695 us` | `65.9 us` | `7.2%` | Includes fused bit-exact `Q8_0` quant epilogue (`-30` drains) |
| `moe_q4_k_gu_slot` | `168` | `18,624 us` | `110.8 us` | `4.8%` | First/last `Q4_K` layers |
| `matmul_q4_0_dp4a_b_8r` | `1,120` | `14,986 us` | `13.3 us` | `3.9%` | `8R` 8-warp `hc_di` |
| `q4_hc_norm_quant_b` | `1,134` | `13,498 us` | `11.9 us` | `3.5%` | Fused RMSNorm + `Q8_0` |
| `matmul_bf16_b` | `168` | `7,386 us` | `43.9 us` | `1.9%` | `10` `idx_k_proj` + `out_hc_{down,up}` (next cleanup target) |
| `q4_qsa_attn_f16_hd256_b` | `140` | `4,504 us` | `32.1 us` | `1.1%` | Includes fused bit-exact `Q8_0` quant epilogue (`-10` drains) |
| `q4_quant_q8_0_rows` | **`14`** | **`133 us`** | `9.5 us` | **`0.0%`** | Down from `41` calls/step to `1` call/step (layer-1 PLE only) |

### RTX 2070 Quad `v4.u32` IMMA, Fusion & Adaptive Draft (`v0.20`, `samarch`)

Measured live on bare-metal `samarch` (`dense=Q4_0`, `dflash2=Q4_0/174 MiB`, `ctx=16384`, exact `moe_spec=0`, GPU `82–89 C`, single `12,338,688 B` `dist/cranos.efi`). Under offline cold-L2 CUDA Graphs on the same RTX 2070, quad-interleaved `v4.u32` 3-tier dispatch cut total dense `Q4_0` per `B=8` step from **`12.66` to `6.92 ms` (`-5.74 ms/step`, `1.83x`)**, led by `hc_di 288x8192` (`x80/step`, `8R` 8-warp `256`-thr): `46.28 -> 10.89 us` (**`3.70 -> 0.87 ms/step`**, **`4.25x`**). A dual-output `moe_q2k_gu_fused` candidate hit `80` registers and regressed `83.90 -> 97.28 us/L` (`+16%`), so it was discarded.

#### `Qwen4-35B-A3B Q2_K` (`24,623 MiB`, `5,432` slots / `5,873 MiB` cache)

| Prompt (`max tok`) | `v0.19` (`df_q4=1`) | `v0.20` `df_adapt=0` (fixed `k=7`) | `v0.20` `df_adapt=1` (default) | Micro-Profile (`pre` / `inj` / `dft`) |
| :--- | ---: | ---: | ---: | :--- |
| `math` (`128`) | `141.2 tok/s` (`1.23 s`) | **`161.0 tok/s`** cold (`400.4 GB/s`, `TTFT 238 ms`, `1.07 s`, `DF2 67%`) | **`175.2 tok/s`** warm (`435.5 GB/s`, `TTFT 214 ms`, `0.99 s`, `DF2 69%`) | `pre 1,665 / 1,639 us`, `inj 18 us`, `dft 2,980 / 3,000 us/c` |
| `math` screenshot (`128`, `89 C`) | — | — | **`156.6 tok/s`** (`389.5 GB/s`, `TTFT 208 ms`, `1.06 s`, `DF2 70%`) | `pre 1,936 us`, `inj 22 us`, `dft 3,098 us/c` (`85.5%` hit) |
| `rust_code` cold / pass 1 (`240`) | `70.3 tok/s` (`TTFT 305 ms`) | **`83.2 tok/s`** cold (`206.8 GB/s`, `TTFT 271 ms`, **`+18.3%`**) | **`85.2 tok/s`** pass 1 (`211.9 GB/s`, `TTFT 216 ms`, `DF2 35%`) | `pre 2,481 / 2,687 us`, `inj 31 / 35 us`, `dft 3,020 / 2,736 us/c` |
| `rust_code` warm paired AB (`240`) | `69.0 tok/s` (`TTFT 259 ms`) | **`89.2 tok/s`** (`221.8 GB/s`, `TTFT 215 ms`, `2.94 s`, `DF2 35%`) | **`90.9 tok/s`** (`226.2 GB/s`, `TTFT 218 ms`, `2.89 s`, **`+31.7%`**) | `pre 2,584 / 2,403 us`, `inj 33 / 29 us`, `dft 3,038 / 2,811 us/c` |
| `json_edit` (`160`) | `91.0 tok/s` (`2.09 s`) | **`113.6 tok/s`** (`282.4 GB/s`, `TTFT 239 ms`, **`+24.8%`**, `DF2 52%`) | `102.5 tok/s` (`254.8 GB/s`, `TTFT 221 ms`, `1.82 s`, `DF2 44%`) | `pre 2,394 / 2,270 us`, `inj 30 / 28 us`, `dft 3,020 / 2,793 us/c` |
| `math` `B=1` (`48`, `dflash=0`) | `61.8` (`84 C`) / `52.4` (`89 C`) *(v0.14)* | **`67.1 tok/s`** (`166.8 GB/s`, `TTFT 215 ms`, `0.97 s`, `92.3%` hit) | — | `pre 8,336 us`, `inj 134 us`, `dft 0` |

#### `Qwen4-35B-A3B Q4_K_M` (`35,098 MiB`, `3,212` slots / `5,873 MiB` cache, `+66` slots vs v0.14 `3,146`, `86–89 C`)

| Prompt (`max tok`) | `v0.14` (`dense=Q4_0`) | `v0.20` Mode | Decode (`tok/s`) | Effective BW / `TTFT` / Wall | Cache Hit / `DF2` / `dft` |
| :--- | ---: | :--- | ---: | :--- | :--- |
| `math` (`128`, cold) | `63.2 tok/s` (`198.5 GB/s`) | `df_adapt=1` | **`80.4 tok/s`** (**`+27.2%`**) | **`252.2 GB/s`**, `821 ms`, `2.45 s` | `74.8%` hit, `DF2 65%` (`105/160`), `dft 2,986 us/c` |
| `rust_code` (`180`, cold) | `49.5` / `41.4` | `df_adapt=1` | `36.8 tok/s` | `115.5 GB/s`, `704 ms`, `5.63 s` | `65.4%` hit (`cpu=9,345 us`), `DF2 32%`, `dft 2,623 us/c` |
| `rust_code` (`180`, warm) | `41.4` warm | `df_adapt=0` | **`42.9 tok/s`** | `134.5 GB/s`, `609 ms`, `4.84 s` | `76.6%` hit (`cpu=5,972 us`), `DF2 24%`, `dft 3,023 us/c` |

> **Parity & adaptive depth notes (`v0.20`):** `Q2_K` parity `pos=0 max_logit_diff=1.4390 top1 cpu=25 gpu=198` (same documented v0.14 tie), `pos=1 max_logit_diff=1.5622 top1 cpu=271 gpu=271`. `Q4_K_M` parity `pos=0 max_logit_diff=1.3263 top1 cpu=25 gpu=25`, `pos=1 max_logit_diff=1.9379 top1 cpu=271 gpu=271` (exact top-1 match). Greedy `fix_vs_adp` phrase diffs on `Q2_K` (`@15`, `@38` `1–100` vs `1 to 100`, `@209` `<80%` vs `below 80%`) came from live LFU-LRU cache promotions shifting routed experts between GPU IMMA `red.global.add.f32` and CPU AVX2 FP32 reduction (`~1e-5` tie-break). Adaptive `df_adapt=1` improved warm `rust_code` (`90.9` vs `89.2 tok/s`, `dft 2,811` vs `3,038 us/c`) and hit `175.2 tok/s` on `math` (`k=7`), while `json_edit` dropped (`102.5` vs `113.6 tok/s`) when acceptance dipped (`44%` vs `52%`), triggering `k=4` and extra graph rebuilds (`rb=8` vs `4`). `df_adapt=0` remains selectable at runtime via `POST /gpu/config?df_adapt=0`.

### RTX 2070 LLM & UI Acceleration (`v0.19`, `samarch`)

Measured live on bare-metal `samarch` (`Qwen4-35B-A3B Q2_K`, `dense=Q4_0`, `ctx=16384`, `DFlash2 k=7`, exact `moe_spec=0`, GPU `80–88 C`, single `12.3 MB` `dist/cranos.efi`).

| Prompt (`max tok`) | Baseline (`v0.18`) | `v0.19` `df_q4=0` (`Q8_0`, `296 MiB`, `5,319` slots) | `v0.19` `df_q4=1` (`Q4_0`, `174 MiB`, `5,432` slots) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `rust_code` (`240`) | `65.6 tok/s` (`163.3 GB/s`, `TTFT 326 ms`) | **`72.4 tok/s`** (`180.1 GB/s`, `TTFT 302 ms`, **`+10.4%`**) | **`70.3 tok/s`** cold (`TTFT 305 ms`, **`+7.2%`**) / `69.0` warm (`TTFT 259 ms`) | `DF2` `28%` (`206 tok`) vs `30%` cold / `28%` warm (`240 tok`, `91.0%` hit) |
| `math` (`128`) | — | `95.9 tok/s` (`238.4 GB/s`, `TTFT 265 ms`, `1.64 s` wall) | **`141.2 tok/s`** (`351.2 GB/s`, `TTFT 283 ms`, **`1.23 s`** wall) | `DF2` `51%` (`75/147`) vs **`71%`** (`106/148`), `dft 4,038 -> 3,834 us/c` |
| `json_edit` (`160`) | — | **`93.8 tok/s`** (`233.3 GB/s`, `TTFT 267 ms`, `2.01 s` wall) | `91.0 tok/s` (`226.4 GB/s`, `TTFT 286 ms`, `2.09 s` wall) | `DF2` `50%` (`99/198`) vs `44%` (`100/224`), `dft 4,079 -> 3,895 us/c` |
| `DFlash2` VRAM / Latency | `296 MiB` (`5,319` slots) | `296 MiB` (`5,751 MiB` cache, `inj 55–60 us/tok`) | **`174 MiB`** (**`-122 MiB`**, `5,873 MiB` / **`+113` slots**, `inj 35–51 us/tok`) | Average `inj` `-26.4%` across paired runs; `dft 3,834–3,895 us/c` |

> Greedy outputs on `rust_code` and `math` diverged at char `0` (before any `DFlash2` draft token) because the `+113` extra cached expert slots (`6,383` vs `6,269` prefill GPU hits) shifted which routed experts ran on GPU `moe_q2_k` IMMA (`red.global.add.f32`) vs CPU AVX2 FP32 reduction (`~1e-5` tie-break). `json_edit` matched identically through char `209` (`below 80%` vs `<80%`). The bare-metal `Q4_K_M` leg was skipped by the `88 C` thermal guard; warm interleaved CUDA event runs on the same RTX 2070 verified `-5.8%` on 40-layer `B=8` `moe_q4_k_{gu,dn}_slot`.

| `1920x1080` UI Path (`8,294,400 B`) | Environment | Measured Latency | Throughput / Rate | Model VRAM Used |
| :--- | :--- | ---: | ---: | ---: |
| Contiguous CPU Scalar BAR1 (`MTRR WC`) | `samarch` bare metal (`POST /gpu/ui_bench`, 2 rounds) | `695 us` | `11,934 MB/s` | `0 MiB` |
| Contiguous CPU AVX2 `vmovntdq` BAR1 WC | `samarch` bare metal (`POST /gpu/ui_bench`, 2 rounds) | `695 us` | `11,934 MB/s` | `0 MiB` |
| **RTX 2070 `TURING_DMA_COPY_A` 2D DMA** | `samarch` bare metal (`POST /gpu/ui_bench`, 2 rounds) | **`643 us`** (`-7.5%`) | **`12,882–12,885 MB/s`** | **`0 MiB`** |
| **RTX 2070 `sm_75` `ui_aurora_1080p` shader** | `samarch` bare metal (`POST /gpu/ui_bench`, 2 rounds) | **`76 us`** | **`13,126–13,128 FPS`** (`108.8 GB/s`) | **`0 MiB`** |
| CPU Scalar vs AVX2 `vpshufb` + `vmovntdq` WC | `samarch-1` QEMU+KVM (`test_ext4_boot.py`) | `554 us` -> **`252 us`** | **`2.2x` speedup** | `0 MiB` |
| Live Desktop Session (`817` GPU / `1,502` CPU blits) | `samarch` bare metal (`desktop_v019_rtx_ui.png`) | **`58 us` avg** | `230 MiB` presented (`< 32 KiB` stays CPU) | **`0 MiB`** |

### Bare-Metal SATA AHCI & Offline Kiwix OpenZIM (`v0.16`, `samarch`)

Measured live on bare-metal `samarch` (AMD `1022:43c8` PCIe AHCI controller, `Samsung SSD 860 EVO 4TB` `sata0p1`, **46 real `.zim` archives totaling `723 GiB` / `777.11 GB`**, zero Linux, zero internet, single `11 MB` `dist/cranos.efi`).

| Operation | Measured on `samarch` | Notes |
| :--- | ---: | :--- |
| AHCI + NVMe + 46-archive ZIM discovery (`723 GiB`) | **`2,542 ms`** (`3,668 ms` full boot) | `nvme0p2` (`3,725 GiB`) + `sata0p1` (`3,726 GiB`, `48-bit LBA`, SMART `51 C`, `OK`) |
| `wikipedia_en_all_maxi_2023-08.zim` (`102.0 GB`, `24.5M`) search | **`82.6 ms`** cold / **`66.4 ms`** warm | `3.35 GB` single-file Xapian Glass `X/title/xapian` + exact slug lookup |
| `wikipedia_en_all_maxi_2023-08.zim` article read (Zstd `comp=5`) | **`14.0 ms`** | Redirect followed, pure-Rust `ruzstd`, HTML to Markdown (`86,290` chars) |
| `stackoverflow.com_en_all_2023-05.zim` (`79.4 GB`, `65.5M`, `v6.1`) search | **`92.4 ms`** cold | `11.2 GB` extended 64-bit Xapian Glass (`29.7M` docs), `"rust borrow checker mutable"` |
| `stackoverflow.com_en_all_2023-05.zim` question read (Zstd `comp=5`) | **`10.4 ms`** | Pure-Rust `ruzstd`, `C/questions/...` to Markdown (`6,028` chars) |
| `math.stackexchange.com_en_all_2019-02.zim` (`7.8 GB`, `v5.0`) prefix | **`33.3 ms`** | No Xapian index; pure O(log N) binary search on `titlePtrPos` (`"Riemann"`) |
| `math.stackexchange.com_en_all_2019-02.zim` read (XZ/LZMA2 `comp=4`) | **`26.7 ms`** | Pure-Rust `lzma-rust2` decompression to Markdown (`1,496` chars) |
| `archlinux_en_all_nopic_2022-12.zim` full-text search | **`26.6 ms`** | `X/fulltext/xapian` Glass B-tree (`"efibootmgr bootnext"`) |
| `Qwen4-35B-A3B` 2-hop offline Wikipedia (`zim_search` + `zim_read`) | `73.2 ms` + `15.6 ms` tool time | Autonomous multi-hop tool chain with zero internet |

### Bare-Metal Agent API, Pure-Rust TLS 1.3 Web & NVMe Search (`v0.15`, `samarch`)

Measured live on bare-metal `samarch` (Realtek RTL8168 GbE, NVMe `ext4`, RTX 2070 `Qwen4-35B-A3B Q2_K`, `dense=Q4_0`, `DFlash2 k=7`, `ctx=16384`, single `11 MB` `dist/cranos.efi`).

| Operation | Measured on `samarch` | Notes |
| :--- | ---: | :--- |
| Multi-turn SSE Turn 1 (`stream: true`) | `1,534 ms` TTFT (`1,618 ms` wire) | `349` prompt + `44` gen tokens (`31` SSE chunks, `cached_tokens: 0`) |
| Multi-turn SSE Turn 2 (KV prefix hit) | **`106 ms` TTFT** (`165 ms` wire) | **`394/417` cached** (`100%` turn-1 KV reused on recurrent `qwen4exp`, **`14.5x`** faster TTFT) |
| External `tools` -> `tool_calls` (SSE) | `822 ms` TTFT (`1,498 ms` total) | `finish_reason: "tool_calls"`, structured JSON args parsed from Qwen4 XML |
| `role: "tool"` follow-up (SSE, KV hit) | **`132 ms` TTFT** (`188 ms` wire) | **`229/256` cached** (`100%` KV reused across tool round-trip, **`6.2x`** faster TTFT) |
| Verified TLS 1.3 `GET /search/fetch` (`https://example.com`) | **`142 ms`** | HTTP `200`, Mozilla `webpki-roots` X.509 + RTC UTC check, Markdown extracted |
| Verified TLS 1.3 `GET /search/web` (`wikipedia`) | **`564 ms`** | Live JSON API over pure-Rust TLS 1.3 (`3` hits) |
| Verified TLS 1.3 `GET /search/web` (`github`) | **`593 ms`** | Live GitHub repo search (`16.8 KiB` JSON, `3` hits) |
| Verified TLS 1.3 `GET /search/web` (`auto`) | **`904 ms`** | Reports DuckDuckGo anti-bot challenge cleanly without bypass, falls back to Wikipedia |
| NVMe `ext4` RAM index build (`Decompose`, `392` files) | **`915 ms`** | `921 KiB` text, `14,871` trigrams, `7,797` BM25 terms (`270` binary/ignored skipped) |
| RAM Okapi BM25 query (`ChildStack lifecycle`) | **`174 us`** | Ranked top-5 (`k1=1.2, b=0.75`) |
| RAM 24-bit trigram substring query (`ComponentContext`) | **`38 us`** | Exact substring (`51 us` for 10 hits inside native `Qwen4` tool call) |

### Bare-Metal RTX 2070 (`TU106M`, `sm_75`) & System Microbenchmarks

| Metric | Measured on `samarch` | Notes |
| :--- | ---: | :--- |
| UEFI to Kernel Ready (`CRANOS_READY`) | `1,115 ms` | 16 physical cores, 3 xHCI, 2 NVMe, HDA, GbE, ext4 / FAT32 / NTFS |
| 16-Core Physical SMP Spin Barrier | `1,420–1,433 ns` | 200-barrier calibration across dual CCDs (`mask=0xffff`) |
| NVMe Sequential Read (`ext4 vol0`) | `2.9–3.1 GiB/s` | `35,579 MiB` streamed in `11,474–12,022 ms` (`Samsung 9100 PRO 4TB`) |
| GSP-RM `570.144` Cold Init | `1,286–1,297 ms` | 5 firmware blobs (`136 ms`), FWSEC-FRTS, SEC2 `booter_load`, GOP BAR1 preserved |
| PCIe Gen3 x16 DMA (`H2D` / `D2H`) | `12.8 GB/s` / `13.2 GB/s` | `TURING_DMA_COPY_A` (`0xC5B5`) |
| 16-Chained `matvec_q8_0_dp4a` | **`338.1 GB/s`** | **96.1%** of `352 GB/s` GDDR6 peak bandwidth |
| `matmul_q8_0_dp4a_b` (`lm_head` `248320x2048`) | `B=1: 1,595 us` (`338.8 GB/s`) / `B=8: 2,140 us` (`252.5 GB/s`) | `16-row/CTA` `sm_75` IMMA (`58` regs, `0` spills) |
| `matmul_q4_0_dp4a_b{,_16r,_8r}` | `lm_head B=1: 850 us` (**`336.6 GB/s`**) / **`B=8: 961.7 us` (`297.4 GB/s`)** | Quad-interleaved `ld.global.cs.v4.u32` 3-tier IMMA (`32R`/`16R`/`8R`, `80`/`64`/`54` regs, `0` spills; `.nc` `950.4 us` / `301.0 GB/s`; verifier wall `984 us` / `290.6 GB/s`, **`+40.8%`** vs v0.19 `1,385 us`; `6144x2048 B=8` `29 us` / `247.9 GB/s`; `hc_di 288x8192 B=8` `46.28 -> 10.89 us`, **`4.25x`**) |
| `moe_q2_k_{gu,dn}_slot` (`40L` eq.) | `B=1 ne=8: 2.06 ms` / **`B=8 ne=24: 6.60 ms`** | `16-row/CTA` IMMA (`3.45x` faster than scalar `dp4a` `22.78 ms`) |
| `moe_q4_k_{gu,dn}_slot` (`40L` eq.) | `B=1 ne=8: 3.55 ms` / **`B=8 ne=24: 8.03 / 8.00 ms`** | `16-row/CTA` IMMA with `.cs` streaming weights (`-5.8%` vs `8.54 / 8.47 ms` warm CUDA events, `0` spills) |
| `q4_swiglu_interleaved_quant` | `3,968 B` SASS (`err=4.99e-07`) | `18` regs, `0` spills; fused `shexp_gu` (40L) + `ffn_gu` (5L) removes `45` `DEPENDENT_QMD` grid drains/step |
| `ui_aurora_1080p` (`1920x1080` BGRX) | **`76 us`** (`13,128 FPS`, `108.8 GB/s`) bare metal | `18` regs, `0` spills, `2,176 B` SASS (`63.0 us` / `15,872 FPS` under CUDA; `0 MiB` model VRAM) |
| `q4_gdn_step_b` (`30L` eq.) | `B=1: 0.42 ms` / `B=8: 1.58 ms` / `commit=5: 0.70 ms` | Batched Gated DeltaNet with zero-copy selective commit |
| `Qwen4-35B-A3B` v0.20 VRAM Packing | `7,936 / 7,952 MiB` | `16 MiB` free; `174 MiB` `DFlash2` `Q4_0` (`296 MiB` `Q8_0`) + `5,873 MiB` 40L expert cache (`Q2_K`: `5,432` slots; `Q4_K_M`: `3,212` slots, `+66` vs v0.14); `0 MiB` UI overhead |
| `ZeroApp-2B` VRAM Packing | `3,306 / 7,951 MiB` | All 42 `Q8_0` layers + `ctx=8192` KV cache (`4,645 MiB` free) |

## Screenshots

All bare-metal captures below were taken live at native **`1920x1080`** lossless RGB resolution (`GET /screen.bmp?scale=1`, `6.2 MB` raw BMP converted losslessly to PNG) over CranOS's built-in Gigabit TCP stack. Click any image to view pixel-exact `1920x1080`.

### Bare-Metal `Qwen4-35B-A3B` (`156.6 tok/s` Hot `89 C`) + Live RTX 2070 DMA (`1920x1080`, v0.20)
![CranOS v0.20 bare-metal desktop with Qwen4-35B-A3B running at 156.6 tok/s and RTX 2070 DMA UI Present telemetry](docs/screenshots/desktop_v020_qwen4_156tps.png)
*Bare-metal `1920x1080` UEFI GOP tiled desktop running CranOS v0.20 (`87 C` CPU / `89 C` GPU, `P0 3500MHz`, `F92%`): `AI Chat` decoding `Qwen4-35B-A3B` (`Q2_K`, `dense=Q4_0`, `dflash2=Q4_0/174 MiB`, `5,432` cached expert slots / `5,873 MiB`, exact `moe_spec=0`) at **`156.6 tok/s`**, **`389.5 GB/s`**, **`TTFT 208 ms`**, `DF2 70%` (`175.2 tok/s` / `435.5 GB/s` warm in the same boot), beside `Models & GPU` reporting **`RTX 2070 DMA`**, `last 1061 us`, **`avg 64 us`**, `GPU 558 / CPU 1257 blits`, `216 MiB` presented (`0 MiB` model VRAM).*

### Bare-Metal RTX 2070 DMA Desktop: `Qwen4-35B-A3B` + Live `UI Present` Telemetry (`1920x1080`, v0.19)
![CranOS v0.19 bare-metal desktop with RTX 2070 2D DMA presentation, Models and GPU window, Quick Settings RTX Shader chip, and Qwen4-35B-A3B](docs/screenshots/desktop_v019_rtx_ui.png)
*Bare-metal `1920x1080` UEFI GOP desktop driven through `TURING_DMA_COPY_A` (`0xC5B5`) 2D-pitch DMA with `0 MiB` taken from the model VRAM arena: `Qwen4-35B-A3B` (`Q2_K`, `dense=Q4_0`, `dflash2=Q4_0/174 MiB`, `5,432` cached expert slots / `5,873 MiB`, warm repeat **`69.0 tok/s`**, **`171.7 GB/s`**, **`TTFT 259 ms`**, `91.0%` GPU cache hit), `Models & GPU` and `Quick Settings` reporting **`RTX 2070 DMA`**, **`817` GPU DMA blits / `1,502` CPU small-rect blits**, **`avg 58 us`**, **`last 200 us`**, `230 MiB` presented, and the clickable **`RTX Shader`** chip.*

### Bare-Metal `sm_75` `ui_aurora_1080p` GDDR6 Shader (`76 us` / `13,128 FPS`, `1920x1080`, v0.19)
![CranOS v0.19 live sm_75 ui_aurora_1080p GDDR6 shader rendered directly into UEFI GOP VRAM on RTX 2070](docs/screenshots/desktop_v019_rtx_aurora.png)
*Direct bare-metal `TURING_COMPUTE_A` (`0xC5C0`) execution of the embedded `2,176 B` `ui_aurora_1080p` `sm_75` SASS shader (`18` registers, `0 B` spill) straight into the verified UEFI GOP VRAM region (`@vram+0x0`) in **`76 us`** (**`13,126–13,128 FPS`**, **`108.8 GB/s`**), zero Linux kernel, zero X11/Wayland, zero CUDA runtime.*

### Bare-Metal Rich Markdown Tiled Split: `Qwen4-35B-A3B` (`65.6 tok/s`) + `102 GB` Wikipedia (`1920x1080`, v0.18)
![CranOS v0.18 rich Markdown rendering in tiled AI Chat and 102GB offline Wikipedia on bare metal](docs/screenshots/desktop_v018_markdown_tiled.png)
*Workspace 1 (`1 | 2*` switcher) tiled 50/50 directly on UEFI GOP: `Qwen4-35B-A3B` (`Q2_K`, **`65.6 tok/s`**, **`163.3 GB/s`**, **`TTFT 326 ms`**, `CTX 297`) rendering bold-lead bullet dots and a syntax-tinted `RUST` fenced code card with a clickable **`Open in Code`** button, beside `Kiwix Library` (`46` archives / `723 GiB`, `wikipedia_en_all_maxi_2023-08.zim` highlighted, `Back` history enabled) rendering `Rust (programming language)` (`14.0 ms` Zstd load) with underlined headings and emerald list bullets.*

### Bare-Metal `Code Studio`, Workspace 2 (`Nebula`), Right-Click Menu & Edge Snap (`1920x1080`, v0.18)
![CranOS v0.18 Code Studio snapped left on Workspace 2 with Nebula theme, Terminal, toast, and right-click desktop menu](docs/screenshots/desktop_v018_code_studio.png)
*Workspace 2 (`1* | 2`) with the `Nebula` ambient wallpaper: `Code Studio` (`ED`) snapped to Left Half (`Snapped Code (Left Half)` toast pill top-right) with line-numbered syntax-tinted `x86_64` editing, `/ram/` persistence, and live assembler fault diagnostics, beside `Terminal` executing Ring-3 `W^X` assembly (`RAX=42` in `1,563 ns`) and `CranScript` (`=> 42` in `4 us`), and the floating right-click `DESKTOP (WS 2)` context menu.*

### Bare-Metal Desktop Environment — Tiled Split: `Qwen4-35B-A3B` + `102 GB` Offline Wikipedia (`1920x1080`, v0.17)
![CranOS v0.17 tiled Desktop Environment with Qwen4-35B-A3B AI Chat and 102GB offline Wikipedia on bare metal](docs/screenshots/desktop_v017_tiled.png)
*Native Cranpose 50/50 tiled split directly on the UEFI GOP framebuffer (zero Linux, zero X11/Wayland): `Qwen4-35B-A3B` (`Q2_K`, `24,623 MiB`, `Tools: ON`, `45.8 tok/s` / `113.9 GB/s` at `CTX 2664` under `88 C` thermal load) beside `Kiwix Library` displaying `Rust (programming language)` loaded in **`13.9 ms`** (`86,290` chars, Zstd) from `102.0 GB` `wikipedia_en_all_maxi_2023-08.zim` across 46 offline archives (`723 GiB`).*

### Bare-Metal Desktop Environment — Floating Windows + App Launcher (`1920x1080`, v0.17)
![CranOS v0.17 floating multi-window Desktop Environment with App Launcher, Files, Kiwix StackOverflow search, and Terminal](docs/screenshots/desktop_v017_floating.png)
*Mouse-first floating workspace with the `CranOS` App Launcher popover, `Files & Search` browsing `vol1:/kiwix` on the 4 TB `Samsung SSD 860 EVO` SATA SSD, `Kiwix Library` searching `79.4 GB` `stackoverflow.com_en_all_2023-05.zim` (`15` Xapian Glass hits in `163.6 ms`), `Terminal` executing Ring-3 `W^X` x86_64 assembly (`RAX=42` in `1,372 ns`) and CranScript (`=> 42` in `3 us`), top telemetry panel with live CMOS RTC UTC clock, and floating glass bottom dock.*

### `Qwen4-35B-A3B` Offline 102 GB Wikipedia + 79 GB StackOverflow over SATA AHCI (`1920x1080`, v0.16)
![Qwen4-35B-A3B querying offline 102GB Wikipedia and 79GB StackOverflow Kiwix archives on bare metal](docs/screenshots/qwen4_35b_v016_kiwix_offline.png)
*Zero-Linux, zero-internet `Qwen4-35B-A3B` (`Q2_K`, `Tools: ON`) chaining `zim_search` (`73.2 ms`) and `zim_read` (`15.6 ms`, Zstd) on `102.0 GB` `wikipedia_en_all_maxi_2023-08.zim`, then searching `79.4 GB` `stackoverflow.com_en_all_2023-05.zim` (`65.5M` entries, `11.2 GB` Xapian Glass B-tree, `80.5 ms`) straight off a bare-metal 4 TB SATA SSD.*

### `Qwen4-35B-A3B` Native NVMe Index (`51 us`) + Live TLS 1.3 Web Search (`1920x1080`, v0.15)
![Qwen4-35B-A3B invoking native search_index and live TLS 1.3 GitHub web_search on bare metal](docs/screenshots/qwen4_35b_v015_agent_tools.png)
*Bare-metal `Qwen4-35B-A3B` (`Q2_K`, `Tools: ON`, zero Linux) natively invoking `search_index` over a 392-file NVMe `ext4` repository in **`51 us`** and querying `api.github.com` over pure-Rust Mozilla-verified TLS 1.3 via `web_search`.*

### `Qwen4-35B-A3B` `Q2_K` + GPU `DFlash2` — **`163.0 tok/s`** Exact (`1920x1080`, v0.14)
![Qwen4-35B-A3B Q2_K running at 163.0 tok/s exact with DFlash2 on bare-metal RTX 2070](docs/screenshots/qwen4_35b_q2k_dflash2.png)
*Step-by-step math (`160` tokens, `moe_spec=0` exact): **`163.0 tok/s`**, **`405.2 GB/s`**, `TTFT 439 ms`, `DF2 87%`, quiet fan `F18%` at `84 C` CPU / `84 C` GPU.*

### `Qwen4-35B-A3B` `Q2_K` Rust Refactoring — **`151.3 tok/s`** Exact (`1920x1080`, v0.14)
![Qwen4-35B-A3B Q2_K refactoring Rust code at 151.3 tok/s with 95% DFlash2 acceptance](docs/screenshots/qwen4_35b_q2k_rust_edit.png)
*Real-task Rust struct editing (`160` tokens, `CTX 414`, `40/40` layers cached including `blk.39` `Q5_K`): **`151.3 tok/s`**, **`376.2 GB/s`**, **`DF2=139/146 (95%)`** exact even under hot `89 C` post-CI load.*

### `Qwen4-35B-A3B` `Q2_K` 12K Long-Context Needle Retrieval (`1920x1080`, v0.14)
![Qwen4-35B-A3B Q2_K retrieving exact needle at 12,090 tokens context](docs/screenshots/qwen4_35b_q2k_12k_needle.png)
*`12,090`-token context (`11,995` prompt tokens prefilled in `64.11 s` at `187.1 tok/s`, **`97.7%`** GPU expert cache hit, `64%` all-GPU layers, sparse QSA top-512 indexing) decoding JSON at `64.3 tok/s` (`72.5 tok/s` at `84 C`) with exact `CRAN-7741-OMEGA`, rack `B14`, port `9`.*

### `Qwen4-35B-A3B` `Q4_K_M` Lossless (`dense=Q8_0`) — Rust Code (`1920x1080`, v0.14)
![Qwen4-35B-A3B Q4_K_M exact lossless running on bare-metal RTX 2070](docs/screenshots/qwen4_35b_q4km_exact.png)
*Full `Q4_K_M` (`35,579 MiB`) with `Q8_0` dense weights (`2,569` cached expert slots across `40/40` layers, `moe_spec=0` exact lossless, top-1 `25 == 25` and `271 == 271`): `45.1 tok/s` cold Rust `binary_search` (`47.6 tok/s` peak code, `54.0 tok/s` math).*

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
  - **Direct NVIDIA Turing GPU Compute & UI (`nvgpu*.rs`)**: Boots GSP-RM `570.144` bare metal via VBIOS FWSEC-FRTS/SB and SEC2 `booter_load` / `booter_unload` while preserving UEFI GOP BAR1. Implements 5-level Turing MMU VER2 (48-bit VA, 2 MiB huge + 4 KiB pages), `TURING_CHANNEL_GPFIFO_A` (`0xC46F`), `TURING_DMA_COPY_A` (`0xC5B5`), and `TURING_COMPUTE_A` (`0xC5C0`) `QMDV02_03` execution with `P0` boost and clean WPR2 teardown (`wpr2_hi=0x00000000`) on unload/reboot. Embeds 11 zero-relocation `sm_75` SASS kernels for dense `Q8_0` (`nvgpu_kernels.rs`), **43 zero-relocation `sm_75` SASS kernels** (`238,336` bytes total, `16 KiB` trailing instruction-prefetch guard per kernel, zero `.nv.constant2`, strict `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`) across `nvgpu_qwen4_b_kernels.rs` (16 kernels, `96,896` bytes) and `nvgpu_qwen4_v2_kernels.rs` (27 kernels, `141,440` bytes) including quad-interleaved `ld.global.cs.v4.u32` `mma.sync.aligned.m8n8k16` INT8 Tensor Core GEMM (`Q8_0` 16-row, repacked `Q4_0` 3-tier `8R`/`16R`/`32R` + `B=1` `v4.u32` `dp4a`), fused QSA `wqkv` (`9216` rows), fused DeltaNet `conv+L2`, fused bit-exact `Q8_0` epilogues in `q4_gdn_step_b`, `q4_qsa_attn_f16_hd256_b`, and `q4_dflash2_attn_f16`, fused `q4_swiglu_interleaved_quant`, fused `DFlash2` `wqkv` (`2560` rows w/ zero-copy `512`-row `inject` prefix) + `q4_dflash2_conv` `Q8_0` quant/residual add, opt-in 4-word `RELEASE1` hardware GPU nanosecond timestamp profiling (`GET /gpu/qmd_prof`), 4-slot LRU target + 16-slot `DFlash2` QMD graph caches (`0` extra VRAM), and slot-indirected grouped MoE (`Q2_K`, `.cs`-streaming `Q4_K`/`Q5_K`, `Q6_K`, raw `Q8_0`), plus `nvgpu_ui_kernels.rs` (`ui_aurora_1080p`, `2,176` bytes tucked before `model_vram_mark`). `nvgpu_ui.rs` maps UEFI GOP VRAM `[0 .. 16 MiB)` (verified via 4-pixel readback + 1-corner XOR), pins `fb.shadow` read-only, and dispatches zero-alloc 2D-pitch DMA (`>= 32 KiB` dirty rects when the copy engine is idle) while `fb.rs` provides a non-interleaved AVX2 `vpshufb` + `vmovntdq` Write-Combining blit (`0 MiB` model VRAM overhead). `nvgpu_qwen4_cache.rs` manages the bucketed 40-layer LFU-LRU VRAM slot cache with token-weighted promotion and async Copy Engine transfers directly from the RAM Model Arena. `nvgpu_dflash2.rs` runs the 5-layer GPU `DFlash2` block-diffusion drafter (`Q4_0` `174 MiB` default or `Q8_0` `296 MiB` via `df_q4`) with cached narrow-patched `inject` / `draft` QMD graphs. Gracefully falls back to CPU-only on non-Turing hardware.
  - **Core CPU, SMP & Isolation (`gdt.rs`, `idt.rs`, `mem.rs`, `smp.rs`, `ring0.rs`, `sandbox.rs`)**: 512 GiB identity mapping in 1 GiB huge pages with PAT Write-Combining for GOP, calibrated RDTSC nanosecond clock + CMOS RTC, ACPI MADT parser with AP trampoline (`INIT`/`SIPI`), lock-free atomic spin barriers with `MONITOR`/`MWAIT` C1 idle sleep, fault-trapping Ring-0 JIT arena, and hardware-enforced **Ring-3 `W^X+NX` sandbox** (verified `#PF`/`#GP`/timeout preemption traps on every boot).
  - **Storage, SATA AHCI & Forensics (`nvme.rs`, `ahci.rs`, `block.rs`, `ext4.rs`, `fat32.rs`, `ntfs.rs`, `forensics.rs`)**: Multi-controller PCIe NVMe and SATA AHCI 1.3 (`READ DMA EXT` 48-bit LBA for >2 TiB drives, ATA SMART auditing) behind a unified block index (`block.rs`), `ext4` reader with cached 32-slot LRU extent-tree random access (`OpenFile`, verified on >140 GiB single files and `7.45 TiB` combined storage), Windows NTFS reader, FAT32 ESP reader + backup-first writer, NVMe SMART & error logs (`0x01`), AMD SMCA/MCA crash banks, PCIe ECAM link/AER audit, and ACPI table checksum checks.
  - **Offline Kiwix Library & Xapian Glass (`zim.rs`, `xapian.rs`)**: Pure-Rust OpenZIM `v5.0` / `v6.0` / `v6.1` reader auto-discovering `.zim` archives across mounted `ext4` (NVMe + SATA) and `ntfs` volumes, with `ruzstd` (Zstd `comp=5`), `lzma-rust2` (XZ/LZMA2 `comp=4`), zero-load uncompressed blob slicing, 2-slot LRU cluster cache, `miniz_oxide` raw-deflate single-file Xapian Glass B-tree search (`X/title/xapian` + `X/fulltext/xapian`, 512 KiB LRU block cache), O(log N) title binary search (`X/listing/titleOrdered/v1` + `titlePtrPos`), raw HTML/asset serving (`raw=1`), and a dark HTML offline browser (`GET /zim/browse`).
  - **Networking, TLS 1.3 & Agent API (`net.rs`, `tls.rs`, `web.rs`, `openai.rs`, `kvm.rs`)**: Bare-metal Realtek RTL8168/RTL8411B and Intel e1000 Gigabit Ethernet with sliding-window TCP, outbound `NetTcpStream` with ACK/retransmit and out-of-order reassembly, pure-Rust **TLS 1.3** (`embedded-tls` 0.19 + `rustls-webpki` 0.103 + Mozilla `webpki-roots` 1.0, ECDSA P-256/P-384, Ed25519, RSA PKCS#1/PSS, CMOS RTC UTC validity checks, `RDRAND`+`RDTSC` SHA-256 CSPRNG), HTTP/HTTPS client with HTML-to-Markdown extraction and live `web_search` (`auto`, `wikipedia`, `github`, `ddg`, optional `searxng`), optional Bearer auth (`/EFI/cranos/token`), UDP `:9999` auto-discovery, RFB 3.8 VNC (`:5900`), browser HTTP KVM (`:8080/kvm`, `/screen.bmp`, `/input`), Wireshark `.pcap` capture, and full **OpenAI-compatible `/v1/chat/completions`** (chunked SSE streaming, `tools`/`tool_calls`, `stop` sequences, disconnect cancel, and exact token-ID KV prefix caching).
  - **NVMe RAM Search Index (`search_index.rs`)**: RAM-resident 24-bit ASCII trigram substring index and Okapi BM25 (`k1=1.2, b=0.75`) ranked word index walking read-only `ext4` and Windows `NTFS` partitions with microsecond queries (`index_files`, `search_index`).
  - **Power, Thermal, Input & Audio (`power.rs`, `xhci.rs`, `ps2.rs`, `serial.rs`, `hda.rs`, `cranscript.rs`)**: AMD Zen P-states & SMN `Tctl`, Intel DTS, Clevo `NH5xAx` ACPI EC dual-fan curve with guaranteed auto-duty rollback on reboot/panic, multi-controller USB xHCI with hot-plug HID keyboard/mouse, PS/2 & COM1 input, Intel HDA audio synth, and the CranScript VM.
  - **Desktop Environment, Markdown & Native Tools (`desktop.rs`, `desktop_apps.rs`, `desktop_md.rs`, `ui.rs`, `tools.rs`, `llm_session.rs`)**: Native mouse-first Cranpose Desktop Environment directly on UEFI GOP with 8 windowed applications (`AI Chat`, `Kiwix Library`, `Files & Search`, `Code Studio`, `Web Search`, `Models & GPU`, `System & Triage`, `Terminal`), pure-Rust rich Markdown renderer (`MarkdownView`) with clickable `Run` / `Open in Code` fenced code cards, Z-order focus, titlebar drag-to-move with live edge-snap ghost previews (Left/Right/Quarters/Maximize), double-click maximize, corner resize with visual grips, 2 virtual workspaces with independent floating and master-stack tiled layouts, right-click desktop context menu, 4 wallpaper themes, auto-fading toast notifications, `Kiwix` Back reading history, top telemetry bar, App Launcher and Quick Settings popovers, 8-tile floating glass bottom dock, `GET/POST /desktop` remote window control, adaptive `DFlash2` draft depth (`df_adapt=1` default via `GET/POST /gpu/config?df_adapt=0|1`, two-level hysteresis over a 20-token window: `< 20%` pauses 12 steps and resumes at `k=4`, `20–34%` uses `k=4`, `35–44%` deadband, `>= 45%` uses `k=7`; `df_adapt=0` keeps fixed `k=7` with `< 25%` over 28-token 16-step cooldown), and 27 built-in tools (`zim_list`, `zim_search`, `zim_read`, `web_search`, `web_fetch`, `index_files`, `search_index`, `triage`, `esp_rescue`, `nvme_smart`, `hw_diag`, `grep_files`, `net_diag`, `exec_sandbox`, and more) supporting `Qwen4-35B-A3B` XML, `Inkling-2`, and XML tool protocols.
- **`crates/cranos-llm`** (`#![no_std]` + `alloc`): Zero-copy GGUF v2/v3 parser (including `I64`/`U64` arrays), byte-level BPE tokenizer (`Qwen4`, `Qwen3` ChatML, `Inkling-2`, and XML tool formats with incremental delta encoding), dense transformer (`Qwen3`/`Qwen2`/`Llama-3`), **`qwen4exp`** (40 trunk layers, Hyper-Connections, PLE `Q5_0` n-gram + gated dilated causal conv1d, Gated DeltaNet with modulo head mapping and sigmoid gate, QSA attention with IMRoPE and pooled sparse indexer, 256-expert top-8 MoE with L1D-tiled disjoint cache-line batched CPU evaluation), **`dflash2`** (low-rank predecessor/successor selector walk and GGUF parser), looped MoE **`inkling2_loop`** (`LoopCD`, lossless draftless `RouteCrack 2.0`), and AVX2 + FMA + F16C + AVX-VNNI kernels for `IQ4_NL`, `MXFP4`, `IQ4_XS`, `Q8_0`, `Q4_K`, `Q6_K`, `Q5_K`, `Q5_0`, `Q4_0`, `BF16`, `F16`, and `F32`.

## Prerequisites and Build

CranOS builds against upstream `Cranpose` `main` using its `framebuffer`, `embedded-default-font`, and `host-timers` features.

```bash
# Build dist/cranos.efi (embeds cranos-kernel inside cranos-boot)
bash scripts/build.sh

# Boot in QEMU + OVMF + KVM with a GGUF model
CRANOS_QEMU_RAM=8192 CRANOS_QEMU_CPUS=6 \
  bash scripts/run-qemu.sh /path/to/Qwen3-4B-Q4_K_M.gguf

# Verify ext4 NVMe BlockIo boot and model loading in QEMU + OVMF + KVM
python3 scripts/test_ext4_boot.py

# Run reproducible bare-metal Qwen4-35B-A3B v0.14 benchmarks (real tasks + long context)
python3 scripts/bench_qwen4_v014.py --ip 192.168.50.28 --ctx 16384 --only q2q4

# Optional: regenerate and CUDA-verify sm_75 SASS kernels on a Turing Linux host
python3 scripts/compile_nv_kernels.py
python3 scripts/compile_nv_qwen4_b_kernels.py
python3 scripts/compile_nv_qwen4_v2_kernels.py
python3 scripts/compile_nv_ui_kernels.py
```

## Bootable USB Flash Drive

```bash
# Create a GPT + FAT32 UEFI USB image containing /EFI/BOOT/BOOTX64.EFI and /model.gguf
python3 scripts/make_usb_image.py dist/cranos.efi dist/cranos-usb.img /path/to/Qwen3-4B-Q4_K_M.gguf

# Write to a USB flash drive (replace /dev/sdX with the removable disk)
sudo dd if=dist/cranos-usb.img of=/dev/sdX bs=4M status=progress conv=fsync
```

## Independent UEFI Entry on Arch UKI Hosts

`scripts/install-samarch-uefi.sh` installs `cranos.efi` into `/boot/efi/EFI/cranos/cranos.efi`, stages a GGUF model in `/cranos/`, and registers an independent `efibootmgr` entry while leaving the primary `BootOrder` entry and `/boot/efi/EFI/Linux/` untouched. To enable bare-metal RTX 2070 (`TU106M`) compute, stage the 5 NVIDIA GSP-RM `570.144` firmware blobs under `/cranos/nvfw/*.bin` (and optionally `dflash2-Qwen4-35B-A3B-Q8_0.gguf` under `/cranos/` for GPU block-diffusion speculative decoding).

```bash
sudo bash scripts/install-samarch-uefi.sh dist/cranos.efi /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

## Remote Rescue API, CLI & MCP

CranOS exposes HTTP on `:8080` and VNC on `:5900` (protect with an optional Bearer token file at `/EFI/cranos/token`). Zero-dependency Python clients live in `scripts/`:

- **CLI (`scripts/cranos_ctl.py`)**: `discover`, `health`, `triage`, `logs`, `boot`, `models`, `load`, `unload`, `bundle`, `pcap`, `screen`, `bench`, `ntfs-ls`, `esp-ls`, `esp-read`, `esp-write`, `pull`, `image`, `tool`, `script`, `sandbox`, and `reboot`.
- **MCP server (`scripts/cranos_mcp.py`)**: Stdio MCP server configured with `CRANOS_HOST`, `CRANOS_PORT` (default `8080`), and optional `CRANOS_TOKEN`.
- **Key HTTP routes**: `GET /health`, `GET/POST /desktop`, `GET /kvm`, `GET /screen.bmp`, `GET /triage`, `GET /bundle.json`, `GET /capture.pcap`, `GET /models`, `POST /models/load`, `POST /models/unload`, `GET /gpu/probe`, `POST /gpu/init`, `GET/POST /gpu/config`, `GET /gpu/qmd_prof`, `POST /gpu/bench`, `POST /gpu/ui_bench`, `POST /gpu/unload`, `POST /sandbox`, `POST /tool`, `GET /search/web`, `GET /search/fetch`, `GET/POST /search/config`, `POST /search/index`, `GET /search/files`, `GET /search/status`, `GET /zim/list`, `GET /zim/search`, `GET /zim/read`, `GET /zim/browse`, `GET /v1/models`, `POST /v1/chat/completions` (SSE `stream: true`, `tools`/`tool_calls`, KV prefix cache), `POST /reboot`.

## Optional Keyboard Shortcuts

Every application, GPU toggle, power profile, layout mode, and clean reboot action is reachable directly by mouse via the top panel, App Launcher, Quick Settings popover, and bottom dock. Optional shortcuts remain active for keyboard-only and serial rescue sessions:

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
