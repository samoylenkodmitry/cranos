# Clean-Room Evaluation of Paravirtual Guest Acceleration & Cache Patterns

This document records the clean-room architecture evaluation requested in Issue `#2` for three patterns commonly associated with minimal Linux micro-VM hosts (such as `pithings/unkernel`), while maintaining strict **MIT vs. GPL-2.0 clean-room separation**.

> **Clean-room boundary:** Zero GPL-2.0 source code, headers, build scripts, or protocol tables are copied into CranOS. Every Rust module and guest C shim described here is authored from scratch in CranOS from public specifications (Khronos Vulkan 1.0 Loader/ICD interface, Linux `AF_VSOCK` / `9p2000.L` / `overlayfs` mount contracts, and CranOS's own `cranos-runtime::vulkan` Venus wire protocol).

---

## 1. Thin Paravirtual Guest Vulkan 1.0 ICD over `AF_VSOCK` (Coexisting with `Qwen4`)

### Problem
When a Linux guest uses full PCIe passthrough (`gpu-service.img` + VirtIO-GPU Venus), the guest holds exclusive ownership of the physical NVIDIA GPU until it parks, preventing bare-metal `Qwen4` LLM inference from executing simultaneously on the same card.

### Adopted Architecture (`PVVK` v1)
- **Host router (`crates/cranos-runtime/src/pv_vulkan_vsock.rs`, `#![forbid(unsafe_code)]`, `#![no_std]`)**:
  - Frames guest Vulkan 1.0 binary streams inside a `24`-byte little-endian `PVVK` v1 envelope (`magic = "PVVK"`, `version = 1`, `flags`, `seq_id`, `session_id`, `payload_len`) over `AF_VSOCK` (`VMADDR_CID_HOST = 2`, port `0x564B` / `22091`).
  - Reuses `cranos-runtime::vulkan::VenusSession` and `execute_venus_session_into` directly against CranOS's native bare-metal GPU engine (`vulkan_host.rs`) instead of duplicating Vulkan object tracking.
  - Enforces a strict `PvVkSharingBudget`: cumulative guest VRAM is capped at half of `vram_arbiter`'s scanout-scaled UI VRAM slice (never touching `Qwen4`'s model weights or remainder KV-cache), batch size is capped at `128` commands/frame, replies carry `PVVK_FLAG_SHARING_YIELD` when `llm_active == true`, and abrupt session disconnect reclaims `100%` of handles and VRAM via `teardown_venus_session`.
- **Guest Vulkan 1.0 ICD shim (`scripts/cranos_pv_vk_icd.c` + `scripts/cranos_pv_vk_icd.json`)**:
  - Zero-dependency MIT C shim exporting Khronos ICD loader entry points (`vk_icdNegotiateLoaderICDInterfaceVersion` v5 and `vk_icdGetInstanceProcAddr`) and encoding bit-exact `PVVK` v1 + `VenusCommand` frames over `AF_VSOCK`.
  - Includes a standalone `--host-test` UNIX `socketpair` loopback self-test verifying loader negotiation, frame framing, `PVVK_FLAG_SHARING_YIELD` propagation, and multi-command batches.
- **When to use each GPU path**:
  - **Exclusive high-throughput 3D / VR (`gpu-service` Venus)**: full Steam/DXVK/WebGPU workloads requiring Mesa Zink/Virgl/NVENC.
  - **Shared concurrent guest + `Qwen4` (`PVVK` over `vsock`)**: lightweight guest Vulkan 1.0 rendering/compute while bare-metal `Qwen4` remains hot on the same RTX 2070 without rebooting or unloading weights.

---

## 2. `overlayfs` + `9p` Builder Cache Disks Paired with Post-Init VM Snapshot Restore

### Evaluation vs. Existing CranOS Stack
- CranOS already mounts per-app Linux homes using `overlayfs` over read-only FUSE layers (`scripts/linux_app/launch.sh` + `vfs_ro.c`) and persists post-init memory/CPU state in `CRANSNP1` snapshots (`crates/cranos-runtime/src/vm_snapshot.rs`).
- For disposable or cached builder guests that attach a persistent host-backed `9p2000.L` cache disk as `overlayfs` `upperdir`/`workdir` across **post-init VM snapshot restores**, a critical coherency hazard exists: Linux dentry/inode caches captured inside a pre-warmed snapshot become stale once a later run mutates the persistent `9p` upperdir.

### Adopted Contract (`Overlay9pCacheConfig` / `plan_overlay9p_snapshot_restore`)
- Validates `9p` mount tag (`1..=32` safe ASCII chars), bounded `msize` (`64 KiB..=4 MiB`), and traversal-free distinct guest paths (`lower_dir`, `cache_mount_dir`, `merged_dir`).
- On `post_init_snapshot_restore == true`, requires:
  1. `cache=none` on the `9p2000.L` mount (`trans=virtio,version=9p2000.L,msize=...,cache=none`),
  2. Post-restore overlay remount (`must_remount_after_restore = true`),
  3. Explicit guest dentry/inode cache drop (`must_drop_guest_dentry_cache = true`), and
  4. Monotonic `effective_cache_generation` bump whenever `host_cache_generation != snapshot_epoch`.

---

## 3. Minimal Shared-Memory Guest Present Transport (Matching `scripts/cranos_wl_bridge.c`)

### Evaluation vs. Existing CranOS Stack
- `scripts/cranos_wl_bridge.c` already eliminates libc/libwayland dependencies inside minimal Linux guests by speaking raw Wayland wire framing over `SCM_RIGHTS` `memfd` and handing ARGB8888 surfaces directly to CranOS via `HC_WINDOW_PRESENT_GVA`.
- To generalize that minimal zero-copy surface transport across non-Wayland or paravirtual Vulkan/compute guests without extra copies or heap churn, `crates/cranos-runtime/src/pv_vulkan_vsock.rs` provides `ShmPresentRing`:
  - Bounded power-of-two (`4..=16`) SPSC descriptor ring (`CRSH` v1) carrying `{frame_seq, shm_offset, width, height, stride_bytes, format_fourcc, flags}`.
  - Overflow-checked geometry validation (`1..=8192`, 4-byte aligned stride `>= width * 4`, `shm_offset + stride * height <= shm_bytes`), explicit backpressure accounting (`dropped_full`), and zero heap allocation during steady-state enqueue/dequeue.

---

## Verification Gates
- **Host unit & integration tests**: `crates/cranos-runtime/tests/pv_vulkan_vsock.rs` (frame codec, malformed/oversized/unknown-session rejections, cooperative `Qwen4` VRAM quota isolation, abrupt session reclaim, `ShmPresentRing` wraparound & backpressure, `Overlay9pRestorePlan` stale-epoch invalidation & path-traversal rejection).
- **C ICD loopback test**: `scripts/cranos_pv_vk_icd.c --host-test` (compiled with `-Wall -Wextra -Werror`).
- **Live KVM boot gate**: `scripts/test_pv_vulkan_vsock_boot.py` in `.github/scripts/kvm-boot-tests.sh` (`boot (workers)`) exercising `GET /vulkan/pv_vsock/status` and `POST /vulkan/pv_vsock/selftest` inside the booted CranOS kernel plus running the C ICD `--host-test`.
