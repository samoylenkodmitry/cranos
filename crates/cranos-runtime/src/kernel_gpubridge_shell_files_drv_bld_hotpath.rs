#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers and stack-inline scratch buffers shared by
//! CranOS's bare-metal `gpu_bridge`, `shell_ui`, `files_ui`, `driver_host`, and `build_service`
//! kernel modules.

use alloc::string::String;
use alloc::vec::Vec;

use crate::builder::NativeLayout;
use crate::openai_sse::push_u64_dec;

// ============================================================================
// Domain 1: GPU Bridge 90-120 Hz VR Eye Frames, Card Waits & Prefix-Safe JSON (`gpu_bridge.rs`)
// ============================================================================

/// Resolves the encoded stereo eye frame dimensions `(width, height)` from a completed NVENC
/// frame or the attached VR peer's eye size, returning `None` when an IDR refresh is needed.
#[inline]
pub const fn gpu_bridge_resolve_vr_eye_dims(
    frame_w: u32,
    frame_h: u32,
    attached_eye_size: Option<[u32; 2]>,
) -> Option<(u32, u32)> {
    if frame_w > 0 && frame_h > 0 {
        return Some((frame_w, frame_h));
    }
    match attached_eye_size {
        Some([ew, eh]) if ew > 0 && eh > 0 => Some((ew.saturating_mul(2), eh)),
        _ => None,
    }
}

/// Returns `true` when either Annex-B NAL inspection or the NVENC picture type (`3` = IDR)
/// identifies a VR keyframe.
#[inline]
pub const fn gpu_bridge_is_vr_keyframe(annex_b_keyframe: bool, picture_type: u32) -> bool {
    annex_b_keyframe || picture_type == 3
}

/// Returns `true` when the GPU-service micro-VM is alive, not stopping, and idle with zero refs.
#[inline]
pub const fn gpu_bridge_resident_idle(
    service_vm_alive: bool,
    stopping: bool,
    refcount: usize,
) -> bool {
    service_vm_alive && !stopping && refcount == 0
}

/// Computes elapsed seconds since a parked card entered the kept pool without underflow.
#[inline]
pub const fn gpu_bridge_parked_age_secs(now_ns: u64, since_ns: u64) -> u64 {
    now_ns.saturating_sub(since_ns) / 1_000_000_000
}

/// Computes an overflow-safe nanosecond deadline from `now_ns` and `timeout_ms`.
#[inline]
pub const fn gpu_bridge_wait_deadline_ns(now_ns: u64, timeout_ms: u64) -> u64 {
    now_ns.saturating_add(timeout_ms.saturating_mul(1_000_000))
}

/// Returns `true` when a cooperative card wait loop should pump live cursor/serial/audio.
#[inline]
pub const fn gpu_bridge_should_pump_wait(now_ns: u64, last_pump_ns: u64, interval_ns: u64) -> bool {
    now_ns.saturating_sub(last_pump_ns) >= interval_ns
}

/// Summary fields describing GPU-bridge activity for prefix-safe embedded JSON serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBridgeStatusSummaryView {
    /// Whether the GPU-service micro-VM is currently resident and idle.
    pub resident_idle: bool,
    /// Number of active GPU-bridge client references.
    pub refcount: u32,
    /// Number of host NVENC pinned spans.
    pub host_nvenc_pins: usize,
    /// Total completed host NVENC frames.
    pub host_nvenc_frames: u64,
    /// Pending service TX bytes across bridge and local queue.
    pub tx_bytes: usize,
    /// Total display copies across active clients.
    pub display_copies: u64,
}

#[inline]
fn push_bool_str(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

/// Appends comma-separated GPU-bridge summary JSON fields directly onto `out` **without clearing
/// `out`**, preserving any enclosing JSON object prefix cleanly.
pub fn append_gpu_bridge_summary_fields_into(out: &mut String, view: &GpuBridgeStatusSummaryView) {
    out.push_str("\"resident_idle\":");
    push_bool_str(out, view.resident_idle);
    out.push_str(",\"refcount\":");
    push_u64_dec(out, u64::from(view.refcount));
    out.push_str(",\"host_nvenc_pins\":");
    push_u64_dec(out, view.host_nvenc_pins as u64);
    out.push_str(",\"host_nvenc_frames\":");
    push_u64_dec(out, view.host_nvenc_frames);
    out.push_str(",\"tx_bytes\":");
    push_u64_dec(out, view.tx_bytes as u64);
    out.push_str(",\"display_copies\":");
    push_u64_dec(out, view.display_copies);
}

// ============================================================================
// Domain 2: 60 Hz Shell UI Inline Menu Paths, Dup Bitset & Controls (`shell_ui.rs`)
// ============================================================================

/// Stack-inline menu traversal index path holding up to 8 nested submenu levels with zero heap
/// allocations, spilling transparently to a `Vec` only beyond depth 8.
pub struct ShellMenuPathBuf {
    inline: [usize; 8],
    inline_len: usize,
    spill: Vec<usize>,
}

impl Default for ShellMenuPathBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl ShellMenuPathBuf {
    /// Creates an empty stack-resident menu path buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0usize; 8],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears all indices without releasing any spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Pushes one menu entry index onto the active traversal path.
    #[inline]
    pub fn push(&mut self, idx: usize) {
        if !self.spill.is_empty() {
            self.spill.push(idx);
        } else if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = idx;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 4);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(idx);
        }
    }

    /// Pops the innermost menu entry index if present.
    #[inline]
    pub fn pop(&mut self) -> Option<usize> {
        if !self.spill.is_empty() {
            let popped = self.spill.pop();
            if self.spill.len() <= self.inline.len() {
                let n = self.spill.len();
                self.inline[..n].copy_from_slice(&self.spill);
                self.inline_len = n;
                self.spill.clear();
            }
            popped
        } else if self.inline_len > 0 {
            self.inline_len -= 1;
            Some(self.inline[self.inline_len])
        } else {
            None
        }
    }

    /// Returns the active path depth.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when the path is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows the current index path as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    /// Snapshots the current index path into an owned `Vec<usize>` for an invocable leaf item.
    #[inline]
    pub fn to_vec_snapshot(&self) -> Vec<usize> {
        self.as_slice().to_vec()
    }
}

/// Compact stack-inline bitset tracking duplicate program names for up to 64 programs in a
/// single `u64` (zero heap allocations), spilling transparently to `Vec<u64>` above 64.
pub struct ShellDupBitset {
    inline: u64,
    spill: Vec<u64>,
    len: usize,
}

impl ShellDupBitset {
    /// Creates an all-false duplicate bitset sized for `len` entries with zero heap allocations
    /// whenever `len <= 64`.
    #[inline]
    pub fn new(len: usize) -> Self {
        let spill = if len > 64 {
            let words = len.div_ceil(64);
            alloc::vec![0u64; words]
        } else {
            Vec::new()
        };
        Self {
            inline: 0,
            spill,
            len,
        }
    }

    /// Clears all bits while keeping the current logical length and allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.inline = 0;
        self.spill.fill(0);
    }

    /// Returns the logical item capacity of this bitset.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sets or clears the duplicate flag at `idx`, ignoring out-of-bounds indices fail-closed.
    #[inline]
    pub fn set(&mut self, idx: usize, dup: bool) {
        if idx >= self.len {
            return;
        }
        let bit = 1u64 << (idx & 63);
        if self.spill.is_empty() {
            if dup {
                self.inline |= bit;
            } else {
                self.inline &= !bit;
            }
        } else {
            let word = idx >> 6;
            if let Some(slot) = self.spill.get_mut(word) {
                if dup {
                    *slot |= bit;
                } else {
                    *slot &= !bit;
                }
            }
        }
    }

    /// Returns `true` when `idx` is in bounds and marked as duplicate.
    #[inline]
    pub fn is_set(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        let bit = 1u64 << (idx & 63);
        if self.spill.is_empty() {
            (self.inline & bit) != 0
        } else {
            self.spill
                .get(idx >> 6)
                .is_some_and(|word| (*word & bit) != 0)
        }
    }
}

/// Computes the clamped Control Center popover height in logical points.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shell_control_center_height(
    base_h: f32,
    has_battery: bool,
    battery_h: f32,
    has_brightness: bool,
    brightness_h: f32,
    screen_h: f32,
    top_bar_h: f32,
    gap: f32,
) -> f32 {
    let raw = base_h
        + if has_battery { battery_h } else { 0.0 }
        + if has_brightness { brightness_h } else { 0.0 };
    let max_h = (screen_h - top_bar_h - 2.0 * gap).max(0.0);
    if !raw.is_finite() || !max_h.is_finite() {
        return 0.0;
    }
    raw.max(0.0).min(max_h)
}

/// Maps a power profile label case-insensitively to its Control Center segment index
/// (`0` = Auto, `1` = Quiet, `2` = Turbo, `usize::MAX` = unknown).
#[inline]
pub fn shell_power_profile_index(label: &str) -> usize {
    if label.eq_ignore_ascii_case("Auto") {
        0
    } else if label.eq_ignore_ascii_case("Quiet") {
        1
    } else if label.eq_ignore_ascii_case("Turbo") {
        2
    } else {
        usize::MAX
    }
}

/// Computes the number of wallpaper rows to render per incremental step.
#[inline]
pub const fn shell_wallpaper_step_rows(step_pixels: usize, width: u32) -> usize {
    let w = if width == 0 { 1 } else { width as usize };
    let rows = step_pixels / w;
    if rows == 0 { 1 } else { rows }
}

// ============================================================================
// Domain 3: 60 Hz Files UI Stack Row Buffer & Helpers (`files_ui.rs`)
// ============================================================================

/// Stack-inline buffer holding up to 64 borrowed visible file-name slices with zero heap
/// allocations, spilling transparently to a `Vec` only for folders with more than 64 visible rows.
pub struct FilesRowRefBuf<'a> {
    inline: [&'a str; 64],
    inline_len: usize,
    spill: Vec<&'a str>,
}

impl<'a> Default for FilesRowRefBuf<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> FilesRowRefBuf<'a> {
    /// Creates an empty stack-resident file row reference buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [""; 64],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored slices without releasing spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Appends one borrowed row name without allocating while `len <= 64`.
    #[inline]
    pub fn push(&mut self, name: &'a str) {
        if !self.spill.is_empty() {
            self.spill.push(name);
        } else if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = name;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 32);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(name);
        }
    }

    /// Returns the number of stored row names.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows all stored row names as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[&'a str] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }
}

/// Returns `true` when two clicks target the same path within `window_ns`.
#[inline]
pub fn files_ui_is_double_click(
    last_path: &str,
    path: &str,
    last_ns: u64,
    now_ns: u64,
    window_ns: u64,
) -> bool {
    last_path == path && now_ns.saturating_sub(last_ns) < window_ns
}

/// Computes the overflow-safe sidebar volume reservation capacity (`inside sum + sticks + 1`).
#[inline]
pub const fn files_ui_total_volume_slots(inside: [usize; 4], stick_count: usize) -> usize {
    inside[0]
        .saturating_add(inside[1])
        .saturating_add(inside[2])
        .saturating_add(inside[3])
        .saturating_add(stick_count)
        .saturating_add(1)
}

/// Returns `"Unfinished copy"` for partial copy artifacts or `category` otherwise.
#[inline]
pub const fn files_ui_item_kind_name(unfinished: bool, category: &'static str) -> &'static str {
    if unfinished {
        "Unfinished copy"
    } else {
        category
    }
}

/// Returns the parent breadcrumb index (`crumb_count - 2`) when a parent folder exists.
#[inline]
pub const fn files_ui_parent_crumb_index(crumb_count: usize) -> Option<usize> {
    crumb_count.checked_sub(2)
}

// ============================================================================
// Domain 4: Mediated Driver Host USB Syscall Buffers & Validation (`driver_host.rs`)
// ============================================================================

/// Stack-inline 512-byte I/O scratch buffer (matching USB 2.0 High-Speed max packet size) with
/// zero heap allocations for transfers `<= 512` B and transparent heap spill for larger payloads.
pub struct DriverIoScratchBuf {
    inline: [u8; 512],
    spill: Vec<u8>,
}

impl Default for DriverIoScratchBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl DriverIoScratchBuf {
    /// Creates a zero-initialized stack-resident 512-byte driver I/O scratch buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u8; 512],
            spill: Vec::new(),
        }
    }

    /// Returns a mutable zeroed slice of length `len`, allocating zero heap bytes for `len <= 512`.
    #[inline]
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if len <= self.inline.len() {
            &mut self.inline[..len]
        } else {
            self.spill.resize(len, 0);
            &mut self.spill[..len]
        }
    }
}

/// Validates a `DRV_OP_USB_CONTROL` total request byte length (`hdr_len..=hdr_len + max_len`).
#[inline]
pub fn driver_usb_validate_control_req(arg1: u64, hdr_len: usize, max_len: usize) -> Option<usize> {
    let req_len = usize::try_from(arg1).ok()?;
    let upper = hdr_len.checked_add(max_len)?;
    if (hdr_len..=upper).contains(&req_len) {
        Some(req_len)
    } else {
        None
    }
}

/// Validates a `DRV_OP_USB_BULK_OUT` request length and returns the payload length (`0..=max_len`).
#[inline]
pub fn driver_usb_validate_bulk_out_req(
    arg1: u64,
    hdr_len: usize,
    max_len: usize,
) -> Option<usize> {
    let req_len = usize::try_from(arg1).ok()?;
    let upper = hdr_len.checked_add(max_len)?;
    if (hdr_len..=upper).contains(&req_len) {
        Some(req_len - hdr_len)
    } else {
        None
    }
}

/// Validates a `DRV_OP_USB_BULK_IN` request length and returns the non-zero payload length
/// (`1..=max_len`).
#[inline]
pub fn driver_usb_validate_bulk_in_req(arg1: u64, hdr_len: usize, max_len: usize) -> Option<usize> {
    let req_len = usize::try_from(arg1).ok()?;
    let upper = hdr_len.checked_add(max_len)?;
    if req_len > hdr_len && req_len <= upper {
        Some(req_len - hdr_len)
    } else {
        None
    }
}

/// Clamps a Ring-3 USB syscall timeout in milliseconds, replacing `0` with `default_ms`.
#[inline]
pub const fn driver_usb_clamp_timeout_ms(raw_ms: u32, default_ms: u32, max_ms: u32) -> u64 {
    let eff = if raw_ms == 0 { default_ms } else { raw_ms };
    let clamped = if eff > max_ms { max_ms } else { eff };
    clamped as u64
}

/// Evaluates whether a one-shot Ring-3 driver boot probe passed all safety, leak, and IOMMU
/// teardown invariants.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn driver_boot_probe_passed(
    exit_code: i32,
    has_fault: bool,
    active_grants_after: usize,
    leaked_bytes: usize,
    iommu_evt_count: u32,
    iommu_quarantined: bool,
    iommu_had_domain: bool,
    iommu_ram_reusable: bool,
) -> bool {
    exit_code == 0
        && !has_fault
        && active_grants_after == 0
        && leaked_bytes == 0
        && iommu_evt_count == 0
        && !iommu_quarantined
        && (!iommu_had_domain || iommu_ram_reusable)
}

/// Estimates a single-allocation `String` capacity for `driver_host::status_json()`.
#[inline]
pub const fn driver_status_json_capacity(
    services_json_len: usize,
    sim_count: usize,
    hid_count: usize,
    usb_count: usize,
    installed_count: usize,
    boot_restored_count: usize,
) -> usize {
    1024usize
        .saturating_add(services_json_len)
        .saturating_add(sim_count.saturating_mul(96))
        .saturating_add(hid_count.saturating_mul(96))
        .saturating_add(usb_count.saturating_mul(256))
        .saturating_add(installed_count.saturating_mul(256))
        .saturating_add(boot_restored_count.saturating_mul(192))
}

/// Returns `true` when an installed `UsbInterface` driver manifest matches a discovered UVC camera.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn driver_camera_matches_usb_interface(
    cam_vid: u16,
    cam_pid: u16,
    vs_iface: u8,
    vc_iface: u8,
    drv_vid: u16,
    drv_pid: u16,
    drv_iface: u8,
) -> bool {
    cam_vid == drv_vid && cam_pid == drv_pid && (vs_iface == drv_iface || vc_iface == drv_iface)
}

// ============================================================================
// Domain 5: Track-F Native Build Service Planning & Zero-Alloc Stubs (`build_service.rs`)
// ============================================================================

/// Selects the entry-point source file for a native workspace build according to `layout`.
pub fn build_select_native_entry_path<'a>(
    layout: NativeLayout,
    files: &[(&'a str, &[u8])],
) -> Result<&'a str, &'static str> {
    match layout {
        NativeLayout::Sandbox => files
            .iter()
            .find(|(p, _)| *p == "app.rs")
            .map(|(p, _)| *p)
            .ok_or("native sandbox build requires app.rs in workspace"),
        NativeLayout::Kernel => [
            "src/main.rs",
            "src/kernel.rs",
            "main.rs",
            "kernel.rs",
            "src/app.rs",
            "app.rs",
        ]
        .into_iter()
        .find(|cand| files.iter().any(|(p, _)| p == cand))
        .ok_or(
            "native kernel build requires src/main.rs, src/kernel.rs, main.rs, kernel.rs, src/app.rs, or app.rs in workspace",
        ),
        NativeLayout::Standalone => ["src/main.rs", "src/app.rs", "main.rs", "app.rs"]
            .into_iter()
            .find(|cand| files.iter().any(|(p, _)| p == cand))
            .ok_or("native build requires src/main.rs, src/app.rs, main.rs, or app.rs in workspace"),
    }
}

/// Memory, stack, and wall-time resource plan for one native `rustc` + `ld` build run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildResourcePlan {
    /// Workspace writable byte quota for large builds (`0` when default limit stands).
    pub ws_limit_bytes: usize,
    /// Memory cap for each `rustc` invocation.
    pub rustc_memory_limit: usize,
    /// Stack size for each `rustc` invocation.
    pub rustc_stack_len: usize,
    /// Wall-time budget in nanoseconds for each `rustc` invocation.
    pub rustc_time_budget_ns: u64,
    /// Memory cap for the native linker (`cranos-ld`) invocation.
    pub ld_memory_limit: usize,
    /// Wall-time budget in nanoseconds for the native linker invocation.
    pub ld_time_budget_ns: u64,
}

#[inline]
const fn clamp_usize(val: usize, lo: usize, hi: usize) -> usize {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

/// Plans bounded workspace, compiler, and linker budgets from available free heap bytes.
#[inline]
pub const fn build_plan_native_resources(
    large_build: bool,
    free_heap: usize,
    std_stack: usize,
    max_stack: usize,
) -> BuildResourcePlan {
    if large_build {
        BuildResourcePlan {
            ws_limit_bytes: clamp_usize(free_heap / 3, 384 << 20, 3072 << 20),
            rustc_memory_limit: clamp_usize(
                free_heap.saturating_sub(512 << 20),
                768 << 20,
                6144 << 20,
            ),
            rustc_stack_len: max_stack,
            rustc_time_budget_ns: 1_800_000_000_000,
            ld_memory_limit: clamp_usize(
                free_heap.saturating_sub(512 << 20),
                512 << 20,
                4096 << 20,
            ),
            ld_time_budget_ns: 300_000_000_000,
        }
    } else {
        BuildResourcePlan {
            ws_limit_bytes: 0,
            rustc_memory_limit: 768 << 20,
            rustc_stack_len: std_stack,
            rustc_time_budget_ns: 120_000_000_000,
            ld_memory_limit: 512 << 20,
            ld_time_budget_ns: 60_000_000_000,
        }
    }
}

/// Strips `"out/"` from a flat linker output path, rejecting empty or nested subpaths.
#[inline]
pub fn build_validate_out_rel_path(path: &str) -> Option<&str> {
    let rel = path.strip_prefix("out/")?;
    if rel.is_empty() || rel.contains('/') {
        None
    } else {
        Some(rel)
    }
}

/// Returns `true` when `rel` matches `expected_name` and `data` starts with the `\x7fELF` magic.
#[inline]
pub fn build_is_expected_elf_output(rel: &str, expected_name: &str, data: &[u8]) -> bool {
    rel == expected_name && data.starts_with(b"\x7fELF")
}

/// Builds the exact 25-byte `x86_64` Ring-3 `SYS_WRITE` library probe stub directly on the stack.
#[inline]
pub const fn build_probe_lib_text_stub(msg_len: u32) -> [u8; 25] {
    let len = msg_len.to_le_bytes();
    [
        0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, SYS_WRITE (2)
        0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, FD_STDOUT (1)
        0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00, // lea rsi, [rip + disp32]
        0xBA, len[0], len[1], len[2], len[3], // mov edx, msg_len
        0xCD, 0x81, 0xC3, // int 0x81; ret
    ]
}

/// Builds the exact 48-byte `x86_64` Ring-3 `_start` binary probe stub directly on the stack.
#[inline]
pub const fn build_probe_bin_text_stub(suffix_len: u32) -> [u8; 48] {
    let len = suffix_len.to_le_bytes();
    [
        0x48, 0x83, 0xEC, 0x08, // sub rsp, 8
        0xE8, 0x00, 0x00, 0x00, 0x00, // call cranos_pipe_emit
        0x48, 0x83, 0xC4, 0x08, // add rsp, 8
        0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, SYS_WRITE (2)
        0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, FD_STDOUT (1)
        0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00, // lea rsi, [rip + disp32]
        0xBA, len[0], len[1], len[2], len[3], // mov edx, suffix_len
        0xCD, 0x81, // int 0x81
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, SYS_EXIT (1)
        0x31, 0xFF, // xor edi, edi
        0xCD, 0x81, 0x0F, 0x0B, // int 0x81; ud2
    ]
}
