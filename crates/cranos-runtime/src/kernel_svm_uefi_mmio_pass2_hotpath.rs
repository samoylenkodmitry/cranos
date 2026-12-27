#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation second-pass hot-path helpers for `svm`, `svm_uefi`,
//! `svm_mmio`, and `vr_bench`:
//! - fixed stack ASCII buffers (`StackAsciiBuf`) for NVMe `"disk:{idx}"`, `"app:{app_key}"`,
//!   guest RAM `"none"`/`"{mib}MiB"` tags, UEFI NVMe namespace backing IDs, and GPU-service
//!   kernel command lines without heap allocations,
//! - single-buffer command-line & container script/env builders eliminating chained `format!`,
//!   `Vec<String>::collect()`, and intermediate `.join()` allocations,
//! - zero-`fmt` error, VM-exit, MMIO-fault, Hyper-V stop-error, and container disk lookup formatters,
//! - streaming SVM hardware probe JSON writers (`window`, `virtio`, `long_mode`, `pci`, `venus`),
//! - bounded byte-buffer pooling helpers for UEFI asynchronous NVMe read pieces.

use alloc::string::String;
use alloc::vec::Vec;

use crate::kernel_svm_smp_uefi_hotpath::{
    push_hex_byte_lower, push_hex_prefixed_u64, push_hex_prefixed_u64_18, push_i64_dec,
    push_u64_dec, write_ascii_json_escaped_bytes_into, write_rust_debug_utf8_lossy_tail_into,
};

/// Stack-allocated UTF-8/ASCII buffer avoiding small transient heap `String` allocations.
#[derive(Clone, Copy)]
pub struct StackAsciiBuf<const CAP: usize> {
    buf: [u8; CAP],
    len: usize,
}

impl<const CAP: usize> Default for StackAsciiBuf<CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> StackAsciiBuf<CAP> {
    /// Creates an empty stack ASCII buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; CAP],
            len: 0,
        }
    }

    /// Returns the written bytes as a borrowed `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    /// Returns the written bytes as a borrowed byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Appends UTF-8/ASCII text if it fits within `CAP`; returns `false` without mutating on overflow.
    #[inline]
    pub fn push_str(&mut self, s: &str) -> bool {
        let src = s.as_bytes();
        let Some(end) = self.len.checked_add(src.len()) else {
            return false;
        };
        if end > CAP {
            return false;
        }
        self.buf[self.len..end].copy_from_slice(src);
        self.len = end;
        true
    }

    /// Appends `n` in unsigned base-10 ASCII if it fits within `CAP`.
    #[inline]
    pub fn push_u64_dec(&mut self, mut n: u64) -> bool {
        let mut tmp = [0u8; 20];
        let mut pos = tmp.len();
        loop {
            pos -= 1;
            tmp[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let digits = &tmp[pos..];
        let Some(end) = self.len.checked_add(digits.len()) else {
            return false;
        };
        if end > CAP {
            return false;
        }
        self.buf[self.len..end].copy_from_slice(digits);
        self.len = end;
        true
    }
}

#[inline]
fn push_usize_dec(out: &mut String, n: usize) {
    push_u64_dec(out, n as u64);
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

// ============================================================================
// 1. Stack String / Path / Key Builders (Zero Heap Allocation on Normal Sizes)
// ============================================================================

/// Formats `"disk:{idx}"` on the stack with zero heap allocation for `UefiDiskSet::open`.
#[inline]
pub fn format_disk_idx_stack(idx: usize) -> StackAsciiBuf<32> {
    let mut s = StackAsciiBuf::<32>::new();
    let _ = s.push_str("disk:");
    let _ = s.push_u64_dec(idx as u64);
    s
}

/// Formats `bytes.map_or("none", |b| "{b>>20}MiB")` on the stack for `[guest-ram]` logs.
#[inline]
pub fn format_mib_opt_stack(bytes: Option<usize>) -> StackAsciiBuf<32> {
    let mut s = StackAsciiBuf::<32>::new();
    match bytes {
        None => {
            let _ = s.push_str("none");
        }
        Some(b) => {
            let _ = s.push_u64_dec((b >> 20) as u64);
            let _ = s.push_str("MiB");
        }
    }
    s
}

/// Passes `"app:{app_key}"` as a borrowed `&str` using stack storage when `app_key.len() <= 156`.
#[inline]
pub fn with_app_snap_key<R>(app_key: &str, f: impl FnOnce(&str) -> R) -> R {
    let mut stack = StackAsciiBuf::<160>::new();
    if stack.push_str("app:") && stack.push_str(app_key) {
        return f(stack.as_str());
    }
    let mut heap = String::with_capacity(4 + app_key.len());
    heap.push_str("app:");
    heap.push_str(app_key);
    f(&heap)
}

/// Allocates and returns `"/{vol}{rel}"` in a single exact-capacity `String`.
#[inline]
pub fn format_vol_rel_path(vol: &str, rel: &str) -> String {
    let mut out = String::with_capacity(1 + vol.len() + rel.len());
    out.push('/');
    out.push_str(vol);
    out.push_str(rel);
    out
}

/// Appends `"/{vol}{rel}"` directly into `out`.
#[inline]
pub fn write_vol_rel_path_into(out: &mut String, vol: &str, rel: &str) {
    out.reserve(1 + vol.len() + rel.len());
    out.push('/');
    out.push_str(vol);
    out.push_str(rel);
}

/// Formats `"{fs} read {path}: {err}"` in a single exact-sized `String`.
#[inline]
pub fn format_fs_read_err(fs: &str, path: &str, err: &str) -> String {
    let mut out = String::with_capacity(fs.len() + path.len() + err.len() + 8);
    out.push_str(fs);
    out.push_str(" read ");
    out.push_str(path);
    out.push_str(": ");
    out.push_str(err);
    out
}

/// Writes `hw_identity` (`"nvme:{serial}:{model}:ns{nsid}:{total_sectors}"`) cleanly into `out`.
#[inline]
pub fn write_uefi_raw_hw_identity_into(
    out: &mut String,
    serial_trimmed: &str,
    model_trimmed: &str,
    nsid: u32,
    total_sectors: u64,
) {
    out.reserve(serial_trimmed.len() + model_trimmed.len() + 36);
    out.push_str("nvme:");
    out.push_str(serial_trimmed);
    out.push(':');
    out.push_str(model_trimmed);
    out.push_str(":ns");
    push_u64_dec(out, u64::from(nsid));
    out.push(':');
    push_u64_dec(out, total_sectors);
}

/// Invokes `f` with `"cranos:uefi:{prefix}{tail}"` backing-ID bytes using a 512-byte stack buffer
/// with heap fallback only when exceeding 512 bytes.
#[inline]
pub fn with_uefi_namespace_backing_id<R>(
    prefix: &str,
    tail: &str,
    f: impl FnOnce(&[u8]) -> R,
) -> R {
    let mut stack = StackAsciiBuf::<512>::new();
    if stack.push_str("cranos:uefi:") && stack.push_str(prefix) && stack.push_str(tail) {
        return f(stack.as_bytes());
    }
    let mut heap = String::with_capacity(12 + prefix.len() + tail.len());
    heap.push_str("cranos:uefi:");
    heap.push_str(prefix);
    heap.push_str(tail);
    f(heap.as_bytes())
}

// ============================================================================
// 2. Zero-Alloc Linux Kernel Command-Line & App Launch Script Builders (`svm.rs`)
// ============================================================================

/// Passes the formatted GPU-service kernel command-line bytes using a 1 KiB stack buffer
/// (zero heap allocations when total command line fits within 1024 bytes).
#[inline]
pub fn with_gpu_service_cmdline_bytes<R>(
    base_cmdline: &str,
    x2apic_phys: bool,
    tsc_khz: u64,
    f: impl FnOnce(&[u8]) -> R,
) -> R {
    let mut stack = StackAsciiBuf::<1024>::new();
    let ok = stack.push_str(base_cmdline)
        && (!x2apic_phys || stack.push_str(" x2apic_phys"))
        && stack.push_str(" tsc_early_khz=")
        && stack.push_u64_dec(tsc_khz);
    if ok {
        return f(stack.as_bytes());
    }
    let mut heap = String::with_capacity(base_cmdline.len() + 48);
    heap.push_str(base_cmdline);
    if x2apic_phys {
        heap.push_str(" x2apic_phys");
    }
    heap.push_str(" tsc_early_khz=");
    push_u64_dec(&mut heap, tsc_khz);
    f(heap.as_bytes())
}

/// Builds the base Linux workspace kernel command line in a single pre-sized allocation.
pub fn build_linux_workspace_cmdline(
    base_cmd: &str,
    x2apic_phys: bool,
    lpj_if_missing: u64,
    tsc_khz: u64,
) -> String {
    let has_lpj = base_cmd.contains("lpj=");
    let mut out = String::with_capacity(base_cmd.len() + 64);
    out.push_str(base_cmd);
    if x2apic_phys {
        out.push_str(" x2apic_phys");
    }
    if !has_lpj {
        out.push_str(" lpj=");
        push_u64_dec(&mut out, lpj_if_missing);
    }
    out.push_str(" tsc_early_khz=");
    push_u64_dec(&mut out, tsc_khz);
    out
}

/// Appends the storage-service Linux kernel command line including all partition `virtio_mmio.device`
/// flags into a single pre-sized buffer without per-slot allocations.
pub fn write_storage_service_cmdline_into(
    out: &mut String,
    tsc_khz: u64,
    mmio_bases: impl IntoIterator<Item = u64>,
) {
    let iter = mmio_bases.into_iter();
    let (hint, _) = iter.size_hint();
    out.reserve(320 + hint.saturating_mul(36));
    out.push_str(
        "console=ttyS0,115200 quiet loglevel=3 nokaslr acpi=off noapic pci=off \
         io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 \
         printk.devkmsg=on rdinit=/init x2apic_phys tsc_early_khz=",
    );
    push_u64_dec(out, tsc_khz);
    out.push_str(" virtio_mmio.device=4K@0xd0007000:3 virtio_mmio.device=4K@0xd0005000:3");
    for base in iter {
        out.push_str(" virtio_mmio.device=4K@");
        push_hex_prefixed_u64(out, base);
        out.push_str(":3");
    }
}

/// Appends the snapshot-capture kernel command line directly into `out`.
#[inline]
pub fn write_snapshot_capture_cmdline_into(out: &mut String, calibrated_lpj: u64, tsc_khz: u64) {
    out.reserve(192);
    out.push_str(
        "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic \
         nolapic pci=off io_delay=none reboot=t lpj=",
    );
    push_u64_dec(out, calibrated_lpj);
    out.push_str(" tsc=reliable no_timer_check panic=-1 rdinit=/init tsc_early_khz=");
    push_u64_dec(out, tsc_khz);
}

/// Reusable caller-owned output buffers for [`build_guest_launch_scripts_into`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestLaunchScriptBuffers {
    /// Final guest launch script buffer.
    pub base: String,
    /// Optional live-snapshot script buffer (populated when `has_live` is `true`).
    pub live: String,
    /// Optional snapshot-capture command buffer (populated when `has_capture` is `true`).
    pub capture: String,
}

impl GuestLaunchScriptBuffers {
    /// Creates empty launch script buffers without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            base: String::new(),
            live: String::new(),
            capture: String::new(),
        }
    }

    /// Creates pre-sized launch script buffers reserving `cap` bytes for each output script.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            base: String::with_capacity(cap),
            live: String::with_capacity(cap),
            capture: String::with_capacity(cap),
        }
    }
}

/// Writes `(final_script, live_snap_script, capture_command)` for guest application launches
/// directly into `out` with zero steady-state heap allocations.
///
/// Returns `(has_live_snap_script, has_capture_command)`.
pub fn build_guest_launch_scripts_into<'a, I>(
    raw_script: &str,
    common_fork: bool,
    needs_live_snap: bool,
    ctl_apps: Option<I>,
    is_group: bool,
    out: &mut GuestLaunchScriptBuffers,
) -> (bool, bool)
where
    I: IntoIterator<Item = &'a str>,
{
    out.base.clear();
    out.live.clear();
    out.capture.clear();
    if common_fork {
        out.base.reserve(25 + raw_script.len());
        out.base.push_str("export CRANOS_LINUX_FORK=1\n");
        out.base.push_str(raw_script);
    } else {
        out.base.reserve(raw_script.len());
        out.base.push_str(raw_script);
    }

    if needs_live_snap {
        out.live.reserve(128 + out.base.len());
        out.live.push_str("export CRANOS_KEEP_ALIVE=1\n");
        if let Some(apps) = ctl_apps {
            let mut wrote_any = false;
            for app in apps {
                if !wrote_any {
                    out.live.push_str("export CRANOS_CTL_APPS='");
                    wrote_any = true;
                } else {
                    out.live.push(',');
                }
                out.live.push_str(app);
            }
            if wrote_any {
                out.live.push_str("'\n");
            }
        }
        out.live.push_str(&out.base);

        out.capture.reserve(25 + out.live.len());
        out.capture.push_str("export CRANOS_LIVE_SNAP=1\n");
        out.capture.push_str(&out.live);
        (true, true)
    } else if is_group {
        out.capture.reserve(25 + out.base.len());
        out.capture.push_str("export CRANOS_LIVE_SNAP=1\n");
        out.capture.push_str(&out.base);
        (false, true)
    } else {
        (false, false)
    }
}

/// Builds `(final_script, live_snap_script, capture_command)` for guest application launches
/// without temporary `Vec<String>` collects, `.join()`, or chained formatting allocations.
pub fn build_guest_launch_scripts<'a, I>(
    raw_script: &str,
    common_fork: bool,
    needs_live_snap: bool,
    ctl_apps: Option<I>,
    is_group: bool,
) -> (String, Option<String>, Option<String>)
where
    I: IntoIterator<Item = &'a str>,
{
    let mut bufs = GuestLaunchScriptBuffers::new();
    let (has_live, has_capture) = build_guest_launch_scripts_into(
        raw_script,
        common_fork,
        needs_live_snap,
        ctl_apps,
        is_group,
        &mut bufs,
    );
    (
        bufs.base,
        has_live.then_some(bufs.live),
        has_capture.then_some(bufs.capture),
    )
}

// ============================================================================
// 3. Streaming SVM Diagnostics, Errors & Hardware Probe JSON Writers (`svm.rs`)
// ============================================================================

/// Formats `require_svm_caps` unsupported-vendor error into a single `String`.
#[inline]
pub fn format_svm_unsupported_vendor_err(vendor: &str) -> String {
    format_joined_3("AMD SVM not supported on CPU vendor '", vendor, "'")
}

/// Formats `require_svm_caps` NPT/NASID capability error into a single `String`.
#[inline]
pub fn format_svm_missing_caps_err(npt: bool, nasid: u32) -> String {
    let mut out = String::with_capacity(64);
    out.push_str("AMD SVM requires NPT and NASID >= 2 (npt=");
    push_bool(&mut out, npt);
    out.push_str(", nasid=");
    push_u64_dec(&mut out, u64::from(nasid));
    out.push(')');
    out
}

/// Formats the `VMSAVE/VMLOAD` TLS corruption diagnostic error into a single `String`.
#[inline]
pub fn format_svm_tls_corrupt_err(
    host_fs_before: u64,
    host_fs_after: u64,
    tls_sentinel: u64,
    tls_after: u64,
) -> String {
    let mut out = String::with_capacity(144);
    out.push_str("SVM VMSAVE/VMLOAD corrupted host TLS: fs ");
    push_hex_prefixed_u64(&mut out, host_fs_before);
    out.push_str("->");
    push_hex_prefixed_u64(&mut out, host_fs_after);
    out.push_str(", sentinel ");
    push_hex_prefixed_u64(&mut out, tls_sentinel);
    out.push_str("->");
    push_hex_prefixed_u64(&mut out, tls_after);
    out
}

/// Formats `workspace_files` failure reason in place, reusing `err`'s existing buffer capacity.
pub fn format_workspace_decode_err(
    mut err: String,
    arena_after: usize,
    trimmed_serial: &str,
) -> String {
    if err.contains('\n') || trimmed_serial.is_empty() {
        err.reserve(40);
        err.push_str(" arena_bytes_after=");
        push_usize_dec(&mut err, arena_after);
    } else {
        err.reserve(trimmed_serial.len() + 54);
        err.push_str(" arena_bytes_after=");
        push_usize_dec(&mut err, arena_after);
        err.push_str("\nserial_tail:\n");
        err.push_str(trimmed_serial);
    }
    err
}

/// Formats `run_candidate_kernel_guest` failure string cleanly without `format!`.
#[inline]
pub fn format_candidate_failure_reason(
    reason: &str,
    timed_out: bool,
    elapsed_ms: u64,
    exit_code: u64,
    guest_rax: u64,
    guest_rip: u64,
) -> String {
    let mut out = String::with_capacity(reason.len() + 96);
    out.push_str(reason);
    if timed_out {
        out.push_str(" (timed out after ");
        push_u64_dec(&mut out, elapsed_ms);
        out.push_str(" ms)");
    } else {
        out.push_str(" (exit=");
        push_hex_prefixed_u64(&mut out, exit_code);
        out.push_str(" rax=");
        push_hex_prefixed_u64(&mut out, guest_rax);
        out.push_str(" rip=");
        push_hex_prefixed_u64(&mut out, guest_rip);
        out.push(')');
    }
    out
}

/// Formats snapshot-capture missing snapshot error directly without intermediate `String` tail copy.
#[inline]
pub fn format_snapshot_missing_err(name: &str, exit_code: u64, serial_out: &[u8]) -> String {
    let mut out = String::with_capacity(96 + name.len() + serial_out.len().min(1024));
    out.push_str("guest exited without capturing snapshot '");
    out.push_str(name);
    out.push_str("' (exit=");
    push_hex_prefixed_u64(&mut out, exit_code);
    out.push_str(", serial=");
    write_rust_debug_utf8_lossy_tail_into(&mut out, serial_out, 1024);
    out.push(')');
    out
}

/// Borrowed view for `svm::run_window_probe` JSON serialization.
#[derive(Clone, Copy)]
pub struct WindowProbeJsonView<'a> {
    /// Whether all probe assertions passed.
    pub ok: bool,
    /// Presented window width.
    pub window_w: u32,
    /// Presented window height.
    pub window_h: u32,
    /// Count of accepted window presents.
    pub window_presents: u32,
    /// Count of rejected window presents.
    pub window_rejected: u32,
    /// Return code in guest `R8`.
    pub present_rc: u64,
    /// Polled input event in guest `R9`.
    pub polled_event: u64,
    /// Whether out-of-bounds call in `R10` returned `u64::MAX`.
    pub oob_rejected: bool,
    /// VirtIO magic register read in `R11`.
    pub virtio_magic: u64,
    /// VirtIO vendor register read in `R12`.
    pub virtio_vendor: u64,
    /// VirtIO device status bits.
    pub virtio_status: u32,
    /// Total MMIO exits.
    pub mmio_exits: u32,
    /// Top-left RGBA sample.
    pub corner: &'a [u8],
    /// Center RGBA sample.
    pub center: &'a [u8],
    /// FNV-1a 64-bit hash over window RGBA pixels.
    pub hash: u64,
    /// Arena bytes remaining after probe cleanup.
    pub arena_bytes_after: usize,
}

#[inline]
fn push_rgba4_array(out: &mut String, px: &[u8]) {
    let a = *px.first().unwrap_or(&0);
    let b = *px.get(1).unwrap_or(&0);
    let c = *px.get(2).unwrap_or(&0);
    let d = *px.get(3).unwrap_or(&0);
    out.push('[');
    push_u64_dec(out, u64::from(a));
    out.push(',');
    push_u64_dec(out, u64::from(b));
    out.push(',');
    push_u64_dec(out, u64::from(c));
    out.push(',');
    push_u64_dec(out, u64::from(d));
    out.push(']');
}

/// Streams `svm::run_window_probe` JSON reply directly into `out`.
pub fn write_window_probe_json_into(out: &mut String, v: &WindowProbeJsonView<'_>) {
    out.reserve(320);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"size\":\"");
    push_u64_dec(out, u64::from(v.window_w));
    out.push('x');
    push_u64_dec(out, u64::from(v.window_h));
    out.push_str("\",\"window_presents\":");
    push_u64_dec(out, u64::from(v.window_presents));
    out.push_str(",\"window_rejected\":");
    push_u64_dec(out, u64::from(v.window_rejected));
    out.push_str(",\"present_rc\":");
    push_u64_dec(out, v.present_rc);
    out.push_str(",\"polled_event\":\"");
    push_hex_prefixed_u64(out, v.polled_event);
    out.push_str("\",\"oob_rejected\":");
    push_bool(out, v.oob_rejected);
    out.push_str(",\"virtio_magic\":\"");
    push_hex_prefixed_u64(out, v.virtio_magic);
    out.push_str("\",\"virtio_vendor\":\"");
    push_hex_prefixed_u64(out, v.virtio_vendor);
    out.push_str("\",\"virtio_status\":");
    push_u64_dec(out, u64::from(v.virtio_status));
    out.push_str(",\"mmio_exits\":");
    push_u64_dec(out, u64::from(v.mmio_exits));
    out.push_str(",\"corner\":");
    push_rgba4_array(out, v.corner);
    out.push_str(",\"center\":");
    push_rgba4_array(out, v.center);
    out.push_str(",\"fnv1a64\":\"");
    push_hex_prefixed_u64_18(out, v.hash);
    out.push_str("\",\"arena_bytes_after\":");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str("}\n");
}

/// Borrowed view for `svm::run_virtio_probe` JSON serialization.
#[derive(Clone, Copy)]
pub struct VirtioProbeJsonView<'a> {
    /// Whether all assertions passed.
    pub ok: bool,
    /// Captured `virtio-console` TX bytes.
    pub console_tx: &'a [u8],
    /// Received `virtio-console` RX bytes.
    pub console_rx: &'a [u8],
    /// Read sector signature bytes from `virtio-blk`.
    pub blk_sig: &'a [u8],
    /// RX used ring index.
    pub rx_used: u16,
    /// TX used ring index.
    pub tx_used: u16,
    /// Block used ring index.
    pub blk_used: u16,
    /// Block read request status byte.
    pub blk_status_in: u8,
    /// Block write request status byte.
    pub blk_status_out: u8,
    /// Block device ID read by guest.
    pub blk_dev_id: u64,
    /// Block sector count read by guest.
    pub blk_sectors: u64,
    /// Total reads served.
    pub blk_reads: u32,
    /// Total read-only writes rejected.
    pub blk_writes_rejected: u32,
    /// Console IRQ pending bit before ack.
    pub con_irq: u64,
    /// Block IRQ pending bit before ack.
    pub blk_irq_before: u64,
    /// Block IRQ pending bit after ack.
    pub blk_irq_after: u64,
    /// MMIO exits observed.
    pub mmio_exits: u32,
    /// Queue notifies observed.
    pub notifies: u32,
    /// Arena bytes remaining after cleanup.
    pub arena_bytes_after: usize,
}

/// Streams `svm::run_virtio_probe` JSON reply directly into `out`.
pub fn write_virtio_probe_json_into(out: &mut String, v: &VirtioProbeJsonView<'_>) {
    out.reserve(384);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"console_tx\":\"");
    write_ascii_json_escaped_bytes_into(out, v.console_tx, 64);
    out.push_str("\",\"console_rx\":\"");
    write_ascii_json_escaped_bytes_into(out, v.console_rx, 64);
    out.push_str("\",\"blk_sig\":\"");
    write_ascii_json_escaped_bytes_into(out, v.blk_sig, 64);
    out.push_str("\",\"rx_used\":");
    push_u64_dec(out, u64::from(v.rx_used));
    out.push_str(",\"tx_used\":");
    push_u64_dec(out, u64::from(v.tx_used));
    out.push_str(",\"blk_used\":");
    push_u64_dec(out, u64::from(v.blk_used));
    out.push_str(",\"blk_status_in\":");
    push_u64_dec(out, u64::from(v.blk_status_in));
    out.push_str(",\"blk_status_out\":");
    push_u64_dec(out, u64::from(v.blk_status_out));
    out.push_str(",\"blk_dev_id\":");
    push_u64_dec(out, v.blk_dev_id);
    out.push_str(",\"blk_sectors\":");
    push_u64_dec(out, v.blk_sectors);
    out.push_str(",\"blk_reads\":");
    push_u64_dec(out, u64::from(v.blk_reads));
    out.push_str(",\"blk_writes_rejected\":");
    push_u64_dec(out, u64::from(v.blk_writes_rejected));
    out.push_str(",\"con_irq\":");
    push_u64_dec(out, v.con_irq);
    out.push_str(",\"blk_irq_before\":");
    push_u64_dec(out, v.blk_irq_before);
    out.push_str(",\"blk_irq_after\":");
    push_u64_dec(out, v.blk_irq_after);
    out.push_str(",\"mmio_exits\":");
    push_u64_dec(out, u64::from(v.mmio_exits));
    out.push_str(",\"notifies\":");
    push_u64_dec(out, u64::from(v.notifies));
    out.push_str(",\"arena_bytes_after\":");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str("}\n");
}

/// Borrowed view for `svm::run_long_mode_probe` JSON serialization.
#[derive(Clone, Copy)]
pub struct LongModeProbeJsonView<'a> {
    /// Whether all probe assertions passed.
    pub ok: bool,
    /// Guest exit code.
    pub exit_code: u64,
    /// Guest `RAX`.
    pub guest_rax: u64,
    /// Guest `RIP`.
    pub guest_rip: u64,
    /// Total VMEXIT count.
    pub total_exits: u32,
    /// I/O exit count.
    pub io_exits: u32,
    /// Captured UTF-8 COM1 serial output.
    pub serial: &'a str,
    /// Shared-page RGBA pixel.
    pub shared_px: [u8; 4],
    /// Arena MiB held during run.
    pub arena_mib_during: usize,
    /// Arena bytes remaining after cleanup.
    pub arena_bytes_after: usize,
}

/// Streams `svm::run_long_mode_probe` JSON reply directly into `out` without intermediate `.replace()` allocations.
pub fn write_long_mode_probe_json_into(out: &mut String, v: &LongModeProbeJsonView<'_>) {
    out.reserve(256 + v.serial.len());
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"mode\":\"long_64\",\"exit_code\":\"");
    push_hex_prefixed_u64(out, v.exit_code);
    out.push_str("\",\"guest_rax\":\"");
    push_hex_prefixed_u64(out, v.guest_rax);
    out.push_str("\",\"guest_rip\":\"");
    push_hex_prefixed_u64(out, v.guest_rip);
    out.push_str("\",\"total_exits\":");
    push_u64_dec(out, u64::from(v.total_exits));
    out.push_str(",\"io_exits\":");
    push_u64_dec(out, u64::from(v.io_exits));
    out.push_str(",\"serial\":\"");
    let serial_bytes = v.serial.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < serial_bytes.len() {
        let rep = match serial_bytes[i] {
            b'\n' => Some("\\n"),
            b'"' => Some("'"),
            _ => None,
        };
        if let Some(esc) = rep {
            if start < i {
                out.push_str(&v.serial[start..i]);
            }
            out.push_str(esc);
            start = i + 1;
        }
        i += 1;
    }
    if start < serial_bytes.len() {
        out.push_str(&v.serial[start..]);
    }
    out.push_str("\",\"shared_px\":");
    push_rgba4_array(out, &v.shared_px);
    out.push_str(",\"arena_mib_during\":");
    push_usize_dec(out, v.arena_mib_during);
    out.push_str(",\"arena_bytes_after\":");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str("}\n");
}

/// View for `svm::run_pci_passthrough_probe` JSON serialization.
#[derive(Clone, Copy)]
pub struct PciProbeJsonView {
    /// Whether all probe assertions passed.
    pub ok: bool,
    /// Host bridge PCI ID (`R8`).
    pub host_bridge: u64,
    /// GPU PCI ID via I/O config (`R9`).
    pub gpu_id_io: u64,
    /// Virtual ECAM MSR (`R10`).
    pub ecam_msr: u64,
    /// GPU PCI ID via ECAM (`R11`).
    pub gpu_id_ecam: u64,
    /// Native BAR0 signature (`R12`).
    pub bar0_sig: u64,
    /// Trapped MSI-X initial word.
    pub msix_initial: u32,
    /// Shared non-MSI-X register word.
    pub shared_reg: u32,
    /// Relocated BAR0 signature word.
    pub relocated_sig: u32,
    /// Host backing MSI-X sentinel untouched by guest.
    pub host_msix_sentinel: u32,
    /// Delivered MSI-X vector 0.
    pub msix_vector0: u8,
    /// Total NPT sync count.
    pub npt_syncs: u32,
    /// Total trapped MSI-X accesses.
    pub msix_traps: u32,
    /// Whether NPT page reclamation check passed.
    pub npt_reclaim_ok: bool,
    /// Peak NPT page count.
    pub npt_pages_peak: usize,
    /// NPT page count after teardown.
    pub npt_pages_after_teardown: usize,
    /// Whether IRQ slot reconfiguration check passed.
    pub irq_reconfig_ok: bool,
    /// Arena bytes remaining after cleanup.
    pub arena_bytes_after: usize,
}

/// Streams `svm::run_pci_passthrough_probe` JSON reply directly into `out`.
pub fn write_pci_passthrough_probe_json_into(out: &mut String, v: &PciProbeJsonView) {
    out.reserve(384);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"host_bridge\":\"");
    push_hex_prefixed_u64(out, v.host_bridge);
    out.push_str("\",\"gpu_id_io\":\"");
    push_hex_prefixed_u64(out, v.gpu_id_io);
    out.push_str("\",\"ecam_msr\":\"");
    push_hex_prefixed_u64(out, v.ecam_msr);
    out.push_str("\",\"gpu_id_ecam\":\"");
    push_hex_prefixed_u64(out, v.gpu_id_ecam);
    out.push_str("\",\"bar0_sig\":\"");
    push_hex_prefixed_u64(out, v.bar0_sig);
    out.push_str("\",\"msix_initial\":\"");
    push_hex_prefixed_u64(out, u64::from(v.msix_initial));
    out.push_str("\",\"shared_reg\":\"");
    push_hex_prefixed_u64(out, u64::from(v.shared_reg));
    out.push_str("\",\"relocated_sig\":\"");
    push_hex_prefixed_u64(out, u64::from(v.relocated_sig));
    out.push_str("\",\"host_msix_sentinel\":\"");
    push_hex_prefixed_u64(out, u64::from(v.host_msix_sentinel));
    out.push_str("\",\"msix_vector0\":");
    push_u64_dec(out, u64::from(v.msix_vector0));
    out.push_str(",\"npt_syncs\":");
    push_u64_dec(out, u64::from(v.npt_syncs));
    out.push_str(",\"msix_traps\":");
    push_u64_dec(out, u64::from(v.msix_traps));
    out.push_str(",\"npt_reclaim_ok\":");
    push_bool(out, v.npt_reclaim_ok);
    out.push_str(",\"npt_pages_peak\":");
    push_usize_dec(out, v.npt_pages_peak);
    out.push_str(",\"npt_pages_after_teardown\":");
    push_usize_dec(out, v.npt_pages_after_teardown);
    out.push_str(",\"irq_reconfig_ok\":");
    push_bool(out, v.irq_reconfig_ok);
    out.push_str(",\"arena_bytes_after\":");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str("}\n");
}

/// View for `svm::run_venus_probe` JSON serialization.
#[derive(Clone, Copy)]
pub struct VenusProbeJsonView {
    /// Whether all probe assertions passed.
    pub ok: bool,
    /// VirtIO device ID.
    pub dev_id: u32,
    /// Negotiated feature bits.
    pub features: u32,
    /// SHM window base GPA.
    pub shm_base: u64,
    /// SHM window byte length.
    pub shm_len: u64,
    /// Absent SHM sentinel return value.
    pub shm_absent: u32,
    /// Number of Venus capsets.
    pub capsets: u32,
    /// Required blob alignment.
    pub blob_align: u32,
    /// Completed used ring index.
    pub used_idx: u16,
    /// Magic read by guest via direct NPT SHM.
    pub guest_read_shm: u64,
    /// Magic written by guest and read back on host.
    pub host_read_back: u64,
    /// Confirmed page revocation count.
    pub revocations_confirmed: u32,
    /// Remaining active mapped spans.
    pub active_spans_after: usize,
    /// Remaining pending unmap spans.
    pub pending_unmaps_after: usize,
    /// Arena bytes remaining after cleanup.
    pub arena_bytes_after: usize,
}

/// Streams `svm::run_venus_probe` JSON reply directly into `out`.
pub fn write_venus_probe_json_into(out: &mut String, v: &VenusProbeJsonView) {
    out.reserve(320);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"dev_id\":");
    push_u64_dec(out, u64::from(v.dev_id));
    out.push_str(",\"features\":\"");
    push_hex_prefixed_u64(out, u64::from(v.features));
    out.push_str("\",\"shm_base\":\"");
    push_hex_prefixed_u64(out, v.shm_base);
    out.push_str("\",\"shm_len\":\"");
    push_hex_prefixed_u64(out, v.shm_len);
    out.push_str("\",\"shm_absent\":\"");
    push_hex_prefixed_u64(out, u64::from(v.shm_absent));
    out.push_str("\",\"capsets\":");
    push_u64_dec(out, u64::from(v.capsets));
    out.push_str(",\"blob_align\":");
    push_u64_dec(out, u64::from(v.blob_align));
    out.push_str(",\"used_idx\":");
    push_u64_dec(out, u64::from(v.used_idx));
    out.push_str(",\"guest_read_shm\":\"");
    push_hex_prefixed_u64(out, v.guest_read_shm);
    out.push_str("\",\"host_read_back\":\"");
    push_hex_prefixed_u64(out, v.host_read_back);
    out.push_str("\",\"revocations_confirmed\":");
    push_u64_dec(out, u64::from(v.revocations_confirmed));
    out.push_str(",\"active_spans_after\":");
    push_usize_dec(out, v.active_spans_after);
    out.push_str(",\"pending_unmaps_after\":");
    push_usize_dec(out, v.pending_unmaps_after);
    out.push_str(",\"arena_bytes_after\":");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str("}\n");
}

// ============================================================================
// 4. UEFI Hypervisor Fault/Exit Formatters & NVMe Read Buffer Pool (`svm_uefi.rs`)
// ============================================================================

/// Formats the 5-word Hyper-V crash stop-error array (`"0x... 0x... 0x... 0x... 0x..."`) into `out`
/// with zero intermediate `Vec<String>` or per-part `format!` allocations.
pub fn write_uefi_stop_error_into(out: &mut String, parts: [u64; 5]) {
    out.clear();
    out.reserve(96);
    for (idx, part) in parts.into_iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        push_hex_prefixed_u64(out, part);
    }
}

/// Writes UEFI #DF / SHUTDOWN diagnostic error into `out` reusing its heap capacity.
pub fn write_uefi_guest_fault_err_into(
    out: &mut String,
    exit_code: u64,
    rip: u64,
    cs_base: u64,
    cr0: u64,
    efer: u64,
) {
    out.clear();
    out.reserve(112);
    out.push_str("guest fault exit=");
    push_hex_prefixed_u64(out, exit_code);
    out.push_str(" RIP=");
    push_hex_prefixed_u64(out, rip);
    out.push_str(" CS.base=");
    push_hex_prefixed_u64(out, cs_base);
    out.push_str(" CR0=");
    push_hex_prefixed_u64(out, cr0);
    out.push_str(" EFER=");
    push_hex_prefixed_u64(out, efer);
}

/// Writes warm-reset limit exhaustion error into `out` reusing its heap capacity.
pub fn write_uefi_warm_reset_limit_err_into(out: &mut String, limit: u32, source: &str) {
    out.clear();
    out.reserve(72 + source.len());
    out.push_str("Windows guest exceeded warm reset limit (");
    push_u64_dec(out, u64::from(limit));
    out.push_str(" resets; last=");
    out.push_str(source);
    out.push(')');
}

/// Writes out-of-guest-memory fault error into `out` reusing its heap capacity.
pub fn write_uefi_guest_mem_err_into(out: &mut String, gpa: u64, why: &str) {
    out.clear();
    out.reserve(48 + why.len());
    out.push_str("no memory for the guest at ");
    push_hex_prefixed_u64(out, gpa);
    out.push_str(": ");
    out.push_str(why);
}

/// Writes instruction-fetch NPF fault error into `out` reusing its heap capacity.
pub fn write_uefi_npf_exec_err_into(
    out: &mut String,
    rip: u64,
    cs_base: u64,
    gpa: u64,
    exit_info1: u64,
) {
    out.clear();
    out.reserve(96);
    out.push_str("NPF exec fault at RIP=");
    push_hex_prefixed_u64(out, rip);
    out.push_str(" CS.base=");
    push_hex_prefixed_u64(out, cs_base);
    out.push_str(" GPA=");
    push_hex_prefixed_u64(out, gpa);
    out.push_str(" info1=");
    push_hex_prefixed_u64(out, exit_info1);
}

/// Writes instruction-fetch error on MMIO trap into `out` reusing its heap capacity.
pub fn write_uefi_npf_fetch_err_into(
    out: &mut String,
    rip: u64,
    cs_base: u64,
    gpa: u64,
    exit_info1: u64,
) {
    out.clear();
    out.reserve(96);
    out.push_str("NPF insn fetch failed at RIP=");
    push_hex_prefixed_u64(out, rip);
    out.push_str(" CS=");
    push_hex_prefixed_u64(out, cs_base);
    out.push_str(" GPA=");
    push_hex_prefixed_u64(out, gpa);
    out.push_str(" info1=");
    push_hex_prefixed_u64(out, exit_info1);
}

/// Writes unsupported MMIO instruction diagnostic into `out` reusing its heap capacity.
pub fn write_uefi_mmio_insn_err_into(
    out: &mut String,
    code_head: [u8; 4],
    rip: u64,
    gpa: u64,
    long_mode: bool,
    cs_default_32: bool,
) {
    out.clear();
    out.reserve(112);
    out.push_str("unsupported MMIO insn ");
    push_hex_byte_lower(out, code_head[0]);
    out.push(' ');
    push_hex_byte_lower(out, code_head[1]);
    out.push(' ');
    push_hex_byte_lower(out, code_head[2]);
    out.push(' ');
    push_hex_byte_lower(out, code_head[3]);
    out.push_str(" at RIP=");
    push_hex_prefixed_u64(out, rip);
    out.push_str(" GPA=");
    push_hex_prefixed_u64(out, gpa);
    out.push_str(" (LM=");
    push_bool(out, long_mode);
    out.push_str(", D32=");
    push_bool(out, cs_default_32);
    out.push(')');
}

/// Writes unexpected SVM exit diagnostic into `out` reusing its heap capacity.
pub fn write_uefi_unexpected_vmexit_err_into(
    out: &mut String,
    exit_code: u64,
    info1: u64,
    info2: u64,
    rip: u64,
) {
    out.clear();
    out.reserve(96);
    out.push_str("unexpected SVM exit ");
    push_hex_prefixed_u64(out, exit_code);
    out.push_str(" info1=");
    push_hex_prefixed_u64(out, info1);
    out.push_str(" info2=");
    push_hex_prefixed_u64(out, info2);
    out.push_str(" RIP=");
    push_hex_prefixed_u64(out, rip);
}

/// Writes `"vmexit_{code:#x}"` directly into `out` reusing its heap capacity.
#[inline]
pub fn write_uefi_vmexit_shutdown_reason_into(out: &mut String, exit_code: u64) {
    out.clear();
    out.reserve(24);
    out.push_str("vmexit_");
    push_hex_prefixed_u64(out, exit_code);
}

/// Formats `"CranOS cannot store it: {why}"` in a single allocation.
#[inline]
pub fn format_uefi_cannot_store_reason(why: &str) -> String {
    format_joined_3("CranOS cannot store it: ", why, "")
}

/// Formats `"invalid OVMF firmware size {size} B (expected 128 KiB..=8 MiB, 4 KiB aligned)"`.
#[inline]
pub fn format_uefi_ovmf_size_err(size: usize) -> String {
    format_mib_limit_err(
        "invalid OVMF firmware size ",
        size,
        " B (expected 128 KiB..=8 MiB, 4 KiB aligned)",
    )
}

/// Formats missing Windows managed image instruction error cleanly without `format!`.
#[inline]
pub fn format_uefi_managed_image_missing_err(image_path: &str) -> String {
    format_joined_5(
        "Windows 11 managed image (",
        image_path,
        ") is not provisioned. Import Windows into ",
        image_path,
        " or open the explicit temporary Physical Windows Desktop instead.",
    )
}

/// Pops a recycled zeroed buffer of `len` bytes from `pool`, falling back to allocation only on miss.
#[inline]
pub fn take_zeroed_piece_buf(pool: &mut Vec<Vec<u8>>, len: usize) -> Vec<u8> {
    if let Some(pos) = pool.iter().position(|b| b.capacity() >= len) {
        let mut buf = pool.swap_remove(pos);
        if buf.len() >= len {
            buf.truncate(len);
            buf.fill(0);
        } else {
            buf.fill(0);
            buf.resize(len, 0);
        }
        buf
    } else if let Some(mut buf) = pool.pop() {
        buf.clear();
        buf.resize(len, 0);
        buf
    } else {
        alloc::vec![0u8; len]
    }
}

/// Returns `buf` into `pool` up to `max_cached` slots and `max_retained_bytes` capacity.
#[inline]
pub fn recycle_piece_buf(
    pool: &mut Vec<Vec<u8>>,
    mut buf: Vec<u8>,
    max_cached: usize,
    max_retained_bytes: usize,
) {
    if pool.len() < max_cached && buf.capacity() <= max_retained_bytes {
        buf.clear();
        pool.push(buf);
    }
}

// ============================================================================
// 5. `svm_mmio` & UEFI Disk Lookup Error Builders (Character-Exact Parity)
// ============================================================================

/// Formats `"<prefix><mid><suffix>"` into a single pre-sized `String` without `format!` overhead.
#[inline]
pub fn format_joined_3(a: &str, b: &str, c: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + c.len());
    out.push_str(a);
    out.push_str(b);
    out.push_str(c);
    out
}

/// Formats `"{prefix}{mib}{suffix}"` into a single pre-sized `String` without `format!`.
#[inline]
pub fn format_mib_limit_err(prefix: &str, mib: usize, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + suffix.len() + 20);
    out.push_str(prefix);
    push_usize_dec(&mut out, mib);
    out.push_str(suffix);
    out
}

/// Formats `"{a}{b}{c}{d}{e}"` into a single exact-sized `String`.
#[inline]
pub fn format_joined_5(a: &str, b: &str, c: &str, d: &str, e: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + c.len() + d.len() + e.len());
    out.push_str(a);
    out.push_str(b);
    out.push_str(c);
    out.push_str(d);
    out.push_str(e);
    out
}

#[inline]
fn format_mmio_op_stat_msg(path: &str, status: i16, mid: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(40 + path.len() + mid.len() + suffix.len());
    out.push_str("storage-service OP_STAT on '");
    out.push_str(path);
    out.push_str(mid);
    push_i64_dec(&mut out, i64::from(status));
    out.push_str(suffix);
    out
}

/// Formats `"storage-service OP_STAT on '{path}' returned status {status}"` cleanly.
#[inline]
pub fn format_mmio_op_stat_status_err(path: &str, status: i16) -> String {
    format_mmio_op_stat_msg(path, status, "' returned status ", "")
}

/// Formats `"storage-service OP_STAT on '{path}' failed ({status})"` cleanly.
#[inline]
pub fn format_mmio_op_stat_failed_err(path: &str, status: i16) -> String {
    format_mmio_op_stat_msg(path, status, "' failed (", ")")
}

/// Formats `"NVMe disk:{idx} not found"` without `format!`.
#[inline]
pub fn format_uefi_nvme_not_found_err(disk_idx: usize) -> String {
    let mut out = String::with_capacity(32);
    out.push_str("NVMe disk:");
    push_usize_dec(&mut out, disk_idx);
    out.push_str(" not found");
    out
}

/// Formats `"container image {kind} for {path}: {reason}[; {svc_err}]"` cleanly.
#[inline]
pub fn format_mmio_image_err(
    kind: &str,
    path: &str,
    reason: &str,
    svc_err: Option<&str>,
) -> String {
    let extra = svc_err.map_or(0, |s| 2 + s.len());
    let mut out = String::with_capacity(24 + kind.len() + path.len() + reason.len() + extra);
    out.push_str("container image ");
    out.push_str(kind);
    out.push_str(" for ");
    out.push_str(path);
    out.push_str(": ");
    out.push_str(reason);
    if let Some(svc) = svc_err {
        out.push_str("; ");
        out.push_str(svc);
    }
    out
}
