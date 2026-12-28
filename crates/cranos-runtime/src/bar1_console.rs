//! UEFI GOP console reservation and BAR1 access policy across GPU-service passthrough.
//!
//! When the on-demand Linux GPU-service micro-VM owns the primary display GPU, `nvidia.ko`
//! switches `NV_PBUS_BAR1_BLOCK` to virtual mode and places the Turing compbit backing store
//! (CBC) and VRAM heap at low offsets unless Linux's `boot_params.screen_info` describes the
//! active UEFI GOP framebuffer at BAR1 offset 0. This module encodes the x86 `screen_info`
//! contract, excludes the preserved console prefix from untrusted Venus app PFN grants, and
//! tracks the host BAR1 gating lifecycle across probe, verification, relocation, and FLR.

#![forbid(unsafe_code)]

use core::ops::Range;

/// Linux `VIDEO_TYPE_EFI` marker written to `screen_info.orig_video_isVGA` (`0x0F`).
pub const VIDEO_TYPE_EFI: u8 = 0x70;
/// Linux `VIDEO_CAPABILITY_64BIT_BASE` flag written to `screen_info.capabilities` (`0x36`).
pub const VIDEO_CAPABILITY_64BIT_BASE: u32 = 1 << 1;
/// Kernel command-line flag preventing built-in `simpledrm`/`efifb` from touching unmapped BAR1
/// while leaving `boot_params.screen_info` populated for `nvidia.ko`'s `nv_get_screen_info()`.
pub const SYSFB_BLACKLIST_ARG: &str = "initcall_blacklist=sysfb_init";
/// NVIDIA RM 64 KiB alignment granularity for `ReservedConsoleDispMemSize` (`osinit.c`).
pub const CONSOLE_RESERVE_ALIGN: u64 = 65_536;
/// Diagnostic readback displacement (64 KiB) matching TU106 `bReserveZeroFbAddressAsRegion`.
pub const TU106_ZERO_FB_SHIFT_BYTES: u64 = 65_536;
/// Number of immutable pre-probe panel pixels sampled across rows and columns.
pub const PANEL_SAMPLE_COUNT: usize = 16;
/// Minimum number of sample pairs whose pre-probe pixels must differ across a 64 KiB shift
/// so periodic/vertical-stripe patterns cannot falsely verify an ambiguous displacement.
pub const MIN_DISPLACEMENT_CONTRAST: usize = 2;

/// Physical address and pixel geometry of the host UEFI GOP framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsoleGeometry {
    pub phys_base: u64,
    pub width: u32,
    pub height: u32,
    pub stride_pixels: u32,
    pub is_bgrx: bool,
}

impl ConsoleGeometry {
    /// Byte stride per scanline (`stride_pixels * 4`), validated against `screen_info.lfb_linelength`.
    pub fn pitch_bytes(&self) -> Option<u64> {
        if self.width == 0
            || self.height == 0
            || self.stride_pixels < self.width
            || self.width > u32::from(u16::MAX)
            || self.height > u32::from(u16::MAX)
        {
            return None;
        }
        let pitch = u64::from(self.stride_pixels).checked_mul(4)?;
        (pitch <= u64::from(u16::MAX)).then_some(pitch)
    }

    /// Exact active UEFI GOP framebuffer size in bytes (`pitch_bytes * height`).
    pub fn framebuffer_bytes(&self) -> Option<u64> {
        let pitch = self.pitch_bytes()?;
        let bytes = pitch.checked_mul(u64::from(self.height))?;
        (bytes <= u64::from(u32::MAX)).then_some(bytes)
    }

    /// Console reservation size rounded up to NVIDIA RM's 64 KiB granularity.
    pub fn reserved_bytes(&self) -> Option<u64> {
        align_up_64k(self.framebuffer_bytes()?)
    }

    /// Returns 16 deterministic `(x, y)` coordinates covering row 0, the top-bar boundary
    /// (`34, 42`, guaranteeing 8-row vertical contrast even on an empty desktop), low-VRAM
    /// Turing CBC rows (`140, 200, 280`), middle, and bottom scanlines across two columns.
    pub fn sample_coords(&self) -> Option<[(u32, u32); PANEL_SAMPLE_COUNT]> {
        if self.width == 0 || self.height == 0 || self.stride_pixels < self.width {
            return None;
        }
        let max_y = self.height - 1;
        let rows = [
            0,
            34u32.min(max_y),
            42u32.min(max_y),
            140u32.min(max_y),
            200u32.min(max_y),
            280u32.min(max_y),
            self.height / 2,
            max_y,
        ];
        let col0 = (self.width / 4).min(self.width - 1);
        let col1 = ((self.width.saturating_mul(3)) / 4).min(self.width - 1);
        let mut coords = [(0u32, 0u32); PANEL_SAMPLE_COUNT];
        for (i, &y) in rows.iter().enumerate() {
            coords[i * 2] = (col0, y);
            coords[i * 2 + 1] = (col1, y);
        }
        Some(coords)
    }

    /// Returns the pixel element offset (`y * stride + x`) within the linear framebuffer.
    pub fn pixel_index(&self, x: u32, y: u32) -> Option<usize> {
        if x >= self.width || y >= self.height || self.stride_pixels < self.width {
            return None;
        }
        let row = usize::try_from(y).ok()?;
        let stride = usize::try_from(self.stride_pixels).ok()?;
        let col = usize::try_from(x).ok()?;
        row.checked_mul(stride)?.checked_add(col)
    }

    /// Returns the linear pixel index displaced by `delta_bytes` when it stays within visible
    /// framebuffer pixels (`0 <= byte_off + delta_bytes < framebuffer_bytes` and `col < width`).
    pub fn shifted_visible_pixel_index(&self, x: u32, y: u32, delta_bytes: i64) -> Option<usize> {
        if !delta_bytes.unsigned_abs().is_multiple_of(4) {
            return None;
        }
        let fb_bytes = self.framebuffer_bytes()?;
        let idx = self.pixel_index(x, y)?;
        let byte_off = u64::try_from(idx).ok()?.checked_mul(4)?;
        let target_byte = if delta_bytes >= 0 {
            byte_off.checked_add(delta_bytes as u64)?
        } else {
            byte_off.checked_sub(delta_bytes.unsigned_abs())?
        };
        if target_byte.checked_add(4)? > fb_bytes {
            return None;
        }
        let target_word = usize::try_from(target_byte / 4).ok()?;
        let stride = usize::try_from(self.stride_pixels).ok()?;
        let width = usize::try_from(self.width).ok()?;
        if target_word % stride >= width {
            return None;
        }
        Some(target_word)
    }
}

/// Clipped single-row BAR1 write span after applying a verified `shift_bytes` VRAM base offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1RowClip {
    /// Leading pixels skipped from the start of the source span because they fall below `shift_bytes`.
    pub skip_pixels: usize,
    /// Number of pixels to copy starting at `x + skip_pixels`.
    pub len_pixels: usize,
    /// Destination `u32` word offset from the start of the active BAR1 aperture.
    pub bar1_word_offset: usize,
}

/// Clips a single horizontal span `[x .. x + copy_w)` on scanline `y` against `shift_bytes`
/// using actual byte pitch (`stride_pixels * 4`), handling both divisible and non-divisible
/// pitches (partial-row clipping when `shift_bytes % pitch != 0`).
pub fn clip_bar1_row_words(
    x: usize,
    y: usize,
    copy_w: usize,
    stride_pixels: usize,
    shift_bytes: u64,
) -> Option<Bar1RowClip> {
    if copy_w == 0 || !shift_bytes.is_multiple_of(4) {
        return None;
    }
    let pitch_bytes = u64::try_from(stride_pixels).ok()?.checked_mul(4)?;
    let row_start_bytes = u64::try_from(y)
        .ok()?
        .checked_mul(pitch_bytes)?
        .checked_add(u64::try_from(x).ok()?.checked_mul(4)?)?;
    let span_bytes = u64::try_from(copy_w).ok()?.checked_mul(4)?;
    let row_end_bytes = row_start_bytes.checked_add(span_bytes)?;
    if row_end_bytes <= shift_bytes {
        return None;
    }
    let skip_bytes = shift_bytes.saturating_sub(row_start_bytes);
    let skip_pixels = usize::try_from(skip_bytes / 4).ok()?;
    let len_pixels = copy_w.checked_sub(skip_pixels)?;
    if len_pixels == 0 {
        return None;
    }
    let bar1_byte_off = row_start_bytes
        .checked_add(skip_bytes)?
        .checked_sub(shift_bytes)?;
    let bar1_word_offset = usize::try_from(bar1_byte_off / 4).ok()?;
    Some(Bar1RowClip {
        skip_pixels,
        len_pixels,
        bar1_word_offset,
    })
}

/// Translates a single pixel `(x, y)` to a BAR1 `u32` word offset under `shift_bytes`.
pub fn bar1_pixel_word_offset(
    x: usize,
    y: usize,
    stride_pixels: usize,
    shift_bytes: u64,
) -> Option<usize> {
    clip_bar1_row_words(x, y, 1, stride_pixels, shift_bytes).map(|c| c.bar1_word_offset)
}

/// Validated plan for advertising the host UEFI GOP console in Linux `boot_params.screen_info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenInfoPlan {
    pub console: ConsoleGeometry,
    pub guest_bar1_base: u64,
    pub host_bar1_base: u64,
    pub bar1_size: u64,
    pub framebuffer_bytes: u64,
    pub reserved_bytes: u64,
}

impl ScreenInfoPlan {
    /// Builds a plan only when the primary GPU BAR1 host base matches the UEFI GOP framebuffer
    /// base exactly (`NV_IS_CONSOLE_MAPPED`) and BAR1 is large enough for the 64 KiB-aligned
    /// reservation plus at least one 4 KiB page of grantable remainder.
    pub fn from_console_and_bar1(
        console: ConsoleGeometry,
        guest_bar1_base: u64,
        host_bar1_base: u64,
        bar1_size: u64,
    ) -> Option<Self> {
        if console.phys_base == 0 || console.phys_base != host_bar1_base {
            return None;
        }
        let framebuffer_bytes = console.framebuffer_bytes()?;
        let reserved_bytes = console.reserved_bytes()?;
        if reserved_bytes == 0 || reserved_bytes > bar1_size {
            return None;
        }
        guest_bar1_base.checked_add(bar1_size)?;
        host_bar1_base.checked_add(bar1_size)?;
        Some(Self {
            console,
            guest_bar1_base,
            host_bar1_base,
            bar1_size,
            framebuffer_bytes,
            reserved_bytes,
        })
    }

    /// Encodes the x86 `struct screen_info` (first 64 bytes of Linux `boot_params`).
    pub fn write_into_boot_params(&self, boot_params: &mut [u8]) -> Result<(), &'static str> {
        if boot_params.len() < 0x40 {
            return Err("boot_params shorter than 64-byte screen_info");
        }
        let pitch = self.console.pitch_bytes().ok_or("invalid console pitch")? as u16;
        boot_params[0x00..0x40].fill(0);
        boot_params[0x0F] = VIDEO_TYPE_EFI;
        boot_params[0x12..0x14].copy_from_slice(&(self.console.width as u16).to_le_bytes());
        boot_params[0x14..0x16].copy_from_slice(&(self.console.height as u16).to_le_bytes());
        boot_params[0x16..0x18].copy_from_slice(&32u16.to_le_bytes());
        boot_params[0x18..0x1C].copy_from_slice(&(self.guest_bar1_base as u32).to_le_bytes());
        boot_params[0x1C..0x20].copy_from_slice(&(self.framebuffer_bytes as u32).to_le_bytes());
        boot_params[0x24..0x26].copy_from_slice(&pitch.to_le_bytes());
        let (r_pos, g_pos, b_pos, a_pos) = if self.console.is_bgrx {
            (16u8, 8u8, 0u8, 24u8)
        } else {
            (0u8, 8u8, 16u8, 24u8)
        };
        boot_params[0x26] = 8;
        boot_params[0x27] = r_pos;
        boot_params[0x28] = 8;
        boot_params[0x29] = g_pos;
        boot_params[0x2A] = 8;
        boot_params[0x2B] = b_pos;
        boot_params[0x2C] = 8;
        boot_params[0x2D] = a_pos;
        boot_params[0x32..0x34].copy_from_slice(&1u16.to_le_bytes());
        if self.guest_bar1_base > u64::from(u32::MAX) {
            boot_params[0x36..0x3A].copy_from_slice(&VIDEO_CAPABILITY_64BIT_BASE.to_le_bytes());
            boot_params[0x3A..0x3E]
                .copy_from_slice(&((self.guest_bar1_base >> 32) as u32).to_le_bytes());
        }
        Ok(())
    }
}

/// Immutable pixel snapshot taken directly from the pre-probe panel after gating host writes
/// and draining write-combining buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelSnapshot {
    pub coords: [(u32, u32); PANEL_SAMPLE_COUNT],
    pub pixels: [u32; PANEL_SAMPLE_COUNT],
    /// Pre-probe pixel at `byte_off - 64 KiB` when visible in the framebuffer.
    pub pre_minus_64k: [Option<u32>; PANEL_SAMPLE_COUNT],
    /// Pre-probe pixel at `byte_off + 64 KiB` when visible in the framebuffer.
    pub pre_plus_64k: [Option<u32>; PANEL_SAMPLE_COUNT],
}

/// Verified translation from host linear framebuffer byte offset (`VRAM + off`) to active BAR1
/// byte offset while the GPU-service VM owns the display GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleBar1Mapping {
    /// `BAR1 + off` maps directly to `VRAM + off` across all scanlines `0..height`.
    Direct,
    /// TU106 `bReserveZeroFbAddressAsRegion`: `fbRegion[0]` reserves `[0..vram_base_bytes)` and
    /// `fbRegion[1]` maps `VRAM + vram_base_bytes + k` at `BAR1 + k`.
    ShiftedZeroFb { vram_base_bytes: u64 },
}

impl ConsoleBar1Mapping {
    /// Byte offset subtracted from linear framebuffer byte offsets to obtain the BAR1 byte offset.
    pub const fn vram_base_bytes(self) -> u64 {
        match self {
            Self::Direct => 0,
            Self::ShiftedZeroFb { vram_base_bytes } => vram_base_bytes,
        }
    }
}

/// Outcome of comparing post-`OP_HELLO` BAR1 readbacks against the immutable pre-probe snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotCheck {
    pub non_uniform: bool,
    pub exact_matches: usize,
    pub direct_m64k_eligible: usize,
    pub direct_m64k_matches: usize,
    pub direct_contrast_pairs: usize,
    pub shifted_non_uniform: bool,
    pub shifted_64k_eligible: usize,
    pub shifted_64k_matches: usize,
    pub shifted_p64k_eligible: usize,
    pub shifted_p64k_matches: usize,
    pub shifted_contrast_pairs: usize,
}

impl SnapshotCheck {
    /// Returns the uniquely verified BAR1 console mapping. Rejects uniform, partial, periodic,
    /// or ambiguous matches where both offsets fit or fewer than `MIN_DISPLACEMENT_CONTRAST`
    /// sample pairs have distinct colors across a 64 KiB displacement.
    pub const fn verified_mapping(&self) -> Option<ConsoleBar1Mapping> {
        let direct_ok = self.non_uniform
            && self.exact_matches == PANEL_SAMPLE_COUNT
            && self.direct_m64k_eligible > 0
            && self.direct_m64k_matches == self.direct_m64k_eligible
            && self.direct_contrast_pairs >= MIN_DISPLACEMENT_CONTRAST;
        let shifted_ok = self.shifted_non_uniform
            && self.shifted_64k_eligible > 0
            && self.shifted_64k_matches == self.shifted_64k_eligible
            && self.shifted_p64k_eligible > 0
            && self.shifted_p64k_matches == self.shifted_p64k_eligible
            && self.shifted_contrast_pairs >= MIN_DISPLACEMENT_CONTRAST;
        match (direct_ok, shifted_ok) {
            (true, false) => Some(ConsoleBar1Mapping::Direct),
            (false, true) => Some(ConsoleBar1Mapping::ShiftedZeroFb {
                vram_base_bytes: TU106_ZERO_FB_SHIFT_BYTES,
            }),
            _ => None,
        }
    }

    /// Returns `true` when exactly one displacement (`Direct` or `ShiftedZeroFb`) verified cleanly.
    pub const fn verified(&self) -> bool {
        self.verified_mapping().is_some()
    }
}

impl PanelSnapshot {
    /// Returns `true` when at least two captured pixels differ so an all-black buffer cannot
    /// falsely establish BAR1 console identity.
    #[inline]
    pub fn is_non_uniform(&self) -> bool {
        let first = self.pixels[0];
        let mut diff = 0u32;
        for &px in &self.pixels {
            diff |= px ^ first;
        }
        diff != 0
    }

    /// Compares exact offset-0 readbacks (`BAR1[off]`) and optional TU106 `-64 KiB` readbacks
    /// (`BAR1[off - 64 KiB]` for coordinates at `off >= 64 KiB`) against the frozen pre-probe
    /// snapshot, requiring unique displacement contrast across 64 KiB sample pairs.
    pub fn evaluate(
        &self,
        exact_readback: &[u32; PANEL_SAMPLE_COUNT],
        shifted_minus_64k: &[Option<u32>; PANEL_SAMPLE_COUNT],
    ) -> SnapshotCheck {
        let mut exact_matches = 0usize;
        let mut direct_m64k_eligible = 0usize;
        let mut direct_m64k_matches = 0usize;
        let mut direct_contrast_pairs = 0usize;
        let mut shifted_64k_eligible = 0usize;
        let mut shifted_64k_matches = 0usize;
        let mut shifted_p64k_eligible = 0usize;
        let mut shifted_p64k_matches = 0usize;
        let mut shifted_contrast_pairs = 0usize;
        let mut first_shifted_pre: Option<u32> = None;
        let mut shifted_non_uniform = false;

        for i in 0..PANEL_SAMPLE_COUNT {
            let pre = self.pixels[i];
            let post_exact = exact_readback[i];
            if pre == post_exact {
                exact_matches += 1;
            }
            if let Some(post_m64k) = shifted_minus_64k[i] {
                shifted_64k_eligible += 1;
                if let Some(first) = first_shifted_pre {
                    if pre != first {
                        shifted_non_uniform = true;
                    }
                } else {
                    first_shifted_pre = Some(pre);
                }
                if pre == post_m64k {
                    shifted_64k_matches += 1;
                }
                if let Some(pre_m64k) = self.pre_minus_64k[i] {
                    direct_m64k_eligible += 1;
                    if post_m64k == pre_m64k {
                        direct_m64k_matches += 1;
                    }
                    if pre != pre_m64k {
                        direct_contrast_pairs += 1;
                    }
                }
            }
            if let Some(pre_p64k) = self.pre_plus_64k[i] {
                shifted_p64k_eligible += 1;
                if post_exact == pre_p64k {
                    shifted_p64k_matches += 1;
                }
                if pre != pre_p64k {
                    shifted_contrast_pairs += 1;
                }
            }
        }
        SnapshotCheck {
            non_uniform: self.is_non_uniform(),
            exact_matches,
            direct_m64k_eligible,
            direct_m64k_matches,
            direct_contrast_pairs,
            shifted_non_uniform,
            shifted_64k_eligible,
            shifted_64k_matches,
            shifted_p64k_eligible,
            shifted_p64k_matches,
            shifted_contrast_pairs,
        }
    }
}

/// Relationship between the active UEFI GOP framebuffer and the passed-through GPU's BAR1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1ConsoleOverlap {
    /// UEFI GOP lies completely outside the passed-through GPU's BAR1 (e.g. separate display GPU).
    Disjoint,
    /// UEFI GOP starts exactly at `bar1_base` and fits inside `bar1_size` (`NV_IS_CONSOLE_MAPPED`).
    BaseAligned,
    /// UEFI GOP overlaps `bar1_base..bar1_base+bar1_size` at a non-zero offset or partially;
    /// host BAR1 must stay suspended across passthrough without advertising `screen_info`.
    OffsetOrPartial,
}

/// Classifies whether the host UEFI GOP framebuffer is disjoint from, base-aligned with, or
/// offset-overlapping the passed-through GPU's BAR1 physical aperture.
/// Fails closed (`OffsetOrPartial`) on unrepresentable non-zero console geometry or overflow.
pub fn classify_bar1_console_overlap(
    console: ConsoleGeometry,
    host_bar1_base: u64,
    bar1_size: u64,
) -> Bar1ConsoleOverlap {
    if console.phys_base == 0 || host_bar1_base == 0 || bar1_size == 0 {
        return Bar1ConsoleOverlap::Disjoint;
    }
    let Some(fb_bytes) = console.framebuffer_bytes() else {
        return Bar1ConsoleOverlap::OffsetOrPartial;
    };
    if fb_bytes == 0 {
        return Bar1ConsoleOverlap::OffsetOrPartial;
    }
    let Some(gop_end) = console.phys_base.checked_add(fb_bytes) else {
        return Bar1ConsoleOverlap::OffsetOrPartial;
    };
    let Some(bar1_end) = host_bar1_base.checked_add(bar1_size) else {
        return Bar1ConsoleOverlap::OffsetOrPartial;
    };
    if gop_end <= host_bar1_base || bar1_end <= console.phys_base {
        return Bar1ConsoleOverlap::Disjoint;
    }
    if console.phys_base == host_bar1_base
        && console
            .reserved_bytes()
            .is_some_and(|r| r > 0 && r <= bar1_size)
    {
        Bar1ConsoleOverlap::BaseAligned
    } else {
        Bar1ConsoleOverlap::OffsetOrPartial
    }
}

/// Excludes the 64 KiB-aligned preserved console prefix from the BAR1 range exposed to untrusted
/// Venus app PFN grants while leaving the raw BAR1 mapping untouched for display verification.
/// Returns the full BAR1 window when disjoint, the post-prefix remainder when base-aligned, and
/// `None` (failing closed on BAR1 grants while leaving service RAM grants intact) on nonzero or
/// partial BAR1 overlap / unrepresentable console geometry.
pub fn grantable_bar1_excluding_console(
    raw_bar1: Option<(Range<u64>, u64)>,
    console: Option<ConsoleGeometry>,
) -> Option<(Range<u64>, u64)> {
    let (guest_range, host_base) = raw_bar1?;
    if guest_range.start >= guest_range.end {
        return None;
    }
    let Some(console) = console else {
        return Some((guest_range, host_base));
    };
    let bar1_size = guest_range.end.checked_sub(guest_range.start)?;
    host_base.checked_add(bar1_size)?;
    match classify_bar1_console_overlap(console, host_base, bar1_size) {
        Bar1ConsoleOverlap::Disjoint => Some((guest_range, host_base)),
        Bar1ConsoleOverlap::OffsetOrPartial => None,
        Bar1ConsoleOverlap::BaseAligned => {
            let aligned = console.reserved_bytes()?;
            let new_guest_start = guest_range.start.checked_add(aligned)?;
            let new_host_base = host_base.checked_add(aligned)?;
            if new_guest_start >= guest_range.end {
                return None;
            }
            Some((new_guest_start..guest_range.end, new_host_base))
        }
    }
}

/// Host BAR1 display access state across GPU-service startup, runtime, and teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1AccessState {
    HostOwned,
    ProbingSuspended {
        generation: u64,
    },
    ServiceVerified {
        generation: u64,
        guest_bar1_base: u64,
        host_bar1_base: u64,
        reserved_bytes: u64,
        mapping: ConsoleBar1Mapping,
    },
    TeardownSuspended {
        generation: u64,
    },
}

/// State machine governing when direct host CPU accesses to the UEFI GOP BAR1 aperture are safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1ConsoleLifecycle {
    state: Bar1AccessState,
}

impl Default for Bar1ConsoleLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl Bar1ConsoleLifecycle {
    /// Starts with host ownership of the linear UEFI GOP BAR1 aperture.
    pub const fn new() -> Self {
        Self {
            state: Bar1AccessState::HostOwned,
        }
    }

    /// Returns the current lifecycle state.
    pub const fn state(&self) -> Bar1AccessState {
        self.state
    }

    /// Returns `true` only when direct host BAR1 reads/writes are proven safe.
    pub const fn host_bar1_allowed(&self) -> bool {
        matches!(
            self.state,
            Bar1AccessState::HostOwned | Bar1AccessState::ServiceVerified { .. }
        )
    }

    /// Returns `true` when BAR1 is suspended for GPU-service teardown or failed FLR recovery.
    pub const fn is_teardown_suspended(&self) -> bool {
        matches!(self.state, Bar1AccessState::TeardownSuspended { .. })
    }

    /// Returns the verified BAR1 VRAM byte shift (`0` when `HostOwned`, suspended, or `Direct`).
    pub const fn vram_shift_bytes(&self) -> u64 {
        match self.state {
            Bar1AccessState::ServiceVerified { mapping, .. } => mapping.vram_base_bytes(),
            Bar1AccessState::HostOwned
            | Bar1AccessState::ProbingSuspended { .. }
            | Bar1AccessState::TeardownSuspended { .. } => 0,
        }
    }

    /// Suspends all direct host BAR1 accesses before guest IOMMU attach and PCI BAR probing.
    /// Rejects starting a new probe unless currently `HostOwned` (e.g. if a previous teardown
    /// left the aperture suspended in `TeardownSuspended`).
    pub fn begin_probe(&mut self, generation: u64) -> bool {
        if !matches!(self.state, Bar1AccessState::HostOwned) {
            return false;
        }
        self.state = Bar1AccessState::ProbingSuspended { generation };
        true
    }

    /// Cancels an active probe and returns to `HostOwned` when exact BAR sizing proves the
    /// passed-through GPU's BAR1 is disjoint from the UEFI GOP framebuffer before guest start.
    pub fn cancel_disjoint_probe(&mut self, generation: u64) -> bool {
        if matches!(
            self.state,
            Bar1AccessState::ProbingSuspended { generation: active } if active == generation
        ) {
            self.state = Bar1AccessState::HostOwned;
            true
        } else {
            false
        }
    }

    /// Transitions from `ProbingSuspended` to `ServiceVerified` only when the active service
    /// generation, guest/host BAR1 bases, reservation size, and immutable panel check all match.
    pub fn verify_service(
        &mut self,
        generation: u64,
        advertised_lfb_base: Option<u64>,
        raw_bar1: Option<(Range<u64>, u64)>,
        console_phys_base: u64,
        reserved_bytes: u64,
        check: SnapshotCheck,
    ) -> Option<ConsoleBar1Mapping> {
        let Bar1AccessState::ProbingSuspended { generation: active } = self.state else {
            return None;
        };
        let mapping = check.verified_mapping()?;
        if active != generation || reserved_bytes == 0 {
            return None;
        }
        let expected_guest_base = advertised_lfb_base?;
        let (guest_range, host_base) = raw_bar1?;
        let bar1_len = guest_range.end.saturating_sub(guest_range.start);
        if guest_range.start != expected_guest_base
            || host_base != console_phys_base
            || bar1_len < reserved_bytes
        {
            return None;
        }
        self.state = Bar1AccessState::ServiceVerified {
            generation,
            guest_bar1_base: guest_range.start,
            host_bar1_base: host_base,
            reserved_bytes,
            mapping,
        };
        Some(mapping)
    }

    /// Revokes verified service access immediately if guest PCI config writes disable `MEM_SPACE`,
    /// relocate BAR1, or shrink it below the reserved console region.
    pub fn on_service_bar1_change(&mut self, raw_bar1: Option<(Range<u64>, u64)>) -> bool {
        let Bar1AccessState::ServiceVerified {
            generation,
            guest_bar1_base,
            host_bar1_base,
            reserved_bytes,
            ..
        } = self.state
        else {
            return false;
        };
        let still_valid = raw_bar1.is_some_and(|(range, host_base)| {
            range.start == guest_bar1_base
                && host_base == host_bar1_base
                && range.end.saturating_sub(range.start) >= reserved_bytes
        });
        if !still_valid {
            self.state = Bar1AccessState::ProbingSuspended { generation };
            return true;
        }
        false
    }

    /// Returns the active service generation while BAR1 is under a GPU-service lifecycle.
    pub const fn active_generation(&self) -> Option<u64> {
        match self.state {
            Bar1AccessState::HostOwned => None,
            Bar1AccessState::ProbingSuspended { generation }
            | Bar1AccessState::ServiceVerified { generation, .. }
            | Bar1AccessState::TeardownSuspended { generation } => Some(generation),
        }
    }

    /// Returns `true` while an active GPU-service instance holds the physical display GPU
    /// (`ProbingSuspended` or `ServiceVerified`). Tearing down and issuing PCIe FLR while
    /// this returns `true` resets Turing `PDISP` (eDP/HDMI scanout) and blanks the panel.
    pub const fn service_owns_physical_display(&self) -> bool {
        matches!(
            self.state,
            Bar1AccessState::ProbingSuspended { .. } | Bar1AccessState::ServiceVerified { .. }
        )
    }

    /// Re-suspends host BAR1 accesses prior to service shutdown, PCI teardown, or FLR.
    /// Returns `false` (no-op) when already `HostOwned` so post-restore exit notifications or
    /// early pre-probe spawn failures never re-close an active host BAR1 gate.
    pub fn begin_teardown(&mut self) -> bool {
        let Some(generation) = self.active_generation() else {
            return false;
        };
        self.state = Bar1AccessState::TeardownSuspended { generation };
        true
    }

    /// Generation-scoped variant of [`Self::begin_teardown`]: ignores stale teardown calls from an
    /// earlier service instance after a newer generation has already claimed BAR1.
    pub fn begin_teardown_for(&mut self, expected_generation: u64) -> bool {
        match self.active_generation() {
            Some(active) if active == expected_generation => {
                self.state = Bar1AccessState::TeardownSuspended { generation: active };
                true
            }
            _ => false,
        }
    }

    /// Restores host BAR1 ownership only after FLR succeeds, the IOMMU domain is not quarantined,
    /// and the physical GPU BAR1 aperture is verified back in linear non-virtual mode.
    pub fn restore_host(
        &mut self,
        flr_ok: bool,
        quarantined: bool,
        bar1_aperture_ok: bool,
    ) -> bool {
        if matches!(self.state, Bar1AccessState::HostOwned) {
            return true;
        }
        if flr_ok && !quarantined && bar1_aperture_ok {
            self.state = Bar1AccessState::HostOwned;
            true
        } else {
            let _ = self.begin_teardown();
            false
        }
    }
}

fn align_up_64k(value: u64) -> Option<u64> {
    if value == 0 {
        return Some(0);
    }
    let mask = CONSOLE_RESERVE_ALIGN - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Reason an acquire request for the shared GPU service was rejected fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuServiceAcquireReject {
    /// Physical GPU is currently held exclusively by a `render=direct` application.
    DirectGpuExclusive,
    /// IOMMU domain is quarantined until reboot.
    IommuQuarantined,
    /// Display BAR1 remained `TeardownSuspended` after prior teardown finished (FLR/aperture fault).
    Bar1TeardownStranded,
}

/// Atomic decision returned by [`GpuServiceBar1Coordinator::acquire_venus`] and
/// [`GpuServiceBar1Coordinator::acquire_host_vr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuServiceAcquireOutcome {
    /// Caller must yield cooperatively while stopping/draining/slot-teardown finishes.
    Wait,
    /// Caller reserved a reference on a brand-new service instance that it must spawn.
    SpawnNew(u64),
    /// Caller reserved a reference on an already-running, non-stopping service instance.
    Reuse(u64),
    /// Acquire rejected fail-closed.
    Reject(GpuServiceAcquireReject),
}

/// Reason a compute-worker `card_enter` was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardEnterReject {
    /// No healthy ready non-stopping service is available.
    Lost,
    /// Compute-worker link is already open on this service instance.
    Busy,
}

/// Reason an explicit `stop_idle` request was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopIdleReject {
    /// Active non-parked clients are still attached.
    ActiveClients,
    /// Parked programs still hold cards and `force` was `false`.
    ParkedCards,
    /// Display-owning service would blank the physical panel on FLR and `force` was `false`.
    DisplayOwned,
}

/// Outcome of an atomic client/host-VR/card/parked release or explicit stop transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuServiceReleaseOutcome {
    /// `true` if this release matched the active instance and decremented a reference.
    pub matched_instance: bool,
    /// `true` if host-NVENC teardown frames must be woken on the service TX queue.
    pub wake_host_nvenc: bool,
    /// `true` if this call transitioned the active service into `stopping` (and atomically
    /// suspended any active BAR1 generation to `TeardownSuspended`).
    pub started_stopping: bool,
    /// BAR1 generation that was atomically transitioned to `TeardownSuspended`, if any.
    pub suspended_bar1_gen: Option<u64>,
    /// `true` if the service reset back to `Idle` (`refcount == 0 && !vm_alive`).
    pub reset_to_idle: bool,
}

/// Outcome of attempting to start a BAR1 probe for a spawning GPU-service VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1ProbeStart {
    /// Service instance was already cancelled/stopping before touching BAR1 or IOMMU.
    CancelledBeforeProbe,
    /// Passed-through GPU BAR1 is disjoint from the UEFI GOP console; `HostOwned` stays live.
    Disjoint,
    /// BAR1 transitioned atomically to `ProbingSuspended { generation }`.
    Probing { generation: u64 },
    /// Display BAR1 is not `HostOwned` (e.g. still `TeardownSuspended`); fail closed.
    Unavailable,
}

/// Live reference and lifecycle snapshot of the active GPU-service instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceInstanceState {
    pub instance_id: u64,
    pub vm_alive: bool,
    pub stopping: bool,
    pub failed: bool,
    pub service_ready: bool,
    pub venus_refs: usize,
    pub host_vr_refs: usize,
    pub parked_refs: usize,
    pub card_ref_held: bool,
    pub host_nvenc_draining_live: bool,
    pub bar1_generation: Option<u64>,
}

impl ServiceInstanceState {
    /// Total active references across Venus apps, host CranVR, parked cards, and compute worker.
    pub const fn total_refs(&self) -> usize {
        self.venus_refs + self.host_vr_refs + self.parked_refs + (self.card_ref_held as usize)
    }

    const fn new(instance_id: u64, venus_refs: usize, host_vr_refs: usize) -> Self {
        Self {
            instance_id,
            vm_alive: true,
            stopping: false,
            failed: false,
            service_ready: false,
            venus_refs,
            host_vr_refs,
            parked_refs: 0,
            card_ref_held: false,
            host_nvenc_draining_live: false,
            bar1_generation: None,
        }
    }
}

/// Pure-safe joint state machine coupling `gpu_bridge` service instance lifecycle and refcounts
/// to [`Bar1ConsoleLifecycle`] so release/teardown/re-attach transitions execute atomically
/// without stranding the physical display in `TeardownSuspended`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuServiceBar1Coordinator {
    bar1: Bar1ConsoleLifecycle,
    next_instance_id: u64,
    next_bar1_gen: u64,
    service: Option<ServiceInstanceState>,
    vm_slot_busy: bool,
    bar1_flr_failed: bool,
}

impl Default for GpuServiceBar1Coordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuServiceBar1Coordinator {
    /// Creates an idle coordinator with host-owned linear BAR1.
    pub const fn new() -> Self {
        Self {
            bar1: Bar1ConsoleLifecycle::new(),
            next_instance_id: 0,
            next_bar1_gen: 0,
            service: None,
            vm_slot_busy: false,
            bar1_flr_failed: false,
        }
    }

    /// Returns the underlying BAR1 console lifecycle state machine.
    pub const fn bar1(&self) -> &Bar1ConsoleLifecycle {
        &self.bar1
    }

    /// Returns the active service instance snapshot, if not `Idle`.
    pub const fn service(&self) -> Option<&ServiceInstanceState> {
        self.service.as_ref()
    }

    /// Returns `true` while the VM task slot is executing or finishing FLR teardown.
    pub const fn vm_slot_busy(&self) -> bool {
        self.vm_slot_busy
    }

    fn alloc_instance_id(&mut self) -> u64 {
        let id = self.next_instance_id.wrapping_add(1).max(1);
        self.next_instance_id = id;
        id
    }

    fn alloc_bar1_gen(&mut self) -> u64 {
        let g = self.next_bar1_gen.wrapping_add(1).max(1);
        self.next_bar1_gen = g;
        g
    }

    fn can_spawn_fresh(&self, quarantined: bool) -> Result<bool, GpuServiceAcquireReject> {
        if quarantined {
            return Err(GpuServiceAcquireReject::IommuQuarantined);
        }
        if self.vm_slot_busy {
            return Ok(false);
        }
        if self.bar1.is_teardown_suspended() || self.bar1_flr_failed {
            return Err(GpuServiceAcquireReject::Bar1TeardownStranded);
        }
        Ok(true)
    }

    fn begin_stop_locked(&mut self) -> (bool, Option<u64>) {
        let Some(svc) = self.service.as_mut() else {
            return (false, None);
        };
        if svc.stopping {
            return (false, None);
        }
        svc.stopping = true;
        let suspended_gen = if svc.vm_alive {
            let gen_opt = svc
                .bar1_generation
                .or_else(|| self.bar1.active_generation());
            if let Some(generation) = gen_opt {
                if self.bar1.begin_teardown_for(generation) {
                    Some(generation)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        (true, suspended_gen)
    }

    fn finish_zero_ref_locked(&mut self) -> (bool, Option<u64>, bool) {
        let (should_stop, should_reset) = match self.service.as_ref() {
            Some(svc) => {
                let keep_resident =
                    svc.vm_alive && !svc.failed && self.bar1.service_owns_physical_display();
                let stop = svc.total_refs() == 0 && !keep_resident;
                let reset = svc.total_refs() == 0 && !svc.vm_alive;
                (stop, reset)
            }
            None => (false, false),
        };
        let (started_stopping, suspended_bar1_gen) = if should_stop {
            self.begin_stop_locked()
        } else {
            (false, None)
        };
        if should_reset {
            self.service = None;
        }
        (started_stopping, suspended_bar1_gen, should_reset)
    }

    /// Reserves a Venus app client reference or spawns a new service instance atomically.
    pub fn acquire_venus(
        &mut self,
        direct_gpu_active: bool,
        quarantined: bool,
    ) -> GpuServiceAcquireOutcome {
        if direct_gpu_active {
            return GpuServiceAcquireOutcome::Reject(GpuServiceAcquireReject::DirectGpuExclusive);
        }
        let reuse = match self.service.as_mut() {
            Some(svc) if svc.stopping && svc.vm_alive => return GpuServiceAcquireOutcome::Wait,
            Some(svc) if svc.vm_alive => {
                if self.bar1.is_teardown_suspended() {
                    return GpuServiceAcquireOutcome::Wait;
                }
                svc.venus_refs += 1;
                Some(svc.instance_id)
            }
            _ => None,
        };
        if let Some(id) = reuse {
            return GpuServiceAcquireOutcome::Reuse(id);
        }
        match self.can_spawn_fresh(quarantined) {
            Ok(false) => GpuServiceAcquireOutcome::Wait,
            Err(reject) => GpuServiceAcquireOutcome::Reject(reject),
            Ok(true) => {
                let id = self.alloc_instance_id();
                self.service = Some(ServiceInstanceState::new(id, 1, 0));
                self.vm_slot_busy = true;
                GpuServiceAcquireOutcome::SpawnNew(id)
            }
        }
    }

    /// Reserves a host CranVR NVENC reference or spawns a new service instance atomically.
    pub fn acquire_host_vr(
        &mut self,
        direct_gpu_active: bool,
        quarantined: bool,
    ) -> GpuServiceAcquireOutcome {
        if direct_gpu_active {
            return GpuServiceAcquireOutcome::Reject(GpuServiceAcquireReject::DirectGpuExclusive);
        }
        let reuse = match self.service.as_mut() {
            Some(svc)
                if (svc.stopping && svc.vm_alive)
                    || (svc.vm_alive && svc.host_nvenc_draining_live) =>
            {
                return GpuServiceAcquireOutcome::Wait;
            }
            Some(svc) if svc.vm_alive => {
                if self.bar1.is_teardown_suspended() {
                    return GpuServiceAcquireOutcome::Wait;
                }
                svc.host_vr_refs += 1;
                Some(svc.instance_id)
            }
            _ => None,
        };
        if let Some(id) = reuse {
            return GpuServiceAcquireOutcome::Reuse(id);
        }
        match self.can_spawn_fresh(quarantined) {
            Ok(false) => GpuServiceAcquireOutcome::Wait,
            Err(reject) => GpuServiceAcquireOutcome::Reject(reject),
            Ok(true) => {
                let id = self.alloc_instance_id();
                self.service = Some(ServiceInstanceState::new(id, 0, 1));
                self.vm_slot_busy = true;
                GpuServiceAcquireOutcome::SpawnNew(id)
            }
        }
    }

    /// Pre-warms a zero-ref service only when completely idle, unquarantined, and `HostOwned`.
    pub fn prewarm_if_idle(&mut self, direct_gpu_active: bool, quarantined: bool) -> Option<u64> {
        if direct_gpu_active || self.service.is_some() {
            return None;
        }
        if !matches!(self.can_spawn_fresh(quarantined), Ok(true)) {
            return None;
        }
        let id = self.alloc_instance_id();
        self.service = Some(ServiceInstanceState::new(id, 0, 0));
        self.vm_slot_busy = true;
        Some(id)
    }

    /// Acquires the compute-worker card reference on an active, ready, non-stopping service.
    pub fn card_enter(&mut self) -> Result<u64, CardEnterReject> {
        let Some(svc) = self.service.as_mut() else {
            return Err(CardEnterReject::Lost);
        };
        if !svc.vm_alive || svc.stopping || !svc.service_ready || self.bar1.is_teardown_suspended()
        {
            return Err(CardEnterReject::Lost);
        }
        if svc.card_ref_held {
            return Err(CardEnterReject::Busy);
        }
        svc.card_ref_held = true;
        Ok(svc.instance_id)
    }

    /// Releases one Venus app reference for `instance_id` atomically; ignores stale instances.
    pub fn release_venus(&mut self, instance_id: u64) -> GpuServiceReleaseOutcome {
        let Some(svc) = self.service.as_mut() else {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        };
        if svc.instance_id != instance_id || svc.venus_refs == 0 {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        }
        svc.venus_refs -= 1;
        let (started_stopping, suspended_bar1_gen, reset_to_idle) = self.finish_zero_ref_locked();
        GpuServiceReleaseOutcome {
            matched_instance: true,
            wake_host_nvenc: false,
            started_stopping,
            suspended_bar1_gen,
            reset_to_idle,
        }
    }

    /// Atomically decrements `host_vr_refs`, initiates host-NVENC teardown if `host_nvenc_live`,
    /// and transitions to `stopping` + `TeardownSuspended` in one indivisible step (eliminating
    /// the split-lock race between `host_vr_refs` and `refcount`).
    pub fn release_host_vr(
        &mut self,
        instance_id: u64,
        host_nvenc_live: bool,
    ) -> GpuServiceReleaseOutcome {
        let Some(svc) = self.service.as_mut() else {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        };
        if svc.instance_id != instance_id || svc.host_vr_refs == 0 {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        }
        svc.host_vr_refs -= 1;
        let mut wake_host_nvenc = false;
        if svc.host_vr_refs == 0 && svc.vm_alive && host_nvenc_live {
            svc.host_nvenc_draining_live = true;
            wake_host_nvenc = true;
        }
        let (started_stopping, suspended_bar1_gen, reset_to_idle) = self.finish_zero_ref_locked();
        GpuServiceReleaseOutcome {
            matched_instance: true,
            wake_host_nvenc,
            started_stopping,
            suspended_bar1_gen,
            reset_to_idle,
        }
    }

    /// Marks host-NVENC teardown complete for `instance_id`.
    pub fn on_host_nvenc_drained(&mut self, instance_id: u64) {
        if let Some(svc) = self.service.as_mut()
            && svc.instance_id == instance_id
        {
            svc.host_nvenc_draining_live = false;
        }
    }

    /// Atomically releases the compute-worker card reference for `instance_id`.
    pub fn card_leave(&mut self, instance_id: u64) -> GpuServiceReleaseOutcome {
        let Some(svc) = self.service.as_mut() else {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        };
        if svc.instance_id != instance_id || !svc.card_ref_held {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        }
        svc.card_ref_held = false;
        let (started_stopping, suspended_bar1_gen, reset_to_idle) = self.finish_zero_ref_locked();
        GpuServiceReleaseOutcome {
            matched_instance: true,
            wake_host_nvenc: false,
            started_stopping,
            suspended_bar1_gen,
            reset_to_idle,
        }
    }

    /// Moves one live Venus app reference into parked-card retention without changing `total_refs`.
    pub fn park_venus(&mut self, instance_id: u64) -> bool {
        let Some(svc) = self.service.as_mut() else {
            return false;
        };
        if svc.instance_id != instance_id || !svc.vm_alive || svc.stopping || svc.venus_refs == 0 {
            return false;
        }
        svc.venus_refs -= 1;
        svc.parked_refs += 1;
        true
    }

    /// Re-attaches one parked card to a waking Venus app without changing `total_refs`.
    pub fn unpark_venus(&mut self, instance_id: u64) -> bool {
        let Some(svc) = self.service.as_mut() else {
            return false;
        };
        if svc.instance_id != instance_id || !svc.vm_alive || svc.stopping || svc.parked_refs == 0 {
            return false;
        }
        svc.parked_refs -= 1;
        svc.venus_refs += 1;
        true
    }

    /// Atomically ends one parked card and releases its reference.
    pub fn end_parked(&mut self, instance_id: u64) -> GpuServiceReleaseOutcome {
        let Some(svc) = self.service.as_mut() else {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        };
        if svc.instance_id != instance_id || svc.parked_refs == 0 {
            return GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            };
        }
        svc.parked_refs -= 1;
        let (started_stopping, suspended_bar1_gen, reset_to_idle) = self.finish_zero_ref_locked();
        GpuServiceReleaseOutcome {
            matched_instance: true,
            wake_host_nvenc: false,
            started_stopping,
            suspended_bar1_gen,
            reset_to_idle,
        }
    }

    /// Explicitly stops an idle GPU-service instance, atomically suspending BAR1 for teardown.
    pub fn stop_idle(&mut self, force: bool) -> Result<GpuServiceReleaseOutcome, StopIdleReject> {
        let Some(svc) = self.service.as_ref() else {
            return Ok(GpuServiceReleaseOutcome {
                matched_instance: false,
                wake_host_nvenc: false,
                started_stopping: false,
                suspended_bar1_gen: None,
                reset_to_idle: false,
            });
        };
        if svc.total_refs() > svc.parked_refs {
            return Err(StopIdleReject::ActiveClients);
        }
        if !force && svc.parked_refs > 0 {
            return Err(StopIdleReject::ParkedCards);
        }
        if !force && svc.vm_alive && !svc.failed && self.bar1.service_owns_physical_display() {
            return Err(StopIdleReject::DisplayOwned);
        }
        let reset = !svc.vm_alive;
        let (started_stopping, suspended_bar1_gen) = self.begin_stop_locked();
        if reset {
            self.service = None;
        }
        Ok(GpuServiceReleaseOutcome {
            matched_instance: true,
            wake_host_nvenc: false,
            started_stopping,
            suspended_bar1_gen,
            reset_to_idle: reset,
        })
    }

    /// Starts BAR1 probing for spawning instance `instance_id`, rejecting early-cancelled starts
    /// before touching BAR1 or IOMMU and rejecting non-`HostOwned` display BAR1 states.
    pub fn begin_bar1_probe(
        &mut self,
        instance_id: u64,
        overlapping_display: bool,
    ) -> Bar1ProbeStart {
        let Some(svc) = self.service.as_ref() else {
            return Bar1ProbeStart::CancelledBeforeProbe;
        };
        if svc.instance_id != instance_id || !svc.vm_alive || svc.stopping {
            return Bar1ProbeStart::CancelledBeforeProbe;
        }
        if !overlapping_display {
            return Bar1ProbeStart::Disjoint;
        }
        let generation = self.alloc_bar1_gen();
        if !self.bar1.begin_probe(generation) {
            return Bar1ProbeStart::Unavailable;
        }
        if let Some(svc) = self.service.as_mut() {
            svc.bar1_generation = Some(generation);
        }
        Bar1ProbeStart::Probing { generation }
    }

    /// Completes `OP_HELLO` and attempts BAR1 console verification if `instance_id` is still live
    /// and non-stopping.
    pub fn on_hello_and_verify_bar1(
        &mut self,
        instance_id: u64,
        advertised_lfb_base: Option<u64>,
        raw_bar1: Option<(Range<u64>, u64)>,
        console_phys_base: u64,
        reserved_bytes: u64,
        check: SnapshotCheck,
    ) -> Option<ConsoleBar1Mapping> {
        let (gen_opt, should_verify) = match self.service.as_mut() {
            Some(svc) if svc.instance_id == instance_id && svc.vm_alive => {
                svc.service_ready = true;
                (svc.bar1_generation, !svc.stopping)
            }
            _ => return None,
        };
        if !should_verify {
            return None;
        }
        let generation = gen_opt?;
        self.bar1.verify_service(
            generation,
            advertised_lfb_base,
            raw_bar1,
            console_phys_base,
            reserved_bytes,
            check,
        )
    }

    /// Handles guest PCI BAR1/MEM_SPACE changes for `instance_id`.
    pub fn on_bar1_changed(
        &mut self,
        instance_id: u64,
        raw_bar1: Option<(Range<u64>, u64)>,
    ) -> bool {
        let matches_active = self
            .service
            .as_ref()
            .is_some_and(|svc| svc.instance_id == instance_id && svc.vm_alive && !svc.stopping);
        if !matches_active {
            return false;
        }
        self.bar1.on_service_bar1_change(raw_bar1)
    }

    /// Models `DisplayBar1InnerGuard::drop()` before PCIe FLR for `instance_id`.
    pub fn on_inner_guard_drop(&mut self, instance_id: u64) {
        let gen_opt = self
            .service
            .as_ref()
            .filter(|svc| svc.instance_id == instance_id)
            .and_then(|svc| svc.bar1_generation);
        if let Some(generation) = gen_opt {
            let _ = self.bar1.begin_teardown_for(generation);
        }
    }

    /// Models `DisplayBar1OuterGuard::finish()` post-FLR BAR1 restoration for `instance_id`.
    pub fn on_outer_guard_restore(
        &mut self,
        instance_id: u64,
        flr_ok: bool,
        quarantined: bool,
        aperture_ok: bool,
    ) -> bool {
        let has_probe = self
            .service
            .as_ref()
            .filter(|svc| svc.instance_id == instance_id)
            .and_then(|svc| svc.bar1_generation)
            .is_some();
        if !has_probe && self.bar1.active_generation().is_none() {
            return true;
        }
        let restored = self.bar1.restore_host(flr_ok, quarantined, aperture_ok);
        self.bar1_flr_failed = !restored;
        restored
    }

    /// Models `tools.rs` `notify_service_vm_exited_for(instance_id)` + `SlotBusyGuard::drop()`.
    pub fn on_vm_exited(&mut self, instance_id: u64, failed: bool) -> bool {
        let matched = match self.service.as_mut() {
            Some(svc) if svc.instance_id == instance_id => {
                if svc.vm_alive
                    && let Some(generation) = svc.bar1_generation
                {
                    let _ = self.bar1.begin_teardown_for(generation);
                }
                svc.vm_alive = false;
                svc.stopping = true;
                svc.service_ready = false;
                svc.host_nvenc_draining_live = false;
                if failed {
                    svc.failed = true;
                }
                svc.card_ref_held = false;
                svc.parked_refs = 0;
                let reset = svc.total_refs() == 0;
                if reset {
                    self.service = None;
                }
                true
            }
            _ => false,
        };
        if matched || self.service.is_none() {
            self.vm_slot_busy = false;
        }
        matched
    }

    /// Verifies all joint GPU-service + BAR1 safety invariants.
    pub fn assert_invariants(&self) -> Result<(), &'static str> {
        // 1. Live non-stopping service must NEVER have BAR1 stranded in TeardownSuspended.
        if let Some(svc) = self.service.as_ref()
            && svc.vm_alive
            && !svc.stopping
            && self.bar1.is_teardown_suspended()
        {
            return Err("live non-stopping GPU service stranded BAR1 in TeardownSuspended");
        }
        // 2. Completely idle system (slot idle, no failed FLR) must be HostOwned with BAR1 live.
        if self.service.is_none() && !self.vm_slot_busy && !self.bar1_flr_failed {
            if !matches!(self.bar1.state(), Bar1AccessState::HostOwned) {
                return Err("idle GPU service left BAR1 out of HostOwned");
            }
            if !self.bar1.host_bar1_allowed() {
                return Err("idle GPU service left host BAR1 writes disabled");
            }
        }
        // 3. Verified BAR1 must belong to the active live non-stopping service's exact generation.
        if let Bar1AccessState::ServiceVerified { generation, .. } = self.bar1.state() {
            let Some(svc) = self.service.as_ref() else {
                return Err("ServiceVerified BAR1 with Idle service");
            };
            if !svc.vm_alive || svc.stopping || svc.bar1_generation != Some(generation) {
                return Err("ServiceVerified BAR1 generation mismatched active service");
            }
        }
        Ok(())
    }
}

/// Summary report returned by [`run_bar1_teardown_race_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1RaceSelftestReport {
    pub ok: bool,
    pub directed_cases_passed: u32,
    pub interleaving_steps: u32,
    pub spawn_cycles: u32,
    pub stale_releases_ignored: u32,
    pub wait_yields_enforced: u32,
    pub stranded_teardown_count: u32,
}

/// Runs deterministic zero-allocation verification of all `gpu_bridge` BAR1 `TeardownSuspended`
/// re-attach races (directed regressions + 1,024-step multi-actor interleaving stress).
pub fn run_bar1_teardown_race_selftest() -> Bar1RaceSelftestReport {
    let console = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let reserved = match console.reserved_bytes() {
        Some(r) => r,
        None => {
            return Bar1RaceSelftestReport {
                ok: false,
                directed_cases_passed: 0,
                interleaving_steps: 0,
                spawn_cycles: 0,
                stale_releases_ignored: 0,
                wait_yields_enforced: 0,
                stranded_teardown_count: 1,
            };
        }
    };
    let raw_bar1 = Some((0xE000_0000..(0xE000_0000 + (256u64 << 20)), 0xE000_0000));
    let coords = match console.sample_coords() {
        Some(c) => c,
        None => {
            return Bar1RaceSelftestReport {
                ok: false,
                directed_cases_passed: 0,
                interleaving_steps: 0,
                spawn_cycles: 0,
                stale_releases_ignored: 0,
                wait_yields_enforced: 0,
                stranded_teardown_count: 1,
            };
        }
    };
    let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
    let mut pre_m64 = [None; PANEL_SAMPLE_COUNT];
    let mut pre_p64 = [None; PANEL_SAMPLE_COUNT];
    let mut i = 0usize;
    while i < PANEL_SAMPLE_COUNT {
        pixels[i] = 0x0010_2030 + (i as u32) * 0x0001_0203;
        if i >= 2 {
            pre_m64[i] = Some(0x0040_5060 + (i as u32) * 0x0001_0203);
        }
        if i + 2 < PANEL_SAMPLE_COUNT {
            pre_p64[i] = Some(0x0070_8090 + (i as u32) * 0x0001_0203);
        }
        i += 1;
    }
    let snap = PanelSnapshot {
        coords,
        pixels,
        pre_minus_64k: pre_m64,
        pre_plus_64k: pre_p64,
    };
    let check_ok = snap.evaluate(&pixels, &pre_m64);

    let mut report = Bar1RaceSelftestReport {
        ok: true,
        directed_cases_passed: 0,
        interleaving_steps: 0,
        spawn_cycles: 0,
        stale_releases_ignored: 0,
        wait_yields_enforced: 0,
        stranded_teardown_count: 0,
    };

    // Case 1: App closes on display-owning GPU-service while CranVR re-attaches -> stays resident
    // with BAR1 live (`writes_allowed == true`), never stranded in `TeardownSuspended`.
    {
        let mut c = GpuServiceBar1Coordinator::new();
        let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
            report.ok = false;
            return report;
        };
        report.spawn_cycles += 1;
        if !matches!(c.begin_bar1_probe(g1, true), Bar1ProbeStart::Probing { .. }) {
            report.ok = false;
            return report;
        }
        if c.on_hello_and_verify_bar1(
            g1,
            Some(0xE000_0000),
            raw_bar1.clone(),
            console.phys_base,
            reserved,
            check_ok,
        )
        .is_none()
        {
            report.ok = false;
            return report;
        }
        let rel = c.release_venus(g1);
        if !rel.matched_instance || rel.started_stopping || !c.bar1().host_bar1_allowed() {
            report.ok = false;
            return report;
        }
        if c.acquire_host_vr(false, false) != GpuServiceAcquireOutcome::Reuse(g1)
            || !c.bar1().host_bar1_allowed()
            || c.assert_invariants().is_err()
        {
            report.ok = false;
            return report;
        }
        report.directed_cases_passed += 1;
    }

    // Case 2: Forced stop_idle + concurrent CranVR & Venus re-attach MUST wait until FLR restores
    // `HostOwned` and slot clears, then spawn Gen 2 with live verified BAR1 (never `generation=None`).
    {
        let mut c = GpuServiceBar1Coordinator::new();
        let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
            report.ok = false;
            return report;
        };
        report.spawn_cycles += 1;
        let _ = c.begin_bar1_probe(g1, true);
        let _ = c.on_hello_and_verify_bar1(
            g1,
            Some(0xE000_0000),
            raw_bar1.clone(),
            console.phys_base,
            reserved,
            check_ok,
        );
        let _ = c.release_venus(g1);
        let Ok(stop) = c.stop_idle(true) else {
            report.ok = false;
            return report;
        };
        if !stop.started_stopping || !c.bar1().is_teardown_suspended() {
            report.ok = false;
            return report;
        }
        // Both CranVR and Venus must wait while TeardownSuspended / stopping.
        if c.acquire_host_vr(false, false) != GpuServiceAcquireOutcome::Wait
            || c.acquire_venus(false, false) != GpuServiceAcquireOutcome::Wait
        {
            report.ok = false;
            return report;
        }
        report.wait_yields_enforced += 2;
        c.on_inner_guard_drop(g1);
        if !c.on_outer_guard_restore(g1, true, false, true) || !c.on_vm_exited(g1, false) {
            report.ok = false;
            return report;
        }
        let GpuServiceAcquireOutcome::SpawnNew(g2) = c.acquire_host_vr(false, false) else {
            report.ok = false;
            return report;
        };
        report.spawn_cycles += 1;
        if !matches!(c.begin_bar1_probe(g2, true), Bar1ProbeStart::Probing { .. })
            || c.on_hello_and_verify_bar1(
                g2,
                Some(0xE000_0000),
                raw_bar1.clone(),
                console.phys_base,
                reserved,
                check_ok,
            )
            .is_none()
            || !c.bar1().host_bar1_allowed()
            || c.assert_invariants().is_err()
        {
            report.ok = false;
            return report;
        }
        // Delayed stale release from g1 must be ignored and leave g2 + BAR1 untouched!
        let stale = c.release_venus(g1);
        if stale.matched_instance || !c.bar1().host_bar1_allowed() || c.assert_invariants().is_err()
        {
            report.ok = false;
            return report;
        }
        report.stale_releases_ignored += 1;
        report.directed_cases_passed += 1;
    }

    // Case 3: Early cancellation before BAR1 probe never touches BAR1 or FLR.
    {
        let mut c = GpuServiceBar1Coordinator::new();
        let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
            report.ok = false;
            return report;
        };
        report.spawn_cycles += 1;
        let rel = c.release_venus(g1);
        if !rel.started_stopping
            || c.begin_bar1_probe(g1, true) != Bar1ProbeStart::CancelledBeforeProbe
            || !matches!(c.bar1().state(), Bar1AccessState::HostOwned)
            || !c.bar1().host_bar1_allowed()
        {
            report.ok = false;
            return report;
        }
        let _ = c.on_vm_exited(g1, false);
        if c.assert_invariants().is_err() {
            report.ok = false;
            return report;
        }
        report.directed_cases_passed += 1;
    }

    // Case 4: 1,024-step deterministic multi-actor interleaving stress (2 Venus apps, host CranVR,
    // compute worker card, stop_idle, VM probe/verify/teardown/FLR, and stale release injection).
    let mut c = GpuServiceBar1Coordinator::new();
    let mut app_a: Option<u64> = None;
    let mut app_b: Option<u64> = None;
    let mut vr: Option<u64> = None;
    let mut card: Option<u64> = None;
    let mut stale_gen: Option<u64> = None;
    let mut spawned_vm: Option<u64> = None;
    let mut probed = false;
    let mut rng = 0xC4A0_BA21_9E37_79B9u64;

    for _ in 0..1_024u32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let op = ((rng >> 32) as usize) % 12;
        match op {
            0 => {
                if app_a.is_none() {
                    match c.acquire_venus(false, false) {
                        GpuServiceAcquireOutcome::SpawnNew(id) => {
                            app_a = Some(id);
                            spawned_vm = Some(id);
                            probed = false;
                            report.spawn_cycles += 1;
                        }
                        GpuServiceAcquireOutcome::Reuse(id) => app_a = Some(id),
                        GpuServiceAcquireOutcome::Wait => report.wait_yields_enforced += 1,
                        GpuServiceAcquireOutcome::Reject(_) => {}
                    }
                } else if let Some(id) = app_a.take() {
                    stale_gen = Some(id);
                    let _ = c.release_venus(id);
                }
            }
            1 => {
                if app_b.is_none() {
                    match c.acquire_venus(false, false) {
                        GpuServiceAcquireOutcome::SpawnNew(id) => {
                            app_b = Some(id);
                            spawned_vm = Some(id);
                            probed = false;
                            report.spawn_cycles += 1;
                        }
                        GpuServiceAcquireOutcome::Reuse(id) => app_b = Some(id),
                        GpuServiceAcquireOutcome::Wait => report.wait_yields_enforced += 1,
                        GpuServiceAcquireOutcome::Reject(_) => {}
                    }
                } else if let Some(id) = app_b.take() {
                    let _ = c.release_venus(id);
                }
            }
            2 => {
                if vr.is_none() {
                    match c.acquire_host_vr(false, false) {
                        GpuServiceAcquireOutcome::SpawnNew(id) => {
                            vr = Some(id);
                            spawned_vm = Some(id);
                            probed = false;
                            report.spawn_cycles += 1;
                        }
                        GpuServiceAcquireOutcome::Reuse(id) => vr = Some(id),
                        GpuServiceAcquireOutcome::Wait => report.wait_yields_enforced += 1,
                        GpuServiceAcquireOutcome::Reject(_) => {}
                    }
                } else if let Some(id) = vr.take() {
                    let live = (rng & 1) != 0;
                    let _ = c.release_host_vr(id, live);
                }
            }
            3 => {
                if let Some(id) = spawned_vm {
                    c.on_host_nvenc_drained(id);
                }
            }
            4 => {
                if card.is_none() {
                    if let Ok(id) = c.card_enter() {
                        card = Some(id);
                    }
                } else if let Some(id) = card.take() {
                    let _ = c.card_leave(id);
                }
            }
            5 => {
                let _ = c.stop_idle((rng & 2) != 0);
            }
            6 => {
                if let Some(id) = spawned_vm
                    && !probed
                {
                    match c.begin_bar1_probe(id, true) {
                        Bar1ProbeStart::Probing { .. } => probed = true,
                        Bar1ProbeStart::CancelledBeforeProbe => {
                            let _ = c.on_vm_exited(id, false);
                            spawned_vm = None;
                        }
                        _ => {}
                    }
                }
            }
            7 => {
                if let Some(id) = spawned_vm
                    && probed
                {
                    let _ = c.on_hello_and_verify_bar1(
                        id,
                        Some(0xE000_0000),
                        raw_bar1.clone(),
                        console.phys_base,
                        reserved,
                        check_ok,
                    );
                }
            }
            8 => {
                if let Some(id) = spawned_vm
                    && c.service()
                        .is_some_and(|s| s.instance_id == id && s.stopping)
                {
                    c.on_inner_guard_drop(id);
                    let _ = c.on_outer_guard_restore(id, true, false, true);
                    let _ = c.on_vm_exited(id, false);
                    spawned_vm = None;
                    probed = false;
                    if card == Some(id) {
                        card = None;
                    }
                }
            }
            9 => {
                // Inject delayed stale release/exit from a previous generation.
                if let Some(old_id) = stale_gen {
                    let r1 = c.release_venus(old_id);
                    let r2 = c.release_host_vr(old_id, true);
                    let r3 = c.card_leave(old_id);
                    if !r1.matched_instance && !r2.matched_instance && !r3.matched_instance {
                        report.stale_releases_ignored += 1;
                    }
                }
            }
            10 => {
                if let Some(id) = spawned_vm
                    && probed
                    && (rng & 4) != 0
                {
                    let _ = c.on_bar1_changed(id, raw_bar1.clone());
                }
            }
            _ => {
                // Simulate spontaneous VM crash + clean FLR teardown.
                if let Some(id) = spawned_vm
                    && (rng & 7) == 0
                {
                    c.on_inner_guard_drop(id);
                    let _ = c.on_outer_guard_restore(id, true, false, true);
                    let _ = c.on_vm_exited(id, true);
                    spawned_vm = None;
                    probed = false;
                    if card == Some(id) {
                        card = None;
                    }
                }
            }
        }
        report.interleaving_steps += 1;
        if c.assert_invariants().is_err() {
            report.ok = false;
            report.stranded_teardown_count += 1;
            break;
        }
    }

    report
}

/// Live host framebuffer and GPU-service slot snapshot evaluated by `/gpu/service/bar1_race_selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1SelftestLiveProbe {
    pub selftest_ok: bool,
    pub writes_allowed: bool,
    pub teardown_suspended: bool,
    pub slot_busy: bool,
    pub service_resident_alive: bool,
    pub shift_bytes: u64,
    pub top_shadow: Option<u32>,
    pub top_pixel: Option<u32>,
    pub mid_shadow: Option<u32>,
    pub mid_pixel: Option<u32>,
}

/// Result of evaluating live BAR1 parity and GPU-service slot health on both unshifted (QEMU) and
/// GSP-shifted resident-service bare-metal NVIDIA displays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1SelftestLiveVerdict {
    pub pixels_match: bool,
    pub slot_healthy: bool,
    pub ok: bool,
}

/// Evaluates `/gpu/service/bar1_race_selftest` live health fail-closed across both unshifted
/// framebuffers (`shift_bytes == 0`, idle slot) and NVIDIA GSP-shifted BAR1 displays where the
/// top probe scanline lies below `shift_bytes` (`top_pixel == None`) and a healthy display-owning
/// service stays resident (`slot_busy == true && service_resident_alive == true`).
pub const fn evaluate_bar1_selftest_live_health(
    probe: &Bar1SelftestLiveProbe,
) -> Bar1SelftestLiveVerdict {
    let mid_ok = match (probe.mid_shadow, probe.mid_pixel) {
        (Some(s), Some(p)) => s == p,
        _ => false,
    };
    let top_ok = if probe.shift_bytes == 0 {
        match (probe.top_shadow, probe.top_pixel) {
            (Some(s), Some(p)) => s == p,
            _ => false,
        }
    } else {
        match (probe.top_shadow, probe.top_pixel) {
            (_, None) => true,
            (Some(s), Some(p)) => s == p,
            (None, Some(_)) => false,
        }
    };
    let pixels_match = probe.writes_allowed && mid_ok && top_ok;
    let slot_healthy = !probe.slot_busy || probe.service_resident_alive;
    let ok = probe.selftest_ok
        && !probe.teardown_suspended
        && slot_healthy
        && probe.writes_allowed
        && pixels_match;
    Bar1SelftestLiveVerdict {
        pixels_match,
        slot_healthy,
        ok,
    }
}
