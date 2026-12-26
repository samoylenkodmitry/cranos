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
