#![forbid(unsafe_code)]
//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) Pass-3 hot-path data structures,
//! zero-`core::fmt` inline formatters, MSI/MSI-X slot reconciliation, PCI capability parsing,
//! page-walk chunking, and HDA codec setup helpers for `svm_uefi*`, `pci_passthrough`, `hda`,
//! and `xhci`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::kernel_cfg_winbase_hotpath::{
    UefiProcessorsStatusView, write_uefi_processors_status_json_into,
};
use crate::kernel_mmio_snap_tls_hotpath::write_stored_guest_describe_into;
use crate::pci_passthrough::{
    MsiCapSpec, MsixCapSpec, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PciAddress,
};
use crate::windows_container::CORES_FOR_MORE;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const DEC_PAIRS: [u8; 200] = *b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

struct StackWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflowed: bool,
}

impl<'a> StackWriter<'a> {
    #[inline(always)]
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            overflowed: false,
        }
    }

    #[inline(always)]
    fn push_bytes(&mut self, src: &[u8]) {
        if self.overflowed {
            return;
        }
        let end = self.pos + src.len();
        if end > self.buf.len() {
            self.overflowed = true;
            return;
        }
        self.buf[self.pos..end].copy_from_slice(src);
        self.pos = end;
    }

    #[inline(always)]
    fn push_u64_dec(&mut self, mut n: u64) {
        if self.overflowed {
            return;
        }
        if n < 10 {
            if self.pos < self.buf.len() {
                self.buf[self.pos] = b'0' + n as u8;
                self.pos += 1;
            } else {
                self.overflowed = true;
            }
            return;
        }
        if n < 100 {
            let idx = (n as usize) * 2;
            self.push_bytes(&DEC_PAIRS[idx..idx + 2]);
            return;
        }
        let mut tmp = [0u8; 20];
        let mut p = 20usize;
        while n >= 100 {
            let rem = (n % 100) as usize * 2;
            n /= 100;
            p -= 2;
            tmp[p] = DEC_PAIRS[rem];
            tmp[p + 1] = DEC_PAIRS[rem + 1];
        }
        if n < 10 {
            p -= 1;
            tmp[p] = b'0' + n as u8;
        } else {
            let rem = (n as usize) * 2;
            p -= 2;
            tmp[p] = DEC_PAIRS[rem];
            tmp[p + 1] = DEC_PAIRS[rem + 1];
        }
        self.push_bytes(&tmp[p..]);
    }

    #[inline]
    fn push_json_escaped(&mut self, s: &str) {
        let bytes = s.as_bytes();
        // Fast path: most status strings are plain printable ASCII without `"` or `\`.
        if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
            self.push_bytes(bytes);
            return;
        }
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            let rep: Option<&[u8]> = match b {
                b'"' => Some(b"\\\""),
                b'\\' => Some(b"\\\\"),
                b'\n' => Some(b"\\n"),
                b'\r' => Some(b"\\r"),
                b'\t' => Some(b"\\t"),
                0x08 => Some(b"\\b"),
                0x0C => Some(b"\\f"),
                0..=0x1F => {
                    if start < i {
                        self.push_bytes(&bytes[start..i]);
                    }
                    let seq = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX_LOWER[(b >> 4) as usize],
                        HEX_LOWER[(b & 0x0F) as usize],
                    ];
                    self.push_bytes(&seq);
                    start = i + 1;
                    i += 1;
                    continue;
                }
                _ => None,
            };
            if let Some(esc) = rep {
                if start < i {
                    self.push_bytes(&bytes[start..i]);
                }
                self.push_bytes(esc);
                start = i + 1;
            }
            i += 1;
        }
        if start < bytes.len() {
            self.push_bytes(&bytes[start..]);
        }
    }

    #[inline(always)]
    fn finish_str(&self) -> Option<&str> {
        if self.overflowed {
            None
        } else {
            core::str::from_utf8(&self.buf[..self.pos]).ok()
        }
    }
}

// ============================================================================
// 1. Zero-Copy Stack Formatters, Page-Walk & Hex Helpers
// ============================================================================

/// Formats the canonical alphabetical-key `"processors"` JSON object directly into caller-owned
/// `buf` with zero `core::fmt` dispatch and zero heap allocations for normal payloads, returning
/// `Ok(len)` when `buf[..len]` holds valid UTF-8 JSON or `Err(heap)` when it exceeds `buf.len()`.
#[inline]
pub fn format_uefi_processors_status_json_into_stack(
    buf: &mut [u8],
    view: &UefiProcessorsStatusView<'_>,
) -> Result<usize, String> {
    if view.preparation.len() <= 96 {
        let mut w = StackWriter::new(buf);
        w.push_bytes(b"{\"count\":");
        match view.count {
            Some(n) => w.push_u64_dec(n as u64),
            None => w.push_bytes(b"null"),
        }
        w.push_bytes(b",\"lock_wait_us\":");
        w.push_u64_dec(view.lock_wait_us);
        w.push_bytes(b",\"lock_waits\":");
        w.push_u64_dec(view.lock_waits);
        w.push_bytes(b",\"longest_lock_wait_us\":");
        w.push_u64_dec(view.longest_lock_wait_us);
        w.push_bytes(b",\"next\":");
        w.push_u64_dec(view.next as u64);
        w.push_bytes(b",\"preparation\":\"");
        w.push_json_escaped(view.preparation);
        w.push_bytes(b"\",\"setting\":");
        w.push_u64_dec(view.setting as u64);
        w.push_bytes(b",\"stored\":");
        match view.stored {
            Some(n) => w.push_u64_dec(n as u64),
            None => w.push_bytes(b"null"),
        }
        w.push_bytes(b",\"too_few_cores\":\"");
        if view.setting > 1 && view.guest_aps < CORES_FOR_MORE {
            w.push_bytes(b"this computer has ");
            match view.guest_aps {
                0 => w.push_bytes(b"no core"),
                1 => w.push_bytes(b"one core"),
                n => {
                    w.push_u64_dec(n as u64);
                    w.push_bytes(b" cores");
                }
            }
            w.push_bytes(b" for containers, so Windows gets one processor and not ");
            w.push_u64_dec(view.setting as u64);
        }
        w.push_bytes(b"\"}");
        if !w.overflowed {
            return Ok(w.pos);
        }
    }
    let mut heap = String::with_capacity(240 + view.preparation.len());
    write_uefi_processors_status_json_into(&mut heap, view);
    Err(heap)
}

/// Formats the canonical alphabetical-key `"processors"` JSON object on a 384-byte stack buffer
/// with zero `core::fmt` dispatch and zero heap allocations for normal payloads, passing the
/// resulting `&str` directly to `f` (falling back seamlessly to a single-allocation `String` if
/// the payload exceeds 384 bytes). Matches `write_uefi_processors_status_json_fmt` byte-for-byte.
#[inline]
pub fn with_uefi_processors_status_json<R>(
    view: &UefiProcessorsStatusView<'_>,
    f: impl FnOnce(&str) -> R,
) -> R {
    let mut buf = [0u8; 384];
    match format_uefi_processors_status_json_into_stack(&mut buf, view) {
        Ok(len) => f(core::str::from_utf8(&buf[..len]).unwrap_or("")),
        Err(heap) => f(&heap),
    }
}

/// Formats `StoredGuest::describe()` on a 160-byte stack buffer with zero heap allocations for
/// normal disk tags and passes the borrowed `&str` directly to `f` (falling back seamlessly to a
/// single-allocation `String` if `disk_rev_tag` is unusually long).
#[inline]
pub fn with_stored_guest_describe<R>(
    processors: usize,
    ram_chunks_2m: usize,
    total_mem_mib: u32,
    changed_pages_4k: usize,
    disk_rev_tag: &str,
    f: impl FnOnce(&str) -> R,
) -> R {
    if disk_rev_tag.len() <= 80 {
        let mut buf = [0u8; 160];
        let mut w = StackWriter::new(&mut buf);
        w.push_u64_dec(processors as u64);
        w.push_bytes(b" processors, ");
        w.push_u64_dec(ram_chunks_2m.saturating_mul(2) as u64);
        w.push_bytes(b" MiB of ");
        w.push_u64_dec(u64::from(total_mem_mib));
        w.push_bytes(b" MiB RAM, ");
        w.push_u64_dec((changed_pages_4k / 256) as u64);
        w.push_bytes(b" MiB changed on the disk ");
        w.push_bytes(disk_rev_tag.as_bytes());
        if let Some(s) = w.finish_str() {
            return f(s);
        }
    }
    let mut heap = String::with_capacity(80 + disk_rev_tag.len());
    write_stored_guest_describe_into(
        &mut heap,
        processors,
        ram_chunks_2m,
        total_mem_mib,
        changed_pages_4k,
        disk_rev_tag,
    );
    f(&heap)
}

/// Returns `true` when a UEFI guest `shutdown_reason` represents an expected non-error exit,
/// allowing callers to skip cloning `shutdown_reason` on all normal exits.
#[inline]
pub fn is_normal_uefi_shutdown_reason(reason: &str) -> bool {
    matches!(
        reason,
        "" | "stopped by user" | "timeout" | "ACPI S5 shutdown"
    )
}

/// Computes the largest contiguous byte length starting at linear address `va` that stays within
/// the same 4 KiB page and does not exceed `remaining`. Returns `0` when `remaining == 0`.
#[inline]
pub const fn next_page_chunk_len(va: u64, remaining: usize) -> usize {
    if remaining == 0 {
        return 0;
    }
    let page_rem = 4096usize - ((va as usize) & 0x0FFF);
    if remaining < page_rem {
        remaining
    } else {
        page_rem
    }
}

/// Clears `out` and appends `bytes` encoded as lowercase hexadecimal ASCII using stack chunking
/// and a single capacity reservation.
#[inline]
pub fn write_hex_lower_bytes_into(out: &mut String, bytes: &[u8]) {
    out.clear();
    if bytes.is_empty() {
        return;
    }
    let needed = bytes.len().saturating_mul(2);
    if out.capacity() < needed {
        out.reserve(needed);
    }
    let mut chunk_buf = [0u8; 64];
    for chunk in bytes.chunks(32) {
        let mut pos = 0usize;
        for &b in chunk {
            chunk_buf[pos] = HEX_LOWER[(b >> 4) as usize];
            chunk_buf[pos + 1] = HEX_LOWER[(b & 0x0F) as usize];
            pos += 2;
        }
        if let Ok(s) = core::str::from_utf8(&chunk_buf[..pos]) {
            out.push_str(s);
        }
    }
}

// ============================================================================
// 2. PCIe Passthrough Capabilities, Inline Allowlist & MSI/MSI-X Reconciler
// ============================================================================

/// Fixed-capacity stack-resident allowlist of host PCI BDF addresses for one GPU slot
/// (`<= 8` functions per PCIe device), avoiding a heap `Vec<PciAddress>` allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlinePciAddrList<const N: usize> {
    items: [PciAddress; N],
    len: usize,
}

impl<const N: usize> Default for InlinePciAddrList<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlinePciAddrList<N> {
    /// Creates an empty stack-resident PCI address list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [PciAddress {
                bus: 0,
                dev: 0,
                func: 0,
            }; N],
            len: 0,
        }
    }

    /// Appends `addr` if capacity remains; returns `false` without mutating on overflow.
    #[inline]
    pub fn push(&mut self, addr: PciAddress) -> bool {
        if self.len >= N {
            return false;
        }
        self.items[self.len] = addr;
        self.len += 1;
        true
    }

    /// Returns `true` when `addr` is present in the allowlist.
    #[inline]
    pub fn contains(&self, addr: &PciAddress) -> bool {
        self.items[..self.len].contains(addr)
    }

    /// Returns the stored slice of allowed PCI addresses.
    #[inline]
    pub fn as_slice(&self) -> &[PciAddress] {
        &self.items[..self.len]
    }

    /// Returns the number of stored PCI addresses.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no PCI addresses are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Parsed PCI MSI and MSI-X capability descriptors extracted from a 256-byte config header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PciInterruptCaps {
    /// First discovered legacy MSI capability, if present and valid.
    pub msi: Option<MsiCapSpec>,
    /// First discovered MSI-X capability, if present and valid.
    pub msix: Option<MsixCapSpec>,
}

/// Parses MSI and MSI-X capabilities from a 256-byte PCI configuration space header with
/// cycle-proof visited-offset bitset detection and strict alignment/bounds checks.
#[inline]
pub fn parse_pci_interrupt_caps(cfg: &[u8; 256]) -> PciInterruptCaps {
    let status = u16::from_le_bytes([cfg[0x06], cfg[0x07]]);
    if (status & (1 << 4)) == 0 {
        return PciInterruptCaps::default();
    }
    let mut caps = PciInterruptCaps::default();
    let mut visited = [0u64; 4];
    let mut ptr = cfg[0x34] & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 || (ptr as usize) + 4 > 256 {
            break;
        }
        let word = (ptr >> 6) as usize;
        let bit = 1u64 << (ptr & 63);
        if (visited[word] & bit) != 0 {
            break;
        }
        visited[word] |= bit;

        let idx = ptr as usize;
        let id = cfg[idx];
        let next = cfg[idx + 1] & 0xFC;
        if id == PCI_CAP_ID_MSI && caps.msi.is_none() {
            let ctrl = u16::from_le_bytes([cfg[idx + 2], cfg[idx + 3]]);
            caps.msi = Some(MsiCapSpec {
                cap_offset: ptr,
                is_64bit: (ctrl & (1 << 7)) != 0,
                per_vector_masking: (ctrl & (1 << 8)) != 0,
                max_vectors_log2: ((ctrl >> 1) & 0x07) as u8,
            });
        } else if id == PCI_CAP_ID_MSIX && caps.msix.is_none() && idx + 12 <= 256 {
            let ctrl = u16::from_le_bytes([cfg[idx + 2], cfg[idx + 3]]);
            let table_reg =
                u32::from_le_bytes([cfg[idx + 4], cfg[idx + 5], cfg[idx + 6], cfg[idx + 7]]);
            let pba_reg =
                u32::from_le_bytes([cfg[idx + 8], cfg[idx + 9], cfg[idx + 10], cfg[idx + 11]]);
            caps.msix = Some(MsixCapSpec {
                cap_offset: ptr,
                table_size: (ctrl & 0x07FF) + 1,
                table_bar: (table_reg & 0x07) as u8,
                table_offset: table_reg & !0x07,
                pba_bar: (pba_reg & 0x07) as u8,
                pba_offset: pba_reg & !0x07,
            });
        }
        if caps.msi.is_some() && caps.msix.is_some() {
            break;
        }
        if next == 0 || next == ptr {
            break;
        }
        ptr = next;
    }
    caps
}

/// Unique key identifying one guest MSI or MSI-X interrupt source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiRouteKey {
    /// Virtual guest PCI function address.
    pub guest_addr: PciAddress,
    /// `None` for legacy MSI; `Some(entry_idx)` for an MSI-X table entry.
    pub entry_idx: Option<u16>,
}

/// Desired active guest MSI / MSI-X route collected before host slot reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesiredMsiRoute {
    /// Guest interrupt source key.
    pub key: MsiRouteKey,
    /// Guest LAPIC vector (`>= 0x20`).
    pub guest_vector: u8,
    /// Guest destination APIC ID / logical mask.
    pub guest_dest: u8,
    /// Whether destination mode is logical (`true`) or physical (`false`).
    pub guest_logical: bool,
}

/// Active host vector slot binding mapping one host GPU MSI slot to a guest interrupt route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiSlotBinding {
    /// Guest interrupt source key.
    pub key: MsiRouteKey,
    /// Guest LAPIC vector (`>= 0x20`).
    pub guest_vector: u8,
    /// Guest destination APIC ID / logical mask.
    pub guest_dest: u8,
    /// Whether destination mode is logical (`true`) or physical (`false`).
    pub guest_logical: bool,
}

const EMPTY_DESIRED_ROUTE: DesiredMsiRoute = DesiredMsiRoute {
    key: MsiRouteKey {
        guest_addr: PciAddress {
            bus: 0,
            dev: 0,
            func: 0,
        },
        entry_idx: None,
    },
    guest_vector: 0,
    guest_dest: 0,
    guest_logical: false,
};

/// Stack-first collection of desired MSI / MSI-X routes (zero heap allocation up to `N` routes,
/// spilling lazily to `Vec` only if an unusually large MSI-X table has more than `N` active routes).
pub struct InlineDesiredMsiRoutes<const N: usize> {
    inline: [DesiredMsiRoute; N],
    inline_len: usize,
    spill: Vec<DesiredMsiRoute>,
}

impl<const N: usize> Default for InlineDesiredMsiRoutes<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlineDesiredMsiRoutes<N> {
    /// Creates an empty stack-resident route collection.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [EMPTY_DESIRED_ROUTE; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears all routes while preserving any spill allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Appends one active desired route.
    #[inline]
    pub fn push(&mut self, route: DesiredMsiRoute) {
        if !self.spill.is_empty() {
            self.spill.push(route);
            return;
        }
        if self.inline_len < N {
            self.inline[self.inline_len] = route;
            self.inline_len += 1;
        } else {
            self.spill.reserve(N.saturating_add(16));
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(route);
            self.inline_len = 0;
        }
    }

    /// Borrows all collected desired routes.
    #[inline]
    pub fn as_slice(&self) -> &[DesiredMsiRoute] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Returns `true` when storage remains completely on the stack.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }
}

/// Reconciles `slots` (`SLOTS <= 32`) against `desired` active routes while preserving exact slot
/// indices and pending latches for unchanged routes.
///
/// Returns a bitmask of host slots (`bit s == 1`) whose pending host interrupt latch MUST be
/// drained/cleared because the slot was retired, re-vectored/re-targeted, or newly assigned.
#[inline]
pub fn reconcile_msi_slot_bindings<const SLOTS: usize>(
    slots: &mut [Option<MsiSlotBinding>; SLOTS],
    desired: &[DesiredMsiRoute],
) -> u32 {
    let limit = SLOTS.min(32);
    let mut clear_pending_mask = 0u32;
    let mut free_mask = 0u32;
    let mut matched_desired = 0u64;

    // Phase 1: keep unchanged routes in-place; update re-vectored routes and free retired ones.
    for (slot, entry) in slots.iter_mut().enumerate().take(limit) {
        let Some(existing) = *entry else {
            free_mask |= 1u32 << slot;
            continue;
        };
        if let Some(d_idx) = desired.iter().position(|r| r.key == existing.key) {
            if d_idx < 64 {
                matched_desired |= 1u64 << d_idx;
            }
            let r = desired[d_idx];
            if r.guest_vector != existing.guest_vector
                || r.guest_dest != existing.guest_dest
                || r.guest_logical != existing.guest_logical
            {
                clear_pending_mask |= 1u32 << slot;
                *entry = Some(MsiSlotBinding {
                    key: existing.key,
                    guest_vector: r.guest_vector,
                    guest_dest: r.guest_dest,
                    guest_logical: r.guest_logical,
                });
            }
        } else {
            clear_pending_mask |= 1u32 << slot;
            *entry = None;
            free_mask |= 1u32 << slot;
        }
    }

    if free_mask == 0 {
        return clear_pending_mask;
    }

    // Phase 2: bind newly enabled routes into free slots using O(1) trailing-zero selection.
    let all_mask = if limit == 32 {
        u32::MAX
    } else {
        (1u32 << limit) - 1
    };
    for (d_idx, &r) in desired.iter().enumerate() {
        if d_idx < 64 && (matched_desired & (1u64 << d_idx)) != 0 {
            continue;
        }
        // Guard against duplicate keys in `desired` or routes beyond index 63 already bound.
        let mut occupied = all_mask & !free_mask;
        let mut already_bound = false;
        while occupied != 0 {
            let s = occupied.trailing_zeros() as usize;
            occupied &= occupied - 1;
            if let Some(b) = slots[s]
                && b.key == r.key
            {
                already_bound = true;
                break;
            }
        }
        if already_bound {
            continue;
        }
        if free_mask == 0 {
            break;
        }
        let free_slot = free_mask.trailing_zeros() as usize;
        free_mask &= free_mask - 1;
        clear_pending_mask |= 1u32 << free_slot;
        slots[free_slot] = Some(MsiSlotBinding {
            key: r.key,
            guest_vector: r.guest_vector,
            guest_dest: r.guest_dest,
            guest_logical: r.guest_logical,
        });
    }

    clear_pending_mask
}

/// Finds the active host vector slot index bound to `key`, if any.
#[inline]
pub fn find_msi_slot<const SLOTS: usize>(
    slots: &[Option<MsiSlotBinding>; SLOTS],
    key: MsiRouteKey,
) -> Option<usize> {
    slots
        .iter()
        .position(|slot| slot.is_some_and(|b| b.key == key))
}

// ============================================================================
// 3. Intel HDA Setup Verb Inline Buffer & Amplifier Gain Helpers (`hda.rs`)
// ============================================================================

/// Stack-first storage for answered Intel HDA codec setup `(nid, verb_payload)` pairs replayed
/// after a controller link reset. Holds up to 64 verbs completely on the stack (covering normal
/// analog speaker + headphone + mic codec paths with zero heap allocation) and spills lazily to
/// `Vec` only for unusually large multi-codec graphs.
pub struct HdaSetupVerbBuf {
    inline: [(u8, u32); 64],
    inline_len: usize,
    spill: Vec<(u8, u32)>,
}

impl Default for HdaSetupVerbBuf {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HdaSetupVerbBuf {
    /// Creates an empty stack-resident HDA codec verb buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [(0, 0); 64],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends one answered `(nid, payload)` codec setup verb.
    #[inline]
    pub fn push(&mut self, nid: u8, payload: u32) {
        if !self.spill.is_empty() {
            self.spill.push((nid, payload));
            return;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (nid, payload);
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 32);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push((nid, payload));
            self.inline_len = 0;
        }
    }

    /// Borrows all recorded `(nid, payload)` setup verbs in exact replay order.
    #[inline]
    pub fn as_slice(&self) -> &[(u8, u32)] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Returns the `(nid, payload)` pair at `index`, if within bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<(u8, u32)> {
        self.as_slice().get(index).copied()
    }

    /// Returns total recorded verb count.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when no setup verbs are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when storage remains completely on the stack.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }

    /// Clears all stored verbs while retaining spill capacity if already spilled.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }
}

/// Computes the 7-bit HDA amplifier gain step (`0..=0x7F`) from an HDA Amplifier Capabilities
/// register value (`amp_cap`), matching `HdaController::amp_gain_step` bit-for-bit.
#[inline]
pub const fn hda_amp_gain_step_from_cap(amp_cap: u32, prefer_mid: bool) -> u32 {
    let nsteps = (amp_cap >> 8) & 0x7F;
    let offset = amp_cap & 0x7F;
    let raw = if nsteps == 0 {
        0
    } else if offset > 0 {
        if offset < nsteps { offset } else { nsteps }
    } else if prefer_mid {
        nsteps / 2
    } else {
        0
    };
    if raw > 0x7F { 0x7F } else { raw }
}

/// Maps a percentage volume (`0..=100`, clamped) onto an HDA DAC hardware amplifier step
/// (`0..=min(nsteps, 0x7F)`) without overflow.
#[inline]
pub const fn hda_dac_volume_gain_step(nsteps: u32, volume_pct: u32) -> u32 {
    if nsteps == 0 {
        return 0;
    }
    let clamped_steps = if nsteps > 0x7F { 0x7F } else { nsteps };
    let clamped_pct = if volume_pct > 100 { 100 } else { volume_pct };
    let gain = (clamped_steps * clamped_pct) / 100;
    if gain > clamped_steps {
        clamped_steps
    } else {
        gain
    }
}
