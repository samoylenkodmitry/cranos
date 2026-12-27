#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers shared by CranOS bare-metal
//! host/guest bridges, input/sandbox paths, network listeners/guests, lock screen, and
//! worker teams (`win_agent_host`, `input`, `sandbox`, `xhci/storage`, `net/listener`,
//! `net/guest`, `guest_volume`, `lock_screen`, `pal`, `llm_worker`).

use alloc::vec::Vec;

use crate::win_lifecycle::{RequestId, RunId, WindowContinuityProof};

// ============================================================================
// Ring Queue Arithmetic & US Keyboard HID Lookup Table (`input.rs`)
// ============================================================================

/// Returns the next index in a ring buffer of length `cap` without integer division.
#[inline]
pub const fn ring_next(idx: usize, cap: usize) -> usize {
    let next = idx + 1;
    if next >= cap { 0 } else { next }
}

/// Returns the previous index in a ring buffer of length `cap` without integer division.
#[inline]
pub const fn ring_prev(idx: usize, cap: usize) -> usize {
    if idx == 0 { cap - 1 } else { idx - 1 }
}

/// Returns occupied slot count `(tail - head) mod cap` without integer division.
#[inline]
pub const fn ring_len(head: usize, tail: usize, cap: usize) -> usize {
    if tail >= head {
        tail - head
    } else {
        tail + cap - head
    }
}

const fn build_us_ascii_hid_lut() -> [u8; 128] {
    let mut lut = [0u8; 128];
    let mut i = 0u8;
    while i < 26 {
        let usage = 0x04 + i;
        lut[(b'a' + i) as usize] = usage;
        lut[(b'A' + i) as usize] = usage;
        i += 1;
    }
    let digits_unshifted = b"1234567890";
    let digits_shifted = b"!@#$%^&*()";
    let mut d = 0usize;
    while d < 10 {
        let usage = 0x1E + d as u8;
        lut[digits_unshifted[d] as usize] = usage;
        lut[digits_shifted[d] as usize] = usage;
        d += 1;
    }
    lut[b' ' as usize] = 0x2C;
    lut[b'-' as usize] = 0x2D;
    lut[b'_' as usize] = 0x2D;
    lut[b'=' as usize] = 0x2E;
    lut[b'+' as usize] = 0x2E;
    lut[b'[' as usize] = 0x2F;
    lut[b'{' as usize] = 0x2F;
    lut[b']' as usize] = 0x30;
    lut[b'}' as usize] = 0x30;
    lut[b'\\' as usize] = 0x31;
    lut[b'|' as usize] = 0x31;
    lut[b';' as usize] = 0x33;
    lut[b':' as usize] = 0x33;
    lut[b'\'' as usize] = 0x34;
    lut[b'"' as usize] = 0x34;
    lut[b'`' as usize] = 0x35;
    lut[b'~' as usize] = 0x35;
    lut[b',' as usize] = 0x36;
    lut[b'<' as usize] = 0x36;
    lut[b'.' as usize] = 0x37;
    lut[b'>' as usize] = 0x37;
    lut[b'/' as usize] = 0x38;
    lut[b'?' as usize] = 0x38;
    lut
}

const US_ASCII_HID_LUT: [u8; 128] = build_us_ascii_hid_lut();

/// Resolves the first USB HID keyboard usage code matching ASCII character `c` on the US
/// layout in O(1), returning `None` for unmapped characters or non-ASCII codepoints.
#[inline]
pub fn us_ascii_hid_usage(c: char) -> Option<u8> {
    if !c.is_ascii() {
        return None;
    }
    let usage = US_ASCII_HID_LUT[c as usize];
    (usage != 0).then_some(usage)
}

// ============================================================================
// WinAgent Reconnect Stack Scratch Helper (`win_agent_host.rs`)
// ============================================================================

/// Inline stack capacity for `AgentFrame::Hello` reconnect proofs and receipts before spilling.
pub const WIN_AGENT_INLINE_RECONNECT: usize = 32;

const EMPTY_PROOF: WindowContinuityProof = WindowContinuityProof {
    hwnd: 0,
    pid: 0,
    process_create_time_100ns: 0,
    win_token_prop: 0,
};

/// Projects raw `(u64, WindowContinuityProof)` and `u64` reconnect vectors into typed
/// `(&[(RunId, WindowContinuityProof)], &[RequestId])` slices on the stack with zero heap
/// allocations when both counts fit within [`WIN_AGENT_INLINE_RECONNECT`].
pub fn with_reconnect_proofs_and_receipts<R>(
    live_windows: &[(u64, WindowContinuityProof)],
    completed_receipts: &[u64],
    f: impl FnOnce(&[(RunId, WindowContinuityProof)], &[RequestId]) -> R,
) -> R {
    let mut stack_proofs = [(RunId(0), EMPTY_PROOF); WIN_AGENT_INLINE_RECONNECT];
    let mut spill_proofs = Vec::new();
    let proofs: &[(RunId, WindowContinuityProof)] =
        if live_windows.len() <= WIN_AGENT_INLINE_RECONNECT {
            for (dst, &(rid, proof)) in stack_proofs.iter_mut().zip(live_windows.iter()) {
                *dst = (RunId(rid), proof);
            }
            &stack_proofs[..live_windows.len()]
        } else {
            spill_proofs.reserve(live_windows.len());
            for &(rid, proof) in live_windows {
                spill_proofs.push((RunId(rid), proof));
            }
            &spill_proofs
        };

    let mut stack_receipts = [RequestId(0); WIN_AGENT_INLINE_RECONNECT];
    let mut spill_receipts = Vec::new();
    let receipts: &[RequestId] = if completed_receipts.len() <= WIN_AGENT_INLINE_RECONNECT {
        for (dst, &req_id) in stack_receipts.iter_mut().zip(completed_receipts.iter()) {
            *dst = RequestId(req_id);
        }
        &stack_receipts[..completed_receipts.len()]
    } else {
        spill_receipts.reserve(completed_receipts.len());
        for &req_id in completed_receipts {
            spill_receipts.push(RequestId(req_id));
        }
        &spill_receipts
    };

    f(proofs, receipts)
}

// ============================================================================
// Ring-3 Sandbox 64-Byte Cacheline Non-Zero Scanner (`sandbox.rs`)
// ============================================================================

/// Scans `qwords` in 8-qword (`64-byte`) cacheline chunks and appends up to `max`
/// `(byte_offset, value)` pairs of non-zero words into `out`, lazily reserving capacity only
/// when the first non-zero word is observed.
pub fn scan_nonzero_qwords_first_n(qwords: &[u64], max: usize, out: &mut Vec<(usize, u64)>) {
    out.clear();
    if max == 0 {
        return;
    }
    let (chunks, tail) = qwords.as_chunks::<8>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        if (chunk[0] | chunk[1] | chunk[2] | chunk[3] | chunk[4] | chunk[5] | chunk[6] | chunk[7])
            == 0
        {
            continue;
        }
        let base = chunk_idx * 8;
        for (lane, &val) in chunk.iter().enumerate() {
            if val != 0 {
                if out.is_empty() && out.capacity() < max {
                    out.reserve(max);
                }
                out.push(((base + lane) * 8, val));
                if out.len() >= max {
                    return;
                }
            }
        }
    }
    let tail_base = chunks.len() * 8;
    for (idx, &val) in tail.iter().enumerate() {
        if val != 0 {
            if out.is_empty() && out.capacity() < max {
                out.reserve(max);
            }
            out.push(((tail_base + idx) * 8, val));
            if out.len() >= max {
                return;
            }
        }
    }
}

// ============================================================================
// TCP Segment Parser, Slot Eviction & NewReno State Machine (`net/listener.rs`)
// ============================================================================

/// Zero-copy parsed TCPv4 header and borrowed options/payload slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpSegmentHeader<'a> {
    /// Source TCP port.
    pub src_port: u16,
    /// Destination TCP port.
    pub dst_port: u16,
    /// TCP sequence number (`SEQ`).
    pub seq: u32,
    /// TCP acknowledgment number (`ACK`).
    pub ack_num: u32,
    /// Header length in bytes (`>= 20`).
    pub data_off: usize,
    /// TCP control flags byte.
    pub flags: u8,
    /// Advertised peer receive window before scaling.
    pub peer_wnd: u32,
    /// Raw TCP options bytes (`&tcp[20..data_off]`).
    pub options: &'a [u8],
    /// Borrowed TCP payload slice (`&tcp[data_off..]`).
    pub payload: &'a [u8],
}

/// Validates and borrows fields of a raw TCP segment with zero allocations.
#[inline]
pub fn parse_tcp_segment_header(tcp: &[u8]) -> Option<TcpSegmentHeader<'_>> {
    if tcp.len() < 20 {
        return None;
    }
    let data_off = usize::from(tcp[12] >> 4) * 4;
    if data_off < 20 || data_off > tcp.len() {
        return None;
    }
    Some(TcpSegmentHeader {
        src_port: u16::from_be_bytes([tcp[0], tcp[1]]),
        dst_port: u16::from_be_bytes([tcp[2], tcp[3]]),
        seq: u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]),
        ack_num: u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]),
        data_off,
        flags: tcp[13],
        peer_wnd: u32::from(u16::from_be_bytes([tcp[14], tcp[15]])),
        options: &tcp[20..data_off],
        payload: &tcp[data_off..],
    })
}

/// Selects the lowest-priority connection index for SYN flood / idle pool eviction without
/// intermediate allocations.
pub fn select_best_eviction_candidate<I>(candidates: I) -> Option<usize>
where
    I: IntoIterator<Item = (usize, Option<(u8, u64)>)>,
{
    let mut best: Option<(usize, (u8, u64))> = None;
    for (idx, prio_opt) in candidates {
        let Some(prio) = prio_opt else {
            continue;
        };
        if best.is_none_or(|(_, cur)| prio < cur) {
            best = Some((idx, prio));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Pure RFC 6582 NewReno duplicate-ACK / recovery tracking state matching `net/listener.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewRenoRecoveryState {
    /// Counting consecutive duplicate ACKs (`0..=2`).
    Counting(u8),
    /// Fast retransmit requested starting at `recover_seq`.
    Pending { recover_seq: u32 },
    /// Fast retransmit already emitted for window ending at `recover_seq`.
    Sent { recover_seq: u32 },
}

/// Pure state transition outcome produced by [`evaluate_established_tcp_ack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpAckStep {
    /// Entire `tx_buf` acknowledged; caller clears buffer and checks `pipeline` dispatch.
    AdvanceClear {
        new_una: u32,
        recovery: NewRenoRecoveryState,
        pipeline: bool,
    },
    /// At least 256 KiB and >= 50% of `tx_buf` acknowledged; caller drains `drain_len` prefix.
    AdvanceDrain {
        new_una: u32,
        drain_len: usize,
        new_tx_sent: usize,
        recovery: NewRenoRecoveryState,
    },
    /// Partial buffer advance below compaction threshold.
    AdvanceKeep {
        new_una: u32,
        new_tx_acked: usize,
        recovery: NewRenoRecoveryState,
    },
    /// Duplicate ACK updated loss-detection state without advancing `our_una`.
    UpdateRecovery(NewRenoRecoveryState),
    /// Out-of-window, pure window-update, or irrelevant ACK.
    Ignored,
}

/// Parameter snapshot passed to [`evaluate_established_tcp_ack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpAckEvalInput {
    /// Earliest unacknowledged local sequence number.
    pub our_una: u32,
    /// Incoming acknowledgment sequence number from peer.
    pub ack_num: u32,
    /// Number of bytes already acknowledged from `tx_buf`.
    pub tx_acked: usize,
    /// Number of bytes transmitted so far from `tx_buf`.
    pub tx_sent: usize,
    /// Total queued byte length of `tx_buf`.
    pub tx_buf_len: usize,
    /// Current NewReno loss-recovery state.
    pub recovery: NewRenoRecoveryState,
    /// Whether the incoming segment carries no payload.
    pub payload_empty: bool,
    /// Incoming TCP control flags byte.
    pub flags: u8,
    /// `TCP_SYN` flag bitmask.
    pub tcp_syn: u8,
    /// `TCP_FIN` flag bitmask.
    pub tcp_fin: u8,
    /// Current scaled peer receive window.
    pub peer_wnd: u32,
    /// Peer receive window prior to parsing this segment.
    pub previous_window: u32,
    /// Incoming TCP sequence number.
    pub seq: u32,
    /// Expected next sequence number from peer.
    pub peer_seq: u32,
    /// Next sequence number to be sent locally.
    pub our_nxt: u32,
    /// Whether an already-buffered HTTP request can immediately pipeline upon drain.
    pub can_pipeline_http: bool,
}

/// Evaluates an incoming `ACK` on an established TCP connection according to RFC 5681 and RFC 6582.
pub const fn evaluate_established_tcp_ack(input: TcpAckEvalInput) -> TcpAckStep {
    let delta = input.ack_num.wrapping_sub(input.our_una) as usize;
    let in_flight = input.tx_sent.saturating_sub(input.tx_acked);
    if delta > 0 && delta <= in_flight {
        let new_acked = input.tx_acked + delta;
        let next_recovery = match input.recovery {
            NewRenoRecoveryState::Pending { recover_seq }
            | NewRenoRecoveryState::Sent { recover_seq }
                if (input.ack_num.wrapping_sub(recover_seq) as i32) < 0
                    && new_acked < input.tx_sent =>
            {
                NewRenoRecoveryState::Pending { recover_seq }
            }
            _ => NewRenoRecoveryState::Counting(0),
        };
        if new_acked == input.tx_buf_len {
            TcpAckStep::AdvanceClear {
                new_una: input.ack_num,
                recovery: next_recovery,
                pipeline: input.can_pipeline_http,
            }
        } else if new_acked >= 262_144 && new_acked * 2 >= input.tx_buf_len {
            TcpAckStep::AdvanceDrain {
                new_una: input.ack_num,
                drain_len: new_acked,
                new_tx_sent: input.tx_sent - new_acked,
                recovery: next_recovery,
            }
        } else {
            TcpAckStep::AdvanceKeep {
                new_una: input.ack_num,
                new_tx_acked: new_acked,
                recovery: next_recovery,
            }
        }
    } else if delta == 0
        && in_flight > 0
        && input.payload_empty
        && (input.flags & (input.tcp_syn | input.tcp_fin)) == 0
        && input.peer_wnd != 0
        && input.peer_wnd == input.previous_window
        && input.seq == input.peer_seq
    {
        if let NewRenoRecoveryState::Counting(count) = input.recovery {
            let next = if count == 2 {
                NewRenoRecoveryState::Pending {
                    recover_seq: input.our_nxt,
                }
            } else {
                NewRenoRecoveryState::Counting(count + 1)
            };
            TcpAckStep::UpdateRecovery(next)
        } else {
            TcpAckStep::Ignored
        }
    } else {
        TcpAckStep::Ignored
    }
}

// ============================================================================
// USB Mass-Storage Arithmetic Helper (`xhci/storage.rs`)
// ============================================================================

/// Computes MiB capacity `(sectors * sector_size) >> 20` cleanly with saturation.
#[inline]
pub const fn xhci_msc_capacity_mib(sectors: u64, sector_size: usize) -> u64 {
    sectors.saturating_mul(sector_size as u64) >> 20
}
