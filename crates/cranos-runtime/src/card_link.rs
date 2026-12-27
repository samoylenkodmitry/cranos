//! The link between CranOS and the worker of the graphics service that owns the queues of the local model
//! (#415 point 117). The worker opens two queues and takes memory of the card through the driver. All work then goes
//! through `card_queue.rs` without the service. `scripts/gpu_service/protocol.h` has the messages.
//!
//! The service holds the shared pages, also when the worker ends. It gives them back after a request of CranOS, and
//! CranOS sends this request after its last use. Each answer is checked. After a wrong one the link is lost.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use crate::card_queue::{QUEUE_BYTES, SharedMemory, is_token};
use crate::gpu_protocol::{
    AllocHostSlotResp, Frame, FrameHeader, FrameRef, InlineWireFrame, MapBlobResp, Opcode,
    ServiceBackingRegions, WireStatus, push_hex_u64_prefixed, validate_host_slot_pfn_runs,
};
use crate::gpu_service::HOST_CARD_GEN;
use crate::iommu_domain::{MAX_READ_WINDOW_PD_PAGES, PAGE_SIZE_2M};
use crate::vulkan::FlatHandleMap;

const PAGE: u64 = 4096;
/// Two queues, then one page for each queue where the driver writes why it stopped.
pub const OPEN_BYTES: u64 = 2 * (QUEUE_BYTES as u64 + PAGE);
/// The place of the message of the driver for queue `queue`.
pub const fn error_at(queue: usize) -> usize {
    2 * QUEUE_BYTES + queue * PAGE as usize
}
/// The most bytes of one shared memory. The service pins no more at a time.
pub const MOST_SHARED: u64 = 64 << 20;
/// Maximum byte length of a read-only IOMMU weights window mapped into the card.
pub const MOST_WINDOW: u64 = (MAX_READ_WINDOW_PD_PAGES as u64) << 30;
/// Chunk size used by the GPU service when mapping a host [`crate::iommu_domain::ReadWindow`] (256 MiB).
pub const WINDOW_CHUNK_BYTES: u64 = 256 << 20;
const MOST_ADDRESS: u64 = 1 << 40;
const QUEUES: u32 = 0;

/// Host wait budget in milliseconds for `CardTake(MemoryKind::Window, bytes)`, scaled by 256 MiB
/// chunk count so multi-gigabyte MoE windows finish asynchronously while Venus keeps rendering.
pub const fn window_timeout_ms(bytes: u64) -> u64 {
    let chunks = if bytes == 0 {
        1
    } else {
        bytes.div_ceil(WINDOW_CHUNK_BYTES)
    };
    let ms = 4_000u64.saturating_add(chunks.saturating_mul(350));
    if ms < 6_000 {
        6_000
    } else if ms > 60_000 {
        60_000
    } else {
        ms
    }
}

/// Host wait budget in milliseconds for `CardGive` of a mapped [`crate::iommu_domain::ReadWindow`].
pub const fn window_give_timeout_ms(bytes: u64) -> u64 {
    let chunks = if bytes == 0 {
        1
    } else {
        bytes.div_ceil(WINDOW_CHUNK_BYTES)
    };
    let ms = 2_000u64.saturating_add(chunks.saturating_mul(200));
    if ms < 3_000 {
        3_000
    } else if ms > 30_000 {
        30_000
    } else {
        ms
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    /// Memory of the card.
    Card,
    /// Memory of the graphics service that the card and CranOS both use.
    Shared,
    /// Read-only host weights exposed through the IOMMU [`crate::iommu_domain::ReadWindow`].
    Window,
}

/// The queues for kernels and for copies.
pub struct OpenCard {
    pub memory: Arc<SharedMemory>,
    /// The card sees the memory here.
    pub address: u64,
    pub tokens: [u32; 2],
    /// The service has no card. A program plays it and computes nothing.
    pub software: bool,
}

pub struct CardMemory {
    pub id: u32,
    /// The card sees the memory here.
    pub address: u64,
    pub bytes: u64,
    pub shared: Option<Arc<SharedMemory>>,
}

pub enum CardAnswer {
    Open(OpenCard),
    Taken(CardMemory),
    Given,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardError {
    /// Another request runs, or somebody still uses the memory.
    Busy,
    NoMemory,
    /// The service cannot open queues for CranOS.
    Unsupported,
    /// The worker or the service has gone.
    Lost,
}

/// Other programs must not get the pages at the same time.
pub enum PageOp<'a> {
    Reserve(u32, &'a [Range<u64>]),
    Release(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Closed,
    Open,
    Lost,
    Dead,
}

#[derive(Clone, Copy)]
enum Want {
    Open,
    Take(MemoryKind, u64),
    Give(u32),
    Close,
}

pub struct CardLink {
    regions: Option<ServiceBackingRegions>,
    state: State,
    leaves: bool,
    seq: u64,
    tx: Option<InlineWireFrame>,
    pending: Option<Want>,
    interrupted: Option<(u64, Opcode)>,
    answer: Option<Result<CardAnswer, CardError>>,
    memory_ids: Vec<u32>,
    memory_index: FlatHandleMap<u64, usize>,
    shared: Vec<(u32, Arc<SharedMemory>)>,
    shared_index: FlatHandleMap<u64, usize>,
}

impl Default for CardLink {
    fn default() -> Self {
        Self::new()
    }
}

impl CardLink {
    pub const fn new() -> Self {
        Self {
            regions: None,
            state: State::Closed,
            leaves: false,
            seq: 0,
            tx: None,
            pending: None,
            interrupted: None,
            answer: None,
            memory_ids: Vec::new(),
            memory_index: FlatHandleMap::new(),
            shared: Vec::new(),
            shared_index: FlatHandleMap::new(),
        }
    }

    /// Pre-allocates internal handle and shared-region tables so steady-state `take`/`give`
    /// cycles perform zero heap allocations.
    pub fn reserve_capacity(&mut self, max_memories: usize, max_shared: usize) {
        self.memory_ids
            .reserve(max_memories.saturating_sub(self.memory_ids.len()));
        self.shared
            .reserve(max_shared.saturating_sub(self.shared.len()));
    }

    /// Returns `true` when `id` currently tracks an active mapped memory handle on this link.
    #[inline]
    pub fn has_live_memory(&self, id: u32) -> bool {
        self.memory_index.contains_key(&u64::from(id))
    }

    /// Number of active mapped memory handles held on this link.
    #[inline]
    pub fn live_memory_count(&self) -> usize {
        self.memory_ids.len()
    }

    /// The memory of the running service.
    pub fn attach(&mut self, regions: ServiceBackingRegions) {
        self.regions = Some(regions);
    }

    pub const fn is_card_frame(header: &FrameHeader) -> bool {
        header.client_generation == HOST_CARD_GEN
    }

    /// The service holds nothing for this link.
    pub fn is_closed(&self) -> bool {
        matches!(self.state, State::Closed | State::Dead) && self.pending.is_none()
    }

    /// The worker answered Open and the caller has not begun leaving.
    pub fn is_open(&self) -> bool {
        self.state == State::Open && !self.leaves
    }

    pub fn is_lost(&self) -> bool {
        matches!(self.state, State::Lost | State::Dead)
    }

    pub fn open(&mut self) -> Result<(), CardError> {
        match self.state {
            State::Closed if self.pending.is_none() && !self.leaves => {
                self.send(Want::Open, Opcode::CardOpen, &[]);
                Ok(())
            }
            State::Dead => Err(CardError::Lost),
            _ => Err(CardError::Busy),
        }
    }

    pub fn take(&mut self, kind: MemoryKind, bytes: u64) -> Result<(), CardError> {
        self.may_send()?;
        let (wire_kind, bytes) = match kind {
            MemoryKind::Card => {
                if bytes == 0 || bytes > MOST_ADDRESS {
                    return Err(CardError::NoMemory);
                }
                (0u64, bytes.next_multiple_of(PAGE))
            }
            MemoryKind::Shared => {
                if bytes == 0 || bytes > MOST_SHARED {
                    return Err(CardError::NoMemory);
                }
                (1u64, bytes.next_multiple_of(PAGE))
            }
            MemoryKind::Window => {
                let page_2m = PAGE_SIZE_2M as u64;
                if bytes == 0 || bytes > MOST_WINDOW || !bytes.is_multiple_of(page_2m) {
                    return Err(CardError::NoMemory);
                }
                (2u64, bytes)
            }
        };
        let mut payload = [0u8; 16];
        payload[0..8].copy_from_slice(&wire_kind.to_le_bytes());
        payload[8..16].copy_from_slice(&bytes.to_le_bytes());
        self.send(Want::Take(kind, bytes), Opcode::CardTake, &payload);
        Ok(())
    }

    /// The card must have ended all work with this memory.
    pub fn give(&mut self, id: u32) -> Result<(), CardError> {
        self.may_send()?;
        let key = u64::from(id);
        if id == QUEUES || !self.memory_index.contains_key(&key) {
            return Err(CardError::Lost);
        }
        if let Some(&s_idx) = self.shared_index.get(&key) {
            let shared = &self.shared[s_idx].1;
            shared.end();
            if !shared.is_free() {
                return Err(CardError::Busy);
            }
        }
        let payload = key.to_le_bytes();
        self.send(Want::Give(id), Opcode::CardGive, &payload);
        Ok(())
    }

    /// The user ends. The link closes after the last use of the shared memory.
    pub fn leave(&mut self) {
        self.leaves = true;
        self.close_when_free();
    }

    /// The answer to the last request. It comes once.
    pub fn answer(&mut self) -> Option<Result<CardAnswer, CardError>> {
        self.answer.take()
    }

    /// The next message for the service.
    pub fn message(&mut self) -> Option<Frame> {
        self.close_when_free();
        self.tx.take().map(InlineWireFrame::into_frame)
    }

    /// Encodes the next outgoing wire message directly into `dst` without heap allocation,
    /// returning the number of wire bytes written, or `None` if no message is queued or `dst` is
    /// smaller than the encoded frame.
    pub fn encode_message_into(&mut self, dst: &mut [u8]) -> Option<usize> {
        self.close_when_free();
        let need = self.tx.as_ref()?.wire_len();
        if dst.len() < need {
            return None;
        }
        let frame = self.tx.take()?;
        Some(frame.write_to_slice(&mut dst[..need]))
    }

    /// Appends the next outgoing wire message directly into `dst` without intermediate payload
    /// allocation, returning `true` when a frame was written.
    pub fn write_message_to_deque(&mut self, dst: &mut VecDeque<u8>) -> bool {
        self.close_when_free();
        let Some(frame) = self.tx.take() else {
            return false;
        };
        frame.write_to_deque(dst);
        true
    }

    pub fn has_message(&mut self) -> bool {
        self.close_when_free();
        self.tx.is_some()
    }

    /// Read-only check for a queued outgoing frame (for lockless TX hints).
    pub fn pending_message(&self) -> bool {
        self.tx.is_some()
    }

    /// Read-only check for any queued frame or unanswered RPC.
    pub fn has_pending_ops(&self) -> bool {
        self.tx.is_some() || self.pending.is_some()
    }

    /// Marks an unanswered request as lost so the caller can leave and close cleanly.
    pub fn timed_out(&mut self) {
        if self.state == State::Dead {
            return;
        }
        self.end_memory();
        self.fail(State::Lost);
        self.tx = None;
        self.close_when_free();
    }

    /// The service has gone. The caller must wait until each memory is free. Then the pages can go to others.
    pub fn service_dead(&mut self) -> Vec<Arc<SharedMemory>> {
        let mut out = Vec::with_capacity(self.shared.len());
        self.service_dead_into(&mut out);
        out
    }

    /// Marks the service dead and drains all live shared-memory handles into `out` without extra
    /// allocation when `out` has capacity.
    pub fn service_dead_into(&mut self, out: &mut Vec<Arc<SharedMemory>>) {
        out.clear();
        self.end_memory();
        self.fail(State::Dead);
        self.tx = None;
        self.leaves = false;
        self.memory_ids.clear();
        self.memory_index.clear();
        self.shared_index.clear();
        out.extend(self.shared.drain(..).map(|(_, shared)| shared));
    }

    /// A message with [`Self::is_card_frame`]. An error says what was wrong with it. The link is lost then.
    pub fn handle(
        &mut self,
        frame: Frame,
        pages: impl FnMut(PageOp) -> Result<(), String>,
    ) -> Result<(), String> {
        self.handle_ref(
            FrameRef {
                header: frame.header,
                payload: &frame.payload,
            },
            pages,
        )
    }

    /// Handles a borrowed [`FrameRef`] directly without copying its payload onto the heap.
    pub fn handle_ref(
        &mut self,
        frame: FrameRef<'_>,
        mut pages: impl FnMut(PageOp) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.state == State::Dead {
            return Ok(());
        }
        let result = self.read(frame, &mut pages);
        if result.is_err() {
            self.end_memory();
            self.fail(State::Lost);
        }
        self.close_when_free();
        result
    }

    fn read(
        &mut self,
        frame: FrameRef<'_>,
        pages: &mut impl FnMut(PageOp) -> Result<(), String>,
    ) -> Result<(), String> {
        let header = frame.header;
        if header.opcode == Opcode::CardLost && header.seq == 0 && frame.payload.is_empty() {
            // It can come after the answer to the close.
            if self.state == State::Open {
                self.end_memory();
                self.fail(State::Lost);
            }
            return Ok(());
        }
        // A late answer to the exact request interrupted by CardLost, consumed once.
        if self.interrupted == Some((header.seq, header.opcode)) {
            self.interrupted = None;
            return Ok(());
        }
        let want = self
            .pending
            .take()
            .filter(|want| header.seq == self.seq && header.opcode == opcode(*want));
        let want = want.ok_or_else(|| err_answer_without_request(header.opcode))?;
        let status = WireStatus::from_u32(header.status_or_flags).unwrap_or(WireStatus::Invalid);
        if status != WireStatus::Ok {
            if !frame.payload.is_empty() || matches!(want, Want::Give(_) | Want::Close) {
                return Err(err_answer_with_status(header.opcode, status));
            }
            self.answer = Some(Err(match status {
                WireStatus::Capacity => CardError::NoMemory,
                WireStatus::Unsupported | WireStatus::Invalid | WireStatus::UnknownClient => {
                    CardError::Unsupported
                }
                _ => CardError::Lost,
            }));
            return Ok(());
        }
        match want {
            Want::Open => {
                let (head, map) = frame
                    .payload
                    .split_at_checked(24)
                    .ok_or("the answer is too short")?;
                let tok_word = number(head, 0);
                let tokens = [tok_word as u32, (tok_word >> 32) as u32];
                let (address, flags) = (number(head, 8), number(head, 16));
                if !tokens.iter().all(|t| is_token(*t)) || tokens[0] == tokens[1] || flags > 1 {
                    return Err(err_invalid_queue_tokens(tokens, flags));
                }
                self.state = State::Open;
                let memory = self.share(QUEUES, address, OPEN_BYTES, map, pages)?;
                self.answer = Some(Ok(CardAnswer::Open(OpenCard {
                    memory,
                    address,
                    tokens,
                    software: flags == 1,
                })));
            }
            Want::Take(kind, bytes) => {
                let (head, map) = frame
                    .payload
                    .split_at_checked(16)
                    .ok_or("the answer is too short")?;
                let (id, address) = (number(head, 0), number(head, 8));
                let id = u32::try_from(id)
                    .ok()
                    .filter(|id| !self.memory_index.contains_key(&u64::from(*id)));
                let id = id.ok_or("the memory has a number that other memory has")?;
                let shared = if kind == MemoryKind::Shared {
                    Some(self.share(id, address, bytes, map, pages)?)
                } else {
                    check_address(address, bytes)?;
                    if !map.is_empty() {
                        return Err(String::from("the answer is too long"));
                    }
                    self.record_memory_id(id);
                    None
                };
                self.answer = Some(Ok(CardAnswer::Taken(CardMemory {
                    id,
                    address,
                    bytes,
                    shared,
                })));
            }
            Want::Give(id) => {
                self.remove_memory(id);
                pages(PageOp::Release(id))?;
                self.answer = Some(Ok(CardAnswer::Given));
            }
            Want::Close => {
                self.memory_index.clear();
                self.shared_index.clear();
                self.shared.clear();
                for id in self.memory_ids.drain(..) {
                    pages(PageOp::Release(id))?;
                }
                self.interrupted = None;
                self.state = State::Closed;
                self.leaves = false;
            }
        }
        Ok(())
    }

    #[inline]
    fn record_memory_id(&mut self, id: u32) {
        let idx = self.memory_ids.len();
        self.memory_ids.push(id);
        self.memory_index.insert(u64::from(id), idx);
    }

    #[inline]
    fn remove_memory(&mut self, id: u32) {
        let key = u64::from(id);
        if let Some(pos) = self.memory_index.remove(&key) {
            self.memory_ids.swap_remove(pos);
            if pos < self.memory_ids.len() {
                let moved = self.memory_ids[pos];
                self.memory_index.insert(u64::from(moved), pos);
            }
        }
        if let Some(s_pos) = self.shared_index.remove(&key) {
            self.shared.swap_remove(s_pos);
            if s_pos < self.shared.len() {
                let moved = self.shared[s_pos].0;
                self.shared_index.insert(u64::from(moved), s_pos);
            }
        }
    }

    fn share(
        &mut self,
        id: u32,
        address: u64,
        bytes: u64,
        map: &[u8],
        pages: &mut impl FnMut(PageOp) -> Result<(), String>,
    ) -> Result<Arc<SharedMemory>, String> {
        check_address(address, bytes)?;
        let regions = self.regions.as_ref().ok_or("the service has no memory")?;
        let answer = AllocHostSlotResp {
            slot_generation: 1,
            map: MapBlobResp::decode(map)?,
        };
        let ranges = validate_host_slot_pfn_runs(regions, bytes, &answer)?;
        pages(PageOp::Reserve(id, &ranges))?;
        // SAFETY: the pages lie in the memory of the service. It keeps them until the close or until its end, and
        // both wait for the last use.
        let shared =
            Arc::new(unsafe { SharedMemory::new(&ranges) }.ok_or("the memory has no whole pages")?);
        self.record_memory_id(id);
        let s_idx = self.shared.len();
        self.shared.push((id, shared.clone()));
        self.shared_index.insert(u64::from(id), s_idx);
        Ok(shared)
    }

    fn may_send(&self) -> Result<(), CardError> {
        match self.state {
            State::Lost | State::Dead => Err(CardError::Lost),
            State::Open if self.pending.is_none() && !self.leaves => Ok(()),
            _ => Err(CardError::Busy),
        }
    }

    fn send(&mut self, want: Want, opcode: Opcode, payload: &[u8]) {
        self.seq += 1;
        self.answer = None;
        self.pending = Some(want);
        self.tx = InlineWireFrame::new(opcode, HOST_CARD_GEN, self.seq, payload).ok();
    }

    fn end_memory(&self) {
        for (_, shared) in &self.shared {
            shared.end();
        }
    }

    fn fail(&mut self, state: State) {
        self.state = state;
        if let Some(want) = self.pending.take() {
            self.interrupted = (state == State::Lost).then_some((self.seq, opcode(want)));
            self.answer = Some(Err(CardError::Lost));
        } else {
            self.interrupted = None;
        }
    }

    fn close_when_free(&mut self) {
        if !self.leaves {
            return;
        }
        // Memory of an answer that came after the user left ends here too.
        self.end_memory();
        if self.pending.is_some() {
            return;
        }
        if !matches!(self.state, State::Open | State::Lost) {
            // An open that failed has nothing to close.
            self.leaves = false;
        } else if self.shared.iter().all(|(_, shared)| shared.is_free()) {
            self.send(Want::Close, Opcode::CardClose, &[]);
        }
    }
}

const fn opcode(want: Want) -> Opcode {
    match want {
        Want::Open => Opcode::CardOpen,
        Want::Take(..) => Opcode::CardTake,
        Want::Give(_) => Opcode::CardGive,
        Want::Close => Opcode::CardClose,
    }
}

#[inline]
fn number(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

fn check_address(address: u64, bytes: u64) -> Result<(), String> {
    let end = address
        .checked_add(bytes)
        .filter(|end| *end <= MOST_ADDRESS);
    if address == 0 || !address.is_multiple_of(PAGE) || end.is_none() {
        return Err(err_bad_card_address(bytes, address));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn err_answer_without_request(opcode: Opcode) -> String {
    let op = opcode.debug_name();
    let mut out = String::with_capacity(42 + op.len());
    out.push_str("the card worker answers ");
    out.push_str(op);
    out.push_str(" without a request");
    out
}

#[cold]
#[inline(never)]
fn err_answer_with_status(opcode: Opcode, status: WireStatus) -> String {
    let op = opcode.debug_name();
    let st = status.debug_name();
    let mut out = String::with_capacity(30 + op.len() + st.len());
    out.push_str("the card worker answers ");
    out.push_str(op);
    out.push_str(" with ");
    out.push_str(st);
    out
}

#[inline]
fn push_hex_u32_lower(out: &mut String, mut v: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 8];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = HEX[(v & 0xF) as usize];
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[cold]
#[inline(never)]
fn err_invalid_queue_tokens(tokens: [u32; 2], flags: u64) -> String {
    let mut out = String::with_capacity(84);
    out.push_str("the queues have the tokens [");
    push_hex_u32_lower(&mut out, tokens[0]);
    out.push_str(", ");
    push_hex_u32_lower(&mut out, tokens[1]);
    out.push_str("] and the flags ");
    push_hex_u64_prefixed(&mut out, flags);
    out
}

#[cold]
#[inline(never)]
fn err_bad_card_address(bytes: u64, address: u64) -> String {
    let mut out = String::with_capacity(68);
    out.push_str("the card cannot have ");
    push_hex_u64_prefixed(&mut out, bytes);
    out.push_str(" bytes at ");
    push_hex_u64_prefixed(&mut out, address);
    out
}
