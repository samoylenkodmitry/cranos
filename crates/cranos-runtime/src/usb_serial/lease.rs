use alloc::{vec, vec::Vec};

use crate::driver_sdk::USB_MAX_BULK_LEN;

use super::descriptor::SerialError;
use super::protocol::LineCoding;

/// Bounds and defaults for mediated USB serial bidirectional RX/TX ring leases.
pub const SERIAL_DEFAULT_LEASE_SLOTS: usize = 4;
pub const SERIAL_MAX_LEASE_SLOTS: usize = 16;
pub const SERIAL_MIN_RING_BYTES: usize = 256;
pub const SERIAL_DEFAULT_RING_BYTES: usize = 4096;
pub const SERIAL_MAX_RING_BYTES: usize = 16 * 1024;

/// Generation-tagged handle identifying one active mediated serial RX/TX ring-buffer lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SerialLeaseId(pub u64);

impl SerialLeaseId {
    /// Constructs a lease identifier packing `slot` (`0..=65535`) and non-zero `generation`.
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(((generation as u64) << 16) | (slot as u64))
    }

    /// Slot index encoded in the lower 16 bits.
    pub const fn slot(self) -> usize {
        (self.0 & 0xFFFF) as usize
    }

    /// Monotonic non-zero generation tag encoded in the upper bits.
    pub const fn generation(self) -> u32 {
        (self.0 >> 16) as u32
    }
}

/// Telemetry and ownership metadata associated with one active [`SerialLeaseId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SerialLeaseInfo {
    pub id: SerialLeaseId,
    pub owner_driver_id: u64,
    pub owner_client_id: u64,
    pub instance_id: u64,
    pub data_interface: u8,
    pub capacity: usize,
    pub rx_len: usize,
    pub tx_len: usize,
    pub line_coding: LineCoding,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub tx_backpressure: u64,
    pub rx_backpressure: u64,
}

#[derive(Clone, Debug)]
struct RingBytes {
    buf: Vec<u8>,
    head: usize,
    len: usize,
}

impl RingBytes {
    fn with_fixed_capacity(cap: usize) -> Self {
        Self {
            buf: vec![0u8; cap],
            head: 0,
            len: 0,
        }
    }

    fn cap(&self) -> usize {
        self.buf.len()
    }

    fn free(&self) -> usize {
        self.buf.len().saturating_sub(self.len)
    }

    fn push_available(&mut self, data: &[u8]) -> Result<usize, SerialError> {
        if data.is_empty() {
            return Err(SerialError::InvalidPayload("empty write slice"));
        }
        let free = self.free();
        if free == 0 {
            return Err(SerialError::WouldBlock);
        }
        let count = free.min(data.len());
        self.push_bytes_unchecked(&data[..count]);
        Ok(count)
    }

    fn push_exact(&mut self, data: &[u8]) -> Result<(), SerialError> {
        if data.is_empty() {
            return Err(SerialError::InvalidPayload("empty write slice"));
        }
        let cap = self.cap();
        if data.len() > cap {
            return Err(SerialError::TransferTooLarge {
                len: data.len(),
                max: cap,
            });
        }
        if self.free() < data.len() {
            return Err(SerialError::WouldBlock);
        }
        self.push_bytes_unchecked(data);
        Ok(())
    }

    fn push_bytes_unchecked(&mut self, src: &[u8]) {
        let cap = self.cap();
        if cap == 0 || src.is_empty() {
            return;
        }
        let tail = (self.head + self.len) % cap;
        let first = src.len().min(cap - tail);
        self.buf[tail..tail + first].copy_from_slice(&src[..first]);
        let rem = src.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&src[first..]);
        }
        self.len += src.len();
    }

    fn peek(&self, dst: &mut [u8]) -> usize {
        let cap = self.cap();
        let count = self.len.min(dst.len());
        if cap == 0 || count == 0 {
            return 0;
        }
        let first = count.min(cap - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let rem = count - first;
        if rem > 0 {
            dst[first..count].copy_from_slice(&self.buf[..rem]);
        }
        count
    }

    fn advance(&mut self, count: usize) {
        let cap = self.cap();
        let n = count.min(self.len);
        if cap > 0 {
            self.head = (self.head + n) % cap;
        }
        self.len -= n;
        if self.len == 0 {
            self.head = 0;
        }
    }

    fn pop_into(&mut self, dst: &mut [u8]) -> Result<usize, SerialError> {
        if dst.is_empty() {
            return Err(SerialError::InvalidPayload("empty read buffer"));
        }
        if self.len == 0 {
            return Err(SerialError::WouldBlock);
        }
        let n = self.peek(dst);
        self.advance(n);
        Ok(n)
    }

    fn clear_zero(&mut self) {
        self.buf.fill(0);
        self.head = 0;
        self.len = 0;
    }

    fn reset_with_capacity(&mut self, cap: usize) {
        if self.buf.len() != cap {
            self.buf.resize(cap, 0);
        }
        self.buf.fill(0);
        self.head = 0;
        self.len = 0;
    }
}

#[derive(Clone, Debug)]
struct LeaseSlot {
    generation: u32,
    active: bool,
    owner_driver_id: u64,
    owner_client_id: u64,
    instance_id: u64,
    data_interface: u8,
    line_coding: LineCoding,
    rx: Option<RingBytes>,
    tx: Option<RingBytes>,
    tx_bytes: u64,
    rx_bytes: u64,
    tx_backpressure: u64,
    rx_backpressure: u64,
}

impl LeaseSlot {
    const fn empty() -> Self {
        Self {
            generation: 0,
            active: false,
            owner_driver_id: 0,
            owner_client_id: 0,
            instance_id: 0,
            data_interface: 0,
            line_coding: LineCoding::default_115200_8n1(),
            rx: None,
            tx: None,
            tx_bytes: 0,
            rx_bytes: 0,
            tx_backpressure: 0,
            rx_backpressure: 0,
        }
    }

    fn clear(&mut self) {
        if let Some(rx) = &mut self.rx {
            rx.clear_zero();
        }
        if let Some(tx) = &mut self.tx {
            tx.clear_zero();
        }
        self.active = false;
        self.owner_driver_id = 0;
        self.owner_client_id = 0;
        self.instance_id = 0;
        self.data_interface = 0;
        self.tx_bytes = 0;
        self.rx_bytes = 0;
        self.tx_backpressure = 0;
        self.rx_backpressure = 0;
    }

    fn buffer_bytes(&self) -> usize {
        let rx_b = self.rx.as_ref().map_or(0, RingBytes::cap);
        let tx_b = self.tx.as_ref().map_or(0, RingBytes::cap);
        rx_b + tx_b
    }
}

/// Bounded kernel-owned pool of mediated serial RX/TX ring-buffer leases.
///
/// Allocates fixed-capacity ring buffers at open time without subsequent heap growth, applies
/// explicit `WouldBlock` backpressure when rings saturate, and guarantees zero-leak teardown across
/// client exit, driver fault, watchdog timeout, or hot-unplug.
#[derive(Clone, Debug)]
pub struct SerialLeasePool {
    slots: Vec<LeaseSlot>,
    active_mask: u16,
    next_gen: u32,
    total_opened: u64,
    total_released: u64,
    total_revoked: u64,
    exhaustion_rejections: u64,
}

impl SerialLeasePool {
    /// Creates a lease pool with `max_slots` (`1..=16`).
    pub fn new(max_slots: usize) -> Result<Self, SerialError> {
        if max_slots == 0 || max_slots > SERIAL_MAX_LEASE_SLOTS {
            return Err(SerialError::MalformedDescriptor(
                "invalid serial lease slot count",
            ));
        }
        Ok(Self {
            slots: vec![LeaseSlot::empty(); max_slots],
            active_mask: 0,
            next_gen: 1,
            total_opened: 0,
            total_released: 0,
            total_revoked: 0,
            exhaustion_rejections: 0,
        })
    }

    pub fn active_leases(&self) -> usize {
        self.active_mask.count_ones() as usize
    }

    pub fn active_buffer_bytes(&self) -> usize {
        let mut sum = 0usize;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            sum += self.slots[idx].buffer_bytes();
            mask &= mask - 1;
        }
        sum
    }

    pub const fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub const fn total_opened(&self) -> u64 {
        self.total_opened
    }

    pub const fn total_released(&self) -> u64 {
        self.total_released
    }

    pub const fn total_revoked(&self) -> u64 {
        self.total_revoked
    }

    pub const fn exhaustion_rejections(&self) -> u64 {
        self.exhaustion_rejections
    }

    /// Acquires a bounded bidirectional RX/TX ring-buffer lease bound to `(driver_id, client_id, instance_id)`.
    pub fn open(
        &mut self,
        driver_id: u64,
        client_id: u64,
        instance_id: u64,
        data_interface: u8,
        ring_capacity: usize,
        line_coding: LineCoding,
    ) -> Result<SerialLeaseId, SerialError> {
        if driver_id == 0 || client_id == 0 || instance_id == 0 {
            return Err(SerialError::Unauthorized);
        }
        line_coding.validate()?;
        if !(SERIAL_MIN_RING_BYTES..=SERIAL_MAX_RING_BYTES).contains(&ring_capacity) {
            return Err(SerialError::InvalidPayload(
                "ring capacity out of 256..=16384 bounds",
            ));
        }
        let valid_mask = if self.slots.len() >= SERIAL_MAX_LEASE_SLOTS {
            u16::MAX
        } else {
            (1u16 << self.slots.len()) - 1
        };
        let free_mask = (!self.active_mask) & valid_mask;
        if free_mask == 0 {
            self.exhaustion_rejections = self.exhaustion_rejections.saturating_add(1);
            return Err(SerialError::LeasePoolExhausted);
        }
        let idx = free_mask.trailing_zeros() as usize;
        let slot = &mut self.slots[idx];
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        slot.generation = generation;
        slot.active = true;
        self.active_mask |= 1u16 << idx;
        slot.owner_driver_id = driver_id;
        slot.owner_client_id = client_id;
        slot.instance_id = instance_id;
        slot.data_interface = data_interface;
        slot.line_coding = line_coding;
        match &mut slot.rx {
            Some(rx) => rx.reset_with_capacity(ring_capacity),
            slot_rx => *slot_rx = Some(RingBytes::with_fixed_capacity(ring_capacity)),
        }
        match &mut slot.tx {
            Some(tx) => tx.reset_with_capacity(ring_capacity),
            slot_tx => *slot_tx = Some(RingBytes::with_fixed_capacity(ring_capacity)),
        }
        slot.tx_bytes = 0;
        slot.rx_bytes = 0;
        slot.tx_backpressure = 0;
        slot.rx_backpressure = 0;
        self.total_opened = self.total_opened.saturating_add(1);
        Ok(SerialLeaseId::new(idx as u16, generation))
    }

    fn slot_for_client_mut(
        &mut self,
        id: SerialLeaseId,
        client_id: u64,
    ) -> Result<&mut LeaseSlot, SerialError> {
        let slot_idx = id.slot();
        let generation = id.generation();
        if generation == 0 || slot_idx >= self.slots.len() {
            return Err(SerialError::LeaseRevoked);
        }
        let slot = &mut self.slots[slot_idx];
        if !slot.active || slot.generation != generation {
            return Err(SerialError::LeaseRevoked);
        }
        if slot.owner_client_id != client_id {
            return Err(SerialError::Unauthorized);
        }
        Ok(slot)
    }

    fn slot_for_driver_mut(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
    ) -> Result<&mut LeaseSlot, SerialError> {
        let slot_idx = id.slot();
        let generation = id.generation();
        if generation == 0 || slot_idx >= self.slots.len() {
            return Err(SerialError::LeaseRevoked);
        }
        let slot = &mut self.slots[slot_idx];
        if !slot.active || slot.generation != generation {
            return Err(SerialError::LeaseRevoked);
        }
        if slot.owner_driver_id != driver_id || slot.instance_id != instance_id {
            return Err(SerialError::Unauthorized);
        }
        Ok(slot)
    }

    /// Reads an active lease snapshot without exposing internal ring memory directly.
    pub fn info(&self, id: SerialLeaseId) -> Result<SerialLeaseInfo, SerialError> {
        let slot_idx = id.slot();
        let generation = id.generation();
        if generation == 0 || slot_idx >= self.slots.len() {
            return Err(SerialError::LeaseRevoked);
        }
        let slot = &self.slots[slot_idx];
        if !slot.active || slot.generation != generation {
            return Err(SerialError::LeaseRevoked);
        }
        let rx_ref = slot.rx.as_ref().ok_or(SerialError::LeaseRevoked)?;
        let tx_ref = slot.tx.as_ref().ok_or(SerialError::LeaseRevoked)?;
        Ok(SerialLeaseInfo {
            id,
            owner_driver_id: slot.owner_driver_id,
            owner_client_id: slot.owner_client_id,
            instance_id: slot.instance_id,
            data_interface: slot.data_interface,
            capacity: rx_ref.cap(),
            rx_len: rx_ref.len,
            tx_len: tx_ref.len,
            line_coding: slot.line_coding,
            tx_bytes: slot.tx_bytes,
            rx_bytes: slot.rx_bytes,
            tx_backpressure: slot.tx_backpressure,
            rx_backpressure: slot.rx_backpressure,
        })
    }

    /// Writes client TX bytes into the bounded TX ring, returning `Err(WouldBlock)` when full.
    pub fn write_tx(
        &mut self,
        id: SerialLeaseId,
        client_id: u64,
        data: &[u8],
    ) -> Result<usize, SerialError> {
        if data.len() > USB_MAX_BULK_LEN {
            return Err(SerialError::TransferTooLarge {
                len: data.len(),
                max: USB_MAX_BULK_LEN,
            });
        }
        let slot = self.slot_for_client_mut(id, client_id)?;
        let tx = slot.tx.as_mut().ok_or(SerialError::LeaseRevoked)?;
        match tx.push_available(data) {
            Ok(n) => Ok(n),
            Err(SerialError::WouldBlock) => {
                slot.tx_backpressure = slot.tx_backpressure.saturating_add(1);
                Err(SerialError::WouldBlock)
            }
            Err(e) => Err(e),
        }
    }

    /// Atomically writes `data` into the TX ring or returns `Err(WouldBlock)` if free space < `data.len()`.
    pub fn write_tx_exact(
        &mut self,
        id: SerialLeaseId,
        client_id: u64,
        data: &[u8],
    ) -> Result<(), SerialError> {
        if data.len() > USB_MAX_BULK_LEN {
            return Err(SerialError::TransferTooLarge {
                len: data.len(),
                max: USB_MAX_BULK_LEN,
            });
        }
        let slot = self.slot_for_client_mut(id, client_id)?;
        let tx = slot.tx.as_mut().ok_or(SerialError::LeaseRevoked)?;
        match tx.push_exact(data) {
            Ok(()) => Ok(()),
            Err(SerialError::WouldBlock) => {
                slot.tx_backpressure = slot.tx_backpressure.saturating_add(1);
                Err(SerialError::WouldBlock)
            }
            Err(e) => Err(e),
        }
    }

    /// Reads received RX bytes from the bounded RX ring, returning `Err(WouldBlock)` when empty.
    pub fn read_rx(
        &mut self,
        id: SerialLeaseId,
        client_id: u64,
        dst: &mut [u8],
    ) -> Result<usize, SerialError> {
        let slot = self.slot_for_client_mut(id, client_id)?;
        let rx = slot.rx.as_mut().ok_or(SerialError::LeaseRevoked)?;
        rx.pop_into(dst)
    }

    pub(crate) fn update_line_coding(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
        coding: LineCoding,
    ) -> Result<(), SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        slot.line_coding = coding;
        Ok(())
    }

    pub(crate) fn rx_free(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
    ) -> Result<usize, SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        let rx = slot.rx.as_ref().ok_or(SerialError::LeaseRevoked)?;
        Ok(rx.free())
    }

    pub(crate) fn note_rx_backpressure(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
    ) -> Result<(), SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        slot.rx_backpressure = slot.rx_backpressure.saturating_add(1);
        Ok(())
    }

    pub(crate) fn stage_rx(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
        payload: &[u8],
    ) -> Result<usize, SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        let rx = slot.rx.as_mut().ok_or(SerialError::LeaseRevoked)?;
        if payload.is_empty() {
            return Ok(0);
        }
        if rx.free() < payload.len() {
            slot.rx_backpressure = slot.rx_backpressure.saturating_add(1);
            return Err(SerialError::WouldBlock);
        }
        rx.push_bytes_unchecked(payload);
        slot.rx_bytes = slot.rx_bytes.saturating_add(payload.len() as u64);
        Ok(payload.len())
    }

    pub(crate) fn peek_tx_chunk(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
        dst: &mut [u8],
    ) -> Result<usize, SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        let tx = slot.tx.as_ref().ok_or(SerialError::LeaseRevoked)?;
        Ok(tx.peek(dst))
    }

    pub(crate) fn advance_tx(
        &mut self,
        id: SerialLeaseId,
        driver_id: u64,
        instance_id: u64,
        consumed: usize,
    ) -> Result<(), SerialError> {
        let slot = self.slot_for_driver_mut(id, driver_id, instance_id)?;
        let tx = slot.tx.as_mut().ok_or(SerialError::LeaseRevoked)?;
        tx.advance(consumed);
        slot.tx_bytes = slot.tx_bytes.saturating_add(consumed as u64);
        Ok(())
    }

    /// Explicitly releases a client-owned serial lease and zeroes both ring buffers in place
    /// so subsequent reopen cycles reuse ring capacity without reallocating.
    pub fn release(&mut self, id: SerialLeaseId, client_id: u64) -> Result<(), SerialError> {
        let slot = self.slot_for_client_mut(id, client_id)?;
        slot.clear();
        self.active_mask &= !(1u16 << id.slot());
        self.total_released = self.total_released.saturating_add(1);
        Ok(())
    }

    /// Unconditionally revokes every lease owned by `driver_id`.
    pub fn revoke_driver(&mut self, driver_id: u64) -> usize {
        self.revoke_where(|s| s.owner_driver_id == driver_id)
    }

    /// Unconditionally revokes every lease owned by `client_id`.
    pub fn revoke_client(&mut self, client_id: u64) -> usize {
        self.revoke_where(|s| s.owner_client_id == client_id)
    }

    /// Unconditionally revokes every lease bound to USB hardware `instance_id`.
    pub fn revoke_instance(&mut self, instance_id: u64) -> usize {
        self.revoke_where(|s| s.instance_id == instance_id)
    }

    /// Unconditionally revokes every active lease in the pool.
    pub fn revoke_all(&mut self) -> usize {
        self.revoke_where(|_| true)
    }

    fn revoke_where(&mut self, predicate: impl Fn(&LeaseSlot) -> bool) -> usize {
        let mut count = 0usize;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot = &mut self.slots[idx];
            if slot.active && predicate(slot) {
                slot.clear();
                self.active_mask &= !(1u16 << idx);
                self.total_revoked = self.total_revoked.saturating_add(1);
                count += 1;
            }
        }
        count
    }
}
