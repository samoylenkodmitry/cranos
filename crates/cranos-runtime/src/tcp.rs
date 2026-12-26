//! Bounded transmit storage for the IPv4 and USB IPv6 stacks.
use alloc::vec::Vec;

/// Append an entire record or leave the queue and its cursors unchanged.
/// The stacks normally compact in chunks to avoid moving data on every ACK.
/// A smaller acknowledged prefix can still make room for the next record.
pub fn append_record(
    buffer: &mut Vec<u8>,
    acked: &mut usize,
    sent: &mut usize,
    limit: usize,
    record: &[u8],
) -> bool {
    debug_assert!(*acked <= *sent && *sent <= buffer.len());
    if buffer.len().saturating_add(record.len()) > limit {
        if (buffer.len() - *acked).saturating_add(record.len()) > limit {
            return false;
        }
        buffer.drain(..*acked);
        *sent -= *acked;
        *acked = 0;
    }
    buffer.extend_from_slice(record);
    true
}

#[cfg(test)]
#[path = "tests/tcp_tests.rs"]
mod tests;
