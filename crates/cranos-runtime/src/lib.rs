#![no_std]
extern crate alloc;
pub mod builder;
pub mod tasks;

/// The caller must deliver the completed effects even when continuation is impossible.
pub fn continuation_fits(capacity: usize, used: usize, result: usize) -> bool {
    const REPLY_RESERVE: usize = 48;
    capacity
        .checked_sub(used)
        .and_then(|n| n.checked_sub(result))
        .is_some_and(|n| n >= REPLY_RESERVE)
}
