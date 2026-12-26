//! The hand-over of a new guest to the core that runs it.

/// Puts `guest` in line for its core. The caller gets its answer now, but the guest can write its first status later.
/// `status` has nothing of the last guest from here on, so nobody takes its text or its end for the new one.
pub fn queue<S: Default, G>(status: &mut S, line: &mut Option<G>, guest: G) {
    *status = S::default();
    *line = Some(guest);
}

#[cfg(test)]
#[path = "tests/guest_start_tests.rs"]
mod tests;
