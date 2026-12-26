//! When a guest without work looks at the network card.

/// The packets between one guest and other computers.
///
/// The network card gives no interrupt, so somebody must look at it. A guest that talks with another computer
/// looks itself, because the answer is near. For a guest without a conversation the desktop looks at each of
/// its turns.
#[derive(Clone, Copy, Debug, Default)]
pub struct Talk {
    last_ns: Option<u64>,
}

impl Talk {
    /// An answer after a longer time can wait for the next turn of the desktop. This wait is short against the
    /// time that the answer needed.
    const LONGEST_PAUSE_NS: u64 = 250_000_000;
    const LOOK_NS: u64 = 1_000_000;

    /// A packet came from the guest or went to it.
    pub fn packet(&mut self, now_ns: u64) {
        self.last_ns = Some(now_ns);
    }

    pub fn next_look_ns(&self, now_ns: u64) -> Option<u64> {
        let goes_on = self.last_ns.is_some_and(|last| now_ns.saturating_sub(last) < Self::LONGEST_PAUSE_NS);
        goes_on.then(|| now_ns + Self::LOOK_NS)
    }
}
