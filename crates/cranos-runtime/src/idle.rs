//! The display turns off when nobody uses the computer.

const MINUTE: u64 = 60_000_000_000;

/// Settings of the unused computer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleConfig {
    /// The display turns off after this time. `None` means never.
    pub display_minutes: Option<u8>,
    /// The desktop locks when the display turns off. It needs a password.
    pub lock: bool,
}

impl IdleConfig {
    /// The choices of the settings page.
    pub const MINUTES: [Option<u8>; 5] = [None, Some(2), Some(5), Some(10), Some(30)];

    pub const fn new() -> Self {
        Self { display_minutes: None, lock: true }
    }
}

impl Default for IdleConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Knows when a person used the computer last.
#[derive(Clone, Copy, Debug, Default)]
pub struct Idle {
    used_ns: u64,
    dark: bool,
}

impl Idle {
    pub const fn new() -> Self {
        Self { used_ns: 0, dark: false }
    }

    pub const fn is_dark(&self) -> bool {
        self.dark
    }

    /// The time since the last use.
    pub const fn rests_ns(&self, now_ns: u64) -> u64 {
        now_ns.saturating_sub(self.used_ns)
    }

    /// A person used the computer. Returns `true` when this turns the display on again. Such a key or
    /// click must reach no program, because the person did not see where it goes.
    pub fn used(&mut self, now_ns: u64) -> bool {
        self.used_ns = now_ns;
        core::mem::take(&mut self.dark)
    }

    /// Blanks the display immediately (for example on laptop lid close when configured to lock and
    /// blank rather than enter S3). Returns `true` when transitioning from lit to blank.
    pub fn darken(&mut self) -> bool {
        !core::mem::replace(&mut self.dark, true)
    }

    /// Returns `true` when the display turns off now. `sound`: the computer plays a film or music.
    pub fn poll(&mut self, now_ns: u64, config: IdleConfig, sound: bool) -> bool {
        if sound && !self.dark {
            self.used_ns = now_ns;
        }
        let Some(minutes) = config.display_minutes else {
            return false;
        };
        let rests = now_ns.saturating_sub(self.used_ns) >= u64::from(minutes) * MINUTE;
        rests && !core::mem::replace(&mut self.dark, true)
    }
}
