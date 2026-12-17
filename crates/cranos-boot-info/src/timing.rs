//! Optional SysV register arguments at kernel entry. RDI and BootInfo are
//! unchanged. Older kernels ignore the extra arguments. An older loader
//! supplies no tag, so the kernel has only its own timestamps.
/// V2 uses the same timing registers. RDI points at BootInfoV2.
pub const TIMING_V2: u64 = u64::from_le_bytes(*b"CRANTSC2");
pub const TIMING_V1: u64 = u64::from_le_bytes(*b"CRANTSC1");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handoff {
    pub loader: u64,
    pub exit: u64,
}

impl Handoff {
    pub fn decode(tag: u64, loader: u64, exit: u64, kernel: u64) -> Option<Self> {
        (matches!(tag, TIMING_V1 | TIMING_V2) && loader < exit && exit <= kernel)
            .then_some(Self { loader, exit })
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn stamp() -> u64 {
    // Both stages sample on the bootstrap CPU. Keep the read after the
    // preceding work, including the successful ExitBootServices return.
    unsafe {
        core::arch::asm!("lfence", options(nostack, preserves_flags));
        core::arch::x86_64::_rdtsc()
    }
}

pub fn elapsed_us(start: u64, end: u64, hz: u64) -> Option<u64> {
    let ticks = end.checked_sub(start)?;
    let us = (ticks as u128 * 1_000_000).checked_div(hz as u128)?;
    u64::try_from(us).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_or_inconsistent_loader_has_no_handoff_time() {
        assert_eq!(Handoff::decode(0, 1, 5, 6), None);
        assert_eq!(Handoff::decode(TIMING_V1, 7, 5, 6), None);
        assert_eq!(Handoff::decode(TIMING_V1, 1, 7, 6), None);
        let h = Handoff::decode(TIMING_V1, 1, 5, 6).unwrap();
        assert_eq!((h.loader, h.exit), (1, 5));
    }

    #[test]
    fn convert_deltas_without_overflow_or_fabricating_zeroes() {
        let s = u64::MAX - 120_000_000;
        assert_eq!(elapsed_us(s, u64::MAX, 2_400_000_000), Some(50_000));
        assert_eq!(elapsed_us(0, 1 << 50, 1_000_000), Some(1 << 50));
        assert_eq!(elapsed_us(0, 1, 0), None);
        assert_eq!(elapsed_us(2, 1, 10), None);
        assert_eq!(elapsed_us(0, u64::MAX, 1), None);
    }
}
