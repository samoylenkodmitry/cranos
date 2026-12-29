#[inline]
pub(super) const fn ring_next<const N: usize>(idx: usize) -> usize {
    let next = idx + 1;
    if next >= N { 0 } else { next }
}

#[inline]
pub(super) const fn ring_advance<const N: usize>(idx: usize, step: usize) -> usize {
    let next = idx + step;
    if next >= N { next - N } else { next }
}

#[inline]
pub(super) const fn ring_distance<const N: usize>(head: usize, tail: usize) -> usize {
    if head >= tail {
        head - tail
    } else {
        head + N - tail
    }
}
