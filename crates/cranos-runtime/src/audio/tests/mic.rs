use super::*;

#[test]
fn mic_buffer_tracks_peak_and_drops_oldest_on_overflow() {
    let mut mic = MicBuffer::new();
    let s1 = 12_345i16.to_le_bytes();
    let s2 = (-20_000i16).to_le_bytes();
    mic.push_pcm(&[s1[0], s1[1], s2[0], s2[1]]);
    assert_eq!(mic.peak, 20_000);
    assert_eq!(mic.packets_in, 1);

    let mut out = [0u8; 4];
    assert_eq!(mic.read_pcm(&mut out), 4);
    assert_eq!(i16::from_le_bytes([out[0], out[1]]), 12_345);
    assert_eq!(i16::from_le_bytes([out[2], out[3]]), -20_000);

    let big = alloc::vec![0x11u8; MIC_CAPACITY_BYTES + 128];
    mic.push_pcm(&big);
    assert_eq!(mic.buffered_bytes(), MIC_CAPACITY_BYTES);
    assert_eq!(mic.dropped_bytes, 128);
}
