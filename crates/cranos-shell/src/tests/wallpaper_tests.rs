use super::*;

#[test]
fn covers_every_pixel_and_repeats_exactly() {
    for look in [Appearance::Dark, Appearance::Light] {
        let a = render(look, 320, 200);
        assert_eq!(a.len(), 320 * 200 * 4);
        assert!(a.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        // Bands that several processors draw join without a seam.
        let picture = Picture::new(look, 320, 200);
        let mut bands = vec![0; a.len()];
        for (i, band) in bands.chunks_mut(picture.row_bytes() * 17).enumerate() {
            picture.draw(i * 17, band, &mut picture.columns());
        }
        assert!(a == bands);
    }
}

#[test]
fn neighbor_pixels_stay_close_outside_the_ridges() {
    let a = render(Appearance::Dark, 640, 400);
    let jumps = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(a[4..].as_chunks::<4>().0.iter())
        .filter(|(p, q)| p[0].abs_diff(q[0]) > 24)
        .count();
    assert!(jumps < 640 * 400 / 100, "{jumps}");
}
