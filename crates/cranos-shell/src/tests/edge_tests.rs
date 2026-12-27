use super::*;

#[test]
fn the_shadow_ends_inside_the_damage_of_a_window() {
    for scale in [1.0f32, 2.0] {
        let pad = (LEFT * scale) as i32;
        let mut cover = Vec::new();
        density(0, 400, -pad - 1..400 + pad + 1, scale, &mut cover);
        let last = u32::from(*cover.last().unwrap()) * ACTIVE / 255;
        assert!(u32::from(cover[0]) * ACTIVE / 255 <= 1 && last <= 1);
        assert!(cover[pad as usize + 200] == 255);
    }
    assert_eq!(TOP + BOTTOM, LEFT + RIGHT);
}

#[test]
fn a_clear_margin_is_not_part_of_the_picture() {
    let mut rgba = vec![0u8; 8 * 6 * 4];
    assert_eq!(visible_part(&rgba, 8, 6), (0, 0, 8, 6));
    for (x, y) in [(2, 1), (6, 3), (3, 4)] {
        rgba[(y * 8 + x) * 4 + 3] = 9;
    }
    assert_eq!(visible_part(&rgba, 8, 6), (2, 1, 7, 5));
    rgba.fill(255);
    assert_eq!(visible_part(&rgba, 8, 6), (0, 0, 8, 6));
    assert_eq!(visible_part(&[], 0, 0), (0, 0, 0, 0));
}

#[test]
fn the_bands_hold_each_shadow_pixel_once() {
    for (w, h, corner, scale) in [
        (400u32, 300u32, 11u32, 1.0f32),
        (60, 24, 6, 1.0),
        (500, 90, 22, 2.0),
        (300, 23, 11, 1.0),
        (300, 22, 11, 1.0),
        (300, 21, 11, 1.0),
        (40, 1, 11, 1.0),
    ] {
        let bands = shadow_bands(w, h, corner, scale);
        let (left, top) = ((LEFT * scale) as i32, (TOP * scale) as i32);
        let (across, down) = (
            w as i32 + 2 * left,
            h as i32 + ((TOP + BOTTOM) * scale) as i32,
        );
        let inside = (corner as i32).min((h as i32 - 1) / 2);
        let mut seen = vec![None; (across * down) as usize];
        for band in &bands {
            assert!(band.width > 0 && band.height > 0, "{w}x{h}");
            assert_eq!(band.rgba.len(), (band.width * band.height * 4) as usize);
            for (i, px) in band.rgba.as_chunks::<4>().0.iter().enumerate() {
                let x = band.x + left + (i as u32 % band.width) as i32;
                let y = band.y + top + (i as u32 / band.width) as i32;
                let old = seen[(y * across + x) as usize].replace(px[3]);
                assert_eq!(old, None, "two bands hold {x},{y}");
            }
        }
        let (mut columns, mut rows) = (Vec::new(), Vec::new());
        let drop = drop_px(scale);
        density(0, w as i32, -left..across - left, scale, &mut columns);
        density(drop, h as i32 + drop, -top..down - top, scale, &mut rows);
        for (i, alpha) in seen.iter().enumerate() {
            let (x, y) = (i as i32 % across - left, i as i32 / across - top);
            let below = (0..w as i32).contains(&x) && (inside..h as i32 - inside).contains(&y);
            let want =
                u32::from(columns[i % across as usize]) * u32::from(rows[i / across as usize]);
            assert_eq!(
                *alpha,
                (!below).then_some(((want + 127) / 255) as u8),
                "{x},{y}"
            );
        }
    }
}

#[test]
fn corners_are_cut_once_and_the_middle_stays_opaque() {
    let mut corners = Corners::default();
    assert!(corners.set(11) && !corners.set(11));
    let (w, h) = (60u32, 40u32);
    let mut rgba = vec![255u8; (w * h * 4) as usize];
    corners.cut(&mut rgba, w, h);
    let first = rgba.clone();
    corners.cut(&mut rgba, w, h);
    assert_eq!(first, rgba);
    let alpha = |x: u32, y: u32| rgba[((y * w + x) * 4 + 3) as usize];
    assert_eq!(
        [alpha(0, 0), alpha(59, 0), alpha(0, 39), alpha(59, 39)],
        [0; 4]
    );
    for y in 11..29 {
        assert!((0..w).all(|x| alpha(x, y) == 255));
    }
}

#[test]
fn a_square_window_keeps_every_pixel() {
    let corners = Corners::default();
    let mut rgba = vec![255u8; 32 * 32 * 4];
    corners.cut(&mut rgba, 32, 32);
    assert!(rgba.iter().all(|&b| b == 255));
}
