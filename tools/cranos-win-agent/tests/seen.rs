use cranos_win_agent::seen::{cut, is_black, seen_part, whole_size};

const WINDOW: [i32; 4] = [100, 50, 110, 58];

/// A picture whose pixels hold their place in the window.
fn picture(window: [i32; 4]) -> Vec<u8> {
    let (w, h) = (window[2] - window[0], window[3] - window[1]);
    (0..h).flat_map(|y| (0..w).flat_map(move |x| [x as u8, y as u8, 7, 255])).collect()
}

#[test]
fn a_picture_loses_the_strip_and_keeps_all_other_pixels() {
    let seen = seen_part(WINDOW, Some([102, 50, 108, 56]));
    let mut pixels = picture(WINDOW);
    let cut = cut(&mut pixels, WINDOW, seen);
    let wanted: Vec<u8> = (0..6).flat_map(|y| (2..8).flat_map(move |x| [x, y, 7, 255])).collect();
    assert_eq!(cut, wanted);
}

#[test]
fn a_strip_on_the_upper_side_goes_too() {
    let seen = seen_part(WINDOW, Some([100, 53, 110, 58]));
    let mut pixels = picture(WINDOW);
    let cut = cut(&mut pixels, WINDOW, seen);
    assert_eq!((cut.len(), &cut[..2]), (10 * 5 * 4, &[0, 3][..]));
}

#[test]
fn a_window_without_a_strip_stays_whole() {
    for frame in [None, Some(WINDOW), Some([90, 40, 120, 70])] {
        let seen = seen_part(WINDOW, frame);
        assert_eq!(seen, WINDOW, "{frame:?}");
        let mut pixels = picture(WINDOW);
        assert_eq!(cut(&mut pixels, WINDOW, seen), picture(WINDOW));
        assert_eq!(whole_size(WINDOW, seen, (640, 480)), (640, 480));
    }
}

#[test]
fn an_old_frame_of_another_place_does_not_count() {
    assert_eq!(seen_part(WINDOW, Some([300, 300, 400, 400])), WINDOW);
    assert_eq!(seen_part(WINDOW, Some([0; 4])), WINDOW);
}

#[test]
fn one_pixel_with_a_colour_makes_a_picture() {
    let mut pixels = [0, 0, 0, 255].repeat(100);
    assert!(is_black(&pixels));
    for colour in 396..399 {
        pixels[colour] = 1;
        assert!(!is_black(&pixels), "{colour}");
        pixels[colour] = 0;
    }
}

/// The desktop asks for a size of the seen part and gets a picture of this size.
#[test]
fn a_new_size_counts_without_the_strip() {
    let (window, seen) = ([0, 0, 491, 437], [7, 0, 484, 430]);
    let (w, h) = whole_size(window, seen, (800, 600));
    assert_eq!((w, h), (814, 607));
    let grown = seen_part([0, 0, w, h], Some([7, 0, w - 7, h - 7]));
    assert_eq!((grown[2] - grown[0], grown[3] - grown[1]), (800, 600));
}
