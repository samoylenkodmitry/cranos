//! Icon files of programs from a Linux image.

use cranos_shell::picture::{FILE_BYTES, Picture};

const RED: [u8; 4] = [255, 0, 0, 255];

/// Icon file with a red square of `side` pixels in the middle.
fn file(side: usize) -> Vec<u8> {
    let mut file = b"CRANICO1".to_vec();
    file.extend([128u32.to_le_bytes(), 128u32.to_le_bytes()].concat());
    let edge = (128 - side) / 2;
    let inside = edge..edge + side;
    for y in 0..128 {
        for x in 0..128 {
            file.extend(if inside.contains(&x) && inside.contains(&y) { RED } else { [0; 4] });
        }
    }
    file
}

#[test]
fn a_picture_loses_its_clear_border() {
    for (side, sizes) in [(128, vec![128, 64, 32]), (100, vec![100, 50, 25]), (48, vec![48, 24])] {
        let picture = Picture::from_file(&file(side)).expect("a picture");
        assert_eq!(picture.sides(), sizes, "a square of {side}");
    }
}

#[test]
fn the_same_file_gives_the_same_picture() {
    let picture = |side| Picture::from_file(&file(side)).expect("a picture");
    assert!(picture(48).is_same(&picture(48)));
    assert!(!picture(48).is_same(&picture(100)));
}

#[test]
fn a_damaged_file_gives_no_picture() {
    let whole = file(48);
    assert_eq!(whole.len(), FILE_BYTES);
    let (mut width, mut height) = (whole.clone(), whole.clone());
    width[8] = 64;
    height[13] = 1;
    let mut name = whole.clone();
    name[7] = b'2';
    for (what, bytes) in [
        ("an empty file", Vec::new()),
        ("a cut file", whole[..FILE_BYTES - 1].to_vec()),
        ("only the start", whole[..16].to_vec()),
        ("a longer file", [whole.clone(), vec![0]].concat()),
        ("another width", width),
        ("another height", height),
        ("another kind of file", name),
        ("a clear picture", file(0)),
        ("a file of zeros", vec![0; FILE_BYTES]),
    ] {
        assert!(Picture::from_file(&bytes).is_none(), "{what}");
    }
}
