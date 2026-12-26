use super::MouseReport;

#[test]
fn wide_axes_and_horizontal_pan_do_not_alias_vertical_wheel() {
    let mut d = [
        5, 1, 9, 2, 0xa1, 1, 9, 1, 0xa1, 0, 5, 9, 0x19, 1, 0x29, 5, 0x15, 0, 0x25, 1, 0x75, 1,
        0x95, 5, 0x81, 2, 0x95, 3, 0x81, 1, 5, 1, 9, 0x30, 9, 0x31, 0x16, 0, 0x80, 0x26, 0xff,
        0x7f, 0x75, 16, 0x95, 2, 0x81, 6, 9, 0x38, 0x15, 0x80, 0x25, 0x7f, 0x75, 8, 0x95, 1, 0x81,
        6, 5, 0x0c, 0x0a, 0x38, 2, 0x95, 1, 0x81, 6, 0xc0, 0xc0,
    ];
    let report = MouseReport::from_descriptor(&d).unwrap();
    assert_eq!(
        report.decode(&[1, 2, 1, 0xff, 0xfe, 0xff, 2]),
        Some((258, -257, -1))
    );
    assert_eq!(report.decode(&[0; 5]), None);
    for i in 0..d.len() {
        assert_eq!(MouseReport::from_descriptor(&d[..i]), None);
    }
    d[43] = 8;
    let narrow = MouseReport::from_descriptor(&d).unwrap();
    assert_eq!(narrow.decode(&[0, 0xfe, 2, 1]), Some((-2, 2, 1)));
    d[47] = 2; // absolute axes
    assert_eq!(MouseReport::from_descriptor(&d), None);
    d[47] = 6;
    d[36] = 0x85; // report ID
    assert_eq!(MouseReport::from_descriptor(&d), None);
}
