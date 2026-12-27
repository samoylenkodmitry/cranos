use super::*;

#[test]
fn each_byte_belongs_to_one_line() {
    assert_eq!(line_ranges(""), [Range { start: 0, end: 0 }]);
    assert_eq!(line_ranges("a\n\nжb\n"), [0..1, 2..2, 3..6, 7..7]);
}

#[test]
fn the_place_of_a_line_follows_the_measured_ones() {
    let sizes = Sizes::default();
    for height in [30.0, 0.0, 10.0] {
        sizes
            .borrow_mut()
            .push(Rc::new(Cell::new(Size { width: 1.0, height })));
    }
    assert_eq!(find_line(&sizes, |index, _| index == 0), (0, 0.0, 30.0));
    assert_eq!(
        find_line(&sizes, |index, _| index == 2),
        (2, 30.0 + LINE_H, 10.0)
    );
    assert_eq!(
        find_line(&sizes, |_, bottom| 31.0 < bottom),
        (1, 30.0, LINE_H)
    );
    assert_eq!(find_line(&sizes, |_, bottom| 900.0 < bottom).0, 2);
    assert_eq!(find_line(&Sizes::default(), |_, _| true), (0, 0.0, LINE_H));
}
