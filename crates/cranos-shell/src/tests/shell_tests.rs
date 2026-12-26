use super::*;

#[test]
fn the_capacity_matches_the_width() {
    for width in [640.0, 800.0, 1000.0, 1896.0] {
        let icons = dock_capacity(width);
        assert!(dock_width(icons, 2) <= width, "{width} {icons}");
        assert!(dock_width(icons + 1, 2) > width, "{width} {icons}");
    }
}
