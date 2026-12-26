use super::*;

fn item(name: &str, section: Option<&'static str>, words: &'static str) -> LaunchItem {
    LaunchItem {
        tag: String::new(),
        name: name.into(),
        detail: String::new(),
        icon: AppIcon::Program,
        running: false,
        section,
        words,
        open: Action::new(|| {}),
    }
}

fn names(found: &[LaunchItem]) -> Vec<&str> {
    found.iter().map(|item| item.name.as_str()).collect()
}

#[test]
fn the_start_of_a_name_wins() {
    let items = [
        item("System Settings", None, "preferences"),
        item("Files", None, "folder disk"),
        item("Profiles", None, ""),
        item("Web Search", None, "browser internet"),
        item("Settings", None, ""),
    ];
    assert_eq!(
        names(&search(&items, "set")),
        ["Settings", "System Settings"]
    );
    assert_eq!(names(&search(&items, " FILES ")), ["Files", "Profiles"]);
    assert_eq!(names(&search(&items, "brow")), ["Web Search"]);
    assert_eq!(names(&search(&items, "sset")), ["System Settings"]);
    assert!(search(&items, "xyz").is_empty() && search(&items, "  ").is_empty());
}

#[test]
fn arrows_move_through_sections_of_unequal_rows() {
    let mut items: Vec<_> = (0..8)
        .map(|i| item(&i.to_string(), Some("A"), ""))
        .collect();
    items.extend((8..10).map(|i| item(&i.to_string(), Some("B"), "")));
    let board = Board::grid(&items);
    // A: 0 to 5, 6 to 7. B: 8 to 9.
    assert_eq!(board.step(None, Step::Down), Some(0));
    assert_eq!(board.step(Some(5), Step::Down), Some(7));
    assert_eq!(board.step(Some(6), Step::Down), Some(8));
    assert_eq!(board.step(Some(9), Step::Down), Some(9));
    assert_eq!(board.step(Some(9), Step::Right), Some(9));
    assert_eq!(board.step(Some(8), Step::Left), Some(7));
    assert_eq!(board.step(Some(3), Step::Up), Some(3));
    assert_eq!(
        board.reach(8),
        Some((
            2.0 * SECTION_H + 2.0 * TILE_H,
            2.0 * SECTION_H + 3.0 * TILE_H
        ))
    );
    assert_eq!(
        board.height(),
        SEARCH_H + 2.0 * space::S + 2.0 * SECTION_H + 3.0 * TILE_H
    );
    assert_eq!(Board::list(0).step(None, Step::Down), None);
    assert_eq!(Board::list(3).step(Some(1), Step::Down), Some(2));
    assert_eq!(Board::list(0).height(), SEARCH_H);
}
