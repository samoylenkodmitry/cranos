use super::*;

#[test]
fn the_person_sees_every_letter_and_the_real_owner() {
    let address = format!("https://example.org/{}", "abc".repeat(700));
    assert_eq!(lines(&address).replace('\n', ""), address);
    assert!(lines(&address).lines().all(|line| line.len() <= COLUMNS));
    assert_eq!(short_place("example.org"), "example.org");
    let long = format!("bank.example.{}.evil.example", "a".repeat(60));
    assert!(short_place(&long).ends_with(".evil.example"));
    assert!(!short_place(&long).contains("bank"));
    assert_eq!(short_place(&long).chars().count(), PLACE_COLUMNS);
}
