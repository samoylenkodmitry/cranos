use super::*;

#[test]
fn the_rules_cover_each_copy_of_a_program() {
    let rows = [
        ("pkg_notes/notes+venus~00", false),
        ("pkg_paint/paint+venus~01", true),
        // The same program with two homes. One of them keeps its memory.
        ("pkg_mail/mail+venus~03", true),
        ("pkg_mail/mail~04", false),
    ];
    let rules = Rules::new(rows.map(|(name, keeps)| (name.into(), keeps)).into());
    for (copy, allowed) in [
        ("pkg_notes/notes+venus~00", false),
        // Copies from other settings of the same program.
        ("pkg_notes/notes", false),
        ("pkg_notes/notes~77", false),
        ("pkg_paint/paint+venus~01", true),
        ("pkg_paint/paint", true),
        ("pkg_mail/mail+venus~03", true),
        ("pkg_mail/mail~04", false),
        ("pkg_mail/mail~99", false),
        // The catalog has no such program.
        ("pkg_gimp/gimp~06", true),
        ("base:pkg_notes", true),
        ("nonsense", true),
    ] {
        assert_eq!(rules.allows(copy), allowed, "{copy}");
    }
    let mut off = [mark("pkg_notes/notes+venus~00"), mark("pkg_mail/mail~04")];
    off.sort_unstable();
    assert_eq!(rules.off(), off);
    assert_ne!(rules.off()[0], rules.off()[1]);
    assert!(Rules::unknown().allows("pkg_notes/notes~77"));
    assert_eq!(Rules::unknown().off(), []);
    let rules = rules.without_system("base:@other");
    assert!(!rules.allows("base:@other") && rules.allows("base:@linux") && rules.off() == off);
}

#[test]
fn a_shared_container_has_one_rule_for_all_its_copies() {
    let rows = [
        ("pkg_office/write~01", false),
        ("pkg_office/zygote+office~01", false),
        ("pkg_office/paint~01", false),
        ("pkg_office/zygote+office~01", false),
        ("pkg_office/other+venus~02", true),
    ];
    let rules = Rules::new(rows.map(|(name, keeps)| (name.into(), keeps)).into());
    // The copy of the container, and the copy of a program from the time before it had company.
    for copy in [
        "pkg_office/zygote+office~01",
        "pkg_office/write~01",
        "pkg_office/paint",
    ] {
        assert!(!rules.allows(copy), "{copy}");
    }
    assert!(rules.allows("pkg_office/other+venus~02"));
    assert_eq!(rules.off().len(), 3);
}
