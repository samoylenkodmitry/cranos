use super::{bytes_text, crumbs, footer};

#[test]
fn a_path_splits_into_folders_that_open() {
    let of = |path, root| {
        crumbs(path, root)
            .into_iter()
            .map(|(_, full)| full)
            .collect::<Vec<_>>()
    };
    assert_eq!(of("vol0:/", "vol0:/"), ["vol0:/"]);
    assert_eq!(
        of("vol0:/home/me", "vol0:/"),
        ["vol0:/", "vol0:/home", "vol0:/home/me"]
    );
    assert_eq!(of("/ntfs1/Users/", "/ntfs1/"), ["/ntfs1/", "/ntfs1/Users"]);
    assert_eq!(of("/ram", "/ram"), ["/ram"]);
    assert_eq!(crumbs("/data0/apps", "/data0/")[1].0, "apps");
}

#[test]
fn the_footer_counts_what_the_window_shows() {
    for (rows, hidden, selected, matches, shown) in [
        (6, 0, 0, None, "6 items"),
        (1, 0, 1, None, "1 item"),
        (6, 2, 1, None, "6 items, 2 hidden"),
        (6, 2, 2, None, "2 of 6 items selected"),
        (0, 0, 0, None, "0 items"),
        (6, 2, 3, Some(4), "4 matches"),
        (6, 0, 0, Some(1), "1 match"),
    ] {
        assert_eq!(footer(rows, hidden, selected, matches), shown);
    }
}

#[test]
fn sizes_read_like_a_file_list() {
    for (bytes, shown) in [
        (0, "0 bytes"),
        (999, "999 bytes"),
        (1000, "1 KB"),
        (1_499, "1 KB"),
        (524_288, "524 KB"),
        (999_999, "1 MB"),
        (26_330_624, "26.3 MB"),
        (4_000_000_000, "4 GB"),
        (1_500_000_000_000, "1.5 TB"),
    ] {
        assert_eq!(bytes_text(bytes), shown, "{bytes}");
    }
}
