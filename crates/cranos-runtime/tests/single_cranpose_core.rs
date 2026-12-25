use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn cranpose_package_counts(lockfile: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let mut in_package = false;
    for raw_line in lockfile.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            in_package = true;
            continue;
        }
        if line.starts_with('[') {
            in_package = false;
            continue;
        }
        if !in_package {
            continue;
        }
        if let Some(rest) = line.strip_prefix("name = \"")
            && let Some(name) = rest.strip_suffix('"')
            && name.starts_with("cranpose")
        {
            *counts.entry(name.to_owned()).or_insert(0) += 1;
        }
    }
    counts
}

#[test]
fn workspace_lockfile_has_single_cranpose_graph() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let lockfile =
        fs::read_to_string(workspace_root.join("Cargo.lock")).expect("read workspace Cargo.lock");
    let counts = cranpose_package_counts(&lockfile);

    assert_eq!(
        counts.get("cranpose-core").copied(),
        Some(1),
        "duplicate cranpose-core breaks TLS ACTIVE_COMPOSER across crates"
    );

    let duplicates: Vec<_> = counts.into_iter().filter(|(_, count)| *count > 1).collect();
    assert!(
        duplicates.is_empty(),
        "workspace Cargo.lock must resolve a single version/source per cranpose* crate, found duplicates: {duplicates:?}"
    );
}

#[test]
fn parser_detects_duplicate_cranpose_core_entries() {
    let sample = r#"
[[package]]
name = "cranpose-core"
version = "0.32.0"

[[package]]
name = "cranpose-core"
version = "0.33.1"
"#;
    let counts = cranpose_package_counts(sample);
    assert_eq!(counts.get("cranpose-core").copied(), Some(2));
}
