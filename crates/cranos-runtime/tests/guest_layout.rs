//! A list of what a running guest sees: the addresses and the features of its devices, the numbers and
//! the structures of its calls and the features of its processor. A guest from an older copy goes on
//! with the old values. So a change of this list needs a new GUEST_LAYOUT, or a proof that an old copy
//! still fits.
//!
//! The list comes from the constants in the source and from the results of the rules of the runtime. The
//! kernel does not build for the host, so the test reads its text.

use cranos_runtime::vm_snapshot::{GUEST_LAYOUT, sha256_chunk};
use cranos_runtime::{mp_table, svm_xstate, window_protocol_v2 as v2};
use std::fs;
use std::path::{Path, PathBuf};

const KEPT: &str = include_str!("guest_layout.txt");

/// The constants that a guest knows. A `*` stands for any letters.
const CONSTANTS: [(&str, &[&str]); 16] = [
    ("cranos-kernel/src/gpu_bridge.rs", &["VENUS_SHM_GUEST_BASE"]),
    ("cranos-kernel/src/live_window.rs", &["SURFACE_META_*"]),
    ("cranos-kernel/src/svm.rs", &["*_PIC_IRQ", "SHARED_FB_GPA"]),
    ("cranos-kernel/src/svm_mmio.rs", &["*_BASE", "VIRTIO_DEV_*"]),
    ("cranos-kernel/src/svm_mmio/blk.rs", &["*"]),
    ("cranos-runtime/src/clipboard.rs", &["WIRE_MAGIC"]),
    ("cranos-runtime/src/gpu_service.rs", &["VIRTIO_GPU_*", "VENUS_GUEST_FEATURES"]),
    ("cranos-runtime/src/guest_memory.rs", &["LOW_RAM_*", "HIGH_RAM_*"]),
    ("cranos-runtime/src/ioapic.rs", &["IOAPIC_MMIO_*"]),
    ("cranos-runtime/src/mp_table.rs", &["*_GPA", "*_BASE"]),
    ("cranos-runtime/src/surface.rs", &["*"]),
    ("cranos-runtime/src/svm_xstate.rs", &["*"]),
    ("cranos-runtime/src/vfs_bridge.rs", &["*"]),
    ("cranos-runtime/src/virtio_balloon.rs", &["VIRTIO_*", "BALLOON_*"]),
    ("cranos-runtime/src/vm_snapshot.rs", &["SNAPSHOT_COOKIE_*", "SNAP_FLAG_*"]),
    (
        "cranos-runtime/src/window_protocol_v2.rs",
        &["WM_V2_*", "CLOSE_REQUEST", "POINTER_LEAVE", "SCALE_*", "STATE_*", "REQUEST_SHIFT", "META_*", "PRESENT_*"],
    ),
];
/// The numbers of the calls to CranOS begin with these digits.
const CALL: &str = "0xC4A0_";

fn crates() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().into()
}

/// The text without comments and with one space between two words.
fn code(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let lines = text.lines().map(|line| line.split("//").next().unwrap());
    lines.flat_map(str::split_whitespace).collect::<Vec<_>>().join(" ")
}

/// The constants with their values, in the order of the file.
fn constants(code: &str) -> Vec<(&str, &str)> {
    let parts = code.split("const ").skip(1).filter_map(|rest| {
        let (name, rest) = rest.split_once(':')?;
        let is_name = name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        let (value, _) = rest.split_once(" = ")?.1.split_once(';')?;
        is_name.then_some((name, value))
    });
    parts.collect()
}

fn fits(name: &str, rule: &str) -> bool {
    match (rule.strip_suffix('*'), rule.strip_prefix('*')) {
        (Some(start), _) => name.starts_with(start),
        (_, Some(end)) => name.ends_with(end),
        _ => name == rule,
    }
}

fn sources(folder: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, found);
        } else if path.extension().is_some_and(|end| end == "rs") {
            found.push(path);
        }
    }
}

/// The text from `start` to the bracket that closes its first one.
fn block<'a>(code: &'a str, start: &str, brackets: [char; 2]) -> &'a str {
    let at = code.find(start).unwrap_or_else(|| panic!("no {start}"));
    let mut open = 0;
    for (len, letter) in code[at..].char_indices() {
        if letter == brackets[0] {
            open += 1;
        } else if letter == brackets[1] {
            open -= 1;
            if open == 0 {
                return &code[at..at + len + 1];
            }
        }
    }
    panic!("{start} has no end");
}

fn sum(data: &[u8]) -> String {
    sha256_chunk(data)[..6].iter().map(|byte| format!("{byte:02x}")).collect()
}

fn layout() -> String {
    let crates = crates();
    let mut out = format!("GUEST_LAYOUT = {GUEST_LAYOUT}\n");
    let mut files = Vec::new();
    sources(&crates.join("cranos-kernel/src"), &mut files);
    sources(&crates.join("cranos-runtime/src"), &mut files);

    out += "\nCalls\n";
    let texts: Vec<String> = files.iter().map(|path| code(path)).collect();
    let mut calls: Vec<String> = texts
        .iter()
        .flat_map(|text| constants(text))
        .filter(|(_, value)| value.starts_with(CALL))
        .map(|(name, value)| format!("{value} {name}\n"))
        .collect();
    calls.sort();
    calls.dedup();
    out.extend(calls);

    for (file, rules) in CONSTANTS {
        out += &format!("\n{file}\n");
        let text = code(&crates.join(file));
        let mut found = constants(&text);
        found.retain(|(name, _)| rules.iter().any(|rule| fits(name, rule)));
        assert!(!found.is_empty(), "{file} has no {rules:?}");
        out.extend(found.iter().map(|(name, value)| format!("{name} = {value}\n")));
    }

    out += "\nDevices: kind, features, queues\n";
    let mut devices: Vec<String> = texts
        .iter()
        .flat_map(|text| text.match_indices("VirtioMmioDev::new(").map(|(at, _)| &text[at..]))
        .map(|call| {
            let call = block(call, "VirtioMmioDev::new(", ['(', ')']);
            format!("{}\n", call.replace("( ", "(").replace(", )", ")"))
        })
        .collect();
    devices.sort();
    devices.dedup();
    out.extend(devices);

    out += "\nStructures\n";
    let text = code(&crates.join("cranos-runtime/src/window_protocol_v2.rs"));
    for name in ["WindowMetaV2", "PresentV2"] {
        out += &format!("{}\n", block(&text, &format!("pub struct {name} {{"), ['{', '}']));
    }
    out += &format!("bytes {} {}\n", size_of::<v2::WindowMetaV2>(), size_of::<v2::PresentV2>());
    let tables = mp_table::build_mp_tables(4, 0, 0).unwrap();
    out += &format!("MP tables {}\n", sum(format!("{tables:?}").as_bytes()));

    out += "\nProcessor: the features that a full one shows, and the sums of its rules\n";
    let all = u32::MAX;
    for saves in [false, true] {
        let one = svm_xstate::filter_cpuid_leaf1_ecx(all, 0, saves, true);
        let seven = svm_xstate::filter_cpuid_leaf7_ebx(all, saves, true);
        out += &format!("XSAVE {saves}: 1.ecx {one:08x}, 7.ebx {seven:08x}\n");
        for leaf in 0..3 {
            out += &format!("  d.{leaf} {:x?}\n", svm_xstate::cpuid_xsave_leaf(leaf, 7, 1, saves));
        }
    }
    out += &format!("7.edx {:08x}\n", svm_xstate::filter_cpuid_leaf7_edx(all));
    out += &format!("80000008.ebx {:08x}\n", svm_xstate::filter_cpuid_ext8_ebx(all));
    for file in ["svm.rs", "svm_smp.rs"] {
        let text = code(&crates.join("cranos-kernel/src").join(file));
        for exit in ["VMEXIT_CPUID", "VMEXIT_MSR"] {
            let rules = block(&text, &format!("{exit} => {{"), ['{', '}']);
            out += &format!("{file} {exit} {}\n", sum(rules.as_bytes()));
        }
    }
    out
}

#[test]
fn a_change_for_the_guest_needs_a_new_number() {
    let now = layout();
    if now == KEPT {
        return;
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("guest_layout.txt");
    fs::write(&path, &now).unwrap();
    let only = |text: &str, other: &str, sign| -> String {
        let lines = text.lines().filter(|line| !other.lines().any(|other| other == *line));
        lines.map(|line| format!("{sign} {line}\n")).collect()
    };
    panic!(
        "A running guest sees something else now. Raise GUEST_LAYOUT, or show that an old copy still fits. \
         Then copy {} to tests/guest_layout.txt.\n{}{}",
        path.display(),
        only(KEPT, &now, '-'),
        only(&now, KEPT, '+'),
    );
}
