use cranos_runtime::{
    builder::NativeBuildSpec,
    checkpoint, drive,
    source_store::frozen::Volume,
    toolchain::{Id, PAGE, Source},
    worker::EACCES,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

struct Disk(Vec<u8>);

impl Source for Disk {
    fn size(&self) -> usize {
        self.0.len()
    }
    async fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), &'static str> {
        assert_eq!(offset % PAGE, 0);
        assert_eq!(out.len() % PAGE, 0);
        checkpoint().await;
        out.copy_from_slice(&self.0[offset..offset + out.len()]);
        Ok(())
    }
}

const GRAPH: &str = "dep 2021 vendor/dep/src/lib.rs +alloc\nlib 2024 cranos/lib.rs renamed=0\napp 2024 cranos/main.rs lib=1\n";

fn volume(graph: &str) -> (Disk, Id) {
    let plan = format!("v1 {} {}\n{graph}", "aa".repeat(32), "bb".repeat(32));
    let mut bytes = vec![0; 2 * PAGE];
    let mut index = String::new();
    let mut seen = BTreeSet::new();
    for (name, data) in [
        ("cranos/Cargo.lock", "version = 4"),
        ("cranos/lib.rs", "shared input"),
        ("cranos/main.rs", "entry"),
        ("plan", &plan),
        ("vendor/dep/src/lib.rs", "shared input"),
    ] {
        let id = Sha256::digest(data);
        index.push_str(&format!("{id:x} 644 {} {name}\n", data.len()));
        if seen.insert(id) {
            bytes.extend_from_slice(data.as_bytes());
            bytes.resize(bytes.len().next_multiple_of(PAGE), 0);
        }
    }
    let pin = Id::from(Sha256::digest(&index));
    bytes[..8].copy_from_slice(b"CRANSRC1");
    bytes[8..12].copy_from_slice(&(index.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + index.len()].copy_from_slice(index.as_bytes());
    (Disk(bytes), pin)
}

fn run<T>(future: impl Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

#[test]
fn source_grants_and_intermediate_artifacts_are_immutable() {
    let (mut disk, pin) = volume(GRAPH);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let (mut ws, plan) = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(plan.snapshot, [0xbb; 32]);
    assert_eq!(ws.file_count(), 4);
    assert_eq!(ws.get("plan"), None);
    assert_eq!(ws.get("vendor/dep/src/lib.rs"), ws.get("cranos/lib.rs"));
    assert_eq!(ws.insert("cranos/lib.rs", vec![1]), Err(EACCES));
    let steps = plan.invocations(false).collect::<Vec<_>>();
    assert_eq!(steps.len(), 3);
    assert!(steps[0].0.contains(&"--cfg=feature=\"alloc\"".into()));
    assert!(
        steps[1]
            .0
            .contains(&format!("--extern=renamed=/{}", steps[0].1))
    );
    assert!(
        steps[2]
            .0
            .contains(&format!("--extern=lib=/{}", steps[1].1))
    );
    assert!(!steps[2].0.iter().any(|a| a.contains("renamed")));
    assert!(steps[2].0.contains(&"--crate-type=staticlib".into()));
    assert!(ws.clone().seal_output("cranos/lib.rs").is_err());
    assert!(ws.clone().seal_output("tmp/missing").is_err());
    let old = ws.total_bytes();
    ws.insert("out/unexpected", vec![0; 4096]).unwrap();
    ws.mkdir("empty").unwrap();
    let lib = &steps[0].1;
    ws.insert(lib, vec![1; 20]).unwrap();
    let mut sealed = ws.seal_output(lib).unwrap();
    assert!(!sealed.is_dir("empty"));
    assert!(sealed.get("out/unexpected").is_none());
    assert_eq!(sealed.total_bytes(), old + 20);
    assert_eq!(sealed.insert(lib, vec![0]), Err(EACCES));
}

#[test]
fn rejects_ambiguous_edges_and_unsupported_arguments() {
    for bad in [
        GRAPH.replace("lib=1", "lib=2"),
        GRAPH.replace("lib=1", "lib=0"),
        GRAPH.replace("lib=1", "lib=1 lib=0"),
        GRAPH.replace("lib=1", "cranos_hosted=1"),
        GRAPH.replace("lib=1", "-Cpanic=unwind"),
        GRAPH.replace("+alloc", "+alloc +alloc"),
        GRAPH.replace("2021", "2030"),
        GRAPH.replace("cranos/main.rs", "cranos/missing.rs"),
        GRAPH.replace("dep 2021", "--cfg 2021"),
        String::new(),
    ] {
        let (mut disk, pin) = volume(&bad);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(run(vol.load(&mut disk, [0xaa; 32])).is_err(), "{bad}");
    }
}

#[test]
fn verifies_both_pins_and_rechecks_bytes_after_a_cancelled_load() {
    let (mut disk, pin) = volume(GRAPH);
    assert!(run(Volume::open(&mut disk, [0; 32])).unwrap().is_none());
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert!(matches!(
        run(vol.load(&mut disk, [0; 32])),
        Err("frozen toolchain mismatch")
    ));
    let mut polls = 0;
    let cancelled = drive(vol.load(&mut disk, [0xaa; 32]), || {
        polls += 1;
        if polls == 3 {
            Err(Err("cancelled"))
        } else {
            Ok(())
        }
    });
    assert!(matches!(cancelled, Err("cancelled")));
    assert!(run(vol.load(&mut disk, [0xaa; 32])).is_ok());
    disk.0[3 * PAGE] ^= 1;
    assert!(matches!(
        run(vol.load(&mut disk, [0xaa; 32])),
        Err("invalid source object")
    ));
    disk.0.pop();
    assert!(run(Volume::open(&mut disk, pin)).is_err());
    disk.0[PAGE] ^= 1;
    assert!(matches!(
        run(Volume::open(&mut disk, pin)),
        Err("manifest digest mismatch")
    ));
}

#[test]
fn frozen_commands_require_explicit_pins_and_execution() {
    let pin = "af".repeat(32);
    let parse = NativeBuildSpec::parse_command;
    let cmd = format!("build --frozen {pin}");
    let spec = parse(&cmd).unwrap();
    assert_eq!(spec.frozen, Some([0xaf; 32]));
    assert!(!spec.exec);
    assert!(parse(&format!("{cmd} --exec")).unwrap().exec);
    for s in [
        "build --frozen",
        "build --frozen 1234",
        "build --frozen --exec",
        &format!("{cmd} --sandbox"),
        &format!("{cmd} # --exec"),
    ] {
        assert!(parse(s).is_err());
    }
}

/// The offline-sources job supplies a real volume from the Python exporter.
#[test]
#[ignore = "requires an exported source volume"]
fn published_cargo_projection() {
    use cranos_runtime::toolchain::digest;
    let mut disk = Disk(std::fs::read(std::env::var("CRANOS_TEST_VOLUME").unwrap()).unwrap());
    let pin = digest(&std::env::var("CRANOS_TEST_PIN").unwrap()).unwrap();
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let mut toolchain = [0; 32];
    toolchain[31] = 1;
    let (ws, plan) = run(vol.load(&mut disk, toolchain)).unwrap();
    assert_eq!(
        ws.get("cranos/Cargo.lock"),
        Some(include_bytes!("../../../Cargo.lock").as_slice())
    );
    let steps = plan.invocations(false).collect::<Vec<_>>();
    assert_eq!(steps.len(), 3);
    let root = &steps[2].0;
    assert!(
        root.iter()
            .any(|arg| arg.starts_with("--extern=cranos_boot_info="))
    );
    assert!(root.iter().any(|arg| arg.starts_with("--extern=hex=")));
    assert!(
        steps
            .iter()
            .any(|(args, _)| args.contains(&"--cfg=feature=\"alloc\"".into()))
    );
}
