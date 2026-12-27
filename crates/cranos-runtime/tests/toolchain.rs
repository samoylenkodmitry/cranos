use cranos_runtime::{
    drive,
    toolchain::{CHUNK, Catalog, Id, PAGE, Source, TARGET, digest},
    worker::{
        EACCES, EEXIST, ENOSPC, FdTable, O_CREAT, O_RDONLY, O_TRUNC, O_WRONLY, WORKER_ABI_VERSION,
        Workspace,
    },
};
use sha2::{Digest, Sha256};

struct Disk {
    bytes: Vec<u8>,
    reads: usize,
}

impl Source for Disk {
    fn size(&self) -> usize {
        self.bytes.len()
    }

    async fn read(&mut self, offset: usize, data: &mut [u8]) -> Result<(), &'static str> {
        assert_eq!(offset % PAGE, 0);
        assert_eq!(data.len() % PAGE, 0);
        assert!((PAGE..=CHUNK).contains(&data.len()));
        self.reads += 1;
        cranos_runtime::checkpoint().await;
        data.copy_from_slice(
            self.bytes
                .get(offset..offset + data.len())
                .ok_or("past end")?,
        );
        Ok(())
    }
}

fn run<T>(job: impl Future<Output = T>) -> T {
    drive(job, || Ok(()))
}

fn library(name: &str) -> String {
    format!("lib/rustlib/{TARGET}/lib/lib{name}-01.rlib")
}

fn inputs() -> Vec<(String, Vec<u8>)> {
    let mut files = vec![
        (
            format!("{TARGET}.json"),
            include_bytes!("../../../x86_64-unknown-cranos.json").to_vec(),
        ),
        (
            "link/app.ld".into(),
            include_bytes!("../../cranos-user/app.ld").to_vec(),
        ),
        (
            "link/sandbox.ld".into(),
            include_bytes!("../../../scripts/sandbox.ld").to_vec(),
        ),
    ];
    for name in [
        "core",
        "alloc",
        "std",
        "compiler_builtins",
        "panic_abort",
        "cranos_hosted",
    ] {
        files.push((
            library(name),
            vec![19; if name == "core" { CHUNK + 7 } else { 7 }],
        ));
        files.push((library(name).replace(".rlib", ".rmeta"), vec![13; 8]));
    }
    files.sort();
    files
}

fn image(files: Vec<(String, Vec<u8>)>, abi: u64) -> (Disk, Id) {
    let mut index = format!(
        "rustc=1.101.0-nightly\ncommit={:040x}\ntarget={TARGET}\nabi={abi:016x}\n",
        1
    );
    for (name, bytes) in &files {
        index.push_str(&format!(
            "{:x} {} {name}\n",
            Sha256::digest(bytes),
            bytes.len()
        ));
    }
    let pin: Id = Sha256::digest(index.as_bytes()).into();
    let mut bytes = vec![0; PAGE];
    bytes[..8].copy_from_slice(b"CRANBLD1");
    bytes[8..12].copy_from_slice(&(index.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes.extend_from_slice(index.as_bytes());
    bytes.resize(bytes.len().next_multiple_of(PAGE), 0);
    for (_, data) in files {
        bytes.extend(data);
        bytes.resize(bytes.len().next_multiple_of(PAGE), 0);
    }
    (Disk { bytes, reads: 0 }, pin)
}

#[test]
fn pin_limits_and_volume_bounds_precede_payload_reads() {
    assert!(digest(&"é".repeat(32)).is_err());
    let (mut disk, pin) = image(inputs(), WORKER_ABI_VERSION);
    assert!(run(Catalog::open(&mut disk, [0; 32])).unwrap().is_none());
    assert_eq!(disk.reads, 1);
    disk.bytes.pop();
    assert_eq!(
        run(Catalog::open(&mut disk, pin)).unwrap_err(),
        "build volume length mismatch"
    );
    disk.bytes[PAGE] ^= 1;
    assert_eq!(
        run(Catalog::open(&mut disk, pin)).unwrap_err(),
        "manifest digest mismatch"
    );
    disk.bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        run(Catalog::open(&mut disk, pin)).unwrap_err(),
        "invalid build volume header"
    );
    assert_eq!(disk.reads, 6);
}

#[test]
fn incompatible_or_ambiguous_catalogs_fail_even_with_their_own_pin() {
    let bad = |files, abi| {
        let (mut disk, pin) = image(files, abi);
        run(Catalog::open(&mut disk, pin)).unwrap_err()
    };
    assert_eq!(bad(inputs(), 0), "incompatible target or worker ABI");
    let mut files = inputs();
    files.insert(0, files[0].clone());
    assert_eq!(
        bad(files, WORKER_ABI_VERSION),
        "invalid or unordered manifest path"
    );
    let mut files = inputs();
    files[0].0 = "../x".into();
    assert_eq!(
        bad(files, WORKER_ABI_VERSION),
        "invalid or unordered manifest path"
    );
    let mut files = inputs();
    files.remove(0);
    assert_eq!(bad(files, WORKER_ABI_VERSION), "incomplete library pair");
    let mut files = inputs();
    files.retain(|(name, _)| !name.contains("/libstd-"));
    assert_eq!(
        bad(files, WORKER_ABI_VERSION),
        "missing or ambiguous sysroot library"
    );
    for (name, err) in [
        (
            "x86_64-unknown-cranos.json",
            "target specification mismatch",
        ),
        ("link/app.ld", "linker script mismatch"),
        ("link/sandbox.ld", "linker script mismatch"),
    ] {
        let mut files = inputs();
        files.iter_mut().find(|entry| entry.0 == name).unwrap().1[0] ^= 1;
        assert_eq!(bad(files, WORKER_ABI_VERSION), err);
    }
}

#[test]
fn interrupted_reads_release_the_source_and_each_load_rechecks_the_bytes() {
    let (mut disk, pin) = image(inputs(), WORKER_ABI_VERSION);
    let catalog = run(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let core = catalog.find(&library("core")).unwrap();
    assert_eq!(
        run(core.load(&mut disk, CHUNK)),
        Err("toolchain input exceeds memory budget")
    );
    assert_eq!(disk.reads, 2);
    assert_eq!(
        drive(core.verify(&mut disk), || Err(Err("cancelled"))),
        Err("cancelled")
    );
    assert_eq!(disk.reads, 3);
    run(core.verify(&mut disk)).unwrap();
    assert_eq!(disk.reads, 5);
    let end = disk.bytes.windows(64).position(|b| b == [19; 64]).unwrap() + core.size - 1;
    disk.bytes[end] ^= 1;
    assert_eq!(
        run(core.load(&mut disk, core.size)),
        Err("toolchain file digest mismatch")
    );
}

#[test]
fn grants_check_combined_quota_before_io_and_never_expose_unselected_files() {
    let (mut disk, pin) = image(inputs(), WORKER_ABI_VERSION);
    let catalog = run(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let core = library("core");
    let files = [core.clone(), library("std")];
    assert_eq!(
        run(catalog.grant(&mut disk, Workspace::new(4, CHUNK + 13), &files)).unwrap_err(),
        "toolchain inputs exceed workspace quota"
    );
    assert_eq!(
        run(catalog.grant(
            &mut disk,
            Workspace::default(),
            &[core.clone(), core.clone()]
        ))
        .unwrap_err(),
        "duplicate toolchain input"
    );
    assert_eq!(disk.reads, 2);
    let mut ws = run(catalog.grant(&mut disk, Workspace::new(4, CHUNK + 14), &files)).unwrap();
    assert!(ws.get("link/app.ld").is_none());
    assert_eq!(ws.insert("out", vec![0]), Err(ENOSPC));
    assert_eq!(ws.insert(&core, vec![]), Err(EACCES));
    assert_eq!(ws.remove(&core), Err(EACCES));
    let mut fds = FdTable::default();
    assert_eq!(fds.open(&mut ws, &core, O_WRONLY | O_TRUNC), Err(EACCES));
    let fd = fds.open(&mut ws, &core, O_RDONLY).unwrap();
    let mut head = [0; 4];
    assert_eq!(fds.read(&ws, fd, &mut head), Ok(4));
    assert_eq!(head, [19; 4]);
    let mut ws = Workspace::default();
    let stale = fds.open(&mut ws, "file", O_WRONLY | O_CREAT).unwrap();
    assert_eq!(ws.insert_input("file", vec![1]), Err(EEXIST));
    ws.remove("file").unwrap();
    ws.insert_input("file", vec![2]).unwrap();
    assert_eq!(fds.write(&mut ws, stale, &[3]), Err(EACCES));
    assert_eq!(ws.get("file"), Some([2].as_slice()));
}

#[test]
fn grant_with_executable_enforces_explicit_selection_and_excludes_exec_from_workspace() {
    let mut entries = inputs();
    entries.push(("bin/rustc".into(), vec![0x7f; 64]));
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut disk, pin) = image(entries, WORKER_ABI_VERSION);
    let catalog = run(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let core = library("core");
    let before = disk.reads;

    // Missing executable grant fails before reading any payload.
    assert_eq!(
        run(catalog.grant_with_executable(
            &mut disk,
            Workspace::default(),
            std::slice::from_ref(&core),
            Some("bin/rustc"),
        ))
        .unwrap_err(),
        "missing toolchain executable grant"
    );
    assert_eq!(disk.reads, before);

    // Selected executable loads outside workspace (does not consume workspace quota).
    let (ws, exec) = run(catalog.grant_with_executable(
        &mut disk,
        Workspace::new(4, CHUNK + 7),
        &["bin/rustc".into(), core.clone()],
        Some("bin/rustc"),
    ))
    .unwrap();
    assert_eq!(exec.as_deref(), Some([0x7f; 64].as_slice()));
    assert!(ws.get("bin/rustc").is_none());
    assert_eq!(ws.get(&core).map(<[u8]>::len), Some(CHUNK + 7));
}
