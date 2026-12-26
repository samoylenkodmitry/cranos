use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::collections::BTreeMap;
use std::future::Future;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DEV_STORE_MAGIC, DevCaller, DevLedger, DevOp, NewReceipt,
    SourceSearchBuffer, SourceSnapshotStore, hex_decode_32, validate_snapshot_path,
};
use cranos_runtime::file_ops::rules::{Access, Hiberfile};
use cranos_runtime::file_ops::{
    Change, Claim, Clash, Done, Fault, Place, Progress, Request, Seen, Storage, Volume, Way,
    is_safe_relative_subpath, is_unfinished, run, trash_files,
};
use cranos_runtime::generated_app::{
    AppEvaluator, AppHost, AppRegistry, AppRights, AppStateSnapshot, CandidateSpec, EvaluatedFrame,
    FakeClock, PreviewDiagnostic, PreviewInteraction, PreviewServices, RecordedTelemetry,
    StateValue, authorize_intrinsic,
};
use cranos_runtime::registry::{File, Registry, Value};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::tasks::Sensor;
use cranos_runtime::vfs_bridge::*;
use cranos_runtime::warm_handoff::PhysRange;
use cranos_runtime::warm_handoff_quiesce::{
    ApParkState, BareMetalHandoffRegions, BareMetalQuiesceSpec, BorrowedWarmReceipt,
    GuestWorkloadState, PciDeviceKind, PciDeviceQuiesceRecord, PersistentFlushReceipt,
    QuiesceBackend, QuiesceCompletionReport, QuiesceError, QuiescePhase, RollbackReport,
    WARM_LEDGER_RING_CAPACITY, WarmHandoffLedger, WarmHandoffOutcome, WarmHandoffQuiescePlan,
    WarmHandoffReceipt, execute_quiesce_sequence, run_selftest,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_MEASURE_LOCK: Mutex<()> = Mutex::new(());

struct CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    let _guard = ALLOC_MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    (
        out,
        (
            HOT_ALLOC_CALLS.load(Ordering::SeqCst),
            HOT_REALLOC_CALLS.load(Ordering::SeqCst),
            HOT_ALLOC_BYTES.load(Ordering::SeqCst),
        ),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FsNode {
    Folder,
    File(Vec<u8>),
    Link(String),
}

struct FakeStorage {
    tree: Mutex<BTreeMap<String, FsNode>>,
    volumes: Vec<Volume>,
    claims: Mutex<Vec<Claim>>,
}

impl FakeStorage {
    fn new(entries: &[(&str, FsNode)]) -> Self {
        let mut tree: BTreeMap<String, FsNode> = ["/vol0", "/vol1", "/exfat0"]
            .into_iter()
            .map(|r| (String::from(r), FsNode::Folder))
            .collect();
        for (path, node) in entries {
            let mut prefix = *path;
            while let Some((dir, _)) = prefix.rsplit_once('/') {
                if dir.is_empty() || dir.matches('/').count() < 1 {
                    break;
                }
                tree.entry(String::from(dir)).or_insert(FsNode::Folder);
                prefix = dir;
            }
            tree.insert(String::from(*path), node.clone());
        }
        Self {
            tree: Mutex::new(tree),
            volumes: vec![
                Volume {
                    name: String::from("vol0"),
                    fs: FsKind::Ext4,
                    access: Access::Write,
                    mounted: true,
                    hiberfile: Hiberfile::Missing,
                },
                Volume {
                    name: String::from("vol1"),
                    fs: FsKind::Ext4,
                    access: Access::Write,
                    mounted: true,
                    hiberfile: Hiberfile::Missing,
                },
                Volume {
                    name: String::from("exfat0"),
                    fs: FsKind::Exfat,
                    access: Access::Write,
                    mounted: true,
                    hiberfile: Hiberfile::Missing,
                },
            ],
            claims: Mutex::new(Vec::new()),
        }
    }

    fn run_change(&self, change: Change) -> Result<Done, String> {
        drive(run(self, &change))
    }

    fn snapshot_tree(&self) -> BTreeMap<String, FsNode> {
        self.tree.lock().unwrap().clone()
    }
}

fn drive<T>(work: impl Future<Output = T>) -> T {
    cranos_runtime::drive(work, || Ok(()))
}

fn place(path: &str) -> Place {
    Place::parse(path).unwrap()
}

fn seen(path: &str, is_dir: bool) -> Seen {
    Seen {
        place: place(path),
        is_dir: Some(is_dir),
        size: None,
    }
}

impl Storage for FakeStorage {
    async fn call(&self, request: Request) -> Result<VfsMessage, Fault> {
        let mut tree = self.tree.lock().unwrap();
        let mut reply = VfsMessage {
            status: 0,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        };
        let payload = &request.payload;
        if request.op == OP_RENAME {
            let at = request.aux0 as usize;
            let from =
                core::str::from_utf8(&payload[..at]).map_err(|_| Fault::Status(STATUS_EINVAL))?;
            let to =
                core::str::from_utf8(&payload[at..]).map_err(|_| Fault::Status(STATUS_EINVAL))?;
            if !tree.contains_key(from) {
                return Err(Fault::Status(STATUS_ENOENT));
            }
            let dest_exists = if to.starts_with("/exfat0/") {
                tree.keys().any(|k| k.eq_ignore_ascii_case(to))
            } else {
                tree.contains_key(to)
            };
            if dest_exists {
                return Err(Fault::Status(STATUS_EEXIST));
            }
            if from.contains("/part/") != to.contains("/part/") {
                return Err(Fault::Status(STATUS_EXDEV));
            }
            let prefix = format!("{from}/");
            let children: Vec<String> = tree
                .keys()
                .filter(|k| k.starts_with(&prefix))
                .cloned()
                .collect();
            for child in children {
                let node = tree.remove(&child).unwrap();
                let target = format!("{to}{}", &child[from.len()..]);
                tree.insert(target, node);
            }
            let root = tree.remove(from).unwrap();
            tree.insert(String::from(to), root);
            return Ok(reply);
        }

        let len = if matches!(request.op, OP_WRITE | OP_SYMLINK) {
            request.aux0 as usize
        } else {
            payload.len()
        };
        let path =
            core::str::from_utf8(&payload[..len]).map_err(|_| Fault::Status(STATUS_EINVAL))?;
        let existing = tree.get(path).cloned();
        match (request.op, existing) {
            (OP_MKDIR | OP_CREATE, Some(_)) => return Err(Fault::Status(STATUS_EEXIST)),
            (OP_MKDIR, None) => {
                tree.insert(String::from(path), FsNode::Folder);
            }
            (OP_CREATE, None) => {
                tree.insert(String::from(path), FsNode::File(Vec::new()));
            }
            (OP_SYMLINK, None) => {
                let link = core::str::from_utf8(&payload[len..])
                    .map_err(|_| Fault::Status(STATUS_EINVAL))?;
                tree.insert(String::from(path), FsNode::Link(String::from(link)));
            }
            (_, None) => return Err(Fault::Status(STATUS_ENOENT)),
            (OP_STAT, Some(node)) => match node {
                FsNode::Folder => {
                    reply.arg1 = FLAG_IS_DIR;
                    reply.aux0 = 0o040_750;
                }
                FsNode::Link(_) => {
                    reply.arg1 = FLAG_IS_SYMLINK;
                    reply.aux0 = 0o120_777;
                }
                FsNode::File(data) => {
                    reply.arg0 = data.len() as u64;
                    reply.aux0 = 0o100_640;
                    reply.aux1 = data
                        .iter()
                        .fold(1u32, |h, &b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
                }
            },
            (OP_READDIR, Some(FsNode::Folder)) => {
                let prefix = format!("{path}/");
                let start = prefix.len();
                let entries: Vec<VfsDirEntry> = tree
                    .iter()
                    .filter(|(k, _)| k.starts_with(&prefix) && !k[start..].contains('/'))
                    .map(|(k, n)| VfsDirEntry {
                        name: String::from(&k[start..]),
                        is_dir: matches!(n, FsNode::Folder),
                        size: match n {
                            FsNode::File(d) => d.len() as u64,
                            _ => 0,
                        },
                    })
                    .collect();
                for (index, entry) in entries.iter().enumerate().skip(request.arg0 as usize) {
                    if reply.payload.len() + 12 + entry.name.len() > 300 {
                        reply.arg1 = index as u32;
                        break;
                    }
                    reply.payload.extend([u8::from(entry.is_dir), 0]);
                    reply
                        .payload
                        .extend((entry.name.len() as u16).to_le_bytes());
                    reply.payload.extend(entry.size.to_le_bytes());
                    reply.payload.extend(entry.name.as_bytes());
                }
            }
            (OP_READ, Some(FsNode::File(data))) => {
                let off = request.arg0 as usize;
                let max = request.arg1 as usize;
                if off < data.len() {
                    let end = (off + max).min(data.len());
                    reply.payload.extend_from_slice(&data[off..end]);
                }
            }
            (OP_READLINK, Some(FsNode::Link(target))) => {
                reply.payload.extend_from_slice(target.as_bytes());
            }
            (OP_CHMOD | OP_UTIMENS | OP_FSYNC, Some(_)) => {}
            (OP_STATFS, Some(FsNode::Folder)) => {
                let words = [0u64, 0, 1 << 30, 0, 0, 1];
                for w in words {
                    reply.payload.extend_from_slice(&w.to_le_bytes());
                }
            }
            (OP_WRITE, Some(FsNode::File(mut data))) => {
                let at = request.arg0 as usize;
                let chunk = &payload[len..];
                if data.len() < at + chunk.len() {
                    data.resize(at + chunk.len(), 0);
                }
                data[at..at + chunk.len()].copy_from_slice(chunk);
                reply.arg0 = chunk.len() as u64;
                tree.insert(String::from(path), FsNode::File(data));
            }
            (OP_UNLINK, Some(FsNode::Folder)) => return Err(Fault::Status(STATUS_EISDIR)),
            (OP_UNLINK, Some(_)) => {
                tree.remove(path);
            }
            (OP_RMDIR, Some(FsNode::Folder)) => {
                let prefix = format!("{path}/");
                if tree.keys().any(|k| k.starts_with(&prefix)) {
                    return Err(Fault::Status(STATUS_ENOTEMPTY));
                }
                tree.remove(path);
            }
            _ => return Err(Fault::Status(STATUS_EIO)),
        }
        Ok(reply)
    }

    fn volumes(&self) -> Vec<Volume> {
        self.volumes.clone()
    }

    fn claims(&self) -> Vec<Claim> {
        self.claims.lock().unwrap().clone()
    }

    fn cancelled(&self) -> bool {
        false
    }

    fn progress(&self, _progress: Progress) {}
}

struct CountingRegFile {
    bytes: Vec<u8>,
    reads: usize,
    writes: usize,
}

impl CountingRegFile {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            reads: 0,
            writes: 0,
        }
    }
}

impl File for CountingRegFile {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        self.reads += 1;
        let at = at as usize;
        to.copy_from_slice(self.bytes.get(at..at + to.len()).ok_or("outside")?);
        Ok(())
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        self.writes += 1;
        let at = at as usize;
        self.bytes
            .get_mut(at..at + from.len())
            .ok_or("outside")?
            .copy_from_slice(from);
        Ok(())
    }
}

fn make_empty_regf(bins: u32) -> Vec<u8> {
    let size = bins * 4096;
    let mut file = vec![0u8; 4096 + size as usize];
    file[..4].copy_from_slice(b"regf");
    for (at, value) in [
        (4, 7u32),
        (8, 7),
        (20, 1),
        (24, 5),
        (32, 1),
        (36, 32),
        (40, size),
        (44, 1),
    ] {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for bin in (0..size).step_by(4096) {
        let at = 4096 + bin as usize;
        file[at..at + 4].copy_from_slice(b"hbin");
        file[at + 4..at + 8].copy_from_slice(&bin.to_le_bytes());
        file[at + 8..at + 12].copy_from_slice(&4096u32.to_le_bytes());
        file[at + 32..at + 36].copy_from_slice(&(4096u32 - 32).to_le_bytes());
    }
    let root_off = 4096 + 32;
    file[root_off..root_off + 4].copy_from_slice(&(-88i32).to_le_bytes());
    let rk = root_off + 4;
    file[rk..rk + 2].copy_from_slice(b"nk");
    file[rk + 2..rk + 4].copy_from_slice(&0x20u16.to_le_bytes());
    file[rk + 4..rk + 12].copy_from_slice(&[9u8; 8]);
    for list in [28, 32, 40, 48] {
        file[rk + list..rk + list + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    let sk_rel = 32u32 + 88;
    file[rk + 44..rk + 48].copy_from_slice(&sk_rel.to_le_bytes());
    file[rk + 72..rk + 74].copy_from_slice(&4u16.to_le_bytes());
    file[rk + 76..rk + 80].copy_from_slice(b"ROOT");

    let sk_off = 4096 + sk_rel as usize;
    file[sk_off..sk_off + 4].copy_from_slice(&(-48i32).to_le_bytes());
    file[sk_off + 4..sk_off + 6].copy_from_slice(b"sk");
    file[sk_off + 4 + 12] = 1;

    let free_off = 4096 + 168;
    file[free_off..free_off + 4].copy_from_slice(&(4096u32 - 168).to_le_bytes());

    let sum = file[..508]
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |acc, &w| acc ^ u32::from_le_bytes(w));
    file[508..512].copy_from_slice(&sum.to_le_bytes());
    file
}

fn convert_svc_list_to_li(hive: &mut [u8], svc_key_offset: u32) {
    let list_at_off = 4096 + svc_key_offset as usize + 4 + 28;
    let list_at = u32::from_le_bytes(hive[list_at_off..list_at_off + 4].try_into().unwrap());
    let list_off = 4096 + list_at as usize + 4;
    assert_eq!(&hive[list_off..list_off + 2], b"lh");
    let count = usize::from(u16::from_le_bytes(
        hive[list_off + 2..list_off + 4].try_into().unwrap(),
    ));
    hive[list_off..list_off + 2].copy_from_slice(b"li");
    for i in 0..count {
        let mut at = [0u8; 4];
        at.copy_from_slice(&hive[list_off + 4 + i * 8..list_off + 8 + i * 8]);
        hive[list_off + 4 + i * 4..list_off + 8 + i * 4].copy_from_slice(&at);
    }
}

#[derive(Default)]
struct MiniEval {
    step: u64,
}

impl AppEvaluator for MiniEval {
    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        if code.trim().is_empty() {
            return Err(PreviewDiagnostic::parse("empty"));
        }
        Ok(())
    }

    fn eval_frame(
        &mut self,
        _code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        authorize_intrinsic("temp_cpu", host.rights())?;
        self.step = self.step.saturating_add(1);
        state.set_slot("step", StateValue::Int(self.step as i64));
        state.set_text("status", "ok");
        Ok(EvaluatedFrame {
            node_count: 2,
            interactive_controls: vec![String::from("Go"), String::from("Stop")],
            texts: vec![String::from("Ready")],
            queries: vec![(String::from("step"), StateValue::Int(self.step as i64))],
        })
    }

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        _input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        if control == "Go" {
            let cur = match state.slot("step") {
                Some(StateValue::Int(v)) => *v,
                _ => 0,
            };
            state.set_slot("step", StateValue::Int(cur + 1));
        }
        self.eval_frame(code, state, host)
    }

    fn query_output(
        &mut self,
        _code: &str,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        let mut out = frame.queries.clone();
        if let Some(v) = state.slot("step") {
            out.push((String::from("live_step"), v.clone()));
        }
        Ok(out)
    }
}

struct StubBackend {
    fail_flush: bool,
    persisted: Vec<u8>,
}

impl QuiesceBackend for StubBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        Ok(guests
            .iter()
            .map(|g| {
                let mut c = g.clone();
                c.dma_in_flight = false;
                c.dirty_writes_pending = false;
                c.paused = true;
                c
            })
            .collect())
    }

    fn resume_guests(&mut self, _paused: &[GuestWorkloadState]) -> Result<(), String> {
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        if self.fail_flush {
            return Ok(PersistentFlushReceipt {
                snapshot_clean: false,
                home_volume_clean: true,
                esp_metadata_clean: true,
                durable_epoch: 1,
            });
        }
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 99,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        Ok(vec![ApParkState::Parked; online_cpus.saturating_sub(1)])
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        self.persisted.clear();
        self.persisted.extend_from_slice(encoded_ledger);
        Ok(())
    }
}

fn sample_quiesce_spec(devices_len: usize, ap_count: usize) -> BareMetalQuiesceSpec {
    let mut devices = Vec::with_capacity(devices_len);
    for i in 0..devices_len {
        devices.push(PciDeviceQuiesceRecord::new_active(
            (i / 32) as u8,
            ((i / 4) % 8) as u8,
            (i % 4) as u8,
            0x10DE,
            0x3000 + i as u16,
            match i % 4 {
                0 => PciDeviceKind::Nvme,
                1 => PciDeviceKind::Gpu,
                2 => PciDeviceKind::Xhci,
                _ => PciDeviceKind::Nic,
            },
        ));
    }
    BareMetalQuiesceSpec {
        handoff_id: 77,
        source_kernel_sha256: [0x11; 32],
        target_kernel_sha256: [0x22; 32],
        target_slot: String::from("slot-b"),
        online_cpus: 1 + ap_count,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 30,
        ap_park_timeout_us: 20_000,
        guests: vec![GuestWorkloadState {
            guest_id: 10,
            label: String::from("linux-gui"),
            is_gpu_service: false,
            dma_in_flight: true,
            dirty_writes_pending: true,
            paused: false,
        }],
        devices,
        regions: BareMetalHandoffRegions {
            trampoline: PhysRange::new(0x0010_0000, 0x0001_0000),
            staged_elf: PhysRange::new(0x0200_0000, 0x0080_0000),
            boot_info: PhysRange::new(0x0400_0000, 0x0004_0000),
            framebuffer: Some(PhysRange::new(0xE000_0000, 0x0080_0000)),
            acpi_nvs: vec![PhysRange::new(0x2000_0000, 0x0002_0000)],
        },
    }
}

#[test]
fn file_ops_transfer_and_trash_parity_zero_alloc_paths_and_adversarial_probes() {
    assert!(is_unfinished(".cran-copy-1"));
    assert!(is_unfinished(".cran-copy-99"));
    assert!(!is_unfinished(".cran-copy-0"));
    assert!(!is_unfinished(".cran-copy-100"));

    let mut entries: Vec<(&str, FsNode)> = vec![
        ("/vol0/src/plain.txt", FsNode::File(b"hello-plain".to_vec())),
        (
            "/vol0/src/Über 100% (отчёт).txt",
            FsNode::File(b"utf8-percent-payload".to_vec()),
        ),
        (
            "/exfat0/dst/README.TXT",
            FsNode::File(b"existing-win".to_vec()),
        ),
        (
            "/exfat0/dst/Über.txt",
            FsNode::File(b"existing-ue".to_vec()),
        ),
        ("/exfat0/src/readme.txt", FsNode::File(b"new-win".to_vec())),
        ("/exfat0/src/über.txt", FsNode::File(b"new-ue".to_vec())),
        ("/exfat0/src/unique.bin", FsNode::File(b"unique".to_vec())),
    ];
    let claimed_names: Vec<String> = (0..5).map(|i| format!("/vol1/claimed_{i}.dat")).collect();
    for p in &claimed_names {
        entries.push((p.as_str(), FsNode::File(b"keep-me".to_vec())));
    }
    let storage = FakeStorage::new(&entries);

    // 1. Clash detection (`clash: None`) on Windows-named volume (`exfat0`): non-ASCII case folding!
    let clash_res = storage
        .run_change(Change::Transfer {
            items: vec![
                seen("/exfat0/src/readme.txt", false),
                seen("/exfat0/src/über.txt", false),
                seen("/exfat0/src/unique.bin", false),
            ],
            to: place("/exfat0/dst"),
            way: Way::Copy,
            clash: None,
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(
        clash_res.message,
        "dst has items with 2 of these names already"
    );
    assert_eq!(clash_res.asks, vec!["readme.txt", "über.txt"]);

    // Single clash message parity check.
    let single_clash = storage
        .run_change(Change::Transfer {
            items: vec![seen("/exfat0/src/readme.txt", false)],
            to: place("/exfat0/dst"),
            way: Way::Copy,
            clash: None,
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(
        single_clash.message,
        "dst has an item with the name readme.txt already"
    );

    // Clash::Skip leaves clashing items untouched and copies unique.bin cleanly.
    let skip_done = storage
        .run_change(Change::Transfer {
            items: vec![
                seen("/exfat0/src/readme.txt", false),
                seen("/exfat0/src/über.txt", false),
                seen("/exfat0/src/unique.bin", false),
            ],
            to: place("/exfat0/dst"),
            way: Way::Copy,
            clash: Some(Clash::Skip),
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(skip_done.message, "Copied 1 item to dst. Left out 2 items");
    assert_eq!(
        storage.snapshot_tree().get("/exfat0/dst/unique.bin"),
        Some(&FsNode::File(b"unique".to_vec()))
    );

    // Clash::KeepBoth creates numbered copies cleanly; Clash::Replace trashes existing entry.
    let keep_done = storage
        .run_change(Change::Transfer {
            items: vec![seen("/exfat0/src/readme.txt", false)],
            to: place("/exfat0/dst"),
            way: Way::Copy,
            clash: Some(Clash::KeepBoth),
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(keep_done.places, vec![place("/exfat0/dst/readme 2.txt")]);

    let replace_done = storage
        .run_change(Change::Transfer {
            items: vec![seen("/exfat0/src/readme.txt", false)],
            to: place("/exfat0/dst"),
            way: Way::Copy,
            clash: Some(Clash::Replace),
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(replace_done.places, vec![place("/exfat0/dst/readme.txt")]);
    assert_eq!(
        storage.snapshot_tree().get("/exfat0/dst/readme.txt"),
        Some(&FsNode::File(b"new-win".to_vec()))
    );

    // 2. Trash + %XX non-ASCII round-trip + PutBack lossless restoration.
    let trashed = storage
        .run_change(Change::Trash {
            items: vec![
                seen("/vol0/src/Über 100% (отчёт).txt", false),
                seen("/vol0/src/plain.txt", false),
            ],
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(trashed.message, "Moved 2 items to the Trash");
    let tree_after_trash = storage.snapshot_tree();
    let info_node = tree_after_trash
        .get("/vol0/.Trash-0/info/Über 100% (отчёт).txt.trashinfo")
        .unwrap();
    let FsNode::File(info_bytes) = info_node else {
        panic!("expected .trashinfo file");
    };
    let info_text = std::str::from_utf8(info_bytes).unwrap();
    assert!(info_text.starts_with("[Trash Info]\nPath=src/"));
    assert!(info_text.contains("%20100%25%20%28"));

    let restored = storage
        .run_change(Change::PutBack {
            items: vec![
                Seen {
                    place: trashed.places[0].clone(),
                    is_dir: Some(false),
                    size: None,
                },
                Seen {
                    place: trashed.places[1].clone(),
                    is_dir: Some(false),
                    size: None,
                },
            ],
        })
        .unwrap();
    assert_eq!(restored.message, "Put back 2 items");
    assert_eq!(
        storage
            .snapshot_tree()
            .get("/vol0/src/Über 100% (отчёт).txt"),
        Some(&FsNode::File(b"utf8-percent-payload".to_vec()))
    );

    // Single PutBack message formatting parity.
    let trashed_single = storage
        .run_change(Change::Trash {
            items: vec![seen("/vol0/src/plain.txt", false)],
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    let put_single = storage
        .run_change(Change::PutBack {
            items: vec![Seen {
                place: trashed_single.places[0].clone(),
                is_dir: Some(false),
                size: None,
            }],
        })
        .unwrap();
    assert_eq!(put_single.message, "Put back vol0:/src/plain.txt");

    // 3. EmptyTrash refuses claimed items, caps summary at 3 reasons + "And 2 more.".
    let claim_trash_res = storage
        .run_change(Change::Trash {
            items: claimed_names.iter().map(|p| seen(p, false)).collect(),
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(claim_trash_res.places.len(), 5);
    *storage.claims.lock().unwrap() = claimed_names
        .iter()
        .enumerate()
        .map(|(i, _)| Claim {
            place: claim_trash_res.places[i].clone(),
            label: format!("App{i}"),
            running: true,
        })
        .collect();
    let empty_err = storage
        .run_change(Change::EmptyTrash {
            vol: String::from("vol1"),
        })
        .unwrap_err();
    assert!(empty_err.contains("stays."), "{empty_err}");
    assert!(empty_err.contains("And 2 more."), "{empty_err}");
    *storage.claims.lock().unwrap() = Vec::new();

    // 4. 60 adversarial malformed .trashinfo probes via PutBack (fail-closed, 0 panics).
    let files_dir = format!("/vol0{}", trash_files("vol0").path());
    let info_dir = "/vol0/.Trash-0/info";
    let bad_infos: [&[u8]; 12] = [
        b"",
        b"Path=vol0/a",
        b"[Trash Info]\nPath=",
        b"[Trash Info]\nPath=/abs",
        b"[Trash Info]\nPath=vol0/../escape",
        b"[Trash Info]\nPath=vol0/./dot",
        b"[Trash Info]\nPath=vol0/bad%2",
        b"[Trash Info]\nPath=vol0/bad%ZZfile",
        b"[Trash Info]\nPath=vol0/%FF%FE",
        b"[Trash Info]\nPath=vol0/ok\\slash",
        b"\xff\xfe\xfd\x00\x01",
        b"[Trash Info]\nPath=vol0/   ",
    ];
    for rep in 0..5 {
        for (i, &payload) in bad_infos.iter().enumerate() {
            let item_name = format!("corrupt_{rep}_{i}.bin");
            let file_path = format!("{files_dir}/{item_name}");
            let info_path = format!("{info_dir}/{item_name}.trashinfo");
            {
                let mut t = storage.tree.lock().unwrap();
                t.insert(String::from("/vol0/.Trash-0"), FsNode::Folder);
                t.insert(files_dir.clone(), FsNode::Folder);
                t.insert(String::from(info_dir), FsNode::Folder);
                t.insert(file_path.clone(), FsNode::File(b"x".to_vec()));
                t.insert(info_path, FsNode::File(payload.to_vec()));
            }
            let res = storage.run_change(Change::PutBack {
                items: vec![seen(&file_path, false)],
            });
            assert!(res.is_err(), "corrupt .trashinfo #{i} must fail closed");
        }
    }

    // 5. Fault::text_into + is_safe_relative_subpath zero-allocation & 150 adversarial paths.
    let mut err_buf = String::with_capacity(256);
    let faults = [
        Fault::Status(STATUS_ENOENT),
        Fault::Status(STATUS_EEXIST),
        Fault::Status(STATUS_EXDEV),
        Fault::Status(-123),
        Fault::Lost,
        Fault::Cancelled,
        Fault::Refused(String::from("custom refused reason")),
    ];
    let (_, alloc_f) = measure_allocs(|| {
        for _ in 0..500 {
            for fault in &faults {
                fault.text_into("vol0:/item.txt", &mut err_buf);
                assert!(!err_buf.is_empty());
            }
            assert!(is_safe_relative_subpath("folder/nested/file.txt"));
            assert!(!is_safe_relative_subpath("../escape"));
            assert!(!is_safe_relative_subpath("dir//file"));
            assert!(!is_safe_relative_subpath("dir/file "));
        }
    });
    assert_eq!(alloc_f, (0, 0, 0));

    let long_bad = "a/".repeat(2000);
    let bad_subpaths = [
        "",
        "/",
        "/leading",
        "trailing/",
        ".",
        "..",
        "a/./b",
        "a/../b",
        "a//b",
        "a\\b",
        "bad\x00name",
        "bad\nline",
        "space ",
        "dir/space\t",
        long_bad.as_str(),
    ];
    for i in 0..10 {
        for bad in bad_subpaths {
            let _ = (i, assert!(!is_safe_relative_subpath(bad)));
        }
    }
}

#[test]
fn registry_lh_prefilter_names_into_and_adversarial_probes() {
    // Build a 400-key hive and read back raw bytes safely via SharedBuf.
    struct SharedBuf {
        bytes: std::rc::Rc<std::cell::RefCell<Vec<u8>>>,
        reads: std::rc::Rc<Cell<usize>>,
    }
    impl File for SharedBuf {
        fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
            self.reads.set(self.reads.get() + 1);
            let b = self.bytes.borrow();
            let at = at as usize;
            to.copy_from_slice(b.get(at..at + to.len()).ok_or("outside")?);
            Ok(())
        }
        fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
            let mut b = self.bytes.borrow_mut();
            let at = at as usize;
            b.get_mut(at..at + from.len())
                .ok_or("outside")?
                .copy_from_slice(from);
            Ok(())
        }
    }

    let raw_rc = std::rc::Rc::new(std::cell::RefCell::new(make_empty_regf(320)));
    let reads_rc = std::rc::Rc::new(Cell::new(0));
    let mut reg = Registry::open(SharedBuf {
        bytes: raw_rc.clone(),
        reads: reads_rc.clone(),
    })
    .unwrap();
    for i in 0..400u32 {
        let p = format!(r"ControlSet001\Services\Svc_{i:03}");
        let _ = reg.find_or_create(&p).unwrap();
    }
    let target = reg
        .find(r"ControlSet001\Services\Svc_399")
        .unwrap()
        .unwrap();
    for v in 0..16u32 {
        reg.set(target, &format!("Key_{v:02}"), &Value::Number(1000 + v))
            .unwrap();
    }
    let empty_key = reg
        .find(r"ControlSet001\Services\Svc_000")
        .unwrap()
        .unwrap();
    let small_key = reg
        .find(r"ControlSet001\Services\Svc_001")
        .unwrap()
        .unwrap();
    reg.set(small_key, "A", &Value::Text("alpha")).unwrap();
    reg.set(small_key, "B", &Value::Number(2)).unwrap();

    // Verify all 400 b"lh" subkeys resolve and measure read count for a single deep find!
    for i in 0..400u32 {
        assert!(
            reg.find(&format!(r"controlset001\services\svc_{i:03}"))
                .unwrap()
                .is_some()
        );
    }
    reads_rc.set(0);
    let found = reg.find(r"ControlSet001\Services\Svc_399").unwrap();
    assert_eq!(found, Some(target));
    assert!(
        reads_rc.get() <= 20,
        "b\"lh\" hash prefilter should skip 399 non-matching cells, took {} reads",
        reads_rc.get()
    );

    // Parity of names_into vs names() across growing, shrinking, and empty keys + 0-alloc check.
    let expected_16 = reg.names(target).unwrap();
    let expected_2 = reg.names(small_key).unwrap();
    let mut names_buf: Vec<String> = Vec::with_capacity(16);
    reg.names_into(target, &mut names_buf).unwrap();
    assert_eq!(names_buf, expected_16);
    let mut val_buf = Vec::with_capacity(64);
    let (_, alloc_reg) = measure_allocs(|| {
        for _ in 0..500 {
            let k = reg
                .find(r"ControlSet001\Services\Svc_399")
                .unwrap()
                .unwrap();
            assert_eq!(k, target);
            reg.names_into(target, &mut names_buf).unwrap();
            assert_eq!(names_buf.len(), 16);
            reg.get_into(target, "Key_15", &mut val_buf).unwrap();
            assert_eq!(val_buf.as_slice(), &1015u32.to_le_bytes());
        }
    });
    assert_eq!(alloc_reg, (0, 0, 0));

    reg.names_into(small_key, &mut names_buf).unwrap();
    assert_eq!(names_buf, expected_2);
    reg.names_into(empty_key, &mut names_buf).unwrap();
    assert!(names_buf.is_empty());

    // 150 adversarial corrupt hive binary probes -> fail closed, 0 panics.
    let base_hive = raw_rc.borrow().clone();
    for probe in 0..150usize {
        let mut corrupt = base_hive.clone();
        match probe % 10 {
            0 => corrupt[0..4].copy_from_slice(b"NOPE"),
            1 => corrupt[508] ^= 0x5A,
            2 => corrupt[4] = corrupt[4].wrapping_add(1),
            3 => {
                // Corrupt cell size to odd / -5 so value_buf len could be < 20
                let pos = 4096 + 32;
                corrupt[pos..pos + 4].copy_from_slice(&(-5i32).to_le_bytes());
            }
            4 => {
                // Corrupt list tag / truncated cell
                if let Some(p) = corrupt.windows(2).position(|w| w == b"lh") {
                    corrupt[p..p + 2].copy_from_slice(b"zz");
                }
            }
            5 => corrupt.truncate(300),
            6 => {
                if let Some(p) = corrupt.windows(2).position(|w| w == b"vk") {
                    corrupt[p..p + 2].copy_from_slice(b"xx");
                }
            }
            7 => {
                // Corrupt vk name_len overflow past cell size
                if let Some(p) = corrupt.windows(2).position(|w| w == b"vk") {
                    corrupt[p + 2..p + 4].copy_from_slice(&9000u16.to_le_bytes());
                }
            }
            8 => {
                let off = (probe * 97) % corrupt.len();
                corrupt[off] ^= 0xFF;
            }
            _ => {
                let off = 4096 + ((probe * 131) % (corrupt.len() - 4096));
                corrupt[off] = 0xAA;
            }
        }
        if let Ok(mut bad_reg) = Registry::open(CountingRegFile::new(corrupt)) {
            let _ = bad_reg.find(r"ControlSet001\Services\Svc_399");
            let _ = bad_reg.names_into(target, &mut names_buf);
            let _ = bad_reg.get_into(target, "Key_00", &mut val_buf);
        }
    }
}

#[test]
fn generated_app_and_dev_loop_reusable_paths_json_and_adversarial_probes() {
    // 1. generated_app: active_timer_count, instances_with_title_into, clone_from_reusing, status JSON
    let rights = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    let mut telemetry = RecordedTelemetry::default();
    telemetry.set_sensor(Sensor::Cpu, Some(55));
    let mut services = PreviewServices::new(rights.clone(), FakeClock::new(100), telemetry);
    for i in 0..8 {
        services.schedule_timer(100 + i * 25).unwrap();
    }
    assert_eq!(services.active_timer_count(), 8);
    let mut timer_buf = Vec::with_capacity(16);
    services.active_timer_ids_into(&mut timer_buf);
    assert_eq!(timer_buf, services.active_timer_ids());

    let (_, alloc_timers) = measure_allocs(|| {
        for _ in 0..2_000 {
            assert_eq!(services.active_timer_count(), 8);
            services.active_timer_ids_into(&mut timer_buf);
            assert_eq!(timer_buf.len(), 8);
        }
    });
    assert_eq!(alloc_timers, (0, 0, 0));

    let mut reg = AppRegistry::new();
    let mut eval = MiniEval::default();
    for rev in 0..4u64 {
        let code = format!("fn App() {{ rev = {rev}; }}");
        let cand = reg
            .stage_candidate(
                CandidateSpec {
                    name: "sensor_ui",
                    title: "Sensor\"Title\nLine",
                    code: &code,
                    schema_version: 1,
                    rights: rights.clone(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut eval,
                &mut services,
            )
            .unwrap();
        reg.commit_candidate(cand, |_, _, _| Ok(())).unwrap();
    }
    for i in 0..4 {
        let title_opt = if i < 3 {
            Some("SharedTitle")
        } else {
            Some("Other")
        };
        reg.spawn_instance("sensor_ui", title_opt, true).unwrap();
    }
    // Upgrade again with running instances so previous_revision & previous_state reuse runs cleanly!
    let upgrade = reg
        .stage_candidate(
            CandidateSpec {
                name: "sensor_ui",
                title: "Sensor\"Title\nLine",
                code: "fn App() { rev = 5; }",
                schema_version: 1,
                rights: rights.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut services,
        )
        .unwrap();
    let rec = reg.commit_candidate(upgrade, |_, _, _| Ok(())).unwrap();
    assert!(rec.undo_available);

    let mut title_ids = Vec::with_capacity(8);
    reg.instances_with_title_into("SharedTitle", &mut title_ids);
    assert_eq!(title_ids, reg.instances_with_title("SharedTitle"));
    assert_eq!(title_ids.len(), 3);

    let mut inst_timer_buf = Vec::with_capacity(8);
    let mut json_buf = String::with_capacity(1024);
    reg.write_status_json_into(&mut json_buf);
    assert_eq!(json_buf, reg.to_status_json());

    let mut src_snap = AppStateSnapshot::new(1);
    for s in 0..8 {
        src_snap.set_slot(format!("k{s}"), StateValue::Int(s));
        src_snap.set_text(format!("t{s}"), format!("text_payload_{s}"));
        src_snap.set_scroll(format!("s{s}"), s as f32 * 1.5);
        src_snap.set_effect(format!("e{s}"), format!("dep_{s}"));
        src_snap.set_query(format!("q{s}"), StateValue::Bool(s % 2 == 0));
    }
    src_snap.set_slot(
        "nested",
        StateValue::List(vec![
            StateValue::Int(1),
            StateValue::Str(String::from("inner-str")),
        ]),
    );
    let mut dst_snap = AppStateSnapshot::new(0);
    dst_snap.clone_from_reusing(&src_snap);
    assert_eq!(dst_snap, src_snap);

    let (_, alloc_gen) = measure_allocs(|| {
        for i in 0..1_000 {
            reg.instances_with_title_into("SharedTitle", &mut title_ids);
            assert_eq!(title_ids.len(), 3);
            let inst = &reg.instances()[0];
            assert_eq!(inst.active_timer_count(), 0);
            inst.active_timer_ids_into(&mut inst_timer_buf);
            dst_snap.clone_from_reusing(&src_snap);
            json_buf.clear();
            reg.write_status_json_into(&mut json_buf);
            black_box(i);
        }
    });
    assert_eq!(alloc_gen, (0, 0, 0));

    let undo_rec = reg.undo("sensor_ui", |_, _, _| Ok(())).unwrap();
    assert!(undo_rec.restored_code.contains("rev = 3"));

    // 2. dev_loop: create_snapshot_borrowed_id, CRLF/UTF-8 search parity, JSON serializers & 0-alloc
    let mut store_owned = SourceSnapshotStore::new();
    let mut store_borrowed = SourceSnapshotStore::new();
    let sample_code =
        b"line one\r\n// Header \xc3\x9cBER check\r\nlet hit = MATCH_THIS();\nno_cr_trail";
    let (id_a, sha_a) = store_owned
        .create_snapshot_id(
            None,
            &[
                (String::from("src/a.rs"), Some(sample_code.to_vec())),
                (
                    String::from("src/b.rs"),
                    Some(b"mid\rline\nplain\r\n".to_vec()),
                ),
            ],
        )
        .unwrap();
    let (id_b, sha_b) = store_borrowed
        .create_snapshot_borrowed_id(
            None,
            &[
                ("src/a.rs", Some(sample_code.as_slice())),
                ("src/b.rs", Some(b"mid\rline\nplain\r\n".as_slice())),
            ],
        )
        .unwrap();
    assert_eq!((id_a, sha_a), (id_b, sha_b));

    for query in [
        "match_this",
        "uber",
        "\u{00dc}ber",
        "plain",
        "mid",
        "a\nb",
        "mid\rline",
        "M",
        "no_such",
    ] {
        assert_eq!(
            store_owned.search(query, Some(id_a), 16),
            store_borrowed.search(query, Some(id_b), 16),
            "query={query:?}"
        );
    }

    let mut ledger = DevLedger::new();
    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    let r = ledger.record_receipt(NewReceipt {
        timestamp_ns: 123_456,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "drv\"sub\n",
        input_sha256: Some([0x11; 32]),
        artifact_sha256: Some([0x22; 32]),
        parent_receipt_id: None,
        detail: "ok\\done",
    });
    let pol = ledger.policy();
    let mut pol_json = String::with_capacity(256);
    let mut rec_json = String::with_capacity(512);
    let mut led_json = String::with_capacity(1024);
    let mut snap_json = String::with_capacity(512);
    pol.write_json_into(&mut pol_json);
    r.write_json_into(&mut rec_json);
    ledger.write_status_json_into(&mut led_json);
    store_borrowed.write_status_json_into(&mut snap_json);
    assert_eq!(pol_json, pol.to_json());
    assert_eq!(rec_json, r.to_json());
    assert_eq!(led_json, ledger.to_status_json());
    assert_eq!(snap_json, store_borrowed.to_status_json());

    let mut sbuf = SourceSearchBuffer::with_capacity(8);
    store_borrowed.search_buffered("match_this", Some(id_b), 8, &mut sbuf);
    let (_, alloc_dev) = measure_allocs(|| {
        for _ in 0..1_000 {
            pol_json.clear();
            pol.write_json_into(&mut pol_json);
            rec_json.clear();
            r.write_json_into(&mut rec_json);
            led_json.clear();
            ledger.write_status_json_into(&mut led_json);
            snap_json.clear();
            store_borrowed.write_status_json_into(&mut snap_json);
            store_borrowed.search_buffered("match_this", Some(id_b), 8, &mut sbuf);
            assert_eq!(sbuf.len(), 1);
        }
    });
    assert_eq!(alloc_dev, (0, 0, 0));

    // 200 adversarial probes across dev_loop validators & codecs (0 panics).
    let encoded_ledger = ledger.encode().unwrap();
    let mut scratch_ledger = DevLedger::new();
    let mut bad_paths = vec![
        "",
        "/",
        "/abs.rs",
        "dir/",
        "dir//file.rs",
        "a\\b.rs",
        "../secret.rs",
        "./x.rs",
        ".cmd.sh",
        "out/kernel",
        "target/debug/bin",
        "bad name.rs",
        "bad\x00.rs",
    ];
    let long_p = "x/".repeat(70);
    bad_paths.push(&long_p);
    for round in 0..15usize {
        for &bp in &bad_paths {
            assert!(validate_snapshot_path(bp).is_err());
            assert!(
                store_borrowed
                    .create_snapshot_borrowed_id(None, &[(bp, Some(b"data"))])
                    .is_err()
            );
        }
        assert!(hex_decode_32(&format!("{round:063x}")).is_err());
        let mut bad_wire = encoded_ledger.clone();
        if round % 2 == 0 {
            let wlen = bad_wire.len();
            bad_wire[round % wlen] ^= 0x3C;
        } else {
            let cut = DEV_STORE_MAGIC.len() + round;
            bad_wire.truncate(cut.min(bad_wire.len()));
        }
        assert!(scratch_ledger.decode_into(&bad_wire).is_err());
    }
}

#[test]
fn warm_handoff_quiesce_in_place_ring_reuse_and_adversarial_probes() {
    assert!(run_selftest().passed);

    // 1. WarmHandoffLedger borrowed abort/commit + reconcile_on_boot_into parity & 0-alloc ring wrap.
    let mut ledger_owned = WarmHandoffLedger::new();
    let mut ledger_fast = WarmHandoffLedger::new();
    let mut ledger_boot = WarmHandoffLedger::new();
    for id in 1..=32u64 {
        let slot = if id % 2 == 0 { "slot-b" } else { "slot-a" };
        ledger_owned
            .record_aborted(WarmHandoffReceipt {
                handoff_id: id,
                source_kernel_sha256: [0xAA; 32],
                target_kernel_sha256: [0xBB; 32],
                target_slot: String::from(slot),
                quiesce_us: 1000 + id,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
                outcome: WarmHandoffOutcome::Aborted,
            })
            .unwrap();
        ledger_fast
            .record_aborted_borrowed(BorrowedWarmReceipt {
                handoff_id: id,
                source_kernel_sha256: [0xAA; 32],
                target_kernel_sha256: [0xBB; 32],
                target_slot: slot,
                quiesce_us: 1000 + id,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
            })
            .unwrap();
        assert_eq!(ledger_fast, ledger_owned);
    }
    assert_eq!(ledger_fast.history.len(), WARM_LEDGER_RING_CAPACITY);

    let (_, alloc_ring) = measure_allocs(|| {
        for id in 33..=1032u64 {
            ledger_fast
                .record_aborted_borrowed(BorrowedWarmReceipt {
                    handoff_id: id,
                    source_kernel_sha256: [0xAA; 32],
                    target_kernel_sha256: [0xBB; 32],
                    target_slot: "slot-a",
                    quiesce_us: 1200,
                    trampoline_to_entry_us: 0,
                    watchdog_armed: true,
                })
                .unwrap();
        }
    });
    assert_eq!(
        alloc_ring,
        (0, 0, 0),
        "steady-state record_aborted_borrowed on full ring must perform 0 heap allocs"
    );

    // reconcile_on_boot_into parity vs reconcile_on_boot
    for i in 1..=WARM_LEDGER_RING_CAPACITY as u64 {
        let rec = BorrowedWarmReceipt {
            handoff_id: i,
            source_kernel_sha256: [0x10; 32],
            target_kernel_sha256: [0x20; 32],
            target_slot: "slot-a",
            quiesce_us: 500,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
        };
        ledger_boot.record_aborted_borrowed(rec).unwrap();
    }
    let mut ledger_boot_ref = ledger_boot.clone();
    ledger_boot
        .commit_pending_borrowed(BorrowedWarmReceipt {
            handoff_id: 99,
            source_kernel_sha256: [0x10; 32],
            target_kernel_sha256: [0x20; 32],
            target_slot: "slot-b",
            quiesce_us: 600,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
        })
        .unwrap();
    ledger_boot_ref
        .commit_pending(WarmHandoffReceipt {
            handoff_id: 99,
            source_kernel_sha256: [0x10; 32],
            target_kernel_sha256: [0x20; 32],
            target_slot: String::from("slot-b"),
            quiesce_us: 600,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
            outcome: WarmHandoffOutcome::Pending,
        })
        .unwrap();
    let mut diag = String::with_capacity(256);
    let outcome = ledger_boot.reconcile_on_boot_into([0x99; 32], 0, false, &mut diag);
    let expected_rec = ledger_boot_ref.reconcile_on_boot([0x99; 32], 0, false);
    assert_eq!(outcome, Some(WarmHandoffOutcome::WatchdogRolledBack));
    assert_eq!(ledger_boot, ledger_boot_ref);
    match expected_rec {
        cranos_runtime::warm_handoff_quiesce::BootReceiptReconciliation::SilentFailureWatchdogRolledBack {
            diagnostic,
            ..
        } => assert_eq!(diag, diagnostic),
        other => panic!("unexpected {other:?}"),
    }

    // 2. WarmHandoffQuiescePlan::execute_in_place + reset_in_place + JSON parity
    let spec = sample_quiesce_spec(16, 15);
    let mut backend = StubBackend {
        fail_flush: false,
        persisted: Vec::with_capacity(4096),
    };
    let mut owned_ledger = WarmHandoffLedger::new();
    let owned_report =
        execute_quiesce_sequence(spec.clone(), &mut backend, &mut owned_ledger, 4200).unwrap();

    let mut plan = WarmHandoffQuiescePlan::new(spec.clone()).unwrap();
    let mut in_place_ledger = WarmHandoffLedger::new();
    let mut encode_buf = Vec::with_capacity(4096);
    let mut rep_in_place = QuiesceCompletionReport::default();
    let mut rb_in_place = RollbackReport::default();
    plan.execute_in_place(
        &mut backend,
        &mut in_place_ledger,
        4200,
        &mut encode_buf,
        &mut rep_in_place,
        &mut rb_in_place,
    )
    .unwrap();
    assert_eq!(rep_in_place, owned_report);
    assert_eq!(in_place_ledger, owned_ledger);

    // Pre-IOMMU failure rolls back in place into reusable RollbackReport with 0 allocations!
    plan.reset_in_place();
    plan.step_drain_guests(&mut backend).unwrap();
    plan.step_flush_persistent_state(&mut backend).unwrap();
    plan.step_halt_pci_bus_masters(&mut backend).unwrap();
    plan.rollback_aborted_quiesce_into(&mut backend, &mut rb_in_place)
        .unwrap();
    assert_eq!(rb_in_place.restored_devices_bdf_order.len(), 16);

    let mut rep_json = String::with_capacity(512);
    let mut rb_json = String::with_capacity(512);
    rep_in_place.write_json_into(&mut rep_json);
    rb_in_place.write_json_into(&mut rb_json);
    assert_eq!(rep_json, rep_in_place.to_json());
    assert_eq!(rb_json, rb_in_place.to_json());

    let (_, alloc_wq) = measure_allocs(|| {
        for _ in 0..500 {
            rep_json.clear();
            rep_in_place.write_json_into(&mut rep_json);
            rb_json.clear();
            rb_in_place.write_json_into(&mut rb_json);
        }
    });
    assert_eq!(alloc_wq, (0, 0, 0));

    // 150 adversarial quiesce probes (invalid regions, duplicate BDFs, skipped phase, corrupt wire).
    let wire = in_place_ledger.encode().unwrap();
    let mut dec = WarmHandoffLedger::new();
    for probe in 0..150usize {
        let mut bad_spec = sample_quiesce_spec(4, 3);
        match probe % 6 {
            0 => bad_spec.handoff_id = 0,
            1 => bad_spec.target_kernel_sha256 = [0; 32],
            2 => bad_spec.target_slot.clear(),
            3 => bad_spec.online_cpus = 0,
            4 => bad_spec.regions.staged_elf = bad_spec.regions.trampoline,
            _ => {
                bad_spec.devices[3] = bad_spec.devices[0];
            }
        }
        assert!(WarmHandoffQuiescePlan::new(bad_spec).is_err());

        let mut bad_wire = wire.clone();
        let wlen = bad_wire.len();
        bad_wire[probe % wlen] ^= 0x7E;
        assert!(dec.decode_into(&bad_wire).is_err());
    }
    let mut out_of_order = WarmHandoffQuiescePlan::new(spec).unwrap();
    assert!(matches!(
        out_of_order.step_flush_persistent_state(&mut backend),
        Err(QuiesceError::PhaseOrderViolation {
            expected: QuiescePhase::DrainGuestsAndGpuService,
            attempted: QuiescePhase::FlushPersistentState,
        })
    ));
}

#[derive(Clone, Copy)]
struct PairedStats {
    a_min_ns: u64,
    b_min_ns: u64,
    a_allocs: usize,
    b_allocs: usize,
    a_bytes: usize,
    b_bytes: usize,
}

fn run_abab<A, B, R>(iters: usize, mut bench_a: A, mut bench_b: B) -> PairedStats
where
    A: FnMut() -> R,
    B: FnMut() -> R,
{
    black_box(bench_a());
    black_box(bench_b());

    let run_leg = |f: &mut dyn FnMut() -> R| -> (u64, usize, usize) {
        let t0 = Instant::now();
        let (res, (allocs, _, bytes)) = measure_allocs(|| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let r = f();
                black_box(&r);
                acc ^= core::mem::size_of_val(&r);
            }
            acc
        });
        black_box(res);
        (t0.elapsed().as_nanos() as u64, allocs, bytes)
    };

    let (a1, _a_allocs, _a_bytes) = run_leg(&mut bench_a);
    let (b1, _b_allocs, _b_bytes) = run_leg(&mut bench_b);
    let (a2, _, _) = run_leg(&mut bench_a);
    let (b2, _, _) = run_leg(&mut bench_b);
    let (a_min_ns, b_min_ns) = (a1.min(a2), b1.min(b2));
    let (_, (aa, _, ab)) = measure_allocs(|| black_box(bench_a()));
    let (_, (ba, _, bb)) = measure_allocs(|| black_box(bench_b()));
    PairedStats {
        a_min_ns,
        b_min_ns,
        a_allocs: aa,
        b_allocs: ba,
        a_bytes: ab,
        b_bytes: bb,
    }
}

fn print_abab(name: &str, iters: usize, s: PairedStats) {
    let a_per = s.a_min_ns as f64 / iters as f64;
    let b_per = s.b_min_ns as f64 / iters as f64;
    let speedup = if b_per > 0.0 { a_per / b_per } else { 0.0 };
    println!(
        "ABAB {name}: A_min_ns={} ({a_per:.1} ns/op, allocs={}, B={}) -> B_min_ns={} ({b_per:.1} ns/op, allocs={}, B={}) | speedup={speedup:.2}x",
        s.a_min_ns, s.a_allocs, s.a_bytes, s.b_min_ns, s.b_allocs, s.b_bytes
    );
}

#[test]
#[ignore]
fn bench_quiesce_devloop_xfer_reg_abab() {
    // 1. file_ops::run Clash::Skip over 32 Windows-named (exfat0) entries & Fault::text_into
    let mut entries = Vec::new();
    let src_names: Vec<String> = (0..32)
        .map(|i| format!("/exfat0/src/Item_{i:02}.txt"))
        .collect();
    let dst_names: Vec<String> = (0..32)
        .map(|i| format!("/exfat0/dst/item_{i:02}.txt"))
        .collect();
    for s in &src_names {
        entries.push((s.as_str(), FsNode::File(b"data".to_vec())));
    }
    for d in &dst_names {
        entries.push((d.as_str(), FsNode::File(b"old".to_vec())));
    }
    let storage = FakeStorage::new(&entries);
    let clash_seen: Vec<Seen> = src_names.iter().map(|s| seen(s, false)).collect();
    let dest_place = place("/exfat0/dst");
    let fault = Fault::Status(STATUS_EEXIST);
    let mut fault_buf = String::with_capacity(128);
    let s1 = run_abab(
        2_000,
        || {
            format!(
                "vol0:/item: {}",
                cranos_runtime::file_ops::cause(STATUS_EEXIST)
            )
        },
        || {
            fault.text_into("vol0:/item", &mut fault_buf);
            fault_buf.clone()
        },
    );
    // Avoid .clone() in hot leg by returning usize cleanly:
    let _ = s1;
    let s_fault = run_abab(
        10_000,
        || {
            format!(
                "vol0:/item: {}",
                cranos_runtime::file_ops::cause(STATUS_EEXIST)
            )
            .len()
        },
        || {
            fault.text_into("vol0:/item", &mut fault_buf);
            fault_buf.len()
        },
    );
    print_abab("file_ops_fault_text_into", 10_000, s_fault);

    // 2. registry: b"li" (400 unhashed cells) vs b"lh" (hash-prefiltered) & names vs names_into
    let raw_lh = std::rc::Rc::new(std::cell::RefCell::new(make_empty_regf(320)));
    #[derive(Clone)]
    struct BenchRegFile {
        bytes: std::rc::Rc<std::cell::RefCell<Vec<u8>>>,
    }
    impl File for BenchRegFile {
        fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
            let b = self.bytes.borrow();
            let at = at as usize;
            to.copy_from_slice(b.get(at..at + to.len()).ok_or("outside")?);
            Ok(())
        }
        fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
            let mut b = self.bytes.borrow_mut();
            let at = at as usize;
            b.get_mut(at..at + from.len())
                .ok_or("outside")?
                .copy_from_slice(from);
            Ok(())
        }
    }
    let mut reg_lh = Registry::open(BenchRegFile {
        bytes: raw_lh.clone(),
    })
    .unwrap();
    for i in 0..400u32 {
        reg_lh
            .find_or_create(&format!(r"Services\Svc_{i:03}"))
            .unwrap();
    }
    let svc_root = reg_lh.find("Services").unwrap().unwrap();
    let target_key = reg_lh.find(r"Services\Svc_399").unwrap().unwrap();
    for v in 0..16u32 {
        reg_lh
            .set(target_key, &format!("Key_{v:02}"), &Value::Number(v))
            .unwrap();
    }
    let mut li_bytes = raw_lh.borrow().clone();
    convert_svc_list_to_li(&mut li_bytes, svc_root);
    let raw_li = std::rc::Rc::new(std::cell::RefCell::new(li_bytes));
    let mut reg_li = Registry::open(BenchRegFile { bytes: raw_li }).unwrap();
    assert_eq!(reg_li.find(r"Services\Svc_399").unwrap(), Some(target_key));

    let s_reg_find = run_abab(
        500,
        || reg_li.find(r"Services\Svc_399").unwrap().unwrap() as usize,
        || reg_lh.find(r"Services\Svc_399").unwrap().unwrap() as usize,
    );
    print_abab("registry_find_400_li_vs_lh", 500, s_reg_find);

    let raw_names_a = std::rc::Rc::new(std::cell::RefCell::new(raw_lh.borrow().clone()));
    let mut reg_names_a = Registry::open(BenchRegFile { bytes: raw_names_a }).unwrap();
    let mut names_out = Vec::with_capacity(16);
    reg_lh.names_into(target_key, &mut names_out).unwrap();
    let s_names = run_abab(
        2_000,
        || reg_names_a.names(target_key).unwrap().len(),
        || {
            reg_lh.names_into(target_key, &mut names_out).unwrap();
            names_out.len()
        },
    );
    print_abab("registry_names_into_16", 2_000, s_names);

    let xfer_done = storage
        .run_change(Change::Transfer {
            items: clash_seen,
            to: dest_place,
            way: Way::Copy,
            clash: Some(Clash::Skip),
            date: String::from("2026-12-26T12:00:00"),
        })
        .unwrap();
    assert_eq!(
        xfer_done.message,
        "Copied 0 items to dst. Left out 32 items"
    );

    // 3. generated_app: active_timer_ids().len() vs active_timer_count() & clone vs clone_from_reusing
    let rights = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    let mut services = PreviewServices::new(
        rights.clone(),
        FakeClock::new(0),
        RecordedTelemetry::default(),
    );
    for i in 0..16 {
        services.schedule_timer(50 + i * 10).unwrap();
    }
    let s_timers = run_abab(
        20_000,
        || services.active_timer_ids().len(),
        || services.active_timer_count(),
    );
    print_abab("genapp_active_timer_count_16", 20_000, s_timers);

    let mut snap_src = AppStateSnapshot::new(1);
    for i in 0..16 {
        snap_src.set_slot(format!("k{i}"), StateValue::Int(i));
        snap_src.set_text(format!("t{i}"), format!("payload_value_{i}"));
    }
    let mut snap_dst = snap_src.clone();
    let s_snap_clone = run_abab(
        5_000,
        || {
            let c = snap_src.clone();
            c.slots.len()
        },
        || {
            snap_dst.clone_from_reusing(&snap_src);
            snap_dst.slots.len()
        },
    );
    print_abab("genapp_state_clone_from_reusing_16", 5_000, s_snap_clone);

    // 4. dev_loop: create_snapshot vs create_snapshot_borrowed_id & write_status_json_into
    let small_owned: Vec<(String, Option<Vec<u8>>)> = vec![
        (
            String::from("src/lib.rs"),
            Some(b"pub fn a() -> u32 { 1 }\n".to_vec()),
        ),
        (
            String::from("src/main.rs"),
            Some(b"pub fn main() {}\n".to_vec()),
        ),
    ];
    let small_borrowed: [(&str, Option<&[u8]>); 2] = [
        ("src/lib.rs", Some(b"pub fn a() -> u32 { 1 }\n")),
        ("src/main.rs", Some(b"pub fn main() {}\n")),
    ];
    let mut ds_a = SourceSnapshotStore::new();
    let mut ds_b = SourceSnapshotStore::new();
    let s_snap_create = run_abab(
        1_000,
        || ds_a.create_snapshot(None, &small_owned).unwrap().id as usize,
        || {
            ds_b.create_snapshot_borrowed_id(None, &small_borrowed)
                .unwrap()
                .0 as usize
        },
    );
    print_abab("devloop_create_snapshot_borrowed", 1_000, s_snap_create);

    let mut search_files = Vec::new();
    for f in 0..8usize {
        let mut src = String::with_capacity(16 * 1024);
        for l in 0..200usize {
            if f == 6 && l == 180 {
                src.push_str("    let x = find_nvme_bar_reset_target();\n");
            } else {
                src.push_str(&format!(
                    "    let slot_{f}_{l} = descriptor_ring_item({f}, {l});\n"
                ));
            }
        }
        search_files.push((format!("src/f{f}.rs"), Some(src.into_bytes())));
    }
    let sid_search = ds_b.create_snapshot_id(None, &search_files).unwrap().0;
    let mut search_buf = SourceSearchBuffer::with_capacity(16);
    ds_b.search_buffered(
        "find_nvme_bar_reset_target",
        Some(sid_search),
        8,
        &mut search_buf,
    );
    let s_search = run_abab(
        200,
        || {
            ds_b.search("find_nvme_bar_reset_target", Some(sid_search), 8)
                .len()
        },
        || {
            ds_b.search_buffered(
                "find_nvme_bar_reset_target",
                Some(sid_search),
                8,
                &mut search_buf,
            );
            search_buf.len()
        },
    );
    print_abab("devloop_search_buffered_128k", 200, s_search);

    let mut dev_ledger = DevLedger::new();
    dev_ledger.record_receipt(NewReceipt {
        timestamp_ns: 1,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "nvme",
        input_sha256: Some([0x11; 32]),
        artifact_sha256: Some([0x22; 32]),
        parent_receipt_id: None,
        detail: "passed cleanly",
    });
    let mut dev_json = String::with_capacity(1024);
    let s_dev_json = run_abab(
        5_000,
        || dev_ledger.to_status_json().len(),
        || {
            dev_json.clear();
            dev_ledger.write_status_json_into(&mut dev_json);
            dev_json.len()
        },
    );
    print_abab("devloop_ledger_status_json_into", 5_000, s_dev_json);

    // 5. warm_handoff_quiesce: record_aborted vs record_aborted_borrowed & execute vs execute_in_place
    let mut l_owned = WarmHandoffLedger::new();
    let mut l_fast = WarmHandoffLedger::new();
    for i in 1..=16u64 {
        let br = BorrowedWarmReceipt {
            handoff_id: i,
            source_kernel_sha256: [0x11; 32],
            target_kernel_sha256: [0x22; 32],
            target_slot: "slot-a",
            quiesce_us: 1000,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
        };
        l_fast.record_aborted_borrowed(br).unwrap();
        l_owned
            .record_aborted(WarmHandoffReceipt {
                handoff_id: i,
                source_kernel_sha256: [0x11; 32],
                target_kernel_sha256: [0x22; 32],
                target_slot: String::from("slot-a"),
                quiesce_us: 1000,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
                outcome: WarmHandoffOutcome::Aborted,
            })
            .unwrap();
    }
    let mut ab_id_a = 17u64;
    let mut ab_id_b = 17u64;
    let s_abort_ring = run_abab(
        5_000,
        || {
            ab_id_a += 1;
            l_owned
                .record_aborted(WarmHandoffReceipt {
                    handoff_id: ab_id_a,
                    source_kernel_sha256: [0x11; 32],
                    target_kernel_sha256: [0x22; 32],
                    target_slot: String::from("slot-b"),
                    quiesce_us: 1200,
                    trampoline_to_entry_us: 0,
                    watchdog_armed: true,
                    outcome: WarmHandoffOutcome::Aborted,
                })
                .unwrap();
            l_owned.history.len()
        },
        || {
            ab_id_b += 1;
            l_fast
                .record_aborted_borrowed(BorrowedWarmReceipt {
                    handoff_id: ab_id_b,
                    source_kernel_sha256: [0x11; 32],
                    target_kernel_sha256: [0x22; 32],
                    target_slot: "slot-b",
                    quiesce_us: 1200,
                    trampoline_to_entry_us: 0,
                    watchdog_armed: true,
                })
                .unwrap();
            l_fast.history.len()
        },
    );
    print_abab(
        "warm_quiesce_record_aborted_borrowed_ring16",
        5_000,
        s_abort_ring,
    );

    let spec = sample_quiesce_spec(16, 15);
    let mut be_a = StubBackend {
        fail_flush: false,
        persisted: Vec::with_capacity(4096),
    };
    let mut be_b = StubBackend {
        fail_flush: false,
        persisted: Vec::with_capacity(4096),
    };
    let mut plan = WarmHandoffQuiescePlan::new(spec.clone()).unwrap();
    let mut enc_buf = Vec::with_capacity(4096);
    let mut rep_out = QuiesceCompletionReport::default();
    let mut rb_out = RollbackReport::default();
    let mut l_seq = WarmHandoffLedger::new();
    let mut l_inp = WarmHandoffLedger::new();
    let s_quiesce_exec = run_abab(
        500,
        || {
            l_seq.pending_receipt = None;
            execute_quiesce_sequence(spec.clone(), &mut be_a, &mut l_seq, 1500)
                .unwrap()
                .completed_phases
                .len()
        },
        || {
            l_inp.pending_receipt = None;
            plan.reset_in_place();
            plan.execute_in_place(
                &mut be_b,
                &mut l_inp,
                1500,
                &mut enc_buf,
                &mut rep_out,
                &mut rb_out,
            )
            .unwrap();
            rep_out.completed_phases.len()
        },
    );
    print_abab("warm_quiesce_execute_in_place", 500, s_quiesce_exec);
}
