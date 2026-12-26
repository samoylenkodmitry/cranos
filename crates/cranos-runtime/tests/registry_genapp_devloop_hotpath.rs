use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DevCaller, DevLedger, DevOp, DevPersistError, DevStoreIo,
    MAX_DEV_RECEIPTS, NewReceipt, SourceSearchBuffer, SourceSnapshotStore, commit_ledger_into,
    commit_ledger_to, compute_receipt_hash, hex_decode_32, hex_encode_32, hex_encode_32_into,
    hex_encode_32_to_array, restore_ledger_from, validate_snapshot_path,
};
use cranos_runtime::generated_app::{
    ActionDispatchResult, ActionInvokeEnv, AppActionTarget, AppEvaluator, AppHost, AppRegistry,
    AppRights, AppStateSnapshot, CandidateSpec, DiagnosticPhase, EvaluatedFrame, FakeClock,
    InstanceControlInvoke, LiveTelemetry, PreviewDiagnostic, PreviewInteraction, PreviewServices,
    RecordedTelemetry, StateValue, authorize_intrinsic, is_intrinsic_permitted,
};
use cranos_runtime::registry::{File, Registry, Value};
use cranos_runtime::tasks::{ActionCaller, Registry as TaskRegistry, Sensor};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_MEASURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

struct VecRegFile(Vec<u8>);

impl File for VecRegFile {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let at = at as usize;
        to.copy_from_slice(self.0.get(at..at + to.len()).ok_or("outside")?);
        Ok(())
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let at = at as usize;
        self.0
            .get_mut(at..at + from.len())
            .ok_or("outside")?
            .copy_from_slice(from);
        Ok(())
    }
}

struct SliceRegFile<'a>(&'a mut [u8]);

impl File for SliceRegFile<'_> {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let at = at as usize;
        to.copy_from_slice(self.0.get(at..at + to.len()).ok_or("outside")?);
        Ok(())
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let at = at as usize;
        self.0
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
    // Cell 1 at bin offset 32 (size 88 -> -88): ROOT nk record (76 + 4 = 80 bytes body + 4 header = 84 -> align 8 = 88)
    let root_off = 4096 + 32;
    file[root_off..root_off + 4].copy_from_slice(&(-88i32).to_le_bytes());
    let rk = root_off + 4;
    file[rk..rk + 2].copy_from_slice(b"nk");
    file[rk + 2..rk + 4].copy_from_slice(&0x20u16.to_le_bytes());
    file[rk + 4..rk + 12].copy_from_slice(&[9u8; 8]);
    for list in [28, 32, 40, 48] {
        file[rk + list..rk + list + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    let sk_cell_rel = 32u32 + 88u32;
    file[rk + 44..rk + 48].copy_from_slice(&sk_cell_rel.to_le_bytes());
    file[rk + 72..rk + 74].copy_from_slice(&4u16.to_le_bytes());
    file[rk + 76..rk + 80].copy_from_slice(b"ROOT");

    // Cell 2 at bin offset 120 (size 48 -> -48): sk record
    let sk_off = 4096 + sk_cell_rel as usize;
    file[sk_off..sk_off + 4].copy_from_slice(&(-48i32).to_le_bytes());
    file[sk_off + 4..sk_off + 6].copy_from_slice(b"sk");
    file[sk_off + 4 + 12] = 1;

    // Remaining free cell in bin 0 at offset 168: 4096 - 168 = 3928
    let free_off = 4096 + 168;
    file[free_off..free_off + 4].copy_from_slice(&(4096u32 - 168).to_le_bytes());

    let sum = file[..508]
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |acc, &word| acc ^ u32::from_le_bytes(word));
    file[508..512].copy_from_slice(&sum.to_le_bytes());
    file
}

struct BenchEvaluator {
    step: u64,
}

impl AppEvaluator for BenchEvaluator {
    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        if code.is_empty() {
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
        self.step = self.step.wrapping_add(1);
        state.set_slot("count", StateValue::Int(self.step as i64));
        state.set_text("status", "ready-frame");
        state.set_query("clock_ms", StateValue::Int(host.now_ms() as i64));
        Ok(EvaluatedFrame {
            node_count: 4,
            interactive_controls: vec![
                String::from("Increment"),
                String::from("Reset"),
                String::from("Apply"),
            ],
            texts: vec![
                String::from("CranOS Bench Dashboard"),
                String::from("Thermal OK"),
                String::from("Pipeline Active"),
            ],
            queries: vec![(
                String::from("clock_ms"),
                StateValue::Int(host.now_ms() as i64),
            )],
        })
    }

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        if control == "Increment" {
            let cur = match state.slot("count") {
                Some(StateValue::Int(n)) => *n,
                _ => 0,
            };
            state.set_slot("count", StateValue::Int(cur + 1));
        } else if let Some(txt) = input {
            state.set_text("status", txt);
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
        let mut out = Vec::with_capacity(frame.queries.len() + 1);
        out.extend(frame.queries.iter().cloned());
        if let Some(v) = state.slot("count") {
            out.push((String::from("count"), v.clone()));
        }
        Ok(out)
    }
}

struct BenchTelemetry;
impl LiveTelemetry for BenchTelemetry {
    fn sensor(&self, sensor: Sensor) -> Option<u32> {
        match sensor {
            Sensor::Cpu => Some(58),
            Sensor::Gpu => Some(52),
            _ => None,
        }
    }

    fn task_value(&self, _name: &str, _field: &str) -> Result<Option<u32>, &'static str> {
        Ok(Some(58))
    }
}

#[derive(Default)]
struct BenchDevStore {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl DevStoreIo for BenchDevStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow().get(name).cloned())
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.banks
            .borrow_mut()
            .insert(String::from(name), data.to_vec());
        Ok(())
    }
}

fn make_large_snapshot_files() -> Vec<(String, Option<Vec<u8>>)> {
    let mut files = Vec::new();
    for f in 0..12usize {
        let mut body = String::with_capacity(20 * 1024);
        for line in 0..270usize {
            if f == 9 && line == 230 {
                body.push_str("    let status = check_nvme_dma_bar_timeout(queue, slot);\n");
            } else {
                body.push_str(&format!(
                    "    let entry_{f}_{line} = compute_descriptor_ring_slot({f}, {line}, 0x8000);\n"
                ));
            }
        }
        files.push((format!("src/mod_{f:02}.rs"), Some(body.into_bytes())));
    }
    files
}

#[test]
#[ignore]
fn bench_registry_genapp_devloop_hotpaths() {
    // --- R1: Registry find + get steady state ---
    let mut reg_r1 = Registry::open(VecRegFile(make_empty_regf(32))).unwrap();
    let winlogon = reg_r1
        .find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon")
        .unwrap();
    reg_r1
        .set(winlogon, "Shell", &Value::Text("explorer.exe"))
        .unwrap();
    reg_r1
        .set(winlogon, "Shell", &Value::Text(r"Z:\CRANOS.EXE"))
        .unwrap();
    reg_r1
        .set(
            winlogon,
            "Userinit",
            &Value::Text(r"C:\Windows\system32\userinit.exe,"),
        )
        .unwrap();
    for i in 0..64u32 {
        let path = format!(r"ControlSet001\Services\Svc{i:03}");
        let k = reg_r1.find_or_create(&path).unwrap();
        reg_r1.set(k, "Type", &Value::Number(0x10)).unwrap();
        reg_r1.set(k, "Start", &Value::Number(2)).unwrap();
        reg_r1
            .set(k, "ImagePath", &Value::Command(r"Z:\CRANOS.EXE --service"))
            .unwrap();
    }
    let svc_target = reg_r1
        .find(r"ControlSet001\Services\Svc060")
        .unwrap()
        .unwrap();
    let t0 = Instant::now();
    let (res_r1, alloc_r1) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..2_000usize {
            let k = reg_r1
                .find(r"ControlSet001\Services\Svc060")
                .unwrap()
                .unwrap();
            let v1 = reg_r1.get(k, "ImagePath").unwrap().unwrap();
            let v2 = reg_r1.get(svc_target, "Start").unwrap().unwrap();
            let v3 = reg_r1.get(winlogon, "Shell").unwrap().unwrap();
            acc ^= k as usize ^ v1.1.len() ^ v2.1.len() ^ v3.1.len() ^ i;
        }
        acc
    });
    let dt_r1 = t0.elapsed();
    black_box(res_r1);
    println!(
        "BENCH reg_r1_find_get_2k: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_r1.as_micros(),
        dt_r1.as_micros() as f64 / 2_000.0,
        alloc_r1.0,
        alloc_r1.1,
        alloc_r1.2
    );

    // --- R2: Registry burst create + set across 64 bins ---
    let mut reg_r2 = Registry::open(VecRegFile(make_empty_regf(64))).unwrap();
    let t0 = Instant::now();
    let (res_r2, alloc_r2) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..120u32 {
            let path = format!(r"ControlSet001\Services\Driver{i:03}");
            let k = reg_r2.find_or_create(&path).unwrap();
            reg_r2.set(k, "Type", &Value::Number(0x10)).unwrap();
            reg_r2.set(k, "Start", &Value::Number(2)).unwrap();
            reg_r2.set(k, "Start", &Value::Number(3)).unwrap();
            reg_r2
                .set(k, "ImagePath", &Value::Command(r"Z:\DRV.EXE"))
                .unwrap();
            acc ^= k as usize;
        }
        acc
    });
    let dt_r2 = t0.elapsed();
    black_box(res_r2);
    println!(
        "BENCH reg_r2_create_set_120: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_r2.as_micros(),
        dt_r2.as_micros() as f64 / 120.0,
        alloc_r2.0,
        alloc_r2.1,
        alloc_r2.2
    );

    // --- G1: authorize_intrinsic 100k allowed + denied checks ---
    let rights = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    let ok_probes = ["temp_cpu", "task_value", "Button", "Text"];
    let t0 = Instant::now();
    let (res_g1_ok, alloc_g1_ok) = measure_allocs(|| {
        let mut ok_count = 0usize;
        for i in 0..100_000usize {
            if authorize_intrinsic(ok_probes[i & 3], &rights).is_ok() {
                ok_count += 1;
            }
        }
        ok_count
    });
    let dt_g1_ok = t0.elapsed();
    black_box(res_g1_ok);
    println!(
        "BENCH genapp_g1_authorize_ok_100k: total_us={} ns_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_g1_ok.as_micros(),
        dt_g1_ok.as_nanos() as f64 / 100_000.0,
        alloc_g1_ok.0,
        alloc_g1_ok.1,
        alloc_g1_ok.2
    );

    let denied_probes = ["file_write", "pci_ecam", "fb_grad_v", "mouse_btn"];
    let t0 = Instant::now();
    let (res_g1_den, alloc_g1_den) = measure_allocs(|| {
        let mut den_count = 0usize;
        for i in 0..100_000usize {
            if authorize_intrinsic(denied_probes[i & 3], &rights).is_err() {
                den_count += 1;
            }
        }
        den_count
    });
    let dt_g1_den = t0.elapsed();
    black_box(res_g1_den);
    println!(
        "BENCH genapp_g1_authorize_denied_100k: total_us={} ns_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_g1_den.as_micros(),
        dt_g1_den.as_nanos() as f64 / 100_000.0,
        alloc_g1_den.0,
        alloc_g1_den.1,
        alloc_g1_den.2
    );

    // --- G2: stage_candidate (Passive) + AppStateSnapshot existing-key updates ---
    let mut reg_g2 = AppRegistry::new();
    let mut eval = BenchEvaluator { step: 0 };
    let rights_g2 = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    let mut telemetry = RecordedTelemetry::default();
    telemetry.set_sensor(Sensor::Cpu, Some(60));
    let mut services = PreviewServices::new(rights_g2.clone(), FakeClock::new(100), telemetry);
    let seed = reg_g2
        .stage_candidate(
            CandidateSpec {
                name: "bench_app",
                title: "Bench App",
                code: "fn App() { Text(Bench); }",
                schema_version: 1,
                rights: rights_g2.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut services,
        )
        .unwrap();
    reg_g2.commit_candidate(seed, |_, _, _| Ok(())).unwrap();
    // Pre-populate snapshot with 16 slots/texts so state preservation + cloning matters realistically.
    let mut rich_state = reg_g2.app("bench_app").unwrap().live_state.clone();
    for s in 0..16 {
        rich_state.set_slot(format!("slot_{s}"), StateValue::Int(s as i64));
        rich_state.set_text(format!("text_{s}"), format!("payload_{s}_abcdef"));
    }
    reg_g2.update_live_state("bench_app", rich_state.clone());

    let t0 = Instant::now();
    let (res_g2, alloc_g2) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..2_000usize {
            services.clock.advance(16);
            let verified = reg_g2
                .stage_candidate(
                    CandidateSpec {
                        name: "bench_app",
                        title: "Bench App",
                        code: "fn App() { Text(Bench); }",
                        schema_version: 1,
                        rights: rights_g2.clone(),
                        interaction: PreviewInteraction::Passive,
                    },
                    &mut eval,
                    &mut services,
                )
                .unwrap();
            acc ^= verified.report().node_count ^ i;
        }
        acc
    });
    let dt_g2 = t0.elapsed();
    black_box(res_g2);
    println!(
        "BENCH genapp_g2_stage_passive_2k: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_g2.as_micros(),
        dt_g2.as_micros() as f64 / 2_000.0,
        alloc_g2.0,
        alloc_g2.1,
        alloc_g2.2
    );

    // --- G3: commit_candidate upgrades + spawn_instance + invoke_instance + invoke_action ---
    let mut tasks = TaskRegistry::new();
    let aid = reg_g2
        .publish_action(
            "cpu.mon",
            "CPU Mon",
            AppActionTarget::TaskSampler {
                task_name: String::from("cpu_mon"),
                source: String::from("cpu_c 250 16 1 line"),
                open_surface: false,
                share_sampler: true,
            },
            &mut tasks,
        )
        .unwrap();
    let t0 = Instant::now();
    let (res_g3, alloc_g3) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..500usize {
            let candidate = reg_g2
                .stage_candidate(
                    CandidateSpec {
                        name: "bench_app",
                        title: "Bench App",
                        code: "fn App() { Text(Bench); }",
                        schema_version: 1,
                        rights: rights_g2.clone(),
                        interaction: PreviewInteraction::Passive,
                    },
                    &mut eval,
                    &mut services,
                )
                .unwrap();
            let receipt = reg_g2
                .commit_candidate(candidate, |_, _, _| Ok(()))
                .unwrap();
            acc ^= receipt.revision_id.0 as usize ^ i;
        }
        for _ in 0..250usize {
            let st = reg_g2
                .spawn_instance("bench_app", Some("Custom"), true)
                .unwrap();
            let iid = st.instance_id().unwrap();
            let sid = st.surface_id().unwrap();
            let f = reg_g2
                .invoke_instance(
                    InstanceControlInvoke {
                        instance: iid,
                        surface: sid,
                        control: "Increment",
                        input: None,
                        now_ms: 1000,
                    },
                    &mut eval,
                    &BenchTelemetry,
                    None,
                )
                .unwrap();
            acc ^= f.node_count;
            let _ = reg_g2.stop_instance(iid);
        }
        for i in 0..1_000usize {
            let d = reg_g2
                .invoke_action(
                    aid,
                    ActionCaller::Launcher,
                    ActionInvokeEnv {
                        tasks: &mut tasks,
                        evaluator: &mut eval,
                        now_ms: i as u64,
                        telemetry: &BenchTelemetry,
                    },
                    |_| Ok(()),
                )
                .unwrap();
            if let cranos_runtime::generated_app::ActionDispatchResult::Task(l) = d {
                acc ^= l.instance.0 as usize;
            }
        }
        acc
    });
    let dt_g3 = t0.elapsed();
    black_box(res_g3);
    println!(
        "BENCH genapp_g3_commit_spawn_action: total_us={} allocs={} reallocs={} bytes={}",
        dt_g3.as_micros(),
        alloc_g3.0,
        alloc_g3.1,
        alloc_g3.2
    );

    // --- D1: DevLedger record_receipt steady-state eviction + encode + decode + commit_ledger_to ---
    let mut ledger = DevLedger::new();
    for i in 0..MAX_DEV_RECEIPTS {
        ledger.record_receipt(NewReceipt {
            timestamp_ns: i as u64 * 1000,
            op: DevOp::BuildSubmit,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "build:seed-driver",
            input_sha256: Some([0x11; 32]),
            artifact_sha256: Some([0x22; 32]),
            parent_receipt_id: None,
            detail: "built native process driver cleanly with zero warnings",
        });
    }
    let t0 = Instant::now();
    let (res_d1, alloc_d1) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..1_000usize {
            let r = ledger.record_receipt(NewReceipt {
                timestamp_ns: 1_000_000 + i as u64,
                op: DevOp::TestRun,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: "driver:nvme-hotpath-bench",
                input_sha256: Some([0x33; 32]),
                artifact_sha256: Some([0x44; 32]),
                parent_receipt_id: None,
                detail: "isolated test passed with status 0 across all subtests",
            });
            acc ^= r.id as usize ^ r.entry_hash[0] as usize;
        }
        acc
    });
    let dt_d1 = t0.elapsed();
    black_box(res_d1);
    println!(
        "BENCH dev_d1_record_receipt_1k: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d1.as_micros(),
        dt_d1.as_micros() as f64 / 1_000.0,
        alloc_d1.0,
        alloc_d1.1,
        alloc_d1.2
    );

    let t0 = Instant::now();
    let (res_d2, alloc_d2) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..250usize {
            let enc = ledger.encode().unwrap();
            let dec = DevLedger::decode(&enc).unwrap();
            acc ^= enc.len() ^ dec.receipts().len();
        }
        acc
    });
    let dt_d2 = t0.elapsed();
    black_box(res_d2);
    println!(
        "BENCH dev_d2_encode_decode_250: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d2.as_micros(),
        dt_d2.as_micros() as f64 / 250.0,
        alloc_d2.0,
        alloc_d2.1,
        alloc_d2.2
    );

    let store = BenchDevStore::default();
    let mut active_bank = None;
    let mut prev_gen = ledger.generation();
    let t0 = Instant::now();
    let (res_d3, alloc_d3) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..200usize {
            let (b, g) = commit_ledger_to(&store, &ledger, prev_gen, active_bank).unwrap();
            active_bank = Some(b);
            prev_gen = g;
            acc ^= b ^ g as usize;
        }
        acc
    });
    let dt_d3 = t0.elapsed();
    black_box(res_d3);
    println!(
        "BENCH dev_d3_commit_ledger_200: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d3.as_micros(),
        dt_d3.as_micros() as f64 / 200.0,
        alloc_d3.0,
        alloc_d3.1,
        alloc_d3.2
    );

    // --- D4: SourceSnapshotStore search (4,800 lines) & create_snapshot + hex_encode_32 ---
    let mut snap_store = SourceSnapshotStore::new();
    let large_files = make_large_snapshot_files();
    let seed_snap = snap_store.create_snapshot(None, &large_files).unwrap();
    let t0 = Instant::now();
    let (res_d4, alloc_d4) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..200usize {
            let query = if (i & 1) == 0 {
                "NVME_DMA_BAR_TIMEOUT"
            } else {
                "NONEXISTENT_SYMBOL_XYZ"
            };
            let hits = snap_store.search(query, Some(seed_snap.id), 16);
            acc ^= hits.len();
        }
        acc
    });
    let dt_d4 = t0.elapsed();
    black_box(res_d4);
    println!(
        "BENCH dev_d4_snapshot_search_200: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d4.as_micros(),
        dt_d4.as_micros() as f64 / 200.0,
        alloc_d4.0,
        alloc_d4.1,
        alloc_d4.2
    );

    // --- D6: SourceSnapshotStore create_snapshot rolling 64 patches over existing 32 slots ---
    let mut patch_store = SourceSnapshotStore::new();
    let base_snap = patch_store.create_snapshot(None, &large_files).unwrap();
    let mut last_id = base_snap.id;
    let patch_payload = vec![b'x'; 256];
    let t0 = Instant::now();
    let (res_d6, alloc_d6) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..64usize {
            let patch = vec![(String::from("src/mod_00.rs"), Some(patch_payload.clone()))];
            let s = patch_store.create_snapshot(Some(last_id), &patch).unwrap();
            last_id = s.id;
            acc ^= s.sha256[0] as usize ^ i;
        }
        acc
    });
    let dt_d6 = t0.elapsed();
    black_box(res_d6);
    println!(
        "BENCH dev_d6_create_snapshot_64: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d6.as_micros(),
        dt_d6.as_micros() as f64 / 64.0,
        alloc_d6.0,
        alloc_d6.1,
        alloc_d6.2
    );

    let digest = [0xA7u8; 32];
    let t0 = Instant::now();
    let (res_d5, alloc_d5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..50_000usize {
            let h = hex_encode_32(&digest);
            acc ^= h.as_bytes()[0] as usize;
        }
        acc
    });
    let dt_d5 = t0.elapsed();
    black_box(res_d5);
    println!(
        "BENCH dev_d5_hex_encode_50k: total_us={} ns_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d5.as_micros(),
        dt_d5.as_nanos() as f64 / 50_000.0,
        alloc_d5.0,
        alloc_d5.1,
        alloc_d5.2
    );

    // --- Zero-alloc fast-path companions ---
    let mut reg_buf = Vec::with_capacity(256);
    reg_r1
        .get_into(svc_target, "ImagePath", &mut reg_buf)
        .unwrap();
    let t0 = Instant::now();
    let (res_r1z, alloc_r1z) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..2_000usize {
            let k = reg_r1
                .find(r"ControlSet001\Services\Svc060")
                .unwrap()
                .unwrap();
            let k1 = reg_r1
                .get_into(k, "ImagePath", &mut reg_buf)
                .unwrap()
                .unwrap();
            let len1 = reg_buf.len();
            let k2 = reg_r1
                .get_into(svc_target, "Start", &mut reg_buf)
                .unwrap()
                .unwrap();
            let len2 = reg_buf.len();
            let k3 = reg_r1
                .get_into(winlogon, "Shell", &mut reg_buf)
                .unwrap()
                .unwrap();
            let len3 = reg_buf.len();
            acc ^= k as usize ^ k1 as usize ^ k2 as usize ^ k3 as usize ^ len1 ^ len2 ^ len3 ^ i;
        }
        acc
    });
    let dt_r1z = t0.elapsed();
    black_box(res_r1z);
    println!(
        "BENCH reg_r1_zero_alloc_get_into_2k: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_r1z.as_micros(),
        dt_r1z.as_micros() as f64 / 2_000.0,
        alloc_r1z.0,
        alloc_r1z.1,
        alloc_r1z.2
    );

    let mut scratch_enc = Vec::with_capacity(ledger.encoded_byte_len() + 64);
    ledger.encode_into(&mut scratch_enc).unwrap();
    let mut dec_target = DevLedger::new();
    dec_target.decode_into(&scratch_enc).unwrap();
    let t0 = Instant::now();
    let (res_d2z, alloc_d2z) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..250usize {
            ledger.encode_into(&mut scratch_enc).unwrap();
            dec_target.decode_into(&scratch_enc).unwrap();
            acc ^= scratch_enc.len() ^ dec_target.receipts().len();
        }
        acc
    });
    let dt_d2z = t0.elapsed();
    black_box(res_d2z);
    println!(
        "BENCH dev_d2_zero_alloc_encode_decode_into_250: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d2z.as_micros(),
        dt_d2z.as_micros() as f64 / 250.0,
        alloc_d2z.0,
        alloc_d2z.1,
        alloc_d2z.2
    );

    let mut search_buf = SourceSearchBuffer::with_capacity(16);
    snap_store.search_buffered(
        "NVME_DMA_BAR_TIMEOUT",
        Some(seed_snap.id),
        16,
        &mut search_buf,
    );
    let t0 = Instant::now();
    let (res_d4z, alloc_d4z) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..200usize {
            let query = if (i & 1) == 0 {
                "NVME_DMA_BAR_TIMEOUT"
            } else {
                "NONEXISTENT_SYMBOL_XYZ"
            };
            snap_store.search_buffered(query, Some(seed_snap.id), 16, &mut search_buf);
            acc ^= search_buf.len();
        }
        acc
    });
    let dt_d4z = t0.elapsed();
    black_box(res_d4z);
    println!(
        "BENCH dev_d4_zero_alloc_search_buf_200: total_us={} us_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d4z.as_micros(),
        dt_d4z.as_micros() as f64 / 200.0,
        alloc_d4z.0,
        alloc_d4z.1,
        alloc_d4z.2
    );

    let mut hex_out = String::with_capacity(64);
    let t0 = Instant::now();
    let (res_d5z, alloc_d5z) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..50_000usize {
            hex_encode_32_into(&digest, &mut hex_out);
            acc ^= hex_out.as_bytes()[0] as usize;
        }
        acc
    });
    let dt_d5z = t0.elapsed();
    black_box(res_d5z);
    println!(
        "BENCH dev_d5_zero_alloc_hex_into_50k: total_us={} ns_per_op={:.2} allocs={} reallocs={} bytes={}",
        dt_d5z.as_micros(),
        dt_d5z.as_nanos() as f64 / 50_000.0,
        alloc_d5z.0,
        alloc_d5z.1,
        alloc_d5z.2
    );
}

fn decode_utf16le(bytes: &[u8]) -> String {
    char::decode_utf16(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c)),
    )
    .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
    .collect()
}

#[test]
fn registry_zero_alloc_steady_state_and_unicode_parity() {
    let mut hive = make_empty_regf(32);
    {
        let mut reg = Registry::open(SliceRegFile(&mut hive)).unwrap();
        let wl = reg
            .find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon")
            .unwrap();
        reg.set(wl, "Shell", &Value::Text("explorer.exe")).unwrap();
        reg.set(wl, "Start", &Value::Number(2)).unwrap();
        reg.set(wl, "EmptyBytes", &Value::Bytes(&[])).unwrap();
        reg.set(wl, "RawBytes", &Value::Bytes(b"CRANOS-OK"))
            .unwrap();
        reg.set(wl, "XXXXXX", &Value::Command(r"Z:\Über.exe"))
            .unwrap();
    }
    // Patch the 6-byte placeholder into Latin-1 "Straße" (0xDF = 'ß', PLAIN_VALUE = 1).
    let needle_pos = hive.windows(6).position(|w| w == b"XXXXXX").unwrap();
    hive[needle_pos..needle_pos + 6].copy_from_slice(b"Stra\xdfe");

    // Also test a UTF-16LE value name (`flags & PLAIN_VALUE == 0`) with non-ASCII "Über".
    {
        let mut reg_u16 = Registry::open(SliceRegFile(&mut hive)).unwrap();
        let u16_key = reg_u16.find_or_create("Utf16Test").unwrap();
        reg_u16
            .set(u16_key, "12345678", &Value::Number(0xCAFE_BABEu32))
            .unwrap();
    }
    let u16_pos = hive.windows(8).position(|w| w == b"12345678").unwrap();
    let vk_flags_pos = u16_pos - 4;
    hive[vk_flags_pos] = 0; // clear PLAIN_VALUE -> UTF-16LE
    hive[u16_pos..u16_pos + 8].copy_from_slice(&[0xDC, 0x00, b'b', 0, b'e', 0, b'r', 0]);

    let mut reg = Registry::open(SliceRegFile(&mut hive)).unwrap();
    let wl = reg
        .find(r"Microsoft\WINDOWS NT\currentversion\WINLOGON")
        .unwrap()
        .unwrap();
    assert_eq!(
        reg.get(wl, "STRASSE")
            .map(|o| o.map(|(k, b)| (k, decode_utf16le(&b)))),
        Ok(Some((2, String::from("Z:\\Über.exe\0"))))
    );
    let u16_k = reg.find("utf16test").unwrap().unwrap();
    assert_eq!(
        reg.get(u16_k, "üBER"),
        Ok(Some((4, 0xCAFE_BABEu32.to_le_bytes().to_vec())))
    );
    assert_eq!(reg.get(wl, "EmptyBytes"), Ok(Some((3, Vec::new()))));
    assert_eq!(
        reg.get(wl, "RawBytes"),
        Ok(Some((3, b"CRANOS-OK".to_vec())))
    );

    for i in 0..32u32 {
        let p = format!(r"ControlSet001\Services\Svc{i:03}");
        let k = reg.find_or_create(&p).unwrap();
        reg.set(k, "ImagePath", &Value::Command(r"Z:\CRANOS.EXE --service"))
            .unwrap();
        reg.set(k, "Start", &Value::Number(i)).unwrap();
    }
    let svc = reg.find(r"controlset001\services\svc025").unwrap().unwrap();

    let mut val_buf = Vec::with_capacity(256);
    // Warm up internal scratch buffers across both find/get_into and inline set update.
    assert_eq!(reg.get_into(svc, "ImagePath", &mut val_buf), Ok(Some(2)));
    assert_eq!(decode_utf16le(&val_buf), "Z:\\CRANOS.EXE --service\0");
    reg.set(svc, "Start", &Value::Number(77)).unwrap();
    reg.set(
        svc,
        "ImagePath",
        &Value::Command(r"Z:\CRANOS.EXE --service"),
    )
    .unwrap();

    let (ok_allocs, (allocs, reallocs, bytes)) = measure_allocs(|| {
        for i in 0..1_000u32 {
            let k = reg.find(r"ControlSet001\Services\Svc025").unwrap().unwrap();
            assert_eq!(k, svc);
            assert_eq!(reg.get_into(k, "ImagePath", &mut val_buf), Ok(Some(2)));
            assert_eq!(reg.get_into(k, "Start", &mut val_buf), Ok(Some(4)));
            assert_eq!(
                val_buf.as_slice(),
                &(if i == 0 { 77 } else { i - 1 }).to_le_bytes()
            );
            reg.set(k, "Start", &Value::Number(i)).unwrap();
        }
        reg.get_into(svc, "ImagePath", &mut val_buf).unwrap()
    });
    assert_eq!(ok_allocs, Some(2));
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "registry steady-state find/get_into/inline-set must perform 0 heap allocations"
    );

    // Non-inline existing value overwrite inside the warmed bin also allocates 0 heap bytes.
    let (_, (set_allocs, set_reallocs, set_bytes)) = measure_allocs(|| {
        for _ in 0..20 {
            reg.set(svc, "ImagePath", &Value::Command(r"Z:\ALT.EXE"))
                .unwrap();
        }
    });
    assert_eq!((set_allocs, set_reallocs, set_bytes), (0, 0, 0));

    // Bit-exact get vs get_into parity across all keys/values.
    assert_eq!(reg.get_into(svc, "ImagePath", &mut val_buf), Ok(Some(2)));
    assert_eq!(reg.get(svc, "ImagePath"), Ok(Some((2, val_buf.clone()))));
    assert_eq!(reg.get_into(svc, "MissingValue", &mut val_buf), Ok(None));
    assert!(val_buf.is_empty());
}

#[test]
fn generated_app_zero_alloc_paths_rights_parity_and_state_invariants() {
    let all_denied = [
        "acpi_audit",
        "acpi_rsdp",
        "audio_beep",
        "audio_chord",
        "audio_drum",
        "audio_play",
        "audio_ready",
        "audio_sfx",
        "audio_stop",
        "audio_wave",
        "begin_frame",
        "block_disks",
        "block_read",
        "circle",
        "clear",
        "cpu_regs",
        "cpuid",
        "cursor",
        "dma_alloc",
        "efi_mmap",
        "elf_run",
        "elf_run_build",
        "elf_run_last",
        "exec_x86",
        "fb_begin",
        "fb_circle",
        "fb_clear",
        "fb_cursor",
        "fb_fill_circle",
        "fb_fill_tri",
        "fb_grad_v",
        "fb_height",
        "fb_line",
        "fb_pixel",
        "fb_present",
        "fb_raycast",
        "fb_rect",
        "fb_rgb",
        "fb_text",
        "fb_tri",
        "fb_width",
        "file_list",
        "file_read",
        "file_write",
        "fill_circle",
        "fill_tri",
        "gop_info",
        "gpu_bar0",
        "gpu_bar1",
        "gpu_bar3",
        "grad_v",
        "height",
        "io_in16",
        "io_in32",
        "io_in8",
        "io_out16",
        "io_out32",
        "io_out8",
        "jit_arena",
        "key_poll",
        "line",
        "mem_read16",
        "mem_read32",
        "mem_read64",
        "mem_read8",
        "mem_write64",
        "mmio_map_uc",
        "mmio_read32",
        "mmio_write32",
        "mouse_btn",
        "mouse_x",
        "mouse_y",
        "net_arp_scan",
        "net_http_get",
        "net_info",
        "net_ip",
        "net_ping",
        "net_sniff",
        "nvme_smart",
        "pci_ecam",
        "pci_read32",
        "pci_write32",
        "pixel",
        "present",
        "raycast",
        "rdmsr",
        "rect",
        "rgb",
        "ring0_unlocked",
        "sleep_ms",
        "smbios_addr",
        "ssd_list",
        "ssd_read",
        "ssd_read_range",
        "text",
        "tri",
        "usb_control_in",
        "usb_control_out",
        "usb_controllers",
        "usb_disks",
        "ventoy_info",
        "wait_key",
        "width",
        "wrmsr",
    ];
    assert_eq!(all_denied.len(), 104);
    assert!(all_denied.windows(2).all(|w| w[0] < w[1]));

    let full_rights = AppRights::standard_ui()
        .with_sensor(Sensor::Cpu)
        .with_sensor(Sensor::Gpu)
        .with_sensor(Sensor::CpuFan)
        .with_sensor(Sensor::GpuFan)
        .with_sensor(Sensor::Power)
        .with_sensor(Sensor::Clock);
    for prim in all_denied {
        assert!(!is_intrinsic_permitted(prim, &full_rights), "{prim}");
        assert_eq!(
            authorize_intrinsic(prim, &full_rights).unwrap_err().phase,
            DiagnosticPhase::Rights
        );
    }

    let iso = AppRights::isolated();
    for gated in [
        "task_value",
        "temp_cpu",
        "temp_gpu",
        "fan_cpu",
        "fan_gpu",
        "cpu_mhz",
    ] {
        assert!(!is_intrinsic_permitted(gated, &iso));
        assert!(authorize_intrinsic(gated, &iso).is_err());
        assert!(is_intrinsic_permitted(gated, &full_rights));
        assert!(authorize_intrinsic(gated, &full_rights).is_ok());
    }

    let (_, alloc_auth) = measure_allocs(|| {
        let mut count = 0usize;
        for prim in all_denied {
            assert!(!is_intrinsic_permitted(prim, &full_rights));
            count += 1;
        }
        for _ in 0..1_000 {
            assert!(is_intrinsic_permitted("temp_cpu", &full_rights));
            assert!(authorize_intrinsic("temp_cpu", &full_rights).is_ok());
            assert!(authorize_intrinsic("Button", &full_rights).is_ok());
        }
        count
    });
    assert_eq!(alloc_auth, (0, 0, 0));

    // Zero-alloc AppStateSnapshot existing-key updates + RecordedTelemetry O(1) sensor array
    let mut snap = AppStateSnapshot::new(1);
    snap.set_slot("count", StateValue::Int(0));
    snap.set_text("status", String::from("0123456789abcdef0123456789abcdef"));
    snap.set_scroll("list", 0.0);
    snap.set_effect("fx", String::from("dep-initial-long-enough-buffer"));
    snap.set_query("clock_ms", StateValue::Int(0));
    let mut telemetry = RecordedTelemetry::default();
    telemetry.set_sensor(Sensor::Cpu, None);
    telemetry.set_sensor(Sensor::Gpu, Some(0));

    let (_, alloc_state) = measure_allocs(|| {
        for i in 0..1_000i64 {
            snap.set_slot("count", StateValue::Int(i));
            snap.set_text("status", "ok");
            snap.set_scroll("list", i as f32);
            snap.set_effect("fx", "dep-v2");
            snap.set_query("clock_ms", StateValue::Int(i * 16));
            telemetry.set_sensor(Sensor::CpuFan, Some(i as u32));
            assert_eq!(telemetry.sensor(Sensor::Cpu), None);
            assert_eq!(telemetry.sensor(Sensor::Gpu), Some(0));
        }
    });
    assert_eq!(alloc_state, (0, 0, 0));

    // AppRegistry::invoke_action TaskSampler + OpenApp + InvokeAppControl correctness & 0-alloc Task dispatch
    let mut reg = AppRegistry::new();
    let mut eval = BenchEvaluator { step: 0 };
    let mut services = PreviewServices::new(full_rights.clone(), FakeClock::new(0), telemetry);
    let cand = reg
        .stage_candidate(
            CandidateSpec {
                name: "ctl_app",
                title: "Ctl App",
                code: "fn App() { Text(Hi); }",
                schema_version: 1,
                rights: full_rights.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut services,
        )
        .unwrap();
    reg.commit_candidate(cand, |_, _, _| Ok(())).unwrap();

    let mut tasks = TaskRegistry::new();
    let task_aid = reg
        .publish_action(
            "cpu.watch",
            "CPU Watch",
            AppActionTarget::TaskSampler {
                task_name: String::from("cpu_watch"),
                source: String::from("cpu_c 250 16 1 line"),
                open_surface: false,
                share_sampler: true,
            },
            &mut tasks,
        )
        .unwrap();
    let open_aid = reg
        .publish_action(
            "ctl.open",
            "Open Ctl",
            AppActionTarget::OpenApp {
                app_name: String::from("ctl_app"),
                singleton: true,
                open_surface: true,
            },
            &mut tasks,
        )
        .unwrap();
    let ctl_aid = reg
        .publish_action(
            "ctl.inc",
            "Inc Ctl",
            AppActionTarget::InvokeAppControl {
                app_name: String::from("ctl_app"),
                instance: None,
                control: String::from("Increment"),
                input: None,
            },
            &mut tasks,
        )
        .unwrap();

    // Warm up task action once so sampler is live, then prove AppRegistry::invoke_action
    // itself adds 0 extra heap allocations over tasks::Registry::invoke_action.
    reg.invoke_action(
        task_aid,
        ActionCaller::Launcher,
        ActionInvokeEnv {
            tasks: &mut tasks,
            evaluator: &mut eval,
            now_ms: 0,
            telemetry: &BenchTelemetry,
        },
        |_| Ok(()),
    )
    .unwrap();
    let (_, baseline_tasks_alloc) = measure_allocs(|| {
        for i in 1..=1_000u64 {
            let launch = tasks
                .invoke_action(task_aid, ActionCaller::Chat, false, i, |_| Ok(()))
                .unwrap();
            assert!(launch.reused_sampler);
        }
    });
    let (_, alloc_task_act) = measure_allocs(|| {
        for i in 1_001..=2_000u64 {
            match reg
                .invoke_action(
                    task_aid,
                    ActionCaller::Chat,
                    ActionInvokeEnv {
                        tasks: &mut tasks,
                        evaluator: &mut eval,
                        now_ms: i,
                        telemetry: &BenchTelemetry,
                    },
                    |_| Ok(()),
                )
                .unwrap()
            {
                ActionDispatchResult::Task(l) => assert!(l.reused_sampler),
                other => panic!("unexpected {other:?}"),
            }
        }
    });
    assert_eq!(alloc_task_act, baseline_tasks_alloc);

    let opened = reg
        .invoke_action(
            open_aid,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 10,
                telemetry: &BenchTelemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    let inst_id = match opened {
        ActionDispatchResult::AppInstance {
            instance,
            reused_instance,
            ..
        } => {
            assert!(!reused_instance);
            instance
        }
        other => panic!("unexpected {other:?}"),
    };
    let reused = reg
        .invoke_action(
            open_aid,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 11,
                telemetry: &BenchTelemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    assert!(matches!(
        reused,
        ActionDispatchResult::AppInstance {
            instance,
            reused_instance: true,
            ..
        } if instance == inst_id
    ));
    let invoked = reg
        .invoke_action(
            ctl_aid,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 12,
                telemetry: &BenchTelemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    assert!(matches!(
        invoked,
        ActionDispatchResult::AppControl { instance, .. } if instance == inst_id
    ));
}

#[test]
fn dev_loop_zero_alloc_steady_state_search_parity_and_fail_closed_invariants() {
    // 1. DevLedger record_receipt_id, record_receipt_into, encode_into, decode_into -> 0 heap allocs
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
    let fixed_subj = "driver:nvme-hotpath-bench-padded";
    let fixed_detail = "isolated driver trial completed cleanly without faults or dma errors";
    for i in 0..MAX_DEV_RECEIPTS {
        ledger.record_receipt(NewReceipt {
            timestamp_ns: i as u64 * 100,
            op: DevOp::DriverTrial,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: fixed_subj,
            input_sha256: Some([0x12; 32]),
            artifact_sha256: Some([0x34; 32]),
            parent_receipt_id: if i == 0 { None } else { Some(i as u64) },
            detail: fixed_detail,
        });
    }
    let mut enc_buf = Vec::with_capacity(ledger.encoded_byte_len() + 256);
    ledger.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, ledger.encode().unwrap());

    let mut dec_ledger = DevLedger::new();
    dec_ledger.decode_into(&enc_buf).unwrap();
    assert_eq!(dec_ledger, ledger);

    let mut out_receipt = ledger.receipts()[0].clone();
    let mut hex_buf = String::with_capacity(64);
    let (_, alloc_dev) = measure_allocs(|| {
        for i in 0..500u64 {
            let id = ledger.record_receipt_id(NewReceipt {
                timestamp_ns: 1_000_000 + i,
                op: DevOp::TestRun,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: "driver:short",
                input_sha256: Some([0x55; 32]),
                artifact_sha256: Some([0x66; 32]),
                parent_receipt_id: Some(i + 1),
                detail: "test passed cleanly",
            });
            assert_eq!(id, (MAX_DEV_RECEIPTS as u64) + 1 + i * 2);
            ledger.record_receipt_into(
                NewReceipt {
                    timestamp_ns: 2_000_000 + i,
                    op: DevOp::HardwareInspect,
                    caller: DevCaller::User,
                    ok: true,
                    policy_denied: false,
                    subject: "hw:nvme",
                    input_sha256: None,
                    artifact_sha256: None,
                    parent_receipt_id: Some(id),
                    detail: "inspect",
                },
                &mut out_receipt,
            );
            assert_eq!(out_receipt.entry_hash, compute_receipt_hash(&out_receipt));
            hex_encode_32_into(&out_receipt.entry_hash, &mut hex_buf);
            assert_eq!(
                hex_encode_32_to_array(&out_receipt.entry_hash),
                hex_buf.as_bytes()
            );
        }
        ledger.encode_into(&mut enc_buf).unwrap();
        dec_ledger.decode_into(&enc_buf).unwrap();
    });
    assert_eq!(
        alloc_dev,
        (0, 0, 0),
        "dev_loop steady-state receipt/codec must not allocate"
    );
    assert_eq!(dec_ledger, ledger);
    assert!(ledger.verify_chain().is_ok());
    assert_eq!(hex_decode_32(&hex_buf).unwrap(), out_receipt.entry_hash);

    // decode_into MUST reset to empty fail-closed if corrupted after previously holding data
    let mut bad = enc_buf.clone();
    bad[10] ^= 0x55;
    assert!(dec_ledger.decode_into(&bad).is_err());
    assert!(dec_ledger.receipts().is_empty());
    assert!(!dec_ledger.policy().allow_llm_driver_install);

    // 2. SourceSnapshotStore search parity (1-byte, 2-byte, UTF-8, long needle, Horspool skips, 0-alloc search_into)
    let mut store = SourceSnapshotStore::new();
    let files = vec![
        (
            String::from("src/unicode.rs"),
            Some(
                b"// Header \xc3\x9cBER check\nlet val_x = check_NvMe_dMa_Bar_TiMeOuT();\nlet single_q = 'q';\n"
                    .to_vec(),
            ),
        ),
        (
            String::from("src/long_line.rs"),
            Some(format!("// {}\n", "A".repeat(400)).into_bytes()),
        ),
    ];
    let snap = store.create_snapshot(None, &files).unwrap();
    assert_eq!(
        store.search("nvme_dma_bar_timeout", Some(snap.id), 8).len(),
        1
    );
    assert_eq!(store.search("Q", Some(snap.id), 8).len(), 1);
    assert_eq!(store.search("\u{00dc}ber", Some(snap.id), 8).len(), 1);
    assert_eq!(store.search(&"a".repeat(300), Some(snap.id), 8).len(), 1);
    assert_eq!(store.search(&"a".repeat(401), Some(snap.id), 8).len(), 0);

    // Invalid patch MUST fail BEFORE mutating store or cloning parent files unnecessarily
    assert!(validate_snapshot_path("../bad").is_err());
    assert!(
        store
            .create_snapshot_id(Some(snap.id), &[(String::from("../bad"), Some(vec![1]))])
            .is_err()
    );
    assert_eq!(store.len(), 1);
    let (id2, sha2) = store
        .create_snapshot_id(
            Some(snap.id),
            &[(
                String::from("src/extra.rs"),
                Some(b"pub fn ok() {}\n".to_vec()),
            )],
        )
        .unwrap();
    assert_eq!(store.get_by_sha256(sha2).unwrap().id, id2);

    let mut search_out = Vec::with_capacity(8);
    store.search_into("nvme_dma_bar_timeout", Some(snap.id), 8, &mut search_out);
    let expected_hit = store.search("nvme_dma_bar_timeout", Some(snap.id), 8);
    assert_eq!(search_out, expected_hit);

    let (_, alloc_hits_only) = measure_allocs(|| {
        for _ in 0..200 {
            store.search_into("nvme_dma_bar_timeout", Some(snap.id), 8, &mut search_out);
            assert_eq!(search_out.len(), 1);
        }
    });
    assert_eq!(alloc_hits_only, (0, 0, 0));

    let (_, alloc_misses_only) = measure_allocs(|| {
        for _ in 0..200 {
            store.search_into("NO_SUCH_SYMBOL", Some(snap.id), 8, &mut search_out);
            assert!(search_out.is_empty());
        }
    });
    assert_eq!(alloc_misses_only, (0, 0, 0));

    let mut search_buf = SourceSearchBuffer::with_capacity(8);
    store.search_buffered("nvme_dma_bar_timeout", Some(snap.id), 8, &mut search_buf);
    assert_eq!(search_buf.as_slice(), expected_hit.as_slice());
    let (_, alloc_search_interleaved) = measure_allocs(|| {
        for _ in 0..200 {
            store.search_buffered("nvme_dma_bar_timeout", Some(snap.id), 8, &mut search_buf);
            assert_eq!(search_buf.len(), 1);
            store.search_buffered("NO_SUCH_SYMBOL", Some(snap.id), 8, &mut search_buf);
            assert!(search_buf.is_empty());
        }
    });
    assert_eq!(alloc_search_interleaved, (0, 0, 0));

    // 3. commit_ledger_into parity & two-bank reconciliation
    let io = BenchDevStore::default();
    let mut active_bank = None;
    let mut prev_gen = ledger.generation();
    let mut scratch = Vec::with_capacity(ledger.encoded_byte_len() + 64);
    for _ in 0..6 {
        let (b, g) = commit_ledger_into(&io, &ledger, prev_gen, active_bank, &mut scratch).unwrap();
        let (b2, g2) = commit_ledger_to(&io, &ledger, g, Some(b)).unwrap();
        assert_eq!(b2, 1 - b);
        assert_eq!(g2, g + 1);
        active_bank = Some(b2);
        prev_gen = g2;
    }
    let restored = restore_ledger_from(&io);
    assert!(!restored.should_suspend_store());
    assert_eq!(restored.active_bank, active_bank);
    assert_eq!(restored.ledger.generation(), prev_gen);
    assert!(matches!(
        commit_ledger_into(
            &io,
            &ledger,
            prev_gen.saturating_sub(2),
            active_bank,
            &mut scratch
        ),
        Err(DevPersistError::AbortedClean(_))
    ));
}
