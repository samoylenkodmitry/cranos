use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::future::Future;
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::bad_memory::BadPages;
use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectFlags, BackdropEffectRef, BackdropEffectSpec, BackdropGrant,
    BackdropGrantTable, BackdropPassSpec, BackdropScratchPool, MAX_BACKDROP_PASSES,
    MAX_PASS_SCALE_SHIFT, validate_backdrop_effect, validate_backdrop_effect_ref,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::interactive::{Clock, Program, State};
use cranos_runtime::memory_check::{Area, MIN_BLOCK, Memory, Notices, Report, Round, check};
use cranos_runtime::old_memory::{
    Act, Answer, Kept, Next, OldMemory, Question, Start, names, write_names_into,
};
use cranos_runtime::snapshot_store_init::{
    CreatePacer, GuestSample, StoreInitError, StoreInitPhase, format_size_human,
    format_size_human_into, free_space_reserve, next_chunk_step, plan_growth, plan_store_size,
    validate_existing_store,
};
use cranos_runtime::tool_completion::{
    HubError, MAX_PENDING_EVENTS, ToolCompletionHub, ToolResultStore, ToolUiEffect,
    compact_receipt, plan_continuation, write_compact_receipt_into,
};
use cranos_runtime::toolchain::{CHUNK, Catalog, Id, PAGE, Source, TARGET, digest};
use cranos_runtime::worker::{WORKER_ABI_VERSION, WORKER_IMAGE_LIMIT, Workspace};
use cranos_runtime::{drive, saved_apps};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                TRACK_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                TRACK_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                TRACK_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                TRACK_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let out = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    (
        out,
        TRACK_ALLOCS.with(|c| c.get()),
        TRACK_BYTES.with(|b| b.get()),
    )
}

struct MemDisk {
    bytes: Vec<u8>,
}

impl Source for MemDisk {
    fn size(&self) -> usize {
        self.bytes.len()
    }

    async fn read(&mut self, at: usize, data: &mut [u8]) -> Result<(), &'static str> {
        data.copy_from_slice(self.bytes.get(at..at + data.len()).ok_or("eof")?);
        Ok(())
    }
}

fn run_sync<T>(fut: impl Future<Output = T>) -> T {
    drive(fut, || Ok(()))
}

fn build_valid_toolchain_disk(include_rustc: bool) -> (MemDisk, Id, Vec<(String, Vec<u8>)>) {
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
    if include_rustc {
        files.push(("bin/rustc".into(), vec![0x7F; 128]));
    }
    for name in [
        "core",
        "alloc",
        "std",
        "compiler_builtins",
        "panic_abort",
        "cranos_hosted",
    ] {
        files.push((
            format!("lib/rustlib/{TARGET}/lib/lib{name}-a1b2.rlib"),
            vec![0x42; if name == "core" { CHUNK + 19 } else { 19 }],
        ));
        files.push((
            format!("lib/rustlib/{TARGET}/lib/lib{name}-a1b2.rmeta"),
            vec![0x24; 16],
        ));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut index = format!(
        "rustc=1.101.0-nightly\ncommit={:040x}\ntarget={TARGET}\nabi={WORKER_ABI_VERSION:016x}\n",
        7
    );
    for (path, data) in &files {
        index.push_str(&format!(
            "{:x} {} {path}\n",
            Sha256::digest(data),
            data.len()
        ));
    }
    let pin: Id = Sha256::digest(index.as_bytes()).into();
    let mut image = vec![0u8; PAGE];
    image[..8].copy_from_slice(b"CRANBLD1");
    image[8..12].copy_from_slice(&(index.len() as u32).to_le_bytes());
    image[12..44].copy_from_slice(&pin);
    image.extend_from_slice(index.as_bytes());
    image.resize(image.len().next_multiple_of(PAGE), 0);
    for (_, data) in &files {
        image.extend_from_slice(data);
        image.resize(image.len().next_multiple_of(PAGE), 0);
    }
    (MemDisk { bytes: image }, pin, files)
}

#[derive(Default)]
struct CleanMem;

impl Memory for CleanMem {
    fn write(&mut self, _address: u64, _value: u64) {}
    fn settle(&mut self) {}
    fn read(&mut self, _address: u64) -> u64 {
        0
    }
}

fn ref_interactive_rust(prog: &Program) -> String {
    let max_ms: u64 = (1 << 40) - 1;
    let max_count: u64 = (1 << 20) - 1;
    let tag: u64 = 5 << 61;
    let mut arms = String::new();
    for (i, line) in prog.source.lines().enumerate() {
        let body = line.split_once(':').unwrap().1;
        arms.push_str(&format!("{} => {{ {body}\n}},\n", i + 1));
    }
    format!(
        r#"#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn _start(button: u64, mut ms: u64, mut count: u64, active: u64) -> u64 {{
    let mut running = active != 0;
    #[forbid(unsafe_code)]
    match button {{
        {arms}
        _ => {{}}
    }}
    if ms > {max_ms} || count > {max_count} {{ return 0; }}
    {tag}u64 | ((running as u64) << 60) | (count << 40) | ms
}}
"#
    )
}

fn ref_old_names<'a>(programs: impl Iterator<Item = &'a Kept>) -> String {
    let (known, unknown): (Vec<_>, Vec<_>) = programs.partition(|one| one.label.is_some());
    let mut parts: Vec<String> = known.iter().filter_map(|one| one.label.clone()).collect();
    let more = parts.len().saturating_sub(4);
    if more > 0 {
        parts.truncate(4);
        parts.push(if more == 1 {
            "1 more program".into()
        } else {
            format!("{more} more programs")
        });
    }
    match unknown.len() {
        0 => {}
        1 => parts.push("a program that CranOS does not know".into()),
        count => parts.push(format!("{count} programs that CranOS does not know")),
    }
    let last = parts.pop().unwrap_or_default();
    if parts.is_empty() {
        last
    } else {
        format!("{} and {last}", parts.join(", "))
    }
}

fn kept(name: &str, label: Option<&str>, has_password: bool, has_files: bool) -> Kept {
    Kept {
        name: String::from(name),
        label: label.map(String::from),
        has_password,
        has_files,
    }
}

#[test]
fn bit_exact_parity_across_all_seven_modules() {
    // 1. backdrop_effect: BackdropEffectRef vs BackdropEffectSpec + in-place pool resize
    let cid = BackdropClientId(9);
    let grant = BackdropGrant::standard(cid);
    for radius in [0u32, 1, 8, 32, 65] {
        let owned = BackdropEffectSpec::box_frost(radius);
        let passes = BackdropEffectSpec::box_frost_passes(radius);
        let borrowed = BackdropEffectRef::box_frost(&passes);
        assert_eq!(
            validate_backdrop_effect_ref(borrowed, grant),
            validate_backdrop_effect(&owned, grant)
        );
    }
    let mut table = BackdropGrantTable::new();
    table.grant(grant);
    let passes = BackdropEffectSpec::box_frost_passes(12);
    let owned_spec = BackdropEffectSpec::box_frost(12);
    assert_eq!(
        table.validate_for_client_ref(cid, BackdropEffectRef::box_frost(&passes)),
        table.validate_for_client(cid, &owned_spec)
    );
    let mut pool = BackdropScratchPool::with_defaults();
    let wid = HostWindowId(42);
    let l1 = pool
        .replace_window_reservation(cid, wid, 200 << 10, grant.max_scratch_bytes)
        .unwrap();
    assert_eq!(pool.stats().used_bytes, l1.charged_bytes());
    let l2 = pool
        .replace_window_reservation(cid, wid, 4 << 20, grant.max_scratch_bytes)
        .unwrap();
    assert_eq!(pool.stats().live_leases, 1);
    assert_eq!(pool.stats().used_bytes, l2.charged_bytes());
    assert!(pool.reclaim_window(wid) > 0);
    assert_eq!(pool.stats().used_bytes, 0);

    // 2. tool_completion: ASCII O(1) vs multi-byte UTF-8 slice parity & receipt formatting
    let mut store_a = ToolResultStore::new();
    let mut store_b = ToolResultStore::new();
    let ascii_text: String = (0..10_000)
        .map(|i| (b'a' + (i % 26) as u8) as char)
        .collect();
    let (id_a, rec_a) = store_a.store("compiler", ascii_text.clone());
    let mut rec_b = String::with_capacity(64);
    let id_b = store_b.store_into("compiler", ascii_text, &mut rec_b);
    assert_eq!(rec_a, rec_b);
    assert_eq!(
        rec_a,
        compact_receipt(id_a, "compiler", 10_000, 10_000, false, 1024 * 1024)
    );
    let mut rec_c = String::new();
    write_compact_receipt_into(id_b, "compiler", 10_000, 10_000, true, 1024, &mut rec_c);
    assert_eq!(
        rec_c,
        compact_receipt(id_b, "compiler", 10_000, 10_000, true, 1024)
    );
    for (off, lim) in [(0, 0), (13, 128), (9_950, 500), (10_000, 10), (15_000, 10)] {
        let s_ref = store_a.read_slice_ref(id_a, off, lim).unwrap();
        let s_own = store_b.read_slice(id_b, off, lim).unwrap();
        assert_eq!(s_ref.to_owned(), s_own);
    }
    let utf8_text = String::from("ab🚀cd🔥efégh");
    let (uid, _) = store_a.store("utf8", utf8_text);
    for off in 0..=15 {
        for lim in [0usize, 1, 2, 5, 20] {
            let s_ref = store_a.read_slice_ref(uid, off, lim).unwrap();
            let s_own = store_a.read_slice(uid, off, lim).unwrap();
            assert_eq!(s_ref.to_owned(), s_own);
        }
    }

    let mut hub = ToolCompletionHub::new();
    let t1 = hub.try_begin_invocation().unwrap();
    hub.commit(t1, "t1", vec![ToolUiEffect::PowerChanged])
        .unwrap();
    let t2 = hub.try_begin_invocation().unwrap();
    hub.commit(t2, "t2", vec![ToolUiEffect::OpenComposeApp])
        .unwrap();
    let mut evs = Vec::new();
    hub.drain_events_into(&mut evs);
    assert_eq!(evs.len(), 2);
    assert_eq!(hub.pending_count(), 0);

    // 3. snapshot_store_init: human sizes, errors, phase details
    let mut tmp = String::new();
    for bytes in [0u64, 1, 1 << 20, 64 << 20, 1536 << 20, 2 << 30, 1200 << 30] {
        format_size_human_into(bytes, &mut tmp);
        assert_eq!(tmp, format_size_human(bytes));
    }
    let errs = [
        StoreInitError::InsufficientSpace {
            free_bytes: 180 << 20,
            needed_free_bytes: 320 << 20,
        },
        StoreInitError::DiskFull,
        StoreInitError::ReadOnly {
            reason: String::from("locked"),
        },
        StoreInitError::UnsupportedExisting {
            reason: String::from("dir"),
        },
        StoreInitError::NoWritableDisk,
        StoreInitError::ServiceUnavailable {
            reason: String::from("offline"),
        },
        StoreInitError::IoFailed { status: -5 },
    ];
    for e in &errs {
        e.write_user_message_into(&mut tmp);
        assert_eq!(tmp, e.user_message());
    }
    let phases = [
        StoreInitPhase::Idle,
        StoreInitPhase::Creating {
            done_bytes: 0,
            total_bytes: 512 << 20,
            paused: false,
        },
        StoreInitPhase::Creating {
            done_bytes: 256 << 20,
            total_bytes: 512 << 20,
            paused: true,
        },
        StoreInitPhase::Ready {
            capacity_bytes: 2 << 30,
        },
        StoreInitPhase::Unavailable {
            message: String::from("no disk"),
        },
    ];
    for p in &phases {
        p.write_detail_into(&mut tmp);
        assert_eq!(tmp, p.detail());
    }

    // 4. toolchain: digest parity + Catalog::parse + grant_with_executable
    let hex_upper = "0123456789ABCDEF".repeat(4);
    let hex_lower = "0123456789abcdef".repeat(4);
    assert_eq!(digest(&hex_upper).unwrap(), digest(&hex_lower).unwrap());
    let (mut disk, pin, _) = build_valid_toolchain_disk(true);
    let catalog = run_sync(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let lib_core = format!("lib/rustlib/{TARGET}/lib/libcore-a1b2.rlib");
    let lib_std = format!("lib/rustlib/{TARGET}/lib/libstd-a1b2.rlib");
    let (ws, exec) = run_sync(catalog.grant_with_executable(
        &mut disk,
        Workspace::new(4, CHUNK + 64),
        &[lib_std.clone(), String::from("bin/rustc"), lib_core.clone()],
        Some("bin/rustc"),
    ))
    .unwrap();
    assert_eq!(exec.as_deref(), Some([0x7Fu8; 128].as_slice()));
    assert!(ws.get(&lib_core).is_some() && ws.get(&lib_std).is_some());

    // 5. interactive: time format + snapshot + rust source parity
    for ms in [0u64, 10, 3_158, 90_061_003, (1 << 40) - 1] {
        let s = State {
            ms,
            count: 7,
            running: true,
        };
        let mut t = String::new();
        s.format_time_into(&mut t);
        let exp = format!(
            "{:02}:{:02}:{:02}.{:02}",
            ms / 3_600_000,
            (ms / 60_000) % 60,
            (ms / 1_000) % 60,
            (ms / 10) % 100
        );
        assert_eq!(t, exp);
        assert_eq!(s.time(), exp);
        let snap = s.snapshot();
        assert_eq!(
            State::restore(&snap).unwrap(),
            State {
                running: false,
                ..s
            }
        );
    }
    let prog = Program::parse(
        "Match",
        "Go: running = true;\nStop: running = false;\nReset: running = false; ms = 0; count = 0;",
        "Points",
    )
    .unwrap();
    let mut rust_buf = String::new();
    prog.write_rust_into(&mut rust_buf);
    assert_eq!(rust_buf, ref_interactive_rust(&prog));
    assert_eq!(prog.rust(), rust_buf);

    // 6. memory_check: Report line/detail/json exact parity across 0, 1, >8 bad pages
    let round = Round::new(vec![Area {
        start: 0,
        end: 8 << 20,
        guests: false,
    }]);
    let mut bad = BadPages::new(0);
    for case_pages in [0u64, 1, 10] {
        for p in 0..case_pages {
            bad.add(0x1_0000_0000 + p * 4096);
        }
        for (runs, in_use) in [(true, 0u32), (false, 1), (true, 3)] {
            let rep = Report::new(&round, runs, &bad, in_use);
            let mut line = String::new();
            let mut detail = String::new();
            let mut json = String::new();
            rep.write_line_into(&mut line);
            rep.write_detail_into(&mut detail);
            rep.write_json_into(&mut json);
            assert_eq!(line, rep.line());
            assert_eq!(detail, rep.detail());
            assert_eq!(json, rep.json());
        }
    }

    // 7. old_memory: names + Question title/text + order-preserving join/next
    let pool = [
        kept("a", Some("Alpha"), true, true),
        kept("b", Some("Beta"), false, true),
        kept("c", Some("Gamma"), true, false),
        kept("d", Some("Delta"), true, true),
        kept("e", Some("Epsilon"), true, false),
        kept("u1", None, false, false),
        kept("u2", None, false, true),
    ];
    for mask in [
        &pool[..0],
        &pool[..1],
        &pool[..4],
        &pool[..5],
        &pool[..6],
        &pool[..7],
        &pool[5..6],
        &pool[5..7],
    ] {
        let mut buf = String::new();
        write_names_into(mask.iter(), &mut buf);
        assert_eq!(buf, names(mask.iter()));
        assert_eq!(buf, ref_old_names(mask.iter()));
    }
    for second in [false, true] {
        let q = Question {
            programs: pool[..3].to_vec(),
            starts: Vec::new(),
            is_second: second,
        };
        let mut t = String::new();
        let mut b = String::new();
        q.write_title_into(&mut t);
        q.write_text_into(&mut b);
        assert_eq!(t, q.title());
        assert_eq!(b, q.text());
    }
}

#[test]
fn steady_state_zero_allocations_across_all_seven_modules() {
    // 1. backdrop_effect
    let cid = BackdropClientId(7);
    let mut table = BackdropGrantTable::new();
    let grant = BackdropGrant::standard(cid);
    table.grant(grant);
    let passes = BackdropEffectSpec::box_frost_passes(8);
    let mut pool = BackdropScratchPool::with_defaults();
    let wid = HostWindowId(1);
    let _ = pool
        .replace_window_reservation(cid, wid, 4 << 20, grant.max_scratch_bytes)
        .unwrap();
    let (res, a1, b1) = measure_allocs(|| {
        let mut sum = 0u64;
        for i in 0..5_000u64 {
            let (val, _) = table
                .validate_for_client_ref(cid, BackdropEffectRef::box_frost(&passes))
                .unwrap();
            let req = if i % 2 == 0 { 100 << 10 } else { 4 << 20 };
            let lease = pool
                .replace_window_reservation(cid, wid, req, grant.max_scratch_bytes)
                .unwrap();
            sum += val.required_scratch_bytes(800, 600).unwrap() + lease.charged_bytes();
        }
        sum
    });
    assert!(res > 0);
    assert_eq!((a1, b1), (0, 0), "backdrop_effect allocated {a1}/{b1}");

    // 2. tool_completion
    let mut hub = ToolCompletionHub::new();
    let long_ascii = "x".repeat(64 * 1024);
    let mut receipt = String::with_capacity(256);
    let res_id = hub
        .results_mut()
        .store_into("grep", long_ascii, &mut receipt);
    let mut ev_buf = Vec::with_capacity(MAX_PENDING_EVENTS);
    let (t_sum, a2, b2) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..5_000usize {
            let ticket = hub.try_begin_invocation().unwrap();
            assert!(hub.cancel_invocation(ticket));
            let ticket2 = hub.try_begin_invocation().unwrap();
            hub.commit(ticket2, "noop", Vec::new()).unwrap();
            hub.drain_events_into(&mut ev_buf);
            let slice = hub
                .results()
                .read_slice_ref(res_id, i % 4_000, 256)
                .unwrap();
            write_compact_receipt_into(
                res_id,
                "grep",
                65_536,
                65_536,
                false,
                1 << 20,
                &mut receipt,
            );
            acc += slice.returned_chars + receipt.len();
        }
        acc
    });
    assert!(t_sum > 0);
    assert_eq!((a2, b2), (0, 0), "tool_completion allocated {a2}/{b2}");

    // 3. snapshot_store_init
    let guests = [GuestSample {
        id: (1, 1),
        open: true,
    }];
    let mut pacer = CreatePacer::with_initial_guests(&guests, 1_000_000_000_000);
    let err = StoreInitError::InsufficientSpace {
        free_bytes: 180 << 20,
        needed_free_bytes: 320 << 20,
    };
    let phase = StoreInitPhase::Creating {
        done_bytes: 128 << 20,
        total_bytes: 512 << 20,
        paused: false,
    };
    let mut snap_str = String::with_capacity(256);
    let (s_sum, a3, b3) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..5_000u64 {
            let act = pacer.classify(&guests, false, false, false, 2_000_000_000_000 + i);
            let _ = pacer.next_step(i * 1024, 64 << 20, 0, act, 2_000_000_000_000 + i);
            format_size_human_into(1536 << 20, &mut snap_str);
            acc += snap_str.len();
            err.write_user_message_into(&mut snap_str);
            acc += snap_str.len();
            phase.write_detail_into(&mut snap_str);
            acc += snap_str.len();
        }
        acc
    });
    assert!(s_sum > 0);
    assert_eq!((a3, b3), (0, 0), "snapshot_store_init allocated {a3}/{b3}");

    // 4. toolchain (digest + binary-search lookup)
    let (mut disk, pin, _) = build_valid_toolchain_disk(false);
    let catalog = run_sync(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let hex = "0123456789abcdef".repeat(4);
    let target_json = format!("{TARGET}.json");
    let (tc_sum, a4, b4) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..5_000 {
            let id = digest(&hex).unwrap();
            let entry = catalog.find(&target_json).unwrap();
            acc += usize::from(id[0]) + entry.size;
        }
        acc
    });
    assert!(tc_sum > 0);
    assert_eq!((a4, b4), (0, 0), "toolchain allocated {a4}/{b4}");

    // 5. interactive
    let prog = Program::parse(
        "Match",
        "Go: running = true;\nStop: running = false;",
        "Points",
    )
    .unwrap();
    let st = State {
        ms: 3_661_050,
        count: 42,
        running: true,
    };
    let mut i_buf = String::with_capacity(512);
    let (i_sum, a5, b5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..5_000 {
            st.format_time_into(&mut i_buf);
            acc += i_buf.len();
            prog.write_rust_into(&mut i_buf);
            acc += i_buf.len();
        }
        acc
    });
    assert!(i_sum > 0);
    assert_eq!((a5, b5), (0, 0), "interactive allocated {a5}/{b5}");

    // 6. memory_check
    let round = Round::new(vec![Area {
        start: 0,
        end: 8 << 20,
        guests: false,
    }]);
    let mut bad = BadPages::new(0);
    bad.add(0x2_0000_1000);
    bad.add(0x2_0000_2000);
    let rep = Report::new(&round, true, &bad, 1);
    let mut mc_buf = String::with_capacity(256);
    let (m_sum, a6, b6) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..5_000 {
            rep.write_line_into(&mut mc_buf);
            acc += mc_buf.len();
            rep.write_detail_into(&mut mc_buf);
            acc += mc_buf.len();
            rep.write_json_into(&mut mc_buf);
            acc += mc_buf.len();
        }
        acc
    });
    assert!(m_sum > 0);
    assert_eq!((a6, b6), (0, 0), "memory_check allocated {a6}/{b6}");

    // 7. old_memory
    let kept_items = vec![
        kept("notes", Some("Notes"), true, true),
        kept("safe", Some("Safe"), false, true),
        kept("x", None, true, false),
    ];
    let mut q = Question {
        programs: kept_items,
        starts: Vec::new(),
        is_second: false,
    };
    let mut om = OldMemory::new();
    om.start_waits(Start {
        name: String::from("other"),
        program: String::from("container/other"),
    });
    let mut om_buf = String::with_capacity(256);
    let (o_sum, a7, b7) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..5_000 {
            write_names_into(q.programs.iter(), &mut om_buf);
            acc += om_buf.len();
            q.write_title_into(&mut om_buf);
            acc += om_buf.len();
            q.write_text_into(&mut om_buf);
            acc += om_buf.len();
            assert!(!om.join(&mut q));
        }
        acc
    });
    assert!(o_sum > 0);
    assert_eq!((a7, b7), (0, 0), "old_memory allocated {a7}/{b7}");
}

#[test]
fn adversarial_malformed_inputs_across_all_seven_modules_never_panic() {
    // 1. Malformed backdrop specs (150 probes)
    let grant = BackdropGrant::standard(BackdropClientId(1));
    for i in 0..150u64 {
        let spec = BackdropEffectSpec {
            passes: (0..=(i as usize % (MAX_BACKDROP_PASSES + 2)))
                .map(|j| BackdropPassSpec {
                    shader_digest: if i % 7 == 0 { 0 } else { j as u64 + 1 },
                    sampling_margin_px: (i as u32) % 80,
                    scale_shift: ((i as u8 + j as u8) % (MAX_PASS_SCALE_SHIFT + 3)),
                })
                .collect(),
            uniform_bytes: ((i as usize) * 37) % 512,
            flags: BackdropEffectFlags {
                storage_write: i % 5 == 0,
                atomics: i % 11 == 0,
                queries: i % 13 == 0,
                cpu_readback: i % 3 == 0,
            },
            protected_fallback_rgba: Some([0, 0, 0, (i & 0xFF) as u8]),
        };
        let _ = validate_backdrop_effect(&spec, grant);
    }

    // 2. Malformed toolchain digests & corrupted manifest bytes (150 probes)
    for len in 0..80 {
        let s = "g".repeat(len);
        assert!(digest(&s).is_err());
    }
    let (mut disk, pin, _) = build_valid_toolchain_disk(false);
    for idx in 0..120usize {
        let byte_idx = (idx * 17) % disk.bytes.len();
        disk.bytes[byte_idx] ^= 0x5A;
        let _ = run_sync(Catalog::open(&mut disk, pin));
        disk.bytes[byte_idx] ^= 0x5A;
    }

    // 3. ToolResultStore + Hub limits & unknown tickets
    let mut hub = ToolCompletionHub::new();
    let mut alt_hub = ToolCompletionHub::new();
    for i in 0..MAX_PENDING_EVENTS + 4 {
        let res = hub.try_begin_invocation();
        if i < MAX_PENDING_EVENTS {
            assert!(res.is_ok());
        } else {
            assert_eq!(res, Err(HubError::EventQueueFull));
        }
    }
    let foreign = alt_hub.try_begin_invocation().unwrap();
    assert_eq!(
        hub.commit(foreign, "x", Vec::new()),
        Err(HubError::UnknownInvocation)
    );
    let mut small_store = ToolResultStore::with_limits(2, 16);
    for i in 0..20 {
        let _ = small_store.store("tool", format!("payload-{i}-🚀-tail"));
    }
    assert!(small_store.read_slice_ref(999_999, 0, 10).is_err());

    // 4. snapshot_store_init boundary values
    for free in [0u64, 1, 256 << 20, u64::MAX / 2, u64::MAX] {
        for ram in [0u64, 1 << 30, u64::MAX] {
            let _ = plan_store_size(free, free.max(1 << 30), ram);
            let _ = plan_growth(64 << 20, free, free.max(1 << 30), ram);
        }
        let _ = free_space_reserve(free);
        let _ = validate_existing_store(free % 2 == 0, free % 3 == 0, free);
        let _ = next_chunk_step(free.min(64 << 20), 64 << 20, free & 0xFFFF);
    }

    // 5. interactive malformed clocks, snapshots, and button inputs
    let mut clock = Clock::default();
    let _ = clock.press(0, |_| Err::<State, _>("fail"));
    for word in [0u64, 1 << 63, u64::MAX] {
        assert!(State::decode(word).is_err());
    }
    assert!(
        State::restore(&saved_apps::Snapshot {
            schema: 0,
            bytes: vec![0; 16],
        })
        .is_err()
    );
    for src in ["", "NoColon", ": bad", "A: 1\na: 2", "Bad/Label: 1"] {
        assert!(Program::parse("App", src, "").is_err());
    }

    // 6. memory_check stopped checks + Notices edge cases
    let mut cm = CleanMem;
    assert!(check(&mut cm, 0, MIN_BLOCK, || false).is_none());
    let mut notices = Notices::new(BadPages::new(0));
    assert!(notices.next(false, &[]).is_none());

    // 7. old_memory degenerate answer paths & continuation plan
    let mut om = OldMemory::new();
    let _ = om.answer(Question::about_all(Vec::new()), Answer::Sure, |_| true);
    assert_eq!(
        om.answer(Question::about_all(Vec::new()), Answer::Delete, |_| true),
        Act::Ask(Question {
            programs: Vec::new(),
            starts: Vec::new(),
            is_second: true
        })
    );
    let _ = plan_continuation(128, 120, 32, &mut small_store, "tool", "full", |_| 8);
    let _ = WORKER_IMAGE_LIMIT;
}

#[test]
fn paired_abab_release_micro_bench() {
    let iters = if cfg!(debug_assertions) { 200 } else { 20_000 };
    let prog = Program::parse(
        "Match",
        "Go: running = true;\nStop: running = false;\nReset: running = false; ms = 0; count = 0;",
        "Points",
    )
    .unwrap();
    let mut out = String::with_capacity(512);
    let mut base_ms = [0.0f64; 4];
    let mut opt_ms = [0.0f64; 4];
    let mut sink = 0usize;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(ref_interactive_rust(&prog)).len();
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for _ in 0..iters {
                prog.write_rust_into(&mut out);
                sink ^= black_box(&out).len();
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                prog.write_rust_into(&mut out);
                sink ^= black_box(&out).len();
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(ref_interactive_rust(&prog)).len();
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    black_box(sink);
    base_ms.sort_by(f64::total_cmp);
    opt_ms.sort_by(f64::total_cmp);
    let b_med = (base_ms[1] + base_ms[2]) * 0.5;
    let o_med = (opt_ms[1] + opt_ms[2]) * 0.5;
    println!(
        "BENCH interactive::write_rust_into iters={iters}: base={b_med:.3} ms -> opt={o_med:.3} ms ({:.2}x)",
        b_med / o_med
    );
    let _ = Next::Start(Vec::new());
}
