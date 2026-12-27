use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_pipeline::{
    AudioCaptureMix, CaptureEnvironment, CapturePipeline, CapturePipelineError, CaptureRect,
    CaptureSavePolicy, CaptureSource, EncodedMediaChunk, LedgerRecoveryOutcome, MediaChunkKind,
    RecordingStartConfig, VideoCodec, VisibleSurfaceDescriptor, VrEyeMode, recover_ledger_or_reset,
    run_selftest as run_capture_selftest,
};
use cranos_runtime::card_link::{CardLink, OPEN_BYTES};
use cranos_runtime::cow_snapshot_pool::{
    CowPoolError, CowSnapshotPool, DeterministicNvmeStore, Gfn, PAGE_SIZE_4K,
    SnapshotBaseDescriptor, SnapshotBaseId, SnapshotGuestKind,
};
use cranos_runtime::file_ops::{
    self, Ask, Fault,
    names::{self, append_numbered_into, numbered, numbered_into},
};
use cranos_runtime::gpu_protocol::{FrameHeader, FrameRef, Opcode, WireStatus};
use cranos_runtime::gpu_service::{ClientGrant, HOST_CARD_GEN};
use cranos_runtime::nvenc_bridge::{
    GUEST_NVENC_HDR_BYTES, GUEST_NVENC_MAGIC, GUEST_NVENC_VERSION, GUEST_OP_HELLO, GUEST_OP_INIT,
    MAX_GUEST_REQ_PAYLOAD, NVENC_SEQ_BIT, NvencBridge,
};
use cranos_runtime::resource_quota::{
    HostCapacity, ResourceArbiter, WorkloadClass, WorkloadId, WorkloadSpec,
    run_kernel_selftest as run_quota_selftest,
};
use cranos_runtime::warm_handoff::{
    CopyDirection, CopyOp, ElfKind, WarmHandoffPlan, ZeroOp, format_sha256_hex,
    simulate_relocation, write_sha256_hex_into,
};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};
use cranos_runtime::wifi::storage::{
    WIFI_BACKUP_PATH, WIFI_STORE_PATH, WifiStoreIo, append_backup_file_name_into, backup_file_name,
    backup_file_name_into, persist_profiles_to, restore_profiles_from, stage_forget, stage_upsert,
};
use cranos_runtime::worker::{
    Workspace, decode_spawn_request, decode_spawn_request_ref, encode_spawn_request,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (out, stats)
}

#[inline]
fn fnv1a_step(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc
}

fn sample_workspace() -> Workspace {
    let mut ws = Workspace::new(64, 4 * 1024 * 1024);
    ws.insert("src/main.rs", vec![b'a'; 1024]).unwrap();
    ws.insert("src/lib.rs", vec![b'b'; 2048]).unwrap();
    ws.insert("macros/derive.so", vec![b'm'; 4096]).unwrap();
    ws.insert("lib/libcore.rlib", vec![b'l'; 8192]).unwrap();
    ws.insert("sysroot/libstd.rlib", vec![b's'; 16384]).unwrap();
    ws
}

fn sample_warm_plan() -> WarmHandoffPlan {
    let mut plan = WarmHandoffPlan::empty();
    plan.elf_kind = ElfKind::Pie;
    for (i, byte) in plan.sha256.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(17).wrapping_add(3);
    }
    plan.entry_virt = 0xFFFF_8000_0020_1000;
    plan.dest_phys_base = 0x0020_0000;
    plan.dest_phys_end = 0x0068_0000;
    plan.image_size = 0x0048_0000;
    plan.copy_ops.push(CopyOp {
        segment_index: 0,
        src_phys: 0x0100_0000,
        dst_phys: 0x0020_0000,
        len: 0x0040_0000,
        direction: CopyDirection::Forward,
    });
    plan.zero_ops.push(ZeroOp {
        segment_index: 0,
        dst_phys: 0x0060_0000,
        len: 0x0008_0000,
    });
    plan
}

fn sample_quota_arbiter() -> ResourceArbiter {
    let cap = HostCapacity::from_hardware(16_384, 8);
    let mut arb = ResourceArbiter::new(cap);
    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .unwrap();
    arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "audio",
        WorkloadClass::CoreService,
        &cap,
    ))
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(10),
            "linux-browser",
            WorkloadClass::FocusedForeground,
            &cap,
        )
        .with_resident_mib(3_200),
    )
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(WorkloadId(11), "llm-qwen4", WorkloadClass::LlmModel, &cap)
            .with_resident_mib(4_800),
    )
    .unwrap();
    arb
}

struct MemWifiIo {
    files: BTreeMap<String, Vec<u8>>,
    fail_backup_write: bool,
}

impl MemWifiIo {
    fn new() -> Self {
        Self {
            files: BTreeMap::new(),
            fail_backup_write: false,
        }
    }
}

impl WifiStoreIo for MemWifiIo {
    fn read_complete(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        let Some(data) = self.files.get(path) else {
            return Err(String::new());
        };
        if data.len() > max_bytes {
            return Err(String::from("too large"));
        }
        Ok(data.clone())
    }

    fn write_safe(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        if self.fail_backup_write && path == WIFI_BACKUP_PATH {
            return Err(String::from("simulated EIO"));
        }
        self.files.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn build_guest_nvenc_hdr(
    magic: u32,
    version: u16,
    opcode: u16,
    flags: u32,
    payload_len: u32,
    seq: u64,
) -> [u8; GUEST_NVENC_HDR_BYTES] {
    let mut hdr = [0u8; GUEST_NVENC_HDR_BYTES];
    hdr[0..4].copy_from_slice(&magic.to_le_bytes());
    hdr[4..6].copy_from_slice(&version.to_le_bytes());
    hdr[6..8].copy_from_slice(&opcode.to_le_bytes());
    hdr[8..12].copy_from_slice(&flags.to_le_bytes());
    hdr[12..16].copy_from_slice(&payload_len.to_le_bytes());
    hdr[16..24].copy_from_slice(&seq.to_le_bytes());
    hdr
}

#[test]
fn positive_allocation_canary_hardened() {
    let (_, canary) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        drop(bx);
    });
    assert_eq!(canary, (1, 0, 64));
}

#[test]
fn parity_file_ops_and_names() {
    assert_eq!(
        names::check(".", false).unwrap_err(),
        ". is no name for a file"
    );
    assert_eq!(
        names::check("..", false).unwrap_err(),
        ".. is no name for a file"
    );
    assert_eq!(
        names::check("bad/file", false).unwrap_err(),
        "A name on this disk cannot have /"
    );
    assert_eq!(
        names::check("bad:file", true).unwrap_err(),
        "A name on this disk cannot have :"
    );
    assert_eq!(
        names::check("COM1.txt", true).unwrap_err(),
        "Windows keeps the name COM1.txt for itself"
    );
    assert_eq!(
        names::check("aux", true).unwrap_err(),
        "Windows keeps the name aux for itself"
    );

    let cases = [
        ("report.pdf", 0u32, "report.pdf"),
        ("report.pdf", 1, "report.pdf"),
        ("report.pdf", 2, "report 2.pdf"),
        ("untitled folder", 9999, "untitled folder 9999"),
        (".hidden", 3, ".hidden 3"),
        ("a.b c", 4, "a.b c 4"),
    ];
    let mut buf = String::with_capacity(300);
    for (name, num, expected) in cases {
        assert_eq!(numbered(name, num), expected);
        buf.clear();
        buf.push_str("DIRTY_PREFIX:");
        numbered_into(name, num, &mut buf);
        assert_eq!(buf, expected);

        buf.clear();
        buf.push_str("KEEP:");
        append_numbered_into(name, num, &mut buf);
        assert_eq!(buf, format!("KEEP:{expected}"));
    }

    let long_utf8 = format!("{}.tar", "é".repeat(140));
    let n_long = numbered(&long_utf8, 42);
    assert!(n_long.len() <= 255);
    assert!(n_long.ends_with(" 42.tar"));
    numbered_into(&long_utf8, 42, &mut buf);
    assert_eq!(buf, n_long);

    // file_ops::cause & Fault formatting parity (including unknown negative/positive/i16::MIN)
    for status in [-2i16, -17, -28, -99, 0, 5, i16::MIN] {
        let mut via_fmt = String::new();
        file_ops::write_cause(&mut via_fmt, status).unwrap();
        let expected = if status == -99 {
            String::from("the disk reports error 99")
        } else if status == 0 {
            String::from("the disk reports error 0")
        } else if status == 5 {
            String::from("the disk reports error -5")
        } else if status == i16::MIN {
            String::from("the disk reports error 32768")
        } else {
            via_fmt.clone()
        };
        assert_eq!(via_fmt, expected);
        assert_eq!(file_ops::cause(status), expected);

        buf.clear();
        buf.push_str("DIRTY");
        file_ops::write_cause_into(status, &mut buf);
        assert_eq!(buf, expected);

        buf.clear();
        buf.push_str("PFX|");
        file_ops::append_cause_into(status, &mut buf);
        assert_eq!(buf, format!("PFX|{expected}"));

        let fault = Fault::Status(status);
        let mut f_fmt = String::new();
        fault.write_text("demo.txt", &mut f_fmt).unwrap();
        buf.clear();
        buf.push_str("DIRTY");
        fault.text_into("demo.txt", &mut buf);
        assert_eq!(buf, f_fmt);
        buf.clear();
        buf.push_str("PRE:");
        fault.append_text_into("demo.txt", &mut buf);
        assert_eq!(buf, format!("PRE:{f_fmt}"));
    }

    // Ask::change error parity
    let err_one = Ask {
        op: String::from("new_folder"),
        paths: vec![],
        ..Ask::default()
    }
    .change(String::from("2026-12-27T00:00:00"))
    .unwrap_err();
    assert_eq!(err_one, "new_folder needs one path");

    let err_seen = Ask {
        op: String::from("trash"),
        paths: vec![],
        ..Ask::default()
    }
    .change(String::from("2026-12-27T00:00:00"))
    .unwrap_err();
    assert_eq!(err_seen, "trash needs a path");

    let err_to = Ask {
        op: String::from("copy"),
        paths: vec![String::from("/vol0/a.txt")],
        to: None,
        ..Ask::default()
    }
    .change(String::from("2026-12-27T00:00:00"))
    .unwrap_err();
    assert_eq!(err_to, "copy needs the folder \"to\"");

    let err_clash = Ask {
        op: String::from("move"),
        paths: vec![String::from("/vol0/a.txt")],
        to: Some(String::from("/vol0/dest")),
        clash: Some(String::from("explode")),
        ..Ask::default()
    }
    .change(String::from("2026-12-27T00:00:00"))
    .unwrap_err();
    assert_eq!(err_clash, "CranOS does not know the answer explode");

    let err_unknown = Ask {
        op: String::from("teleport"),
        paths: vec![String::from("/vol0/a.txt")],
        ..Ask::default()
    }
    .change(String::from("2026-12-27T00:00:00"))
    .unwrap_err();
    assert_eq!(err_unknown, "CranOS does not know the change teleport");
}

#[test]
fn parity_worker_nvenc_card_wifi_quota_capture_handoff_cow() {
    // 1. worker: usage JSON clearing vs prefix-preserving + rename overwrite + spawn decode
    let mut ws = sample_workspace();
    let u = ws.usage();
    let expected_usage = format!(
        "{{\"total_files\":{},\"total_bytes\":{},\"source_files\":{},\"source_bytes\":{},\"macro_worker_files\":{},\"macro_worker_bytes\":{},\"archive_files\":{},\"archive_bytes\":{},\"sysroot_files\":{},\"sysroot_bytes\":{}}}",
        u.total_files,
        u.total_bytes,
        u.source_files,
        u.source_bytes,
        u.macro_worker_files,
        u.macro_worker_bytes,
        u.archive_files,
        u.archive_bytes,
        u.sysroot_files,
        u.sysroot_bytes
    );
    let mut out = String::from("DIRTY_JSON");
    ws.write_usage_json_into(&mut out);
    assert_eq!(out, expected_usage);
    out.clear();
    out.push_str("{\"usage\":");
    ws.append_usage_json_into(&mut out);
    out.push('}');
    assert_eq!(out, format!("{{\"usage\":{expected_usage}}}"));

    ws.rename("src/main.rs", "src/lib.rs").unwrap();
    assert_eq!(ws.get("src/lib.rs").unwrap().len(), 1024);
    assert!(ws.get("src/main.rs").is_none());

    let wire = encode_spawn_request("bin/rustc", &["--edition", "2024"], &[("A", "1")]);
    let rref = decode_spawn_request_ref(&wire).unwrap();
    let owned = decode_spawn_request(&wire).unwrap();
    assert_eq!(rref.to_owned(), owned);

    // 2. nvenc_bridge: all 4 replaced format! error strings
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 7,
    };
    let mut bridge = NvencBridge::new(true);
    bridge.register_client(grant).unwrap();
    let bad_hdr = build_guest_nvenc_hdr(0xDEAD_BEEF, 9, GUEST_OP_HELLO, 0, 0, 1);
    let err_hdr = bridge
        .push_guest_rx(grant, &bad_hdr, |_, _| None)
        .unwrap_err();
    assert_eq!(err_hdr, "invalid guest NVENC header magic=0xdeadbeef ver=9");

    let mut bridge2 = NvencBridge::new(true);
    bridge2.register_client(grant).unwrap();
    let bad_flags = build_guest_nvenc_hdr(
        GUEST_NVENC_MAGIC,
        GUEST_NVENC_VERSION,
        GUEST_OP_HELLO,
        0x12,
        (MAX_GUEST_REQ_PAYLOAD + 7) as u32,
        2,
    );
    let err_flags = bridge2
        .push_guest_rx(grant, &bad_flags, |_, _| None)
        .unwrap_err();
    assert_eq!(
        err_flags,
        format!(
            "invalid guest NVENC flags=0x12 payload_len={}",
            MAX_GUEST_REQ_PAYLOAD + 7
        )
    );

    let non_nvenc_frame = FrameRef {
        header: FrameHeader {
            opcode: Opcode::Hello,
            status_or_flags: 0,
            payload_len: 0,
            client_generation: grant.client_generation as u32,
            seq: 0x42,
        },
        payload: &[],
    };
    let err_non_nvenc = bridge2
        .handle_service_frame_ref(non_nvenc_frame, |_, _| None)
        .unwrap_err();
    assert_eq!(
        err_non_nvenc,
        "non-NVENC service frame Hello seq=0x42 routed to NvencBridge"
    );

    let mut bridge3 = NvencBridge::new(true);
    bridge3.register_client(grant).unwrap();
    let init_hdr = build_guest_nvenc_hdr(
        GUEST_NVENC_MAGIC,
        GUEST_NVENC_VERSION,
        GUEST_OP_INIT,
        0,
        32,
        5,
    );
    let mut init_msg = Vec::with_capacity(GUEST_NVENC_HDR_BYTES + 32);
    init_msg.extend_from_slice(&init_hdr);
    for word in [1920u32, 1080, 90, 1, 20_000_000, 24_000_000, 1, 1] {
        init_msg.extend_from_slice(&word.to_le_bytes());
    }
    bridge3
        .push_guest_rx(grant, &init_msg, |_, _| None)
        .unwrap();
    let tx_frame = bridge3.pop_service_tx_frame().unwrap();
    assert_eq!(tx_frame.header.opcode, Opcode::NvencInit);
    let wrong_reply = FrameRef {
        header: FrameHeader {
            opcode: Opcode::NvencShutdown,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: 0,
            client_generation: tx_frame.header.client_generation,
            seq: NVENC_SEQ_BIT | 0x99,
        },
        payload: &[],
    };
    let err_mismatch = bridge3
        .handle_service_frame_ref(wrong_reply, |_, _| None)
        .unwrap_err();
    assert_eq!(
        err_mismatch,
        format!(
            "NVENC service reply mismatch: got {:?} seq={:#x}, expected {:?} seq={:#x}",
            Opcode::NvencShutdown,
            NVENC_SEQ_BIT | 0x99,
            tx_frame.header.opcode,
            tx_frame.header.seq
        )
    );
    let drained = bridge3.drain_guest_tx(grant, 4096);
    assert_eq!(drained.len(), GUEST_NVENC_HDR_BYTES);
    assert!(bridge3.drain_guest_tx(grant, 4096).is_empty());

    // 3. card_link: all 4 replaced format! error strings
    let mut link = CardLink::new();
    let unsolicited = FrameRef {
        header: FrameHeader {
            opcode: Opcode::CardTake,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: 0,
            client_generation: HOST_CARD_GEN,
            seq: 1,
        },
        payload: &[],
    };
    let err_unsol = link.handle_ref(unsolicited, |_| Ok(())).unwrap_err();
    assert_eq!(
        err_unsol,
        "the card worker answers CardTake without a request"
    );

    let mut link2 = CardLink::new();
    link2.open().unwrap();
    let open_req = link2.message().unwrap();
    let err_status_frame = FrameRef {
        header: FrameHeader {
            opcode: Opcode::CardOpen,
            status_or_flags: WireStatus::Invalid as u32,
            payload_len: 4,
            client_generation: HOST_CARD_GEN,
            seq: open_req.header.seq,
        },
        payload: &[1, 2, 3, 4],
    };
    let err_status = link2.handle_ref(err_status_frame, |_| Ok(())).unwrap_err();
    assert_eq!(err_status, "the card worker answers CardOpen with Invalid");

    let mut link3 = CardLink::new();
    link3.open().unwrap();
    let open_req3 = link3.message().unwrap();
    let bad_tokens: [u32; 2] = [0x0, 0x1a];
    let bad_flags: u64 = 0x7;
    let mut bad_open_payload = [0u8; 24];
    let tok_word = u64::from(bad_tokens[0]) | (u64::from(bad_tokens[1]) << 32);
    bad_open_payload[0..8].copy_from_slice(&tok_word.to_le_bytes());
    bad_open_payload[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
    bad_open_payload[16..24].copy_from_slice(&bad_flags.to_le_bytes());
    let bad_tok_frame = FrameRef {
        header: FrameHeader {
            opcode: Opcode::CardOpen,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: 24,
            client_generation: HOST_CARD_GEN,
            seq: open_req3.header.seq,
        },
        payload: &bad_open_payload,
    };
    let err_toks = link3.handle_ref(bad_tok_frame, |_| Ok(())).unwrap_err();
    assert_eq!(
        err_toks,
        format!("the queues have the tokens {bad_tokens:x?} and the flags {bad_flags:#x}")
    );

    let mut link4 = CardLink::new();
    link4.open().unwrap();
    let open_req4 = link4.message().unwrap();
    let valid_toks: [u32; 2] = [0x0001_0001, 0x0001_0002];
    let mut bad_addr_payload = [0u8; 24];
    let tok_word4 = u64::from(valid_toks[0]) | (u64::from(valid_toks[1]) << 32);
    bad_addr_payload[0..8].copy_from_slice(&tok_word4.to_le_bytes());
    bad_addr_payload[8..16].copy_from_slice(&0x123u64.to_le_bytes());
    bad_addr_payload[16..24].copy_from_slice(&0u64.to_le_bytes());
    let bad_addr_frame = FrameRef {
        header: FrameHeader {
            opcode: Opcode::CardOpen,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: 24,
            client_generation: HOST_CARD_GEN,
            seq: open_req4.header.seq,
        },
        payload: &bad_addr_payload,
    };
    let err_addr = link4.handle_ref(bad_addr_frame, |_| Ok(())).unwrap_err();
    assert_eq!(
        err_addr,
        format!("the card cannot have {OPEN_BYTES:#x} bytes at 0x123")
    );

    // 4. wifi::storage: backup naming, backup restore note, corrupt note, stage_forget errors
    assert_eq!(backup_file_name("wifi.key"), "WIFI.BAK");
    out.clear();
    out.push_str("DIRTY");
    backup_file_name_into("lock_try.dat", &mut out);
    assert_eq!(out, "LOCK_TRY.BAK");
    out.clear();
    out.push_str("/esp/");
    append_backup_file_name_into("wifi.key", &mut out);
    assert_eq!(out, "/esp/WIFI.BAK");

    let mut wifi_io = MemWifiIo::new();
    let mut wifi_store = WifiProfileStore::new();
    stage_upsert(
        &mut wifi_store,
        &mut wifi_io,
        WifiProfile::open("CranNet", true).unwrap(),
    )
    .unwrap();
    persist_profiles_to(&mut wifi_io, &wifi_store, true).unwrap();
    // Corrupt primary -> restore from backup emits exact note
    wifi_io
        .files
        .insert(String::from(WIFI_STORE_PATH), b"GARBAGE".to_vec());
    let (restored, note) = restore_profiles_from(&wifi_io);
    assert_eq!(restored.profiles().len(), 1);
    assert_eq!(
        note.as_deref(),
        Some("restored 1 profile(s) from canonical backup /esp/EFI/cranos/WIFI.BAK")
    );
    // Corrupt both -> returns primary error note
    wifi_io
        .files
        .insert(String::from(WIFI_BACKUP_PATH), b"BAD".to_vec());
    let (empty, err_note) = restore_profiles_from(&wifi_io);
    assert!(empty.profiles().is_empty());
    assert!(
        err_note
            .as_deref()
            .unwrap()
            .starts_with("primary store corrupt (")
    );

    // stage_forget partial backup scrub failure + retry failure
    let mut wifi_io2 = MemWifiIo::new();
    let mut wifi_store2 = WifiProfileStore::new();
    stage_upsert(
        &mut wifi_store2,
        &mut wifi_io2,
        WifiProfile::open("Lab5G", true).unwrap(),
    )
    .unwrap();
    persist_profiles_to(&mut wifi_io2, &wifi_store2, true).unwrap();
    wifi_io2.fail_backup_write = true;
    let err_forget1 = stage_forget(&mut wifi_store2, &mut wifi_io2, "Lab5G").unwrap_err();
    assert_eq!(
        err_forget1,
        "removed profile from primary store, but backup scrub (/esp/EFI/cranos/WIFI.BAK) failed: simulated EIO"
    );
    let err_forget2 = stage_forget(&mut wifi_store2, &mut wifi_io2, "Lab5G").unwrap_err();
    assert_eq!(
        err_forget2,
        "profile already absent from primary, but backup scrub (/esp/EFI/cranos/WIFI.BAK) failed: simulated EIO"
    );

    // 5. resource_quota: append_json_into vs write_json_into vs to_json + selftest
    let mut arb = sample_quota_arbiter();
    let rep = arb.rebalance_in_place();
    let expected_quota = rep.to_json();
    out.clear();
    out.push_str("DIRTY");
    rep.write_json_into(&mut out);
    assert_eq!(out, expected_quota);
    out.clear();
    out.push_str("{\"quota\":");
    rep.append_json_into(&mut out);
    assert_eq!(out, format!("{{\"quota\":{expected_quota}"));
    let q_summary = run_quota_selftest().unwrap();
    assert_eq!(q_summary.hosts_verified, 3);
    assert_eq!(q_summary.leaked_ram_mib, 0);

    // 6. capture_pipeline: CaptureSource append vs write + all 15 CapturePipelineError Display parity
    let sources = [
        CaptureSource::VrEyeView {
            eye: VrEyeMode::LeftEye,
            include_spatial_panels: true,
        },
        CaptureSource::DesktopDisplay {
            display_id: 2,
            crop: None,
        },
        CaptureSource::DesktopDisplay {
            display_id: 3,
            crop: Some(CaptureRect {
                x: 0,
                y: 0,
                width: 320,
                height: 240,
            }),
        },
        CaptureSource::SingleSurface { surface_id: 777 },
    ];
    for src in sources {
        let s = src.summary();
        out.clear();
        out.push_str("DIRTY");
        src.write_summary_into(&mut out);
        assert_eq!(out, s);
        out.clear();
        out.push_str("SRC=");
        src.append_summary_into(&mut out);
        assert_eq!(out, format!("SRC={s}"));
    }

    let all_capture_errs = [
        CapturePipelineError::InvalidSavePolicy("bad root"),
        CapturePipelineError::InvalidCaptureGeometry("odd dim"),
        CapturePipelineError::VrEyeViewUnavailable,
        CapturePipelineError::UnknownDisplay(4),
        CapturePipelineError::UnknownSurface(999),
        CapturePipelineError::UnredactedProtectedFrame {
            required_regions: 3,
        },
        CapturePipelineError::InvalidPixelBuffer,
        CapturePipelineError::InvalidPayload("empty"),
        CapturePipelineError::InvalidTimestamp,
        CapturePipelineError::InsufficientDiskSpace {
            available: 128,
            required: 4096,
        },
        CapturePipelineError::RecordingAlreadyActive,
        CapturePipelineError::NoMatchingRecording,
        CapturePipelineError::InvalidAudioTrack {
            track: 2,
            max_tracks: 1,
        },
        CapturePipelineError::NonMonotonicTimestamp,
        CapturePipelineError::CorruptLedger("bad magic"),
    ];
    for err in all_capture_errs {
        let expected_disp = format!("{err}");
        out.clear();
        out.push_str("DIRTY");
        err.write_display_into(&mut out);
        assert_eq!(out, expected_disp);
        out.clear();
        out.push_str("ERR:");
        err.append_display_into(&mut out);
        assert_eq!(out, format!("ERR:{expected_disp}"));
    }
    match recover_ledger_or_reset("BAD_MAGIC", None) {
        LedgerRecoveryOutcome::CorruptResetEmpty { reason } => {
            assert_eq!(reason, "corrupt capture ledger: bad CRNCAP01 magic");
        }
        other => panic!("unexpected recovery outcome: {other:?}"),
    }
    let cap_summary = run_capture_selftest().unwrap();
    assert_eq!(cap_summary.vr_eye_captures, 2);

    // 7. warm_handoff: status JSON clearing vs prefix-preserving + simulate_relocation errors
    let plan = sample_warm_plan();
    let expected_plan_json = format!(
        "{{\"elf_kind\":\"{}\",\"sha256\":\"{}\",\"entry_virt\":{},\"dest_phys_base\":{},\"dest_phys_end\":{},\"image_size\":{},\"segments\":{},\"copy_ops\":{},\"zero_ops\":{},\"copy_bytes\":{},\"bss_bytes\":{}}}",
        plan.elf_kind.as_str(),
        format_sha256_hex(&plan.sha256),
        plan.entry_virt,
        plan.dest_phys_base,
        plan.dest_phys_end,
        plan.image_size,
        plan.segments.len(),
        plan.copy_ops.len(),
        plan.zero_ops.len(),
        plan.total_copy_bytes(),
        plan.total_bss_bytes()
    );
    out.clear();
    out.push_str("DIRTY");
    plan.write_status_json_into(&mut out);
    assert_eq!(out, expected_plan_json);
    out.clear();
    out.push_str("{\"handoff\":");
    plan.append_status_json_into(&mut out);
    out.push('}');
    assert_eq!(out, format!("{{\"handoff\":{expected_plan_json}}}"));

    out.clear();
    out.push_str("sha=");
    write_sha256_hex_into(&plan.sha256, &mut out);
    assert_eq!(out, format!("sha={}", format_sha256_hex(&plan.sha256)));

    let mut bad_ovf_plan = WarmHandoffPlan::empty();
    bad_ovf_plan.copy_ops.push(CopyOp {
        segment_index: 0,
        src_phys: u64::MAX - 4,
        dst_phys: 0x1000,
        len: 16,
        direction: CopyDirection::Forward,
    });
    let mut sim_ram = [0u8; 4096];
    let err_ovf = simulate_relocation(&mut sim_ram, 0x1000, &bad_ovf_plan).unwrap_err();
    assert_eq!(
        err_ovf,
        format!("simulated range {:#x}+{:#x} overflow", u64::MAX - 4, 16u64)
    );
    let mut bad_oob_plan = WarmHandoffPlan::empty();
    bad_oob_plan.zero_ops.push(ZeroOp {
        segment_index: 0,
        dst_phys: 0x5000,
        len: 0x100,
    });
    let err_oob = simulate_relocation(&mut sim_ram, 0x1000, &bad_oob_plan).unwrap_err();
    assert_eq!(
        err_oob,
        "simulated range 0x5000..0x5100 outside RAM 0x1000..0x2000"
    );

    // 8. cow_snapshot_pool: backing error parity + conservation check
    let mut pool = CowSnapshotPool::new(32).unwrap();
    let desc = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(9),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 1024,
        backing_nvme_blocks: 1024,
        hot_working_set: vec![Gfn(0), Gfn(1)],
        digest_sha256: [0x3Cu8; 32],
    };
    pool.register_base(desc).unwrap();
    let fork = pool.fork_from_base(SnapshotBaseId(9)).unwrap();
    let mut store = DeterministicNvmeStore::new();
    store.set_fail_on(Some((SnapshotBaseId(9), Gfn(7))));
    let err_nvme = pool.resolve_read(fork, Gfn(7), &store).unwrap_err();
    assert_eq!(
        err_nvme,
        CowPoolError::BackingStoreError(String::from("simulated NVMe read error on base=9 gfn=7"))
    );
    store.set_fail_on(None);
    let mut page_buf = [0u8; PAGE_SIZE_4K];
    pool.read_page_into(fork, Gfn(7), &store, &mut page_buf)
        .unwrap();
    pool.verify_conservation().unwrap();
}

#[test]
fn adversarial_probes_over_600_fail_closed() {
    let mut probes = 0usize;

    // 1. file_ops::names: 120 malformed / edge-case filenames
    for i in 0..120u32 {
        let candidate = match i % 6 {
            0 => String::from("."),
            1 => String::from(".."),
            2 => format!("bad/{i}"),
            3 => format!("COM{}", (i % 9) + 1),
            4 => format!("trail.{i}."),
            _ => format!("\x01ctrl{i}"),
        };
        assert!(names::check(&candidate, true).is_err());
        let mut num_buf = String::with_capacity(260);
        numbered_into(&candidate, i.saturating_add(2), &mut num_buf);
        assert!(num_buf.len() <= 255);
        probes += 1;
    }

    // 2. file_ops::Ask::change & cause: 100 invalid requests & status codes
    let mut scratch = String::with_capacity(128);
    for i in 0..100i16 {
        let status = i.wrapping_mul(-13).wrapping_sub(200);
        file_ops::write_cause_into(status, &mut scratch);
        assert!(!scratch.is_empty());
        let ask = Ask {
            op: format!("bogus_op_{i}"),
            paths: vec![String::from("/vol0/file")],
            ..Ask::default()
        };
        assert!(ask.change(String::from("2026-12-27T00:00:00")).is_err());
        probes += 1;
    }

    // 3. nvenc_bridge: 100 malformed guest headers & non-NVENC service frames
    for i in 0..100u32 {
        let grant = ClientGrant {
            service_generation: 1,
            client_generation: 100 + u64::from(i),
        };
        let mut br = NvencBridge::new(true);
        br.register_client(grant).unwrap();
        let bad = if i % 2 == 0 {
            build_guest_nvenc_hdr(0xBAD0_0000 ^ i, (i as u16) + 2, GUEST_OP_HELLO, 0, 0, 1)
        } else {
            build_guest_nvenc_hdr(
                GUEST_NVENC_MAGIC,
                GUEST_NVENC_VERSION,
                GUEST_OP_HELLO,
                1 | i,
                (MAX_GUEST_REQ_PAYLOAD as u32) + 1 + i,
                2,
            )
        };
        assert!(br.push_guest_rx(grant, &bad, |_, _| None).is_err());
        probes += 1;
    }

    // 4. card_link: 100 unsolicited / invalid token / bad address answers
    for i in 0..100u64 {
        let mut link = CardLink::new();
        if i % 2 == 0 {
            let f = FrameRef {
                header: FrameHeader {
                    opcode: Opcode::CardGive,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: 0,
                    client_generation: HOST_CARD_GEN,
                    seq: i + 1,
                },
                payload: &[],
            };
            assert!(link.handle_ref(f, |_| Ok(())).is_err());
        } else {
            link.open().unwrap();
            let req = link.message().unwrap();
            let mut payload = [0u8; 24];
            let t = u64::from(0x0001_0001u32) | (u64::from(0x0001_0001u32) << 32);
            payload[0..8].copy_from_slice(&t.to_le_bytes());
            payload[8..16].copy_from_slice(&((i << 12) | 7).to_le_bytes());
            payload[16..24].copy_from_slice(&(i + 2).to_le_bytes());
            let f = FrameRef {
                header: FrameHeader {
                    opcode: Opcode::CardOpen,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: 24,
                    client_generation: HOST_CARD_GEN,
                    seq: req.header.seq,
                },
                payload: &payload,
            };
            assert!(link.handle_ref(f, |_| Ok(())).is_err());
        }
        probes += 1;
    }

    // 5. warm_handoff::simulate_relocation: 100 OOB / overflow relocation probes
    let mut ram = [0u8; 1024];
    for i in 0..100u64 {
        let mut plan = WarmHandoffPlan::empty();
        if i % 2 == 0 {
            plan.copy_ops.push(CopyOp {
                segment_index: 0,
                src_phys: u64::MAX - (i % 16),
                dst_phys: 0x2000,
                len: 64,
                direction: CopyDirection::Forward,
            });
        } else {
            plan.zero_ops.push(ZeroOp {
                segment_index: 0,
                dst_phys: 0x3000 + i * 16,
                len: 32,
            });
        }
        assert!(simulate_relocation(&mut ram, 0x2000, &plan).is_err());
        probes += 1;
    }

    // 6. capture_pipeline & wifi::storage & cow_snapshot_pool: 120 adversarial probes
    let mut wifi_io = MemWifiIo::new();
    let mut wifi_store = WifiProfileStore::new();
    let mut pool = CowSnapshotPool::new(16).unwrap();
    pool.register_base(SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 64,
        backing_nvme_blocks: 64,
        hot_working_set: vec![Gfn(0)],
        digest_sha256: [0x55u8; 32],
    })
    .unwrap();
    let fork = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
    let mut nvme = DeterministicNvmeStore::new();
    for i in 0..120u64 {
        let bad_ledger = format!("CRNCAP01\ncrc32={i:08x}\nNEXT_ID 0\n");
        assert!(matches!(
            recover_ledger_or_reset(&bad_ledger, None),
            LedgerRecoveryOutcome::CorruptResetEmpty { .. }
        ));
        assert!(!stage_forget(&mut wifi_store, &mut wifi_io, "AbsentNet").unwrap());
        nvme.set_fail_on(Some((SnapshotBaseId(1), Gfn(i % 64))));
        assert!(pool.resolve_read(fork, Gfn(i % 64), &nvme).is_err());
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, got {probes}");
}

#[test]
fn zero_alloc_steady_state_canaries_10k_ops() {
    // 1. file_ops::names::numbered_into + file_ops::write_cause_into + Fault::text_into
    let mut name_buf = String::with_capacity(256);
    let mut cause_buf = String::with_capacity(128);
    let fault = Fault::Status(-123);
    let (_, a_names) = measure_allocs(|| {
        for i in 0..2_500u32 {
            numbered_into("annual-report.pdf", (i % 9998) + 2, &mut name_buf);
            file_ops::write_cause_into(-((i % 200) as i16 + 50), &mut cause_buf);
            fault.text_into("annual-report.pdf", &mut cause_buf);
            black_box(&name_buf);
            black_box(&cause_buf);
        }
    });
    assert_eq!(a_names, (0, 0, 0), "file_ops/names hot path allocated");

    // 2. worker::Workspace::write_usage_json_into + overwrite rename
    let mut ws = sample_workspace();
    ws.insert("tmp/a.o", vec![1u8; 64]).unwrap();
    ws.insert("tmp/b.o", vec![2u8; 64]).unwrap();
    let mut usage_buf = String::with_capacity(512);
    ws.write_usage_json_into(&mut usage_buf);
    let (_, a_worker) = measure_allocs(|| {
        for _ in 0..2_000 {
            ws.write_usage_json_into(&mut usage_buf);
            black_box(&usage_buf);
        }
    });
    assert_eq!(a_worker, (0, 0, 0), "worker usage JSON allocated");

    // 3. wifi::storage::backup_file_name_into + stage_forget absent SSID
    let mut wifi_io = MemWifiIo::new();
    let mut wifi_store = WifiProfileStore::new();
    stage_upsert(
        &mut wifi_store,
        &mut wifi_io,
        WifiProfile::open("OfficeWiFi", true).unwrap(),
    )
    .unwrap();
    let mut bak_buf = String::with_capacity(32);
    let (_, a_wifi) = measure_allocs(|| {
        for _ in 0..2_000 {
            backup_file_name_into("wifi.key", &mut bak_buf);
            let removed = stage_forget(&mut wifi_store, &mut wifi_io, "NotPresent").unwrap();
            assert!(!removed);
            black_box(&bak_buf);
        }
    });
    assert_eq!(a_wifi, (0, 0, 0), "wifi backup/absent-forget allocated");

    // 4. resource_quota::RebalanceReport::write_json_into + append_json_into
    let mut arb = sample_quota_arbiter();
    let rep = arb.rebalance_in_place();
    let mut quota_buf = String::with_capacity(2048);
    rep.write_json_into(&mut quota_buf);
    let (_, a_quota) = measure_allocs(|| {
        for _ in 0..1_500 {
            rep.write_json_into(&mut quota_buf);
            black_box(&quota_buf);
        }
    });
    assert_eq!(a_quota, (0, 0, 0), "resource_quota JSON allocated");

    // 5. capture_pipeline: CaptureSource::write_summary_into + CapturePipelineError::write_display_into
    let src = CaptureSource::DesktopDisplay {
        display_id: 1,
        crop: Some(CaptureRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }),
    };
    let cap_err = CapturePipelineError::InsufficientDiskSpace {
        available: 512,
        required: 8192,
    };
    let mut cap_buf = String::with_capacity(128);
    let (_, a_cap) = measure_allocs(|| {
        for _ in 0..2_000 {
            src.write_summary_into(&mut cap_buf);
            cap_err.write_display_into(&mut cap_buf);
            black_box(&cap_buf);
        }
    });
    assert_eq!(a_cap, (0, 0, 0), "capture_pipeline summary/err allocated");

    // 6. warm_handoff::WarmHandoffPlan::write_status_json_into
    let plan = sample_warm_plan();
    let mut plan_buf = String::with_capacity(512);
    plan.write_status_json_into(&mut plan_buf);
    let (_, a_handoff) = measure_allocs(|| {
        for _ in 0..2_000 {
            plan.write_status_json_into(&mut plan_buf);
            black_box(&plan_buf);
        }
    });
    assert_eq!(a_handoff, (0, 0, 0), "warm_handoff status JSON allocated");

    // 7. cow_snapshot_pool::read_page_into + verify_conservation
    let mut pool = CowSnapshotPool::new(32).unwrap();
    pool.register_base(SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(3),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 128,
        backing_nvme_blocks: 128,
        hot_working_set: vec![Gfn(0), Gfn(1)],
        digest_sha256: [0x77u8; 32],
    })
    .unwrap();
    let fork = pool.fork_from_base(SnapshotBaseId(3)).unwrap();
    let nvme = DeterministicNvmeStore::new();
    let mut page = [0u8; PAGE_SIZE_4K];
    pool.read_page_into(fork, Gfn(0), &nvme, &mut page).unwrap();
    pool.verify_conservation().unwrap();
    let (_, a_cow) = measure_allocs(|| {
        for _ in 0..2_000 {
            pool.read_page_into(fork, Gfn(0), &nvme, &mut page).unwrap();
            pool.verify_conservation().unwrap();
            black_box(&page[0]);
        }
    });
    assert_eq!(a_cow, (0, 0, 0), "cow_snapshot_pool read/verify allocated");

    // 8. capture_pipeline start_recording + push_encoded_chunk_into steady-state chunk path
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy).unwrap();
    let surfs = [VisibleSurfaceDescriptor {
        surface_id: 7,
        bounds: CaptureRect {
            x: 10,
            y: 10,
            width: 100,
            height: 100,
        },
        protected_content: true,
        lock_screen_active: false,
        on_vr_eye: true,
        display_id: Some(0),
    }];
    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &surfs,
    };
    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::LeftEye,
                    include_spatial_panels: true,
                },
                codec: VideoCodec::Hevc,
                fps: 90,
                bitrate_kbps: 20_000,
                audio_mix: AudioCaptureMix::SystemAndVrGame,
                started_ms: 100,
                unix_secs: 1_766_620_800,
            },
            &env,
            512 * 1024 * 1024,
        )
        .unwrap();
    let mut mask_scratch = Vec::with_capacity(8);
    let (_, a_rec) = measure_allocs(|| {
        for i in 0..1_000u64 {
            pipe.push_encoded_chunk_into(
                EncodedMediaChunk {
                    session_id: sid,
                    kind: MediaChunkKind::VideoFrame,
                    timestamp_ms: 110 + i,
                    payload: b"NAL_FRAME",
                    redaction_applied: true,
                },
                512 * 1024 * 1024,
                &surfs,
                &mut mask_scratch,
            )
            .unwrap();
        }
    });
    assert_eq!(a_rec, (0, 0, 0), "capture_pipeline chunk path allocated");
    let _ = pipe.finish_recording(sid, 2_000, b"MOOV").unwrap();
}

#[test]
fn paired_abab_tail_zero_fmt_benchmarks() {
    fn run_abab<A, B>(label: &str, iters: usize, mut base: A, mut opt: B)
    where
        A: FnMut() -> u64,
        B: FnMut() -> u64,
    {
        let _ = base();
        let _ = opt();

        let (h_a1, a_base) = measure_allocs(&mut base);
        let (h_b1, a_opt) = measure_allocs(&mut opt);
        assert_eq!(h_a1, h_b1, "{label}: checksum mismatch");

        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        for r in 0..2 {
            let t0 = Instant::now();
            let ha = black_box(base());
            base_ns[r] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let hb = black_box(opt());
            opt_ns[r] = t1.elapsed().as_nanos();

            assert_eq!(ha, hb, "{label}: ABAB round {r} checksum mismatch");
        }
        let b_best = base_ns[0].min(base_ns[1]).max(1);
        let o_best = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = b_best as f64 / o_best as f64;
        println!(
            "ABAB {label} ({iters} iters): base={}us opt={}us speedup={speedup:.2}x allocs_base={a_base:?} allocs_opt={a_opt:?}",
            b_best / 1000,
            o_best / 1000
        );
    }

    // 1. file_ops::names::numbered (baseline 2x format! vs numbered_into)
    let names_iters = 40_000;
    let mut name_scratch = String::with_capacity(256);
    run_abab(
        "file_ops_names_numbered_into",
        names_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..names_iters as u32 {
                let n = (i % 9998) + 2;
                let (stem, ext) = names::split("quarterly-budget-report.pdf");
                let tail = format!(" {n}{ext}");
                let s = format!(
                    "{}{tail}",
                    names::shorten(stem, 255usize.saturating_sub(tail.len()))
                );
                h = fnv1a_step(h, s.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..names_iters as u32 {
                let n = (i % 9998) + 2;
                numbered_into("quarterly-budget-report.pdf", n, &mut name_scratch);
                h = fnv1a_step(h, name_scratch.as_bytes());
            }
            h
        },
    );

    // 2. worker::Workspace::write_usage_json_into (baseline write! vs zero-fmt)
    let ws = sample_workspace();
    let ws_iters = 25_000;
    let mut ws_base_buf = String::with_capacity(512);
    let mut ws_opt_buf = String::with_capacity(512);
    run_abab(
        "worker_usage_json",
        ws_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..ws_iters {
                let u = ws.usage();
                ws_base_buf.clear();
                let _ = write!(
                    &mut ws_base_buf,
                    "{{\"total_files\":{},\"total_bytes\":{},\"source_files\":{},\"source_bytes\":{},\"macro_worker_files\":{},\"macro_worker_bytes\":{},\"archive_files\":{},\"archive_bytes\":{},\"sysroot_files\":{},\"sysroot_bytes\":{}}}",
                    u.total_files,
                    u.total_bytes,
                    u.source_files,
                    u.source_bytes,
                    u.macro_worker_files,
                    u.macro_worker_bytes,
                    u.archive_files,
                    u.archive_bytes,
                    u.sysroot_files,
                    u.sysroot_bytes,
                );
                h = fnv1a_step(h, ws_base_buf.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..ws_iters {
                ws.write_usage_json_into(&mut ws_opt_buf);
                h = fnv1a_step(h, ws_opt_buf.as_bytes());
            }
            h
        },
    );

    // 3. warm_handoff::WarmHandoffPlan::write_status_json_into (baseline write! vs zero-fmt)
    let plan = sample_warm_plan();
    let handoff_iters = 25_000;
    let mut ho_base_buf = String::with_capacity(512);
    let mut ho_opt_buf = String::with_capacity(512);
    run_abab(
        "warm_handoff_status_json",
        handoff_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..handoff_iters {
                ho_base_buf.clear();
                let _ = write!(
                    &mut ho_base_buf,
                    "{{\"elf_kind\":\"{}\",\"sha256\":\"",
                    plan.elf_kind.as_str(),
                );
                write_sha256_hex_into(&plan.sha256, &mut ho_base_buf);
                let _ = write!(
                    &mut ho_base_buf,
                    "\",\"entry_virt\":{},\"dest_phys_base\":{},\"dest_phys_end\":{},\"image_size\":{},\"segments\":{},\"copy_ops\":{},\"zero_ops\":{},\"copy_bytes\":{},\"bss_bytes\":{}}}",
                    plan.entry_virt,
                    plan.dest_phys_base,
                    plan.dest_phys_end,
                    plan.image_size,
                    plan.segments.len(),
                    plan.copy_ops.len(),
                    plan.zero_ops.len(),
                    plan.total_copy_bytes(),
                    plan.total_bss_bytes(),
                );
                h = fnv1a_step(h, ho_base_buf.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..handoff_iters {
                plan.write_status_json_into(&mut ho_opt_buf);
                h = fnv1a_step(h, ho_opt_buf.as_bytes());
            }
            h
        },
    );

    // 4. capture_pipeline::CapturePipelineError::write_display_into (baseline format! vs zero-fmt)
    let cap_iters = 40_000;
    let cap_err = CapturePipelineError::InsufficientDiskSpace {
        available: 4_194_304,
        required: 67_108_864,
    };
    let mut cap_opt_buf = String::with_capacity(128);
    run_abab(
        "capture_err_display",
        cap_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..cap_iters {
                let s = format!("{cap_err}");
                h = fnv1a_step(h, s.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..cap_iters {
                cap_err.write_display_into(&mut cap_opt_buf);
                h = fnv1a_step(h, cap_opt_buf.as_bytes());
            }
            h
        },
    );

    // 5. file_ops::write_cause_into + Fault::text_into (baseline write! vs zero-fmt)
    let cause_iters = 40_000;
    let mut cause_base_buf = String::with_capacity(128);
    let mut cause_opt_buf = String::with_capacity(128);
    run_abab(
        "file_ops_cause_fault",
        cause_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..cause_iters {
                let st = -((i % 200) as i16 + 200);
                cause_base_buf.clear();
                let _ = write!(
                    &mut cause_base_buf,
                    "file.bin: the disk reports error {}",
                    -st
                );
                h = fnv1a_step(h, cause_base_buf.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in 0..cause_iters {
                let st = -((i % 200) as i16 + 200);
                Fault::Status(st).text_into("file.bin", &mut cause_opt_buf);
                h = fnv1a_step(h, cause_opt_buf.as_bytes());
            }
            h
        },
    );

    // 6. wifi::storage::stage_forget absent-SSID fast path (baseline clone+remove vs find-first)
    let wifi_iters = 20_000;
    let mut wifi_io = MemWifiIo::new();
    let mut wifi_store = WifiProfileStore::new();
    for idx in 0..8 {
        stage_upsert(
            &mut wifi_store,
            &mut wifi_io,
            WifiProfile::open(&format!("CorpNet-{idx}"), true).unwrap(),
        )
        .unwrap();
    }
    let wifi_store_base = wifi_store.clone();
    run_abab(
        "wifi_stage_forget_absent",
        wifi_iters,
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..wifi_iters {
                let mut staged = wifi_store_base.clone();
                let removed = staged.remove("NonExistentSSID");
                h = fnv1a_step(h, &[u8::from(removed)]);
            }
            h
        },
        || {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..wifi_iters {
                let removed =
                    stage_forget(&mut wifi_store, &mut wifi_io, "NonExistentSSID").unwrap();
                h = fnv1a_step(h, &[u8::from(removed)]);
            }
            h
        },
    );
}
