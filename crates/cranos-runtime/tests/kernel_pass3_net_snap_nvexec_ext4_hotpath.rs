#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::desktop_host_openai_hotpath::JsonArena;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    NvexecMmuFaultBufView, disk_header_manifest_len, ext4_inode_needs_ext_cache,
    find_ext4_suffixed_inode, nvexec_dma_bench_word, nvexec_vec_add_operands,
    parse_net_clipboard_req, parse_net_opt_bool_field, parse_net_opt_str_field,
    parse_net_snapshot_app_req, parse_net_storage_vfs_req, parse_net_uefi_launch_app_req,
    parse_net_vulkan_venus_req, parse_net_zygote_kill_req, parse_net_zygote_spawn_req,
    parse_net_zygote_stop_req, parse_net_zygote_warm_req, write_nvexec_mmu_fault_buf_into,
};
use cranos_runtime::storage_fs_hotpath::Ext4DirEntryIter;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, SnapshotChunkDesc, SnapshotManifest, VcpuSnapshot, encode_disk_header,
    encode_manifest,
};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = COUNTING_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if !next.is_null() {
            let _ = COUNTING_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
        }
        next
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let out = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

fn verify_allocator_canary() {
    let (_, allocs, _, bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(bx[0]);
        drop(bx);
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "allocator canary failed: allocs={allocs}, bytes={bytes}"
    );
}

fn build_ext4_dir_block(entries: &[(u32, &[u8])], block_size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; block_size];
    let mut pos = 0usize;
    for (idx, &(ino, name)) in entries.iter().enumerate() {
        let raw_len = 8 + name.len();
        let aligned = (raw_len + 3) & !3;
        let rec_len = if idx + 1 == entries.len() {
            block_size - pos
        } else {
            aligned
        };
        buf[pos..pos + 4].copy_from_slice(&ino.to_le_bytes());
        buf[pos + 4..pos + 6].copy_from_slice(&(rec_len as u16).to_le_bytes());
        buf[pos + 6] = name.len() as u8;
        buf[pos + 7] = 1;
        buf[pos + 8..pos + 8 + name.len()].copy_from_slice(name);
        pos += rec_len;
    }
    buf
}

fn reference_mmu_fault_fmt(view: &NvexecMmuFaultBufView<'_>) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "vf{}(lo={:#x},a={:#x},g={:#x},p={:#x},s={:#x}",
        view.idx, view.lo, view.addr, view.get, view.put, view.sz
    );
    if let Some(raw) = view.entry_raw {
        let rd = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let fva = u64::from(rd(8)) | (u64::from(rd(12)) << 32);
        let inst = u64::from(rd(0)) | (u64::from(rd(4)) << 32);
        let _ = write!(
            out,
            ",fva={fva:#x},inst={inst:#x},w4={:#x},w6={:#x},w7={:#x}",
            rd(16),
            rd(24),
            rd(28)
        );
    }
    out.push(')');
    out
}

#[test]
fn net_json_scanners_full_semantic_parity() {
    verify_allocator_canary();

    let mut scratch = String::new();

    // 1. Optional bool and string extractors.
    assert!(parse_net_opt_bool_field(
        r#"{"as_llm":true}"#,
        "as_llm",
        false
    ));
    assert!(!parse_net_opt_bool_field(
        r#"{"as_llm":"true"}"#,
        "as_llm",
        false
    ));
    assert!(parse_net_opt_bool_field(r#"null"#, "keep", true));
    assert!(parse_net_opt_bool_field(r#"{"broken""#, "keep", true));
    assert!(!parse_net_opt_bool_field(
        r#"{"keep":true,"keep":false}"#,
        "keep",
        true
    ));

    let img = parse_net_opt_str_field(r#"{"image":"firefox"}"#, "image", &mut scratch).unwrap();
    assert_eq!(img.resolve(&scratch), "firefox");
    assert_eq!(scratch.capacity(), 0);

    let esc = parse_net_opt_str_field(
        r#"{"name":"app:foo\/bar\n\uD83D\uDE80"}"#,
        "name",
        &mut scratch,
    )
    .unwrap();
    assert_eq!(esc.resolve(&scratch), "app:foo/bar\n🚀");

    // 2. POST /clipboard.
    let cb = parse_net_clipboard_req(
        r#"{"action":"approve","generation":42,"mode":"auto","extra":[1,{"a":true}]}"#,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(cb.text, None);
    assert_eq!(cb.action.unwrap().resolve(&scratch), "approve");
    assert_eq!(cb.generation, Some(42));
    assert_eq!(cb.mode.unwrap().resolve(&scratch), "auto");

    // Valid non-object JSON yields empty default (matching serde_json::Value::get).
    let cb_null = parse_net_clipboard_req("null", &mut scratch).unwrap();
    assert_eq!(cb_null.action, None);
    assert!(parse_net_clipboard_req("{invalid", &mut scratch).is_err());

    // 3. POST /storage/vfs.
    let vfs = parse_net_storage_vfs_req(
        r#"{"action":"write","path":"/vol0/a.txt","dst":"/vol0/b.txt","text":"hi\nthere"}"#,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(vfs.action.unwrap().resolve(&scratch), "write");
    assert_eq!(vfs.path.unwrap().resolve(&scratch), "/vol0/a.txt");
    assert_eq!(vfs.dst.unwrap().resolve(&scratch), "/vol0/b.txt");
    assert_eq!(vfs.text.unwrap().resolve(&scratch), "hi\nthere");

    // 4. POST /zygote/{warm,spawn,kill,stop}.
    let warm = parse_net_zygote_warm_req(
        r#"{"group":"work","image":"chrome","venus":false,"web":true}"#,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(warm.group.unwrap().resolve(&scratch), "work");
    assert_eq!(warm.image.unwrap().resolve(&scratch), "chrome");
    assert_eq!(warm.venus, Some(false));
    assert_eq!(warm.web, Some(true));

    let spawn = parse_net_zygote_spawn_req(
        r#"{"group":"desktop","program":"firefox","label":"FF","web":true,"venus":true,"x11":false,"open_file":"/tmp/a.pdf"}"#,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(spawn.program.unwrap().resolve(&scratch), "firefox");
    assert_eq!(spawn.label.unwrap().resolve(&scratch), "FF");
    assert_eq!(spawn.open_file.unwrap().resolve(&scratch), "/tmp/a.pdf");
    assert_eq!(
        (spawn.web, spawn.venus, spawn.x11),
        (Some(true), Some(true), Some(false))
    );

    let kill = parse_net_zygote_kill_req(r#"{"group":"g1","app_id":77}"#, &mut scratch).unwrap();
    assert_eq!(kill.group.unwrap().resolve(&scratch), "g1");
    assert_eq!(kill.app_id, Some(77));

    let stop = parse_net_zygote_stop_req(r#"{"group":"g2"}"#, &mut scratch).unwrap();
    assert_eq!(stop.unwrap().resolve(&scratch), "g2");

    // 5. POST /vm/uefi/launch_app (including mixed args array & broken-JSON rollback).
    let mut args = Vec::new();
    let uefi = parse_net_uefi_launch_app_req(
        r#"{"exe":"notepad.exe","label":"Notes","cwd":"C:\\Users","args":["--open",123,"a\"b",null],"disk":"win11","network":"nat"}"#,
        &mut scratch,
        &mut args,
    );
    assert_eq!(uefi.exe.unwrap().resolve(&scratch), "notepad.exe");
    assert_eq!(uefi.label.unwrap().resolve(&scratch), "Notes");
    assert_eq!(uefi.cwd.unwrap().resolve(&scratch), "C:\\Users");
    assert_eq!(uefi.disk.unwrap().resolve(&scratch), "win11");
    assert_eq!(uefi.network.unwrap().resolve(&scratch), "nat");
    assert_eq!(args, vec![String::from("--open"), String::from("a\"b")]);

    let broken =
        parse_net_uefi_launch_app_req(r#"{"args":["keep-me"],"bad":}"#, &mut scratch, &mut args);
    assert_eq!(broken.exe, None);
    assert!(
        args.is_empty(),
        "broken JSON must clear partially parsed args"
    );

    // 6. POST /vm/snapshot/app & POST /vulkan/venus.
    let snap = parse_net_snapshot_app_req(r#"{"exit":true,"surface_id":99}"#);
    assert!(snap.exit);
    assert_eq!(snap.surface_id, Some(99));

    let venus = parse_net_vulkan_venus_req(r#"{"stream_hex":"deadbeef"}"#, &mut scratch).unwrap();
    assert_eq!(venus.unwrap().resolve(&scratch), "deadbeef");
}

#[test]
fn nvexec_snapshot_and_ext4_helpers_parity() {
    verify_allocator_canary();

    // 1. nvgpu_exec MMU fault buffer formatting parity.
    let mut raw = [0u8; 32];
    raw[0..8].copy_from_slice(&0x0000_0001_DEAD_BEEFu64.to_le_bytes());
    raw[8..16].copy_from_slice(&0x0000_7FFF_1234_5000u64.to_le_bytes());
    raw[16..20].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    raw[24..28].copy_from_slice(&0x0000_0000u32.to_le_bytes());
    raw[28..32].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let view_with = NvexecMmuFaultBufView {
        idx: 0,
        lo: 0x0000_2001,
        addr: 0x0000_0001_0000_2000,
        get: 0,
        put: 1,
        sz: 0x8000_0100,
        entry_raw: Some(&raw),
    };
    let view_none = NvexecMmuFaultBufView {
        idx: 1,
        lo: 0,
        addr: 0,
        get: 0,
        put: 0,
        sz: 0,
        entry_raw: None,
    };
    let mut got = String::with_capacity(256);
    write_nvexec_mmu_fault_buf_into(&mut got, &view_with);
    assert_eq!(got, reference_mmu_fault_fmt(&view_with));
    got.clear();
    write_nvexec_mmu_fault_buf_into(&mut got, &view_none);
    assert_eq!(got, reference_mmu_fault_fmt(&view_none));

    // Deterministic bench word & vec_add operands.
    assert_eq!(nvexec_dma_bench_word(0), 0xA55A_5AA5);
    let (a0, b0) = nvexec_vec_add_operands(0);
    assert_eq!((a0, b0), (-10.0, 3.0));
    let (a1025, b1025) = nvexec_vec_add_operands(1025);
    assert_eq!((a1025, b1025), (1025.0 * 0.25 - 10.0, 1.5 + 3.0));

    // 2. CRANDSK2 disk header manifest_len parity vs encode_manifest().len().
    let manifest = SnapshotManifest {
        name: String::from("app:demo"),
        mem_mib: 64,
        tsc_hz: 3_000_000_000,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: vec![SnapshotChunkDesc {
            chunk_idx: 0,
            gpa: 0,
            byte_len: 2 << 20,
            sha256: [0x11; 32],
        }],
        platform: None,
    };
    let encoded_manifest_len = encode_manifest(&manifest).expect("encode manifest").len();
    let (disk_hdr, _) = encode_disk_header(&manifest).expect("encode disk header");
    assert_eq!(disk_header_manifest_len(&disk_hdr), encoded_manifest_len);
    assert_eq!(disk_header_manifest_len(&[0u8; 8]), 0);

    // 3. ext4 extent cache heuristic and zero-alloc suffixed inode lookup.
    let mut blk_depth0 = [0u8; 60];
    blk_depth0[0..2].copy_from_slice(&0xF30Au16.to_le_bytes());
    blk_depth0[2..4].copy_from_slice(&2u16.to_le_bytes());
    blk_depth0[4..6].copy_from_slice(&4u16.to_le_bytes());
    blk_depth0[6..8].copy_from_slice(&0u16.to_le_bytes());
    assert!(!ext4_inode_needs_ext_cache(&blk_depth0));

    let mut blk_depth1 = blk_depth0;
    blk_depth1[6..8].copy_from_slice(&1u16.to_le_bytes());
    assert!(ext4_inode_needs_ext_cache(&blk_depth1));
    assert!(!ext4_inode_needs_ext_cache(&[0u8; 60]));

    let dir = build_ext4_dir_block(
        &[
            (10, b"firefox.sh"),
            (11, b"firefox.open"),
            (12, b"code.sh"),
            (13, b"code.open.bak"),
            (14, b"code.open"),
        ],
        4096,
    );
    assert_eq!(
        find_ext4_suffixed_inode(&dir, 4096, "firefox", ".open"),
        Some(11)
    );
    assert_eq!(
        find_ext4_suffixed_inode(&dir, 4096, "code", ".open"),
        Some(14)
    );
    assert_eq!(
        find_ext4_suffixed_inode(&dir, 4096, "missing", ".open"),
        None
    );
}

#[test]
fn adversarial_probes_over_700() {
    verify_allocator_canary();

    let mut probes = 0usize;
    let mut scratch = String::new();

    // 1. Reject every unescaped ASCII control char 0x00..0x20 inside JSON strings (32 probes).
    for ctrl in 0u8..0x20u8 {
        let body = format!("{{\"action\":\"a{}b\"}}", ctrl as char);
        assert!(parse_net_clipboard_req(&body, &mut scratch).is_err());
        probes += 1;
    }

    // 2. Malformed JSON payloads (surrogates, trailing commas, leading zeros, depth bomb, trailing junk) (100+ probes).
    let deep_arr = "[".repeat(70) + &"]".repeat(70);
    let deep_obj = "{\"a\":".repeat(70) + "1" + &"}".repeat(70);
    let bad_payloads = [
        "",
        "   ",
        "{",
        "}",
        r#"{"a":1,}"#,
        r#"{"a":01}"#,
        r#"{"a":-}"#,
        r#"{"a":1.}"#,
        r#"{"a":1e}"#,
        r#"{"a":1e+}"#,
        r#"{"a":tru}"#,
        r#"{"a":fals}"#,
        r#"{"a":nul}"#,
        r#"{"a":"\uD800"}"#,
        r#"{"a":"\uDC00"}"#,
        r#"{"a":"\uD800\u0041"}"#,
        r#"{"a":"\u123G"}"#,
        r#"{"a":"\x20"}"#,
        r#"{"a":"unterminated}"#,
        r#"{"a":1} trailing"#,
        r#"[1,2,]"#,
        r#"{1:2}"#,
        r#"{"a" 1}"#,
        deep_arr.as_str(),
        deep_obj.as_str(),
    ];
    for &bad in &bad_payloads {
        assert!(parse_net_clipboard_req(bad, &mut scratch).is_err());
        assert!(parse_net_storage_vfs_req(bad, &mut scratch).is_err());
        assert!(parse_net_zygote_warm_req(bad, &mut scratch).is_err());
        assert!(parse_net_zygote_spawn_req(bad, &mut scratch).is_err());
        assert!(parse_net_zygote_kill_req(bad, &mut scratch).is_err());
        assert!(parse_net_zygote_stop_req(bad, &mut scratch).is_err());
        assert!(parse_net_vulkan_venus_req(bad, &mut scratch).is_err());
        assert!(parse_net_opt_bool_field(bad, "keep", true));
        assert_eq!(parse_net_opt_str_field(bad, "name", &mut scratch), None);
        probes += 9;
    }

    // 3. Valid non-object JSON + mismatched-type field probes (150 probes).
    let non_obj_valid = [
        "null", "true", "false", "0", "-42", "3.14e-2", "\"str\"", "[]", "[1,true]",
    ];
    for &v in &non_obj_valid {
        assert!(parse_net_clipboard_req(v, &mut scratch).is_ok());
        assert!(parse_net_storage_vfs_req(v, &mut scratch).is_ok());
        assert!(parse_net_zygote_warm_req(v, &mut scratch).is_ok());
        assert!(parse_net_zygote_spawn_req(v, &mut scratch).is_ok());
        assert!(parse_net_zygote_kill_req(v, &mut scratch).is_ok());
        assert!(parse_net_zygote_stop_req(v, &mut scratch).is_ok());
        assert!(parse_net_vulkan_venus_req(v, &mut scratch).is_ok());
        probes += 7;
    }

    let wrong_types = [
        r#"{"app_id":-1,"venus":"yes","web":1,"group":123,"generation":1.5}"#,
        r#"{"app_id":99999999999999999999999999,"group":null,"action":false}"#,
        r#"{"text":true,"path":[],"dst":{},"open_file":0}"#,
        r#"{"exit":"true","surface_id":"99"}"#,
        r#"{"exit":1,"surface_id":-5}"#,
        r#"{"exit":false,"surface_id":1e2}"#,
    ];
    for &wt in &wrong_types {
        let k = parse_net_zygote_kill_req(wt, &mut scratch).unwrap();
        assert_eq!(k.app_id, None);
        assert_eq!(k.group, None);
        let w = parse_net_zygote_warm_req(wt, &mut scratch).unwrap();
        assert_eq!(w.venus, None);
        assert_eq!(w.web, None);
        let s = parse_net_snapshot_app_req(wt);
        assert!(!s.exit);
        assert_eq!(s.surface_id, None);
        probes += 6;
    }

    // 4. MMU fault buffer formatting parity across 256 edge combinations (256 probes).
    let mut out = String::with_capacity(256);
    for i in 0..256u32 {
        let mut raw = [0u8; 32];
        for (k, slot) in raw.iter_mut().enumerate() {
            *slot = (i.wrapping_mul(31).wrapping_add(k as u32 * 17)) as u8;
        }
        let view = NvexecMmuFaultBufView {
            idx: i & 1,
            lo: i.wrapping_mul(0x0101_0101),
            addr: u64::from(i) << 36,
            get: i,
            put: i ^ 0xFF,
            sz: 0x8000_0000 | i,
            entry_raw: if i.is_multiple_of(3) {
                None
            } else {
                Some(&raw)
            },
        };
        out.clear();
        write_nvexec_mmu_fault_buf_into(&mut out, &view);
        assert_eq!(out, reference_mmu_fault_fmt(&view));
        probes += 1;
    }

    // 5. Truncated / corrupted ext4 directory & header fuzz probes (120 probes).
    for len in 0..60usize {
        let junk = vec![0xFFu8; len];
        assert_eq!(find_ext4_suffixed_inode(&junk, 4096, "app", ".open"), None);
        assert_eq!(
            disk_header_manifest_len(&junk),
            if len < 16 { 0 } else { u32::MAX as usize }
        );
        probes += 2;
    }

    // 6. Extent depth heuristic probes across depths 0..=63 (64 probes).
    let mut blk = [0u8; 60];
    blk[0..2].copy_from_slice(&0xF30Au16.to_le_bytes());
    blk[4..6].copy_from_slice(&4u16.to_le_bytes());
    for depth in 0..64u16 {
        blk[6..8].copy_from_slice(&depth.to_le_bytes());
        assert_eq!(ext4_inode_needs_ext_cache(&blk), depth > 0);
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof_10k_ops() {
    verify_allocator_canary();

    let spawn_json = r#"{"group":"desktop","program":"firefox","label":"Firefox","web":true,"venus":true,"x11":false,"open_file":"/host/doc.pdf"}"#;
    let clip_json = r#"{"action":"approve","generation":12,"mode":"auto"}"#;
    let snap_json = r#"{"exit":false,"surface_id":7}"#;
    let raw_fault = [0x5Au8; 32];
    let fault_view = NvexecMmuFaultBufView {
        idx: 0,
        lo: 0x1001,
        addr: 0x1_0000_1000,
        get: 2,
        put: 3,
        sz: 0x8000_0040,
        entry_raw: Some(&raw_fault),
    };
    let dir = build_ext4_dir_block(
        &[
            (10, b"chrome.sh"),
            (11, b"chrome.open"),
            (12, b"firefox.sh"),
            (13, b"firefox.open"),
        ],
        4096,
    );
    let mut hdr = [0u8; 24];
    hdr[12..16].copy_from_slice(&1480u32.to_le_bytes());

    let mut scratch = String::new();
    let mut fault_out = String::with_capacity(256);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000usize {
            let sp = parse_net_zygote_spawn_req(spawn_json, &mut scratch).expect("spawn");
            acc = acc.wrapping_add(sp.program.unwrap().resolve(&scratch).len());

            let cb = parse_net_clipboard_req(clip_json, &mut scratch).expect("clip");
            acc = acc.wrapping_add(cb.generation.unwrap_or(0) as usize);

            let sn = parse_net_snapshot_app_req(snap_json);
            acc = acc.wrapping_add(sn.surface_id.unwrap_or(0) as usize);

            let b = parse_net_opt_bool_field(r#"{"as_llm":true}"#, "as_llm", false);
            acc = acc.wrapping_add(usize::from(b));

            fault_out.clear();
            write_nvexec_mmu_fault_buf_into(&mut fault_out, &fault_view);
            acc = acc.wrapping_add(fault_out.len());

            acc = acc.wrapping_add(disk_header_manifest_len(&hdr));
            acc = acc.wrapping_add(
                find_ext4_suffixed_inode(&dir, 4096, "firefox", ".open").unwrap_or(0) as usize,
            );
        }
        black_box(acc)
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10k-op loop must perform zero heap allocations"
    );
}

fn run_abab<A, B>(
    name: &str,
    iters: usize,
    mut baseline: A,
    mut optimized: B,
) -> (f64, usize, usize)
where
    A: FnMut() -> usize,
    B: FnMut() -> usize,
{
    for _ in 0..100 {
        black_box(baseline());
        black_box(optimized());
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;

    for round in 0..4usize {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(baseline()));
                }
                acc
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;

            let t1 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(optimized()));
                }
                acc
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;
        } else {
            let t1 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(optimized()));
                }
                acc
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;

            let t0 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(baseline()));
                }
                acc
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;
        }
    }

    let speedup = (base_ns.max(1) as f64) / (opt_ns.max(1) as f64);
    println!(
        "ABAB {name:<28}: base={:.2} ms ({base_allocs} allocs) -> opt={:.2} ms ({opt_allocs} allocs) | speedup={speedup:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6
    );
    (speedup, base_allocs, opt_allocs)
}

#[test]
fn abab_bench_pass3_net_snap_nvexec_ext4() {
    verify_allocator_canary();

    // 1. net.rs POST /zygote/spawn JSON DOM vs zero-DOM scanner.
    let spawn_json = r#"{"group":"desktop","program":"firefox","label":"Firefox","web":true,"venus":true,"x11":false,"open_file":"/host/report.pdf"}"#;
    let mut scratch = String::new();
    let (_, b1, o1) = run_abab(
        "net_zygote_spawn_zero_dom",
        5_000,
        || {
            let mut arena = JsonArena::new();
            let root = arena.parse(black_box(spawn_json)).expect("ok");
            let len = root
                .field("program")
                .and_then(|v| v.as_str())
                .map_or(0, str::len)
                + root
                    .field("group")
                    .and_then(|v| v.as_str())
                    .map_or(0, str::len);
            drop(black_box(arena));
            len
        },
        || {
            let req = parse_net_zygote_spawn_req(black_box(spawn_json), &mut scratch).expect("ok");
            req.program.map_or(0, |s| s.resolve(&scratch).len())
                + req.group.map_or(0, |s| s.resolve(&scratch).len())
        },
    );
    assert!(b1 > 0 && o1 == 0);

    // 2. nvgpu_exec MMU fault buffer formatting (core::fmt::write vs zero-fmt writer).
    let raw_fault = [0x3Cu8; 32];
    let fault_view = NvexecMmuFaultBufView {
        idx: 0,
        lo: 0x0000_2001,
        addr: 0x0000_0001_0000_2000,
        get: 4,
        put: 5,
        sz: 0x8000_0100,
        entry_raw: Some(&raw_fault),
    };
    let mut fmt_out = String::with_capacity(256);
    let (_, b2, o2) = run_abab(
        "nvexec_mmu_fault_fmt",
        5_000,
        || {
            let s = reference_mmu_fault_fmt(black_box(&fault_view));
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            fmt_out.clear();
            write_nvexec_mmu_fault_buf_into(&mut fmt_out, black_box(&fault_view));
            fmt_out.len()
        },
    );
    assert!(b2 > 0 && o2 == 0);

    // 3. vm_snapshot_host from_disk_bytes manifest_bytes (re-encode+SHA256 vs header read).
    let manifest = SnapshotManifest {
        name: String::from("app:chromium"),
        mem_mib: 1024,
        tsc_hz: 3_000_000_000,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: (0..64u32)
            .map(|i| SnapshotChunkDesc {
                chunk_idx: i,
                gpa: u64::from(i) << 21,
                byte_len: 2 << 20,
                sha256: [i as u8; 32],
            })
            .collect(),
        platform: None,
    };
    let (disk_hdr, _) = encode_disk_header(&manifest).expect("hdr");
    let (_, b3, o3) = run_abab(
        "snap_disk_manifest_len",
        2_000,
        || {
            let len = encode_manifest(black_box(&manifest)).map_or(0, |v| v.len());
            black_box(len)
        },
        || black_box(disk_header_manifest_len(black_box(&disk_hdr))),
    );
    assert!(b3 > 0 && o3 == 0);

    // 4. ext4 inspect_container_image /apps lookup (Vec<(String, u32)> vs zero-alloc iter).
    let dir = build_ext4_dir_block(
        &[
            (10, b"chrome.sh"),
            (11, b"chrome.open"),
            (12, b"firefox.sh"),
            (13, b"firefox.open"),
            (14, b"code.sh"),
            (15, b"code.open"),
            (16, b"gimp.sh"),
            (17, b"gimp.open"),
            (18, b"vlc.sh"),
            (19, b"vlc.open"),
            (20, b"README.txt"),
            (21, b"libreoffice.sh"),
            (22, b"libreoffice.open"),
        ],
        4096,
    );
    let (_, b4, o4) = run_abab(
        "ext4_find_open_inode",
        5_000,
        || {
            let mut entries = Vec::new();
            for (ino, name_bytes) in Ext4DirEntryIter::new(black_box(&dir), 4096) {
                if let Ok(name) = core::str::from_utf8(name_bytes) {
                    entries.push((String::from(name), ino));
                }
            }
            let found = entries
                .iter()
                .find(|(n, _)| n.strip_suffix(".open") == Some("libreoffice"))
                .map_or(0, |(_, ino)| *ino as usize);
            drop(black_box(entries));
            found
        },
        || {
            find_ext4_suffixed_inode(black_box(&dir), 4096, "libreoffice", ".open").unwrap_or(0)
                as usize
        },
    );
    assert!(b4 > 0 && o4 == 0);
}
