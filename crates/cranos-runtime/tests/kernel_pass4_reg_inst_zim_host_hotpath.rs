#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::desktop_host_openai_hotpath::{ControlOwnerKind, write_control_owner_into};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    CopyInlineList, InlineList, StackFmtBuf, TopAurEntry, TopAurSlots, format_control_owner_stack,
    open_packed_snapshot_span, open_packed_snapshot_span_blocks, open_packed_snapshot_span_uniform,
    sealed_snapshot_span_blocks, sealed_snapshot_span_lens, sealed_snapshot_span_uniform,
    str_equals_joined2, write_installing_status_for_target_into, zim_dir_entry_redirect_target,
};
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::sealed::{self, Block};
use cranos_runtime::ui_apps_drvhost_hotpath::{write_installing_status_into, write_joined2_into};
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, PlatformSnapshot, SnapshotChunkDesc, SnapshotImage, SnapshotManifest,
    VcpuSnapshot, encode_packed_header,
};
use cranos_runtime::zim_core::{self, DirEntryKind};
use cranos_runtime::zygote::{SavedApp, SavedGroup};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            REALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    REALLOC_CALLS.with(|r| r.set(0));
    COUNTING.with(|g| g.set(true));
    let out = f();
    COUNTING.with(|g| g.set(false));
    (
        out,
        ALLOC_CALLS.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
        REALLOC_CALLS.with(Cell::get),
    )
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn build_manifest(chunks: usize, version_mode: usize) -> SnapshotManifest {
    let mut chunk_descs = Vec::with_capacity(chunks);
    for i in 0..chunks {
        chunk_descs.push(SnapshotChunkDesc {
            chunk_idx: i as u32,
            gpa: (i as u64) * (CHUNK as u64),
            byte_len: CHUNK as u32,
            sha256: [(i & 0xFF) as u8; 32],
        });
    }
    let platform = match version_mode % 5 {
        0 => None,
        1 => Some(PlatformSnapshot {
            capture_tsc: 100,
            ..PlatformSnapshot::default()
        }),
        2 => Some(PlatformSnapshot {
            capture_tsc: 200,
            app_key: String::from("app:firefox"),
            home_write_seq: 7,
            ..PlatformSnapshot::default()
        }),
        3 => Some(PlatformSnapshot {
            capture_tsc: 300,
            app_key: String::from("app:vlc"),
            image: SnapshotImage {
                size: 128 << 20,
                superblock_sha256: [0x5A; 32],
            },
            home_write_seq: 9,
            ..PlatformSnapshot::default()
        }),
        _ => Some(PlatformSnapshot {
            capture_tsc: 400,
            app_key: String::from("app:shared"),
            image: SnapshotImage {
                size: 256 << 20,
                superblock_sha256: [0x7C; 32],
            },
            home_write_seq: 11,
            group: Some(SavedGroup {
                capabilities: 0x3F,
                next_app_id: 3,
                apps: vec![
                    SavedApp {
                        app_id: 1,
                        guest_pid: 101,
                        program: String::from("keepassxc"),
                        label: String::from("KeePassXC"),
                    },
                    SavedApp {
                        app_id: 2,
                        guest_pid: 102,
                        program: String::from("firefox"),
                        label: String::from("Firefox"),
                    },
                ],
            }),
            ..PlatformSnapshot::default()
        }),
    };
    SnapshotManifest {
        name: String::from("vm-pass4-test"),
        mem_mib: 1024,
        tsc_hz: 3_600_000_000,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: chunk_descs,
        platform,
    }
}

fn encode_zim_content_entry(
    mime: u16,
    ns: u8,
    cluster: u32,
    blob: u32,
    url: &str,
    title: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(18 + url.len() + title.len());
    out.extend_from_slice(&mime.to_le_bytes());
    out.push(0);
    out.push(ns);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&cluster.to_le_bytes());
    out.extend_from_slice(&blob.to_le_bytes());
    out.extend_from_slice(url.as_bytes());
    out.push(0);
    out.extend_from_slice(title.as_bytes());
    out.push(0);
    out
}

fn encode_zim_redirect_entry(ns: u8, target_idx: u32, url: &str, title: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(14 + url.len() + title.len());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.push(0);
    out.push(ns);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&target_idx.to_le_bytes());
    out.extend_from_slice(url.as_bytes());
    out.push(0);
    out.extend_from_slice(title.as_bytes());
    out.push(0);
    out
}

#[test]
fn bit_exact_parity_all_pass4_helpers() {
    // 1. Open CRANDSK3 & Sealed CRANSEAL span calculators vs reference encoders across v1..v5.
    for mode in 0..5 {
        for &chunks in &[0usize, 1, 2, 17, 128] {
            let manifest = build_manifest(chunks, mode);
            let uniform = vec![CHUNK as u32; chunks];
            let (hdr_ref, offs_ref) = encode_packed_header(&manifest, &uniform).unwrap();
            let end_ref = offs_ref
                .last()
                .zip(uniform.last())
                .map_or(hdr_ref.len() as u64, |(&at, &len)| at + u64::from(len));
            let first_ref = offs_ref.first().copied().unwrap_or(end_ref);
            assert_eq!(
                open_packed_snapshot_span_uniform(&manifest, chunks, CHUNK as u32).unwrap(),
                (first_ref, end_ref)
            );
            assert_eq!(
                open_packed_snapshot_span(&manifest, &uniform).unwrap(),
                (first_ref, end_ref)
            );

            // Non-uniform unaligned packed lengths including unaligned final chunk.
            let stored: Vec<u32> = (0..chunks)
                .map(|i| 4096 * ((i as u32 % 13) + 1) + ((i as u32 * 37) & 4095))
                .collect();
            let blocks: Vec<Block> = stored
                .iter()
                .map(|&len| Block {
                    len,
                    sha256: [0xAB; 32],
                })
                .collect();
            let (hdr_v, offs_v) = encode_packed_header(&manifest, &stored).unwrap();
            let end_v = offs_v
                .last()
                .zip(stored.last())
                .map_or(hdr_v.len() as u64, |(&at, &len)| at + u64::from(len));
            let first_v = offs_v.first().copied().unwrap_or(end_v);
            assert_eq!(
                open_packed_snapshot_span(&manifest, &stored).unwrap(),
                (first_v, end_v)
            );
            assert_eq!(
                open_packed_snapshot_span_blocks(&manifest, &blocks).unwrap(),
                (first_v, end_v)
            );

            // Sealed CRANSEAL parity.
            for &about_len in &[0usize, 128, 4096, 9000] {
                let (_, s_offs, s_end) = sealed::places(about_len, uniform.iter().copied());
                let s_first = s_offs.first().copied().unwrap_or(s_end);
                assert_eq!(
                    sealed_snapshot_span_uniform(about_len, chunks, CHUNK as u32).unwrap(),
                    (s_first, s_end)
                );
                let (_, sv_offs, sv_end) = sealed::places(about_len, stored.iter().copied());
                let sv_first = sv_offs.first().copied().unwrap_or(sv_end);
                assert_eq!(
                    sealed_snapshot_span_lens(about_len, &stored).unwrap(),
                    (sv_first, sv_end)
                );
                assert_eq!(
                    sealed_snapshot_span_blocks(about_len, &blocks).unwrap(),
                    (sv_first, sv_end)
                );
            }
        }
    }

    // 2. OpenZIM redirect inspection parity with zim_core::parse_dir_entry.
    let content_raw = encode_zim_content_entry(0, b'C', 42, 7, "Rust_(language)", "Rust");
    assert_eq!(zim_dir_entry_redirect_target(&content_raw), Ok(None));
    assert!(matches!(
        zim_core::parse_dir_entry(&content_raw).unwrap().kind,
        DirEntryKind::Content {
            mime: 0,
            cluster: 42,
            blob: 7
        }
    ));
    let redir_raw = encode_zim_redirect_entry(b'C', 9988, "Rust_lang", "Rust lang");
    assert_eq!(zim_dir_entry_redirect_target(&redir_raw), Ok(Some(9988)));
    assert_eq!(
        zim_core::parse_dir_entry(&redir_raw).unwrap().kind,
        DirEntryKind::Redirect { target_idx: 9988 }
    );

    // 3. TopAurSlots<12> exact stable descending sort parity against Vec::sort_by_key + take(12).
    let sample_names: Vec<String> = (0..48).map(|i| format!("aur-pkg-{i:02}")).collect();
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let votes: Vec<u32> = (0..48).map(|_| (lcg_next(&mut rng) % 15) as u32).collect();
    let mut ref_hits: Vec<TopAurEntry> = (0..48)
        .map(|i| TopAurEntry {
            name: sample_names[i].clone(),
            version: String::from("1.0"),
            description: String::from("desc"),
            votes: votes[i],
        })
        .collect();
    let mut sel: TopAurSlots<12> = TopAurSlots::new();
    for h in &ref_hits {
        sel.push(&h.name, &h.version, &h.description, h.votes);
    }
    ref_hits.sort_by_key(|a| std::cmp::Reverse(a.votes));
    ref_hits.truncate(12);
    let mut got = Vec::new();
    sel.drain_each(|e| got.push(e));
    assert_eq!(got, ref_hits);

    // 4. write_installing_status_for_target_into exact parity with write_installing_status_into.
    let mut fast_msg = String::from("dirty");
    let mut ref_msg = String::new();
    for (target, again) in [
        (None, ""),
        (
            Some(("pkg_browser", "Browser")),
            " It builds the AUR packages of this container again.",
        ),
        (Some(("desktop", "Work")), ""),
    ] {
        let place = target.map_or_else(
            || String::from("new isolated container"),
            |(img, lbl)| format!("{img}.img of '{lbl}'"),
        );
        write_installing_status_into(&mut ref_msg, "keepassxc-git", "AUR", &place, again);
        write_installing_status_for_target_into(
            &mut fast_msg,
            "keepassxc-git",
            "AUR",
            target,
            again,
        );
        assert_eq!(fast_msg, ref_msg);
    }

    // 5. format_control_owner_stack exact parity with write_control_owner_into.
    let mut ref_owner = String::new();
    for kind in [
        ControlOwnerKind::Guest(0),
        ControlOwnerKind::Guest(u64::MAX),
        ControlOwnerKind::App(42),
        ControlOwnerKind::Desktop("terminal"),
        ControlOwnerKind::Shell,
    ] {
        write_control_owner_into(&mut ref_owner, kind);
        let stack_owner = format_control_owner_stack(kind);
        assert_eq!(stack_owner.as_str(), ref_owner.as_str());
    }

    // 6. CopyInlineList & InlineList inline + spill parity.
    let mut copy_list = CopyInlineList::<u64, 8>::new(0);
    for i in 1..=20u64 {
        copy_list.push(i);
    }
    assert_eq!(copy_list.len(), 20);
    assert!(copy_list.contains(&17));
    assert!(!copy_list.contains(&99));
    let collected: Vec<u64> = copy_list.into_iter().collect();
    assert_eq!(collected, (1..=20u64).collect::<Vec<_>>());

    let mut owned_list = InlineList::<String, 4>::new();
    for i in 0..9 {
        owned_list.push(format!("k{i}"));
    }
    assert!(owned_list.any(|s| s == "k7"));
    let mut drained = Vec::new();
    owned_list.drain_each(|s| drained.push(s));
    assert_eq!(drained.len(), 9);
    assert!(owned_list.is_empty());

    // 7. str_equals_joined2 exact parity.
    let mut joined = String::new();
    write_joined2_into(&mut joined, "/ntfs0/Program Files/Tool", "/", "tool.exe");
    assert!(str_equals_joined2(
        &joined,
        "/ntfs0/Program Files/Tool",
        "/",
        "tool.exe"
    ));
    assert!(!str_equals_joined2(
        &joined,
        "/ntfs0/Program Files/Tool",
        "/",
        "tool.exf"
    ));
    assert!(!str_equals_joined2(
        &joined,
        "/ntfs0/Program Files/Too",
        "/",
        "tool.exe"
    ));
}

#[test]
fn adversarial_probes_over_600_fail_closed() {
    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut probes = 0usize;

    // 1. 150 ZIM truncated / malformed directory header probes.
    for i in 0..150usize {
        let len = i % 16;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (lcg_next(&mut rng) & 0xFF) as u8;
        }
        if len >= 2 && i % 3 == 0 {
            raw[0] = 0xFF;
            raw[1] = 0xFF;
        }
        let fast = zim_dir_entry_redirect_target(&raw);
        let reference = zim_core::parse_dir_entry(&raw).map(|e| match e.kind {
            DirEntryKind::Redirect { target_idx } => Some(target_idx),
            DirEntryKind::Content { .. } => None,
        });
        assert_eq!(fast, reference, "mismatch on len={len} i={i}");
        probes += 1;
    }

    // 2. 150 snapshot span mismatch / overflow / invalid manifest probes.
    let valid_m = build_manifest(4, 3);
    for i in 0..150usize {
        match i % 5 {
            0 => {
                // Chunk count mismatch MUST fail closed identically to encode_packed_header.
                let wrong = (i % 9).saturating_add(5);
                assert!(open_packed_snapshot_span_uniform(&valid_m, wrong, CHUNK as u32).is_err());
            }
            1 => {
                // Invalid manifest (empty name or missing image on V5 group) MUST fail closed.
                let mut bad = build_manifest(2, 4);
                if i % 2 == 0 {
                    bad.name.clear();
                } else if let Some(ref mut p) = bad.platform {
                    p.image = SnapshotImage::default();
                }
                assert!(open_packed_snapshot_span_uniform(&bad, 2, CHUNK as u32).is_err());
            }
            2 => {
                // Overflowing sealed about_len MUST fail closed cleanly with Err.
                assert!(sealed_snapshot_span_uniform(usize::MAX - 8, 2, CHUNK as u32).is_err());
            }
            3 => {
                // Overflowing sealed chunk_count MUST fail closed cleanly with Err.
                assert!(sealed_snapshot_span_uniform(128, usize::MAX / 2, CHUNK as u32).is_err());
            }
            _ => {
                // Random valid chunk lengths match encode_packed_header + sealed::places.
                let m = build_manifest(5, i % 5);
                let lens: Vec<u32> = (0..5)
                    .map(|_| ((lcg_next(&mut rng) % (CHUNK as u64)) as u32).max(1))
                    .collect();
                let (h, o) = encode_packed_header(&m, &lens).unwrap();
                let e = o
                    .last()
                    .zip(lens.last())
                    .map_or(h.len() as u64, |(&a, &l)| a + u64::from(l));
                let f = o.first().copied().unwrap_or(e);
                assert_eq!(open_packed_snapshot_span(&m, &lens), Ok((f, e)));
            }
        }
        probes += 1;
    }

    // 3. 150 StackFmtBuf UTF-8 truncation boundary probes (multi-byte UTF-8 never splits mid-char).
    let multi = "Привет🌍CranOS日本語🚀test";
    for i in 0..150usize {
        let mut s8 = StackFmtBuf::<8>::new();
        let mut s16 = StackFmtBuf::<16>::new();
        let slice = &multi[..multi.floor_char_boundary((i % multi.len()) + 1)];
        let _ = write!(s8, "{slice}{i}");
        let _ = write!(s16, "{slice}{i}");
        assert!(s8.len() <= 8);
        assert!(s16.len() <= 16);
        assert!(core::str::from_utf8(s8.as_str().as_bytes()).is_ok());
        assert!(core::str::from_utf8(s16.as_str().as_bytes()).is_ok());
        probes += 1;
    }

    // 4. 160 randomized TopAurSlots<12> & str_equals_joined2 probes.
    for i in 0..160usize {
        let n = (lcg_next(&mut rng) % 30) as usize;
        let mut items: Vec<TopAurEntry> = (0..n)
            .map(|k| TopAurEntry {
                name: format!("p{k}"),
                version: String::from("1"),
                description: String::from("d"),
                votes: (lcg_next(&mut rng) % 100) as u32,
            })
            .collect();
        let mut sel: TopAurSlots<12> = TopAurSlots::new();
        for it in &items {
            sel.push(&it.name, &it.version, &it.description, it.votes);
        }
        items.sort_by_key(|a| std::cmp::Reverse(a.votes));
        items.truncate(12);
        let got: Vec<TopAurEntry> = sel.iter().cloned().collect();
        assert_eq!(got, items);

        let a = format!("dir_{i}");
        let b = format!("file_{i}.exe");
        let full = format!("{a}/{b}");
        assert!(str_equals_joined2(&full, &a, "/", &b));
        assert!(!str_equals_joined2(&full, &a, "\\", &b));
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, got {probes}");
}

#[test]
fn steady_state_hot_loop_zero_alloc_canary_verified() {
    // Hardened 64B Box allocation canary (wrapping the Box itself in black_box).
    let (canary_byte, c_calls, c_bytes, _) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        black_box(bx[0])
    });
    assert_eq!(canary_byte, 0xA5);
    assert!(
        c_calls >= 1 && c_bytes >= 64,
        "allocation canary failed: calls={c_calls} bytes={c_bytes}"
    );

    let manifest = build_manifest(64, 4);
    let stored: Vec<u32> = (0..64).map(|i| 65_536 + (i as u32 * 512)).collect();
    let blocks: Vec<Block> = stored
        .iter()
        .map(|&len| Block {
            len,
            sha256: [0x11; 32],
        })
        .collect();
    let content_raw = encode_zim_content_entry(0, b'C', 7, 3, "Linux_kernel", "Linux kernel");
    let redir_raw = encode_zim_redirect_entry(b'C', 123, "Linux", "Linux");
    let aur_names: Vec<String> = (0..32).map(|i| format!("aur_pkg_{i}")).collect();
    let mut status_buf = String::with_capacity(160);
    let mut top_aur: TopAurSlots<12> = TopAurSlots::new();
    // Pre-warm all 12 recycled slots once so steady-state TopAurSlots::clear_keep_capacity + push performs 0 allocs.
    for (k, name) in aur_names.iter().enumerate() {
        top_aur.push(name, "1.0", "pkg", (k as u32) + 1);
    }
    let mut sync_removed = CopyInlineList::<u64, 8>::new(0);
    let mut debug_buf = StackFmtBuf::<32>::new();

    let (checksum, allocs, bytes, reallocs) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..500u64 {
            // 1. Snapshot open + sealed span calculators (uniform, slice, blocks)
            let (f1, e1) = open_packed_snapshot_span_uniform(&manifest, 64, CHUNK as u32).unwrap();
            let (f2, e2) = open_packed_snapshot_span(&manifest, &stored).unwrap();
            let (f3, e3) = open_packed_snapshot_span_blocks(&manifest, &blocks).unwrap();
            let (f4, e4) = sealed_snapshot_span_uniform(512, 64, CHUNK as u32).unwrap();
            let (f5, e5) = sealed_snapshot_span_lens(512, &stored).unwrap();
            let (f6, e6) = sealed_snapshot_span_blocks(512, &blocks).unwrap();
            acc = acc.wrapping_add(f1 ^ e1 ^ f2 ^ e2 ^ f3 ^ e3 ^ f4 ^ e4 ^ f5 ^ e5 ^ f6 ^ e6);

            // 2. ZIM redirect header probe
            let r1 = zim_dir_entry_redirect_target(&content_raw).unwrap();
            let r2 = zim_dir_entry_redirect_target(&redir_raw).unwrap();
            acc = acc.wrapping_add(u64::from(r1.unwrap_or(0)) + u64::from(r2.unwrap_or(0)));

            // 3. Top-12 AUR selector (recycled slots) + target status formatting
            top_aur.clear_keep_capacity();
            for (k, name) in aur_names.iter().enumerate() {
                top_aur.push(name, "1.0", "pkg", ((k as u32 * 17) ^ (i as u32)) & 255);
            }
            for h in top_aur.iter() {
                acc = acc.wrapping_add(u64::from(h.votes));
            }
            write_installing_status_for_target_into(
                &mut status_buf,
                "keepassxc",
                "AUR",
                Some(("pkg_work", "Work")),
                "",
            );
            acc = acc.wrapping_add(status_buf.len() as u64);

            // 4. Cranpose sync list + stack control owner + stack debug fmt
            sync_removed.clear();
            for k in 1..=6u64 {
                sync_removed.push(k + i);
            }
            let owner = format_control_owner_stack(ControlOwnerKind::Guest(i));
            debug_buf.clear();
            let _ = write!(debug_buf, "Window({i})");
            acc = acc.wrapping_add(
                sync_removed.len() as u64 + owner.len() as u64 + debug_buf.len() as u64,
            );

            // 5. Joined path dedup check
            let matched = str_equals_joined2(
                "/ntfs0/Program Files/App/app.exe",
                "/ntfs0/Program Files/App",
                "/",
                "app.exe",
            );
            acc = acc.wrapping_add(u64::from(matched));
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes, reallocs),
        (0, 0, 0),
        "steady-state hot loop across all Pass-4 helpers must perform 0 heap allocations"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    let scale = if cfg!(debug_assertions) { 1usize } else { 40 };

    fn run_abab(
        iters: usize,
        name: &str,
        mut base_fn: impl FnMut(usize) -> u64,
        mut opt_fn: impl FnMut(usize) -> u64,
    ) {
        let mut base_times = [0u128; 4];
        let mut opt_times = [0u128; 4];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
        let _ = black_box(base_fn((iters / 10).max(1)));
        let _ = black_box(opt_fn((iters / 10).max(1)));
        for round in 0..4 {
            let t0 = Instant::now();
            base_sum = black_box(base_fn(iters));
            base_times[round] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            opt_sum = black_box(opt_fn(iters));
            opt_times[round] = t1.elapsed().as_nanos();
        }
        assert_eq!(base_sum, opt_sum, "checksum mismatch in benchmark {name}");
        assert_ne!(base_sum, 0, "zero checksum in benchmark {name}");
        base_times.sort_unstable();
        opt_times.sort_unstable();
        let base_med = ((base_times[1] + base_times[2]) / 2).max(1);
        let opt_med = ((opt_times[1] + opt_times[2]) / 2).max(1);
        let speedup = (base_med as f64) / (opt_med as f64);
        println!(
            "ABAB {name}: baseline_ns={base_med} opt_ns={opt_med} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. vm_snapshot_store/save: Head::Open uniform 512-chunk (1 GiB) span vs encode_packed_header + vec![CHUNK; 512]
    let m512 = build_manifest(512, 4);
    run_abab(
        10 * scale,
        "save_open_span_uniform_512",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let uniform = vec![CHUNK as u32; 512];
                let (hdr, offs) = encode_packed_header(black_box(&m512), &uniform).unwrap();
                let end = offs
                    .last()
                    .zip(uniform.last())
                    .map_or(hdr.len() as u64, |(&at, &len)| at + u64::from(len));
                let first = offs.first().copied().unwrap_or(end);
                sum = sum.wrapping_add(first ^ end);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let (first, end) =
                    open_packed_snapshot_span_uniform(black_box(&m512), 512, CHUNK as u32).unwrap();
                sum = sum.wrapping_add(first ^ end);
            }
            sum
        },
    );

    // 2. vm_snapshot_store/save: Head::Open final span from 512 Blocks vs Vec<u32> + encode_packed_header
    let blocks512: Vec<Block> = (0..512)
        .map(|i| Block {
            len: 65_536 + ((i as u32) * 1024),
            sha256: [i as u8; 32],
        })
        .collect();
    run_abab(
        10 * scale,
        "save_open_span_blocks_512",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let stored: Vec<u32> = blocks512.iter().map(|b| b.len).collect();
                let (hdr, offs) = encode_packed_header(black_box(&m512), &stored).unwrap();
                let end = offs
                    .last()
                    .zip(stored.last())
                    .map_or(hdr.len() as u64, |(&at, &len)| at + u64::from(len));
                sum = sum.wrapping_add(end);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let (_, end) =
                    open_packed_snapshot_span_blocks(black_box(&m512), &blocks512).unwrap();
                sum = sum.wrapping_add(end);
            }
            sum
        },
    );

    // 3. vm_snapshot_store/save: Head::Sealed 512-chunk uniform span vs vec![CHUNK; 512] + sealed::places
    run_abab(
        200 * scale,
        "save_sealed_span_uniform_512",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let about = black_box(2048usize);
                let count = black_box(512usize);
                let uniform = vec![black_box(CHUNK as u32); count];
                let (_, offs, end) = sealed::places(about, uniform.into_iter());
                let first = offs.first().copied().unwrap_or(end);
                sum = sum.wrapping_add(first ^ end);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let (first, end) = sealed_snapshot_span_uniform(
                    black_box(2048usize),
                    black_box(512usize),
                    black_box(CHUNK as u32),
                )
                .unwrap();
                sum = sum.wrapping_add(first ^ end);
            }
            sum
        },
    );

    // 4. zim: resolve_entry_raw single parse_dir_entry via zim_dir_entry_redirect_target vs double parse_dir_entry
    let content_raw = encode_zim_content_entry(
        0,
        b'C',
        1234,
        56,
        "Rust_(programming_language)_systems_guide_page",
        "Rust (programming language) systems guide page",
    );
    run_abab(
        2000 * scale,
        "zim_resolve_single_vs_double_parse",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let target_opt = match zim_core::parse_dir_entry(black_box(&content_raw))
                    .unwrap()
                    .kind
                {
                    DirEntryKind::Redirect { target_idx } => Some(target_idx),
                    DirEntryKind::Content { .. } => None,
                };
                if target_opt.is_none() {
                    let e = zim_core::parse_dir_entry(black_box(&content_raw)).unwrap();
                    sum = sum.wrapping_add(e.url.len() as u64 + e.display_title().len() as u64);
                }
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let target_opt = zim_dir_entry_redirect_target(black_box(&content_raw)).unwrap();
                if target_opt.is_none() {
                    let e = zim_core::parse_dir_entry(black_box(&content_raw)).unwrap();
                    sum = sum.wrapping_add(e.url.len() as u64 + e.display_title().len() as u64);
                }
            }
            sum
        },
    );

    // 5. app_installer: 48-hit AUR top-12 selection: alloc 48 owned hits + sort + take(12) vs TopAurSlots<12> recycling top 12 only
    let aur_fixture: Vec<(String, String, String, u32)> = (0..48)
        .map(|i| {
            (
                format!("aur-package-name-{i:02}"),
                format!("1.{i}.0-1"),
                format!("Community maintained Arch User Repository package number {i}"),
                ((i as u32 * 37 + 13) % 250) + 1,
            )
        })
        .collect();
    run_abab(
        100 * scale,
        "installer_aur_top12_from_48",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut owned: Vec<(String, String, String, String, u32)> = Vec::with_capacity(48);
                for (name, ver, desc, votes) in &aur_fixture {
                    owned.push((
                        String::from(name.as_str()),
                        String::from(ver.as_str()),
                        String::from("aur"),
                        String::from(desc.as_str()),
                        *votes,
                    ));
                }
                owned.sort_by_key(|a| std::cmp::Reverse(a.4));
                for item in owned.into_iter().take(12) {
                    sum = sum.wrapping_add(item.0.len() as u64 + u64::from(item.4));
                }
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut sel: TopAurSlots<12> = TopAurSlots::new();
                for (name, ver, desc, votes) in &aur_fixture {
                    sel.push(name, ver, desc, *votes);
                }
                let mut owned: Vec<(String, String, String, String, u32)> =
                    Vec::with_capacity(sel.len());
                sel.drain_each(|h| {
                    owned.push((
                        h.name,
                        h.version,
                        String::from("aur"),
                        h.description,
                        h.votes,
                    ));
                });
                for item in owned {
                    sum = sum.wrapping_add(item.0.len() as u64 + u64::from(item.4));
                }
            }
            sum
        },
    );

    // 6. cranpose_host: ControlWindow owner + sync_windows small list + debug_summary stack bufs vs heap Vec/String
    run_abab(
        500 * scale,
        "cranpose_stack_owner_sync_and_debug",
        |n| {
            let mut sum = 0u64;
            for i in 0..n as u64 {
                let mut owner = String::with_capacity(24);
                write_control_owner_into(&mut owner, ControlOwnerKind::Guest(1000 + i));
                let mut a = String::with_capacity(24);
                let mut h = String::with_capacity(24);
                let mut ic = String::with_capacity(16);
                let _ = write!(a, "Window({i})");
                let _ = write!(h, "Primary");
                let _ = write!(ic, "Default");
                let mut rev = Vec::new();
                for k in 0..2u64 {
                    rev.push(i + k);
                }
                sum = sum.wrapping_add(
                    owner.len() as u64 + a.len() as u64 + h.len() as u64 + ic.len() as u64 + rev[0],
                );
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n as u64 {
                let owner = format_control_owner_stack(ControlOwnerKind::Guest(1000 + i));
                let mut a = StackFmtBuf::<32>::new();
                let mut h = StackFmtBuf::<32>::new();
                let mut ic = StackFmtBuf::<32>::new();
                let _ = write!(a, "Window({i})");
                let _ = write!(h, "Primary");
                let _ = write!(ic, "Default");
                let mut rev = CopyInlineList::<u64, 8>::new(0);
                for k in 0..2u64 {
                    rev.push(i + k);
                }
                sum = sum.wrapping_add(
                    owner.len() as u64 + a.len() as u64 + h.len() as u64 + ic.len() as u64 + rev[0],
                );
            }
            sum
        },
    );

    // 7. app_registry: str_equals_joined2 duplicate check vs String::with_capacity + write_joined2_into
    let existing = "/ntfs0/Program Files/Mozilla Firefox/firefox.exe";
    let dir = "/ntfs0/Program Files/Mozilla Firefox";
    let exe = "firefox.exe";
    run_abab(
        2000 * scale,
        "registry_dedup_str_equals_joined2",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut full = String::with_capacity(dir.len() + 1 + exe.len());
                write_joined2_into(&mut full, black_box(dir), "/", black_box(exe));
                sum = sum.wrapping_add(u64::from(full == existing));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let eq = str_equals_joined2(existing, black_box(dir), "/", black_box(exe));
                sum = sum.wrapping_add(u64::from(eq));
            }
            sum
        },
    );

    // 8. app_installer: write_installing_status_for_target_into vs temp place String + write_installing_status_into
    let mut msg_base = String::with_capacity(160);
    let mut msg_opt = String::with_capacity(160);
    run_abab(
        1000 * scale,
        "installer_status_for_target_no_place_alloc",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut place = String::with_capacity(32);
                write_joined2_into(&mut place, "pkg_firefox", ".img of '", "Firefox");
                place.push('\'');
                write_installing_status_into(&mut msg_base, "keepassxc", "Arch", &place, "");
                sum = sum.wrapping_add(msg_base.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                write_installing_status_for_target_into(
                    &mut msg_opt,
                    "keepassxc",
                    "Arch",
                    Some(("pkg_firefox", "Firefox")),
                    "",
                );
                sum = sum.wrapping_add(msg_opt.len() as u64);
            }
            sum
        },
    );
}
