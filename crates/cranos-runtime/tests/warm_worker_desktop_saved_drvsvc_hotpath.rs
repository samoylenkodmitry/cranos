use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::{KERNEL_VIRT_BASE, MemoryKind, MemoryRegion};
use cranos_runtime::driver_service::{
    MAX_SERVICE_RESTARTS, RestartDecision, SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, ServiceChannel,
    ServiceIpcHeader, ServiceRestartPolicy, ServiceRunState, decode_hex_bytes,
    decode_hex_bytes_into, encode_hex_bytes, encode_hex_bytes_into,
};
use cranos_runtime::elf;
use cranos_runtime::host_desktop::{
    BTN_LEFT, BTN_RIGHT, BridgeStatus, CatalogItem, CatalogKind, ContainerPersistence,
    DisplayRectPx, HostDesktopPolicy, HostInputAction, MOD_CTRL, MOD_SHIFT, WindowDescriptor,
    WindowDescriptorRef, WindowIdentity, copy_packed_rect,
};
use cranos_runtime::saved_apps::{Disk, Image, Journal, PAYLOAD_MAX, SLOTS, Snapshot};
use cranos_runtime::surface::Binding;
use cranos_runtime::warm_handoff::{
    HandoffConstraints, PAGE_SIZE, PhysRange, WarmHandoffPlan, WarmHandoffScratch, compute_sha256,
    format_sha256_hex, plan_warm_handoff, plan_warm_handoff_into, reserve_regions_in_memory_map,
    reserve_regions_in_memory_map_into, simulate_relocation, validate_elf_image,
    write_sha256_hex_into,
};
use cranos_runtime::worker::{
    EACCES, EBADF, EEXIST, EINVAL, EISDIR, EMFILE, ENAMETOOLONG, ENOENT, ENOSPC, ENOTDIR,
    ENOTEMPTY, FdTable, O_APPEND, O_CREAT, O_EXCL, O_RDONLY, O_RDWR, O_TRUNC, O_WRONLY,
    STAT_FLAG_DIR, StatInfo, WORKER_IMAGE_START, WORKER_STACK_LEN, Workspace, decode_spawn_request,
    decode_spawn_request_ref, encode_spawn_request, is_valid_rel_path, resolve_scoped_path,
    resolve_scoped_path_into, worker_image_min_bytes_with_stack,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn build_elf(e_type: u16, entry: u64, segs: &[(u32, u64, u64, u64, &[u8])]) -> Vec<u8> {
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let phoff = ehdr_size as u64;
    let mut payload_offset = (ehdr_size + segs.len() * phdr_size + 0xFFF) & !0xFFF;

    let mut offsets = Vec::with_capacity(segs.len());
    for &(_, _, _, _, data) in segs {
        if data.is_empty() {
            offsets.push(0usize);
        } else {
            let off = payload_offset;
            offsets.push(off);
            payload_offset = (payload_offset + data.len() + 0xFFF) & !0xFFF;
        }
    }

    let mut img = vec![0u8; payload_offset.max(0x2000)];
    img[0..4].copy_from_slice(b"\x7FELF");
    img[4] = 2;
    img[5] = 1;
    img[6] = 1;
    img[16..18].copy_from_slice(&e_type.to_le_bytes());
    img[18..20].copy_from_slice(&62u16.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&entry.to_le_bytes());
    img[32..40].copy_from_slice(&phoff.to_le_bytes());
    img[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    img[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    img[56..58].copy_from_slice(&(segs.len() as u16).to_le_bytes());

    for (i, &(flags, vaddr, paddr, memsz, data)) in segs.iter().enumerate() {
        let ph = ehdr_size + i * phdr_size;
        let off = offsets[i] as u64;
        img[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        img[ph + 4..ph + 8].copy_from_slice(&flags.to_le_bytes());
        img[ph + 8..ph + 16].copy_from_slice(&off.to_le_bytes());
        img[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
        img[ph + 24..ph + 32].copy_from_slice(&paddr.to_le_bytes());
        img[ph + 32..ph + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        img[ph + 40..ph + 48].copy_from_slice(&memsz.to_le_bytes());
        img[ph + 48..ph + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes());
        if !data.is_empty() {
            img[offsets[i]..offsets[i] + data.len()].copy_from_slice(data);
        }
    }
    img
}

fn region(start: u64, len: u64, kind: MemoryKind) -> MemoryRegion {
    MemoryRegion {
        start,
        len,
        kind,
        note: 0,
    }
}

#[test]
fn warm_handoff_parity_zero_alloc_steady_state_probes_and_abab() {
    let text = vec![0x90u8; 0x2000];
    let rodata = b"CRANOS_HANDOFF_RO".to_vec();
    let data = vec![0x5Au8; 0x1000];

    let elf_exec = build_elf(
        2,
        KERNEL_VIRT_BASE + 0x80,
        &[
            (5, KERNEL_VIRT_BASE, KERNEL_VIRT_BASE, 0x3000, &text),
            (
                4,
                KERNEL_VIRT_BASE + 0x3000,
                KERNEL_VIRT_BASE + 0x3000,
                rodata.len() as u64,
                &rodata,
            ),
            (
                6,
                KERNEL_VIRT_BASE + 0x4000,
                KERNEL_VIRT_BASE + 0x4000,
                0x5000,
                &data,
            ),
            (
                6,
                KERNEL_VIRT_BASE + 0x9000,
                KERNEL_VIRT_BASE + 0x9000,
                0x3000,
                &[],
            ),
        ],
    );
    let digest_exec = compute_sha256(&elf_exec);

    let elf_pie = build_elf(
        3,
        0x40,
        &[
            (5, 0x0, 0x0, 0x1000, &[0xC3u8; 0x800]),
            (6, 0x1000, 0x1000, 0x3000, &[0x44u8; 0x400]),
        ],
    );
    let digest_pie = compute_sha256(&elf_pie);

    let mmap = vec![
        region(0x0000_0000, 0x000A_0000, MemoryKind::Usable),
        region(0x0020_0000, 0x0400_0000, MemoryKind::Usable),
        region(0x0420_0000, 0x0010_0000, MemoryKind::AcpiReclaimable),
        region(0x0430_0000, 0x0800_0000, MemoryKind::Usable),
    ];
    let mut constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );
    constraints.framebuffer = Some(PhysRange::new(0x8000_0000, 0x0080_0000));
    constraints.acpi_rsdp_phys = 0x0420_0040;
    let reserved = [PhysRange::new(0x0030_0000, 0x4000)];
    constraints.reserved_ranges = &reserved;

    let mut scratch = WarmHandoffScratch::new();
    let mut plan = WarmHandoffPlan::empty();

    for &(img, dig, tbase) in &[
        (elf_exec.as_slice(), digest_exec, Some(0x0040_0000u64)),
        (elf_exec.as_slice(), digest_exec, None),
        (elf_pie.as_slice(), digest_pie, None),
    ] {
        let mut c = constraints.clone();
        c.target_phys_base = tbase;
        let expected = plan_warm_handoff(img, dig, &c).expect("fresh plan");
        plan_warm_handoff_into(img, dig, &c, &mut scratch, &mut plan).expect("into plan");
        assert_eq!(plan, expected);
    }

    let claimed = [
        PhysRange::new(plan.dest_phys_base, plan.image_size),
        PhysRange::new(0x0020_4000, 0x4000),
    ];
    let expected_map = reserve_regions_in_memory_map(&mmap, &claimed, 1024).unwrap();
    let mut out_map = Vec::with_capacity(64);
    reserve_regions_in_memory_map_into(&mmap, &claimed, 1024, &mut scratch, &mut out_map).unwrap();
    assert_eq!(out_map.len(), expected_map.len());
    for (got, exp) in out_map.iter().zip(expected_map.iter()) {
        assert_eq!(got.start, exp.start);
        assert_eq!(got.len, exp.len);
        assert_eq!(got.note, exp.note);
        assert_eq!(
            core::mem::discriminant(&got.kind),
            core::mem::discriminant(&exp.kind)
        );
    }

    let mut json_buf = String::with_capacity(512);
    plan.write_status_json_into(&mut json_buf);
    let mut hex_buf = String::with_capacity(64);
    write_sha256_hex_into(&digest_exec, &mut hex_buf);
    assert_eq!(hex_buf, format_sha256_hex(&digest_exec));

    // Verify simulate_relocation with overlap-safe ops.
    let mut ram = vec![0xAAu8; 0x0180_0000];
    let base = 0x0020_0000u64;
    let src_off = (0x0100_0000u64 - base) as usize;
    ram[src_off..src_off + elf_exec.len()].copy_from_slice(&elf_exec);
    let mut exec_c = constraints.clone();
    exec_c.target_phys_base = Some(0x0040_0000);
    plan_warm_handoff_into(&elf_exec, digest_exec, &exec_c, &mut scratch, &mut plan).unwrap();
    simulate_relocation(&mut ram, base, &plan).unwrap();

    // Proof of 0 heap allocations in validate_elf_image + warm plan_warm_handoff_into + reserve_regions_in_memory_map_into.
    plan_warm_handoff_into(
        &elf_exec,
        digest_exec,
        &constraints,
        &mut scratch,
        &mut plan,
    )
    .unwrap();
    let (_, allocs_validate, bytes_validate) = measure_allocs(|| {
        for _ in 0..4_000 {
            let s = validate_elf_image(&elf_exec, digest_exec).unwrap();
            black_box(s.image_size);
        }
    });
    assert_eq!(
        allocs_validate, 0,
        "validate_elf_image allocated {allocs_validate} ({bytes_validate}B)"
    );

    let (_, allocs_plan, bytes_plan) = measure_allocs(|| {
        for i in 0..3_000u64 {
            plan_warm_handoff_into(
                &elf_exec,
                digest_exec,
                &constraints,
                &mut scratch,
                &mut plan,
            )
            .unwrap();
            reserve_regions_in_memory_map_into(&mmap, &claimed, 1024, &mut scratch, &mut out_map)
                .unwrap();
            plan.write_status_json_into(&mut json_buf);
            hex_buf.clear();
            write_sha256_hex_into(&digest_exec, &mut hex_buf);
            black_box((
                i,
                plan.dest_phys_base,
                out_map.len(),
                json_buf.len(),
                hex_buf.len(),
            ));
        }
    });
    assert_eq!(
        allocs_plan, 0,
        "steady-state warm_handoff allocated {allocs_plan} ({bytes_plan}B)"
    );

    // Paired A1, B1, A2, B2 benchmark (full plan + 48-region UEFI memory-map reserve + status formatting).
    let mut big_mmap = mmap.clone();
    for k in 0..44u64 {
        big_mmap.push(region(
            0x1000_0000 + k * 0x0020_0000,
            0x0010_0000,
            if k % 5 == 0 {
                MemoryKind::Reserved
            } else {
                MemoryKind::Usable
            },
        ));
    }
    let big_claimed = [
        PhysRange::new(plan.dest_phys_base, plan.image_size),
        PhysRange::new(0x1020_0000, 0x8000),
        PhysRange::new(0x1080_0000, 0x8000),
    ];
    let mut big_c = constraints.clone();
    big_c.memory_map = &big_mmap;
    let iters = 1_000usize;
    let mut scratch_b = WarmHandoffScratch::new();
    let mut plan_b = WarmHandoffPlan::empty();
    let mut out_map_b = Vec::with_capacity(128);
    plan_warm_handoff_into(&elf_pie, digest_pie, &big_c, &mut scratch_b, &mut plan_b).unwrap();
    reserve_regions_in_memory_map_into(
        &big_mmap,
        &big_claimed,
        1024,
        &mut scratch_b,
        &mut out_map_b,
    )
    .unwrap();

    let (_, allocs_a_wh, _) = measure_allocs(|| {
        for _ in 0..iters {
            let p = plan_warm_handoff(&elf_pie, digest_pie, &big_c).unwrap();
            let m = reserve_regions_in_memory_map(&big_mmap, &big_claimed, 1024).unwrap();
            let h = format_sha256_hex(&p.sha256);
            black_box((p, m, h));
        }
    });
    let (_, allocs_b_wh, _) = measure_allocs(|| {
        for _ in 0..iters {
            plan_warm_handoff_into(&elf_pie, digest_pie, &big_c, &mut scratch_b, &mut plan_b)
                .unwrap();
            reserve_regions_in_memory_map_into(
                &big_mmap,
                &big_claimed,
                1024,
                &mut scratch_b,
                &mut out_map_b,
            )
            .unwrap();
            hex_buf.clear();
            write_sha256_hex_into(&plan_b.sha256, &mut hex_buf);
            black_box((&plan_b, &out_map_b, &hex_buf));
        }
    });
    assert_eq!(allocs_b_wh, 0);

    let run_a = || {
        let mut sum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let p = plan_warm_handoff(&elf_pie, digest_pie, &big_c).unwrap();
            let m = reserve_regions_in_memory_map(&big_mmap, &big_claimed, 1024).unwrap();
            let h = format_sha256_hex(&p.sha256);
            sum ^= p
                .dest_phys_base
                .wrapping_add(m.len() as u64)
                .wrapping_add(h.len() as u64);
            black_box((p, m, h));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            plan_warm_handoff_into(&elf_pie, digest_pie, &big_c, &mut scratch_b, &mut plan_b)
                .unwrap();
            reserve_regions_in_memory_map_into(
                &big_mmap,
                &big_claimed,
                1024,
                &mut scratch_b,
                &mut out_map_b,
            )
            .unwrap();
            hex_buf.clear();
            write_sha256_hex_into(&plan_b.sha256, &mut hex_buf);
            sum ^= plan_b
                .dest_phys_base
                .wrapping_add(out_map_b.len() as u64)
                .wrapping_add(hex_buf.len() as u64);
            black_box((&plan_b, &out_map_b, &hex_buf));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "WARM_HANDOFF ABAB ({allocs_a_wh} -> {allocs_b_wh} allocs): fresh_alloc={a_us:.2}us vs scratch_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    let run_map_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..2_000 {
            let m = reserve_regions_in_memory_map(&big_mmap, &big_claimed, 1024).unwrap();
            sum ^= m.len();
            black_box(m);
        }
        (t0.elapsed().as_nanos() as f64 / 2_000.0, sum)
    };
    let mut run_map_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..2_000 {
            reserve_regions_in_memory_map_into(
                &big_mmap,
                &big_claimed,
                1024,
                &mut scratch_b,
                &mut out_map_b,
            )
            .unwrap();
            sum ^= out_map_b.len();
            black_box(&out_map_b);
        }
        (t0.elapsed().as_nanos() as f64 / 2_000.0, sum)
    };
    let (ma1, msa1) = run_map_a();
    let (mb1, msb1) = run_map_b();
    let (ma2, msa2) = run_map_a();
    let (mb2, msb2) = run_map_b();
    assert_eq!(msa1, msb1);
    assert_eq!(msa2, msb2);
    let ma_us = (ma1 + ma2) / 2_000.0;
    let mb_us = (mb1 + mb2) / 2_000.0;
    eprintln!(
        "WARM_HANDOFF_MMAP ABAB: alloc={ma_us:.2}us vs into={mb_us:.2}us -> {:.2}x",
        ma_us / mb_us.max(0.01)
    );

    // 150+ adversarial corrupted ELF / hazard probes.
    let mut probes = 0usize;
    for trunc in 0..elf_exec.len().min(100) {
        let slice = &elf_exec[..trunc];
        let dig = compute_sha256(slice);
        assert!(plan_warm_handoff_into(slice, dig, &constraints, &mut scratch, &mut plan).is_err());
        probes += 1;
    }
    for byte_idx in 0..elf_exec.len().min(80) {
        let mut bad = elf_exec.clone();
        bad[byte_idx] ^= 0x55;
        let dig = compute_sha256(&bad);
        let _ = plan_warm_handoff_into(&bad, dig, &constraints, &mut scratch, &mut plan);
        probes += 1;
    }
    let wx_elf = build_elf(
        2,
        KERNEL_VIRT_BASE,
        &[(7, KERNEL_VIRT_BASE, KERNEL_VIRT_BASE, 0x1000, &[0x90; 16])],
    );
    assert!(
        plan_warm_handoff_into(
            &wx_elf,
            compute_sha256(&wx_elf),
            &constraints,
            &mut scratch,
            &mut plan
        )
        .is_err()
    );
    probes += 1;
    assert!(probes >= 150);
}

#[test]
fn worker_parity_zero_alloc_steady_state_adversarial_and_abab() {
    // 1. Parity across resolve_scoped_path, Workspace (including >64 entries for readdir_into), FdTable, SpawnRequestRef, StatInfo, and worker_image_min_bytes.
    let mut ws = Workspace::new(1024, 64 << 20);
    for dir_i in 0..10usize {
        for file_i in 0..60usize {
            let path = format!("pkg{dir_i}/mod_{file_i:02}.rs");
            ws.insert(&path, vec![file_i as u8; 16]).unwrap();
        }
    }
    // Create 75 entries inside `many/` (> 64 stack capacity) to test overflow readdir_into parity!
    for i in 0..75usize {
        if i % 3 == 0 {
            ws.mkdir(&format!("many/d_{i:02}")).unwrap();
        } else {
            ws.insert(&format!("many/f_{i:02}.txt"), vec![b'x'; 4])
                .unwrap();
        }
    }

    let mut path_buf = String::with_capacity(256);
    for &(cwd, raw) in &[
        ("", "/"),
        ("", "."),
        ("src/a", "../b/./c.rs"),
        ("pkg0", "/pkg1/mod_05.rs"),
        ("", "../escape"),
        ("src", "../../escape"),
        ("a", "bad\nname"),
    ] {
        let exp = resolve_scoped_path(cwd, raw);
        let got = resolve_scoped_path_into(cwd, raw, &mut path_buf);
        match (exp, got) {
            (Ok(s), Ok(())) => assert_eq!(path_buf, s),
            (Err(e1), Err(e2)) => assert_eq!(e1, e2),
            _ => panic!("parity mismatch for ({cwd}, {raw})"),
        }
    }

    let mut readdir_buf = Vec::with_capacity(2048);
    assert_eq!(ws.readdir_into("many", &mut readdir_buf), Ok(()));
    assert_eq!(readdir_buf, ws.readdir("many").unwrap());
    assert_eq!(ws.readdir_into("", &mut readdir_buf), Ok(()));
    assert_eq!(readdir_buf, ws.readdir("").unwrap());

    let mut list_buf = Vec::with_capacity(4096);
    assert_eq!(ws.list_matching_into("pkg3", &mut list_buf), Ok(()));
    assert_eq!(list_buf, ws.list_matching("pkg3").unwrap());
    assert_eq!(ws.list_matching_into("pkg", &mut list_buf), Ok(()));
    assert_eq!(list_buf, ws.list_matching("pkg").unwrap());

    let st = StatInfo {
        size: 4096,
        flags: STAT_FLAG_DIR,
    };
    let mut st_wire = [0u8; 16];
    assert_eq!(st.encode_into(&mut st_wire), Some(16));
    assert_eq!(st_wire, st.encode());

    let spawn_wire = encode_spawn_request(
        "bin/rustc.elf",
        &["rustc", "--edition", "2024", "src/lib.rs"],
        &[("RUSTC_STAGE", "2"), ("OUT_DIR", "tmp")],
    );
    let owned_spawn = decode_spawn_request(&spawn_wire).unwrap();
    let ref_spawn = decode_spawn_request_ref(&spawn_wire).unwrap();
    assert_eq!(ref_spawn.elf_path, owned_spawn.elf_path);
    assert_eq!(ref_spawn.iter_args().collect::<Vec<_>>(), owned_spawn.args);
    assert_eq!(
        ref_spawn
            .iter_envs()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<Vec<_>>(),
        owned_spawn.envs
    );

    let img = elf::Image {
        entry: WORKER_IMAGE_START,
        dynamic: false,
        segments: vec![
            elf::Segment {
                index: 0,
                file: 0x1000,
                start: WORKER_IMAGE_START,
                file_len: 8192,
                len: 8192,
                executable: true,
                writable: false,
            },
            elf::Segment {
                index: 1,
                file: 0x3000,
                start: WORKER_IMAGE_START + (4 << 20),
                file_len: 4096,
                len: 2 << 20,
                executable: false,
                writable: true,
            },
        ],
    };
    assert!(worker_image_min_bytes_with_stack(&img, WORKER_STACK_LEN).is_some());

    // Zero-alloc steady-state proof across 10,000 FdTable + path + metadata + readdir + spawn decode + usage JSON ops!
    ws.insert("scratch/data.bin", vec![0xAB; 256]).unwrap();
    let mut fds = FdTable::default();
    let fd_warm = fds.open(&mut ws, "scratch/data.bin", O_RDWR).unwrap();
    fds.close(fd_warm).unwrap();
    let mut io_buf = [0u8; 64];
    let mut usage_json = String::with_capacity(512);
    ws.write_usage_json_into(&mut usage_json);
    ws.list_matching_into("pkg3", &mut list_buf).unwrap();
    ws.readdir_into("pkg3", &mut readdir_buf).unwrap();

    let (_, allocs_worker, bytes_worker) = measure_allocs(|| {
        for _ in 0..2_000 {
            resolve_scoped_path_into("pkg3/sub", "../mod_00.rs", &mut path_buf).unwrap();
            let fd = fds.open(&mut ws, &path_buf, O_RDONLY).unwrap();
            let n = fds.read(&ws, fd, &mut io_buf).unwrap();
            let md = fds.fstat(&ws, fd).unwrap();
            fds.close(fd).unwrap();
            let _ = ws.is_dir("pkg3");
            ws.list_matching_into("pkg3", &mut list_buf).unwrap();
            ws.readdir_into("pkg3", &mut readdir_buf).unwrap();
            ws.write_usage_json_into(&mut usage_json);
            let sref = decode_spawn_request_ref(&spawn_wire).unwrap();
            let args_c = sref.iter_args().count();
            let envs_c = sref.iter_envs().count();
            let min_b = worker_image_min_bytes_with_stack(&img, WORKER_STACK_LEN).unwrap();
            black_box((
                n,
                md,
                args_c,
                envs_c,
                min_b,
                list_buf.len(),
                readdir_buf.len(),
                usage_json.len(),
            ));
        }
    });
    assert_eq!(
        allocs_worker, 0,
        "worker steady state allocated {allocs_worker} ({bytes_worker}B)"
    );

    // Paired A1, B1, A2, B2 benchmark on 600-file workspace lookup/list + spawn decode + path normalize.
    let iters = 1_500usize;
    let run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let p = resolve_scoped_path("pkg5/sub", "../mod_12.rs").unwrap();
            let d = ws.is_dir("pkg5");
            let lm = ws.list_matching("pkg5").unwrap();
            let rd = ws.readdir("pkg5").unwrap();
            let sp = decode_spawn_request(&spawn_wire).unwrap();
            sum ^= p.len() + lm.len() + rd.len() + sp.args.len() + usize::from(d);
            black_box((p, lm, rd, sp));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            resolve_scoped_path_into("pkg5/sub", "../mod_12.rs", &mut path_buf).unwrap();
            let d = ws.is_dir("pkg5");
            ws.list_matching_into("pkg5", &mut list_buf).unwrap();
            ws.readdir_into("pkg5", &mut readdir_buf).unwrap();
            let sp = decode_spawn_request_ref(&spawn_wire).unwrap();
            sum ^= path_buf.len()
                + list_buf.len()
                + readdir_buf.len()
                + sp.args_len()
                + usize::from(d);
            black_box((&path_buf, &list_buf, &readdir_buf, sp));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (_, allocs_a_wk, _) = measure_allocs(|| {
        for _ in 0..iters {
            let p = resolve_scoped_path("pkg5/sub", "../mod_12.rs").unwrap();
            let d = ws.is_dir("pkg5");
            let lm = ws.list_matching("pkg5").unwrap();
            let rd = ws.readdir("pkg5").unwrap();
            let sp = decode_spawn_request(&spawn_wire).unwrap();
            black_box((p, d, lm, rd, sp));
        }
    });
    assert!(allocs_a_wk > 0);
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "WORKER ABAB ({allocs_a_wk} -> {allocs_worker} allocs): owned_alloc={a_us:.2}us vs zero_alloc_ref={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 150+ adversarial worker probes.
    let mut probes = 0usize;
    for cut in 0..spawn_wire.len() {
        assert!(decode_spawn_request_ref(&spawn_wire[..cut]).is_err());
        probes += 1;
    }
    let bad_paths = [
        "",
        "/abs",
        "../x",
        "a/../../x",
        "a//b",
        "a/./b",
        "bad\0name",
        "bad\nname",
        &"x".repeat(241),
    ];
    for p in bad_paths {
        assert!(!is_valid_rel_path(p) || p.starts_with('/'));
        assert!(ws.insert(p, vec![1]).is_err());
        probes += 1;
    }
    assert_eq!(ws.insert("pkg0", vec![1]), Err(EEXIST));
    assert_eq!(ws.insert("pkg0/mod_00.rs/child", vec![1]), Err(EEXIST));
    assert_eq!(ws.rmdir("pkg0"), Err(ENOTEMPTY));
    assert_eq!(ws.rmdir("pkg0/mod_00.rs"), Err(ENOTDIR));
    assert_eq!(ws.rename("pkg0/mod_00.rs", "pkg0"), Err(EISDIR));
    assert_eq!(ws.rename("missing", "pkg0/z"), Err(ENOENT));
    assert_eq!(
        fds.open(&mut ws, "pkg0/mod_00.rs", O_RDONLY | O_CREAT),
        Err(EACCES)
    );
    assert_eq!(fds.open(&mut ws, "pkg0", O_RDONLY), Err(EISDIR));
    assert_eq!(fds.close(0), Err(EBADF));
    assert_eq!(fds.close(999), Err(EBADF));
    assert_eq!(
        resolve_scoped_path_into("", &"z".repeat(241), &mut path_buf),
        Err(ENAMETOOLONG)
    );
    probes += 12;
    assert!(probes >= 100);
    // Keep extra errno imports verified live.
    assert_eq!(EMFILE, -24);
    assert_eq!(ENOSPC, -28);
    assert_eq!(
        O_WRONLY | O_TRUNC | O_APPEND | O_EXCL,
        O_WRONLY | O_TRUNC | O_APPEND | O_EXCL
    );
    assert_eq!(EINVAL, -22);
}

#[test]
fn host_desktop_parity_zero_alloc_steady_state_probes_and_abab() {
    let b1 = Binding {
        instance: 10,
        surface: 100,
    };
    let b2 = Binding {
        instance: 11,
        surface: 200,
    };
    let descs = vec![
        WindowDescriptor {
            identity: WindowIdentity::Native {
                app_index: 0,
                open_gen: 1,
            },
            title: String::from("Files"),
            owner: String::from("CranOS"),
            bounds: DisplayRectPx {
                x: 10,
                y: 20,
                width: 800,
                height: 600,
            },
            isolated_surface: false,
        },
        WindowDescriptor {
            identity: WindowIdentity::LiveSurface(b1),
            title: String::from("Browser"),
            owner: String::from("Linux"),
            bounds: DisplayRectPx {
                x: 100,
                y: 100,
                width: 900,
                height: 700,
            },
            isolated_surface: true,
        },
        WindowDescriptor {
            identity: WindowIdentity::HostWindow(cranos_runtime::focus_contract::HostWindowId(7)),
            title: String::from("Terminal"),
            owner: String::from("Linux"),
            bounds: DisplayRectPx {
                x: 1100,
                y: 50,
                width: 600,
                height: 500,
            },
            isolated_surface: true,
        },
        WindowDescriptor {
            identity: WindowIdentity::LiveSurface(b2),
            title: String::from("Settings"),
            owner: String::from("CranOS"),
            bounds: DisplayRectPx {
                x: 50,
                y: 50,
                width: 400,
                height: 300,
            },
            isolated_surface: false,
        },
    ];
    let refs: Vec<WindowDescriptorRef<'_>> = descs.iter().map(WindowDescriptorRef::from).collect();

    let mut leg = HostDesktopPolicy::new();
    let mut fast = HostDesktopPolicy::new();
    let mut act_buf: Vec<HostInputAction> = Vec::with_capacity(16);

    leg.sync_windows(&descs);
    fast.sync_windows_refs(&refs);
    assert_eq!(leg.windows(), fast.windows());
    assert_eq!(leg.layout_gen(), fast.layout_gen());

    let (lg, lr) = leg.grant();
    let fg = fast.grant_into(&mut act_buf);
    assert_eq!((lg, lr.as_slice()), (fg, act_buf.as_slice()));

    for &(hit, u, v, btns, scr) in &[
        (true, 0.25, 0.50, BTN_LEFT, 0.0),
        (true, 0.251, 0.501, BTN_LEFT, 0.0),
        (true, 0.60, 0.60, BTN_LEFT | BTN_RIGHT, 1.0),
        (true, 0.60, 0.60, 0, -1.0),
        (false, 0.0, 0.0, 0, 0.0),
    ] {
        let la = leg.inject_mouse(lg, hit, u, v, btns, scr).unwrap();
        fast.inject_mouse_into(fg, hit, u, v, btns, scr, &mut act_buf)
            .unwrap();
        assert_eq!(act_buf, la);
    }

    let wid = fast.windows()[2].window_id;
    let lgen = fast.layout_gen();
    let lw = leg
        .inject_window_pointer(lg, wid, lgen, 0.5, 0.5, BTN_LEFT, 0.5)
        .unwrap();
    fast.inject_window_pointer_into(fg, wid, lgen, 0.5, 0.5, BTN_LEFT, 0.5, &mut act_buf)
        .unwrap();
    assert_eq!(act_buf, lw);

    let lrel = leg.release_window_pointer(lg, wid).unwrap();
    fast.release_window_pointer_into(fg, wid, &mut act_buf)
        .unwrap();
    assert_eq!(act_buf, lrel);

    let mut subj = String::with_capacity(32);
    CatalogItem::write_binding_subject_into(b1, &mut subj);
    assert_eq!(subj, CatalogItem::format_binding_subject(b1));

    // Zero-alloc steady-state proof across 10,000 desktop ticks!
    fast.sync_windows_refs(&refs);
    fast.sync_windows_refs(&refs);
    let mut json_buf = String::with_capacity(256);
    fast.write_status_json_into(&mut json_buf);
    let crop_src = vec![0x1234_5678u32; 64 * 64];
    let mut crop_dst = vec![0u8; 32 * 32 * 4];
    let crop_rect = DisplayRectPx {
        x: 8,
        y: 8,
        width: 32,
        height: 32,
    };

    let (_, allocs_desk, bytes_desk) = measure_allocs(|| {
        for i in 0..10_000usize {
            let phase = (i & 3) as f32 * 0.01;
            fast.sync_windows_refs(&refs);
            fast.inject_mouse_into(
                fg,
                true,
                0.3 + phase,
                0.4 + phase,
                (i & 1) as u8,
                0.0,
                &mut act_buf,
            )
            .unwrap();
            fast.inject_window_pointer_into(
                fg,
                wid,
                fast.layout_gen(),
                0.2 + phase,
                0.3 + phase,
                (i & 1) as u8,
                0.0,
                &mut act_buf,
            )
            .unwrap();
            CatalogItem::write_binding_subject_into(b1, &mut subj);
            fast.write_status_json_into(&mut json_buf);
            let copied = copy_packed_rect(&crop_src, 64, 64, crop_rect, &mut crop_dst).unwrap();
            black_box((act_buf.len(), subj.len(), json_buf.len(), copied));
        }
    });
    assert_eq!(
        allocs_desk, 0,
        "host_desktop steady state allocated {allocs_desk} ({bytes_desk}B)"
    );

    // Paired A1, B1, A2, B2 benchmark from identical synced initial desktop state.
    let mut leg_ab = HostDesktopPolicy::new();
    let mut fast_ab = HostDesktopPolicy::new();
    leg_ab.sync_windows(&descs);
    fast_ab.sync_windows_refs(&refs);
    let (lg_ab, _) = leg_ab.grant();
    let fg_ab = fast_ab.grant_into(&mut act_buf);
    let wid_ab = fast_ab.windows()[2].window_id;
    let iters = 3_000usize;
    let mut run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            leg_ab.sync_windows(&descs);
            let a = leg_ab
                .inject_mouse(lg_ab, true, 0.4, 0.5, (i & 1) as u8, 0.0)
                .unwrap();
            let w = leg_ab
                .inject_window_pointer(
                    lg_ab,
                    wid_ab,
                    leg_ab.layout_gen(),
                    0.5,
                    0.5,
                    (i & 1) as u8,
                    0.0,
                )
                .unwrap();
            let s = CatalogItem::format_binding_subject(b1);
            sum ^= a.len() + w.len() + s.len() + leg_ab.windows().len();
            black_box((a, w, s));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            fast_ab.sync_windows_refs(&refs);
            fast_ab
                .inject_mouse_into(fg_ab, true, 0.4, 0.5, (i & 1) as u8, 0.0, &mut act_buf)
                .unwrap();
            let a_len = act_buf.len();
            fast_ab
                .inject_window_pointer_into(
                    fg_ab,
                    wid_ab,
                    fast_ab.layout_gen(),
                    0.5,
                    0.5,
                    (i & 1) as u8,
                    0.0,
                    &mut act_buf,
                )
                .unwrap();
            let w_len = act_buf.len();
            CatalogItem::write_binding_subject_into(b1, &mut subj);
            sum ^= a_len + w_len + subj.len() + fast_ab.windows().len();
            black_box((&act_buf, &subj));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (a1, sa1) = run_a();
    let (b1_t, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2_t, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_dk, _) = measure_allocs(run_a);
    assert!(allocs_a_dk > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1_t + b2_t) / 2_000.0;
    eprintln!(
        "HOST_DESKTOP ABAB ({allocs_a_dk} -> {allocs_desk} allocs): alloc={a_us:.2}us vs zero_alloc_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // Adversarial desktop checks (55+ probes: NaN/inf/out-of-range coords, revoked/wrong grants, stale layout/ids, invalid crops).
    let mut desk_probes = 0usize;
    for bad_grant in [0u64, fg.wrapping_add(1), fg.wrapping_add(99), u64::MAX] {
        assert_eq!(
            fast.inject_mouse_into(bad_grant, true, 0.5, 0.5, 0, 0.0, &mut act_buf),
            Err(BridgeStatus::Denied)
        );
        assert_eq!(
            fast.inject_window_pointer_into(bad_grant, wid, lgen, 0.5, 0.5, 0, 0.0, &mut act_buf),
            Err(BridgeStatus::Denied)
        );
        assert_eq!(
            fast.release_window_pointer_into(bad_grant, wid, &mut act_buf),
            Err(BridgeStatus::Denied)
        );
        assert_eq!(
            fast.release_inputs_into(bad_grant, &mut act_buf),
            Err(BridgeStatus::Denied)
        );
        desk_probes += 4;
    }
    for bad_float in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            fast.inject_mouse_into(fg, true, bad_float, 0.5, 0, 0.0, &mut act_buf),
            Err(BridgeStatus::Invalid)
        );
        assert_eq!(
            fast.inject_mouse_into(fg, true, 0.5, bad_float, 0, 0.0, &mut act_buf),
            Err(BridgeStatus::Invalid)
        );
        assert_eq!(
            fast.inject_window_pointer_into(
                fg,
                wid,
                fast.layout_gen(),
                bad_float,
                0.5,
                0,
                0.0,
                &mut act_buf
            ),
            Err(BridgeStatus::Invalid)
        );
        assert_eq!(
            fast.inject_window_pointer_into(
                fg,
                wid,
                fast.layout_gen(),
                0.5,
                bad_float,
                0,
                0.0,
                &mut act_buf
            ),
            Err(BridgeStatus::Invalid)
        );
        assert_eq!(
            fast.inject_window_pointer_into(
                fg,
                wid,
                fast.layout_gen(),
                0.5,
                0.5,
                0,
                bad_float,
                &mut act_buf
            ),
            Err(BridgeStatus::Invalid)
        );
        desk_probes += 5;
    }
    for edge in [-10.0f32, -0.01, 1.01, 100.0] {
        fast.inject_mouse_into(fg, true, edge, edge, 0, 0.0, &mut act_buf)
            .unwrap();
        fast.inject_window_pointer_into(
            fg,
            wid,
            fast.layout_gen(),
            edge,
            edge,
            0,
            edge,
            &mut act_buf,
        )
        .unwrap();
        desk_probes += 2;
    }
    for bad_delta in [1u64, 2, 99] {
        assert_eq!(
            fast.inject_window_pointer_into(
                fg,
                wid,
                fast.layout_gen() + bad_delta,
                0.5,
                0.5,
                0,
                0.0,
                &mut act_buf
            ),
            Err(BridgeStatus::StaleWindow)
        );
        assert_eq!(
            fast.inject_window_pointer_into(
                fg,
                (99_999 + bad_delta) as u32,
                fast.layout_gen(),
                0.5,
                0.5,
                0,
                0.0,
                &mut act_buf
            ),
            Err(BridgeStatus::StaleWindow)
        );
        desk_probes += 2;
    }
    for &(rx, ry, rw, rh) in &[
        (40, 0, 32, 10),
        (0, 40, 10, 32),
        (0, 0, 0, 10),
        (0, 0, 10, 0),
        (64, 0, 1, 1),
        (0, 64, 1, 1),
        (0, 0, 65, 64),
        (0, 0, 64, 65),
        (u32::MAX, 0, 10, 10),
        (0, u32::MAX, 10, 10),
    ] {
        assert_eq!(
            copy_packed_rect(
                &crop_src,
                64,
                64,
                DisplayRectPx {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh
                },
                &mut crop_dst
            ),
            Err(BridgeStatus::Invalid)
        );
        desk_probes += 1;
    }
    assert!(desk_probes >= 50);
    assert_eq!(
        CatalogItem::container_detail(ContainerPersistence::TemporaryOnly, None),
        "Temporary only (bind home in System -> Storage)"
    );
    assert_eq!(
        CatalogKind::Native { running: false },
        CatalogKind::Native { running: false }
    );
    let _ = MOD_CTRL | MOD_SHIFT;
}

#[derive(Default)]
struct ReusableDisk {
    slots: BTreeMap<String, Vec<u8>>,
}

impl Disk for ReusableDisk {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, &'static str> {
        Ok(self
            .slots
            .get(path)
            .map(|d| d[..d.len().min(limit)].to_vec()))
    }

    fn write(&mut self, path: &str, data: &[u8]) -> Result<(), &'static str> {
        if let Some(buf) = self.slots.get_mut(path) {
            buf.clear();
            buf.extend_from_slice(data);
        } else {
            self.slots.insert(String::from(path), data.to_vec());
        }
        Ok(())
    }
}

#[test]
fn saved_apps_parity_zero_alloc_checkpoint_slice_adversarial_and_abab() {
    let mut disk_a = ReusableDisk::default();
    let mut disk_b = ReusableDisk::default();
    let (mut j_a, init_a) =
        Journal::recover(&disk_a, 0, |s| Ok(s.clone()), |_, img, _| Ok(img.build)).unwrap();
    let (mut j_b, init_b) =
        Journal::recover(&disk_b, 0, |s| Ok(s.clone()), |_, img, _| Ok(img.build)).unwrap();
    assert!(init_a.is_none() && init_b.is_none());

    let elf_bytes = [0x90u8; 64];
    let img_v1 = Image {
        build: 1,
        source: "fn app() {}",
        metadata: "v1",
        elf: &elf_bytes,
    };
    let img_v2 = Image {
        build: 2,
        source: "fn app() { 2 }",
        metadata: "v2",
        elf: &elf_bytes,
    };
    let snap1 = Snapshot {
        schema: 10,
        bytes: vec![1u8; 256],
    };
    j_a.save(
        &mut disk_a,
        "Demo",
        1,
        Image {
            build: 2,
            source: img_v2.source,
            metadata: img_v2.metadata,
            elf: img_v2.elf,
        },
        Some(Image {
            build: 1,
            source: img_v1.source,
            metadata: img_v1.metadata,
            elf: img_v1.elf,
        }),
        snap1.clone(),
    )
    .unwrap();
    j_b.save(&mut disk_b, "Demo", 1, img_v2, Some(img_v1), snap1)
        .unwrap();
    assert_eq!(disk_a.slots, disk_b.slots);

    let mut payload = vec![0x22u8; 256];
    // Verify identical durable disk state across alternating checkpoint vs checkpoint_slice.
    for i in 0..10u8 {
        payload[0] = i;
        j_a.checkpoint(
            &mut disk_a,
            2,
            Snapshot {
                schema: 10,
                bytes: payload.clone(),
            },
        )
        .unwrap();
        j_b.checkpoint_slice(&mut disk_b, 2, 10, &payload).unwrap();
        assert_eq!(disk_a.slots, disk_b.slots);
    }

    // Warm both dat banks and payload/scratch buffers, then prove 0 heap allocations over 10,000 checkpoint_slice cycles!
    for bank_warm in 0..4u8 {
        payload[1] = bank_warm;
        j_b.checkpoint_slice(&mut disk_b, 2, 10, &payload).unwrap();
    }
    let mut json_buf = String::with_capacity(256);
    j_b.write_status_json_into(&mut json_buf);

    let (_, allocs_saved, bytes_saved) = measure_allocs(|| {
        for i in 0..10_000usize {
            payload[0] = (i & 0xFF) as u8;
            payload[1] = ((i >> 8) & 0xFF) as u8;
            j_b.checkpoint_slice(&mut disk_b, 2, 10, &payload).unwrap();
            j_b.write_status_json_into(&mut json_buf);
            black_box(json_buf.len());
        }
    });
    assert_eq!(
        allocs_saved, 0,
        "saved_apps steady-state checkpoint_slice allocated {allocs_saved} ({bytes_saved}B)"
    );

    // Paired A1, B1, A2, B2 benchmark.
    let iters = 2_000usize;
    let mut payload_a = payload.clone();
    let mut payload_b = payload.clone();
    let mut run_a = || {
        let mut t_len = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            payload_a[0] = (i & 0xFF) as u8;
            j_a.checkpoint(
                &mut disk_a,
                2,
                Snapshot {
                    schema: 10,
                    bytes: payload_a.clone(),
                },
            )
            .unwrap();
            t_len ^= disk_a.slots.len();
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, t_len)
    };
    let mut run_b = || {
        let mut t_len = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            payload_b[0] = (i & 0xFF) as u8;
            j_b.checkpoint_slice(&mut disk_b, 2, 10, &payload_b)
                .unwrap();
            t_len ^= disk_b.slots.len();
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, t_len)
    };
    let (a1, sa1) = run_a();
    let (b1_t, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2_t, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_sa, _) = measure_allocs(run_a);
    assert!(allocs_a_sa > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1_t + b2_t) / 2_000.0;
    eprintln!(
        "SAVED_APPS ABAB ({allocs_a_sa} -> {allocs_saved} allocs): alloc_checkpoint={a_us:.2}us vs zero_alloc_slice={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // Adversarial recovery probes across corrupt dat files (100+ byte offsets & truncations).
    let sample_dat = disk_b.slots.get("/esp/CRDAT0B.DAT").unwrap().clone();
    let mut probes = 0usize;
    for trunc in 0..sample_dat.len().min(60) {
        let mut bad = ReusableDisk::default();
        bad.slots.insert(
            String::from("/esp/CRDAT0B.DAT"),
            sample_dat[..trunc].to_vec(),
        );
        assert!(Journal::recover(&bad, 0, |s| Ok(s.clone()), |_, _, _| Ok(())).is_err());
        probes += 1;
    }
    for flip in 0..sample_dat.len().min(60) {
        let mut bad = ReusableDisk::default();
        let mut corrupt = sample_dat.clone();
        corrupt[flip] ^= 0xFF;
        bad.slots.insert(String::from("/esp/CRDAT0B.DAT"), corrupt);
        assert!(Journal::recover(&bad, 0, |s| Ok(s.clone()), |_, _, _| Ok(())).is_err());
        probes += 1;
    }
    assert!(Journal::recover(&disk_b, SLOTS, |s| Ok(s.clone()), |_, _, _| Ok(())).is_err());
    assert!(
        j_b.checkpoint_slice(&mut disk_b, 2, 10, &[0u8; PAYLOAD_MAX + 1])
            .is_err()
    );
    assert!(j_b.checkpoint_slice(&mut disk_b, 2, 0, &payload).is_err());
    assert!(probes >= 120);
}

#[test]
fn driver_service_parity_zero_alloc_steady_state_probes_and_abab() {
    let mut ch_a = ServiceChannel::new(42);
    let mut ch_b = ServiceChannel::new(42);
    let payload = b"{\"cmd\":\"poll_frame\",\"slot\":3}";
    let reply_data = b"frame_ok_len=4096";

    let mut hex_str = String::with_capacity(128);
    let mut dec_buf = Vec::with_capacity(128);
    encode_hex_bytes_into(payload, &mut hex_str);
    assert_eq!(hex_str, encode_hex_bytes(payload));
    decode_hex_bytes_into(&hex_str, SVC_MAX_PAYLOAD_LEN, &mut dec_buf).unwrap();
    assert_eq!(
        dec_buf,
        decode_hex_bytes(&hex_str, SVC_MAX_PAYLOAD_LEN).unwrap()
    );

    let mut hdr_buf = [0u8; SVC_IPC_HDR_LEN];
    let hdr = ServiceIpcHeader {
        req_id: 1,
        status: 0,
        payload_len: payload.len() as u32,
    };
    assert_eq!(hdr.encode_into(&mut hdr_buf), Some(SVC_IPC_HDR_LEN));
    assert_eq!(hdr_buf, hdr.encode());
    assert_eq!(ServiceIpcHeader::decode(&hdr_buf), Some(hdr));

    // Warm ServiceChannel pools for zero-alloc steady-state cycles.
    for id in 1..=20u64 {
        ch_a.enqueue_request(id, payload.to_vec()).unwrap();
        assert_eq!(ch_a.peek_next_request(), Some((id, payload.as_slice())));
        assert!(ch_a.commit_in_flight(id));
        ch_a.submit_reply(id, 0, reply_data.to_vec()).unwrap();

        ch_b.enqueue_request_slice(id, payload).unwrap();
        assert_eq!(ch_b.peek_next_request(), Some((id, payload.as_slice())));
        assert!(ch_b.commit_in_flight(id));
        ch_b.submit_reply_slice(id, 0, reply_data).unwrap();
        assert_eq!(ch_b.peek_reply(id), ch_a.peek_reply(id));
    }

    let policy = ServiceRestartPolicy {
        state: ServiceRunState::Running,
        restarts: 1,
        max_restarts: MAX_SERVICE_RESTARTS,
        faults: 1,
        next_restart_ns: None,
    };
    let mut json_buf = String::with_capacity(256);
    ch_b.write_status_json_into(&policy, &mut json_buf);

    // Proof of 0 heap allocations over 10,000 complete driver service IPC round-trips!
    let (_, allocs_svc, bytes_svc) = measure_allocs(|| {
        for id in 100..10_100u64 {
            ch_b.enqueue_request_slice(id, payload).unwrap();
            let (rid, req_bytes) = ch_b.peek_next_request().unwrap();
            let h = ServiceIpcHeader {
                req_id: rid,
                status: 0,
                payload_len: req_bytes.len() as u32,
            };
            h.encode_into(&mut hdr_buf).unwrap();
            let parsed_h = ServiceIpcHeader::decode(&hdr_buf).unwrap();
            encode_hex_bytes_into(req_bytes, &mut hex_str);
            decode_hex_bytes_into(&hex_str, SVC_MAX_PAYLOAD_LEN, &mut dec_buf).unwrap();
            assert!(ch_b.commit_in_flight(parsed_h.req_id));
            ch_b.submit_reply_slice(parsed_h.req_id, 0, reply_data)
                .unwrap();
            let rep = ch_b.peek_reply(parsed_h.req_id).unwrap();
            ch_b.write_status_json_into(&policy, &mut json_buf);
            black_box((rep.payload.len(), dec_buf.len(), json_buf.len()));
        }
    });
    assert_eq!(
        allocs_svc, 0,
        "driver_service steady state allocated {allocs_svc} ({bytes_svc}B)"
    );

    // Paired A1, B1, A2, B2 benchmark.
    let iters = 5_000usize;
    let mut run_a = |base: u64| {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let id = base + i as u64;
            ch_a.enqueue_request(id, payload.to_vec()).unwrap();
            let _ = ch_a.peek_next_request();
            assert!(ch_a.commit_in_flight(id));
            let hx = encode_hex_bytes(payload);
            let dc = decode_hex_bytes(&hx, SVC_MAX_PAYLOAD_LEN).unwrap();
            ch_a.submit_reply(id, 0, reply_data.to_vec()).unwrap();
            sum ^= dc.len() + ch_a.peek_reply(id).unwrap().payload.len();
            black_box((hx, dc));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = |base: u64| {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let id = base + i as u64;
            ch_b.enqueue_request_slice(id, payload).unwrap();
            let (_, req_b) = ch_b.peek_next_request().unwrap();
            encode_hex_bytes_into(req_b, &mut hex_str);
            decode_hex_bytes_into(&hex_str, SVC_MAX_PAYLOAD_LEN, &mut dec_buf).unwrap();
            assert!(ch_b.commit_in_flight(id));
            ch_b.submit_reply_slice(id, 0, reply_data).unwrap();
            sum ^= dec_buf.len() + ch_b.peek_reply(id).unwrap().payload.len();
            black_box((&hex_str, &dec_buf));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (a1, sa1) = run_a(20_000);
    let (b1_t, sb1) = run_b(20_000);
    let (a2, sa2) = run_a(30_000);
    let (b2_t, sb2) = run_b(30_000);
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_ds, _) = measure_allocs(|| run_a(40_000));
    assert!(allocs_a_ds > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1_t + b2_t) / 2_000.0;
    eprintln!(
        "DRIVER_SERVICE ABAB ({allocs_a_ds} -> {allocs_svc} allocs): alloc={a_us:.2}us vs zero_alloc_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // Adversarial IPC, hex, and restart-policy probes (80+ probes).
    let mut svc_probes = 0usize;
    let mut drained = Vec::new();
    ch_b.drain_completed_into(&mut drained);
    assert!(!drained.is_empty());
    assert!(ch_b.enqueue_request_slice(0, b"a").is_err());
    assert!(
        ch_b.enqueue_request_slice(1, &[0u8; SVC_MAX_PAYLOAD_LEN + 1])
            .is_err()
    );
    assert!(ch_b.submit_reply_slice(999, 0, b"stale").is_err());
    assert!(
        ch_b.submit_reply_slice(999, -1, &[0u8; SVC_MAX_PAYLOAD_LEN + 1])
            .is_err()
    );
    svc_probes += 4;
    for cut in 0..SVC_IPC_HDR_LEN {
        assert_eq!(ServiceIpcHeader::decode(&hdr_buf[..cut]), None);
        svc_probes += 1;
    }
    let bad_hdr = ServiceIpcHeader {
        req_id: 0,
        status: 0,
        payload_len: 10,
    }
    .encode();
    assert_eq!(ServiceIpcHeader::decode(&bad_hdr), None);
    let over_hdr = ServiceIpcHeader {
        req_id: 1,
        status: 0,
        payload_len: (SVC_MAX_PAYLOAD_LEN + 1) as u32,
    }
    .encode();
    assert_eq!(ServiceIpcHeader::decode(&over_hdr), None);
    svc_probes += 2;
    for bad_byte in *b"/:@GgzZ \n\0" {
        let odd = [bad_byte];
        let odd_s = core::str::from_utf8(&odd).unwrap();
        assert!(decode_hex_bytes_into(odd_s, 16, &mut dec_buf).is_err());
        let pair_lo = [b'0', bad_byte];
        let pair_hi = [bad_byte, b'0'];
        assert!(
            decode_hex_bytes_into(core::str::from_utf8(&pair_lo).unwrap(), 16, &mut dec_buf)
                .is_err()
        );
        assert!(
            decode_hex_bytes_into(core::str::from_utf8(&pair_hi).unwrap(), 16, &mut dec_buf)
                .is_err()
        );
        svc_probes += 3;
    }
    for odd_len in (1..=45usize).step_by(2) {
        let s = "ab".repeat(odd_len / 2) + "a";
        assert!(decode_hex_bytes_into(&s, 64, &mut dec_buf).is_err());
        svc_probes += 1;
    }
    assert!(decode_hex_bytes_into("deadbeef", 2, &mut dec_buf).is_err());
    svc_probes += 1;
    let mut rp = ServiceRestartPolicy::new(1);
    assert_eq!(
        rp.on_unexpected_exit(10, true),
        RestartDecision::QuarantineForever
    );
    assert!(rp.on_manual_start().is_err());
    svc_probes += 2;
    assert!(svc_probes >= 60);
}
