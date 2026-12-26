use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::cow_snapshot_pool::{
    AccessMode, CowPoolError, CowSnapshotPool, DeterministicNvmeStore, Gfn, PAGE_SIZE_4K,
    PAGES_PER_2M, SnapshotBaseDescriptor, SnapshotBaseId, SnapshotGuestKind,
};
use cranos_runtime::gpu_vas::{
    GPU_VA_DEFAULT_BASE, GPU_VA_RESERVED_PDES, GPU_VA_RESERVED_SIZE, GpuAccessKind, GpuClientId,
    GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasConfig,
    GpuVasError, GpuVasHandle, GpuVasId, GpuVasManager, TlbInvalidateTicket, TuringDualPde,
    TuringPde, TuringPte,
};
use cranos_runtime::storage_service::{
    CLAIMED_WRITE, FsKind, PartitionDesc, StorageLeaseTable, VIRTIO_BLK_ID_BYTES, parts_from_bytes,
    parts_from_bytes_into, parts_to_bytes, parts_to_bytes_into,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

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

fn make_base_desc(id: u64, kind: SnapshotGuestKind, hot_count: u64) -> SnapshotBaseDescriptor {
    SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(id),
        guest_kind: kind,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: (0..hot_count).map(Gfn).collect(),
        digest_sha256: [(id as u8).wrapping_mul(37).max(1); 32],
    }
}

fn make_part(vol: &str, disk: usize, start: u64, len: u64, fs: FsKind) -> PartitionDesc {
    PartitionDesc {
        vol_name: String::from(vol),
        disk_idx: disk,
        part_num: 1,
        byte_start: start,
        byte_len: len,
        sector_size: 512,
        fs_kind: fs,
        is_esp: false,
        writable_backing: disk == 0,
        volume_id: Vec::new(),
    }
}

fn make_extents(disk_start: u64, count: usize) -> Vec<PhysicalExtent> {
    let mut out = Vec::with_capacity(count);
    let mut log_start = 0u64;
    for i in 0..count {
        let len = 4096u64 * ((i % 4) as u64 + 1);
        out.push(PhysicalExtent {
            log_start,
            phys_start: disk_start + ((i as u64) * 8 + 1) * 4096,
            len,
        });
        log_start += len;
    }
    out
}

#[test]
#[ignore]
fn bench_pool_vas_storage_hotpaths() {
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;

    // --- C1: CowSnapshotPool resolve_read cache-hit steady state ---
    let mut pool_c1 = CowSnapshotPool::new(128).unwrap();
    let store = DeterministicNvmeStore::new();
    let base1 = SnapshotBaseId(1);
    pool_c1
        .register_base(make_base_desc(1, SnapshotGuestKind::LinuxBase, 64))
        .unwrap();
    pool_c1.prefetch_working_set(base1, 64, &store).unwrap();
    let mut forks_c1 = Vec::new();
    for _ in 0..8 {
        forks_c1.push(pool_c1.fork_from_base(base1).unwrap());
    }
    for (i, &f) in forks_c1.iter().enumerate() {
        for p in 0..2u64 {
            pool_c1
                .write_page_slice(f, Gfn(64 + p), 0, &[i as u8; 16], &store)
                .unwrap();
        }
    }
    let t0 = Instant::now();
    let (res_c1, alloc_c1) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..20_000usize {
            let f = forks_c1[i & 7];
            let gfn = if (i & 3) == 0 {
                Gfn(64 + ((i as u64 >> 3) & 1))
            } else {
                Gfn((i as u64) & 63)
            };
            let m = pool_c1.resolve_read(f, gfn, &store).unwrap();
            acc ^= m.host_frame.0;
        }
        acc
    });
    let dt_c1 = t0.elapsed();
    black_box(res_c1);
    println!(
        "BENCH cow_c1_resolve_read_20k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c1.as_micros(),
        dt_c1.as_nanos() as f64 / 20_000.0,
        alloc_c1.0,
        alloc_c1.1,
        alloc_c1.2
    );

    // --- C1b: CowSnapshotPool read_page full 4 KiB reads ---
    let mut c1b_buf = [0u8; PAGE_SIZE_4K];
    let t0 = Instant::now();
    let (res_c1b, alloc_c1b) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..5_000usize {
            let f = forks_c1[i & 7];
            let gfn = Gfn((i as u64) & 63);
            let (m, page) = pool_c1.read_page(f, gfn, &store).unwrap();
            c1b_buf[0] = page[0];
            acc ^= m.host_frame.0 ^ (c1b_buf[0] as u64);
        }
        acc
    });
    let dt_c1b = t0.elapsed();
    black_box(res_c1b);
    println!(
        "BENCH cow_c1b_read_page_5k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c1b.as_micros(),
        dt_c1b.as_nanos() as f64 / 5_000.0,
        alloc_c1b.0,
        alloc_c1b.1,
        alloc_c1b.2
    );

    let t0 = Instant::now();
    let (res_c1b_into, alloc_c1b_into) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..5_000usize {
            let f = forks_c1[i & 7];
            let gfn = Gfn((i as u64) & 63);
            let m = pool_c1
                .read_page_into(f, gfn, &store, &mut c1b_buf)
                .unwrap();
            acc ^= m.host_frame.0 ^ (c1b_buf[0] as u64);
        }
        acc
    });
    let dt_c1b_into = t0.elapsed();
    black_box(res_c1b_into);
    println!(
        "BENCH cow_c1b_read_page_into_5k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c1b_into.as_micros(),
        dt_c1b_into.as_nanos() as f64 / 5_000.0,
        alloc_c1b_into.0,
        alloc_c1b_into.1,
        alloc_c1b_into.2
    );

    // --- C2: CowSnapshotPool LRU eviction + NVMe demand load under capacity pressure ---
    let mut pool_c2 = CowSnapshotPool::new(64).unwrap();
    pool_c2
        .register_base(make_base_desc(1, SnapshotGuestKind::LinuxBase, 64))
        .unwrap();
    let f_c2 = pool_c2.fork_from_base(base1).unwrap();
    for g in 0..64u64 {
        let _ = pool_c2.resolve_read(f_c2, Gfn(g), &store).unwrap();
    }
    let t0 = Instant::now();
    let (res_c2, alloc_c2) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..5_000u64 {
            let g = Gfn((i * 17) % 256);
            let m = pool_c2.resolve_read(f_c2, g, &store).unwrap();
            acc ^= m.host_frame.0;
        }
        acc
    });
    let dt_c2 = t0.elapsed();
    black_box(res_c2);
    println!(
        "BENCH cow_c2_lru_evict_5k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c2.as_micros(),
        dt_c2.as_nanos() as f64 / 5_000.0,
        alloc_c2.0,
        alloc_c2.1,
        alloc_c2.2
    );

    // --- C3: CowSnapshotPool fork + 8 CoW writes + telemetry + destroy churn ---
    let mut pool_c3 = CowSnapshotPool::new(128).unwrap();
    pool_c3
        .register_base(make_base_desc(1, SnapshotGuestKind::LinuxBase, 64))
        .unwrap();
    pool_c3.prefetch_working_set(base1, 64, &store).unwrap();
    let warm_f = pool_c3.fork_from_base(base1).unwrap();
    for p in 0..8u64 {
        pool_c3
            .write_page_slice(warm_f, Gfn(p), 0, &[0xAA; 16], &store)
            .unwrap();
    }
    pool_c3.destroy_fork(warm_f).unwrap();
    let t0 = Instant::now();
    let (res_c3, alloc_c3) = measure_allocs(|| {
        let mut acc = 0u64;
        for cycle in 0..1_000u64 {
            let fid = pool_c3.fork_from_base(base1).unwrap();
            for p in 0..8u64 {
                let m = pool_c3
                    .write_page_slice(fid, Gfn(p), 0, &[(cycle as u8); 16], &store)
                    .unwrap();
                acc ^= m.host_frame.0;
            }
            let tel = pool_c3.telemetry();
            acc ^= tel.logical_mapped_frames;
            let rep = pool_c3.destroy_fork(fid).unwrap();
            acc ^= rep.reclaimed_private_frames as u64;
        }
        acc
    });
    let dt_c3 = t0.elapsed();
    black_box(res_c3);
    println!(
        "BENCH cow_c3_fork_write_destroy_1k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c3.as_micros(),
        dt_c3.as_nanos() as f64 / 1_000.0,
        alloc_c3.0,
        alloc_c3.1,
        alloc_c3.2
    );

    // --- C4: CowSnapshotPool prefetch + telemetry across 16 forks ---
    let mut pool_c4 = CowSnapshotPool::new(512).unwrap();
    pool_c4
        .register_base(make_base_desc(1, SnapshotGuestKind::LinuxBase, 256))
        .unwrap();
    pool_c4.prefetch_working_set(base1, 256, &store).unwrap();
    for i in 0..16u64 {
        let fid = pool_c4.fork_from_base(base1).unwrap();
        for p in 0..8u64 {
            pool_c4
                .write_page_slice(fid, Gfn(p + i), 0, &[0x55; 8], &store)
                .unwrap();
        }
    }
    let t0 = Instant::now();
    let (res_c4, alloc_c4) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..1_000usize {
            let pr = pool_c4.prefetch_working_set(base1, 256, &store).unwrap();
            let tel = pool_c4.telemetry();
            acc ^= (pr.already_resident as u64) ^ tel.logical_mapped_frames;
        }
        acc
    });
    let dt_c4 = t0.elapsed();
    black_box(res_c4);
    println!(
        "BENCH cow_c4_prefetch_telemetry_1k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_c4.as_micros(),
        dt_c4.as_nanos() as f64 / 1_000.0,
        alloc_c4.0,
        alloc_c4.1,
        alloc_c4.2
    );

    // --- G1: GpuVasManager map_auto + validate + begin_unmap + confirm_tlb with 2,048 active leases ---
    let mut mgr_g1 = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0420_0000)
        .unwrap();
    let mut vases_g1 = Vec::new();
    let mut next_phys = 0x1_0000_0000u64;
    for cid in 1..=16u64 {
        let (vid, _) = mgr_g1
            .create_vas_from_pool(GpuClientId::new(cid).unwrap(), "bg")
            .unwrap();
        for _ in 0..128 {
            mgr_g1
                .map_auto(&GpuMapRequest {
                    vas_id: vid,
                    phys: GpuPhysSpan::new(GpuMemAperture::Vram, next_phys, 64 * KIB).unwrap(),
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            next_phys += 64 * KIB;
        }
        vases_g1.push(vid);
    }
    let target_vas = vases_g1[8];
    let target_phys = GpuPhysSpan::new(GpuMemAperture::Vram, 0x8_0000_0000, 64 * KIB).unwrap();
    // Warm up one map/unmap/confirm cycle first.
    let wh = mgr_g1
        .map_auto(&GpuMapRequest {
            vas_id: target_vas,
            phys: target_phys,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let wt = mgr_g1.begin_unmap(target_vas, wh.gpu_va).unwrap();
    mgr_g1.confirm_tlb_invalidate(wt).unwrap();

    let t0 = Instant::now();
    let (res_g1, alloc_g1) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000u64 {
            let h = mgr_g1
                .map_auto(&GpuMapRequest {
                    vas_id: target_vas,
                    phys: target_phys,
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            let v = mgr_g1
                .validate_va_access(
                    target_vas,
                    h.gpu_va + (i & 7) * 4096,
                    4096,
                    GpuAccessKind::Write,
                )
                .unwrap();
            let t = mgr_g1.begin_unmap(target_vas, h.gpu_va).unwrap();
            let r = mgr_g1.confirm_tlb_invalidate(t).unwrap();
            acc ^= v.phys_addr ^ r.reclaimed_phys_bytes;
        }
        acc
    });
    let dt_g1 = t0.elapsed();
    black_box(res_g1);
    println!(
        "BENCH vas_g1_map_val_unmap_2k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_g1.as_micros(),
        dt_g1.as_nanos() as f64 / 2_000.0,
        alloc_g1.0,
        alloc_g1.1,
        alloc_g1.2
    );

    // --- G1b: GpuVasManager map_auto/unmap inside a VAS holding 1,024 active mappings ---
    let mut mgr_g1b = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_g1b = mgr_g1b
        .create_vas(GpuClientId::new(9).unwrap(), 0x0502_0000, "heavy")
        .unwrap();
    for i in 0..1_024u64 {
        mgr_g1b
            .map_auto(&GpuMapRequest {
                vas_id: vas_g1b,
                phys: GpuPhysSpan::new(
                    GpuMemAperture::Vram,
                    0x10_0000_0000 + i * 64 * KIB,
                    64 * KIB,
                )
                .unwrap(),
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
    }
    let tail_phys_g1b = GpuPhysSpan::new(GpuMemAperture::Vram, 0x20_0000_0000, 64 * KIB).unwrap();
    let warm_g1b = mgr_g1b
        .map_auto(&GpuMapRequest {
            vas_id: vas_g1b,
            phys: tail_phys_g1b,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let wt_g1b = mgr_g1b.begin_unmap(vas_g1b, warm_g1b.gpu_va).unwrap();
    mgr_g1b.confirm_tlb_invalidate(wt_g1b).unwrap();
    let t0 = Instant::now();
    let (res_g1b, alloc_g1b) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..1_000usize {
            let h = mgr_g1b
                .map_auto(&GpuMapRequest {
                    vas_id: vas_g1b,
                    phys: tail_phys_g1b,
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            let t = mgr_g1b.begin_unmap(vas_g1b, h.gpu_va).unwrap();
            let r = mgr_g1b.confirm_tlb_invalidate(t).unwrap();
            acc ^= h.gpu_va ^ r.reclaimed_va_bytes;
        }
        acc
    });
    let dt_g1b = t0.elapsed();
    black_box(res_g1b);
    println!(
        "BENCH vas_g1b_1k_mappings_map_unmap_1k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_g1b.as_micros(),
        dt_g1b.as_nanos() as f64 / 1_000.0,
        alloc_g1b.0,
        alloc_g1b.1,
        alloc_g1b.2
    );

    // --- G2: GpuVasManager dense 2,048 map_auto fill ---
    let mut mgr_g2 = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_g2 = mgr_g2
        .create_vas(GpuClientId::new(1).unwrap(), 0x0500_0000, "dense")
        .unwrap();
    let t0 = Instant::now();
    let (res_g2, alloc_g2) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_048u64 {
            let phys =
                GpuPhysSpan::new(GpuMemAperture::Vram, 0x2_0000_0000 + i * 64 * KIB, 64 * KIB)
                    .unwrap();
            let h = mgr_g2
                .map_auto(&GpuMapRequest {
                    vas_id: vas_g2,
                    phys,
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            acc ^= h.gpu_va;
        }
        acc
    });
    let dt_g2 = t0.elapsed();
    black_box(res_g2);
    println!(
        "BENCH vas_g2_dense_2048_map_auto: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_g2.as_micros(),
        dt_g2.as_nanos() as f64 / 2_048.0,
        alloc_g2.0,
        alloc_g2.1,
        alloc_g2.2
    );

    // --- G3: GpuVasManager validate_va_access across 512 mappings ---
    let mut handles_g3 = Vec::new();
    let mut mgr_g3 = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_g3 = mgr_g3
        .create_vas(GpuClientId::new(2).unwrap(), 0x0501_0000, "val")
        .unwrap();
    for i in 0..512u64 {
        let h = mgr_g3
            .map_auto(&GpuMapRequest {
                vas_id: vas_g3,
                phys: GpuPhysSpan::new(
                    GpuMemAperture::Vram,
                    0x3_0000_0000 + i * 64 * KIB,
                    64 * KIB,
                )
                .unwrap(),
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        handles_g3.push(h);
    }
    let t0 = Instant::now();
    let (res_g3, alloc_g3) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..50_000usize {
            let h = handles_g3[(i * 13) & 511];
            let v = mgr_g3
                .validate_va_access(vas_g3, h.gpu_va + 4096, 8192, GpuAccessKind::Read)
                .unwrap();
            acc ^= v.pte_raw;
        }
        acc
    });
    let dt_g3 = t0.elapsed();
    black_box(res_g3);
    println!(
        "BENCH vas_g3_validate_50k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_g3.as_micros(),
        dt_g3.as_nanos() as f64 / 50_000.0,
        alloc_g3.0,
        alloc_g3.1,
        alloc_g3.2
    );

    // --- S1: StorageLeaseTable bounds_check_io hot path ---
    let mut table_s1 = StorageLeaseTable::new();
    let gib = 1u64 << 30;
    for i in 0..8usize {
        assert!(table_s1.register_partition(make_part(
            &format!("vol{i}"),
            0,
            (i as u64 + 1) * 16 * gib,
            8 * gib,
            FsKind::Ext4,
        )));
    }
    for i in 0..4usize {
        let exts = make_extents((i as u64 + 1) * 16 * gib + gib, 16);
        table_s1
            .claim_file(0, &format!("/vol{i}/cranos/file{i}.img"), exts)
            .unwrap();
    }
    let (gen_s1, slots_s1) = table_s1.claim_partitions_for_service(|_| true);
    assert_eq!(slots_s1.len(), 8);
    for i in 0..8 {
        assert!(table_s1.confirm_mounted(gen_s1, &format!("vol{i}"), true));
    }
    let t0 = Instant::now();
    let (res_s1, alloc_s1) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..50_000u64 {
            let slot = (i & 7) as usize;
            let off = ((i & 63) + 1) * 4096;
            let (_, phys) = table_s1
                .bounds_check_io(gen_s1, slot, off, 4096, (i & 1) == 0)
                .unwrap();
            acc ^= phys;
        }
        acc
    });
    let dt_s1 = t0.elapsed();
    black_box(res_s1);
    println!(
        "BENCH storage_s1_bounds_check_50k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_s1.as_micros(),
        dt_s1.as_nanos() as f64 / 50_000.0,
        alloc_s1.0,
        alloc_s1.1,
        alloc_s1.2
    );

    // --- S2: parts_to_bytes + parts_from_bytes 64-extent codec ---
    let part_s2 = make_part("vol0", 0, gib, 8 * gib, FsKind::Ext4);
    let ext_s2 = make_extents(gib + 4096, 64);
    let total_bytes_s2: u64 = ext_s2.iter().map(|e| e.len).sum();
    let t0 = Instant::now();
    let (res_s2, alloc_s2) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000usize {
            let encoded = parts_to_bytes(&part_s2, &ext_s2);
            let decoded = parts_from_bytes(&part_s2, total_bytes_s2, &encoded).unwrap();
            acc ^= decoded.len() as u64 ^ (encoded[0] as u64);
        }
        acc
    });
    let dt_s2 = t0.elapsed();
    black_box(res_s2);
    println!(
        "BENCH storage_s2_parts_codec_10k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_s2.as_micros(),
        dt_s2.as_nanos() as f64 / 10_000.0,
        alloc_s2.0,
        alloc_s2.1,
        alloc_s2.2
    );

    let mut enc_scratch = Vec::with_capacity(64 * 16);
    let mut dec_scratch = Vec::with_capacity(64);
    let t0 = Instant::now();
    let (res_s2_into, alloc_s2_into) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000usize {
            parts_to_bytes_into(&part_s2, &ext_s2, &mut enc_scratch);
            assert!(parts_from_bytes_into(
                &part_s2,
                total_bytes_s2,
                &enc_scratch,
                &mut dec_scratch
            ));
            acc ^= dec_scratch.len() as u64 ^ (enc_scratch[0] as u64);
        }
        acc
    });
    let dt_s2_into = t0.elapsed();
    black_box(res_s2_into);
    println!(
        "BENCH storage_s2_parts_codec_into_10k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_s2_into.as_micros(),
        dt_s2_into.as_nanos() as f64 / 10_000.0,
        alloc_s2_into.0,
        alloc_s2_into.1,
        alloc_s2_into.2
    );

    // --- S3: claim_partitions_for_service + free_name + virtio_serial + release ---
    let mut table_s3 = StorageLeaseTable::new();
    for i in 0..8usize {
        assert!(table_s3.register_partition(make_part(
            &format!("vol{i}"),
            0,
            (i as u64 + 1) * 16 * gib,
            8 * gib,
            FsKind::Ext4,
        )));
    }
    let t0 = Instant::now();
    let (res_s3, alloc_s3) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000usize {
            let (svc_gen, slots) = table_s3.claim_partitions_for_service(|_| true);
            let name = table_s3.free_name(FsKind::Ext4);
            let ser = part_s2.virtio_serial(i & 7, (i & 1) == 0, (i & 3) == 0);
            acc ^= (slots.len() as u64) ^ (name.len() as u64) ^ (ser.len() as u64);
            table_s3.release_service_generation(svc_gen, 100);
        }
        acc
    });
    let dt_s3 = t0.elapsed();
    black_box(res_s3);
    println!(
        "BENCH storage_s3_claim_serial_2k: total_us={} ns_per_op={:.1} allocs={} reallocs={} bytes={}",
        dt_s3.as_micros(),
        dt_s3.as_nanos() as f64 / 2_000.0,
        alloc_s3.0,
        alloc_s3.1,
        alloc_s3.2
    );

    let _ = (
        GPU_VA_DEFAULT_BASE,
        GPU_VA_RESERVED_PDES,
        GPU_VA_RESERVED_SIZE,
        MIB,
        PAGE_SIZE_4K,
        CowPoolError::InvalidCapacity,
        GpuVasError::InvalidClientId,
        TlbInvalidateTicket(1),
        TuringDualPde::Empty,
        TuringPde {
            aperture: GpuMemAperture::Vram,
            phys_addr: 0x1000,
            volatile: false,
        },
        TuringPte {
            phys_addr: 0x1000,
            aperture: GpuMemAperture::Vram,
            volatile: false,
            privileged: false,
            read_only: false,
            atomic_disable: false,
            kind: 0,
        },
        VIRTIO_BLK_ID_BYTES,
    );
}

#[test]
fn cow_snapshot_pool_zero_alloc_steady_state_and_corner_cases() {
    let store = DeterministicNvmeStore::new();

    // 1. Steady-state zero-alloc proofs across cache hits, LRU eviction + NVMe reload,
    //    fork/write/telemetry/destroy churn, and working-set prefetch.
    let mut pool = CowSnapshotPool::new(64).unwrap();
    let b1 = SnapshotBaseId(1);
    let b2 = SnapshotBaseId(2);
    pool.register_base(make_base_desc(1, SnapshotGuestKind::LinuxBase, 32))
        .unwrap();
    pool.register_base(make_base_desc(2, SnapshotGuestKind::WindowsBase, 16))
        .unwrap();
    pool.prefetch_working_set(b1, 32, &store).unwrap();
    pool.prefetch_working_set(b2, 16, &store).unwrap();

    // Warm up all 64 slots + 2 CoW writes + 1 recycled fork so capacity holds.
    let f_keep = pool.fork_from_base(b1).unwrap();
    let f_warm = pool.fork_from_base(b1).unwrap();
    for p in 0..8u64 {
        pool.write_page_slice(f_warm, Gfn(p), 0, &[0xCC; 16], &store)
            .unwrap();
    }
    pool.destroy_fork(f_warm).unwrap();
    for g in 0..64u64 {
        let _ = pool.resolve_read(f_keep, Gfn(g), &store).unwrap();
    }

    let mut page_buf = [0u8; PAGE_SIZE_4K];
    let (_, hit_allocs) = measure_allocs(|| {
        for i in 0..2_000usize {
            let g = Gfn((i as u64) & 31);
            let m = pool
                .read_page_into(f_keep, g, &store, &mut page_buf)
                .unwrap();
            assert!(m.is_shared_base);
        }
    });
    assert_eq!(
        hit_allocs,
        (0, 0, 0),
        "read_page_into hit must not allocate"
    );

    let (_, evict_allocs) = measure_allocs(|| {
        for i in 0..1_000u64 {
            let g = Gfn(32 + (i * 11) % 200);
            let _ = pool
                .read_page_into(f_keep, g, &store, &mut page_buf)
                .unwrap();
        }
    });
    assert_eq!(
        evict_allocs,
        (0, 0, 0),
        "steady-state LRU eviction + NVMe demand load must not allocate"
    );

    let (_, churn_allocs) = measure_allocs(|| {
        for cycle in 0..200u64 {
            let fid = pool.fork_from_base(b1).unwrap();
            for p in 0..8u64 {
                let m = pool
                    .write_page_slice(fid, Gfn(p), 0, &[cycle as u8; 16], &store)
                    .unwrap();
                assert!(!m.is_shared_base);
            }
            let tel = pool.telemetry();
            assert!(tel.active_forks >= 2);
            let rep = pool.destroy_fork(fid).unwrap();
            assert_eq!(rep.reclaimed_private_frames, 8);
        }
    });
    assert_eq!(
        churn_allocs,
        (0, 0, 0),
        "fork/write/telemetry/destroy churn must not allocate"
    );

    let (_, prefetch_allocs) = measure_allocs(|| {
        for _ in 0..100 {
            let _ = pool.prefetch_working_set(b1, 32, &store).unwrap();
        }
    });
    assert_eq!(prefetch_allocs, (0, 0, 0), "prefetch must not allocate");
    pool.verify_conservation().unwrap();
    pool.destroy_fork(f_keep).unwrap();
    pool.unregister_base(b1).unwrap();
    pool.unregister_base(b2).unwrap();
    pool.verify_conservation().unwrap();

    // 2. Single-frame (capacity = 1) edge case: reading shared page, then CoW write must
    //    self-evict cleanly preserving exact base content outside the written slice!
    let mut tiny = CowSnapshotPool::new(1).unwrap();
    tiny.register_base(make_base_desc(9, SnapshotGuestKind::LinuxBase, 0))
        .unwrap();
    let tf1 = tiny.fork_from_base(SnapshotBaseId(9)).unwrap();
    let tf2 = tiny.fork_from_base(SnapshotBaseId(9)).unwrap();
    let mut expected_gfn5 = [0u8; PAGE_SIZE_4K];
    DeterministicNvmeStore::fill_deterministic_page(SnapshotBaseId(9), Gfn(5), &mut expected_gfn5);
    let m_ro = tiny.resolve_read(tf1, Gfn(5), &store).unwrap();
    assert!(m_ro.is_shared_base);
    let m_rw = tiny
        .write_page_slice(tf1, Gfn(5), 64, &[0xAB; 16], &store)
        .unwrap();
    assert!(!m_rw.is_shared_base);
    assert!(m_rw.triggered_cow_copy);
    assert_eq!(tiny.telemetry().clean_base_evictions, 1);
    assert_eq!(tiny.telemetry().private_cow_frames, 1);
    let mut actual = [0u8; PAGE_SIZE_4K];
    tiny.read_page_into(tf1, Gfn(5), &store, &mut actual)
        .unwrap();
    assert_eq!(&actual[0..64], &expected_gfn5[0..64]);
    assert_eq!(&actual[64..80], &[0xAB; 16]);
    assert_eq!(&actual[80..], &expected_gfn5[80..]);
    assert!(matches!(
        tiny.resolve_read(tf2, Gfn(5), &store),
        Err(CowPoolError::PoolExhausted {
            needed: 1,
            free: 0,
            evictable: 0
        })
    ));
    tiny.destroy_fork(tf1).unwrap();
    tiny.destroy_fork(tf2).unwrap();
    tiny.unregister_base(SnapshotBaseId(9)).unwrap();
    tiny.verify_conservation().unwrap();

    // 3. Exact LRU ordering check: touch 0 -> 1 -> 2, re-touch 0 -> reading 3 must evict 1,
    //    NOT 0!
    let mut lru_pool = CowSnapshotPool::new(3).unwrap();
    lru_pool
        .register_base(make_base_desc(3, SnapshotGuestKind::LinuxBase, 0))
        .unwrap();
    let lf = lru_pool.fork_from_base(SnapshotBaseId(3)).unwrap();
    let _ = lru_pool.resolve_read(lf, Gfn(0), &store).unwrap();
    let _ = lru_pool.resolve_read(lf, Gfn(1), &store).unwrap();
    let _ = lru_pool.resolve_read(lf, Gfn(2), &store).unwrap();
    let _ = lru_pool.resolve_read(lf, Gfn(0), &store).unwrap();
    let _ = lru_pool.resolve_read(lf, Gfn(3), &store).unwrap();
    assert!(
        lru_pool
            .enforce_access(lf, Gfn(0), AccessMode::Read)
            .is_ok()
    );
    assert!(matches!(
        lru_pool.enforce_access(lf, Gfn(1), AccessMode::Read),
        Err(CowPoolError::AccessModeDenied { .. })
    ));
    assert!(
        lru_pool
            .enforce_access(lf, Gfn(2), AccessMode::Read)
            .is_ok()
    );
    assert!(
        lru_pool
            .enforce_access(lf, Gfn(3), AccessMode::Read)
            .is_ok()
    );
    lru_pool.destroy_fork(lf).unwrap();
    lru_pool.unregister_base(SnapshotBaseId(3)).unwrap();
    lru_pool.verify_conservation().unwrap();

    // 4. Capacity 1 MiB pool allocation safety: `CowSnapshotPool::new(1 << 20)` must stay lean.
    let big = CowSnapshotPool::new(1 << 20).unwrap();
    assert_eq!(big.telemetry().free_frames, 1 << 20);
}

#[test]
fn gpu_vas_zero_alloc_steady_state_and_brute_force_differential_oracle() {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;

    // 1. Steady-state zero-alloc proof with 1,024 background mappings & PDB reuse.
    let mut mgr = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0420_0000)
        .unwrap();
    let (vas_main, _) = mgr
        .create_vas_from_pool(GpuClientId::new(1).unwrap(), String::new())
        .unwrap();
    for i in 0..1_024u64 {
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas_main,
            phys: GpuPhysSpan::new(
                GpuMemAperture::Vram,
                0x10_0000_0000 + i * 64 * KIB,
                64 * KIB,
            )
            .unwrap(),
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    }
    let scratch_phys = GpuPhysSpan::new(GpuMemAperture::Vram, 0x40_0000_0000, 128 * KIB).unwrap();
    let warm_h = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_main,
            phys: scratch_phys,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let mut ptes_buf = Vec::with_capacity(8);
    mgr.build_mapping_ptes_into(vas_main, warm_h.gpu_va, &mut ptes_buf)
        .unwrap();
    let wt = mgr.begin_unmap(vas_main, warm_h.gpu_va).unwrap();
    mgr.confirm_tlb_invalidate(wt).unwrap();

    // Warm up a second VAS churn slot so create_vas/destroy_vas uses free_vas_slots.
    let (vas_tmp, _) = mgr
        .create_vas_from_pool(GpuClientId::new(2).unwrap(), String::new())
        .unwrap();
    let tmp_phys =
        GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, 0x50_0000_0000, 64 * KIB).unwrap();
    let _ = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_tmp,
            phys: tmp_phys,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write_uncached(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let dt = mgr.begin_destroy_vas(vas_tmp).unwrap();
    mgr.confirm_tlb_invalidate(dt).unwrap();

    let (_, cycle_allocs) = measure_allocs(|| {
        for _ in 0..500 {
            let h = mgr
                .map_auto(&GpuMapRequest {
                    vas_id: vas_main,
                    phys: scratch_phys,
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            let v = mgr
                .validate_handle(vas_main, h, 4096, 8192, GpuAccessKind::Write)
                .unwrap();
            assert_eq!(v.phys_addr, scratch_phys.phys_base + 4096);
            mgr.build_mapping_ptes_into(vas_main, h.gpu_va, &mut ptes_buf)
                .unwrap();
            assert_eq!(ptes_buf.len(), 2);
            let t = mgr.begin_unmap(vas_main, h.gpu_va).unwrap();
            let rec = mgr.confirm_tlb_invalidate(t).unwrap();
            assert_eq!(rec.reclaimed_phys_bytes, 128 * KIB);
        }
    });
    assert_eq!(
        cycle_allocs,
        (0, 0, 0),
        "steady-state map_auto/validate/build_ptes_into/unmap/tlb_confirm must not allocate"
    );

    let (_, vas_churn_allocs) = measure_allocs(|| {
        for i in 0..100u64 {
            let (vid, _) = mgr
                .create_vas_from_pool(GpuClientId::new(100 + i).unwrap(), String::new())
                .unwrap();
            let _ = mgr
                .map_auto(&GpuMapRequest {
                    vas_id: vid,
                    phys: tmp_phys,
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write_uncached(0),
                    allow_shared_ro: false,
                })
                .unwrap();
            let t = mgr.begin_destroy_vas(vid).unwrap();
            let r = mgr.confirm_tlb_invalidate(t).unwrap();
            assert!(r.reclaimed_pdb);
        }
    });
    assert_eq!(
        vas_churn_allocs,
        (0, 0, 0),
        "steady-state create_vas_from_pool/map_auto/begin_destroy_vas/confirm must not allocate"
    );
    let rep_main = mgr.destroy_vas(vas_main).unwrap();
    assert_eq!(rep_main.reclaimed_mappings, 1_024);

    // 2. Differential brute-force oracle across 2,000 randomized mixed operations on BOTH default
    //    window AND custom window spanning GPU_VA_RESERVED_PDES.
    #[derive(Clone)]
    struct OracleLease {
        span: GpuPhysSpan,
        vas_id: GpuVasId,
        gpu_va: u64,
        writable: bool,
        allow_shared_ro: bool,
        pending_ticket: Option<TlbInvalidateTicket>,
    }
    #[derive(Clone)]
    struct OracleVas {
        id: GpuVasId,
        pdb: u64,
        mappings: Vec<(u64, GpuPhysSpan, GpuPageSize, GpuMapFlags, bool)>,
        quarantined: Vec<(TlbInvalidateTicket, u64, u64)>,
    }

    fn align_up(v: u64, a: u64) -> u64 {
        (v + a - 1) & !(a - 1)
    }

    for (va_base, va_limit) in [
        (GPU_VA_DEFAULT_BASE, GPU_VA_DEFAULT_BASE + 512 * MIB),
        // Custom window spanning the GSP 512 MiB reserved PDE hole (`64 GiB .. 64.5 GiB`)!
        (
            GPU_VA_RESERVED_PDES - 64 * MIB,
            GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE + 128 * MIB,
        ),
    ] {
        let cfg = GpuVasConfig {
            va_base,
            va_limit,
            guard_gap: 64 * KIB,
            max_vases: 8,
            max_mappings_per_vas: 128,
        };
        let mut sut = GpuVasManager::new(cfg).unwrap();
        let mut oracle_vases: Vec<OracleVas> = Vec::new();
        let mut oracle_leases: Vec<OracleLease> = Vec::new();
        let mut active_handles: Vec<GpuVasHandle> = Vec::new();
        let mut pending_tickets: Vec<(TlbInvalidateTicket, bool, GpuVasId, u64)> = Vec::new();

        for idx in 1..=4u64 {
            let pdb = 0x0600_0000 + idx * 0x1000;
            let vid = sut
                .create_vas(GpuClientId::new(idx).unwrap(), pdb, format!("v{idx}"))
                .unwrap();
            oracle_vases.push(OracleVas {
                id: vid,
                pdb,
                mappings: Vec::new(),
                quarantined: Vec::new(),
            });
        }

        let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ va_base;
        let mut next_rand = || -> u64 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng ^ (rng >> 29)
        };

        for step in 0..1_000usize {
            let op = next_rand() % 10;
            if op < 5 && !oracle_vases.is_empty() {
                // map_auto with mixed 4K / 64K / 2M alignments and apertures.
                let v_idx = (next_rand() as usize) % oracle_vases.len();
                let vas_id = oracle_vases[v_idx].id;
                let page_size = match step % 3 {
                    0 => GpuPageSize::Page4K,
                    1 => GpuPageSize::Page64K,
                    _ => GpuPageSize::Page2M,
                };
                let size = page_size.bytes() * ((next_rand() % 2) + 1);
                let phys_slot = next_rand() % 18;
                let phys_base = 0x8000_0000 + phys_slot * (2 * MIB);
                let writable = (next_rand() & 1) == 0;
                let allow_shared_ro = !writable && ((next_rand() % 3) == 0);
                let req = GpuMapRequest {
                    vas_id,
                    phys: GpuPhysSpan::new(GpuMemAperture::Vram, phys_base, size).unwrap(),
                    page_size,
                    flags: if writable {
                        GpuMapFlags::read_write(0)
                    } else {
                        GpuMapFlags::read_only(0)
                    },
                    allow_shared_ro,
                };

                // Oracle alloc_va_range.
                let ovas = &oracle_vases[v_idx];
                let mut intervals: Vec<(u64, u64)> = ovas
                    .mappings
                    .iter()
                    .map(|m| (m.0, m.0 + m.1.size))
                    .collect();
                for &(_, qs, qsz) in &ovas.quarantined {
                    intervals.push((qs, qs + qsz));
                }
                let res_start = GPU_VA_RESERVED_PDES;
                let res_end = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
                if res_start < va_limit && res_end > va_base {
                    intervals.push((res_start, res_end));
                }
                intervals.sort_unstable_by_key(|&(s, _)| s);
                let align = page_size.bytes();
                let mut cand = align_up(va_base, align);
                let mut fit = None;
                for (os, oe) in intervals {
                    let need_end = cand + size + cfg.guard_gap;
                    if need_end <= os {
                        fit = Some(cand);
                        break;
                    }
                    let min_after = oe + cfg.guard_gap;
                    if cand < min_after {
                        cand = align_up(min_after, align);
                    }
                }
                let oracle_va = fit.or((cand + size <= va_limit).then_some(cand));

                // Oracle physical confinement.
                let mut oracle_phys_err: Option<GpuVasError> = None;
                for ol in &oracle_leases {
                    if !ol.span.overlaps(req.phys) {
                        continue;
                    }
                    if let Some(t) = ol.pending_ticket {
                        oracle_phys_err = Some(GpuVasError::PhysicalRangeQuarantined { ticket: t });
                        break;
                    }
                    let shared_ok =
                        !ol.writable && !writable && ol.allow_shared_ro && allow_shared_ro;
                    if !shared_ok {
                        oracle_phys_err = Some(GpuVasError::PhysicalAliasConflict {
                            existing_vas: ol.vas_id,
                        });
                        break;
                    }
                }

                let sut_res = sut.map_auto(&req);
                if ovas.mappings.len() >= cfg.max_mappings_per_vas {
                    assert!(matches!(
                        sut_res,
                        Err(GpuVasError::MaxMappingsReached { .. })
                    ));
                } else if oracle_va.is_none() {
                    assert!(matches!(sut_res, Err(GpuVasError::VaSpaceExhausted { .. })));
                } else if oracle_phys_err.is_some() {
                    assert!(
                        sut_res.is_err(),
                        "step {step}: SUT allowed conflicting phys map"
                    );
                } else {
                    let h = sut_res.unwrap_or_else(|e| panic!("step {step}: unexpected err {e:?}"));
                    assert_eq!(
                        h.gpu_va,
                        oracle_va.unwrap(),
                        "step {step}: VA mismatch vs oracle!"
                    );
                    oracle_vases[v_idx].mappings.push((
                        h.gpu_va,
                        req.phys,
                        page_size,
                        req.flags,
                        allow_shared_ro,
                    ));
                    oracle_leases.push(OracleLease {
                        span: req.phys,
                        vas_id,
                        gpu_va: h.gpu_va,
                        writable,
                        allow_shared_ro,
                        pending_ticket: None,
                    });
                    active_handles.push(h);
                }
            } else if op < 7 && !active_handles.is_empty() {
                // begin_unmap on a random active mapping.
                let hi = (next_rand() as usize) % active_handles.len();
                let h = active_handles.swap_remove(hi);
                let t = sut.begin_unmap(h.vas_id, h.gpu_va).unwrap();
                if let Some(ovas) = oracle_vases.iter_mut().find(|v| v.id == h.vas_id) {
                    let pos = ovas.mappings.iter().position(|m| m.0 == h.gpu_va).unwrap();
                    ovas.mappings.remove(pos);
                    ovas.quarantined.push((t, h.gpu_va, h.size));
                }
                for ol in &mut oracle_leases {
                    if ol.vas_id == h.vas_id && ol.gpu_va == h.gpu_va && ol.pending_ticket.is_none()
                    {
                        ol.pending_ticket = Some(t);
                    }
                }
                pending_tickets.push((t, false, h.vas_id, h.size));
            } else if op < 9 && !pending_tickets.is_empty() {
                // confirm_tlb_invalidate on a pending ticket.
                let ti = (next_rand() as usize) % pending_tickets.len();
                let (t, _, vas_id, _) = pending_tickets.swap_remove(ti);
                let rec = sut.confirm_tlb_invalidate(t).unwrap();
                let mut cnt = 0usize;
                let mut phys_bytes = 0u64;
                oracle_leases.retain(|ol| {
                    if ol.pending_ticket == Some(t) {
                        cnt += 1;
                        phys_bytes += ol.span.size;
                        false
                    } else {
                        true
                    }
                });
                if let Some(ovas) = oracle_vases.iter_mut().find(|v| v.id == vas_id) {
                    ovas.quarantined.retain(|q| q.0 != t);
                }
                assert_eq!(rec.reclaimed_entries, cnt);
                assert_eq!(rec.reclaimed_phys_bytes, phys_bytes);
            } else if !active_handles.is_empty() {
                // validate_va_access on an active mapping.
                let h = active_handles[(next_rand() as usize) % active_handles.len()];
                let ovas = oracle_vases.iter().find(|v| v.id == h.vas_id).unwrap();
                let m = ovas.mappings.iter().find(|m| m.0 == h.gpu_va).unwrap();
                let kind = if m.3.writable {
                    GpuAccessKind::Write
                } else {
                    GpuAccessKind::Read
                };
                let valid = sut
                    .validate_va_access(h.vas_id, h.gpu_va, 4096, kind)
                    .unwrap();
                assert_eq!(valid.phys_addr, m.1.phys_base);
                assert_eq!(valid.pdb_phys, ovas.pdb);
            }
        }

        // Clean teardown verifying exact residual reclaim.
        for &(t, _, _, _) in &pending_tickets {
            let _ = sut.confirm_tlb_invalidate(t).unwrap();
        }
        for ov in &oracle_vases {
            let _ = sut.destroy_vas(ov.id).unwrap();
        }
        let s = sut.summary();
        assert_eq!(s.active_vases, 0);
        assert_eq!(s.total_active_phys_leases, 0);
        assert_eq!(s.total_quarantined_phys_leases, 0);
        assert_eq!(s.pending_tlb_tickets, 0);
    }
}

#[test]
fn storage_service_zero_alloc_and_wire_edge_cases() {
    let gib = 1u64 << 30;
    let mut table = StorageLeaseTable::new();
    for i in 0..8usize {
        assert!(table.register_partition(make_part(
            &format!("vol{i}"),
            0,
            (i as u64 + 1) * 16 * gib,
            8 * gib,
            FsKind::Ext4,
        )));
    }
    let claim_id = table
        .claim_file(0, "/vol0/cranos/swap.img", make_extents(16 * gib + gib, 8))
        .unwrap();
    let (gen1, slots) = table.claim_partitions_for_service(|_| true);
    assert_eq!(slots.len(), 8);
    for i in 0..8 {
        assert!(table.confirm_mounted(gen1, &format!("vol{i}"), true));
    }

    // 1. Steady-state zero-alloc bounds_check_io across all 8 slots.
    let (_, io_allocs) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let slot = (i & 7) as usize;
            let off = ((i & 31) + 1) * 4096;
            let (_, phys) = table
                .bounds_check_io(gen1, slot, off, 4096, (i & 1) == 0)
                .unwrap();
            assert!(phys > 0);
        }
    });
    assert_eq!(io_allocs, (0, 0, 0), "bounds_check_io must not allocate");

    // Verify claimed write detection & automatic RO downgrade still triggers identically.
    assert_eq!(
        table.bounds_check_io(gen1, 0, gib + 4096, 4096, true),
        Err(CLAIMED_WRITE)
    );
    assert!(table.bounds_check_io(gen1, 0, 4096, 4096, true).is_err());
    assert!(table.bounds_check_io(gen1, 0, 4096, 4096, false).is_ok());

    // 2. Concurrent second service reusing slot 0 (on disk 1) & disk removal cache invalidation.
    assert!(table.register_partition(make_part("ext9", 1, gib, 4 * gib, FsKind::Ext4)));
    let (gen2, slots2) = table.claim_partitions_for_service(|d| d == 1);
    assert_eq!(slots2.len(), 1);
    assert_eq!(
        table.bounds_check_io(gen1, 0, 4096, 4096, false),
        Ok((0, 16 * gib + 4096))
    );
    assert_eq!(
        table.bounds_check_io(gen2, 0, 4096, 4096, false),
        Ok((1, gib + 4096))
    );
    table.remove_disk(1);
    assert!(table.bounds_check_io(gen2, 0, 4096, 4096, false).is_err());
    assert_eq!(
        table.bounds_check_io(gen1, 0, 4096, 4096, false),
        Ok((0, 16 * gib + 4096))
    );
    table.release_file(claim_id);

    // 3. Zero-alloc parts_to_bytes_into / parts_from_bytes_into + parity against allocating APIs.
    let part = make_part("vol0", 0, gib, 8 * gib, FsKind::Ext4);
    let extents = make_extents(gib + 4096, 64);
    let total_bytes: u64 = extents.iter().map(|e| e.len).sum();
    let ref_encoded = parts_to_bytes(&part, &extents);
    let ref_decoded = parts_from_bytes(&part, total_bytes, &ref_encoded).unwrap();

    let mut enc_buf = Vec::with_capacity(64 * 16);
    let mut dec_buf = Vec::with_capacity(64);
    let (_, codec_allocs) = measure_allocs(|| {
        for _ in 0..1_000 {
            parts_to_bytes_into(&part, &extents, &mut enc_buf);
            assert_eq!(enc_buf, ref_encoded);
            assert!(parts_from_bytes_into(
                &part,
                total_bytes,
                &enc_buf,
                &mut dec_buf
            ));
            assert_eq!(dec_buf, ref_decoded);
            // Invalid payload must return false and leave dec_buf empty without allocating.
            assert!(!parts_from_bytes_into(
                &part,
                total_bytes + 4096,
                &enc_buf,
                &mut dec_buf
            ));
            assert!(dec_buf.is_empty());
        }
    });
    assert_eq!(codec_allocs, (0, 0, 0), "parts_*_into must not allocate");

    // 4. Zero-alloc write_virtio_serial parity across short and truncated (>20 byte) names.
    let long_part = make_part("very_long_volume_name", 0, gib, gib, FsKind::Btrfs);
    let mut ser_buf = String::with_capacity(32);
    let (_, serial_allocs) = measure_allocs(|| {
        for slot in 0..16usize {
            let rw = (slot & 1) == 0;
            let claimed = (slot & 2) == 0;
            part.write_virtio_serial(slot, rw, claimed, &mut ser_buf);
            assert!(ser_buf.len() <= VIRTIO_BLK_ID_BYTES);
            long_part.write_virtio_serial(slot, rw, claimed, &mut ser_buf);
            assert!(ser_buf.chars().count() <= VIRTIO_BLK_ID_BYTES);
        }
    });
    assert_eq!(
        serial_allocs,
        (0, 0, 0),
        "write_virtio_serial must not allocate"
    );
    assert_eq!(
        long_part.virtio_serial(3, true, true),
        "p3:very_long_volume_"
    );
    assert_eq!(part.virtio_serial(2, true, true), "p2:vol0:ext4:rc");
}
