extern crate alloc;

#[allow(dead_code, unused_imports)]
#[path = "../../cranos-kernel/src/npt/mod.rs"]
mod npt;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

use cranos_runtime::gpu_protocol::{
    Frame, FrameDecoder, GrantedBlobPageTable, MapBlobResp, Opcode, ServiceBackingRegions,
};
use cranos_runtime::gpu_service::{BlobCacheMode, ClientGrant, RevocationId};
use cranos_runtime::npt_plan::{NptDiff, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};

const GUEST_SHM: u64 = 0x4_0000_0000;
const SVC_RAM_HPA: u64 = 0x2_0000_0000;
const BAR1_GPA: u64 = 0xE010_0000;
const CLIENT: ClientGrant = ClientGrant {
    service_generation: 1,
    client_generation: 10,
};

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

// The tests run at the same time, so both belong to one thread.
thread_local! {
    static FAIL_4K_ZEROED: Cell<bool> = const { Cell::new(false) };
    static FREED_4K: Cell<usize> = const { Cell::new(0) };
}

struct PageFaultInjector;

#[global_allocator]
static GLOBAL: PageFaultInjector = PageFaultInjector;

unsafe impl GlobalAlloc for PageFaultInjector {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.align() == 4096 && layout.size() == 4096 && FAIL_4K_ZEROED.get() {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() == 4096 && layout.size() == 4096 {
            FREED_4K.set(FREED_4K.get() + 1);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn regions() -> ServiceBackingRegions {
    ServiceBackingRegions {
        service_ram_hpa: SVC_RAM_HPA,
        service_ram_bytes: 2048 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    }
}

fn decode_fragmented_map_resp(count: u32, start: u64, cache: u32) -> Result<MapBlobResp, String> {
    let mut payload = (u64::from(count) * PAGE_4K).to_le_bytes().to_vec();
    payload.extend_from_slice(&cache.to_le_bytes());
    payload.extend_from_slice(&count.to_le_bytes());
    for i in 0..count {
        payload.extend_from_slice(&(start / PAGE_4K + u64::from(i) * 2).to_le_bytes());
        payload.extend_from_slice(&1u64.to_le_bytes());
    }
    let bytes = Frame::new_request(Opcode::MapBlob, 1, 1, payload)?.encode()?;
    let mut decoder = FrameDecoder::new();
    let mut got = None;
    for chunk in bytes.chunks(4093) {
        decoder.push_bytes(chunk)?;
        if let Some(frame) = decoder.next_frame()? {
            assert!(got.is_none());
            got = Some(frame);
        }
    }
    MapBlobResp::decode(&got.unwrap().payload)
}

fn leaf_4k(guest_gpa: u64, host_hpa: u64) -> NptSpan {
    NptSpan {
        guest_gpa,
        host_hpa,
        page_size: NptPageSize::Page4K,
        page_count: 1,
        memory_type: NptMemoryType::WriteCombining,
        writable: true,
    }
}

fn one_range(range: core::ops::Range<u64>) -> Vec<core::ops::Range<u64>> {
    std::iter::once(range).collect()
}

#[test]
fn fragmented_32768_run_blob_maps_with_exact_table_budget_and_unmaps_cleanly() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    for n in [640u32, 8192, 16384, 32768] {
        let mut table = GrantedBlobPageTable::new();
        let resp = decode_fragmented_map_resp(n, 0x40_0000, 3).unwrap();
        let spans = table
            .grant_blob_spans(
                &regions(),
                CLIENT,
                1,
                1,
                SVC_RAM_HPA..(SVC_RAM_HPA + (2048 << 20)),
                GUEST_SHM,
                resp.mapped_size,
                resp.cache_mode,
                &resp.pfn_runs,
            )
            .unwrap();
        assert_eq!(spans.len(), n as usize);

        let mut npt = npt::NptTable::new_guest_ram(0x4000_0000, PAGE_2M as usize).unwrap();
        let before = npt.table_page_count();
        let mut flushes = 0usize;
        npt.apply_diff(
            &NptDiff {
                map_spans: spans,
                unmap_guest_ranges: Vec::new(),
            },
            || flushes += 1,
        )
        .unwrap();
        assert_eq!(flushes, 1);
        // 1 PD page (SHM at 16 GiB shares PML4[0]) + ceil(n / 512) 4 KiB PT pages.
        assert_eq!(
            npt.table_page_count() - before,
            1 + (n as usize).div_ceil(512)
        );

        npt.apply_diff(
            &NptDiff {
                map_spans: Vec::new(),
                unmap_guest_ranges: one_range(GUEST_SHM..(GUEST_SHM + resp.mapped_size)),
            },
            || flushes += 1,
        )
        .unwrap();
        assert_eq!(flushes, 2);
        assert_eq!(npt.table_page_count(), before);
    }
    assert!(
        decode_fragmented_map_resp(32769, 0x40_0000, 3)
            .unwrap_err()
            .contains("exceeds limit 32768")
    );
}

#[test]
fn bar1_rejects_writeback_and_preserves_uc_wc_npt_bits() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    for (mode, mem, pat_bits) in [
        (1u32, NptMemoryType::WriteBack, 0u64),
        (2u32, NptMemoryType::Uncached, 24u64),
        (3u32, NptMemoryType::WriteCombining, 8u64),
    ] {
        let resp = decode_fragmented_map_resp(1, BAR1_GPA, mode).unwrap();
        let res = GrantedBlobPageTable::new().grant_blob_spans(
            &regions(),
            CLIENT,
            1,
            1,
            0xE000_0000..0xF000_0000,
            GUEST_SHM,
            resp.mapped_size,
            resp.cache_mode,
            &resp.pfn_runs,
        );
        if mode == 1 {
            assert!(res.unwrap_err().contains("cannot be mapped WriteBack"));
        } else {
            let spans = res.unwrap();
            assert_eq!(spans[0].memory_type, mem);
            assert_eq!(spans[0].leaf_entry(0), Some(BAR1_GPA | 7 | pat_bits));
        }
    }
}

#[test]
fn aggregate_131072_span_limit_and_revocation_ack_accounting() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let mut table = GrantedBlobPageTable::new();
    let grant = |t: &mut GrantedBlobPageTable, id: u32, n: u32| {
        let offset = u64::from(id) * 0x1000_0000;
        let resp = decode_fragmented_map_resp(n, offset, 1).unwrap();
        t.grant_blob_spans(
            &regions(),
            CLIENT,
            id,
            u64::from(id),
            (SVC_RAM_HPA + offset)..(SVC_RAM_HPA + offset + 0x1000_0000),
            GUEST_SHM + offset,
            resp.mapped_size,
            BlobCacheMode::Cached,
            &resp.pfn_runs,
        )
    };
    for id in 1..=4 {
        assert_eq!(grant(&mut table, id, 32768).unwrap().len(), 32768);
    }
    assert_eq!(table.active_span_count(), 131072);
    assert!(
        grant(&mut table, 5, 1)
            .unwrap_err()
            .contains("limit (131072)")
    );
    assert_eq!(table.begin_unmap(CLIENT, 1, 1, RevocationId(1)), 32768);
    assert_eq!(table.confirm_unmap_ack(RevocationId(2)), 0);
    assert!(
        grant(&mut table, 5, 1)
            .unwrap_err()
            .contains("limit (131072)")
    );
    assert_eq!(table.confirm_unmap_ack(RevocationId(1)), 32768);
    assert_eq!(grant(&mut table, 5, 32768).unwrap().len(), 32768);
}

#[test]
fn mixed_unmap_and_remap_preallocates_pruned_paths_before_first_flush() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let mut npt = npt::NptTable::new_guest_ram(0x4000_0000, PAGE_2M as usize).unwrap();
    let gpa = 1u64 << 39;
    npt.apply_diff(
        &NptDiff {
            map_spans: vec![leaf_4k(gpa, SVC_RAM_HPA)],
            unmap_guest_ranges: Vec::new(),
        },
        || {},
    )
    .unwrap();
    let count_before = npt.table_page_count();
    let mut flushes = 0usize;
    let res = npt.apply_diff(
        &NptDiff {
            map_spans: vec![leaf_4k(gpa, SVC_RAM_HPA + PAGE_4K)],
            unmap_guest_ranges: one_range(gpa..(gpa + PAGE_4K)),
        },
        || {
            flushes += 1;
            FAIL_4K_ZEROED.set(true);
        },
    );
    FAIL_4K_ZEROED.set(false);
    res.unwrap();
    assert_eq!(npt.table_page_count(), count_before);
    assert_eq!(flushes, 2);
}

#[test]
fn a_page_of_the_table_stays_until_each_processor_left_it() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let mut npt = npt::NptTable::new_guest_ram(0x4000_0000, PAGE_2M as usize).unwrap();
    let gpa = 1u64 << 39;
    let whole = NptSpan {
        page_size: NptPageSize::Page2M,
        ..leaf_4k(gpa, SVC_RAM_HPA)
    };
    let mut change = |map_spans: Vec<NptSpan>, unmap_guest_ranges, freed_after| {
        let before = FREED_4K.get();
        npt.apply_diff(
            &NptDiff {
                map_spans,
                unmap_guest_ranges,
            },
            || assert_eq!(FREED_4K.get(), before),
        )
        .unwrap();
        assert_eq!(FREED_4K.get() - before, freed_after);
    };
    change(vec![leaf_4k(gpa, SVC_RAM_HPA)], vec![], 0);
    // The last entry of three tables leaves with this range.
    change(vec![], one_range(gpa..gpa + PAGE_4K), 3);
    change(vec![leaf_4k(gpa, SVC_RAM_HPA)], vec![], 0);
    change(vec![], one_range(gpa..gpa + PAGE_2M), 3);
    change(vec![whole], vec![], 0);
    change(vec![], one_range(gpa..gpa + PAGE_2M), 2);
}

#[test]
fn sparse_over_budget_diff_is_rejected_before_first_flush() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let mut npt = npt::NptTable::new_guest_ram(0x4000_0000, PAGE_2M as usize).unwrap();
    let count_before = npt.table_page_count();
    let mut flushes = 0usize;
    let spans: Vec<NptSpan> = (0..4096u64)
        .map(|i| leaf_4k(GUEST_SHM + i * PAGE_2M, SVC_RAM_HPA + i * PAGE_4K))
        .collect();
    let err = npt
        .apply_diff(
            &NptDiff {
                map_spans: spans,
                unmap_guest_ranges: Vec::new(),
            },
            || flushes += 1,
        )
        .unwrap_err();
    assert!(err.contains("exceeds limit"));
    assert_eq!(flushes, 0);
    assert_eq!(npt.table_page_count(), count_before);
}
#[test]
fn dynamic_translation_only_sees_installed_leaves() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let mut table = npt::NptTable::new_guest_ram(0x4000_0000, PAGE_2M as usize).unwrap();
    let huge = NptSpan {
        page_size: NptPageSize::Page2M,
        ..leaf_4k(GUEST_SHM, SVC_RAM_HPA)
    };
    let small = leaf_4k(GUEST_SHM + PAGE_2M, SVC_RAM_HPA + 2 * PAGE_2M);
    table
        .apply_diff(
            &NptDiff {
                map_spans: vec![huge, small],
                unmap_guest_ranges: vec![],
            },
            || {},
        )
        .unwrap();
    assert_eq!(table.dynamic_hpa(4096), None);
    assert_eq!(table.dynamic_hpa(GUEST_SHM | (1 << 48)), None);
    assert_eq!(
        table.dynamic_hpa(GUEST_SHM + PAGE_2M - 1),
        Some(SVC_RAM_HPA + PAGE_2M - 1)
    );
    assert_eq!(
        table.dynamic_hpa(small.guest_gpa + 7),
        Some(small.host_hpa + 7)
    );
    assert_eq!(table.dynamic_hpa(small.guest_gpa + PAGE_4K), None);
    table
        .apply_diff(
            &NptDiff {
                map_spans: vec![],
                unmap_guest_ranges: one_range(GUEST_SHM..small.guest_gpa + PAGE_4K),
            },
            || {},
        )
        .unwrap();
    assert_eq!(table.dynamic_hpa(small.guest_gpa), None);
    assert_eq!(table.dynamic_hpa(GUEST_SHM), None);
}

fn walk_npt_gpa(root_pa: u64, gpa: u64) -> Option<u64> {
    const MASK: u64 = 0x000F_FFFF_FFFF_F000;
    unsafe {
        let pml4 = &*(root_pa as *const [u64; 512]);
        let e4 = pml4[((gpa >> 39) & 0x1FF) as usize];
        if (e4 & 1) == 0 {
            return None;
        }
        let pdpt = &*((e4 & MASK) as *const [u64; 512]);
        let e3 = pdpt[((gpa >> 30) & 0x1FF) as usize];
        if (e3 & 1) == 0 {
            return None;
        }
        let pd = &*((e3 & MASK) as *const [u64; 512]);
        let e2 = pd[((gpa >> 21) & 0x1FF) as usize];
        if (e2 & 1) == 0 {
            return None;
        }
        if (e2 & (1 << 7)) != 0 {
            return Some((e2 & 0x000F_FFFF_FFE0_0000) | (gpa & 0x1F_FFFF));
        }
        let pt = &*((e2 & MASK) as *const [u64; 512]);
        let e1 = pt[((gpa >> 12) & 0x1FF) as usize];
        if (e1 & 1) == 0 {
            return None;
        }
        Some((e1 & MASK) | (gpa & 0xFFF))
    }
}

#[test]
fn split_high_ram_maps_above_4gib_and_rejects_overlap() {
    use cranos_runtime::guest_memory::{HIGH_RAM_GPA_BASE, LOW_RAM_MAX_BYTES};

    let _guard = ALLOC_LOCK.lock().unwrap();
    let guest_hpa = 0x2_0000_0000u64;
    let size_bytes = 6144usize << 20; // 3 GiB low + 3 GiB high
    let mut npt = npt::NptTable::new_guest_ram(guest_hpa, size_bytes).unwrap();

    // Low RAM top page maps 1:1 to backing low RAM.
    let low_last = LOW_RAM_MAX_BYTES - PAGE_4K;
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), low_last),
        Some(guest_hpa + low_last)
    );
    // 32-bit MMIO hole [3 GiB, 4 GiB) is unmapped.
    assert_eq!(walk_npt_gpa(npt.root_pa(), LOW_RAM_MAX_BYTES), None);
    assert_eq!(walk_npt_gpa(npt.root_pa(), 0xD000_0000), None);
    // High RAM [4 GiB, 7 GiB) maps immediately after low RAM in the contiguous arena.
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), HIGH_RAM_GPA_BASE),
        Some(guest_hpa + LOW_RAM_MAX_BYTES)
    );
    let high_last = HIGH_RAM_GPA_BASE + (3072u64 << 20) - PAGE_4K;
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), high_last),
        Some(guest_hpa + (size_bytes as u64) - PAGE_4K)
    );
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), HIGH_RAM_GPA_BASE + (3072u64 << 20)),
        None
    );

    // dynamic_hpa never exposes either low or high guest RAM.
    assert_eq!(npt.dynamic_hpa(low_last), None);
    assert_eq!(npt.dynamic_hpa(HIGH_RAM_GPA_BASE), None);
    assert_eq!(npt.dynamic_hpa(high_last), None);

    // Dynamic NPT diff overlapping high RAM is rejected without flushing.
    let mut flushes = 0usize;
    let err = npt
        .apply_diff(
            &NptDiff {
                map_spans: vec![leaf_4k(HIGH_RAM_GPA_BASE, SVC_RAM_HPA)],
                unmap_guest_ranges: Vec::new(),
            },
            || flushes += 1,
        )
        .unwrap_err();
    assert!(err.contains("overlaps guest RAM"));
    assert_eq!(flushes, 0);

    // Dynamic NPT diff in 16 GiB Venus SHM aperture succeeds alongside high RAM.
    npt.apply_diff(
        &NptDiff {
            map_spans: vec![leaf_4k(GUEST_SHM, SVC_RAM_HPA)],
            unmap_guest_ranges: Vec::new(),
        },
        || flushes += 1,
    )
    .unwrap();
    assert_eq!(flushes, 1);
    assert_eq!(walk_npt_gpa(npt.root_pa(), GUEST_SHM), Some(SVC_RAM_HPA));
    assert_eq!(npt.dynamic_hpa(GUEST_SHM), Some(SVC_RAM_HPA));
}

#[test]
fn demand_zero_2m_npt_faults_lazily_without_touching_neighbors() {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let total_bytes = 6 * (PAGE_2M as usize); // 12 MiB guest RAM
    let init_bytes = 2 * (PAGE_2M as usize); // 4 MiB mapped upfront
    let layout = Layout::from_size_align(total_bytes, PAGE_2M as usize).unwrap();
    let raw = unsafe { System.alloc(layout) };
    assert!(!raw.is_null());
    struct Guard(*mut u8, Layout);
    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe { System.dealloc(self.0, self.1) };
        }
    }
    let _buf = Guard(raw, layout);
    let mem = unsafe { std::slice::from_raw_parts_mut(raw, total_bytes) };
    mem.fill(0xA5);

    let guest_hpa = raw as u64;
    let mut npt = npt::NptTable::new_guest_ram_demand(guest_hpa, total_bytes, init_bytes).unwrap();
    let bitmap = npt.demand_bitmap().expect("demand bitmap must exist");

    // Chunks 0..2 mapped upfront; chunks 2..6 unmapped and untouched.
    assert!(bitmap.is_chunk_mapped(0));
    assert!(bitmap.is_chunk_mapped(1));
    assert!(!bitmap.is_chunk_mapped(2));
    assert!(!bitmap.is_chunk_mapped(4));
    assert_eq!(walk_npt_gpa(npt.root_pa(), 0), Some(guest_hpa));
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), PAGE_2M + 0x100),
        Some(guest_hpa + PAGE_2M + 0x100)
    );
    assert_eq!(walk_npt_gpa(npt.root_pa(), 2 * PAGE_2M), None);
    assert_eq!(walk_npt_gpa(npt.root_pa(), 4 * PAGE_2M), None);
    assert!(mem[init_bytes..].iter().all(|&b| b == 0xA5));

    // Lazy fault in chunk 4 must perform zero heap allocations, zero ONLY chunk 4, and map it.
    FAIL_4K_ZEROED.set(true);
    let faulted = npt
        .fault_demand_ram_with(4 * PAGE_2M + 0x1234, || None)
        .unwrap();
    FAIL_4K_ZEROED.set(false);
    assert!(faulted);
    assert!(bitmap.is_chunk_mapped(4));
    assert_eq!(npt.demand_fault_count(), 1);
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), 4 * PAGE_2M + 0x1234),
        Some(guest_hpa + 4 * PAGE_2M + 0x1234)
    );
    let c4_start = 4 * (PAGE_2M as usize);
    let c4_end = 5 * (PAGE_2M as usize);
    assert!(mem[c4_start..c4_end].iter().all(|&b| b == 0));
    assert!(mem[init_bytes..c4_start].iter().all(|&b| b == 0xA5));
    assert!(mem[c4_end..].iter().all(|&b| b == 0xA5));

    // Re-faulting an already-mapped chunk is idempotent and must NOT clobber guest data.
    mem[c4_start + 77] = 0x5A;
    assert!(
        npt.fault_demand_ram_with(4 * PAGE_2M + 77, || None)
            .unwrap()
    );
    assert_eq!(mem[c4_start + 77], 0x5A);
    assert_eq!(npt.demand_fault_count(), 1);

    // Out-of-RAM GPA returns Ok(false).
    assert!(!npt.fault_demand_ram_with(0xFEE0_0000, || None).unwrap());

    // Host DMA range helper zeroes+maps chunks 2 and 3 spanning a 2 MiB boundary while leaving chunk 5 untouched.
    assert!(!bitmap.is_range_mapped(2 * PAGE_2M + 4096, (2 * PAGE_2M) as usize));
    npt.ensure_ram_range_mapped_with(2 * PAGE_2M + 4096, (2 * PAGE_2M) as usize, || None)
        .unwrap();
    assert!(bitmap.is_range_mapped(2 * PAGE_2M + 4096, (2 * PAGE_2M) as usize));
    assert_eq!(npt.demand_fault_count(), 3);
    assert_eq!(mem[c4_start + 77], 0x5A);
    assert!(
        mem[(2 * PAGE_2M as usize)..c4_start]
            .iter()
            .all(|&b| b == 0)
    );
    assert!(mem[c4_end..].iter().all(|&b| b == 0xA5));
    assert!(!bitmap.is_chunk_mapped(5));

    // Dynamic unmap in the same 1 GiB window must NOT prune the pre-allocated RAM PD page.
    let dyn_gpa = 0x2000_0000u64;
    npt.apply_diff(
        &NptDiff {
            map_spans: vec![leaf_4k(dyn_gpa, SVC_RAM_HPA)],
            unmap_guest_ranges: Vec::new(),
        },
        || {},
    )
    .unwrap();
    npt.apply_diff(
        &NptDiff {
            map_spans: Vec::new(),
            unmap_guest_ranges: one_range(dyn_gpa..(dyn_gpa + PAGE_4K)),
        },
        || {},
    )
    .unwrap();
    FAIL_4K_ZEROED.set(true);
    let faulted5 = npt.fault_demand_ram_with(5 * PAGE_2M, || None).unwrap();
    FAIL_4K_ZEROED.set(false);
    assert!(faulted5);
    assert!(mem[c4_end..].iter().all(|&b| b == 0));
    assert_eq!(npt.demand_fault_count(), 4);

    // Balloon reclaim unmaps a 2 MiB demand chunk, flushes TLB, clears bitmap, and re-faulting zeroes it fresh.
    mem[c4_start + 99] = 0x7E;
    let mut flushes = 0usize;
    let reclaimed_hpa = npt
        .reclaim_demand_chunk(4 * PAGE_2M, || flushes += 1)
        .expect("mapped chunk 4 must reclaim");
    assert_eq!(reclaimed_hpa, guest_hpa + 4 * PAGE_2M);
    assert_eq!(flushes, 1);
    assert!(!bitmap.is_chunk_mapped(4));
    assert_eq!(walk_npt_gpa(npt.root_pa(), 4 * PAGE_2M), None);
    // Double reclaim is a no-op with zero redundant TLB flushes.
    assert_eq!(npt.reclaim_demand_chunk(4 * PAGE_2M, || flushes += 1), None);
    assert_eq!(flushes, 1);
    // Next guest fault re-zeroes and remaps chunk 4 cleanly with zero heap allocs.
    FAIL_4K_ZEROED.set(true);
    assert!(
        npt.fault_demand_ram_with(4 * PAGE_2M + 99, || None)
            .unwrap()
    );
    FAIL_4K_ZEROED.set(false);
    assert!(bitmap.is_chunk_mapped(4));
    assert_eq!(mem[c4_start + 99], 0);
    assert_eq!(npt.demand_fault_count(), 5);
}

#[test]
fn sparse_npt_allocates_non_contiguous_frames_lazily_and_returns_reclaimed_hpa() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};

    let _guard = ALLOC_LOCK.lock().unwrap();
    // Allocate a 16 MiB host backing pool (8 physical 2 MiB frames) for a 24 MiB virtual VM!
    let pool_bytes = 8 * FRAME_2M;
    let layout = Layout::from_size_align(pool_bytes, FRAME_2M).unwrap();
    let raw = unsafe { System.alloc(layout) };
    assert!(!raw.is_null());
    struct Guard(*mut u8, Layout);
    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe { System.dealloc(self.0, self.1) };
        }
    }
    let _buf = Guard(raw, layout);
    unsafe { std::slice::from_raw_parts_mut(raw, pool_bytes) }.fill(0xCC);

    let mut pool = FramePool::new(raw as u64, pool_bytes);
    let vm = SparseVmId(42);
    // Virtual RAM = 24 MiB (12 chunks), upfront mapped = 4 MiB (2 chunks -> only 2 physical frames!).
    let mut npt = npt::NptTable::new_guest_ram_sparse(12 * FRAME_2M, 2 * FRAME_2M, || {
        pool.alloc_sparse_frame(vm, 0)
    })
    .unwrap();
    assert_eq!(pool.sparse_bytes(), 2 * FRAME_2M);
    let mem = npt.mem_table();
    assert!(mem.is_sparse());
    assert!(mem.is_range_backed(0, 2 * FRAME_2M));
    assert!(!mem.is_range_backed(10 * PAGE_2M, 4096));

    // Demand-fault chunk 10 (GPA 20 MiB) with zero NPT page-table heap allocations.
    FAIL_4K_ZEROED.set(true);
    let faulted = npt
        .fault_demand_ram_with(10 * PAGE_2M + 128, || pool.alloc_sparse_frame(vm, 0))
        .unwrap();
    FAIL_4K_ZEROED.set(false);
    assert!(faulted);
    assert_eq!(pool.sparse_bytes(), 3 * FRAME_2M);
    let hpa10 = mem.chunk_hpa(10).expect("chunk 10 must be backed");
    assert_eq!(
        walk_npt_gpa(npt.root_pa(), 10 * PAGE_2M + 128),
        Some(hpa10 + 128)
    );
    assert_eq!(unsafe { mem.read_u64(10 * PAGE_2M + 128) }, Some(0));
    assert!(unsafe { mem.write_u64(10 * PAGE_2M + 128, 0xCAFE_BABE_1234_5678) });

    // Balloon reclaim returns the exact HPA of chunk 10 back to FramePool!
    let mut flushes = 0usize;
    let freed = npt
        .reclaim_demand_chunk(10 * PAGE_2M, || flushes += 1)
        .expect("reclaim must return chunk 10 HPA");
    assert_eq!(freed, hpa10);
    assert_eq!(flushes, 1);
    assert!(pool.free_sparse_frame(vm, freed));
    assert_eq!(pool.sparse_bytes(), 2 * FRAME_2M);
    assert_eq!(mem.chunk_hpa(10), None);
    assert_eq!(walk_npt_gpa(npt.root_pa(), 10 * PAGE_2M), None);

    // Next fault re-allocates a zeroed frame from FramePool cleanly.
    assert!(
        npt.fault_demand_ram_with(10 * PAGE_2M + 128, || pool.alloc_sparse_frame(vm, 0))
            .unwrap()
    );
    assert_eq!(pool.sparse_bytes(), 3 * FRAME_2M);
    assert_eq!(unsafe { mem.read_u64(10 * PAGE_2M + 128) }, Some(0));
    assert_eq!(pool.release_all_sparse(vm), 3);
    assert_eq!(pool.sparse_bytes(), 0);
}

#[test]
fn cow_snapshot_host_dma_write_privatizes_chunk_without_mutating_shared_frame() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};

    let pool_bytes = 6 * FRAME_2M;
    let layout = Layout::from_size_align(pool_bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc(layout) };
    assert!(!raw.is_null());
    struct Guard(*mut u8, Layout);
    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    let _buf = Guard(raw, layout);

    let mut pool = FramePool::new(raw as u64, pool_bytes);
    let snap_vm = SparseVmId(100);
    let clone_vm = SparseVmId(101);
    let snap_hpa0 = pool.alloc_sparse_frame(snap_vm, 0).unwrap();
    let snap_hpa1 = pool.alloc_sparse_frame(snap_vm, 0).unwrap();
    unsafe {
        std::slice::from_raw_parts_mut(snap_hpa0 as *mut u8, FRAME_2M).fill(0x11);
        std::slice::from_raw_parts_mut(snap_hpa1 as *mut u8, FRAME_2M).fill(0x22);
    }

    let mut npt =
        npt::NptTable::new_guest_ram_cow_snapshot(8 * FRAME_2M, &[(0, snap_hpa0), (1, snap_hpa1)])
            .unwrap();
    let mem = npt.mem_table();
    assert!(npt.is_cow_gpa(0));
    assert!(npt.is_cow_gpa(PAGE_2M));

    // Host DMA write touching chunk 1 (shared CoW) + chunk 2 (unmapped demand) must privatize
    // chunk 1, demand-zero chunk 2, flush TLB, and leave immutable `snap_hpa1` untouched!
    let mut flushes = 0usize;
    let root_pa = npt.root_pa();
    npt.ensure_ram_range_writable_with(
        PAGE_2M + (FRAME_2M as u64) - 64,
        128,
        || pool.alloc_sparse_frame(clone_vm, 0),
        || {
            flushes += 1;
            // Another processor can still use the shared page, so the private one has no entry yet.
            assert_eq!(walk_npt_gpa(root_pa, PAGE_2M), None);
            assert_eq!(walk_npt_gpa(root_pa, 0), Some(snap_hpa0));
        },
    )
    .unwrap();
    assert_eq!(walk_npt_gpa(root_pa, PAGE_2M), mem.chunk_hpa(1));
    assert_eq!(flushes, 1);
    assert!(npt.is_cow_gpa(0));
    assert!(!npt.is_cow_gpa(PAGE_2M));
    assert_eq!(npt.cow_fault_count(), 1);
    assert_eq!(npt.demand_fault_count(), 1);
    assert_ne!(mem.chunk_hpa(1), Some(snap_hpa1));

    // Writing through `mem` into the privatized span mutates the clone, NOT `snap_hpa1`.
    assert!(unsafe { mem.write_u64(PAGE_2M + (FRAME_2M as u64) - 64, 0xDEAD_BEEF_CAFE_BABE) });
    let orig_word = unsafe { *((snap_hpa1 as usize + FRAME_2M - 64) as *const u64) };
    assert_eq!(orig_word, 0x2222_2222_2222_2222);

    assert_eq!(pool.release_all_sparse(clone_vm), 2);
    assert_eq!(pool.release_all_sparse(snap_vm), 2);
    assert_eq!(pool.sparse_bytes(), 0);
}

fn leaf_of(root_pa: u64, gpa: u64) -> (u64, u64) {
    let (entry, size) = leaf_entry(root_pa, gpa);
    let entry = unsafe { *entry };
    (
        entry,
        (entry & 0x000F_FFFF_FFFF_F000 & !(size - 1)) + gpa % size,
    )
}

fn leaf_entry(root_pa: u64, gpa: u64) -> (*mut u64, u64) {
    let mut table = root_pa;
    for shift in [39, 30, 21, 12] {
        let place = unsafe { (table as *mut u64).add((gpa >> shift) as usize & 511) };
        let entry = unsafe { *place };
        assert_eq!(entry & 1, 1, "{gpa:#x} has no entry");
        if shift == 12 || (shift == 21 && entry & (1 << 7) != 0) {
            return (place, 1u64 << shift);
        }
        table = entry & 0x000F_FFFF_FFFF_F000;
    }
    unreachable!()
}

#[test]
fn a_container_with_small_copies_never_writes_to_the_stored_guest() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::PageCopies;

    const PIECES: usize = 4;
    const PAGE: usize = PAGE_4K as usize;
    let bytes = 16 * FRAME_2M;
    let layout = Layout::from_size_align(bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc(layout) };
    assert!(!raw.is_null());
    let mut pool = FramePool::new(raw as u64, bytes);
    let (stored_vm, container) = (SparseVmId(200), SparseVmId(201));
    let stored: Vec<_> = (0..PIECES)
        .map(|piece| (piece, pool.alloc_sparse_frame(stored_vm, 0).unwrap()))
        .collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = move |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as usize % below
    };
    let mut model = vec![0u8; PIECES * FRAME_2M];
    for byte in model.iter_mut() {
        *byte = random(256) as u8;
    }
    for &(piece, place) in &stored {
        let from = &model[piece * FRAME_2M..][..FRAME_2M];
        unsafe { std::slice::from_raw_parts_mut(place as *mut u8, FRAME_2M) }.copy_from_slice(from);
    }
    let before = model.clone();

    let mut npt = npt::NptTable::new_guest_ram_cow_snapshot(PIECES * FRAME_2M, &stored)
        .unwrap()
        .with_small_copies();
    let mem = npt.mem_table();
    let mut flushes = 0;
    for round in 0..3000 {
        // Piece 0 gets many writes, piece 3 gets none.
        let piece = [0, 0, 0, 0, 1, 2][random(6)];
        let at = piece * FRAME_2M + random(if piece == 0 { FRAME_2M } else { 40 * PAGE });
        let len = (1 + random(2 * PAGE)).min((piece + 1) * FRAME_2M - at);
        let new: Vec<u8> = (0..len).map(|_| random(256) as u8).collect();
        if round % 2 == 0 {
            // CranOS writes, for example the data of a disk.
            npt.ensure_ram_range_writable_with(
                at as u64,
                len,
                || pool.alloc_sparse_frame(container, 0),
                || flushes += 1,
            )
            .unwrap();
            assert!(unsafe { mem.write_bytes(at as u64, &new) });
        } else {
            // The processor of the guest writes. It stops at each page without the right to write.
            for (offset, byte) in new.iter().enumerate() {
                let gpa = (at + offset) as u64;
                let (mut entry, mut place) = leaf_of(npt.root_pa(), gpa);
                if entry & 2 == 0 {
                    assert!(npt.is_cow_gpa(gpa));
                    let done = npt.fault_cow_write_with(
                        gpa,
                        || pool.alloc_sparse_frame(container, 0),
                        || flushes += 1,
                    );
                    assert_eq!(done, Ok(true));
                    (entry, place) = leaf_of(npt.root_pa(), gpa);
                }
                assert_eq!(entry & 2, 2);
                unsafe { *(place as *mut u8) = *byte };
            }
        }
        model[at..at + len].copy_from_slice(&new);
    }

    // CranOS and the guest see the same bytes at the same place, and the stored guest did not change.
    let mut seen = vec![0; model.len()];
    assert!(unsafe { mem.read_bytes(0, &mut seen) });
    assert!(seen == model);
    for page in 0..model.len() / PAGE {
        let (_, place) = leaf_of(npt.root_pa(), (page * PAGE) as u64);
        assert_eq!(
            mem.page_hpa(page / 512, page % 512),
            Some(place),
            "page {page}"
        );
        assert!(
            unsafe { std::slice::from_raw_parts(place as *const u8, PAGE) }
                == &model[page * PAGE..][..PAGE]
        );
    }
    for &(piece, place) in &stored {
        let now = unsafe { std::slice::from_raw_parts(place as *const u8, FRAME_2M) };
        assert!(
            now == &before[piece * FRAME_2M..][..FRAME_2M],
            "piece {piece}"
        );
    }
    // Piece 0 is whole again, 1 and 2 share most of their pages, 3 is the piece of the stored guest.
    assert!(!mem.is_split(0) && !npt.is_cow_gpa(0));
    assert!(mem.is_split(1) && mem.is_split(2) && npt.is_cow_gpa(PAGE_2M));
    assert_eq!(mem.chunk_hpa(3), Some(stored[3].1));
    assert_eq!(npt.copied_bytes(), 2 * PAGE_2M);
    assert_eq!(flushes, npt.cow_fault_count());

    // Without memory nothing changes, also when the places of 4 KiB are used up.
    let free = |npt: &mut npt::NptTable, gpa: u64| npt.fault_cow_write_with(gpa, || None, || {});
    let mut failed = None;
    for page in (0..100).map(|group| 3 * PAGE_2M + (group * PageCopies::GROUP) as u64 * PAGE_4K) {
        let copies = npt.cow_fault_count();
        if free(&mut npt, page).is_err() {
            assert_eq!(
                (npt.cow_fault_count(), leaf_of(npt.root_pa(), page).0 & 2),
                (copies, 0)
            );
            failed = Some(page);
            break;
        }
    }
    let failed = failed.expect("the memory never ended");
    assert!(npt.is_cow_gpa(failed));
    assert!(unsafe { mem.read_bytes(0, &mut seen) } && seen == model);
    assert_eq!(
        npt.fault_cow_write_with(failed, || pool.alloc_sparse_frame(container, 0), || {}),
        Ok(true)
    );
    assert!(unsafe { mem.read_bytes(0, &mut seen) } && seen == model);

    drop(npt);
    assert_eq!(pool.release_all_sparse(container), 3);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn a_copy_grows_only_behind_private_pages() {
    use cranos_runtime::page_copies::{PAGES, PageCopies, Step};

    let mut copies = PageCopies::default();
    assert!(copies.reserve(PAGES, || Some(PAGE_2M)));
    let mut write = |piece: usize, page: usize| {
        let step = copies.step(piece, page);
        if let Step::Copy(pages) = &step {
            for page in pages.clone() {
                assert!(copies.take(piece, page).is_some());
            }
        }
        step
    };
    // One page after another.
    let mut steps = Vec::new();
    for page in 0..PAGES {
        match write(0, page) {
            Step::Nothing => {}
            Step::Join => break,
            step => steps.push(step),
        }
    }
    let wanted = [
        0..4,
        4..8,
        8..16,
        16..32,
        32..64,
        64..128,
        128..192,
        192..256,
        256..320,
        320..384,
    ];
    assert_eq!(steps, wanted.map(Step::Copy));
    // Pages with a place between them, the last page of a piece, and a private page in the way.
    assert_eq!(
        [40, 81, 511].map(|page| write(1, page)),
        [40..44, 80..84, 508..512].map(Step::Copy)
    );
    assert_eq!(write(1, 72), Step::Copy(72..76));
    assert_eq!(write(1, 76), Step::Copy(76..80));
    assert_eq!(write(1, 64), Step::Copy(64..68));
    assert_eq!(write(1, 68), Step::Copy(68..72));
    assert_eq!(write(1, 84), Step::Copy(84..104));
}

#[test]
fn each_copy_has_the_written_page_and_no_private_one() {
    use cranos_runtime::page_copies::{PAGES, PageCopies, Step};

    // Each mix of private pages in three groups, in the middle and at the end of a piece.
    for (start, mix) in [8, PAGES - 12]
        .into_iter()
        .flat_map(|start| (0..1u32 << 12).map(move |mix| (start, mix)))
    {
        let private =
            |page: usize| page >= start && page < start + 12 && mix >> (page - start) & 1 != 0;
        let mut copies = PageCopies::default();
        assert!(copies.reserve(12, || Some(0)));
        (start..start + 12)
            .filter(|&page| private(page))
            .for_each(|page| _ = copies.take(3, page));
        for page in start..start + 12 {
            match copies.step(3, page) {
                Step::Nothing => assert!(private(page)),
                Step::Copy(pages) => {
                    assert!(
                        pages.contains(&page) && pages.end <= PAGES,
                        "{mix:#b} {page} {pages:?}"
                    );
                    assert!(!pages.clone().any(private), "{mix:#b} {page} {pages:?}");
                }
                Step::Join => panic!("{mix:#b} {page}"),
            }
        }
    }
}

#[test]
fn a_container_copies_the_pages_of_at_least_two_of_the_last_three_containers() {
    use cranos_runtime::page_copies::{PAGES, PageSet, StartPages};

    let set = |pages: &[(usize, usize)]| {
        let mut set = PageSet::default();
        pages
            .iter()
            .for_each(|&(piece, page)| set.insert(piece, page));
        set
    };
    let mut start = StartPages::default();
    assert_eq!(start.known().count(), 0);
    // One container alone counts, so the second start is fast.
    start.learn(set(&[(0, 1), (0, 511), (7, 64)]));
    assert_eq!(*start.known(), set(&[(0, 1), (0, 511), (7, 64)]));
    // Two containers keep only their intersection.
    start.learn(set(&[(0, 511), (7, 63), (7, 64), (9, 0)]));
    assert_eq!(*start.known(), set(&[(0, 511), (7, 64)]));
    // A single container missing `(0, 511)` and `(7, 64)` does not evict them yet (2-of-3),
    // while `(7, 63)` and `(9, 0)` join once seen in two of the last three containers.
    start.learn(set(&[(7, 63), (9, 0)]));
    assert_eq!(*start.known(), set(&[(0, 511), (7, 63), (7, 64), (9, 0)]));
    // A second consecutive container without `(0, 511)` and `(7, 64)` retires them cleanly.
    start.learn(set(&[(7, 63), (9, 0)]));
    assert_eq!(*start.known(), set(&[(7, 63), (9, 0)]));

    // A program with much memory does not fill each later container.
    let mut large = PageSet::default();
    (0..2 * StartPages::MOST / PAGES).for_each(|piece| large.insert_piece(piece));
    let mut start = StartPages::default();
    start.learn(large.clone());
    assert_eq!(start.known().count(), StartPages::MOST);
    start.learn(set(&[(3, 3)]));
    assert_eq!(*start.known(), set(&[(3, 3)]));
    start.learn(set(&[(3, 3)]));
    assert_eq!(*start.known(), set(&[(3, 3)]));
    // A single one-off large program after steady starts never pollutes `known`.
    start.learn(large);
    assert_eq!(*start.known(), set(&[(3, 3)]));
}

#[test]
fn the_pages_of_the_containers_come_back_from_the_disk() {
    use cranos_runtime::page_copies::{PAGES, PageSet, StartPages};

    let pages = |count: usize| {
        let mut set = PageSet::default();
        (0..count).for_each(|at| set.insert(at / 100 * 3, at % 100 * 5));
        set
    };
    let (guest, other) = ([7; 32], [8; 32]);
    let mut start = StartPages::default();
    assert_eq!(start.take_for_disk(), None);
    start.learn(pages(1000));
    let mut bytes = start.take_for_disk().unwrap().to_bytes(&guest);
    assert_eq!(start.take_for_disk(), None, "the disk has these pages");

    // The copy on the disk has zeros behind the list.
    bytes.resize(1 << 21, 0);
    assert_eq!(PageSet::from_bytes(&bytes, &guest), Some(pages(1000)));
    assert_eq!(PageSet::from_bytes(&bytes, &other), None);
    assert_eq!(PageSet::from_bytes(&bytes[..100], &guest), None);
    assert_eq!(PageSet::from_bytes(&[], &guest), None);
    let mut damaged = bytes.clone();
    damaged[48..52].fill(0xFF);
    assert_eq!(PageSet::from_bytes(&damaged, &guest), None);

    // One fast container missing a few proven pages does not evict them or rewrite the disk.
    let mut start = StartPages::from_disk(pages(1000));
    assert_eq!(*start.known(), pages(1000));
    start.learn(pages(950));
    assert_eq!((start.known().count(), start.take_for_disk()), (1000, None));
    // A second container also missing those 50 pages retires them, still under the 1/8 rewrite threshold.
    start.learn(pages(950));
    assert_eq!((start.known().count(), start.take_for_disk()), (950, None));
    start.save_again();
    assert_eq!(*start.take_for_disk().unwrap(), pages(950));
    // Two consecutive containers using only 500 pages shrink `known` past 1/8 and rewrite the disk.
    start.learn(pages(500));
    assert_eq!((start.known().count(), start.take_for_disk()), (950, None));
    start.learn(pages(500));
    assert_eq!(*start.take_for_disk().unwrap(), pages(500));

    // Without a list on the disk the first container counts alone.
    let mut start = StartPages::from_disk(PageSet::default());
    start.learn(pages(PAGES));
    assert_eq!(start.known().count(), PAGES);
}

#[test]
fn copies_before_the_start_leave_no_stop_for_these_pages() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet};

    const PIECES: usize = 5;
    const DIRTY: u64 = 1 << 6;
    let bytes = 16 * FRAME_2M;
    let layout = Layout::from_size_align(bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc(layout) };
    assert!(!raw.is_null());
    let mut pool = FramePool::new(raw as u64, bytes);
    let (stored_vm, first, second, third) =
        (SparseVmId(1), SparseVmId(2), SparseVmId(3), SparseVmId(4));
    // The last piece had no memory in the stored guest.
    let stored: Vec<_> = (0..PIECES - 1)
        .map(|piece| (piece, pool.alloc_sparse_frame(stored_vm, 0).unwrap()))
        .collect();
    let fill = |piece: usize, at: usize| (piece * 31 + at / 7 + at % 251) as u8;
    for &(piece, place) in &stored {
        let bytes = unsafe { std::slice::from_raw_parts_mut(place as *mut u8, FRAME_2M) };
        bytes
            .iter_mut()
            .enumerate()
            .for_each(|(at, byte)| *byte = fill(piece, at));
    }
    let container = || {
        npt::NptTable::new_guest_ram_cow_snapshot(PIECES * FRAME_2M, &stored)
            .unwrap()
            .with_small_copies()
    };
    let gpa = |piece: usize, page: usize| (piece * PAGES + page) as u64 * PAGE_4K;
    // The processor writes one byte and marks the page in the table.
    let write = |npt: &mut npt::NptTable,
                 pool: &mut FramePool,
                 vm: SparseVmId,
                 piece: usize,
                 page: usize| {
        let mut stops = 0;
        if leaf_of(npt.root_pa(), gpa(piece, page)).0 & 2 == 0 {
            stops = 1;
            assert_eq!(
                npt.fault_cow_write_with(
                    gpa(piece, page),
                    || pool.alloc_sparse_frame(vm, 0),
                    || {}
                ),
                Ok(true)
            );
            assert_eq!(
                leaf_of(npt.root_pa(), gpa(piece, page)).0 & 2,
                2,
                "piece {piece}: page {page} is not private"
            );
        }
        unsafe { *leaf_entry(npt.root_pa(), gpa(piece, page)).0 |= DIRTY };
        unsafe { *(leaf_of(npt.root_pa(), gpa(piece, page)).1 as *mut u8) = 0xEE };
        stops
    };
    let writes: Vec<(usize, usize)> = [(0, 5), (0, 9), (1, 511)]
        .into_iter()
        .chain((0..450).map(|page| (2, page)))
        .collect();

    let mut npt = container();
    let stops: usize = writes
        .iter()
        .map(|&(piece, page)| write(&mut npt, &mut pool, first, piece, page))
        .sum();
    assert!(stops > 10);
    // CranOS writes data of a disk here. The guest does not stop at such a page.
    npt.ensure_ram_range_writable_with(
        gpa(3, 8),
        4096,
        || pool.alloc_sparse_frame(first, 0),
        || {},
    )
    .unwrap();
    // The pages beside a changed page are private too, but nobody changed them.
    let mut wanted = PageSet::default();
    [(0, 5), (0, 9), (1, 511)]
        .iter()
        .for_each(|&(piece, page)| wanted.insert(piece, page));
    wanted.insert_piece(2);
    let mut changed = npt.changed_pages();
    assert_eq!(changed, wanted);
    drop(npt);
    pool.release_all_sparse(first);

    // The next container has these pages before its guest runs, with the bytes of the stored guest.
    changed.insert(4, 1);
    let mut npt = container();
    npt.copy_before_start(&changed, || pool.alloc_sparse_frame(second, 0));
    let mem = npt.mem_table();
    for &(piece, page) in &writes {
        let (entry, place) = leaf_of(npt.root_pa(), gpa(piece, page));
        assert_eq!(
            (entry & 2, entry & DIRTY, mem.page_hpa(piece, page)),
            (2, 0, Some(place))
        );
        assert_ne!(place, stored[piece].1 + page as u64 * PAGE_4K);
        let bytes = unsafe { std::slice::from_raw_parts(place as *const u8, PAGE_4K as usize) };
        assert!(
            bytes
                .iter()
                .enumerate()
                .all(|(at, &byte)| byte == fill(piece, page * PAGE_4K as usize + at))
        );
    }
    assert_eq!(
        [(0, 6), (1, 510), (3, 8)]
            .map(|(piece, page)| leaf_of(npt.root_pa(), gpa(piece, page)).0 & 2),
        [0; 3]
    );
    assert_eq!(npt.copied_bytes(), 2 * PAGE_2M);
    assert_eq!(npt.changed_pages().count(), 0);
    let stops: usize = writes
        .iter()
        .map(|&(piece, page)| write(&mut npt, &mut pool, second, piece, page))
        .sum();
    assert_eq!(stops, 0);
    assert_eq!(npt.changed_pages(), wanted);
    // The known pages are single ones. A write beside them, of the guest or of CranOS, still gets a copy.
    for (piece, page) in [(0, 7), (0, 4), (0, 10), (1, 509)] {
        assert_eq!(write(&mut npt, &mut pool, second, piece, page), 1);
    }
    npt.ensure_ram_range_writable_with(
        gpa(0, 11),
        8192,
        || pool.alloc_sparse_frame(second, 0),
        || {},
    )
    .unwrap();
    assert_eq!(
        [11, 12].map(|page| leaf_of(npt.root_pa(), gpa(0, page)).0 & 2),
        [2, 2]
    );
    drop((npt, mem));
    pool.release_all_sparse(second);

    // With memory for one piece only the first pages are there. The guest still gets the other ones later.
    let mut npt = container();
    let mut left = 1;
    npt.copy_before_start(&changed, || {
        left = usize::checked_sub(left, 1)?;
        pool.alloc_sparse_frame(third, 0)
    });
    assert_eq!(
        [(0, 5), (1, 511), (2, 0)]
            .map(|(piece, page)| leaf_of(npt.root_pa(), gpa(piece, page)).0 & 2),
        [2, 2, 0]
    );
    let stops: usize = writes
        .iter()
        .map(|&(piece, page)| write(&mut npt, &mut pool, third, piece, page))
        .sum();
    assert!(stops > 5 && stops < PageCopies::MANY);
    for &(piece, place) in &stored {
        let bytes = unsafe { std::slice::from_raw_parts(place as *const u8, FRAME_2M) };
        assert!(
            bytes
                .iter()
                .enumerate()
                .all(|(at, &byte)| byte == fill(piece, at)),
            "piece {piece}"
        );
    }
    drop(npt);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn two_phase_cow_allocates_before_pausing_siblings_and_publishes_after() {
    use crate::npt::NptTable;
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    let layout = std::alloc::Layout::from_size_align(6 * FRAME_2M, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let base = raw as u64;
    let mut pool = FramePool::new(base, 6 * FRAME_2M);
    let src_vm = SparseVmId(701);
    let dst_vm = SparseVmId(702);
    let shared_frame = pool.alloc_sparse_frame(src_vm, 0).unwrap();
    let shared_slice = unsafe { std::slice::from_raw_parts_mut(shared_frame as *mut u8, FRAME_2M) };
    for (i, b) in shared_slice.iter_mut().enumerate() {
        *b = ((i >> 12).wrapping_mul(37) ^ (i & 0xFF)) as u8;
    }

    // 1. Small 4 KiB CoW (`Step::Copy`): frame allocation & RO copy happen BEFORE `others_leave()`,
    //    while the NPT leaf remains read-only until AFTER `others_leave()` returns.
    let alloc_seen = Arc::new(AtomicBool::new(false));
    let leave_saw_alloc = Arc::new(AtomicBool::new(false));
    let leave_saw_ro = Arc::new(AtomicBool::new(false));
    let end_saw_rw = Arc::new(AtomicBool::new(false));
    let root_pa = Arc::new(AtomicU64::new(0));
    let target_gpa = 6 * PAGE_4K;

    struct TestShootdown<B, E> {
        begin: B,
        end: E,
    }
    impl<B: Fn() + Send + Sync, E: Fn() + Send + Sync> npt::NptShootdown for TestShootdown<B, E> {
        fn begin_commit(&self) {
            (self.begin)();
        }
        fn end_commit(&self) {
            (self.end)();
        }
    }

    let mut npt = NptTable::new_guest_ram_cow_snapshot(2 * FRAME_2M, &[(0, shared_frame)])
        .unwrap()
        .with_small_copies();
    root_pa.store(npt.root_pa(), Ordering::Release);
    let alloc_seen_c = alloc_seen.clone();
    let leave_saw_alloc_c = leave_saw_alloc.clone();
    let leave_saw_ro_c = leave_saw_ro.clone();
    let end_saw_rw_c = end_saw_rw.clone();
    let root_pa_begin = root_pa.clone();
    let root_pa_end = root_pa.clone();
    npt = npt.with_shootdown(TestShootdown {
        begin: move || {
            leave_saw_alloc_c.store(alloc_seen_c.load(Ordering::Acquire), Ordering::Release);
            let (entry, _) = leaf_of(root_pa_begin.load(Ordering::Acquire), target_gpa);
            leave_saw_ro_c.store((entry & 2) == 0, Ordering::Release);
        },
        end: move || {
            let (entry, _) = leaf_of(root_pa_end.load(Ordering::Acquire), target_gpa);
            end_saw_rw_c.store((entry & 2) == 2, Ordering::Release);
        },
    });

    let mut flushed = false;
    let ok = npt
        .fault_cow_write_with(
            target_gpa,
            || {
                alloc_seen.store(true, Ordering::Release);
                pool.alloc_sparse_frame(dst_vm, 0)
            },
            || flushed = true,
        )
        .unwrap();
    assert!(ok && flushed);
    assert!(
        leave_saw_alloc.load(Ordering::Acquire),
        "Phase 1 must allocate and copy RO pages before pausing sibling vCPUs"
    );
    assert!(
        leave_saw_ro.load(Ordering::Acquire),
        "NPT leaf must remain read-only until after begin_commit() returns"
    );
    assert!(
        end_saw_rw.load(Ordering::Acquire),
        "NPT leaf must be published writable before end_commit() runs"
    );
    let mem = npt.mem_table();
    for page in 4..8 {
        let (entry, hpa) = leaf_of(npt.root_pa(), page * PAGE_4K);
        assert_eq!(entry & 2, 2);
        assert_eq!(mem.page_hpa(0, page as usize), Some(hpa));
        assert_ne!(hpa, shared_frame + page * PAGE_4K);
        let got = unsafe { std::slice::from_raw_parts(hpa as *const u8, PAGE_4K as usize) };
        let expect = unsafe {
            std::slice::from_raw_parts(
                (shared_frame + page * PAGE_4K) as *const u8,
                PAGE_4K as usize,
            )
        };
        assert_eq!(got, expect);
    }
    assert_eq!(leaf_of(npt.root_pa(), 3 * PAGE_4K).0 & 2, 0);
    assert_eq!(leaf_of(npt.root_pa(), 8 * PAGE_4K).0 & 2, 0);
    drop((npt, mem));
    pool.release_all_sparse(dst_vm);

    // 2. Non-small 2 MiB CoW: 2 MiB copy runs BEFORE `begin_commit()` and PDE stays RO until after.
    let copied_before_leave = Arc::new(AtomicBool::new(false));
    let end2_saw_rw = Arc::new(AtomicBool::new(false));
    let dst_hpa_cell = Arc::new(AtomicU64::new(0));
    let mut npt2 =
        NptTable::new_guest_ram_cow_snapshot(2 * FRAME_2M, &[(0, shared_frame)]).unwrap();
    let root2 = npt2.root_pa();
    let copied_c = copied_before_leave.clone();
    let end2_c = end2_saw_rw.clone();
    let dst_c = dst_hpa_cell.clone();
    npt2 = npt2.with_shootdown(TestShootdown {
        begin: move || {
            let dst = dst_c.load(Ordering::Acquire);
            assert_ne!(dst, 0);
            let (entry, _) = leaf_of(root2, target_gpa);
            assert_eq!(entry & 2, 0, "2 MiB PDE must still be RO at begin_commit()");
            let got = unsafe { std::slice::from_raw_parts(dst as *const u8, FRAME_2M) };
            let expect = unsafe { std::slice::from_raw_parts(shared_frame as *const u8, FRAME_2M) };
            copied_c.store(got == expect, Ordering::Release);
        },
        end: move || {
            let (entry, _) = leaf_of(root2, target_gpa);
            end2_c.store((entry & 2) == 2, Ordering::Release);
        },
    });
    assert!(
        npt2.fault_cow_write_with(
            target_gpa,
            || {
                let f = pool.alloc_sparse_frame(dst_vm, 0)?;
                dst_hpa_cell.store(f, Ordering::Release);
                Some(f)
            },
            || {},
        )
        .unwrap()
    );
    assert!(copied_before_leave.load(Ordering::Acquire));
    assert!(end2_saw_rw.load(Ordering::Acquire));
    assert_eq!(leaf_of(root2, target_gpa).0 & 2, 2);
    drop(npt2);
    pool.release_all_sparse(dst_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn copy_before_start_coalesces_contiguous_and_sparse_runs_across_pieces() {
    use crate::npt::NptTable;
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::{PageCopies, PageSet};
    let layout = std::alloc::Layout::from_size_align(10 * FRAME_2M, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let base = raw as u64;
    let mut pool = FramePool::new(base, 10 * FRAME_2M);
    let src_vm = SparseVmId(801);
    let dst_vm = SparseVmId(802);

    let mut stored = Vec::new();
    for piece in 0..4usize {
        let frame = pool.alloc_sparse_frame(src_vm, 0).unwrap();
        let slice = unsafe { std::slice::from_raw_parts_mut(frame as *mut u8, FRAME_2M) };
        for (i, b) in slice.iter_mut().enumerate() {
            *b = ((piece * 97) ^ (i >> 12).wrapping_mul(13) ^ (i & 0xFF)) as u8;
        }
        stored.push((piece, frame));
    }

    let mut known = PageSet::default();
    // Piece 0: contiguous 20-page run + isolated sparse pages + end boundary
    for p in 10..30 {
        known.insert(0, p);
    }
    known.insert(0, 0);
    known.insert(0, 100);
    known.insert(0, 511);
    // Piece 1: > PageCopies::MANY (triggers whole-piece 2 MiB copy)
    for p in 0..(PageCopies::MANY + 5) {
        known.insert(1, p);
    }
    // Piece 2: small contiguous run spanning u64 word boundary (60..68)
    for p in 60..68 {
        known.insert(2, p);
    }

    let mut npt = NptTable::new_guest_ram_cow_snapshot(4 * FRAME_2M, &stored)
        .unwrap()
        .with_small_copies();
    npt.copy_before_start(&known, || pool.alloc_sparse_frame(dst_vm, 0));

    let mem = npt.mem_table();
    for (piece, pages) in known.pieces() {
        let src_base = stored[piece].1;
        for page in pages {
            let gpa = (piece as u64) * PAGE_2M + (page as u64) * PAGE_4K;
            let (entry, hpa) = leaf_of(npt.root_pa(), gpa);
            assert_eq!(entry & 2, 2, "piece {piece} page {page} must be writable");
            assert_eq!(mem.page_hpa(piece, page), Some(hpa));
            assert_ne!(hpa, src_base + (page as u64) * PAGE_4K);
            let got = unsafe { std::slice::from_raw_parts(hpa as *const u8, PAGE_4K as usize) };
            let expect = unsafe {
                std::slice::from_raw_parts(
                    (src_base + (page as u64) * PAGE_4K) as *const u8,
                    PAGE_4K as usize,
                )
            };
            assert_eq!(got, expect, "byte mismatch piece {piece} page {page}");
        }
    }
    // Untouched pages remain read-only in split pieces and untouched piece 3.
    assert_eq!(leaf_of(npt.root_pa(), 9 * PAGE_4K).0 & 2, 0);
    assert_eq!(leaf_of(npt.root_pa(), 30 * PAGE_4K).0 & 2, 0);
    assert_eq!(leaf_of(npt.root_pa(), 2 * PAGE_2M + 59 * PAGE_4K).0 & 2, 0);
    assert_eq!(leaf_of(npt.root_pa(), 3 * PAGE_2M).0 & 2, 0);

    // Subsequent CoW write to an untouched page in a pre-split piece works cleanly.
    let mut flushed = false;
    assert!(
        npt.fault_cow_write_with(
            30 * PAGE_4K,
            || pool.alloc_sparse_frame(dst_vm, 0),
            || flushed = true,
        )
        .unwrap()
    );
    assert!(flushed);
    assert_eq!(leaf_of(npt.root_pa(), 30 * PAGE_4K).0 & 2, 2);

    drop((npt, mem));
    pool.release_all_sparse(dst_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn prepare_copy_before_start_runs_execute_disjointly_in_parallel() {
    use crate::npt::{NptTable, copy_run_nt_unfenced};
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::{PageCopies, PageSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let layout = std::alloc::Layout::from_size_align(12 * FRAME_2M, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let base = raw as u64;
    let mut pool = FramePool::new(base, 12 * FRAME_2M);
    let src_vm = SparseVmId(811);
    let dst_vm = SparseVmId(812);

    let mut stored = Vec::new();
    for piece in 0..4usize {
        let frame = pool.alloc_sparse_frame(src_vm, 0).unwrap();
        let slice = unsafe { std::slice::from_raw_parts_mut(frame as *mut u8, FRAME_2M) };
        for (i, b) in slice.iter_mut().enumerate() {
            *b = ((piece * 53) ^ (i >> 12).wrapping_mul(29) ^ (i & 0xFF)) as u8;
        }
        stored.push((piece, frame));
    }

    let mut known = PageSet::default();
    for p in 4..24 {
        known.insert(0, p);
    }
    known.insert(0, 200);
    for p in 0..(PageCopies::MANY + 8) {
        known.insert(1, p);
    }
    for p in 62..72 {
        known.insert(2, p);
    }

    let mut npt = NptTable::new_guest_ram_cow_snapshot(4 * FRAME_2M, &stored)
        .unwrap()
        .with_small_copies();
    let runs = npt.prepare_copy_before_start(&known, || pool.alloc_sparse_frame(dst_vm, 0));
    assert!(runs.len() >= 4, "expected coalesced 4 KiB + 2 MiB runs");

    // Verify all destination ranges are strictly disjoint.
    let mut ranges: Vec<(u64, u64)> = runs.iter().map(|r| (r.dst, r.dst + r.len as u64)).collect();
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        assert!(
            w[0].1 <= w[1].0,
            "overlapping dst ranges: {:?} vs {:?}",
            w[0],
            w[1]
        );
    }

    // Execute runs concurrently across 4 OS threads using the same atomic work-stealing loop.
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                loop {
                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                    if idx >= runs.len() {
                        break;
                    }
                    unsafe { copy_run_nt_unfenced(runs[idx]) };
                }
            });
        }
    });
    std::sync::atomic::fence(Ordering::SeqCst);

    let mem = npt.mem_table();
    for (piece, pages) in known.pieces() {
        let src_base = stored[piece].1;
        for page in pages {
            let gpa = (piece as u64) * PAGE_2M + (page as u64) * PAGE_4K;
            let (entry, hpa) = leaf_of(npt.root_pa(), gpa);
            assert_eq!(entry & 2, 2);
            assert_eq!(mem.page_hpa(piece, page), Some(hpa));
            let got = unsafe { std::slice::from_raw_parts(hpa as *const u8, PAGE_4K as usize) };
            let expect = unsafe {
                std::slice::from_raw_parts(
                    (src_base + (page as u64) * PAGE_4K) as *const u8,
                    PAGE_4K as usize,
                )
            };
            assert_eq!(got, expect);
        }
    }

    drop((npt, mem));
    pool.release_all_sparse(dst_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn changed_pages_and_insert_mask_track_only_dirty_split_and_whole_pieces() {
    use cranos_runtime::frame_pool::{FramePool, SparseVmId};
    use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet};
    use npt::NptTable;
    use std::alloc::Layout;

    // 1. PageSet::insert_mask skips all-zero masks and OR-merges non-zero masks cleanly.
    let mut masked = PageSet::default();
    masked.insert_mask(0, [0u64; PAGES / 64]);
    assert_eq!(masked.count(), 0);
    let mut m1 = [0u64; PAGES / 64];
    m1[0] = (1u64 << 3) | (1u64 << 7);
    let mut m2 = [0u64; PAGES / 64];
    m2[0] = 1u64 << 7;
    m2[3] = 1u64 << 5;
    masked.insert_mask(2, m1);
    masked.insert_mask(2, m2);
    let mut expected = PageSet::default();
    expected.insert(2, 3);
    expected.insert(2, 7);
    expected.insert(2, 3 * 64 + 5);
    assert_eq!(masked, expected);

    // 2. Verify NptTable::changed_pages with split 4 KiB dirty PTEs + whole 2 MiB dirty PDE.
    const FRAME_2M: usize = PAGE_2M as usize;
    let total_bytes = 12 * FRAME_2M;
    let layout = Layout::from_size_align(total_bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let mut pool = FramePool::new(raw as u64, total_bytes);
    let (src_vm, dst_vm) = (SparseVmId(303), SparseVmId(304));
    let stored: Vec<_> = (0..3usize)
        .map(|piece| (piece, pool.alloc_sparse_frame(src_vm, 0).unwrap()))
        .collect();

    let mut known = PageSet::default();
    known.insert(0, 5);
    known.insert(0, 9);
    for p in 0..(PageCopies::MANY + 4) {
        known.insert(1, p);
    }
    known.insert(2, 130);

    let mut npt = NptTable::new_guest_ram_cow_snapshot(3 * FRAME_2M, &stored)
        .unwrap()
        .with_small_copies();
    npt.copy_before_start(&known, || pool.alloc_sparse_frame(dst_vm, 0));

    // Helper to mark hardware NPT_DIRTY (bit 6) on the leaf entry of `gpa`.
    let mark_dirty = |root_pa: u64, gpa: u64| {
        const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
        const LARGE: u64 = 1 << 7;
        const DIRTY: u64 = 1 << 6;
        let mut table = root_pa;
        for shift in [39, 30, 21, 12] {
            let idx = ((gpa >> shift) & 0x1FF) as usize;
            let entry_ptr = unsafe { (table as *mut u64).add(idx) };
            let entry = unsafe { *entry_ptr };
            if shift == 12 || (shift < 39 && (entry & LARGE) != 0) {
                unsafe { *entry_ptr = entry | DIRTY };
                return;
            }
            table = entry & ADDR_MASK;
        }
    };

    // Dirty only page 5 of piece 0 (leaving page 9 clean), whole piece 1, and none of piece 2.
    mark_dirty(npt.root_pa(), 5 * PAGE_4K);
    mark_dirty(npt.root_pa(), PAGE_2M);

    let changed = npt.changed_pages();
    assert!(changed.contains(0, 5));
    assert!(!changed.contains(0, 9));
    assert!(changed.contains(1, 0));
    assert!(changed.contains(1, PAGES - 1));
    assert!(!changed.contains(2, 130));
    assert_eq!(changed.count(), 1 + PAGES);

    drop(npt);
    pool.release_all_sparse(dst_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn shootdown_commit_brackets_only_publication_on_cow_copy_join_and_whole() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::{PAGES, PageCopies};
    use npt::{NptShootdown, NptTable};
    use std::alloc::Layout;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct SpyShootdown {
        in_commit: Arc<AtomicBool>,
        begins: Arc<AtomicUsize>,
        ends: Arc<AtomicUsize>,
    }

    impl NptShootdown for SpyShootdown {
        fn begin_commit(&self) {
            assert!(!self.in_commit.swap(true, Ordering::SeqCst));
            self.begins.fetch_add(1, Ordering::SeqCst);
        }

        fn end_commit(&self) {
            assert!(self.in_commit.swap(false, Ordering::SeqCst));
            self.ends.fetch_add(1, Ordering::SeqCst);
        }
    }

    let total_bytes = 12 * FRAME_2M;
    let layout = Layout::from_size_align(total_bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let mut pool = FramePool::new(raw as u64, total_bytes);
    let (src_vm, small_vm, whole_vm) = (SparseVmId(901), SparseVmId(902), SparseVmId(903));

    let mut stored = Vec::new();
    let mut expected_piece0 = vec![0u8; FRAME_2M];
    let mut expected_piece1 = vec![0u8; FRAME_2M];
    for piece in 0..2usize {
        let frame = pool.alloc_sparse_frame(src_vm, 0).unwrap();
        let slice = unsafe { std::slice::from_raw_parts_mut(frame as *mut u8, FRAME_2M) };
        for (i, b) in slice.iter_mut().enumerate() {
            *b = ((piece * 73) ^ (i >> 12).wrapping_mul(17) ^ (i & 0xFF)) as u8;
        }
        if piece == 0 {
            expected_piece0.copy_from_slice(slice);
        } else {
            expected_piece1.copy_from_slice(slice);
        }
        stored.push((piece, frame));
    }

    // 1. Small-copy NPT: verify Step::Copy (PDE split + existing PT) and Step::Join (shared
    //    copied before pause, private copied during pause, old PT reclaimed after pause).
    let in_commit = Arc::new(AtomicBool::new(false));
    let begins = Arc::new(AtomicUsize::new(0));
    let ends = Arc::new(AtomicUsize::new(0));
    let mut npt = NptTable::new_guest_ram_cow_snapshot(2 * FRAME_2M, &stored)
        .unwrap()
        .with_small_copies()
        .with_shootdown(SpyShootdown {
            in_commit: Arc::clone(&in_commit),
            begins: Arc::clone(&begins),
            ends: Arc::clone(&ends),
        });
    let base_tables = npt.table_page_count();
    let mut alloc_outside_commit = || {
        assert!(
            !in_commit.load(Ordering::SeqCst),
            "frame allocation must happen before begin_commit()"
        );
        pool.alloc_sparse_frame(small_vm, 0)
    };

    // Trigger PDE split + repeated leaf-PT copies up to Step::Join, mutating every private page
    // so both private (mutated) and shared (untouched) bytes must survive the 2 MiB join intact.
    for page in 0..=PageCopies::MANY {
        let gpa = (page as u64) * PAGE_4K;
        let (mut entry, mut hpa) = leaf_of(npt.root_pa(), gpa);
        if (entry & 2) == 0 {
            assert_eq!(
                npt.fault_cow_write_with(gpa, &mut alloc_outside_commit, || {}),
                Ok(true)
            );
            (entry, hpa) = leaf_of(npt.root_pa(), gpa);
            assert_eq!(entry & 2, 2);
        }
        let marker = (page as u8).wrapping_mul(3).wrapping_add(1);
        unsafe { *(hpa as *mut u8) = marker };
        expected_piece0[page * PAGE_4K as usize] = marker;
    }

    assert!(!in_commit.load(Ordering::SeqCst));
    assert!(begins.load(Ordering::SeqCst) > 1);
    assert_eq!(begins.load(Ordering::SeqCst), ends.load(Ordering::SeqCst));
    assert!(!npt.is_cow_gpa(0), "piece 0 must have joined to 2 MiB RW");
    assert_eq!(
        npt.table_page_count(),
        base_tables,
        "split 4 KiB PT page must be reclaimed after Step::Join"
    );

    let mem = npt.mem_table();
    let mut got_piece0 = vec![0u8; FRAME_2M];
    assert!(unsafe { mem.read_bytes(0, &mut got_piece0) });
    assert_eq!(got_piece0, expected_piece0);
    for page in 0..PAGES {
        let (_, hpa) = leaf_of(npt.root_pa(), (page as u64) * PAGE_4K);
        assert_eq!(mem.page_hpa(0, page), Some(hpa));
    }
    drop((npt, mem));

    // 2. Whole-chunk NPT (without small copies): verify flush_tlb runs inside commit while
    //    allocation runs before begin_commit().
    let in_commit2 = Arc::new(AtomicBool::new(false));
    let begins2 = Arc::new(AtomicUsize::new(0));
    let ends2 = Arc::new(AtomicUsize::new(0));
    let mut whole_npt = NptTable::new_guest_ram_cow_snapshot(2 * FRAME_2M, &stored)
        .unwrap()
        .with_shootdown(SpyShootdown {
            in_commit: Arc::clone(&in_commit2),
            begins: Arc::clone(&begins2),
            ends: Arc::clone(&ends2),
        });
    let mut flushed_inside = false;
    assert_eq!(
        whole_npt.fault_cow_write_with(
            PAGE_2M,
            || {
                assert!(!in_commit2.load(Ordering::SeqCst));
                pool.alloc_sparse_frame(whole_vm, 0)
            },
            || {
                flushed_inside = in_commit2.load(Ordering::SeqCst);
            },
        ),
        Ok(true)
    );
    assert!(flushed_inside);
    assert_eq!(begins2.load(Ordering::SeqCst), 1);
    assert_eq!(ends2.load(Ordering::SeqCst), 1);
    let mut got_piece1 = vec![0u8; FRAME_2M];
    assert!(unsafe { whole_npt.mem_table().read_bytes(PAGE_2M, &mut got_piece1) });
    assert_eq!(got_piece1, expected_piece1);

    drop(whole_npt);
    pool.release_all_sparse(small_vm);
    pool.release_all_sparse(whole_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn step_batch_coalesces_swiss_cheese_holes_and_downward_runs_without_touching_private_pages() {
    use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
    use cranos_runtime::page_copies::{BatchStep, PAGES, PageCopies, PageSet};
    use npt::{NptShootdown, NptTable};
    use std::alloc::Layout;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Cold piece keeps small 4-page (16 KiB) copy; downward sequential writes grow cleanly.
    let mut copies = PageCopies::default();
    assert!(copies.reserve(PAGES, || Some(PAGE_2M)));
    let mut apply_batch = |piece: usize, page: usize| {
        let step = copies.step_batch(piece, page);
        if let BatchStep::Copy(batch) = step {
            assert!(batch.contains(page));
            assert!(batch.len() <= PageCopies::LONGEST);
            let mut hpas = [0u64; PageCopies::LONGEST];
            let mut seen = Vec::new();
            batch.visit(|p| {
                assert!(!copies.is_private(piece, p));
                seen.push(p);
            });
            assert_eq!(seen.len(), batch.len());
            assert!(copies.reserve_and_take_batch(piece, batch, || None, &mut hpas));
        }
        step
    };
    let mut downward_faults = 0usize;
    for page in (0..128usize).rev() {
        if matches!(apply_batch(0, page), BatchStep::Copy(_)) {
            downward_faults += 1;
        }
    }
    // Downward writes across 128 pages (512 KiB) must coalesce dramatically vs 32 x 4-page faults.
    assert!(
        downward_faults <= 10,
        "expected <= 10 faults for 128-page downward run, got {downward_faults}"
    );

    // 2. Exhaustive 12-bit private/shared mixes across word & end boundaries preserve invariants.
    for (start, mix) in [8, 58, PAGES - 12]
        .into_iter()
        .flat_map(|start| (0..1u32 << 12).map(move |mix| (start, mix)))
    {
        let private =
            |page: usize| page >= start && page < start + 12 && (mix >> (page - start)) & 1 != 0;
        let mut c = PageCopies::default();
        assert!(c.reserve(12, || Some(0)));
        (start..start + 12)
            .filter(|&page| private(page))
            .for_each(|page| _ = c.take(3, page));
        for page in start..start + 12 {
            match c.step_batch(3, page) {
                BatchStep::Nothing => assert!(private(page)),
                BatchStep::Copy(batch) => {
                    assert!(batch.contains(page) && batch.len() <= PageCopies::LONGEST);
                    batch.visit(|p| {
                        assert!(p < PAGES && !private(p), "{mix:#b} {page} -> {p}");
                    });
                }
                BatchStep::Join => panic!("{mix:#b} {page}"),
            }
        }
    }

    // 3. Swiss-cheese pre-copied StartPages slab: alternating private/shared pages across a 256 KiB
    //    word (32 pre-copied private pages + 32 shared holes) must coalesce ALL 32 holes in ONE
    //    shootdown without overwriting live writes in the pre-copied private pages.
    struct CountShootdown(Arc<AtomicUsize>);
    impl NptShootdown for CountShootdown {
        fn begin_commit(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn end_commit(&self) {}
    }

    let total_bytes = 6 * FRAME_2M;
    let layout = Layout::from_size_align(total_bytes, FRAME_2M).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let mut pool = FramePool::new(raw as u64, total_bytes);
    let (src_vm, dst_vm) = (SparseVmId(921), SparseVmId(922));
    let src_frame = pool.alloc_sparse_frame(src_vm, 0).unwrap();
    let src_slice = unsafe { std::slice::from_raw_parts_mut(src_frame as *mut u8, FRAME_2M) };
    for (i, b) in src_slice.iter_mut().enumerate() {
        *b = ((i >> 12).wrapping_mul(37) ^ (i & 0xFF)) as u8;
    }

    let mut known = PageSet::default();
    for p in (0..64usize).step_by(2) {
        known.insert(0, p);
    }
    let shootdowns = Arc::new(AtomicUsize::new(0));
    let mut npt = NptTable::new_guest_ram_cow_snapshot(FRAME_2M, &[(0, src_frame)])
        .unwrap()
        .with_small_copies()
        .with_shootdown(CountShootdown(Arc::clone(&shootdowns)));
    npt.copy_before_start(&known, || pool.alloc_sparse_frame(dst_vm, 0));

    // Mutate all 32 pre-copied even pages before faulting on an odd hole.
    for p in (0..64usize).step_by(2) {
        let (_, hpa) = leaf_of(npt.root_pa(), (p as u64) * PAGE_4K);
        unsafe { *(hpa as *mut u8) = 0xA5 ^ (p as u8) };
    }

    // One write fault to page 1 must coalesce all 32 odd holes in a SINGLE shootdown!
    assert_eq!(
        npt.fault_cow_write_with(PAGE_4K, || pool.alloc_sparse_frame(dst_vm, 0), || {}),
        Ok(true)
    );
    assert_eq!(shootdowns.load(Ordering::SeqCst), 1);
    for p in 0..64usize {
        let (entry, hpa) = leaf_of(npt.root_pa(), (p as u64) * PAGE_4K);
        assert_eq!(entry & 2, 2, "page {p} must be writable");
        let got0 = unsafe { *(hpa as *const u8) };
        if p % 2 == 0 {
            assert_eq!(got0, 0xA5 ^ (p as u8), "even private page {p} clobbered");
        } else {
            assert_eq!(got0, ((p * 37) & 0xFF) as u8, "odd hole page {p} mismatch");
        }
    }

    drop(npt);
    pool.release_all_sparse(dst_vm);
    pool.release_all_sparse(src_vm);
    unsafe { std::alloc::dealloc(raw, layout) };
}
