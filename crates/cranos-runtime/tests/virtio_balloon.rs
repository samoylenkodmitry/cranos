use cranos_runtime::guest_memory::{DEMAND_INIT_MAPPED_BYTES, HIGH_RAM_GPA_BASE};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::virtio_balloon::BalloonTracker;

#[test]
fn free_page_reporting_reclaims_aligned_2m_chunks_above_boot_floor() {
    let mut tracker = BalloonTracker::new(4096usize << 20, DEMAND_INIT_MAPPED_BYTES);
    let mut reclaimed = Vec::new();

    // The start tables stay. The memory behind them comes back.
    tracker.report_free_range(0, 6 << 20, &mut reclaimed);
    assert_eq!(reclaimed, vec![2 << 20, 4 << 20]);
    reclaimed.clear();

    // Unaligned span covering 127 MiB .. 133 MiB contains complete chunks [128..130) and [130..132).
    tracker.report_free_range(127 << 20, 6 << 20, &mut reclaimed);
    assert_eq!(reclaimed, vec![128 << 20, 130 << 20]);

    // High RAM above 4 GiB is also reclaimed cleanly; MMIO hole [3 GiB, 4 GiB) is rejected.
    reclaimed.clear();
    tracker.report_free_range(0xD000_0000, 16 << 20, &mut reclaimed);
    assert!(reclaimed.is_empty());

    tracker.report_free_range(HIGH_RAM_GPA_BASE + (4 << 20), 4 << 20, &mut reclaimed);
    assert_eq!(
        reclaimed,
        vec![HIGH_RAM_GPA_BASE + (4 << 20), HIGH_RAM_GPA_BASE + (6 << 20)]
    );
    assert_eq!(tracker.reported_2m_chunks(), 6);
    assert_eq!(tracker.reclaimed_2m_chunks(), 6);
}

#[test]
fn inflate_and_deflate_pfns_emit_reclaim_only_when_full_2m_chunk_inflated() {
    let mut tracker = BalloonTracker::new(512usize << 20, DEMAND_INIT_MAPPED_BYTES);
    let chunk_gpa = 200u64 << 20;
    let base_pfn = (chunk_gpa / PAGE_4K) as u32;
    let mut reclaimed = Vec::new();

    // Inflating 511 of 512 4 KiB pages does NOT emit a 2 MiB reclaim yet.
    let first_511: Vec<u32> = (0..511).map(|i| base_pfn + i).collect();
    tracker.inflate_pfns(&first_511, &mut reclaimed);
    assert!(reclaimed.is_empty());

    // Duplicate PFN does not double-count.
    tracker.inflate_pfns(&[base_pfn], &mut reclaimed);
    assert!(reclaimed.is_empty());

    // The 512th page completes the 2 MiB chunk and triggers reclaim once.
    tracker.inflate_pfns(&[base_pfn + 511], &mut reclaimed);
    assert_eq!(reclaimed, vec![chunk_gpa]);

    // Re-inflating already-reclaimed PFN does not emit a duplicate reclaim.
    reclaimed.clear();
    tracker.inflate_pfns(&[base_pfn + 511], &mut reclaimed);
    assert!(reclaimed.is_empty());

    // Deflating one page and re-inflating it allows a fresh reclaim cycle.
    tracker.deflate_pfns(&[base_pfn + 42]);
    tracker.inflate_pfns(&[base_pfn + 42], &mut reclaimed);
    assert_eq!(reclaimed, vec![chunk_gpa]);
    assert_eq!(tracker.reclaimed_2m_chunks(), 2);

    // Config space clamps target pages below the protected floor and persists actual pages.
    tracker.set_target_pages(u32::MAX);
    assert_eq!(
        u64::from(tracker.target_pages()) * PAGE_4K,
        (512u64 << 20) - (DEMAND_INIT_MAPPED_BYTES as u64)
    );
    tracker.write_config32(0x04, 1024);
    assert_eq!(tracker.read_config32(0x04), 1024);
    assert_eq!(tracker.read_config32(0x00), tracker.target_pages());
    let _ = PAGE_2M;
}
