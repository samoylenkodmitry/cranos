use cranos_runtime::gpu_service::{BlobCacheMode, BlobMapping, ClientGrant};
use cranos_runtime::npt_plan::{NptMemoryType, NptPageSize, NptPlan, PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::{BarMapping, PciAddress};

#[test]
fn rtx2070_bars_split_msix_trap_and_use_2m_huge_pages_where_aligned() {
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let audio = PciAddress::new(0, 1, 1).unwrap();
    let bars = vec![
        // BAR0: 16 MiB UC MMIO with 4 KiB MSI-X table trap at +0x2000..+0x3000
        BarMapping {
            guest_addr: gpu,
            bar_index: Some(0),
            guest_base: 0xF300_0000,
            host_base: 0xF300_0000,
            size: 16 << 20,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: Some(0xF300_2000..0xF300_3000),
        },
        // BAR1: 256 MiB prefetchable WC VRAM aperture relocated above 4 GiB
        BarMapping {
            guest_addr: gpu,
            bar_index: Some(1),
            guest_base: 0x4_0000_0000,
            host_base: 0xE000_0000,
            size: 256 << 20,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
        // Expansion ROM: 512 KiB read-only UC
        BarMapping {
            guest_addr: gpu,
            bar_index: None,
            guest_base: 0xF408_0000,
            host_base: 0xF408_0000,
            size: 512 << 10,
            prefetchable: false,
            is_rom: true,
            msix_trap_range: None,
        },
        // Audio BAR0: 16 KiB UC MMIO
        BarMapping {
            guest_addr: audio,
            bar_index: Some(0),
            guest_base: 0xF400_0000,
            host_base: 0xF400_0000,
            size: 16 << 10,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
    ];

    let plan = NptPlan::from_bar_mappings(&bars).unwrap();
    let total_bar_bytes: u64 = bars.iter().map(|b| b.size).sum();
    assert_eq!(plan.trap_ranges().len(), 1);
    assert_eq!(plan.trap_ranges()[0], 0xF300_2000..0xF300_3000);
    assert_eq!(plan.mapped_bytes() + PAGE_4K, total_bar_bytes);

    // BAR0 splits into:
    // - 0xF300_0000..0xF300_2000 (2 x 4K UC)
    // - [TRAP 0xF300_2000..0xF300_3000]
    // - 0xF300_3000..0xF320_0000 (509 x 4K UC up to 2M boundary)
    // - 0xF320_0000..0xF400_0000 (7 x 2M UC)
    let s = plan.spans();
    assert_eq!(s[0].guest_gpa, 0xF300_0000);
    assert_eq!(s[0].page_size, NptPageSize::Page4K);
    assert_eq!(s[0].page_count, 2);
    assert_eq!(s[0].memory_type, NptMemoryType::Uncached);
    assert!(s[0].writable);

    assert_eq!(s[1].guest_gpa, 0xF300_3000);
    assert_eq!(s[1].host_hpa, 0xF300_3000);
    assert_eq!(s[1].page_size, NptPageSize::Page4K);
    assert_eq!(s[1].page_count, 509);

    assert_eq!(s[2].guest_gpa, 0xF320_0000);
    assert_eq!(s[2].page_size, NptPageSize::Page2M);
    assert_eq!(s[2].page_count, 7);
    // Check leaf entry bits: Present(0) | Writable(1) | User(2) | PWT(3) | PCD(4) | PS(7)
    let pde0 = s[2].leaf_entry(0).unwrap();
    assert_eq!(pde0 & 0x000F_FFFF_FFFF_F000, 0xF320_0000);
    assert_eq!(pde0 & 0x9F, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7));

    // Audio 16 KiB UC
    assert_eq!(s[3].guest_gpa, 0xF400_0000);
    assert_eq!(s[3].page_size, NptPageSize::Page4K);
    assert_eq!(s[3].page_count, 4);

    // Expansion ROM 512 KiB UC read-only (writable bit 1 cleared)
    assert_eq!(s[4].guest_gpa, 0xF408_0000);
    assert!(!s[4].writable);
    let rom_pte = s[4].leaf_entry(0).unwrap();
    assert_eq!(rom_pte & (1 << 1), 0);

    // BAR1 256 MiB Write-Combining (128 x 2M huge pages, PAT1 = PWT=1, PCD=0)
    assert_eq!(s[5].guest_gpa, 0x4_0000_0000);
    assert_eq!(s[5].host_hpa, 0xE000_0000);
    assert_eq!(s[5].page_size, NptPageSize::Page2M);
    assert_eq!(s[5].page_count, 128);
    assert_eq!(s[5].memory_type, NptMemoryType::WriteCombining);
    let wc_pde = s[5].leaf_entry(1).unwrap();
    assert_eq!(wc_pde & 0x000F_FFFF_FFFF_F000, 0xE020_0000);
    assert_eq!(wc_pde & ((1 << 3) | (1 << 4)), 1 << 3);
}

#[test]
fn misaligned_guest_vs_host_mod_2m_falls_back_to_4k_and_diff_coalesces_unmaps() {
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let prev = NptPlan::from_bar_mappings(&[BarMapping {
        guest_addr: gpu,
        bar_index: Some(1),
        guest_base: 0xE000_0000,
        host_base: 0xE000_0000,
        size: 4 << 20,
        prefetchable: true,
        is_rom: false,
        msix_trap_range: None,
    }])
    .unwrap();
    assert_eq!(prev.spans().len(), 1);
    assert_eq!(prev.spans()[0].page_size, NptPageSize::Page2M);

    // Guest relocates BAR1 by +4 KiB relative to 2 MiB host alignment -> must use 4 KiB pages.
    let next = NptPlan::from_bar_mappings(&[BarMapping {
        guest_addr: gpu,
        bar_index: Some(1),
        guest_base: 0xE100_1000,
        host_base: 0xE000_0000,
        size: 4 << 20,
        prefetchable: true,
        is_rom: false,
        msix_trap_range: None,
    }])
    .unwrap();
    assert_eq!(next.spans().len(), 1);
    assert_eq!(next.spans()[0].page_size, NptPageSize::Page4K);
    assert_eq!(next.spans()[0].page_count, (4 << 20) / PAGE_4K);

    let diff = NptPlan::diff(&prev, &next);
    assert_eq!(diff.unmap_guest_ranges, vec![0xE000_0000..0xE040_0000]);
    assert_eq!(diff.map_spans, next.spans());
}

#[test]
fn blob_mapping_and_invalid_sub4k_or_overlapping_bars_are_checked() {
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    // Sub-4 KiB BAR must fail closed (cannot safely expose partial 4 KiB host page)
    assert!(
        NptPlan::from_bar_mappings(&[BarMapping {
            guest_addr: gpu,
            bar_index: Some(0),
            guest_base: 0xF300_0000,
            host_base: 0xF300_0000,
            size: 256,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        }])
        .is_err()
    );

    // Overlapping guest BARs rejected
    let b = BarMapping {
        guest_addr: gpu,
        bar_index: Some(0),
        guest_base: 0xF300_0000,
        host_base: 0xF300_0000,
        size: 64 << 10,
        prefetchable: false,
        is_rom: false,
        msix_trap_range: None,
    };
    assert!(NptPlan::from_bar_mappings(&[b.clone(), b]).is_err());

    // Distinct guest BARs aliasing the same host MMIO page must fail closed
    let host_alias_a = BarMapping {
        guest_addr: gpu,
        bar_index: Some(0),
        guest_base: 0xE000_0000,
        host_base: 0xF300_0000,
        size: 64 << 10,
        prefetchable: false,
        is_rom: false,
        msix_trap_range: None,
    };
    let host_alias_b = BarMapping {
        guest_addr: PciAddress::new(0, 1, 1).unwrap(),
        bar_index: Some(0),
        guest_base: 0xE100_0000,
        host_base: 0xF300_8000,
        size: 64 << 10,
        prefetchable: false,
        is_rom: false,
        msix_trap_range: None,
    };
    assert!(NptPlan::from_bar_mappings(&[host_alias_a, host_alias_b]).is_err());

    // A second guest BAR exposing the host page carved out by BAR0's MSI-X trap must fail closed
    let trapped_bar = BarMapping {
        guest_addr: gpu,
        bar_index: Some(0),
        guest_base: 0xF300_0000,
        host_base: 0xF300_0000,
        size: 64 << 10,
        prefetchable: false,
        is_rom: false,
        msix_trap_range: Some(0xF300_2000..0xF300_3000),
    };
    let msix_escape_bar = BarMapping {
        guest_addr: PciAddress::new(0, 1, 1).unwrap(),
        bar_index: Some(0),
        guest_base: 0xE200_0000,
        host_base: 0xF300_2000,
        size: PAGE_4K,
        prefetchable: false,
        is_rom: false,
        msix_trap_range: None,
    };
    assert!(NptPlan::from_bar_mappings(&[trapped_bar, msix_escape_bar]).is_err());

    // Venus host-visible 8 MiB aligned blob maps as 4 x 2 MiB WriteBack pages within a 10 MiB slab
    let blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 2,
        },
        resource_id: 9,
        guest_gpa: 0x2_0000_0000,
        guest_offset: 0,
        service_offset: 2 << 20,
        size: 8 << 20,
        cache_mode: BlobCacheMode::Cached,
    };
    let spans = NptPlan::spans_for_blob(0x4_0000_0000, 10 << 20, &blob).unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].page_size, NptPageSize::Page2M);
    assert_eq!(spans[0].page_count, 4);
    assert_eq!(spans[0].host_hpa, 0x4_0020_0000);
    assert_eq!(spans[0].memory_type, NptMemoryType::WriteBack);
    assert_eq!(spans[0].byte_len(), 4 * PAGE_2M);

    // Blob exceeding the backing slab allocation (or wrapping service_offset + size) must fail closed
    assert!(NptPlan::spans_for_blob(0x4_0000_0000, (10 << 20) - PAGE_4K, &blob).is_err());
    assert!(NptPlan::spans_for_blob(0x4_0000_0000, 0, &blob).is_err());
    let wrapping_blob = BlobMapping {
        service_offset: u64::MAX - PAGE_4K + 1,
        size: 2 * PAGE_4K,
        ..blob
    };
    assert!(NptPlan::spans_for_blob(0x4_0000_0000, 64 << 20, &wrapping_blob).is_err());

    // Wrapping or >52-bit physical address rejected (never silently truncated in leaf_entry)
    assert!(NptPlan::spans_for_blob(u64::MAX - 0xFFF, 64 << 20, &blob).is_err());
    assert!(NptPlan::spans_for_blob(1u64 << 52, 64 << 20, &blob).is_err());
}
