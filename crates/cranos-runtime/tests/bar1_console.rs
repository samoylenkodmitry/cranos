use cranos_runtime::bar1_console::{
    Bar1AccessState, Bar1ConsoleLifecycle, Bar1ConsoleOverlap, Bar1RowClip, CONSOLE_RESERVE_ALIGN,
    ConsoleBar1Mapping, ConsoleGeometry, PANEL_SAMPLE_COUNT, PanelSnapshot, ScreenInfoPlan,
    TU106_ZERO_FB_SHIFT_BYTES, VIDEO_CAPABILITY_64BIT_BASE, VIDEO_TYPE_EFI,
    bar1_pixel_word_offset, classify_bar1_console_overlap, clip_bar1_row_words,
    grantable_bar1_excluding_console,
};
use cranos_runtime::gpu_protocol::{PfnRun, ServiceBackingRegions, validate_pfn_runs_to_spans};
use cranos_runtime::gpu_service::BlobCacheMode;
use cranos_runtime::npt_plan::NptPageSize;

#[test]
fn efi_screen_info_encodes_exact_geometry_and_64bit_extension() {
    let console = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    assert_eq!(console.pitch_bytes(), Some(7680));
    assert_eq!(console.framebuffer_bytes(), Some(8_294_400));
    assert_eq!(console.reserved_bytes(), Some(8_323_072));

    let plan = ScreenInfoPlan::from_console_and_bar1(console, 0xE000_0000, 0xE000_0000, 256 << 20)
        .expect("matching BAR1 should build a ScreenInfoPlan");
    let mut boot_params = [0xAAu8; 4096];
    plan.write_into_boot_params(&mut boot_params).unwrap();

    assert_eq!(boot_params[0x0F], VIDEO_TYPE_EFI);
    assert_eq!(u16::from_le_bytes([boot_params[0x12], boot_params[0x13]]), 1920);
    assert_eq!(u16::from_le_bytes([boot_params[0x14], boot_params[0x15]]), 1080);
    assert_eq!(u16::from_le_bytes([boot_params[0x16], boot_params[0x17]]), 32);
    assert_eq!(u32::from_le_bytes(boot_params[0x18..0x1C].try_into().unwrap()), 0xE000_0000);
    assert_eq!(u32::from_le_bytes(boot_params[0x1C..0x20].try_into().unwrap()), 8_294_400);
    assert_eq!(u16::from_le_bytes([boot_params[0x24], boot_params[0x25]]), 7680);
    assert_eq!(&boot_params[0x26..0x2E], &[8, 16, 8, 8, 8, 0, 8, 24]);
    assert_eq!(u16::from_le_bytes([boot_params[0x32], boot_params[0x33]]), 1);
    assert_eq!(u32::from_le_bytes(boot_params[0x36..0x3A].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(boot_params[0x3A..0x3E].try_into().unwrap()), 0);
    // Bytes past struct screen_info (0x40..) remain untouched.
    assert_eq!(boot_params[0x40], 0xAA);

    // Non-matching BAR1 base must be rejected (NV_IS_CONSOLE_MAPPED requires exact equality).
    assert!(ScreenInfoPlan::from_console_and_bar1(console, 0xE000_0000, 0xD000_0000, 256 << 20).is_none());

    // 64-bit guest BAR1 base sets VIDEO_CAPABILITY_64BIT_BASE and ext_lfb_base.
    let console64 = ConsoleGeometry {
        phys_base: 0x0000_0004_E000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 2048,
        is_bgrx: false,
    };
    let plan64 = ScreenInfoPlan::from_console_and_bar1(
        console64,
        0x0000_0004_E000_0000,
        0x0000_0004_E000_0000,
        256 << 20,
    )
    .unwrap();
    plan64.write_into_boot_params(&mut boot_params).unwrap();
    assert_eq!(u16::from_le_bytes([boot_params[0x24], boot_params[0x25]]), 8192);
    assert_eq!(&boot_params[0x26..0x2E], &[8, 0, 8, 8, 8, 16, 8, 24]);
    assert_eq!(
        u32::from_le_bytes(boot_params[0x36..0x3A].try_into().unwrap()),
        VIDEO_CAPABILITY_64BIT_BASE
    );
    assert_eq!(u32::from_le_bytes(boot_params[0x3A..0x3E].try_into().unwrap()), 4);
}

#[test]
fn grantable_bar1_excludes_console_prefix_and_translates_first_allowed_page() {
    let raw_start = 0xE000_0000u64;
    let raw_end = raw_start + (256 << 20);
    let console = ConsoleGeometry {
        phys_base: raw_start,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let reserved = console.reserved_bytes().unwrap(); // align_up(1920 * 4 * 1080, 65536) = 8_323_072
    assert_eq!(reserved, 8_323_072);
    assert_eq!(reserved % CONSOLE_RESERVE_ALIGN, 0);

    let grantable = grantable_bar1_excluding_console(
        Some((raw_start..raw_end, raw_start)),
        Some(console),
    )
    .expect("remainder past 8 MiB console in 256 MiB BAR1 must remain grantable");
    assert_eq!(grantable.0.start, raw_start + reserved);
    assert_eq!(grantable.0.end, raw_end);
    assert_eq!(grantable.1, raw_start + reserved);

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some(grantable),
    };

    let guest_map_gpa = 0x1_0000_0000u64;
    // Any PFN run inside the preserved console prefix must be rejected.
    let console_pfn = raw_start >> 12;
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            guest_map_gpa,
            4096,
            BlobCacheMode::WriteCombining,
            &[PfnRun {
                guest_pfn: console_pfn,
                page_count: 1,
            }],
        )
        .is_err()
    );

    // A PFN run crossing the console/grantable boundary must also be rejected.
    let boundary_pfn = (raw_start + reserved) >> 12;
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            guest_map_gpa,
            8192,
            BlobCacheMode::WriteCombining,
            &[PfnRun {
                guest_pfn: boundary_pfn - 1,
                page_count: 2,
            }],
        )
        .is_err()
    );

    // The first allowed page right at raw_start + reserved must translate to the exact HPA.
    let spans = validate_pfn_runs_to_spans(
        &regions,
        guest_map_gpa,
        4096,
        BlobCacheMode::WriteCombining,
        &[PfnRun {
            guest_pfn: boundary_pfn,
            page_count: 1,
        }],
    )
    .expect("first page after console prefix must be accepted");
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].guest_gpa, guest_map_gpa);
    assert_eq!(spans[0].host_hpa, raw_start + reserved);
    assert_eq!(spans[0].page_size, NptPageSize::Page4K);
    assert_eq!(spans[0].page_count, 1);

    // Empty remainder (BAR1 completely covered by console) must return None.
    assert!(
        grantable_bar1_excluding_console(
            Some((raw_start..(raw_start + reserved), raw_start)),
            Some(console),
        )
        .is_none()
    );

    // Disjoint separate display GPU keeps the entire BAR1 window grantable.
    let separate_gpu = ConsoleGeometry {
        phys_base: 0xC000_0000,
        ..console
    };
    assert_eq!(
        grantable_bar1_excluding_console(
            Some((raw_start..raw_end, raw_start)),
            Some(separate_gpu),
        ),
        Some((raw_start..raw_end, raw_start))
    );

    // Nonzero in-BAR1 console offset MUST fail closed on BAR1 grants (None) while service RAM
    // grants remain unaffected.
    let offset_console = ConsoleGeometry {
        phys_base: raw_start + (1 << 20),
        ..console
    };
    assert_eq!(
        grantable_bar1_excluding_console(
            Some((raw_start..raw_end, raw_start)),
            Some(offset_console),
        ),
        None
    );
    let ram_only_regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let ram_spans = validate_pfn_runs_to_spans(
        &ram_only_regions,
        guest_map_gpa,
        4096,
        BlobCacheMode::Cached,
        &[PfnRun {
            guest_pfn: 16,
            page_count: 1,
        }],
    )
    .expect("service RAM grants must stay available when BAR1 grants are closed");
    assert_eq!(ram_spans[0].host_hpa, 0x0002_0000_0000 + (16 << 12));

    // Unrepresentable pitch (stride_pixels * 4 > u16::MAX) must fail closed, never Disjoint.
    let bad_pitch = ConsoleGeometry {
        phys_base: 0xC000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 20_000,
        is_bgrx: true,
    };
    assert_eq!(
        classify_bar1_console_overlap(bad_pitch, raw_start, 256 << 20),
        Bar1ConsoleOverlap::OffsetOrPartial
    );
    assert_eq!(
        grantable_bar1_excluding_console(Some((raw_start..raw_end, raw_start)), Some(bad_pitch)),
        None
    );
}

#[test]
fn lifecycle_gates_probe_relocation_teardown_and_rejects_ambiguous_or_partial_samples() {
    let mut lc = Bar1ConsoleLifecycle::new();
    assert!(lc.host_bar1_allowed());

    let geom = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 2048,
        is_bgrx: true,
    };
    let coords = geom.sample_coords().unwrap();

    // All-black snapshot must never verify (neither Direct nor ShiftedZeroFb).
    let uniform = PanelSnapshot {
        coords,
        pixels: [0; PANEL_SAMPLE_COUNT],
        pre_minus_64k: [Some(0); PANEL_SAMPLE_COUNT],
        pre_plus_64k: [Some(0); PANEL_SAMPLE_COUNT],
    };
    let shifted_uniform = [Some(0u32); PANEL_SAMPLE_COUNT];
    let check_uniform = uniform.evaluate(&[0; PANEL_SAMPLE_COUNT], &shifted_uniform);
    assert!(!check_uniform.verified());
    assert_eq!(check_uniform.verified_mapping(), None);

    // Vertical stripe pattern: non-uniform horizontally (col0 != col1) yet identical across
    // y and y +/- 8. Matches BOTH Direct and ShiftedZeroFb, so it MUST be rejected as ambiguous.
    let mut vstripe_px = [0u32; PANEL_SAMPLE_COUNT];
    let mut vstripe_m64 = [None; PANEL_SAMPLE_COUNT];
    let mut vstripe_p64 = [None; PANEL_SAMPLE_COUNT];
    let mut vstripe_post_m64 = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        let color = if i % 2 == 0 { 0x0011_2233 } else { 0x0044_5566 };
        vstripe_px[i] = color;
        if i >= 2 {
            vstripe_m64[i] = Some(color);
            vstripe_post_m64[i] = Some(color);
        }
        if i < PANEL_SAMPLE_COUNT - 2 {
            vstripe_p64[i] = Some(color);
        }
    }
    let vstripe_snap = PanelSnapshot {
        coords,
        pixels: vstripe_px,
        pre_minus_64k: vstripe_m64,
        pre_plus_64k: vstripe_p64,
    };
    let vstripe_direct = vstripe_snap.evaluate(&vstripe_px, &vstripe_post_m64);
    assert_eq!(vstripe_direct.direct_contrast_pairs, 0);
    assert_eq!(vstripe_direct.shifted_contrast_pairs, 0);
    assert_eq!(vstripe_direct.verified_mapping(), None);

    // Even if bottom rows read 0 past framebuffer (as on a 32 KiB or 64 KiB shift on vertical
    // stripes), zero vertical contrast still rejects ShiftedZeroFb.
    let mut vstripe_bottom_zero = vstripe_px;
    vstripe_bottom_zero[PANEL_SAMPLE_COUNT - 2] = 0;
    vstripe_bottom_zero[PANEL_SAMPLE_COUNT - 1] = 0;
    let vstripe_shifted = vstripe_snap.evaluate(&vstripe_bottom_zero, &vstripe_post_m64);
    assert_eq!(vstripe_shifted.verified_mapping(), None);

    // Build a realistic non-periodic pre-probe snapshot with distinct colors at y, y-8, y+8.
    let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
    let mut pre_minus_64k = [None; PANEL_SAMPLE_COUNT];
    let mut pre_plus_64k = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        pixels[i] = 0x0010_2030 + (i as u32) * 0x0001_0101;
        if i >= 2 {
            pre_minus_64k[i] = Some(0x0040_5060 + (i as u32) * 0x0001_0101);
        }
        if i < PANEL_SAMPLE_COUNT - 2 {
            pre_plus_64k[i] = Some(0x0070_8090 + (i as u32) * 0x0001_0101);
        }
    }
    let snap = PanelSnapshot {
        coords,
        pixels,
        pre_minus_64k,
        pre_plus_64k,
    };

    // Valid TU106 ShiftedZeroFb(64 KiB): BAR1[off - 64 KiB] == pre[off] AND
    // BAR1[off] == pre[off + 64 KiB] (with bottom rows past end reading 0).
    let mut shifted_exact_readback = [0u32; PANEL_SAMPLE_COUNT];
    let mut shifted_minus_64k = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        shifted_exact_readback[i] = pre_plus_64k[i].unwrap_or(0);
        if i >= 2 {
            shifted_minus_64k[i] = Some(pixels[i]);
        }
    }
    let check_shifted = snap.evaluate(&shifted_exact_readback, &shifted_minus_64k);
    assert_eq!(check_shifted.exact_matches, 0);
    assert_eq!(check_shifted.shifted_64k_eligible, PANEL_SAMPLE_COUNT - 2);
    assert_eq!(check_shifted.shifted_64k_matches, PANEL_SAMPLE_COUNT - 2);
    assert_eq!(check_shifted.shifted_p64k_eligible, PANEL_SAMPLE_COUNT - 2);
    assert_eq!(check_shifted.shifted_p64k_matches, PANEL_SAMPLE_COUNT - 2);
    assert!(check_shifted.shifted_contrast_pairs >= 2);
    assert_eq!(
        check_shifted.verified_mapping(),
        Some(ConsoleBar1Mapping::ShiftedZeroFb {
            vram_base_bytes: TU106_ZERO_FB_SHIFT_BYTES,
        })
    );

    // Partial mismatch in shifted readback (or unexpected shift like 32 KiB) must NOT verify.
    let mut partial_shifted = shifted_minus_64k;
    partial_shifted[5] = Some(0xDEAD_BEEF);
    let check_partial = snap.evaluate(&shifted_exact_readback, &partial_shifted);
    assert!(!check_partial.verified());

    // Matching BAR1[off - 64 KiB] alone without BAR1[off] == pre[off + 64 KiB] must NOT verify.
    let wrong_exact = [0xFFFF_FFFF; PANEL_SAMPLE_COUNT];
    let check_missing_plus = snap.evaluate(&wrong_exact, &shifted_minus_64k);
    assert!(!check_missing_plus.verified());

    // Probe suspends host BAR1; partial mismatch keeps it suspended.
    assert!(lc.begin_probe(1));
    assert!(!lc.host_bar1_allowed());
    assert_eq!(lc.vram_shift_bytes(), 0);
    assert!(!lc.begin_probe(2));
    assert_eq!(
        lc.verify_service(
            1,
            Some(0xE000_0000),
            Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
            0xE000_0000,
            8_847_360,
            check_partial,
        ),
        None
    );
    assert!(!lc.host_bar1_allowed());

    // TU106 -64 KiB match verifies as ShiftedZeroFb and unlocks host BAR1.
    assert_eq!(
        lc.verify_service(
            1,
            Some(0xE000_0000),
            Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
            0xE000_0000,
            8_847_360,
            check_shifted,
        ),
        Some(ConsoleBar1Mapping::ShiftedZeroFb {
            vram_base_bytes: TU106_ZERO_FB_SHIFT_BYTES,
        })
    );
    assert!(lc.host_bar1_allowed());
    assert_eq!(lc.vram_shift_bytes(), TU106_ZERO_FB_SHIFT_BYTES);
    assert!(matches!(
        lc.state(),
        Bar1AccessState::ServiceVerified {
            generation: 1,
            mapping: ConsoleBar1Mapping::ShiftedZeroFb {
                vram_base_bytes: TU106_ZERO_FB_SHIFT_BYTES
            },
            ..
        }
    ));

    // Guest BAR relocation or MEM_SPACE off immediately revokes verified access.
    assert!(lc.on_service_bar1_change(None));
    assert!(!lc.host_bar1_allowed());
    assert_eq!(lc.vram_shift_bytes(), 0);
    assert!(matches!(lc.state(), Bar1AccessState::ProbingSuspended { generation: 1 }));

    // Direct 16/16 + pre_minus_64k match verifies uniquely as ConsoleBar1Mapping::Direct.
    let check_ok = snap.evaluate(&pixels, &pre_minus_64k);
    assert_eq!(check_ok.verified_mapping(), Some(ConsoleBar1Mapping::Direct));
    assert_eq!(
        lc.verify_service(
            1,
            Some(0xE000_0000),
            Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
            0xE000_0000,
            8_847_360,
            check_ok,
        ),
        Some(ConsoleBar1Mapping::Direct)
    );
    assert!(lc.begin_teardown());
    assert!(!lc.host_bar1_allowed());
    assert_eq!(lc.vram_shift_bytes(), 0);

    // Starting a new probe while still in TeardownSuspended must be rejected.
    assert!(!lc.begin_probe(2));
    assert!(!lc.host_bar1_allowed());

    // Quarantined domain or virtual BAR1_BLOCK must keep host BAR1 closed.
    assert!(!lc.restore_host(true, true, true));
    assert!(!lc.host_bar1_allowed());
    assert!(!lc.restore_host(true, false, false));
    assert!(!lc.host_bar1_allowed());
    assert!(!lc.restore_host(false, false, true));
    assert!(!lc.host_bar1_allowed());

    // Clean FLR + unquarantined + physical BAR1 aperture restores host ownership.
    assert!(lc.restore_host(true, false, true));
    assert!(lc.host_bar1_allowed());
    assert_eq!(lc.vram_shift_bytes(), 0);
    assert_eq!(lc.state(), Bar1AccessState::HostOwned);

    // Post-restore exit notifications or early spawn failures in HostOwned must be no-ops.
    assert!(!lc.begin_teardown());
    assert!(lc.host_bar1_allowed());
    assert_eq!(lc.state(), Bar1AccessState::HostOwned);

    // Disjoint probe cancellation returns to HostOwned only for matching generation.
    assert!(lc.begin_probe(2));
    assert!(!lc.cancel_disjoint_probe(1));
    assert!(!lc.host_bar1_allowed());
    assert!(lc.cancel_disjoint_probe(2));
    assert!(lc.host_bar1_allowed());
    assert_eq!(lc.state(), Bar1AccessState::HostOwned);
}

#[test]
fn console_overlap_distinguishes_separate_gpu_base_aligned_and_nonzero_in_bar_offset() {
    let base = 0xE000_0000u64;
    let size = 256u64 << 20;
    let make = |phys_base| ConsoleGeometry {
        phys_base,
        width: 1920,
        height: 1080,
        stride_pixels: 2048,
        is_bgrx: true,
    };

    // Exact match at BAR1 offset 0 -> BaseAligned.
    assert_eq!(
        classify_bar1_console_overlap(make(base), base, size),
        Bar1ConsoleOverlap::BaseAligned
    );
    // Separate GPU below or above BAR1 -> Disjoint.
    assert_eq!(
        classify_bar1_console_overlap(make(0xC000_0000), base, size),
        Bar1ConsoleOverlap::Disjoint
    );
    assert_eq!(
        classify_bar1_console_overlap(make(base + size), base, size),
        Bar1ConsoleOverlap::Disjoint
    );
    // Non-zero offset inside BAR1 -> OffsetOrPartial (must suspend, must not treat as separate GPU).
    assert_eq!(
        classify_bar1_console_overlap(make(base + 0x10_0000), base, size),
        Bar1ConsoleOverlap::OffsetOrPartial
    );
    // BAR1 smaller than console -> OffsetOrPartial.
    assert_eq!(
        classify_bar1_console_overlap(make(base), base, 4 << 20),
        Bar1ConsoleOverlap::OffsetOrPartial
    );
}

#[test]
fn bar1_row_clipping_handles_divisible_and_non_divisible_pitches() {
    let shift = TU106_ZERO_FB_SHIFT_BYTES; // 65_536 bytes

    // Divisible pitch: stride=2048 (pitch=8192 B, 65536 / 8192 = 8 exact rows).
    for y in 0..8 {
        assert_eq!(clip_bar1_row_words(0, y, 1920, 2048, shift), None);
        assert_eq!(bar1_pixel_word_offset(100, y, 2048, shift), None);
    }
    assert_eq!(
        clip_bar1_row_words(0, 8, 1920, 2048, shift),
        Some(Bar1RowClip {
            skip_pixels: 0,
            len_pixels: 1920,
            bar1_word_offset: 0,
        })
    );
    assert_eq!(bar1_pixel_word_offset(100, 8, 2048, shift), Some(100));

    // Non-divisible pitch: width=1920, stride=1920 (pitch=7680 B).
    // 8 * 7680 = 61440 B; 65536 - 61440 = 4096 B = 1024 leading pixels clipped on row 8!
    for y in 0..8 {
        assert_eq!(clip_bar1_row_words(0, y, 1920, 1920, shift), None);
    }
    assert_eq!(
        clip_bar1_row_words(0, 8, 1920, 1920, shift),
        Some(Bar1RowClip {
            skip_pixels: 1024,
            len_pixels: 896,
            bar1_word_offset: 0,
        })
    );
    // Sub-rect completely inside the clipped prefix of row 8 is skipped.
    assert_eq!(clip_bar1_row_words(100, 8, 500, 1920, shift), None);
    // Sub-rect straddling x=1024 clips exactly 24 leading pixels.
    assert_eq!(
        clip_bar1_row_words(1000, 8, 100, 1920, shift),
        Some(Bar1RowClip {
            skip_pixels: 24,
            len_pixels: 76,
            bar1_word_offset: 0,
        })
    );
    // Sub-rect strictly past x=1024 on row 8 writes with zero skip.
    assert_eq!(
        clip_bar1_row_words(1100, 8, 100, 1920, shift),
        Some(Bar1RowClip {
            skip_pixels: 0,
            len_pixels: 100,
            bar1_word_offset: 76,
        })
    );
    // Row 9 starts immediately at word 896 (contiguous after row 8's 896 written pixels).
    assert_eq!(
        clip_bar1_row_words(0, 9, 1920, 1920, shift),
        Some(Bar1RowClip {
            skip_pixels: 0,
            len_pixels: 1920,
            bar1_word_offset: 896,
        })
    );
    assert_eq!(bar1_pixel_word_offset(1023, 8, 1920, shift), None);
    assert_eq!(bar1_pixel_word_offset(1024, 8, 1920, shift), Some(0));

    // Padded non-divisible pitch: width=1920, stride=2000 (pitch=8000 B).
    // 8 * 8000 = 64000 B -> skip 1536 B = 384 px on row 8; row 9 starts at word 1616 (1536 + 80 pad).
    assert_eq!(
        clip_bar1_row_words(0, 8, 1920, 2000, shift),
        Some(Bar1RowClip {
            skip_pixels: 384,
            len_pixels: 1536,
            bar1_word_offset: 0,
        })
    );
    assert_eq!(
        clip_bar1_row_words(0, 9, 1920, 2000, shift),
        Some(Bar1RowClip {
            skip_pixels: 0,
            len_pixels: 1920,
            bar1_word_offset: 1616,
        })
    );

    // Unaligned non-4-byte shift is always rejected.
    assert_eq!(clip_bar1_row_words(0, 10, 100, 1920, 65_537), None);
}

#[test]
fn generation_scoped_teardown_never_suspends_a_newer_verified_service() {
    let console = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let reserved = console.reserved_bytes().unwrap();
    let raw_bar1 = Some((0xE000_0000..(0xE000_0000 + (256 << 20)), 0xE000_0000));
    let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
    let mut pre_minus_64k = [None; PANEL_SAMPLE_COUNT];
    let mut pre_plus_64k = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        pixels[i] = 0x0010_0000 + (i as u32) * 0x01_0101;
        if i >= 2 {
            pre_minus_64k[i] = Some(0x0040_0000 + (i as u32) * 0x02_0202);
        }
        if i + 2 < PANEL_SAMPLE_COUNT {
            pre_plus_64k[i] = Some(0x0070_0000 + (i as u32) * 0x03_0303);
        }
    }
    let snap = PanelSnapshot {
        coords: console.sample_coords().unwrap(),
        pixels,
        pre_minus_64k,
        pre_plus_64k,
    };
    let check = snap.evaluate(&pixels, &pre_minus_64k);
    assert_eq!(check.verified_mapping(), Some(ConsoleBar1Mapping::Direct));

    let mut lc = Bar1ConsoleLifecycle::new();
    assert_eq!(lc.active_generation(), None);

    // Generation 1 probes, verifies, tears down, and restores HostOwned.
    assert!(lc.begin_probe(1));
    assert_eq!(lc.active_generation(), Some(1));
    assert_eq!(
        lc.verify_service(1, Some(0xE000_0000), raw_bar1.clone(), console.phys_base, reserved, check),
        Some(ConsoleBar1Mapping::Direct)
    );
    assert!(lc.begin_teardown_for(1));
    assert!(!lc.host_bar1_allowed());
    assert!(lc.restore_host(true, false, true));
    assert!(lc.host_bar1_allowed());
    assert_eq!(lc.active_generation(), None);

    // Generation 2 probes and verifies live physical BAR1 scanout.
    assert!(lc.begin_probe(2));
    assert_eq!(lc.active_generation(), Some(2));
    assert_eq!(
        lc.verify_service(2, Some(0xE000_0000), raw_bar1, console.phys_base, reserved, check),
        Some(ConsoleBar1Mapping::Direct)
    );
    assert!(lc.host_bar1_allowed());

    // A stale teardown call for generation 1 MUST be ignored so generation 2's display stays live.
    assert!(!lc.begin_teardown_for(1));
    assert!(lc.host_bar1_allowed());
    assert!(matches!(lc.state(), Bar1AccessState::ServiceVerified { generation: 2, .. }));

    // A matching teardown call for generation 2 suspends cleanly.
    assert!(lc.begin_teardown_for(2));
    assert!(!lc.host_bar1_allowed());
    assert_eq!(lc.state(), Bar1AccessState::TeardownSuspended { generation: 2 });
}

#[test]
fn service_owns_physical_display_covers_both_probing_and_verified_states() {
    let console = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let reserved = console.reserved_bytes().unwrap();
    let raw_bar1 = Some((0xE000_0000..(0xE000_0000 + (256u64 << 20)), console.phys_base));
    let mut lc = Bar1ConsoleLifecycle::new();
    assert!(!lc.service_owns_physical_display());

    // Immediately upon probe start (before OP_HELLO or BAR1 verify completes), the service owns
    // the physical display GPU so early app close must NOT trigger PCIe FLR panel blanking.
    assert!(lc.begin_probe(1));
    assert!(lc.service_owns_physical_display());
    assert!(!lc.host_bar1_allowed());

    let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
    let mut pre_minus_64k = [None; PANEL_SAMPLE_COUNT];
    let mut pre_plus_64k = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        pixels[i] = 0x0010_0000 + (i as u32) * 0x01_0101;
        if i >= 2 {
            pre_minus_64k[i] = Some(0x0040_0000 + (i as u32) * 0x02_0202);
        }
        if i + 2 < PANEL_SAMPLE_COUNT {
            pre_plus_64k[i] = Some(0x0070_0000 + (i as u32) * 0x03_0303);
        }
    }
    let snap = PanelSnapshot {
        coords: console.sample_coords().unwrap(),
        pixels,
        pre_minus_64k,
        pre_plus_64k,
    };
    let check = snap.evaluate(&pixels, &pre_minus_64k);
    assert!(lc.verify_service(1, Some(0xE000_0000), raw_bar1, console.phys_base, reserved, check).is_some());
    assert!(lc.service_owns_physical_display());

    // Only once explicit teardown begins (or after host restore) does service display ownership clear.
    assert!(lc.begin_teardown_for(1));
    assert!(!lc.service_owns_physical_display());
    assert!(lc.restore_host(true, false, true));
    assert!(!lc.service_owns_physical_display());
}
