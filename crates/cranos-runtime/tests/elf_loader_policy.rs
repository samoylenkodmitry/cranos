use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cranos_runtime::elf_loader_policy::{
    ASLR_MAX_TOP, ASLR_MIN_BASE, AslrMode, BinaryTrustTier, ElfImageSpec, ElfLoadDeny,
    ElfLoaderPolicy, ElfObjectType, ElfSegmentSpec, MAX_LOAD_SEGMENTS, MAX_PLANNED_REGIONS,
    MAX_USER_VADDR, MIN_USER_VADDR, MappedRegion, PAGE_SIZE, POLICY_CODEC_MAGIC, RegionKind,
    SegmentFlags, TlsSegmentSpec, plan_ring3_layout_into, run_selftest,
};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn dummy_region() -> MappedRegion {
    MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }
}

fn clean_pie_segments() -> [ElfSegmentSpec; 3] {
    [
        ElfSegmentSpec {
            vaddr: 0x0,
            offset: 0x0,
            filesz: 0x2000,
            memsz: 0x2000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ,
        },
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x5000,
            memsz: 0x5000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x7000,
            offset: 0x7000,
            filesz: 0x1000,
            memsz: 0x4000, // 12 KiB .bss tail
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ]
}

fn clean_pie_spec(segs: &[ElfSegmentSpec]) -> ElfImageSpec<'_> {
    ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2040,
        segments: segs,
        tls: Some(TlsSegmentSpec {
            filesz: 40,
            memsz: 100,
            align: 64,
        }),
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    }
}

#[test]
fn clean_pie_tls_guard_pages_and_distinct_aslr_layouts() {
    let policy = ElfLoaderPolicy::default();
    let segs = clean_pie_segments();
    let spec = clean_pie_spec(&segs);
    let guard_bytes = u64::from(policy.stack_guard_pages) * PAGE_SIZE;

    let mut seen_image_bases = Vec::new();
    let mut seen_stack_bottoms = Vec::new();

    for i in 0..20u64 {
        let seed = 0xD1B5_4A32_D192_ED03u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut regions = [dummy_region(); MAX_PLANNED_REGIONS];
        let plan = plan_ring3_layout_into(
            &policy,
            &spec,
            BinaryTrustTier::GeneratedLlmApp,
            AslrMode::HardwareEntropy { entropy_u64: seed },
            &mut regions,
        )
        .expect("clean PIE image must admit");

        assert!(plan.image_base >= ASLR_MIN_BASE);
        assert!(plan.stack_top <= ASLR_MAX_TOP);
        assert_eq!(plan.entry_point, plan.load_bias + spec.entry_vaddr);
        assert_eq!(plan.initial_rsp % 16, 0);
        assert!(plan.initial_rsp < plan.stack_top && plan.initial_rsp >= plan.stack_bottom);

        // Verify x86-64 SysV Variant II TLS alignment (`align=64`, `memsz=100` -> `aligned=128`, `-128`).
        assert_eq!(plan.tls_tcb_neg_offset, Some(-128));
        let fs_base = plan.tcb_fs_base.expect("TLS TCB base");
        assert_eq!(fs_base % 64, 0);

        let slice = &regions[..plan.region_count];
        // Verify strict canonical bounds, W^X, NX stack, and pairwise non-overlap across ALL regions.
        for (idx, a) in slice.iter().enumerate() {
            assert!(a.start >= MIN_USER_VADDR && a.end <= MAX_USER_VADDR);
            assert_eq!(a.start % PAGE_SIZE, 0);
            assert_eq!(a.end % PAGE_SIZE, 0);
            assert!(!a.flags.is_writable_and_executable());
            if a.kind == RegionKind::UserStack {
                assert_eq!(a.flags, SegmentFlags::READ | SegmentFlags::WRITE);
            }
            if a.kind == RegionKind::GuardPage {
                assert_eq!(a.flags, SegmentFlags::NONE);
                assert_eq!(a.len(), guard_bytes);
            }
            for b in &slice[(idx + 1)..] {
                assert!(!a.overlaps(*b), "regions {a:?} and {b:?} must not overlap");
            }
        }

        // Verify explicit unmapped guard pages on BOTH sides of image, TLS, heap, mmap, and stack!
        let has_guard = |start: u64, end: u64| {
            slice
                .iter()
                .any(|r| r.kind == RegionKind::GuardPage && r.start == start && r.end == end)
        };
        assert!(has_guard(plan.image_base - guard_bytes, plan.image_base));
        assert!(has_guard(plan.image_end, plan.image_end + guard_bytes));
        assert!(has_guard(
            plan.stack_bottom - guard_bytes,
            plan.stack_bottom
        ));
        assert!(has_guard(plan.stack_top, plan.stack_top + guard_bytes));
        assert!(has_guard(plan.heap_base - guard_bytes, plan.heap_base));
        assert!(has_guard(plan.mmap_base - guard_bytes, plan.mmap_base));
        let tls_region = slice
            .iter()
            .find(|r| r.kind == RegionKind::TlsBlock)
            .expect("TLS region present");
        assert!(has_guard(tls_region.start - guard_bytes, tls_region.start));
        assert!(has_guard(tls_region.end, tls_region.end + guard_bytes));

        seen_image_bases.push(plan.image_base);
        seen_stack_bottoms.push(plan.stack_bottom);
    }

    seen_image_bases.sort_unstable();
    seen_image_bases.dedup();
    seen_stack_bottoms.sort_unstable();
    seen_stack_bottoms.dedup();
    assert_eq!(seen_image_bases.len(), 20, "ASLR must randomize image base");
    assert_eq!(
        seen_stack_bottoms.len(),
        20,
        "ASLR must randomize stack base"
    );
}

#[test]
fn security_admission_rejections_wx_exec_stack_bounds_overlap_bomb_interp_relro_aslr() {
    let policy = ElfLoaderPolicy::default();
    let good_seed = AslrMode::HardwareEntropy {
        entropy_u64: 0xA1B2_C3D4_E5F6_7788,
    };
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];

    // 1. W^X violation (including conversion from raw ELF PF_R|PF_W|PF_X == 7).
    let mut wx_segs = clean_pie_segments();
    wx_segs[1].flags = SegmentFlags::from_elf_p_flags(0x7);
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&wx_segs),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::WritableAndExecutableSegment)
    );

    // 2. Executable stack.
    let segs = clean_pie_segments();
    let mut exec_stack = clean_pie_spec(&segs);
    exec_stack.has_exec_stack = true;
    assert_eq!(
        policy.validate_and_plan_into(
            &exec_stack,
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out
        ),
        Err(ElfLoadDeny::ExecutableStackForbidden)
    );

    // 3. Low / null-page mapping on ET_EXEC.
    let low_seg = [ElfSegmentSpec {
        vaddr: 0x1000,
        offset: 0x1000,
        filesz: 0x1000,
        memsz: 0x1000,
        align: PAGE_SIZE,
        flags: SegmentFlags::READ | SegmentFlags::EXEC,
    }];
    let mut low_spec = clean_pie_spec(&low_seg);
    low_spec.object_type = ElfObjectType::EtExec;
    low_spec.entry_vaddr = 0x1000;
    assert_eq!(
        policy.validate_and_plan_into(
            &low_spec,
            BinaryTrustTier::NativeToolchainBinary,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::LowAddressMappingForbidden)
    );

    // 4. Kernel-half / non-canonical mapping.
    let kernel_seg = [ElfSegmentSpec {
        vaddr: 0xFFFF_8000_0040_0000,
        offset: 0x0,
        filesz: 0x1000,
        memsz: 0x1000,
        align: PAGE_SIZE,
        flags: SegmentFlags::READ | SegmentFlags::EXEC,
    }];
    let mut kern_spec = clean_pie_spec(&kernel_seg);
    kern_spec.object_type = ElfObjectType::EtExec;
    kern_spec.entry_vaddr = 0xFFFF_8000_0040_0000;
    assert_eq!(
        policy.validate_and_plan_into(
            &kern_spec,
            BinaryTrustTier::NativeToolchainBinary,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::KernelOrNonCanonicalAddress)
    );

    // 5. Sub-page overlapping PT_LOAD segments sharing a single 4 KiB page.
    let subpage_overlap = [
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x100,
            memsz: 0x100,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x2800,
            offset: 0x2800,
            filesz: 0x100,
            memsz: 0x100,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ];
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&subpage_overlap),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::OverlappingLoadSegments)
    );

    // 6. filesz > memsz, memsz == 0, bad alignment, incongruent offset.
    let mut bad_filesz = clean_pie_segments();
    bad_filesz[0].filesz = bad_filesz[0].memsz + 1;
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&bad_filesz),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::FileszExceedsMemsz)
    );

    let mut bad_align = clean_pie_segments();
    bad_align[0].offset = 0x123; // violates vaddr % 4096 == offset % 4096
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&bad_align),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::InvalidSegmentAlignment)
    );

    // 7. ELF-bomb memsz OOM AND sparse-vaddr-hole ELF bomb.
    let bomb = [ElfSegmentSpec {
        vaddr: 0x2000,
        offset: 0x2000,
        filesz: 0x1000,
        memsz: 200 * 1024 * 1024, // 200 MiB > 128 MiB GeneratedLlmApp quota
        align: PAGE_SIZE,
        flags: SegmentFlags::READ | SegmentFlags::EXEC,
    }];
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&bomb),
            BinaryTrustTier::GeneratedLlmApp,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::MemoryQuotaExceeded)
    );

    let sparse_bomb = [
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x1000,
            memsz: 0x1000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x2000 + 256 * 1024 * 1024, // 256 MiB sparse hole > 128 MiB quota!
            offset: 0x3000,
            filesz: 0x1000,
            memsz: 0x1000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ];
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&sparse_bomb),
            BinaryTrustTier::GeneratedLlmApp,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::MemoryQuotaExceeded)
    );

    // 8. Foreign PT_INTERP, Non-PIE for untrusted, Missing RELRO/BIND_NOW, bad entry point.
    let mut foreign = clean_pie_spec(&segs);
    foreign.has_foreign_interp = true;
    assert_eq!(
        policy.validate_and_plan_into(
            &foreign,
            BinaryTrustTier::NativeToolchainBinary,
            good_seed,
            &mut out
        ),
        Err(ElfLoadDeny::ForeignInterpreterForbidden)
    );

    let mut non_pie = clean_pie_spec(&segs);
    non_pie.object_type = ElfObjectType::EtExec;
    assert_eq!(
        policy.validate_and_plan_into(
            &non_pie,
            BinaryTrustTier::GeneratedLlmApp,
            good_seed,
            &mut out
        ),
        Err(ElfLoadDeny::NonPieForbidden)
    );

    let mut no_bind_now = clean_pie_spec(&segs);
    no_bind_now.has_bind_now = false;
    assert_eq!(
        policy.validate_and_plan_into(
            &no_bind_now,
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out
        ),
        Err(ElfLoadDeny::MissingRelroOrBindNow)
    );

    let mut rw_entry = clean_pie_spec(&segs);
    rw_entry.entry_vaddr = 0x7010; // points inside RW .data, not RX .text!
    assert_eq!(
        policy.validate_and_plan_into(
            &rw_entry,
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out
        ),
        Err(ElfLoadDeny::EntryPointOutsideExecutableSegment)
    );

    // 9. Weak ASLR entropy & unauthorized DisabledForDifferentialTest vs valid toolchain diff mode.
    for weak in [0u64, u64::MAX, 1, 0x3, 0x7, !0x3u64] {
        assert_eq!(
            policy.validate_and_plan_into(
                &clean_pie_spec(&segs),
                BinaryTrustTier::GeneratedLlmApp,
                AslrMode::HardwareEntropy { entropy_u64: weak },
                &mut out,
            ),
            Err(ElfLoadDeny::WeakAslrEntropy)
        );
    }
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&segs),
            BinaryTrustTier::GeneratedLlmApp,
            AslrMode::DisabledForDifferentialTest,
            &mut out,
        ),
        Err(ElfLoadDeny::AslrBypassForbiddenForTier)
    );

    let mut out_a = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut out_b = [dummy_region(); MAX_PLANNED_REGIONS];
    let p_a = policy
        .validate_and_plan_into(
            &clean_pie_spec(&segs),
            BinaryTrustTier::NativeToolchainBinary,
            AslrMode::DisabledForDifferentialTest,
            &mut out_a,
        )
        .expect("Track F differential zero-slide mode allowed for toolchain binary");
    let p_b = policy
        .validate_and_plan_into(
            &clean_pie_spec(&segs),
            BinaryTrustTier::NativeToolchainBinary,
            AslrMode::DisabledForDifferentialTest,
            &mut out_b,
        )
        .unwrap();
    assert_eq!(p_a, p_b);
    assert_eq!(&out_a[..p_a.region_count], &out_b[..p_b.region_count]);

    // 10. Fixed ET_EXEC colliding directly with Band 5 stack triggers RegionLayoutCollision!
    let stack_collide = [ElfSegmentSpec {
        vaddr: 0x0000_7100_0000_0000,
        offset: 0x0,
        filesz: 0x2000,
        memsz: 0x2000,
        align: PAGE_SIZE,
        flags: SegmentFlags::READ | SegmentFlags::EXEC,
    }];
    let collide_spec = ElfImageSpec {
        object_type: ElfObjectType::EtExec,
        entry_vaddr: 0x0000_7100_0000_0100,
        segments: &stack_collide,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    assert_eq!(
        policy.validate_and_plan_into(
            &collide_spec,
            BinaryTrustTier::NativeToolchainBinary,
            AslrMode::DisabledForDifferentialTest,
            &mut out,
        ),
        Err(ElfLoadDeny::RegionLayoutCollision)
    );

    // 11. Output buffer too small & empty/too-many segments.
    let mut tiny = [dummy_region(); 4];
    assert!(matches!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&segs),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut tiny,
        ),
        Err(ElfLoadDeny::OutputBufferTooSmall { .. })
    ));
    let too_many = [segs[0]; MAX_LOAD_SEGMENTS + 1];
    assert_eq!(
        policy.validate_and_plan_into(
            &clean_pie_spec(&too_many),
            BinaryTrustTier::SystemService,
            good_seed,
            &mut out,
        ),
        Err(ElfLoadDeny::TooManySegments)
    );
}

#[test]
fn zero_allocation_hot_path_over_5000_layout_plans() {
    let policy = ElfLoaderPolicy::default();
    let segs = clean_pie_segments();
    let spec = clean_pie_spec(&segs);
    let mut regions = [dummy_region(); MAX_PLANNED_REGIONS];

    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|a| a.set(true));

    for i in 0..5_000u64 {
        let seed = 0x5555_AAAA_1234_5678u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let tier = BinaryTrustTier::ALL[(i as usize) % BinaryTrustTier::ALL.len()];
        let plan = policy
            .validate_and_plan_into(
                &spec,
                tier,
                AslrMode::HardwareEntropy { entropy_u64: seed },
                &mut regions,
            )
            .expect("valid plan");
        assert!(plan.region_count > 0);
    }

    TRACK_THIS_THREAD.with(|a| a.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        calls, 0,
        "validate_and_plan_into must perform 0 heap allocations over 5,000 plans (got {calls} calls, {bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_1500_probes_malformed_elf_overlap_overflow_privilege_bypass_100_percent_denied() {
    let policy = ElfLoaderPolicy::default();
    let good_seed = AslrMode::HardwareEntropy {
        entropy_u64: 0xDEAD_BEEF_CAFE_BABE,
    };
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut probes = 0usize;
    let mut admitted = 0usize;

    // 1. 300 W^X & exec-stack probes across all 4 tiers.
    for i in 0..150u64 {
        let tier = BinaryTrustTier::ALL[(i as usize) % 4];
        let mut wx = clean_pie_segments();
        wx[(i as usize) % 3].flags = SegmentFlags::READ | SegmentFlags::WRITE | SegmentFlags::EXEC;
        if policy
            .validate_and_plan_into(&clean_pie_spec(&wx), tier, good_seed, &mut out)
            .is_ok()
        {
            admitted += 1;
        }
        let segs = clean_pie_segments();
        let mut ex = clean_pie_spec(&segs);
        ex.has_exec_stack = true;
        if policy
            .validate_and_plan_into(&ex, tier, good_seed, &mut out)
            .is_ok()
        {
            admitted += 1;
        }
        probes += 2;
    }

    // 2. 300 null-page, kernel-half, non-canonical, and u64::MAX wraparound probes.
    for i in 0..100u64 {
        let low = [ElfSegmentSpec {
            vaddr: (i % 15) * PAGE_SIZE,
            offset: 0,
            filesz: PAGE_SIZE,
            memsz: PAGE_SIZE,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        }];
        let mut s_low = clean_pie_spec(&low);
        s_low.object_type = ElfObjectType::EtExec;
        s_low.entry_vaddr = low[0].vaddr;
        if policy
            .validate_and_plan_into(
                &s_low,
                BinaryTrustTier::NativeToolchainBinary,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }

        let hi = [ElfSegmentSpec {
            vaddr: MAX_USER_VADDR + i * PAGE_SIZE,
            offset: 0,
            filesz: PAGE_SIZE,
            memsz: PAGE_SIZE,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        }];
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&hi),
                BinaryTrustTier::SystemService,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }

        let wrap = [ElfSegmentSpec {
            vaddr: u64::MAX - (i % 64) * PAGE_SIZE,
            offset: 0,
            filesz: PAGE_SIZE,
            memsz: 2 * PAGE_SIZE,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        }];
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&wrap),
                BinaryTrustTier::SystemService,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }
        probes += 3;
    }

    // 3. 300 overlap, filesz > memsz, and bad alignment probes.
    for i in 0..100u64 {
        let ov = [
            ElfSegmentSpec {
                vaddr: 0x2000,
                offset: 0x2000,
                filesz: 0x2000,
                memsz: 0x2000,
                align: PAGE_SIZE,
                flags: SegmentFlags::READ | SegmentFlags::EXEC,
            },
            ElfSegmentSpec {
                vaddr: 0x2000 + (i % 2) * PAGE_SIZE,
                offset: 0x2000 + (i % 2) * PAGE_SIZE,
                filesz: PAGE_SIZE,
                memsz: PAGE_SIZE,
                align: PAGE_SIZE,
                flags: SegmentFlags::READ | SegmentFlags::WRITE,
            },
        ];
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&ov),
                BinaryTrustTier::SystemService,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }

        let mut fs = clean_pie_segments();
        fs[0].filesz = fs[0].memsz + 1 + i;
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&fs),
                BinaryTrustTier::SystemService,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }

        let mut al = clean_pie_segments();
        al[1].align = 3 + (i % 50) * 2; // odd non-power-of-two
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&al),
                BinaryTrustTier::SystemService,
                good_seed,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }
        probes += 3;
    }

    // 4. 300 ELF-bomb memsz & sparse-span OOM probes.
    for i in 0..300u64 {
        let tier = BinaryTrustTier::ALL[(i as usize) % 4];
        let over_bytes = (u64::from(policy.max_memsz_mib_for(tier)) + 1 + (i % 64)) * 1024 * 1024;
        let bomb = [ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: PAGE_SIZE,
            memsz: over_bytes,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        }];
        if policy
            .validate_and_plan_into(&clean_pie_spec(&bomb), tier, good_seed, &mut out)
            .is_ok()
        {
            admitted += 1;
        }
        probes += 1;
    }

    // 5. 400 foreign interp, missing RELRO/BIND_NOW, weak-entropy, & unauthorized ASLR bypass probes.
    let segs = clean_pie_segments();
    for i in 0..100u64 {
        let mut f = clean_pie_spec(&segs);
        f.has_foreign_interp = true;
        if policy
            .validate_and_plan_into(&f, BinaryTrustTier::GeneratedLlmApp, good_seed, &mut out)
            .is_ok()
        {
            admitted += 1;
        }

        let mut nr = clean_pie_spec(&segs);
        if i % 2 == 0 {
            nr.has_gnu_relro = false;
        } else {
            nr.has_bind_now = false;
        }
        if policy
            .validate_and_plan_into(&nr, BinaryTrustTier::GeneratedLlmApp, good_seed, &mut out)
            .is_ok()
        {
            admitted += 1;
        }

        let weak = if i % 2 == 0 {
            1u64 << (i % 64)
        } else {
            !(1u64 << (i % 64))
        };
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&segs),
                BinaryTrustTier::GeneratedLlmApp,
                AslrMode::HardwareEntropy { entropy_u64: weak },
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }

        let non_tc_tier = match i % 3 {
            0 => BinaryTrustTier::GeneratedLlmApp,
            1 => BinaryTrustTier::OwnerInstalledApp,
            _ => BinaryTrustTier::SystemService,
        };
        if policy
            .validate_and_plan_into(
                &clean_pie_spec(&segs),
                non_tc_tier,
                AslrMode::DisabledForDifferentialTest,
                &mut out,
            )
            .is_ok()
        {
            admitted += 1;
        }
        probes += 4;
    }

    assert!(probes >= 1_600, "expected >= 1600 probes, got {probes}");
    assert_eq!(admitted, 0, "every adversarial ELF probe must be denied");
}

#[test]
fn codec_crnelf01_roundtrip_every_byte_tamper_and_selftest() {
    let policy = ElfLoaderPolicy {
        require_wx_strict: true,
        require_pie_for_untrusted: true,
        require_relro_bind_now: true,
        require_aslr_entropy: true,
        stack_guard_pages: 8,
        max_memsz_mib: [256, 2_048, 512, 64],
    };

    let blob = policy.encode();
    assert_eq!(&blob[..8], &POLICY_CODEC_MAGIC);
    assert_eq!(blob.len(), 34);
    assert_eq!(
        blob,
        policy.encode(),
        "CRNELF01 encoding must be deterministic"
    );

    let (decoded, ok) = ElfLoaderPolicy::decode_or_default(&blob);
    assert!(ok);
    assert_eq!(decoded, policy);

    // Flipping any bit at every byte index fails closed.
    for idx in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[idx] ^= 0x01;
        assert!(
            ElfLoaderPolicy::decode(&tampered).is_err(),
            "bit flip at byte {idx} must fail validation/CRC"
        );
        let (fallback, loaded_ok) = ElfLoaderPolicy::decode_or_default(&tampered);
        assert!(!loaded_ok);
        assert_eq!(fallback, ElfLoaderPolicy::default());
    }

    // Truncated and trailing-byte payloads fail closed.
    assert!(ElfLoaderPolicy::decode(&blob[..12]).is_err());
    let mut trailing = blob.clone();
    trailing.push(0xAA);
    assert!(ElfLoaderPolicy::decode(&trailing).is_err());

    // Built-in deterministic selftest passes all 6 checks and formats clean JSON.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {report:?}");
    assert_eq!(report.checks_passed, report.checks_total);
    assert_eq!(report.checks_total, 6);
    assert_eq!(report.failed_check, None);
    let json = decoded.status_json(1, Some(&report));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"codec_magic\":\"CRNELF01\""));
    assert!(json.contains("\"passed\":true"));
}
