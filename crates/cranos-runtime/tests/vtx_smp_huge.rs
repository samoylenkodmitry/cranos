use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, EPT_PS_2M_BIT, EptMemoryType, EptPermissions, FEATURE_CONTROL_LOCK,
    FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT, PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP,
    PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST, VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_mmio::decode_mmio_insn;
use cranos_runtime::vtx_smp_huge::{
    EPT_4K_PER_2M, EPT_IPAT_BIT, LAPIC_REG_EOI, LAPIC_REG_ICR_HIGH, LAPIC_REG_ICR_LOW,
    LAPIC_REG_ID, LAPIC_REG_IRR_BASE, LAPIC_REG_ISR_BASE, LAPIC_REG_LVT_TIMER, LAPIC_REG_SVR,
    LAPIC_REG_TIMER_CURRENT, LAPIC_REG_TIMER_DIVIDE, LAPIC_REG_TIMER_INITIAL, LAPIC_REG_TPR,
    LAPIC_REG_VERSION, VTX_LAPIC_MMIO_BASE, VTX_SH_AP_LONG64_GPA, VTX_SH_AP_REAL16_GPA,
    VTX_SH_AP_REALMODE_MAGIC, VTX_SH_EXPECTED_ATOMIC_TOTAL, VTX_SH_IPI_ROUNDS,
    VTX_SH_IPI_VEC_0_TO_1, VTX_SH_MAILBOX_GPA, VTX_SH_RAM_BYTES, VTX_SH_SIPI_VECTOR,
    VTX_SH_VCPU0_CODE_GPA, VTX_SH_VCPU0_ISR_GPA, VTX_SH_VCPU1_ISR_GPA, VtxLazyCowEptModel,
    VtxSmpGuest, VtxSmpHugeError, VtxSmpHugeProbeSummary, VtxSmpRunState, VtxVirtualLapic,
    build_ap_long64_code, build_ap_real16_trampoline, build_bsp_long64_code, build_smp_ipi_isr,
    encode_ept_2m_hugepage, populate_vtx_smp_huge_ram, smp_huge_bsp_guest_state,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    f();
    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.get())
}

fn synthetic_caps() -> VmxCapabilities {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxCapabilities::from_msrs(VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT
                | PROC2_ENABLE_VPID
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_RDTSCP
                | PROC2_ENABLE_INVPCID,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
            | EPT_CAP_PAGE_WALK_4
            | EPT_CAP_MEMORY_TYPE_UC
            | EPT_CAP_MEMORY_TYPE_WB
            | EPT_CAP_2M_PAGES
            | EPT_CAP_1G_PAGES
            | EPT_CAP_INVEPT
            | EPT_CAP_AD_FLAGS
            | EPT_CAP_INVEPT_SINGLE_CONTEXT
            | EPT_CAP_INVEPT_ALL_CONTEXT
            | EPT_CAP_INVVPID
            | EPT_CAP_INVVPID_SINGLE_CONTEXT
            | EPT_CAP_INVVPID_ALL_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    })
    .expect("synthetic caps valid")
}

#[test]
fn ept_2m_hugepages_lazy_cow_split_clone_isolation_zero_alloc_lookup_and_perf() {
    let ram_bytes = 128 * PAGE_2M; // 256 MiB -> 128 hugepages vs 65,536 4K pages
    let base_hpa = 0x1_0000_0000u64;

    // 1. Validate 2 MiB hugepage encoding (PS=1, MT=WB, IPAT=1) and error bounds.
    let e = encode_ept_2m_hugepage(
        base_hpa,
        EptPermissions::RWX,
        EptMemoryType::WriteBack,
        true,
    )
    .expect("valid 2 MiB PDE");
    assert_ne!(e & EPT_PS_2M_BIT, 0);
    assert_ne!(e & EPT_IPAT_BIT, 0);
    assert_eq!((e >> 3) & 0x7, EptMemoryType::WriteBack as u64);
    assert!(matches!(
        encode_ept_2m_hugepage(0x1000, EptPermissions::RWX, EptMemoryType::WriteBack, true),
        Err(VtxSmpHugeError::MisalignedAddress(0x1000))
    ));
    assert!(matches!(
        encode_ept_2m_hugepage(
            1u64 << 52,
            EptPermissions::RWX,
            EptMemoryType::WriteBack,
            true
        ),
        Err(VtxSmpHugeError::AddressOutOfRange(_))
    ));

    // 2. Base 2 MiB mapping proves 512x leaf reduction over 4 KiB-only mapping.
    let base = VtxLazyCowEptModel::new_base_2m(ram_bytes, base_hpa, true).expect("base 2M");
    let st_base = base.stats();
    assert_eq!(st_base.huge_2m_leaves, 128);
    assert_eq!(st_base.leaf_4k_entries, 0);
    assert_eq!(st_base.split_pt_pages, 0);
    assert_eq!(st_base.leaf_reduction_factor(), EPT_4K_PER_2M);

    // 3. CoW clones start 100% read-only 2 MiB hugepages with ZERO split PT allocations.
    let mut clone_a =
        VtxLazyCowEptModel::new_cow_clone_2m(ram_bytes, base_hpa, true).expect("clone A");
    let mut clone_b =
        VtxLazyCowEptModel::new_cow_clone_2m(ram_bytes, base_hpa, true).expect("clone B");
    assert_eq!(clone_a.stats().huge_2m_leaves, 128);
    assert_eq!(clone_a.stats().split_pt_pages, 0);

    // First write into 2 MiB window #3 lazily splits ONLY window #3 (1 PT page, 511 RO + 1 RW).
    let priv_a0 = 0x2_0000_0000u64;
    let gpa_a0 = 3 * PAGE_2M + 5 * PAGE_4K;
    let out0 = clone_a
        .handle_write_fault(gpa_a0, priv_a0)
        .expect("lazy split");
    assert!(out0.split_2m_to_4k);
    assert!(out0.allocated_cow_4k);
    assert!(out0.needs_invept);
    assert_eq!(out0.old_hpa, base_hpa + gpa_a0);
    assert_eq!(out0.new_hpa, priv_a0);

    // Subsequent writes to 7 OTHER 4 KiB pages inside window #3 must NOT re-split!
    for i in 1u64..=7 {
        let gpa = 3 * PAGE_2M + (10 + i) * PAGE_4K;
        let priv_hpa = priv_a0 + i * PAGE_4K;
        let out = clone_a
            .handle_write_fault(gpa, priv_hpa)
            .expect("in-place 4K CoW");
        assert!(
            !out.split_2m_to_4k,
            "must not re-split already-split 2 MiB window"
        );
        assert!(out.allocated_cow_4k);
        assert!(out.needs_invept);
    }

    // Re-writing an already writable private CoW page is a zero-cost no-op.
    let repeat = clone_a
        .handle_write_fault(gpa_a0, 0x3_0000_0000)
        .expect("repeat write");
    assert!(!repeat.split_2m_to_4k);
    assert!(!repeat.allocated_cow_4k);
    assert!(!repeat.needs_invept);
    assert_eq!(repeat.new_hpa, priv_a0);

    // Verify 511 untouched sibling pages in window #3 stay read-only aliasing base RAM,
    // and the other 127 x 2 MiB windows remain untouched hugepages!
    let st_a = clone_a.stats();
    assert_eq!(st_a.lazy_splits_2m_to_4k, 1);
    assert_eq!(st_a.split_pt_pages, 1);
    assert_eq!(st_a.cow_4k_pages, 8);
    assert_eq!(st_a.huge_2m_leaves, 127);

    let sibling = clone_a.lookup_gpa(3 * PAGE_2M + 4 * PAGE_4K).unwrap();
    assert!(!sibling.is_2m_huge);
    assert!(!sibling.writable);
    assert_eq!(sibling.hpa, base_hpa + 3 * PAGE_2M + 4 * PAGE_4K);

    let untouched = clone_a.lookup_gpa(50 * PAGE_2M + 0x123).unwrap();
    assert!(untouched.is_2m_huge);
    assert!(!untouched.writable);
    assert_eq!(untouched.hpa, base_hpa + 50 * PAGE_2M + 0x123);

    // Clone B stays 100% isolated from Clone A's CoW writes (still sees base HPA, read-only 2M)!
    let b_view = clone_b.lookup_gpa(gpa_a0).unwrap();
    assert!(b_view.is_2m_huge);
    assert!(!b_view.writable);
    assert_eq!(b_view.hpa, base_hpa + gpa_a0);

    // Clone B faulting the same GPA gets its own private page completely disjoint from Clone A.
    let priv_b0 = 0x2_1000_0000u64;
    let out_b = clone_b
        .handle_write_fault(gpa_a0, priv_b0)
        .expect("clone B lazy split");
    assert!(out_b.split_2m_to_4k);
    assert_eq!(clone_a.lookup_gpa(gpa_a0).unwrap().hpa, priv_a0);
    assert_eq!(clone_b.lookup_gpa(gpa_a0).unwrap().hpa, priv_b0);

    // Zero-allocation steady-state lookup proof across both huge & split windows!
    let allocs = measure_allocs(|| {
        for i in 0u64..1024 {
            let g = (i * PAGE_4K) % ram_bytes;
            let res = clone_a.lookup_gpa(g).unwrap();
            assert_ne!(res.raw_entry, 0);
        }
    });
    assert_eq!(allocs, 0, "lookup_gpa must allocate 0 times on hot path");

    // Paired 128 MiB setup benchmark (64 alternating A/B pairs): 2 MiB hugepages vs 4 KiB-only EPT.
    let bench_ram = 64 * PAGE_2M; // 128 MiB
    let mut total_ns_2m = 0u128;
    let mut total_ns_4k = 0u128;
    for pair in 0..64 {
        if pair % 2 == 0 {
            let t0 = Instant::now();
            let ept_2m = VtxLazyCowEptModel::new_base_2m(bench_ram, base_hpa, true).unwrap();
            total_ns_2m += t0.elapsed().as_nanos();
            assert_eq!(ept_2m.stats().table_pages_4k, 3);
            assert_eq!(ept_2m.stats().total_active_leaves(), 64);

            let t1 = Instant::now();
            let ept_4k =
                VtxLazyCowEptModel::new_4k_only(bench_ram, base_hpa, EptPermissions::RWX, true)
                    .unwrap();
            total_ns_4k += t1.elapsed().as_nanos();
            assert_eq!(ept_4k.stats().table_pages_4k, 67);
            assert_eq!(ept_4k.stats().total_active_leaves(), 32_768);
        } else {
            let t1 = Instant::now();
            let ept_4k =
                VtxLazyCowEptModel::new_4k_only(bench_ram, base_hpa, EptPermissions::RWX, true)
                    .unwrap();
            total_ns_4k += t1.elapsed().as_nanos();
            assert_eq!(ept_4k.stats().table_pages_4k, 67);

            let t0 = Instant::now();
            let ept_2m = VtxLazyCowEptModel::new_base_2m(bench_ram, base_hpa, true).unwrap();
            total_ns_2m += t0.elapsed().as_nanos();
            assert_eq!(ept_2m.stats().table_pages_4k, 3);
        }
    }
    let avg_ns_2m = total_ns_2m / 64;
    let avg_ns_4k = total_ns_4k / 64;
    let speedup = avg_ns_4k as f64 / avg_ns_2m.max(1) as f64;
    println!(
        "BENCH 128 MiB EPT setup (64 ABAB pairs): 2MiB_avg={avg_ns_2m}ns (3 pages, 64 leaves) vs 4KiB_avg={avg_ns_4k}ns (67 pages, 32768 leaves) => {speedup:.1}x faster"
    );
    assert!(
        avg_ns_2m < avg_ns_4k,
        "2M setup ({avg_ns_2m}ns) should beat 4K setup ({avg_ns_4k}ns)"
    );
}

#[test]
fn virtual_lapic_smp_init_sipi_sipi_fixed_ipi_timer_zero_alloc_and_crnvtxh1_tamper() {
    let mut smp = VtxSmpGuest::new(4).expect("4-vCPU SMP guest");
    assert_eq!(smp.vcpu(0).unwrap().state, VtxSmpRunState::Running);
    for ap in 1u8..4 {
        assert_eq!(smp.vcpu(ap).unwrap().state, VtxSmpRunState::WaitForSipi);
    }

    // Verify LAPIC ID/VERSION/SVR/TPR/Timer registers and zero-alloc hot path!
    assert_eq!(smp.mmio_read(2, LAPIC_REG_ID), 2 << 24);
    assert_eq!(smp.mmio_read(0, LAPIC_REG_VERSION), 0x0005_0014);
    smp.mmio_write(0, LAPIC_REG_SVR, 0x1FF);
    smp.mmio_write(1, LAPIC_REG_SVR, 0x1FF);
    assert!(smp.vcpu(0).unwrap().lapic.software_enabled());

    // INIT -> SIPI #1 (accepted) -> SIPI #2 (ignored!) on AP 1.
    smp.mmio_write(0, LAPIC_REG_ICR_HIGH, 1 << 24);
    let e_init = smp.mmio_write(0, LAPIC_REG_ICR_LOW, 0x0000_4500);
    assert_eq!(e_init.inits_delivered, 1);
    assert_eq!(smp.vcpu(1).unwrap().state, VtxSmpRunState::WaitForSipi);

    let e_sipi1 = smp.mmio_write(
        0,
        LAPIC_REG_ICR_LOW,
        0x0000_4600 | u32::from(VTX_SH_SIPI_VECTOR),
    );
    assert_eq!(e_sipi1.sipis_accepted, 1);
    assert_eq!(e_sipi1.sipis_ignored, 0);
    assert_eq!(smp.vcpu(1).unwrap().state, VtxSmpRunState::Running);
    assert_eq!(smp.take_sipi_startup(1), Some(VTX_SH_SIPI_VECTOR));
    assert_eq!(smp.take_sipi_startup(1), None);

    // Duplicate SIPI #2 MUST be ignored once AP 1 is Running!
    let e_sipi2 = smp.mmio_write(
        0,
        LAPIC_REG_ICR_LOW,
        0x0000_4600 | u32::from(VTX_SH_SIPI_VECTOR),
    );
    assert_eq!(e_sipi2.sipis_accepted, 0);
    assert_eq!(e_sipi2.sipis_ignored, 1);
    assert_eq!(smp.vcpu(1).unwrap().sipi_ignored_count, 1);

    // Enable SVR on AP 1 after INIT reset, halt AP 1, then send Fixed IPI 0x60 + TPR priority test.
    smp.mmio_write(1, LAPIC_REG_SVR, 0x1FF);
    smp.mark_halted(1);
    assert_eq!(smp.vcpu(1).unwrap().state, VtxSmpRunState::Halted);

    let allocs = measure_allocs(|| {
        for _ in 0..64 {
            smp.mmio_write(0, LAPIC_REG_ICR_HIGH, 1 << 24);
            let eff = smp.mmio_write(
                0,
                LAPIC_REG_ICR_LOW,
                0x0000_4000 | u32::from(VTX_SH_IPI_VEC_0_TO_1),
            );
            assert_eq!(eff.fixed_ipis_queued, 1);
            assert_eq!(smp.pop_pending_irq(1), Some(VTX_SH_IPI_VEC_0_TO_1));
            assert_ne!(smp.mmio_read(1, LAPIC_REG_ISR_BASE + 0x30), 0);
            smp.mmio_write(1, LAPIC_REG_EOI, 0);
            assert_eq!(smp.mmio_read(1, LAPIC_REG_ISR_BASE + 0x30), 0);
            assert_eq!(smp.mmio_read(1, LAPIC_REG_IRR_BASE + 0x30), 0);
        }
    });
    assert_eq!(
        allocs, 0,
        "LAPIC MMIO + IPI + EOI hot path must do 0 allocs"
    );

    // TPR masking: TPR=0x70 masks vector 0x60 until lowered below 0x60.
    smp.mmio_write(1, LAPIC_REG_TPR, 0x70);
    smp.mmio_write(0, LAPIC_REG_ICR_HIGH, 1 << 24);
    smp.mmio_write(0, LAPIC_REG_ICR_LOW, 0x0000_4060);
    assert_eq!(smp.pop_pending_irq(1), None);
    smp.mmio_write(1, LAPIC_REG_TPR, 0x50);
    assert_eq!(smp.pop_pending_irq(1), Some(0x60));
    smp.mmio_write(1, LAPIC_REG_EOI, 0);

    // Periodic LAPIC timer delivery with divider = 4.
    let lapic = &mut smp.vcpu_mut(0).unwrap().lapic;
    lapic.mmio_write(LAPIC_REG_TIMER_DIVIDE, 0x1); // div = 4
    assert_eq!(lapic.timer_divisor(), 4);
    lapic.mmio_write(LAPIC_REG_LVT_TIMER, (1 << 17) | 0x40); // periodic, unmasked, vec 0x40
    lapic.mmio_write(LAPIC_REG_TIMER_INITIAL, 10);
    assert_eq!(lapic.mmio_read(LAPIC_REG_TIMER_CURRENT), 10);
    assert_eq!(lapic.advance_timer(20), None); // 20/4 = 5 ticks -> current=5
    assert_eq!(lapic.mmio_read(LAPIC_REG_TIMER_CURRENT), 5);
    assert_eq!(lapic.advance_timer(24), Some(0x40)); // 6 more ticks -> fires & reloads!
    assert_eq!(lapic.pop_deliverable_vector(), Some(0x40));
    lapic.mmio_write(LAPIC_REG_EOI, 0);

    // AllExcludingSelf NMI fanout hits 3 vCPUs (1, 2, 3) and skips sender (0).
    let nmi_eff = smp.mmio_write(0, LAPIC_REG_ICR_LOW, (3 << 18) | (4 << 8));
    assert_eq!(nmi_eff.nmis_queued, 3);
    assert!(!smp.vcpu(0).unwrap().pending_nmi);
    assert!(smp.vcpu(1).unwrap().pending_nmi);
    assert!(smp.vcpu(2).unwrap().pending_nmi);
    assert!(smp.vcpu(3).unwrap().pending_nmi);

    // CRNVTXH1 snapshot round-trip + every-byte CRC tamper rejection!
    let blob = smp.encode_snapshot();
    let decoded = VtxSmpGuest::decode_snapshot(&blob).expect("CRNVTXH1 decode");
    assert_eq!(decoded, smp);
    for idx in 0..blob.len() {
        let mut bad = blob.clone();
        bad[idx] ^= 0x01;
        assert!(
            VtxSmpGuest::decode_snapshot(&bad).is_err(),
            "CRNVTXH1 flip at byte {idx} was not rejected"
        );
    }
}

#[test]
fn adversarial_inputs_embedded_guest_mmio_decode_and_probe_summary_verdict() {
    // 1. Adversarial LAPIC / EPT / SMP inputs never panic and fail closed cleanly.
    assert!(matches!(
        VtxSmpGuest::new(0),
        Err(VtxSmpHugeError::InvalidVcpuCount(0))
    ));
    assert!(matches!(
        VtxSmpGuest::new(99),
        Err(VtxSmpHugeError::InvalidVcpuCount(99))
    ));
    assert!(matches!(
        VtxLazyCowEptModel::new_base_2m(0, 0, true),
        Err(VtxSmpHugeError::InvalidRamSize(0))
    ));
    assert!(matches!(
        VtxLazyCowEptModel::new_base_2m(4096, 0, true),
        Err(VtxSmpHugeError::InvalidRamSize(4096))
    ));
    let mut ept = VtxLazyCowEptModel::new_cow_clone_2m(PAGE_2M, 0x20_0000, false).unwrap();
    for i in 0u64..128 {
        assert!(
            ept.handle_write_fault(PAGE_2M + i * PAGE_4K, 0x40_0000)
                .is_err()
        );
        assert!(
            ept.handle_write_fault(0, 0x40_0000 + (i % 4095) + 1)
                .is_err()
        );
    }
    let mut lapic = VtxVirtualLapic::new(0);
    for off in (0u64..4096).step_by(4) {
        let _ = lapic.mmio_read(off);
        let _ = lapic.mmio_write(off, 0xFFFF_FFFF);
    }
    assert!(VtxVirtualLapic::contains_gpa(VTX_LAPIC_MMIO_BASE));
    assert!(!VtxVirtualLapic::contains_gpa(
        VTX_LAPIC_MMIO_BASE + PAGE_4K
    ));

    // 2. Populate 2 MiB SMP RAM, validate BSP VMCS state, and verify EVERY embedded
    //    LAPIC MMIO instruction (`C7 85 ...` and `C7 00 ...`) decodes cleanly via decode_mmio_insn!
    let mut ram = vec![0u8; VTX_SH_RAM_BYTES];
    populate_vtx_smp_huge_ram(&mut ram).expect("populate 2 MiB SMP RAM");
    let caps = synthetic_caps();
    let bsp_state = smp_huge_bsp_guest_state(&caps).expect("valid BSP VMCS state");
    assert_eq!(bsp_state.rip, VTX_SH_VCPU0_CODE_GPA);

    let ap_r16 = build_ap_real16_trampoline();
    let ap_l64 = build_ap_long64_code();
    let bsp_l64 = build_bsp_long64_code();
    let isr0 = build_smp_ipi_isr((VTX_SH_MAILBOX_GPA + 0x10) as u32);
    let isr1 = build_smp_ipi_isr((VTX_SH_MAILBOX_GPA + 0x18) as u32);

    assert_eq!(
        &ram[VTX_SH_AP_REAL16_GPA as usize..VTX_SH_AP_REAL16_GPA as usize + ap_r16.len()],
        ap_r16.as_slice()
    );
    assert_eq!(
        &ram[VTX_SH_AP_LONG64_GPA as usize..VTX_SH_AP_LONG64_GPA as usize + ap_l64.len()],
        ap_l64.as_slice()
    );
    assert_eq!(
        &ram[VTX_SH_VCPU0_CODE_GPA as usize..VTX_SH_VCPU0_CODE_GPA as usize + bsp_l64.len()],
        bsp_l64.as_slice()
    );
    assert_eq!(
        &ram[VTX_SH_VCPU0_ISR_GPA as usize..VTX_SH_VCPU0_ISR_GPA as usize + isr0.len()],
        isr0.as_slice()
    );
    assert_eq!(
        &ram[VTX_SH_VCPU1_ISR_GPA as usize..VTX_SH_VCPU1_ISR_GPA as usize + isr1.len()],
        isr1.as_slice()
    );

    // Every `mov dword ptr [rbp+disp32], imm32` (0xC7 0x85) and `mov dword ptr [rax], 0` (0xC7 0x00)
    // in BSP/AP/ISR code MUST decode cleanly via CranOS's MMIO instruction decoder!
    let mut decoded_mmio_stores = 0usize;
    for code in [&bsp_l64, &ap_l64, &isr0, &isr1] {
        for i in 0..code.len() {
            if i + 10 <= code.len() && code[i] == 0xC7 && code[i + 1] == 0x85 {
                let acc = decode_mmio_insn(&code[i..i + 10]).expect("C7 85 LAPIC store decode");
                assert!(acc.is_write);
                assert_eq!(acc.width.bytes(), 4);
                assert_eq!(acc.insn_len, 10);
                decoded_mmio_stores += 1;
            } else if i + 6 <= code.len() && code[i] == 0xC7 && code[i + 1] == 0x00 {
                let acc = decode_mmio_insn(&code[i..i + 6]).expect("C7 00 EOI store decode");
                assert!(acc.is_write);
                assert_eq!(acc.width.bytes(), 4);
                assert_eq!(acc.insn_len, 6);
                decoded_mmio_stores += 1;
            }
        }
    }
    assert!(decoded_mmio_stores >= 12, "decoded={decoded_mmio_stores}");

    // 3. Probe summary verdict strictly rejects any violated invariant.
    let good = VtxSmpHugeProbeSummary {
        vcpu0_host_apic: 1,
        vcpu1_host_apic: 2,
        both_in_vmx_simultaneously: true,
        init_sipi_booted: true,
        sipi_ignored_count: 1,
        ap_realmode_magic: VTX_SH_AP_REALMODE_MAGIC,
        shared_atomic_counter: VTX_SH_EXPECTED_ATOMIC_TOTAL,
        ipi_0_to_1: VTX_SH_IPI_ROUNDS,
        ipi_1_to_0: VTX_SH_IPI_ROUNDS,
        smp_snapshot_crc_ok: true,
        huge_2m_pages_base: 64,
        huge_2m_pages_before_cow: 64,
        clone_a_lazy_splits_2m_to_4k: 12,
        clone_a_cow_4k_pages: 48,
        clone_a_huge_2m_preserved: 52,
        clone_b_lazy_splits_2m_to_4k: 12,
        clone_b_cow_4k_pages: 48,
        clone_b_huge_2m_preserved: 52,
        clones_isolated: true,
        arena_bytes_after: 0,
    };
    assert!(good.all_passed());

    let mut same_core = good.clone();
    same_core.vcpu1_host_apic = same_core.vcpu0_host_apic;
    assert!(!same_core.all_passed());

    let mut leaked = good.clone();
    leaked.arena_bytes_after = 4096;
    assert!(!leaked.all_passed());

    let mut bad_atomic = good.clone();
    bad_atomic.shared_atomic_counter = VTX_SH_EXPECTED_ATOMIC_TOTAL - 1;
    assert!(!bad_atomic.all_passed());

    let mut no_splits = good.clone();
    no_splits.clone_a_lazy_splits_2m_to_4k = 0;
    no_splits.clone_a_huge_2m_preserved = 64;
    assert!(!no_splits.all_passed());
}
