use cranos_runtime::virtual_nvme::{
    COW_BYTES_PER_PAGE, COW_HOST_RESERVE_BYTES, COW_INDEX_BYTES_PER_PAGE, COW_MAX_BUDGET_BYTES,
    COW_PAGE_BYTES, CowBudget, CowOverlay, CowReject, CowRejectReason, LayeredCowOverlay,
    NVME_SECTOR_BYTES, NvmeBackend, NvmeGuestMem, NvmeNamespaceSpec, VirtualNvme,
};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::vlapic::{VcpuEntryAction, VcpuHltController, VirtualLapic};
use cranos_runtime::win_platform::{
    BOCHS_FB_GPA, BochsFbBuffer, BochsVbe, DEFAULT_MAX_WARM_RESETS, FixedGuestFit, FixedGuestRect,
    FixedGuestWorkspace, WarmResetBudget, WarmResetOutcome, WarmResetSource,
    ovmf_varstore_header_len, ovmf_varstore_len,
};

const RFLAGS_IF: u64 = 1 << 9;
const TSC_HZ: u64 = 3_000_000_000;

fn set_irr(irr: &mut [u64; 4], vec: u8) {
    irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
}

fn has_irr(irr: &[u64; 4], vec: u8) -> bool {
    (irr[(vec >> 6) as usize] & (1u64 << (vec & 63))) != 0
}

fn new_enabled_lapic() -> VirtualLapic {
    let mut lapic = VirtualLapic::new(0, TSC_HZ);
    let _ = lapic.write32(0x0F0, 0x1FF, 0); // SVR enable + spurious 0xFF
    lapic
}

#[test]
fn pending_msi_wakes_hlt_immediately_without_yield() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();

    // NVMe MSI vector 0xA0 already queued when guest executes HLT with IF=1.
    set_irr(&mut irr, 0xA0);
    hlt.on_vmexit_hlt();
    assert!(hlt.is_halted());
    assert_eq!(hlt.hlt_count(), 1);
    assert_eq!(hlt.hlt_immediate_wakes(), 0);

    let act = hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false);
    assert_eq!(
        act,
        VcpuEntryAction::Run {
            inject_vector: Some(0xA0),
            arm_vintr: None,
        }
    );
    assert!(!hlt.is_halted());
    assert_eq!(hlt.hlt_count(), 1);
    assert_eq!(hlt.hlt_immediate_wakes(), 1);
    assert!(!has_irr(&irr, 0xA0));
    assert_eq!(lapic.highest_isr(), Some(0xA0));
}

#[test]
fn timer_expiring_during_hlt_wakes_guest_after_yield() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();

    // Arm one-shot LAPIC timer on vector 0xD1 with DCR=/1 and initial count 100_000 (1 ms at 100 MHz bus).
    let _ = lapic.write32(0x3E0, 0xB, 0);
    let _ = lapic.write32(0x320, 0xD1, 0);
    let _ = lapic.write32(0x380, 100_000, 1_000_000);

    let mut guest_rip = 0xFFFF_F800_1A82_9688u64;
    let mut vmruns = 0u64;

    hlt.on_vmexit_hlt();
    // Before timer deadline, multiple cooperative checkpoints must keep vCPU halted with zero RIP progress.
    for now_tsc in [1_500_000u64, 2_500_000, 3_500_000] {
        if let Some(vec) = lapic.poll_timer(now_tsc) {
            set_irr(&mut irr, vec);
        }
        let act = hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false);
        assert_eq!(act, VcpuEntryAction::StayHalted);
        assert!(hlt.is_halted());
        hlt.on_yield();
    }
    assert_eq!(vmruns, 0);
    assert_eq!(guest_rip, 0xFFFF_F800_1A82_9688);

    // Timer expires (1_000_000 + 3_000_000 = 4_000_000 TSC cycles at 3 GHz).
    let fired = lapic.poll_timer(4_000_000);
    assert_eq!(fired, Some(0xD1));
    set_irr(&mut irr, 0xD1);

    let act = hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false);
    assert_eq!(
        act,
        VcpuEntryAction::Run {
            inject_vector: Some(0xD1),
            arm_vintr: None,
        }
    );
    vmruns += 1;
    guest_rip += 4;
    assert!(!hlt.is_halted());
    assert_eq!(hlt.hlt_count(), 1);
    assert_eq!(hlt.hlt_immediate_wakes(), 0);
    assert_eq!(vmruns, 1);
    assert_eq!(guest_rip, 0xFFFF_F800_1A82_968C);
    assert_eq!(lapic.highest_isr(), Some(0xD1));
}

#[test]
fn masked_vectors_do_not_wake_hlt_and_preserve_guest_rip() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();
    let guest_rip = 0xFFFF_F800_0001_0000u64;

    set_irr(&mut irr, 0x60);
    hlt.on_vmexit_hlt();

    // 1. IF=0 (CLI; HLT): queued IRR bit must NOT wake the guest.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, 0x2, 0, false),
        VcpuEntryAction::StayHalted
    );
    assert!(hlt.is_halted());
    assert!(has_irr(&irr, 0x60));
    assert_eq!(lapic.highest_isr(), None);

    // 2. Interrupt shadow bit 0 set with IF=1: still must NOT wake.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 1, false),
        VcpuEntryAction::StayHalted
    );
    assert!(hlt.is_halted());
    assert!(has_irr(&irr, 0x60));

    // 3. Guest TPR (CR8) masks priority 0x6: must NOT wake.
    let _ = lapic.write32(0x080, 0x60, 0);
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false),
        VcpuEntryAction::StayHalted
    );
    assert!(hlt.is_halted());
    assert!(has_irr(&irr, 0x60));

    // 4. Lower TPR to 0, but put a higher-priority vector (0x80) in ISR: 0x60 must NOT wake.
    let _ = lapic.write32(0x080, 0x00, 0);
    lapic.mark_in_service(0x80);
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false),
        VcpuEntryAction::StayHalted
    );
    assert!(hlt.is_halted());
    assert!(has_irr(&irr, 0x60));
    assert_eq!(guest_rip, 0xFFFF_F800_0001_0000);

    // Once EOI retires 0x80 and IF=1/shadow=0/TPR=0, 0x60 finally wakes the guest.
    lapic.eoi();
    hlt.on_yield();
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false),
        VcpuEntryAction::Run {
            inject_vector: Some(0x60),
            arm_vintr: None,
        }
    );
    assert!(!hlt.is_halted());
    assert_eq!(hlt.hlt_immediate_wakes(), 0);
    assert!(!has_irr(&irr, 0x60));
    assert_eq!(lapic.highest_isr(), Some(0x60));
}

#[test]
fn truly_idle_guest_stays_halted_across_checkpoints_with_no_rip_progress() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();
    let mut rip = 0x1000u64;
    let mut vmruns = 0u64;

    hlt.on_vmexit_hlt();
    for tick in 0..16u64 {
        assert_eq!(lapic.poll_timer(tick * 1_000_000), None);
        match hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false) {
            VcpuEntryAction::StayHalted => hlt.on_yield(),
            VcpuEntryAction::Run { .. } => {
                vmruns += 1;
                rip += 1;
            }
        }
    }
    assert!(hlt.is_halted());
    assert_eq!(vmruns, 0);
    assert_eq!(rip, 0x1000);
    assert_eq!(hlt.hlt_count(), 1);
    assert_eq!(hlt.hlt_immediate_wakes(), 0);
}

#[test]
fn pending_eventinj_replay_runs_without_overwriting_or_consuming_irr() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();

    // Pending IRR vector 0xA0 PLUS an interrupted VMCB_EVENTINJ replay already armed.
    set_irr(&mut irr, 0xA0);

    // While running: EVENTINJ replay takes precedence and preserves IRR for the next entry.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, true),
        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: None,
        }
    );
    assert!(has_irr(&irr, 0xA0));
    assert_eq!(lapic.highest_isr(), None);

    // While halted: EVENTINJ replay also wakes without consuming IRR.
    hlt.on_vmexit_hlt();
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, 0, 1, true),
        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: None,
        }
    );
    assert!(!hlt.is_halted());
    assert_eq!(hlt.hlt_immediate_wakes(), 1);
    assert!(has_irr(&irr, 0xA0));
    assert_eq!(lapic.highest_isr(), None);

    // On the following entry (after hardware consumes EVENTINJ), 0xA0 is delivered cleanly.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false),
        VcpuEntryAction::Run {
            inject_vector: Some(0xA0),
            arm_vintr: None,
        }
    );
    assert!(!has_irr(&irr, 0xA0));
    assert_eq!(lapic.highest_isr(), Some(0xA0));
}

#[test]
fn non_halted_vintr_arming_preserves_if_shadow_and_tpr_rules() {
    let mut lapic = new_enabled_lapic();
    let mut irr = [0u64; 4];
    let mut hlt = VcpuHltController::new();

    set_irr(&mut irr, 0xA0);
    // Running guest with IF=0 -> arm V_IRQ with ignore_tpr=true.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, 0x2, 0, false),
        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: Some((0xA0, true)),
        }
    );
    // Running guest with IF=1 and interrupt shadow -> arm V_IRQ with ignore_tpr=true.
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 1, false),
        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: Some((0xA0, true)),
        }
    );
    // Running guest with CR8/TPR masking 0xA0 -> arm V_IRQ with ignore_tpr=false.
    let _ = lapic.write32(0x080, 0xA0, 0);
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr, RFLAGS_IF, 0, false),
        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: Some((0xA0, false)),
        }
    );
    assert!(has_irr(&irr, 0xA0));
    assert_eq!(lapic.highest_isr(), None);
}

#[test]
fn cow_overlay_coalesces_unaligned_clean_dirty_clean_and_isolates_namespaces() {
    // 6 pages (24 KiB) per namespace with distinct deterministic backing patterns.
    let mut ns1_backing = vec![0u8; 6 * 4096];
    let mut ns2_backing = vec![0u8; 6 * 4096];
    for (i, b) in ns1_backing.iter_mut().enumerate() {
        *b = ((i * 13 + 7) & 0xFF) as u8;
    }
    for (i, b) in ns2_backing.iter_mut().enumerate() {
        *b = ((i * 29 + 0xA1) & 0xFF) as u8;
    }

    let mut ns1_cow = CowOverlay::new(16);
    let ns2_cow = CowOverlay::new(16);

    // Dirty page 2 (bytes 8192..12288) in namespace 1 with a full 4 KiB write (should skip RMW read).
    let dirty_page2 = vec![0x5Au8; 4096];
    let mut rmw_reads = 0usize;
    assert!(ns1_cow.write_range(8192, &dirty_page2, |_, _| {
        rmw_reads += 1;
        true
    }));
    assert_eq!(
        rmw_reads, 0,
        "full 4 KiB aligned CoW write should skip backing RMW"
    );
    assert_eq!(ns1_cow.page_count(), 1);

    // Unaligned request spanning clean prefix (512..8192 across pages 0 & 1),
    // dirty page 2 (8192..12288), and clean tail (12288..17920 across pages 3 & 4).
    let req_off = 512u64;
    let req_len = 17_408usize; // 34 sectors, unaligned start & end
    let mut got = vec![0u8; req_len];
    let mut spans = Vec::new();
    assert!(ns1_cow.read_range(req_off, &mut got, |off, dst| {
        spans.push((off, dst.len()));
        dst.copy_from_slice(&ns1_backing[off as usize..off as usize + dst.len()]);
        true
    }));

    // Must coalesce into exactly two backing reads: clean prefix [512..8192] and clean tail [12288..17920].
    assert_eq!(spans, vec![(512, 7680), (12_288, 5632)]);
    assert_eq!(&got[..7680], &ns1_backing[512..8192]);
    assert_eq!(&got[7680..7680 + 4096], &dirty_page2[..]);
    assert_eq!(&got[7680 + 4096..], &ns1_backing[12_288..17_920]);

    // Second namespace at the exact same LBA retains its own clean bytes in one coalesced read.
    let mut got_ns2 = vec![0u8; req_len];
    let mut spans_ns2 = Vec::new();
    assert!(ns2_cow.read_range(req_off, &mut got_ns2, |off, dst| {
        spans_ns2.push((off, dst.len()));
        dst.copy_from_slice(&ns2_backing[off as usize..off as usize + dst.len()]);
        true
    }));
    assert_eq!(spans_ns2, vec![(512, req_len)]);
    assert_eq!(got_ns2, ns2_backing[512..512 + req_len]);
    assert_ne!(got_ns2[7680..7680 + 4096], dirty_page2[..]);
}

#[test]
fn bochs_fb_skips_identical_frames_but_catches_far_pixel_and_mode_change() {
    let mut vbe = BochsVbe::new();
    vbe.xres = 640;
    vbe.yres = 480;
    vbe.virt_width = 640;
    vbe.bpp = 32;
    vbe.enable = 1;

    let mut vram = vec![0x11u8; 640 * 480 * 4];
    let mut fb = BochsFbBuffer::new();

    // First frame always publishes.
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (640, 480, true));

    // Identical guest bytes on second frame must skip publish.
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (640, 480, false));

    // A single changed pixel in the far bottom-right corner (639, 479) must trigger publish.
    let far_off = (479 * 640 + 639) * 4;
    vram[far_off] = 0xAA; // B
    vram[far_off + 1] = 0xBB; // G
    vram[far_off + 2] = 0xCC; // R
    vram[far_off + 3] = 0x00; // X
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (640, 480, true));
    assert_eq!(&fb.rgba()[far_off..far_off + 4], &[0xCC, 0xBB, 0xAA, 0xFF]);

    // Mode change (640x480 -> 480x640, identical total byte length and identical VRAM bytes!)
    // must still report changed=true so stale geometry is never retained.
    vbe.xres = 480;
    vbe.yres = 640;
    vbe.virt_width = 480;
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (480, 640, true));

    // Following identical frame in the new mode skips again.
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (480, 640, false));

    // If the host window rejects a publish, invalidate() guarantees the next tick retries it.
    fb.invalidate();
    let (w, h, changed) = fb
        .update(&vbe, |off, dst| {
            dst.copy_from_slice(&vram[off..off + dst.len()])
        })
        .unwrap();
    assert_eq!((w, h, changed), (480, 640, true));
}

#[test]
fn cow_overlay_writes_are_atomic_on_capacity_or_edge_backing_failure() {
    // 1. Capacity exceeded on multi-page write must not install page 0.
    let mut small = CowOverlay::new(1);
    assert!(!small.write_range(0, &[0x55u8; 8192], |_, _| true));
    assert_eq!(small.page_count(), 0);
    let mut check = [0u8; 4096];
    assert!(small.read_range(0, &mut check, |_, dst| {
        dst.fill(0x11);
        true
    }));
    assert_eq!(check, [0x11u8; 4096]);

    // 2. Partial dirty page 0 + full clean page 1 + partial clean page 2 whose backing read fails
    //    must leave page 0 untouched and install neither page 1 nor page 2.
    let mut ov = CowOverlay::new(4);
    assert!(ov.write_range(0, &[0xAAu8; 4096], |_, _| true));
    assert_eq!(ov.page_count(), 1);

    let mut backing_calls = Vec::new();
    let payload = [0x33u8; 5120]; // bytes 3584..8704 => page 0 tail (512B), full page 1 (4096B), page 2 head (512B)
    assert!(!ov.write_range(3584, &payload, |off, _| {
        backing_calls.push(off);
        false
    }));
    assert_eq!(
        backing_calls,
        vec![8192],
        "only clean partial page 2 should read backing"
    );
    assert_eq!(
        ov.page_count(),
        1,
        "failed write must not install page 1 or page 2"
    );

    let mut page0 = [0u8; 4096];
    assert!(ov.read_range(0, &mut page0, |_, _| panic!("page 0 should still be dirty")));
    assert_eq!(
        page0, [0xAAu8; 4096],
        "page 0 must be completely unchanged on failed write"
    );

    // 3. When page 2 backing read succeeds, full interior page 1 still skips backing read.
    let mut ok_calls = Vec::new();
    assert!(ov.write_range(3584, &payload, |off, dst| {
        ok_calls.push(off);
        dst.fill(0x77);
        true
    }));
    assert_eq!(ok_calls, vec![8192]);
    assert_eq!(ov.page_count(), 3);
    let mut verify = [0u8; 3 * 4096];
    assert!(ov.read_range(0, &mut verify, |_, _| panic!(
        "all 3 pages are now in overlay"
    )));
    assert_eq!(&verify[..3584], &[0xAAu8; 3584]);
    assert_eq!(&verify[3584..8704], &[0x33u8; 5120]);
    assert_eq!(&verify[8704..], &[0x77u8; 3584]);
}

#[test]
fn cow_budget_scales_with_post_vm_host_heap_and_keeps_reserve() {
    // 64 GiB bare-metal host (~11.5 GiB free kernel heap after VM setup) -> capped at 4 GiB with 512 MiB floor.
    let big = CowBudget::for_host_heap(11_500usize << 20);
    assert_eq!(big.host_reserve_bytes(), COW_HOST_RESERVE_BYTES);
    assert_eq!(big.max_pages(), COW_MAX_BUDGET_BYTES / COW_BYTES_PER_PAGE);
    assert!(
        big.max_pages() > 1_000_000,
        "bare-metal cap must far exceed old 16,384-page wall"
    );

    // 8 GiB QEMU (~3.5 GiB free heap) -> 512 MiB reserve, ~1.5 GiB budget.
    let med = CowBudget::for_host_heap(3_584usize << 20);
    assert_eq!(med.host_reserve_bytes(), COW_HOST_RESERVE_BYTES);
    assert_eq!(
        med.max_pages(),
        ((3_584usize << 20) - COW_HOST_RESERVE_BYTES) / 2 / COW_BYTES_PER_PAGE
    );

    // 4 GiB QEMU (~650 MiB free heap) -> 1/3 reserve, ~216 MiB budget.
    let small = CowBudget::for_host_heap(650usize << 20);
    assert!(small.host_reserve_bytes() >= (64usize << 20));
    assert!(small.max_pages() > 50_000);

    // Tight host at the 64 MiB floor -> 0 CoW pages so host kernel is never starved.
    let tight = CowBudget::for_host_heap(64usize << 20);
    assert_eq!(tight.host_reserve_bytes(), 64usize << 20);
    assert_eq!(tight.max_pages(), 0);
}

#[test]
fn cow_overlay_multi_slab_write_is_atomic_on_second_slab_host_memory_low() {
    let reserve = 1usize << 20;
    let mut budget = CowBudget::new(12, reserve);
    let mut ov = CowOverlay::with_slab_pages(usize::MAX, 2);

    // Populate slab 0 (pages 0, 1) and slab 1 (page 4) with distinct initial patterns.
    assert_eq!(
        ov.write_range_budgeted(
            0,
            &[0xAAu8; 4096],
            &mut budget,
            || reserve + (1 << 20),
            |_, _| true
        ),
        Ok(())
    );
    assert_eq!(
        ov.write_range_budgeted(
            4096,
            &[0xBBu8; 4096],
            &mut budget,
            || reserve + (1 << 20),
            |_, _| true
        ),
        Ok(())
    );
    assert_eq!(
        ov.write_range_budgeted(
            4 * 4096,
            &[0xCCu8; 4096],
            &mut budget,
            || reserve + (1 << 20),
            |_, _| true
        ),
        Ok(())
    );
    assert_eq!(ov.page_count(), 3);
    assert_eq!(ov.slab_count(), 2); // slab 0 full (2p), slab 1 has 1 used + 1 tail-free
    let snap_slab_bytes = ov.slab_bytes();
    let snap_budget_slab = budget.slab_bytes();

    // Write spanning pages 0..=6: pages 0, 1, 4 are dirty; pages 2, 3, 5, 6 are new (4 new pages).
    // Tail of slab 1 holds 1 page -> deficit = 3 -> needs 2 new slabs (slab 2 = 2p, slab 3 = 2p).
    // Let slab 2 pass the host-RAM floor check, then fail on slab 3.
    let mut probes = 0usize;
    let payload = [0x55u8; 7 * 4096];
    let res = ov.write_range_budgeted(
        0,
        &payload,
        &mut budget,
        || {
            probes += 1;
            if probes == 1 {
                reserve + (1 << 20)
            } else {
                reserve // below reserve + slab_bytes + index_bytes on second slab!
            }
        },
        |_, _| true,
    );
    assert_eq!(res, Err(CowRejectReason::HostMemoryLow));
    assert_eq!(probes, 2, "must fail specifically on the second new slab");
    assert_eq!(ov.page_count(), 3);
    assert_eq!(
        ov.slab_count(),
        2,
        "first staged slab must be discarded atomically"
    );
    assert_eq!(ov.slab_bytes(), snap_slab_bytes);
    assert_eq!(budget.used_pages(), 3);
    assert_eq!(budget.slab_bytes(), snap_budget_slab);

    // Verify both previously dirty ranges AND clean backing ranges read back 100% unchanged.
    let mut verify = [0u8; 7 * 4096];
    assert!(ov.read_range(0, &mut verify, |off, dst| {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = (((off + i as u64) >> 12) as u8).wrapping_add(0x10);
        }
        true
    }));
    assert_eq!(&verify[0..4096], &[0xAAu8; 4096]);
    assert_eq!(&verify[4096..8192], &[0xBBu8; 4096]);
    assert_eq!(&verify[2 * 4096..3 * 4096], &[0x12u8; 4096]);
    assert_eq!(&verify[3 * 4096..4 * 4096], &[0x13u8; 4096]);
    assert_eq!(&verify[4 * 4096..5 * 4096], &[0xCCu8; 4096]);
    assert_eq!(&verify[5 * 4096..6 * 4096], &[0x15u8; 4096]);
    assert_eq!(&verify[6 * 4096..7 * 4096], &[0x16u8; 4096]);
}

#[test]
fn cow_overlay_shared_budget_across_namespaces_and_overwrite_at_cap() {
    let mut budget = CowBudget::new(5, 4096);
    let mut ns1 = CowOverlay::with_slab_pages(usize::MAX, 2);
    let mut ns2 = CowOverlay::with_slab_pages(usize::MAX, 2);

    // NS1 writes 2 pages, NS2 writes 3 pages -> hits shared cap of 5 pages across both namespaces.
    assert_eq!(
        ns1.write_range_budgeted(0, &[0x11u8; 2 * 4096], &mut budget, || 1 << 20, |_, _| true),
        Ok(())
    );
    assert_eq!(
        ns2.write_range_budgeted(0, &[0x22u8; 3 * 4096], &mut budget, || 1 << 20, |_, _| true),
        Ok(())
    );
    assert_eq!(budget.used_pages(), 5);
    assert_eq!(
        budget.accounted_bytes(),
        budget.slab_bytes() + 5 * COW_INDEX_BYTES_PER_PAGE
    );

    // Any new page on either namespace fails with BudgetExceeded without allocating slabs.
    let ns1_slabs = ns1.slab_count();
    assert_eq!(
        ns1.write_range_budgeted(
            2 * 4096,
            &[0x33u8; 4096],
            &mut budget,
            || 1 << 20,
            |_, _| true
        ),
        Err(CowRejectReason::BudgetExceeded)
    );
    assert_eq!(ns1.slab_count(), ns1_slabs);
    assert_eq!(budget.used_pages(), 5);

    // Overwriting an existing dirty page at the cap succeeds even with host_free_bytes == 0.
    assert_eq!(
        ns1.write_range_budgeted(
            512,
            &[0x99u8; 1024],
            &mut budget,
            || 0,
            |_, _| { panic!("dirty overwrite must not read backing") }
        ),
        Ok(())
    );
    assert_eq!(budget.used_pages(), 5);
    let mut p0 = [0u8; 4096];
    assert!(ns1.read_range(0, &mut p0, |_, _| panic!("page 0 is dirty")));
    assert_eq!(&p0[..512], &[0x11u8; 512]);
    assert_eq!(&p0[512..1536], &[0x99u8; 1024]);
    assert_eq!(&p0[1536..], &[0x11u8; 2560]);

    // Multi-slab partial backing read failure preserves dirty bytes and allocates zero new slabs.
    let mut big_budget = CowBudget::new(10, 0);
    let mut ns3 = CowOverlay::with_slab_pages(usize::MAX, 2);
    assert_eq!(
        ns3.write_range_budgeted(
            0,
            &[0x44u8; 2 * 4096],
            &mut big_budget,
            || 1 << 20,
            |_, _| true
        ),
        Ok(())
    );
    assert_eq!(ns3.slab_count(), 1);
    let res = ns3.write_range_budgeted(
        4096 + 3584,
        &[0x77u8; 5120], // dirty page 1 tail + full page 2 + partial clean page 3
        &mut big_budget,
        || 1 << 20,
        |off, _| {
            assert_eq!(off, 3 * COW_PAGE_BYTES as u64);
            false
        },
    );
    assert_eq!(res, Err(CowRejectReason::BackingReadFailed));
    assert_eq!(
        ns3.slab_count(),
        1,
        "failed backing read must not allocate a new slab"
    );
    assert_eq!(big_budget.used_pages(), 2);
    let mut p1 = [0u8; 4096];
    assert!(ns3.read_range(4096, &mut p1, |_, _| panic!("page 1 is dirty")));
    assert_eq!(p1, [0x44u8; 4096]);
}

#[test]
fn cow_budget_records_first_reject_and_distinguishes_fatal_exhaustion() {
    let mut budget = CowBudget::new(4, 0);
    assert_eq!(budget.first_reject(), None);
    assert_eq!(budget.fatal_reject(), None);

    // BackingReadFailed is recorded for telemetry, not treated as capacity exhaustion,
    // and must not shadow a subsequent BudgetExceeded fatal exhaustion.
    assert!(budget.record_reject(2, 128, 8, CowRejectReason::BackingReadFailed));
    assert_eq!(budget.overflows(), 0);
    assert_eq!(budget.fatal_reject(), None);
    assert!(budget.record_reject(2, 256, 8, CowRejectReason::BudgetExceeded));
    assert_eq!(budget.overflows(), 1);
    assert_eq!(
        budget.first_reject(),
        Some(CowReject {
            nsid: 2,
            lba: 128,
            sectors: 8,
            reason: CowRejectReason::BackingReadFailed,
        })
    );
    assert_eq!(
        budget.fatal_reject(),
        Some(CowReject {
            nsid: 2,
            lba: 256,
            sectors: 8,
            reason: CowRejectReason::BudgetExceeded,
        })
    );

    // Fresh budget hitting BudgetExceeded records first reject once and marks fatal exhaustion.
    let mut full = CowBudget::new(4, 0);
    assert!(full.record_reject(2, 4096, 16, CowRejectReason::BudgetExceeded));
    assert!(!full.record_reject(1, 9999, 8, CowRejectReason::HostMemoryLow));
    assert_eq!(full.overflows(), 2);
    assert_eq!(
        full.first_reject(),
        Some(CowReject {
            nsid: 2,
            lba: 4096,
            sectors: 16,
            reason: CowRejectReason::BudgetExceeded,
        })
    );
    assert_eq!(full.fatal_reject(), full.first_reject());
}

#[test]
fn bochs_fb_validates_full_rectangle_and_invalidates_on_oob_or_disable() {
    use cranos_runtime::win_platform::BOCHS_FB_SIZE;

    let mut vbe = BochsVbe::new();
    vbe.xres = 1024;
    vbe.yres = 480;
    vbe.virt_width = 1024;
    vbe.bpp = 32;
    vbe.enable = 1;
    vbe.y_offset = 3616; // 3616*4096 + 480*4096 == 4096*4096 == 16 MiB exact end

    let mut fb = BochsFbBuffer::new();
    let pattern_reader = |off: usize, dst: &mut [u8]| {
        assert!(off + dst.len() <= BOCHS_FB_SIZE as usize);
        let row = (off / 4096) as u8;
        dst.fill(row);
    };

    // Exact 16 MiB boundary succeeds.
    assert_eq!(fb.update(&vbe, pattern_reader), Some((1024, 480, true)));
    let snap_valid = fb.rgba().to_vec();
    assert_eq!(fb.update(&vbe, pattern_reader), Some((1024, 480, false)));

    // y_offset = 3617 overflows 16 MiB on the bottom row: must return None without reading or mutating cached rows.
    vbe.y_offset = 3617;
    assert_eq!(
        fb.update(&vbe, |_, _| panic!(
            "out-of-bounds y_offset must reject before reading VRAM"
        )),
        None
    );
    assert_eq!(fb.rgba(), snap_valid.as_slice());

    // Returning to valid y_offset = 3616 after invalidation must report changed=true even with identical bytes.
    vbe.y_offset = 3616;
    assert_eq!(fb.update(&vbe, pattern_reader), Some((1024, 480, true)));

    // x_offset + xres > virt_width (stride 1032, x_offset 9, xres 1024 => 1033 > 1032) must reject before reading.
    vbe.y_offset = 0;
    vbe.virt_width = 1032;
    vbe.x_offset = 9;
    assert_eq!(
        fb.update(&vbe, |_, _| panic!(
            "row-wrapping x_offset must reject before reading VRAM"
        )),
        None
    );

    // Valid x_offset = 8 (8 + 1024 == 1032) succeeds.
    vbe.x_offset = 8;
    let stride_reader = |off: usize, dst: &mut [u8]| {
        assert!(off + dst.len() <= BOCHS_FB_SIZE as usize);
        dst.fill(0x42);
    };
    assert_eq!(fb.update(&vbe, stride_reader), Some((1024, 480, true)));
    assert_eq!(fb.update(&vbe, stride_reader), Some((1024, 480, false)));

    // Disable then re-enable with identical guest bytes must invalidate and present the first re-enabled frame.
    vbe.enable = 0;
    assert_eq!(fb.update(&vbe, stride_reader), None);
    vbe.enable = 1;
    assert_eq!(fb.update(&vbe, stride_reader), Some((1024, 480, true)));
    assert_eq!(fb.update(&vbe, stride_reader), Some((1024, 480, false)));

    // Same-slice register disable + re-enable via Bochs DISPI port (without an intervening update)
    // must also present the first re-enabled frame even with identical bytes.
    vbe.write_index(0x4);
    vbe.write_data(0);
    vbe.write_data(1);
    assert_eq!(fb.update(&vbe, stride_reader), Some((1024, 480, true)));
}

fn default_guest_ws(cur: FixedGuestRect, top_chrome: f32) -> FixedGuestWorkspace {
    FixedGuestWorkspace {
        cur,
        top_chrome,
        ws_w: 1920.0,
        ws_h: 976.0,
        min_w: 460.0,
        min_h: 300.0,
        floating_unmaximized: true,
    }
}

#[test]
fn a_guest_in_a_used_window_leaves_it_at_its_place() {
    let used = FixedGuestRect {
        x: 20.0,
        y: 20.0,
        w: 1120.0,
        h: 735.0,
    };
    let with_strip = default_guest_ws(used, 63.0);
    let fit = FixedGuestFit::in_place().on_frame(1120, 700, with_strip);
    assert_eq!(fit, Some(FixedGuestRect { h: 763.0, ..used }));
}

#[test]
fn fixed_guest_fit_centers_first_frame_tracks_mode_and_strip_and_clamps_dragged_window() {
    let mut fit = FixedGuestFit::new();
    let default_rect = FixedGuestRect {
        x: 320.0,
        y: 110.5,
        w: 1280.0,
        h: 755.0,
    };

    // 1. First frame (640x480 + 35px title chrome) centers inside 1920x976.
    let r1 = fit
        .on_frame(640, 480, default_guest_ws(default_rect, 35.0))
        .expect("first frame should center and fit 640x515");
    assert_eq!(
        r1,
        FixedGuestRect {
            x: 640.0,
            y: 230.0,
            w: 640.0,
            h: 515.0,
        }
    );

    // Identical subsequent frame does not request another resize.
    assert_eq!(fit.on_frame(640, 480, default_guest_ws(r1, 35.0)), None);

    // 2. User drags the unclipped window toward bottom-right without resizing, then guest switches
    //    mode to 1280x800: origin stays clamped cleanly inside the 1920x976 workarea.
    let dragged = FixedGuestRect {
        x: 1100.0,
        y: 400.0,
        w: 640.0,
        h: 515.0,
    };
    let r2 = fit
        .on_frame(1280, 800, default_guest_ws(dragged, 35.0))
        .expect("mode change should resize to 1280x835 and clamp inside workarea");
    assert_eq!(
        r2,
        FixedGuestRect {
            x: 640.0,
            y: 141.0,
            w: 1280.0,
            h: 835.0,
        }
    );
    assert!(r2.x + r2.w <= 1920.0 && r2.y + r2.h <= 976.0);

    // 3. Active multi-session strip appears (top_chrome 35 -> 63): height grows to 863, clamped inside 976.
    let r3 = fit
        .on_frame(1280, 800, default_guest_ws(r2, 63.0))
        .expect("strip chrome change should keep 1:1 fast-blit height");
    assert_eq!(
        r3,
        FixedGuestRect {
            x: 640.0,
            y: 113.0,
            w: 1280.0,
            h: 863.0,
        }
    );
    assert!(r3.y + r3.h <= 976.0);

    // 4. Maximize -> guest mode changes to 1024x768 -> restore saved floating rect while guest
    //    stays at 1024x768: must fit to 1024x(768+63) immediately on restore without waiting for
    //    another mode switch.
    let mut maximized = default_guest_ws(
        FixedGuestRect {
            x: 10.0,
            y: 10.0,
            w: 1900.0,
            h: 956.0,
        },
        63.0,
    );
    maximized.floating_unmaximized = false;
    assert_eq!(fit.on_frame(1024, 768, maximized), None);

    let r4 = fit
        .on_frame(1024, 768, default_guest_ws(r3, 63.0))
        .expect("restoring after a mode switch while maximized must fit to the new guest mode");
    assert_eq!(
        r4,
        FixedGuestRect {
            x: 640.0,
            y: 113.0,
            w: 1024.0,
            h: 831.0,
        }
    );

    // 5. Ordinary maximize -> restore with NO guest mode or chrome change must not move an
    //    already fitted window (even after the user dragged it to a custom floating position).
    let moved = FixedGuestRect {
        x: 120.0,
        y: 44.0,
        w: r4.w,
        h: r4.h,
    };
    assert_eq!(fit.on_frame(1024, 768, maximized), None);
    assert_eq!(
        fit.on_frame(1024, 768, default_guest_ws(moved, 63.0)),
        None,
        "ordinary maximize/restore without a guest mode change must not move the window"
    );
}

#[test]
fn fixed_guest_fit_handles_tiled_first_frame_then_floating_and_clipped_recovery() {
    let default_rect = FixedGuestRect {
        x: 320.0,
        y: 110.5,
        w: 1280.0,
        h: 755.0,
    };

    // 1. First frame arrives tiled; switching to floating at the SAME guest mode must still fit 1:1.
    let mut fit_tiled = FixedGuestFit::new();
    let mut tiled_ws = default_guest_ws(
        FixedGuestRect {
            x: 10.0,
            y: 10.0,
            w: 945.0,
            h: 956.0,
        },
        35.0,
    );
    tiled_ws.floating_unmaximized = false;
    assert_eq!(fit_tiled.on_frame(1280, 800, tiled_ws), None);

    let fitted = fit_tiled
        .on_frame(1280, 800, default_guest_ws(default_rect, 35.0))
        .expect("switching from tiled to floating at the same guest mode must fit 1:1");
    assert_eq!(
        fitted,
        FixedGuestRect {
            x: 320.0,
            y: 70.0,
            w: 1280.0,
            h: 835.0,
        }
    );
    assert_eq!(
        fit_tiled.on_frame(1280, 800, default_guest_ws(fitted, 35.0)),
        None
    );

    // 2. Manual size made before maximize + guest mode change stays preserved after restore.
    let mut fit_manual = FixedGuestFit::new();
    let initial = fit_manual
        .on_frame(1280, 800, default_guest_ws(default_rect, 35.0))
        .unwrap();
    let manual = FixedGuestRect {
        x: 100.0,
        y: 50.0,
        w: 900.0,
        h: 620.0,
    };
    assert_eq!(
        fit_manual.on_frame(1280, 800, default_guest_ws(manual, 35.0)),
        None
    );
    let mut max_ws = default_guest_ws(initial, 35.0);
    max_ws.floating_unmaximized = false;
    assert_eq!(fit_manual.on_frame(1024, 768, max_ws), None);
    assert_eq!(
        fit_manual.on_frame(1024, 768, default_guest_ws(manual, 35.0)),
        None,
        "manual resize must survive maximize + guest mode switch + restore"
    );

    // 3. Mode switch while dragged clipped does not jump the clipped window, but recovers 1:1
    //    once dragged back inside the workspace without recentering away from the user's origin.
    let mut fit_clip = FixedGuestFit::new();
    let r1 = fit_clip
        .on_frame(1280, 800, default_guest_ws(default_rect, 35.0))
        .unwrap();
    let clipped = FixedGuestRect {
        x: 800.0,
        y: 70.0,
        w: r1.w,
        h: r1.h,
    };
    assert_eq!(
        fit_clip.on_frame(1024, 768, default_guest_ws(clipped, 35.0)),
        None
    );
    let dragged_in = FixedGuestRect {
        x: 200.0,
        y: 70.0,
        w: r1.w,
        h: r1.h,
    };
    let recovered = fit_clip
        .on_frame(1024, 768, default_guest_ws(dragged_in, 35.0))
        .expect("returning unclipped after a mode change while clipped should recover 1:1");
    assert_eq!(
        recovered,
        FixedGuestRect {
            x: 200.0,
            y: 70.0,
            w: 1024.0,
            h: 803.0,
        }
    );
}

#[test]
fn fixed_guest_fit_preserves_manual_resizes_and_refuses_tiled_oversized_or_clipped_windows() {
    let default_rect = FixedGuestRect {
        x: 320.0,
        y: 110.5,
        w: 1280.0,
        h: 755.0,
    };

    // 1. Manual user resize after auto-fit persists across repeated frames, mode changes, and chrome changes.
    let mut fit = FixedGuestFit::new();
    let r1 = fit
        .on_frame(1280, 800, default_guest_ws(default_rect, 35.0))
        .expect("initial 1280x800 should fit");
    assert_eq!((r1.w, r1.h), (1280.0, 835.0));

    let manual = FixedGuestRect {
        x: 200.0,
        y: 80.0,
        w: 1000.0,
        h: 650.0,
    };
    assert_eq!(
        fit.on_frame(1280, 800, default_guest_ws(manual, 35.0)),
        None
    );
    assert_eq!(
        fit.on_frame(1024, 768, default_guest_ws(manual, 35.0)),
        None
    );
    assert_eq!(
        fit.on_frame(1024, 768, default_guest_ws(manual, 63.0)),
        None
    );

    // 2. Manual user resize after an oversized first frame also persists when guest later shrinks.
    let mut fit_oversized = FixedGuestFit::new();
    assert_eq!(
        fit_oversized.on_frame(1920, 1080, default_guest_ws(default_rect, 35.0)),
        None,
        "1920x1115 exceeds 1920x976 workarea and must not alter window"
    );
    assert_eq!(
        fit_oversized.on_frame(1024, 768, default_guest_ws(manual, 35.0)),
        None,
        "manual resize after oversized first frame must be preserved on later mode switch"
    );

    // 3. Below-minimum frame (320x200 + 35 = 320x235 < 460x300) must be refused without clamping mismatch.
    let mut fit_small = FixedGuestFit::new();
    assert_eq!(
        fit_small.on_frame(320, 200, default_guest_ws(default_rect, 35.0)),
        None
    );

    // 4. Tiled/maximized and currently clipped windows must never be moved or resized.
    let mut fit_blocked = FixedGuestFit::new();
    let mut tiled = default_guest_ws(default_rect, 35.0);
    tiled.floating_unmaximized = false;
    assert_eq!(fit_blocked.on_frame(1280, 800, tiled), None);

    let clipped_right = FixedGuestRect {
        x: 800.0,
        y: 100.0,
        w: 1280.0,
        h: 755.0,
    };
    assert_eq!(
        fit_blocked.on_frame(1024, 768, default_guest_ws(clipped_right, 35.0)),
        None,
        "window clipped beyond ws_w must not be jumped"
    );

    let clipped_left = FixedGuestRect {
        x: -10.0,
        y: 100.0,
        w: 1280.0,
        h: 755.0,
    };
    assert_eq!(
        fit_blocked.on_frame(800, 600, default_guest_ws(clipped_left, 35.0)),
        None,
        "window clipped past x=0 must not be jumped"
    );
}

struct CowMemBackend {
    base: Vec<u8>,
    cow: CowOverlay,
    budget: CowBudget,
}

impl CowMemBackend {
    fn new(sectors: usize, budget: CowBudget) -> Self {
        Self {
            base: vec![0xA5; sectors * (NVME_SECTOR_BYTES as usize)],
            cow: CowOverlay::new_shared(),
            budget,
        }
    }
}

impl NvmeBackend for CowMemBackend {
    fn total_sectors(&self) -> u64 {
        (self.base.len() / (NVME_SECTOR_BYTES as usize)) as u64
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        let base = &self.base;
        self.cow
            .read_range(lba * NVME_SECTOR_BYTES, dst, |off, out| {
                let s = off as usize;
                if s.checked_add(out.len()).is_none_or(|e| e > base.len()) {
                    return false;
                }
                out.copy_from_slice(&base[s..s + out.len()]);
                true
            })
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        let base = &self.base;
        self.cow
            .write_range_budgeted(
                lba * NVME_SECTOR_BYTES,
                src,
                &mut self.budget,
                || usize::MAX,
                |off, out| {
                    let s = off as usize;
                    if s.checked_add(out.len()).is_none_or(|e| e > base.len()) {
                        return false;
                    }
                    out.copy_from_slice(&base[s..s + out.len()]);
                    true
                },
            )
            .is_ok()
    }
}

struct FlatGuestRam(Vec<u8>);

impl NvmeGuestMem for FlatGuestRam {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let off = gpa as usize;
        if off.saturating_add(dst.len()) > self.0.len() {
            return false;
        }
        dst.copy_from_slice(&self.0[off..off + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let off = gpa as usize;
        if off.saturating_add(src.len()) > self.0.len() {
            return false;
        }
        self.0[off..off + src.len()].copy_from_slice(src);
        true
    }
}

fn write_sqe(ram: &mut FlatGuestRam, sq_base: u64, slot: u64, sqe: [u32; 16]) {
    let off = (sq_base + slot * 64) as usize;
    for (i, w) in sqe.iter().enumerate() {
        ram.0[off + i * 4..off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn read_cqe_status(ram: &FlatGuestRam, cq_base: u64, slot: u64) -> (u16, u16) {
    let off = (cq_base + slot * 16) as usize;
    let dw3 = u32::from_le_bytes(ram.0[off + 12..off + 16].try_into().unwrap());
    ((dw3 & 0xFFFF) as u16, ((dw3 >> 17) & 0x7FFF) as u16)
}

fn init_nvme_io_queues(
    nvme: &mut VirtualNvme,
    ram: &mut FlatGuestRam,
    backend: &mut CowMemBackend,
) {
    let asq = 0x1000u64;
    let acq = 0x2000u64;
    let io_cq = 0x3000u64;
    let io_sq = 0x4000u64;

    nvme.write32(0x24, (15 << 16) | 15, ram, backend); // AQA: 16 entries each
    nvme.write32(0x28, asq as u32, ram, backend);
    nvme.write32(0x2C, 0, ram, backend);
    nvme.write32(0x30, acq as u32, ram, backend);
    nvme.write32(0x34, 0, ram, backend);
    nvme.write32(0x14, (4 << 20) | (6 << 16) | 1, ram, backend); // CC.EN = 1
    assert_eq!(nvme.read32(0x1C) & 1, 1, "CSTS.RDY must come up");

    // Admin 0x05: Create IO CQ 1
    let mut cqe_cmd = [0u32; 16];
    cqe_cmd[0] = 0x05 | (1 << 16);
    cqe_cmd[6] = io_cq as u32;
    cqe_cmd[10] = (15 << 16) | 1;
    cqe_cmd[11] = 0x03; // PC | IEN
    write_sqe(ram, asq, 0, cqe_cmd);
    nvme.write32(0x1000, 1, ram, backend);
    assert_eq!(read_cqe_status(ram, acq, 0), (1, 0));

    // Admin 0x01: Create IO SQ 1 -> CQ 1
    let mut sqe_cmd = [0u32; 16];
    sqe_cmd[0] = 0x01 | (2 << 16);
    sqe_cmd[6] = io_sq as u32;
    sqe_cmd[10] = (15 << 16) | 1;
    sqe_cmd[11] = (1 << 16) | 0x01; // CQID=1 | PC
    write_sqe(ram, asq, 1, sqe_cmd);
    nvme.write32(0x1000, 2, ram, backend);
    assert_eq!(read_cqe_status(ram, acq, 1), (2, 0));
    nvme.write32(0x1004, 2, ram, backend); // ack admin CQ
}

#[test]
fn warm_reset_preserves_cow_writes_while_resetting_nvme_controller_and_queues() {
    let budget = CowBudget::new(64, 0);
    let mut backend = CowMemBackend::new(64, budget);
    let specs = vec![NvmeNamespaceSpec::from_identity(
        backend.total_sectors(),
        b"win11-warm-reset-disk",
    )];

    // Boot #1: initialize NVMe controller, write a signature payload to LBA 10..12.
    {
        let mut ram = FlatGuestRam(vec![0u8; 0x10000]);
        let mut nvme = VirtualNvme::new_namespace_specs(specs.clone());
        init_nvme_io_queues(&mut nvme, &mut ram, &mut backend);

        let write_buf = 0x6000u64;
        for (i, b) in ram.0[write_buf as usize..write_buf as usize + 1024]
            .iter_mut()
            .enumerate()
        {
            *b = ((i * 7 + 0x31) & 0xFF) as u8;
        }
        let mut wr = [0u32; 16];
        wr[0] = 0x01 | (10 << 16); // NVM Write, cid=10
        wr[1] = 1; // nsid=1
        wr[6] = write_buf as u32;
        wr[10] = 10; // LBA 10
        wr[12] = 1; // NLB=1 (2 sectors = 1024 B)
        write_sqe(&mut ram, 0x4000, 0, wr);
        nvme.write32(0x1008, 1, &mut ram, &mut backend);
        assert_eq!(read_cqe_status(&ram, 0x3000, 0), (10, 0));
        assert!(
            nvme.irq_asserted(),
            "unacked IO CQE leaves IRQ asserted before reset"
        );
        assert!(backend.cow.page_count() >= 1);
    }

    // Boot #2 after in-place warm reset: fresh RAM + fresh VirtualNvme, same CoW backend.
    let mut ram2 = FlatGuestRam(vec![0u8; 0x10000]);
    let mut nvme2 = VirtualNvme::new_namespace_specs(specs);
    assert_eq!(
        nvme2.read32(0x1C),
        0,
        "fresh NVMe controller must start disabled (CSTS=0)"
    );
    assert!(
        !nvme2.irq_asserted(),
        "warm reset must clear pre-reset NVMe IRQ"
    );

    init_nvme_io_queues(&mut nvme2, &mut ram2, &mut backend);
    let read_buf = 0x7000u64;
    let mut rd = [0u32; 16];
    rd[0] = 0x02 | (20 << 16); // NVM Read, cid=20
    rd[1] = 1;
    rd[6] = read_buf as u32;
    rd[10] = 10;
    rd[12] = 1;
    write_sqe(&mut ram2, 0x4000, 0, rd);
    nvme2.write32(0x1008, 1, &mut ram2, &mut backend);
    assert_eq!(read_cqe_status(&ram2, 0x3000, 0), (20, 0));

    for i in 0..1024usize {
        assert_eq!(
            ram2.0[read_buf as usize + i],
            ((i * 7 + 0x31) & 0xFF) as u8,
            "byte {i} written before warm reset must survive in CoW overlay"
        );
    }
    let sec = NVME_SECTOR_BYTES as usize;
    assert!(
        backend.base[10 * sec..12 * sec].iter().all(|&b| b == 0xA5),
        "underlying read-only disk image must remain untouched across warm reset"
    );
}

#[test]
fn warm_reset_restores_remapped_bochs_fb_bar_and_forces_fresh_vbe_present() {
    let mut pci = VirtualPciBus::new();
    let mut vbe = BochsVbe::new();
    let mut fb_buf = BochsFbBuffer::new();
    assert_eq!(pci.bochs_fb_bar(), BOCHS_FB_GPA);

    // Boot #1: OVMF remaps Bochs FB BAR0 (`00:02.0`, reg 0x10) away from default `BOCHS_FB_GPA`.
    pci.write_cf8(0x8000_0000 | (2 << 11) | 0x10);
    pci.write_cfc(0, 4, 0x8000_0000);
    assert_eq!(pci.bochs_fb_bar(), 0x8000_0000);

    // Enable 320x200x32 VBE and present the same pixel frame twice (second blit skips as unchanged).
    vbe.write_index(1);
    vbe.write_data(320);
    vbe.write_index(2);
    vbe.write_data(200);
    vbe.write_index(3);
    vbe.write_data(32);
    vbe.write_index(6);
    vbe.write_data(320);
    vbe.write_index(4);
    vbe.write_data(0x41);
    let pixels = vec![0x33u8; 320 * 200 * 4];
    assert_eq!(
        fb_buf.update(&vbe, |off, dst| dst
            .copy_from_slice(&pixels[off..off + dst.len()])),
        Some((320, 200, true))
    );
    assert_eq!(
        fb_buf.update(&vbe, |off, dst| dst
            .copy_from_slice(&pixels[off..off + dst.len()])),
        Some((320, 200, false))
    );

    // In-place warm reset reconstructs PCI, VBE, and BochsFbBuffer.
    pci = VirtualPciBus::new();
    vbe = BochsVbe::new();
    fb_buf = BochsFbBuffer::new();
    assert_eq!(
        pci.bochs_fb_bar(),
        BOCHS_FB_GPA,
        "warm reset must restore default Bochs FB BAR0"
    );
    assert_eq!(
        vbe.enable & 1,
        0,
        "warm reset must disable Bochs VBE until firmware re-enables it"
    );
    assert_eq!(
        fb_buf.update(&vbe, |off, dst| dst
            .copy_from_slice(&pixels[off..off + dst.len()])),
        None
    );

    // Boot #2 re-enables VBE with the exact same mode and pixel bytes: must still report changed=true!
    vbe.write_index(1);
    vbe.write_data(320);
    vbe.write_index(2);
    vbe.write_data(200);
    vbe.write_index(3);
    vbe.write_data(32);
    vbe.write_index(6);
    vbe.write_data(320);
    vbe.write_index(4);
    vbe.write_data(0x41);
    assert_eq!(
        fb_buf.update(&vbe, |off, dst| dst
            .copy_from_slice(&pixels[off..off + dst.len()])),
        Some((320, 200, true)),
        "first frame after warm reset must force a desktop present even for identical pixels"
    );
}

#[test]
fn warm_reset_budget_enforces_precedence_and_bounds_reset_loops() {
    let mut budget = WarmResetBudget::new(DEFAULT_MAX_WARM_RESETS);
    assert_eq!(budget.max_resets(), 4);
    assert_eq!(budget.count(), 0);
    assert_eq!(budget.last_source(), None);

    // Precedence: user stop > fatal CoW > session deadline > in-place reset (and none consume budget).
    assert_eq!(
        budget.decide(WarmResetSource::PciCf9, true, true, true),
        WarmResetOutcome::StopRequested
    );
    assert_eq!(
        budget.decide(WarmResetSource::Ps2Fe, false, true, true),
        WarmResetOutcome::FatalCow
    );
    assert_eq!(
        budget.decide(WarmResetSource::Port92, false, false, true),
        WarmResetOutcome::TimedOut
    );
    assert_eq!(budget.count(), 0);
    assert_eq!(budget.last_source(), None);

    // All three reset sources advance the counter up to the configured limit.
    let sources = [
        (WarmResetSource::PciCf9, "pci_cf9"),
        (WarmResetSource::Ps2Fe, "ps2_fe"),
        (WarmResetSource::Port92, "port92"),
        (WarmResetSource::PciCf9, "pci_cf9"),
    ];
    for (idx, (src, tag)) in sources.into_iter().enumerate() {
        assert_eq!(src.as_str(), tag);
        assert_eq!(
            budget.decide(src, false, false, false),
            WarmResetOutcome::ResetInPlace {
                count: (idx + 1) as u32,
                source: src,
            }
        );
        assert_eq!(budget.count(), (idx + 1) as u32);
        assert_eq!(budget.last_source(), Some(src));
    }

    // 5th reset exceeds the limit cleanly instead of bootlooping forever.
    assert_eq!(
        budget.decide(WarmResetSource::Ps2Fe, false, false, false),
        WarmResetOutcome::LimitReached {
            limit: DEFAULT_MAX_WARM_RESETS,
            source: WarmResetSource::Ps2Fe,
        }
    );
    assert_eq!(budget.count(), DEFAULT_MAX_WARM_RESETS);
    assert_eq!(budget.last_source(), Some(WarmResetSource::Ps2Fe));

    // Even at the limit, user stop / fatal CoW / timeout still win with their exact outcome.
    assert_eq!(
        budget.decide(WarmResetSource::PciCf9, true, false, false),
        WarmResetOutcome::StopRequested
    );
    assert_eq!(
        budget.decide(WarmResetSource::PciCf9, false, true, false),
        WarmResetOutcome::FatalCow
    );
    assert_eq!(
        budget.decide(WarmResetSource::PciCf9, false, false, true),
        WarmResetOutcome::TimedOut
    );
}

#[test]
fn ovmf_varstore_len_parses_valid_fvh_prefix_and_rejects_malformed_headers() {
    const NV_DATA_GUID: [u8; 16] = [
        0x8d, 0x2b, 0xf1, 0xff, 0x96, 0x76, 0x8b, 0x4c, 0xa9, 0x85, 0x27, 0x47, 0x07, 0x5b, 0x4f,
        0x50,
    ];
    const FFS2_CODE_GUID: [u8; 16] = [
        0x78, 0xe5, 0x8c, 0x8c, 0x3d, 0x8a, 0x1c, 0x4f, 0x99, 0x35, 0x89, 0x61, 0x85, 0xc3, 0x2d,
        0xd3,
    ];

    fn stamp_fvh_header(buf: &mut [u8], fs_guid: &[u8; 16], fv_len: u64, header_len: u16) {
        buf[..0x48].fill(0);
        buf[0x10..0x20].copy_from_slice(fs_guid);
        buf[0x20..0x28].copy_from_slice(&fv_len.to_le_bytes());
        buf[0x28..0x2C].copy_from_slice(b"_FVH");
        buf[0x30..0x32].copy_from_slice(&header_len.to_le_bytes());
        let mut sum = 0u16;
        for chunk in buf[..usize::from(header_len)].as_chunks::<2>().0 {
            sum = sum.wrapping_add(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        buf[0x32..0x34].copy_from_slice(&0u16.wrapping_sub(sum).to_le_bytes());
    }

    let mut fw = vec![0u8; 4 << 20];
    // No _FVH signature -> 0
    assert_eq!(ovmf_varstore_len(&fw), 0);

    // Valid unified OVMF.fd leading NV_DATA _FVH with FvLength = 0x84000 (528 KiB) and valid checksum.
    stamp_fvh_header(&mut fw, &NV_DATA_GUID, 0x84000, 0x48);
    assert_eq!(ovmf_varstore_header_len(&fw[..0x48]), Some(0x84000));
    assert_eq!(ovmf_varstore_len(&fw), 0x84000);

    // Valid checksum + identical short FvLength but FFS2 code volume GUID -> must NOT be treated as NVRAM!
    stamp_fvh_header(&mut fw, &FFS2_CODE_GUID, 0x84000, 0x48);
    assert_eq!(ovmf_varstore_header_len(&fw[..0x48]), None);
    assert_eq!(ovmf_varstore_len(&fw), 0);

    // Corrupted byte 0 (e.g., CFI flash probe left behind) invalidates checksum -> rejected.
    stamp_fvh_header(&mut fw, &NV_DATA_GUID, 0x84000, 0x48);
    fw[0] = 0x70;
    assert_eq!(ovmf_varstore_header_len(&fw[..0x48]), None);
    assert_eq!(ovmf_varstore_len(&fw), 0);

    // Unaligned FvLength -> 0
    stamp_fvh_header(&mut fw, &NV_DATA_GUID, 0x84001, 0x48);
    assert_eq!(ovmf_varstore_len(&fw), 0);

    // FvLength larger than half the firmware image -> 0 (protect OVMF_CODE)
    stamp_fvh_header(&mut fw, &NV_DATA_GUID, (2 << 20) + 4096, 0x48);
    assert_eq!(ovmf_varstore_len(&fw), 0);

    // Truncated firmware -> 0
    stamp_fvh_header(&mut fw, &NV_DATA_GUID, 0x84000, 0x48);
    assert_eq!(ovmf_varstore_len(&fw[..0x40]), 0);
}

#[test]
fn a_window_that_settled_keeps_its_place_and_follows_only_the_frame() {
    // An X11 guest has a 1120x700 display and its window starts with this size.
    let mut fit = FixedGuestFit::new();
    let settled = FixedGuestRect {
        x: 400.0,
        y: 120.0,
        w: 1120.0,
        h: 735.0,
    };
    fit.settled(1120, 700, default_guest_ws(settled, 35.0));

    // A strip above the frame takes 30 pixels. The window grows and stays at its place.
    let with_strip = fit
        .on_frame(1120, 700, default_guest_ws(settled, 65.0))
        .expect("the strip makes the body smaller than the frame");
    assert_eq!(
        with_strip,
        FixedGuestRect {
            h: 765.0,
            ..settled
        }
    );
    fit.settled(1120, 700, default_guest_ws(with_strip, 65.0));

    // The person makes the window larger. It keeps this size with each later frame.
    let larger = FixedGuestRect {
        w: 1400.0,
        h: 800.0,
        ..settled
    };
    for _ in 0..2 {
        assert_eq!(
            fit.on_frame(1120, 700, default_guest_ws(larger, 65.0)),
            None
        );
    }

    // A guest that follows this size settles again, and a new mode of it counts again.
    fit.settled(1400, 735, default_guest_ws(larger, 65.0));
    let mode = fit
        .on_frame(800, 600, default_guest_ws(larger, 65.0))
        .expect("the guest has another mode");
    assert_eq!(
        (mode.x, mode.y, mode.w, mode.h),
        (400.0, 120.0, 800.0, 665.0)
    );

    // A maximized window does not count as settled.
    let mut fit = FixedGuestFit::new();
    let mut maximized = default_guest_ws(settled, 35.0);
    maximized.floating_unmaximized = false;
    fit.settled(1120, 700, maximized);
    assert_eq!(fit, FixedGuestFit::new());
}

#[test]
fn a_dropped_page_gives_its_memory_back_and_reads_as_zeros() {
    let page = |byte: u8| [byte; COW_PAGE_BYTES];
    let size = COW_PAGE_BYTES as u64;
    let below = |_: u64, dst: &mut [u8]| {
        dst.fill(0x11);
        true
    };
    let read = |ov: &CowOverlay, at: u64| {
        let mut bytes = page(0xEE);
        assert!(ov.read_range(at * size, &mut bytes, below));
        bytes
    };
    let mut budget = CowBudget::new(4, 0);
    let mut ov = CowOverlay::with_slab_pages(usize::MAX, 2);
    let write = |ov: &mut CowOverlay, budget: &mut CowBudget, at: u64, bytes: &[u8]| {
        ov.write_range_budgeted(at, bytes, budget, || usize::MAX, below)
    };
    for n in 0..4 {
        assert_eq!(
            write(&mut ov, &mut budget, n * size, &page(0xA0 + n as u8)),
            Ok(())
        );
    }
    let slabs = ov.slab_bytes();
    assert_eq!(
        write(&mut ov, &mut budget, 9 * size, &page(1)),
        Err(CowRejectReason::BudgetExceeded)
    );

    // Only the pages 1 and 2 are whole in this range. Page 7 has no change, so it keeps the bytes below.
    ov.drop_range(size / 2, 3 * size, &mut budget);
    ov.drop_range(7 * size, size, &mut budget);
    ov.drop_range(size, size, &mut budget);
    assert_eq!((ov.page_count(), budget.used_pages()), (2, 2));
    assert_eq!(
        [0, 1, 2, 3, 7].map(|at| read(&ov, at)),
        [0xA0, 0, 0, 0xA3, 0x11].map(page)
    );

    // A small write into a dropped page keeps zeros around it and never the old bytes.
    assert_eq!(
        write(&mut ov, &mut budget, 2 * size + 10, &[0x55; 20]),
        Ok(())
    );
    let mut partly = page(0);
    partly[10..30].fill(0x55);
    assert_eq!(read(&ov, 2), partly);
    assert_eq!(
        write(&mut ov, &mut budget, 9 * size + 10, &[0x66; 20]),
        Ok(())
    );
    let mut partly = page(0x11);
    partly[10..30].fill(0x66);
    assert_eq!(read(&ov, 9), partly);
    assert_eq!(
        (ov.page_count(), budget.used_pages(), ov.slab_bytes()),
        (4, 4, slabs),
        "the memory is used again"
    );
    assert_eq!(
        write(&mut ov, &mut budget, 20 * size, &page(1)),
        Err(CowRejectReason::BudgetExceeded)
    );

    // The stored layer knows the dropped page too, and a container above it can drop a page of the copy.
    let base = std::sync::Arc::new(ov.into_frozen());
    assert_eq!(base.get_page(1), Some(&page(0)));
    let mut budget = CowBudget::new(4, 0);
    let mut above = LayeredCowOverlay::new_shared(base.clone());
    let seen = |above: &LayeredCowOverlay, at: u64| {
        let mut bytes = page(0xEE);
        assert!(above.read_range(at * size, &mut bytes, below));
        bytes
    };
    assert_eq!(
        [0, 1, 7].map(|at| seen(&above, at)),
        [0xA0, 0, 0x11].map(page)
    );
    assert_eq!(
        above.write_range_budgeted(0, &page(0xB0), &mut budget, || usize::MAX, below),
        Ok(())
    );
    above.drop_range(0, 4 * size, &mut budget);
    assert_eq!([0, 3].map(|at| seen(&above, at)), [0, 0xA3].map(page));
    assert_eq!((above.private_page_count(), budget.used_pages()), (0, 0));
}
