#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_boot_info::digest::sha256 as boot_info_sha256;
use cranos_boot_info::slots::{
    BootUpdate, CANDIDATE, Candidate, Image, MIN_IMAGE, RECOVERY, STABLE, Stable, newest_first,
};
use cranos_boot_info::watchdog::{
    WatchdogError, arm_i6300esb, clear_i6300esb_fired_flag, disarm_i6300esb, pet_i6300esb,
    probe_i6300esb,
};
use cranos_runtime::update_acceptance::{
    BootPlanInput, EspFile, KernelElfError, PlannedBootSlot, PromotionPlanInput,
    STAGE5_MIN_POWER_LOSS_CASES, STAGE5_PROMOTION_CYCLES, SimulatedI6300Esb, UpdateError,
    UpdateMachine, WriteFaultKind, WriteFaultRule, build_test_kernel_elf, describe_kernel_image,
    format_candidate_manifest, plan_boot_selection, plan_promotion_commit,
    run_update_acceptance_suite, sha256_bytes, validate_kernel_elf,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize) {
    ALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|active| active.set(true));
    f();
    COUNTING.with(|active| active.set(false));
    (ALLOCS.with(|c| c.get()), BYTES.with(|b| b.get()))
}

#[test]
fn stage5_full_update_acceptance_suite_passes_all_gates() {
    let sample = build_test_kernel_elf(b"sha256-parity-check", MIN_IMAGE);
    assert_eq!(
        sha256_bytes(&sample),
        boot_info_sha256(&sample),
        "runtime sha256 and cranos-boot-info sha256 must match bit-for-bit on 256 KiB ELF"
    );

    let report = run_update_acceptance_suite();
    assert!(
        report.all_passed(),
        "Stage 5 update acceptance suite failed: {report:?}"
    );
    assert_eq!(report.promotion_cycles_passed, STAGE5_PROMOTION_CYCLES);
    assert_eq!(report.promotion_cycles_total, STAGE5_PROMOTION_CYCLES);
    assert_eq!(report.rollback_cases_passed, report.rollback_cases_total);
    assert!(report.rollback_cases_total >= 12);
    assert_eq!(
        report.power_loss_cases_passed,
        report.power_loss_cases_total
    );
    assert!(report.power_loss_cases_total >= STAGE5_MIN_POWER_LOSS_CASES);
    assert_eq!(report.power_loss_cases_total, 120);
    assert_eq!(
        report.forged_promotion_rejections_passed,
        report.forged_promotion_rejections_total
    );
    assert!(report.forged_promotion_rejections_total >= 9);
    assert_eq!(report.final_generation, 10);
    assert!(report.recovery_intact);
    assert!(report.zero_last_good_losses);
    assert!(report.hw_watchdog_resets_verified >= 1);

    let json = report.to_json();
    assert!(json.contains("\"ok\":true"), "{json}");
    assert!(json.contains("\"promotion_cycles\":\"10/10\""), "{json}");
    assert!(json.contains("\"power_loss_cases\":\"120/120\""), "{json}");
    assert!(json.contains("\"zero_last_good_losses\":true"), "{json}");
}

#[test]
fn ten_cycle_bank_alternation_preserves_previous_generation_every_step() {
    let recovery = build_test_kernel_elf(b"alt-recovery", MIN_IMAGE);
    let mut machine = UpdateMachine::new(recovery).expect("init");
    assert_eq!(machine.boot().slot, RECOVERY);

    let mut prev_hash = None;
    for generation in 1..=10u64 {
        let tag = format!("alt-gen-{generation:02}");
        let elf = build_test_kernel_elf(tag.as_bytes(), MIN_IMAGE);
        let staged = machine.stage_and_arm_candidate(&elf, 1).expect("stage");
        let trial = machine.boot();
        assert_eq!(trial.slot, CANDIDATE);
        assert_eq!(trial.generation, generation);
        assert!(machine.record_health(true));
        let promoted = machine.promote_trial().expect("promote");
        assert_eq!(promoted.generation, generation);

        let expected_bank = usize::from(generation % 2 == 0);
        let b0 = machine
            .store
            .file(EspFile::Stable0Meta)
            .and_then(Stable::decode);
        let b1 = machine
            .store
            .file(EspFile::Stable1Meta)
            .and_then(Stable::decode);
        let order = newest_first(&[b0, b1]);
        assert_eq!(order[0], expected_bank, "gen {generation} wrote wrong bank");
        let active = [b0, b1][expected_bank].expect("active bank decoded");
        assert_eq!(active.generation, generation);
        assert_eq!(active.image, staged);

        if let Some(prev) = prev_hash {
            let backup = [b0, b1][1 - expected_bank].expect("previous bank must remain intact");
            assert_eq!(backup.generation, generation - 1);
            assert_eq!(backup.image.hash, prev);
        }
        prev_hash = Some(staged.hash);
    }

    assert!(machine.recovery_intact());
    let final_boot = machine.boot();
    assert_eq!(final_boot.slot, STABLE);
    assert_eq!(final_boot.generation, 10);
    assert_eq!(Some(final_boot.active_kernel_sha256), prev_hash);
}

#[test]
fn kernel_elf64_validation_rejects_every_malformed_class() {
    let valid = build_test_kernel_elf(b"valid-elf", MIN_IMAGE);
    let parsed = validate_kernel_elf(&valid).expect("valid ELF64");
    assert_eq!(parsed.entry_virt, 0xFFFF_FFFF_8000_0000);
    assert_eq!(parsed.load_segments, 1);
    assert_eq!(parsed.mem_size, 0x1000);

    // Below MIN_IMAGE.
    assert_eq!(
        validate_kernel_elf(&valid[..MIN_IMAGE - 1]),
        Err(KernelElfError::SizeOutOfBounds)
    );

    // Bad ELF magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] = 0;
    assert_eq!(
        validate_kernel_elf(&bad_magic),
        Err(KernelElfError::BadHeader)
    );

    // ELF32 class rejected.
    let mut elf32 = valid.clone();
    elf32[4] = 1;
    assert_eq!(validate_kernel_elf(&elf32), Err(KernelElfError::BadHeader));

    // Wrong machine (AArch64 = 0xB7).
    let mut arm64 = valid.clone();
    arm64[18..20].copy_from_slice(&0x00B7u16.to_le_bytes());
    assert_eq!(validate_kernel_elf(&arm64), Err(KernelElfError::BadHeader));

    // Short e_phentsize.
    let mut short_ph = valid.clone();
    short_ph[54..56].copy_from_slice(&32u16.to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&short_ph),
        Err(KernelElfError::ShortProgramHeader)
    );

    // Truncated program header table.
    let mut trunc_ph = valid.clone();
    trunc_ph[32..40].copy_from_slice(&((MIN_IMAGE as u64) - 8).to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&trunc_ph),
        Err(KernelElfError::TruncatedProgramHeaders)
    );

    // Zero load segments (e_phnum = 0).
    let mut no_ph = valid.clone();
    no_ph[56..58].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&no_ph),
        Err(KernelElfError::EntryOutsideLoadSegments)
    );

    // p_filesz > p_memsz.
    let mut filesz_gt = valid.clone();
    filesz_gt[64 + 32..64 + 40].copy_from_slice(&0x2000u64.to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&filesz_gt),
        Err(KernelElfError::SegmentExceedsMemsz)
    );

    // Segment extending past EOF.
    let mut past_eof = valid.clone();
    past_eof[64 + 8..64 + 16].copy_from_slice(&((MIN_IMAGE as u64) - 0x100).to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&past_eof),
        Err(KernelElfError::SegmentOutOfBounds)
    );

    // vaddr + memsz overflow.
    let mut vaddr_ovf = valid.clone();
    vaddr_ovf[64 + 16..64 + 24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        validate_kernel_elf(&vaddr_ovf),
        Err(KernelElfError::VaddrOverflow)
    );
}

#[test]
fn i6300esb_watchdog_unlock_pet_expiry_latch_and_nowayout_rules() {
    let mut wdt = SimulatedI6300Esb::new();
    let initial = probe_i6300esb(&mut wdt).expect("probe");
    assert!(!initial.armed && !initial.fired_prev);

    let armed = arm_i6300esb(&mut wdt, 10).expect("arm 10s");
    assert!(!armed.fired_prev);
    assert!(wdt.is_armed() && wdt.is_reboot_enabled());

    // Petting before expiry prevents hardware reset across repeated intervals.
    assert!(!wdt.advance_secs(6));
    pet_i6300esb(&mut wdt, false);
    assert!(!wdt.advance_secs(6));
    assert_eq!(wdt.resets_triggered(), 0);
    assert!(!wdt.fired_prev());

    // Failing to pet past 10s triggers a real two-stage hardware reset and latches fired_prev.
    assert!(wdt.advance_secs(10));
    assert_eq!(wdt.resets_triggered(), 1);
    assert!(wdt.fired_prev());
    assert!(!wdt.is_armed());

    // Sticky timeout latch survives reboot until explicitly cleared.
    wdt.simulate_reboot_preserving_latch();
    assert!(
        probe_i6300esb(&mut wdt)
            .expect("probe after reset")
            .fired_prev
    );
    clear_i6300esb_fired_flag(&mut wdt);
    assert!(
        !probe_i6300esb(&mut wdt)
            .expect("probe after clear")
            .fired_prev
    );

    // NOWAYOUT lock blocks disarm when armed and blocks arm when locked disabled.
    arm_i6300esb(&mut wdt, 20).expect("rearm");
    wdt.lock_nowayout();
    assert_eq!(disarm_i6300esb(&mut wdt), Err(WatchdogError::LockedEnabled));

    let mut locked_off = SimulatedI6300Esb::new();
    locked_off.lock_nowayout();
    assert_eq!(
        arm_i6300esb(&mut locked_off, 20),
        Err(WatchdogError::LockedDisabled)
    );

    let mut unreadable = SimulatedI6300Esb::new();
    unreadable.set_unreadable_config(true);
    assert_eq!(
        probe_i6300esb(&mut unreadable),
        Err(WatchdogError::UnreadableConfig)
    );
}

#[test]
fn power_loss_sweep_across_every_byte_of_88_byte_stable_commit_record() {
    let recovery = build_test_kernel_elf(b"commit-sweep-rec", MIN_IMAGE);
    let gen1_elf = build_test_kernel_elf(b"commit-sweep-gen1", MIN_IMAGE);
    let gen2_elf = build_test_kernel_elf(b"commit-sweep-gen2", MIN_IMAGE);
    let (gen1_img, _) = describe_kernel_image(&gen1_elf).expect("gen1");

    let mut base = UpdateMachine::new(recovery).expect("init");
    let _ = base.boot();
    let _ = base.stage_and_arm_candidate(&gen1_elf, 1).expect("stage 1");
    let _ = base.boot();
    assert!(base.record_health(true));
    assert_eq!(base.promote_trial().expect("promote 1").generation, 1);
    let disk_gen1 = base.store.snapshot_disk();

    // 88 truncation lengths + 88 single-bit flips = 176 live power-loss commit fault cases.
    let mut verified_cases = 0usize;
    for cut in 0..Stable::LEN {
        let mut m = UpdateMachine::new(disk_gen1.recovery_bytes().to_vec()).expect("init");
        m.store = disk_gen1.snapshot_disk();
        let _ = m.stage_and_arm_candidate(&gen2_elf, 1).expect("stage 2");
        let _ = m.boot();
        assert!(m.record_health(true));
        m.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::Stable1Meta),
            on_write_index: None,
            kind: WriteFaultKind::PowerCutTruncate { keep_bytes: cut },
        });
        assert!(m.promote_trial().is_err());
        let out = m.boot();
        assert_eq!(out.slot, STABLE, "truncation cut={cut}");
        assert_eq!(out.generation, 1, "truncation cut={cut}");
        assert_eq!(out.active_kernel_sha256, gen1_img.hash);
        verified_cases += 1;
    }

    for bit_byte in 0..Stable::LEN {
        let mut m = UpdateMachine::new(disk_gen1.recovery_bytes().to_vec()).expect("init");
        m.store = disk_gen1.snapshot_disk();
        let _ = m.stage_and_arm_candidate(&gen2_elf, 1).expect("stage 2");
        let _ = m.boot();
        assert!(m.record_health(true));
        m.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::Stable1Meta),
            on_write_index: None,
            kind: WriteFaultKind::PostWriteBitflip {
                byte_offset: bit_byte,
                bit_mask: 0x01,
            },
        });
        let _ = m.promote_trial();
        let out = m.boot();
        assert_eq!(out.slot, STABLE, "bitflip byte={bit_byte}");
        assert_eq!(out.generation, 1, "bitflip byte={bit_byte}");
        assert_eq!(out.active_kernel_sha256, gen1_img.hash);
        verified_cases += 1;
    }
    assert_eq!(verified_cases, Stable::LEN * 2);
}

#[test]
fn multi_try_promotion_retires_zombie_tries_and_survives_power_cut_before_retirement() {
    let recovery = build_test_kernel_elf(b"zombie-rec", MIN_IMAGE);
    let gen1_elf = build_test_kernel_elf(b"zombie-gen1", MIN_IMAGE);
    let gen2_elf = build_test_kernel_elf(b"zombie-gen2", MIN_IMAGE);
    let (gen1_img, _) = describe_kernel_image(&gen1_elf).expect("gen1");
    let (gen2_img, _) = describe_kernel_image(&gen2_elf).expect("gen2");

    // Promote gen 1 cleanly.
    let mut base = UpdateMachine::new(recovery).expect("init");
    let _ = base.boot();
    let _ = base.stage_and_arm_candidate(&gen1_elf, 2).expect("stage 1");
    let _ = base.boot();
    assert!(base.record_health(true));
    assert_eq!(base.promote_trial().expect("promote 1").generation, 1);
    let post_g1 = Candidate::decode(base.store.file(EspFile::TrialMeta).unwrap()).unwrap();
    assert_eq!(post_g1.tries, 0, "leftover multi-try count must be retired");
    assert_eq!(post_g1.image, gen1_img);

    // Case A: Promote gen 2 with tries=3 -> retires leftover tries=2 to 0/0 -> tearing Stable1
    // rolls back deterministically to Stable gen 1 (never resurrects Slot B as a surprise trial!).
    let mut normal = UpdateMachine::new(base.store.recovery_bytes().to_vec()).expect("init");
    normal.store = base.store.snapshot_disk();
    let _ = normal
        .stage_and_arm_candidate(&gen2_elf, 3)
        .expect("stage 2");
    assert_eq!(normal.boot().slot, CANDIDATE);
    assert!(normal.record_health(true));
    assert_eq!(normal.promote_trial().expect("promote 2").generation, 2);
    let post_g2 = Candidate::decode(normal.store.file(EspFile::TrialMeta).unwrap()).unwrap();
    assert_eq!(post_g2.tries, 0);
    assert_eq!(post_g2.image, gen2_img);
    assert!(normal.store.corrupt_byte(EspFile::Stable1Meta, 8, 0x01));
    let rollback = normal.boot();
    assert_eq!(rollback.slot, STABLE);
    assert_eq!(rollback.generation, 1);
    assert_eq!(rollback.active_kernel_sha256, gen1_img.hash);

    // Case B: Power cut hits AFTER STABLE1.MET commits and BEFORE SLOTB.MET retirement finishes ->
    // committed Stable gen 2 still succeeds and supersedes leftover tries cleanly!
    let mut cut_before_retire =
        UpdateMachine::new(base.store.recovery_bytes().to_vec()).expect("init");
    cut_before_retire.store = base.store.snapshot_disk();
    let _ = cut_before_retire
        .stage_and_arm_candidate(&gen2_elf, 3)
        .expect("stage 2");
    assert_eq!(cut_before_retire.boot().slot, CANDIDATE);
    assert!(cut_before_retire.record_health(true));
    cut_before_retire.store.arm_write_fault(WriteFaultRule {
        target: Some(EspFile::TrialMeta),
        on_write_index: None,
        kind: WriteFaultKind::PowerCutUncommitted,
    });
    assert_eq!(
        cut_before_retire
            .promote_trial()
            .expect("promote 2")
            .generation,
        2
    );
    let boot_after_cut = cut_before_retire.boot();
    assert_eq!(boot_after_cut.slot, STABLE);
    assert_eq!(boot_after_cut.generation, 2);
    assert_eq!(boot_after_cut.active_kernel_sha256, gen2_img.hash);
    assert!(!boot_after_cut.trial_boot);
}

#[test]
fn zero_alloc_steady_state_boot_selection_promotion_plan_and_release_benchmark() {
    let elf = build_test_kernel_elf(b"zero-alloc-bench-gen5", MIN_IMAGE);
    let (img_g4, _) = describe_kernel_image(&build_test_kernel_elf(b"gen4", MIN_IMAGE)).unwrap();
    let (img_g5, _) = describe_kernel_image(&elf).unwrap();
    let stable0 = Stable {
        generation: 4,
        image: img_g4,
    }
    .encode();
    let stable1 = Stable {
        generation: 5,
        image: img_g5,
    }
    .encode();
    let cand_img = Image {
        size: MIN_IMAGE,
        hash: [0xAB; 32],
    };
    let trial_meta_armed = format_candidate_manifest(cand_img, 2, true).into_bytes();
    let trial_meta_debited = format_candidate_manifest(cand_img, 1, true).into_bytes();
    let trial_update = BootUpdate::trial(6, cand_img.hash, &trial_meta_debited);

    let boot_input = BootPlanInput {
        stable0_meta: Some(&stable0),
        stable1_meta: Some(&stable1),
        trial_meta: Some(&trial_meta_armed),
        bank0_image_ok: true,
        bank1_image_ok: true,
        trial_image_ok: true,
        trial_debit_ok: true,
    };
    let promote_input = PromotionPlanInput {
        boot_update: trial_update,
        health: Some(trial_update),
        invalidated: false,
        trial_meta_raw: &trial_meta_debited,
        candidate_image: cand_img,
        stable0_meta: Some(&stable0),
        stable1_meta: Some(&stable1),
        bank0_intact: true,
        bank1_intact: true,
    };

    // Sanity check results before timing.
    assert_eq!(
        plan_boot_selection(&boot_input),
        PlannedBootSlot::TrialCandidate {
            generation: 6,
            image: cand_img,
        }
    );
    let commit = plan_promotion_commit(&promote_input).expect("valid promotion");
    assert_eq!(commit.target_bank, 0);
    assert_eq!(commit.stable.generation, 6);
    assert_eq!(
        plan_promotion_commit(&PromotionPlanInput {
            health: None,
            ..promote_input
        }),
        Err(UpdateError::NoHealthyTrial)
    );

    const PLAN_ITERS: usize = 10_000;
    const ELF_ITERS: usize = 2_000;

    let t0 = Instant::now();
    let (sel_allocs, sel_bytes) = measure_allocs(|| {
        for _ in 0..PLAN_ITERS {
            let slot = std::hint::black_box(plan_boot_selection(std::hint::black_box(&boot_input)));
            assert!(matches!(
                slot,
                PlannedBootSlot::TrialCandidate { generation: 6, .. }
            ));
        }
    });
    let sel_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let (prom_allocs, prom_bytes) = measure_allocs(|| {
        for _ in 0..PLAN_ITERS {
            let plan = std::hint::black_box(
                plan_promotion_commit(std::hint::black_box(&promote_input)).unwrap(),
            );
            assert_eq!(plan.target_bank, 0);
        }
    });
    let prom_us = t1.elapsed().as_micros();

    let t2 = Instant::now();
    let (elf_allocs, elf_bytes) = measure_allocs(|| {
        for _ in 0..ELF_ITERS {
            let parsed =
                std::hint::black_box(validate_kernel_elf(std::hint::black_box(&elf)).unwrap());
            assert_eq!(parsed.load_segments, 1);
        }
    });
    let elf_us = t2.elapsed().as_micros();

    assert_eq!(sel_allocs, 0, "plan_boot_selection allocated {sel_bytes}B");
    assert_eq!(sel_bytes, 0);
    assert_eq!(
        prom_allocs, 0,
        "plan_promotion_commit allocated {prom_bytes}B"
    );
    assert_eq!(prom_bytes, 0);
    assert_eq!(elf_allocs, 0, "validate_kernel_elf allocated {elf_bytes}B");
    assert_eq!(elf_bytes, 0);

    println!(
        "BENCH plan_boot_selection: {PLAN_ITERS} calls in {sel_us} us ({:.2} us/op, allocs={sel_allocs}, bytes={sel_bytes})",
        sel_us as f64 / PLAN_ITERS as f64
    );
    println!(
        "BENCH plan_promotion_commit: {PLAN_ITERS} calls in {prom_us} us ({:.2} us/op, allocs={prom_allocs}, bytes={prom_bytes})",
        prom_us as f64 / PLAN_ITERS as f64
    );
    println!(
        "BENCH validate_kernel_elf(256KiB): {ELF_ITERS} calls in {elf_us} us ({:.2} us/op, allocs={elf_allocs}, bytes={elf_bytes})",
        elf_us as f64 / ELF_ITERS as f64
    );
}
