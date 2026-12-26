use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::print_spool_policy::{
    DispatchOutcome, JobState, MAX_COPIES_PER_JOB, MAX_SPOOL_JOBS, MAX_TITLE_BYTES,
    PRINT_POLICY_MAGIC, PrintEnvironment, PrintError, PrintJobRequest, PrintPayloadFormat,
    PrintSpoolPolicyConfig, PrintSpooler, PrintSubmitter, PrintTarget, PrintTargetKind,
    run_selftest, sanitize_title_into, validate_payload_header,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

// Counts heap allocations only on the hot-path measurement thread inside the measured loop.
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

fn setup_spooler() -> PrintSpooler {
    let mut spooler =
        PrintSpooler::new(PrintSpoolPolicyConfig::default()).expect("default spooler");
    spooler
        .register_target(
            PrintSubmitter::HostSystem,
            PrintTarget::new(2, PrintTargetKind::LocalUsbPrinter, "DeskJet USB", true)
                .expect("usb target"),
        )
        .expect("register usb");
    spooler
        .register_target(
            PrintSubmitter::HostSystem,
            PrintTarget::new(3, PrintTargetKind::LanIppPrinter, "LAN IPP Office", true)
                .expect("lan target"),
        )
        .expect("register lan");
    spooler
}

#[test]
fn targets_airgap_offline_pdf_usb_and_lan_block() {
    let mut spooler = setup_spooler();
    let normal = PrintEnvironment::default();
    let airgap = PrintEnvironment {
        airgap_enabled: true,
        lock_screen_active: false,
    };

    // Container / app cannot register or toggle printer targets.
    let fake_target =
        PrintTarget::new(9, PrintTargetKind::LanIppPrinter, "Evil IPP", true).expect("target");
    assert_eq!(
        spooler.register_target(PrintSubmitter::Container(1), fake_target),
        Err(PrintError::UnauthorizedCaller)
    );
    assert_eq!(
        spooler.set_target_online(PrintSubmitter::NativeApp(2), 2, false),
        Err(PrintError::UnauthorizedCaller)
    );
    assert_eq!(
        PrintTarget::new(0, PrintTargetKind::LocalUsbPrinter, "zero", true),
        Err(PrintError::InvalidTargetId)
    );
    assert_eq!(
        spooler.register_target(
            PrintSubmitter::HostSystem,
            PrintTarget::new(2, PrintTargetKind::LocalUsbPrinter, "dup", true).unwrap()
        ),
        Err(PrintError::DuplicateTargetId)
    );

    // Airgap blocks LAN IPP printer immediately while keeping PDF export and USB functional.
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(42),
                target_id: 3,
                format: PrintPayloadFormat::Pdf,
                title: "report.pdf",
                pages: 5,
                copies: 1,
                payload_bytes: 8192,
                payload_head: b"%PDF-1.7\n",
            },
            airgap,
        ),
        Err(PrintError::AirgapBlocksNetworkPrinter)
    );

    let pdf = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(42),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "offline_save.pdf",
                pages: 5,
                copies: 1,
                payload_bytes: 8192,
                payload_head: b"%PDF-1.7\n",
            },
            airgap,
        )
        .expect("offline PDF succeeds during airgap");
    assert_eq!(pdf.state, JobState::Queued);

    let usb = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(42),
                target_id: 2,
                format: PrintPayloadFormat::PwgRaster,
                title: "usb_ticket.pwg",
                pages: 1,
                copies: 1,
                payload_bytes: 4096,
                payload_head: b"RaS2\x00\x00",
            },
            airgap,
        )
        .expect("offline USB queues pending confirmation during airgap");
    assert_eq!(usb.state, JobState::AwaitingOwnerConfirm);

    // If a LAN job was queued before airgap turned on, confirmation & dispatch still block on airgap.
    let lan_pre_airgap = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::HostSystem,
                target_id: 3,
                format: PrintPayloadFormat::Pdf,
                title: "queued_before_airgap.pdf",
                pages: 2,
                copies: 1,
                payload_bytes: 2048,
                payload_head: b"%PDF-2.0\n",
            },
            normal,
        )
        .expect("host queued before airgap");
    assert_eq!(lan_pre_airgap.state, JobState::Queued);
    assert_eq!(
        spooler.dispatch_next(PrintSubmitter::HostSystem, airgap),
        Ok(DispatchOutcome::Dispatched {
            job_id: pdf.job_id,
            target_id: 1,
            target_kind: PrintTargetKind::VirtualPdfExport,
        })
    );
    assert_eq!(
        spooler.dispatch_next(PrintSubmitter::HostSystem, airgap),
        Ok(DispatchOutcome::PausedAirgapNetwork)
    );
}

#[test]
fn container_physical_confirm_isolation_and_lock_screen_redaction() {
    let mut spooler = setup_spooler();
    let normal = PrintEnvironment::default();
    let locked = PrintEnvironment {
        airgap_enabled: false,
        lock_screen_active: true,
    };

    let c1_usb = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(101),
                target_id: 2,
                format: PrintPayloadFormat::Pdf,
                title: "TaxReturnSecret2026.pdf",
                pages: 8,
                copies: 1,
                payload_bytes: 32_768,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        )
        .expect("container usb awaits confirm");
    assert_eq!(c1_usb.state, JobState::AwaitingOwnerConfirm);

    // Must NOT dispatch physical job prior to owner confirmation.
    assert_eq!(
        spooler.dispatch_next(PrintSubmitter::HostSystem, normal),
        Ok(DispatchOutcome::NothingQueued)
    );

    // Submitting container and other containers/apps cannot self-confirm or access foreign jobs.
    assert_eq!(
        spooler.confirm_job(PrintSubmitter::Container(101), c1_usb.job_id, normal),
        Err(PrintError::UnauthorizedCaller)
    );
    assert_eq!(
        spooler.confirm_job(PrintSubmitter::NativeApp(7), c1_usb.job_id, normal),
        Err(PrintError::UnauthorizedCaller)
    );
    assert_eq!(
        spooler.inspect_job(PrintSubmitter::Container(202), c1_usb.job_id, normal),
        Err(PrintError::ForeignJobAccessDenied)
    );
    assert_eq!(
        spooler.inspect_job(PrintSubmitter::NativeApp(7), c1_usb.job_id, normal),
        Err(PrintError::ForeignJobAccessDenied)
    );
    assert_eq!(
        spooler.cancel_job(PrintSubmitter::Container(202), c1_usb.job_id),
        Err(PrintError::ForeignJobAccessDenied)
    );

    // HostSystem confirms physical job -> becomes Queued.
    let confirmed = spooler
        .confirm_job(PrintSubmitter::HostSystem, c1_usb.job_id, normal)
        .expect("host confirms");
    assert_eq!(confirmed.state, JobState::Queued);

    // While LockScreen active: title is redacted even for HostSystem/owner, and physical dispatch pauses.
    let locked_view = spooler
        .inspect_job(PrintSubmitter::Container(101), c1_usb.job_id, locked)
        .expect("owner inspects while locked");
    assert!(locked_view.title_redacted);
    assert_eq!(locked_view.title.as_str(), "redacted");
    assert!(!locked_view.title.as_str().contains("TaxReturnSecret"));

    assert_eq!(
        spooler.dispatch_next(PrintSubmitter::HostSystem, locked),
        Ok(DispatchOutcome::PausedLockScreen)
    );

    // Unlocking restores real title and resumes physical dispatch.
    let unlocked_view = spooler
        .inspect_job(PrintSubmitter::HostSystem, c1_usb.job_id, normal)
        .expect("host inspects unlocked");
    assert!(!unlocked_view.title_redacted);
    assert_eq!(unlocked_view.title.as_str(), "TaxReturnSecret2026.pdf");

    assert_eq!(
        spooler.dispatch_next(PrintSubmitter::HostSystem, normal),
        Ok(DispatchOutcome::Dispatched {
            job_id: c1_usb.job_id,
            target_id: 2,
            target_kind: PrintTargetKind::LocalUsbPrinter,
        })
    );
    assert!(
        spooler
            .finish_job(PrintSubmitter::HostSystem, c1_usb.job_id, true)
            .is_ok()
    );
}

#[test]
fn print_bomb_quotas_payload_guards_and_title_sanitization() {
    let mut spooler = setup_spooler();
    let normal = PrintEnvironment::default();

    // Quota limits: pages, copies (1..=99), payload bytes, queue cap per submitter.
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(1),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "zero.pdf",
                pages: 0,
                copies: 1,
                payload_bytes: 1024,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        ),
        Err(PrintError::InvalidPageCount)
    );
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(1),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "bomb.pdf",
                pages: 201,
                copies: 1,
                payload_bytes: 1024,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        ),
        Err(PrintError::PageQuotaExceeded)
    );
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(1),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "copies.pdf",
                pages: 1,
                copies: MAX_COPIES_PER_JOB + 1,
                payload_bytes: 1024,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        ),
        Err(PrintError::InvalidCopyCount)
    );
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(1),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "huge.pdf",
                pages: 1,
                copies: 1,
                payload_bytes: spooler.policy().max_payload_bytes() + 1,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        ),
        Err(PrintError::PayloadQuotaExceeded)
    );

    // Disguised executables and malformed headers rejected fail-closed.
    for (fmt, head) in [
        (PrintPayloadFormat::Pdf, b"\x7fELF\x02\x01\x01".as_slice()),
        (PrintPayloadFormat::Pdf, b"MZ\x90\x00\x03\x00".as_slice()),
        (PrintPayloadFormat::Pdf, b"#!/bin/sh\necho hi".as_slice()),
        (PrintPayloadFormat::PwgRaster, b"%PDF-1.7\n".as_slice()),
        (
            PrintPayloadFormat::PlainTextUtf8,
            b"hello\x00world".as_slice(),
        ),
        (
            PrintPayloadFormat::PlainTextUtf8,
            b"bad\x1b[31mansi".as_slice(),
        ),
        (PrintPayloadFormat::PlainTextUtf8, &[0xffu8, 0xfe, 0x41]),
    ] {
        assert_eq!(
            validate_payload_header(fmt, head.len() as u64, head),
            Err(PrintError::InvalidPayloadFormat)
        );
    }
    assert!(
        validate_payload_header(PrintPayloadFormat::PlainTextUtf8, 12, b"line1\nline2\t").is_ok()
    );

    // Queue cap per submitter: 8 allowed, 9th fails fail-closed; cancelling frees capacity.
    let mut ids = Vec::new();
    for i in 0..8u64 {
        let j = spooler
            .submit_job(
                &PrintJobRequest {
                    submitter: PrintSubmitter::Container(77),
                    target_id: 1,
                    format: PrintPayloadFormat::PlainTextUtf8,
                    title: "notes.txt",
                    pages: 1,
                    copies: 1,
                    payload_bytes: 128,
                    payload_head: b"hello print portal\n",
                },
                normal,
            )
            .unwrap_or_else(|e| panic!("job {i} failed: {e}"));
        ids.push(j.job_id);
    }
    assert_eq!(
        spooler.submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(77),
                target_id: 1,
                format: PrintPayloadFormat::PlainTextUtf8,
                title: "overflow.txt",
                pages: 1,
                copies: 1,
                payload_bytes: 128,
                payload_head: b"hello overflow\n",
            },
            normal,
        ),
        Err(PrintError::SubmitterQueueFull)
    );
    assert!(
        spooler
            .cancel_job(PrintSubmitter::Container(77), ids[0])
            .is_ok()
    );
    assert!(
        spooler
            .submit_job(
                &PrintJobRequest {
                    submitter: PrintSubmitter::Container(77),
                    target_id: 1,
                    format: PrintPayloadFormat::PlainTextUtf8,
                    title: "recovered.txt",
                    pages: 1,
                    copies: 1,
                    payload_bytes: 128,
                    payload_head: b"after cancel\n",
                },
                normal,
            )
            .is_ok()
    );

    // Title sanitization strips path traversal, bidi overrides, and control chars.
    let nasty = sanitize_title_into::<MAX_TITLE_BYTES>(
        "../../..\\Windows\\secret\u{202E}fdp.exe\x1b[31m\x00\u{2066}",
    );
    let clean = nasty.as_str();
    assert!(!clean.contains(".."));
    assert!(!clean.contains('/'));
    assert!(!clean.contains('\\'));
    assert!(!clean.contains('\u{202E}'));
    assert!(!clean.contains('\u{2066}'));
    assert!(!clean.chars().any(char::is_control));

    let empty_fallback = sanitize_title_into::<MAX_TITLE_BYTES>("../..\x00\u{202E}");
    assert_eq!(empty_fallback.as_str(), "untitled");
}

#[test]
fn adversarial_1200_probes_and_zero_leak_spool_churn() {
    let mut spooler = setup_spooler();
    let normal = PrintEnvironment::default();
    let airgap = PrintEnvironment {
        airgap_enabled: true,
        lock_screen_active: false,
    };

    // Seed one confirmed job owned by Container(900) for cross-container probes.
    let victim_job = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(900),
                target_id: 2,
                format: PrintPayloadFormat::Pdf,
                title: "victim.pdf",
                pages: 2,
                copies: 1,
                payload_bytes: 1024,
                payload_head: b"%PDF-1.7\n",
            },
            normal,
        )
        .expect("victim job");

    let mut denied = 0usize;
    for i in 0..1500usize {
        let attacker = PrintSubmitter::Container((i as u32) + 1);
        match i % 6 {
            0 => {
                // Page print-bomb probe.
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: attacker,
                            target_id: 2,
                            format: PrintPayloadFormat::Pdf,
                            title: "bomb.pdf",
                            pages: 500 + (i as u32),
                            copies: 1,
                            payload_bytes: 2048,
                            payload_head: b"%PDF-1.7\n",
                        },
                        normal,
                    ),
                    Err(PrintError::PageQuotaExceeded)
                );
                denied += 1;
            }
            1 => {
                // Copy print-bomb probe.
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: attacker,
                            target_id: 3,
                            format: PrintPayloadFormat::Pdf,
                            title: "copy_bomb.pdf",
                            pages: 5,
                            copies: 100 + (i % 50) as u16,
                            payload_bytes: 2048,
                            payload_head: b"%PDF-1.7\n",
                        },
                        normal,
                    ),
                    Err(PrintError::InvalidCopyCount)
                );
                denied += 1;
            }
            2 => {
                // Spoofed executable disguised as PDF/raster/text.
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: attacker,
                            target_id: 1,
                            format: PrintPayloadFormat::Pdf,
                            title: "payload.pdf",
                            pages: 1,
                            copies: 1,
                            payload_bytes: 4096,
                            payload_head: if i % 2 == 0 {
                                b"\x7fELF\x02\x01"
                            } else {
                                b"MZ\x90\x00\x03\x00"
                            },
                        },
                        normal,
                    ),
                    Err(PrintError::InvalidPayloadFormat)
                );
                denied += 1;
            }
            3 => {
                // Airgap LAN IPP bypass probe.
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: attacker,
                            target_id: 3,
                            format: PrintPayloadFormat::Pdf,
                            title: "lan.pdf",
                            pages: 1,
                            copies: 1,
                            payload_bytes: 1024,
                            payload_head: b"%PDF-1.7\n",
                        },
                        airgap,
                    ),
                    Err(PrintError::AirgapBlocksNetworkPrinter)
                );
                denied += 1;
            }
            4 => {
                // Cross-container inspect / cancel / self-confirm probe.
                assert_eq!(
                    spooler.inspect_job(attacker, victim_job.job_id, normal),
                    Err(PrintError::ForeignJobAccessDenied)
                );
                assert_eq!(
                    spooler.cancel_job(attacker, victim_job.job_id),
                    Err(PrintError::ForeignJobAccessDenied)
                );
                assert_eq!(
                    spooler.confirm_job(PrintSubmitter::Container(900), victim_job.job_id, normal),
                    Err(PrintError::UnauthorizedCaller)
                );
                denied += 1;
            }
            _ => {
                // Container target-spoof / dispatch hijack probe.
                let spoof =
                    PrintTarget::new(50 + i as u32, PrintTargetKind::LanIppPrinter, "spoof", true)
                        .unwrap();
                assert_eq!(
                    spooler.register_target(attacker, spoof),
                    Err(PrintError::UnauthorizedCaller)
                );
                assert_eq!(
                    spooler.dispatch_next(attacker, normal),
                    Err(PrintError::UnauthorizedCaller)
                );
                denied += 1;
            }
        }
    }
    assert_eq!(denied, 1500);
    assert!(
        spooler
            .cancel_job(PrintSubmitter::HostSystem, victim_job.job_id)
            .is_ok()
    );
    assert_eq!(spooler.active_job_count(), 0);

    // 250 churn cycles across a 64-slot fixed ring must leave zero leaked active slots.
    for cycle in 0..250u64 {
        let view = spooler
            .submit_job(
                &PrintJobRequest {
                    submitter: PrintSubmitter::Container(((cycle % 10) + 1) as u32),
                    target_id: if cycle % 2 == 0 { 1 } else { 2 },
                    format: PrintPayloadFormat::Pdf,
                    title: "churn.pdf",
                    pages: 3,
                    copies: 1,
                    payload_bytes: 2048,
                    payload_head: b"%PDF-1.7\n",
                },
                normal,
            )
            .expect("churn submit reuses completed ring slots cleanly");
        if view.state == JobState::AwaitingOwnerConfirm {
            spooler
                .confirm_job(PrintSubmitter::HostSystem, view.job_id, normal)
                .expect("confirm churn");
        }
        assert!(matches!(
            spooler.dispatch_next(PrintSubmitter::HostSystem, normal),
            Ok(DispatchOutcome::Dispatched { .. })
        ));
        spooler
            .finish_job(PrintSubmitter::HostSystem, view.job_id, cycle % 5 != 0)
            .expect("finish churn");
    }
    assert_eq!(spooler.active_job_count(), 0);
    let (submitted, completed, cancelled, failed) = spooler.metrics();
    assert_eq!(submitted, 251);
    assert_eq!(completed + cancelled + failed, 251);
    assert!(usize::try_from(submitted).unwrap() > MAX_SPOOL_JOBS);
}

#[test]
fn zero_heap_allocations_over_1000_steady_state_evaluations() {
    let mut spooler = setup_spooler();
    let normal = PrintEnvironment::default();
    let locked = PrintEnvironment {
        airgap_enabled: false,
        lock_screen_active: true,
    };

    COUNT_HOT_ALLOCS.with(|c| c.set(false));
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);

    COUNT_HOT_ALLOCS.with(|c| c.set(true));
    for i in 0..1000u64 {
        let view = spooler
            .submit_job(
                &PrintJobRequest {
                    submitter: PrintSubmitter::Container(((i % 4) + 1) as u32),
                    target_id: 2,
                    format: PrintPayloadFormat::Pdf,
                    title: "../../docs/steady\u{202E}.pdf",
                    pages: 4,
                    copies: 2,
                    payload_bytes: 8192,
                    payload_head: b"%PDF-1.7\n",
                },
                normal,
            )
            .expect("submit succeeds");
        assert_eq!(view.state, JobState::AwaitingOwnerConfirm);
        let locked_view = spooler
            .inspect_job(PrintSubmitter::HostSystem, view.job_id, locked)
            .expect("locked inspect");
        assert!(locked_view.title_redacted);
        spooler
            .confirm_job(PrintSubmitter::HostSystem, view.job_id, normal)
            .expect("confirm");
        assert!(matches!(
            spooler.dispatch_next(PrintSubmitter::HostSystem, normal),
            Ok(DispatchOutcome::Dispatched { .. })
        ));
        spooler
            .finish_job(PrintSubmitter::HostSystem, view.job_id, true)
            .expect("finish");
    }
    COUNT_HOT_ALLOCS.with(|c| c.set(false));

    assert_eq!(HOT_ALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_REALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_ALLOC_BYTES.load(Ordering::SeqCst), 0);
}

#[test]
fn crnprn01_codec_roundtrip_tamper_and_selftest() {
    let default_cfg = PrintSpoolPolicyConfig::default();
    let encoded_def = default_cfg.encode().expect("default encodes");
    assert_eq!(&encoded_def[..8], PRINT_POLICY_MAGIC);
    assert_eq!(
        PrintSpoolPolicyConfig::decode(&encoded_def),
        Ok(default_cfg)
    );

    let custom = PrintSpoolPolicyConfig {
        generation: 19,
        default_target_id: 2,
        require_confirm_for_physical_print: true,
        block_lan_on_airgap: true,
        redact_titles_on_lock: false,
        max_pages_per_job: 750,
        max_payload_kib: 131_072,
        max_jobs_per_submitter: 12,
        max_copies: 30,
    };
    let encoded = custom.encode().expect("custom encodes");
    assert_eq!(PrintSpoolPolicyConfig::decode(&encoded), Ok(custom));

    for offset in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[offset] ^= 0x01;
        let (fallback, err) = PrintSpoolPolicyConfig::decode_or_default(&flipped);
        assert_eq!(err, Some(PrintError::CorruptCrc));
        assert_eq!(fallback, default_cfg);
    }

    assert_eq!(
        PrintSpoolPolicyConfig::decode(&encoded[..encoded.len() - 1]),
        Err(PrintError::Truncated)
    );
    let mut with_extra = encoded.clone();
    with_extra.push(0x42);
    assert_eq!(
        PrintSpoolPolicyConfig::decode(&with_extra),
        Err(PrintError::CorruptCrc)
    );

    assert!(
        PrintSpoolPolicyConfig {
            default_target_id: 0,
            ..default_cfg
        }
        .encode()
        .is_err()
    );
    assert!(
        PrintSpoolPolicyConfig {
            max_copies: 100,
            ..default_cfg
        }
        .encode()
        .is_err()
    );
    assert!(
        PrintSpoolPolicyConfig {
            max_pages_per_job: 0,
            ..default_cfg
        }
        .encode()
        .is_err()
    );

    let report = run_selftest();
    assert!(report.passed, "{}", report.detail);
    let json = report.to_json();
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"passed\":true"));
}
