use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureStore, CaptureTarget, ESP_CAPTURE_HEADROOM_BYTES, SavedCaptureNote,
    WritableVolumeInfo, choose_capture_target, choose_capture_target_into, classify_capture_file,
    make_unique_short_name,
};
use cranos_runtime::gpu_service::{BlobCacheMode, BlobMapping, ClientGrant};
use cranos_runtime::home_volume::{
    HomeVolumeCandidate, HomeVolumePlan, plan_home_volumes, plan_home_volumes_into,
    plan_ui_home_volumes, plan_ui_home_volumes_into, volume_of_home_dir, volume_of_home_dir_str,
};
use cranos_runtime::npt_plan::{NptDiff, NptPlan, PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::{BarMapping, PciAddress};
use cranos_runtime::resource_quota::{
    HostCapacity, OomEviction, ResourceArbiter, WorkloadClass, WorkloadId, WorkloadSpec,
};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::time_zone::{
    ClockStyle, DateTime, Zone, file_date, offset_text, write_file_date, write_offset_text,
};
use cranos_runtime::windows_disk::WindowsDisk;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn build_test_arbiter(ram_mib: u64, cores: usize, bg_count: u64) -> ResourceArbiter {
    let cap = HostCapacity::from_hardware(ram_mib, cores);
    let mut arb = ResourceArbiter::new(cap);
    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(WorkloadId(2), "core-svc", WorkloadClass::CoreService, &cap)
            .with_priority(90, true),
    )
    .unwrap();
    for i in 0..bg_count {
        let id = 10 + i;
        let cls = match i % 4 {
            0 if i == 0 => WorkloadClass::FocusedForeground,
            1 => WorkloadClass::LlmModel,
            2 => WorkloadClass::TemporaryGuest,
            _ => WorkloadClass::ActiveBackground,
        };
        let mut spec =
            WorkloadSpec::from_host(WorkloadId(id), &format!("vm-\"quoted\"-{id}"), cls, &cap)
                .with_resident_mib(2_048 + i * 256)
                .with_priority(((i * 17) % 101) as u8, i % 2 == 0);
        if cls == WorkloadClass::LlmModel {
            spec = spec
                .with_ram_bounds(4_096, 4_096, 4_096)
                .with_resident_mib(4_096);
        }
        arb.register(spec).unwrap();
    }
    arb
}

fn sample_home_candidates() -> Vec<HomeVolumeCandidate> {
    vec![
        HomeVolumeCandidate {
            vol: "esp0".into(),
            fs: FsKind::Vfat,
            mib: 512,
            is_esp: true,
            writable_backing: true,
            service_running: true,
            mounted_by_service: true,
            service_rw: true,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: None,
        },
        HomeVolumeCandidate {
            vol: "vol0".into(),
            fs: FsKind::Ext4,
            mib: 512,
            is_esp: false,
            writable_backing: true,
            service_running: true,
            mounted_by_service: true,
            service_rw: true,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: None,
        },
        HomeVolumeCandidate {
            vol: "ntfs0".into(),
            fs: FsKind::Ntfs,
            mib: 300 * 1024,
            is_esp: false,
            writable_backing: true,
            service_running: true,
            mounted_by_service: true,
            service_rw: false,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: Some(WindowsDisk::Asleep),
        },
        HomeVolumeCandidate {
            vol: "btrfs0".into(),
            fs: FsKind::Btrfs,
            mib: 120 * 1024,
            is_esp: false,
            writable_backing: true,
            service_running: true,
            mounted_by_service: true,
            service_rw: true,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: None,
        },
        HomeVolumeCandidate {
            vol: "vol1".into(),
            fs: FsKind::Ext4,
            mib: 60 * 1024,
            is_esp: false,
            writable_backing: true,
            service_running: true,
            mounted_by_service: true,
            service_rw: true,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: None,
        },
    ]
}

fn sample_bars() -> Vec<BarMapping> {
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let audio = PciAddress::new(0, 1, 1).unwrap();
    vec![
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
    ]
}

#[test]
fn resource_quota_in_place_and_write_json_match_exact_parity() {
    let mut arb_a = build_test_arbiter(32_768, 8, 8);
    let mut arb_b = arb_a.clone();
    let mut json_buf = String::with_capacity(4096);

    for step in 0..24u64 {
        let target_id = WorkloadId(10 + (step % 8));
        let resident = 1_024 + ((step * 777) % 12_000);
        let rep_a = arb_a.update_resident(target_id, resident).unwrap();
        let rep_b = arb_b.update_resident_in_place(target_id, resident).unwrap();
        assert_eq!(&rep_a, rep_b, "update_resident mismatch at step {step}");

        if step % 3 == 0 {
            let focus_id = WorkloadId(10 + ((step * 5) % 8));
            let fa = arb_a.set_focus(focus_id).unwrap();
            let fb = arb_b.set_focus_in_place(focus_id).unwrap();
            assert_eq!(&fa, fb, "set_focus mismatch at step {step}");
        }

        arb_b.last_report().write_json_into(&mut json_buf);
        assert_eq!(json_buf, arb_a.last_report().to_json());
    }

    // Trigger Critical OOM containment on both expand paths and compare evicted lists + reports.
    let cap = arb_a.capacity();
    arb_a
        .register(
            WorkloadSpec::from_host(
                WorkloadId(99),
                "runaway",
                WorkloadClass::TemporaryGuest,
                &cap,
            )
            .with_resident_mib(40_000),
        )
        .unwrap();
    arb_b
        .register_in_place(
            WorkloadSpec::from_host(
                WorkloadId(99),
                "runaway",
                WorkloadClass::TemporaryGuest,
                &cap,
            )
            .with_resident_mib(40_000),
        )
        .unwrap();
    let mut ev_b: Vec<OomEviction> = Vec::with_capacity(16);
    let ev_a = arb_a.contain_oom();
    arb_b.contain_oom_into(&mut ev_b);
    assert_eq!(ev_a, ev_b);
    assert!(!ev_a.is_empty());
    assert_eq!(arb_a.last_report(), arb_b.last_report());
}

#[test]
fn capture_storage_classification_targets_notes_and_eviction_parity() {
    let cases = [
        (
            "cranvr-2026-12-26-shot.png",
            false,
            Some(("screenshot", "image/png")),
        ),
        (
            "CRANSHOT-CUTOUT-001.PNG",
            false,
            Some(("cutout", "image/png")),
        ),
        ("my-CutOut-shot.png", false, Some(("cutout", "image/png"))),
        ("clip.MP4", false, Some(("video", "video/mp4"))),
        ("Clip.Mkv", false, None),
        ("Clip.Mkv", true, Some(("video", "video/x-matroska"))),
        ("photo.JpEg", false, Some(("screenshot", "image/jpeg"))),
        ("photo.jpg", false, Some(("screenshot", "image/jpeg"))),
        ("shot.BAK", false, None),
        ("../evil.png", false, None),
        ("sub/shot.png", false, None),
        ("bad\0.png", false, None),
    ];
    for &(name, in_rec, expected) in &cases {
        assert_eq!(classify_capture_file(name, in_rec), expected, "{name}");
    }

    let vols = [
        WritableVolumeInfo {
            mount: "/data0".into(),
            label: "USBSTICK".into(),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 512 << 20,
            total_bytes: 1024 << 20,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: "/data1".into(),
            label: " cranos_data ".into(),
            disk_idx: 2,
            part_num: 1,
            free_bytes: 128 << 20,
            total_bytes: 512 << 20,
            is_esp: false,
        },
    ];
    let mut reusable = CaptureTarget::default();
    let expected =
        choose_capture_target(&vols, Some(512 << 20), "video", "rec.mp4", 4 << 20).unwrap();
    choose_capture_target_into(
        &vols,
        Some(512 << 20),
        "video",
        "rec.mp4",
        4 << 20,
        &mut reusable,
    )
    .unwrap();
    assert_eq!(reusable, expected);

    // No-clobber check on invalid filename or insufficient space.
    assert!(
        choose_capture_target_into(
            &[],
            Some(ESP_CAPTURE_HEADROOM_BYTES),
            "screenshot",
            "too-tight.png",
            4096,
            &mut reusable
        )
        .is_err()
    );
    assert_eq!(reusable, expected, "out target must stay untouched on Err");

    let mut note_buf = String::with_capacity(128);
    for note in [
        SavedCaptureNote {
            name: "a.png".into(),
            bytes: 100,
            persisted_path: Some("/data1/Pictures/Screenshots/a.png".into()),
            persist_error: None,
        },
        SavedCaptureNote {
            name: "b.png".into(),
            bytes: 100,
            persisted_path: None,
            persist_error: Some("no disk".into()),
        },
        SavedCaptureNote {
            name: "c.png".into(),
            bytes: 100,
            persisted_path: None,
            persist_error: None,
        },
    ] {
        note.write_user_note("Saved", &mut note_buf);
        assert_eq!(note_buf, note.user_note("Saved"));
    }

    // Exercise 60 short-name collisions across mixed-length names.
    let mut shorts = Vec::new();
    for i in 1..=60 {
        let name = if i <= 3 {
            format!("s{i}.png")
        } else {
            format!("cranvr-2026-12-26-cutout-{i:03}.png")
        };
        let short = make_unique_short_name(&name, &shorts);
        assert!(!shorts.contains(&short), "collision on {name}");
        assert_eq!(&short[8..11], b"PNG");
        shorts.push(short);
    }

    // Eviction preserves Unsaved and drops oldest Saved caches cleanly.
    let mut store = CaptureStore::with_limits(1024, 512);
    let mut tmp_name = String::with_capacity(64);
    store.alloc_unique_name_into(&mut tmp_name, |seq, dst| {
        use std::fmt::Write as _;
        let _ = write!(dst, "shot-{seq:04}.png");
    });
    let p1 = store
        .stage_capture(tmp_name.clone(), "image/png", "screenshot", vec![1; 512], 1)
        .unwrap();
    store.complete_save(
        &p1.name,
        p1.token,
        CaptureSaveOutcome::Durable("/data1/Pictures/Screenshots/shot-0001.png".into()),
    );
    let p2 = store
        .stage_capture(
            "unsaved.png".into(),
            "image/png",
            "screenshot",
            vec![2; 512],
            2,
        )
        .unwrap();
    store.complete_save(
        &p2.name,
        p2.token,
        CaptureSaveOutcome::Failed("disk full".into()),
    );
    let p3 = store
        .stage_capture(
            "new-saved.png".into(),
            "image/png",
            "screenshot",
            vec![3; 512],
            3,
        )
        .unwrap();
    assert!(store.find_by_name(&p1.name).unwrap().bytes.is_none());
    assert_eq!(
        store
            .find_by_name("unsaved.png")
            .unwrap()
            .bytes
            .as_ref()
            .unwrap()
            .len(),
        512
    );
    assert_eq!(p3.bytes.len(), 512);
}

#[test]
fn home_volume_path_str_and_in_place_plans_match_exact_parity() {
    let overlong = format!("/vol0/{}", "a".repeat(600));
    let paths = [
        "/vol0/cranos/homes/app",
        "vol1:/cranos/homes/notes",
        "  ntfs0:///cranos/homes/win  ",
        "/ntfs/ntfs2/steamwin",
        "/ntfs/other/file",
        "btrfs3:/@home/user",
        "/xfs1/data",
        "/vfat0/dir",
        "/f2fs0/dir",
        "/exfat0/dir",
        "/iso0/dir",
        "/usb12/dir",
        "vol0:",
        "vol0:/",
        "vol0:foo:bar",
        "/vol0//./cranos/./homes",
        "/vol0/../etc/passwd",
        "vol0:/a/../../etc",
        "/vol0/EFI/cranos/WIFI.KEY",
        "/vol0/EFI/cranos/token",
        "/esp/cranos/bad",
        "/esp",
        "esp0:/EFI/boot",
        "/data/user",
        "/ram/scratch",
        "relative/path",
        "",
        "vol0/bad\\path",
        "/vol0/bad\0null",
        "/vol1234/too-many-digits",
        &overlong,
    ];
    for p in paths {
        assert_eq!(
            volume_of_home_dir_str(p),
            volume_of_home_dir(p).as_deref(),
            "volume_of_home_dir mismatch on {p:?}"
        );
    }

    let cands = sample_home_candidates();
    let mut plan_buf = HomeVolumePlan::default();
    let mut str_buf = String::with_capacity(256);

    for &(min_mib, subset_len) in &[(0u64, 5usize), (1024, 3), (0, 2), (0, 0), (0, 5)] {
        let slice = &cands[..subset_len];
        let p_ref = plan_home_volumes(slice, min_mib);
        plan_home_volumes_into(slice, min_mib, &mut plan_buf);
        assert_eq!(
            plan_buf, p_ref,
            "plan_home_volumes mismatch len={subset_len}"
        );

        let ui_ref = plan_ui_home_volumes(slice);
        plan_ui_home_volumes_into(slice, &mut plan_buf);
        assert_eq!(
            plan_buf, ui_ref,
            "plan_ui_home_volumes mismatch len={subset_len}"
        );

        assert_eq!(
            plan_buf.preferred_vol_or_str("none"),
            plan_buf.preferred_vol_or("none")
        );
        assert_eq!(
            plan_buf.explain_home_dir_into("ntfs0:/cranos/homes/x", &mut str_buf),
            plan_buf.explain_home_dir("ntfs0:/cranos/homes/x").is_some()
        );
        if let Some(exp) = plan_buf.explain_home_dir("ntfs0:/cranos/homes/x") {
            assert_eq!(str_buf, exp);
        }
        plan_buf.unavailable_reason_into(&mut str_buf);
        assert_eq!(str_buf, plan_buf.unavailable_reason());
        assert_eq!(
            plan_buf.installer_notice_into(&mut str_buf),
            plan_buf.installer_notice().is_some()
        );
        if let Some(notice) = plan_buf.installer_notice() {
            assert_eq!(str_buf, notice);
        }
    }
}

#[test]
fn time_zone_lookup_files_scripts_and_formatters_match_exact_parity() {
    let zones: Vec<Zone> = Zone::all().collect();
    assert!(zones.len() > 400);
    let mut file_buf = Vec::with_capacity(512);
    let mut block_buf = Vec::with_capacity(512);
    let mut script_buf = String::with_capacity(2048);
    let mut text_buf = String::with_capacity(64);
    let template = "#!/bin/sh\necho ready\n";

    // Every zone in the entire tzdata table must round-trip cleanly across find, guest_block, file, script.
    for z in &zones {
        assert_eq!(Zone::find(z.name()), Some(*z));
        let block = z.guest_block();
        z.write_guest_block(&mut block_buf);
        assert_eq!(block_buf, block, "guest_block mismatch for {}", z.name());
        assert_eq!(Zone::from_guest_block(&block_buf), Some(*z));

        z.write_file(&mut file_buf);
        assert_eq!(file_buf, z.file(), "file mismatch for {}", z.name());

        z.write_city(&mut text_buf);
        assert_eq!(text_buf, z.city(), "city mismatch for {}", z.name());

        z.write_guest_script(template, &mut script_buf);
        assert_eq!(
            script_buf,
            z.guest_script(String::from(template)),
            "guest_script mismatch for {}",
            z.name()
        );
    }

    // Exercise special zones + edge link names + invalid/boundary tokens.
    assert_eq!(Zone::find("UTC"), Some(Zone::UTC));
    assert_eq!(Zone::find("UTC0"), None);
    assert_eq!(Zone::find("CST6CDT,M3.2.0,M11.1.0"), None);
    assert_eq!(Zone::find("America/Indiana"), None);
    assert_eq!(
        Zone::find("America/Indiana/Knox"),
        Zone::from_link("/usr/share/zoneinfo/America/Knox_IN")
    );
    assert_eq!(
        Zone::from_link("/usr/share/zoneinfo/posix/Asia/Calcutta")
            .unwrap()
            .name(),
        "Asia/Kolkata"
    );
    assert_eq!(
        Zone::from_link("/usr/share/zoneinfo/GMT").unwrap(),
        Zone::UTC
    );
    assert_eq!(Zone::from_link("/usr/share/zoneinfo/UTC0"), None);

    // Date, offset, title, clock, and file_date parity on edge timestamps.
    let ny = Zone::find("America/New_York").unwrap();
    let now = 1_798_000_000i64;
    for ts in [
        -86_401,
        -1,
        0,
        1_709_164_800,
        now - 600,
        now - 86_400,
        now + 172_800,
    ] {
        let dt = DateTime::local(ts, ny);
        dt.write_short_date(&mut text_buf);
        assert_eq!(text_buf, dt.short_date());
        dt.write_long_date(&mut text_buf);
        assert_eq!(text_buf, dt.long_date());
        dt.month().write_title(&mut text_buf);
        assert_eq!(text_buf, dt.month().title());
        for style in [ClockStyle::Hours24, ClockStyle::Hours12] {
            style.write_time(&dt, &mut text_buf);
            assert_eq!(text_buf, style.time(&dt));
            write_file_date(ts, now, ny, style, &mut text_buf);
            assert_eq!(text_buf, file_date(ts, now, ny, style));
        }
    }
    for secs in [-43_200, -12_600, -1_800, 0, 3_600, 19_800, 20_700, 50_400] {
        write_offset_text(secs, &mut text_buf);
        assert_eq!(text_buf, offset_text(secs));
    }
}

#[test]
fn npt_plan_in_place_blob_inline_and_sorted_diff_match_exact_parity() {
    let bars = sample_bars();
    let expected = NptPlan::from_bar_mappings(&bars).unwrap();
    let mut plan = NptPlan::default();
    NptPlan::from_bar_mappings_into(&bars, &mut plan).unwrap();
    assert_eq!(plan, expected);

    // Invalid BAR must leave prior valid `plan` intact.
    let mut bad = bars.clone();
    bad[0].size = 512;
    assert!(NptPlan::from_bar_mappings_into(&bad, &mut plan).is_err());
    assert_eq!(plan, expected);

    // Blob inline + into vs allocating spans_for_blob across 1-span and 3-span blobs.
    let mut blob_spans = Vec::with_capacity(3);
    for (guest_gpa, svc_off, size, mode) in [
        (0x2_0000_0000u64, 0u64, 8 << 20, BlobCacheMode::Cached),
        (
            0x2_0000_1000,
            0x1000,
            (8 << 20) + 0x2000,
            BlobCacheMode::WriteCombining,
        ),
        (0x2_0000_1000, 0x2000, 4 << 20, BlobCacheMode::Uncached),
    ] {
        let blob = BlobMapping {
            grant: ClientGrant {
                service_generation: 1,
                client_generation: 1,
            },
            resource_id: 7,
            guest_gpa,
            guest_offset: 0,
            service_offset: svc_off,
            size,
            cache_mode: mode,
        };
        let owned = NptPlan::spans_for_blob(0x4_0000_0000, 32 << 20, &blob).unwrap();
        let (arr, len) = NptPlan::spans_for_blob_inline(0x4_0000_0000, 32 << 20, &blob).unwrap();
        assert_eq!(&arr[..len], owned.as_slice());
        NptPlan::spans_for_blob_into(0x4_0000_0000, 32 << 20, &blob, &mut blob_spans).unwrap();
        assert_eq!(blob_spans, owned);
    }

    // Systematic diff parity across relocated, resized, ROM-toggled, and disjoint transitions.
    let mut prev_bars = bars.clone();
    let mut diff_out = NptDiff::default();
    let mut prev_plan = NptPlan::default();
    let mut next_plan = NptPlan::default();
    for step in 0..32u64 {
        let mut next_bars = bars.clone();
        if step & 1 != 0 {
            next_bars[1].guest_base += PAGE_2M;
        }
        if step & 2 != 0 {
            next_bars[1].prefetchable = false;
        }
        if step & 8 != 0 {
            next_bars[3].guest_base += PAGE_4K;
            next_bars[3].size += PAGE_4K;
        }
        if step & 4 != 0 {
            next_bars.remove(2);
        }
        NptPlan::from_bar_mappings_into(&prev_bars, &mut prev_plan).unwrap();
        NptPlan::from_bar_mappings_into(&next_bars, &mut next_plan).unwrap();

        let ref_diff = NptPlan::diff(&prev_plan, &next_plan);
        NptPlan::diff_into(&prev_plan, &next_plan, &mut diff_out);
        assert_eq!(diff_out, ref_diff, "diff mismatch on step {step}");

        // Compare against naive reference check to prove O(N+M) matches O(N*M) set-diff + coalesce.
        let mut expected_unmaps: Vec<core::ops::Range<u64>> = Vec::new();
        for p in prev_plan.spans() {
            if !next_plan.spans().contains(p) {
                if let Some(last) = expected_unmaps.last_mut()
                    && last.end == p.guest_gpa
                {
                    last.end = p.guest_end();
                } else {
                    expected_unmaps.push(p.guest_gpa..p.guest_end());
                }
            }
        }
        let expected_maps: Vec<_> = next_plan
            .spans()
            .iter()
            .copied()
            .filter(|n| !prev_plan.spans().contains(n))
            .collect();
        assert_eq!(diff_out.unmap_guest_ranges, expected_unmaps);
        assert_eq!(diff_out.map_spans, expected_maps);

        prev_bars = next_bars;
    }
}

#[test]
fn zero_alloc_steady_state_proof_across_all_five_modules() {
    // 1. resource_quota: rebalance_in_place, update_resident_in_place, set_focus_in_place, write_json_into
    let mut arb = build_test_arbiter(32_768, 8, 8);
    let mut json_out = String::with_capacity(4096);
    for _ in 0..8 {
        arb.update_resident_in_place(WorkloadId(11), 3_500).unwrap();
        arb.set_focus_in_place(WorkloadId(12)).unwrap();
        arb.last_report().write_json_into(&mut json_out);
    }
    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..5_000u64 {
            let id = WorkloadId(10 + (i % 8));
            let r = arb
                .update_resident_in_place(id, 2_000 + ((i * 31) % 5_000))
                .unwrap();
            black_box(r.pressure);
            if i % 4 == 0 {
                let f = arb.set_focus_in_place(WorkloadId(10 + (i % 8))).unwrap();
                f.write_json_into(&mut json_out);
                black_box(json_out.len());
            }
            let r2 = arb.rebalance_in_place();
            black_box(r2.total_non_protected_target_mib);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "resource_quota leaked {allocs} allocs ({bytes} B)"
    );

    // 2. capture_storage: classify_capture_file, make_unique_short_name, choose_capture_target_into, write_user_note, eviction planner
    let vols = [
        WritableVolumeInfo {
            mount: "/data0".into(),
            label: "USB".into(),
            disk_idx: 0,
            part_num: 1,
            free_bytes: 256 << 20,
            total_bytes: 512 << 20,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: "/data1".into(),
            label: "CRANOS_DATA".into(),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 256 << 20,
            total_bytes: 512 << 20,
            is_esp: false,
        },
    ];
    let existing = [[
        b'C', b'R', b'A', b'N', b'V', b'R', b'~', b'1', b'P', b'N', b'G',
    ]];
    let mut target = CaptureTarget {
        mount: String::with_capacity(32),
        root_dir: String::with_capacity(32),
        subdir: "",
        full_dir: String::with_capacity(64),
        full_path: String::with_capacity(128),
        min_free_reserve: 0,
        is_esp: false,
    };
    let note = SavedCaptureNote {
        name: "cranvr-2026-12-26-shot.png".into(),
        bytes: 4096,
        persisted_path: Some("/data1/Pictures/Screenshots/cranvr-2026-12-26-shot.png".into()),
        persist_error: None,
    };
    let mut note_out = String::with_capacity(128);
    let mut store = CaptureStore::with_limits(2048, 1024);
    for i in 0..4 {
        let p = store
            .stage_capture(
                format!("seed-{i:03}.png"),
                "image/png",
                "screenshot",
                vec![7; 512],
                i as u64,
            )
            .unwrap();
        store.complete_save(
            &p.name,
            p.token,
            CaptureSaveOutcome::Durable("/data1/Pictures/Screenshots/s.png".into()),
        );
    }
    let mut pre_names: Vec<String> = (0..160).map(|i| format!("c-{i:05}.png")).collect();
    let mut pre_payloads: Vec<Vec<u8>> = (0..160).map(|_| vec![9u8; 512]).collect();
    let mut pre_paths: Vec<String> = (0..160).map(|_| String::from("/data1/s.png")).collect();

    let (_, allocs, bytes) = measure_allocs(|| {
        for _i in 0..5_000 {
            black_box(classify_capture_file("cranshot-cutout-001.PNG", false));
            black_box(make_unique_short_name(
                "cranvr-2026-12-26-shot.png",
                &existing,
            ));
            choose_capture_target_into(
                &vols,
                Some(512 << 20),
                "screenshot",
                "cranvr-2026-12-26-shot.png",
                4096,
                &mut target,
            )
            .unwrap();
            note.write_user_note("Saved", &mut note_out);
            black_box((target.full_path.len(), note_out.len()));
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "capture_storage hot helpers leaked {allocs} allocs ({bytes} B)"
    );

    // Prove CaptureStore active eviction planning + complete_save_into allocates ZERO planner
    // Vecs and ZERO SavedCaptureNote Strings once warmed:
    // per cycle only `file_name.clone()` + `Arc::new(bytes)` + `DocumentWork.pending_saves` = 3 allocs!
    let mut save_note = SavedCaptureNote {
        name: String::with_capacity(64),
        bytes: 0,
        persisted_path: Some(String::with_capacity(64)),
        persist_error: Some(String::with_capacity(64)),
    };
    for _ in 0..32 {
        let name = pre_names.pop().unwrap();
        let payload = pre_payloads.pop().unwrap();
        let p = store
            .stage_capture(name, "image/png", "screenshot", payload, 999)
            .unwrap();
        let path = pre_paths.pop().unwrap();
        store.complete_save_into(
            &p.name,
            p.token,
            CaptureSaveOutcome::Durable(path),
            &mut save_note,
        );
    }
    let mut retries = Vec::with_capacity(8);
    let (_, evict_allocs, _) = measure_allocs(|| {
        for _ in 0..20 {
            let name = pre_names.pop().unwrap();
            let payload = pre_payloads.pop().unwrap();
            let path = pre_paths.pop().unwrap();
            let p = store
                .stage_capture(name, "image/png", "screenshot", payload, 999)
                .unwrap();
            store.complete_save_into(
                &p.name,
                p.token,
                CaptureSaveOutcome::Durable(path),
                &mut save_note,
            );
            store.begin_retries_into(&mut retries);
        }
    });
    // 20 cycles * (file_name.clone() + Arc::new(bytes)) == 40 allocs
    // (0 eviction planner allocs, 0 DocumentWork pending_save allocs, 0 complete_save_into allocs).
    assert_eq!(
        evict_allocs, 40,
        "unexpected extra eviction allocs: {evict_allocs}"
    );

    // 3. home_volume: volume_of_home_dir_str, plan_home_volumes_into, plan_ui_home_volumes_into, explain_home_dir_str/into, installer_notice_into
    let cands = sample_home_candidates();
    let mut hv_plan = HomeVolumePlan::default();
    let mut hv_ui_plan = HomeVolumePlan::default();
    let mut hv_fallback_plan = HomeVolumePlan::default();
    let mut hv_str = String::with_capacity(512);
    plan_home_volumes_into(&cands[2..=2], 0, &mut hv_fallback_plan);
    plan_ui_home_volumes_into(&cands, &mut hv_ui_plan);
    plan_home_volumes_into(&cands, 0, &mut hv_plan);

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..5_000 {
            black_box(volume_of_home_dir_str(if i % 2 == 0 {
                "/vol1/cranos/homes/firefox"
            } else {
                "ntfs0:/cranos/homes/notes"
            }));
            plan_home_volumes_into(&cands, 0, &mut hv_plan);
            plan_ui_home_volumes_into(&cands, &mut hv_ui_plan);
            plan_home_volumes_into(&cands[2..=2], 0, &mut hv_fallback_plan);
            black_box(hv_plan.preferred_vol_or_str("vol0"));
            black_box(hv_plan.explain_home_dir_str("ntfs0:/cranos/homes/notes"));
            hv_plan.explain_home_dir_into("ntfs0:/cranos/homes/notes", &mut hv_str);
            hv_fallback_plan.unavailable_reason_into(&mut hv_str);
            hv_fallback_plan.installer_notice_into(&mut hv_str);
            black_box((hv_plan.ranked.len(), hv_ui_plan.ranked.len(), hv_str.len()));
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "home_volume leaked {allocs} allocs ({bytes} B)"
    );

    // 4. time_zone: find, from_link, all().count(), write_file, write_guest_block, write_guest_script, write_city, write_short_date, write_long_date, write_offset_text, write_title, write_time, write_file_date
    let mut tz_file = Vec::with_capacity(512);
    let mut tz_block = Vec::with_capacity(512);
    let mut tz_script = String::with_capacity(4096);
    let mut tz_str = String::with_capacity(64);
    let havana = Zone::find("America/Havana").unwrap();
    let ny = Zone::find("America/New_York").unwrap();
    let dt = DateTime::local(1_798_000_000, ny);
    let script = "#!/bin/sh\necho ready\n";

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..5_000 {
            let z = if i % 2 == 0 { havana } else { ny };
            black_box(Zone::find("America/Havana"));
            black_box(Zone::from_link("/usr/share/zoneinfo/Asia/Calcutta"));
            black_box(z.offset(1_798_000_000));
            z.write_file(&mut tz_file);
            z.write_guest_block(&mut tz_block);
            z.write_guest_script(script, &mut tz_script);
            z.write_city(&mut tz_str);
            dt.write_short_date(&mut tz_str);
            dt.write_long_date(&mut tz_str);
            write_offset_text(19_800, &mut tz_str);
            dt.month().write_title(&mut tz_str);
            ClockStyle::Hours12.write_time(&dt, &mut tz_str);
            write_file_date(
                1_798_000_000,
                1_798_010_000,
                z,
                ClockStyle::Hours24,
                &mut tz_str,
            );
            if i % 100 == 0 {
                black_box(Zone::all().count());
            }
            black_box((tz_file.len(), tz_block.len(), tz_script.len(), tz_str.len()));
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "time_zone leaked {allocs} allocs ({bytes} B)"
    );

    // 5. npt_plan: from_bar_mappings_into, spans_for_blob_inline, spans_for_blob_into, diff_into
    let bars = sample_bars();
    let mut bars_alt = bars.clone();
    bars_alt[1].guest_base += PAGE_2M;
    let mut npt_a = NptPlan::from_bar_mappings(&bars).unwrap();
    let mut npt_b = NptPlan::from_bar_mappings(&bars_alt).unwrap();
    let mut npt_diff = NptDiff {
        unmap_guest_ranges: Vec::with_capacity(16),
        map_spans: Vec::with_capacity(16),
    };
    let mut blob_spans = Vec::with_capacity(3);
    let blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 1,
        },
        resource_id: 9,
        guest_gpa: 0x2_0000_1000,
        guest_offset: 0,
        service_offset: 0x1000,
        size: (8 << 20) + 0x2000,
        cache_mode: BlobCacheMode::Cached,
    };

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..5_000 {
            if i % 2 == 0 {
                NptPlan::from_bar_mappings_into(&bars, &mut npt_a).unwrap();
            } else {
                NptPlan::from_bar_mappings_into(&bars_alt, &mut npt_b).unwrap();
            }
            let (arr, len) =
                NptPlan::spans_for_blob_inline(0x4_0000_0000, 16 << 20, &blob).unwrap();
            NptPlan::spans_for_blob_into(0x4_0000_0000, 16 << 20, &blob, &mut blob_spans).unwrap();
            NptPlan::diff_into(&npt_a, &npt_b, &mut npt_diff);
            black_box((
                arr[0].guest_gpa,
                len,
                blob_spans.len(),
                npt_diff.map_spans.len(),
            ));
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "npt_plan leaked {allocs} allocs ({bytes} B)"
    );
}

fn paired_abab<FA: FnMut(), FB: FnMut()>(
    label: &str,
    iters: usize,
    mut legacy_a: FA,
    mut zero_alloc_b: FB,
) {
    // Warm up
    for _ in 0..(iters / 20).max(10) {
        legacy_a();
        zero_alloc_b();
    }

    let mut a_ns = 0f64;
    let mut b_ns = 0f64;
    let mut a_allocs = 0usize;
    let mut b_allocs = 0usize;

    for round in 0..2 {
        if round == 0 {
            let ((), al, _) = measure_allocs(|| {
                let t0 = Instant::now();
                for _ in 0..iters {
                    legacy_a();
                }
                a_ns += t0.elapsed().as_secs_f64() * 1e9;
            });
            a_allocs += al;

            let ((), bl, _) = measure_allocs(|| {
                let t0 = Instant::now();
                for _ in 0..iters {
                    zero_alloc_b();
                }
                b_ns += t0.elapsed().as_secs_f64() * 1e9;
            });
            b_allocs += bl;
        } else {
            let ((), bl, _) = measure_allocs(|| {
                let t0 = Instant::now();
                for _ in 0..iters {
                    zero_alloc_b();
                }
                b_ns += t0.elapsed().as_secs_f64() * 1e9;
            });
            b_allocs += bl;

            let ((), al, _) = measure_allocs(|| {
                let t0 = Instant::now();
                for _ in 0..iters {
                    legacy_a();
                }
                a_ns += t0.elapsed().as_secs_f64() * 1e9;
            });
            a_allocs += al;
        }
    }

    let total_iters = (iters * 2) as f64;
    let a_per = a_ns / total_iters;
    let b_per = b_ns / total_iters;
    let speedup = a_per / b_per.max(0.01);
    println!(
        "{label:<40} iters={}  A(legacy)={a_per:>9.2} ns ({a_allocs:<7} allocs)  B(opt)={b_per:>9.2} ns ({b_allocs:<7} allocs)  speedup={speedup:>6.2}x",
        iters * 2
    );
}

#[test]
#[ignore]
fn bench_paired_abab_release() {
    println!("\n=== Paired ABAB --release Hot-Path Benchmark (Stream 160) ===");

    // 1. resource_quota
    let mut arb_a = build_test_arbiter(32_768, 8, 6);
    let mut arb_b = arb_a.clone();
    let mut toggle_a = false;
    let mut toggle_b = false;
    paired_abab(
        "rq::rebalance_in_place(8w)",
        10_000,
        || {
            black_box(arb_a.rebalance().total_non_protected_target_mib);
        },
        || {
            black_box(arb_b.rebalance_in_place().total_non_protected_target_mib);
        },
    );
    paired_abab(
        "rq::update_resident_in_place(8w)",
        10_000,
        || {
            toggle_a = !toggle_a;
            let mib = if toggle_a { 5_000 } else { 4_000 };
            black_box(arb_a.update_resident(WorkloadId(11), mib).unwrap().pressure);
        },
        || {
            toggle_b = !toggle_b;
            let mib = if toggle_b { 5_000 } else { 4_000 };
            black_box(
                arb_b
                    .update_resident_in_place(WorkloadId(11), mib)
                    .unwrap()
                    .pressure,
            );
        },
    );
    let rep = arb_b.last_report().clone();
    let mut json_buf = String::with_capacity(4096);
    paired_abab(
        "rq::RebalanceReport::write_json_into",
        5_000,
        || {
            black_box(rep.to_json().len());
        },
        || {
            rep.write_json_into(&mut json_buf);
            black_box(json_buf.len());
        },
    );

    // 2. capture_storage
    let vols = [
        WritableVolumeInfo {
            mount: "/data0".into(),
            label: "USBSTICK".into(),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 512 << 20,
            total_bytes: 1024 << 20,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: "/data1".into(),
            label: "CRANOS_DATA".into(),
            disk_idx: 2,
            part_num: 1,
            free_bytes: 256 << 20,
            total_bytes: 512 << 20,
            is_esp: false,
        },
    ];
    let mut target = CaptureTarget::default();
    paired_abab(
        "cs::choose_capture_target_into",
        25_000,
        || {
            let t = choose_capture_target(
                &vols,
                Some(512 << 20),
                "screenshot",
                "cranvr-2026-12-26-101501-001.png",
                4 << 20,
            )
            .unwrap();
            black_box(t.full_path.len());
        },
        || {
            choose_capture_target_into(
                &vols,
                Some(512 << 20),
                "screenshot",
                "cranvr-2026-12-26-101501-001.png",
                4 << 20,
                &mut target,
            )
            .unwrap();
            black_box(target.full_path.len());
        },
    );
    let note = SavedCaptureNote {
        name: "cranvr-2026-12-26.png".into(),
        bytes: 4096,
        persisted_path: Some("/data1/Pictures/Screenshots/cranvr-2026-12-26.png".into()),
        persist_error: None,
    };
    let mut note_buf = String::with_capacity(128);
    paired_abab(
        "cs::SavedCaptureNote::write_user_note",
        25_000,
        || {
            black_box(note.user_note("Saved").len());
        },
        || {
            note.write_user_note("Saved", &mut note_buf);
            black_box(note_buf.len());
        },
    );

    // 3. home_volume
    let home_paths = [
        "/vol1/cranos/homes/app",
        "ntfs0:/cranos/homes/notes",
        "/ntfs/ntfs2/steamwin",
        "/esp/cranos/bad",
    ];
    let mut hi_a = 0usize;
    let mut hi_b = 0usize;
    paired_abab(
        "hv::volume_of_home_dir_str",
        25_000,
        || {
            let p = home_paths[hi_a % home_paths.len()];
            hi_a += 1;
            black_box(volume_of_home_dir(black_box(p)));
        },
        || {
            let p = home_paths[hi_b % home_paths.len()];
            hi_b += 1;
            black_box(volume_of_home_dir_str(black_box(p)));
        },
    );
    let cands = sample_home_candidates();
    let mut hv_plan = HomeVolumePlan::default();
    paired_abab(
        "hv::plan_ui_home_volumes_into(5)",
        10_000,
        || {
            black_box(plan_ui_home_volumes(&cands).ranked.len());
        },
        || {
            plan_ui_home_volumes_into(&cands, &mut hv_plan);
            black_box(hv_plan.ranked.len());
        },
    );
    paired_abab(
        "hv::explain_home_dir_str",
        25_000,
        || {
            black_box(hv_plan.explain_home_dir("ntfs0:/cranos/homes/notes"));
        },
        || {
            black_box(hv_plan.explain_home_dir_str("ntfs0:/cranos/homes/notes"));
        },
    );

    // 4. time_zone
    let havana = Zone::find("America/Havana").unwrap();
    let ny = Zone::find("America/New_York").unwrap();
    let mut tz_file = Vec::with_capacity(512);
    let mut tz_script = String::with_capacity(2048);
    let mut tz_text = String::with_capacity(64);
    let script = String::from("#!/bin/sh\necho hi\n");
    paired_abab(
        "tz::Zone::write_file(Havana)",
        5_000,
        || {
            black_box(havana.file().len());
        },
        || {
            havana.write_file(&mut tz_file);
            black_box(tz_file.len());
        },
    );
    paired_abab(
        "tz::Zone::write_guest_script(Havana)",
        10_000,
        || {
            black_box(havana.guest_script(script.clone()).len());
        },
        || {
            havana.write_guest_script(&script, &mut tz_script);
            black_box(tz_script.len());
        },
    );
    paired_abab(
        "tz::write_file_date",
        10_000,
        || {
            black_box(file_date(1_798_000_000, 1_798_010_000, ny, ClockStyle::Hours12).len());
        },
        || {
            write_file_date(
                1_798_000_000,
                1_798_010_000,
                ny,
                ClockStyle::Hours12,
                &mut tz_text,
            );
            black_box(tz_text.len());
        },
    );

    // 5. npt_plan
    let bars = sample_bars();
    let mut bars_next = bars.clone();
    bars_next[1].guest_base = 0x5_0000_0000;
    bars_next[2].guest_base = 0xF410_0000;
    let p_prev = NptPlan::from_bar_mappings(&bars).unwrap();
    let p_next = NptPlan::from_bar_mappings(&bars_next).unwrap();
    let mut plan_buf = NptPlan::default();
    let mut diff_buf = NptDiff {
        unmap_guest_ranges: Vec::with_capacity(8),
        map_spans: Vec::with_capacity(8),
    };
    let blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 2,
        },
        resource_id: 9,
        guest_gpa: 0x2_0000_1000,
        guest_offset: 0,
        service_offset: 0x1000,
        size: (8 << 20) + 0x2000,
        cache_mode: BlobCacheMode::Cached,
    };
    paired_abab(
        "npt::from_bar_mappings_into(4bars)",
        25_000,
        || {
            black_box(NptPlan::from_bar_mappings(&bars).unwrap().spans().len());
        },
        || {
            NptPlan::from_bar_mappings_into(&bars, &mut plan_buf).unwrap();
            black_box(plan_buf.spans().len());
        },
    );
    paired_abab(
        "npt::spans_for_blob_inline(3spans)",
        50_000,
        || {
            black_box(
                NptPlan::spans_for_blob(0x4_0000_0000, 16 << 20, &blob)
                    .unwrap()
                    .len(),
            );
        },
        || {
            let (arr, len) =
                NptPlan::spans_for_blob_inline(0x4_0000_0000, 16 << 20, &blob).unwrap();
            black_box((arr[0].guest_gpa, len));
        },
    );
    paired_abab(
        "npt::diff_into(6spans)",
        50_000,
        || {
            let d = NptPlan::diff(&p_prev, &p_next);
            black_box((d.unmap_guest_ranges.len(), d.map_spans.len()));
        },
        || {
            NptPlan::diff_into(&p_prev, &p_next, &mut diff_buf);
            black_box((diff_buf.unmap_guest_ranges.len(), diff_buf.map_spans.len()));
        },
    );

    // Direct timings of in-place sped-up standalone functions for comparison with unmodified HEAD
    let tz_names = [
        "UTC",
        "America/New_York",
        "Asia/Kolkata",
        "America/Havana",
        "Europe/Paris",
    ];
    let mut zi = 0usize;
    let bench_specs: [(&str, usize, &mut dyn FnMut()); 4] = [
        ("tz::Zone::find", 10_000usize, &mut || {
            let z = tz_names[zi % tz_names.len()];
            zi += 1;
            black_box(Zone::find(black_box(z)));
        }),
        ("tz::Zone::from_link", 5_000usize, &mut || {
            black_box(Zone::from_link(black_box(
                "/usr/share/zoneinfo/Asia/Calcutta",
            )));
        }),
        ("tz::Zone::all().count()", 500usize, &mut || {
            black_box(Zone::all().count());
        }),
        ("cs::classify_capture_file", 100_000usize, &mut || {
            black_box(classify_capture_file(
                black_box("cranshot-cutout-001.PNG"),
                false,
            ));
        }),
    ];
    for (name, iters, f) in bench_specs {
        for _ in 0..50 {
            f();
        }
        let ((), allocs, _) = measure_allocs(|| {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / (iters as f64);
            print!("{name:<40} iters={iters:<7} opt={ns:>9.2} ns/op");
        });
        println!("  allocs={allocs}");
    }
}
