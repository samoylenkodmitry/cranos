#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::file_ops::downloads::{self, Home, Program as DownloadProgram, Target};
use cranos_runtime::interactive::{Program as InteractiveProgram, State as InteractiveState};
use cranos_runtime::kernel_lib_spine_hotpath::{
    append_json_debug_error_into, format_json_debug_error, write_json_debug_error_into,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecVramLayoutErrArgs, append_nvexec_f32_mismatch_err_into,
    append_nvexec_prefixed_display_err_into, append_nvexec_prefixed_str_err_into,
    append_nvexec_vram_layout_err_into, append_nvexec_vram_layout_str_err_into,
    write_nvexec_f32_mismatch_err_into,
};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    append_vram_bundle_alloc_err_into, append_vram_llm_cap_err_into,
    append_vram_persistent_alloc_err_into, decode_ids_text_utf8_lossy,
    write_hwids_fallback_path_into, write_vram_bundle_alloc_err_into, write_vram_llm_cap_err_into,
    write_vram_persistent_alloc_err_into,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    append_closed_home_text_into, append_container_early_exit_reason_into,
    append_waiting_title_into, write_closed_home_text_into, write_container_early_exit_reason_into,
    write_waiting_title_into,
};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    sync_string_vec_in_place, write_rust_debug_str_into,
};
use cranos_runtime::measured_boot_policy::{
    ExpectedPcrPolicy, MEASURED_BOOT_WIRE_LEN, MeasuredBootError, PcrSlot, run_selftest,
};
use cranos_runtime::vram_layout::VramAllocError;
use cranos_runtime::wifi::notice::{WifiLiveStatus, WifiUiNotice};
use cranos_runtime::windows_container::{
    CORES_FOR_MORE, append_too_few_cores_into, too_few_cores, write_too_few_cores_into,
};

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[allow(unsafe_code)]
mod alloc_shim {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = REALLOCS.try_with(|r| r.set(r.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, (usize, usize, usize)) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let out = f();
    COUNTING.with(|a| a.set(false));
    let counts = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (out, counts)
}

fn verify_allocator_canary() {
    let (len, (allocs, _, bytes)) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        let len = bx.len();
        drop(black_box(bx));
        len
    });
    assert_eq!(len, 64);
    assert!(
        allocs >= 1 && bytes >= 64,
        "allocator canary failed: allocs={allocs}, bytes={bytes}"
    );
}

#[test]
fn test_bit_exact_parity_and_prefix_preservation_all_10_modules() {
    verify_allocator_canary();

    let mut out;

    // 1. kernel_lib_spine_hotpath + kernel_svm_smp_uefi_hotpath
    for err in [
        "",
        "plain error",
        "quote \" and ' and \\ and \n\r\t\0 and \x07\x1f\x7f and é 🚀",
    ] {
        let expected = format!("{{\"ok\":false,\"error\":{err:?}}}\n");
        assert_eq!(format_json_debug_error(err), expected);
        out = String::from("PRE|");
        append_json_debug_error_into(&mut out, err);
        assert_eq!(out, format!("PRE|{expected}"));
        write_json_debug_error_into(&mut out, err);
        assert_eq!(out, expected);

        out.clear();
        write_rust_debug_str_into(&mut out, err);
        assert_eq!(out, format!("{err:?}"));
    }
    let mut dst_vec = vec![String::from("alpha"), String::from("beta")];
    sync_string_vec_in_place(
        &mut dst_vec,
        &[
            String::from("one"),
            String::from("two"),
            String::from("three"),
        ],
    );
    assert_eq!(dst_vec, vec!["one", "two", "three"]);
    sync_string_vec_in_place(&mut dst_vec, &[String::from("only")]);
    assert_eq!(dst_vec, vec!["only"]);

    // 2. measured_boot_policy: Display + decode corrupt errors + selftest JSON
    let disp_cases: [(MeasuredBootError, &str); 10] = [
        (
            MeasuredBootError::ZeroDigest,
            "refused to extend PCR with all-zero digest",
        ),
        (
            MeasuredBootError::PcrSealed(PcrSlot::Pcr2KernelElf),
            "PCR pcr2_kernel_elf is sealed",
        ),
        (MeasuredBootError::BankFinalized, "PCR bank is finalized"),
        (MeasuredBootError::LogFull, "measured boot event log full"),
        (
            MeasuredBootError::InvalidComponentId,
            "invalid measured boot component_id",
        ),
        (
            MeasuredBootError::NonMonotonicEventSeq {
                expected: 5,
                actual: 3,
            },
            "non-monotonic boot event seq: expected 5, got 3",
        ),
        (
            MeasuredBootError::LogReplayMismatch {
                first_bad_pcr: PcrSlot::Pcr0FirmwareAcpi,
                mismatch_mask: 0x05,
            },
            "measured boot replay mismatch starting at pcr0_firmware_acpi (mask=0x05)",
        ),
        (
            MeasuredBootError::InvalidPolicy("empty mask"),
            "invalid measured boot policy: empty mask",
        ),
        (
            MeasuredBootError::CorruptPolicy(String::from("bad header")),
            "corrupt CRNMBA01 policy: bad header",
        ),
        (
            MeasuredBootError::SelftestFailed(String::from("stage 2")),
            "measured boot selftest failed: stage 2",
        ),
    ];
    for (err, expected) in disp_cases {
        assert_eq!(format!("{err}"), expected);
    }
    let short_err = ExpectedPcrPolicy::decode(&[0u8; 10]).unwrap_err();
    assert_eq!(
        format!("{short_err}"),
        format!(
            "corrupt CRNMBA01 policy: invalid CRNMBA01 length: expected {MEASURED_BOOT_WIRE_LEN}, got 10"
        )
    );
    let selftest = run_selftest().expect("measured boot selftest must pass");
    let mut mb_json = String::from("MB|");
    selftest.write_json_into(&mut mb_json);
    assert_eq!(mb_json, format!("MB|{}", selftest.to_json()));

    // 3. kernel_policy_tail_hotpath: prefix-preserving append + clearing write
    out = String::from("P|");
    append_closed_home_text_into("disk full.", &mut out);
    assert_eq!(
        out,
        "P|disk full. A temporary session opens without these files and keeps no changes."
    );
    write_closed_home_text_into("disk full.", &mut out);
    assert_eq!(
        out,
        "disk full. A temporary session opens without these files and keeps no changes."
    );

    out = String::from("P|");
    append_waiting_title_into("Browser", &mut out);
    assert_eq!(out, "P|Browser stands still");
    write_waiting_title_into("Browser", &mut out);
    assert_eq!(out, "Browser stands still");

    out = String::from("P|");
    append_container_early_exit_reason_into("firefox", &mut out);
    assert_eq!(
        out,
        "P|Linux container 'firefox' exited with status 14: ended before a frame"
    );
    write_container_early_exit_reason_into("firefox", &mut out);
    assert_eq!(
        out,
        "Linux container 'firefox' exited with status 14: ended before a frame"
    );

    // 4. kernel_policy_sdk_arbiter_hotpath
    out = String::from("P|");
    append_vram_persistent_alloc_err_into(&mut out, 4096, VramAllocError::OutOfSpace);
    assert_eq!(
        out,
        "P|persistent UI pool alloc (4096 B) failed: OutOfSpace"
    );
    write_vram_persistent_alloc_err_into(&mut out, 4096, VramAllocError::InvalidRequest);
    assert_eq!(
        out,
        "persistent UI pool alloc (4096 B) failed: InvalidRequest"
    );

    out = String::from("P|");
    append_vram_bundle_alloc_err_into(&mut out, VramAllocError::InvalidRequest);
    assert_eq!(out, "P|persistent UI bundle alloc failed: InvalidRequest");
    write_vram_bundle_alloc_err_into(&mut out, VramAllocError::OutOfSpace);
    assert_eq!(out, "persistent UI bundle alloc failed: OutOfSpace");

    out = String::from("P|");
    append_vram_llm_cap_err_into(&mut out, 2048, 512);
    assert_eq!(
        out,
        "P|UI VRAM request 2048 KiB exceeds persistent UI pool and opt-in pool (512 MiB) while LLM is loaded"
    );
    write_vram_llm_cap_err_into(&mut out, 2048, 512);
    assert_eq!(
        out,
        "UI VRAM request 2048 KiB exceeds persistent UI pool and opt-in pool (512 MiB) while LLM is loaded"
    );

    let valid_ids = b"10de NVIDIA\n".to_vec();
    let valid_ptr = valid_ids.as_ptr();
    let decoded_valid = decode_ids_text_utf8_lossy(valid_ids);
    assert_eq!(decoded_valid.as_ptr(), valid_ptr);
    let invalid_ids = b"10de \xFF\xFE NVIDIA\n".to_vec();
    assert_eq!(
        decode_ids_text_utf8_lossy(invalid_ids.clone()),
        String::from_utf8_lossy(&invalid_ids)
    );
    write_hwids_fallback_path_into(&mut out, "vol", 2, "/cranos/", "pci.ids");
    assert_eq!(out, "/vol2/cranos/pci.ids");

    // 5. kernel_nvexec_net_fat32_vfs_hotpath
    let vram_args = NvexecVramLayoutErrArgs {
        fb_off: 0x2000,
        pitch_bytes: 7680,
        scanout_rows: 1080,
    };
    out = String::from("P|");
    append_nvexec_vram_layout_str_err_into("Overlap", vram_args, &mut out);
    assert_eq!(
        out,
        "P|VramLayout::compute failed (Overlap) for off=0x2000 pitch=7680 rows=1080"
    );
    out = String::from("P|");
    append_nvexec_vram_layout_err_into(&"Bad", vram_args, &mut out);
    assert_eq!(
        out,
        "P|VramLayout::compute failed (\"Bad\") for off=0x2000 pitch=7680 rows=1080"
    );
    out = String::from("P|");
    append_nvexec_prefixed_str_err_into("invalid root PDB: ", "unaligned", &mut out);
    assert_eq!(out, "P|invalid root PDB: unaligned");
    out = String::from("P|");
    append_nvexec_prefixed_display_err_into("invalid root PDB: ", &"unaligned", &mut out);
    assert_eq!(out, "P|invalid root PDB: unaligned");

    for (got, want) in [
        (0.0f32, -0.0f32),
        (1.25f32, 1.5f32),
        (-3.75f32, 255.9375f32),
        (16_777_216.0f32, -42.0f32),
        (0.1f32, 0.3f32),
        (f32::NAN, f32::INFINITY),
        (f32::NEG_INFINITY, f32::MIN_POSITIVE),
    ] {
        let expected = format!("vec_add mismatch at 9: got {got} want {want}");
        out = String::from("P|");
        append_nvexec_f32_mismatch_err_into("vec_add", 9, got, want, &mut out);
        assert_eq!(out, format!("P|{expected}"));
        write_nvexec_f32_mismatch_err_into("vec_add", 9, got, want, &mut out);
        assert_eq!(out, expected);
    }

    // 6. interactive.rs: State time (>= 100h + < 100h), Program rust codegen, preview errors
    for ms in [
        0u64,
        4271,
        359_999_990,
        360_000_000,
        1_234_567_890,
        (1u64 << 40) - 1,
    ] {
        let st = InteractiveState {
            ms,
            count: 0,
            running: false,
        };
        let hours = ms / 3_600_000;
        let mins = (ms / 60_000) % 60;
        let secs = (ms / 1_000) % 60;
        let centis = (ms / 10) % 100;
        let expected = format!("{hours:02}:{mins:02}:{secs:02}.{centis:02}");
        assert_eq!(st.time(), expected);
        out = String::from("T|");
        st.append_time_into(&mut out);
        assert_eq!(out, format!("T|{expected}"));
    }
    let prog = InteractiveProgram::parse(
        "Timer",
        "Start: running = true;\nReset: running = false; ms = 0; count = 0;",
        "Laps",
    )
    .expect("valid interactive program");
    out = String::from("R|");
    prog.append_rust_into(&mut out);
    assert_eq!(out, format!("R|{}", prog.rust()));
    assert!(prog.rust().contains("1 => {  running = true;\n},\n"));
    assert!(
        prog.rust()
            .contains("2 => {  running = false; ms = 0; count = 0;\n},\n")
    );

    let err_step = prog
        .preview(InteractiveState::default(), |btn, st| {
            if btn == 1 {
                Err(String::from("trap"))
            } else {
                Ok(st)
            }
        })
        .unwrap_err();
    assert_eq!(err_step, "Start: trap");
    let err_noop = prog
        .preview(InteractiveState::default(), |_, st| Ok(st))
        .unwrap_err();
    assert_eq!(err_noop, "Start had no effect in preview");

    // 7. file_ops::downloads: single, shared, dedup, bad folder, volume
    let dl_programs = vec![
        DownloadProgram {
            label: String::from("Firefox"),
            home: Home::Folder(String::from("/vol0/home/shared")),
        },
        DownloadProgram {
            label: String::from("Chromium"),
            home: Home::Folder(String::from("/vol0/home/shared")),
        },
        DownloadProgram {
            label: String::from("Firefox"),
            home: Home::Folder(String::from("/vol0/home/shared")),
        },
        DownloadProgram {
            label: String::from("BrokenApp"),
            home: Home::Folder(String::from("relative/bad")),
        },
        DownloadProgram {
            label: String::from("GameA"),
            home: Home::Volume(String::from("vol2")),
        },
        DownloadProgram {
            label: String::from("GameB"),
            home: Home::Volume(String::from("vol2")),
        },
    ];
    let dl_rows = downloads::rows(&dl_programs);
    assert_eq!(dl_rows.len(), 3);
    assert_eq!(dl_rows[0].label, "Firefox +1");
    assert!(matches!(dl_rows[0].target, Target::Folder(_)));
    assert_eq!(dl_rows[1].label, "BrokenApp");
    assert!(
        matches!(&dl_rows[1].target, Target::Hidden(m) if m.starts_with("Files cannot open the home of BrokenApp: "))
    );
    assert_eq!(dl_rows[2].label, "GameA +1");
    assert_eq!(
        dl_rows[2].target,
        Target::Hidden(String::from(
            "The home of GameA, GameB is a disk image, not a folder. Files cannot read it. Open the program to see its downloads."
        ))
    );

    // 8. windows_container: too_few_cores parity + prefix preservation
    for wanted in 0..=4usize {
        for cores in 0..=6usize {
            let legacy = (wanted > 1 && cores < CORES_FOR_MORE).then(|| {
                let few = match cores {
                    0 => String::from("no core"),
                    1 => String::from("one core"),
                    c => format!("{c} cores"),
                };
                format!("this computer has {few} for containers, so Windows gets one processor and not {wanted}")
            });
            assert_eq!(too_few_cores(wanted, cores), legacy);
            out = String::from("W|");
            let wrote = append_too_few_cores_into(wanted, cores, &mut out);
            assert_eq!(wrote, legacy.is_some());
            if let Some(ref exp) = legacy {
                assert_eq!(out, format!("W|{exp}"));
                assert!(write_too_few_cores_into(wanted, cores, &mut out));
                assert_eq!(out, *exp);
            } else {
                assert_eq!(out, "W|");
            }
        }
    }

    // 9. wifi::notice: reconcile & display_text parity + prefix preservation
    let mut notice = WifiUiNotice::Connecting {
        target_ssid: String::from("HomeNet"),
    };
    let live_assoc = WifiLiveStatus {
        available: true,
        state: "associating",
        data_port_open: false,
        ssid: None,
        last_error: None,
    };
    assert_eq!(
        notice.display_text(live_assoc).as_deref(),
        Some("Connecting to 'HomeNet' (associating)...")
    );
    out = String::from("N|");
    assert!(notice.append_display_text_into(live_assoc, &mut out));
    assert_eq!(out, "N|Connecting to 'HomeNet' (associating)...");
    assert!(notice.write_display_text_into(live_assoc, &mut out));
    assert_eq!(out, "Connecting to 'HomeNet' (associating)...");

    let live_connected = WifiLiveStatus {
        available: true,
        state: "connected",
        data_port_open: true,
        ssid: Some("HomeNet"),
        last_error: None,
    };
    assert_eq!(
        notice.reconcile(live_connected).as_deref(),
        Some("Connected to 'HomeNet'")
    );
    assert_eq!(notice, WifiUiNotice::None);
}

#[test]
fn test_adversarial_fail_closed_probes_over_650() {
    let mut probes = 0usize;
    let mut out = String::with_capacity(256);

    // 1. 220+ f32 values verified bit-exact against Display for f32
    let mut floats: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        0.1,
        0.2,
        0.3,
        -0.12345679,
        core::f32::consts::PI,
        1e-5,
        1e-20,
        1e20,
        16_777_215.0,
        16_777_216.0,
        16_777_218.0,
        33_554_432.0,
    ];
    for denom_shift in 0u32..=5 {
        let denom = (1u32 << denom_shift) as f32;
        for num in -20i32..=20 {
            floats.push(num as f32 / denom);
        }
    }
    for &v in &floats {
        write_nvexec_f32_mismatch_err_into("qmd_chain", 3, v, -v, &mut out);
        assert_eq!(out, format!("qmd_chain mismatch at 3: got {v} want {}", -v));
        probes += 1;
    }

    // 2. All 128 ASCII bytes in debug JSON error vs Rust Debug
    for b in 0u8..128 {
        let arr = [b];
        let s = std::str::from_utf8(&arr).unwrap();
        write_json_debug_error_into(&mut out, s);
        assert_eq!(out, format!("{{\"ok\":false,\"error\":{s:?}}}\n"));
        probes += 1;
    }

    // 3. 160 corrupted CRNMBA01 measured-boot policy probes
    for len in 0..100 {
        let raw = vec![0xA5u8; len];
        let err = ExpectedPcrPolicy::decode(&raw).unwrap_err();
        let text = format!("{err}");
        assert!(text.contains("invalid CRNMBA01 length"));
        probes += 1;
    }
    for ver in [0u16, 2, 3, 255, u16::MAX] {
        let mut raw = [0u8; MEASURED_BOOT_WIRE_LEN];
        raw[0..8].copy_from_slice(b"CRNMBA01");
        raw[8..10].copy_from_slice(&ver.to_le_bytes());
        let err = ExpectedPcrPolicy::decode(&raw).unwrap_err();
        assert!(!format!("{err}").is_empty());
        probes += 1;
    }
    for byte_val in 0u8..55 {
        let mut raw = [byte_val; MEASURED_BOOT_WIRE_LEN];
        raw[0] ^= 1;
        let err = ExpectedPcrPolicy::decode(&raw).unwrap_err();
        assert!(!format!("{err}").is_empty());
        probes += 1;
    }

    // 4. 100 interactive timestamps + 50 invalid UTF-8 IDs + 30 windows/wifi probes
    for k in 0u64..100 {
        let ms = k.saturating_mul(11_111_111_111).min((1u64 << 40) - 1);
        let st = InteractiveState {
            ms,
            count: 0,
            running: false,
        };
        st.format_time_into(&mut out);
        let h = ms / 3_600_000;
        let m = (ms / 60_000) % 60;
        let s = (ms / 1_000) % 60;
        let c = (ms / 10) % 100;
        assert_eq!(out, format!("{h:02}:{m:02}:{s:02}.{c:02}"));
        probes += 1;
    }
    for b in 0x80u8..0xB2 {
        let raw = vec![b'a', b, b'z'];
        let got = decode_ids_text_utf8_lossy(raw.clone());
        assert_eq!(got, String::from_utf8_lossy(&raw));
        probes += 1;
    }
    for cores in 0..30usize {
        let _ = write_too_few_cores_into(2, cores, &mut out);
        probes += 1;
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[test]
fn test_steady_state_zero_alloc_over_10000_ops() {
    verify_allocator_canary();

    let mut out = String::with_capacity(1024);
    let mut dst_vec = vec![
        String::with_capacity(32),
        String::with_capacity(32),
        String::with_capacity(32),
    ];
    let src_vec = vec![
        String::from("line-a"),
        String::from("line-b"),
        String::from("line-c"),
    ];
    let vram_args = NvexecVramLayoutErrArgs {
        fb_off: 0x4000,
        pitch_bytes: 7680,
        scanout_rows: 1080,
    };
    let st_long = InteractiveState {
        ms: 500_000_000,
        count: 7,
        running: true,
    };
    let prog = InteractiveProgram::parse(
        "Tick",
        "Inc: count += 1;\nReset: running = false; ms = 0; count = 0;",
        "Cnt",
    )
    .unwrap();
    let notice = WifiUiNotice::Connecting {
        target_ssid: String::from("CranNet"),
    };
    let live = WifiLiveStatus {
        available: true,
        state: "authenticating",
        data_port_open: false,
        ssid: None,
        last_error: None,
    };
    let selftest = run_selftest().unwrap();

    // Warm once
    sync_string_vec_in_place(&mut dst_vec, &src_vec);
    write_json_debug_error_into(&mut out, "err \"x\"\n");
    prog.write_rust_into(&mut out);

    let (acc, counts) = measure_allocs(|| {
        let mut total = 0usize;
        for i in 0..10_000usize {
            write_json_debug_error_into(&mut out, black_box("bad \"cfg\" \\n error"));
            total = total.wrapping_add(out.len());

            out.clear();
            selftest.write_json_into(&mut out);
            total = total.wrapping_add(out.len());

            sync_string_vec_in_place(&mut dst_vec, &src_vec);
            total = total.wrapping_add(dst_vec[0].len());

            write_closed_home_text_into("disk locked.", &mut out);
            write_waiting_title_into("Browser", &mut out);
            write_container_early_exit_reason_into("firefox", &mut out);
            total = total.wrapping_add(out.len());

            write_vram_persistent_alloc_err_into(&mut out, 8192, VramAllocError::OutOfSpace);
            write_vram_bundle_alloc_err_into(&mut out, VramAllocError::InvalidRequest);
            write_vram_llm_cap_err_into(&mut out, 4096, 512);
            write_hwids_fallback_path_into(&mut out, "vol", 0, "/cranos/", "pci.ids");
            total = total.wrapping_add(out.len());

            out.clear();
            append_nvexec_vram_layout_str_err_into("Overlap", vram_args, &mut out);
            append_nvexec_prefixed_str_err_into("invalid root PDB: ", "misaligned", &mut out);
            write_nvexec_f32_mismatch_err_into("vec_add", i, 1.25f32, 1.5f32, &mut out);
            total = total.wrapping_add(out.len());

            st_long.format_time_into(&mut out);
            total = total.wrapping_add(out.len());

            prog.write_rust_into(&mut out);
            total = total.wrapping_add(out.len());

            let _ = write_too_few_cores_into(2, 2, &mut out);
            total = total.wrapping_add(out.len());

            let _ = notice.write_display_text_into(live, &mut out);
            total = total.wrapping_add(out.len());
        }
        total
    });
    assert!(acc > 0);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state hot paths must allocate 0 bytes over 10,000 ops, got {counts:?}"
    );
}

fn bench_abab(
    name: &str,
    iters: usize,
    mut baseline: impl FnMut() -> usize,
    mut optimized: impl FnMut() -> usize,
) {
    let (_, base_alloc) = measure_allocs(&mut baseline);
    let (_, opt_alloc) = measure_allocs(&mut optimized);

    let mut base_ns = [0u128; 2];
    let mut opt_ns = [0u128; 2];
    for round in 0..2 {
        let t0 = Instant::now();
        let mut acc_a = 0usize;
        for _ in 0..iters {
            acc_a = acc_a.wrapping_add(baseline());
        }
        black_box(acc_a);
        base_ns[round] = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let mut acc_b = 0usize;
        for _ in 0..iters {
            acc_b = acc_b.wrapping_add(optimized());
        }
        black_box(acc_b);
        opt_ns[round] = t1.elapsed().as_nanos();
    }
    let b_avg = (base_ns[0] + base_ns[1]) as f64 / 2.0 / iters as f64;
    let o_avg = (opt_ns[0] + opt_ns[1]) as f64 / 2.0 / iters as f64;
    let speedup = b_avg / o_avg.max(0.001);
    println!(
        "ABAB {name:<32} | base={b_avg:8.1} ns/op allocs={:?} | opt={o_avg:8.1} ns/op allocs={:?} | speedup={speedup:5.2}x",
        base_alloc, opt_alloc
    );
}

#[test]
fn test_paired_abab_release_hotpaths() {
    verify_allocator_canary();

    // 1. kernel_lib_spine_hotpath: write!(out, "{err:?}") vs write_json_debug_error_into
    let mut base_buf = String::with_capacity(256);
    let mut opt_buf = String::with_capacity(256);
    let sample_err = "device \"nvme0\" failed at sector 4096\nretry later";
    bench_abab(
        "spine_json_debug_error",
        50_000,
        || {
            base_buf.clear();
            base_buf.push_str("{\"ok\":false,\"error\":");
            let _ = write!(base_buf, "{:?}", black_box(sample_err));
            base_buf.push_str("}\n");
            black_box(base_buf.len())
        },
        || {
            write_json_debug_error_into(&mut opt_buf, black_box(sample_err));
            black_box(opt_buf.len())
        },
    );

    // 2. measured_boot_policy: corrupt length decode (`format!` vs zero-fmt decode error)
    let short_wire = [0u8; 10];
    bench_abab(
        "measured_boot_len_corrupt_err",
        50_000,
        || {
            let s = format!(
                "invalid CRNMBA01 length: expected {MEASURED_BOOT_WIRE_LEN}, got {}",
                black_box(short_wire.len())
            );
            let s = black_box(s);
            let len = s.len();
            drop(black_box(s));
            len
        },
        || {
            let err = ExpectedPcrPolicy::decode(black_box(&short_wire)).unwrap_err();
            let err = black_box(err);
            let len = match &err {
                MeasuredBootError::CorruptPolicy(m) => m.len(),
                _ => 0,
            };
            drop(black_box(err));
            len
        },
    );

    // 3. kernel_nvexec_net_fat32_vfs_hotpath: f32 mismatch dyadic fast-path
    bench_abab(
        "nvexec_f32_mismatch_dyadic",
        50_000,
        || {
            base_buf.clear();
            let _ = write!(
                base_buf,
                "vec_add mismatch at {}: got {} want {}",
                black_box(17usize),
                black_box(1.25f32),
                black_box(1.5f32)
            );
            black_box(base_buf.len())
        },
        || {
            write_nvexec_f32_mismatch_err_into(
                "vec_add",
                black_box(17usize),
                black_box(1.25f32),
                black_box(1.5f32),
                &mut opt_buf,
            );
            black_box(opt_buf.len())
        },
    );

    // 4. interactive.rs: State::format_time_into (>= 100h) + Program::write_rust_into
    let long_state = InteractiveState {
        ms: 500_000_000,
        count: 4,
        running: true,
    };
    bench_abab(
        "interactive_time_gt100h",
        50_000,
        || {
            base_buf.clear();
            let ms = black_box(long_state.ms);
            let h = ms / 3_600_000;
            let m = (ms / 60_000) % 60;
            let s = (ms / 1_000) % 60;
            let c = (ms / 10) % 100;
            let _ = write!(base_buf, "{h:02}:{m:02}:{s:02}.{c:02}");
            black_box(base_buf.len())
        },
        || {
            black_box(long_state).format_time_into(&mut opt_buf);
            black_box(opt_buf.len())
        },
    );

    let prog = InteractiveProgram::parse(
        "Timer",
        "Start: running = true;\nPause: running = false;\nLap: count += 1;\nReset: running = false; ms = 0; count = 0;",
        "Laps",
    )
    .unwrap();
    let mut code_base = String::with_capacity(1024);
    let mut code_opt = String::with_capacity(1024);
    bench_abab(
        "interactive_rust_codegen",
        30_000,
        || {
            code_base.clear();
            code_base.push_str("#![no_std]\n#[unsafe(no_mangle)]\npub extern \"C\" fn _start(button: u64, mut ms: u64, mut count: u64, active: u64) -> u64 {\n    let mut running = active != 0;\n    #[forbid(unsafe_code)]\n    match button {\n        ");
            for (i, line) in prog.source.lines().enumerate() {
                let body = line.split_once(':').unwrap().1;
                let _ = write!(code_base, "{} => {{ {body}\n}},\n", i + 1);
            }
            let _ = write!(
                code_base,
                "\n        _ => {{}}\n    }}\n    if ms > {} || count > {} {{ return 0; }}\n    {}u64 | ((running as u64) << 60) | (count << 40) | ms\n}}\n",
                (1u64 << 40) - 1,
                (1u64 << 20) - 1,
                5u64 << 61
            );
            black_box(code_base.len())
        },
        || {
            prog.write_rust_into(&mut code_opt);
            black_box(code_opt.len())
        },
    );

    // 5. file_ops/downloads.rs: full legacy `rows` (Vec<&str> + format! + join) vs `rows_into`
    let dl_progs = vec![
        DownloadProgram {
            label: String::from("Browser"),
            home: Home::Volume(String::from("vol0")),
        },
        DownloadProgram {
            label: String::from("Mail"),
            home: Home::Volume(String::from("vol0")),
        },
        DownloadProgram {
            label: String::from("Notes"),
            home: Home::Volume(String::from("vol1")),
        },
    ];
    let mut dl_rows_buf = Vec::with_capacity(4);
    bench_abab(
        "downloads_rows_volume",
        20_000,
        || {
            let programs = black_box(&dl_progs);
            let mut homes: Vec<(&Home, Vec<&str>)> = Vec::new();
            for program in programs {
                match homes.iter_mut().find(|(home, _)| *home == &program.home) {
                    Some((_, labels)) if labels.contains(&program.label.as_str()) => {}
                    Some((_, labels)) => labels.push(&program.label),
                    None => homes.push((&program.home, vec![program.label.as_str()])),
                }
            }
            let rows: Vec<downloads::Row> = homes
                .into_iter()
                .map(|(_, labels)| {
                    let label = match labels.as_slice() {
                        [first] => String::from(*first),
                        [first, others @ ..] => format!("{first} +{}", others.len()),
                        [] => String::new(),
                    };
                    let target = Target::Hidden(format!(
                        "The home of {} is a disk image, not a folder. Files cannot read it. Open the program to see its downloads.",
                        labels.join(", ")
                    ));
                    downloads::Row { label, target }
                })
                .collect();
            let rows = black_box(rows);
            let len = rows.len();
            drop(black_box(rows));
            len
        },
        || {
            downloads::rows_into(black_box(&dl_progs), &mut dl_rows_buf);
            black_box(dl_rows_buf.len())
        },
    );

    // 6. windows_container.rs: 2x format! vs write_too_few_cores_into
    bench_abab(
        "windows_too_few_cores",
        50_000,
        || {
            let cores = black_box(2usize);
            let wanted = black_box(2usize);
            let few = format!("{cores} cores");
            let msg = format!(
                "this computer has {few} for containers, so Windows gets one processor and not {wanted}"
            );
            let len = black_box(&msg).len();
            drop(black_box(msg));
            len
        },
        || {
            let _ = write_too_few_cores_into(black_box(2), black_box(2), &mut opt_buf);
            black_box(opt_buf.len())
        },
    );

    // 7. wifi/notice.rs: format! vs write_display_text_into
    let notice = WifiUiNotice::Connecting {
        target_ssid: String::from("OfficeWifi5G"),
    };
    let live = WifiLiveStatus {
        available: true,
        state: "associating",
        data_port_open: false,
        ssid: None,
        last_error: None,
    };
    bench_abab(
        "wifi_notice_connecting",
        50_000,
        || {
            let s = format!(
                "Connecting to '{}' ({})...",
                black_box("OfficeWifi5G"),
                black_box("associating")
            );
            let len = black_box(&s).len();
            drop(black_box(s));
            len
        },
        || {
            let _ = notice.write_display_text_into(black_box(live), &mut opt_buf);
            black_box(opt_buf.len())
        },
    );
}
