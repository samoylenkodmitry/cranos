#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::gpu_protocol::displays::{Connector, DisplayInventory, Mode};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    DriverIoScratchBuf, FilesRowRefBuf, GpuBridgeStatusSummaryView, ShellDupBitset,
    ShellMenuPathBuf, append_gpu_bridge_summary_fields_into, build_is_expected_elf_output,
    build_plan_native_resources, build_probe_bin_text_stub, build_probe_lib_text_stub,
    build_select_native_entry_path, build_validate_out_rel_path, driver_boot_probe_passed,
    driver_camera_matches_usb_interface, driver_status_json_capacity, driver_usb_clamp_timeout_ms,
    driver_usb_validate_bulk_in_req, driver_usb_validate_bulk_out_req,
    driver_usb_validate_control_req, files_ui_is_double_click, files_ui_item_kind_name,
    files_ui_parent_crumb_index, files_ui_total_volume_slots, gpu_bridge_is_vr_keyframe,
    gpu_bridge_parked_age_secs, gpu_bridge_resident_idle, gpu_bridge_resolve_vr_eye_dims,
    gpu_bridge_should_pump_wait, gpu_bridge_wait_deadline_ns, shell_control_center_height,
    shell_power_profile_index, shell_wallpaper_step_rows,
};

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    thread_local! {
        static COUNTING: Cell<bool> = const { Cell::new(false) };
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
        static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub struct CountingAlloc;

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = COUNTING.try_with(|c| {
                if c.get() {
                    let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = COUNTING.try_with(|c| {
                if c.get() {
                    let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
            out
        }
    }

    pub fn touch_tls() {
        COUNTING.with(|c| c.set(false));
        ALLOC_COUNT.with(|n| n.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
    }

    pub fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
        touch_tls();
        COUNTING.with(|c| c.set(true));
        let res = f();
        COUNTING.with(|c| c.set(false));
        let count = ALLOC_COUNT.with(Cell::get);
        let bytes = ALLOC_BYTES.with(Cell::get);
        (res, count, bytes)
    }
}

use alloc_impl::measure_allocs;

#[inline]
fn mix_u64(mut acc: u64, v: u64) -> u64 {
    acc ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    acc = acc.rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    acc ^ (acc >> 31)
}

#[inline]
fn mix_bytes(mut acc: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        acc = mix_u64(acc, u64::from_le_bytes(*c));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        acc = mix_u64(acc, u64::from_le_bytes(tail));
    }
    mix_u64(acc, bytes.len() as u64)
}

fn ref_lib_stub(msg_len: u32) -> Vec<u8> {
    let len_le = msg_len.to_le_bytes();
    let mut text = Vec::with_capacity(25);
    text.extend_from_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]);
    text.push(0xBA);
    text.extend_from_slice(&len_le);
    text.extend_from_slice(&[0xCD, 0x81, 0xC3]);
    text
}

fn ref_bin_stub(suffix_len: u32) -> Vec<u8> {
    let slen_le = suffix_len.to_le_bytes();
    let mut text = Vec::with_capacity(48);
    text.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
    text.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
    text.extend_from_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]);
    text.push(0xBA);
    text.extend_from_slice(&slen_le);
    text.extend_from_slice(&[0xCD, 0x81]);
    text.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    text.extend_from_slice(&[0x31, 0xFF]);
    text.extend_from_slice(&[0xCD, 0x81, 0x0F, 0x0B]);
    text
}

fn ref_gpu_bridge_summary_json(view: &GpuBridgeStatusSummaryView) -> String {
    format!(
        "\"resident_idle\":{},\"refcount\":{},\"host_nvenc_pins\":{},\"host_nvenc_frames\":{},\"tx_bytes\":{},\"display_copies\":{}",
        view.resident_idle,
        view.refcount,
        view.host_nvenc_pins,
        view.host_nvenc_frames,
        view.tx_bytes,
        view.display_copies,
    )
}

#[test]
fn gpu_bridge_and_display_inventory_prefix_safe_json_parity() {
    assert_eq!(
        gpu_bridge_resolve_vr_eye_dims(3840, 1920, Some([1800, 1800])),
        Some((3840, 1920))
    );
    assert_eq!(
        gpu_bridge_resolve_vr_eye_dims(0, 0, Some([1920, 1920])),
        Some((3840, 1920))
    );
    assert_eq!(gpu_bridge_resolve_vr_eye_dims(0, 1080, None), None);
    assert!(gpu_bridge_is_vr_keyframe(true, 0));
    assert!(gpu_bridge_is_vr_keyframe(false, 3));
    assert!(!gpu_bridge_is_vr_keyframe(false, 2));
    assert!(gpu_bridge_resident_idle(true, false, 0));
    assert!(!gpu_bridge_resident_idle(true, true, 0));
    assert!(!gpu_bridge_resident_idle(true, false, 1));
    assert_eq!(gpu_bridge_parked_age_secs(5_500_000_000, 2_000_000_000), 3);
    assert_eq!(gpu_bridge_parked_age_secs(1_000, 5_000), 0);
    assert_eq!(gpu_bridge_wait_deadline_ns(1_000, 25), 25_001_000);
    assert!(gpu_bridge_should_pump_wait(5_000_000, 1_000_000, 4_000_000));
    assert!(!gpu_bridge_should_pump_wait(
        4_999_999, 1_000_000, 4_000_000
    ));

    // Verify prefix preservation for BOTH our new embedded summary writer AND #900
    // `DisplayInventory::append_json_into`!
    let view = GpuBridgeStatusSummaryView {
        resident_idle: true,
        refcount: 2,
        host_nvenc_pins: 4,
        host_nvenc_frames: 9_876,
        tx_bytes: 2048,
        display_copies: 432,
    };
    let expected_suffix = ref_gpu_bridge_summary_json(&view);
    let mut out = String::with_capacity(512);
    out.push_str("{\"state\":\"active\",");
    let (_, allocs, bytes) = measure_allocs(|| {
        append_gpu_bridge_summary_fields_into(&mut out, &view);
    });
    assert_eq!((allocs, bytes), (0, 0));
    assert!(out.starts_with("{\"state\":\"active\","));
    assert_eq!(out, format!("{{\"state\":\"active\",{expected_suffix}"));

    let inv = DisplayInventory {
        total: 1,
        items: vec![Connector {
            id: 42,
            kind: 14, // eDP
            index: 1,
            connected: Some(true),
            crtc: 7,
            current: Some(Mode {
                width: 1920,
                height: 1080,
                millihz: 144_014,
                flags: 1,
            }),
            mode_count: 1,
            modes: vec![Mode {
                width: 1920,
                height: 1080,
                millihz: 144_014,
                flags: 1,
            }],
        }],
    };
    let mut inv_out = String::with_capacity(512);
    inv_out.push_str("{\"state\":\"active\",\"displays\":");
    inv.append_json_into(&mut inv_out);
    assert!(
        inv_out.starts_with("{\"state\":\"active\",\"displays\":{"),
        "#900 DisplayInventory::append_json_into must preserve enclosing JSON prefix"
    );
    assert!(inv_out.contains("eDP-1"));
}

#[test]
fn shell_ui_files_ui_inline_buffers_and_helpers_parity() {
    let (depth_inline, path_allocs, path_bytes) = measure_allocs(|| {
        let mut p = ShellMenuPathBuf::new();
        for i in 0..8 {
            p.push(i * 2);
        }
        let len = p.len();
        assert_eq!(p.as_slice(), &[0, 2, 4, 6, 8, 10, 12, 14]);
        while p.pop().is_some() {}
        assert!(p.is_empty());
        len
    });
    assert_eq!(depth_inline, 8);
    assert_eq!((path_allocs, path_bytes), (0, 0));

    let mut deep = ShellMenuPathBuf::new();
    for i in 0..12 {
        deep.push(i);
    }
    assert_eq!(deep.len(), 12);
    assert_eq!(deep.to_vec_snapshot(), (0..12).collect::<Vec<_>>());
    for expected in (0..12).rev() {
        assert_eq!(deep.pop(), Some(expected));
    }
    assert_eq!(deep.pop(), None);

    let (dup_ok, dup_allocs, dup_bytes) = measure_allocs(|| {
        let mut bs = ShellDupBitset::new(64);
        bs.set(0, true);
        bs.set(31, true);
        bs.set(63, true);
        bs.set(31, false);
        bs.is_set(0) && !bs.is_set(31) && bs.is_set(63) && !bs.is_set(64)
    });
    assert!(dup_ok);
    assert_eq!((dup_allocs, dup_bytes), (0, 0));

    let mut big_bs = ShellDupBitset::new(150);
    big_bs.set(0, true);
    big_bs.set(64, true);
    big_bs.set(149, true);
    assert!(big_bs.is_set(0) && big_bs.is_set(64) && big_bs.is_set(149));
    assert!(!big_bs.is_set(65));
    big_bs.clear();
    assert!(!big_bs.is_set(64));

    assert_eq!(
        shell_control_center_height(400.0, true, 60.0, true, 50.0, 1080.0, 32.0, 6.0),
        510.0
    );
    assert_eq!(
        shell_control_center_height(900.0, true, 200.0, false, 0.0, 600.0, 32.0, 6.0),
        556.0
    );
    assert_eq!(shell_power_profile_index("auto"), 0);
    assert_eq!(shell_power_profile_index("QUIET"), 1);
    assert_eq!(shell_power_profile_index("Turbo"), 2);
    assert_eq!(shell_power_profile_index("custom"), usize::MAX);
    assert_eq!(shell_wallpaper_step_rows(1 << 18, 1920), (1 << 18) / 1920);
    assert_eq!(shell_wallpaper_step_rows(100, 0), 100);

    let names = ["alpha.txt", "beta.rs", "gamma.png", "delta.md"];
    let (row_len, row_allocs, row_bytes) = measure_allocs(|| {
        let mut buf = FilesRowRefBuf::new();
        for i in 0..64 {
            buf.push(names[i % names.len()]);
        }
        buf.len()
    });
    assert_eq!(row_len, 64);
    assert_eq!((row_allocs, row_bytes), (0, 0));

    let mut big_rows = FilesRowRefBuf::new();
    for i in 0..90 {
        big_rows.push(names[i % names.len()]);
    }
    assert_eq!(big_rows.len(), 90);
    assert_eq!(big_rows.as_slice()[89], names[89 % names.len()]);

    assert!(files_ui_is_double_click(
        "vol0:/a", "vol0:/a", 100, 200, 500
    ));
    assert!(!files_ui_is_double_click(
        "vol0:/a", "vol0:/b", 100, 200, 500
    ));
    assert!(!files_ui_is_double_click(
        "vol0:/a", "vol0:/a", 100, 600, 500
    ));
    assert_eq!(files_ui_total_volume_slots([1, 2, 1, 1], 3), 9);
    assert_eq!(files_ui_item_kind_name(true, "Text"), "Unfinished copy");
    assert_eq!(files_ui_item_kind_name(false, "Text"), "Text");
    assert_eq!(files_ui_parent_crumb_index(3), Some(1));
    assert_eq!(files_ui_parent_crumb_index(1), None);
}

#[test]
fn driver_host_and_build_service_bit_exact_parity() {
    let (scratch_sum, d_allocs, d_bytes) = measure_allocs(|| {
        let mut buf = DriverIoScratchBuf::new();
        let s = buf.as_mut_slice(512);
        s[0] = 0xAA;
        s[511] = 0x55;
        u32::from(s[0]) + u32::from(s[511])
    });
    assert_eq!(scratch_sum, 0xFF);
    assert_eq!((d_allocs, d_bytes), (0, 0));

    let mut big_buf = DriverIoScratchBuf::new();
    assert_eq!(big_buf.as_mut_slice(1024).len(), 1024);
    assert_eq!(driver_usb_validate_control_req(16, 16, 4096), Some(16));
    assert_eq!(driver_usb_validate_control_req(15, 16, 4096), None);
    assert_eq!(driver_usb_validate_bulk_out_req(12, 12, 4096), Some(0));
    assert_eq!(driver_usb_validate_bulk_out_req(76, 12, 4096), Some(64));
    assert_eq!(driver_usb_validate_bulk_in_req(12, 12, 4096), None);
    assert_eq!(driver_usb_validate_bulk_in_req(524, 12, 4096), Some(512));
    assert_eq!(driver_usb_clamp_timeout_ms(0, 20, 5_000), 20);
    assert_eq!(driver_usb_clamp_timeout_ms(9_999, 20, 5_000), 5_000);
    assert!(driver_boot_probe_passed(
        0, false, 0, 0, 0, false, true, true
    ));
    assert!(!driver_boot_probe_passed(
        0, false, 0, 0, 0, false, true, false
    ));
    assert!(driver_status_json_capacity(128, 1, 2, 3, 4, 2) >= 1024 + 128);
    assert!(driver_camera_matches_usb_interface(
        0x046D, 0x082D, 1, 0, 0x046D, 0x082D, 1
    ));
    assert!(!driver_camera_matches_usb_interface(
        0x046D, 0x082D, 1, 0, 0x046D, 0x082D, 2
    ));

    let files = [
        ("src/lib.rs", &b""[..]),
        ("src/main.rs", &b"fn main(){}"[..]),
    ];
    assert_eq!(
        build_select_native_entry_path(NativeLayout::Standalone, &files),
        Ok("src/main.rs")
    );
    assert!(build_select_native_entry_path(NativeLayout::Sandbox, &files).is_err());

    let small = build_plan_native_resources(false, 4usize << 30, 1 << 20, 8 << 20);
    assert_eq!(small.ws_limit_bytes, 0);
    assert_eq!(small.rustc_memory_limit, 768 << 20);
    let large = build_plan_native_resources(true, 8usize << 30, 1 << 20, 8 << 20);
    assert_eq!(large.rustc_stack_len, 8 << 20);
    assert!(large.ws_limit_bytes >= 384 << 20);

    assert_eq!(build_validate_out_rel_path("out/app.elf"), Some("app.elf"));
    assert_eq!(build_validate_out_rel_path("out/"), None);
    assert_eq!(build_validate_out_rel_path("out/sub/app.elf"), None);
    assert_eq!(build_validate_out_rel_path("tmp/app.elf"), None);
    assert!(build_is_expected_elf_output(
        "app.elf",
        "app.elf",
        b"\x7fELF..."
    ));
    assert!(!build_is_expected_elf_output(
        "app.elf", "app.elf", b"MZ..."
    ));

    for &len in &[0u32, 1, 26, 4096, u32::MAX] {
        assert_eq!(
            build_probe_lib_text_stub(len).as_slice(),
            ref_lib_stub(len).as_slice()
        );
        assert_eq!(
            build_probe_bin_text_stub(len).as_slice(),
            ref_bin_stub(len).as_slice()
        );
    }
}

#[test]
fn adversarial_720_probes_fail_closed_zero_panics() {
    let mut probes = 0usize;
    let mut path_buf = ShellMenuPathBuf::new();
    let mut row_buf = FilesRowRefBuf::new();
    let mut bs = ShellDupBitset::new(64);
    let mut io_buf = DriverIoScratchBuf::new();

    for i in 0..120u64 {
        let _ = gpu_bridge_resolve_vr_eye_dims(
            if i % 3 == 0 { 0 } else { u32::MAX },
            if i % 4 == 0 { 0 } else { u32::MAX },
            if i % 2 == 0 {
                Some([u32::MAX, u32::MAX])
            } else {
                Some([0, 0])
            },
        );
        let _ = gpu_bridge_parked_age_secs(i, u64::MAX - i);
        let _ = gpu_bridge_wait_deadline_ns(u64::MAX - 10, u64::MAX);
        let _ = gpu_bridge_should_pump_wait(i, u64::MAX, u64::MAX);

        let bad = match i % 5 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -500.0,
            _ => 0.0,
        };
        let h = shell_control_center_height(bad, true, bad, true, bad, bad, 32.0, 6.0);
        assert!(h.is_finite() && h >= 0.0);
        let _ = shell_wallpaper_step_rows(usize::MAX, if i % 2 == 0 { 0 } else { u32::MAX });

        path_buf.clear();
        path_buf.push(i as usize);
        let _ = path_buf.pop();
        let _ = path_buf.pop();
        bs.set(usize::MAX, true);
        assert!(!bs.is_set(usize::MAX));

        row_buf.clear();
        row_buf.push("");
        let _ = files_ui_total_volume_slots([usize::MAX, usize::MAX, 1, 1], usize::MAX);
        let _ = files_ui_parent_crumb_index((i % 4) as usize);

        let _ = driver_usb_validate_control_req(u64::MAX, usize::MAX - 2, 16);
        let _ = driver_usb_validate_bulk_out_req(u64::MAX, 12, usize::MAX);
        let _ = driver_usb_validate_bulk_in_req(i, 12, 4096);
        let _ = driver_usb_clamp_timeout_ms(u32::MAX, 0, u32::MAX);
        let _ = driver_status_json_capacity(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
        );
        let s = io_buf.as_mut_slice(((i % 64) + 1) as usize);
        s[0] = i as u8;

        let _ = build_plan_native_resources(i % 2 == 0, (i as usize) << 10, 0, usize::MAX);
        let _ = build_validate_out_rel_path(if i % 2 == 0 { "out/" } else { "out/a/b" });
        let _ = build_is_expected_elf_output("x", "x", &[]);
        probes += 10;
    }

    assert!(
        probes >= 720,
        "expected >= 720 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_12k_zero_alloc_canary_all_domains() {
    let mut json = String::with_capacity(256);
    let mut path_buf = ShellMenuPathBuf::new();
    let mut bs = ShellDupBitset::new(48);
    let mut row_buf = FilesRowRefBuf::new();
    let mut io_buf = DriverIoScratchBuf::new();
    let sample_names = ["Cargo.toml", "main.rs", "lib.rs", "README.md"];
    let ws_files = [("src/main.rs", &b"fn main(){}"[..])];

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..12_000u64 {
            if let Some((w, h)) = gpu_bridge_resolve_vr_eye_dims(0, 0, Some([1920, 1920])) {
                acc = acc.wrapping_add((w as u64) + (h as u64));
            }
            if gpu_bridge_is_vr_keyframe((i & 7) == 0, 3)
                && gpu_bridge_resident_idle(true, false, 0)
            {
                acc = acc.wrapping_add(gpu_bridge_parked_age_secs(i * 1_000_000_000, 0));
                acc = acc.wrapping_add(gpu_bridge_wait_deadline_ns(i, 50));
            }
            json.clear();
            json.push_str("{\"k\":1,");
            append_gpu_bridge_summary_fields_into(
                &mut json,
                &GpuBridgeStatusSummaryView {
                    resident_idle: true,
                    refcount: 1,
                    host_nvenc_pins: 2,
                    host_nvenc_frames: i,
                    tx_bytes: 512,
                    display_copies: i & 63,
                },
            );
            acc = acc.wrapping_add(json.len() as u64);

            path_buf.clear();
            path_buf.push(0);
            path_buf.push(2);
            path_buf.push(1);
            acc = acc.wrapping_add(path_buf.as_slice().len() as u64);
            let _ = path_buf.pop();
            bs.clear();
            bs.set((i as usize) % 48, true);
            if bs.is_set((i as usize) % 48) {
                acc = acc.wrapping_add(1);
            }
            acc = acc.wrapping_add(shell_power_profile_index("Quiet") as u64);
            acc = acc.wrapping_add(shell_wallpaper_step_rows(1 << 18, 1920) as u64);

            row_buf.clear();
            for j in 0..16 {
                row_buf.push(sample_names[j & 3]);
            }
            acc = acc.wrapping_add(row_buf.len() as u64);
            if files_ui_is_double_click("vol0:/a", "vol0:/a", i, i + 100, 500) {
                acc = acc.wrapping_add(files_ui_total_volume_slots([1, 1, 1, 1], 1) as u64);
            }

            let dst = io_buf.as_mut_slice(256);
            dst[0] = (i & 0xFF) as u8;
            if let Some(n) = driver_usb_validate_bulk_in_req(268, 12, 4096) {
                acc = acc.wrapping_add((n as u64) + u64::from(dst[0]));
            }
            if driver_boot_probe_passed(0, false, 0, 0, 0, false, true, true) {
                acc = acc.wrapping_add(driver_status_json_capacity(64, 1, 1, 2, 2, 1) as u64);
            }

            if let Ok(entry) = build_select_native_entry_path(NativeLayout::Standalone, &ws_files) {
                acc = acc.wrapping_add(entry.len() as u64);
            }
            let lib_stub = build_probe_lib_text_stub(26);
            let bin_stub = build_probe_bin_text_stub(8);
            acc = acc.wrapping_add((lib_stub[18] as u64) + (bin_stub[31] as u64));
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state 12k canary across all 5 domains must allocate 0 bytes"
    );
}

#[test]
#[allow(clippy::vec_init_then_push, clippy::useless_vec)]
fn paired_abab_benchmarks_gpubridge_shell_files_drv_bld() {
    fn run_abab<F1, F2>(name: &str, rounds: usize, mut slow: F1, mut fast: F2)
    where
        F1: FnMut() -> u64,
        F2: FnMut() -> u64,
    {
        let warm_s = black_box(slow());
        let warm_f = black_box(fast());
        assert_eq!(warm_s, warm_f, "{name}: warmup hash mismatch");

        let mut slow_ns = Vec::with_capacity(rounds);
        let mut fast_ns = Vec::with_capacity(rounds);
        let mut total_slow_allocs = 0usize;
        let mut total_slow_bytes = 0usize;
        let mut total_fast_allocs = 0usize;
        let mut total_fast_bytes = 0usize;

        for r in 0..rounds {
            if r % 2 == 0 {
                let t0 = Instant::now();
                let (hs, sa, sb) = measure_allocs(|| black_box(slow()));
                slow_ns.push(t0.elapsed().as_nanos() as u64);
                total_slow_allocs += sa;
                total_slow_bytes += sb;

                let t1 = Instant::now();
                let (hf, fa, fb) = measure_allocs(|| black_box(fast()));
                fast_ns.push(t1.elapsed().as_nanos() as u64);
                total_fast_allocs += fa;
                total_fast_bytes += fb;
                assert_eq!(hs, hf, "{name}: round {r} hash mismatch");
            } else {
                let t1 = Instant::now();
                let (hf, fa, fb) = measure_allocs(|| black_box(fast()));
                fast_ns.push(t1.elapsed().as_nanos() as u64);
                total_fast_allocs += fa;
                total_fast_bytes += fb;

                let t0 = Instant::now();
                let (hs, sa, sb) = measure_allocs(|| black_box(slow()));
                slow_ns.push(t0.elapsed().as_nanos() as u64);
                total_slow_allocs += sa;
                total_slow_bytes += sb;
                assert_eq!(hs, hf, "{name}: round {r} hash mismatch");
            }
        }

        slow_ns.sort_unstable();
        fast_ns.sort_unstable();
        let med_s = slow_ns[rounds / 2].max(1);
        let med_f = fast_ns[rounds / 2].max(1);
        let speedup = (med_s as f64) / (med_f as f64);
        println!(
            "ABAB {name}: slow_med={}us fast_med={}us speedup={:.2}x | allocs {} -> {} | bytes {} -> {}",
            med_s / 1_000,
            med_f / 1_000,
            speedup,
            total_slow_allocs / rounds,
            total_fast_allocs / rounds,
            total_slow_bytes / rounds,
            total_fast_bytes / rounds,
        );
        assert_eq!(
            total_fast_allocs, 0,
            "{name}: fast path must allocate 0 times"
        );
        assert_eq!(
            total_fast_bytes, 0,
            "{name}: fast path must allocate 0 bytes"
        );
    }

    // 1. Shell UI Menu Traversal Path + 48-Program Dup Bitset vs Heap Vecs.
    run_abab(
        "shell_menu_path_and_dup_bitset",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..15_000usize {
                let mut path = Vec::new();
                path.push(i & 3);
                path.push((i >> 2) & 7);
                path.push(1);
                path.push(4);
                let mut dups = vec![false; 48];
                dups[i % 48] = true;
                dups[(i + 7) % 48] = true;
                acc = mix_u64(acc, (path.len() as u64) << 8 | u64::from(dups[i % 48]));
                acc = mix_u64(acc, path[1] as u64 ^ u64::from(dups[(i + 7) % 48]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..15_000usize {
                let mut path = ShellMenuPathBuf::new();
                path.push(i & 3);
                path.push((i >> 2) & 7);
                path.push(1);
                path.push(4);
                let mut dups = ShellDupBitset::new(48);
                dups.set(i % 48, true);
                dups.set((i + 7) % 48, true);
                let ps = path.as_slice();
                acc = mix_u64(acc, (ps.len() as u64) << 8 | u64::from(dups.is_set(i % 48)));
                acc = mix_u64(acc, ps[1] as u64 ^ u64::from(dups.is_set((i + 7) % 48)));
            }
            acc
        },
    );

    // 2. Files UI 48-Row Selection Buffer (`FilesRowRefBuf`) vs Heap `Vec<&str>`.
    let file_names: [&str; 48] = [
        "README.md",
        "Cargo.toml",
        "Cargo.lock",
        "lib.rs",
        "main.rs",
        "desktop.rs",
        "shell_ui.rs",
        "files_ui.rs",
        "gpu_bridge.rs",
        "driver_host.rs",
        "build_service.rs",
        "vram_arbiter.rs",
        "notes.txt",
        "photo_01.jpg",
        "photo_02.jpg",
        "video.mp4",
        "archive.tar.gz",
        "kernel.efi",
        "initrd.cpo",
        "font.ttf",
        "shader.wgsl",
        "model.gguf",
        "config.json",
        "state.bin",
        "Makefile",
        "justfile",
        "LICENSE",
        "CHANGELOG.md",
        "bench.csv",
        "trace.log",
        "capture.bmp",
        "manifest.toml",
        "audio.wav",
        "clip.pcm",
        "icon.png",
        "theme.css",
        "index.html",
        "script.sh",
        "patch.diff",
        "test_01.rs",
        "test_02.rs",
        "test_03.rs",
        "data_a.dat",
        "data_b.dat",
        "data_c.dat",
        "data_d.dat",
        "draft.md",
        "todo.txt",
    ];
    run_abab(
        "files_row_ref_buf_48_entries",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                let mut rows: Vec<&str> = Vec::new();
                for name in file_names {
                    rows.push(name);
                }
                let picked = rows[i % rows.len()];
                acc = mix_u64(acc, (rows.len() as u64) << 8 | picked.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                let mut rows = FilesRowRefBuf::new();
                for name in file_names {
                    rows.push(name);
                }
                let slice = rows.as_slice();
                let picked = slice[i % slice.len()];
                acc = mix_u64(acc, (slice.len() as u64) << 8 | picked.len() as u64);
            }
            acc
        },
    );

    // 3. Driver Host USB 2.0 Bulk-IN 512 B Scratch Buffer Reuse vs Heap `vec![0u8; len]`.
    let mut reused_scratch = DriverIoScratchBuf::new();
    run_abab(
        "driver_usb_bulk_in_512b_scratch",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..20_000u64 {
                let len = black_box(64 + ((i as usize) & 255));
                let mut dst = vec![0u8; len];
                let dst_ref = black_box(dst.as_mut_slice());
                dst_ref[0] = (i & 0xFF) as u8;
                dst_ref[len - 1] = 0x5A;
                acc = mix_u64(
                    acc,
                    u64::from(dst_ref[0])
                        | (u64::from(dst_ref[len - 1]) << 8)
                        | ((len as u64) << 16),
                );
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..20_000u64 {
                let len = black_box(64 + ((i as usize) & 255));
                let dst_ref = black_box(reused_scratch.as_mut_slice(len));
                dst_ref[0] = (i & 0xFF) as u8;
                dst_ref[len - 1] = 0x5A;
                acc = mix_u64(
                    acc,
                    u64::from(dst_ref[0])
                        | (u64::from(dst_ref[len - 1]) << 8)
                        | ((len as u64) << 16),
                );
            }
            acc
        },
    );

    // 4. Track-F Native Probe x86_64 Stubs (Stack `[u8; 25]` + `[u8; 48]` vs Heap `Vec`).
    run_abab(
        "build_probe_x86_64_stubs_stack",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..25_000u32 {
                let lib_len = black_box(26 + (i & 15));
                let bin_len = black_box(8 + (i & 7));
                let lib = ref_lib_stub(lib_len);
                let bin = ref_bin_stub(bin_len);
                acc = mix_bytes(acc, black_box(&lib));
                acc = mix_bytes(acc, black_box(&bin));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..25_000u32 {
                let lib_len = black_box(26 + (i & 15));
                let bin_len = black_box(8 + (i & 7));
                let lib = build_probe_lib_text_stub(lib_len);
                let bin = build_probe_bin_text_stub(bin_len);
                acc = mix_bytes(acc, black_box(&lib));
                acc = mix_bytes(acc, black_box(&bin));
            }
            acc
        },
    );

    // 5. Prefix-Safe GPU Bridge Summary JSON Append vs `format!` Allocation.
    let mut json_buf = String::with_capacity(256);
    run_abab(
        "gpu_bridge_summary_append_json",
        7,
        || {
            let mut acc = 0u64;
            for i in 0..12_000u64 {
                let view = GpuBridgeStatusSummaryView {
                    resident_idle: (i & 1) == 0,
                    refcount: (i & 7) as u32,
                    host_nvenc_pins: (i & 15) as usize,
                    host_nvenc_frames: 1_000 + i,
                    tx_bytes: 4096,
                    display_copies: i * 3,
                };
                let mut s = String::from("{\"state\":\"active\",");
                s.push_str(&ref_gpu_bridge_summary_json(&view));
                acc = mix_bytes(acc, s.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..12_000u64 {
                let view = GpuBridgeStatusSummaryView {
                    resident_idle: (i & 1) == 0,
                    refcount: (i & 7) as u32,
                    host_nvenc_pins: (i & 15) as usize,
                    host_nvenc_frames: 1_000 + i,
                    tx_bytes: 4096,
                    display_copies: i * 3,
                };
                json_buf.clear();
                json_buf.push_str("{\"state\":\"active\",");
                append_gpu_bridge_summary_fields_into(&mut json_buf, &view);
                acc = mix_bytes(acc, json_buf.as_bytes());
            }
            acc
        },
    );
}
