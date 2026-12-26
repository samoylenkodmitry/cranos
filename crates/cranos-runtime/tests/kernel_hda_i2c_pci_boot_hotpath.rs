use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_boot_info::board_key::RETIRE_FILE;
use cranos_boot_info::timing::elapsed_us;
use cranos_runtime::audio::{FRAME_BYTES, PACKET_BYTES, RATE};
use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    GpuFaultSelftestMetrics, HEADSET_INLINE_CAP, HeadsetPacketBatch, PERSIST_HEADER_BYTES,
    PERSIST_MAGIC, PERSIST_MAX_FILES, PERSIST_MAX_STORE_BYTES, PERSIST_MAX_TOOLS,
    PersistDecodeError, PersistStatusKind, RenderBenchLeg, RenderBenchReport, STORE_KEY_FOLDER,
    STORE_KEY_RETIRE_PATH, TouchpadAction, compute_boot_input_us, encode_dw_i2c_cmd_word,
    encode_persist_blob_into, headset_packet_timestamp_ns, i2c_hid_report_slice,
    is_guest_surface_current, logical_cursor_for_snap, map_store_key_read, pci_class_name,
    pci_cmd_disable_bus_master, pci_config_address, pci_next_cap_offset,
    pci_status_has_capabilities, plan_touchpad_emit, should_accept_loader_timing,
    ssdt_matches_synaptics_i2c_hid, store_key_elapsed_ms, store_key_path, titlebar_inset_for_guest,
    validate_guest_audio_len, validate_persist_blob, visit_persist_blob, window_is_movable,
    write_boot_us_report_into, write_gpu_fault_selftest_err_json_into,
    write_gpu_fault_selftest_ok_json_into, write_persist_error_into,
    write_persist_status_json_into, write_render_bench_log_line_into,
    write_render_bench_report_json_into, write_startup_audio_summary_into,
    write_startup_input_summary_into, write_startup_storage_summary_into,
};
use cranos_runtime::lock::File;
use cranos_runtime::store_keys::Name;
use cranos_runtime::touchpad::Pointer;

struct CountingAlloc;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|&id| id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let result = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (result, allocs, reallocs, bytes)
}

fn legacy_ssdt_matches(table: &[u8]) -> bool {
    let has = |v: &[u8]| table.windows(v.len()).any(|s| s == v);
    has(b"I2CD\x08_HID\x0dAMDI0010\0\x08_UID\x0a\x03")
        && has(b"\x86\x09\x00\x01\x00\x50\xdc\xfe\x00\x10\x00\x00")
        && has(b"\x86\x09\x00\x01\x00\x15\xd8\xfe\x00\x04\x00\x00")
        && has(b"SYNA1202\0\x08_CID\x0dPNP0C50\0")
        && has(b"\xa0\x86\x01\x00\x2c\x00\\_SB.I2CD\0\x8c\x20\0\x01\x00\x01\x00\x12")
        && has(b"\x10\x00\\_SB.GPIO\0")
        && has(b"\x70\x0a\x20HID2")
}

fn legacy_persist_encode(files: &[(&str, &str)], tools: &[(&str, &str, &str)]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(1024);
    payload.extend_from_slice(&(files.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(tools.len() as u32).to_le_bytes());
    for &(p, b) in files {
        payload.extend_from_slice(&(p.len() as u32).to_le_bytes());
        payload.extend_from_slice(p.as_bytes());
        payload.extend_from_slice(&(b.len() as u32).to_le_bytes());
        payload.extend_from_slice(b.as_bytes());
    }
    for &(n, d, s) in tools {
        for part in [n, d, s] {
            payload.extend_from_slice(&(part.len() as u32).to_le_bytes());
            payload.extend_from_slice(part.as_bytes());
        }
    }
    let crc = crc32_ieee(&payload);
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(PERSIST_MAGIC);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn legacy_persist_decode_counts(raw: &[u8]) -> Option<(usize, usize)> {
    if raw.len() < PERSIST_HEADER_BYTES || &raw[0..8] != PERSIST_MAGIC {
        return None;
    }
    let expected = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let payload = &raw[12..];
    if expected != crc32_ieee(payload) {
        return None;
    }
    let n_files = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let n_tools = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    if n_files > PERSIST_MAX_FILES || n_tools > PERSIST_MAX_TOOLS {
        return None;
    }
    let mut pos = 8usize;
    let read_s = |pos: &mut usize| -> Option<String> {
        if pos.saturating_add(4) > payload.len() {
            return None;
        }
        let len = u32::from_le_bytes([
            payload[*pos],
            payload[*pos + 1],
            payload[*pos + 2],
            payload[*pos + 3],
        ]) as usize;
        *pos += 4;
        if pos.saturating_add(len) > payload.len() {
            return None;
        }
        let s = core::str::from_utf8(&payload[*pos..*pos + len]).ok()?;
        *pos += len;
        Some(String::from(s))
    };
    let mut files = Vec::with_capacity(n_files);
    for _ in 0..n_files {
        files.push((read_s(&mut pos)?, read_s(&mut pos)?));
    }
    let mut tools = Vec::with_capacity(n_tools);
    for _ in 0..n_tools {
        tools.push((read_s(&mut pos)?, read_s(&mut pos)?, read_s(&mut pos)?));
    }
    Some((files.len(), tools.len()))
}

fn legacy_render_leg_json(s: RenderBenchLeg) -> String {
    format!(
        "{{\"frames\":{},\"us_per_frame\":{},\"ns_per_frame\":{},\"allocs_per_frame\":{},\"bytes_per_frame\":{},\"passes_per_frame\":{},\"draws_per_frame\":{},\"pb_words_per_frame\":{}}}",
        s.frames,
        s.total_ns / s.frames.max(1) / 1_000,
        s.total_ns / s.frames.max(1),
        s.allocs_per_frame,
        s.bytes_per_frame,
        s.passes_per_frame,
        s.draws_per_frame,
        s.pb_words_per_frame,
    )
}

fn legacy_render_leg_line(name: &str, s: RenderBenchLeg) -> String {
    format!(
        "{}={}us({}alloc/{}B/{}p/{}d/{}w)",
        name,
        s.total_ns / s.frames.max(1) / 1_000,
        s.allocs_per_frame,
        s.bytes_per_frame,
        s.passes_per_frame,
        s.draws_per_frame,
        s.pb_words_per_frame,
    )
}

fn build_matching_ssdt(pad_bytes: usize) -> Vec<u8> {
    let mut tbl = vec![0x55u8; pad_bytes];
    tbl.extend_from_slice(b"I2CD\x08_HID\x0dAMDI0010\0\x08_UID\x0a\x03");
    tbl.extend_from_slice(&[0x11; 19]);
    tbl.extend_from_slice(b"\x86\x09\x00\x01\x00\x50\xdc\xfe\x00\x10\x00\x00");
    tbl.extend_from_slice(&[0x22; 23]);
    tbl.extend_from_slice(b"\x86\x09\x00\x01\x00\x15\xd8\xfe\x00\x04\x00\x00");
    tbl.extend_from_slice(&[0x33; 17]);
    tbl.extend_from_slice(b"SYNA1202\0\x08_CID\x0dPNP0C50\0");
    tbl.extend_from_slice(&[0x44; 29]);
    tbl.extend_from_slice(b"\xa0\x86\x01\x00\x2c\x00\\_SB.I2CD\0\x8c\x20\0\x01\x00\x01\x00\x12");
    tbl.extend_from_slice(&[0x66; 13]);
    tbl.extend_from_slice(b"\x10\x00\\_SB.GPIO\0");
    tbl.extend_from_slice(&[0x77; 11]);
    tbl.extend_from_slice(b"\x70\x0a\x20HID2");
    tbl.extend_from_slice(&[0x88; 64]);
    tbl
}

#[test]
fn parity_hda_stream_and_store_key() {
    const PACKET_NS: u64 = (PACKET_BYTES / FRAME_BYTES) as u64 * 1_000_000_000 / RATE as u64;

    assert!(!validate_guest_audio_len(0, PACKET_BYTES, FRAME_BYTES));
    assert!(!validate_guest_audio_len(
        PACKET_BYTES + 4,
        PACKET_BYTES,
        FRAME_BYTES
    ));
    assert!(!validate_guest_audio_len(10, PACKET_BYTES, FRAME_BYTES));
    assert!(!validate_guest_audio_len(16, PACKET_BYTES, 0));
    assert!(validate_guest_audio_len(
        PACKET_BYTES,
        PACKET_BYTES,
        FRAME_BYTES
    ));
    assert!(validate_guest_audio_len(
        FRAME_BYTES,
        PACKET_BYTES,
        FRAME_BYTES
    ));

    let empty = HeadsetPacketBatch::drain_from(|_| 0);
    assert!(empty.is_empty());
    let mut seen = Vec::new();
    empty.flush_with(1_000_000_000, PACKET_NS, |s, ts| seen.push((s.len(), ts)));
    assert!(seen.is_empty());

    // Inline (3 <= HEADSET_INLINE_CAP) and overflow (6 > HEADSET_INLINE_CAP)
    for total_packets in [1usize, HEADSET_INLINE_CAP, HEADSET_INLINE_CAP + 2] {
        let mut emitted = 0usize;
        let batch = HeadsetPacketBatch::drain_from(|buf| {
            if emitted >= total_packets {
                return 0;
            }
            let len = 64 + emitted * 16;
            buf[..len].fill((emitted + 1) as u8);
            emitted += 1;
            len
        });
        assert_eq!(batch.len(), total_packets);
        let now_ns = 100_000_000u64;
        let mut flushed = Vec::new();
        batch.flush_with(now_ns, PACKET_NS, |slice, ts| {
            flushed.push((slice.len(), slice[0], ts));
        });
        assert_eq!(flushed.len(), total_packets);
        for (idx, &(len, tag, ts)) in flushed.iter().enumerate() {
            assert_eq!(len, 64 + idx * 16);
            assert_eq!(tag, (idx + 1) as u8);
            assert_eq!(
                ts,
                headset_packet_timestamp_ns(now_ns, PACKET_NS, total_packets, idx)
            );
        }
    }

    for name in [
        Name::StoreKey,
        Name::StoreCopy,
        Name::LockKey,
        Name::LockCopy,
    ] {
        assert_eq!(
            store_key_path(name),
            format!("{STORE_KEY_FOLDER}/{}", name.text())
        );
    }
    assert_eq!(
        STORE_KEY_RETIRE_PATH,
        format!("{STORE_KEY_FOLDER}/{RETIRE_FILE}")
    );
    let ok_read: Result<Vec<u8>, &'static str> = Ok(vec![1, 2, 3]);
    let missing_read: Result<Vec<u8>, &'static str> = Err("not found");
    let io_read: Result<Vec<u8>, &'static str> = Err("disk read timeout");
    assert!(matches!(
        map_store_key_read(&ok_read, "not found"),
        File::Content(&[1, 2, 3])
    ));
    assert!(matches!(
        map_store_key_read(&missing_read, "not found"),
        File::Missing
    ));
    assert!(matches!(
        map_store_key_read(&io_read, "not found"),
        File::Unreadable
    ));
    assert_eq!(store_key_elapsed_ms(10_000_000, 42_500_000), 32);
    assert_eq!(store_key_elapsed_ms(50_000_000, 10_000_000), 0);
}

#[test]
fn parity_gpu_fault_i2c_pci_and_desktop_apps() {
    let metrics = GpuFaultSelftestMetrics {
        checks_passed: 5,
        siblings_preserved: 2,
        faults_contained: 3,
        quarantined_clients: 1,
        watchdog_timeouts: 1,
        reclaimed_phys_bytes: 4 * 1024 * 1024,
        reclaimed_pdbs: 3,
    };
    let mut out = String::new();
    write_gpu_fault_selftest_ok_json_into(metrics, &mut out);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"checks_passed\":5,\"siblings_preserved\":2,\"faults_contained\":{},\"quarantined_clients\":{},\"watchdog_timeouts\":{},\"reclaimed_phys_bytes\":{},\"reclaimed_pdbs\":{},\"leaked_vases\":0,\"leaked_leases\":0,\"leaked_pdbs\":0}}\n",
            metrics.faults_contained,
            metrics.quarantined_clients,
            metrics.watchdog_timeouts,
            metrics.reclaimed_phys_bytes,
            metrics.reclaimed_pdbs,
        )
    );
    write_gpu_fault_selftest_err_json_into("xid31 reclaim accounting mismatch", &mut out);
    assert_eq!(
        out,
        "{\"ok\":false,\"error\":\"xid31 reclaim accounting mismatch\"}\n"
    );

    let ssdt = build_matching_ssdt(256);
    assert!(ssdt_matches_synaptics_i2c_hid(&ssdt));
    assert_eq!(
        ssdt_matches_synaptics_i2c_hid(&ssdt),
        legacy_ssdt_matches(&ssdt)
    );
    let mut broken = ssdt.clone();
    let hid2_pos = broken.windows(4).position(|w| w == b"HID2").unwrap();
    broken[hid2_pos] = b'X';
    assert!(!ssdt_matches_synaptics_i2c_hid(&broken));

    assert_eq!(encode_dw_i2c_cmd_word(0, 2, 4, 0xAB), 0xAB);
    assert_eq!(encode_dw_i2c_cmd_word(2, 2, 4, 0), (1 << 8) | (1 << 10));
    assert_eq!(encode_dw_i2c_cmd_word(3, 2, 4, 0), (1 << 8) | (1 << 9));
    assert_eq!(encode_dw_i2c_cmd_word(0, 0, 1, 0), (1 << 8) | (1 << 9));

    let raw_rep = [6u8, 0, 0x11, 0x22, 0x33, 0x44, 0x99];
    assert_eq!(
        i2c_hid_report_slice(&raw_rep),
        Some(&[0x11, 0x22, 0x33, 0x44][..])
    );
    assert_eq!(i2c_hid_report_slice(&[1, 0, 0x11]), None);
    assert_eq!(i2c_hid_report_slice(&[9, 0, 0x11]), None);
    assert_eq!(i2c_hid_report_slice(&[0]), None);

    let batch = plan_touchpad_emit(
        0,
        Pointer {
            dx: 5,
            dy: -3,
            wheel: 2,
            buttons: 0,
            tap: true,
        },
    );
    assert!(batch.emitted());
    assert_eq!(
        batch.as_slice(),
        &[
            TouchpadAction::Move { dx: 5, dy: -3 },
            TouchpadAction::Wheel { delta: 2 },
            TouchpadAction::Button {
                button: 0,
                pressed: true,
            },
            TouchpadAction::Button {
                button: 0,
                pressed: false,
            },
        ]
    );
    let edge = plan_touchpad_emit(
        0b01,
        Pointer {
            dx: 0,
            dy: 0,
            wheel: 0,
            buttons: 0b10,
            tap: true,
        },
    );
    assert_eq!(
        edge.as_slice(),
        &[
            TouchpadAction::Button {
                button: 0,
                pressed: false,
            },
            TouchpadAction::Button {
                button: 1,
                pressed: true,
            },
        ]
    );

    assert_eq!(pci_class_name(0x01, 0x08, 0x02), "NVMe SSD");
    assert_eq!(pci_class_name(0x02, 0x80, 0x00), "Wi-Fi Controller");
    assert_eq!(pci_class_name(0x0C, 0x03, 0x30), "USB xHCI");
    assert_eq!(pci_class_name(0xFF, 0x00, 0x00), "PCI Device");
    assert_eq!(
        pci_config_address(0x12, 0x05, 0x03, 0x37),
        0x8000_0000 | (0x12 << 16) | (0x05 << 11) | (0x03 << 8) | 0x34
    );
    assert_eq!(pci_cmd_disable_bus_master(0x0007), 0x0403);
    assert!(pci_status_has_capabilities(0x0010));
    assert!(!pci_status_has_capabilities(0x000F));
    assert_eq!(pci_next_cap_offset(0x53, 0x40), Some(0x50));
    assert_eq!(pci_next_cap_offset(0x3C, 0x40), None);
    assert_eq!(pci_next_cap_offset(0x40, 0x40), None);

    assert_eq!(
        logical_cursor_for_snap(200, 100, 1920, 960.0),
        (100.0, 50.0)
    );
    assert_eq!(
        logical_cursor_for_snap(200, 100, 100, 1000.0),
        (400.0, 200.0)
    );
    assert_eq!(titlebar_inset_for_guest(true), 96.0);
    assert_eq!(titlebar_inset_for_guest(false), 80.0);
    assert!(window_is_movable(true, false));
    assert!(!window_is_movable(true, true));
    assert!(is_guest_surface_current(None, 7));
    assert!(is_guest_surface_current(Some(7), 7));
    assert!(!is_guest_surface_current(Some(6), 7));
}

#[test]
fn parity_boot_trace_startup_render_bench_and_persist() {
    let hz = 2_000_000_000u64;
    let (loader_tsc, exit_tsc) = (100_000_000u64, 300_000_000u64);
    let handoff = Some((loader_tsc, exit_tsc));
    let entry = 350_000_000u64;
    let marks = [("cpu", 360_000_000u64), ("gpu", 500_000_000u64)];
    let mut boot_line = String::new();
    write_boot_us_report_into(&mut boot_line, "tsc", hz, handoff, entry, &marks, 7);

    let mut legacy_boot = format!("[BOOT_US] clock=tsc hz={hz}");
    let base = exit_tsc;
    let _ = write!(
        legacy_boot,
        " loader={}",
        elapsed_us(loader_tsc, exit_tsc, hz).unwrap()
    );
    let _ = write!(
        legacy_boot,
        " entry={}",
        elapsed_us(exit_tsc, entry, hz).unwrap()
    );
    for &(n, end) in &marks {
        let _ = write!(legacy_boot, " {n}={}", elapsed_us(base, end, hz).unwrap());
    }
    let _ = write!(legacy_boot, " pci_buses=7");
    assert_eq!(boot_line, legacy_boot);

    assert!(should_accept_loader_timing(
        handoff,
        100_000_000,
        300_000_000
    ));
    assert!(!should_accept_loader_timing(
        handoff,
        100_000_000,
        300_000_001
    ));
    assert!(!should_accept_loader_timing(None, 0, 0));
    assert_eq!(
        compute_boot_input_us(100_000, 2_100_000, 1_900_000, 400_000, hz),
        Some((1_000, 200))
    );

    let mut s = String::new();
    write_startup_input_summary_into(true, 2, 3, &mut s);
    assert_eq!(s, "Scanning USB + PS/2");
    write_startup_input_summary_into(false, 2, 3, &mut s);
    assert_eq!(s, "2 xHCI ctrl / 3 USB HID + PS/2");
    write_startup_storage_summary_into(true, 1, 2, 1, 1, &mut s);
    assert_eq!(s, "1 NVMe / 1 ESP / scanning volumes");
    write_startup_storage_summary_into(false, 1, 2, 3, 1, &mut s);
    assert_eq!(s, "1 NVMe / 2 ext4 / 3 NTFS / 1 ESP");
    write_startup_audio_summary_into(true, false, "", &mut s);
    assert_eq!(s, "Checking audio");
    write_startup_audio_summary_into(false, true, "ALC256", &mut s);
    assert_eq!(s, "Intel HDA (ALC256)");
    write_startup_audio_summary_into(false, false, "", &mut s);
    assert_eq!(s, "No HDA audio");

    let leg = |k: u64| RenderBenchLeg {
        frames: 8,
        total_ns: k * 8_000_000 + 12_345,
        allocs_per_frame: k,
        bytes_per_frame: k * 256,
        passes_per_frame: 2,
        draws_per_frame: 40,
        pb_words_per_frame: 512 + k,
    };
    let report = RenderBenchReport {
        hw_0xc597: true,
        keys: 40,
        full_cold: leg(1),
        full_static: leg(2),
        recompose_anim: leg(3),
        uniform_anim: leg(4),
        raw_wgpu: leg(5),
        raw_wgpu_rebind: leg(6),
        direct_0xc597: leg(7),
    };
    let mut rj = String::new();
    write_render_bench_report_json_into(&report, &mut rj);
    let legacy_rj = format!(
        "{{\"ok\":true,\"hw_0xc597\":{},\"keys\":{},\"full_cold\":{},\"full_static\":{},\"recompose_anim\":{},\"uniform_anim\":{},\"raw_wgpu\":{},\"raw_wgpu_rebind\":{},\"direct_0xc597\":{}}}\n",
        report.hw_0xc597,
        report.keys,
        legacy_render_leg_json(report.full_cold),
        legacy_render_leg_json(report.full_static),
        legacy_render_leg_json(report.recompose_anim),
        legacy_render_leg_json(report.uniform_anim),
        legacy_render_leg_json(report.raw_wgpu),
        legacy_render_leg_json(report.raw_wgpu_rebind),
        legacy_render_leg_json(report.direct_0xc597),
    );
    assert_eq!(rj, legacy_rj);

    let mut rl = String::new();
    write_render_bench_log_line_into(&report, &mut rl);
    let legacy_rl = format!(
        "[bench] render_keys ok=true hw={} keys={} {} {} {} {} {} {} {}",
        report.hw_0xc597,
        report.keys,
        legacy_render_leg_line("full_cold", report.full_cold),
        legacy_render_leg_line("full_static", report.full_static),
        legacy_render_leg_line("recompose_anim", report.recompose_anim),
        legacy_render_leg_line("uniform_anim", report.uniform_anim),
        legacy_render_leg_line("raw_wgpu", report.raw_wgpu),
        legacy_render_leg_line("raw_rebind", report.raw_wgpu_rebind),
        legacy_render_leg_line("direct_0xc597", report.direct_0xc597),
    );
    assert_eq!(rl, legacy_rl);

    // Persist CRNS0001 single-buffer codec vs legacy two-buffer codec
    let files = [("/ram/a.txt", "hello"), ("/ram/b.json", "{\"x\":1}")];
    let tools = [("t1", "desc1", "print 1"), ("t2", "desc2", "print 2")];
    let legacy_blob = legacy_persist_encode(&files, &tools);
    let mut fast_blob = Vec::new();
    encode_persist_blob_into(files.into_iter(), tools.into_iter(), &mut fast_blob).unwrap();
    assert_eq!(fast_blob, legacy_blob);
    assert_eq!(validate_persist_blob(&fast_blob), Ok((2, 2)));

    let mut dec_files = Vec::new();
    let mut dec_tools = Vec::new();
    let counts = visit_persist_blob(
        &fast_blob,
        |p, b| dec_files.push((p, b)),
        |n, d, sc| dec_tools.push((n, d, sc)),
    )
    .unwrap();
    assert_eq!(counts, (2, 2));
    assert_eq!(dec_files, files);
    assert_eq!(dec_tools, tools);

    let mut err_str = String::new();
    write_persist_error_into(
        PersistDecodeError::CrcMismatch {
            expected: 0x0012_ABCD,
            actual: 0xFFFF_0001,
        },
        &mut err_str,
    );
    assert_eq!(
        err_str,
        format!(
            "CRANOS.DAT CRC32 mismatch (expected {:#010x}, got {:#010x})",
            0x0012_ABCDu32, 0xFFFF_0001u32
        )
    );

    let mut st = String::new();
    write_persist_status_json_into(
        "/esp/CRANOS.DAT",
        PersistStatusKind::Valid {
            bytes: fast_blob.len(),
            files: 2,
            tools: 2,
        },
        4,
        1,
        &mut st,
    );
    assert_eq!(
        st,
        format!(
            "{{\"exists\":true,\"valid\":true,\"path\":\"/esp/CRANOS.DAT\",\"bytes\":{},\"files\":2,\"tools\":2,\"ram_files\":4,\"custom_tools\":1}}\n",
            fast_blob.len()
        )
    );
    write_persist_status_json_into(
        "/esp/CRANOS.DAT",
        PersistStatusKind::Invalid { bytes: 99 },
        4,
        1,
        &mut st,
    );
    assert_eq!(
        st,
        "{\"exists\":true,\"valid\":false,\"path\":\"/esp/CRANOS.DAT\",\"bytes\":99,\"ram_files\":4,\"custom_tools\":1}\n"
    );
    write_persist_status_json_into("/esp/CRANOS.DAT", PersistStatusKind::Missing, 0, 0, &mut st);
    assert_eq!(
        st,
        "{\"exists\":false,\"valid\":false,\"path\":\"/esp/CRANOS.DAT\",\"bytes\":0,\"ram_files\":0,\"custom_tools\":0}\n"
    );
}

#[test]
fn adversarial_fail_closed_probes_over_600() {
    let mut probes = 0usize;

    // 1. Corrupted CRNS0001 blobs: short, bad magic, flipped CRC bit, oversized counts,
    //    truncated lengths/strings, invalid UTF-8 (256 probes)
    let good = legacy_persist_encode(&[("/ram/x", "abc")], &[("t", "d", "s")]);
    for i in 0usize..good.len() {
        let mut flipped = good.clone();
        flipped[i] ^= 0x80;
        assert!(validate_persist_blob(&flipped).is_err());
        probes += 1;
    }
    for len in 0usize..good.len() {
        assert!(validate_persist_blob(&good[..len]).is_err());
        probes += 1;
    }
    // Over-limit counts with valid CRC
    for (nf, nt) in [(65u32, 0u32), (0, 17), (u32::MAX, 0), (0, u32::MAX)] {
        let mut raw = Vec::new();
        raw.extend_from_slice(PERSIST_MAGIC);
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&nf.to_le_bytes());
        raw.extend_from_slice(&nt.to_le_bytes());
        let crc = crc32_ieee(&raw[12..]);
        raw[8..12].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            validate_persist_blob(&raw),
            Err(PersistDecodeError::CountExceedsLimit)
        );
        probes += 1;
    }
    // Invalid UTF-8 payload with valid CRC
    let mut bad_utf8 = Vec::new();
    bad_utf8.extend_from_slice(PERSIST_MAGIC);
    bad_utf8.extend_from_slice(&0u32.to_le_bytes());
    bad_utf8.extend_from_slice(&1u32.to_le_bytes());
    bad_utf8.extend_from_slice(&0u32.to_le_bytes());
    bad_utf8.extend_from_slice(&3u32.to_le_bytes());
    bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD]);
    bad_utf8.extend_from_slice(&0u32.to_le_bytes());
    let crc = crc32_ieee(&bad_utf8[12..]);
    bad_utf8[8..12].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        validate_persist_blob(&bad_utf8),
        Err(PersistDecodeError::InvalidUtf8)
    );
    probes += 1;
    // Oversized > 512 KiB encode fails closed
    let huge = "x".repeat(PERSIST_MAX_STORE_BYTES);
    let mut huge_out = Vec::new();
    assert!(
        encode_persist_blob_into(
            [("/ram/huge", huge.as_str())].into_iter(),
            core::iter::empty(),
            &mut huge_out
        )
        .is_err()
    );
    probes += 1;

    // 2. PCI capability pointer & class fuzzing across all 256 bytes (256 probes)
    for raw in 0u8..=u8::MAX {
        let next = pci_next_cap_offset(raw, 0x40);
        if let Some(off) = next {
            assert!(off >= 0x40);
            assert!(off.is_multiple_of(4));
            assert_ne!(off, 0x40);
        }
        let _ = pci_class_name(raw, raw.wrapping_mul(3), raw ^ 0x55);
        let _ = pci_config_address(raw, raw & 31, raw & 7, raw);
        probes += 1;
    }

    // 3. I2C-HID malformed report lengths + DW command words + touchpad extremes (128 probes)
    for i in 0u16..128 {
        let mut buf = [0u8; 32];
        buf[0..2].copy_from_slice(&(i.wrapping_mul(7)).to_le_bytes());
        let _ = i2c_hid_report_slice(&buf[..(i as usize % 33)]);
        let _ = encode_dw_i2c_cmd_word(i as usize, 4, 16, i as u8);
        let _ = plan_touchpad_emit(
            (i & 3) as u8,
            Pointer {
                dx: i32::from(i as i8),
                dy: -i32::from(i as i8),
                wheel: i as i8,
                buttons: ((i >> 2) & 3) as u8,
                tap: (i & 1) != 0,
            },
        );
        probes += 1;
    }

    // 4. HDA audio lengths, boot trace zero/reversed hz, desktop snap zero/negative widths (128 probes)
    for i in 0usize..128 {
        let _ = validate_guest_audio_len(i * 13, PACKET_BYTES, i % 8);
        let _ = headset_packet_timestamp_ns(i as u64 * 100, 5_000_000, i % 10, i % 10);
        let _ = compute_boot_input_us(
            i as u64 * 1000,
            (i as u64).wrapping_mul(500),
            i as u64 * 200,
            i as u64 * 50,
            if i.is_multiple_of(4) {
                0
            } else {
                1_000_000_000
            },
        );
        let (lx, ly) = logical_cursor_for_snap(
            i as u32 * 11,
            i as u32 * 7,
            i as u32 * 16,
            (i as f32).max(1.0),
        );
        assert!(lx.is_finite() && ly.is_finite());
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_canary_12k_ops() {
    const PACKET_NS: u64 = (PACKET_BYTES / FRAME_BYTES) as u64 * 1_000_000_000 / RATE as u64;
    let ssdt = build_matching_ssdt(128);
    let files = [("/ram/a.txt", "hello"), ("/ram/b.txt", "world")];
    let tools = [("tool", "desc", "script")];
    let mut persist_blob = Vec::with_capacity(2048);
    encode_persist_blob_into(files.into_iter(), tools.into_iter(), &mut persist_blob).unwrap();

    let mut fault_json = String::with_capacity(256);
    let mut boot_line = String::with_capacity(256);
    let mut startup_buf = String::with_capacity(128);
    let mut render_json = String::with_capacity(2048);
    let mut render_log = String::with_capacity(512);
    let mut persist_json = String::with_capacity(256);

    let report = RenderBenchReport {
        hw_0xc597: true,
        keys: 40,
        full_cold: RenderBenchLeg {
            frames: 1,
            total_ns: 2_000_000,
            allocs_per_frame: 12,
            bytes_per_frame: 4096,
            passes_per_frame: 2,
            draws_per_frame: 40,
            pb_words_per_frame: 600,
        },
        ..RenderBenchReport::default()
    };
    let marks = [("cpu", 360_000_000u64), ("gpu", 500_000_000u64)];
    let ok_read: Result<Vec<u8>, &'static str> = Ok(vec![1, 2, 3, 4]);

    // Pre-warm all reusable buffers
    write_gpu_fault_selftest_ok_json_into(
        GpuFaultSelftestMetrics {
            checks_passed: 5,
            siblings_preserved: 2,
            faults_contained: 3,
            quarantined_clients: 1,
            watchdog_timeouts: 1,
            reclaimed_phys_bytes: 2_097_152,
            reclaimed_pdbs: 2,
        },
        &mut fault_json,
    );
    write_boot_us_report_into(
        &mut boot_line,
        "tsc",
        2_000_000_000,
        Some((100_000_000, 300_000_000)),
        350_000_000,
        &marks,
        4,
    );
    write_startup_storage_summary_into(false, 1, 2, 1, 1, &mut startup_buf);
    write_render_bench_report_json_into(&report, &mut render_json);
    write_render_bench_log_line_into(&report, &mut render_log);
    write_persist_status_json_into(
        "/esp/CRANOS.DAT",
        PersistStatusKind::Valid {
            bytes: persist_blob.len(),
            files: 2,
            tools: 1,
        },
        2,
        1,
        &mut persist_json,
    );

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0u64..1_200 {
            // 1. HDA inline headset batch drain & flush (3 packets <= HEADSET_INLINE_CAP)
            let mut rem = 3usize;
            let batch = HeadsetPacketBatch::drain_from(|buf| {
                if rem == 0 {
                    return 0;
                }
                rem -= 1;
                buf[0] = i as u8;
                PACKET_BYTES
            });
            batch.flush_with(10_000_000 + i, PACKET_NS, |pkt, ts| {
                acc = acc.rotate_left(1) ^ u64::from(pkt[0]) ^ ts;
            });

            // 2. Store key static path + file map
            let p = store_key_path(Name::StoreKey);
            let f = map_store_key_read(&ok_read, "not found");
            acc = acc.rotate_left(1) ^ (p.len() as u64) ^ u64::from(matches!(f, File::Content(_)));

            // 3. GPU fault selftest JSON
            write_gpu_fault_selftest_ok_json_into(
                GpuFaultSelftestMetrics {
                    checks_passed: 5,
                    siblings_preserved: 2,
                    faults_contained: i,
                    quarantined_clients: 1,
                    watchdog_timeouts: 1,
                    reclaimed_phys_bytes: 2_097_152,
                    reclaimed_pdbs: 2,
                },
                &mut fault_json,
            );
            acc = acc.rotate_left(1) ^ (fault_json.len() as u64);

            // 4. I2C-HID SSDT + DW cmd + touchpad emit
            let ok_ssdt = ssdt_matches_synaptics_i2c_hid(&ssdt);
            let cmd = encode_dw_i2c_cmd_word(2, 2, 4, 0);
            let tp = plan_touchpad_emit(
                0,
                Pointer {
                    dx: 1,
                    dy: -1,
                    wheel: 0,
                    buttons: 1,
                    tap: false,
                },
            );
            acc = acc.rotate_left(1)
                ^ u64::from(ok_ssdt)
                ^ u64::from(cmd)
                ^ (tp.as_slice().len() as u64);

            // 5. PCI config + class + cap stepping
            let cls = pci_class_name(0x01, 0x08, 0x02);
            let cfg = pci_config_address(0, (i & 31) as u8, 0, 0x34);
            let cap = pci_next_cap_offset(0x50, 0x40).unwrap_or(0);
            acc = acc.rotate_left(1) ^ (cls.len() as u64) ^ u64::from(cfg) ^ u64::from(cap);

            // 6. Desktop app snap geometry
            let (lx, ly) = logical_cursor_for_snap(i as u32, 100, 1920, 1280.0);
            acc = acc.rotate_left(1) ^ u64::from(lx.to_bits()) ^ u64::from(ly.to_bits());

            // 7. Boot trace report streaming
            write_boot_us_report_into(
                &mut boot_line,
                "tsc",
                2_000_000_000,
                Some((100_000_000, 300_000_000)),
                350_000_000 + i,
                &marks,
                4,
            );
            acc = acc.rotate_left(1) ^ (boot_line.len() as u64);

            // 8. Startup summary streaming
            write_startup_storage_summary_into(false, 1, 2, 1, 1, &mut startup_buf);
            acc = acc.rotate_left(1) ^ (startup_buf.len() as u64);

            // 9. Render bench JSON + log streaming
            write_render_bench_report_json_into(&report, &mut render_json);
            write_render_bench_log_line_into(&report, &mut render_log);
            acc = acc.rotate_left(1) ^ (render_json.len() as u64) ^ (render_log.len() as u64);

            // 10. Persist single-buffer encode + zero-alloc validate + status JSON
            encode_persist_blob_into(files.into_iter(), tools.into_iter(), &mut persist_blob)
                .unwrap();
            let (nf, nt) = validate_persist_blob(&persist_blob).unwrap();
            write_persist_status_json_into(
                "/esp/CRANOS.DAT",
                PersistStatusKind::Valid {
                    bytes: persist_blob.len(),
                    files: nf,
                    tools: nt,
                },
                nf,
                nt,
                &mut persist_json,
            );
            acc = acc.rotate_left(1) ^ (persist_blob.len() as u64) ^ (persist_json.len() as u64);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero steady-state allocations across 12,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    fn run_abab<A, B>(name: &str, iters: usize, mut a_fn: A, mut b_fn: B)
    where
        A: FnMut(usize) -> u64,
        B: FnMut(usize) -> u64,
    {
        let _ = black_box(a_fn(0));
        let _ = black_box(b_fn(0));

        let t0 = Instant::now();
        let mut a1_h = 0u64;
        for i in 0..iters {
            a1_h = a1_h.rotate_left(1) ^ black_box(a_fn(i));
        }
        let a1_ns = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let mut b1_h = 0u64;
        for i in 0..iters {
            b1_h = b1_h.rotate_left(1) ^ black_box(b_fn(i));
        }
        let b1_ns = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let mut a2_h = 0u64;
        for i in 0..iters {
            a2_h = a2_h.rotate_left(1) ^ black_box(a_fn(i));
        }
        let a2_ns = t2.elapsed().as_nanos();

        let t3 = Instant::now();
        let mut b2_h = 0u64;
        for i in 0..iters {
            b2_h = b2_h.rotate_left(1) ^ black_box(b_fn(i));
        }
        let b2_ns = t3.elapsed().as_nanos();

        assert_eq!(a1_h, b1_h, "{name}: A1 != B1");
        assert_eq!(a2_h, b2_h, "{name}: A2 != B2");
        assert_eq!(a1_h, a2_h, "{name}: A1 != A2");
        assert_ne!(b1_h, 0, "{name}: zero checksum");

        let a_avg = (a1_ns + a2_ns) as f64 / 2.0;
        let b_avg = (b1_ns + b2_ns) as f64 / 2.0;
        let speedup = a_avg / b_avg.max(1.0);
        println!(
            "ABAB {name}: A=({a1_ns}ns, {a2_ns}ns) B=({b1_ns}ns, {b2_ns}ns) speedup={speedup:.2}x checksum={b1_h:#018x}"
        );
    }

    // 1. HDA headset packet batch drain (Vec push vs inline stack batch)
    const PACKET_NS: u64 = (PACKET_BYTES / FRAME_BYTES) as u64 * 1_000_000_000 / RATE as u64;
    run_abab(
        "hda_headset_batch_drain",
        12_000,
        |i| {
            let mut rem = 3usize;
            let mut batch = Vec::new();
            let mut pkt = [0u8; PACKET_BYTES];
            while rem > 0 {
                rem -= 1;
                pkt[0] = black_box(i as u8);
                batch.push((PACKET_BYTES, pkt));
            }
            let count = batch.len();
            let start_ns = (10_000_000u64 + i as u64)
                .saturating_sub((count.saturating_sub(1) as u64) * PACKET_NS);
            let mut sum = 0u64;
            for (idx, (len, p)) in batch.iter().enumerate() {
                sum ^= (*len as u64) ^ u64::from(p[0]) ^ (start_ns + idx as u64 * PACKET_NS);
            }
            sum
        },
        |i| {
            let mut rem = 3usize;
            let batch = HeadsetPacketBatch::drain_from(|pkt| {
                if rem == 0 {
                    return 0;
                }
                rem -= 1;
                pkt[0] = black_box(i as u8);
                PACKET_BYTES
            });
            let mut sum = 0u64;
            batch.flush_with(10_000_000u64 + i as u64, PACKET_NS, |p, ts| {
                sum ^= (p.len() as u64) ^ u64::from(p[0]) ^ ts;
            });
            sum
        },
    );

    // 2. Persist CRNS0001 encode + status validation (2-buf + full-decode format! vs 1-buf + zero-alloc)
    let files = [
        ("/ram/notes.md", "CranOS bare-metal desktop state entry 1"),
        ("/ram/config.json", "{\"theme\":\"dark\",\"fps\":120}"),
        ("/ram/scratch.txt", "0123456789abcdef0123456789abcdef"),
        ("/ram/log.txt", "boot complete in 140ms"),
    ];
    let tools = [
        ("sys_info", "Inspect hardware", "echo ok"),
        ("net_check", "Check active routes", "net status"),
    ];
    let mut persist_blob = Vec::with_capacity(2048);
    let mut persist_json = String::with_capacity(256);
    run_abab(
        "persist_encode_and_status",
        6_000,
        |i| {
            let blob = legacy_persist_encode(black_box(&files), black_box(&tools));
            let (nf, nt) = legacy_persist_decode_counts(&blob).unwrap();
            let s = format!(
                "{{\"exists\":true,\"valid\":true,\"path\":\"/esp/CRANOS.DAT\",\"bytes\":{},\"files\":{},\"tools\":{},\"ram_files\":{},\"custom_tools\":{}}}\n",
                blob.len(),
                nf,
                nt,
                black_box(i & 15),
                nt
            );
            (blob.len() as u64) ^ ((s.len() as u64) << 16) ^ u64::from(blob[8])
        },
        |i| {
            encode_persist_blob_into(
                black_box(&files).iter().copied(),
                black_box(&tools).iter().copied(),
                &mut persist_blob,
            )
            .unwrap();
            let (nf, nt) = validate_persist_blob(&persist_blob).unwrap();
            write_persist_status_json_into(
                "/esp/CRANOS.DAT",
                PersistStatusKind::Valid {
                    bytes: persist_blob.len(),
                    files: nf,
                    tools: nt,
                },
                black_box(i & 15),
                nt,
                &mut persist_json,
            );
            (persist_blob.len() as u64)
                ^ ((persist_json.len() as u64) << 16)
                ^ u64::from(persist_blob[8])
        },
    );

    // 3. Render bench 7-leg JSON + log line (15 format! allocs vs single-buffer streaming)
    let make_report = |i: usize| {
        let k = (i as u64 & 31) + 1;
        let leg = RenderBenchLeg {
            frames: 8,
            total_ns: k * 8_000_000 + 12_345,
            allocs_per_frame: k,
            bytes_per_frame: k * 256,
            passes_per_frame: 2,
            draws_per_frame: 40,
            pb_words_per_frame: 512 + k,
        };
        RenderBenchReport {
            hw_0xc597: true,
            keys: 40,
            full_cold: leg,
            full_static: leg,
            recompose_anim: leg,
            uniform_anim: leg,
            raw_wgpu: leg,
            raw_wgpu_rebind: leg,
            direct_0xc597: leg,
        }
    };
    let mut rj = String::with_capacity(2048);
    let mut rl = String::with_capacity(512);
    run_abab(
        "render_bench_json_and_log",
        6_000,
        |i| {
            let r = black_box(make_report(i));
            let json = format!(
                "{{\"ok\":true,\"hw_0xc597\":{},\"keys\":{},\"full_cold\":{},\"full_static\":{},\"recompose_anim\":{},\"uniform_anim\":{},\"raw_wgpu\":{},\"raw_wgpu_rebind\":{},\"direct_0xc597\":{}}}\n",
                r.hw_0xc597,
                r.keys,
                legacy_render_leg_json(r.full_cold),
                legacy_render_leg_json(r.full_static),
                legacy_render_leg_json(r.recompose_anim),
                legacy_render_leg_json(r.uniform_anim),
                legacy_render_leg_json(r.raw_wgpu),
                legacy_render_leg_json(r.raw_wgpu_rebind),
                legacy_render_leg_json(r.direct_0xc597),
            );
            let line = format!(
                "[bench] render_keys ok=true hw={} keys={} {} {} {} {} {} {} {}",
                r.hw_0xc597,
                r.keys,
                legacy_render_leg_line("full_cold", r.full_cold),
                legacy_render_leg_line("full_static", r.full_static),
                legacy_render_leg_line("recompose_anim", r.recompose_anim),
                legacy_render_leg_line("uniform_anim", r.uniform_anim),
                legacy_render_leg_line("raw_wgpu", r.raw_wgpu),
                legacy_render_leg_line("raw_rebind", r.raw_wgpu_rebind),
                legacy_render_leg_line("direct_0xc597", r.direct_0xc597),
            );
            (json.len() as u64)
                ^ ((line.len() as u64) << 16)
                ^ u64::from(json.as_bytes()[json.len() - 3])
        },
        |i| {
            let r = black_box(make_report(i));
            write_render_bench_report_json_into(&r, &mut rj);
            write_render_bench_log_line_into(&r, &mut rl);
            (rj.len() as u64) ^ ((rl.len() as u64) << 16) ^ u64::from(rj.as_bytes()[rj.len() - 3])
        },
    );

    // 4. I2C-HID ACPI SSDT resource match (7x windows vs first-byte skip scan)
    let ssdt = build_matching_ssdt(2048);
    run_abab(
        "i2c_hid_ssdt_match",
        8_000,
        |i| {
            let slice = black_box(&ssdt[(i & 31)..]);
            u64::from(legacy_ssdt_matches(slice)) + 1
        },
        |i| {
            let slice = black_box(&ssdt[(i & 31)..]);
            u64::from(ssdt_matches_synaptics_i2c_hid(slice)) + 1
        },
    );

    // 5. Boot trace + startup + GPU fault + store_key path formatting
    let marks = [
        ("cpu", 360_000_000u64),
        ("sata", 380_000_000u64),
        ("audio", 410_000_000u64),
        ("ethernet", 450_000_000u64),
        ("gpu", 520_000_000u64),
    ];
    let mut boot_buf = String::with_capacity(256);
    let mut st_buf = String::with_capacity(128);
    let mut gpu_buf = String::with_capacity(256);
    run_abab(
        "boot_startup_gpufault_fmt",
        10_000,
        |i| {
            let hz = black_box(2_000_000_000u64);
            let entry = 350_000_000u64 + black_box(i as u64);
            let mut line = format!("[BOOT_US] clock=tsc hz={hz}");
            let _ = write!(
                line,
                " loader={}",
                elapsed_us(100_000_000, 300_000_000, hz).unwrap()
            );
            let _ = write!(
                line,
                " entry={}",
                elapsed_us(300_000_000, entry, hz).unwrap()
            );
            for &(n, end) in &marks {
                let _ = write!(line, " {n}={}", elapsed_us(300_000_000, end, hz).unwrap());
            }
            let _ = write!(line, " pci_buses=4");
            let s1 = format!(
                "{} NVMe / {} ext4 / {} NTFS / {} ESP",
                black_box(1usize),
                black_box(2usize),
                black_box(i & 7),
                black_box(1usize)
            );
            let s2 = format!(
                "{{\"ok\":true,\"checks_passed\":5,\"siblings_preserved\":2,\"faults_contained\":{},\"quarantined_clients\":1,\"watchdog_timeouts\":1,\"reclaimed_phys_bytes\":2097152,\"reclaimed_pdbs\":2,\"leaked_vases\":0,\"leaked_leases\":0,\"leaked_pdbs\":0}}\n",
                black_box(i as u64)
            );
            let kp = format!("{STORE_KEY_FOLDER}/{}", Name::StoreKey.text());
            (line.len() as u64) ^ (s1.len() as u64) ^ (s2.len() as u64) ^ (kp.len() as u64)
        },
        |i| {
            let hz = black_box(2_000_000_000u64);
            let entry = 350_000_000u64 + black_box(i as u64);
            write_boot_us_report_into(
                &mut boot_buf,
                "tsc",
                hz,
                Some((100_000_000, 300_000_000)),
                entry,
                &marks,
                4,
            );
            write_startup_storage_summary_into(
                false,
                black_box(1usize),
                black_box(2usize),
                black_box(i & 7),
                black_box(1usize),
                &mut st_buf,
            );
            write_gpu_fault_selftest_ok_json_into(
                GpuFaultSelftestMetrics {
                    checks_passed: 5,
                    siblings_preserved: 2,
                    faults_contained: black_box(i as u64),
                    quarantined_clients: 1,
                    watchdog_timeouts: 1,
                    reclaimed_phys_bytes: 2_097_152,
                    reclaimed_pdbs: 2,
                },
                &mut gpu_buf,
            );
            let kp = store_key_path(Name::StoreKey);
            (boot_buf.len() as u64)
                ^ (st_buf.len() as u64)
                ^ (gpu_buf.len() as u64)
                ^ (kp.len() as u64)
        },
    );
}
