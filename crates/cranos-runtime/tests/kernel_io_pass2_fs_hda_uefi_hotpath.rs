use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::audio::gaps::Causes;
use cranos_runtime::audio::mixer::{ActiveSource, Source};
use cranos_runtime::compositor::PixelRect;
use cranos_runtime::fs_hotpath::{NtfsDataRun, decode_ntfs_data_runs_into};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    HdaContainerSourceSlots, HdaSynthVoiceKind, NtfsDataRunList, NtfsVbrGeometry, XhciDmaPageList,
    ax200_build_eth_frame_into, ax200_csr_int_valid, ax200_next_tx_seq, ax200_rx_eth_type,
    ax200_rx_rssi_dbm, decode_ntfs_data_runs_inline, ext4_bytes_to_string_lossy_zero_copy,
    ext4_is_gguf_filename, ext4_is_skipped_search_dir, ext4_is_valid_container_ident,
    ext4_parse_label_str, ext4_truncate_utf8_at_max, ext4_write_joined_components_into,
    ext4_write_joined_path_into, hda_classify_voice_token, hda_decode_pci_bdf, hda_soft_clip_s16le,
    hda_sort_pci_indices_analog_first, hda_state_label, hda_stream_valid_pcm_len,
    ntfs_index_block_count, ntfs_parse_vbr_geometry, stored_guest_hash_buf_cap,
    uefi_file_range_fits, uefi_sector_span, wgpu_host_back_slot, wgpu_host_clamp_surface_dims,
    wgpu_host_union_damage_rects, write_disk_no_stamp_err_into, write_ext4_grep_hit_line_into,
    write_ext4_grep_hits_summary_into, write_ext4_grep_zero_summary_into,
    write_stored_guest_proc_mismatch_err_into, write_wgpu_render_failed_err_into,
    write_win_not_closed_err_into, write_win_snapshot_error_into, xhci_collect_connected_ports,
    xhci_ep_dci, xhci_hub_port_changed, xhci_intr_interval,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::win_snapshot::WinSnapshotError;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                REALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn touch_tls() {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(false));
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    touch_tls();
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

#[inline]
fn fnv_step(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
    }
    acc.rotate_left(5)
}

#[inline]
fn next_xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn mk_active_guest(instance: u64, surface: u64) -> ActiveSource {
    ActiveSource {
        owner: Source::Guest(Binding { instance, surface }),
        gain_pct: 100,
        muted: false,
        queued_frames: 0,
        underruns: 0,
        causes: Causes::default(),
        dropped_frames: 0,
    }
}

fn mk_valid_vbr(
    bytes_per_sec: u16,
    secs_per_clus: u8,
    mft_lcn: u64,
    raw_mft_sz: i8,
    raw_idx_sz: i8,
) -> [u8; 512] {
    let mut vbr = [0u8; 512];
    vbr[3..11].copy_from_slice(b"NTFS    ");
    vbr[11..13].copy_from_slice(&bytes_per_sec.to_le_bytes());
    vbr[13] = secs_per_clus;
    vbr[48..56].copy_from_slice(&mft_lcn.to_le_bytes());
    vbr[64] = raw_mft_sz as u8;
    vbr[68] = raw_idx_sz as u8;
    vbr
}

// ============================================================================
// Domain 1: wifi/ax200.rs parity
// ============================================================================

#[test]
fn ax200_parity_rssi_eth_frame_seq_and_csr() {
    assert_eq!(ax200_rx_rssi_dbm(0, 0), -127);
    assert_eq!(ax200_rx_rssi_dbm(55, 0), -55);
    assert_eq!(ax200_rx_rssi_dbm(0, 48), -48);
    assert_eq!(ax200_rx_rssi_dbm(62, 41), -41);
    assert_eq!(ax200_rx_rssi_dbm(200, 180), -127);

    assert_eq!(ax200_rx_eth_type(&[]), None);
    assert_eq!(ax200_rx_eth_type(&[0x08]), None);
    assert_eq!(ax200_rx_eth_type(&[0x08, 0x00, 0x45]), Some(0x0800));
    assert_eq!(ax200_rx_eth_type(&[0x88, 0x8E, 0x02]), Some(0x888E));

    let mut frame = Vec::with_capacity(64);
    let (_, a, r, b) = measure_allocs(|| {
        ax200_build_eth_frame_into(
            [1, 2, 3, 4, 5, 6],
            [7, 8, 9, 10, 11, 12],
            &[0x08, 0x00, 0xAA, 0xBB],
            &mut frame,
        );
    });
    assert_eq!((a, r, b), (0, 0, 0));
    assert_eq!(
        frame,
        vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0x08, 0x00, 0xAA, 0xBB
        ]
    );

    assert_eq!(ax200_next_tx_seq(0), 1);
    assert_eq!(ax200_next_tx_seq(0x0FFF), 0);
    assert_eq!(ax200_next_tx_seq(u16::MAX), 0);

    assert!(!ax200_csr_int_valid(0));
    assert!(!ax200_csr_int_valid(0xFFFF_FFFF));
    assert!(!ax200_csr_int_valid(0xA5A5_A5A0));
    assert!(!ax200_csr_int_valid(0xA5A5_A5AF));
    assert!(ax200_csr_int_valid(0x0000_0001));
    assert!(ax200_csr_int_valid(0xA5A5_A5B0));
}

// ============================================================================
// Domain 2: xhci.rs parity
// ============================================================================

#[test]
fn xhci_parity_dma_page_list_inline_spill_and_usb_helpers() {
    let mut list = XhciDmaPageList::new();
    assert!(list.is_empty());
    assert!(list.is_inline());

    // 64 pages stay strictly on stack with (0, 0, 0) heap allocations.
    let (_, a, r, b) = measure_allocs(|| {
        for i in 0..64u64 {
            list.push(0x1000 * (i + 1));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0));
    assert_eq!(list.len(), 64);
    assert!(list.is_inline());
    assert_eq!(list.as_slice()[0], 0x1000);
    assert_eq!(list.as_slice()[63], 0x4_0000);

    // 65th page spills cleanly preserving all 64 prior elements.
    list.push(0x5_0000);
    assert!(!list.is_inline());
    assert_eq!(list.len(), 65);
    assert_eq!(list.as_slice()[0], 0x1000);
    assert_eq!(list.as_slice()[64], 0x5_0000);

    list.clear();
    assert!(list.is_empty());
    list.push(0x9000);
    assert_eq!(list.as_slice(), &[0x9000]);

    // Interrupt interval across LS/FS (speed 1..=2) and HS/SS (speed 3..=4).
    assert_eq!(xhci_intr_interval(1, 0), 3);
    assert_eq!(xhci_intr_interval(1, 1), 3);
    assert_eq!(xhci_intr_interval(2, 10), 7);
    assert_eq!(xhci_intr_interval(2, 255), 10);
    assert_eq!(xhci_intr_interval(3, 0), 0);
    assert_eq!(xhci_intr_interval(3, 4), 3);
    assert_eq!(xhci_intr_interval(4, 255), 15);

    assert_eq!(xhci_ep_dci(0x00), None);
    assert_eq!(xhci_ep_dci(0x80), None);
    assert_eq!(xhci_ep_dci(0x01), Some(2));
    assert_eq!(xhci_ep_dci(0x81), Some(3));
    assert_eq!(xhci_ep_dci(0x8F), Some(31));

    let bits = [0b0000_0101u8, 0b0000_0010u8];
    assert!(xhci_hub_port_changed(&bits, 0));
    assert!(!xhci_hub_port_changed(&bits, 1));
    assert!(xhci_hub_port_changed(&bits, 2));
    assert!(xhci_hub_port_changed(&bits, 9));
    assert!(!xhci_hub_port_changed(&bits, 64));

    let mut ports = Vec::with_capacity(8);
    let (_, a, r, b) = measure_allocs(|| {
        xhci_collect_connected_ports((1u64 << 1) | (1u64 << 4) | (1u64 << 12), &mut ports);
    });
    assert_eq!((a, r, b), (0, 0, 0));
    assert_eq!(ports, vec![1, 4, 12]);
}

// ============================================================================
// Domain 3: ext4.rs parity
// ============================================================================

#[test]
fn ext4_parity_grep_join_utf8_and_classifiers() {
    assert!(!ext4_is_gguf_filename(".gguf"));
    assert!(ext4_is_gguf_filename("a.gguf"));
    assert!(ext4_is_gguf_filename("Qwen4-35B.GGUF"));
    assert!(!ext4_is_gguf_filename("model.bin"));
    assert!(ext4_is_gguf_filename("日本語.gguf"));

    assert!(ext4_is_skipped_search_dir(".git"));
    assert!(ext4_is_skipped_search_dir("target"));
    assert!(ext4_is_skipped_search_dir("node_modules"));
    assert!(!ext4_is_skipped_search_dir("src"));

    assert!(ext4_is_valid_container_ident("firefox-esr_1"));
    assert!(!ext4_is_valid_container_ident(""));
    assert!(!ext4_is_valid_container_ident("-leading-dash"));
    assert!(!ext4_is_valid_container_ident("bad/slash"));
    assert!(!ext4_is_valid_container_ident(&"a".repeat(49)));
    assert!(ext4_is_valid_container_ident(&"a".repeat(48)));

    let mut sb = [0u8; 1024];
    sb[0x78..0x78 + 11].copy_from_slice(b" CranOS \0xx");
    assert_eq!(ext4_parse_label_str(&sb), "CranOS");

    // Zero-copy valid UTF-8 conversion reuses Vec buffer pointer with 0 allocations.
    let raw_ok = Vec::from(&b"hello-ext4-open-file\n"[..]);
    let orig_ptr = raw_ok.as_ptr();
    let (s, a, r, b) = measure_allocs(|| ext4_bytes_to_string_lossy_zero_copy(raw_ok));
    assert_eq!((a, r, b), (0, 0, 0));
    assert_eq!(s.as_ptr(), orig_ptr);
    assert_eq!(s, "hello-ext4-open-file\n");

    // Invalid UTF-8 matches String::from_utf8_lossy bit-exact.
    let bad = b"ok\xFFmid\xC3\x28end\xF0\x90\x80";
    assert_eq!(
        ext4_bytes_to_string_lossy_zero_copy(bad.to_vec()),
        String::from_utf8_lossy(bad).into_owned()
    );

    assert_eq!(ext4_truncate_utf8_at_max("abcdef", 10), "abcdef");
    assert_eq!(ext4_truncate_utf8_at_max("abcdef", 3), "abc");
    assert_eq!(ext4_truncate_utf8_at_max("café", 4), "caf");
    assert_eq!(ext4_truncate_utf8_at_max("café", 5), "café");

    let mut buf = String::with_capacity(128);
    ext4_write_joined_path_into("/", "etc", false, &mut buf);
    assert_eq!(buf, "/etc");
    ext4_write_joined_path_into("/", "etc", true, &mut buf);
    assert_eq!(buf, "/etc/");
    ext4_write_joined_path_into("/home/user", "docs", true, &mut buf);
    assert_eq!(buf, "/home/user/docs/");

    ext4_write_joined_components_into(&[], &mut buf);
    assert_eq!(buf, "/");
    ext4_write_joined_components_into(
        &[String::from("cranos"), String::from("snapshots.img")],
        &mut buf,
    );
    assert_eq!(buf, "/cranos/snapshots.img");

    buf.clear();
    write_ext4_grep_hit_line_into(&mut buf, "/", "boot.log", 7, "nvme ok");
    assert_eq!(buf, "/boot.log:7: nvme ok\n");
    buf.clear();
    write_ext4_grep_hit_line_into(&mut buf, "/var/log", "kern.log", 42, "ready");
    assert_eq!(buf, "/var/log/kern.log:42: ready\n");

    buf.clear();
    write_ext4_grep_zero_summary_into(&mut buf, "panic", "/var/log", 19);
    assert_eq!(
        buf,
        "0 matches for 'panic' under /var/log (scanned 19 files)"
    );

    buf.clear();
    write_ext4_grep_hits_summary_into(&mut buf, 3, 19);
    assert_eq!(buf, "(3 match(es) across 19 scanned files)");
}

// ============================================================================
// Domain 4: ntfs.rs parity
// ============================================================================

#[test]
fn ntfs_parity_inline_data_runs_vbr_and_index_blocks() {
    // Encoded NTFS data runs:
    // Run 1: header 0x11 (len_sz=1, off_sz=1), len=4, off=+10 -> lcn=Some(10), clusters=4
    // Run 2: header 0x01 (len_sz=1, off_sz=0), len=2         -> sparse lcn=None, clusters=2
    // Run 3: header 0x11 (len_sz=1, off_sz=1), len=3, off=+5  -> lcn=Some(15), clusters=3
    // Terminator: 0x00
    let run_bytes = [0x11, 4, 10, 0x01, 2, 0x11, 3, 5, 0x00];
    let mut legacy_runs = Vec::new();
    decode_ntfs_data_runs_into(&run_bytes, &mut legacy_runs);

    let mut inline_runs = NtfsDataRunList::new();
    let (_, a, r, b) = measure_allocs(|| {
        decode_ntfs_data_runs_inline(&run_bytes, &mut inline_runs);
    });
    assert_eq!((a, r, b), (0, 0, 0));
    assert!(inline_runs.is_inline());
    assert_eq!(inline_runs.as_slice(), legacy_runs.as_slice());

    // Exact 32-run boundary stays inline with 0 heap allocations; 33rd spills cleanly.
    inline_runs.clear();
    let (_, a, r, b) = measure_allocs(|| {
        for i in 0..32u64 {
            inline_runs.push(NtfsDataRun {
                lcn: Some(100 + i * 2),
                clusters: 2,
            });
        }
    });
    assert_eq!((a, r, b), (0, 0, 0));
    assert!(inline_runs.is_inline());
    assert_eq!(inline_runs.len(), 32);

    inline_runs.push(NtfsDataRun {
        lcn: Some(999),
        clusters: 5,
    });
    assert!(!inline_runs.is_inline());
    assert_eq!(inline_runs.len(), 33);
    assert_eq!(inline_runs.as_slice()[32].lcn, Some(999));

    // VBR geometry: negative log2 (-10 => 1024 B) and positive cluster counts.
    let vbr_std = mk_valid_vbr(512, 8, 786_432, -10, 1);
    assert_eq!(
        ntfs_parse_vbr_geometry(&vbr_std),
        Some(NtfsVbrGeometry {
            cluster_size: 4096,
            mft_lcn: 786_432,
            mft_record_size: 1024,
            index_block_size: 4096,
        })
    );
    let vbr_bad_magic = [0u8; 512];
    assert_eq!(ntfs_parse_vbr_geometry(&vbr_bad_magic), None);
    let vbr_zero_mft = mk_valid_vbr(512, 8, 0, -10, 1);
    assert_eq!(ntfs_parse_vbr_geometry(&vbr_zero_mft), None);
    let vbr_bad_bps = mk_valid_vbr(300, 8, 10, -10, 1);
    assert_eq!(ntfs_parse_vbr_geometry(&vbr_bad_bps), None);

    assert_eq!(ntfs_index_block_count(&legacy_runs, 4096, 0, 4096, 512), 9);
    assert_eq!(
        ntfs_index_block_count(&legacy_runs, 4096, 16384, 4096, 512),
        4
    );
    assert_eq!(ntfs_index_block_count(&legacy_runs, 4096, 0, 0, 512), 0);
}

// ============================================================================
// Domain 5: hda.rs & hda/stream.rs parity
// ============================================================================

#[test]
fn hda_and_stream_parity_synth_pci_sort_and_container_slots() {
    assert_eq!(hda_classify_voice_token(""), HdaSynthVoiceKind::Rest);
    assert_eq!(hda_classify_voice_token("rest"), HdaSynthVoiceKind::Rest);
    assert_eq!(hda_classify_voice_token("-"), HdaSynthVoiceKind::Rest);
    assert_eq!(hda_classify_voice_token("bd"), HdaSynthVoiceKind::Kick);
    assert_eq!(hda_classify_voice_token("SNARE"), HdaSynthVoiceKind::Snare);
    assert_eq!(hda_classify_voice_token("hh"), HdaSynthVoiceKind::HiHat);
    assert_eq!(hda_classify_voice_token("clap"), HdaSynthVoiceKind::Clap);
    assert_eq!(hda_classify_voice_token("TOM"), HdaSynthVoiceKind::Tom);
    assert_eq!(hda_classify_voice_token("C#4"), HdaSynthVoiceKind::Note);

    assert_eq!(hda_soft_clip_s16le(0.0, 10000.0), 0);
    assert_eq!(hda_soft_clip_s16le(0.5, 10000.0), 5000);
    assert_eq!(hda_soft_clip_s16le(100.0, 40000.0), 30000);
    assert_eq!(hda_soft_clip_s16le(-100.0, 40000.0), -30000);
    assert_eq!(hda_soft_clip_s16le(f64::NAN, 10000.0), 0);
    assert_eq!(hda_soft_clip_s16le(f64::INFINITY, 10000.0), 0);

    assert_eq!(hda_state_label(false, false, false), "none");
    assert_eq!(hda_state_label(true, false, false), "lost");
    assert_eq!(hda_state_label(true, true, true), "playing");
    assert_eq!(hda_state_label(true, true, false), "idle");

    assert_eq!(hda_decode_pci_bdf(false, 0x0001_0203), None);
    assert_eq!(hda_decode_pci_bdf(true, 0xFF01_0203), None);
    assert_eq!(hda_decode_pci_bdf(true, 0x0001_0203), Some((1, 2, 3)));

    let is_nvidia = [true, false, true, false, false];
    let mut order = [0, 1, 2, 3, 4];
    hda_sort_pci_indices_analog_first(&is_nvidia, &mut order);
    assert_eq!(order, [1, 3, 4, 0, 2]);

    assert!(!hda_stream_valid_pcm_len(0, 4));
    assert!(!hda_stream_valid_pcm_len(6, 4));
    assert!(!hda_stream_valid_pcm_len(8, 0));
    assert!(hda_stream_valid_pcm_len(1920, 4));

    let mut active = Vec::new();
    for i in 0..16u64 {
        active.push(mk_active_guest(i, 77));
    }
    active.push(mk_active_guest(99, 88));

    let mut slots = HdaContainerSourceSlots::new();
    let (matched, a, r, b) = measure_allocs(|| slots.collect_for_surface(&active, 77));
    assert_eq!((a, r, b), (0, 0, 0));
    assert_eq!(matched, 16);
    assert_eq!(slots.len(), 16);
    let mut seen = 0usize;
    slots.for_each(|_| seen += 1);
    assert_eq!(seen, 16);

    // 17th matching guest spills cleanly without losing order.
    active.push(mk_active_guest(100, 77));
    assert_eq!(slots.collect_for_surface(&active, 77), 17);
    let mut ids = Vec::new();
    slots.for_each(|src| {
        if let Source::Guest(b) = src {
            ids.push(b.instance);
        }
    });
    assert_eq!(ids.len(), 17);
    assert_eq!(ids[16], 100);
}

// ============================================================================
// Domain 6: svm_uefi/stored.rs parity (all 14 WinSnapshotError variants)
// ============================================================================

#[test]
fn svm_uefi_stored_parity_all_14_win_snapshot_errors_and_helpers() {
    let mut buf = String::with_capacity(128);
    write_stored_guest_proc_mismatch_err_into(&mut buf, 8);
    assert_eq!(buf, "the stored one has another number of processors: 8");

    write_disk_no_stamp_err_into(&mut buf, "vol0:/win11.img", "I/O error");
    assert_eq!(buf, "the disk vol0:/win11.img has no stamp: I/O error");

    assert_eq!(
        stored_guest_hash_buf_cap(1024, 8, 500),
        (1024 + 8) * 32 + 500 * 40
    );

    let all_errors = [
        WinSnapshotError::Codec("truncated header"),
        WinSnapshotError::FirmwareMismatch,
        WinSnapshotError::DiskRevisionMismatch,
        WinSnapshotError::DiskSizeMismatch,
        WinSnapshotError::MemorySizeMismatch,
        WinSnapshotError::LayoutVersionMismatch,
        WinSnapshotError::OriginPolicyRejected,
        WinSnapshotError::NotShareableTemplate,
        WinSnapshotError::EncryptionRequired,
        WinSnapshotError::ChecksumMismatch("RAM chunk"),
        WinSnapshotError::NoValidSnapshot,
        WinSnapshotError::InsufficientStoreSpace,
        WinSnapshotError::BlockIo("NVMe reset"),
        WinSnapshotError::Cancelled,
    ];
    for err in &all_errors {
        write_win_snapshot_error_into(&mut buf, err);
        assert_eq!(
            buf,
            format!("{err}"),
            "WinSnapshotError mismatch for {err:?}"
        );
    }
}

// ============================================================================
// Domain 7: svm_uefi/settings.rs parity
// ============================================================================

#[test]
fn svm_uefi_settings_parity_sector_span_range_and_err() {
    assert_eq!(uefi_sector_span(0, 512, 0), None);
    assert_eq!(uefi_sector_span(0, 512, 512), Some((0, 0, 512)));
    assert_eq!(uefi_sector_span(100, 500, 512), Some((0, 100, 1024)));
    assert_eq!(uefi_sector_span(1024 + 12, 4, 512), Some((2, 12, 512)));
    assert_eq!(uefi_sector_span(512, usize::MAX, 512), None);

    assert!(uefi_file_range_fits(0, 4096, 4096));
    assert!(!uefi_file_range_fits(1, 4096, 4096));
    assert!(!uefi_file_range_fits(u64::MAX, 1, u64::MAX));

    let mut buf = String::with_capacity(96);
    write_win_not_closed_err_into(&mut buf, "fast startup enabled");
    assert_eq!(
        buf,
        "Windows was not shut down completely. fast startup enabled"
    );
}

// ============================================================================
// Domain 8: wgpu_host.rs parity
// ============================================================================

#[test]
fn wgpu_host_parity_dims_slot_damage_and_debug_err() {
    assert_eq!(wgpu_host_clamp_surface_dims(0, 0), (1, 1));
    assert_eq!(wgpu_host_clamp_surface_dims(1920, 1080), (1920, 1080));
    assert_eq!(wgpu_host_clamp_surface_dims(8192, 5000), (4096, 4096));

    assert_eq!(wgpu_host_back_slot(0, 0), 0);
    assert_eq!(wgpu_host_back_slot(0, 2), 1);
    assert_eq!(wgpu_host_back_slot(1, 2), 0);
    assert_eq!(wgpu_host_back_slot(u64::MAX, 2), 0);

    assert_eq!(wgpu_host_union_damage_rects(&[], 1920, 1080), None);
    assert_eq!(
        wgpu_host_union_damage_rects(&[[10, 20, 100, 50], [80, 40, 100, 60]], 1920, 1080),
        Some(PixelRect::new(10, 20, 170, 80))
    );

    let samples = [
        "",
        "device lost",
        "couldn't map \"surface\" \\ path\nline2\t\x00\x07",
        "single'quote and 日本語",
    ];
    let mut buf = String::with_capacity(128);
    for inner in samples {
        write_wgpu_render_failed_err_into(&mut buf, inner);
        assert_eq!(
            buf,
            format!("WgpuRenderer::render failed: Wgpu({inner:?})"),
            "inner={inner:?}"
        );
    }
}

// ============================================================================
// Adversarial fail-closed probe suite (750 probes, 0 panics)
// ============================================================================

#[test]
fn adversarial_750_fail_closed_probes() {
    let mut seed = 0x5EED_2860_DEAD_BEEFu64;
    let mut str_buf = String::with_capacity(256);
    let mut dma_list = XhciDmaPageList::new();
    let mut run_list = NtfsDataRunList::new();
    let mut ports = Vec::with_capacity(64);
    let mut eth_frame = Vec::with_capacity(128);
    let mut vbr = [0u8; 512];
    let mut completed = 0usize;

    for i in 0..750usize {
        let r0 = next_xorshift(&mut seed);
        let r1 = next_xorshift(&mut seed);
        let r2 = next_xorshift(&mut seed);
        let b0 = r0.to_le_bytes();
        let b1 = r1.to_le_bytes();

        // 1. AX200 RX/TX edge probes.
        let rssi = ax200_rx_rssi_dbm(b0[0], b0[1]);
        assert!((-127..=0).contains(&rssi));
        let _ = ax200_rx_eth_type(&b0[..(i % 8)]);
        ax200_build_eth_frame_into(
            [b0[0], b0[1], b0[2], b0[3], b0[4], b0[5]],
            [b1[0], b1[1], b1[2], b1[3], b1[4], b1[5]],
            &b0[..(i % 8)],
            &mut eth_frame,
        );
        assert_eq!(eth_frame.len(), 12 + (i % 8));
        assert!(ax200_next_tx_seq(r0 as u16) < 4096);
        let _ = ax200_csr_int_valid(r0 as u32);

        // 2. xHCI DMA list, DCI, interval, port masks.
        dma_list.clear();
        for k in 0..(i % 12) {
            dma_list.push(r0.wrapping_add((k as u64) * 4096));
        }
        assert_eq!(dma_list.len(), i % 12);
        let iv = xhci_intr_interval((r0 % 6) as u32, b0[2]);
        assert!(iv <= 15);
        if let Some(dci) = xhci_ep_dci(b0[3]) {
            assert!((2..32).contains(&dci));
        }
        let _ = xhci_hub_port_changed(&b0, (r1 % 96) as usize);
        xhci_collect_connected_ports(r0, &mut ports);
        assert_eq!(ports.len(), r0.count_ones() as usize);

        // 3. ext4 truncation & grep/path safety.
        let sample = "café-日本語-🦀-line";
        let trunc = ext4_truncate_utf8_at_max(sample, i % 32);
        assert!(trunc.len() <= (i % 32));
        assert!(sample.starts_with(trunc));
        let _ = ext4_is_gguf_filename(trunc);
        let _ = ext4_is_valid_container_ident(trunc);

        // 4. NTFS random runlists & VBR fuzzing.
        run_list.clear();
        decode_ntfs_data_runs_inline(&b0, &mut run_list);
        vbr[0..8].copy_from_slice(&b0);
        vbr[8..16].copy_from_slice(&b1);
        vbr[48..56].copy_from_slice(&r2.to_le_bytes());
        vbr[64] = b0[6];
        vbr[68] = b0[7];
        if let Some(g) = ntfs_parse_vbr_geometry(&vbr) {
            assert!((512..=16384).contains(&g.mft_record_size));
            assert!((512..=65536).contains(&g.index_block_size));
        }
        let _ = ntfs_index_block_count(
            run_list.as_slice(),
            (r0 & 0x3FFF) as usize,
            r1,
            (r2 & 0x3FFF) as usize,
            512,
        );

        // 5. HDA soft clip NaN/Inf & PCI sort.
        let s = hda_soft_clip_s16le(f64::from_bits(r0), f64::from_bits(r1));
        assert!((-30000..=30000).contains(&s));
        let _ = hda_decode_pci_bdf((i & 1) == 0, r0 as u32);
        let _ = hda_stream_valid_pcm_len((r0 & 0xFFF) as usize, (r1 & 7) as usize);

        // 6. UEFI sector span & range overflow safety.
        let sec = if i % 5 == 0 { 0 } else { 512 };
        let len = if i % 7 == 0 {
            usize::MAX
        } else {
            (r1 & 0x3FFF) as usize
        };
        if let Some((_, skip, aligned)) = uefi_sector_span(r0, len, sec) {
            assert!(aligned >= skip + len);
            assert_eq!(aligned % (sec as usize), 0);
        }
        let _ = uefi_file_range_fits(r0, len, r2);

        // 7. WGPU clamping, damage union, debug error escaping.
        let (cw, ch) = wgpu_host_clamp_surface_dims(r0 as u32, r1 as u32);
        assert!((1..=4096).contains(&cw) && (1..=4096).contains(&ch));
        let _ = wgpu_host_back_slot(r0, i % 4);
        let _ = wgpu_host_union_damage_rects(
            &[[r0 as u32, r1 as u32, r2 as u32, (r0 >> 32) as u32]],
            cw,
            ch,
        );
        write_wgpu_render_failed_err_into(&mut str_buf, trunc);
        assert!(str_buf.starts_with("WgpuRenderer::render failed: Wgpu(\""));

        completed += 1;
    }
    assert_eq!(completed, 750);
}

// ============================================================================
// Steady-state (0, 0, 0) allocation canary across 12,000 multi-domain cycles
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_12000_cycles() {
    let mut str_buf = String::with_capacity(512);
    let mut dma_list = XhciDmaPageList::new();
    let mut run_list = NtfsDataRunList::new();
    let mut eth_frame = Vec::with_capacity(64);
    let mut ports = Vec::with_capacity(16);
    let mut slots = HdaContainerSourceSlots::new();
    let active = [
        mk_active_guest(1, 42),
        mk_active_guest(2, 99),
        mk_active_guest(3, 42),
    ];
    let run_bytes = [0x11, 4, 10, 0x01, 2, 0x11, 3, 5, 0x00];
    let vbr = mk_valid_vbr(512, 8, 786_432, -10, 1);
    let snap_err = WinSnapshotError::ChecksumMismatch("RAM chunk");
    let mut pci_order = [0usize, 1, 2, 3];
    let is_nv = [true, false, true, false];

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..12_000usize {
            // Domain 1: AX200
            ax200_build_eth_frame_into(
                [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, (i & 0xFF) as u8],
                [1, 2, 3, 4, 5, 6],
                &[0x08, 0x00, 0x45, 0x00, 0x00, 0x20],
                &mut eth_frame,
            );
            acc = fnv_step(acc, &eth_frame);
            acc ^= u64::from(ax200_rx_rssi_dbm(52, 48) as u8);

            // Domain 2: xHCI
            dma_list.clear();
            dma_list.push(0x2000_0000 + ((i & 63) as u64) * 4096);
            dma_list.push(0x2001_0000);
            acc ^= dma_list.as_slice()[0];
            xhci_collect_connected_ports(0b1010_0110, &mut ports);
            acc = fnv_step(acc, &ports);

            // Domain 3: ext4
            ext4_write_joined_path_into("/var/log", "boot.log", false, &mut str_buf);
            acc = fnv_step(acc, str_buf.as_bytes());
            str_buf.clear();
            write_ext4_grep_hit_line_into(&mut str_buf, "/var/log", "boot.log", i + 1, "ready");
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 4: NTFS
            run_list.clear();
            decode_ntfs_data_runs_inline(&run_bytes, &mut run_list);
            let blocks = ntfs_index_block_count(run_list.as_slice(), 4096, 16384, 4096, 512);
            let geom = ntfs_parse_vbr_geometry(&vbr).unwrap();
            acc ^= (blocks as u64) ^ (geom.cluster_size as u64);

            // Domain 5: HDA & stream
            pci_order = [0, 1, 2, 3];
            hda_sort_pci_indices_analog_first(&is_nv, &mut pci_order);
            acc ^= pci_order[0] as u64;
            let matched = slots.collect_for_surface(&active, 42);
            acc ^= matched as u64;
            acc ^= u64::from(hda_soft_clip_s16le(0.75, 19500.0) as u16);

            // Domain 6: svm_uefi/stored
            write_stored_guest_proc_mismatch_err_into(&mut str_buf, 4);
            acc = fnv_step(acc, str_buf.as_bytes());
            write_win_snapshot_error_into(&mut str_buf, &snap_err);
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 7: svm_uefi/settings
            let (sec, skip, aligned) = uefi_sector_span(512 + (i & 255) as u64, 64, 512).unwrap();
            acc ^= sec ^ (skip as u64) ^ (aligned as u64);
            write_win_not_closed_err_into(&mut str_buf, "hiberfil active");
            acc = fnv_step(acc, str_buf.as_bytes());

            // Domain 8: wgpu_host
            let dmg =
                wgpu_host_union_damage_rects(&[[0, 0, 320, 200], [100, 100, 400, 300]], 1920, 1080);
            acc ^= u64::from(dmg.unwrap().width);
            write_wgpu_render_failed_err_into(&mut str_buf, "surface lost");
            acc = fnv_step(acc, str_buf.as_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero steady-state allocations across 12,000 cycles"
    );
}

// ============================================================================
// 5 Paired ABAB Benchmarks (A-B-A-B alternating, runtime black_box inputs)
// ============================================================================

struct BenchRow {
    name: &'static str,
    iters: usize,
    legacy_us: f64,
    fast_us: f64,
    legacy_allocs: usize,
    legacy_bytes: usize,
    fast_allocs: usize,
    fast_bytes: usize,
}

fn run_abab(
    name: &'static str,
    iters: usize,
    mut legacy: impl FnMut(usize) -> u64,
    mut fast: impl FnMut(usize) -> u64,
) -> BenchRow {
    let w_leg = black_box(legacy(64));
    let w_fast = black_box(fast(64));
    assert_eq!(w_leg, w_fast, "warmup checksum mismatch for {name}");
    assert_ne!(w_leg, 0, "warmup checksum must be non-zero for {name}");

    let (m_leg, leg_a, leg_r, leg_b) = measure_allocs(|| legacy(iters));
    let (m_fast, fast_a, fast_r, fast_b) = measure_allocs(|| fast(iters));
    assert_eq!(m_leg, m_fast, "alloc-pass checksum mismatch for {name}");
    assert_eq!(
        (fast_a, fast_r, fast_b),
        (0, 0, 0),
        "fast path allocated in {name}: allocs={fast_a} reallocs={fast_r} bytes={fast_b}"
    );

    let mut leg_ns = 0u128;
    let mut fast_ns = 0u128;
    for round in 0..2 {
        let t0 = Instant::now();
        let s_leg = black_box(legacy(iters));
        leg_ns += t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let s_fast = black_box(fast(iters));
        fast_ns += t1.elapsed().as_nanos();

        assert_eq!(s_leg, s_fast, "round {round} checksum mismatch for {name}");
    }

    BenchRow {
        name,
        iters,
        legacy_us: (leg_ns as f64) / 2_000.0,
        fast_us: (fast_ns as f64) / 2_000.0,
        legacy_allocs: leg_a + leg_r,
        legacy_bytes: leg_b,
        fast_allocs: fast_a + fast_r,
        fast_bytes: fast_b,
    }
}

#[test]
fn paired_abab_release_benchmarks() {
    let iters = if cfg!(debug_assertions) {
        1_000
    } else {
        20_000
    };

    // 1. ntfs_inline_data_runs_and_vbr_geom
    let run_inputs: [&[u8]; 4] = black_box([
        &[0x11, 4, 10, 0x01, 2, 0x11, 3, 5, 0x00],
        &[0x21, 8, 0x20, 0x01, 0x11, 6, 4, 0x11, 2, 9, 0x00],
        &[0x11, 16, 40, 0x11, 12, 12, 0x01, 1, 0x11, 5, 3, 0x00],
        &[0x11, 1, 7, 0x11, 2, 3, 0x11, 4, 5, 0x11, 8, 9, 0x00],
    ]);
    let vbr_in = black_box(mk_valid_vbr(512, 8, 786_432, -10, 1));
    let mut inline_runs = NtfsDataRunList::new();
    let r1 = run_abab(
        "ntfs_inline_data_runs_and_vbr_geom",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let mut runs = Vec::new();
                decode_ntfs_data_runs_into(run_inputs[i & 3], &mut runs);
                let g = ntfs_parse_vbr_geometry(&vbr_in).unwrap();
                let blocks =
                    ntfs_index_block_count(&runs, g.cluster_size, 0, g.index_block_size, 512);
                acc = fnv_step(acc, &(blocks as u64).to_le_bytes());
                acc = fnv_step(acc, &(runs.len() as u64).to_le_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                inline_runs.clear();
                decode_ntfs_data_runs_inline(run_inputs[i & 3], &mut inline_runs);
                let g = ntfs_parse_vbr_geometry(&vbr_in).unwrap();
                let blocks = ntfs_index_block_count(
                    inline_runs.as_slice(),
                    g.cluster_size,
                    0,
                    g.index_block_size,
                    512,
                );
                acc = fnv_step(acc, &(blocks as u64).to_le_bytes());
                acc = fnv_step(acc, &(inline_runs.len() as u64).to_le_bytes());
            }
            acc
        },
    );

    // 2. xhci_inline_dma_pages_and_port_mask
    let page_counts = black_box([5usize, 9, 13, 17]);
    let masks = black_box([0b1010_0110u64, 0x00FF_0002, 0x0001_5554, 0x0F0F_0010]);
    let mut dma_list = XhciDmaPageList::new();
    let mut ports_buf = Vec::with_capacity(64);
    let r2 = run_abab(
        "xhci_inline_dma_pages_and_port_mask",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let cnt = page_counts[i & 3];
                let mut pages = Vec::new();
                for k in 0..cnt {
                    pages.push(0x4000_0000u64 + ((k as u64) << 12));
                }
                let mut m = masks[i & 3];
                let mut connected = Vec::with_capacity(m.count_ones() as usize);
                while m != 0 {
                    let p = m.trailing_zeros() as u8;
                    m &= m - 1;
                    connected.push(p);
                }
                acc = fnv_step(acc, &pages[cnt - 1].to_le_bytes());
                acc = fnv_step(acc, &connected);
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let cnt = page_counts[i & 3];
                dma_list.clear();
                for k in 0..cnt {
                    dma_list.push(0x4000_0000u64 + ((k as u64) << 12));
                }
                xhci_collect_connected_ports(masks[i & 3], &mut ports_buf);
                acc = fnv_step(acc, &dma_list.as_slice()[cnt - 1].to_le_bytes());
                acc = fnv_step(acc, &ports_buf);
            }
            acc
        },
    );

    // 3. uefi_settings_stack_sector_and_errs
    let snap_errs = [
        WinSnapshotError::DiskRevisionMismatch,
        WinSnapshotError::ChecksumMismatch("RAM chunk"),
        WinSnapshotError::BlockIo("NVMe timeout"),
        WinSnapshotError::NotShareableTemplate,
    ];
    let offsets = black_box([0u64, 128, 512 + 44, 2048 + 300]);
    let mut err_buf = String::with_capacity(128);
    let r3 = run_abab(
        "uefi_settings_stack_sector_and_errs",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let at = offsets[i & 3];
                let skip = (at % 512) as usize;
                let bytes = (skip + 64).next_multiple_of(512);
                let mut sectors = vec![0u8; bytes];
                sectors[skip] = (i & 0xFF) as u8;
                let e1 = format!(
                    "Windows was not shut down completely. {}",
                    "hiberfil active"
                );
                let e2 = format!(
                    "the stored one has another number of processors: {}",
                    4 + (i & 3)
                );
                let e3 = snap_errs[i & 3].to_string();
                acc = fnv_step(acc, &sectors[skip..skip + 64]);
                acc = fnv_step(acc, e1.as_bytes());
                acc = fnv_step(acc, e2.as_bytes());
                acc = fnv_step(acc, e3.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            let mut stack = [0u8; 4096];
            for i in 0..n {
                let at = offsets[i & 3];
                let (_, skip, bytes) = uefi_sector_span(at, 64, 512).unwrap();
                let sectors = &mut stack[..bytes];
                sectors.fill(0);
                sectors[skip] = (i & 0xFF) as u8;
                acc = fnv_step(acc, &sectors[skip..skip + 64]);
                write_win_not_closed_err_into(&mut err_buf, "hiberfil active");
                acc = fnv_step(acc, err_buf.as_bytes());
                write_stored_guest_proc_mismatch_err_into(&mut err_buf, 4 + (i & 3));
                acc = fnv_step(acc, err_buf.as_bytes());
                write_win_snapshot_error_into(&mut err_buf, &snap_errs[i & 3]);
                acc = fnv_step(acc, err_buf.as_bytes());
            }
            acc
        },
    );

    // 4. ext4_grep_lines_paths_and_labels
    let dirs = black_box(["/", "/var/log", "/etc/systemd", "/home/user"]);
    let files = black_box(["boot.log", "kernel.log", "resolved.conf", "notes.txt"]);
    let snippet_in = black_box("nvme controller ready");
    let mut grep_buf = String::with_capacity(256);
    let mut path_buf = String::with_capacity(64);
    let r4 = run_abab(
        "ext4_grep_lines_paths_and_labels",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let d = dirs[i & 3];
                let f = files[i & 3];
                let mut full = String::with_capacity(d.len() + f.len() + 2);
                if d != "/" {
                    full.push_str(d);
                }
                full.push('/');
                full.push_str(f);
                let mut out = String::with_capacity(128);
                if d != "/" {
                    out.push_str(d);
                }
                let _ = writeln!(out, "/{}:{}: {}", f, i + 1, snippet_in);
                let _ = write!(
                    out,
                    "({} match(es) across {} scanned files)",
                    1 + (i & 7),
                    16
                );
                acc = fnv_step(acc, full.as_bytes());
                acc = fnv_step(acc, out.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let d = dirs[i & 3];
                let f = files[i & 3];
                ext4_write_joined_path_into(d, f, false, &mut path_buf);
                grep_buf.clear();
                write_ext4_grep_hit_line_into(&mut grep_buf, d, f, i + 1, snippet_in);
                write_ext4_grep_hits_summary_into(&mut grep_buf, 1 + (i & 7), 16);
                acc = fnv_step(acc, path_buf.as_bytes());
                acc = fnv_step(acc, grep_buf.as_bytes());
            }
            acc
        },
    );

    // 5. hda_slots_ax200_eth_and_wgpu_err
    let active = [
        mk_active_guest(1, 10),
        mk_active_guest(2, 20),
        mk_active_guest(3, 10),
        mk_active_guest(4, 10),
    ];
    let payloads: [&[u8]; 4] = black_box([
        &[0x08, 0x00, 0x45, 0x00, 0x00, 0x3C, 0x1C, 0x46],
        &[0x08, 0x06, 0x00, 0x01, 0x08, 0x00, 0x06, 0x04],
        &[0x86, 0xDD, 0x60, 0x00, 0x00, 0x00, 0x00, 0x10],
        &[0x08, 0x00, 0x45, 0x00, 0x05, 0xDC, 0xAB, 0xCD],
    ]);
    let wgpu_msgs = black_box([
        "surface lost",
        "queue busy",
        "command encoder failed: \"timeout\"",
        "adapter unavailable",
    ]);
    let mut eth_buf = Vec::with_capacity(64);
    let mut wgpu_err = String::with_capacity(128);
    let mut hda_slots = HdaContainerSourceSlots::new();
    let r5 = run_abab(
        "hda_slots_ax200_eth_and_wgpu_err",
        iters,
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let p = payloads[i & 3];
                let mut frame = Vec::with_capacity(12 + p.len());
                frame.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
                frame.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
                frame.extend_from_slice(p);
                let matched: Vec<Source> = active
                    .iter()
                    .filter_map(|s| match s.owner {
                        Source::Guest(b) if b.surface == 10 => Some(s.owner),
                        _ => None,
                    })
                    .collect();
                let err = format!("WgpuRenderer::render failed: Wgpu({:?})", wgpu_msgs[i & 3]);
                acc = fnv_step(acc, &frame);
                acc = fnv_step(acc, &(matched.len() as u64).to_le_bytes());
                acc = fnv_step(acc, err.as_bytes());
            }
            acc
        },
        |n| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..n {
                let p = payloads[i & 3];
                ax200_build_eth_frame_into(
                    [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF],
                    [1, 2, 3, 4, 5, 6],
                    p,
                    &mut eth_buf,
                );
                let matched = hda_slots.collect_for_surface(&active, 10);
                write_wgpu_render_failed_err_into(&mut wgpu_err, wgpu_msgs[i & 3]);
                acc = fnv_step(acc, &eth_buf);
                acc = fnv_step(acc, &(matched as u64).to_le_bytes());
                acc = fnv_step(acc, wgpu_err.as_bytes());
            }
            acc
        },
    );

    let rows = [r1, r2, r3, r4, r5];
    eprintln!(
        "\n{:<36} | {:>7} | {:>10} | {:>10} | {:>7} | {:>14} | {:>10}",
        "Benchmark", "Iters", "Legacy us", "Fast us", "Speedup", "Legacy Allocs", "Fast Allocs"
    );
    eprintln!("{}", "-".repeat(110));
    let mut total_leg_allocs = 0usize;
    let mut total_leg_bytes = 0usize;
    for r in &rows {
        total_leg_allocs += r.legacy_allocs;
        total_leg_bytes += r.legacy_bytes;
        let speedup = if r.fast_us > 0.0 {
            r.legacy_us / r.fast_us
        } else {
            0.0
        };
        eprintln!(
            "{:<36} | {:>7} | {:>10.1} | {:>10.1} | {:>6.2}x | {:>7} ({:>5.1}MB) | {:>4} ({}B)",
            r.name,
            r.iters,
            r.legacy_us,
            r.fast_us,
            speedup,
            r.legacy_allocs,
            (r.legacy_bytes as f64) / (1024.0 * 1024.0),
            r.fast_allocs,
            r.fast_bytes,
        );
        assert!(r.legacy_allocs > 0, "{} legacy must allocate", r.name);
        assert_eq!(r.fast_allocs, 0);
        assert_eq!(r.fast_bytes, 0);
    }
    eprintln!(
        "TOTAL eliminated: {} allocs / {:.2} MB -> 0 allocs / 0 B",
        total_leg_allocs,
        (total_leg_bytes as f64) / (1024.0 * 1024.0)
    );
}
