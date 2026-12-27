use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    LongModeProbeJsonView, PciProbeJsonView, StackAsciiBuf, VenusProbeJsonView,
    VirtioProbeJsonView, WindowProbeJsonView, build_guest_launch_scripts,
    build_linux_workspace_cmdline, format_candidate_failure_reason, format_disk_idx_stack,
    format_fs_read_err, format_joined_3, format_joined_5, format_mib_limit_err,
    format_mib_opt_stack, format_mmio_image_err, format_mmio_op_stat_failed_err,
    format_mmio_op_stat_status_err, format_snapshot_missing_err, format_svm_missing_caps_err,
    format_svm_tls_corrupt_err, format_svm_unsupported_vendor_err, format_uefi_cannot_store_reason,
    format_uefi_managed_image_missing_err, format_uefi_nvme_not_found_err,
    format_uefi_ovmf_size_err, format_vol_rel_path, format_workspace_decode_err, recycle_piece_buf,
    take_zeroed_piece_buf, with_app_snap_key, with_gpu_service_cmdline_bytes,
    with_uefi_namespace_backing_id, write_long_mode_probe_json_into,
    write_pci_passthrough_probe_json_into, write_snapshot_capture_cmdline_into,
    write_storage_service_cmdline_into, write_uefi_guest_fault_err_into,
    write_uefi_guest_mem_err_into, write_uefi_mmio_insn_err_into, write_uefi_npf_exec_err_into,
    write_uefi_npf_fetch_err_into, write_uefi_raw_hw_identity_into, write_uefi_stop_error_into,
    write_uefi_unexpected_vmexit_err_into, write_uefi_vmexit_shutdown_reason_into,
    write_uefi_warm_reset_limit_err_into, write_venus_probe_json_into,
    write_virtio_probe_json_into, write_vol_rel_path_into, write_window_probe_json_into,
};

// ---------------------------------------------------------------------------
// Race-free per-thread counting allocator (safe under `--test-threads=8`)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ =
                    THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (count, bytes, res)
}

fn assert_alloc_canary_active() {
    let (count, bytes, boxed) = measure_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        count >= 1 && bytes >= 64,
        "counting allocator canary failed: count={count} bytes={bytes}"
    );
}

// ---------------------------------------------------------------------------
// Legacy reference helpers (`format!` / `Vec` baseline parity ground truth)
// ---------------------------------------------------------------------------

fn ref_json_escape_bytes(bytes: &[u8], limit: usize) -> String {
    let mut out = String::new();
    for &b in bytes.iter().take(limit) {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(b as char),
            _ => {}
        }
    }
    out
}

fn ref_build_guest_launch_scripts(
    raw_script: &str,
    common: bool,
    needs_live_snap: bool,
    ctl_apps: Option<&[&str]>,
    is_group: bool,
) -> (String, Option<String>, Option<String>) {
    let script = if common {
        format!("export CRANOS_LINUX_FORK=1\n{raw_script}")
    } else {
        String::from(raw_script)
    };
    let live_snap_script = if needs_live_snap {
        let ctl_list = ctl_apps
            .unwrap_or(&[])
            .iter()
            .copied()
            .map(String::from)
            .collect::<Vec<_>>()
            .join(",");
        let ctl_export = if ctl_list.is_empty() {
            String::new()
        } else {
            format!("export CRANOS_CTL_APPS='{ctl_list}'\n")
        };
        Some(format!("export CRANOS_KEEP_ALIVE=1\n{ctl_export}{script}"))
    } else {
        None
    };
    let group_script = is_group.then(|| script.clone());
    let capture_command = live_snap_script
        .as_ref()
        .or(group_script.as_ref())
        .map(|cmd| format!("export CRANOS_LIVE_SNAP=1\n{cmd}"));
    (script, live_snap_script, capture_command)
}

fn fnv_update(acc: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *acc ^= u64::from(b);
        *acc = acc.wrapping_mul(0x100_0000_01b3);
    }
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Parity & Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn stack_ascii_buf_and_small_key_builders_match_format_exactly() {
    let mut b = StackAsciiBuf::<8>::new();
    assert_eq!(b.as_str(), "");
    assert_eq!(b.as_bytes(), b"");
    assert!(b.push_str("abcd"));
    assert!(b.push_u64_dec(9999));
    assert_eq!(b.as_str(), "abcd9999");
    assert!(!b.push_str("x"));
    assert!(!b.push_u64_dec(0));
    assert_eq!(b.as_str(), "abcd9999");

    let mut zero = StackAsciiBuf::<1>::default();
    assert!(zero.push_u64_dec(0));
    assert_eq!(zero.as_str(), "0");
    assert!(!zero.push_u64_dec(1));

    for idx in [0usize, 1, 9, 10, 99, 100, 12_345, usize::MAX] {
        assert_eq!(format_disk_idx_stack(idx).as_str(), format!("disk:{idx}"));
    }

    assert_eq!(format_mib_opt_stack(None).as_str(), "none");
    for bytes in [0usize, 1 << 20, 511 << 20, 4096 << 20, usize::MAX] {
        assert_eq!(
            format_mib_opt_stack(Some(bytes)).as_str(),
            format!("{}MiB", bytes >> 20)
        );
    }

    // Both stack (<=156) and heap fallback (>156) paths for `with_app_snap_key`.
    for len in [0usize, 1, 64, 155, 156, 157, 260] {
        let app_key = "k".repeat(len);
        let got = with_app_snap_key(&app_key, |k| String::from(k));
        assert_eq!(got, format!("app:{app_key}"));
    }

    // Both stack (<=512) and heap fallback (>512) for UEFI namespace backing IDs.
    for (prefix, tail_len) in [
        ("file:", 32),
        ("", 499),
        ("file:", 495),
        ("file:", 496),
        ("", 700),
    ] {
        let tail = "t".repeat(tail_len);
        let got = with_uefi_namespace_backing_id(prefix, &tail, |b| {
            String::from_utf8(b.to_vec()).expect("ascii")
        });
        assert_eq!(got, format!("cranos:uefi:{prefix}{tail}"));
    }

    assert_eq!(
        format_vol_rel_path("ntfs0", "/games/test"),
        "/ntfs0/games/test"
    );
    let mut path_buf = String::from("keep:");
    write_vol_rel_path_into(&mut path_buf, "vol1", "/dir");
    assert_eq!(path_buf, "keep:/vol1/dir");

    assert_eq!(
        format_fs_read_err("fat32", "esp:/EFI/BOOT.EFI", "not found"),
        "fat32 read esp:/EFI/BOOT.EFI: not found"
    );

    let mut hw = String::new();
    write_uefi_raw_hw_identity_into(&mut hw, "SN123", "NVMe Model", 1, 2_000_000);
    assert_eq!(hw, "nvme:SN123:NVMe Model:ns1:2000000");
}

#[test]
fn cmdlines_and_guest_launch_scripts_match_format_bit_exact() {
    for x2apic in [false, true] {
        for base_len in [48usize, 990, 1005, 1100] {
            let base = "k".repeat(base_len);
            let got = with_gpu_service_cmdline_bytes(&base, x2apic, 3_693_123, |bytes| {
                String::from_utf8(bytes.to_vec()).expect("ascii")
            });
            let x2 = if x2apic { " x2apic_phys" } else { "" };
            let expected = format!("{base}{x2} tsc_early_khz=3693123");
            assert_eq!(got, expected);
        }

        for base_cmd in ["console=ttyS0 nokaslr", "console=ttyS0 lpj=9999999 nokaslr"] {
            let got = build_linux_workspace_cmdline(base_cmd, x2apic, 14_772_492, 3_693_123);
            let x2 = if x2apic { " x2apic_phys" } else { "" };
            let expected = if base_cmd.contains("lpj=") {
                format!("{base_cmd}{x2} tsc_early_khz=3693123")
            } else {
                format!("{base_cmd}{x2} lpj=14772492 tsc_early_khz=3693123")
            };
            assert_eq!(got, expected);
        }
    }

    let mut storage_cmd = String::new();
    let slots = [0xd000_8000u64, 0xd000_9000, 0xd000_a000];
    write_storage_service_cmdline_into(&mut storage_cmd, 3_693_123, slots.iter().copied());
    let mut ref_storage = format!(
        "console=ttyS0,115200 quiet loglevel=3 nokaslr acpi=off noapic pci=off \
         io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 \
         printk.devkmsg=on rdinit=/init x2apic_phys tsc_early_khz={} virtio_mmio.device=4K@0xd0007000:3 virtio_mmio.device=4K@0xd0005000:3",
        3_693_123u64
    );
    for s in slots {
        let _ = write!(ref_storage, " virtio_mmio.device=4K@{s:#x}:3");
    }
    assert_eq!(storage_cmd, ref_storage);

    let mut cap_cmd = String::new();
    write_snapshot_capture_cmdline_into(&mut cap_cmd, 14_772_492, 3_693_123);
    assert_eq!(
        cap_cmd,
        "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic \
         nolapic pci=off io_delay=none reboot=t lpj=14772492 tsc=reliable no_timer_check \
         panic=-1 rdinit=/init tsc_early_khz=3693123"
    );

    let raw = "#!/bin/sh\nexec wine BeatSaber.exe\n";
    let empty: &[&str] = &[];
    let one: &[&str] = &["steam"];
    let many: &[&str] = &["chrome", "discord", "steam", "obs"];
    for common in [false, true] {
        for needs_live in [false, true] {
            for is_group in [false, true] {
                for ctl in [None, Some(empty), Some(one), Some(many)] {
                    let got = build_guest_launch_scripts(
                        raw,
                        common,
                        needs_live,
                        ctl.map(|s| s.iter().copied()),
                        is_group,
                    );
                    let expected =
                        ref_build_guest_launch_scripts(raw, common, needs_live, ctl, is_group);
                    assert_eq!(got, expected);
                }
            }
        }
    }
}

#[test]
fn svm_diagnostics_and_all_five_probe_jsons_match_format_bit_exact() {
    assert_eq!(
        format_svm_unsupported_vendor_err("GenuineIntel"),
        "AMD SVM not supported on CPU vendor 'GenuineIntel'"
    );
    assert_eq!(
        format_svm_missing_caps_err(false, 1),
        "AMD SVM requires NPT and NASID >= 2 (npt=false, nasid=1)"
    );
    assert_eq!(
        format_svm_tls_corrupt_err(0x1000, 0x2000, 0xAABB_CCDD, 0),
        "SVM VMSAVE/VMLOAD corrupted host TLS: fs 0x1000->0x2000, sentinel 0xaabbccdd->0x0"
    );

    assert_eq!(
        format_workspace_decode_err(String::from("bad exit"), 4096, "line1\nline2"),
        "bad exit arena_bytes_after=4096\nserial_tail:\nline1\nline2"
    );
    assert_eq!(
        format_workspace_decode_err(String::from("multi\nline"), 0, "ignored"),
        "multi\nline arena_bytes_after=0"
    );
    assert_eq!(
        format_workspace_decode_err(String::from("empty serial"), 128, ""),
        "empty serial arena_bytes_after=128"
    );

    assert_eq!(
        format_candidate_failure_reason("halt", true, 2500, 0, 0, 0),
        "halt (timed out after 2500 ms)"
    );
    assert_eq!(
        format_candidate_failure_reason("bad_code", false, 10, 0x7f, 0xdead, 0xffff_8000_0000_1234),
        "bad_code (exit=0x7f rax=0xdead rip=0xffff800000001234)"
    );

    let big_serial = vec![b'A'; 1200];
    let tail_slice = &big_serial[big_serial.len().saturating_sub(1024)..];
    let ref_tail = String::from_utf8_lossy(tail_slice);
    assert_eq!(
        format_snapshot_missing_err("linux-base", 0x48, &big_serial),
        format!(
            "guest exited without capturing snapshot 'linux-base' (exit=0x48, serial={ref_tail:?})"
        )
    );
    let weird_serial = b"\x00\"hello\\\n\xff\t";
    let weird_ref = String::from_utf8_lossy(weird_serial);
    assert_eq!(
        format_snapshot_missing_err("s", 0, weird_serial),
        format!("guest exited without capturing snapshot 's' (exit=0x0, serial={weird_ref:?})")
    );

    assert_eq!(
        format_mib_limit_err("workspace exceeds ", 72, " MiB disk capacity"),
        "workspace exceeds 72 MiB disk capacity"
    );

    // 1) Window probe JSON
    let corner = [32u8, 160, 240, 255];
    let center = [240u8, 180, 48, 255];
    let hash = 0x0012_3456_789A_BCDEu64;
    let wv = WindowProbeJsonView {
        ok: true,
        window_w: 64,
        window_h: 64,
        window_presents: 1,
        window_rejected: 1,
        present_rc: 0,
        polled_event: 0x0001_0000_0000_0041,
        oob_rejected: true,
        virtio_magic: 0x7472_6976,
        virtio_vendor: 0x4352_414E,
        virtio_status: 1,
        mmio_exits: 3,
        corner: &corner,
        center: &center,
        hash,
        arena_bytes_after: 0,
    };
    let mut got_w = String::new();
    write_window_probe_json_into(&mut got_w, &wv);
    let exp_w = format!(
        "{{\"ok\":{},\"size\":\"{}x{}\",\"window_presents\":{},\"window_rejected\":{},\"present_rc\":{},\"polled_event\":\"{:#x}\",\"oob_rejected\":{},\"virtio_magic\":\"{:#x}\",\"virtio_vendor\":\"{:#x}\",\"virtio_status\":{},\"mmio_exits\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\",\"arena_bytes_after\":{}}}\n",
        wv.ok,
        wv.window_w,
        wv.window_h,
        wv.window_presents,
        wv.window_rejected,
        wv.present_rc,
        wv.polled_event,
        wv.oob_rejected,
        wv.virtio_magic,
        wv.virtio_vendor,
        wv.virtio_status,
        wv.mmio_exits,
        corner[0],
        corner[1],
        corner[2],
        corner[3],
        center[0],
        center[1],
        center[2],
        center[3],
        hash,
        wv.arena_bytes_after,
    );
    assert_eq!(got_w, exp_w);

    // 2) VirtIO probe JSON
    let con_tx = b"VIRTIO_CON_OK\n\"\\\x01";
    let con_rx = b"HOST_RX";
    let blk_sig = b"CRANOS_BLK_OK_512!";
    let vv = VirtioProbeJsonView {
        ok: true,
        console_tx: con_tx,
        console_rx: con_rx,
        blk_sig,
        rx_used: 1,
        tx_used: 1,
        blk_used: 2,
        blk_status_in: 0,
        blk_status_out: 2,
        blk_dev_id: 2,
        blk_sectors: 2,
        blk_reads: 1,
        blk_writes_rejected: 1,
        con_irq: 1,
        blk_irq_before: 1,
        blk_irq_after: 0,
        mmio_exits: 42,
        notifies: 3,
        arena_bytes_after: 4096,
    };
    let mut got_v = String::new();
    write_virtio_probe_json_into(&mut got_v, &vv);
    let exp_v = format!(
        "{{\"ok\":{},\"console_tx\":\"{}\",\"console_rx\":\"{}\",\"blk_sig\":\"{}\",\"rx_used\":{},\"tx_used\":{},\"blk_used\":{},\"blk_status_in\":{},\"blk_status_out\":{},\"blk_dev_id\":{},\"blk_sectors\":{},\"blk_reads\":{},\"blk_writes_rejected\":{},\"con_irq\":{},\"blk_irq_before\":{},\"blk_irq_after\":{},\"mmio_exits\":{},\"notifies\":{},\"arena_bytes_after\":{}}}\n",
        vv.ok,
        ref_json_escape_bytes(vv.console_tx, 64),
        ref_json_escape_bytes(vv.console_rx, 64),
        ref_json_escape_bytes(vv.blk_sig, 64),
        vv.rx_used,
        vv.tx_used,
        vv.blk_used,
        vv.blk_status_in,
        vv.blk_status_out,
        vv.blk_dev_id,
        vv.blk_sectors,
        vv.blk_reads,
        vv.blk_writes_rejected,
        vv.con_irq,
        vv.blk_irq_before,
        vv.blk_irq_after,
        vv.mmio_exits,
        vv.notifies,
        vv.arena_bytes_after,
    );
    assert_eq!(got_v, exp_v);

    // 3) Long mode probe JSON
    let lm_serial = "CRANOS64_OK\n\"tag\"\n";
    let lmv = LongModeProbeJsonView {
        ok: true,
        exit_code: 0x81,
        guest_rax: 0xC4A0_0064,
        guest_rip: 0x8035,
        total_exits: 26,
        io_exits: 24,
        serial: lm_serial,
        shared_px: [0x66, 0xCC, 0x33, 0xFF],
        arena_mib_during: 4,
        arena_bytes_after: 0,
    };
    let mut got_lm = String::new();
    write_long_mode_probe_json_into(&mut got_lm, &lmv);
    let serial_esc = lm_serial.replace('\n', "\\n").replace('"', "'");
    let exp_lm = format!(
        "{{\"ok\":{},\"mode\":\"long_64\",\"exit_code\":\"{:#x}\",\"guest_rax\":\"{:#x}\",\"guest_rip\":\"{:#x}\",\"total_exits\":{},\"io_exits\":{},\"serial\":\"{}\",\"shared_px\":[{},{},{},{}],\"arena_mib_during\":{},\"arena_bytes_after\":{}}}\n",
        lmv.ok,
        lmv.exit_code,
        lmv.guest_rax,
        lmv.guest_rip,
        lmv.total_exits,
        lmv.io_exits,
        serial_esc,
        lmv.shared_px[0],
        lmv.shared_px[1],
        lmv.shared_px[2],
        lmv.shared_px[3],
        lmv.arena_mib_during,
        lmv.arena_bytes_after,
    );
    assert_eq!(got_lm, exp_lm);

    // 4) PCI passthrough probe JSON
    let pv = PciProbeJsonView {
        ok: true,
        host_bridge: 0x1480_1022,
        gpu_id_io: 0x1F14_10DE,
        ecam_msr: 0x8000_0000_F800_0001,
        gpu_id_ecam: 0x1F14_10DE,
        bar0_sig: 0x10DE_1F14,
        msix_initial: 0,
        shared_reg: 0xCAFE_BABE,
        relocated_sig: 0x10DE_1F14,
        host_msix_sentinel: 0xDEAD_BEEF,
        msix_vector0: 0x45,
        npt_syncs: 3,
        msix_traps: 7,
        npt_reclaim_ok: true,
        npt_pages_peak: 18,
        npt_pages_after_teardown: 12,
        irq_reconfig_ok: true,
        arena_bytes_after: 0,
    };
    let mut got_p = String::new();
    write_pci_passthrough_probe_json_into(&mut got_p, &pv);
    let exp_p = format!(
        "{{\"ok\":{},\"host_bridge\":\"{:#x}\",\"gpu_id_io\":\"{:#x}\",\"ecam_msr\":\"{:#x}\",\"gpu_id_ecam\":\"{:#x}\",\"bar0_sig\":\"{:#x}\",\"msix_initial\":\"{:#x}\",\"shared_reg\":\"{:#x}\",\"relocated_sig\":\"{:#x}\",\"host_msix_sentinel\":\"{:#x}\",\"msix_vector0\":{},\"npt_syncs\":{},\"msix_traps\":{},\"npt_reclaim_ok\":{},\"npt_pages_peak\":{},\"npt_pages_after_teardown\":{},\"irq_reconfig_ok\":{},\"arena_bytes_after\":{}}}\n",
        pv.ok,
        pv.host_bridge,
        pv.gpu_id_io,
        pv.ecam_msr,
        pv.gpu_id_ecam,
        pv.bar0_sig,
        pv.msix_initial,
        pv.shared_reg,
        pv.relocated_sig,
        pv.host_msix_sentinel,
        pv.msix_vector0,
        pv.npt_syncs,
        pv.msix_traps,
        pv.npt_reclaim_ok,
        pv.npt_pages_peak,
        pv.npt_pages_after_teardown,
        pv.irq_reconfig_ok,
        pv.arena_bytes_after,
    );
    assert_eq!(got_p, exp_p);

    // 5) Venus probe JSON
    let vpv = VenusProbeJsonView {
        ok: true,
        dev_id: 16,
        features: 0x0000_001B,
        shm_base: 0x4_0000_0000,
        shm_len: 16 << 20,
        shm_absent: u32::MAX,
        capsets: 1,
        blob_align: 4096,
        used_idx: 5,
        guest_read_shm: 0xCAFE_BABE_1337_C0DE,
        host_read_back: 0xDEAD_BEEF_4242_1234,
        revocations_confirmed: 1,
        active_spans_after: 0,
        pending_unmaps_after: 0,
        arena_bytes_after: 0,
    };
    let mut got_vp = String::new();
    write_venus_probe_json_into(&mut got_vp, &vpv);
    let exp_vp = format!(
        "{{\"ok\":{},\"dev_id\":{},\"features\":\"{:#x}\",\"shm_base\":\"{:#x}\",\"shm_len\":\"{:#x}\",\"shm_absent\":\"{:#x}\",\"capsets\":{},\"blob_align\":{},\"used_idx\":{},\"guest_read_shm\":\"{:#x}\",\"host_read_back\":\"{:#x}\",\"revocations_confirmed\":{},\"active_spans_after\":{},\"pending_unmaps_after\":{},\"arena_bytes_after\":{}}}\n",
        vpv.ok,
        vpv.dev_id,
        vpv.features,
        vpv.shm_base,
        vpv.shm_len,
        vpv.shm_absent,
        vpv.capsets,
        vpv.blob_align,
        vpv.used_idx,
        vpv.guest_read_shm,
        vpv.host_read_back,
        vpv.revocations_confirmed,
        vpv.active_spans_after,
        vpv.pending_unmaps_after,
        vpv.arena_bytes_after,
    );
    assert_eq!(got_vp, exp_vp);
}

#[test]
fn uefi_error_formatters_pool_and_mmio_msgs_match_format_bit_exact() {
    let mut s = String::from("stale");

    let stop = [0x0000_007Bu64, 0xFFFF_F800_0000_0010, 0, 0x1, u64::MAX];
    write_uefi_stop_error_into(&mut s, stop);
    assert_eq!(s, stop.map(|p| format!("{p:#x}")).join(" "));

    write_uefi_guest_fault_err_into(&mut s, 0x7F, 0xFFF0, 0xFFFF_0000, 0x10, 0xD01);
    assert_eq!(
        s,
        "guest fault exit=0x7f RIP=0xfff0 CS.base=0xffff0000 CR0=0x10 EFER=0xd01"
    );

    write_uefi_warm_reset_limit_err_into(&mut s, 8, "io_cf9");
    assert_eq!(
        s,
        "Windows guest exceeded warm reset limit (8 resets; last=io_cf9)"
    );

    write_uefi_guest_mem_err_into(&mut s, 0x8000_0000, "arena exhausted");
    assert_eq!(s, "no memory for the guest at 0x80000000: arena exhausted");

    write_uefi_npf_exec_err_into(&mut s, 0x1000, 0, 0x1000, 0x14);
    assert_eq!(
        s,
        "NPF exec fault at RIP=0x1000 CS.base=0x0 GPA=0x1000 info1=0x14"
    );

    write_uefi_npf_fetch_err_into(&mut s, 0x2000, 0x10000, 0xFEE0_0020, 0x6);
    assert_eq!(
        s,
        "NPF insn fetch failed at RIP=0x2000 CS=0x10000 GPA=0xfee00020 info1=0x6"
    );

    write_uefi_mmio_insn_err_into(
        &mut s,
        [0x0F, 0x00, 0xFF, 0xAA],
        0xABCD,
        0xFED0_0000,
        true,
        false,
    );
    assert_eq!(
        s,
        "unsupported MMIO insn 0f 00 ff aa at RIP=0xabcd GPA=0xfed00000 (LM=true, D32=false)"
    );

    write_uefi_unexpected_vmexit_err_into(&mut s, 0x401, 0x1, 0x2, 0x3);
    assert_eq!(s, "unexpected SVM exit 0x401 info1=0x1 info2=0x2 RIP=0x3");

    write_uefi_vmexit_shutdown_reason_into(&mut s, 0x401);
    assert_eq!(s, "vmexit_0x401");

    assert_eq!(
        format_uefi_cannot_store_reason("low memory"),
        "CranOS cannot store it: low memory"
    );
    assert_eq!(
        format_uefi_ovmf_size_err(12_345),
        "invalid OVMF firmware size 12345 B (expected 128 KiB..=8 MiB, 4 KiB aligned)"
    );
    assert_eq!(
        format_uefi_managed_image_missing_err("vol0:/cranos/win11.img"),
        "Windows 11 managed image (vol0:/cranos/win11.img) is not provisioned. Import Windows into vol0:/cranos/win11.img or open the explicit temporary Physical Windows Desktop instead."
    );

    // NVMe piece buffer pool zeroing, cap, and capacity eviction
    let mut pool = Vec::new();
    let mut b1 = take_zeroed_piece_buf(&mut pool, 4096);
    assert_eq!(b1.len(), 4096);
    assert!(b1.iter().all(|&x| x == 0));
    b1.fill(0xA5);
    recycle_piece_buf(&mut pool, b1, 2, 65_536);
    assert_eq!(pool.len(), 1);

    let b2 = take_zeroed_piece_buf(&mut pool, 4096);
    assert_eq!(b2.len(), 4096);
    assert!(b2.iter().all(|&x| x == 0), "recycled piece must be zeroed");

    // Oversized buffer (> max_retained_bytes) must not enter pool.
    let big = vec![0xFFu8; 100_000];
    recycle_piece_buf(&mut pool, big, 2, 65_536);
    assert!(pool.is_empty());

    // `max_cached` bound holds.
    for _ in 0..5 {
        recycle_piece_buf(&mut pool, vec![0u8; 4096], 2, 65_536);
    }
    assert_eq!(pool.len(), 2);

    // `svm_mmio` / disk error formatters
    assert_eq!(format_joined_3("a", "b", "c"), "abc");
    assert_eq!(format_joined_5("a", "b", "c", "d", "e"), "abcde");
    for st in [i16::MIN, -22, -2, -1, 0, 1, 127, i16::MAX] {
        assert_eq!(
            format_mmio_op_stat_status_err("/ntfs0/a.img", st),
            format!("storage-service OP_STAT on '/ntfs0/a.img' returned status {st}")
        );
        assert_eq!(
            format_mmio_op_stat_failed_err("/ntfs0/a.img", st),
            format!("storage-service OP_STAT on '/ntfs0/a.img' failed ({st})")
        );
    }
    assert_eq!(format_uefi_nvme_not_found_err(3), "NVMe disk:3 not found");
    assert_eq!(
        format_mmio_image_err("unavailable", "vol0:/x.img", "busy", Some("err5")),
        "container image unavailable for vol0:/x.img: busy; err5"
    );
    assert_eq!(
        format_mmio_image_err("lookup unavailable", "vol0:/x.img", "no vols", None),
        "container image lookup unavailable for vol0:/x.img: no vols"
    );
}

#[test]
fn adversarial_700_probes_never_panic_on_edge_inputs() {
    let mut reuse = String::with_capacity(1024);
    let mut pool = Vec::new();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for i in 0..750usize {
        let r0 = next_u64();
        let r1 = next_u64();
        let st = (r0 as i16).wrapping_add(if i == 0 { i16::MIN } else { 0 });

        let mut sb = StackAsciiBuf::<16>::new();
        let _ = sb.push_u64_dec(r0);
        let _ = sb.push_str("abcd");
        let _ = format_disk_idx_stack(i);
        let _ = format_mib_opt_stack(if i % 3 == 0 { None } else { Some(r1 as usize) });

        let key_len = i % 220;
        let dyn_str = "x".repeat(key_len);
        let _ = with_app_snap_key(&dyn_str, str::len);
        let _ =
            with_uefi_namespace_backing_id(if i % 2 == 0 { "file:" } else { "" }, &dyn_str, |b| {
                b.len()
            });
        let _ = with_gpu_service_cmdline_bytes(&dyn_str, i % 2 == 0, r0, |b| b.len());

        let raw_bytes: Vec<u8> = (0..(i % 96))
            .map(|k| ((r0.wrapping_add((k as u64).wrapping_mul(31))) & 0xFF) as u8)
            .collect();
        let _ = format_snapshot_missing_err("probe", r1, &raw_bytes);

        reuse.clear();
        write_virtio_probe_json_into(
            &mut reuse,
            &VirtioProbeJsonView {
                ok: i % 2 == 0,
                console_tx: &raw_bytes,
                console_rx: &raw_bytes,
                blk_sig: &raw_bytes,
                rx_used: i as u16,
                tx_used: (i >> 1) as u16,
                blk_used: r0 as u16,
                blk_status_in: r0 as u8,
                blk_status_out: r1 as u8,
                blk_dev_id: r0,
                blk_sectors: r1,
                blk_reads: i as u32,
                blk_writes_rejected: i as u32,
                con_irq: r0,
                blk_irq_before: r1,
                blk_irq_after: 0,
                mmio_exits: i as u32,
                notifies: i as u32,
                arena_bytes_after: i,
            },
        );
        assert!(reuse.ends_with("}\n"));

        reuse.clear();
        write_uefi_mmio_insn_err_into(
            &mut reuse,
            [
                r0 as u8,
                (r0 >> 8) as u8,
                (r0 >> 16) as u8,
                (r0 >> 24) as u8,
            ],
            r0,
            r1,
            i % 2 == 0,
            i % 3 == 0,
        );
        write_uefi_stop_error_into(&mut reuse, [r0, r1, 0, u64::MAX, i as u64]);

        let _ = format_mmio_op_stat_status_err("/mnt/p", st);
        let _ = format_mmio_op_stat_failed_err("/mnt/p", st);

        let want_len = (i % 8 + 1) * 512;
        let mut buf = take_zeroed_piece_buf(&mut pool, want_len);
        assert_eq!(buf.len(), want_len);
        buf[0] = r0 as u8;
        recycle_piece_buf(&mut pool, buf, 4, 4096);
    }
}

#[test]
fn steady_state_zero_alloc_canary_over_12000_ops() {
    assert_alloc_canary_active();

    let mut json_buf = String::with_capacity(1024);
    let mut cmd_buf = String::with_capacity(512);
    let mut err_buf = String::with_capacity(256);
    let mut path_buf = String::with_capacity(128);
    let mut nvme_pool = Vec::with_capacity(4);
    for _ in 0..2 {
        nvme_pool.push(vec![0u8; 4096]);
    }

    let wv = WindowProbeJsonView {
        ok: true,
        window_w: 64,
        window_h: 64,
        window_presents: 1,
        window_rejected: 1,
        present_rc: 0,
        polled_event: 0x0001_0000_0000_0041,
        oob_rejected: true,
        virtio_magic: 0x7472_6976,
        virtio_vendor: 0x4352_414E,
        virtio_status: 1,
        mmio_exits: 3,
        corner: &[32, 160, 240, 255],
        center: &[240, 180, 48, 255],
        hash: 0xCAFE_BABE_1234_5678,
        arena_bytes_after: 0,
    };
    let vv = VirtioProbeJsonView {
        ok: true,
        console_tx: b"VIRTIO_CON_OK\n",
        console_rx: b"HOST_RX",
        blk_sig: b"CRANOS_BLK_OK_512!",
        rx_used: 1,
        tx_used: 1,
        blk_used: 2,
        blk_status_in: 0,
        blk_status_out: 2,
        blk_dev_id: 2,
        blk_sectors: 2,
        blk_reads: 1,
        blk_writes_rejected: 1,
        con_irq: 1,
        blk_irq_before: 1,
        blk_irq_after: 0,
        mmio_exits: 42,
        notifies: 3,
        arena_bytes_after: 0,
    };
    let lmv = LongModeProbeJsonView {
        ok: true,
        exit_code: 0x81,
        guest_rax: 0xC4A0_0064,
        guest_rip: 0x8035,
        total_exits: 26,
        io_exits: 24,
        serial: "CRANOS64_OK\n",
        shared_px: [0x66, 0xCC, 0x33, 0xFF],
        arena_mib_during: 4,
        arena_bytes_after: 0,
    };
    let pv = PciProbeJsonView {
        ok: true,
        host_bridge: 0x1480_1022,
        gpu_id_io: 0x1F14_10DE,
        ecam_msr: 0x8000_0000_F800_0001,
        gpu_id_ecam: 0x1F14_10DE,
        bar0_sig: 0x10DE_1F14,
        msix_initial: 0,
        shared_reg: 0xCAFE_BABE,
        relocated_sig: 0x10DE_1F14,
        host_msix_sentinel: 0xDEAD_BEEF,
        msix_vector0: 0x45,
        npt_syncs: 3,
        msix_traps: 7,
        npt_reclaim_ok: true,
        npt_pages_peak: 18,
        npt_pages_after_teardown: 12,
        irq_reconfig_ok: true,
        arena_bytes_after: 0,
    };
    let vpv = VenusProbeJsonView {
        ok: true,
        dev_id: 16,
        features: 0x1B,
        shm_base: 0x4_0000_0000,
        shm_len: 16 << 20,
        shm_absent: u32::MAX,
        capsets: 1,
        blob_align: 4096,
        used_idx: 5,
        guest_read_shm: 0xCAFE_BABE_1337_C0DE,
        host_read_back: 0xDEAD_BEEF_4242_1234,
        revocations_confirmed: 1,
        active_spans_after: 0,
        pending_unmaps_after: 0,
        arena_bytes_after: 0,
    };
    let slots = [0xd000_8000u64, 0xd000_9000, 0xd000_a000];

    let (count, bytes, acc) = measure_thread_allocs(|| {
        let mut total = 0usize;
        for i in 0..2000usize {
            total ^= format_disk_idx_stack(i & 7).as_str().len();
            total ^= format_mib_opt_stack(if i & 1 == 0 { None } else { Some(i << 20) })
                .as_str()
                .len();
            total ^= with_app_snap_key("beatsaber", str::len);
            total ^= with_uefi_namespace_backing_id("file:", "vol0:/cranos/win11.img", |b| b.len());
            total ^= with_gpu_service_cmdline_bytes(
                "console=ttyS0,115200 nokaslr",
                i & 1 == 0,
                3_693_123,
                |b| b.len(),
            );

            path_buf.clear();
            write_vol_rel_path_into(&mut path_buf, "ntfs0", "/steam/beatsaber");
            total ^= path_buf.len();

            err_buf.clear();
            write_uefi_raw_hw_identity_into(&mut err_buf, "SN990PRO", "Samsung 990", 1, 2_000_000);
            write_uefi_stop_error_into(&mut err_buf, [0x7B, 0xFFFF_F800_0000_0010, 0, 1, 2]);
            write_uefi_guest_fault_err_into(&mut err_buf, 0x7F, 0xFFF0, 0xFFFF_0000, 0x10, 0xD01);
            write_uefi_mmio_insn_err_into(
                &mut err_buf,
                [0x8B, 0x07, 0x90, 0xC3],
                0x1000,
                0xFED0_0000,
                true,
                false,
            );
            write_uefi_unexpected_vmexit_err_into(&mut err_buf, 0x401, 1, 2, 0x3000);
            write_uefi_vmexit_shutdown_reason_into(&mut err_buf, 0x401);
            total ^= err_buf.len();

            cmd_buf.clear();
            write_storage_service_cmdline_into(&mut cmd_buf, 3_693_123, slots.iter().copied());
            cmd_buf.clear();
            write_snapshot_capture_cmdline_into(&mut cmd_buf, 14_772_492, 3_693_123);
            total ^= cmd_buf.len();

            json_buf.clear();
            write_window_probe_json_into(&mut json_buf, &wv);
            total ^= json_buf.len();
            json_buf.clear();
            write_virtio_probe_json_into(&mut json_buf, &vv);
            total ^= json_buf.len();
            json_buf.clear();
            write_long_mode_probe_json_into(&mut json_buf, &lmv);
            total ^= json_buf.len();
            json_buf.clear();
            write_pci_passthrough_probe_json_into(&mut json_buf, &pv);
            total ^= json_buf.len();
            json_buf.clear();
            write_venus_probe_json_into(&mut json_buf, &vpv);
            total ^= json_buf.len();

            let mut buf = take_zeroed_piece_buf(&mut nvme_pool, 4096);
            total ^= buf.len();
            buf[0] = (i & 0xFF) as u8;
            recycle_piece_buf(&mut nvme_pool, buf, 4, 65_536);
        }
        total
    });

    assert_ne!(acc, 0);
    assert_eq!(
        (count, bytes),
        (0, 0),
        "expected (0, 0) steady-state allocations over 12,000+ ops, got ({count}, {bytes})"
    );
}

// ---------------------------------------------------------------------------
// 2. Paired ABAB `--release` Benchmarks (Baseline `format!`/`Vec` vs Optimized)
// ---------------------------------------------------------------------------

#[test]
fn paired_abab_release_benchmarks() {
    fn bench_abab<F, G>(name: &str, iters: usize, mut run_baseline: F, mut run_opt: G)
    where
        F: FnMut(usize) -> (usize, usize, u64),
        G: FnMut(usize) -> (usize, usize, u64),
    {
        // Warmup once
        let _ = run_baseline(16);
        let _ = run_opt(16);

        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        let mut base_allocs = 0usize;
        let mut opt_allocs = 0usize;
        let mut base_bytes = 0usize;
        let mut opt_bytes = 0usize;
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;

        for pair in 0..2 {
            let t0 = Instant::now();
            let (ac, ab, cs) = run_baseline(iters);
            base_ns[pair] = t0.elapsed().as_nanos();
            base_allocs = ac;
            base_bytes = ab;
            base_sum = cs;

            let t1 = Instant::now();
            let (bc, bb, ds) = run_opt(iters);
            opt_ns[pair] = t1.elapsed().as_nanos();
            opt_allocs = bc;
            opt_bytes = bb;
            opt_sum = ds;
        }

        assert_eq!(base_sum, opt_sum, "checksum mismatch in {name}");
        assert_ne!(base_sum, 0, "zero checksum in {name}");
        let base_med = base_ns[0].min(base_ns[1]);
        let opt_med = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = (base_med as f64) / (opt_med as f64);
        let b_op = (base_med as f64) / (iters as f64);
        let o_op = (opt_med as f64) / (iters as f64);
        println!(
            "ABAB {name:<26} | base={b_op:7.1} ns/op ({base_allocs:5} allocs, {base_bytes:7} B) | opt={o_op:7.1} ns/op ({opt_allocs:5} allocs, {opt_bytes:7} B) | speedup={speedup:6.2}x"
        );
    }

    // 1. 5 SVM probe JSONs formatted sequentially into String
    let wv = WindowProbeJsonView {
        ok: true,
        window_w: 64,
        window_h: 64,
        window_presents: 1,
        window_rejected: 1,
        present_rc: 0,
        polled_event: 0x0001_0000_0000_0041,
        oob_rejected: true,
        virtio_magic: 0x7472_6976,
        virtio_vendor: 0x4352_414E,
        virtio_status: 1,
        mmio_exits: 3,
        corner: &[32, 160, 240, 255],
        center: &[240, 180, 48, 255],
        hash: 0x0012_3456_789A_BCDE,
        arena_bytes_after: 0,
    };
    let vv = VirtioProbeJsonView {
        ok: true,
        console_tx: b"VIRTIO_CON_OK\n",
        console_rx: b"HOST_RX",
        blk_sig: b"CRANOS_BLK_OK_512!",
        rx_used: 1,
        tx_used: 1,
        blk_used: 2,
        blk_status_in: 0,
        blk_status_out: 2,
        blk_dev_id: 2,
        blk_sectors: 2,
        blk_reads: 1,
        blk_writes_rejected: 1,
        con_irq: 1,
        blk_irq_before: 1,
        blk_irq_after: 0,
        mmio_exits: 42,
        notifies: 3,
        arena_bytes_after: 0,
    };
    let lmv = LongModeProbeJsonView {
        ok: true,
        exit_code: 0x81,
        guest_rax: 0xC4A0_0064,
        guest_rip: 0x8035,
        total_exits: 26,
        io_exits: 24,
        serial: "CRANOS64_OK\n",
        shared_px: [0x66, 0xCC, 0x33, 0xFF],
        arena_mib_during: 4,
        arena_bytes_after: 0,
    };
    let pv = PciProbeJsonView {
        ok: true,
        host_bridge: 0x1480_1022,
        gpu_id_io: 0x1F14_10DE,
        ecam_msr: 0x8000_0000_F800_0001,
        gpu_id_ecam: 0x1F14_10DE,
        bar0_sig: 0x10DE_1F14,
        msix_initial: 0,
        shared_reg: 0xCAFE_BABE,
        relocated_sig: 0x10DE_1F14,
        host_msix_sentinel: 0xDEAD_BEEF,
        msix_vector0: 0x45,
        npt_syncs: 3,
        msix_traps: 7,
        npt_reclaim_ok: true,
        npt_pages_peak: 18,
        npt_pages_after_teardown: 12,
        irq_reconfig_ok: true,
        arena_bytes_after: 0,
    };
    let vpv = VenusProbeJsonView {
        ok: true,
        dev_id: 16,
        features: 0x1B,
        shm_base: 0x4_0000_0000,
        shm_len: 16 << 20,
        shm_absent: u32::MAX,
        capsets: 1,
        blob_align: 4096,
        used_idx: 5,
        guest_read_shm: 0xCAFE_BABE_1337_C0DE,
        host_read_back: 0xDEAD_BEEF_4242_1234,
        revocations_confirmed: 1,
        active_spans_after: 0,
        pending_unmaps_after: 0,
        arena_bytes_after: 0,
    };
    let mut probe_out = String::with_capacity(2048);
    bench_abab(
        "probe_json_suite5",
        3000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x1234_5678u64;
                for _ in 0..n {
                    let s1 = format!(
                        "{{\"ok\":{},\"size\":\"{}x{}\",\"window_presents\":{},\"window_rejected\":{},\"present_rc\":{},\"polled_event\":\"{:#x}\",\"oob_rejected\":{},\"virtio_magic\":\"{:#x}\",\"virtio_vendor\":\"{:#x}\",\"virtio_status\":{},\"mmio_exits\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\",\"arena_bytes_after\":{}}}\n",
                        wv.ok,
                        wv.window_w,
                        wv.window_h,
                        wv.window_presents,
                        wv.window_rejected,
                        wv.present_rc,
                        wv.polled_event,
                        wv.oob_rejected,
                        wv.virtio_magic,
                        wv.virtio_vendor,
                        wv.virtio_status,
                        wv.mmio_exits,
                        wv.corner[0],
                        wv.corner[1],
                        wv.corner[2],
                        wv.corner[3],
                        wv.center[0],
                        wv.center[1],
                        wv.center[2],
                        wv.center[3],
                        wv.hash,
                        wv.arena_bytes_after,
                    );
                    let s2 = format!(
                        "{{\"ok\":{},\"console_tx\":\"{}\",\"console_rx\":\"{}\",\"blk_sig\":\"{}\",\"rx_used\":{},\"tx_used\":{},\"blk_used\":{},\"blk_status_in\":{},\"blk_status_out\":{},\"blk_dev_id\":{},\"blk_sectors\":{},\"blk_reads\":{},\"blk_writes_rejected\":{},\"con_irq\":{},\"blk_irq_before\":{},\"blk_irq_after\":{},\"mmio_exits\":{},\"notifies\":{},\"arena_bytes_after\":{}}}\n",
                        vv.ok,
                        ref_json_escape_bytes(vv.console_tx, 64),
                        ref_json_escape_bytes(vv.console_rx, 64),
                        ref_json_escape_bytes(vv.blk_sig, 64),
                        vv.rx_used,
                        vv.tx_used,
                        vv.blk_used,
                        vv.blk_status_in,
                        vv.blk_status_out,
                        vv.blk_dev_id,
                        vv.blk_sectors,
                        vv.blk_reads,
                        vv.blk_writes_rejected,
                        vv.con_irq,
                        vv.blk_irq_before,
                        vv.blk_irq_after,
                        vv.mmio_exits,
                        vv.notifies,
                        vv.arena_bytes_after,
                    );
                    let serial_esc = lmv.serial.replace('\n', "\\n").replace('"', "'");
                    let s3 = format!(
                        "{{\"ok\":{},\"mode\":\"long_64\",\"exit_code\":\"{:#x}\",\"guest_rax\":\"{:#x}\",\"guest_rip\":\"{:#x}\",\"total_exits\":{},\"io_exits\":{},\"serial\":\"{}\",\"shared_px\":[{},{},{},{}],\"arena_mib_during\":{},\"arena_bytes_after\":{}}}\n",
                        lmv.ok,
                        lmv.exit_code,
                        lmv.guest_rax,
                        lmv.guest_rip,
                        lmv.total_exits,
                        lmv.io_exits,
                        serial_esc,
                        lmv.shared_px[0],
                        lmv.shared_px[1],
                        lmv.shared_px[2],
                        lmv.shared_px[3],
                        lmv.arena_mib_during,
                        lmv.arena_bytes_after,
                    );
                    let s4 = format!(
                        "{{\"ok\":{},\"host_bridge\":\"{:#x}\",\"gpu_id_io\":\"{:#x}\",\"ecam_msr\":\"{:#x}\",\"gpu_id_ecam\":\"{:#x}\",\"bar0_sig\":\"{:#x}\",\"msix_initial\":\"{:#x}\",\"shared_reg\":\"{:#x}\",\"relocated_sig\":\"{:#x}\",\"host_msix_sentinel\":\"{:#x}\",\"msix_vector0\":{},\"npt_syncs\":{},\"msix_traps\":{},\"npt_reclaim_ok\":{},\"npt_pages_peak\":{},\"npt_pages_after_teardown\":{},\"irq_reconfig_ok\":{},\"arena_bytes_after\":{}}}\n",
                        pv.ok,
                        pv.host_bridge,
                        pv.gpu_id_io,
                        pv.ecam_msr,
                        pv.gpu_id_ecam,
                        pv.bar0_sig,
                        pv.msix_initial,
                        pv.shared_reg,
                        pv.relocated_sig,
                        pv.host_msix_sentinel,
                        pv.msix_vector0,
                        pv.npt_syncs,
                        pv.msix_traps,
                        pv.npt_reclaim_ok,
                        pv.npt_pages_peak,
                        pv.npt_pages_after_teardown,
                        pv.irq_reconfig_ok,
                        pv.arena_bytes_after,
                    );
                    let s5 = format!(
                        "{{\"ok\":{},\"dev_id\":{},\"features\":\"{:#x}\",\"shm_base\":\"{:#x}\",\"shm_len\":\"{:#x}\",\"shm_absent\":\"{:#x}\",\"capsets\":{},\"blob_align\":{},\"used_idx\":{},\"guest_read_shm\":\"{:#x}\",\"host_read_back\":\"{:#x}\",\"revocations_confirmed\":{},\"active_spans_after\":{},\"pending_unmaps_after\":{},\"arena_bytes_after\":{}}}\n",
                        vpv.ok,
                        vpv.dev_id,
                        vpv.features,
                        vpv.shm_base,
                        vpv.shm_len,
                        vpv.shm_absent,
                        vpv.capsets,
                        vpv.blob_align,
                        vpv.used_idx,
                        vpv.guest_read_shm,
                        vpv.host_read_back,
                        vpv.revocations_confirmed,
                        vpv.active_spans_after,
                        vpv.pending_unmaps_after,
                        vpv.arena_bytes_after,
                    );
                    for s in [&s1, &s2, &s3, &s4, &s5] {
                        fnv_update(&mut acc, s.as_bytes());
                    }
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x1234_5678u64;
                for _ in 0..n {
                    probe_out.clear();
                    write_window_probe_json_into(&mut probe_out, &wv);
                    fnv_update(&mut acc, probe_out.as_bytes());
                    probe_out.clear();
                    write_virtio_probe_json_into(&mut probe_out, &vv);
                    fnv_update(&mut acc, probe_out.as_bytes());
                    probe_out.clear();
                    write_long_mode_probe_json_into(&mut probe_out, &lmv);
                    fnv_update(&mut acc, probe_out.as_bytes());
                    probe_out.clear();
                    write_pci_passthrough_probe_json_into(&mut probe_out, &pv);
                    fnv_update(&mut acc, probe_out.as_bytes());
                    probe_out.clear();
                    write_venus_probe_json_into(&mut probe_out, &vpv);
                    fnv_update(&mut acc, probe_out.as_bytes());
                }
                acc
            })
        },
    );

    // 2. GPU-service + storage-service cmdlines
    let base_gpu = "console=ttyS0,115200 quiet loglevel=3 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 rdinit=/init";
    let mmio_slots = [0xd000_8000u64, 0xd000_9000, 0xd000_a000, 0xd000_b000];
    let mut reuse_cmd = String::with_capacity(512);
    bench_abab(
        "gpu_storage_cmdlines",
        5000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x99u64;
                for i in 0..n {
                    let x2 = if i & 1 == 0 { " x2apic_phys" } else { "" };
                    let g = format!("{base_gpu}{x2} tsc_early_khz=3693123");
                    fnv_update(&mut acc, g.as_bytes());
                    let mut st = format!(
                        "console=ttyS0,115200 quiet loglevel=3 nokaslr acpi=off noapic pci=off \
                         io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 \
                         printk.devkmsg=on rdinit=/init x2apic_phys tsc_early_khz={} virtio_mmio.device=4K@0xd0007000:3 virtio_mmio.device=4K@0xd0005000:3",
                        3_693_123u64
                    );
                    for s in mmio_slots {
                        st.push_str(&format!(" virtio_mmio.device=4K@{s:#x}:3"));
                    }
                    fnv_update(&mut acc, st.as_bytes());
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x99u64;
                for i in 0..n {
                    with_gpu_service_cmdline_bytes(base_gpu, i & 1 == 0, 3_693_123, |b| {
                        fnv_update(&mut acc, b);
                    });
                    reuse_cmd.clear();
                    write_storage_service_cmdline_into(
                        &mut reuse_cmd,
                        3_693_123,
                        mmio_slots.iter().copied(),
                    );
                    fnv_update(&mut acc, reuse_cmd.as_bytes());
                }
                acc
            })
        },
    );

    // 3. Guest launch script builder
    let ctl_apps = ["steam", "discord", "chrome", "obs", "beatsaber"];
    let raw_script = "#!/bin/sh\nexport WAYLAND_DISPLAY=wayland-0\nexec /opt/app/run\n";
    bench_abab(
        "guest_launch_scripts",
        8000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x77u64;
                for _ in 0..n {
                    let (a, b, c) = ref_build_guest_launch_scripts(
                        raw_script,
                        true,
                        true,
                        Some(&ctl_apps),
                        false,
                    );
                    fnv_update(&mut acc, a.as_bytes());
                    if let Some(s) = &b {
                        fnv_update(&mut acc, s.as_bytes());
                    }
                    if let Some(s) = &c {
                        fnv_update(&mut acc, s.as_bytes());
                    }
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x77u64;
                for _ in 0..n {
                    let (a, b, c) = build_guest_launch_scripts(
                        raw_script,
                        true,
                        true,
                        Some(ctl_apps.iter().copied()),
                        false,
                    );
                    fnv_update(&mut acc, a.as_bytes());
                    if let Some(s) = &b {
                        fnv_update(&mut acc, s.as_bytes());
                    }
                    if let Some(s) = &c {
                        fnv_update(&mut acc, s.as_bytes());
                    }
                }
                acc
            })
        },
    );

    // 4. UEFI stop-error + MMIO/NPF/fault diagnostics
    let stop_parts = [0x7Bu64, 0xFFFF_F800_0000_0010, 0x1, 0x2, 0xDEAD_BEEF];
    let mut reuse_err = String::with_capacity(256);
    bench_abab(
        "uefi_err_and_stop",
        8000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x55u64;
                for _ in 0..n {
                    let s1 = stop_parts.map(|part| format!("{part:#x}")).join(" ");
                    let s2 = format!(
                        "unsupported MMIO insn {:02x} {:02x} {:02x} {:02x} at RIP={:#x} GPA={:#x} (LM={}, D32={})",
                        0x8Bu8,
                        0x07u8,
                        0x90u8,
                        0xC3u8,
                        0xFFFF_8000_1234u64,
                        0xFED0_0000u64,
                        true,
                        false
                    );
                    let s3 = format!(
                        "NPF exec fault at RIP={:#x} CS.base={:#x} GPA={:#x} info1={:#x}",
                        0x1000u64, 0u64, 0x1000u64, 0x14u64
                    );
                    fnv_update(&mut acc, s1.as_bytes());
                    fnv_update(&mut acc, s2.as_bytes());
                    fnv_update(&mut acc, s3.as_bytes());
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x55u64;
                for _ in 0..n {
                    write_uefi_stop_error_into(&mut reuse_err, stop_parts);
                    fnv_update(&mut acc, reuse_err.as_bytes());
                    write_uefi_mmio_insn_err_into(
                        &mut reuse_err,
                        [0x8B, 0x07, 0x90, 0xC3],
                        0xFFFF_8000_1234,
                        0xFED0_0000,
                        true,
                        false,
                    );
                    fnv_update(&mut acc, reuse_err.as_bytes());
                    write_uefi_npf_exec_err_into(&mut reuse_err, 0x1000, 0, 0x1000, 0x14);
                    fnv_update(&mut acc, reuse_err.as_bytes());
                }
                acc
            })
        },
    );

    // 5. NVMe 64 KiB read piece buffer pool vs heap zero-alloc churn
    let mut piece_pool = Vec::with_capacity(4);
    recycle_piece_buf(&mut piece_pool, vec![0u8; 65_536], 4, 128 * 1024);
    bench_abab(
        "nvme_piece_buf_64k",
        2000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x33u64;
                for _ in 0..n {
                    let mut buf = vec![0u8; 65_536];
                    buf[0] = 7;
                    acc = acc.wrapping_add(u64::from(buf[0]) + u64::from(buf[65_535]));
                    std::hint::black_box(&buf);
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x33u64;
                for _ in 0..n {
                    let mut buf = take_zeroed_piece_buf(&mut piece_pool, 65_536);
                    buf[0] = 7;
                    acc = acc.wrapping_add(u64::from(buf[0]) + u64::from(buf[65_535]));
                    recycle_piece_buf(&mut piece_pool, buf, 4, 128 * 1024);
                }
                acc
            })
        },
    );

    // 6. Stack `disk:{idx}` + `app:{app_key}`
    bench_abab(
        "disk_idx_and_app_key",
        20000,
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x11u64;
                for i in 0..n {
                    let d = format!("disk:{}", i & 15);
                    let k = format!("app:{}", "beatsaber");
                    fnv_update(&mut acc, d.as_bytes());
                    fnv_update(&mut acc, k.as_bytes());
                }
                acc
            })
        },
        |n| {
            measure_thread_allocs(|| {
                let mut acc = 0x11u64;
                for i in 0..n {
                    let d = format_disk_idx_stack(i & 15);
                    fnv_update(&mut acc, d.as_bytes());
                    with_app_snap_key("beatsaber", |k| fnv_update(&mut acc, k.as_bytes()));
                }
                acc
            })
        },
    );
}
