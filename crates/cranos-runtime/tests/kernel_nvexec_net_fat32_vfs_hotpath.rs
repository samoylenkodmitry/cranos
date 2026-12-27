use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    Fat32ClusterChainBuf, NetRoutableSummary, NvexecBenchSummary, NvexecDebugVaSummary,
    NvexecInitNote, NvexecProbe3dJson, NvexecTimeoutDiag, NvexecVramLayoutErrArgs,
    OpenWaitReadyBuf, append_net_arp_resolve_err_into, append_net_boot_disk_err_json_into,
    append_net_boot_disk_err_json_obj_into, append_net_clipboard_approve_json_into,
    append_net_clipboard_approve_json_obj_into, append_net_clipboard_gen_json_into,
    append_net_clipboard_gen_json_obj_into, append_net_clipboard_policy_json_into,
    append_net_clipboard_policy_json_obj_into, append_net_http_get_fallback_into,
    append_net_ping_summary_into, append_net_summary_routable_into,
    append_net_summary_unroutable_into, append_net_tcp_refused_err_into,
    append_net_tcp_scan_summary_into, append_net_tcp_timeout_err_into,
    append_nvexec_bench_summary_into, append_nvexec_compute_timeout_err_into,
    append_nvexec_debug_va_summary_into, append_nvexec_dma_mismatch_err_into,
    append_nvexec_f32_mismatch_err_into, append_nvexec_fence_busy_err_into,
    append_nvexec_fixed_range_err_into, append_nvexec_gsp_events_err_into,
    append_nvexec_init_note_into, append_nvexec_packet_exceeds_err_into,
    append_nvexec_prefixed_display_err_into, append_nvexec_probe_3d_json_into,
    append_nvexec_probe_3d_json_obj_into, append_nvexec_promote_fail_err_into,
    append_nvexec_promote_missing_err_into, append_nvexec_sysmem_alloc_err_into,
    append_nvexec_timeout_diag_into, append_nvexec_turing_3d_dual_err_into,
    append_nvexec_turing_3d_retry_err_into, append_nvexec_vram_exhausted_err_into,
    append_nvexec_vram_layout_err_into, append_open_wait_failed_toast_into,
    append_open_wait_hold_msg_into, fat32_scan_buf_len, format_u64_stack,
    vfs_ambient_root_capacity, vfs_ram_entry_name, vfs_scoped_root_extra_len, vfs_u64_dec_len,
    write_net_arp_resolve_err_into, write_net_boot_disk_err_json_into,
    write_net_clipboard_approve_json_into, write_net_clipboard_gen_json_into,
    write_net_clipboard_policy_json_into, write_net_http_get_fallback_into,
    write_net_ping_summary_into, write_net_summary_routable_into,
    write_net_summary_unroutable_into, write_net_tcp_refused_err_into,
    write_net_tcp_scan_summary_into, write_net_tcp_timeout_err_into,
    write_nvexec_bench_summary_into, write_nvexec_compute_timeout_err_into,
    write_nvexec_debug_va_summary_into, write_nvexec_dma_mismatch_err_into,
    write_nvexec_f32_mismatch_err_into, write_nvexec_fence_busy_err_into,
    write_nvexec_fixed_range_err_into, write_nvexec_gsp_events_err_into,
    write_nvexec_init_note_into, write_nvexec_packet_exceeds_err_into,
    write_nvexec_prefixed_display_err_into, write_nvexec_probe_3d_json_into,
    write_nvexec_promote_fail_err_into, write_nvexec_promote_missing_err_into,
    write_nvexec_sysmem_alloc_err_into, write_nvexec_timeout_diag_into,
    write_nvexec_turing_3d_dual_err_into, write_nvexec_turing_3d_retry_err_into,
    write_nvexec_vram_exhausted_err_into, write_nvexec_vram_layout_err_into,
    write_open_wait_failed_toast_into, write_open_wait_hold_msg_into,
};
use cranos_runtime::openai_sse::push_json_escape_loose;

thread_local! {
    static TLS_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TLS_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TLS_BYTES: Cell<usize> = const { Cell::new(0) };
    static TLS_REALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = TLS_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = TLS_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = TLS_REALLOCS.try_with(|r| r.set(r.get() + 1));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_tls_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    TLS_ALLOCS.with(|c| c.set(0));
    TLS_BYTES.with(|b| b.set(0));
    TLS_REALLOCS.with(|r| r.set(0));
    TLS_ACTIVE.with(|a| a.set(true));
    f();
    TLS_ACTIVE.with(|a| a.set(false));
    let a = TLS_ALLOCS.with(Cell::get);
    let b = TLS_BYTES.with(Cell::get);
    let r = TLS_REALLOCS.with(Cell::get);
    (a, b, r)
}

#[inline]
fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        h ^= u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    for &b in rem {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

#[inline]
fn escape_loose_baseline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

#[derive(Debug)]
enum SampleLayoutErr {
    OverlapScanout,
}

#[test]
fn parity_prefix_preservation_and_overwrite_all_helpers() {
    let mut out = String::with_capacity(512);

    // --- 1. nvgpu_exec helpers ---
    let layout_err = SampleLayoutErr::OverlapScanout;
    let layout_args = NvexecVramLayoutErrArgs {
        fb_off: 0x0040_0000,
        pitch_bytes: 7680,
        scanout_rows: 1080,
    };
    let expected_layout = format!(
        "VramLayout::compute failed ({layout_err:?}) for off={:#x} pitch={} rows={}",
        layout_args.fb_off, layout_args.pitch_bytes, layout_args.scanout_rows
    );
    out.push_str("STALE");
    write_nvexec_vram_layout_err_into(&layout_err, layout_args, &mut out);
    assert_eq!(out, expected_layout);
    out.clear();
    out.push_str("PRE:");
    append_nvexec_vram_layout_err_into(&layout_err, layout_args, &mut out);
    assert_eq!(out, format!("PRE:{expected_layout}"));

    out.push_str("JUNK");
    write_nvexec_vram_exhausted_err_into(512, 128, &mut out);
    assert_eq!(out, "VRAM exhausted: need 512 MiB, only 128 MiB left");
    out.clear();
    out.push_str("P|");
    append_nvexec_vram_exhausted_err_into(512, 128, &mut out);
    assert_eq!(out, "P|VRAM exhausted: need 512 MiB, only 128 MiB left");

    write_nvexec_sysmem_alloc_err_into(64, &mut out);
    assert_eq!(out, "alloc 64 KiB coherent sysmem failed");
    out.clear();
    out.push_str("P|");
    append_nvexec_sysmem_alloc_err_into(64, &mut out);
    assert_eq!(out, "P|alloc 64 KiB coherent sysmem failed");

    let errs = vec![
        String::from("simple"),
        String::from("it's a \"quote\" \\ path\n\t\0\x07 café €"),
    ];
    let diag = NvexecTimeoutDiag {
        label: "decode_step",
        cur: 41,
        target: 42,
        gp_get: 7,
        gp_put: 8,
        chid: 4,
        token: 0x0001_0004,
        ccsr0: 0x8001_2345,
        ccsr1: 0x0003_0001,
        r_userd: 0x0010_2000,
        want_userd: 0x0010_2000,
        r_gp: 0x0010_0000,
        r_gpos: 0x0000_0008,
        r_cid: 4,
        pfifo_intr: 0x0,
        pbdma0_intr: 0x10,
        pgr_intr: 0x1,
        pgr_exc: 0x2,
        pgr_clserr: 0x3,
        pgr_stat: 0x4,
        pgr_taddr: 0x0001_ABCD,
        pgr_tdata: 0xDEAD_BEEF,
        sm_gesr: 0x11,
        sm_wesr: 0x22,
        sm_wpc: 0x33,
        tex_esr: 0x44,
        fault0: 0x55,
        fault1: 0x66,
        fault_st: 0x77,
        fb_dump: "vf0(lo=0x1)vf1(lo=0x0)",
    };
    let expected_timeout = format!(
        "{} timeout: sem={} want={} GPGet={} GPPut={} chid={} tok={:#x} ccsr=({:#x},{:#x}) r_userd={:#x}(want={:#x}) r_gp={:#x} r_gpos={:#x} r_cid={} intr=({:#x},{:#x}) pgr=(intr={:#x},exc={:#x},cls={:#x},st={:#x},mthd={:#x},ta={:#x},td={:#x},sm={:#x}/{:#x}@{:#x},tex={:#x}) fault=({:#x},{:#x},st={:#x},{}) errs={:?}",
        diag.label,
        diag.cur,
        diag.target,
        diag.gp_get,
        diag.gp_put,
        diag.chid,
        diag.token,
        diag.ccsr0,
        diag.ccsr1,
        diag.r_userd,
        diag.want_userd,
        diag.r_gp,
        diag.r_gpos,
        diag.r_cid,
        diag.pfifo_intr,
        diag.pbdma0_intr,
        diag.pgr_intr,
        diag.pgr_exc,
        diag.pgr_clserr,
        diag.pgr_stat,
        diag.pgr_taddr & 0x3FFC,
        diag.pgr_taddr,
        diag.pgr_tdata,
        diag.sm_gesr,
        diag.sm_wesr,
        diag.sm_wpc,
        diag.tex_esr,
        diag.fault0,
        diag.fault1,
        diag.fault_st,
        diag.fb_dump,
        errs
    );
    write_nvexec_timeout_diag_into(&diag, &errs, &mut out);
    assert_eq!(out, expected_timeout);
    out.clear();
    out.push_str("PRE:");
    append_nvexec_timeout_diag_into(&diag, &errs, &mut out);
    assert_eq!(out, format!("PRE:{expected_timeout}"));

    write_nvexec_fixed_range_err_into("map_vram_fixed_kind", 0x1000, 0x2000, 0x800, &mut out);
    assert_eq!(
        out,
        "map_vram_fixed_kind out of UI reserve: phys=0x1000 sz=0x2000 limit=0x800"
    );
    out.clear();
    out.push_str("P|");
    append_nvexec_fixed_range_err_into("map_vram_fixed", 0, 0x1000, 0, &mut out);
    assert_eq!(
        out,
        "P|map_vram_fixed out of UI reserve: phys=0x0 sz=0x1000 limit=0x0"
    );

    write_nvexec_fence_busy_err_into("qwen4", &mut out);
    assert_eq!(out, "qwen4: model fence busy or out of sequence");
    out.clear();
    out.push_str("P|");
    append_nvexec_fence_busy_err_into("qwen4", &mut out);
    assert_eq!(out, "P|qwen4: model fence busy or out of sequence");

    write_nvexec_compute_timeout_err_into("qwen4", 99, &mut out);
    assert_eq!(out, "qwen4: native model compute timeout (target=99)");
    out.clear();
    out.push_str("P|");
    append_nvexec_compute_timeout_err_into("qwen4", 99, &mut out);
    assert_eq!(out, "P|qwen4: native model compute timeout (target=99)");

    for vas_id_raw in [None, Some(7)] {
        let s = NvexecDebugVaSummary {
            root_pdb: 0x0100_0000,
            vas_id_raw,
            active_vases: 2,
            total_active_mappings: 45,
            pending_tlb_tickets: 1,
        };
        let exp = format!(
            "native(pdb={:#x},vas_id={:?},active_vases={},mappings={},pending_tlb={})",
            s.root_pdb,
            s.vas_id_raw,
            s.active_vases,
            s.total_active_mappings,
            s.pending_tlb_tickets
        );
        write_nvexec_debug_va_summary_into(s, &mut out);
        assert_eq!(out, exp);
        out.clear();
        out.push_str("P|");
        append_nvexec_debug_va_summary_into(s, &mut out);
        assert_eq!(out, format!("P|{exp}"));
    }

    write_nvexec_promote_missing_err_into("user_gr", 9, &mut out);
    assert_eq!(out, "promote_ctx(user_gr): missing golden buf 9");
    out.clear();
    out.push_str("P|");
    append_nvexec_promote_missing_err_into("user_gr", 9, &mut out);
    assert_eq!(out, "P|promote_ctx(user_gr): missing golden buf 9");

    write_nvexec_promote_fail_err_into("user_gr", 6, "rpc_err", &mut out);
    assert_eq!(out, "promote_ctx(user_gr, n=6): rpc_err");
    out.clear();
    out.push_str("P|");
    append_nvexec_promote_fail_err_into("user_gr", 6, "rpc_err", &mut out);
    assert_eq!(out, "P|promote_ctx(user_gr, n=6): rpc_err");

    write_nvexec_gsp_events_err_into("boom", &errs, &mut out);
    assert_eq!(out, format!("boom | gsp_events={errs:?}"));
    out.clear();
    out.push_str("P|");
    append_nvexec_gsp_events_err_into("boom", &errs, &mut out);
    assert_eq!(out, format!("P|boom | gsp_events={errs:?}"));

    write_nvexec_prefixed_display_err_into("invalid root PDB: ", &"misaligned", &mut out);
    assert_eq!(out, "invalid root PDB: misaligned");
    out.clear();
    out.push_str("P|");
    append_nvexec_prefixed_display_err_into("invalid root PDB: ", &"misaligned", &mut out);
    assert_eq!(out, "P|invalid root PDB: misaligned");

    let init_note = NvexecInitNote {
        compute_token: 0x0001_0004,
        compute_gp_get: 1,
        copy_token: 0x0002_0005,
        copy_gp_get: 2,
        pstate_init: 0x0,
        free_mib: 5120,
    };
    let exp_init = format!(
        "compute=0xC5C0(tok={:#x},get={}) copy=0xC5B5(tok={:#x},get={}) pstate={:#x} free_vram={}MiB kernels=12",
        init_note.compute_token,
        init_note.compute_gp_get,
        init_note.copy_token,
        init_note.copy_gp_get,
        init_note.pstate_init,
        init_note.free_mib
    );
    write_nvexec_init_note_into(init_note, &mut out);
    assert_eq!(out, exp_init);
    out.clear();
    out.push_str("P|");
    append_nvexec_init_note_into(init_note, &mut out);
    assert_eq!(out, format!("P|{exp_init}"));

    write_nvexec_turing_3d_dual_err_into("e1", "e2", &mut out);
    assert_eq!(out, "user 0xC597 failed (e1); golden 0xC597 failed (e2)");
    out.clear();
    out.push_str("P|");
    append_nvexec_turing_3d_dual_err_into("e1", "e2", &mut out);
    assert_eq!(out, "P|user 0xC597 failed (e1); golden 0xC597 failed (e2)");

    write_nvexec_turing_3d_retry_err_into("ue", &mut out);
    assert_eq!(out, "golden 0xC597 ok, user retry failed (ue)");
    out.clear();
    out.push_str("P|");
    append_nvexec_turing_3d_retry_err_into("ue", &mut out);
    assert_eq!(out, "P|golden 0xC597 ok, user retry failed (ue)");

    write_nvexec_packet_exceeds_err_into("bind", 1025, 1024, &mut out);
    assert_eq!(out, "bind: single NVM packet (1025 dwords) exceeds 1024");
    out.clear();
    out.push_str("P|");
    append_nvexec_packet_exceeds_err_into("bind", 1025, 1024, &mut out);
    assert_eq!(out, "P|bind: single NVM packet (1025 dwords) exceeds 1024");

    let p3d = NvexecProbe3dJson {
        obj: 0xCF00_0042,
        golden_primed: true,
        sem: 19,
        gp_get: 3,
    };
    let exp_p3d = format!(
        "{{\"ok\":true,\"class\":\"0xC597\",\"subchannel\":0,\"obj\":\"{:#x}\",\"golden_primed\":{},\"sem\":{},\"gp_get\":{}}}\n",
        p3d.obj, p3d.golden_primed, p3d.sem, p3d.gp_get
    );
    write_nvexec_probe_3d_json_into(p3d, &mut out);
    assert_eq!(out, exp_p3d);
    out.clear();
    out.push_str("PRE:");
    append_nvexec_probe_3d_json_into(p3d, &mut out);
    assert_eq!(out, format!("PRE:{exp_p3d}"));

    write_nvexec_dma_mismatch_err_into(514, 0x1234, 0x5678, &mut out);
    assert_eq!(out, "DMA verify mismatch at 514: got 0x1234 want 0x5678");
    out.clear();
    out.push_str("P|");
    append_nvexec_dma_mismatch_err_into(514, 0x1234, 0x5678, &mut out);
    assert_eq!(out, "P|DMA verify mismatch at 514: got 0x1234 want 0x5678");

    for (got, want) in [
        (1.25f32, 1.5f32),
        (-0.0f32, 0.0f32),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::NAN, 42.0f32),
    ] {
        let exp = format!("vec_add mismatch at 17: got {got} want {want}");
        write_nvexec_f32_mismatch_err_into("vec_add", 17, got, want, &mut out);
        assert_eq!(out, exp);
        out.clear();
        out.push_str("P|");
        append_nvexec_f32_mismatch_err_into("vec_add", 17, got, want, &mut out);
        assert_eq!(out, format!("P|{exp}"));
    }

    for temp_c in [i32::MIN, -40, 0, 68, i32::MAX] {
        let bs = NvexecBenchSummary {
            mode: "native",
            h2d_gbs_x10: 123,
            d2h_gbs_x10: 118,
            gddr_gbs_x10: 2745,
            mv_gbs_x10: 2310,
            mc_gbs_x10: 2594,
            pstate_now: 0,
            temp_c,
        };
        let exp = format!(
            "mode={} dma_h2d={}.{}GB/s dma_d2h={}.{}GB/s vec_add=ok(262144) qmd_chain=ok bw_read={}.{}GB/s matvec_dp4a={}.{}GB/s matvec_chain16={}.{}GB/s pstate={:#x} temp={}C",
            bs.mode,
            bs.h2d_gbs_x10 / 10,
            bs.h2d_gbs_x10 % 10,
            bs.d2h_gbs_x10 / 10,
            bs.d2h_gbs_x10 % 10,
            bs.gddr_gbs_x10 / 10,
            bs.gddr_gbs_x10 % 10,
            bs.mv_gbs_x10 / 10,
            bs.mv_gbs_x10 % 10,
            bs.mc_gbs_x10 / 10,
            bs.mc_gbs_x10 % 10,
            bs.pstate_now,
            bs.temp_c,
        );
        write_nvexec_bench_summary_into(&bs, &mut out);
        assert_eq!(out, exp);
        out.clear();
        out.push_str("P|");
        append_nvexec_bench_summary_into(&bs, &mut out);
        assert_eq!(out, format!("P|{exp}"));
    }

    // --- 2. net helpers + embedded JSON prefix-preservation ---
    let why = "ESP FAT32 volume out of free clusters";
    write_net_boot_disk_err_json_into(why, &mut out);
    assert_eq!(
        out,
        format!("{{\"ok\":false,\"error\":\"the boot disk did not take the change ({why})\"}}\n")
    );
    out.clear();
    out.push_str("P|");
    append_net_boot_disk_err_json_into(why, &mut out);
    assert_eq!(
        out,
        format!("P|{{\"ok\":false,\"error\":\"the boot disk did not take the change ({why})\"}}\n")
    );

    write_net_clipboard_gen_json_into(42, &mut out);
    assert_eq!(out, "{\"ok\":true,\"generation\":42}\n");
    out.clear();
    out.push_str("P|");
    append_net_clipboard_gen_json_into(42, &mut out);
    assert_eq!(out, "P|{\"ok\":true,\"generation\":42}\n");

    let label = "Chrome \"Main\"\t\\win\n";
    let exp_approve = format!(
        "{{\"ok\":true,\"generation\":7,\"container\":\"{}\"}}\n",
        escape_loose_baseline(label)
    );
    write_net_clipboard_approve_json_into(7, label, &mut out);
    assert_eq!(out, exp_approve);
    out.clear();
    out.push_str("P|");
    append_net_clipboard_approve_json_into(7, label, &mut out);
    assert_eq!(out, format!("P|{exp_approve}"));

    let exp_policy = format!(
        "{{\"ok\":true,\"policy\":\"auto\",\"container\":\"{}\"}}\n",
        escape_loose_baseline(label)
    );
    write_net_clipboard_policy_json_into("auto", label, &mut out);
    assert_eq!(out, exp_policy);
    out.clear();
    out.push_str("P|");
    append_net_clipboard_policy_json_into("auto", label, &mut out);
    assert_eq!(out, format!("P|{exp_policy}"));

    // Embedded multi-object JSON envelope: MUST preserve every prefix without clearing!
    out.clear();
    out.push_str("{\"probe\":");
    append_nvexec_probe_3d_json_obj_into(p3d, &mut out);
    out.push_str(",\"gen\":");
    append_net_clipboard_gen_json_obj_into(9, &mut out);
    out.push_str(",\"approve\":");
    append_net_clipboard_approve_json_obj_into(9, "Firefox", &mut out);
    out.push_str(",\"policy\":");
    append_net_clipboard_policy_json_obj_into("manual", "Firefox", &mut out);
    out.push_str(",\"disk_err\":");
    append_net_boot_disk_err_json_obj_into("disk busy", &mut out);
    out.push('}');
    assert!(out.starts_with("{\"probe\":{\"ok\":true,\"class\":\"0xC597\""));
    assert!(out.contains(",\"gen\":{\"ok\":true,\"generation\":9}"));
    assert!(out.contains(",\"approve\":{\"ok\":true,\"generation\":9,\"container\":\"Firefox\"}"));
    assert!(
        out.contains(",\"policy\":{\"ok\":true,\"policy\":\"manual\",\"container\":\"Firefox\"}")
    );
    assert!(out.ends_with(",\"disk_err\":{\"ok\":false,\"error\":\"the boot disk did not take the change (disk busy)\"}}"));

    let rs = NetRoutableSummary {
        drv: "RTL8168",
        speed_mbps: 1000,
        ip: [192, 168, 50, 77],
        api_port: 8080,
        vnc_port: 5900,
        extra_ifaces: 2,
    };
    write_net_summary_routable_into(&rs, &mut out);
    assert_eq!(
        out,
        "RTL8168 1000Mbps | 192.168.50.77:8080 KVM/API | :5900 VNC (+2 iface)"
    );
    out.clear();
    out.push_str("P|");
    append_net_summary_routable_into(
        &NetRoutableSummary {
            extra_ifaces: 0,
            ..rs
        },
        &mut out,
    );
    assert_eq!(
        out,
        "P|RTL8168 1000Mbps | 192.168.50.77:8080 KVM/API | :5900 VNC"
    );

    write_net_summary_unroutable_into(
        "e1000",
        true,
        [0x0A, 0xBC, 0x00, 0x12, 0x34, 0xEF],
        &mut out,
    );
    assert_eq!(out, "e1000 (link UP, no DHCP) | MAC 0a:bc:00:12:34:ef");
    out.clear();
    out.push_str("P|");
    append_net_summary_unroutable_into("e1000", false, [0xFF; 6], &mut out);
    assert_eq!(out, "P|e1000 (link DOWN) | MAC ff:ff:ff:ff:ff:ff");

    write_net_ping_summary_into("gateway", [192, 168, 50, 1], 4, &[], &mut out);
    assert_eq!(out, "ping gateway (192.168.50.1): 0/4 replies (100% loss)");
    write_net_ping_summary_into(
        "gateway",
        [192, 168, 50, 1],
        4,
        &[1050, 1250, 1300],
        &mut out,
    );
    assert_eq!(
        out,
        "ping gateway (192.168.50.1): 3/4 replies | rtt min=1050us avg=1200us max=1300us (1.20ms avg)"
    );
    out.clear();
    out.push_str("P|");
    append_net_ping_summary_into("h", [10, 0, 0, 1], 2, &[90, 90], &mut out);
    assert_eq!(
        out,
        "P|ping h (10.0.0.1): 2/2 replies | rtt min=90us avg=90us max=90us (0.09ms avg)"
    );

    write_net_tcp_scan_summary_into("host", [10, 0, 0, 2], &[22, 80, 8080], 4, 2, &mut out);
    assert_eq!(
        out,
        "TCP SYN scan host (10.0.0.2): open=[22, 80, 8080] | closed=4 filtered=2"
    );
    out.clear();
    out.push_str("P|");
    append_net_tcp_scan_summary_into("host", [10, 0, 0, 2], &[], 0, 5, &mut out);
    assert_eq!(
        out,
        "P|TCP SYN scan host (10.0.0.2): open=[] | closed=0 filtered=5"
    );

    write_net_http_get_fallback_into("/v1/models", "10.0.0.1", &mut out);
    assert_eq!(
        out,
        "GET /v1/models HTTP/1.1\r\nHost: 10.0.0.1\r\nUser-Agent: CranOS/0.9\r\nConnection: close\r\n\r\n"
    );
    out.clear();
    out.push_str("P|");
    append_net_http_get_fallback_into("/", "a", &mut out);
    assert_eq!(
        out,
        "P|GET / HTTP/1.1\r\nHost: a\r\nUser-Agent: CranOS/0.9\r\nConnection: close\r\n\r\n"
    );

    write_net_arp_resolve_err_into([192, 168, 1, 9], &mut out);
    assert_eq!(out, "ARP resolve failed for 192.168.1.9");
    out.clear();
    out.push_str("P|");
    append_net_arp_resolve_err_into([192, 168, 1, 9], &mut out);
    assert_eq!(out, "P|ARP resolve failed for 192.168.1.9");

    write_net_tcp_refused_err_into([192, 168, 1, 9], 8080, &mut out);
    assert_eq!(out, "TCP connection refused by 192.168.1.9:8080");
    out.clear();
    out.push_str("P|");
    append_net_tcp_refused_err_into([192, 168, 1, 9], 8080, &mut out);
    assert_eq!(out, "P|TCP connection refused by 192.168.1.9:8080");

    write_net_tcp_timeout_err_into([192, 168, 1, 9], 443, &mut out);
    assert_eq!(out, "TCP connect timeout to 192.168.1.9:443");
    out.clear();
    out.push_str("P|");
    append_net_tcp_timeout_err_into([192, 168, 1, 9], 443, &mut out);
    assert_eq!(out, "P|TCP connect timeout to 192.168.1.9:443");

    // --- 3. fat32 helpers ---
    let mut chain = Fat32ClusterChainBuf::<64>::new();
    assert!(chain.is_empty());
    assert!(chain.is_inline());
    for c in 2..66u32 {
        chain.push(c);
    }
    assert_eq!(chain.len(), 64);
    assert!(chain.is_inline());
    assert_eq!(&*chain, &(2..66u32).collect::<Vec<_>>()[..]);
    let borrowed_sum: u32 = (&chain).into_iter().copied().sum();
    assert_eq!(borrowed_sum, (2..66u32).sum::<u32>());
    chain.push(66);
    assert!(!chain.is_inline());
    assert_eq!(chain.len(), 65);
    let iter = chain.into_iter();
    assert_eq!(iter.len(), 65);
    let owned: Vec<u32> = iter.collect();
    assert_eq!(owned, (2..67u32).collect::<Vec<_>>());
    assert_eq!(fat32_scan_buf_len(100, 65536), 408);
    assert_eq!(fat32_scan_buf_len(100_000, 65536), 65536);

    // --- 4. vfs_ro helpers ---
    let mut u64_buf = [0u8; 20];
    for v in [
        0u64,
        1,
        9,
        10,
        99,
        100,
        999_999,
        10_000_000_000_000_000_000,
        u64::MAX,
    ] {
        let exp = v.to_string();
        assert_eq!(format_u64_stack(v, &mut u64_buf), exp);
        assert_eq!(vfs_u64_dec_len(v), exp.len());
    }
    assert_eq!(vfs_ambient_root_capacity(2, 1, 1, 0, 1, true, true), 12);
    assert_eq!(vfs_scoped_root_extra_len(true, false, true), 2);
    for raw in [
        "/ram/hello.txt",
        "/ram//ram/x",
        "/ram//ram/",
        "/ram/ram/z",
        "",
        "plain.txt",
    ] {
        assert_eq!(vfs_ram_entry_name(raw), raw.trim_start_matches("/ram/"));
    }

    // --- 5. open_wait helpers ---
    let mut ready = OpenWaitReadyBuf::<u32, 8>::new();
    assert!(ready.is_empty());
    assert!(ready.is_inline());
    for i in 0..8u32 {
        ready.push(i);
    }
    assert_eq!(ready.len(), 8);
    assert!(ready.is_inline());
    ready.push(8);
    ready.push(9);
    assert!(!ready.is_inline());
    assert_eq!(ready.len(), 10);
    let mut drained = Vec::new();
    ready.drain_into(|v| drained.push(v));
    assert!(ready.is_empty());
    assert_eq!(drained, (0..10u32).collect::<Vec<_>>());

    write_open_wait_hold_msg_into("report.pdf", "Firefox", &mut out);
    assert_eq!(
        out,
        "report.pdf opens in Firefox as soon as the storage service runs."
    );
    out.clear();
    out.push_str("P|");
    append_open_wait_hold_msg_into("report.pdf", "Firefox", &mut out);
    assert_eq!(
        out,
        "P|report.pdf opens in Firefox as soon as the storage service runs."
    );

    write_open_wait_failed_toast_into("disk missing", &mut out);
    assert_eq!(out, "The file did not open: disk missing");
    out.clear();
    out.push_str("P|");
    append_open_wait_failed_toast_into("disk missing", &mut out);
    assert_eq!(out, "P|The file did not open: disk missing");
}

#[test]
fn adversarial_probes_fail_closed_all_helpers() {
    let mut probes = 0usize;
    let mut out = String::with_capacity(512);

    // 1. JSON injection & control-byte fail-closed probes (256 probes)
    for byte in 0u8..=255u8 {
        let ch = char::from(byte);
        let payload = format!("x{ch}\"\\}}]\r\n\0");
        write_net_boot_disk_err_json_into(&payload, &mut out);
        assert!(
            out.starts_with("{\"ok\":false,\"error\":\"the boot disk did not take the change (")
        );
        assert!(out.ends_with(")\"}\n"));
        // Verify no raw unescaped newline/CR/NUL inside the JSON line before trailing '\n'.
        let body = &out[..out.len() - 1];
        assert!(!body.contains('\n') && !body.contains('\r') && !body.contains('\0'));

        write_net_clipboard_approve_json_into(u64::from(byte), &payload, &mut out);
        assert!(out.starts_with("{\"ok\":true,\"generation\":"));
        assert!(out.ends_with("\"}\n"));
        let body = &out[..out.len() - 1];
        assert!(!body.contains('\n') && !body.contains('\r') && !body.contains('\0'));

        write_net_clipboard_policy_json_into("manual", &payload, &mut out);
        assert!(out.ends_with("\"}\n"));
        probes += 3;
    }

    // 2. Numeric overflow & edge-value probes across fat32_scan_buf_len, ping, vfs (200+ probes)
    let cluster_edges = [
        0u32,
        1,
        2,
        3,
        15,
        16,
        1024,
        16_384,
        u32::MAX - 2,
        u32::MAX - 1,
        u32::MAX,
    ];
    let scan_edges = [0usize, 1, 2, 3, 4, 5, 7, 8, 512, 4096, 65_536];
    for &c in &cluster_edges {
        for &s in &scan_edges {
            let len = fat32_scan_buf_len(c, s);
            assert!(len <= s);
            assert_eq!(len % 4, 0);
            if s >= 4 {
                assert!(len >= 4);
            } else {
                assert_eq!(len, 0);
            }
            probes += 1;
        }
    }

    // Huge RTTs summing past u64::MAX must never overflow.
    let huge_rtts = [u64::MAX, u64::MAX - 1, u64::MAX - 2, u64::MAX - 3];
    write_net_ping_summary_into("huge", [255, 255, 255, 255], 8, &huge_rtts, &mut out);
    assert!(out.contains("4/8 replies"));
    probes += 1;

    // Saturated ambient root capacity must never overflow.
    let cap = vfs_ambient_root_capacity(
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        true,
        true,
    );
    assert_eq!(cap, usize::MAX);
    probes += 1;

    // 3. Zero-inline-capacity & multi-spill probes on Fat32ClusterChainBuf and OpenWaitReadyBuf
    for n in 0..40u32 {
        let mut zc = Fat32ClusterChainBuf::<0>::new();
        for i in 0..n {
            zc.push(i + 2);
        }
        assert_eq!(zc.len(), n as usize);
        assert_eq!(zc.is_empty(), n == 0);
        let collected: Vec<u32> = zc.into_iter().collect();
        assert_eq!(collected.len(), n as usize);

        let mut zw = OpenWaitReadyBuf::<u32, 0>::new();
        for i in 0..n {
            zw.push(i);
        }
        assert_eq!(zw.len(), n as usize);
        let mut count = 0u32;
        zw.drain_into(|v| {
            assert_eq!(v, count);
            count += 1;
        });
        assert_eq!(count, n);
        assert!(zw.is_empty());
        probes += 2;
    }

    // 4. nvexec edge values (0, MAX, empty strings, empty slices)
    for k in 0..64u64 {
        let v = if k == 0 {
            0
        } else if k == 63 {
            u64::MAX
        } else {
            1u64 << (k - 1)
        };
        write_nvexec_fixed_range_err_into("", v, v, v, &mut out);
        assert!(out.contains("0x"));
        write_nvexec_debug_va_summary_into(
            NvexecDebugVaSummary {
                root_pdb: v,
                vas_id_raw: if (k & 1) == 0 { None } else { Some(k) },
                active_vases: k as usize,
                total_active_mappings: (k as usize) * 3,
                pending_tlb_tickets: 0,
            },
            &mut out,
        );
        assert!(out.starts_with("native(pdb=0x"));
        probes += 2;
    }

    assert!(
        probes >= 1000,
        "expected >=1000 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_canary() {
    let mut out = String::with_capacity(1024);
    let mut chain = Fat32ClusterChainBuf::<64>::new();
    let mut u64_buf = [0u8; 20];
    let mut ready = OpenWaitReadyBuf::<u64, 8>::new();
    let errs: [&str; 2] = ["gsp_warn", "rpc_retry"];
    let diag = NvexecTimeoutDiag {
        label: "decode",
        cur: 10,
        target: 11,
        gp_get: 2,
        gp_put: 3,
        chid: 4,
        token: 0x1_0004,
        ccsr0: 0x8000_0001,
        ccsr1: 0x1_0000,
        r_userd: 0x10_0000,
        want_userd: 0x10_0000,
        r_gp: 0x20_0000,
        r_gpos: 3,
        r_cid: 4,
        pfifo_intr: 0,
        pbdma0_intr: 0,
        pgr_intr: 0,
        pgr_exc: 0,
        pgr_clserr: 0,
        pgr_stat: 0,
        pgr_taddr: 0x1234,
        pgr_tdata: 0x5678,
        sm_gesr: 0,
        sm_wesr: 0,
        sm_wpc: 0,
        tex_esr: 0,
        fault0: 0,
        fault1: 0,
        fault_st: 0,
        fb_dump: "vf0()vf1()",
    };
    let p3d = NvexecProbe3dJson {
        obj: 0xCF00_0010,
        golden_primed: false,
        sem: 5,
        gp_get: 2,
    };
    let bs = NvexecBenchSummary {
        mode: "native",
        h2d_gbs_x10: 120,
        d2h_gbs_x10: 115,
        gddr_gbs_x10: 2700,
        mv_gbs_x10: 2300,
        mc_gbs_x10: 2550,
        pstate_now: 0,
        temp_c: 65,
    };
    let rs = NetRoutableSummary {
        drv: "RTL8168",
        speed_mbps: 1000,
        ip: [192, 168, 50, 77],
        api_port: 8080,
        vnc_port: 5900,
        extra_ifaces: 1,
    };

    let allocs = measure_tls_allocs(|| {
        let mut sink = 0u64;
        for i in 0..3_000u64 {
            // 1. nvgpu_exec
            write_nvexec_timeout_diag_into(&diag, &errs, &mut out);
            write_nvexec_probe_3d_json_into(p3d, &mut out);
            write_nvexec_bench_summary_into(&bs, &mut out);
            sink ^= out.len() as u64;

            // 2. net
            write_net_boot_disk_err_json_into("disk busy", &mut out);
            write_net_clipboard_approve_json_into(i, "Firefox", &mut out);
            write_net_summary_routable_into(&rs, &mut out);
            write_net_ping_summary_into(
                "gw",
                [192, 168, 50, 1],
                4,
                &[420, 440, 460, 480],
                &mut out,
            );
            write_net_tcp_scan_summary_into(
                "gw",
                [192, 168, 50, 1],
                &[22, 80, 443],
                5,
                3,
                &mut out,
            );
            sink ^= out.len() as u64;

            // 3. fat32
            chain.clear();
            for c in 2..34u32 {
                chain.push(c);
            }
            sink ^= chain.as_slice().len() as u64;
            sink ^= fat32_scan_buf_len(12_000, 65_536) as u64;

            // 4. vfs_ro
            let s = format_u64_stack(i * 17 + 1, &mut u64_buf);
            sink ^= s.len() as u64;
            sink ^= vfs_u64_dec_len(i) as u64;
            sink ^= vfs_ram_entry_name("/ram/notes.txt").len() as u64;

            // 5. open_wait
            for k in 0..4u64 {
                ready.push(i + k);
            }
            ready.drain_into(|v| sink = sink.wrapping_add(v));
            write_open_wait_hold_msg_into("doc.pdf", "Chrome", &mut out);
            write_open_wait_failed_toast_into("timeout", &mut out);
            sink ^= out.len() as u64;
        }
        black_box(sink);
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "15,000 steady-state ops must incur 0 allocations"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    struct BenchRow {
        name: &'static str,
        us_a: f64,
        us_b: f64,
        allocs_a: (usize, usize, usize),
        allocs_b: (usize, usize, usize),
    }

    fn run_abab<FA, FB>(name: &'static str, mut run_a: FA, mut run_b: FB) -> BenchRow
    where
        FA: FnMut() -> u64,
        FB: FnMut() -> u64,
    {
        // Warmup + parity check
        let ca = run_a();
        let cb = run_b();
        assert_eq!(ca, cb, "parity checksum mismatch on {name}");

        let allocs_a = measure_tls_allocs(|| {
            black_box(run_a());
        });
        let allocs_b = measure_tls_allocs(|| {
            black_box(run_b());
        });
        assert!(
            allocs_a.0 > 0,
            "baseline A for {name} must exercise heap allocation"
        );
        assert_eq!(
            allocs_b,
            (0, 0, 0),
            "optimized B for {name} must do 0 allocations"
        );

        let mut times_a = [0f64; 6];
        let mut times_b = [0f64; 6];
        for r in 0..3 {
            let t0 = Instant::now();
            black_box(run_a());
            times_a[r * 2] = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            black_box(run_b());
            times_b[r * 2] = t1.elapsed().as_secs_f64() * 1e6;

            let t2 = Instant::now();
            black_box(run_b());
            times_b[r * 2 + 1] = t2.elapsed().as_secs_f64() * 1e6;

            let t3 = Instant::now();
            black_box(run_a());
            times_a[r * 2 + 1] = t3.elapsed().as_secs_f64() * 1e6;
        }
        times_a.sort_by(f64::total_cmp);
        times_b.sort_by(f64::total_cmp);
        BenchRow {
            name,
            us_a: (times_a[2] + times_a[3]) * 0.5,
            us_b: (times_b[2] + times_b[3]) * 0.5,
            allocs_a,
            allocs_b,
        }
    }

    let mut rows = Vec::with_capacity(5);
    let mut scratch = String::with_capacity(1024);

    // 1. nvgpu_exec: bench_summary + probe_3d_json + debug_va_summary + init_note
    {
        let iters = 8_000usize;
        let row = run_abab(
            "nvgpu_exec_diag_json",
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let obj = black_box(0xCF00_0000u32 + (i as u32 & 0xFF));
                    let sem = black_box(i as u32 + 1);
                    let gp_get = black_box((i as u32) & 0x3F);
                    let mode = black_box("native");
                    let x = black_box(2400u64 + (i as u64 & 0xFF));
                    let temp = black_box(62 + (i as i32 & 7));
                    let s1 = format!(
                        "{{\"ok\":true,\"class\":\"0xC597\",\"subchannel\":0,\"obj\":\"{obj:#x}\",\"golden_primed\":false,\"sem\":{sem},\"gp_get\":{gp_get}}}\n"
                    );
                    let s2 = format!(
                        "mode={} dma_h2d={}.{}GB/s dma_d2h={}.{}GB/s vec_add=ok(262144) qmd_chain=ok bw_read={}.{}GB/s matvec_dp4a={}.{}GB/s matvec_chain16={}.{}GB/s pstate={:#x} temp={}C",
                        mode,
                        120 / 10,
                        120 % 10,
                        115 / 10,
                        115 % 10,
                        x / 10,
                        x % 10,
                        x / 10,
                        x % 10,
                        x / 10,
                        x % 10,
                        0u32,
                        temp
                    );
                    let s3 = format!(
                        "native(pdb={:#x},vas_id={:?},active_vases={},mappings={},pending_tlb={})",
                        0x0100_0000u64,
                        Some(1u64),
                        2usize,
                        32usize + (i & 7),
                        0usize
                    );
                    h = fnv_mix(h, s1.as_bytes());
                    h = fnv_mix(h, s2.as_bytes());
                    h = fnv_mix(h, s3.as_bytes());
                }
                h
            },
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let obj = black_box(0xCF00_0000u32 + (i as u32 & 0xFF));
                    let sem = black_box(i as u32 + 1);
                    let gp_get = black_box((i as u32) & 0x3F);
                    let mode = black_box("native");
                    let x = black_box(2400u64 + (i as u64 & 0xFF));
                    let temp = black_box(62 + (i as i32 & 7));
                    write_nvexec_probe_3d_json_into(
                        NvexecProbe3dJson {
                            obj,
                            golden_primed: false,
                            sem,
                            gp_get,
                        },
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());
                    write_nvexec_bench_summary_into(
                        &NvexecBenchSummary {
                            mode,
                            h2d_gbs_x10: 120,
                            d2h_gbs_x10: 115,
                            gddr_gbs_x10: x,
                            mv_gbs_x10: x,
                            mc_gbs_x10: x,
                            pstate_now: 0,
                            temp_c: temp,
                        },
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());
                    write_nvexec_debug_va_summary_into(
                        NvexecDebugVaSummary {
                            root_pdb: 0x0100_0000,
                            vas_id_raw: Some(1),
                            active_vases: 2,
                            total_active_mappings: 32 + (i & 7),
                            pending_tlb_tickets: 0,
                        },
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());
                }
                h
            },
        );
        rows.push(row);
    }

    // 2. net: clipboard JSON + summary_line + ping_host (Vec vs stack [u64; 8]) + tcp_port_scan
    {
        let iters = 8_000usize;
        let row = run_abab(
            "net_json_ping_scan",
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let g = black_box(i as u64 + 1);
                    let label = black_box("Chromium Main");
                    let escaped = escape_loose_baseline(label);
                    let s1 =
                        format!("{{\"ok\":true,\"generation\":{g},\"container\":\"{escaped}\"}}\n");
                    let mut rtts: Vec<u64> = Vec::with_capacity(4);
                    for k in 0..4u64 {
                        rtts.push(400 + k * 25 + (i as u64 & 15));
                    }
                    let rtts_ref = black_box(rtts.as_slice());
                    let min = *rtts_ref.iter().min().unwrap_or(&0);
                    let max = *rtts_ref.iter().max().unwrap_or(&0);
                    let avg = rtts_ref.iter().sum::<u64>() / (rtts_ref.len() as u64);
                    let s2 = format!(
                        "ping {} ({}): {}/{} replies | rtt min={min}us avg={avg}us max={max}us ({}.{:02}ms avg)",
                        black_box("gw"),
                        black_box("192.168.50.1"),
                        rtts_ref.len(),
                        4usize,
                        avg / 1000,
                        (avg % 1000) / 10
                    );
                    let mut open: Vec<u16> = Vec::with_capacity(4);
                    open.push(22);
                    open.push(80);
                    open.push(443);
                    let open_ref = black_box(open.as_slice());
                    let s3 = format!(
                        "TCP SYN scan {} ({}): open={open_ref:?} | closed={} filtered={}",
                        black_box("gw"),
                        black_box("192.168.50.1"),
                        5usize,
                        3usize
                    );
                    h = fnv_mix(h, s1.as_bytes());
                    h = fnv_mix(h, s2.as_bytes());
                    h = fnv_mix(h, s3.as_bytes());
                }
                h
            },
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let g = black_box(i as u64 + 1);
                    let label = black_box("Chromium Main");
                    write_net_clipboard_approve_json_into(g, label, &mut scratch);
                    h = fnv_mix(h, scratch.as_bytes());

                    let mut rtts = [0u64; 8];
                    let mut rtt_count = 0usize;
                    for k in 0..4u64 {
                        rtts[rtt_count] = 400 + k * 25 + (i as u64 & 15);
                        rtt_count += 1;
                    }
                    let rtts_ref = black_box(&rtts[..rtt_count]);
                    write_net_ping_summary_into(
                        black_box("gw"),
                        [192, 168, 50, 1],
                        4,
                        rtts_ref,
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());

                    let mut open = [0u16; 24];
                    open[0] = 22;
                    open[1] = 80;
                    open[2] = 443;
                    let open_ref = black_box(&open[..3]);
                    write_net_tcp_scan_summary_into(
                        black_box("gw"),
                        [192, 168, 50, 1],
                        open_ref,
                        5,
                        3,
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());
                }
                h
            },
        );
        rows.push(row);
    }

    // 3. fat32: 32-cluster chain collection (Vec::new() vs Fat32ClusterChainBuf<64>)
    {
        let iters = 25_000usize;
        let row = run_abab(
            "fat32_cluster_chain_32",
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let base = black_box(2u32 + (i as u32 & 0xFF));
                    let mut chain = Vec::new();
                    for step in 0..32u32 {
                        chain.push(base + step);
                    }
                    let slice = black_box(chain.as_slice());
                    for &cl in slice {
                        h ^= u64::from(cl);
                        h = h.wrapping_mul(0x100_0000_01B3);
                    }
                }
                h
            },
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let base = black_box(2u32 + (i as u32 & 0xFF));
                    let mut chain = Fat32ClusterChainBuf::<64>::new();
                    for step in 0..32u32 {
                        chain.push(base + step);
                    }
                    let slice = black_box(chain.as_slice());
                    for &cl in slice {
                        h ^= u64::from(cl);
                        h = h.wrapping_mul(0x100_0000_01B3);
                    }
                }
                h
            },
        );
        rows.push(row);
    }

    // 4. vfs_ro: 16 grant IDs formatted via String::new() + write! vs stack [u8; 20] format_u64_stack
    {
        let iters = 15_000usize;
        let row = run_abab(
            "vfs_ro_grants_u64_fmt",
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    for g in 0..16u64 {
                        let id = black_box(100_000 + (i as u64) * 16 + g);
                        let mut s = String::new();
                        let _ = write!(s, "{id}");
                        h = fnv_mix(h, black_box(s.as_bytes()));
                    }
                }
                h
            },
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                let mut buf = [0u8; 20];
                for i in 0..iters {
                    for g in 0..16u64 {
                        let id = black_box(100_000 + (i as u64) * 16 + g);
                        let s = format_u64_stack(id, &mut buf);
                        h = fnv_mix(h, black_box(s.as_bytes()));
                    }
                }
                h
            },
        );
        rows.push(row);
    }

    // 5. open_wait: poll draining 4 ready opens + hold/toast formatting
    {
        let iters = 20_000usize;
        let row = run_abab(
            "open_wait_poll_and_notices",
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let base = black_box(i as u64);
                    let ready: Vec<u64> = (0..4u64).map(|k| base + k).collect();
                    for item in black_box(ready.as_slice()) {
                        h ^= *item;
                        h = h.wrapping_mul(0x100_0000_01B3);
                    }
                    let m1 = format!(
                        "{} opens in {} as soon as the storage service runs.",
                        black_box("report.pdf"),
                        black_box("Firefox")
                    );
                    let m2 = format!("The file did not open: {}", black_box("storage timeout"));
                    h = fnv_mix(h, m1.as_bytes());
                    h = fnv_mix(h, m2.as_bytes());
                }
                h
            },
            || {
                let mut h = 0x517C_C1B7_2722_0A95u64;
                for i in 0..iters {
                    let base = black_box(i as u64);
                    let mut ready = OpenWaitReadyBuf::<u64, 8>::new();
                    for k in 0..4u64 {
                        ready.push(base + k);
                    }
                    ready.drain_into(|item| {
                        h ^= black_box(item);
                        h = h.wrapping_mul(0x100_0000_01B3);
                    });
                    write_open_wait_hold_msg_into(
                        black_box("report.pdf"),
                        black_box("Firefox"),
                        &mut scratch,
                    );
                    h = fnv_mix(h, scratch.as_bytes());
                    write_open_wait_failed_toast_into(black_box("storage timeout"), &mut scratch);
                    h = fnv_mix(h, scratch.as_bytes());
                }
                h
            },
        );
        rows.push(row);
    }

    println!("\n| Workload | A (us) | B (us) | Speedup | Allocs A -> B | Bytes A -> B |");
    println!("|---|---:|---:|---:|---:|---:|");
    let mut total_a_allocs = 0usize;
    let mut total_a_bytes = 0usize;
    for r in &rows {
        let speedup = r.us_a / r.us_b.max(0.001);
        total_a_allocs += r.allocs_a.0;
        total_a_bytes += r.allocs_a.1;
        println!(
            "| {} | {:.1} | {:.1} | {:.2}x | {} -> {} | {} -> {} |",
            r.name, r.us_a, r.us_b, speedup, r.allocs_a.0, r.allocs_b.0, r.allocs_a.1, r.allocs_b.1
        );
    }
    println!(
        "\nTotal baseline allocs eliminated: {} allocs ({:.2} MB) -> 0 allocs (0 B)",
        total_a_allocs,
        total_a_bytes as f64 / (1024.0 * 1024.0)
    );
}
