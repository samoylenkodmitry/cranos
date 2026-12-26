use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    BootLinuxJsonView, InlineHpaBuf, NvmePciSummaryFields, PageWaitsSnap, SerialChunkBuf,
    ServiceExitStatsSnap, ServiceExitsSnap, SmpExitStatsSnap, SnapshotCaptureJsonView,
    SnapshotRestoreJsonView, SvmProbeJsonView, SvmStatusView, UefiCowRejectView, UefiRegsView,
    UefiResultJsonView, UefiStatusJsonView, UefiVbeView, UefiWinAgentView, bgra_to_rgba_in_place,
    join_lines_into, push_capped_trace_with, push_hex_byte_lower, sync_string_vec_in_place,
    write_ascii_json_escaped_bytes_into, write_boot_linux_json_into, write_cow_full_error_into,
    write_eoi_retrigger_trace_into, write_json_quoted_str_into, write_managed_image_rev_tag_into,
    write_nvme_pci_summary_into, write_page_waits_json_into, write_rdmsr_trace_into,
    write_service_exit_stats_json_into, write_smp_exit_stats_json_into,
    write_snapshot_capture_json_into, write_snapshot_restore_json_into, write_svm_probe_json_into,
    write_svm_status_json_into, write_uefi_result_json_into, write_uefi_status_json_into,
    write_utf8_lossy_tail_into, write_vmmcall_trace_into, write_warm_reset_nvme_trace_into,
    write_warm_reset_trace_into, write_wrmsr_trace_into,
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
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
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
// Minimal deterministic BTreeMap JSON DOM matching `serde_json::json!` exact output
// ---------------------------------------------------------------------------

enum RefJson {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    Str(String),
    Raw(String),
    Arr(Vec<RefJson>),
    Obj(BTreeMap<String, RefJson>),
}

impl RefJson {
    fn write_to(&self, out: &mut String) {
        match self {
            RefJson::Null => out.push_str("null"),
            RefJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            RefJson::U64(n) => {
                let _ = write!(out, "{n}");
            }
            RefJson::I64(n) => {
                let _ = write!(out, "{n}");
            }
            RefJson::Str(s) => write_ref_json_str(out, s),
            RefJson::Raw(r) => out.push_str(r),
            RefJson::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            RefJson::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_ref_json_str(out, k);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }

    fn encode(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }
}

fn write_ref_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn ref_cow_reject(r: UefiCowRejectView<'_>) -> RefJson {
    let mut m = BTreeMap::new();
    m.insert(String::from("nsid"), RefJson::U64(u64::from(r.nsid)));
    m.insert(String::from("lba"), RefJson::U64(r.lba));
    m.insert(String::from("sectors"), RefJson::U64(r.sectors));
    m.insert(String::from("reason"), RefJson::Str(String::from(r.reason)));
    RefJson::Obj(m)
}

fn ref_uefi_status_json(v: &UefiStatusJsonView<'_>) -> String {
    let mut vbe = BTreeMap::new();
    vbe.insert(String::from("enabled"), RefJson::Bool(v.vbe.enabled));
    vbe.insert(String::from("width"), RefJson::U64(u64::from(v.vbe.width)));
    vbe.insert(
        String::from("height"),
        RefJson::U64(u64::from(v.vbe.height)),
    );
    vbe.insert(String::from("bpp"), RefJson::U64(u64::from(v.vbe.bpp)));

    let mut regs = BTreeMap::new();
    regs.insert(
        String::from("rax"),
        RefJson::Str(format!("{:#x}", v.regs.rax)),
    );
    regs.insert(
        String::from("rcx"),
        RefJson::Str(format!("{:#x}", v.regs.rcx)),
    );
    regs.insert(
        String::from("rdx"),
        RefJson::Str(format!("{:#x}", v.regs.rdx)),
    );
    regs.insert(
        String::from("rsp"),
        RefJson::Str(format!("{:#x}", v.regs.rsp)),
    );
    regs.insert(
        String::from("r8"),
        RefJson::Str(format!("{:#x}", v.regs.r8)),
    );
    regs.insert(
        String::from("r9"),
        RefJson::Str(format!("{:#x}", v.regs.r9)),
    );
    regs.insert(
        String::from("rflags"),
        RefJson::Str(format!("{:#x}", v.regs.rflags)),
    );
    regs.insert(
        String::from("cr0"),
        RefJson::Str(format!("{:#x}", v.regs.cr0)),
    );
    regs.insert(
        String::from("cr2"),
        RefJson::Str(format!("{:#x}", v.regs.cr2)),
    );
    regs.insert(
        String::from("cr3"),
        RefJson::Str(format!("{:#x}", v.regs.cr3)),
    );
    regs.insert(
        String::from("cr4"),
        RefJson::Str(format!("{:#x}", v.regs.cr4)),
    );

    let mut agent = BTreeMap::new();
    agent.insert(String::from("enabled"), RefJson::Bool(v.win_agent.enabled));
    agent.insert(
        String::from("connected"),
        RefJson::Bool(v.win_agent.connected),
    );
    agent.insert(
        String::from("phase"),
        RefJson::Str(String::from(v.win_agent.phase)),
    );
    agent.insert(
        String::from("input_owner"),
        RefJson::Str(String::from(v.win_agent.input_owner)),
    );
    agent.insert(
        String::from("host_file_grants_enabled"),
        RefJson::Bool(v.win_agent.host_file_grants_enabled),
    );
    agent.insert(
        String::from("agent_gen"),
        RefJson::U64(v.win_agent.agent_gen),
    );
    agent.insert(
        String::from("session_gen"),
        RefJson::U64(v.win_agent.session_gen),
    );
    agent.insert(
        String::from("mapped_windows"),
        RefJson::U64(v.win_agent.mapped_windows as u64),
    );
    agent.insert(
        String::from("frames_decoded"),
        RefJson::U64(v.win_agent.frames_decoded),
    );
    agent.insert(
        String::from("events_sent"),
        RefJson::U64(v.win_agent.events_sent),
    );
    agent.insert(
        String::from("launches_sent"),
        RefJson::U64(v.win_agent.launches_sent),
    );
    agent.insert(
        String::from("launches_succeeded"),
        RefJson::U64(v.win_agent.launches_succeeded),
    );
    agent.insert(
        String::from("launches_failed"),
        RefJson::U64(v.win_agent.launches_failed),
    );
    agent.insert(
        String::from("clock_off_ms"),
        match v.win_agent.clock_off_ms {
            Some(ms) => RefJson::I64(ms),
            None => RefJson::Null,
        },
    );
    agent.insert(
        String::from("forced_resets"),
        RefJson::U64(v.win_agent.forced_resets),
    );
    agent.insert(
        String::from("concurrent_syn_resets"),
        RefJson::U64(v.win_agent.concurrent_syn_resets),
    );
    agent.insert(
        String::from("last_launch_error"),
        RefJson::Str(String::from(v.win_agent.last_launch_error)),
    );

    let mut obj = BTreeMap::new();
    obj.insert(String::from("running"), RefJson::Bool(v.running));
    obj.insert(String::from("in_pool"), RefJson::Bool(v.in_pool));
    obj.insert(
        String::from("core_waits"),
        RefJson::Raw(String::from(v.core_waits_json)),
    );
    obj.insert(
        String::from("firmware"),
        RefJson::Str(String::from(v.firmware)),
    );
    obj.insert(String::from("disk"), RefJson::Str(String::from(v.disk)));
    obj.insert(String::from("mem_mib"), RefJson::U64(v.mem_mib as u64));
    obj.insert(String::from("exits"), RefJson::U64(v.exits));
    obj.insert(String::from("elapsed_ms"), RefJson::U64(v.elapsed_ms));
    obj.insert(String::from("vbe"), RefJson::Obj(vbe));
    obj.insert(
        String::from("bochs_fb_gpa"),
        RefJson::Str(format!("{:#x}", v.bochs_fb_gpa)),
    );
    obj.insert(
        String::from("nvme_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.nvme_bar_gpa)),
    );
    obj.insert(String::from("nvme_reads"), RefJson::U64(v.nvme_reads));
    obj.insert(String::from("nvme_writes"), RefJson::U64(v.nvme_writes));
    obj.insert(String::from("nvme_read_us"), RefJson::U64(v.nvme_read_us));
    obj.insert(String::from("nvme_write_us"), RefJson::U64(v.nvme_write_us));
    obj.insert(
        String::from("nvme_image_bytes"),
        RefJson::U64(v.nvme_image_bytes),
    );
    obj.insert(
        String::from("nvme_image_bytes_again"),
        RefJson::U64(v.nvme_image_bytes_again),
    );
    obj.insert(
        String::from("nvme_doorbells"),
        RefJson::U64(v.nvme_doorbells),
    );
    obj.insert(String::from("nvme_requests"), RefJson::U64(v.nvme_requests));
    obj.insert(
        String::from("nvme_requests_most"),
        RefJson::U64(v.nvme_requests_most),
    );
    obj.insert(String::from("cow_pages"), RefJson::U64(v.cow_pages as u64));
    obj.insert(
        String::from("cow_cap_pages"),
        RefJson::U64(v.cow_cap_pages as u64),
    );
    obj.insert(
        String::from("cow_allocated_bytes"),
        RefJson::U64(v.cow_allocated_bytes as u64),
    );
    obj.insert(String::from("cow_overflows"), RefJson::U64(v.cow_overflows));
    obj.insert(
        String::from("cow_first_reject"),
        v.cow_first_reject.map_or(RefJson::Null, ref_cow_reject),
    );
    obj.insert(
        String::from("frames_presented"),
        RefJson::U64(v.frames_presented),
    );
    obj.insert(
        String::from("fb_blits_skipped"),
        RefJson::U64(v.fb_blits_skipped),
    );
    obj.insert(String::from("halted"), RefJson::Bool(v.halted));
    obj.insert(String::from("hlt_count"), RefJson::U64(v.hlt_count));
    obj.insert(String::from("clock_reads"), RefJson::U64(v.clock_reads));
    obj.insert(
        String::from("hlt_immediate_wakes"),
        RefJson::U64(v.hlt_immediate_wakes),
    );
    obj.insert(String::from("yield_count"), RefJson::U64(v.yield_count));
    obj.insert(String::from("yield_wait_us"), RefJson::U64(v.yield_wait_us));
    obj.insert(
        String::from("max_yield_gap_us"),
        RefJson::U64(v.max_yield_gap_us),
    );
    obj.insert(
        String::from("warm_resets"),
        RefJson::U64(u64::from(v.warm_resets)),
    );
    obj.insert(
        String::from("last_reset_source"),
        RefJson::Str(String::from(v.last_reset_source)),
    );
    obj.insert(
        String::from("shutdown_reason"),
        RefJson::Str(String::from(v.shutdown_reason)),
    );
    obj.insert(
        String::from("last_error"),
        RefJson::Str(String::from(v.last_error)),
    );
    obj.insert(
        String::from("last_exit_code"),
        RefJson::Str(format!("{:#x}", v.last_exit_code)),
    );
    obj.insert(
        String::from("last_rip"),
        RefJson::Str(format!("{:#x}", v.last_rip)),
    );
    obj.insert(String::from("regs"), RefJson::Obj(regs));
    obj.insert(
        String::from("started_from"),
        RefJson::Str(String::from(v.started_from)),
    );
    obj.insert(
        String::from("windows"),
        RefJson::Str(String::from(v.windows_state)),
    );
    obj.insert(
        String::from("copy_refused"),
        RefJson::Str(String::from(v.copy_refused)),
    );
    obj.insert(
        String::from("store_error"),
        RefJson::Str(String::from(v.store_error)),
    );
    obj.insert(
        String::from("waits_for_memory"),
        RefJson::Bool(v.waits_for_memory),
    );
    obj.insert(
        String::from("stop_error"),
        RefJson::Str(String::from(v.stop_error)),
    );
    obj.insert(String::from("start_us"), RefJson::U64(v.start_us));
    obj.insert(String::from("memory_copies"), RefJson::U64(v.memory_copies));
    obj.insert(
        String::from("memory_copied_mib"),
        RefJson::U64(v.memory_copied_mib),
    );
    obj.insert(
        String::from("last_pre_code_hex"),
        RefJson::Str(String::from(v.last_pre_code_hex)),
    );
    obj.insert(
        String::from("last_code_hex"),
        RefJson::Str(String::from(v.last_code_hex)),
    );
    obj.insert(
        String::from("stack_top"),
        RefJson::Arr(
            v.stack_top
                .iter()
                .map(|x| RefJson::Str(format!("{x:#x}")))
                .collect(),
        ),
    );
    obj.insert(
        String::from("bugcheck_data"),
        RefJson::Arr(
            v.bugcheck_data
                .iter()
                .map(|x| RefJson::Str(format!("{x:#x}")))
                .collect(),
        ),
    );
    obj.insert(
        String::from("xhci_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.xhci_bar_gpa)),
    );
    obj.insert(
        String::from("tablet_active"),
        RefJson::Bool(v.tablet_active),
    );
    obj.insert(
        String::from("tablet_reports"),
        RefJson::U64(v.tablet_reports),
    );
    obj.insert(String::from("xhci_cmds"), RefJson::U64(v.xhci_cmds));
    obj.insert(String::from("xhci_ep0"), RefJson::U64(v.xhci_ep0));
    obj.insert(
        String::from("xhci_port_resets"),
        RefJson::U64(v.xhci_port_resets),
    );
    obj.insert(
        String::from("e1000_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.e1000_bar_gpa)),
    );
    obj.insert(
        String::from("e1000_io_bar"),
        RefJson::Str(format!("{:#x}", v.e1000_io_bar)),
    );
    obj.insert(
        String::from("e1000_link_up"),
        RefJson::Bool(v.e1000_link_up),
    );
    obj.insert(
        String::from("e1000_tx_frames"),
        RefJson::U64(v.e1000_tx_frames),
    );
    obj.insert(
        String::from("e1000_rx_frames"),
        RefJson::U64(v.e1000_rx_frames),
    );
    obj.insert(String::from("e1000_irqs"), RefJson::U64(v.e1000_irqs));
    obj.insert(
        String::from("e1000_dhcp_acks"),
        RefJson::U64(v.e1000_dhcp_acks),
    );
    obj.insert(
        String::from("e1000_arp_replies"),
        RefJson::U64(v.e1000_arp_replies),
    );
    obj.insert(
        String::from("net_lease_active"),
        RefJson::Bool(v.net_lease_active),
    );
    obj.insert(
        String::from("net_lease_recoveries"),
        RefJson::U64(v.net_lease_recoveries),
    );
    obj.insert(String::from("win_agent"), RefJson::Obj(agent));
    obj.insert(
        String::from("nvme_pci"),
        RefJson::Str(String::from(v.nvme_pci)),
    );
    obj.insert(
        String::from("nvme_trace_tail"),
        RefJson::Arr(
            v.nvme_trace_tail
                .iter()
                .map(|s| RefJson::Str(s.clone()))
                .collect(),
        ),
    );
    obj.insert(
        String::from("hypercalls"),
        RefJson::Arr(
            v.hypercalls
                .iter()
                .map(|&(c, n)| RefJson::Arr(vec![RefJson::U64(u64::from(c)), RefJson::U64(n)]))
                .collect(),
        ),
    );
    obj.insert(String::from("unseen_events"), RefJson::U64(v.unseen_events));
    obj.insert(
        String::from("processors"),
        RefJson::Raw(String::from(v.processors_json)),
    );
    obj.insert(
        String::from("trace_tail"),
        RefJson::Str(String::from(v.trace_tail)),
    );
    obj.insert(
        String::from("debug_tail"),
        RefJson::Str(String::from(v.debug_tail)),
    );
    obj.insert(
        String::from("serial_tail"),
        RefJson::Str(String::from(v.serial_tail)),
    );
    RefJson::Obj(obj).encode()
}

fn ref_uefi_result_json(v: &UefiResultJsonView<'_>) -> String {
    let mut vbe = BTreeMap::new();
    vbe.insert(String::from("enabled"), RefJson::Bool(v.vbe.enabled));
    vbe.insert(String::from("width"), RefJson::U64(u64::from(v.vbe.width)));
    vbe.insert(
        String::from("height"),
        RefJson::U64(u64::from(v.vbe.height)),
    );
    vbe.insert(String::from("bpp"), RefJson::U64(u64::from(v.vbe.bpp)));

    let mut obj = BTreeMap::new();
    obj.insert(String::from("ok"), RefJson::Bool(v.ok));
    obj.insert(
        String::from("firmware"),
        RefJson::Str(String::from(v.firmware)),
    );
    obj.insert(String::from("disk"), RefJson::Str(String::from(v.disk)));
    obj.insert(String::from("mem_mib"), RefJson::U64(v.mem_mib as u64));
    obj.insert(String::from("elapsed_ms"), RefJson::U64(v.elapsed_ms));
    obj.insert(String::from("exits"), RefJson::U64(v.exits));
    obj.insert(String::from("vbe"), RefJson::Obj(vbe));
    obj.insert(
        String::from("bochs_fb_gpa"),
        RefJson::Str(format!("{:#x}", v.bochs_fb_gpa)),
    );
    obj.insert(
        String::from("nvme_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.nvme_bar_gpa)),
    );
    obj.insert(String::from("nvme_reads"), RefJson::U64(v.nvme_reads));
    obj.insert(String::from("nvme_writes"), RefJson::U64(v.nvme_writes));
    obj.insert(String::from("nvme_read_us"), RefJson::U64(v.nvme_read_us));
    obj.insert(String::from("nvme_write_us"), RefJson::U64(v.nvme_write_us));
    obj.insert(String::from("cow_pages"), RefJson::U64(v.cow_pages as u64));
    obj.insert(
        String::from("cow_cap_pages"),
        RefJson::U64(v.cow_cap_pages as u64),
    );
    obj.insert(
        String::from("cow_allocated_bytes"),
        RefJson::U64(v.cow_allocated_bytes as u64),
    );
    obj.insert(String::from("cow_overflows"), RefJson::U64(v.cow_overflows));
    obj.insert(
        String::from("cow_first_reject"),
        v.cow_first_reject.map_or(RefJson::Null, ref_cow_reject),
    );
    obj.insert(
        String::from("frames_presented"),
        RefJson::U64(v.frames_presented),
    );
    obj.insert(
        String::from("fb_blits_skipped"),
        RefJson::U64(v.fb_blits_skipped),
    );
    obj.insert(String::from("halted"), RefJson::Bool(v.halted));
    obj.insert(String::from("hlt_count"), RefJson::U64(v.hlt_count));
    obj.insert(
        String::from("hlt_immediate_wakes"),
        RefJson::U64(v.hlt_immediate_wakes),
    );
    obj.insert(String::from("yield_count"), RefJson::U64(v.yield_count));
    obj.insert(String::from("yield_wait_us"), RefJson::U64(v.yield_wait_us));
    obj.insert(
        String::from("max_yield_gap_us"),
        RefJson::U64(v.max_yield_gap_us),
    );
    obj.insert(
        String::from("warm_resets"),
        RefJson::U64(u64::from(v.warm_resets)),
    );
    obj.insert(
        String::from("last_reset_source"),
        RefJson::Str(String::from(v.last_reset_source)),
    );
    obj.insert(
        String::from("shutdown_reason"),
        RefJson::Str(String::from(v.shutdown_reason)),
    );
    obj.insert(
        String::from("last_error"),
        RefJson::Str(String::from(v.last_error)),
    );
    obj.insert(
        String::from("last_exit_code"),
        RefJson::Str(format!("{:#x}", v.last_exit_code)),
    );
    obj.insert(
        String::from("last_rip"),
        RefJson::Str(format!("{:#x}", v.last_rip)),
    );
    obj.insert(
        String::from("xhci_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.xhci_bar_gpa)),
    );
    obj.insert(
        String::from("tablet_active"),
        RefJson::Bool(v.tablet_active),
    );
    obj.insert(
        String::from("tablet_reports"),
        RefJson::U64(v.tablet_reports),
    );
    obj.insert(String::from("xhci_cmds"), RefJson::U64(v.xhci_cmds));
    obj.insert(String::from("xhci_ep0"), RefJson::U64(v.xhci_ep0));
    obj.insert(
        String::from("xhci_port_resets"),
        RefJson::U64(v.xhci_port_resets),
    );
    obj.insert(
        String::from("e1000_bar_gpa"),
        RefJson::Str(format!("{:#x}", v.e1000_bar_gpa)),
    );
    obj.insert(
        String::from("e1000_io_bar"),
        RefJson::Str(format!("{:#x}", v.e1000_io_bar)),
    );
    obj.insert(
        String::from("e1000_link_up"),
        RefJson::Bool(v.e1000_link_up),
    );
    obj.insert(
        String::from("e1000_tx_frames"),
        RefJson::U64(v.e1000_tx_frames),
    );
    obj.insert(
        String::from("e1000_rx_frames"),
        RefJson::U64(v.e1000_rx_frames),
    );
    obj.insert(
        String::from("e1000_dhcp_acks"),
        RefJson::U64(v.e1000_dhcp_acks),
    );
    obj.insert(
        String::from("e1000_arp_replies"),
        RefJson::U64(v.e1000_arp_replies),
    );
    obj.insert(
        String::from("net_lease_active"),
        RefJson::Bool(v.net_lease_active),
    );
    obj.insert(
        String::from("net_lease_recoveries"),
        RefJson::U64(v.net_lease_recoveries),
    );
    obj.insert(
        String::from("debug_tail"),
        RefJson::Str(String::from(v.debug_tail)),
    );
    obj.insert(
        String::from("serial_tail"),
        RefJson::Str(String::from(v.serial_tail)),
    );
    RefJson::Obj(obj).encode() + "\n"
}

fn ref_json_escape_bytes(bytes: &[u8], limit: usize) -> String {
    let mut out = String::new();
    for &b in bytes.iter().take(limit) {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            _ => {}
        }
    }
    out
}

fn ref_smp_exit_stats(s: &SmpExitStatsSnap) -> String {
    format!(
        "{{\"intr\":{},\"vintr\":{},\"hlt\":{},\"io\":{},\"msr\":{},\"x2apic_msr\":{},\"npf_lapic\":{},\"npf_pci\":{},\"npf_mmio\":{},\"vmmcall\":{},\"cpuid\":{},\"xsetbv\":{},\"halt_poll_hit\":{},\"ipi_skipped\":{},\"halt_wake\":{}}}",
        s.intr,
        s.vintr,
        s.hlt,
        s.io,
        s.msr,
        s.x2apic_msr,
        s.npf_lapic,
        s.npf_pci,
        s.npf_mmio,
        s.vmmcall,
        s.cpuid,
        s.xsetbv,
        s.halt_poll_hit,
        s.ipi_skipped,
        s.halt_wake
    )
}

fn ref_service_exit_stats(s: &ServiceExitStatsSnap) -> String {
    format!(
        "{{\"intr\":{},\"hlt\":{},\"halt_poll_hit\":{},\"ipi_skipped\":{},\"io\":{},\"msr\":{},\"npf_pci\":{},\"npf_mmio\":{},\"cpuid\":{}}}",
        s.intr, s.hlt, s.halt_poll_hit, s.ipi_skipped, s.io, s.msr, s.npf_pci, s.npf_mmio, s.cpuid
    )
}

fn ref_page_waits(p: &PageWaitsSnap) -> String {
    format!(
        "{{\"count\":{},\"us\":{},\"most_us\":{}}}",
        p.count, p.us, p.most_us
    )
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn sample_uefi_status<'a>(
    stack_top: &'a [u64],
    bugcheck_data: &'a [u64],
    nvme_trace_tail: &'a [String],
    hypercalls: &'a [(u16, u64)],
    cow_first_reject: Option<UefiCowRejectView<'a>>,
    clock_off_ms: Option<i64>,
) -> UefiStatusJsonView<'a> {
    UefiStatusJsonView {
        running: true,
        in_pool: true,
        core_waits_json: "{\"count\":7,\"longest_us\":42,\"us\":190}",
        firmware: "vol0:/cranos/OVMF.fd",
        disk: "vol0:/cranos/win11_shared.img",
        mem_mib: 4096,
        exits: 1_234_567,
        elapsed_ms: 9876,
        vbe: UefiVbeView {
            enabled: true,
            width: 1920,
            height: 1080,
            bpp: 32,
        },
        bochs_fb_gpa: 0xFD00_0000,
        nvme_bar_gpa: 0xFE80_0000,
        nvme_reads: 4120,
        nvme_writes: 318,
        nvme_read_us: 12_345,
        nvme_write_us: 2_345,
        nvme_image_bytes: 98_765_432,
        nvme_image_bytes_again: 12_345_678,
        nvme_doorbells: 900,
        nvme_requests: 1500,
        nvme_requests_most: 16,
        cow_pages: 420,
        cow_cap_pages: 32_768,
        cow_allocated_bytes: 420 * 4096,
        cow_overflows: 1,
        cow_first_reject,
        frames_presented: 600,
        fb_blits_skipped: 120,
        halted: false,
        hlt_count: 55_000,
        clock_reads: 444_444,
        hlt_immediate_wakes: 333,
        yield_count: 222,
        yield_wait_us: 15_000,
        max_yield_gap_us: 3900,
        warm_resets: 1,
        last_reset_source: "pci_cf9",
        shutdown_reason: "",
        last_error: "quote\"slash\\ctrl\x01\x08\x0c\n\r\t",
        last_exit_code: 0x7C,
        last_rip: 0xFFFF_F800_1234_5678,
        regs: UefiRegsView {
            rax: 0,
            rcx: 0xDEAD_BEEF,
            rdx: 0x1234_5678_9ABC_DEF0,
            rsp: 0xFFFF_D000_0000_1000,
            r8: 1,
            r9: u64::MAX,
            rflags: 0x246,
            cr0: 0x8005_0033,
            cr2: 0x0,
            cr3: 0x1A_B000,
            cr4: 0x35_06F8,
        },
        started_from: "copy",
        windows_state: "ready",
        copy_refused: "",
        store_error: "",
        waits_for_memory: false,
        stop_error: "",
        start_us: 148_500,
        memory_copies: 8192,
        memory_copied_mib: 16,
        last_pre_code_hex: "48895c2408574883ec20",
        last_code_hex: "0f01d9c3cccccccc",
        stack_top,
        bugcheck_data,
        xhci_bar_gpa: 0xFE81_0000,
        tablet_active: true,
        tablet_reports: 2048,
        xhci_cmds: 45,
        xhci_ep0: 19,
        xhci_port_resets: 2,
        e1000_bar_gpa: 0xFE82_0000,
        e1000_io_bar: 0xC040,
        e1000_link_up: true,
        e1000_tx_frames: 910,
        e1000_rx_frames: 1200,
        e1000_irqs: 880,
        e1000_dhcp_acks: 1,
        e1000_arp_replies: 3,
        net_lease_active: true,
        net_lease_recoveries: 0,
        win_agent: UefiWinAgentView {
            enabled: true,
            connected: true,
            phase: "ready",
            input_owner: "agent",
            host_file_grants_enabled: true,
            agent_gen: 4,
            session_gen: 9,
            mapped_windows: 2,
            frames_decoded: 350,
            events_sent: 120,
            launches_sent: 3,
            launches_succeeded: 3,
            launches_failed: 0,
            clock_off_ms,
            forced_resets: 0,
            concurrent_syn_resets: 0,
            last_launch_error: "",
        },
        nvme_pci: "cmd=0x0007 bar0=0xfe800000(en=1) msi(en=1 mask=0 pend=0 addr=0xfee00000 data=0x0051) intx_dis=1 csts=0x1 intms=0x0 irq_assert=0 posts=99",
        nvme_trace_tail,
        hypercalls,
        unseen_events: 0,
        processors_json: "{\"count\":2,\"lock_wait_us\":15,\"lock_waits\":4,\"longest_lock_wait_us\":9,\"next\":2,\"preparation\":\"ready\",\"setting\":2,\"stored\":2,\"too_few_cores\":false}",
        trace_tail: "WRMSR 0x40000070=0x1 rip=0xfffff8001234\nRDMSR 0xc0010015 rip=0xfffff8005678",
        debug_tail: "OVMF DXE ready\r\n",
        serial_tail: "Windows Boot Manager\n",
    }
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity tests across svm_uefi, svm, and svm_smp helpers
// ---------------------------------------------------------------------------

#[test]
fn uefi_status_and_result_json_bit_exact_parity() {
    let stack = [0xFFFF_F800_0001_0000u64, 0, 0x1234, u64::MAX];
    let bugcheck = [0x0000_007E, 0xC000_0005, 0xFFFF_F800_ABCD_0001];
    let nvme_trace = vec![
        String::from("e=100 eoi_retrigger(x2) vec=0x51"),
        String::from("e=200 \"quoted\"\\line\nnext"),
    ];
    let hypercalls = [(0x0008u16, 123u64), (0x0052, 4567)];

    for (reject, clock_off) in [
        (
            Some(UefiCowRejectView {
                nsid: 1,
                lba: 0x1000,
                sectors: 8,
                reason: "budget_exceeded",
            }),
            Some(-1250i64),
        ),
        (None, Some(0)),
        (None, Some(987_654_321)),
        (None, None),
    ] {
        let view = sample_uefi_status(
            &stack,
            &bugcheck,
            &nvme_trace,
            &hypercalls,
            reject,
            clock_off,
        );
        let expected = ref_uefi_status_json(&view);
        let mut actual = String::new();
        write_uefi_status_json_into(&mut actual, &view);
        assert_eq!(actual, expected, "UEFI status_json bit-exact mismatch");
    }

    let res_view = UefiResultJsonView {
        ok: true,
        firmware: "vol0:/cranos/OVMF.fd",
        disk: "vol0:/cranos/win11.img",
        mem_mib: 4096,
        elapsed_ms: 12_345,
        exits: 999_999,
        vbe: UefiVbeView {
            enabled: true,
            width: 1920,
            height: 1080,
            bpp: 32,
        },
        bochs_fb_gpa: 0xFD00_0000,
        nvme_bar_gpa: 0xFE80_0000,
        nvme_reads: 5000,
        nvme_writes: 250,
        nvme_read_us: 99_000,
        nvme_write_us: 12_000,
        cow_pages: 100,
        cow_cap_pages: 8192,
        cow_allocated_bytes: 409_600,
        cow_overflows: 0,
        cow_first_reject: Some(UefiCowRejectView {
            nsid: 2,
            lba: 999,
            sectors: 16,
            reason: "host_memory_low",
        }),
        frames_presented: 120,
        fb_blits_skipped: 45,
        halted: true,
        hlt_count: 88_888,
        hlt_immediate_wakes: 77,
        yield_count: 66,
        yield_wait_us: 55_000,
        max_yield_gap_us: 4_100,
        warm_resets: 2,
        last_reset_source: "port92",
        shutdown_reason: "ACPI S5 shutdown",
        last_error: "none\x02\x1f\"\\",
        last_exit_code: 0x7B,
        last_rip: 0x1000_2000,
        xhci_bar_gpa: 0xFE81_0000,
        tablet_active: true,
        tablet_reports: 321,
        xhci_cmds: 12,
        xhci_ep0: 8,
        xhci_port_resets: 1,
        e1000_bar_gpa: 0xFE82_0000,
        e1000_io_bar: 0xC000,
        e1000_link_up: true,
        e1000_tx_frames: 400,
        e1000_rx_frames: 500,
        e1000_dhcp_acks: 1,
        e1000_arp_replies: 2,
        net_lease_active: false,
        net_lease_recoveries: 1,
        debug_tail: "dbg\nline2",
        serial_tail: "ser\tline2",
    };
    let expected_res = ref_uefi_result_json(&res_view);
    let mut actual_res = String::new();
    write_uefi_result_json_into(&mut actual_res, &res_view);
    assert_eq!(
        actual_res, expected_res,
        "UEFI result_json bit-exact mismatch"
    );
}

#[test]
fn svm_status_probe_boot_and_snapshot_json_bit_exact_parity() {
    let smp = SmpExitStatsSnap {
        intr: 11,
        vintr: 22,
        hlt: 33,
        io: 44,
        msr: 55,
        x2apic_msr: 66,
        npf_lapic: 77,
        npf_pci: 88,
        npf_mmio: 99,
        vmmcall: 101,
        cpuid: 202,
        xsetbv: 303,
        halt_poll_hit: 404,
        ipi_skipped: 505,
        halt_wake: 606,
    };
    let svc = ServiceExitStatsSnap {
        intr: 1,
        hlt: 2,
        halt_poll_hit: 3,
        ipi_skipped: 4,
        io: 5,
        msr: 6,
        npf_pci: 7,
        npf_mmio: 8,
        cpuid: 9,
    };
    let pw = PageWaitsSnap {
        count: 17,
        us: 420,
        most_us: 95,
    };

    let mut tmp = String::new();
    write_smp_exit_stats_json_into(&mut tmp, &smp);
    assert_eq!(tmp, ref_smp_exit_stats(&smp));
    tmp.clear();
    write_service_exit_stats_json_into(&mut tmp, &svc);
    assert_eq!(tmp, ref_service_exit_stats(&svc));
    tmp.clear();
    write_page_waits_json_into(&mut tmp, &pw);
    assert_eq!(tmp, ref_page_waits(&pw));

    for service_exits in [ServiceExitsSnap::Smp(smp), ServiceExitsSnap::Single(svc)] {
        let view = SvmStatusView {
            vendor: "AuthenticAMD",
            is_amd: true,
            svm_supported: true,
            svmdis: false,
            svm_lock: false,
            rev: 1,
            nasid: 32768,
            npt: true,
            lbr_virt: true,
            nrips: true,
            vmcb_clean: true,
            flush_by_asid: true,
            decode_assists: true,
            ready_for_vmrun: true,
            vm_arena_used_bytes: 128 << 20,
            sparse_guest_ram_bytes: 512 << 20,
            probe_runs: 3,
            last_exit_code: 0x81,
            last_guest_rax: 42,
            last_window_w: 1920,
            last_window_h: 1080,
            last_window_presents: 450,
            smp_exits: smp,
            service_exits,
            page_waits: pw,
            vcpu_pool_json: "{\"aps\":6}",
            storage_service_json: "{\"ready\":true}",
            zygote_json: "{\"warm\":1}",
            vm_snapshots_json: "{\"count\":2}",
        };
        let svc_str = match service_exits {
            ServiceExitsSnap::Smp(s) => ref_smp_exit_stats(&s),
            ServiceExitsSnap::Single(s) => ref_service_exit_stats(&s),
        };
        let expected = format!(
            "{{\"vendor\":\"{}\",\"is_amd\":{},\"svm_supported\":{},\"svmdis\":{},\"svm_lock\":{},\"rev\":{},\"nasid\":{},\"npt\":{},\"lbr_virt\":{},\"nrips\":{},\"vmcb_clean\":{},\"flush_by_asid\":{},\"decode_assists\":{},\"ready_for_vmrun\":{},\"vm_arena_used_bytes\":{},\"sparse_guest_ram_bytes\":{},\"probe_runs\":{},\"last_exit_code\":\"{:#x}\",\"last_guest_rax\":{},\"last_window_w\":{},\"last_window_h\":{},\"last_window_presents\":{},\"smp_exits\":{},\"service_exits\":{},\"page_waits\":{},\"vcpu_pool\":{},\"storage_service\":{},\"zygote\":{},\"vm_snapshots\":{}}}\n",
            view.vendor,
            view.is_amd,
            view.svm_supported,
            view.svmdis,
            view.svm_lock,
            view.rev,
            view.nasid,
            view.npt,
            view.lbr_virt,
            view.nrips,
            view.vmcb_clean,
            view.flush_by_asid,
            view.decode_assists,
            view.ready_for_vmrun,
            view.vm_arena_used_bytes,
            view.sparse_guest_ram_bytes,
            view.probe_runs,
            view.last_exit_code,
            view.last_guest_rax,
            view.last_window_w,
            view.last_window_h,
            view.last_window_presents,
            ref_smp_exit_stats(&smp),
            svc_str,
            ref_page_waits(&pw),
            view.vcpu_pool_json,
            view.storage_service_json,
            view.zygote_json,
            view.vm_snapshots_json,
        );
        let mut actual = String::new();
        write_svm_status_json_into(&mut actual, &view);
        assert_eq!(actual, expected, "svm::status_json bit-exact mismatch");
    }

    // Probe JSON parity
    let pv = SvmProbeJsonView {
        ok: true,
        rev: 1,
        nasid: 64,
        exit_code: 0x81,
        exit_info1: 0,
        exit_info2: 0x1000,
        guest_rax: 42,
        guest_rip: 0x2000,
        next_rip: 0x2003,
    };
    let expected_probe = format!(
        "{{\"ok\":{},\"arch\":\"amd_svm\",\"npt\":true,\"rev\":{},\"nasid\":{},\"exit_code\":\"{:#x}\",\"exit_info1\":\"{:#x}\",\"exit_info2\":\"{:#x}\",\"guest_rax\":{},\"guest_rip\":\"{:#x}\",\"next_rip\":\"{:#x}\"}}\n",
        pv.ok,
        pv.rev,
        pv.nasid,
        pv.exit_code,
        pv.exit_info1,
        pv.exit_info2,
        pv.guest_rax,
        pv.guest_rip,
        pv.next_rip
    );
    let mut actual_probe = String::new();
    write_svm_probe_json_into(&mut actual_probe, &pv);
    assert_eq!(actual_probe, expected_probe);

    // Boot Linux JSON parity (with >4096B serial & non-ASCII bytes)
    let mut serial = Vec::with_capacity(5000);
    for i in 0..5000usize {
        serial.push(match i % 9 {
            0 => b'"',
            1 => b'\\',
            2 => b'\n',
            3 => b'\r',
            4 => b'\t',
            5 => 0x00,
            6 => 0xFF,
            _ => b'A' + (i % 26) as u8,
        });
    }
    for evt in [Some([0x1, 0x20, 0x300, 0xDEAD_BEEF]), None] {
        let bv = BootLinuxJsonView {
            ok: true,
            path: "/boot/vmlinuz-\"test\"\\1",
            bzimage_bytes: 12_000_000,
            initrd_bytes: 4_000_000,
            initrd_gpa: 0x1000_0000,
            blk_bytes: 64_000,
            blk_reads: 18,
            gpu_passthrough: evt.is_some(),
            iommu_flr_ok: true,
            iommu_cmd_restored: true,
            iommu_evt_count: 3,
            iommu_first_evt: evt,
            payload_bytes: 11_990_000,
            setup_sects: 12,
            boot_protocol: 0x020F,
            mem_mib: 512,
            exit_code: 0x7B,
            exit_info1: 0x11,
            exit_info2: 0x22,
            guest_rip: 0xFFFF_8100_0000,
            guest_cr2: 0,
            guest_cr3: 0x10_0000,
            guest_cr4: 0x20,
            total_exits: 1000,
            io_exits: 200,
            msr_exits: 100,
            cpuid_exits: 50,
            pause_exits: 10,
            intr_exits: 20,
            mmio_exits: 30,
            virtio_notifies: 40,
            window_presents: 5,
            window_rejected: 0,
            window_w: 800,
            window_h: 600,
            window_corner: [10, 20, 30, 255],
            window_fnv1a64: 0x0011_2233_4455_6677,
            serial_out: &serial,
            arena_bytes_after: 0,
        };
        let evt_str = match evt {
            Some(e) => format!(
                "[\"{:#x}\",\"{:#x}\",\"{:#x}\",\"{:#x}\"]",
                e[0], e[1], e[2], e[3]
            ),
            None => String::from("null"),
        };
        let preview = ref_json_escape_bytes(&serial, 2048);
        let tail_start = serial.len().saturating_sub(4096);
        let tail_preview = ref_json_escape_bytes(&serial[tail_start..], 4096);
        let expected_boot = format!(
            "{{\"ok\":{},\"path\":\"{}\",\"bzimage_bytes\":{},\"initrd_bytes\":{},\"initrd_gpa\":\"{:#x}\",\"blk_bytes\":{},\"blk_reads\":{},\"gpu_passthrough\":{},\"iommu_flr_ok\":{},\"iommu_cmd_restored\":{},\"iommu_evt_count\":{},\"iommu_first_evt\":{},\"payload_bytes\":{},\"setup_sects\":{},\"boot_protocol\":\"{:#x}\",\"mem_mib\":{},\"exit_code\":\"{:#x}\",\"exit_info1\":\"{:#x}\",\"exit_info2\":\"{:#x}\",\"guest_rip\":\"{:#x}\",\"guest_cr2\":\"{:#x}\",\"guest_cr3\":\"{:#x}\",\"guest_cr4\":\"{:#x}\",\"total_exits\":{},\"io_exits\":{},\"msr_exits\":{},\"cpuid_exits\":{},\"pause_exits\":{},\"intr_exits\":{},\"mmio_exits\":{},\"virtio_notifies\":{},\"window_presents\":{},\"window_rejected\":{},\"window_size\":\"{}x{}\",\"window_corner\":[{},{},{},{}],\"window_fnv1a64\":\"{:#018x}\",\"serial_len\":{},\"serial\":\"{}\",\"serial_tail\":\"{}\",\"arena_bytes_after\":{}}}\n",
            bv.ok,
            ref_json_escape_bytes(bv.path.as_bytes(), 256),
            bv.bzimage_bytes,
            bv.initrd_bytes,
            bv.initrd_gpa,
            bv.blk_bytes,
            bv.blk_reads,
            bv.gpu_passthrough,
            bv.iommu_flr_ok,
            bv.iommu_cmd_restored,
            bv.iommu_evt_count,
            evt_str,
            bv.payload_bytes,
            bv.setup_sects,
            bv.boot_protocol,
            bv.mem_mib,
            bv.exit_code,
            bv.exit_info1,
            bv.exit_info2,
            bv.guest_rip,
            bv.guest_cr2,
            bv.guest_cr3,
            bv.guest_cr4,
            bv.total_exits,
            bv.io_exits,
            bv.msr_exits,
            bv.cpuid_exits,
            bv.pause_exits,
            bv.intr_exits,
            bv.mmio_exits,
            bv.virtio_notifies,
            bv.window_presents,
            bv.window_rejected,
            bv.window_w,
            bv.window_h,
            bv.window_corner[0],
            bv.window_corner[1],
            bv.window_corner[2],
            bv.window_corner[3],
            bv.window_fnv1a64,
            bv.serial_out.len(),
            preview,
            tail_preview,
            bv.arena_bytes_after,
        );
        let mut actual_boot = String::new();
        write_boot_linux_json_into(&mut actual_boot, &bv);
        assert_eq!(actual_boot, expected_boot);
    }

    // Snapshot capture & restore JSON parity (including invalid UTF-8 tail bytes!)
    let snap_serial = b"hello\n\xff\xfe\"world'\t";
    let cap_v = SnapshotCaptureJsonView {
        name: "app:calc\"1",
        total_ms: 420,
        capture_us: 12_345,
        chunks: 16,
        footprint_mib: 32,
        ram_mib: 256,
        cookie_gpa: 0x3FF0_0000,
        vcpu_rip: 0xFFFF_8000_0010,
        exits: 7890,
        serial_out: snap_serial,
    };
    let tail_lossy = String::from_utf8_lossy(snap_serial);
    let expected_cap = format!(
        "{{\"ok\":true,\"name\":{:?},\"total_ms\":{},\"capture_us\":{},\"chunks\":{},\"footprint_mib\":{},\"ram_mib\":{},\"cookie_gpa\":\"{:#x}\",\"vcpu_rip\":\"{:#x}\",\"exits\":{},\"serial\":{:?}}}\n",
        cap_v.name,
        cap_v.total_ms,
        cap_v.capture_us,
        cap_v.chunks,
        cap_v.footprint_mib,
        cap_v.ram_mib,
        cap_v.cookie_gpa,
        cap_v.vcpu_rip,
        cap_v.exits,
        tail_lossy.as_ref(),
    );
    let mut actual_cap = String::new();
    write_snapshot_capture_json_into(&mut actual_cap, &cap_v);
    assert_eq!(actual_cap, expected_cap);

    for shutdown in [Some(0u64), Some(42), None] {
        let rst_v = SnapshotRestoreJsonView {
            ok: shutdown == Some(0),
            name: "base:linux",
            restore_gen: 7,
            fork_us: 320,
            total_us: 9_800,
            cow_faults: 12,
            demand_faults: 5,
            exits: 650,
            shutdown,
            timed_out: false,
            disk_roundtrip: true,
            disk_bytes: 2_097_152,
            disk_encode_us: 1500,
            disk_decode_us: 900,
            snapshot_intact: true,
            epoch_secs: 1_760_000_000,
            rng0: 0x0001_0203_0405_0607,
            serial_out: snap_serial,
        };
        let expected_rst = format!(
            "{{\"ok\":{},\"name\":{:?},\"restore_gen\":{},\"fork_us\":{},\"total_us\":{},\"cow_faults\":{},\"demand_faults\":{},\"exits\":{},\"shutdown\":{},\"timed_out\":{},\"disk_roundtrip\":{},\"disk_bytes\":{},\"disk_encode_us\":{},\"disk_decode_us\":{},\"snapshot_intact\":{},\"epoch_secs\":{},\"rng0\":\"{:#018x}\",\"serial\":{:?}}}\n",
            rst_v.ok,
            rst_v.name,
            rst_v.restore_gen,
            rst_v.fork_us,
            rst_v.total_us,
            rst_v.cow_faults,
            rst_v.demand_faults,
            rst_v.exits,
            rst_v
                .shutdown
                .map_or(String::from("null"), |v| format!("{v}")),
            rst_v.timed_out,
            rst_v.disk_roundtrip,
            rst_v.disk_bytes,
            rst_v.disk_encode_us,
            rst_v.disk_decode_us,
            rst_v.snapshot_intact,
            rst_v.epoch_secs,
            rst_v.rng0,
            tail_lossy.as_ref(),
        );
        let mut actual_rst = String::new();
        write_snapshot_restore_json_into(&mut actual_rst, &rst_v);
        assert_eq!(actual_rst, expected_rst);
    }
}

#[test]
fn uefi_diagnostics_traces_and_vmexit_buffers_bit_exact_parity() {
    // NVMe PCI summary
    let f = NvmePciSummaryFields {
        command: 0x0007,
        bar0: 0xFE80_0000,
        bar0_enabled: true,
        msi_enabled: true,
        msi_masked: false,
        msi_pending: true,
        msi_addr: 0xFEE0_0000,
        msi_data: 0x0051,
        intx_disabled: true,
        csts: 0x1,
        intms: 0x0,
        irq_asserted: false,
        posts: 12345,
    };
    let expected_pci = format!(
        "cmd={:#06x} bar0={:#x}(en={}) msi(en={} mask={} pend={} addr={:#x} data={:#06x}) intx_dis={} csts={:#x} intms={:#x} irq_assert={} posts={}",
        f.command,
        f.bar0,
        u8::from(f.bar0_enabled),
        u8::from(f.msi_enabled),
        u8::from(f.msi_masked),
        u8::from(f.msi_pending),
        f.msi_addr,
        f.msi_data,
        u8::from(f.intx_disabled),
        f.csts,
        f.intms,
        u8::from(f.irq_asserted),
        f.posts
    );
    let mut actual_pci = String::new();
    write_nvme_pci_summary_into(&mut actual_pci, &f);
    assert_eq!(actual_pci, expected_pci);

    // Managed image rev tag & CoW error
    let mut rev = String::new();
    write_managed_image_rev_tag_into(&mut rev, 64_424_509_440, 0x0001_0203_ABCD_EF09);
    assert_eq!(
        rev,
        format!(
            "len={}:hdr={:016x}",
            64_424_509_440u64, 0x0001_0203_ABCD_EF09u64
        )
    );

    let rej = UefiCowRejectView {
        nsid: 1,
        lba: 4096,
        sectors: 8,
        reason: "budget_exceeded",
    };
    let mut cow_err = String::new();
    write_cow_full_error_into(&mut cow_err, &rej, 500, 512, 256 * 1024 * 1024);
    assert_eq!(
        cow_err,
        "Windows CoW overlay full (nsid=1 lba=4096 sectors=8 reason=budget_exceeded used=500/512 pages, 256 MiB allocated)"
    );

    // Trace formatters & ring recycling parity
    let mut ref_ring: Vec<String> = Vec::new();
    let mut opt_ring: Vec<String> = Vec::new();
    for i in 0..100u64 {
        let ref_line = match i % 6 {
            0 => format!(
                "VMMCALL rip={:#x} rcx={:#x} rdx={:#x} r8={:#x}",
                i * 16,
                i,
                i + 1,
                i + 2
            ),
            1 => format!(
                "WRMSR {:#x}={:#x} rip={:#x}",
                0x4000_0000 + i as u32,
                i * 3,
                i * 8
            ),
            2 => format!("RDMSR {:#x} rip={:#x}", 0xC001_0000 + i as u32, i * 8),
            3 => format!("e={i} eoi_retrigger(x2) vec={:#x}", i as u8),
            4 => format!("--- warm reset #{} (pci_cf9) ---", i as u32),
            _ => format!("e={i} warm_reset #{} (port92)", i as u32),
        };
        if ref_ring.len() >= 32 {
            ref_ring.remove(0);
        }
        ref_ring.push(ref_line);

        push_capped_trace_with(&mut opt_ring, 32, |line| match i % 6 {
            0 => write_vmmcall_trace_into(line, i * 16, i, i + 1, i + 2),
            1 => write_wrmsr_trace_into(line, 0x4000_0000 + i as u32, i * 3, i * 8),
            2 => write_rdmsr_trace_into(line, 0xC001_0000 + i as u32, i * 8),
            3 => write_eoi_retrigger_trace_into(line, i, "x2", i as u8),
            4 => write_warm_reset_trace_into(line, i as u32, "pci_cf9"),
            _ => write_warm_reset_nvme_trace_into(line, i, i as u32, "port92"),
        });
    }
    assert_eq!(opt_ring, ref_ring);

    // UTF-8 lossy tail, join_lines_into, sync_string_vec_in_place, push_hex_byte_lower
    let mixed = b"abc\xF0\x9F\x98\x80\xFF\xFEdef\xC3\xA9";
    let mut tail = String::from("stale_data");
    write_utf8_lossy_tail_into(&mut tail, mixed, 10);
    assert_eq!(
        tail,
        String::from_utf8_lossy(&mixed[mixed.len() - 10..]).as_ref()
    );

    let mut joined = String::from("old");
    join_lines_into(&mut joined, &opt_ring);
    assert_eq!(joined, opt_ring.join("\n"));

    let mut synced = vec![String::from("preexisting")];
    sync_string_vec_in_place(&mut synced, &opt_ring);
    assert_eq!(synced, opt_ring);
    sync_string_vec_in_place(&mut synced, &opt_ring[..4]);
    assert_eq!(synced, &opt_ring[..4]);

    let mut hex = String::new();
    for b in 0u8..=255 {
        push_hex_byte_lower(&mut hex, b);
    }
    let expected_hex: String = (0u8..=255).map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, expected_hex);

    // BGRA -> RGBA SWAR parity (including non-multiple-of-4 trailing bytes untouched)
    for len in [0usize, 1, 2, 3, 4, 7, 16, 259, 4096] {
        let mut a: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
        let mut b = a.clone();
        for px in a.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        bgra_to_rgba_in_place(&mut b);
        assert_eq!(a, b, "bgra_to_rgba_in_place mismatch len={len}");
    }

    // InlineHpaBuf inline & spill parity
    let mut hpas = InlineHpaBuf::new();
    for i in 0..80u64 {
        hpas.push(i * 0x20_0000);
    }
    let expected_hpas: Vec<u64> = (0..80u64).map(|i| i * 0x20_0000).collect();
    assert_eq!(hpas.as_slice(), expected_hpas.as_slice());
}

// ---------------------------------------------------------------------------
// 2. Adversarial boundary probes (700+ probes, 0 panics)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_boundary_probes_zero_panics() {
    let mut probes = 0usize;
    let mut out = String::new();
    let mut ring: Vec<String> = Vec::new();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    // Cap = 0 and shrinking cap on push_capped_trace_with
    push_capped_trace_with(&mut ring, 0, |s| s.push_str("ignored"));
    assert!(ring.is_empty());
    for _ in 0..10 {
        push_capped_trace_with(&mut ring, 10, |s| s.push_str("entry"));
    }
    push_capped_trace_with(&mut ring, 3, |s| s.push_str("shrunk"));
    assert_eq!(ring.len(), 3);
    assert_eq!(ring[2], "shrunk");
    probes += 12;

    // SerialChunkBuf overflow fails closed
    let mut chunk = SerialChunkBuf::new();
    for i in 0..300u16 {
        let ok = chunk.push(i as u8);
        assert_eq!(ok, i < 256);
        probes += 1;
    }
    assert_eq!(chunk.as_slice().len(), 256);
    chunk.clear();
    assert!(chunk.is_empty());

    // Randomized invalid UTF-8, control chars, boundary integers, extreme limits (400+ probes)
    let mut raw = [0u8; 64];
    for p in 0..420usize {
        for b in &mut raw {
            *b = (next() >> 24) as u8;
        }
        let lim = match p % 5 {
            0 => 0,
            1 => 1,
            2 => 31,
            3 => 64,
            _ => usize::MAX,
        };
        out.clear();
        write_ascii_json_escaped_bytes_into(&mut out, &raw, lim);
        assert_eq!(out, ref_json_escape_bytes(&raw, lim));

        write_utf8_lossy_tail_into(&mut out, &raw, lim);
        let st = raw.len().saturating_sub(lim);
        assert_eq!(out, String::from_utf8_lossy(&raw[st..]).as_ref());

        // Control chars + quotes + UTF-8 in write_json_quoted_str_into
        let s = String::from_utf8_lossy(&raw);
        let mut q_opt = String::new();
        let mut q_ref = String::new();
        write_json_quoted_str_into(&mut q_opt, &s);
        write_ref_json_str(&mut q_ref, &s);
        assert_eq!(q_opt, q_ref);

        // Edge integer values in status JSON
        let edge_u64 = match p % 4 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            _ => next(),
        };
        let edge_i64 = match p % 4 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            _ => next() as i64,
        };
        let mut st_json = String::new();
        let edge_stack = [edge_u64];
        let edge_bc = [0, edge_u64];
        let edge_hc = [(u16::MAX, edge_u64)];
        let v = sample_uefi_status(&edge_stack, &edge_bc, &[], &edge_hc, None, Some(edge_i64));
        write_uefi_status_json_into(&mut st_json, &v);
        assert!(st_json.starts_with('{') && st_json.ends_with('}'));

        let mut hpa = InlineHpaBuf::new();
        let n = p % 40;
        for k in 0..n {
            hpa.push(edge_u64.wrapping_add(k as u64));
        }
        assert_eq!(hpa.as_slice().len(), n);
        hpa.clear();
        assert!(hpa.is_empty());

        probes += 1;
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// 3. Steady-state zero-alloc canary: (0, 0, 0) across 10,000+ ops
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_alloc_canary_10k_ops() {
    assert_alloc_canary_active();

    let stack = [0xFFFF_F800_0001_0000u64, 0x1000, 0x2000, 0x3000];
    let bugcheck = [0x7E, 0xC000_0005];
    let nvme_trace_src = vec![
        String::from("e=100 eoi_retrigger(x2) vec=0x51"),
        String::from("e=200 eoi_retrigger(hv) vec=0x52"),
    ];
    let hypercalls = [(0x0008u16, 42u64)];
    let uefi_view = sample_uefi_status(
        &stack,
        &bugcheck,
        &nvme_trace_src,
        &hypercalls,
        Some(UefiCowRejectView {
            nsid: 1,
            lba: 512,
            sectors: 8,
            reason: "budget_exceeded",
        }),
        Some(-12),
    );
    let smp = SmpExitStatsSnap {
        intr: 10,
        vintr: 20,
        hlt: 30,
        io: 40,
        msr: 50,
        x2apic_msr: 60,
        npf_lapic: 70,
        npf_pci: 80,
        npf_mmio: 90,
        vmmcall: 100,
        cpuid: 110,
        xsetbv: 120,
        halt_poll_hit: 130,
        ipi_skipped: 140,
        halt_wake: 150,
    };
    let svm_view = SvmStatusView {
        vendor: "AuthenticAMD",
        is_amd: true,
        svm_supported: true,
        svmdis: false,
        svm_lock: false,
        rev: 1,
        nasid: 32768,
        npt: true,
        lbr_virt: true,
        nrips: true,
        vmcb_clean: true,
        flush_by_asid: true,
        decode_assists: true,
        ready_for_vmrun: true,
        vm_arena_used_bytes: 64 << 20,
        sparse_guest_ram_bytes: 256 << 20,
        probe_runs: 1,
        last_exit_code: 0x81,
        last_guest_rax: 42,
        last_window_w: 1920,
        last_window_h: 1080,
        last_window_presents: 100,
        smp_exits: smp,
        service_exits: ServiceExitsSnap::Smp(smp),
        page_waits: PageWaitsSnap {
            count: 4,
            us: 80,
            most_us: 30,
        },
        vcpu_pool_json: "{\"aps\":6}",
        storage_service_json: "{\"ready\":true}",
        zygote_json: "{\"warm\":1}",
        vm_snapshots_json: "{\"count\":2}",
    };
    let pci_fields = NvmePciSummaryFields {
        command: 7,
        bar0: 0xFE80_0000,
        bar0_enabled: true,
        msi_enabled: true,
        msi_masked: false,
        msi_pending: false,
        msi_addr: 0xFEE0_0000,
        msi_data: 0x51,
        intx_disabled: true,
        csts: 1,
        intms: 0,
        irq_asserted: false,
        posts: 55,
    };

    // Pre-allocate and warm steady-state buffers once.
    let mut uefi_buf = String::with_capacity(8192);
    let mut svm_buf = String::with_capacity(4096);
    let mut pci_buf = String::with_capacity(256);
    let mut tail_buf = String::with_capacity(256);
    let mut join_buf = String::with_capacity(4096);
    let mut synced_vec = vec![String::with_capacity(64); 2];
    let mut trace_ring: Vec<String> = Vec::with_capacity(32);
    for i in 0..32u64 {
        let mut s = String::with_capacity(96);
        write_wrmsr_trace_into(&mut s, 0x4000_0070, i, 0xFFFF_F800_1234);
        trace_ring.push(s);
    }
    let mut pixels = vec![0x11u8; 256];
    let serial_bytes = b"OVMF Boot Manager\r\nReady\n";

    write_uefi_status_json_into(&mut uefi_buf, &uefi_view);
    write_svm_status_json_into(&mut svm_buf, &svm_view);
    write_nvme_pci_summary_into(&mut pci_buf, &pci_fields);
    write_utf8_lossy_tail_into(&mut tail_buf, serial_bytes, 128);
    join_lines_into(&mut join_buf, &trace_ring);
    sync_string_vec_in_place(&mut synced_vec, &nvme_trace_src);

    let cap_before = (
        uefi_buf.capacity(),
        svm_buf.capacity(),
        pci_buf.capacity(),
        tail_buf.capacity(),
        join_buf.capacity(),
    );

    let (allocs, bytes, ops) = measure_thread_allocs(|| {
        let mut total_ops = 0usize;
        for i in 0..1_250u64 {
            uefi_buf.clear();
            write_uefi_status_json_into(&mut uefi_buf, &uefi_view);
            svm_buf.clear();
            write_svm_status_json_into(&mut svm_buf, &svm_view);
            pci_buf.clear();
            write_nvme_pci_summary_into(&mut pci_buf, &pci_fields);
            push_capped_trace_with(&mut trace_ring, 32, |line| {
                write_wrmsr_trace_into(line, 0x4000_0070, i, 0xFFFF_F800_1234);
            });
            write_utf8_lossy_tail_into(&mut tail_buf, serial_bytes, 128);
            join_lines_into(&mut join_buf, &trace_ring);
            sync_string_vec_in_place(&mut synced_vec, &nvme_trace_src);

            let mut sbuf = SerialChunkBuf::new();
            for &b in serial_bytes {
                let _ = sbuf.push(b);
            }
            let mut hpas = InlineHpaBuf::new();
            for k in 0..16u64 {
                hpas.push(0x1_0000_0000 + k * 0x20_0000);
            }
            bgra_to_rgba_in_place(&mut pixels);
            std::hint::black_box((sbuf.as_slice().len(), hpas.as_slice().len(), pixels[0]));
            total_ops += 10;
        }
        total_ops
    });

    let cap_after = (
        uefi_buf.capacity(),
        svm_buf.capacity(),
        pci_buf.capacity(),
        tail_buf.capacity(),
        join_buf.capacity(),
    );
    let cap_growth = usize::from(cap_before != cap_after);
    assert!(
        ops >= 10_000,
        "expected >= 10,000 steady-state ops, ran {ops}"
    );
    assert_eq!(
        (allocs, bytes, cap_growth),
        (0, 0, 0),
        "steady-state hot path must be (0, 0, 0), got ({allocs}, {bytes}, {cap_growth})"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired `--release` ABAB microbenchmarks with rotating checksums
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut baseline: A, mut optimized: B) -> (f64, f64, f64)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    let mut base_times = [0.0f64; 3];
    let mut opt_times = [0.0f64; 3];
    let mut ck_base = 0u64;
    let mut ck_opt = 0u64;

    let _ = std::hint::black_box(baseline(0));
    let _ = std::hint::black_box(optimized(0));
    for round in 0..3 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);

            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);
        } else {
            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);

            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);
        }
    }

    assert_ne!(ck_base, 0, "{name}: zero baseline checksum");
    assert_eq!(ck_base, ck_opt, "{name}: checksum mismatch");

    base_times.sort_by(|a, b| a.total_cmp(b));
    opt_times.sort_by(|a, b| a.total_cmp(b));
    let med_base = base_times[1];
    let med_opt = opt_times[1];
    let speedup = med_base / med_opt.max(1e-9);
    println!(
        "[ABAB] {name:<34} base={med_base:9.1} ns/op | opt={med_opt:9.1} ns/op | speedup={speedup:5.2}x | ck={ck_opt:#018x}"
    );
    (med_base, med_opt, speedup)
}

#[test]
fn abab_release_svm_smp_uefi_benchmarks() {
    // 1. UEFI /vm/uefi/status JSON streaming vs BTreeMap DOM + format!
    {
        let stack = [
            0xFFFF_F800_0001_0000u64,
            0x2000,
            0x3000,
            0x4000,
            0x5000,
            0x6000,
        ];
        let bugcheck = [0x7E, 0xC000_0005, 0xFFFF_F800_1234];
        let nvme_trace: Vec<String> = (0..16)
            .map(|i| format!("e={} eoi_retrigger(x2) vec={:#x}", 1000 + i, 0x50 + i))
            .collect();
        let hypercalls = [(0x0008u16, 120u64), (0x0052, 999)];
        let view = sample_uefi_status(
            &stack,
            &bugcheck,
            &nvme_trace,
            &hypercalls,
            Some(UefiCowRejectView {
                nsid: 1,
                lba: 2048,
                sectors: 8,
                reason: "budget_exceeded",
            }),
            Some(-15),
        );
        let mut scratch = String::with_capacity(4096);
        run_abab(
            "uefi_status_json_stream_vs_dom",
            400,
            |_i| {
                let s = ref_uefi_status_json(&view);
                fnv1a_64(s.as_bytes())
            },
            |_i| {
                scratch.clear();
                write_uefi_status_json_into(&mut scratch, &view);
                fnv1a_64(scratch.as_bytes())
            },
        );
    }

    // 2. UEFI Guest::end() result JSON streaming vs BTreeMap DOM + format!
    {
        let res_view = UefiResultJsonView {
            ok: true,
            firmware: "vol0:/cranos/OVMF.fd",
            disk: "vol0:/cranos/win11_shared.img",
            mem_mib: 4096,
            elapsed_ms: 14_200,
            exits: 800_000,
            vbe: UefiVbeView {
                enabled: true,
                width: 1920,
                height: 1080,
                bpp: 32,
            },
            bochs_fb_gpa: 0xFD00_0000,
            nvme_bar_gpa: 0xFE80_0000,
            nvme_reads: 4200,
            nvme_writes: 310,
            nvme_read_us: 80_000,
            nvme_write_us: 11_000,
            cow_pages: 400,
            cow_cap_pages: 32_768,
            cow_allocated_bytes: 1_638_400,
            cow_overflows: 0,
            cow_first_reject: None,
            frames_presented: 300,
            fb_blits_skipped: 50,
            halted: true,
            hlt_count: 50_000,
            hlt_immediate_wakes: 20,
            yield_count: 100,
            yield_wait_us: 20_000,
            max_yield_gap_us: 3_500,
            warm_resets: 1,
            last_reset_source: "pci_cf9",
            shutdown_reason: "ACPI S5 shutdown",
            last_error: "",
            last_exit_code: 0x7B,
            last_rip: 0xFFFF_F800_0010,
            xhci_bar_gpa: 0xFE81_0000,
            tablet_active: true,
            tablet_reports: 900,
            xhci_cmds: 40,
            xhci_ep0: 15,
            xhci_port_resets: 1,
            e1000_bar_gpa: 0xFE82_0000,
            e1000_io_bar: 0xC040,
            e1000_link_up: true,
            e1000_tx_frames: 500,
            e1000_rx_frames: 600,
            e1000_dhcp_acks: 1,
            e1000_arp_replies: 2,
            net_lease_active: true,
            net_lease_recoveries: 0,
            debug_tail: "OVMF DXE complete\r\n",
            serial_tail: "Booting Windows 11...\n",
        };
        let mut scratch = String::with_capacity(2048);
        run_abab(
            "uefi_result_json_stream_vs_dom",
            600,
            |_i| {
                let s = ref_uefi_result_json(&res_view);
                fnv1a_64(s.as_bytes())
            },
            |_i| {
                scratch.clear();
                write_uefi_result_json_into(&mut scratch, &res_view);
                fnv1a_64(scratch.as_bytes())
            },
        );
    }

    // 3. SVM /vm/status JSON streaming vs multi-String format!
    {
        let smp = SmpExitStatsSnap {
            intr: 111,
            vintr: 222,
            hlt: 333,
            io: 444,
            msr: 555,
            x2apic_msr: 666,
            npf_lapic: 777,
            npf_pci: 888,
            npf_mmio: 999,
            vmmcall: 1010,
            cpuid: 1111,
            xsetbv: 1212,
            halt_poll_hit: 1313,
            ipi_skipped: 1414,
            halt_wake: 1515,
        };
        let pw = PageWaitsSnap {
            count: 25,
            us: 1200,
            most_us: 180,
        };
        let view = SvmStatusView {
            vendor: "AuthenticAMD",
            is_amd: true,
            svm_supported: true,
            svmdis: false,
            svm_lock: false,
            rev: 1,
            nasid: 32768,
            npt: true,
            lbr_virt: true,
            nrips: true,
            vmcb_clean: true,
            flush_by_asid: true,
            decode_assists: true,
            ready_for_vmrun: true,
            vm_arena_used_bytes: 128 << 20,
            sparse_guest_ram_bytes: 512 << 20,
            probe_runs: 5,
            last_exit_code: 0x81,
            last_guest_rax: 42,
            last_window_w: 1920,
            last_window_h: 1080,
            last_window_presents: 900,
            smp_exits: smp,
            service_exits: ServiceExitsSnap::Smp(smp),
            page_waits: pw,
            vcpu_pool_json: "{\"aps\":6}",
            storage_service_json: "{\"ready\":true}",
            zygote_json: "{\"warm\":1}",
            vm_snapshots_json: "{\"count\":2}",
        };
        let mut scratch = String::with_capacity(2048);
        run_abab(
            "svm_status_json_stream_vs_fmt",
            1500,
            |_i| {
                let s1 = ref_smp_exit_stats(&smp);
                let s2 = ref_smp_exit_stats(&smp);
                let s3 = ref_page_waits(&pw);
                let out = format!(
                    "{{\"vendor\":\"{}\",\"is_amd\":{},\"svm_supported\":{},\"svmdis\":{},\"svm_lock\":{},\"rev\":{},\"nasid\":{},\"npt\":{},\"lbr_virt\":{},\"nrips\":{},\"vmcb_clean\":{},\"flush_by_asid\":{},\"decode_assists\":{},\"ready_for_vmrun\":{},\"vm_arena_used_bytes\":{},\"sparse_guest_ram_bytes\":{},\"probe_runs\":{},\"last_exit_code\":\"{:#x}\",\"last_guest_rax\":{},\"last_window_w\":{},\"last_window_h\":{},\"last_window_presents\":{},\"smp_exits\":{},\"service_exits\":{},\"page_waits\":{},\"vcpu_pool\":{},\"storage_service\":{},\"zygote\":{},\"vm_snapshots\":{}}}\n",
                    view.vendor,
                    view.is_amd,
                    view.svm_supported,
                    view.svmdis,
                    view.svm_lock,
                    view.rev,
                    view.nasid,
                    view.npt,
                    view.lbr_virt,
                    view.nrips,
                    view.vmcb_clean,
                    view.flush_by_asid,
                    view.decode_assists,
                    view.ready_for_vmrun,
                    view.vm_arena_used_bytes,
                    view.sparse_guest_ram_bytes,
                    view.probe_runs,
                    view.last_exit_code,
                    view.last_guest_rax,
                    view.last_window_w,
                    view.last_window_h,
                    view.last_window_presents,
                    s1,
                    s2,
                    s3,
                    view.vcpu_pool_json,
                    view.storage_service_json,
                    view.zygote_json,
                    view.vm_snapshots_json,
                );
                fnv1a_64(out.as_bytes())
            },
            |_i| {
                scratch.clear();
                write_svm_status_json_into(&mut scratch, &view);
                fnv1a_64(scratch.as_bytes())
            },
        );
    }

    // 4. UEFI VM-exit trace ring recycling vs remove(0) + push(format!)
    {
        let mut ring_b: Vec<String> = (0..32u64)
            .map(|i| {
                format!(
                    "WRMSR {:#x}={:#x} rip={:#x}",
                    0x4000_0000u64 + i,
                    i,
                    0xFFFF_F800u64
                )
            })
            .collect();
        let mut ring_o = ring_b.clone();
        run_abab(
            "uefi_trace_ring_recycle_vs_fmt",
            4000,
            |iter| {
                if ring_b.len() >= 32 {
                    ring_b.remove(0);
                }
                ring_b.push(format!(
                    "WRMSR {:#x}={:#x} rip={:#x}",
                    0x4000_0070u32, iter as u64, 0xFFFF_F800_1234u64
                ));
                fnv1a_64(ring_b[31].as_bytes())
            },
            |iter| {
                push_capped_trace_with(&mut ring_o, 32, |line| {
                    write_wrmsr_trace_into(line, 0x4000_0070, iter as u64, 0xFFFF_F800_1234);
                });
                fnv1a_64(ring_o[31].as_bytes())
            },
        );
    }

    // 5. UEFI apply_debug in-place reuse vs fresh alloc/format per snapshot
    {
        let code_bytes = [
            0x48u8, 0x89, 0x5C, 0x24, 0x08, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x0F, 0x01, 0xD9, 0xC3,
            0xCC, 0xCC,
        ];
        let nvme_src: Vec<String> = (0..16)
            .map(|i| format!("e={} eoi_retrigger(x2) vec={:#x}", 500 + i, 0x50 + i))
            .collect();
        let debug_raw =
            b"[uefi] OVMF DXE initialized NVMe 1.4 controller and Bochs VBE GOP 1920x1080x32\r\n";
        let pci_f = NvmePciSummaryFields {
            command: 7,
            bar0: 0xFE80_0000,
            bar0_enabled: true,
            msi_enabled: true,
            msi_masked: false,
            msi_pending: false,
            msi_addr: 0xFEE0_0000,
            msi_data: 0x51,
            intx_disabled: true,
            csts: 1,
            intms: 0,
            irq_asserted: false,
            posts: 42,
        };
        let mut hex_o = String::with_capacity(32);
        let mut pci_o = String::with_capacity(160);
        let mut join_o = String::with_capacity(1024);
        let mut tail_o = String::with_capacity(128);
        let mut vec_o = nvme_src.clone();

        run_abab(
            "uefi_apply_debug_reuse_vs_alloc",
            1000,
            |_i| {
                let mut hex = String::new();
                for &b in &code_bytes {
                    let _ = write!(&mut hex, "{b:02x}");
                }
                let pci = format!(
                    "cmd={:#06x} bar0={:#x}(en={}) msi(en={} mask={} pend={} addr={:#x} data={:#06x}) intx_dis={} csts={:#x} intms={:#x} irq_assert={} posts={}",
                    pci_f.command,
                    pci_f.bar0,
                    u8::from(pci_f.bar0_enabled),
                    u8::from(pci_f.msi_enabled),
                    u8::from(pci_f.msi_masked),
                    u8::from(pci_f.msi_pending),
                    pci_f.msi_addr,
                    pci_f.msi_data,
                    u8::from(pci_f.intx_disabled),
                    pci_f.csts,
                    pci_f.intms,
                    u8::from(pci_f.irq_asserted),
                    pci_f.posts,
                );
                let vec_copy = nvme_src.to_vec();
                let joined = nvme_src.join("\n");
                let tail = String::from_utf8_lossy(debug_raw).into_owned();
                fnv1a_64(hex.as_bytes())
                    ^ fnv1a_64(pci.as_bytes())
                    ^ fnv1a_64(joined.as_bytes())
                    ^ fnv1a_64(tail.as_bytes())
                    ^ (vec_copy.len() as u64)
            },
            |_i| {
                hex_o.clear();
                for &b in &code_bytes {
                    push_hex_byte_lower(&mut hex_o, b);
                }
                pci_o.clear();
                write_nvme_pci_summary_into(&mut pci_o, &pci_f);
                sync_string_vec_in_place(&mut vec_o, &nvme_src);
                join_lines_into(&mut join_o, &nvme_src);
                write_utf8_lossy_tail_into(&mut tail_o, debug_raw, 2048);
                fnv1a_64(hex_o.as_bytes())
                    ^ fnv1a_64(pci_o.as_bytes())
                    ^ fnv1a_64(join_o.as_bytes())
                    ^ fnv1a_64(tail_o.as_bytes())
                    ^ (vec_o.len() as u64)
            },
        );
    }

    // 6. VM-exit serial chunk + balloon HPA stack buffers vs per-exit Vec::new
    {
        let line = b"[gpu-service] venus fence completed ring=0 seq=12345\n";
        run_abab(
            "svm_vmexit_serial_hpa_stack",
            5000,
            |iter| {
                let mut s = Vec::new();
                for &b in line {
                    s.push(b);
                }
                let mut h = Vec::new();
                for k in 0..16u64 {
                    h.push(0x1_0000_0000 + ((iter as u64 + k) << 21));
                }
                fnv1a_64(&s) ^ h[15]
            },
            |iter| {
                let mut s = SerialChunkBuf::new();
                for &b in line {
                    let _ = s.push(b);
                }
                let mut h = InlineHpaBuf::new();
                for k in 0..16u64 {
                    h.push(0x1_0000_0000 + ((iter as u64 + k) << 21));
                }
                fnv1a_64(s.as_slice()) ^ h.as_slice()[15]
            },
        );
    }

    // 7. Wayland ARGB8888Premul BGRA->RGBA SWAR vs scalar byte swap (64 KiB strip)
    {
        let init: Vec<u8> = (0..65_536usize).map(|i| (i * 13 + 7) as u8).collect();
        let mut buf_b = init.clone();
        let mut buf_o = init.clone();
        run_abab(
            "svm_bgra_to_rgba_swar_64k",
            400,
            |iter| {
                buf_b.copy_from_slice(&init);
                for px in buf_b.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                }
                let off = (iter * 64) % (buf_b.len() - 64);
                fnv1a_64(&buf_b[off..off + 64])
            },
            |iter| {
                buf_o.copy_from_slice(&init);
                bgra_to_rgba_in_place(&mut buf_o);
                let off = (iter * 64) % (buf_o.len() - 64);
                fnv1a_64(&buf_o[off..off + 64])
            },
        );
    }
}
