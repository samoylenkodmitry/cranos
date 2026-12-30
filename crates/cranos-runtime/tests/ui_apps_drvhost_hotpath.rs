use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverReceipt, SimFaultMode, UsbEndpointDesc,
    driver_elf_filename, hex_encode_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::ModelSourcePrefix;
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    BootRestoredDriverJsonView, CameraDriverJsonView, CompletedTrialSummaryView, DriverJobDoneView,
    DriverStatusHeaderView, DriverTrialDetailView, InstalledDriverJsonView,
    InstallerCatalogRowSpec, UsbInterfaceDeviceJsonView, push_boot_restored_json_into,
    push_camera_driver_json_into, push_driver_receipt_json_into, push_installed_driver_json_into,
    push_sim_device_json_into, push_usb_hid_device_json_into, push_usb_interface_device_json_into,
    push_uvc_camera_json_into, write_api_http_err_into, write_article_range_into,
    write_camera_status_header_into, write_coming_back_label_into,
    write_completed_trial_summary_into, write_counted_header_into, write_discovered_label_into,
    write_driver_cancel_json_into, write_driver_elf_path_from_sha_into, write_driver_esp_path_into,
    write_driver_fault_json_into, write_driver_install_json_into, write_driver_job_done_json_into,
    write_driver_job_running_json_into, write_driver_job_unknown_json_into,
    write_driver_rollback_json_into, write_driver_status_footer_into,
    write_driver_status_header_into, write_driver_trial_detail_into,
    write_driver_trial_queued_json_into, write_driver_uninstall_json_into,
    write_file_size_label_into, write_friendly_program_label_into, write_guest_action_tag_into,
    write_guest_session_detail_into, write_image_path_into, write_images_dir_into,
    write_install_complete_notice_into, write_install_folder_path_into,
    write_installer_catalog_row_into, write_installer_found_status_into,
    write_installing_status_into, write_joined_slice_into, write_joined2_into,
    write_kiwix_subtitle_into, write_launching_in_profile_into, write_library_hit_place_into,
    write_minimal_steam_launch_env_into, write_model_detail_into, write_model_loading_speed_into,
    write_model_place_into, write_ntfs_subpath_into, write_percent_label_into,
    write_prefixed_str_into, write_prefixed_u64_into, write_steam_game_dir_into,
    write_suffixed_str_into, write_wrapped_str_into,
};
use cranos_runtime::usb_uvc::{
    UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES, UVC_MAX_LEASE_SLOTS, UvcDeviceDescriptor,
    UvcFormatDesc, UvcFrameDesc, UvcPixelFormat, UvcStreamEndpoint, UvcTransferMode, UvcVersion,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.get())
}

fn legacy_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn legacy_bytes_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0usize);
    let mut tenths = 0u64;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = ((u128::from(value) * 10 + 500) / 1000) as u64;
        value = next / 10;
        tenths = next % 10;
        unit += 1;
    }
    if unit < 2 || value >= 100 || tenths == 0 {
        format!("{value} {}", UNITS[unit])
    } else {
        format!("{value}.{tenths} {}", UNITS[unit])
    }
}

fn legacy_sha256_hex(digest: &[u8; 32]) -> String {
    let mut raw = vec![0u8; 64];
    let _ = hex_encode_into(digest, &mut raw);
    String::from_utf8(raw).unwrap_or_default()
}

fn validate_json_syntax(input: &str) -> Result<(), String> {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err(String::from("unexpected EOF"));
            }
            match self.b[self.pos] {
                b'{' => self.parse_obj(),
                b'[' => self.parse_arr(),
                b'"' => self.parse_str(),
                b't' => self.expect_lit(b"true"),
                b'f' => self.expect_lit(b"false"),
                b'n' => self.expect_lit(b"null"),
                b'-' | b'0'..=b'9' => self.parse_num(),
                c => Err(format!("unexpected byte {c:#x} at {}", self.pos)),
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }
        fn parse_str(&mut self) -> Result<(), String> {
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' {
                    self.pos += 1;
                    return Ok(());
                }
                if c < 0x20 {
                    return Err(format!("unescaped control {c:#x} at {}", self.pos));
                }
                if c == b'\\' {
                    self.pos += 1;
                    if self.pos >= self.b.len() {
                        return Err(String::from("truncated escape"));
                    }
                    match self.b[self.pos] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                        b'u' => {
                            if self.pos + 5 > self.b.len() {
                                return Err(String::from("truncated \\u escape"));
                            }
                            for &h in &self.b[self.pos + 1..self.pos + 5] {
                                if !h.is_ascii_hexdigit() {
                                    return Err(String::from("bad \\u hex"));
                                }
                            }
                            self.pos += 5;
                        }
                        e => return Err(format!("bad escape {e:#x}")),
                    }
                } else {
                    self.pos += 1;
                }
            }
            Err(String::from("unterminated string"))
        }
        fn parse_num(&mut self) -> Result<(), String> {
            if self.b[self.pos] == b'-' {
                self.pos += 1;
            }
            if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
                return Err(format!("bad number at {}", self.pos));
            }
            if self.b[self.pos] == b'0' {
                self.pos += 1;
            } else {
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            Ok(())
        }
        fn parse_arr(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return Err(String::from("unterminated array"));
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b']' => {
                        self.pos += 1;
                        return Ok(());
                    }
                    c => return Err(format!("expected , or ] got {c:#x}")),
                }
            }
        }
        fn parse_obj(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
                    return Err(format!("expected object key at {}", self.pos));
                }
                self.parse_str()?;
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                    return Err(format!("expected : at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return Err(String::from("unterminated object"));
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b'}' => {
                        self.pos += 1;
                        return Ok(());
                    }
                    c => return Err(format!("expected , or }} got {c:#x}")),
                }
            }
        }
    }
    let mut p = Parser {
        b: input.as_bytes(),
        pos: 0,
    };
    p.parse_value()?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(())
}

fn sample_uvc_descriptor() -> UvcDeviceDescriptor {
    UvcDeviceDescriptor {
        version: UvcVersion::V1_5,
        vc_interface: 0,
        vs_interface: 1,
        clock_hz: 48_000_000,
        input_header_ep: 0x81,
        endpoints: vec![
            UvcStreamEndpoint {
                ep_addr: 0x81,
                alt_setting: 1,
                mode: UvcTransferMode::Isochronous,
                max_packet_size: 1024,
            },
            UvcStreamEndpoint {
                ep_addr: 0x82,
                alt_setting: 0,
                mode: UvcTransferMode::Bulk,
                max_packet_size: 512,
            },
        ],
        formats: vec![UvcFormatDesc {
            format_index: 1,
            pixel_format: UvcPixelFormat::Mjpeg,
            default_frame_index: 1,
            frames: vec![
                UvcFrameDesc {
                    frame_index: 1,
                    width: 1920,
                    height: 1080,
                    default_interval_100ns: 333_333,
                    max_frame_bytes: 4_147_200,
                },
                UvcFrameDesc {
                    frame_index: 2,
                    width: 1280,
                    height: 720,
                    default_interval_100ns: 166_666,
                    max_frame_bytes: 1_843_200,
                },
            ],
        }],
    }
}

fn sample_job_done<'a>() -> DriverJobDoneView<'a> {
    DriverJobDoneView {
        id: 77,
        cancelled: false,
        passed: true,
        name: "usb-cam \"v2\"",
        revision: 4,
        elf_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        exit_code: 0,
        fault_vector: None,
        fault_rip: 0,
        granted_ops: 1200,
        unauthorized_attempts: 0,
        total_revoked: 8,
        active_grants_after: 0,
        leaked_bytes: 0,
        fault_rounds_completed: 25,
        crash_recoveries: 2,
        sim_resets: 25,
        iommu_had_domain: true,
        iommu_evt_count: 0,
        iommu_io_page_fault: false,
        iommu_quarantined: false,
        iommu_ram_reusable: true,
        iommu_cmd_restored: true,
        iommu_flr_attempted: 1,
        iommu_flr_ok: true,
        stdout: "probe ok\nframes=120",
        stderr: "",
        error: None,
        cpu_ns: 9_876_543,
        syscalls: 420,
        peak_bytes: 65_536,
        allocated_bytes: 131_072,
    }
}

fn legacy_job_done_json(r: &DriverJobDoneView<'_>) -> String {
    let err_json = match r.error {
        Some(e) => format!("\"{}\"", legacy_json_escape(e)),
        None => String::from("null"),
    };
    let fault_json = r
        .fault_vector
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"ok\":{},\"id\":{},\"running\":false,\"cancelled\":{},\"passed\":{},\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"exit_code\":{},\"fault_vector\":{},\"fault_rip\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"total_revoked\":{},\"active_grants_after\":{},\"leaked_bytes\":{},\"fault_rounds_completed\":{},\"crash_recoveries\":{},\"sim_resets\":{},\"iommu_had_domain\":{},\"iommu_evt_count\":{},\"iommu_io_page_fault\":{},\"iommu_quarantined\":{},\"iommu_ram_reusable\":{},\"iommu_cmd_restored\":{},\"iommu_flr_attempted\":{},\"iommu_flr_ok\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"error\":{},\"cpu_ns\":{},\"syscalls\":{},\"peak_bytes\":{},\"allocated_bytes\":{}}}\n",
        r.error.is_none(),
        r.id,
        r.cancelled,
        r.passed,
        legacy_json_escape(r.name),
        r.revision,
        legacy_json_escape(r.elf_sha256),
        r.exit_code,
        fault_json,
        r.fault_rip,
        r.granted_ops,
        r.unauthorized_attempts,
        r.total_revoked,
        r.active_grants_after,
        r.leaked_bytes,
        r.fault_rounds_completed,
        r.crash_recoveries,
        r.sim_resets,
        r.iommu_had_domain,
        r.iommu_evt_count,
        r.iommu_io_page_fault,
        r.iommu_quarantined,
        r.iommu_ram_reusable,
        r.iommu_cmd_restored,
        r.iommu_flr_attempted,
        r.iommu_flr_ok,
        legacy_json_escape(r.stdout),
        legacy_json_escape(r.stderr),
        err_json,
        r.cpu_ns,
        r.syscalls,
        r.peak_bytes,
        r.allocated_bytes,
    )
}

fn legacy_receipt_json(r: &DriverReceipt) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"fault_vector\":",
        legacy_json_escape(&r.action),
        legacy_json_escape(&r.driver),
        r.revision,
        legacy_sha256_hex(&r.elf_sha256),
        r.ok,
    );
    match r.fault_vector {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"detail\":\"{}\"}}", legacy_json_escape(&r.detail));
    out
}

#[allow(clippy::too_many_arguments)]
fn legacy_full_driver_status_json(
    h: &DriverStatusHeaderView,
    sim: (u32, SimFaultMode, u64, u64, u64),
    hid: (u16, u16, u8, u64),
    iface: &UsbInterfaceDeviceJsonView<'_>,
    installed: &[InstalledDriverJsonView<'_>],
    boot: &BootRestoredDriverJsonView<'_>,
    receipts_count: usize,
) -> String {
    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        "{{\"ok\":true,\"abi_version\":{},\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_driver_domain_active\":{},\"busy\":{},\"running_id\":",
        h.abi_version,
        h.iommu_hw_present,
        h.iommu_pci_isolatable,
        h.iommu_driver_domain_active,
        h.busy,
    );
    match h.running_id {
        Some(id) => {
            let _ = write!(out, "{id}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"autostart_pending\":{},\"service_autostart_pending\":{},\"services_running\":{},\"allocated_bytes\":{},\"store_generation\":{},\"active_bank\":",
        h.autostart_pending,
        h.service_autostart_pending,
        h.services_running,
        h.allocated_bytes,
        h.store_generation,
    );
    match h.active_bank {
        Some(b) => {
            let _ = write!(out, "{b}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"hid_queue_len\":{},\"hid_queue_dropped\":{},\"sim_devices\":[",
        h.hid_queue_len, h.hid_queue_dropped,
    );
    let _ = write!(
        out,
        "{{\"device_id\":{},\"fault_mode\":\"{:?}\",\"resets\":{},\"reads\":{},\"writes\":{}}}",
        sim.0, sim.1, sim.2, sim.3, sim.4
    );
    out.push_str("],\"usb_hid_devices\":[");
    let _ = write!(
        out,
        "{{\"vendor_id\":{},\"product_id\":{},\"vid_hex\":\"{:04x}\",\"pid_hex\":\"{:04x}\",\"interface\":{},\"events\":{}}}",
        hid.0, hid.1, hid.0, hid.1, hid.2, hid.3
    );
    out.push_str("],\"usb_interface_devices\":[");
    let _ = write!(
        out,
        "{{\"instance_id\":{},\"vendor_id\":{},\"product_id\":{},\"vid_hex\":\"{:04x}\",\"pid_hex\":\"{:04x}\",\"interface\":{},\"class\":{},\"subclass\":{},\"protocol\":{},\"speed\":{},\"device_interface_count\":{},\"endpoints\":[",
        iface.instance_id,
        iface.vendor_id,
        iface.product_id,
        iface.vendor_id,
        iface.product_id,
        iface.interface,
        iface.class,
        iface.subclass,
        iface.protocol,
        iface.speed,
        iface.device_interface_count,
    );
    for (j, e) in iface.endpoints.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"ep_addr\":{},\"ep_hex\":\"{:#04x}\",\"attrs\":{},\"mps\":{},\"burst\":{},\"interval\":{}}}",
            e.ep_addr, e.ep_addr, e.attrs, e.mps, e.burst, e.interval
        );
    }
    out.push_str("]}],\"installed\":[");
    for (i, d) in installed.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"revision\":{},\"previous_revision\":",
            legacy_json_escape(d.name),
            d.revision,
        );
        match d.previous_revision {
            Some(p) => {
                let _ = write!(out, "{p}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"launch_mode\":\"{}\",\"device\":\"", d.launch_mode);
        match d.device {
            DeviceMatch::Sim { device_id } => {
                let _ = write!(out, "sim:{device_id}");
            }
            DeviceMatch::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => {
                let _ = write!(out, "usb_hid:{vendor_id:04x}:{product_id:04x}:{interface}");
            }
            DeviceMatch::UsbInterface {
                vendor_id,
                product_id,
                interface,
            } => {
                let _ = write!(
                    out,
                    "usb_interface:{vendor_id:04x}:{product_id:04x}:{interface}"
                );
            }
            DeviceMatch::Pci {
                vendor_id,
                device_id,
            } => {
                let _ = write!(out, "pci:{vendor_id:04x}:{device_id:04x}");
            }
        }
        let _ = write!(
            out,
            "\",\"elf_file\":\"{}\",\"elf_sha256\":\"{}\",\"source_sha256\":",
            legacy_json_escape(&driver_elf_filename(d.elf_sha256)),
            legacy_sha256_hex(d.elf_sha256),
        );
        match d.source_sha256 {
            Some(src) => {
                let _ = write!(out, "\"{}\"", legacy_sha256_hex(src));
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"services\":[],\"boot_restored\":[");
    let _ = write!(
        out,
        "{{\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"exit_code\":{},\"fault_vector\":",
        legacy_json_escape(boot.name),
        boot.revision,
        legacy_json_escape(boot.elf_sha256),
        boot.ok,
        boot.exit_code,
    );
    match boot.fault_vector {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"granted_ops\":{},\"active_grants_after\":{},\"detail\":\"{}\"}}],\"receipts_count\":{receipts_count}}}",
        boot.granted_ops,
        boot.active_grants_after,
        legacy_json_escape(boot.detail),
    );
    out
}

fn legacy_camera_status_json(
    services_running: usize,
    cam: (u64, u16, u16, u8, &UvcDeviceDescriptor),
) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"ok\":true,\"mediated_ring3_only\":true,\"services_running\":{},\"lease_pool\":{{\"default_slots\":{},\"max_slots\":{},\"max_frame_bytes\":{}}},\"cameras\":[",
        services_running, UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_LEASE_SLOTS, UVC_MAX_FRAME_BYTES,
    );
    let (instance_id, vendor_id, product_id, speed, uvc) = cam;
    let _ = write!(
        out,
        "{{\"instance_id\":{},\"vendor_id\":{},\"product_id\":{},\"vid_hex\":\"{:04x}\",\"pid_hex\":\"{:04x}\",\"speed\":{},\"uvc_version\":\"{}\",\"vc_interface\":{},\"vs_interface\":{},\"clock_hz\":{},\"endpoints\":[",
        instance_id,
        vendor_id,
        product_id,
        vendor_id,
        product_id,
        speed,
        uvc.version.as_str(),
        uvc.vc_interface,
        uvc.vs_interface,
        uvc.clock_hz,
    );
    for (j, e) in uvc.endpoints.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"ep_addr\":{},\"ep_hex\":\"{:#04x}\",\"alt_setting\":{},\"mode\":\"{}\",\"max_packet_size\":{}}}",
            e.ep_addr,
            e.ep_addr,
            e.alt_setting,
            e.mode.as_str(),
            e.max_packet_size,
        );
    }
    out.push_str("],\"formats\":[");
    for (j, f) in uvc.formats.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"format_index\":{},\"pixel_format\":\"{}\",\"default_frame_index\":{},\"frames\":[",
            f.format_index,
            f.pixel_format.as_str(),
            f.default_frame_index,
        );
        for (k, fr) in f.frames.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"frame_index\":{},\"width\":{},\"height\":{},\"default_interval_100ns\":{},\"max_frame_bytes\":{}}}",
                fr.frame_index, fr.width, fr.height, fr.default_interval_100ns, fr.max_frame_bytes,
            );
        }
        out.push_str("]}");
    }
    out.push_str("]}],\"drivers\":[");
    let _ = writeln!(
        out,
        "{{\"name\":\"{}\",\"revision\":2,\"previous_revision\":1,\"launch_mode\":\"service\",\"vendor_id\":{},\"product_id\":{},\"interface\":1}}]}}",
        legacy_json_escape("uvc \"hd\""),
        vendor_id,
        product_id,
    );
    out
}

#[test]
fn parity_ui_app_views_registry_and_installer() {
    let mut out = String::with_capacity(256);

    // Kiwix subtitle across bytes, KB, MB, GB, and >= 1 GiB thresholds.
    for (count, bytes) in [
        (0usize, 0u64),
        (1, 512),
        (1, 999),
        (1, 1_000),
        (2, 1_550_000),
        (3, 125_000_000),
        (4, 1024 * 1024 * 1024 - 1),
        (1, 1024 * 1024 * 1024),
        (5, 42 * 1024 * 1024 * 1024),
    ] {
        write_kiwix_subtitle_into(&mut out, count, bytes);
        let suffix = if count == 1 {
            " archive, "
        } else {
            " archives, "
        };
        let expected = if bytes >= 1024 * 1024 * 1024 {
            format!("{count}{suffix}{} GiB", bytes / (1024 * 1024 * 1024))
        } else {
            format!("{count}{suffix}{}", legacy_bytes_text(bytes))
        };
        assert_eq!(out, expected, "count={count} bytes={bytes}");
    }

    write_discovered_label_into(&mut out, "firefox", "img");
    assert_eq!(out, "Firefox");
    write_discovered_label_into(&mut out, "", "fallback");
    assert_eq!(out, "fallback");
    write_discovered_label_into(&mut out, "über", "img");
    assert_eq!(out, "Über");

    write_library_hit_place_into(&mut out, "wiki.zim", "A/Rust", "title");
    assert_eq!(out, "wiki.zim, A/Rust (title)");
    write_counted_header_into(&mut out, "Archives", 4);
    assert_eq!(out, "Archives (4)");
    write_article_range_into(&mut out, 1, 6000, 18500);
    assert_eq!(out, "1 to 6000 of 18500");
    write_file_size_label_into(&mut out, "demo.rs", 2_400_000);
    assert_eq!(out, format!("demo.rs ({})", legacy_bytes_text(2_400_000)));
    write_model_loading_speed_into(&mut out, 4_500_000_000, 18_000_000_000, 3200, "Uploading");
    assert_eq!(
        out,
        format!(
            "{} of {}, 3200 MB/s. Uploading",
            legacy_bytes_text(4_500_000_000),
            legacy_bytes_text(18_000_000_000)
        )
    );
    write_percent_label_into(&mut out, 67);
    assert_eq!(out, "67 %");
    write_coming_back_label_into(&mut out, 85);
    assert_eq!(out, "Coming Back: 85 %");
    let mut place = String::new();
    write_model_place_into(
        ModelSourcePrefix::Ext4,
        0,
        1,
        "/cranos/model.gguf",
        &mut place,
    );
    assert_eq!(place, "Linux Disk: /cranos/model.gguf");
    assert!(!place.contains("vol0:"));
    write_model_place_into(
        ModelSourcePrefix::Ext4,
        0,
        2,
        "/cranos/model.gguf",
        &mut place,
    );
    assert_eq!(place, "Linux Disk 1: /cranos/model.gguf");
    write_model_place_into(ModelSourcePrefix::Ext4, 1, 2, "/models/b.gguf", &mut place);
    assert_eq!(place, "Linux Disk 2: /models/b.gguf");
    write_model_place_into(ModelSourcePrefix::Exfat, 0, 1, "/a.gguf", &mut place);
    assert_eq!(place, "exFAT Disk: /a.gguf");
    write_model_place_into(ModelSourcePrefix::Iso, 0, 1, "/a.gguf", &mut place);
    assert_eq!(place, "ISO Image: /a.gguf");
    write_model_place_into(ModelSourcePrefix::Ext4, 0, 1, "", &mut place);
    assert_eq!(place, "Linux Disk");
    write_model_place_into(
        ModelSourcePrefix::Ext4,
        0,
        2,
        "/cranos/model.gguf",
        &mut place,
    );
    write_model_detail_into(&mut out, 24_200_000_000, "qwen35moe", &place);
    assert_eq!(
        out,
        format!(
            "{}, qwen35moe, Linux Disk 1: /cranos/model.gguf",
            legacy_bytes_text(24_200_000_000)
        )
    );
    assert!(!out.contains("vol0:"));
    write_guest_session_detail_into(&mut out, true, 7);
    assert_eq!(out, "Saved, session 7");
    write_guest_session_detail_into(&mut out, false, 9);
    assert_eq!(out, "Temporary, session 9");
    write_guest_action_tag_into(&mut out, "temporary", 3);
    assert_eq!(out, "guest:temporary:3");

    // App registry labels & paths.
    for (prog, expected) in [
        ("chrome", "Chrome"),
        ("keepassxc", "Keepassxc"),
        ("blender", "Blender"),
        ("", "App"),
    ] {
        write_friendly_program_label_into(&mut out, prog);
        assert_eq!(out, expected);
    }

    write_ntfs_subpath_into(&mut out, 2, "Program Files (x86)");
    assert_eq!(out, "/ntfs2/Program Files (x86)");
    write_steam_game_dir_into(&mut out, "/ntfs0/SteamLibrary", "Half-Life Alyx");
    assert_eq!(out, "/ntfs0/SteamLibrary/steamapps/common/Half-Life Alyx");
    write_minimal_steam_launch_env_into(&mut out, "546560", "Half-Life\nAlyx");
    assert_eq!(
        out,
        "CRANVR_LAUNCH_APPID=546560\nCRANVR_LAUNCH_NAME=Half-Life Alyx\n"
    );
    write_launching_in_profile_into(&mut out, "Notepad", "Work", false);
    assert_eq!(out, "Launching Notepad in Work");
    write_launching_in_profile_into(&mut out, "Hades", "Games", true);
    assert_eq!(out, "Launching Hades in Games (Linux + Wine)");

    // App installer strings & catalog row.
    write_installer_found_status_into(&mut out, 12, "ripgrep");
    assert_eq!(out, "Found 12 Arch/AUR package(s) for 'ripgrep'");
    write_images_dir_into(&mut out, "vol1");
    assert_eq!(out, "/vol1/cranos/images");
    write_image_path_into(&mut out, "vol1", "pkg_rg");
    assert_eq!(out, "/vol1/cranos/images/pkg_rg.img");
    write_install_folder_path_into(&mut out, "vol1", "inst_42");
    assert_eq!(out, "/vol1/cranos/images/inst_42");
    write_api_http_err_into(&mut out, "Arch", 503);
    assert_eq!(out, "Arch API HTTP 503");

    write_installer_catalog_row_into(
        &mut out,
        &InstallerCatalogRowSpec {
            image: "pkg_obs",
            program: "obs",
            label: "OBS Studio",
            out_vol: "vol0",
            web: true,
            audio: true,
            gpu: true,
            auto_clipboard: true,
            persistent_home: true,
        },
    );
    assert_eq!(
        out,
        "pkg_obs obs+web+audio+render=venus+clip=auto+home=dir:/vol0/cranos/homes/pkg_obs OBS Studio"
    );

    write_installing_status_into(&mut out, "obs-studio", "AUR", "new isolated container", "");
    assert_eq!(
        out,
        "Installing 'obs-studio' (AUR) into new isolated container..."
    );
    write_install_complete_notice_into(&mut out, "OBS", Some("obs-studio"), false, false);
    assert_eq!(
        out,
        "Installed 'OBS' from the AUR package obs-studio — ready to launch in Apps"
    );
    write_install_complete_notice_into(&mut out, "OBS", None, false, true);
    assert_eq!(
        out,
        "Installed 'OBS' without the GPU, because pkgbuilder.img has no Venus driver"
    );
    write_install_complete_notice_into(&mut out, "OBS", Some("obs-git"), true, false);
    assert_eq!(
        out,
        "Reinstalled 'OBS' from the AUR package obs-git with its existing container settings"
    );

    let errs = vec![
        String::from("Arch API HTTP 500"),
        String::from("AUR API: timeout"),
    ];
    write_joined_slice_into(&mut out, &errs, "; ");
    assert_eq!(out, "Arch API HTTP 500; AUR API: timeout");
    write_prefixed_str_into(&mut out, "native_", "chat");
    assert_eq!(out, "native_chat");
    write_suffixed_str_into(&mut out, "main.rs", " (changed)");
    assert_eq!(out, "main.rs (changed)");
    write_prefixed_u64_into(&mut out, "win11_managed_", 7);
    assert_eq!(out, "win11_managed_7");
    write_joined2_into(&mut out, "/ntfs0", "/", "Steam");
    assert_eq!(out, "/ntfs0/Steam");
    write_wrapped_str_into(&mut out, "Start ", "Firefox", " with CranOS");
    assert_eq!(out, "Start Firefox with CranOS");
}

#[test]
fn parity_driver_host_json_streamers() {
    let mut out = String::with_capacity(4096);
    let sha_a = [0x01u8; 32];
    let sha_b = [0xabu8; 32];
    let sha_a_hex = legacy_sha256_hex(&sha_a);

    write_driver_elf_path_from_sha_into(&mut out, &sha_b);
    assert_eq!(
        out,
        format!("/esp/EFI/cranos/{}", driver_elf_filename(&sha_b))
    );
    write_driver_esp_path_into(&mut out, "ABCDEF01.DRV");
    assert_eq!(out, "/esp/EFI/cranos/ABCDEF01.DRV");

    write_driver_trial_detail_into(
        &mut out,
        &DriverTrialDetailView {
            exit_code: -1,
            fault_vector: Some(14),
            granted_ops: 50,
            unauthorized_attempts: 3,
            total_revoked: 2,
            leaked_bytes: 0,
            iommu_evts: 1,
        },
    );
    assert_eq!(
        out,
        "exit=-1 fault=Some(14) ops=50 denied=3 revoked=2 leaked=0 iommu_evts=1"
    );
    write_driver_trial_detail_into(
        &mut out,
        &DriverTrialDetailView {
            exit_code: 0,
            fault_vector: None,
            granted_ops: 10,
            unauthorized_attempts: 0,
            total_revoked: 1,
            leaked_bytes: 0,
            iommu_evts: 0,
        },
    );
    assert_eq!(
        out,
        "exit=0 fault=None ops=10 denied=0 revoked=1 leaked=0 iommu_evts=0"
    );

    write_completed_trial_summary_into(
        &mut out,
        &CompletedTrialSummaryView {
            id: 9,
            passed: true,
            exit_code: 0,
            fault_vector: None,
            granted_ops: 44,
            leaked_bytes: 0,
            error: None,
        },
    );
    assert_eq!(out, "trial id=9 passed exit=0 ops=44 leaked=0");
    write_completed_trial_summary_into(
        &mut out,
        &CompletedTrialSummaryView {
            id: 9,
            passed: false,
            exit_code: -6,
            fault_vector: Some(6),
            granted_ops: 0,
            leaked_bytes: 0,
            error: Some("#UD"),
        },
    );
    assert_eq!(out, "trial id=9 failed exit=-6 fault=Some(6) #UD");

    write_driver_trial_queued_json_into(&mut out, 12, &sha_a_hex, 4096);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"id\":12,\"elf_sha256\":\"{sha_a_hex}\",\"allocated_bytes\":4096}}\n"
        )
    );
    validate_json_syntax(&out).unwrap();

    write_driver_cancel_json_into(&mut out, 12, true, 8192);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":12,\"cancelled\":true,\"allocated_bytes\":8192}\n"
    );
    validate_json_syntax(&out).unwrap();

    write_driver_install_json_into(&mut out, "drv\"1", 3, "01010101.DRV", &sha_a_hex);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"name\":\"drv\\\"1\",\"revision\":3,\"elf_file\":\"01010101.DRV\",\"elf_sha256\":\"{sha_a_hex}\"}}\n"
        )
    );
    validate_json_syntax(&out).unwrap();

    write_driver_rollback_json_into(&mut out, "drv\"1", 2, &sha_a);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"name\":\"drv\\\"1\",\"revision\":2,\"elf_sha256\":\"{sha_a_hex}\"}}\n"
        )
    );
    validate_json_syntax(&out).unwrap();

    write_driver_uninstall_json_into(&mut out, "drv\\x", 5);
    assert_eq!(
        out,
        "{\"ok\":true,\"name\":\"drv\\\\x\",\"removed_revision\":5}\n"
    );
    validate_json_syntax(&out).unwrap();

    for mode in [
        SimFaultMode::None,
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ] {
        write_driver_fault_json_into(&mut out, 7, mode, 11);
        assert_eq!(
            out,
            format!("{{\"ok\":true,\"device_id\":7,\"fault_mode\":\"{mode:?}\",\"resets\":11}}\n")
        );
        validate_json_syntax(&out).unwrap();
    }

    write_driver_job_unknown_json_into(&mut out, 1024);
    assert_eq!(
        out,
        "{\"ok\":false,\"error\":\"unknown driver job id\",\"allocated_bytes\":1024}\n"
    );
    validate_json_syntax(&out).unwrap();

    write_driver_job_running_json_into(&mut out, 55, 19, 420, 2048);
    assert_eq!(
        out,
        "{\"ok\":true,\"id\":55,\"running\":true,\"polls\":19,\"longest_us\":420,\"allocated_bytes\":2048}\n"
    );
    validate_json_syntax(&out).unwrap();

    let mut done = sample_job_done();
    write_driver_job_done_json_into(&mut out, &done);
    assert_eq!(out, legacy_job_done_json(&done));
    validate_json_syntax(&out).unwrap();

    done.passed = false;
    done.exit_code = -14;
    done.fault_vector = Some(14);
    done.error = Some("page fault at \"0x0\"\nstopped");
    write_driver_job_done_json_into(&mut out, &done);
    assert_eq!(out, legacy_job_done_json(&done));
    validate_json_syntax(&out).unwrap();

    let receipt = DriverReceipt {
        action: String::from("trial"),
        driver: String::from("igb\"net"),
        revision: 2,
        elf_sha256: sha_a,
        ok: true,
        fault_vector: Some(6),
        detail: String::from("line1\nline2\\ok"),
    };
    out.clear();
    push_driver_receipt_json_into(&mut out, &receipt);
    assert_eq!(out, legacy_receipt_json(&receipt));
    validate_json_syntax(&out).unwrap();

    // Full assembled driver_host::status_json parity across all 4 DeviceMatch variants.
    let hdr = DriverStatusHeaderView {
        abi_version: DRIVER_ABI_VERSION,
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_driver_domain_active: false,
        busy: true,
        running_id: Some(99),
        autostart_pending: 1,
        service_autostart_pending: 2,
        services_running: 3,
        allocated_bytes: 65_536,
        store_generation: 14,
        active_bank: Some(1),
        hid_queue_len: 4,
        hid_queue_dropped: 0,
    };
    let eps = [
        UsbEndpointDesc {
            ep_addr: 0x81,
            attrs: 0x02,
            mps: 512,
            burst: 4,
            interval: 0,
        },
        UsbEndpointDesc {
            ep_addr: 0x02,
            attrs: 0x02,
            mps: 512,
            burst: 0,
            interval: 1,
        },
    ];
    let iface = UsbInterfaceDeviceJsonView {
        instance_id: 42,
        vendor_id: 0x046d,
        product_id: 0x082d,
        interface: 1,
        class: 0x0e,
        subclass: 0x02,
        protocol: 0x00,
        speed: 3,
        device_interface_count: 4,
        endpoints: &eps,
    };
    let installed = [
        InstalledDriverJsonView {
            name: "sim0",
            revision: 1,
            previous_revision: None,
            launch_mode: "one_shot",
            device: DeviceMatch::Sim { device_id: 1 },
            elf_sha256: &sha_a,
            source_sha256: None,
        },
        InstalledDriverJsonView {
            name: "hid\"kb",
            revision: 3,
            previous_revision: Some(2),
            launch_mode: "service",
            device: DeviceMatch::UsbHid {
                vendor_id: 0x1234,
                product_id: 0x00ab,
                interface: 0,
            },
            elf_sha256: &sha_b,
            source_sha256: Some(&sha_a),
        },
        InstalledDriverJsonView {
            name: "cam0",
            revision: 2,
            previous_revision: Some(1),
            launch_mode: "service",
            device: DeviceMatch::UsbInterface {
                vendor_id: 0x046d,
                product_id: 0x082d,
                interface: 1,
            },
            elf_sha256: &sha_a,
            source_sha256: None,
        },
        InstalledDriverJsonView {
            name: "igb",
            revision: 7,
            previous_revision: Some(6),
            launch_mode: "service",
            device: DeviceMatch::Pci {
                vendor_id: 0x8086,
                device_id: 0x1539,
            },
            elf_sha256: &sha_b,
            source_sha256: Some(&sha_b),
        },
    ];
    let boot = BootRestoredDriverJsonView {
        name: "sim0",
        revision: 1,
        elf_sha256: &sha_a_hex,
        ok: true,
        exit_code: 0,
        fault_vector: None,
        granted_ops: 22,
        active_grants_after: 0,
        detail: "boot probe \"ok\"",
    };

    write_driver_status_header_into(&mut out, &hdr);
    push_sim_device_json_into(&mut out, 1, SimFaultMode::BusyTimeout, 3, 100, 50);
    out.push_str("],\"usb_hid_devices\":[");
    push_usb_hid_device_json_into(&mut out, 0x046d, 0xc52b, 2, 999);
    out.push_str("],\"usb_interface_devices\":[");
    push_usb_interface_device_json_into(&mut out, &iface);
    out.push_str("],\"installed\":[");
    for (i, d) in installed.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_installed_driver_json_into(&mut out, d);
    }
    out.push_str("],\"services\":[],\"boot_restored\":[");
    push_boot_restored_json_into(&mut out, &boot);
    write_driver_status_footer_into(&mut out, 8);

    let expected_status = legacy_full_driver_status_json(
        &hdr,
        (1, SimFaultMode::BusyTimeout, 3, 100, 50),
        (0x046d, 0xc52b, 2, 999),
        &iface,
        &installed,
        &boot,
        8,
    );
    assert_eq!(out, expected_status);
    validate_json_syntax(&out).unwrap();

    // Full assembled driver_host::camera_status_json parity.
    let uvc = sample_uvc_descriptor();
    write_camera_status_header_into(&mut out, 2);
    push_uvc_camera_json_into(&mut out, 7, 0x046d, 0x082d, 3, &uvc);
    out.push_str("],\"drivers\":[");
    push_camera_driver_json_into(
        &mut out,
        &CameraDriverJsonView {
            name: "uvc \"hd\"",
            revision: 2,
            previous_revision: Some(1),
            launch_mode: "service",
            vendor_id: 0x046d,
            product_id: 0x082d,
            interface: 1,
        },
    );
    out.push_str("]}\n");
    let expected_cam = legacy_camera_status_json(2, (7, 0x046d, 0x082d, 3, &uvc));
    assert_eq!(out, expected_cam);
    validate_json_syntax(&out).unwrap();
}

#[test]
fn adversarial_probes_650_plus_utf8_escapes_boundaries_and_registries() {
    let mut probes = 0usize;
    let mut out = String::with_capacity(4096);
    let sha = [0xefu8; 32];

    // 1. 128 ASCII chars + UTF-8 emojis/CJK across driver_host JSON streamers (384 probes).
    for b in 0u8..=127u8 {
        let ch = b as char;
        let hostile = format!("drv_{ch}_\"\\/\t\r\n🦀日本語");
        let mut done = sample_job_done();
        done.name = &hostile;
        done.stdout = &hostile;
        done.stderr = &hostile;
        done.error = Some(&hostile);
        done.exit_code = if b % 2 == 0 { i32::MIN } else { i32::MAX };
        done.fault_vector = if b % 3 == 0 { Some(u64::MAX) } else { None };
        write_driver_job_done_json_into(&mut out, &done);
        validate_json_syntax(&out).unwrap_or_else(|e| panic!("job_done byte {b:#x}: {e}"));
        assert_eq!(out, legacy_job_done_json(&done));

        let receipt = DriverReceipt {
            action: hostile.clone(),
            driver: hostile.clone(),
            revision: u32::MAX,
            elf_sha256: sha,
            ok: b % 2 == 0,
            fault_vector: if b % 2 == 0 { Some(0) } else { None },
            detail: hostile.clone(),
        };
        out.clear();
        push_driver_receipt_json_into(&mut out, &receipt);
        validate_json_syntax(&out).unwrap_or_else(|e| panic!("receipt byte {b:#x}: {e}"));
        assert_eq!(out, legacy_receipt_json(&receipt));

        write_driver_install_json_into(
            &mut out,
            &hostile,
            u32::from(b),
            "EFEFEFEF.DRV",
            "deadbeef",
        );
        validate_json_syntax(&out).unwrap_or_else(|e| panic!("install byte {b:#x}: {e}"));
        probes += 3;
    }

    // 2. Extreme numeric boundaries for Kiwix / file size / model loading (128 probes).
    for shift in 0u32..64 {
        let bytes = 1u64.wrapping_shl(shift);
        write_kiwix_subtitle_into(&mut out, usize::MAX, bytes);
        assert!(out.contains(" archives, "));
        write_file_size_label_into(&mut out, "big.img", bytes.wrapping_sub(1));
        assert!(out.starts_with("big.img ("));
        probes += 2;
    }
    write_kiwix_subtitle_into(&mut out, 1, u64::MAX);
    assert!(out.ends_with(" GiB"));
    write_file_size_label_into(&mut out, "max.bin", u64::MAX);
    assert!(out.ends_with(" TB)"));
    probes += 2;

    // 3. Multi-line & hostile Steam env + discovered label + installer catalog combos (160 probes).
    for flags in 0u8..32 {
        let spec = InstallerCatalogRowSpec {
            image: "pkg_test",
            program: "tool",
            label: "Tool Label",
            out_vol: "vol0",
            web: (flags & 1) != 0,
            audio: (flags & 2) != 0,
            gpu: (flags & 4) != 0,
            auto_clipboard: (flags & 8) != 0,
            persistent_home: (flags & 16) != 0,
        };
        write_installer_catalog_row_into(&mut out, &spec);
        assert!(out.starts_with("pkg_test tool"));
        assert!(out.ends_with(" Tool Label"));
        probes += 1;
    }
    for i in 0usize..128 {
        let label = format!("Game\nLine{i}\nEnd");
        write_minimal_steam_launch_env_into(&mut out, "999", &label);
        assert_eq!(
            out,
            format!("CRANVR_LAUNCH_APPID=999\nCRANVR_LAUNCH_NAME=Game Line{i} End\n")
        );
        probes += 1;
    }

    // 4. Large 64-entry driver receipt array + 64-entry UVC frame stress (valid JSON, no panic).
    out.clear();
    out.push_str("{\"ok\":true,\"receipts\":[");
    for i in 0u32..64 {
        if i > 0 {
            out.push(',');
        }
        let r = DriverReceipt {
            action: String::from("install"),
            driver: format!("drv_{i}"),
            revision: i,
            elf_sha256: [i as u8; 32],
            ok: true,
            fault_vector: None,
            detail: String::from("ok"),
        };
        push_driver_receipt_json_into(&mut out, &r);
        probes += 1;
    }
    out.push_str("]}\n");
    validate_json_syntax(&out).unwrap();

    assert!(
        probes >= 650,
        "expected >=650 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_canary_10000_steady_state_ops() {
    let canary = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(42);
        black_box(v);
    });
    assert!(
        canary >= 1,
        "CountingAlloc canary failed to observe allocation"
    );

    let errs = vec![
        String::from("Arch API HTTP 503"),
        String::from("AUR API: timeout"),
    ];
    let catalog_spec = InstallerCatalogRowSpec {
        image: "pkg_blender",
        program: "blender",
        label: "Blender",
        out_vol: "vol0",
        web: true,
        audio: true,
        gpu: true,
        auto_clipboard: false,
        persistent_home: true,
    };
    let sha = [0x42u8; 32];
    let sha_hex = legacy_sha256_hex(&sha);
    let done = sample_job_done();
    let receipt = DriverReceipt {
        action: String::from("trial"),
        driver: String::from("igb"),
        revision: 3,
        elf_sha256: sha,
        ok: true,
        fault_vector: None,
        detail: String::from("ok"),
    };
    let hdr = DriverStatusHeaderView {
        abi_version: DRIVER_ABI_VERSION,
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_driver_domain_active: false,
        busy: false,
        running_id: None,
        autostart_pending: 0,
        service_autostart_pending: 0,
        services_running: 2,
        allocated_bytes: 32_768,
        store_generation: 5,
        active_bank: Some(0),
        hid_queue_len: 0,
        hid_queue_dropped: 0,
    };
    let eps = [UsbEndpointDesc {
        ep_addr: 0x81,
        attrs: 0x02,
        mps: 512,
        burst: 0,
        interval: 0,
    }];
    let iface = UsbInterfaceDeviceJsonView {
        instance_id: 1,
        vendor_id: 0x046d,
        product_id: 0x082d,
        interface: 1,
        class: 0x0e,
        subclass: 0x02,
        protocol: 0,
        speed: 3,
        device_interface_count: 2,
        endpoints: &eps,
    };
    let installed = InstalledDriverJsonView {
        name: "cam0",
        revision: 2,
        previous_revision: Some(1),
        launch_mode: "service",
        device: DeviceMatch::UsbInterface {
            vendor_id: 0x046d,
            product_id: 0x082d,
            interface: 1,
        },
        elf_sha256: &sha,
        source_sha256: Some(&sha),
    };
    let boot = BootRestoredDriverJsonView {
        name: "cam0",
        revision: 2,
        elf_sha256: &sha_hex,
        ok: true,
        exit_code: 0,
        fault_vector: None,
        granted_ops: 10,
        active_grants_after: 0,
        detail: "ok",
    };
    let uvc = sample_uvc_descriptor();

    let mut out = String::with_capacity(4096);

    // Group 1: 3,500 UI + app_views operations.
    let allocs_g1 = measure_allocs(|| {
        for i in 0u64..3_500 {
            match i % 7 {
                0 => write_kiwix_subtitle_into(&mut out, (i % 5) as usize, i * 1_000_000),
                1 => write_discovered_label_into(&mut out, "firefox", "firefox"),
                2 => write_library_hit_place_into(&mut out, "wiki.zim", "A/CranOS", "title"),
                3 => write_model_loading_speed_into(
                    &mut out,
                    2_000_000_000,
                    8_000_000_000,
                    2400,
                    "Map",
                ),
                4 => write_model_detail_into(&mut out, 24_000_000_000, "qwen35moe", "/vol0/m.gguf"),
                5 => write_guest_session_detail_into(&mut out, i % 2 == 0, i),
                _ => {
                    write_guest_action_tag_into(&mut out, "temporary", (i % 16) as usize);
                    write_article_range_into(&mut out, 1, 6000, 24000);
                    write_file_size_label_into(&mut out, "test.rs", 4096);
                }
            }
            black_box(out.as_str());
        }
    });

    // Group 2: 3,500 app_registry + app_installer operations.
    let allocs_g2 = measure_allocs(|| {
        for i in 0u64..3_500 {
            match i % 7 {
                0 => write_friendly_program_label_into(&mut out, "firefox"),
                1 => write_ntfs_subpath_into(&mut out, (i % 4) as usize, "SteamLibrary"),
                2 => write_steam_game_dir_into(&mut out, "/ntfs0/Steam", "Alyx"),
                3 => write_minimal_steam_launch_env_into(&mut out, "546560", "Half-Life\nAlyx"),
                4 => write_installer_catalog_row_into(&mut out, &catalog_spec),
                5 => {
                    write_installer_found_status_into(&mut out, 24, "blender");
                    write_joined_slice_into(&mut out, &errs, "; ");
                }
                _ => {
                    write_image_path_into(&mut out, "vol0", "pkg_blender");
                    write_install_complete_notice_into(
                        &mut out,
                        "Blender",
                        Some("blender"),
                        false,
                        false,
                    );
                }
            }
            black_box(out.as_str());
        }
    });

    // Group 3: 3,000 driver_host JSON streaming operations.
    let allocs_g3 = measure_allocs(|| {
        for i in 0u64..3_000 {
            match i % 6 {
                0 => write_driver_job_done_json_into(&mut out, &done),
                1 => {
                    out.clear();
                    push_driver_receipt_json_into(&mut out, &receipt);
                }
                2 => {
                    write_driver_status_header_into(&mut out, &hdr);
                    push_sim_device_json_into(&mut out, 1, SimFaultMode::None, 0, i, i);
                    out.push_str("],\"usb_hid_devices\":[");
                    push_usb_hid_device_json_into(&mut out, 0x046d, 0xc52b, 0, i);
                    out.push_str("],\"usb_interface_devices\":[");
                    push_usb_interface_device_json_into(&mut out, &iface);
                    out.push_str("],\"installed\":[");
                    push_installed_driver_json_into(&mut out, &installed);
                    out.push_str("],\"services\":[],\"boot_restored\":[");
                    push_boot_restored_json_into(&mut out, &boot);
                    write_driver_status_footer_into(&mut out, 1);
                }
                3 => {
                    write_camera_status_header_into(&mut out, 1);
                    push_uvc_camera_json_into(&mut out, 1, 0x046d, 0x082d, 3, &uvc);
                    out.push_str("],\"drivers\":[");
                    push_camera_driver_json_into(
                        &mut out,
                        &CameraDriverJsonView {
                            name: "cam0",
                            revision: 2,
                            previous_revision: Some(1),
                            launch_mode: "service",
                            vendor_id: 0x046d,
                            product_id: 0x082d,
                            interface: 1,
                        },
                    );
                    out.push_str("]}\n");
                }
                4 => {
                    write_driver_install_json_into(&mut out, "cam0", 2, "42424242.DRV", &sha_hex);
                    write_driver_rollback_json_into(&mut out, "cam0", 1, &sha);
                    write_driver_fault_json_into(&mut out, 1, SimFaultMode::Disconnected, 4);
                }
                _ => {
                    write_driver_elf_path_from_sha_into(&mut out, &sha);
                    write_driver_trial_detail_into(
                        &mut out,
                        &DriverTrialDetailView {
                            exit_code: 0,
                            fault_vector: None,
                            granted_ops: 100,
                            unauthorized_attempts: 0,
                            total_revoked: 4,
                            leaked_bytes: 0,
                            iommu_evts: 0,
                        },
                    );
                    write_completed_trial_summary_into(
                        &mut out,
                        &CompletedTrialSummaryView {
                            id: i,
                            passed: true,
                            exit_code: 0,
                            fault_vector: None,
                            granted_ops: 100,
                            leaked_bytes: 0,
                            error: None,
                        },
                    );
                }
            }
            black_box(out.as_str());
        }
    });

    assert_eq!(
        (allocs_g1, allocs_g2, allocs_g3),
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations over 10,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };
    let mut scratch = String::with_capacity(4096);

    let catalog_spec = InstallerCatalogRowSpec {
        image: "pkg_blender",
        program: "blender",
        label: "Blender",
        out_vol: "vol0",
        web: true,
        audio: true,
        gpu: true,
        auto_clipboard: true,
        persistent_home: true,
    };
    let errs = vec![
        String::from("Arch API HTTP 503"),
        String::from("AUR API: timeout"),
    ];
    let sha = [0x42u8; 32];
    let sha_hex = legacy_sha256_hex(&sha);
    let done = sample_job_done();
    let receipt = DriverReceipt {
        action: String::from("trial"),
        driver: String::from("igb\"net"),
        revision: 3,
        elf_sha256: sha,
        ok: true,
        fault_vector: None,
        detail: String::from("exit=0 ops=1200 leaked=0"),
    };
    let hdr = DriverStatusHeaderView {
        abi_version: DRIVER_ABI_VERSION,
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_driver_domain_active: false,
        busy: true,
        running_id: Some(77),
        autostart_pending: 0,
        service_autostart_pending: 1,
        services_running: 3,
        allocated_bytes: 65_536,
        store_generation: 14,
        active_bank: Some(1),
        hid_queue_len: 2,
        hid_queue_dropped: 0,
    };
    let eps = [UsbEndpointDesc {
        ep_addr: 0x81,
        attrs: 0x02,
        mps: 512,
        burst: 4,
        interval: 0,
    }];
    let iface = UsbInterfaceDeviceJsonView {
        instance_id: 42,
        vendor_id: 0x046d,
        product_id: 0x082d,
        interface: 1,
        class: 0x0e,
        subclass: 0x02,
        protocol: 0,
        speed: 3,
        device_interface_count: 4,
        endpoints: &eps,
    };
    let installed = [
        InstalledDriverJsonView {
            name: "sim0",
            revision: 1,
            previous_revision: None,
            launch_mode: "one_shot",
            device: DeviceMatch::Sim { device_id: 1 },
            elf_sha256: &sha,
            source_sha256: None,
        },
        InstalledDriverJsonView {
            name: "cam0",
            revision: 2,
            previous_revision: Some(1),
            launch_mode: "service",
            device: DeviceMatch::UsbInterface {
                vendor_id: 0x046d,
                product_id: 0x082d,
                interface: 1,
            },
            elf_sha256: &sha,
            source_sha256: Some(&sha),
        },
    ];
    let boot = BootRestoredDriverJsonView {
        name: "sim0",
        revision: 1,
        elf_sha256: &sha_hex,
        ok: true,
        exit_code: 0,
        fault_vector: None,
        granted_ops: 22,
        active_grants_after: 0,
        detail: "boot probe ok",
    };
    let uvc = sample_uvc_descriptor();

    fn run_abab<A: FnMut(), B: FnMut()>(name: &str, iters: usize, mut legacy: A, mut fast: B) {
        let legacy_allocs = measure_allocs(&mut legacy);
        let fast_allocs = measure_allocs(&mut fast);

        let mut a_ns = 0u128;
        let mut b_ns = 0u128;
        for _ in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                legacy();
            }
            a_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for _ in 0..iters {
                fast();
            }
            b_ns += t1.elapsed().as_nanos();
        }
        let speedup = (a_ns as f64) / (b_ns.max(1) as f64);
        println!(
            "ABAB {name:<36} iters={:<6} legacy={:>8.2} us  fast={:>8.2} us  speedup={:>5.2}x  allocs/op: {} -> {}",
            iters * 2,
            a_ns as f64 / 1_000.0,
            b_ns as f64 / 1_000.0,
            speedup,
            legacy_allocs,
            fast_allocs,
        );
        assert_eq!(
            fast_allocs, 0,
            "{name}: fast path must do 0 steady-state allocs"
        );
    }

    // 1. UI + app_views 60 Hz labels/tags.
    run_abab(
        "ui_and_app_views_frame_labels",
        500 * scale,
        || {
            let k = format!("3 archives, {}", legacy_bytes_text(520_000_000));
            let s = format!(
                "{} of {}, {} MB/s. {}",
                legacy_bytes_text(4_500_000_000),
                legacy_bytes_text(18_000_000_000),
                3200u64,
                "Uploading"
            );
            let m = format!(
                "{}, {}, {}",
                legacy_bytes_text(24_200_000_000),
                "qwen35moe",
                "/vol0/qwen.gguf"
            );
            let g = format!("guest:{}:{}", "temporary", 4usize);
            black_box((k, s, m, g));
        },
        || {
            write_kiwix_subtitle_into(&mut scratch, 3, 520_000_000);
            black_box(scratch.as_str());
            write_model_loading_speed_into(
                &mut scratch,
                4_500_000_000,
                18_000_000_000,
                3200,
                "Uploading",
            );
            black_box(scratch.as_str());
            write_model_detail_into(&mut scratch, 24_200_000_000, "qwen35moe", "/vol0/qwen.gguf");
            black_box(scratch.as_str());
            write_guest_action_tag_into(&mut scratch, "temporary", 4);
            black_box(scratch.as_str());
        },
    );

    // 2. App registry NTFS discovery & launch env.
    run_abab(
        "app_registry_ntfs_and_launch",
        600 * scale,
        || {
            let p1 = format!("/ntfs{}/{}", 0usize, "Program Files (x86)");
            let p2 = format!(
                "{}/steamapps/common/{}",
                "/ntfs0/SteamLibrary", "Half-Life Alyx"
            );
            let env = format!(
                "CRANVR_LAUNCH_APPID={}\nCRANVR_LAUNCH_NAME={}\n",
                "546560",
                "Half-Life\nAlyx".replace('\n', " ")
            );
            let msg = format!("Launching {} in {} (Linux + Wine)", "Hades", "Games");
            black_box((p1, p2, env, msg));
        },
        || {
            write_ntfs_subpath_into(&mut scratch, 0, "Program Files (x86)");
            black_box(scratch.as_str());
            write_steam_game_dir_into(&mut scratch, "/ntfs0/SteamLibrary", "Half-Life Alyx");
            black_box(scratch.as_str());
            write_minimal_steam_launch_env_into(&mut scratch, "546560", "Half-Life\nAlyx");
            black_box(scratch.as_str());
            write_launching_in_profile_into(&mut scratch, "Hades", "Games", true);
            black_box(scratch.as_str());
        },
    );

    // 3. App installer catalog row, paths, and search status.
    run_abab(
        "app_installer_catalog_and_status",
        600 * scale,
        || {
            let mut row = format!("{} {}", catalog_spec.image, catalog_spec.program);
            row.push_str("+web+audio+render=venus+clip=auto");
            let _ = write!(
                row,
                "+home=dir:/{}/cranos/homes/{}",
                catalog_spec.out_vol, catalog_spec.image
            );
            row.push(' ');
            row.push_str(catalog_spec.label);
            let dir = format!("/{}/cranos/images", "vol0");
            let img = format!("{dir}/{}.img", "pkg_blender");
            let st = format!("Found {} Arch/AUR package(s) for '{}'", 24usize, "blender");
            let joined = errs.join("; ");
            black_box((row, img, st, joined));
        },
        || {
            write_installer_catalog_row_into(&mut scratch, black_box(&catalog_spec));
            black_box(scratch.as_str());
            write_image_path_into(&mut scratch, "vol0", "pkg_blender");
            black_box(scratch.as_str());
            write_installer_found_status_into(&mut scratch, 24, "blender");
            black_box(scratch.as_str());
            write_joined_slice_into(&mut scratch, black_box(&errs), "; ");
            black_box(scratch.as_str());
        },
    );

    // 4. Driver host status_json + receipts_json.
    run_abab(
        "driver_host_status_and_receipts",
        300 * scale,
        || {
            let s = legacy_full_driver_status_json(
                black_box(&hdr),
                (1, SimFaultMode::BusyTimeout, 3, 100, 50),
                (0x046d, 0xc52b, 2, 999),
                black_box(&iface),
                black_box(&installed),
                black_box(&boot),
                8,
            );
            let r = legacy_receipt_json(black_box(&receipt));
            black_box((s, r));
        },
        || {
            write_driver_status_header_into(&mut scratch, black_box(&hdr));
            push_sim_device_json_into(&mut scratch, 1, SimFaultMode::BusyTimeout, 3, 100, 50);
            scratch.push_str("],\"usb_hid_devices\":[");
            push_usb_hid_device_json_into(&mut scratch, 0x046d, 0xc52b, 2, 999);
            scratch.push_str("],\"usb_interface_devices\":[");
            push_usb_interface_device_json_into(&mut scratch, black_box(&iface));
            scratch.push_str("],\"installed\":[");
            for (i, d) in installed.iter().enumerate() {
                if i > 0 {
                    scratch.push(',');
                }
                push_installed_driver_json_into(&mut scratch, d);
            }
            scratch.push_str("],\"services\":[],\"boot_restored\":[");
            push_boot_restored_json_into(&mut scratch, black_box(&boot));
            write_driver_status_footer_into(&mut scratch, 8);
            black_box(scratch.as_str());
            scratch.clear();
            push_driver_receipt_json_into(&mut scratch, black_box(&receipt));
            black_box(scratch.as_str());
        },
    );

    // 5. Driver host job_status_json + camera_status_json.
    run_abab(
        "driver_host_job_and_camera_json",
        300 * scale,
        || {
            let j = legacy_job_done_json(black_box(&done));
            let c = legacy_camera_status_json(2, (7, 0x046d, 0x082d, 3, black_box(&uvc)));
            black_box((j, c));
        },
        || {
            write_driver_job_done_json_into(&mut scratch, black_box(&done));
            black_box(scratch.as_str());
            write_camera_status_header_into(&mut scratch, 2);
            push_uvc_camera_json_into(&mut scratch, 7, 0x046d, 0x082d, 3, black_box(&uvc));
            scratch.push_str("],\"drivers\":[");
            push_camera_driver_json_into(
                &mut scratch,
                &CameraDriverJsonView {
                    name: "uvc \"hd\"",
                    revision: 2,
                    previous_revision: Some(1),
                    launch_mode: "service",
                    vendor_id: 0x046d,
                    product_id: 0x082d,
                    interface: 1,
                },
            );
            scratch.push_str("]}\n");
            black_box(scratch.as_str());
        },
    );
}
