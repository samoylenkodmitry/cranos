use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use cranos_runtime::app_config_bridge_hotpath::{ZygoteGroupStatusView, write_zygote_status_json};
use cranos_runtime::driver_sdk::{
    USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN, UsbBulkReqHeader, UsbControlReqHeader,
};
use cranos_runtime::elf_link::{LinkLayout, LinkStats};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    IgbInfoView, LinkerArgError, VblkInfoView, VgpuInfoView, ZygoteGroupErrKind,
    compute_zygote_spawn_flags, copy_utf8_prefix_into, encode_usb_bulk_frame_into,
    encode_usb_control_frame_into, parse_linker_args, parse_linker_args_into,
    write_cranos_ld_ok_line_into, write_drv_delay_ok_into, write_drv_rc_err_into,
    write_igb_info_into, write_linker_arg_error_into, write_mac_colon_hex_into,
    write_pci_dma_ok_into, write_pci_svc_pong_into, write_sim_xor_reply_into,
    write_usb_echo_err_into, write_usb_echo_ok_into, write_usb_svc_pong_into,
    write_vblk_flush_ok_into, write_vblk_info_into, write_vblk_write_ok_into,
    write_vgpu_hex_resp_into, write_vgpu_info_into, write_vgpu_render_ok_into,
    write_zygote_error_notice_into, write_zygote_group_err_into,
};
use cranos_runtime::zygote::{
    SPAWN_FLAG_AUDIO, SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_VENUS, SPAWN_FLAG_WAYLAND, SPAWN_FLAG_WEB,
    SPAWN_FLAG_X11, ZygoteGroupTable, ZygoteHostCaps,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|a| a.set(true));
    let out = f();
    TRACKING.with(|a| a.set(false));
    let n = THREAD_ALLOCS.with(Cell::get);
    (out, n)
}

struct LegacyCliArgs {
    layout: LinkLayout,
    entry: String,
    gc_sections: bool,
    exec_after: bool,
    output_path: String,
    input_paths: Vec<String>,
    library_search_dirs: Vec<String>,
    archive_groups: Vec<Range<usize>>,
}

fn ref_parse_cli_args(args: &[String]) -> Result<LegacyCliArgs, String> {
    let parse_layout = |val: &str| match val {
        "sandbox" => Ok(LinkLayout::Sandbox),
        "standalone" => Ok(LinkLayout::Standalone),
        "kernel" => Ok(LinkLayout::Kernel),
        other => Err(format!("unknown --layout '{other}'")),
    };
    let validate_z = |opt: &str| match opt {
        "noexecstack" | "relro" | "now" | "separate-code" => Ok(()),
        "execstack" => Err(String::from(
            "-z execstack is forbidden: CranOS enforces strict W^X",
        )),
        other => Err(format!("unsupported -z option '{other}'")),
    };

    let mut layout = LinkLayout::Standalone;
    let mut entry = String::from("_start");
    let mut gc_sections = true;
    let mut exec_after = false;
    let mut output_path: Option<String> = None;
    let mut input_paths: Vec<String> = Vec::new();
    let mut library_search_dirs: Vec<String> = Vec::new();
    let mut archive_groups: Vec<Range<usize>> = Vec::new();
    let mut open_group_start: Option<usize> = None;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--layout" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after --layout")?;
                layout = parse_layout(v)?;
            }
            "--entry" | "-e" => {
                i += 1;
                entry = args.get(i).ok_or("missing value after --entry")?.clone();
            }
            "--no-gc" | "--no-gc-sections" => gc_sections = false,
            "--gc-sections" => gc_sections = true,
            "--exec" => exec_after = true,
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing value after -o")?.clone());
            }
            "--start-group" | "-(" => {
                if open_group_start.is_some() {
                    return Err(String::from("nested --start-group is not allowed"));
                }
                open_group_start = Some(input_paths.len());
            }
            "--end-group" | "-)" => {
                let Some(start) = open_group_start.take() else {
                    return Err(String::from(
                        "unmatched --end-group without preceding --start-group",
                    ));
                };
                archive_groups.push(start..input_paths.len());
            }
            "-Bstatic" | "--Bstatic" | "-static" | "--static" | "-nostdlib" | "--strip-debug"
            | "-S" | "--eh-frame-hdr" | "--as-needed" | "--no-as-needed" | "--no-undefined" => {}
            "-flavor" | "--flavor" => {
                i += 1;
                let flavor = args.get(i).ok_or("missing value after -flavor")?;
                if flavor != "gnu" {
                    return Err(format!("unsupported linker flavor '{flavor}'"));
                }
            }
            "-L" | "--library-path" => {
                i += 1;
                let dir = args.get(i).ok_or("missing value after -L")?;
                library_search_dirs.push(dir.clone());
            }
            "-z" => {
                i += 1;
                let opt = args.get(i).ok_or("missing value after -z")?;
                validate_z(opt)?;
            }
            "-Bdynamic" | "--Bdynamic" | "-shared" | "--shared" | "-pie" | "--pie" => {
                return Err(format!(
                    "dynamic/shared linking flag '{arg}' is not supported by static cranos-ld"
                ));
            }
            other if other.starts_with("--layout=") => {
                layout = parse_layout(&other["--layout=".len()..])?;
            }
            other if other.starts_with("--entry=") => {
                let v = &other["--entry=".len()..];
                if v.is_empty() {
                    return Err(String::from("empty value in --entry="));
                }
                entry = v.to_string();
            }
            other if other.starts_with("--output=") => {
                let v = &other["--output=".len()..];
                if v.is_empty() {
                    return Err(String::from("empty value in --output="));
                }
                output_path = Some(v.to_string());
            }
            other if other.starts_with("-o") && other.len() > 2 => {
                output_path = Some(other[2..].to_string());
            }
            other if other.starts_with("--flavor=") => {
                let flavor = &other["--flavor=".len()..];
                if flavor != "gnu" {
                    return Err(format!("unsupported linker flavor '{flavor}'"));
                }
            }
            other if other.starts_with("--library-path=") => {
                library_search_dirs.push(other["--library-path=".len()..].to_string());
            }
            other if other.starts_with("-L") && other.len() > 2 => {
                library_search_dirs.push(other[2..].to_string());
            }
            other if other.starts_with("-z") && other.len() > 2 => {
                validate_z(&other[2..])?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag '{other}'"));
            }
            path => input_paths.push(path.to_string()),
        }
        i += 1;
    }

    if open_group_start.is_some() {
        return Err(String::from("unclosed --start-group (missing --end-group)"));
    }
    let output_path = output_path.ok_or("missing required -o <output.elf>")?;
    if input_paths.is_empty() {
        return Err(String::from("no input .o or .rlib files specified"));
    }
    Ok(LegacyCliArgs {
        layout,
        entry,
        gc_sections,
        exec_after,
        output_path,
        input_paths,
        library_search_dirs,
        archive_groups,
    })
}

fn sample_ld_argv() -> Vec<String> {
    [
        "cranos-ld",
        "-flavor",
        "gnu",
        "--layout=standalone",
        "--entry=_start",
        "--gc-sections",
        "-z",
        "noexecstack",
        "-zrelro",
        "-L",
        "/sysroot/lib",
        "-L/workspace/target/deps",
        "--library-path=/sysroot/extra",
        "-Bstatic",
        "--eh-frame-hdr",
        "-o",
        "/workspace/dist/app.elf",
        "/workspace/target/main.o",
        "--start-group",
        "/sysroot/lib/libcore.rlib",
        "/sysroot/lib/liballoc.rlib",
        "/sysroot/lib/libcompiler_builtins.rlib",
        "--end-group",
        "/workspace/target/rt.o",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn sample_link_stats() -> LinkStats {
    LinkStats {
        input_objects: 2,
        archive_members_loaded: 47,
        input_archive_bytes: 4_194_304,
        loaded_member_bytes: 512_000,
        skipped_member_bytes: 3_682_304,
        sections_kept: 184,
        sections_discarded: 912,
        got_entries: 16,
        entry_va: 0x0000_0000_0040_1000,
        code_bytes: 98_304,
        rodata_bytes: 24_576,
        data_bytes: 4_096,
        bss_bytes: 16_384,
        output_bytes: 143_360,
        output_sha256: [0x11; 32],
    }
}

fn sample_zygote_tables() -> Vec<ZygoteGroupTable> {
    let mut t1 = ZygoteGroupTable::new_with_caps(
        String::from("office"),
        String::from("debian-desktop"),
        1,
        ZygoteHostCaps::default(),
    );
    t1.mark_ready(0x3F);
    let _ = t1.enqueue_spawn_with_wine(
        1001,
        Some(0),
        String::from("libreoffice"),
        String::from("Writer"),
        SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS,
        1024,
        String::from("home/office"),
        String::from("/docs:/docs"),
        String::from(""),
        String::from(""),
        String::from(""),
        String::from(""),
    );
    let mut t2 = ZygoteGroupTable::new_with_caps(
        String::from("web"),
        String::from("debian-desktop"),
        2,
        ZygoteHostCaps::default(),
    );
    t2.mark_ready(0x1F);
    let _ = t2.enqueue_spawn_with_wine(
        1002,
        Some(1),
        String::from("chromium"),
        String::from("Browser \"Main\""),
        SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS | SPAWN_FLAG_WEB | SPAWN_FLAG_AUDIO,
        2048,
        String::from("home/web"),
        String::from(""),
        String::from(""),
        String::from(""),
        String::from(""),
        String::from(""),
    );
    vec![t1, t2]
}

#[test]
fn parity_zero_alloc_and_550_adversarial_probes() {
    let (_, canary_allocs) = count_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(42);
        black_box(v);
    });
    assert!(
        canary_allocs >= 1,
        "thread-local allocator canary must observe allocations"
    );

    let mut out = String::with_capacity(1024);

    // 1. cranos_ld CLI parsing + ok line parity
    let argv = sample_ld_argv();
    let legacy = ref_parse_cli_args(&argv).expect("legacy parse");
    let parsed = parse_linker_args(&argv).expect("new parse");
    assert_eq!(parsed.config.layout, legacy.layout);
    assert_eq!(parsed.config.entry, legacy.entry);
    assert_eq!(parsed.config.gc_sections, legacy.gc_sections);
    assert_eq!(parsed.config.exec_after, legacy.exec_after);
    assert_eq!(parsed.config.output_path, legacy.output_path);
    assert_eq!(
        parsed.input_paths,
        legacy
            .input_paths
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        parsed.library_search_dirs,
        legacy
            .library_search_dirs
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(parsed.archive_groups, legacy.archive_groups);

    let stats = sample_link_stats();
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    write_cranos_ld_ok_line_into(&mut out, "/workspace/dist/app.elf", 143_360, &stats, sha);
    assert_eq!(
        out,
        format!(
            "CRANOS_LD_OK out=/workspace/dist/app.elf bytes=143360 entry={:#x} code={} rodata={} data={} bss={} got={} kept={} dropped={} ar={} sha256={}",
            stats.entry_va,
            stats.code_bytes,
            stats.rodata_bytes,
            stats.data_bytes,
            stats.bss_bytes,
            stats.got_entries,
            stats.sections_kept,
            stats.sections_discarded,
            stats.archive_members_loaded,
            sha
        )
    );

    // 2. USB framing + Ring-3 driver formatters parity
    let ctrl_hdr = UsbControlReqHeader::new(0x40, 0x03, 0x001A, 0, 4, 25);
    let mut ctrl_frame = [0u8; USB_CONTROL_HDR_LEN + 32];
    let n = encode_usb_control_frame_into(ctrl_hdr, &[1, 2, 3, 4], &mut ctrl_frame).unwrap();
    assert_eq!(n, USB_CONTROL_HDR_LEN + 4);
    assert_eq!(&ctrl_frame[..USB_CONTROL_HDR_LEN], &ctrl_hdr.encode());
    assert_eq!(&ctrl_frame[USB_CONTROL_HDR_LEN..n], &[1, 2, 3, 4]);

    let bulk_hdr = UsbBulkReqHeader {
        ep_addr: 0x02,
        timeout_ms: 25,
    };
    let mut bulk_frame = [0u8; USB_BULK_HDR_LEN + 32];
    let n = encode_usb_bulk_frame_into(bulk_hdr, b"hello", true, &mut bulk_frame).unwrap();
    assert_eq!(n, USB_BULK_HDR_LEN + 5);
    assert_eq!(&bulk_frame[..USB_BULK_HDR_LEN], &bulk_hdr.encode());
    assert_eq!(&bulk_frame[USB_BULK_HDR_LEN..n], b"hello");

    let vblk = VblkInfoView {
        bdf_devid: 0x1042,
        capacity_sectors: 262_144,
        iova_base: 0x2000_0000,
        mapped_bytes: 65_536,
        reads: 12,
        writes: 7,
        flushes: 2,
        total_irqs: 21,
    };
    write_vblk_info_into(&mut out, &vblk);
    assert_eq!(
        out,
        format!(
            "VBLK_INFO devid={:#06x} cap_sectors={} iova={:#x} mapped={} reads={} writes={} flushes={} irqs={}",
            vblk.bdf_devid,
            vblk.capacity_sectors,
            vblk.iova_base,
            vblk.mapped_bytes,
            vblk.reads,
            vblk.writes,
            vblk.flushes,
            vblk.total_irqs
        )
    );
    write_vblk_write_ok_into(&mut out, 42, 512, 1);
    assert_eq!(out, "VBLK_WRITE_OK lba=42 bytes=512 irqs=1");
    write_vblk_flush_ok_into(&mut out, 2);
    assert_eq!(out, "VBLK_FLUSH_OK irqs=2");
    write_drv_rc_err_into(&mut out, "VBLK_IO_ERR", 218);
    assert_eq!(out, "VBLK_IO_ERR rc=218");
    write_drv_rc_err_into(&mut out, "IGB_FATAL_ERR", -19);
    assert_eq!(out, "IGB_FATAL_ERR rc=-19");

    let igb = IgbInfoView {
        mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x0A],
        link_up: true,
        bdf_devid: 0x10C9,
        iova_base: 0x3000_0000,
        mapped_bytes: 65_536,
        tx_frames: 9,
        rx_frames: 9,
        total_irqs: 18,
    };
    out.clear();
    write_mac_colon_hex_into(&mut out, igb.mac);
    assert_eq!(out, "52:54:00:12:34:0a");
    write_igb_info_into(&mut out, &igb);
    assert_eq!(
        out,
        format!(
            "IGB_INFO mac=52:54:00:12:34:0a link=1 devid={:#06x} iova={:#x} mapped={} tx={} rx={} irqs={}",
            igb.bdf_devid,
            igb.iova_base,
            igb.mapped_bytes,
            igb.tx_frames,
            igb.rx_frames,
            igb.total_irqs
        )
    );

    let vgpu = VgpuInfoView {
        bdf_devid: 0x1050,
        display_w: 1280,
        display_h: 800,
        num_scanouts: 1,
        frames_rendered: 5,
        active_res_id: 6,
        total_irqs: 32,
    };
    write_vgpu_info_into(&mut out, &vgpu);
    assert_eq!(
        out,
        format!(
            "VGPU_INFO devid={:#06x} display={}x{} scanouts={} frames={} active_res={} irqs={}",
            vgpu.bdf_devid,
            vgpu.display_w,
            vgpu.display_h,
            vgpu.num_scanouts,
            vgpu.frames_rendered,
            vgpu.active_res_id,
            vgpu.total_irqs
        )
    );
    write_vgpu_render_ok_into(&mut out, 6, 5, 0x0001_2345_6789_ABCD, 4, 32);
    assert_eq!(
        out,
        "VGPU_RENDER_OK res=6 frames=5 hash=000123456789abcd irqs=4 total_irqs=32"
    );
    write_vgpu_hex_resp_into(&mut out, "VGPU_BAD_RES_REJECTED", 0x1205);
    assert_eq!(out, "VGPU_BAD_RES_REJECTED resp=0x1205");

    assert!(write_sim_xor_reply_into(
        &mut out,
        0x00AB_CDEF,
        0x00AB_CDEF,
        1
    ));
    assert_eq!(out, "SIM_XOR_OK data0=0x00abcdef irq=1");
    assert!(!write_sim_xor_reply_into(&mut out, 0x12, 0x34, 0));
    assert_eq!(
        out,
        "SIM_XOR_ERR data0=0x00000012 expected=0x00000034 irq=0"
    );
    write_drv_delay_ok_into(&mut out, "SIM_DELAY_OK", 250);
    assert_eq!(out, "SIM_DELAY_OK ms=250");
    write_usb_svc_pong_into(&mut out, 0x0403, 0x6001, 0x81, 0x02);
    assert_eq!(out, "USB_SVC_PONG vid=0403 pid=6001 in=0x81 out=0x02");
    write_usb_echo_ok_into(&mut out, 11, "hello-ftdi");
    assert_eq!(out, "USB_ECHO_OK bytes=11 text=hello-ftdi");
    write_usb_echo_err_into(&mut out, -110, 3, 11, 45);
    assert_eq!(
        out,
        "USB_ECHO_ERR rc=-110 received=3 expected=11 elapsed_ms=45"
    );
    write_pci_svc_pong_into(&mut out, 0x11E8, 0x1000_0000, 4096);
    assert_eq!(out, "PCI_SVC_PONG devid=0x11e8 iova=0x10000000 max=4096");
    write_pci_dma_ok_into(&mut out, 0x11E8, 0x05, 64, 2);
    assert_eq!(out, "PCI_DMA_OK devid=0x11e8 seed=0x05 bytes=64 irqs=2");

    // 3. Zygote bridge helpers parity
    for (kind, expected) in [
        (ZygoteGroupErrKind::Unknown, "unknown zygote group 'dev'"),
        (
            ZygoteGroupErrKind::Ambiguous,
            "more than one zygote group has the name 'dev'",
        ),
        (
            ZygoteGroupErrKind::AlreadyActive,
            "zygote group 'dev' is already active",
        ),
        (
            ZygoteGroupErrKind::NotWarm,
            "zygote group 'dev' is not warm",
        ),
        (
            ZygoteGroupErrKind::SettingsMismatch,
            "The shared container 'dev' runs with other settings. Close it first.",
        ),
    ] {
        write_zygote_group_err_into(&mut out, kind, "dev");
        assert_eq!(out, expected);
    }
    write_zygote_error_notice_into(&mut out, "Browser", "OOM killed");
    assert_eq!(out, "Browser did not start: OOM killed");
    assert_eq!(
        compute_zygote_spawn_flags(true, true, true, true, true),
        SPAWN_FLAG_WAYLAND
            | SPAWN_FLAG_VENUS
            | SPAWN_FLAG_WEB
            | SPAWN_FLAG_AUDIO
            | SPAWN_FLAG_DIR_HOME
    );
    assert_eq!(
        compute_zygote_spawn_flags(false, true, false, false, false),
        SPAWN_FLAG_X11
    );
    assert_eq!(
        compute_zygote_spawn_flags(false, false, false, false, false),
        0
    );

    let mut utf8_buf = [0u8; 7];
    assert_eq!(copy_utf8_prefix_into("héllo🚀", &mut utf8_buf), "héllo");

    // 4. 550+ Adversarial Probes (malformed linker flags, hostile paths, tiny USB buffers, UTF-8)
    let mut probes = 0usize;

    // 4a. Every LinkerArgError variant exact parity against legacy parser
    let bad_argvs: &[&[&str]] = &[
        &["cranos-ld", "--layout", "bogus", "-o", "a.elf", "a.o"],
        &["cranos-ld", "--layout=weird", "-o", "a.elf", "a.o"],
        &["cranos-ld", "-z", "execstack", "-o", "a.elf", "a.o"],
        &["cranos-ld", "-zexecstack", "-o", "a.elf", "a.o"],
        &["cranos-ld", "-z", "combreloc", "-o", "a.elf", "a.o"],
        &["cranos-ld", "--layout"],
        &["cranos-ld", "--entry"],
        &["cranos-ld", "-o"],
        &["cranos-ld", "-flavor"],
        &["cranos-ld", "-L"],
        &["cranos-ld", "-z"],
        &[
            "cranos-ld",
            "--start-group",
            "--start-group",
            "-o",
            "a",
            "x.o",
        ],
        &["cranos-ld", "--end-group", "-o", "a", "x.o"],
        &["cranos-ld", "--start-group", "x.o", "-o", "a"],
        &["cranos-ld", "-flavor", "lld", "-o", "a", "x.o"],
        &["cranos-ld", "--flavor=darwin", "-o", "a", "x.o"],
        &["cranos-ld", "-shared", "-o", "a", "x.o"],
        &["cranos-ld", "-pie", "-o", "a", "x.o"],
        &["cranos-ld", "-Bdynamic", "-o", "a", "x.o"],
        &["cranos-ld", "--entry=", "-o", "a", "x.o"],
        &["cranos-ld", "--output=", "x.o"],
        &["cranos-ld", "--unknown-flag", "-o", "a", "x.o"],
        &["cranos-ld", "x.o"],
        &["cranos-ld", "-o", "a.elf"],
        &["cranos-ld"],
    ];
    for case in bad_argvs {
        let vec_args: Vec<String> = case.iter().map(|s| String::from(*s)).collect();
        let ref_err = ref_parse_cli_args(&vec_args).err().expect("must fail");
        let new_err = parse_linker_args(&vec_args).unwrap_err();
        write_linker_arg_error_into(&mut out, new_err);
        assert_eq!(out, ref_err, "error parity mismatch for {case:?}");
        probes += 1;
    }

    // 4b. 200 fuzzed linker CLI combinations (valid + hostile flags)
    for i in 0..200usize {
        let flag = format!("--bogus-flag-{i}");
        let vec_args = vec![
            String::from("cranos-ld"),
            flag.clone(),
            String::from("-o"),
            String::from("out.elf"),
            String::from("a.o"),
        ];
        let err = parse_linker_args(&vec_args).unwrap_err();
        assert_eq!(err, LinkerArgError::UnknownFlag(&flag));
        write_linker_arg_error_into(&mut out, err);
        assert_eq!(out, format!("unknown flag '{flag}'"));
        probes += 1;
    }

    // 4c. 150 USB control & bulk framing bounds probes (tiny/exact/oversized buffers)
    for len in 0..75usize {
        let data = vec![0xA5u8; len];
        let mut exact_ctrl = vec![0u8; USB_CONTROL_HDR_LEN + len];
        assert_eq!(
            encode_usb_control_frame_into(ctrl_hdr, &data, &mut exact_ctrl),
            Some(USB_CONTROL_HDR_LEN + len)
        );
        let mut short_ctrl = vec![0u8; (USB_CONTROL_HDR_LEN + len).saturating_sub(1)];
        assert_eq!(
            encode_usb_control_frame_into(ctrl_hdr, &data, &mut short_ctrl),
            None
        );
        probes += 2;
    }
    for len in 0..75usize {
        let data = vec![0x5Au8; len];
        let mut exact_bulk = vec![0u8; USB_BULK_HDR_LEN + len];
        assert_eq!(
            encode_usb_bulk_frame_into(bulk_hdr, &data, len % 2 == 0, &mut exact_bulk),
            Some(USB_BULK_HDR_LEN + len)
        );
        let mut short_bulk = vec![0u8; (USB_BULK_HDR_LEN + len).saturating_sub(1)];
        assert_eq!(
            encode_usb_bulk_frame_into(bulk_hdr, &data, true, &mut short_bulk),
            None
        );
        probes += 2;
    }

    // 4d. 100 UTF-8 boundary truncation probes across multibyte CJK / emoji / combining chars
    let utf8_src = "αβγ🚀日本語-zygote_grp-\u{1F980}🦀-end";
    for cap in 0..100usize {
        let mut stack_buf = [0u8; 100];
        let prefix = copy_utf8_prefix_into(utf8_src, &mut stack_buf[..cap]);
        assert!(utf8_src.starts_with(prefix));
        assert!(prefix.len() <= cap);
        probes += 1;
    }

    // 4e. 32 spawn flag truth-table exhaustive check (all 2^5 combinations)
    for mask in 0..32u32 {
        let is_venus = (mask & 1) != 0;
        let is_x11 = (mask & 2) != 0;
        let web = (mask & 4) != 0;
        let audio = (mask & 8) != 0;
        let home = (mask & 16) != 0;
        let got = compute_zygote_spawn_flags(is_venus, is_x11, web, audio, home);
        let mut expected = 0u32;
        if is_venus {
            expected |= SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS;
        } else if is_x11 {
            expected |= SPAWN_FLAG_X11;
        }
        if web {
            expected |= SPAWN_FLAG_WEB;
        }
        if audio {
            expected |= SPAWN_FLAG_AUDIO;
        }
        if home {
            expected |= SPAWN_FLAG_DIR_HOME;
        }
        assert_eq!(got, expected);
        probes += 1;
    }
    assert!(
        probes >= 550,
        "expected >= 550 adversarial probes, ran {probes}"
    );

    // 5. Strict (0, 0, 0) steady-state allocation proof over 10,000 operations
    let mut in_paths: Vec<&str> = Vec::with_capacity(16);
    let mut lib_dirs: Vec<&str> = Vec::with_capacity(8);
    let mut groups: Vec<Range<usize>> = Vec::with_capacity(4);
    let mut s1 = String::with_capacity(512);
    let mut s2 = String::with_capacity(2048);
    let tables = sample_zygote_tables();

    // Warm up once before counting
    let _ = parse_linker_args_into(&argv, &mut in_paths, &mut lib_dirs, &mut groups).unwrap();
    write_zygote_status_json(
        &mut s2,
        tables
            .iter()
            .enumerate()
            .map(|(i, t)| ZygoteGroupStatusView {
                surface_id: 1001 + i as u64,
                table: t,
            }),
    );

    let (_, allocs_group1) = count_allocs(|| {
        for _ in 0..3_500usize {
            let cfg =
                parse_linker_args_into(black_box(&argv), &mut in_paths, &mut lib_dirs, &mut groups)
                    .unwrap();
            write_cranos_ld_ok_line_into(&mut s1, cfg.output_path, 143_360, &stats, sha);
            write_linker_arg_error_into(&mut s1, LinkerArgError::ExecstackForbidden);
            black_box(s1.len() + in_paths.len() + groups.len());
        }
    });

    let (_, allocs_group2) = count_allocs(|| {
        let mut cf = [0u8; USB_CONTROL_HDR_LEN + 64];
        let mut bf = [0u8; USB_BULK_HDR_LEN + 64];
        for i in 0..3_500u64 {
            let n1 = encode_usb_control_frame_into(ctrl_hdr, &[1, 2, 3, 4], &mut cf).unwrap();
            let n2 = encode_usb_bulk_frame_into(bulk_hdr, b"payload", true, &mut bf).unwrap();
            write_vblk_info_into(&mut s1, black_box(&vblk));
            write_vblk_write_ok_into(&mut s1, i, 512, 1);
            write_vblk_flush_ok_into(&mut s1, 1);
            write_igb_info_into(&mut s1, black_box(&igb));
            write_vgpu_info_into(&mut s1, black_box(&vgpu));
            write_vgpu_render_ok_into(&mut s1, 6, i, 0xDEAD_BEEF_CAFE_BABE, 4, 32);
            write_vgpu_hex_resp_into(&mut s1, "VGPU_ERR_PROTO", 0x1205);
            write_sim_xor_reply_into(&mut s1, 0x1234_5678, 0x1234_5678, 1);
            write_drv_delay_ok_into(&mut s1, "SIM_DELAY_OK", i);
            write_usb_svc_pong_into(&mut s1, 0x0403, 0x6001, 0x81, 0x02);
            write_usb_echo_ok_into(&mut s1, 10, "echo-data");
            write_usb_echo_err_into(&mut s1, -110, 2, 10, 50);
            write_pci_svc_pong_into(&mut s1, 0x11E8, 0x1000_0000, 4096);
            write_pci_dma_ok_into(&mut s1, 0x11E8, (i & 255) as u8, 64, 2);
            write_drv_rc_err_into(&mut s1, "VBLK_IO_ERR", 218);
            black_box(n1 + n2 + s1.len());
        }
    });

    let (_, allocs_group3) = count_allocs(|| {
        let mut prefix_buf = [0u8; 64];
        for i in 0..3_000usize {
            let grp = copy_utf8_prefix_into("office-desktop-group", &mut prefix_buf);
            write_zygote_group_err_into(&mut s1, ZygoteGroupErrKind::SettingsMismatch, grp);
            write_zygote_error_notice_into(&mut s1, "Browser", "exec failed");
            if i % 10 == 0 {
                s2.clear();
                write_zygote_status_json(
                    &mut s2,
                    tables
                        .iter()
                        .enumerate()
                        .map(|(idx, t)| ZygoteGroupStatusView {
                            surface_id: 1001 + idx as u64,
                            table: t,
                        }),
                );
            }
            black_box(s1.len() + s2.len());
        }
    });

    assert_eq!(
        (allocs_group1, allocs_group2, allocs_group3),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations over 10,000 operations"
    );
}

fn bench_abab(
    name: &str,
    iters: usize,
    mut legacy: impl FnMut() -> usize,
    mut opt: impl FnMut() -> usize,
) {
    let (_, base_allocs) = count_allocs(|| black_box(legacy()));
    let (_, opt_allocs) = count_allocs(|| black_box(opt()));

    let run = |f: &mut dyn FnMut() -> usize| -> f64 {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc = acc.wrapping_add(f());
        }
        black_box(acc);
        t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64)
    };

    let a1 = run(&mut legacy);
    let b1 = run(&mut opt);
    let a2 = run(&mut legacy);
    let b2 = run(&mut opt);

    let a_mean = 0.5 * (a1 + a2);
    let b_mean = 0.5 * (b1 + b2);
    let speedup = if b_mean > 0.0 { a_mean / b_mean } else { 0.0 };
    println!(
        "{name}: baseline={a_mean:.3} us ({base_allocs} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_mean:.3} us ({opt_allocs} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
    );
    assert_eq!(opt_allocs, 0, "{name} optimized path must allocate 0 times");
}

#[test]
fn bench_ld_userdrv_zygote_hotpaths_abab() {
    let scale = if cfg!(debug_assertions) { 1 } else { 20 };

    // 1. cranos_ld CLI arg parsing + OK summary line
    let argv = sample_ld_argv();
    let stats = sample_link_stats();
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut in_paths: Vec<&str> = Vec::with_capacity(16);
    let mut lib_dirs: Vec<&str> = Vec::with_capacity(8);
    let mut groups: Vec<Range<usize>> = Vec::with_capacity(4);
    let mut ld_buf = String::with_capacity(320);
    bench_abab(
        "cranos_ld_cli_parse_and_summary",
        1_000 * scale,
        || {
            let p = ref_parse_cli_args(black_box(&argv)).unwrap();
            let line = format!(
                "CRANOS_LD_OK out={} bytes={} entry={:#x} code={} rodata={} data={} bss={} got={} kept={} dropped={} ar={} sha256={}",
                p.output_path,
                143_360usize,
                stats.entry_va,
                stats.code_bytes,
                stats.rodata_bytes,
                stats.data_bytes,
                stats.bss_bytes,
                stats.got_entries,
                stats.sections_kept,
                stats.sections_discarded,
                stats.archive_members_loaded,
                sha,
            );
            line.len() + p.input_paths.len() + p.library_search_dirs.len()
        },
        || {
            let cfg =
                parse_linker_args_into(black_box(&argv), &mut in_paths, &mut lib_dirs, &mut groups)
                    .unwrap();
            write_cranos_ld_ok_line_into(&mut ld_buf, cfg.output_path, 143_360, &stats, sha);
            ld_buf.len() + in_paths.len() + lib_dirs.len()
        },
    );

    // 2. Ring-3 driver IPC replies (vblk + igb + vgpu + usb/pci framing)
    let vblk = VblkInfoView {
        bdf_devid: 0x1042,
        capacity_sectors: 262_144,
        iova_base: 0x2000_0000,
        mapped_bytes: 65_536,
        reads: 120,
        writes: 44,
        flushes: 8,
        total_irqs: 172,
    };
    let igb = IgbInfoView {
        mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x0A],
        link_up: true,
        bdf_devid: 0x10C9,
        iova_base: 0x3000_0000,
        mapped_bytes: 65_536,
        tx_frames: 512,
        rx_frames: 512,
        total_irqs: 1024,
    };
    let vgpu = VgpuInfoView {
        bdf_devid: 0x1050,
        display_w: 1920,
        display_h: 1080,
        num_scanouts: 1,
        frames_rendered: 60,
        active_res_id: 61,
        total_irqs: 360,
    };
    let bulk_hdr = UsbBulkReqHeader {
        ep_addr: 0x02,
        timeout_ms: 25,
    };
    let mut reply_buf = String::with_capacity(256);
    let mut bulk_frame = [0u8; USB_BULK_HDR_LEN + 64];
    bench_abab(
        "userdrv_vblk_igb_vgpu_ipc_replies",
        1_000 * scale,
        || {
            let vblk = black_box(vblk);
            let igb = black_box(igb);
            let vgpu = black_box(vgpu);
            let r1 = format!(
                "VBLK_INFO devid={:#06x} cap_sectors={} iova={:#x} mapped={} reads={} writes={} flushes={} irqs={}",
                vblk.bdf_devid,
                vblk.capacity_sectors,
                vblk.iova_base,
                vblk.mapped_bytes,
                vblk.reads,
                vblk.writes,
                vblk.flushes,
                vblk.total_irqs
            );
            let mac = format!(
                "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                igb.mac[0], igb.mac[1], igb.mac[2], igb.mac[3], igb.mac[4], igb.mac[5]
            );
            let r2 = format!(
                "IGB_INFO mac={mac} link={} devid={:#06x} iova={:#x} mapped={} tx={} rx={} irqs={}",
                u8::from(igb.link_up),
                igb.bdf_devid,
                igb.iova_base,
                igb.mapped_bytes,
                igb.tx_frames,
                igb.rx_frames,
                igb.total_irqs
            );
            let r3 = format!(
                "VGPU_INFO devid={:#06x} display={}x{} scanouts={} frames={} active_res={} irqs={}",
                vgpu.bdf_devid,
                vgpu.display_w,
                vgpu.display_h,
                vgpu.num_scanouts,
                vgpu.frames_rendered,
                vgpu.active_res_id,
                vgpu.total_irqs
            );
            let payload = black_box([0x55u8; 32]);
            let mut bulk = Vec::with_capacity(USB_BULK_HDR_LEN + payload.len());
            bulk.extend_from_slice(&bulk_hdr.encode());
            bulk.extend_from_slice(&payload);
            r1.len() + r2.len() + r3.len() + bulk.len()
        },
        || {
            let vblk = black_box(vblk);
            let igb = black_box(igb);
            let vgpu = black_box(vgpu);
            write_vblk_info_into(&mut reply_buf, &vblk);
            let l1 = reply_buf.len();
            write_igb_info_into(&mut reply_buf, &igb);
            let l2 = reply_buf.len();
            write_vgpu_info_into(&mut reply_buf, &vgpu);
            let l3 = reply_buf.len();
            let n =
                encode_usb_bulk_frame_into(bulk_hdr, &[0x55u8; 32], true, &mut bulk_frame).unwrap();
            l1 + l2 + l3 + n
        },
    );

    // 3. Kernel zygote_bridge event/group log + error/notice formatting
    let group_name = String::from("office-productivity");
    let label_name = String::from("LibreOffice Writer");
    let err_msg = String::from("cgroup memory ceiling exceeded");
    let mut zyg_buf = String::with_capacity(128);
    let mut stack_grp = [0u8; 64];
    bench_abab(
        "zygote_bridge_event_and_error_paths",
        2_000 * scale,
        || {
            let g = black_box(&group_name).clone();
            let e = format!(
                "The shared container '{}' runs with other settings. Close it first.",
                g
            );
            let n = format!(
                "{} did not start: {}",
                black_box(&label_name),
                black_box(&err_msg)
            );
            g.len() + e.len() + n.len()
        },
        || {
            let g = copy_utf8_prefix_into(black_box(&group_name), &mut stack_grp);
            write_zygote_group_err_into(&mut zyg_buf, ZygoteGroupErrKind::SettingsMismatch, g);
            let l1 = zyg_buf.len();
            write_zygote_error_notice_into(
                &mut zyg_buf,
                black_box(&label_name),
                black_box(&err_msg),
            );
            g.len() + l1 + zyg_buf.len()
        },
    );
}
