#![forbid(unsafe_code)]
//! Zero-allocation `#![no_std]` hot-path parsers, wire encoders, and IPC/diagnostic formatters for
//! the native hosted static ELF64 linker (`cranos_ld`), isolated Ring-3 user-space drivers
//! (`driver_probe`, `virtio_blk`, `igb`, `virtio_gpu`), and kernel `zygote_bridge`.

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::driver_sdk::{
    USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN, UsbBulkReqHeader, UsbControlReqHeader,
};
use crate::elf_link::{LinkLayout, LinkStats};
use crate::zygote::{
    SPAWN_FLAG_AUDIO, SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_VENUS, SPAWN_FLAG_WAYLAND, SPAWN_FLAG_WEB,
    SPAWN_FLAG_X11,
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_i64_dec(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_u64_dec(out, v.unsigned_abs());
}

fn push_hex_raw(out: &mut String, mut v: u64, min_digits: usize) {
    let mut buf = [b'0'; 16];
    let mut i = buf.len();
    let mut count = 0usize;
    loop {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
        count += 1;
        if v == 0 && count >= min_digits {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_hex_prefixed(out: &mut String, v: u64, min_digits: usize) {
    out.push_str("0x");
    push_hex_raw(out, v, min_digits);
}

fn push_i64_hex_prefixed(out: &mut String, v: i64, min_digits: usize) {
    push_hex_prefixed(out, v as u64, min_digits);
}

fn push_u8_2x(out: &mut String, v: u8) {
    let bytes = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

/// Fail-closed error returned while parsing `cranos-ld` CLI arguments with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkerArgError<'a> {
    /// Unrecognized `--layout` selector.
    UnknownLayout(&'a str),
    /// `-z execstack` was explicitly passed, violating W^X.
    ExecstackForbidden,
    /// Unrecognized `-z` option.
    UnsupportedZOption(&'a str),
    /// Missing argument following a flag taking a value.
    MissingValue(&'static str),
    /// Nested `--start-group` / `-(` before closing the active group.
    NestedStartGroup,
    /// `--end-group` / `-)` without an open group.
    UnmatchedEndGroup,
    /// Unclosed `--start-group` at end of argv.
    UnclosedStartGroup,
    /// Unsupported `-flavor` / `--flavor` value (only `gnu` is accepted).
    UnsupportedFlavor(&'a str),
    /// Unsupported dynamic or shared-object linking flag.
    DynamicFlagUnsupported(&'a str),
    /// Empty value in `--entry=`.
    EmptyEntry,
    /// Empty value in `--output=`.
    EmptyOutput,
    /// Unrecognized option starting with `-`.
    UnknownFlag(&'a str),
    /// Required `-o` / `--output` flag omitted.
    MissingOutput,
    /// No `.o` or `.rlib`/`.a` input paths supplied.
    NoInputs,
}

/// Scalar configuration extracted from `cranos-ld` CLI arguments without cloning any strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedLinkerConfig<'a> {
    /// Selected ELF64 address-space layout.
    pub layout: LinkLayout,
    /// Entry symbol name (`_start` by default).
    pub entry: &'a str,
    /// Whether dead-section garbage collection is enabled.
    pub gc_sections: bool,
    /// Whether to execute the linked binary immediately on CranOS (`--exec`).
    pub exec_after: bool,
    /// Required output ELF file path.
    pub output_path: &'a str,
}

/// Complete borrowed parse result for `cranos-ld` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedLinkerArgs<'a> {
    /// Parsed scalar options.
    pub config: ParsedLinkerConfig<'a>,
    /// Borrowed input object/archive paths in command-line order.
    pub input_paths: Vec<&'a str>,
    /// Borrowed `-L` / `--library-path` search directories.
    pub library_search_dirs: Vec<&'a str>,
    /// Index ranges inside `input_paths` enclosed by `--start-group` / `--end-group`.
    pub archive_groups: Vec<Range<usize>>,
}

fn parse_layout(val: &str) -> Result<LinkLayout, LinkerArgError<'_>> {
    match val {
        "sandbox" => Ok(LinkLayout::Sandbox),
        "standalone" => Ok(LinkLayout::Standalone),
        "kernel" => Ok(LinkLayout::Kernel),
        other => Err(LinkerArgError::UnknownLayout(other)),
    }
}

fn validate_z_option(opt: &str) -> Result<(), LinkerArgError<'_>> {
    match opt {
        "noexecstack" | "relro" | "now" | "separate-code" => Ok(()),
        "execstack" => Err(LinkerArgError::ExecstackForbidden),
        other => Err(LinkerArgError::UnsupportedZOption(other)),
    }
}

/// Parses `cranos-ld` CLI arguments (skipping `argv[0]`) into caller-reused buffers with zero
/// heap allocations once the caller vectors have capacity.
pub fn parse_linker_args_into<'a, S: AsRef<str>>(
    args: &'a [S],
    input_paths: &mut Vec<&'a str>,
    library_search_dirs: &mut Vec<&'a str>,
    archive_groups: &mut Vec<Range<usize>>,
) -> Result<ParsedLinkerConfig<'a>, LinkerArgError<'a>> {
    input_paths.clear();
    library_search_dirs.clear();
    archive_groups.clear();

    let mut layout = LinkLayout::Standalone;
    let mut entry: &'a str = "_start";
    let mut gc_sections = true;
    let mut exec_after = false;
    let mut output_path: Option<&'a str> = None;
    let mut open_group_start: Option<usize> = None;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_ref();
        match arg {
            "--layout" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or(LinkerArgError::MissingValue("--layout"))?
                    .as_ref();
                layout = parse_layout(v)?;
            }
            "--entry" | "-e" => {
                i += 1;
                entry = args
                    .get(i)
                    .ok_or(LinkerArgError::MissingValue("--entry"))?
                    .as_ref();
            }
            "--no-gc" | "--no-gc-sections" => gc_sections = false,
            "--gc-sections" => gc_sections = true,
            "--exec" => exec_after = true,
            "-o" | "--output" => {
                i += 1;
                output_path = Some(
                    args.get(i)
                        .ok_or(LinkerArgError::MissingValue("-o"))?
                        .as_ref(),
                );
            }
            "--start-group" | "-(" => {
                if open_group_start.is_some() {
                    return Err(LinkerArgError::NestedStartGroup);
                }
                open_group_start = Some(input_paths.len());
            }
            "--end-group" | "-)" => {
                let Some(start) = open_group_start.take() else {
                    return Err(LinkerArgError::UnmatchedEndGroup);
                };
                archive_groups.push(start..input_paths.len());
            }
            "-Bstatic" | "--Bstatic" | "-static" | "--static" | "-nostdlib" | "--strip-debug"
            | "-S" | "--eh-frame-hdr" | "--as-needed" | "--no-as-needed" | "--no-undefined" => {}
            "-flavor" | "--flavor" => {
                i += 1;
                let flavor = args
                    .get(i)
                    .ok_or(LinkerArgError::MissingValue("-flavor"))?
                    .as_ref();
                if flavor != "gnu" {
                    return Err(LinkerArgError::UnsupportedFlavor(flavor));
                }
            }
            "-L" | "--library-path" => {
                i += 1;
                let dir = args
                    .get(i)
                    .ok_or(LinkerArgError::MissingValue("-L"))?
                    .as_ref();
                library_search_dirs.push(dir);
            }
            "-z" => {
                i += 1;
                let opt = args
                    .get(i)
                    .ok_or(LinkerArgError::MissingValue("-z"))?
                    .as_ref();
                validate_z_option(opt)?;
            }
            "-Bdynamic" | "--Bdynamic" | "-shared" | "--shared" | "-pie" | "--pie" => {
                return Err(LinkerArgError::DynamicFlagUnsupported(arg));
            }
            other if other.starts_with("--layout=") => {
                layout = parse_layout(&other["--layout=".len()..])?;
            }
            other if other.starts_with("--entry=") => {
                let v = &other["--entry=".len()..];
                if v.is_empty() {
                    return Err(LinkerArgError::EmptyEntry);
                }
                entry = v;
            }
            other if other.starts_with("--output=") => {
                let v = &other["--output=".len()..];
                if v.is_empty() {
                    return Err(LinkerArgError::EmptyOutput);
                }
                output_path = Some(v);
            }
            other if other.starts_with("-o") && other.len() > 2 => {
                output_path = Some(&other[2..]);
            }
            other if other.starts_with("--flavor=") => {
                let flavor = &other["--flavor=".len()..];
                if flavor != "gnu" {
                    return Err(LinkerArgError::UnsupportedFlavor(flavor));
                }
            }
            other if other.starts_with("--library-path=") => {
                library_search_dirs.push(&other["--library-path=".len()..]);
            }
            other if other.starts_with("-L") && other.len() > 2 => {
                library_search_dirs.push(&other[2..]);
            }
            other if other.starts_with("-z") && other.len() > 2 => {
                validate_z_option(&other[2..])?;
            }
            other if other.starts_with('-') => {
                return Err(LinkerArgError::UnknownFlag(other));
            }
            path => input_paths.push(path),
        }
        i += 1;
    }

    if open_group_start.is_some() {
        return Err(LinkerArgError::UnclosedStartGroup);
    }

    let output_path = output_path.ok_or(LinkerArgError::MissingOutput)?;
    if input_paths.is_empty() {
        return Err(LinkerArgError::NoInputs);
    }

    Ok(ParsedLinkerConfig {
        layout,
        entry,
        gc_sections,
        exec_after,
        output_path,
    })
}

/// Parses `cranos-ld` CLI arguments borrowing all strings directly from `args`.
pub fn parse_linker_args<'a, S: AsRef<str>>(
    args: &'a [S],
) -> Result<ParsedLinkerArgs<'a>, LinkerArgError<'a>> {
    let mut input_paths = Vec::with_capacity(args.len().saturating_sub(1));
    let mut library_search_dirs = Vec::new();
    let mut archive_groups = Vec::new();
    let config = parse_linker_args_into(
        args,
        &mut input_paths,
        &mut library_search_dirs,
        &mut archive_groups,
    )?;
    Ok(ParsedLinkerArgs {
        config,
        input_paths,
        library_search_dirs,
        archive_groups,
    })
}

/// Writes the canonical human-readable `cranos-ld` CLI error string into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_linker_arg_error_into(out: &mut String, err: LinkerArgError<'_>) {
    out.clear();
    match err {
        LinkerArgError::UnknownLayout(v) => {
            out.push_str("unknown --layout '");
            out.push_str(v);
            out.push('\'');
        }
        LinkerArgError::ExecstackForbidden => {
            out.push_str("-z execstack is forbidden: CranOS enforces strict W^X");
        }
        LinkerArgError::UnsupportedZOption(opt) => {
            out.push_str("unsupported -z option '");
            out.push_str(opt);
            out.push('\'');
        }
        LinkerArgError::MissingValue(flag) => {
            out.push_str("missing value after ");
            out.push_str(flag);
        }
        LinkerArgError::NestedStartGroup => {
            out.push_str("nested --start-group is not allowed");
        }
        LinkerArgError::UnmatchedEndGroup => {
            out.push_str("unmatched --end-group without preceding --start-group");
        }
        LinkerArgError::UnclosedStartGroup => {
            out.push_str("unclosed --start-group (missing --end-group)");
        }
        LinkerArgError::UnsupportedFlavor(flavor) => {
            out.push_str("unsupported linker flavor '");
            out.push_str(flavor);
            out.push('\'');
        }
        LinkerArgError::DynamicFlagUnsupported(flag) => {
            out.push_str("dynamic/shared linking flag '");
            out.push_str(flag);
            out.push_str("' is not supported by static cranos-ld");
        }
        LinkerArgError::EmptyEntry => out.push_str("empty value in --entry="),
        LinkerArgError::EmptyOutput => out.push_str("empty value in --output="),
        LinkerArgError::UnknownFlag(flag) => {
            out.push_str("unknown flag '");
            out.push_str(flag);
            out.push('\'');
        }
        LinkerArgError::MissingOutput => out.push_str("missing required -o <output.elf>"),
        LinkerArgError::NoInputs => out.push_str("no input .o or .rlib files specified"),
    }
}

/// Writes the canonical `CRANOS_LD_OK ...` summary line into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_cranos_ld_ok_line_into(
    out: &mut String,
    output_path: &str,
    elf_len: usize,
    stats: &LinkStats,
    sha256_hex: &str,
) {
    out.clear();
    out.push_str("CRANOS_LD_OK out=");
    out.push_str(output_path);
    out.push_str(" bytes=");
    push_u64_dec(out, elf_len as u64);
    out.push_str(" entry=");
    push_hex_prefixed(out, stats.entry_va, 1);
    out.push_str(" code=");
    push_u64_dec(out, stats.code_bytes as u64);
    out.push_str(" rodata=");
    push_u64_dec(out, stats.rodata_bytes as u64);
    out.push_str(" data=");
    push_u64_dec(out, stats.data_bytes as u64);
    out.push_str(" bss=");
    push_u64_dec(out, stats.bss_bytes as u64);
    out.push_str(" got=");
    push_u64_dec(out, stats.got_entries as u64);
    out.push_str(" kept=");
    push_u64_dec(out, stats.sections_kept as u64);
    out.push_str(" dropped=");
    push_u64_dec(out, stats.sections_discarded as u64);
    out.push_str(" ar=");
    push_u64_dec(out, stats.archive_members_loaded as u64);
    out.push_str(" sha256=");
    out.push_str(sha256_hex);
}

/// Encodes a Ring-3 USB control transfer request header plus optional OUT payload into `out` with
/// zero heap allocations. Returns total framed length or `None` if `out` is too small.
pub fn encode_usb_control_frame_into(
    hdr: UsbControlReqHeader,
    data: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let total = USB_CONTROL_HDR_LEN.checked_add(data.len())?;
    if out.len() < total {
        return None;
    }
    out[..USB_CONTROL_HDR_LEN].copy_from_slice(&hdr.encode());
    if (hdr.setup[0] & 0x80) == 0 && !data.is_empty() {
        out[USB_CONTROL_HDR_LEN..total].copy_from_slice(data);
    } else if !data.is_empty() {
        out[USB_CONTROL_HDR_LEN..total].fill(0);
    }
    Some(total)
}

/// Encodes a Ring-3 USB bulk transfer request header plus payload into `out` with zero heap
/// allocations. When `copy_payload` is `false` (bulk IN), the trailing region is zeroed cleanly.
pub fn encode_usb_bulk_frame_into(
    hdr: UsbBulkReqHeader,
    payload: &[u8],
    copy_payload: bool,
    out: &mut [u8],
) -> Option<usize> {
    let total = USB_BULK_HDR_LEN.checked_add(payload.len())?;
    if out.len() < total {
        return None;
    }
    out[..USB_BULK_HDR_LEN].copy_from_slice(&hdr.encode());
    if copy_payload {
        out[USB_BULK_HDR_LEN..total].copy_from_slice(payload);
    } else if !payload.is_empty() {
        out[USB_BULK_HDR_LEN..total].fill(0);
    }
    Some(total)
}

/// Appends a lowercase colon-separated 6-byte Ethernet MAC address (`aa:bb:cc:dd:ee:ff`) into
/// `out` with zero heap allocations once `out` has capacity.
pub fn write_mac_colon_hex_into(out: &mut String, mac: [u8; 6]) {
    for (i, &b) in mac.iter().enumerate() {
        if i > 0 {
            out.push(':');
        }
        push_u8_2x(out, b);
    }
}

/// Writes a Ring-3 driver error reply (`"{tag} rc={rc}"`) into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_drv_rc_err_into(out: &mut String, tag: &str, rc: i32) {
    out.clear();
    out.push_str(tag);
    out.push_str(" rc=");
    push_i64_dec(out, i64::from(rc));
}

/// Snapshot of Ring-3 VirtIO-BLK service metrics for zero-allocation `VBLK_INFO` formatting.
#[derive(Clone, Copy, Debug)]
pub struct VblkInfoView {
    /// PCI vendor/device identifier.
    pub bdf_devid: u16,
    /// Block device capacity in 512-byte sectors.
    pub capacity_sectors: u64,
    /// Base IOVA of the 4 KiB-isolated DMA aperture.
    pub iova_base: u64,
    /// Mapped byte span of the DMA aperture.
    pub mapped_bytes: u64,
    /// Completed sector reads.
    pub reads: u64,
    /// Completed sector writes.
    pub writes: u64,
    /// Completed flush commands.
    pub flushes: u64,
    /// Total observed MSI-X interrupts.
    pub total_irqs: u64,
}

/// Writes `VBLK_INFO ...` into `out` with zero heap allocations once `out` has capacity.
pub fn write_vblk_info_into(out: &mut String, view: &VblkInfoView) {
    out.clear();
    out.push_str("VBLK_INFO devid=");
    push_hex_prefixed(out, u64::from(view.bdf_devid), 4);
    out.push_str(" cap_sectors=");
    push_u64_dec(out, view.capacity_sectors);
    out.push_str(" iova=");
    push_hex_prefixed(out, view.iova_base, 1);
    out.push_str(" mapped=");
    push_u64_dec(out, view.mapped_bytes);
    out.push_str(" reads=");
    push_u64_dec(out, view.reads);
    out.push_str(" writes=");
    push_u64_dec(out, view.writes);
    out.push_str(" flushes=");
    push_u64_dec(out, view.flushes);
    out.push_str(" irqs=");
    push_u64_dec(out, view.total_irqs);
}

/// Writes `VBLK_WRITE_OK lba={lba} bytes={bytes} irqs={irqs}` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_vblk_write_ok_into(out: &mut String, lba: u64, bytes: usize, irqs: u32) {
    out.clear();
    out.push_str("VBLK_WRITE_OK lba=");
    push_u64_dec(out, lba);
    out.push_str(" bytes=");
    push_u64_dec(out, bytes as u64);
    out.push_str(" irqs=");
    push_u64_dec(out, u64::from(irqs));
}

/// Writes `VBLK_FLUSH_OK irqs={irqs}` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_vblk_flush_ok_into(out: &mut String, irqs: u32) {
    out.clear();
    out.push_str("VBLK_FLUSH_OK irqs=");
    push_u64_dec(out, u64::from(irqs));
}

/// Snapshot of Ring-3 Intel 82576 (`igb`) NIC metrics for zero-allocation `IGB_INFO` formatting.
#[derive(Clone, Copy, Debug)]
pub struct IgbInfoView {
    /// Hardware Ethernet MAC address.
    pub mac: [u8; 6],
    /// Whether PHY link is currently up.
    pub link_up: bool,
    /// PCI vendor/device identifier.
    pub bdf_devid: u16,
    /// Base IOVA of the isolated DMA aperture.
    pub iova_base: u64,
    /// Mapped byte span of the DMA aperture.
    pub mapped_bytes: u64,
    /// Transmitted L2 Ethernet frames.
    pub tx_frames: u64,
    /// Received L2 Ethernet frames.
    pub rx_frames: u64,
    /// Total observed PCI MSI interrupts.
    pub total_irqs: u64,
}

/// Writes `IGB_INFO ...` into `out` with zero heap allocations once `out` has capacity.
pub fn write_igb_info_into(out: &mut String, view: &IgbInfoView) {
    out.clear();
    out.push_str("IGB_INFO mac=");
    write_mac_colon_hex_into(out, view.mac);
    out.push_str(" link=");
    out.push(if view.link_up { '1' } else { '0' });
    out.push_str(" devid=");
    push_hex_prefixed(out, u64::from(view.bdf_devid), 4);
    out.push_str(" iova=");
    push_hex_prefixed(out, view.iova_base, 1);
    out.push_str(" mapped=");
    push_u64_dec(out, view.mapped_bytes);
    out.push_str(" tx=");
    push_u64_dec(out, view.tx_frames);
    out.push_str(" rx=");
    push_u64_dec(out, view.rx_frames);
    out.push_str(" irqs=");
    push_u64_dec(out, view.total_irqs);
}

/// Snapshot of Ring-3 VirtIO-GPU service metrics for zero-allocation `VGPU_INFO` formatting.
#[derive(Clone, Copy, Debug)]
pub struct VgpuInfoView {
    /// PCI vendor/device identifier.
    pub bdf_devid: u16,
    /// Active scanout width in pixels.
    pub display_w: u32,
    /// Active scanout height in pixels.
    pub display_h: u32,
    /// Number of reported scanouts.
    pub num_scanouts: u32,
    /// Total rendered frames.
    pub frames_rendered: u64,
    /// Active VirtIO-GPU resource ID.
    pub active_res_id: u32,
    /// Total observed MSI-X interrupts.
    pub total_irqs: u64,
}

/// Writes `VGPU_INFO ...` into `out` with zero heap allocations once `out` has capacity.
pub fn write_vgpu_info_into(out: &mut String, view: &VgpuInfoView) {
    out.clear();
    out.push_str("VGPU_INFO devid=");
    push_hex_prefixed(out, u64::from(view.bdf_devid), 4);
    out.push_str(" display=");
    push_u64_dec(out, u64::from(view.display_w));
    out.push('x');
    push_u64_dec(out, u64::from(view.display_h));
    out.push_str(" scanouts=");
    push_u64_dec(out, u64::from(view.num_scanouts));
    out.push_str(" frames=");
    push_u64_dec(out, view.frames_rendered);
    out.push_str(" active_res=");
    push_u64_dec(out, u64::from(view.active_res_id));
    out.push_str(" irqs=");
    push_u64_dec(out, view.total_irqs);
}

/// Writes `VGPU_RENDER_OK ...` into `out` with zero heap allocations once `out` has capacity.
pub fn write_vgpu_render_ok_into(
    out: &mut String,
    res_id: u32,
    frames_rendered: u64,
    fnv_hash: u64,
    step_irqs: u32,
    total_irqs: u64,
) {
    out.clear();
    out.push_str("VGPU_RENDER_OK res=");
    push_u64_dec(out, u64::from(res_id));
    out.push_str(" frames=");
    push_u64_dec(out, frames_rendered);
    out.push_str(" hash=");
    push_hex_raw(out, fnv_hash, 16);
    out.push_str(" irqs=");
    push_u64_dec(out, u64::from(step_irqs));
    out.push_str(" total_irqs=");
    push_u64_dec(out, total_irqs);
}

/// Writes `"{tag} resp={resp_ty:#x}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_vgpu_hex_resp_into(out: &mut String, tag: &str, resp_ty: u32) {
    out.clear();
    out.push_str(tag);
    out.push_str(" resp=");
    push_hex_prefixed(out, u64::from(resp_ty), 1);
}

/// Writes `SIM_XOR_OK` or `SIM_XOR_ERR` reply text into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_sim_xor_reply_into(out: &mut String, data0: i64, expected: i64, irq: i64) -> bool {
    out.clear();
    let ok = data0 == expected && irq == 1;
    if ok {
        out.push_str("SIM_XOR_OK data0=");
        push_i64_hex_prefixed(out, data0, 8);
        out.push_str(" irq=");
        push_i64_dec(out, irq);
    } else {
        out.push_str("SIM_XOR_ERR data0=");
        push_i64_hex_prefixed(out, data0, 8);
        out.push_str(" expected=");
        push_i64_hex_prefixed(out, expected, 8);
        out.push_str(" irq=");
        push_i64_dec(out, irq);
    }
    ok
}

/// Writes `"{tag} ms={ms}"` (e.g. `SIM_DELAY_OK`, `USB_DELAY_OK`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_drv_delay_ok_into(out: &mut String, tag: &str, ms: u64) {
    out.clear();
    out.push_str(tag);
    out.push_str(" ms=");
    push_u64_dec(out, ms);
}

/// Writes `USB_SVC_PONG vid={:04x} pid={:04x} in={:#04x} out={:#04x}` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_usb_svc_pong_into(
    out: &mut String,
    vendor_id: u16,
    product_id: u16,
    in_ep: u8,
    out_ep: u8,
) {
    out.clear();
    out.push_str("USB_SVC_PONG vid=");
    push_hex_raw(out, u64::from(vendor_id), 4);
    out.push_str(" pid=");
    push_hex_raw(out, u64::from(product_id), 4);
    out.push_str(" in=");
    push_hex_prefixed(out, u64::from(in_ep), 2);
    out.push_str(" out=");
    push_hex_prefixed(out, u64::from(out_ep), 2);
}

/// Writes `USB_ECHO_OK bytes={bytes} text={body}` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_usb_echo_ok_into(out: &mut String, bytes: usize, body: &str) {
    out.clear();
    out.push_str("USB_ECHO_OK bytes=");
    push_u64_dec(out, bytes as u64);
    out.push_str(" text=");
    out.push_str(body);
}

/// Writes `USB_ECHO_ERR rc={rc} received={received} expected={expected} elapsed_ms={elapsed_ms}`
/// into `out` with zero heap allocations once `out` has capacity.
pub fn write_usb_echo_err_into(
    out: &mut String,
    rc: i32,
    received: usize,
    expected: usize,
    elapsed_ms: u64,
) {
    out.clear();
    out.push_str("USB_ECHO_ERR rc=");
    push_i64_dec(out, i64::from(rc));
    out.push_str(" received=");
    push_u64_dec(out, received as u64);
    out.push_str(" expected=");
    push_u64_dec(out, expected as u64);
    out.push_str(" elapsed_ms=");
    push_u64_dec(out, elapsed_ms);
}

/// Writes `PCI_SVC_PONG devid={:#06x} iova={:#x} max={}` into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_pci_svc_pong_into(
    out: &mut String,
    bdf_devid: u16,
    iova_base: u64,
    mapped_bytes: u64,
) {
    out.clear();
    out.push_str("PCI_SVC_PONG devid=");
    push_hex_prefixed(out, u64::from(bdf_devid), 4);
    out.push_str(" iova=");
    push_hex_prefixed(out, iova_base, 1);
    out.push_str(" max=");
    push_u64_dec(out, mapped_bytes);
}

/// Writes `PCI_DMA_OK devid={:#06x} seed={:#04x} bytes={bytes} irqs={irqs}` into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_pci_dma_ok_into(out: &mut String, bdf_devid: u16, seed: u8, bytes: usize, irqs: u32) {
    out.clear();
    out.push_str("PCI_DMA_OK devid=");
    push_hex_prefixed(out, u64::from(bdf_devid), 4);
    out.push_str(" seed=");
    push_hex_prefixed(out, u64::from(seed), 2);
    out.push_str(" bytes=");
    push_u64_dec(out, bytes as u64);
    out.push_str(" irqs=");
    push_u64_dec(out, u64::from(irqs));
}

/// Canonical error variants emitted by kernel `zygote_bridge` group lookups and dispatch checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZygoteGroupErrKind {
    /// No active group matches the requested name.
    Unknown,
    /// More than one active group shares the requested name.
    Ambiguous,
    /// Group is already registered and active.
    AlreadyActive,
    /// Group exists but has not completed `HC_ZYGOTE_HELLO`.
    NotWarm,
    /// Running shared container has incompatible capability settings.
    SettingsMismatch,
}

/// Writes a canonical `zygote_bridge` group error message into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_zygote_group_err_into(out: &mut String, kind: ZygoteGroupErrKind, group: &str) {
    out.clear();
    match kind {
        ZygoteGroupErrKind::Unknown => {
            out.push_str("unknown zygote group '");
            out.push_str(group);
            out.push('\'');
        }
        ZygoteGroupErrKind::Ambiguous => {
            out.push_str("more than one zygote group has the name '");
            out.push_str(group);
            out.push('\'');
        }
        ZygoteGroupErrKind::AlreadyActive => {
            out.push_str("zygote group '");
            out.push_str(group);
            out.push_str("' is already active");
        }
        ZygoteGroupErrKind::NotWarm => {
            out.push_str("zygote group '");
            out.push_str(group);
            out.push_str("' is not warm");
        }
        ZygoteGroupErrKind::SettingsMismatch => {
            out.push_str("The shared container '");
            out.push_str(group);
            out.push_str("' runs with other settings. Close it first.");
        }
    }
}

/// Writes `"{label} did not start: {message}"` into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_zygote_error_notice_into(out: &mut String, label: &str, message: &str) {
    out.clear();
    out.push_str(label);
    out.push_str(" did not start: ");
    out.push_str(message);
}

/// Computes the exact `ZYG1` `CMD_SPAWN` flag bitmask for an application entry.
pub const fn compute_zygote_spawn_flags(
    is_venus: bool,
    is_x11: bool,
    web: bool,
    audio: bool,
    has_home_dir: bool,
) -> u32 {
    let mut flags = 0u32;
    if is_venus {
        flags |= SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS;
    } else if is_x11 {
        flags |= SPAWN_FLAG_X11;
    }
    if web {
        flags |= SPAWN_FLAG_WEB;
    }
    if audio {
        flags |= SPAWN_FLAG_AUDIO;
    }
    if has_home_dir {
        flags |= SPAWN_FLAG_DIR_HOME;
    }
    flags
}

/// Copies the longest UTF-8-valid prefix of `src` that fits into `buf` with zero heap allocations.
pub fn copy_utf8_prefix_into<'a>(src: &str, buf: &'a mut [u8]) -> &'a str {
    let mut len = src.len().min(buf.len());
    while len > 0 && !src.is_char_boundary(len) {
        len -= 1;
    }
    buf[..len].copy_from_slice(&src.as_bytes()[..len]);
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}
