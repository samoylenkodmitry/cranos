#![no_std]
#![no_main]

mod board_key;
mod drivers;
mod elf;
mod paging;
mod pci;
mod slot_ab;
mod uefi;
mod watchdog;

use core::arch::asm;
use core::ffi::c_void;
use core::panic::PanicInfo;

use cranos_boot_info::bad_memory::{self, BadPages};
use cranos_boot_info::board_key::{BoardKey, RETIRE_FILE, Retired};
use cranos_boot_info::{
    BOOT_INFO_MAGIC, BootInfo, FramebufferInfo, KERNEL_STACK_TOP, MemoryKind, MemoryRegion,
    PixelFormat, UefiBootEntry,
    slots::{FirmwareExit, FirmwareRandom, HibernateLocation, LoaderTiming},
};

use uefi::{
    ACPI_10_TABLE_GUID, ACPI_20_TABLE_GUID, ALLOCATE_ADDRESS, ALLOCATE_ANY_PAGES, BY_PROTOCOL,
    BootServices, EFI_ACPI_RECLAIM_MEMORY, EFI_BOOT_SERVICES_CODE, EFI_BOOT_SERVICES_DATA,
    EFI_BUFFER_TOO_SMALL, EFI_CONVENTIONAL_MEMORY, EFI_GLOBAL_VARIABLE_GUID, EFI_LOADER_CODE,
    EFI_LOADER_DATA, EFI_MEMORY_MAPPED_IO, EFI_SUCCESS, FILE_INFO_ID, FILE_MODE_READ,
    FileInfoHeader, FileProtocol, GRAPHICS_OUTPUT_PROTOCOL_GUID, GraphicsOutputProtocol, Handle,
    MemoryDescriptor, RNG_PROTOCOL_GUID, RngProtocol, SIMPLE_FILE_SYSTEM_PROTOCOL_GUID,
    SMBIOS_TABLE_GUID, SMBIOS3_TABLE_GUID, SimpleFileSystemProtocol, Status, SystemTable,
    print_ascii, print_u64,
};

// Embedded higher-half bare-metal kernel ELF (set by scripts/build.sh).
static KERNEL_ELF: &[u8] = include_bytes!(env!("CRANOS_KERNEL_ELF"));

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        unsafe { asm!("hlt") };
    }
}

fn find_firmware_tables(st: &SystemTable) -> (u64, u64) {
    let tables =
        unsafe { core::slice::from_raw_parts(st.configuration_table, st.number_of_table_entries) };
    let mut acpi20 = 0u64;
    let mut acpi10 = 0u64;
    let mut smbios3 = 0u64;
    let mut smbios = 0u64;
    for t in tables {
        if acpi20 == 0 && t.vendor_guid == ACPI_20_TABLE_GUID {
            acpi20 = t.vendor_table as u64;
        } else if acpi10 == 0 && t.vendor_guid == ACPI_10_TABLE_GUID {
            acpi10 = t.vendor_table as u64;
        } else if smbios3 == 0 && t.vendor_guid == SMBIOS3_TABLE_GUID {
            smbios3 = t.vendor_table as u64;
        } else if smbios == 0 && t.vendor_guid == SMBIOS_TABLE_GUID {
            smbios = t.vendor_table as u64;
        }
        if acpi20 != 0 && smbios3 != 0 {
            break;
        }
    }
    (
        if acpi20 != 0 { acpi20 } else { acpi10 },
        if smbios3 != 0 { smbios3 } else { smbios },
    )
}

fn linear_format(info: &uefi::GraphicsOutputModeInformation) -> Option<PixelFormat> {
    match info.pixel_format {
        0 => Some(PixelFormat::Rgbx8),
        1 => Some(PixelFormat::Bgrx8),
        2 => match info.pixel_information {
            [0xff, 0xff00, 0xff0000, _] => Some(PixelFormat::Rgbx8),
            [0xff0000, 0xff00, 0xff, _] => Some(PixelFormat::Bgrx8),
            _ => None,
        },
        _ => None,
    }
}

fn init_gop(bs: &BootServices) -> Result<FramebufferInfo, &'static str> {
    let mut gop_ptr: *mut c_void = core::ptr::null_mut();
    let status = (bs.locate_protocol)(
        &GRAPHICS_OUTPUT_PROTOCOL_GUID,
        core::ptr::null_mut(),
        &mut gop_ptr,
    );
    if status != EFI_SUCCESS || gop_ptr.is_null() {
        return Err("GOP protocol not found");
    }
    let gop = gop_ptr as *mut GraphicsOutputProtocol;
    // Preserve the current mode if it already has the highest score.
    let current = unsafe { (*gop).mode.as_ref() }.ok_or("missing GOP mode")?;
    let preferred = !current.info.is_null()
        && current.size_of_info >= size_of::<uefi::GraphicsOutputModeInformation>()
        && unsafe {
            let info = &*current.info;
            linear_format(info).is_some()
                && (info.horizontal_resolution, info.vertical_resolution) == (1920, 1080)
        };
    let mut best_mode: Option<u32> = None;
    let mut best_score: i64 = -1;

    let queries = if preferred { 0 } else { current.max_mode };
    for m in 0..queries {
        let mut info_size = 0usize;
        let mut info_ptr: *const uefi::GraphicsOutputModeInformation = core::ptr::null();
        let qs = unsafe { ((*gop).query_mode)(gop, m, &mut info_size, &mut info_ptr) };
        if qs != EFI_SUCCESS || info_ptr.is_null() {
            continue;
        }
        // QueryMode returns a separate pool allocation even for modes
        // we cannot use. The current mode above belongs to the firmware.
        let candidate =
            (info_size >= size_of::<uefi::GraphicsOutputModeInformation>()).then(|| {
                let info = unsafe { &*info_ptr };
                (
                    info.horizontal_resolution,
                    info.vertical_resolution,
                    linear_format(info),
                )
            });
        (bs.free_pool)(info_ptr.cast_mut().cast());
        let Some((w, h, Some(_))) = candidate else {
            continue;
        };
        if w < 800 || h < 600 || w > 3840 || h > 2160 {
            continue;
        }
        if (w, h) == (1920, 1080) {
            best_mode = Some(m);
            break;
        }
        let score: i64 = if (w, h) == (1280, 800) || (w, h) == (1280, 720) {
            10_000_000
        } else if (w, h) == (1280, 1024) {
            9_000_000
        } else if (w, h) == (1024, 768) {
            8_000_000
        } else if w <= 2560 && h <= 1600 {
            (w as i64) * (h as i64)
        } else {
            // 4K works as a fallback when no 1080p/1280p mode is exposed.
            1_000_000
        };
        if score > best_score {
            best_score = score;
            best_mode = Some(m);
        }
    }

    if let Some(m) = best_mode {
        let cur = unsafe { (*(*gop).mode).mode };
        if m != cur {
            let _ = unsafe { ((*gop).set_mode)(gop, m) };
        }
    }

    let mode = unsafe { (*gop).mode.as_ref() }.ok_or("missing active GOP mode")?;
    if mode.info.is_null() || mode.size_of_info < size_of::<uefi::GraphicsOutputModeInformation>() {
        return Err("missing active GOP information");
    }
    let info = unsafe { &*mode.info };
    let format = linear_format(info).ok_or("no linear RGB or BGR framebuffer")?;

    Ok(FramebufferInfo {
        phys_addr: mode.frame_buffer_base,
        size: mode.frame_buffer_size as u64,
        width: info.horizontal_resolution,
        height: info.vertical_resolution,
        stride_pixels: info.pixels_per_scan_line,
        format,
    })
}

struct LoadedModel {
    phys_addr: u64,
    size: u64,
    name: [u8; 64],
    name_len: u32,
}

fn ascii_to_utf16(s: &str, out: &mut [u16; 64]) -> *const u16 {
    let len = s.len().min(out.len() - 1);
    for (dst, &b) in out[..len].iter_mut().zip(&s.as_bytes()[..len]) {
        *dst = u16::from(b);
    }
    out[len] = 0;
    out.as_ptr()
}

const HIBERNATE_LOCATION_UTF16: [u16; 18] = uefi::utf16_const("HibernateLocation");
const VENTOY_OS_PARAM_UTF16: [u16; 14] = uefi::utf16_const("VentoyOsParam");
const BOOT_CURRENT_UTF16: [u16; 12] = uefi::utf16_const("BootCurrent");
const BOOT_ORDER_UTF16: [u16; 10] = uefi::utf16_const("BootOrder");

const EFI_CRANOS_DIR_UTF16: [u16; 12] = uefi::utf16_const(r"\EFI\cranos");
const NO_VNC_UTF16: [u16; 7] = uefi::utf16_const("no_vnc");
const AIRGAP_UTF16: [u16; 7] = uefi::utf16_const("airgap");
const ROOT_AIRGAP_UTF16: [u16; 8] = uefi::utf16_const(r"\airgap");
const WATCHDOG_UTF16: [u16; 9] = uefi::utf16_const("watchdog");
const ROOT_WATCHDOG_UTF16: [u16; 10] = uefi::utf16_const(r"\watchdog");
const TRIALWDT_UTF16: [u16; 9] = uefi::utf16_const("TRIALWDT");
const TOKEN_UTF16: [u16; 6] = uefi::utf16_const("token");
const NET_CFG_UTF16: [u16; 8] = uefi::utf16_const("net.cfg");
const MODEL_ROOT_UTF16: [u16; 12] = uefi::utf16_const(r"\model.gguf");
const MODEL_MODELS_UTF16: [u16; 19] = uefi::utf16_const(r"\models\model.gguf");
const MODEL_CRANOS_UTF16: [u16; 19] = uefi::utf16_const(r"\cranos\model.gguf");

fn open_file_ro_u16(dir: *mut FileProtocol, name_u16: &[u16]) -> Option<*mut FileProtocol> {
    let mut file: *mut FileProtocol = core::ptr::null_mut();
    let st = unsafe { ((*dir).open)(dir, &mut file, name_u16.as_ptr(), FILE_MODE_READ, 0) };
    (st == EFI_SUCCESS && !file.is_null()).then_some(file)
}

fn dir_file_exists_u16(dir: *mut FileProtocol, name_u16: &[u16]) -> bool {
    if let Some(file) = open_file_ro_u16(dir, name_u16) {
        unsafe { ((*file).close)(file) };
        true
    } else {
        false
    }
}

fn read_dir_small_file_u16(dir: *mut FileProtocol, name_u16: &[u16], out: &mut [u8]) -> usize {
    let Some(file) = open_file_ro_u16(dir, name_u16) else {
        return 0;
    };
    let mut n = out.len();
    let rd_st = unsafe { ((*file).read)(file, &mut n, out.as_mut_ptr() as *mut c_void) };
    unsafe { ((*file).close)(file) };
    if rd_st == EFI_SUCCESS && n > 0 { n } else { 0 }
}

fn read_dir_small_file(dir: *mut FileProtocol, name: &str, out: &mut [u8]) -> usize {
    let mut u16_name = [0u16; 64];
    let _ = ascii_to_utf16(name, &mut u16_name);
    read_dir_small_file_u16(dir, &u16_name, out)
}

fn try_load_model_from_root(
    bs: &BootServices,
    st: &SystemTable,
    root: *mut FileProtocol,
) -> Option<LoadedModel> {
    const CANDIDATES: &[(&str, &[u16])] = &[
        ("\\model.gguf", &MODEL_ROOT_UTF16),
        ("\\models\\model.gguf", &MODEL_MODELS_UTF16),
        ("\\cranos\\model.gguf", &MODEL_CRANOS_UTF16),
    ];
    for &(cand, cand_u16) in CANDIDATES {
        let Some(file) = open_file_ro_u16(root, cand_u16) else {
            continue;
        };
        let mut info_buf = [0u8; 256];
        let mut info_size = info_buf.len();
        let gi_st = unsafe {
            ((*file).get_info)(
                file,
                &FILE_INFO_ID,
                &mut info_size,
                info_buf.as_mut_ptr() as *mut c_void,
            )
        };
        if gi_st != EFI_SUCCESS {
            unsafe { ((*file).close)(file) };
            continue;
        }
        let file_info =
            unsafe { core::ptr::read_unaligned(info_buf.as_ptr() as *const FileInfoHeader) };
        let file_size = file_info.file_size;
        if file_size == 0 {
            unsafe { ((*file).close)(file) };
            continue;
        }

        print_ascii(st, "[cranos-boot] Loading FAT ");
        print_ascii(st, cand);
        print_ascii(st, " (");
        print_u64(st, file_size / (1024 * 1024));
        print_ascii(st, " MiB)...\n");

        // 2 MiB-aligned allocation for optimal huge-page TLB behavior.
        let align = 2 * 1024 * 1024u64;
        let pages = ((file_size + align + 4095) / 4096) as usize;
        let mut raw_addr = 0u64;
        if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut raw_addr)
            != EFI_SUCCESS
        {
            unsafe { ((*file).close)(file) };
            continue;
        }
        let aligned = (raw_addr + align - 1) & !(align - 1);

        let mut offset = 0usize;
        let mut ok = true;
        while offset < file_size as usize {
            let mut chunk = (file_size as usize - offset).min(16 * 1024 * 1024);
            let rd_st = unsafe {
                ((*file).read)(
                    file,
                    &mut chunk,
                    (aligned as *mut u8).add(offset) as *mut c_void,
                )
            };
            if rd_st != EFI_SUCCESS || chunk == 0 {
                ok = false;
                break;
            }
            offset += chunk;
        }
        unsafe { ((*file).close)(file) };

        if ok {
            let mut name = [0u8; 64];
            let bytes = cand.as_bytes();
            let len = bytes.len().min(64);
            name[..len].copy_from_slice(&bytes[..len]);
            return Some(LoadedModel {
                phys_addr: aligned,
                size: file_size,
                name,
                name_len: len as u32,
            });
        } else {
            let _ = (bs.free_pages)(raw_addr, pages);
        }
    }
    None
}

struct EspConfig {
    watchdog_secs: u32,
    trial_watchdog_secs: u32,
    auth_token: [u8; 64],
    auth_token_len: u32,
    has_static_net: bool,
    airgap_mode: bool,
    vnc_disabled: bool,
    static_ip: [u8; 4],
    static_mask: [u8; 4],
    static_gw: [u8; 4],
    static_dns: [u8; 4],
    /// The keys of the board that a person retired. Each drive can name one.
    retired_keys: [Retired; 4],
    retired_count: usize,
    /// See [`drivers`].
    exit_test: bool,
}

fn parse_ipv4_ascii(s: &str) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut idx = 0usize;
    let mut cur = 0u32;
    let mut digits = 0u32;
    for b in s.trim().bytes() {
        if b.is_ascii_digit() {
            cur = cur * 10 + (b - b'0') as u32;
            digits += 1;
            if cur > 255 || digits > 3 {
                return None;
            }
        } else if b == b'.' {
            if digits == 0 || idx >= 3 {
                return None;
            }
            out[idx] = cur as u8;
            idx += 1;
            cur = 0;
            digits = 0;
        } else {
            return None;
        }
    }
    if idx == 3 && digits > 0 {
        out[3] = cur as u8;
        Some(out)
    } else {
        None
    }
}

fn parse_positive_u32_bytes(buf: &[u8]) -> Option<u32> {
    let mut val = 0u32;
    let mut any_digit = false;
    for &b in buf {
        if b.is_ascii_digit() {
            any_digit = true;
            val = val.saturating_mul(10).saturating_add((b - b'0') as u32);
        } else if any_digit {
            break;
        }
    }
    (any_digit && val > 0).then_some(val)
}

/// Takes the pages of the list from the firmware, so nothing else gets them. `held` gets the ranges
/// that worked. The firmware refuses a page that is already in use. Then it stays with its user.
fn hold_bad_pages(
    bs: &BootServices,
    st: &SystemTable,
    root: *mut FileProtocol,
    modules: u64,
    held: &mut HeldPages,
) {
    let mut raw = [0u8; bad_memory::MAX_BYTES + 1];
    let len = read_dir_small_file(root, bad_memory::FILE, &mut raw);
    if len == 0 {
        return;
    }
    let Some(list) = BadPages::decode(&raw[..len]).filter(|list| list.modules() == modules) else {
        print_ascii(
            st,
            "[cranos-boot] The list of bad memory is damaged or belongs to other modules\n",
        );
        return;
    };
    let mut refused = 0;
    for range in list.ranges() {
        let whole = held.take(bs, *range);
        for page in 0..if whole { 0 } else { range.pages } {
            let one = bad_memory::Range {
                first: range.first + u64::from(page),
                pages: 1,
            };
            refused += u64::from(!held.take(bs, one));
        }
    }
    print_ascii(st, "[cranos-boot] Bad pages: ");
    print_u64(st, u64::from(list.pages()));
    print_ascii(st, ", refused by the firmware: ");
    print_u64(st, refused);
    print_ascii(st, "\n");
}

/// The bad pages that the loader took. A page without a place here stays reserved without a mark.
struct HeldPages {
    ranges: [bad_memory::Range; 2 * bad_memory::MAX_RANGES],
    count: usize,
}

impl HeldPages {
    fn take(&mut self, bs: &BootServices, range: bad_memory::Range) -> bool {
        // Two volumes can hold the same list.
        if self.ranges[..self.count]
            .iter()
            .any(|held| held.start() <= range.start() && range.end() <= held.end())
        {
            return true;
        }
        let mut address = range.start();
        let taken = (bs.allocate_pages)(
            ALLOCATE_ADDRESS,
            EFI_LOADER_DATA,
            range.pages as usize,
            &mut address,
        ) == EFI_SUCCESS;
        if taken && let Some(place) = self.ranges.get_mut(self.count) {
            *place = range;
            self.count += 1;
        }
        taken
    }
}

/// Scans every UEFI SimpleFileSystem volume once (opening each volume and `\EFI\cranos`
/// directory at most once) to load optional headless ESP configuration and any FAT-resident
/// `/model.gguf` payload:
/// - `\EFI\cranos\watchdog` / `\watchdog` (unattended auto-reboot timeout in seconds, clamped 20..=600)
/// - `\EFI\cranos\TRIALWDT` (optional Slot B trial-only timeout in seconds, clamped 4..=600)
/// - `\EFI\cranos\token` (optional HTTP Bearer token for HTTP routes only)
/// - `\EFI\cranos\no_vnc` (presence disables the separate RFB listener)
/// - `\EFI\cranos\net.cfg` (optional static IPv4 fallback: `ip=... mask=... gw=... dns=...`)
/// - `\EFI\cranos\airgap` / `\airgap` (hardened offline bastion mode: disables all NIC initialization)
fn load_esp_config_and_model(
    bs: &BootServices,
    st: &SystemTable,
    modules: u64,
    held: &mut HeldPages,
) -> (EspConfig, Option<LoadedModel>) {
    let mut cfg = EspConfig {
        watchdog_secs: 0,
        trial_watchdog_secs: 0,
        auth_token: [0; 64],
        auth_token_len: 0,
        has_static_net: false,
        airgap_mode: false,
        vnc_disabled: false,
        static_ip: [0; 4],
        static_mask: [255, 255, 255, 0],
        static_gw: [0; 4],
        static_dns: [0; 4],
        retired_keys: [[0; 24]; 4],
        retired_count: 0,
        exit_test: false,
    };
    let mut model: Option<LoadedModel> = None;

    let mut handle_count = 0usize;
    let mut handles: *mut Handle = core::ptr::null_mut();
    let status = (bs.locate_handle_buffer)(
        BY_PROTOCOL,
        &SIMPLE_FILE_SYSTEM_PROTOCOL_GUID,
        core::ptr::null(),
        &mut handle_count,
        &mut handles,
    );
    if status != EFI_SUCCESS || handles.is_null() || handle_count == 0 {
        return (cfg, None);
    }

    let mut saw_watchdog = false;
    let mut saw_trial_wdt = false;
    let mut saw_token = false;
    let mut saw_net_cfg = false;

    let handle_slice = unsafe { core::slice::from_raw_parts(handles, handle_count) };
    for &h in handle_slice {
        let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
        if (bs.handle_protocol)(h, &SIMPLE_FILE_SYSTEM_PROTOCOL_GUID, &mut sfs_ptr) != EFI_SUCCESS {
            continue;
        }
        let sfs = sfs_ptr as *mut SimpleFileSystemProtocol;
        let mut root: *mut FileProtocol = core::ptr::null_mut();
        if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != EFI_SUCCESS || root.is_null() {
            continue;
        }

        hold_bad_pages(bs, st, root, modules, held);
        let cranos_dir = open_file_ro_u16(root, &EFI_CRANOS_DIR_UTF16);
        if let Some(dir) = cranos_dir {
            cfg.exit_test |= drivers::test_wanted_in(dir);
        }

        if let Some(dir) = cranos_dir
            && let Some(file) = cfg.retired_keys.get_mut(cfg.retired_count)
            && read_dir_small_file(dir, RETIRE_FILE, file) == file.len()
        {
            cfg.retired_count += 1;
        }

        if !cfg.vnc_disabled
            && let Some(dir) = cranos_dir
            && dir_file_exists_u16(dir, &NO_VNC_UTF16)
        {
            cfg.vnc_disabled = true;
        }

        if !cfg.airgap_mode
            && (cranos_dir.is_some_and(|dir| dir_file_exists_u16(dir, &AIRGAP_UTF16))
                || dir_file_exists_u16(root, &ROOT_AIRGAP_UTF16))
        {
            cfg.airgap_mode = true;
            print_ascii(
                st,
                "[cranos-boot] AIR-GAP MODE enabled (network hardware will remain disabled)\n",
            );
        }

        if !saw_watchdog {
            let mut wbuf = [0u8; 32];
            let wn = cranos_dir
                .map(|dir| read_dir_small_file_u16(dir, &WATCHDOG_UTF16, &mut wbuf))
                .filter(|&n| n > 0)
                .unwrap_or_else(|| read_dir_small_file_u16(root, &ROOT_WATCHDOG_UTF16, &mut wbuf));
            if wn > 0 {
                saw_watchdog = true;
                if let Some(val) = parse_positive_u32_bytes(&wbuf[..wn]) {
                    cfg.watchdog_secs =
                        cranos_boot_info::watchdog::clamp_explicit_watchdog_secs(val);
                    print_ascii(st, "[cranos-boot] Unattended watchdog: ");
                    print_u64(st, cfg.watchdog_secs as u64);
                    print_ascii(st, "s\n");
                }
            }
        }

        if !saw_trial_wdt && let Some(dir) = cranos_dir {
            let mut tbuf = [0u8; 32];
            let tn = read_dir_small_file_u16(dir, &TRIALWDT_UTF16, &mut tbuf);
            if tn > 0 {
                saw_trial_wdt = true;
                if let Some(val) = parse_positive_u32_bytes(&tbuf[..tn]) {
                    cfg.trial_watchdog_secs =
                        cranos_boot_info::watchdog::clamp_trial_watchdog_secs(val);
                }
            }
        }

        if !saw_token && let Some(dir) = cranos_dir {
            let mut tbuf = [0u8; 64];
            let tn = read_dir_small_file_u16(dir, &TOKEN_UTF16, &mut tbuf);
            if tn > 0 {
                saw_token = true;
                if let Ok(s) = core::str::from_utf8(&tbuf[..tn]) {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        let len = trimmed.len().min(cfg.auth_token.len());
                        cfg.auth_token[..len].copy_from_slice(&trimmed.as_bytes()[..len]);
                        cfg.auth_token_len = len as u32;
                        print_ascii(st, "[cranos-boot] HTTP Bearer auth token loaded from ESP\n");
                    }
                }
            }
        }

        if !saw_net_cfg && let Some(dir) = cranos_dir {
            let mut nbuf = [0u8; 256];
            let nn = read_dir_small_file_u16(dir, &NET_CFG_UTF16, &mut nbuf);
            if nn > 0 {
                saw_net_cfg = true;
                if let Ok(s) = core::str::from_utf8(&nbuf[..nn]) {
                    for part in s.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
                        if let Some((k, v)) = part.split_once('=')
                            && let Some(ip) = parse_ipv4_ascii(v)
                        {
                            if k.eq_ignore_ascii_case("ip") {
                                cfg.static_ip = ip;
                                cfg.has_static_net = true;
                            } else if k.eq_ignore_ascii_case("mask") {
                                cfg.static_mask = ip;
                            } else if k.eq_ignore_ascii_case("gw")
                                || k.eq_ignore_ascii_case("gateway")
                            {
                                cfg.static_gw = ip;
                            } else if k.eq_ignore_ascii_case("dns") {
                                cfg.static_dns = ip;
                            }
                        }
                    }
                    if cfg.has_static_net {
                        print_ascii(
                            st,
                            "[cranos-boot] Static IPv4 fallback loaded from \\EFI\\cranos\\net.cfg\n",
                        );
                    }
                }
            }
        }

        if let Some(dir) = cranos_dir {
            unsafe { ((*dir).close)(dir) };
        }

        if model.is_none() {
            model = try_load_model_from_root(bs, st, root);
        }

        unsafe { ((*root).close)(root) };
    }
    let _ = (bs.free_pool)(handles as *mut c_void);

    (cfg, model)
}

const VENTOY_GUID: crate::uefi::Guid = crate::uefi::Guid {
    data1: 0x7777_2020,
    data2: 0x2e77,
    data3: 0x6576,
    data4: [0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74],
};

const SYSTEMD_GUID: crate::uefi::Guid = crate::uefi::Guid {
    data1: 0x8cf2_644b,
    data2: 0x4b0b,
    data3: 0x428f,
    data4: [0x93, 0x87, 0x6d, 0x87, 0x60, 0x50, 0xdc, 0x67],
};

/// Reads the place of a Linux system that sleeps on a disk.
fn hibernate_location(st: &SystemTable) -> HibernateLocation {
    if st.runtime_services.is_null() {
        return HibernateLocation::NONE;
    }
    let rt = unsafe { &*st.runtime_services };
    let mut text = [0u8; 2048];
    let mut len = text.len();
    let status = (rt.get_variable)(
        HIBERNATE_LOCATION_UTF16.as_ptr(),
        &SYSTEMD_GUID,
        &mut 0,
        &mut len,
        text.as_mut_ptr() as *mut c_void,
    );
    match status {
        EFI_SUCCESS => HibernateLocation::new(&text[..len.min(text.len())]),
        EFI_BUFFER_TOO_SMALL => HibernateLocation::new(&[]),
        _ => HibernateLocation::NONE,
    }
}

/// Asks the random generator of the firmware.
fn firmware_random(bs: &BootServices) -> FirmwareRandom {
    let mut found: *mut c_void = core::ptr::null_mut();
    if (bs.locate_protocol)(&RNG_PROTOCOL_GUID, core::ptr::null_mut(), &mut found) != EFI_SUCCESS
        || found.is_null()
    {
        return FirmwareRandom::NONE;
    }
    let generator = found as *mut RngProtocol;
    let mut bytes = [0; 64];
    // SAFETY: the firmware gave this protocol, and the buffer has the named length.
    let status = unsafe {
        ((*generator).get_rng)(
            generator,
            core::ptr::null(),
            bytes.len(),
            bytes.as_mut_ptr(),
        )
    };
    if status == EFI_SUCCESS {
        FirmwareRandom::new(bytes)
    } else {
        FirmwareRandom::NONE
    }
}

/// Captures Ventoy's `VentoyOsParam` UEFI variable and its referenced `ventoy_image_location`
/// disk-extent table into `EFI_LOADER_DATA` pages before `ExitBootServices`.
fn collect_ventoy_os_param(bs: &BootServices, st: &SystemTable) -> (u64, u32, u64, u32) {
    if st.runtime_services.is_null() {
        return (0, 0, 0, 0);
    }
    let rt = unsafe { &*st.runtime_services };
    let mut raw = [0u8; 512];
    let mut sz = raw.len();
    let mut attr = 0u32;
    let status = (rt.get_variable)(
        VENTOY_OS_PARAM_UTF16.as_ptr(),
        &VENTOY_GUID,
        &mut attr,
        &mut sz,
        raw.as_mut_ptr() as *mut c_void,
    );
    if status != EFI_SUCCESS || sz != 512 {
        return (0, 0, 0, 0);
    }
    let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    if sum != 0 {
        return (0, 0, 0, 0);
    }
    let mut param_phys = 0u64;
    if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, 1, &mut param_phys) != EFI_SUCCESS {
        return (0, 0, 0, 0);
    }
    unsafe {
        core::ptr::copy_nonoverlapping(raw.as_ptr(), param_phys as *mut u8, 512);
    }
    let loc_src = u64::from_le_bytes([
        raw[437], raw[438], raw[439], raw[440], raw[441], raw[442], raw[443], raw[444],
    ]);
    let loc_len = u32::from_le_bytes([raw[445], raw[446], raw[447], raw[448]]);
    let mut loc_phys = 0u64;
    let mut saved_loc_len = 0u32;
    if loc_src != 0 && (28..=262_144).contains(&loc_len) {
        let pages = (loc_len as usize).div_ceil(4096);
        if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut loc_phys)
            == EFI_SUCCESS
        {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    loc_src as *const u8,
                    loc_phys as *mut u8,
                    loc_len as usize,
                );
            }
            saved_loc_len = loc_len;
        }
    }
    print_ascii(st, "[cranos-boot] VentoyOsParam captured (loc_len=");
    print_u64(st, saved_loc_len as u64);
    print_ascii(st, ")\r\n");
    (param_phys, 512, loc_phys, saved_loc_len)
}

/// Reads UEFI `BootCurrent`, `BootOrder`, and `BootXXXX` labels via Runtime Services before
/// `ExitBootServices` so the kernel can list boot targets cleanly without touching firmware later.
fn collect_uefi_boot_entries(bs: &BootServices, st: &SystemTable) -> (u16, u64, u32) {
    if st.runtime_services.is_null() {
        return (0, 0, 0);
    }
    let rt = unsafe { &*st.runtime_services };
    let mut boot_current = 0u16;
    let mut cur_sz = 2usize;
    let mut attr = 0u32;
    let _ = (rt.get_variable)(
        BOOT_CURRENT_UTF16.as_ptr(),
        &EFI_GLOBAL_VARIABLE_GUID,
        &mut attr,
        &mut cur_sz,
        &mut boot_current as *mut u16 as *mut c_void,
    );

    let mut order = [0u16; 32];
    let mut order_sz = core::mem::size_of_val(&order);
    let st_order = (rt.get_variable)(
        BOOT_ORDER_UTF16.as_ptr(),
        &EFI_GLOBAL_VARIABLE_GUID,
        &mut attr,
        &mut order_sz,
        order.as_mut_ptr() as *mut c_void,
    );
    if st_order != EFI_SUCCESS || order_sz < 2 {
        return (boot_current, 0, 0);
    }

    let mut entries_phys = 0u64;
    if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, 1, &mut entries_phys) != EFI_SUCCESS
    {
        return (boot_current, 0, 0);
    }
    let out = unsafe { core::slice::from_raw_parts_mut(entries_phys as *mut UefiBootEntry, 32) };
    out.fill(UefiBootEntry::ZERO);

    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let order_cnt = (order_sz / 2).min(32);
    let mut count = 0u32;
    let mut opt_buf = [0u8; 256];
    let mut var_u16: [u16; 9] = [
        b'B' as u16,
        b'o' as u16,
        b'o' as u16,
        b't' as u16,
        0,
        0,
        0,
        0,
        0,
    ];
    for &id in &order[..order_cnt] {
        var_u16[4] = HEX[((id >> 12) & 0xF) as usize] as u16;
        var_u16[5] = HEX[((id >> 8) & 0xF) as usize] as u16;
        var_u16[6] = HEX[((id >> 4) & 0xF) as usize] as u16;
        var_u16[7] = HEX[(id & 0xF) as usize] as u16;

        let mut sz = opt_buf.len();
        let st_v = (rt.get_variable)(
            var_u16.as_ptr(),
            &EFI_GLOBAL_VARIABLE_GUID,
            &mut attr,
            &mut sz,
            opt_buf.as_mut_ptr() as *mut c_void,
        );
        if st_v != EFI_SUCCESS || sz < 8 {
            continue;
        }
        let attrs = u32::from_le_bytes([opt_buf[0], opt_buf[1], opt_buf[2], opt_buf[3]]);
        let mut entry = UefiBootEntry::ZERO;
        entry.id = id;
        entry.active = u8::from((attrs & 1) != 0);
        // EFI_LOAD_OPTION: Attributes(4) + FilePathListLength(2) + UTF-16LE Description
        let mut nlen = 0usize;
        for &pair in opt_buf[6..sz].as_chunks::<2>().0 {
            if nlen >= entry.name.len() {
                break;
            }
            let ch = u16::from_le_bytes(pair);
            if ch == 0 {
                break;
            }
            entry.name[nlen] = if (0x20..=0x7E).contains(&ch) {
                ch as u8
            } else {
                b'?'
            };
            nlen += 1;
        }
        entry.name_len = nlen as u8;
        out[count as usize] = entry;
        count += 1;
    }

    (boot_current, entries_phys, count)
}

fn enable_sse_avx() {
    unsafe {
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !((1 << 2) | (1 << 3)); // Clear EM and TS
        cr0 |= 1 << 1; // Set MP
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 10); // OSFXSR | OSXMMEXCPT

        let cpuid1 = core::arch::x86_64::__cpuid(1);
        let has_xsave = (cpuid1.ecx & (1 << 26)) != 0;
        let has_avx = (cpuid1.ecx & (1 << 28)) != 0;
        if has_xsave {
            cr4 |= 1 << 18; // OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        if has_xsave && has_avx {
            let mut eax: u32;
            let mut edx: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") eax,
                out("edx") edx,
                options(nomem, nostack)
            );
            eax |= 0x7; // x87 + SSE + AVX
            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") eax,
                in("edx") edx,
                options(nomem, nostack)
            );
        }
    }
}

fn classify_efi_mem(ty: u32) -> MemoryKind {
    match ty {
        EFI_CONVENTIONAL_MEMORY => MemoryKind::Usable,
        EFI_BOOT_SERVICES_CODE | EFI_BOOT_SERVICES_DATA => MemoryKind::BootReclaimable,
        EFI_ACPI_RECLAIM_MEMORY => MemoryKind::AcpiReclaimable,
        EFI_MEMORY_MAPPED_IO => MemoryKind::Mmio,
        // The kernel, the page tables and the other pages that the loader took for CranOS.
        EFI_LOADER_CODE | EFI_LOADER_DATA => MemoryKind::Kernel,
        _ => MemoryKind::Reserved,
    }
}

#[unsafe(no_mangle)]
pub extern "efiapi" fn efi_main(image_handle: Handle, system_table: *mut SystemTable) -> Status {
    let loader = cranos_boot_info::timing::stamp();
    let st = unsafe { &*system_table };
    let bs = unsafe { &*st.boot_services };

    // Disable the 5-minute UEFI watchdog immediately.
    let _ = (bs.set_watchdog_timer)(0, 0, 0, core::ptr::null());
    print_ascii(st, "[cranos-boot]\n");

    let fb = match init_gop(bs) {
        Ok(fb) => fb,
        Err(msg) => {
            print_ascii(st, "[cranos-boot] FATAL GOP: ");
            print_ascii(st, msg);
            print_ascii(st, "\n");
            loop {
                unsafe { asm!("hlt") };
            }
        }
    };
    let gop_tsc = cranos_boot_info::timing::stamp();

    let (acpi_rsdp, smbios_addr) = find_firmware_tables(st);
    let uefi_rt_addr = st.runtime_services as u64;
    // Keep FAT32 USB `/model.gguf` support for standalone USB boot sticks;
    // NVMe ext4 models are discovered & loaded on demand by cranos-kernel's
    // bare-metal PCIe NVMe driver and Model Chooser UI so boot completes in < 1s!
    let mut held = HeldPages {
        ranges: [bad_memory::Range { first: 0, pages: 0 }; 2 * bad_memory::MAX_RANGES],
        count: 0,
    };
    let modules = unsafe { bad_memory::modules(smbios_addr) };
    let (esp_cfg, model) = load_esp_config_and_model(bs, st, modules, &mut held);
    let esp_tsc = cranos_boot_info::timing::stamp();
    let (boot_current, boot_entries_ptr, boot_entries_len) = collect_uefi_boot_entries(bs, st);
    let (ventoy_os_param_addr, ventoy_os_param_len, ventoy_img_loc_addr, ventoy_img_loc_len) =
        collect_ventoy_os_param(bs, st);
    let hibernate_location = hibernate_location(st);
    let firmware_random = firmware_random(bs);
    let board_key = board_key::obtain(bs, st, &esp_cfg.retired_keys[..esp_cfg.retired_count]);
    use cranos_boot_info::slots::{BootInfoV2, BootUpdate, RECOVERY};
    let device = slot_ab::boot_device(bs, image_handle);
    let esp_guid = device
        .and_then(|d| slot_ab::esp_guid(bs, d))
        .unwrap_or_default();
    let selected = device.and_then(|d| slot_ab::select(bs, st, d));
    let (kernel, active_slot, update) = selected.unwrap_or_else(|| {
        let kernel = elf::load_kernel_elf(bs, KERNEL_ELF).unwrap_or_else(|msg| {
            print_ascii(st, "[cranos-boot] FATAL ELF: ");
            print_ascii(st, msg);
            loop {
                unsafe { asm!("hlt") };
            }
        });
        let hash = *include_bytes!(concat!(env!("OUT_DIR"), "/recovery.sha256"));
        (kernel, RECOVERY, BootUpdate::verified(0, hash))
    });
    let kernel_tsc = cranos_boot_info::timing::stamp();
    let trial_watchdog_secs = if update.trial_boot != 0 {
        let secs = if esp_cfg.trial_watchdog_secs > 0 {
            esp_cfg.trial_watchdog_secs
        } else {
            cranos_boot_info::watchdog::DEFAULT_TRIAL_WATCHDOG_SECS
        };
        print_ascii(st, "[cranos-boot] Slot B trial safety watchdog armed: ");
        print_u64(st, secs as u64);
        print_ascii(st, "s\n");
        secs
    } else {
        0
    };
    let effective_watchdog_secs = cranos_boot_info::watchdog::WatchdogPolicy::new(
        esp_cfg.watchdog_secs,
        trial_watchdog_secs,
        update.trial_boot != 0,
    )
    .effective_secs();
    let mut hw_wdt = watchdog::discover();
    if let Some(ref mut wdt) = hw_wdt {
        print_ascii(st, "[cranos-boot] Hardware watchdog i6300esb detected\n");
        if let Ok(status) = watchdog::probe(wdt)
            && status.fired_prev
        {
            print_ascii(
                st,
                "[cranos-boot] Hardware watchdog i6300esb: previous timeout reset detected\n",
            );
        }
    }
    let (pci_tag, pci_roots) = pci::roots(bs);

    // Batch BootInfo, copied MemoryRegion table, and UEFI memory map scratch into one
    // contiguous EFI_LOADER_DATA page allocation before building page tables.
    let max_regions = 1024usize;
    let regions_pages = (max_regions * core::mem::size_of::<MemoryRegion>() + 4095) / 4096;
    let mmap_buf_pages = 32usize; // 128 KiB
    let total_scratch_pages = 1 + regions_pages + mmap_buf_pages;
    let mut scratch_phys = 0u64;
    if (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        total_scratch_pages,
        &mut scratch_phys,
    ) != EFI_SUCCESS
    {
        loop {
            unsafe { asm!("hlt") };
        }
    }
    let boot_info_phys = scratch_phys;
    let regions_phys = boot_info_phys + 4096;
    let mmap_buf_phys = regions_phys + (regions_pages as u64) * 4096;

    // Only probe max physical address via GetMemoryMap when 1 GiB pages are unavailable
    // (1 GiB huge-page identity mapping always covers the full 512 GiB slot 0).
    let mut max_phys = fb.phys_addr.saturating_add(fb.size);
    if let Some(wdt) = hw_wdt {
        let wdt_end = wdt.mmio_base.saturating_add(4096);
        if wdt_end > max_phys {
            max_phys = wdt_end;
        }
    }
    if !paging::cpu_supports_1gib_pages() {
        let mut probe_size = mmap_buf_pages * 4096;
        let mut probe_key = 0usize;
        let mut desc_size = 0usize;
        let mut desc_ver = 0u32;
        if (bs.get_memory_map)(
            &mut probe_size,
            mmap_buf_phys as *mut MemoryDescriptor,
            &mut probe_key,
            &mut desc_size,
            &mut desc_ver,
        ) == EFI_SUCCESS
            && desc_size > 0
        {
            let count = probe_size / desc_size;
            for i in 0..count {
                let d = unsafe {
                    &*((mmap_buf_phys as *const u8).add(i * desc_size) as *const MemoryDescriptor)
                };
                let end = d.physical_start.saturating_add(d.number_of_pages * 4096);
                if end > max_phys {
                    max_phys = end;
                }
            }
        }
    }

    let pt = match paging::build_page_tables(bs, &kernel, max_phys) {
        Ok(pt) => pt,
        Err(msg) => {
            print_ascii(st, "[cranos-boot] FATAL PAGING: ");
            print_ascii(st, msg);
            print_ascii(st, "\n");
            loop {
                unsafe { asm!("hlt") };
            }
        }
    };
    let paging_tsc = cranos_boot_info::timing::stamp();

    // Arm the hardware watchdog right before ExitBootServices so any hang during exit,
    // page-table switch, or early candidate kernel boot triggers an automatic hardware reset.
    if effective_watchdog_secs > 0
        && let Some(ref mut wdt) = hw_wdt
    {
        match watchdog::arm(wdt, effective_watchdog_secs) {
            Ok(_) => {
                print_ascii(st, "[cranos-boot] Hardware watchdog i6300esb armed: ");
                print_u64(st, effective_watchdog_secs as u64);
                print_ascii(st, "s\n");
            }
            Err(_) => {
                print_ascii(st, "[cranos-boot] Hardware watchdog i6300esb arm failed\n");
            }
        }
    }

    let mut firmware_exit = FirmwareExit::begin();
    if esp_cfg.exit_test {
        print_ascii(
            st,
            "[cranos-boot] The test of the power-on stops the drivers of the firmware\n",
        );
        drivers::stop(bs, &mut firmware_exit);
    }

    // Final GetMemoryMap + ExitBootServices retry loop (no allocations inside!).
    let mut region_count: usize;
    loop {
        let mut map_size = mmap_buf_pages * 4096;
        let mut map_key = 0usize;
        let mut dsize = 0usize;
        let mut dver = 0u32;
        let st_map = (bs.get_memory_map)(
            &mut map_size,
            mmap_buf_phys as *mut MemoryDescriptor,
            &mut map_key,
            &mut dsize,
            &mut dver,
        );
        if st_map == EFI_BUFFER_TOO_SMALL || st_map != EFI_SUCCESS || dsize == 0 {
            loop {
                unsafe { asm!("hlt") };
            }
        }

        let entries = map_size / dsize;
        let out_regions = unsafe {
            core::slice::from_raw_parts_mut(regions_phys as *mut MemoryRegion, max_regions)
        };
        region_count = 0;
        for i in 0..entries {
            if region_count >= max_regions {
                break;
            }
            let d = unsafe {
                &*((mmap_buf_phys as *const u8).add(i * dsize) as *const MemoryDescriptor)
            };
            let len = d.number_of_pages * 4096;
            if len == 0 {
                continue;
            }
            let kind = classify_efi_mem(d.ty);
            if region_count > 0 {
                let prev = &mut out_regions[region_count - 1];
                if prev.kind == kind && prev.start + prev.len == d.physical_start {
                    prev.len += len;
                    continue;
                }
            }
            out_regions[region_count] = MemoryRegion {
                start: d.physical_start,
                len,
                kind,
                note: 0,
            };
            region_count += 1;
        }

        let before = cranos_boot_info::timing::stamp();
        let exit_st = (bs.exit_boot_services)(image_handle, map_key);
        firmware_exit.call(cranos_boot_info::timing::stamp() - before);
        if exit_st == EFI_SUCCESS {
            break;
        }
    }

    let map =
        unsafe { core::slice::from_raw_parts_mut(regions_phys as *mut MemoryRegion, max_regions) };
    region_count = bad_memory::mark(map, region_count, &held.ranges[..held.count]);

    let exit = cranos_boot_info::timing::stamp();
    // Boot services are gone; we own the machine bare-metal from this instruction on.
    unsafe { asm!("cli", options(nomem, nostack)) };

    let (model_phys, model_size, model_name, model_name_len) = match model {
        Some(m) => (m.phys_addr, m.size, m.name, m.name_len),
        None => (0, 0, [0u8; 64], 0),
    };

    unsafe {
        let prefix = BootInfo {
            magic: BOOT_INFO_MAGIC,
            fb,
            memory_map_ptr: regions_phys,
            memory_map_len: region_count as u64,
            acpi_rsdp_addr: acpi_rsdp,
            kernel_phys_base: kernel.phys_base,
            kernel_size: kernel.size,
            pml4_phys_addr: pt.pml4_phys,
            model_phys_addr: model_phys,
            model_size,
            model_name,
            model_name_len,
            trial_watchdog_tagged: cranos_boot_info::watchdog::encode_trial_watchdog_word(
                trial_watchdog_secs,
            ),
            has_1gib_pages: u8::from(pt.has_1gib_pages),
            has_static_net: u8::from(esp_cfg.has_static_net),
            airgap_mode: u8::from(esp_cfg.airgap_mode),
            active_slot,
            boot_current,
            vnc_disabled: u16::from(esp_cfg.vnc_disabled),
            watchdog_secs: esp_cfg.watchdog_secs,
            smbios_addr,
            uefi_runtime_services: uefi_rt_addr,
            boot_entries_ptr,
            boot_entries_len,
            auth_token_len: esp_cfg.auth_token_len,
            auth_token: esp_cfg.auth_token,
            static_ip: esp_cfg.static_ip,
            static_mask: esp_cfg.static_mask,
            static_gw: esp_cfg.static_gw,
            static_dns: esp_cfg.static_dns,
            ventoy_os_param_addr,
            ventoy_os_param_len,
            ventoy_img_loc_len,
            ventoy_img_loc_addr,
        };
        let boot_info = boot_info_phys as *mut BootInfoV2;
        boot_info.write(BootInfoV2 {
            prefix,
            update,
            esp_guid,
            hibernate_location,
            firmware_random,
            board_key: BoardKey::NONE,
            loader_timing: LoaderTiming::new(
                loader, gop_tsc, esp_tsc, kernel_tsc, paging_tsc, exit,
            ),
            firmware_exit,
        });
        board_key.move_to(&mut (*boot_info).board_key);
    }

    enable_sse_avx();

    // Switch CR3 to our 1 GiB / 2 MiB huge-page table, pivot to the 1 MiB
    // higher-half kernel stack (aligned to 16n+8 to match `call` entry ABI),
    // and jump to kernel_main(boot_info_phys) in System V x86_64 ABI.
    unsafe {
        asm!(
            "mov cr3, {cr3}",
            "mov rsp, {stack}",
            "xor rbp, rbp",
            // The compiler can put an unconstrained entry operand in RBP,
            // which we have just cleared. Reserve the jump register explicitly.
            "jmp rax",
            cr3 = in(reg) pt.pml4_phys,
            stack = in(reg) KERNEL_STACK_TOP - 8,
            in("rax") kernel.entry_virt,
            in("rdi") boot_info_phys,
            in("rsi") cranos_boot_info::timing::TIMING_V2,
            in("rdx") loader,
            in("rcx") exit,
            in("r8") pci_tag,
            in("r9") pci_roots,
            options(noreturn)
        );
    }
}
