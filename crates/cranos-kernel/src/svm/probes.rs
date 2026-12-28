use alloc::string::String;
use alloc::vec::Vec;

use crate::mem;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    LongModeProbeJsonView, PciProbeJsonView, VenusProbeJsonView, VirtioProbeJsonView,
    WindowProbeJsonView, write_long_mode_probe_json_into, write_pci_passthrough_probe_json_into,
    write_venus_probe_json_into, write_virtio_probe_json_into, write_window_probe_json_into,
};

use super::guest_run::*;
use super::hw::*;
use super::hypercalls::*;
use super::vm_exec::*;

/// Runs a disposable 64-bit guest that paints a `64x64` RGBA8 app window in shared RAM,
/// presents it via `HC_WINDOW_PRESENT`, polls an injected input event via `HC_WINDOW_POLL_EVENT`,
/// checks that an out-of-bounds surface GPA is rejected (`u64::MAX`), and exits via `HC_SHUTDOWN`.
pub fn run_window_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const TEST_EVENT: u64 = 0x0001_0000_0000_0041;
    #[rustfmt::skip]
    const CODE: &[u8] = &[
        // Fill 64x64 = 4096 pixels at GPA 0x0010_0000 with [32, 160, 240, 255].
        0xBF, 0x00, 0x00, 0x10, 0x00,
        0xB8, 0x20, 0xA0, 0xF0, 0xFF,
        0xB9, 0x00, 0x10, 0x00, 0x00,
        0xFC,
        0xF3, 0xAB,
        // Paint 32x32 center box (x=16..48, y=16..48) with [240, 180, 48, 255].
        0xBF, 0x40, 0x10, 0x10, 0x00,
        0xB8, 0xF0, 0xB4, 0x30, 0xFF,
        0xBE, 0x20, 0x00, 0x00, 0x00,
        0xB9, 0x20, 0x00, 0x00, 0x00,
        0xF3, 0xAB,
        0x81, 0xC7, 0x80, 0x00, 0x00, 0x00,
        0xFF, 0xCE,
        0x75, 0xEF,
        // Valid HC_WINDOW_PRESENT (0xC4A0_0001) -> r8 = 0.
        0xB8, 0x01, 0x00, 0xA0, 0xC4,
        0xBB, 0x00, 0x00, 0x10, 0x00,
        0x48, 0xB9, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
        0xBA, 0x00, 0x01, 0x00, 0x00,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC0,
        // HC_WINDOW_POLL_EVENT (0xC4A0_0002) -> r9 = TEST_EVENT.
        0xB8, 0x02, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC1,
        // Out-of-bounds HC_WINDOW_PRESENT (GPA 8 MiB > 4 MiB RAM) -> r10 = u64::MAX.
        0xB8, 0x01, 0x00, 0xA0, 0xC4,
        0xBB, 0x00, 0x00, 0x80, 0x00,
        0x48, 0xB9, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
        0xBA, 0x00, 0x01, 0x00, 0x00,
        0x0F, 0x01, 0xD9,
        0x49, 0x89, 0xC2,
        // Probe virtio-mmio v2 registers at GPA 0xD000_0000 via trapped VMEXIT_NPF.
        0xBF, 0x00, 0x00, 0x00, 0xD0,
        0x44, 0x8B, 0x1F,
        0x44, 0x8B, 0x67, 0x0C,
        0xC7, 0x47, 0x70, 0x01, 0x00, 0x00, 0x00,
        // HC_SHUTDOWN (0xC4A0_0003).
        0xB8, 0x03, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0xF4,
    ];
    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: CODE,
                input_events: &[TEST_EVENT],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 64,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| map_virtio_mmio_guest_2m(gbase),
            |_, _| {},
        )
    }?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let corner = r.window_rgba.get(0..4).unwrap_or(&[0; 4]);
    let center_off = (32 * 64 + 32) * 4;
    let center = r
        .window_rgba
        .get(center_off..center_off + 4)
        .unwrap_or(&[0; 4]);
    let hash = crate::nvgpu_3d::fnv1a64(&r.window_rgba);
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.window_presents == 1
        && r.window_rejected == 1
        && r.window_w == 64
        && r.window_h == 64
        && r.guest_r8 == 0
        && r.guest_r9 == TEST_EVENT
        && r.guest_r10 == u64::MAX
        && r.guest_r11 == 0x7472_6976
        && r.guest_r12 == 0x4352_414E
        && r.virtio_status == 1
        && r.mmio_exits == 3
        && corner == [32, 160, 240, 255]
        && center == [240, 180, 48, 255]
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_window_probe_json_into(
        &mut out,
        &WindowProbeJsonView {
            ok,
            window_w: r.window_w,
            window_h: r.window_h,
            window_presents: r.window_presents,
            window_rejected: r.window_rejected,
            present_rc: r.guest_r8,
            polled_event: r.guest_r9,
            oob_rejected: r.guest_r10 == u64::MAX,
            virtio_magic: r.guest_r11,
            virtio_vendor: r.guest_r12,
            virtio_status: r.virtio_status,
            mmio_exits: r.mmio_exits,
            corner,
            center,
            hash,
            arena_bytes_after,
        },
    );
    Ok(out)
}

pub(super) unsafe fn map_virtio_mmio_guest_2m(gbase: u64) {
    let base = crate::svm_mmio::VIRTIO_MMIO_BASE;
    unsafe {
        wr_u64(gbase, 0x3000 + 3 * 8, 0x7000 | 0x03);
        let idx = ((base - 0xC000_0000) >> 21) as usize;
        wr_u64(gbase, 0x7000 + idx * 8, base | 0x83);
    }
}

/// Runs a disposable 4 MiB AMD `SVM` guest exercising `virtio-mmio` v2 split virtqueues on
/// `virtio-console` (`0xD000_0000` RX queue 0 + TX queue 1) and read-only `virtio-blk`
/// (`0xD000_1000` sector read + read-only write rejection + interrupt acknowledge).
pub fn run_virtio_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const TX_MSG: &[u8] = b"VIRTIO_CON_OK\n";
    const RX_MSG: &[u8] = b"HOST_RX";
    const BLK_SIG: &[u8] = b"CRANOS_BLK_OK_512!";

    let mut disk = alloc::vec![0u8; 1024];
    disk[512..512 + BLK_SIG.len()].copy_from_slice(BLK_SIG);

    let mut code = Vec::with_capacity(256);
    let mov_edi = |c: &mut Vec<u8>, v: u32| {
        c.push(0xBF);
        c.extend_from_slice(&v.to_le_bytes());
    };
    let wr_mmio = |c: &mut Vec<u8>, off: u32, val: u32| {
        c.extend_from_slice(&[0xC7, 0x87]);
        c.extend_from_slice(&off.to_le_bytes());
        c.extend_from_slice(&val.to_le_bytes());
    };
    let rd_mmio = |c: &mut Vec<u8>, reg: u8, off: u32| {
        c.extend_from_slice(&[0x44, 0x8B, 0x80 | ((reg - 8) << 3) | 7]);
        c.extend_from_slice(&off.to_le_bytes());
    };

    // Configure virtio-console (0xD000_0000): RX queue 0 + TX queue 1.
    mov_edi(&mut code, crate::svm_mmio::VIRTIO_MMIO_BASE as u32);
    wr_mmio(&mut code, 0x70, 0);
    wr_mmio(&mut code, 0x70, 15);
    wr_mmio(&mut code, 0x30, 0);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x24000);
    wr_mmio(&mut code, 0x90, 0x25000);
    wr_mmio(&mut code, 0xA0, 0x26000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 0);
    wr_mmio(&mut code, 0x30, 1);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x20000);
    wr_mmio(&mut code, 0x90, 0x21000);
    wr_mmio(&mut code, 0xA0, 0x22000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 1);
    rd_mmio(&mut code, 8, 0x60);
    wr_mmio(&mut code, 0x64, 1);

    // Configure read-only virtio-blk (0xD000_1000): queue 0 with sector 1 read + write reject.
    mov_edi(&mut code, crate::svm_mmio::VIRTIO_BLK_MMIO_BASE as u32);
    rd_mmio(&mut code, 9, 0x08);
    rd_mmio(&mut code, 10, 0x100);
    wr_mmio(&mut code, 0x70, 0);
    wr_mmio(&mut code, 0x70, 15);
    wr_mmio(&mut code, 0x30, 0);
    wr_mmio(&mut code, 0x38, 16);
    wr_mmio(&mut code, 0x80, 0x30000);
    wr_mmio(&mut code, 0x90, 0x31000);
    wr_mmio(&mut code, 0xA0, 0x32000);
    wr_mmio(&mut code, 0x44, 1);
    wr_mmio(&mut code, 0x50, 0);
    rd_mmio(&mut code, 11, 0x60);
    wr_mmio(&mut code, 0x64, 1);
    rd_mmio(&mut code, 12, 0x60);
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4]);

    let write_desc =
        |gbase: u64, table: u64, idx: u64, addr: u64, len: u32, flags: u16, next: u16| unsafe {
            let off = (table + idx * 16) as usize;
            wr_u64(gbase, off, addr);
            wr_u32(gbase, off + 8, len);
            wr_u16(gbase, off + 12, flags);
            wr_u16(gbase, off + 14, next);
        };

    let mut rx_used = 0u16;
    let mut tx_used = 0u16;
    let mut blk_used = 0u16;
    let mut rx_got = [0u8; RX_MSG.len()];
    let mut blk_got = [0u8; BLK_SIG.len()];
    let mut blk_st_in = 0xFFu8;
    let mut blk_st_out = 0xFFu8;

    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: &code,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&disk),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: RX_MSG,
                max_exits: 128,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| {
                map_virtio_mmio_guest_2m(gbase);
                core::ptr::write_bytes((gbase + 0x20000) as *mut u8, 0, 0x18000);
                // Console TX descriptor (queue 1).
                core::ptr::copy_nonoverlapping(
                    TX_MSG.as_ptr(),
                    (gbase + 0x23000) as *mut u8,
                    TX_MSG.len(),
                );
                write_desc(gbase, 0x20000, 0, 0x23000, TX_MSG.len() as u32, 0, 0);
                wr_u16(gbase, 0x21002, 1);
                // Console RX descriptor (queue 0).
                write_desc(gbase, 0x24000, 0, 0x27000, 16, 2, 0);
                wr_u16(gbase, 0x25002, 1);
                // Block IN request for sector 1 (head 0).
                wr_u32(gbase, 0x33000, 0);
                wr_u64(gbase, 0x33008, 1);
                wr_u8(gbase, 0x35000, 0xFF);
                write_desc(gbase, 0x30000, 0, 0x33000, 16, 1, 1);
                write_desc(gbase, 0x30000, 1, 0x34000, 512, 3, 2);
                write_desc(gbase, 0x30000, 2, 0x35000, 1, 2, 0);
                // Block OUT request for sector 0 (head 3, must return UNSUPP = 2).
                wr_u32(gbase, 0x33040, 1);
                wr_u64(gbase, 0x33048, 0);
                wr_u8(gbase, 0x35001, 0xFF);
                write_desc(gbase, 0x30000, 3, 0x33040, 16, 1, 4);
                write_desc(gbase, 0x30000, 4, 0x34200, 512, 1, 5);
                write_desc(gbase, 0x30000, 5, 0x35001, 1, 2, 0);
                wr_u16(gbase, 0x31004, 0);
                wr_u16(gbase, 0x31006, 3);
                wr_u16(gbase, 0x31002, 2);
            },
            |gbase, _| {
                tx_used = core::ptr::read_volatile((gbase + 0x22002) as *const u16);
                rx_used = core::ptr::read_volatile((gbase + 0x26002) as *const u16);
                blk_used = core::ptr::read_volatile((gbase + 0x32002) as *const u16);
                core::ptr::copy_nonoverlapping(
                    (gbase + 0x27000) as *const u8,
                    rx_got.as_mut_ptr(),
                    rx_got.len(),
                );
                core::ptr::copy_nonoverlapping(
                    (gbase + 0x34000) as *const u8,
                    blk_got.as_mut_ptr(),
                    blk_got.len(),
                );
                blk_st_in = core::ptr::read_volatile((gbase + 0x35000) as *const u8);
                blk_st_out = core::ptr::read_volatile((gbase + 0x35001) as *const u8);
            },
        )
    }?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.virtio_console_out == TX_MSG
        && rx_got == RX_MSG
        && blk_got == BLK_SIG
        && rx_used == 1
        && tx_used == 1
        && blk_used == 2
        && blk_st_in == 0
        && blk_st_out == 2
        && r.virtio_blk_reads == 1
        && r.virtio_blk_writes_rejected == 1
        && r.virtio_notifies == 3
        && r.guest_r8 == 1
        && r.guest_r9 == 2
        && r.guest_r10 == 2
        && r.guest_r11 == 1
        && r.guest_r12 == 0
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_virtio_probe_json_into(
        &mut out,
        &VirtioProbeJsonView {
            ok,
            console_tx: &r.virtio_console_out,
            console_rx: &rx_got,
            blk_sig: &blk_got,
            rx_used,
            tx_used,
            blk_used,
            blk_status_in: blk_st_in,
            blk_status_out: blk_st_out,
            blk_dev_id: r.guest_r9,
            blk_sectors: r.guest_r10,
            blk_reads: r.virtio_blk_reads,
            blk_writes_rejected: r.virtio_blk_writes_rejected,
            con_irq: r.guest_r8,
            blk_irq_before: r.guest_r11,
            blk_irq_after: r.guest_r12,
            mmio_exits: r.mmio_exits,
            notifies: r.virtio_notifies,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a 64-bit long-mode guest inside a disposable 4 MiB upper-arena slice that writes
/// `"CRANOS64_OK\n"` to emulated `COM1` (`0x3F8`), paints a signature RGBA8 pixel into shared
/// guest RAM at GPA `0x0010_0000`, returns `0xC4A0_0064` via `vmmcall`, and verifies 100% RAM reclaim.
pub fn run_long_mode_probe() -> Result<String, String> {
    let baseline = mem::vm_arena_used_bytes();
    const CODE: [u8; 54] = [
        0x48, 0xC7, 0xC6, 0x40, 0x80, 0x00, 0x00, 0xAC, 0x84, 0xC0, 0x74, 0x14, 0x88, 0xC1, 0x66,
        0xBA, 0xFD, 0x03, 0xEC, 0xA8, 0x20, 0x74, 0xF7, 0x66, 0xBA, 0xF8, 0x03, 0x88, 0xC8, 0xEE,
        0xEB, 0xE7, 0x48, 0xC7, 0xC7, 0x00, 0x00, 0x10, 0x00, 0xC7, 0x07, 0x66, 0xCC, 0x33, 0xFF,
        0xB8, 0x64, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4,
    ];
    const MSG: &[u8] = b"CRANOS64_OK\n\0";
    let mut img = [0u8; 0x60];
    img[..CODE.len()].copy_from_slice(&CODE);
    img[0x40..0x40 + MSG.len()].copy_from_slice(MSG);

    let r = run_guest_64(4, 0x8000, 0x8000, 0, &img, 256)?;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let serial = core::str::from_utf8(&r.serial_out).unwrap_or("");
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.guest_rax == 0xC4A0_0064
        && serial == "CRANOS64_OK\n"
        && r.io_exits == 24
        && r.shared_px == [0x66, 0xCC, 0x33, 0xFF]
        && r.arena_bytes_during == (4 << 20)
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(384);
    write_long_mode_probe_json_into(
        &mut out,
        &LongModeProbeJsonView {
            ok,
            exit_code: r.exit_code,
            guest_rax: r.guest_rax,
            guest_rip: r.guest_rip,
            total_exits: r.total_exits,
            io_exits: r.io_exits,
            serial,
            shared_px: r.shared_px,
            arena_mib_during: r.arena_bytes_during >> 20,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a disposable 4 MiB AMD `SVM` guest with a synthetic RAM-backed PCIe GPU (`00:01.0`,
/// `10de:1f14`, 64 KiB BAR0 + MSI-X table at `+0x2000`) verifying live Type-1 `0xCF8`/`0xCFC`
/// enumeration, AMD `MSR 0xC001_0058` + virtual ECAM (`0xF800_0000`), dynamic [`crate::npt::NptTable`]
/// BAR mapping & relocation diffs, native NPT reads outside the 4 KiB MSI-X trap hole, isolated
/// virtual MSI-X programming (leaving backing host MSI-X bytes untouched), and shared-page forwarding.
pub fn run_pci_passthrough_probe() -> Result<String, String> {
    use alloc::alloc::{Layout, alloc_zeroed};
    use alloc::boxed::Box;
    use cranos_runtime::pci_passthrough::{
        BarKind, BarSpec, MsixCapSpec, PCI_CAP_ID_MSIX, PassthroughFuncSpec, PciAddress,
    };

    #[repr(C, align(65536))]
    struct SynthBar64K([u8; 65536]);

    let baseline = mem::vm_arena_used_bytes();
    let ptr = unsafe { alloc_zeroed(Layout::new::<SynthBar64K>()) as *mut SynthBar64K };
    if ptr.is_null() {
        return Err(String::from("alloc synthetic 64 KiB PCI BAR failed"));
    }
    let mut bar_backing = unsafe { Box::from_raw(ptr) };
    bar_backing.0[0x0000..0x0004].copy_from_slice(&0x10DE_1F14u32.to_le_bytes());
    bar_backing.0[0x2000..0x2004].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    bar_backing.0[0x2800..0x2804].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    let host_bar_pa = (&bar_backing.0 as *const [u8; 65536]) as u64;

    const MSIX_CAP_OFF: u8 = 0x68;
    let mut cfg = [0u8; 256];
    cfg[0x00..0x02].copy_from_slice(&0x10DEu16.to_le_bytes());
    cfg[0x02..0x04].copy_from_slice(&0x1F14u16.to_le_bytes());
    cfg[0x06..0x08].copy_from_slice(&(1u16 << 4).to_le_bytes()); // Capabilities List
    cfg[0x0B] = 0x03; // Display controller
    cfg[0x10..0x14].copy_from_slice(&(0xF300_0000u32 | 0x4).to_le_bytes()); // 64-bit Mem BAR0 lo
    cfg[0x14..0x18].copy_from_slice(&0u32.to_le_bytes()); // 64-bit Mem BAR0 hi
    cfg[0x34] = MSIX_CAP_OFF;
    cfg[MSIX_CAP_OFF as usize] = PCI_CAP_ID_MSIX;
    cfg[MSIX_CAP_OFF as usize + 1] = 0;
    cfg[MSIX_CAP_OFF as usize + 2..MSIX_CAP_OFF as usize + 4].copy_from_slice(&3u16.to_le_bytes()); // 4 entries
    cfg[MSIX_CAP_OFF as usize + 4..MSIX_CAP_OFF as usize + 8]
        .copy_from_slice(&0x2000u32.to_le_bytes());
    cfg[MSIX_CAP_OFF as usize + 8..MSIX_CAP_OFF as usize + 12]
        .copy_from_slice(&0x3000u32.to_le_bytes());

    let spec = PassthroughFuncSpec {
        guest_dev: 1,
        guest_func: 0,
        host_addr: PciAddress::new(7, 0, 0).expect("valid host PCI address"),
        vendor_id: 0x10DE,
        device_id: 0x1F14,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0,
        class_code: 0x03,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x1F14,
        interrupt_pin: 1,
        bars: alloc::vec![BarSpec {
            index: 0,
            kind: BarKind::Mem64 {
                prefetchable: false
            },
            host_base: host_bar_pa,
            size: 65536,
        }],
        rom: None,
        msi: None,
        msix: Some(MsixCapSpec {
            cap_offset: MSIX_CAP_OFF,
            table_size: 4,
            table_bar: 0,
            table_offset: 0x2000,
            pba_bar: 0,
            pba_offset: 0x3000,
        }),
        config_snapshot: cfg,
    };

    #[rustfmt::skip]
    const CODE: &[u8] = &[
        // 1. Type-1 PCI read 00:00.0 reg 0 -> r8d (expect 0x1480_1022)
        0x66, 0xBA, 0xF8, 0x0C,
        0xB8, 0x00, 0x00, 0x00, 0x80,
        0xEF,
        0x66, 0xBA, 0xFC, 0x0C,
        0xED,
        0x41, 0x89, 0xC0,
        // 2. Type-1 PCI read 00:01.0 reg 0 -> r9d (expect 0x1F14_10DE)
        0x66, 0xBA, 0xF8, 0x0C,
        0xB8, 0x00, 0x08, 0x00, 0x80,
        0xEF,
        0x66, 0xBA, 0xFC, 0x0C,
        0xED,
        0x41, 0x89, 0xC1,
        // 3. RDMSR 0xC001_0058 (virtual ECAM base) -> r10d (expect 0xF800_0001)
        0xB9, 0x58, 0x00, 0x01, 0xC0,
        0x0F, 0x32,
        0x41, 0x89, 0xC2,
        // 4. ECAM read 00:01.0 reg 0 at 0xF800_8000 -> r11d (expect 0x1F14_10DE)
        0xBF, 0x00, 0x80, 0x00, 0xF8,
        0x44, 0x8B, 0x1F,
        // 5. Program 64-bit BAR0 guest base to 0x0000_0000_F300_0000 and enable Mem+BusMaster (0x0006)
        0xC7, 0x47, 0x10, 0x00, 0x00, 0x00, 0xF3,
        0xC7, 0x47, 0x14, 0x00, 0x00, 0x00, 0x00,
        0x66, 0xC7, 0x47, 0x04, 0x06, 0x00,
        // 6. Native NPT read BAR0[0] at 0xF300_0000 -> r12d (expect 0x10DE_1F14)
        0xBE, 0x00, 0x00, 0x00, 0xF3,
        0x44, 0x8B, 0x26,
        // 7. Trapped MSI-X read BAR0[0x2000] -> [0x0010_0000] (expect 0, NOT 0xDEAD_BEEF)
        0x8B, 0x86, 0x00, 0x20, 0x00, 0x00,
        0xBB, 0x00, 0x00, 0x10, 0x00,
        0x89, 0x03,
        // 8. Program virtual MSI-X entry 0 (addr=0xFEE0_0000, vec=0x45, unmasked) + enable MSI-X
        0xC7, 0x86, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0xE0, 0xFE,
        0xC7, 0x86, 0x08, 0x20, 0x00, 0x00, 0x45, 0x00, 0x00, 0x00,
        0xC7, 0x86, 0x0C, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x66, 0xC7, 0x47, 0x6A, 0x00, 0x80,
        // 9. Shared-page non-MSI-X read BAR0[0x2800] -> [0x0010_0004] (expect 0xCAFE_BABE)
        0x8B, 0x86, 0x00, 0x28, 0x00, 0x00,
        0x89, 0x43, 0x04,
        // 10. Relocate BAR0 via ECAM to 0xF310_0000 and read [0xF310_0000] natively -> [0x0010_0008]
        0xC7, 0x47, 0x10, 0x00, 0x00, 0x10, 0xF3,
        0xBE, 0x00, 0x00, 0x10, 0xF3,
        0x8B, 0x06,
        0x89, 0x43, 0x08,
        // 11. HC_SHUTDOWN (0xC4A0_0003)
        0xB8, 0x03, 0x00, 0xA0, 0xC4,
        0x0F, 0x01, 0xD9,
        0xF4,
    ];

    let mut msix_initial = u32::MAX;
    let mut shared_reg = 0u32;
    let mut relocated_sig = 0u32;

    let spec2 = spec.clone();
    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: CODE,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 128,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: Some(PciPassthroughMode::Synthetic(alloc::vec![spec])),
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |gbase, _| {
                // Identity-map guest 2 MiB windows covering BAR0 (0xF300_0000..0xF320_0000) and ECAM (0xF800_0000).
                wr_u64(gbase, 0x3000 + 3 * 8, 0x7000 | 0x03);
                let idx_bar = ((0xF300_0000u64 - 0xC000_0000u64) >> 21) as usize;
                let idx_ecam =
                    ((crate::pci_passthrough::VIRTUAL_ECAM_BASE - 0xC000_0000u64) >> 21) as usize;
                wr_u64(gbase, 0x7000 + idx_bar * 8, 0xF300_0000u64 | 0x83);
                wr_u64(
                    gbase,
                    0x7000 + idx_ecam * 8,
                    crate::pci_passthrough::VIRTUAL_ECAM_BASE | 0x83,
                );
            },
            |gbase, _| {
                msix_initial = core::ptr::read_volatile((gbase + SHARED_FB_GPA) as *const u32);
                shared_reg = core::ptr::read_volatile((gbase + SHARED_FB_GPA + 4) as *const u32);
                relocated_sig = core::ptr::read_volatile((gbase + SHARED_FB_GPA + 8) as *const u32);
            },
        )
    }?;

    // Exercise NPT PD/PDPT reclamation across distinct 1 GiB / 512 GiB BAR relocations AND
    // interrupt slot reconfiguration while pending bits are latched.
    let npt_reclaim_ok;
    let mut irq_reconfig_ok = false;
    let mut npt_pages_peak = 0usize;
    let npt_pages_after_teardown;
    {
        use cranos_runtime::pci_passthrough::AccessWidth;
        let dummy_ram = DisposableGuestRam::allocate(4 << 20)?;
        let mut npt =
            crate::npt::NptTable::new_guest_ram(dummy_ram.phys_base, dummy_ram.size_bytes)?;
        let ram_pages = npt.table_page_count();
        let mut rt = crate::pci_passthrough::GpuPassthroughRuntime::new_synthetic(
            alloc::vec![spec2],
            dummy_ram.size_bytes as u64,
            &mut npt,
            || {},
        )?;
        let ecam = crate::pci_passthrough::VIRTUAL_ECAM_BASE + 0x8000;
        // Enable Mem + BusMaster.
        rt.mmio_write(ecam + 0x04, AccessWidth::Word, 0x0006, &mut npt, || {})?;
        let mut first_reloc_pages = None;
        let mut bounded_reloc = true;
        // Relocate across 6 distinct 1 GiB regions (including a separate 512 GiB PML4 entry).
        for &gpa in &[
            0x0000_0001_0000_0000u64,
            0x0000_0001_4000_0000u64,
            0x0000_0001_8000_0000u64,
            0x0000_0001_C000_0000u64,
            0x0000_0002_0000_0000u64,
            0x0000_0080_0000_0000u64,
        ] {
            rt.mmio_write(ecam + 0x10, AccessWidth::Dword, gpa as u32, &mut npt, || {})?;
            rt.mmio_write(
                ecam + 0x14,
                AccessWidth::Dword,
                (gpa >> 32) as u32,
                &mut npt,
                || {},
            )?;
            let count = npt.table_page_count();
            npt_pages_peak = npt_pages_peak.max(count);
            if gpa < 0x0000_0080_0000_0000 {
                if let Some(prev) = first_reloc_pages {
                    if count != prev {
                        bounded_reloc = false;
                    }
                } else {
                    first_reloc_pages = Some(count);
                }
            }
        }
        // Program MSI-X entries 0 (vec 0x45) and 1 (vec 0x46) unmasked, enable MSI-X.
        let bar = 0x0000_0080_0000_0000u64 + 0x2000;
        for (entry, vec) in [(0u64, 0x45u32), (1u64, 0x46u32)] {
            rt.mmio_write(
                bar + entry * 16,
                AccessWidth::Dword,
                0xFEE0_0000,
                &mut npt,
                || {},
            )?;
            rt.mmio_write(
                bar + entry * 16 + 8,
                AccessWidth::Dword,
                vec,
                &mut npt,
                || {},
            )?;
            rt.mmio_write(
                bar + entry * 16 + 12,
                AccessWidth::Dword,
                0,
                &mut npt,
                || {},
            )?;
        }
        rt.mmio_write(ecam + 0x6A, AccessWidth::Word, 0x8000, &mut npt, || {})?;
        let slot0 = rt.msix_slot(0, 0);
        let slot1 = rt.msix_slot(0, 1);
        if let (Some(s0), Some(s1)) = (slot0, slot1) {
            // Latch pending interrupts on BOTH slot0 (0x45) and slot1 (0x46).
            rt.latch_synthetic_msi_slot(s0);
            rt.latch_synthetic_msi_slot(s1);
            // Mask entry 0 and enable entry 2 (vec 0x47), reusing s0 while s1 stays pinned.
            rt.mmio_write(bar + 12, AccessWidth::Dword, 1, &mut npt, || {})?;
            rt.mmio_write(bar + 32, AccessWidth::Dword, 0xFEE0_0000, &mut npt, || {})?;
            rt.mmio_write(bar + 40, AccessWidth::Dword, 0x47, &mut npt, || {})?;
            rt.mmio_write(bar + 44, AccessWidth::Dword, 0, &mut npt, || {})?;
            let slot1_after = rt.msix_slot(0, 1);
            let slot2_after = rt.msix_slot(0, 2);
            let first = rt.peek_pending_guest_vector();
            if let Some(v) = first {
                rt.ack_delivered_guest_vector(v);
            }
            let second = rt.peek_pending_guest_vector();
            // Now fire entry 2's slot AFTER reconfiguration and verify 0x47 delivers cleanly.
            let mut after_fire = None;
            if let Some(s2) = slot2_after {
                rt.latch_synthetic_msi_slot(s2);
                after_fire = rt.peek_pending_guest_vector();
                if let Some(v) = after_fire {
                    rt.ack_delivered_guest_vector(v);
                }
            }
            irq_reconfig_ok = slot1_after == Some(s1)
                && slot2_after == Some(s0)
                && first == Some(0x46)
                && second.is_none()
                && after_fire == Some(0x47);
        }
        rt.teardown(&mut npt, || {});
        npt_pages_after_teardown = npt.table_page_count();
        npt_reclaim_ok = bounded_reloc && npt_pages_after_teardown == ram_pages;
        drop(rt);
        drop(npt);
        drop(dummy_ram);
    }

    let host_msix_sentinel = u32::from_le_bytes([
        bar_backing.0[0x2000],
        bar_backing.0[0x2001],
        bar_backing.0[0x2002],
        bar_backing.0[0x2003],
    ]);
    drop(bar_backing);
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = r.exit_code == VMEXIT_VMMCALL
        && r.guest_r8 == 0x1480_1022
        && r.guest_r9 == 0x1F14_10DE
        && r.guest_r10 == crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
        && r.guest_r11 == 0x1F14_10DE
        && r.guest_r12 == 0x10DE_1F14
        && msix_initial == 0
        && shared_reg == 0xCAFE_BABE
        && relocated_sig == 0x10DE_1F14
        && host_msix_sentinel == 0xDEAD_BEEF
        && r.pci_msix_vector0 == Some(0x45)
        && r.pci_npt_syncs >= 2
        && r.pci_msix_traps >= 5
        && npt_reclaim_ok
        && irq_reconfig_ok
        && arena_bytes_after == baseline;
    let mut out = String::with_capacity(512);
    write_pci_passthrough_probe_json_into(
        &mut out,
        &PciProbeJsonView {
            ok,
            host_bridge: r.guest_r8,
            gpu_id_io: r.guest_r9,
            ecam_msr: r.guest_r10,
            gpu_id_ecam: r.guest_r11,
            bar0_sig: r.guest_r12,
            msix_initial,
            shared_reg,
            relocated_sig,
            host_msix_sentinel,
            msix_vector0: r.pci_msix_vector0.unwrap_or(0),
            npt_syncs: r.pci_npt_syncs,
            msix_traps: r.pci_msix_traps,
            npt_reclaim_ok,
            npt_pages_peak,
            npt_pages_after_teardown,
            irq_reconfig_ok,
            arena_bytes_after,
        },
    );
    Ok(out)
}

/// Runs a live nested-SVM end-to-end VirtIO-GPU 1.2 Venus (`capset 4`) + `SHM` + dynamic AMD NPT
/// probe: boots a 64-bit guest with `0xD000_3000` (`venus_queue`) + dynamic `NptTable`, maps a
/// 16 KiB host-visible blob into guest `SHM` (`0x4_0000_0000`), verifies zero-copy hardware AMD
/// NPT reads/writes directly through `0x4_0000_0000`, unmaps the blob with two-phase revocation
/// (`OP_CONFIRM_REVOCATION`), and verifies 100% arena reclamation.
pub fn run_venus_probe() -> Result<String, String> {
    use cranos_runtime::gpu_protocol::{
        Frame, FrameDecoder, FrameHeader, Opcode, ServiceBackingRegions, WireStatus,
    };
    use cranos_runtime::gpu_service::{ShmWindow, VENUS_GUEST_FEATURES, VIRTIO_GPU_CAPSET_VENUS};
    use cranos_runtime::npt_plan::PAGE_4K;
    use cranos_runtime::venus_bridge::{
        VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
        VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB,
        VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, VIRTIO_GPU_RESP_OK_CAPSET_INFO,
        VIRTIO_GPU_RESP_OK_MAP_INFO, VIRTIO_GPU_RESP_OK_NODATA, VenusBridge,
    };

    let baseline = mem::vm_arena_used_bytes();
    let service_ram = DisposableGuestRam::allocate(4 << 20)?;
    const BLOB_PFN: u64 = 0x100; // +1 MiB inside service_ram
    const INIT_MAGIC: u64 = 0xCAFE_BABE_1337_C0DE;
    const WRITE_MAGIC: u64 = 0xDEAD_BEEF_4242_1234;
    const SHM_GPA: u64 = 0x4_0000_0000;
    const SHM_LEN: u64 = 16 << 20;

    unsafe {
        core::ptr::write_bytes(service_ram.phys_base as *mut u8, 0, service_ram.size_bytes);
        wr_u64(
            service_ram.phys_base,
            (BLOB_PFN * PAGE_4K) as usize,
            INIT_MAGIC,
        );
    }

    let regions = ServiceBackingRegions {
        service_ram_hpa: service_ram.phys_base,
        service_ram_bytes: service_ram.size_bytes as u64,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2)?;
    let mut revocations_confirmed = 0u32;

    let pump = |b: &mut VenusBridge, rev_count: &mut u32| {
        let reply = |op: Opcode, gen_id: u32, seq: u64, payload: Vec<u8>| -> Vec<u8> {
            Frame {
                header: FrameHeader {
                    opcode: op,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: payload.len() as u32,
                    client_generation: gen_id,
                    seq,
                },
                payload,
            }
            .encode()
            .unwrap_or_default()
        };
        let tx = b.drain_service_tx(1 << 20);
        if tx.is_empty() {
            return;
        }
        let mut dec = FrameDecoder::new();
        if dec.push_bytes(&tx).is_err() {
            return;
        }
        let mut rx = Vec::new();
        while let Ok(Some(f)) = dec.next_frame() {
            let g = f.header.client_generation;
            let s = f.header.seq;
            match f.header.opcode {
                Opcode::Hello => {
                    let mut p = Vec::new();
                    for v in [4u32, 0, 16, 1] {
                        p.extend_from_slice(&v.to_le_bytes());
                    }
                    rx.extend_from_slice(&reply(Opcode::Hello, 0, s, p));
                }
                Opcode::ClientOpen => {
                    let mut p = Vec::new();
                    for v in [1001u32, 0, 16, 0] {
                        p.extend_from_slice(&v.to_le_bytes());
                    }
                    rx.extend_from_slice(&reply(Opcode::ClientOpen, g, s, p));
                }
                Opcode::CreateBlob => {
                    let mut p = Vec::new();
                    p.extend_from_slice(&1u32.to_le_bytes());
                    p.extend_from_slice(&0u32.to_le_bytes());
                    rx.extend_from_slice(&reply(Opcode::CreateBlob, g, s, p));
                }
                Opcode::MapBlob => {
                    let mut p = Vec::new();
                    p.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
                    p.extend_from_slice(&1u32.to_le_bytes()); // Cached
                    p.extend_from_slice(&1u32.to_le_bytes()); // 1 PFN run
                    p.extend_from_slice(&BLOB_PFN.to_le_bytes());
                    p.extend_from_slice(&4u64.to_le_bytes());
                    rx.extend_from_slice(&reply(Opcode::MapBlob, g, s, p));
                }
                Opcode::ConfirmRevocation => {
                    *rev_count = rev_count.saturating_add(1);
                    rx.extend_from_slice(&reply(Opcode::ConfirmRevocation, g, s, Vec::new()));
                }
                op => {
                    rx.extend_from_slice(&reply(op, g, s, Vec::new()));
                }
            }
        }
        let _ = b.push_service_rx(&rx);
    };

    pump(&mut bridge, &mut revocations_confirmed);
    let shm = ShmWindow::new(SHM_GPA, SHM_LEN)?;
    let grant = bridge.register_client(shm, 16 << 20, 1280, 720)?;
    pump(&mut bridge, &mut revocations_confirmed);

    // Emit 64-bit guest bytecode probing 0xD000_3000, issuing 5 controlq chains, accessing
    // mapped SHM at 0x4_0000_0000 directly through hardware AMD NPT, and unmapping cleanly.
    let mut code = Vec::new();
    let emit_wr32 = |c: &mut Vec<u8>, off: u32, val: u32| {
        // mov dword ptr [rdi + off], val
        c.extend_from_slice(&[0xC7, 0x87]);
        c.extend_from_slice(&off.to_le_bytes());
        c.extend_from_slice(&val.to_le_bytes());
    };
    let emit_rd32_to_rbx = |c: &mut Vec<u8>, src_off: u32, dst_off: u32| {
        // mov eax, dword ptr [rdi + src_off]; mov dword ptr [rbx + dst_off], eax
        c.extend_from_slice(&[0x8B, 0x87]);
        c.extend_from_slice(&src_off.to_le_bytes());
        c.extend_from_slice(&[0x89, 0x83]);
        c.extend_from_slice(&dst_off.to_le_bytes());
    };
    // mov edi, 0xD000_3000; mov ebx, 0x0010_0000
    code.extend_from_slice(&[0xBF, 0x00, 0x30, 0x00, 0xD0]);
    code.extend_from_slice(&[0xBB, 0x00, 0x00, 0x10, 0x00]);
    emit_rd32_to_rbx(&mut code, 0x008, 0); // dev_id -> +0
    emit_wr32(&mut code, 0x014, 0); // dev_feat_sel = 0
    emit_rd32_to_rbx(&mut code, 0x010, 4); // features -> +4
    emit_wr32(&mut code, 0x0AC, 1); // shm_sel = 1 (HOST_VISIBLE)
    emit_rd32_to_rbx(&mut code, 0x0B8, 8); // shm_base lo -> +8
    emit_rd32_to_rbx(&mut code, 0x0BC, 12); // shm_base hi -> +12
    emit_rd32_to_rbx(&mut code, 0x0B0, 16); // shm_len lo -> +16
    emit_rd32_to_rbx(&mut code, 0x0B4, 20); // shm_len hi -> +20
    emit_wr32(&mut code, 0x0AC, 0); // shm_sel = 0 (absent)
    emit_rd32_to_rbx(&mut code, 0x0B0, 24); // shm_absent -> +24
    emit_rd32_to_rbx(&mut code, 0x10C, 28); // num_capsets -> +28
    emit_rd32_to_rbx(&mut code, 0x110, 32); // blob_alignment -> +32

    // Init controlq (queue 0).
    emit_wr32(&mut code, 0x070, 0); // reset
    emit_wr32(&mut code, 0x070, 3); // ACK | DRIVER
    emit_wr32(&mut code, 0x024, 0);
    emit_wr32(&mut code, 0x020, VENUS_GUEST_FEATURES);
    emit_wr32(&mut code, 0x030, 0); // queue_sel = 0
    emit_wr32(&mut code, 0x038, 16); // queue_num = 16
    emit_wr32(&mut code, 0x080, 0x20000); // desc lo
    emit_wr32(&mut code, 0x084, 0);
    emit_wr32(&mut code, 0x090, 0x21000); // avail lo
    emit_wr32(&mut code, 0x094, 0);
    emit_wr32(&mut code, 0x0A0, 0x22000); // used lo
    emit_wr32(&mut code, 0x0A4, 0);
    emit_wr32(&mut code, 0x044, 1); // queue_ready = 1
    emit_wr32(&mut code, 0x070, 7); // DRIVER_OK

    // Submit chains 0..3 sequentially (GET_CAPSET_INFO, CTX_CREATE, CREATE_BLOB, MAP_BLOB):
    // mov edx, 0x21002
    code.extend_from_slice(&[0xBA, 0x02, 0x10, 0x02, 0x00]);
    for avail_idx in 1u16..=4u16 {
        // mov word ptr [rdx], avail_idx
        code.extend_from_slice(&[0x66, 0xC7, 0x02]);
        code.extend_from_slice(&avail_idx.to_le_bytes());
        emit_wr32(&mut code, 0x050, 0); // QueueNotify(0)
    }

    // Direct hardware AMD NPT read + write at mapped Venus SHM GPA 0x4_0000_0000!
    // mov rsi, SHM_GPA
    code.extend_from_slice(&[0x48, 0xBE]);
    code.extend_from_slice(&SHM_GPA.to_le_bytes());
    // mov rax, [rsi]; mov [rbx + 40], rax
    code.extend_from_slice(&[0x48, 0x8B, 0x06, 0x48, 0x89, 0x43, 40]);
    // mov rax, WRITE_MAGIC; mov [rsi], rax
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&WRITE_MAGIC.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0x06]);

    // Submit chain 4 (RESOURCE_UNMAP_BLOB) -> triggers NPT unmap + TLB flush + OP_CONFIRM_REVOCATION!
    code.extend_from_slice(&[0x66, 0xC7, 0x02, 0x05, 0x00]);
    emit_wr32(&mut code, 0x050, 0);

    // HC_SHUTDOWN
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9, 0xF4]);

    let write_desc = |gbase: u64, idx: usize, addr: u64, len: u32, flags: u16, next: u16| unsafe {
        let off = 0x20000 + idx * 16;
        wr_u64(gbase, off, addr);
        wr_u32(gbase, off + 8, len);
        wr_u16(gbase, off + 12, flags);
        wr_u16(gbase, off + 14, next);
    };
    let build_hdr = |cmd: u32, ctx_id: u32| -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&cmd.to_le_bytes());
        b[16..20].copy_from_slice(&ctx_id.to_le_bytes());
        b
    };

    let mut out_dev_id = 0u32;
    let mut out_features = 0u32;
    let mut out_shm_base = 0u64;
    let mut out_shm_len = 0u64;
    let mut out_shm_absent = 0u32;
    let mut out_capsets = 0u32;
    let mut out_blob_align = 0u32;
    let mut out_guest_read = 0u64;
    let mut resp_codes = [0u32; 5];
    let mut used_idx = 0u16;

    let mut pump_cb = |b: &mut VenusBridge| {
        pump(b, &mut revocations_confirmed);
    };

    let r = unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib: 4,
                load_gpa: 0x8000,
                entry_gpa: 0x8000,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image: &code,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 256,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: Some((grant, shm, &mut bridge, &mut pump_cb)),
            },
            |gbase, _| {
                map_virtio_mmio_guest_2m(gbase);
                // Map guest virtual 0x4_0000_0000..+2MiB -> GPA 0x4_0000_0000 in guest page tables
                // (while AMD NPT leaves 0x4_0000_0000 unmapped until RESOURCE_MAP_BLOB).
                wr_u64(gbase, 0x3000 + 16 * 8, 0x6000 | 0x03);
                wr_u64(gbase, 0x6000, SHM_GPA | 0x83);

                core::ptr::write_bytes((gbase + 0x20000) as *mut u8, 0, 0x6000);
                // Chain 0: GET_CAPSET_INFO (index 0)
                let mut r0 = [0u8; 32];
                r0[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_GET_CAPSET_INFO, 0));
                core::ptr::copy_nonoverlapping(r0.as_ptr(), (gbase + 0x23000) as *mut u8, r0.len());
                write_desc(gbase, 0, 0x23000, r0.len() as u32, 1, 1);
                write_desc(gbase, 1, 0x24000, 64, 2, 0);
                wr_u16(gbase, 0x21004, 0);

                // Chain 1: CTX_CREATE (ctx_id=1, capset=VENUS)
                let mut r1 = [0u8; 96];
                r1[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 1));
                r1[24..28].copy_from_slice(&5u32.to_le_bytes());
                r1[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
                r1[32..37].copy_from_slice(b"probe");
                core::ptr::copy_nonoverlapping(r1.as_ptr(), (gbase + 0x23100) as *mut u8, r1.len());
                write_desc(gbase, 2, 0x23100, r1.len() as u32, 1, 3);
                write_desc(gbase, 3, 0x24100, 64, 2, 0);
                wr_u16(gbase, 0x21006, 2);

                // Chain 2: RESOURCE_CREATE_BLOB (res_id=10, HOST3D, 16 KiB)
                let mut r2 = [0u8; 56];
                r2[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 1));
                r2[24..28].copy_from_slice(&10u32.to_le_bytes());
                r2[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
                r2[32..36].copy_from_slice(&1u32.to_le_bytes());
                r2[48..56].copy_from_slice(&(4 * PAGE_4K).to_le_bytes());
                core::ptr::copy_nonoverlapping(r2.as_ptr(), (gbase + 0x23200) as *mut u8, r2.len());
                write_desc(gbase, 4, 0x23200, r2.len() as u32, 1, 5);
                write_desc(gbase, 5, 0x24200, 64, 2, 0);
                wr_u16(gbase, 0x21008, 4);

                // Chain 3: RESOURCE_MAP_BLOB (res_id=10, offset=0)
                let mut r3 = [0u8; 40];
                r3[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 1));
                r3[24..28].copy_from_slice(&10u32.to_le_bytes());
                core::ptr::copy_nonoverlapping(r3.as_ptr(), (gbase + 0x23300) as *mut u8, r3.len());
                write_desc(gbase, 6, 0x23300, r3.len() as u32, 1, 7);
                write_desc(gbase, 7, 0x24300, 64, 2, 0);
                wr_u16(gbase, 0x2100A, 6);

                // Chain 4: RESOURCE_UNMAP_BLOB (res_id=10)
                let mut r4 = [0u8; 32];
                r4[..24].copy_from_slice(&build_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 1));
                r4[24..28].copy_from_slice(&10u32.to_le_bytes());
                core::ptr::copy_nonoverlapping(r4.as_ptr(), (gbase + 0x23400) as *mut u8, r4.len());
                write_desc(gbase, 8, 0x23400, r4.len() as u32, 1, 9);
                write_desc(gbase, 9, 0x24400, 64, 2, 0);
                wr_u16(gbase, 0x2100C, 8);
            },
            |gbase, _| {
                let fb = gbase + SHARED_FB_GPA;
                out_dev_id = core::ptr::read_volatile(fb as *const u32);
                out_features = core::ptr::read_volatile((fb + 4) as *const u32);
                out_shm_base = core::ptr::read_volatile((fb + 8) as *const u64);
                out_shm_len = core::ptr::read_volatile((fb + 16) as *const u64);
                out_shm_absent = core::ptr::read_volatile((fb + 24) as *const u32);
                out_capsets = core::ptr::read_volatile((fb + 28) as *const u32);
                out_blob_align = core::ptr::read_volatile((fb + 32) as *const u32);
                out_guest_read = core::ptr::read_volatile((fb + 40) as *const u64);
                used_idx = core::ptr::read_volatile((gbase + 0x22002) as *const u16);
                for (i, slot) in resp_codes.iter_mut().enumerate() {
                    *slot = core::ptr::read_volatile(
                        (gbase + 0x24000 + (i as u64) * 0x100) as *const u32,
                    );
                }
            },
        )
    }?;
    // Pump final OP_CONFIRM_REVOCATION queued by RESOURCE_UNMAP_BLOB completion.
    pump(&mut bridge, &mut revocations_confirmed);
    let host_read_back = unsafe { rd_u64(service_ram.phys_base, (BLOB_PFN * PAGE_4K) as usize) };
    let active_spans_after = bridge.active_page_span_count();
    let pending_unmaps_after = bridge.pending_unmap_span_count();
    drop(service_ram);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let ok = r.exit_code == VMEXIT_VMMCALL
        && out_dev_id == 16
        && out_features == VENUS_GUEST_FEATURES
        && out_shm_base == SHM_GPA
        && out_shm_len == SHM_LEN
        && out_shm_absent == u32::MAX
        && out_capsets == 1
        && out_blob_align == 4096
        && used_idx == 5
        && resp_codes
            == [
                VIRTIO_GPU_RESP_OK_CAPSET_INFO,
                VIRTIO_GPU_RESP_OK_NODATA,
                VIRTIO_GPU_RESP_OK_NODATA,
                VIRTIO_GPU_RESP_OK_MAP_INFO,
                VIRTIO_GPU_RESP_OK_NODATA,
            ]
        && out_guest_read == INIT_MAGIC
        && host_read_back == WRITE_MAGIC
        && revocations_confirmed == 1
        && active_spans_after == 0
        && pending_unmaps_after == 0
        && arena_bytes_after == baseline;

    let mut out = String::with_capacity(512);
    write_venus_probe_json_into(
        &mut out,
        &VenusProbeJsonView {
            ok,
            dev_id: out_dev_id,
            features: out_features,
            shm_base: out_shm_base,
            shm_len: out_shm_len,
            shm_absent: out_shm_absent,
            capsets: out_capsets,
            blob_align: out_blob_align,
            used_idx,
            guest_read_shm: out_guest_read,
            host_read_back,
            revocations_confirmed,
            active_spans_after,
            pending_unmaps_after,
            arena_bytes_after,
        },
    );
    Ok(out)
}
