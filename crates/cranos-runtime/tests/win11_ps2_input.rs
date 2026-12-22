use cranos_runtime::guest_acpi::{GuestAcpiConfig, build_guest_acpi};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::win_platform::{Ps2Controller, evdev_to_xt_set1};

#[test]
fn acpi_fadt_and_dsdt_advertise_i8042_keyboard_and_aux_mouse_under_lpc_bridge() {
    let cfg = GuestAcpiConfig::new(1, GuestRamLayout::new(4096 << 20));
    let bundle = build_guest_acpi(&cfg);

    // 1. Verify FADT IAPC_BOOT_ARCH advertises LEGACY_DEVICES (bit 0) and 8042 (bit 1).
    let fadt_pos = bundle
        .tables
        .windows(4)
        .position(|w| w == b"FACP")
        .expect("FADT missing");
    let boot_arch = u16::from_le_bytes([
        bundle.tables[fadt_pos + 109],
        bundle.tables[fadt_pos + 110],
    ]);
    assert_eq!(boot_arch & 0x0003, 0x0003, "FADT IAPC_BOOT_ARCH must set LEGACY_DEVICES | 8042");

    // 2. Verify DSDT checksum is valid and declares ISA_ (00:1F.0) -> KBD_ (PNP0303) & MOU_ (PNP0F13).
    let dsdt_pos = bundle
        .tables
        .windows(4)
        .position(|w| w == b"DSDT")
        .expect("DSDT missing");
    let dsdt_len =
        u32::from_le_bytes(bundle.tables[dsdt_pos + 4..dsdt_pos + 8].try_into().unwrap()) as usize;
    let dsdt = &bundle.tables[dsdt_pos..dsdt_pos + dsdt_len];
    assert_eq!(dsdt.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);

    // ISA_ device with _ADR = 0x001F0000
    assert!(dsdt.windows(4).any(|w| w == b"ISA_"));
    assert!(dsdt.windows(10).any(|w| w == [0x08, b'_', b'A', b'D', b'R', 0x0C, 0x00, 0x00, 0x1F, 0x00]));

    // KBD_ device with PNP0303 EISAID ([0x41, 0xD0, 0x03, 0x03]), IO 0x60 & 0x64, IRQ 1
    assert!(dsdt.windows(4).any(|w| w == b"KBD_"));
    assert!(dsdt.windows(10).any(|w| w == [0x08, b'_', b'H', b'I', b'D', 0x0C, 0x41, 0xD0, 0x03, 0x03]));
    assert!(dsdt.windows(8).any(|w| w == [0x47, 0x01, 0x60, 0x00, 0x60, 0x00, 0x01, 0x01]));
    assert!(dsdt.windows(8).any(|w| w == [0x47, 0x01, 0x64, 0x00, 0x64, 0x00, 0x01, 0x01]));
    assert!(dsdt.windows(3).any(|w| w == [0x22, 0x02, 0x00]));

    // MOU_ device with PNP0F13 EISAID ([0x41, 0xD0, 0x0F, 0x13]), IRQ 12
    assert!(dsdt.windows(4).any(|w| w == b"MOU_"));
    assert!(dsdt.windows(10).any(|w| w == [0x08, b'_', b'H', b'I', b'D', 0x0C, 0x41, 0xD0, 0x0F, 0x13]));
    assert!(dsdt.windows(3).any(|w| w == [0x22, 0x00, 0x10]));
}

#[test]
fn windows_i8042prt_boot_probe_and_intellimouse_negotiation_deliver_chained_irqs() {
    let mut ps2 = Ps2Controller::new();

    // Controller self-test + interface tests: polled via status 0x64, must NOT raise IRQ 1.
    ps2.write_cmd(0xAA);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.read_status() & 0x21, 0x01);
    assert_eq!(ps2.read_data(), 0x55);

    ps2.write_cmd(0xAB);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.read_data(), 0x00);

    ps2.write_cmd(0xA9);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.read_data(), 0x00);

    // Aux output-buffer injection test (`0xD3`) used by Windows `i8042prt` to detect aux port.
    ps2.write_cmd(0xD3);
    ps2.write_data(0x5A);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_status() & 0x21, 0x21);
    assert_eq!(ps2.read_data(), 0x5A);
    assert_eq!(ps2.take_pending_irq(), None);

    // Keyboard reset (`0xFF`) returns `0xFA, 0xAA` with chained IRQ 1.
    ps2.write_data(0xFF);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xAA);
    assert_eq!(ps2.take_pending_irq(), None);

    // Keyboard identify (`0xF2`) returns `0xFA, 0xAB, 0x83`.
    ps2.write_data(0xF2);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xAB);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x83);
    assert_eq!(ps2.take_pending_irq(), None);

    // Keyboard echo (`0xEE`) replies `0xEE` (not `0xFA`), and scancode set query returns `0xFA, 0x41` under translation.
    ps2.write_data(0xEE);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xEE);
    ps2.write_data(0xF0);
    assert_eq!(ps2.read_data(), 0xFA);
    ps2.write_data(0x00);
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.read_data(), 0x41);
    let _ = ps2.take_pending_irq();

    // Mouse reset (`0xD4 0xFF`) returns `0xFA, 0xAA, 0x00` on aux IRQ 12.
    ps2.write_cmd(0xD4);
    ps2.write_data(0xFF);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_status() & 0x21, 0x21);
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0xAA);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.mouse_id(), 0);

    // IntelliMouse wheel knock sequence (`F3 200, F3 100, F3 80`) upgrades mouse ID to `0x03`.
    for rate in [200u8, 100, 80] {
        ps2.write_cmd(0xD4);
        ps2.write_data(0xF3);
        assert_eq!(ps2.read_data(), 0xFA);
        ps2.write_cmd(0xD4);
        ps2.write_data(rate);
        assert_eq!(ps2.read_data(), 0xFA);
        let _ = ps2.take_pending_irq();
    }
    ps2.write_cmd(0xD4);
    ps2.write_data(0xF2);
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.read_data(), 0x03);
    assert_eq!(ps2.mouse_id(), 3);
    let _ = ps2.take_pending_irq();

    // Enable reporting (`0xD4 0xF4`) and verify 4-byte wheel packet chains IRQ 12 across all 4 bytes.
    ps2.write_cmd(0xD4);
    ps2.write_data(0xF4);
    assert_eq!(ps2.read_data(), 0xFA);
    let _ = ps2.take_pending_irq();

    ps2.push_mouse_wheel(4, 2); // scroll up 2 notches => dz = -2 (0xFE)
    let mut pkt = [0u8; 4];
    for (i, slot) in pkt.iter_mut().enumerate() {
        assert_eq!(ps2.take_pending_irq(), Some(12), "byte {i} must assert IRQ 12");
        assert_eq!(ps2.read_status() & 0x21, 0x21);
        *slot = ps2.read_data();
    }
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(pkt, [0x08, 0x00, 0x00, 0xFE]);
}

#[test]
fn ps2_extended_keys_large_mouse_deltas_and_controller_reply_priority() {
    let mut ps2 = Ps2Controller::new();

    // Extended Linux evdev keys map to `0xE0` + XT Set 1 make/break codes.
    assert_eq!(evdev_to_xt_set1(103), Some((true, 0x48))); // Up
    assert_eq!(evdev_to_xt_set1(111), Some((true, 0x53))); // Delete
    assert_eq!(evdev_to_xt_set1(125), Some((true, 0x5B))); // LeftMeta

    ps2.push_evdev_key(103, true); // Up press
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xE0);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x48);
    assert_eq!(ps2.take_pending_irq(), None);

    ps2.push_evdev_key(103, false); // Up release
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xE0);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xC8);
    assert_eq!(ps2.take_pending_irq(), None);

    // Large cursor jump (+200, -150) splits cleanly into 2 relative packets totaling (+200, +150 PS/2 Y).
    ps2.push_mouse_motion(100, 200); // anchors initial position
    assert_eq!(ps2.take_pending_irq(), None);
    ps2.push_mouse_motion(300, 50); // dx=+200, screen dy=-150 => PS/2 dy=+150

    // A controller config read (`0x20`) issued while mouse packets are queued MUST return
    // immediately without waiting behind queued mouse bytes, then resume mouse IRQ 12!
    ps2.write_cmd(0x20);
    assert_eq!(ps2.read_status() & 0x21, 0x01, "controller reply has AUXB=0");
    assert_eq!(ps2.read_data(), 0x47);
    assert_eq!(ps2.take_pending_irq(), Some(12), "queued mouse bytes resume IRQ 12");

    let mut total_dx = 0i32;
    let mut total_dy = 0i32;
    for _ in 0..2 {
        let b0 = ps2.read_data();
        let dx = ps2.read_data() as i8 as i32;
        let dy = ps2.read_data() as i8 as i32;
        assert_eq!(b0 & 0x08, 0x08);
        assert_eq!(b0 & 0x30, 0x00, "both dx and PS/2 dy are positive");
        total_dx += dx;
        total_dy += dy;
    }
    assert_eq!((total_dx, total_dy), (200, 150));
    assert_eq!(ps2.take_pending_irq(), None);

    // Disabling IRQ 12 in controller config suppresses IRQ 12 until re-enabled.
    ps2.write_cmd(0x60);
    ps2.write_data(0x45); // IRQ1=1, IRQ12=0
    ps2.push_mouse_button(272, true);
    assert_eq!(ps2.take_pending_irq(), None);
    ps2.write_cmd(0x60);
    ps2.write_data(0x47); // re-enable IRQ12 with byte already waiting
    assert_eq!(ps2.take_pending_irq(), Some(12));
}
