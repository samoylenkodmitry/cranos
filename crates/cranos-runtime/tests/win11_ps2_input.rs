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

#[test]
fn focus_loss_releases_held_ctrl_extended_key_and_button_and_resets_pointer_anchor() {
    let mut ps2 = Ps2Controller::new();

    // Hold Left Ctrl (evdev 29 -> 0x1D), Right Arrow (evdev 106 -> 0xE0 0x4D), Left button (272),
    // and anchor pointer at (900, 600).
    ps2.push_evdev_key(29, true);
    ps2.push_evdev_key(106, true);
    ps2.push_mouse_motion(900, 600);
    ps2.push_mouse_button(272, true);

    // Drain the press events completely.
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x1D);
    assert_eq!(ps2.read_data(), 0xE0);
    assert_eq!(ps2.read_data(), 0x4D);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x09); // bit 3 always-1 | bit 0 left button
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), None);

    // Task switch triggers FOCUS(0): must synthesize Ctrl break (0x9D), Right Arrow break (0xE0 0xCD),
    // and mouse button-release packet (b0 = 0x08, dx = 0, dy = 0) with chained IRQs.
    ps2.on_focus_change(false);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x9D); // Ctrl break
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xE0);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0xCD); // Right Arrow break
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_status() & 0x21, 0x21);
    assert_eq!(ps2.read_data(), 0x08); // left button released
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), None);

    // A second FOCUS(0) must be a no-op (nothing still held).
    ps2.on_focus_change(false);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.read_status() & 0x01, 0x00);

    // Re-entering the window at (100, 100) after focus return must re-anchor without a huge (-800, +500) jump.
    ps2.on_focus_change(true);
    ps2.push_mouse_motion(100, 100);
    assert_eq!(ps2.take_pending_irq(), None);
    assert_eq!(ps2.read_status() & 0x01, 0x00);

    // Next motion from (100, 100) to (1379, 100) (+1279 px across a 1280px window) emits exact +1279 total dx.
    ps2.push_mouse_motion(1379, 100);
    let mut sum_dx = 0i32;
    let mut pkts = 0usize;
    while (ps2.read_status() & 0x01) != 0 {
        let _b0 = ps2.read_data();
        sum_dx += ps2.read_data() as i8 as i32;
        let _dy = ps2.read_data();
        pkts += 1;
    }
    assert_eq!(sum_dx, 1279);
    assert_eq!(pkts, 11);
    assert_eq!(ps2.take_pending_irq(), None);
}

#[test]
fn large_jumps_wheel_32_burst_releases_and_raw_set2_stay_lossless() {
    let mut ps2 = Ps2Controller::new();

    // Negotiate IntelliMouse wheel (ID 0x03) and enable reporting.
    for rate in [200u8, 100, 80] {
        ps2.write_cmd(0xD4);
        ps2.write_data(0xF3);
        assert_eq!(ps2.read_data(), 0xFA);
        ps2.write_cmd(0xD4);
        ps2.write_data(rate);
        assert_eq!(ps2.read_data(), 0xFA);
    }
    ps2.write_cmd(0xD4);
    ps2.write_data(0xF2);
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.read_data(), 0x03);
    ps2.write_cmd(0xD4);
    ps2.write_data(0xF4);
    assert_eq!(ps2.read_data(), 0xFA);

    // 1. Full 1280x800 diagonal jump (0,0) -> (1279,799) and back -> exact (1279, -799) and (-1279, 799) in PS/2 Y.
    ps2.push_mouse_motion(0, 0);
    ps2.push_mouse_motion(1279, 799);
    let mut sum_dx = 0i32;
    let mut sum_dy = 0i32;
    while (ps2.read_status() & 0x01) != 0 {
        let _b0 = ps2.read_data();
        sum_dx += ps2.read_data() as i8 as i32;
        sum_dy += ps2.read_data() as i8 as i32;
        let _dz = ps2.read_data();
    }
    assert_eq!((sum_dx, sum_dy), (1279, -799));

    ps2.push_mouse_motion(0, 0);
    let mut ret_dx = 0i32;
    let mut ret_dy = 0i32;
    while (ps2.read_status() & 0x01) != 0 {
        let _b0 = ps2.read_data();
        ret_dx += ps2.read_data() as i8 as i32;
        ret_dy += ps2.read_data() as i8 as i32;
        let _dz = ps2.read_data();
    }
    assert_eq!((ret_dx, ret_dy), (-1279, 799));

    // 2. Large wheel count (32 notches down) splits cleanly across 5 packets summing to +32.
    ps2.push_mouse_wheel(5, 32);
    let mut sum_dz = 0i32;
    while (ps2.read_status() & 0x01) != 0 {
        let _b0 = ps2.read_data();
        let _dx = ps2.read_data();
        let _dy = ps2.read_data();
        sum_dz += ps2.read_data() as i8 as i32;
    }
    assert_eq!(sum_dz, 32);

    // 3. Motion + wheel burst with left button held, then released: final aux packet MUST have bit 0 clear.
    ps2.push_mouse_button(272, true);
    for x in [1016, 0, 1016, 0] {
        ps2.push_mouse_motion(x, 0);
        ps2.push_mouse_wheel(4, 1);
    }
    ps2.push_mouse_button(272, false);
    let mut last_b0 = 0xFFu8;
    let mut burst_dz = 0i32;
    while (ps2.read_status() & 0x01) != 0 {
        last_b0 = ps2.read_data();
        let _dx = ps2.read_data();
        let _dy = ps2.read_data();
        burst_dz += ps2.read_data() as i8 as i32;
    }
    assert_eq!(last_b0 & 0x01, 0, "left button release must survive motion/wheel burst");
    assert_eq!(burst_dz, -4);

    // 4. Same burst while Ctrl (29), Shift (42), Alt (56) are held, then released: ALL 3 break codes survive.
    for k in [29u32, 42, 56] {
        ps2.push_evdev_key(k, true);
    }
    for x in [1016, 0, 1016, 0] {
        ps2.push_mouse_motion(x, 0);
        ps2.push_mouse_wheel(5, 1);
    }
    for k in [29u32, 42, 56] {
        ps2.push_evdev_key(k, false);
    }
    let mut kbd_bytes = Vec::new();
    while (ps2.read_status() & 0x01) != 0 {
        let is_aux = (ps2.read_status() & 0x20) != 0;
        let b = ps2.read_data();
        if !is_aux {
            kbd_bytes.push(b);
        }
    }
    assert_eq!(kbd_bytes, vec![0x1D, 0x2A, 0x38, 0x9D, 0xAA, 0xB8]);

    // 5. Clearing translation (`cfg = 0x07`): `F0 00` reports Set 2 (`0x02`) and evdev 30 ('A')
    //    emits raw Set 2 make `0x1C` and break `0xF0 0x1C` (plus `0xE0 0x75` / `0xE0 0xF0 0x75` for Up).
    ps2.write_cmd(0x60);
    ps2.write_data(0x07);
    ps2.write_data(0xF0);
    assert_eq!(ps2.read_data(), 0xFA);
    ps2.write_data(0x00);
    assert_eq!(ps2.read_data(), 0xFA);
    assert_eq!(ps2.read_data(), 0x02);

    ps2.push_evdev_key(30, true);
    ps2.push_evdev_key(30, false);
    ps2.push_evdev_key(103, true);
    ps2.push_evdev_key(103, false);
    let mut raw_set2 = Vec::new();
    while (ps2.read_status() & 0x01) != 0 {
        raw_set2.push(ps2.read_data());
    }
    assert_eq!(raw_set2, vec![0x1C, 0xF0, 0x1C, 0xE0, 0x75, 0xE0, 0xF0, 0x75]);
}

#[test]
fn clock_stopped_focus_loss_delivers_releases_on_reenable_and_overflow_pairs_stay_balanced() {
    // 1. Ctrl down delivered -> 0xAD (disable kbd clock) -> FOCUS(0) -> 0xAE (enable kbd clock) -> 0x9D delivered.
    let mut ps2 = Ps2Controller::new();
    ps2.push_evdev_key(29, true);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x1D);
    assert_eq!(ps2.take_pending_irq(), None);

    ps2.write_cmd(0xAD);
    ps2.on_focus_change(false);
    assert_eq!(ps2.read_status() & 0x01, 0, "clock stopped: release must wait in pending queue");
    assert_eq!(ps2.take_pending_irq(), None);

    ps2.write_cmd(0xAE);
    assert_eq!(ps2.take_pending_irq(), Some(1));
    assert_eq!(ps2.read_data(), 0x9D);
    assert_eq!(ps2.take_pending_irq(), None);

    // 2. Left button down delivered -> 0xA7 (disable aux clock) -> FOCUS(0) -> 0xA8 (enable aux clock) -> release delivered.
    ps2.push_mouse_button(272, true);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x09);
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), None);

    ps2.write_cmd(0xA7);
    ps2.on_focus_change(false);
    assert_eq!(ps2.read_status() & 0x01, 0, "aux clock stopped: button release must wait");
    assert_eq!(ps2.take_pending_irq(), None);

    ps2.write_cmd(0xA8);
    assert_eq!(ps2.take_pending_irq(), Some(12));
    assert_eq!(ps2.read_data(), 0x08);
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.read_data(), 0x00);
    assert_eq!(ps2.take_pending_irq(), None);

    // 3. 400 press/release pairs without reading: dropped presses must also skip their unmatched releases.
    let mut flood = Ps2Controller::new();
    for _ in 0..400 {
        flood.push_evdev_key(30, true);
        flood.push_evdev_key(30, false);
    }
    let mut makes = 0usize;
    let mut breaks = 0usize;
    while (flood.read_status() & 0x01) != 0 {
        match flood.read_data() {
            0x1E => makes += 1,
            0x9E => breaks += 1,
            other => panic!("unexpected scancode {other:#x}"),
        }
    }
    assert!(makes > 0 && makes <= 180, "makes must be bounded, got {makes}");
    assert_eq!(makes, breaks, "every delivered make must match exactly one break");

    // 4. Explicit left-button release while mouse reporting is paused with `D4 F5` must be delivered
    //    when reporting resumes with `D4 F4`, while new presses during `F5` remain rejected.
    let mut paused = Ps2Controller::new();
    paused.push_mouse_button(272, true);
    assert_eq!([paused.read_data(), paused.read_data(), paused.read_data()], [0x09, 0x00, 0x00]);
    paused.write_cmd(0xD4);
    paused.write_data(0xF5);
    assert_eq!(paused.read_data(), 0xFA);

    paused.push_mouse_button(273, true); // new right-press while paused must be ignored
    paused.push_mouse_button(272, false); // release of held left button queues for resume
    assert_eq!(paused.read_status() & 0x01, 0);

    paused.write_cmd(0xD4);
    paused.write_data(0xF4);
    assert_eq!(paused.read_data(), 0xFA);
    assert_eq!(paused.take_pending_irq(), Some(12));
    assert_eq!([paused.read_data(), paused.read_data(), paused.read_data()], [0x08, 0x00, 0x00]);
    assert_eq!(paused.take_pending_irq(), None);
}

#[test]
fn ps2_command_0xfe_requests_cpu_reset_without_confusing_aux_or_kbd_0xfe() {
    let mut ps2 = Ps2Controller::new();
    assert!(!ps2.take_reset_request());

    // Aux resend (`0xD4` -> `0xFE`) and keyboard data `0xFE` must NOT assert CPU reset.
    ps2.write_cmd(0xD4);
    ps2.write_data(0xFE);
    assert!(!ps2.take_reset_request());

    ps2.write_data(0xFE);
    assert!(!ps2.take_reset_request());

    // Controller command `0xFE` pulses the CPU reset line once (one-shot consumption).
    ps2.write_cmd(0xFE);
    assert!(ps2.take_reset_request());
    assert!(!ps2.take_reset_request());
}
