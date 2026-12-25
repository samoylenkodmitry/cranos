use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::input_device_policy::{
    AccelProfile, CapsLockMode, DeviceId, DeviceLabel, DeviceStatus, FocusTargetId,
    INPUT_POLICY_MAGIC, InputBus, InputClass, InputDevice, InputPolicyConfig, InputPolicyEngine,
    KeyProcessStatus, KeyRepeatConfig, KeymapPolicy, LayoutCode, LayoutScope, MAX_LAYOUTS,
    PointerEventStatus, PointerProfile, RawKeyEvent, RawPointerEvent, SavedDeviceProfile,
    SyntheticRelease, TouchpadPolicy, hid_usage, pointer_button, run_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    // Touch TLS slots before tracking starts.
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

fn make_keyboard(id: u32, bus: InputBus, label: &str) -> InputDevice {
    InputDevice::new(
        DeviceId(id),
        bus,
        InputClass::Keyboard,
        DeviceLabel::new(label),
        0x1234,
        0x5678,
    )
}

fn make_mouse(id: u32, bus: InputBus, label: &str, vid: u16, pid: u16) -> InputDevice {
    InputDevice::new(
        DeviceId(id),
        bus,
        InputClass::Mouse,
        DeviceLabel::new(label),
        vid,
        pid,
    )
}

fn make_touchpad(id: u32) -> InputDevice {
    InputDevice::new(
        DeviceId(id),
        InputBus::I2cHid,
        InputClass::Touchpad,
        DeviceLabel::new("precision-touchpad"),
        0x06CB,
        0xCD64,
    )
}

#[test]
fn hotplug_disconnect_and_focus_switch_zero_stuck_keys_and_buttons_over_120_cycles() {
    let mut engine = InputPolicyEngine::new();
    let internal_kb = DeviceId(1);
    engine
        .connect_device(make_keyboard(1, InputBus::Ps2, "at-ps2"))
        .unwrap();

    let win_a = FocusTargetId(101);
    let win_b = FocusTargetId(202);
    let mut log = Vec::new();

    for cycle in 0..120u32 {
        let usb_kb = DeviceId(100 + cycle);
        let usb_ms = DeviceId(500 + cycle);
        let vr_ptr = DeviceId(900 + cycle);

        engine
            .connect_device_into(
                make_keyboard(usb_kb.0, InputBus::UsbHid, "mech-kb"),
                &mut |r| log.push(r),
            )
            .unwrap();
        engine
            .connect_device_into(
                make_mouse(usb_ms.0, InputBus::BluetoothHid, "bt-mouse", 0x046D, 0xC092),
                &mut |r| log.push(r),
            )
            .unwrap();
        engine
            .connect_device_into(
                InputDevice::new(
                    vr_ptr,
                    InputBus::VrController,
                    InputClass::VrPointer,
                    DeviceLabel::new("vr-right"),
                    0x2833,
                    0x0186,
                ),
                &mut |r| log.push(r),
            )
            .unwrap();

        log.clear();
        let _ = engine.set_focus_into(win_a, &mut |r| log.push(r));
        assert!(log.is_empty());

        // Hold Alt+A + Ctrl+CapsLock(remapped as Escape) on USB KB while dragging button 0 on mouse.
        engine.keymap_mut().caps_lock_mode = CapsLockMode::Escape;
        engine.keymap_mut().swap_alt_super = true;
        let ts = u64::from(cycle) * 1000;

        let ev1 = engine.process_key_event(RawKeyEvent {
            device_id: usb_kb,
            usage: hid_usage::LEFT_ALT,
            pressed: true,
            timestamp_ms: ts,
        });
        assert_eq!(ev1.logical_usage, hid_usage::LEFT_SUPER);
        assert_eq!(ev1.target, win_a);

        let ev2 = engine.process_key_event(RawKeyEvent {
            device_id: usb_kb,
            usage: hid_usage::CAPS_LOCK,
            pressed: true,
            timestamp_ms: ts + 1,
        });
        assert_eq!(ev2.logical_usage, hid_usage::ESCAPE);

        let ev3 = engine.process_key_event(RawKeyEvent {
            device_id: internal_kb,
            usage: 0x04, // 'A'
            pressed: true,
            timestamp_ms: ts + 2,
        });
        assert_eq!(ev3.target, win_a);

        // Reset mouse profile to right-handed at cycle start, then toggle left-handedness while button 0 is held.
        engine
            .set_pointer_profile(usb_ms, PointerProfile::default())
            .unwrap();
        let p_press = engine.process_pointer_event(RawPointerEvent {
            device_id: usb_ms,
            dx: 0,
            dy: 0,
            scroll_v: 0,
            scroll_h: 0,
            button: Some((pointer_button::PRIMARY, true)),
            finger_count: 0,
            is_tap: false,
            is_three_finger_swipe: false,
            surface_pos_pct: None,
            timestamp_ms: ts + 3,
        });
        assert_eq!(p_press.button, Some((pointer_button::PRIMARY, true)));
        engine
            .set_pointer_profile(
                usb_ms,
                PointerProfile {
                    left_handed: true,
                    ..PointerProfile::default()
                },
            )
            .unwrap();
        let vr_press = engine.process_pointer_event(RawPointerEvent {
            device_id: vr_ptr,
            dx: 2,
            dy: -1,
            scroll_v: 0,
            scroll_h: 0,
            button: Some((pointer_button::SECONDARY, true)),
            finger_count: 0,
            is_tap: false,
            is_three_finger_swipe: false,
            surface_pos_pct: None,
            timestamp_ms: ts + 4,
        });
        assert_eq!(vr_press.button, Some((pointer_button::SECONDARY, true)));
        assert_eq!(engine.total_held_count(), 5);

        // Alternate between focus-switch flush and unplug flush across cycles.
        if cycle % 2 == 0 {
            log.clear();
            let flushed = engine.set_focus_into(win_b, &mut |r| log.push(r));
            assert_eq!(flushed, 5);
            assert_eq!(engine.total_held_count(), 0);
            assert!(log.contains(&SyntheticRelease::Key {
                device_id: usb_kb,
                target: win_a,
                usage: hid_usage::LEFT_SUPER,
            }));
            assert!(log.contains(&SyntheticRelease::Key {
                device_id: usb_kb,
                target: win_a,
                usage: hid_usage::ESCAPE,
            }));
            assert!(log.contains(&SyntheticRelease::Key {
                device_id: internal_kb,
                target: win_a,
                usage: 0x04,
            }));
            assert!(log.contains(&SyntheticRelease::Button {
                device_id: usb_ms,
                target: win_a,
                button: pointer_button::PRIMARY,
            }));
            assert!(log.contains(&SyntheticRelease::Button {
                device_id: vr_ptr,
                target: win_a,
                button: pointer_button::SECONDARY,
            }));

            // Late physical key/button releases arriving after focus switch must not double-release.
            let late_key = engine.process_key_event(RawKeyEvent {
                device_id: usb_kb,
                usage: hid_usage::LEFT_ALT,
                pressed: false,
                timestamp_ms: ts + 10,
            });
            assert_eq!(late_key.status, KeyProcessStatus::Ignored);
            let late_btn = engine.process_pointer_event(RawPointerEvent {
                device_id: usb_ms,
                dx: 1,
                dy: 0,
                scroll_v: 0,
                scroll_h: 0,
                button: Some((pointer_button::PRIMARY, false)),
                finger_count: 0,
                is_tap: false,
                is_three_finger_swipe: false,
                surface_pos_pct: None,
                timestamp_ms: ts + 11,
            });
            assert_eq!(late_btn.button, None);

            engine.disconnect_device_into(usb_kb, &mut |_| {}).unwrap();
            engine.disconnect_device_into(usb_ms, &mut |_| {}).unwrap();
            engine.disconnect_device_into(vr_ptr, &mut |_| {}).unwrap();
        } else {
            // Sudden unplug mid-hold must emit exact synthetic releases for each unplugged device.
            let kb_rel = engine.disconnect_device(usb_kb).unwrap();
            assert_eq!(kb_rel.len(), 2);
            let ms_rel = engine.disconnect_device(usb_ms).unwrap();
            assert_eq!(
                ms_rel,
                vec![SyntheticRelease::Button {
                    device_id: usb_ms,
                    target: win_a,
                    button: pointer_button::PRIMARY,
                }]
            );
            let vr_rel = engine.disconnect_device(vr_ptr).unwrap();
            assert_eq!(vr_rel.len(), 1);
            // Only internal_kb still holds 'A' until explicit disable flushes it.
            assert_eq!(engine.total_held_count(), 1);
            let mut dis_rel = Vec::new();
            engine
                .set_device_enabled_into(internal_kb, false, &mut |r| dis_rel.push(r))
                .unwrap();
            assert_eq!(dis_rel.len(), 1);
            assert_eq!(engine.total_held_count(), 0);
            engine
                .set_device_enabled_into(internal_kb, true, &mut |_| {})
                .unwrap();
        }
    }

    assert_eq!(engine.total_held_count(), 0);
    assert_eq!(engine.connected_count(), 1);
}

#[test]
fn multi_layout_ring_global_and_per_window_scope_and_modifiers() {
    let custom_pt = LayoutCode::parse("PT-BR").unwrap();
    assert_eq!(custom_pt.as_str(), "pt-br");
    assert!(LayoutCode::parse("a").is_err());
    assert!(LayoutCode::parse("too-long-code").is_err());
    assert!(LayoutCode::parse("us!").is_err());
    assert!(KeymapPolicy::with_layouts(&[]).is_err());
    assert!(KeymapPolicy::with_layouts(&[LayoutCode::US, LayoutCode::US]).is_err());

    let too_many = [
        LayoutCode::US,
        LayoutCode::RU,
        LayoutCode::UK,
        LayoutCode::DE,
        LayoutCode::FR,
        LayoutCode::PL,
        custom_pt,
        LayoutCode::parse("es").unwrap(),
        LayoutCode::parse("it").unwrap(),
    ];
    assert!(too_many.len() > MAX_LAYOUTS);
    assert!(KeymapPolicy::with_layouts(&too_many).is_err());

    let mut engine = InputPolicyEngine::new();
    let kb = DeviceId(7);
    engine
        .connect_device(make_keyboard(7, InputBus::UsbHid, "kbd"))
        .unwrap();

    engine
        .keymap_mut()
        .set_layouts(&[LayoutCode::US, LayoutCode::RU, LayoutCode::DE, custom_pt])
        .unwrap();
    engine.keymap_mut().repeat = KeyRepeatConfig {
        delay_ms: 5,
        rate_hz: 250,
    }
    .sanitized();
    assert_eq!(engine.keymap().repeat.delay_ms, 100);
    assert_eq!(engine.keymap().repeat.rate_hz, 120);

    // Global layout cycling forwards and backwards.
    let w1 = FocusTargetId(10);
    let w2 = FocusTargetId(20);
    assert_eq!(engine.keymap().active_layout_for(w1), LayoutCode::US);
    assert_eq!(engine.keymap_mut().next_layout(w1), LayoutCode::RU);
    assert_eq!(engine.keymap().active_layout_for(w2), LayoutCode::RU);
    assert_eq!(engine.keymap_mut().prev_layout(w2), LayoutCode::US);
    assert_eq!(engine.keymap_mut().prev_layout(w2), custom_pt);
    assert!(
        engine
            .keymap_mut()
            .set_active_layout(w1, LayoutCode::FR)
            .is_err()
    );
    assert_eq!(
        engine
            .keymap_mut()
            .set_active_layout(w1, LayoutCode::DE)
            .unwrap(),
        LayoutCode::DE
    );

    // Per-window layout isolation + CapsLockMode::LayoutToggle debounce + close cleanup.
    engine.keymap_mut().layout_scope = LayoutScope::PerWindow;
    engine.keymap_mut().caps_lock_mode = CapsLockMode::LayoutToggle;

    engine.set_focus_into(w1, &mut |_| {});
    let toggle1 = engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: hid_usage::CAPS_LOCK,
        pressed: true,
        timestamp_ms: 100,
    });
    assert_eq!(toggle1.status, KeyProcessStatus::LayoutToggled);
    assert_eq!(toggle1.active_layout, custom_pt);

    // Key repeat while CapsLock stays held must NOT toggle again.
    let repeat_ign = engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: hid_usage::CAPS_LOCK,
        pressed: true,
        timestamp_ms: 130,
    });
    assert_eq!(repeat_ign.status, KeyProcessStatus::Ignored);
    assert_eq!(engine.total_held_count(), 0);

    // Unplugging while LayoutToggle key is held emits zero synthetic bogus key 0.
    let unplug_rel = engine.disconnect_device(kb).unwrap();
    assert!(unplug_rel.is_empty());

    // Reconnect and check w2 remains on DE while w1 kept custom_pt.
    engine
        .connect_device(make_keyboard(7, InputBus::UsbHid, "kbd"))
        .unwrap();
    engine.set_focus_into(w2, &mut |_| {});
    assert_eq!(engine.keymap().active_layout_for(w2), LayoutCode::DE);
    assert_eq!(engine.keymap().active_layout_for(w1), custom_pt);

    // Closing w1 clears its binding cleanly.
    engine.close_window_into(w1, &mut |_| {});
    assert_eq!(engine.keymap().active_layout_for(w1), LayoutCode::DE);
}

#[test]
fn touchpad_dwt_palm_rejection_external_mouse_and_modifier_passthrough() {
    let mut engine = InputPolicyEngine::new();
    let kb = DeviceId(1);
    let tp = DeviceId(2);
    let ms = DeviceId(3);

    engine
        .connect_device(make_keyboard(1, InputBus::Ps2, "kbd"))
        .unwrap();
    engine.connect_device(make_touchpad(2)).unwrap();
    engine
        .connect_device(make_mouse(3, InputBus::UsbHid, "usb-mouse", 0x1532, 0x008A))
        .unwrap();

    engine.set_touchpad_policy(TouchpadPolicy {
        tap_to_click: true,
        natural_scroll: true,
        two_finger_right_click: true,
        three_finger_swipe: true,
        edge_palm_margin_pct: 12,
        dwt_enabled: true,
        dwt_window_ms: 250,
    });

    // Edge palm rejection at left (x=5%) and right (x=95%) strips, while center (x=50%) passes.
    let left_edge = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 4,
        dy: 2,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: true,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((5, 50)),
        timestamp_ms: 100,
    });
    assert_eq!(left_edge.status, PointerEventStatus::SuppressedPalmEdge);
    assert_eq!(left_edge.button, None);

    let right_edge = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 4,
        dy: 2,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((95, 50)),
        timestamp_ms: 110,
    });
    assert_eq!(right_edge.status, PointerEventStatus::SuppressedPalmEdge);

    // Start holding a physical touchpad button BEFORE DWT becomes active.
    let drag_start = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, true)),
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 120,
    });
    assert_eq!(drag_start.status, PointerEventStatus::Forwarded);
    assert_eq!(drag_start.button, Some((pointer_button::PRIMARY, true)));

    // Type non-modifier key 'E' (0x08) at t=1000ms -> activates 250ms DWT cooldown [1000, 1250).
    let type_ev = engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: 0x08,
        pressed: true,
        timestamp_ms: 1000,
    });
    assert_eq!(type_ev.status, KeyProcessStatus::Forwarded);

    // Within DWT window: touchpad moves & taps suppressed, BUT releasing already-held button works!
    let dwt_tap = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 10,
        dy: -10,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 2,
        is_tap: true,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1150,
    });
    assert_eq!(dwt_tap.status, PointerEventStatus::SuppressedDwt);
    assert_eq!(dwt_tap.button, None);

    let release_during_dwt = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 3,
        dy: 3,
        scroll_v: 0,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, false)),
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1160,
    });
    assert_eq!(release_during_dwt.status, PointerEventStatus::Forwarded);
    assert_eq!(
        release_during_dwt.button,
        Some((pointer_button::PRIMARY, false))
    );
    assert_eq!(engine.total_held_count(), 1); // only keyboard 'E' remains held

    // External mouse is NEVER blocked during DWT!
    let mouse_during_dwt = engine.process_pointer_event(RawPointerEvent {
        device_id: ms,
        dx: 8,
        dy: -4,
        scroll_v: 2,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, true)),
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 1170,
    });
    assert_eq!(mouse_during_dwt.status, PointerEventStatus::Forwarded);
    assert_eq!(mouse_during_dwt.scroll_v, 2); // mouse ignores touchpad natural_scroll
    engine.process_pointer_event(RawPointerEvent {
        device_id: ms,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, false)),
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 1175,
    });

    // Holding intentional shortcut modifier (Left Ctrl) bypasses DWT for Ctrl+scroll zoom!
    engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: hid_usage::LEFT_CTRL,
        pressed: true,
        timestamp_ms: 1180,
    });
    let ctrl_zoom = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 0,
        dy: 0,
        scroll_v: 3,
        scroll_h: -1,
        button: None,
        finger_count: 2,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1190,
    });
    assert_eq!(ctrl_zoom.status, PointerEventStatus::Forwarded);
    assert_eq!(ctrl_zoom.scroll_v, -3); // natural scroll active on touchpad
    assert_eq!(ctrl_zoom.scroll_h, 1);

    engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: hid_usage::LEFT_CTRL,
        pressed: false,
        timestamp_ms: 1200,
    });

    // After DWT window expires (>= 1250ms), momentary taps emit clicks without leaving held buttons.
    let one_finger_tap = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: true,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1250,
    });
    assert_eq!(one_finger_tap.status, PointerEventStatus::Forwarded);
    assert_eq!(one_finger_tap.button, Some((pointer_button::PRIMARY, true)));

    let two_finger_tap = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 2,
        is_tap: true,
        is_three_finger_swipe: true,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1260,
    });
    assert_eq!(two_finger_tap.status, PointerEventStatus::Forwarded);
    assert_eq!(
        two_finger_tap.button,
        Some((pointer_button::SECONDARY, true))
    );
    assert!(two_finger_tap.three_finger_swipe);
    assert_eq!(engine.total_held_count(), 1); // only keyboard 'E'; momentary taps do NOT stick!

    // Verify monotonic wraparound safety around u64::MAX.
    engine.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: 0x09,
        pressed: true,
        timestamp_ms: u64::MAX - 100,
    });
    let wrapped_dwt = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 5,
        dy: 5,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 49, // 150ms elapsed across u64 wrap (< 250ms)
    });
    assert_eq!(wrapped_dwt.status, PointerEventStatus::SuppressedDwt);

    let wrapped_clear = engine.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 5,
        dy: 5,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 160, // 261ms elapsed across wrap (>= 250ms)
    });
    assert_eq!(wrapped_clear.status, PointerEventStatus::Forwarded);
    assert!(engine.palm_state().suppressed_events >= 2);
    assert_eq!(engine.palm_state().edge_suppressed_events, 2);
}

#[test]
fn auto_disable_touchpad_on_mouse_and_manual_disable_preservation() {
    let mut engine = InputPolicyEngine::new();
    let tp_auto = DeviceId(10);
    let tp_manual = DeviceId(11);
    let mouse = DeviceId(12);

    engine.connect_device(make_touchpad(10)).unwrap();
    engine.connect_device(make_touchpad(11)).unwrap();
    engine
        .set_device_enabled_into(tp_manual, false, &mut |_| {})
        .unwrap();
    engine.set_auto_disable_touchpad_on_mouse_into(true, &mut |_| {});

    // Hold a touchpad drag before plugging in USB mouse.
    engine.process_pointer_event(RawPointerEvent {
        device_id: tp_auto,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, true)),
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 50,
    });
    assert_eq!(engine.total_held_count(), 1);

    // Connecting external USB mouse flushes held touchpad click and auto-disables tp_auto.
    let flushed = engine
        .connect_device(make_mouse(
            12,
            InputBus::UsbHid,
            "usb-mouse",
            0x046D,
            0xC539,
        ))
        .unwrap();
    assert_eq!(
        flushed,
        vec![SyntheticRelease::Button {
            device_id: tp_auto,
            target: FocusTargetId::DESKTOP,
            button: pointer_button::PRIMARY,
        }]
    );
    assert_eq!(engine.total_held_count(), 0);
    assert_eq!(
        engine.device(tp_auto).unwrap().status,
        DeviceStatus::AutoDisabled
    );
    assert_eq!(
        engine.device(tp_manual).unwrap().status,
        DeviceStatus::Disabled
    );

    let blocked = engine.process_pointer_event(RawPointerEvent {
        device_id: tp_auto,
        dx: 10,
        dy: 10,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 100,
    });
    assert_eq!(blocked.status, PointerEventStatus::IgnoredDeviceDisabled);

    // Unplugging USB mouse re-enables tp_auto cleanly while keeping tp_manual Disabled.
    engine.disconnect_device(mouse).unwrap();
    assert_eq!(engine.device(tp_auto).unwrap().status, DeviceStatus::Active);
    assert_eq!(
        engine.device(tp_manual).unwrap().status,
        DeviceStatus::Disabled
    );
}

#[test]
fn multi_pointer_curves_left_handed_battery_and_saved_profiles() {
    let mut engine = InputPolicyEngine::new();
    let gaming_ms = DeviceId(20);
    let desktop_ms = DeviceId(21);

    engine
        .connect_device(make_mouse(20, InputBus::UsbHid, "gaming", 0x1532, 0x008A))
        .unwrap();
    engine
        .connect_device(make_mouse(
            21,
            InputBus::BluetoothHid,
            "office",
            0x046D,
            0xB023,
        ))
        .unwrap();

    engine.update_battery(desktop_ms, Some(135)).unwrap();
    assert_eq!(engine.device(desktop_ms).unwrap().battery_pct, Some(100));

    // Gaming mouse: FlatGaming at 50% -> fractional remainder accumulates cleanly across packets!
    engine
        .set_pointer_profile(
            gaming_ms,
            PointerProfile {
                accel_profile: AccelProfile::FlatGaming,
                sensitivity_pct: 50,
                scroll_scale_pct: 200,
                left_handed: true,
            },
        )
        .unwrap();

    let p1 = engine.process_pointer_event(RawPointerEvent {
        device_id: gaming_ms,
        dx: 1,
        dy: 0,
        scroll_v: 1,
        scroll_h: 0,
        button: Some((pointer_button::PRIMARY, true)),
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 10,
    });
    assert_eq!(p1.dx, 0); // 0.5 accumulated
    assert_eq!(p1.scroll_v, 2); // 200% scroll scaling
    assert_eq!(p1.button, Some((pointer_button::SECONDARY, true))); // left-handed swapped!

    let p2 = engine.process_pointer_event(RawPointerEvent {
        device_id: gaming_ms,
        dx: 1,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: Some((pointer_button::MIDDLE, true)),
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 20,
    });
    assert_eq!(p2.dx, 1); // 0.5 + 0.5 = 1
    assert_eq!(p2.button, Some((pointer_button::MIDDLE, true))); // middle never swapped

    // AdaptiveDesktop amplifies high-velocity flicks (>1.8x) vs slow micro-aim (0.75x).
    let slow = engine.process_pointer_event(RawPointerEvent {
        device_id: desktop_ms,
        dx: 2,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 30,
    });
    let flick = engine.process_pointer_event(RawPointerEvent {
        device_id: desktop_ms,
        dx: 20,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 40,
    });
    assert_eq!(slow.dx, 1); // 2 * 0.75 = 1.5 -> 1
    assert_eq!(flick.dx, 37); // 20 * 1.85 = 37

    // Unplugging gaming mouse under a new DeviceId but same VID/PID restores saved profile!
    engine.disconnect_device(gaming_ms).unwrap();
    engine
        .connect_device(make_mouse(99, InputBus::UsbHid, "gaming", 0x1532, 0x008A))
        .unwrap();
    let restored = engine.device(DeviceId(99)).unwrap().pointer_profile;
    assert_eq!(restored.accel_profile, AccelProfile::FlatGaming);
    assert_eq!(restored.sensitivity_pct, 50);
    assert!(restored.left_handed);
}

#[test]
fn crninp01_codec_roundtrip_and_fail_closed_corruption_recovery() {
    let cfg = InputPolicyConfig {
        layouts: vec![
            LayoutCode::US,
            LayoutCode::RU,
            LayoutCode::parse("uk").unwrap(),
            LayoutCode::parse("pl-colem").unwrap(),
        ],
        active_index: 2,
        layout_scope: LayoutScope::PerWindow,
        caps_lock_mode: CapsLockMode::Control,
        swap_alt_super: true,
        repeat: KeyRepeatConfig {
            delay_ms: 280,
            rate_hz: 45,
        },
        touchpad: TouchpadPolicy {
            tap_to_click: false,
            natural_scroll: false,
            two_finger_right_click: true,
            three_finger_swipe: false,
            edge_palm_margin_pct: 18,
            dwt_enabled: true,
            dwt_window_ms: 350,
        },
        auto_disable_touchpad_on_mouse: true,
        device_profiles: vec![SavedDeviceProfile {
            id: DeviceId(42),
            bus: InputBus::UsbHid,
            class: InputClass::Mouse,
            vendor_id: 0x046D,
            product_id: 0xC08B,
            profile: PointerProfile {
                accel_profile: AccelProfile::FlatGaming,
                sensitivity_pct: 150,
                scroll_scale_pct: 80,
                left_handed: true,
            },
        }],
    };

    let bytes = cfg.encode().expect("encode valid config");
    assert_eq!(&bytes[..8], &INPUT_POLICY_MAGIC);
    let (decoded, err) = InputPolicyConfig::decode_or_default(&bytes);
    assert_eq!(err, None);
    assert_eq!(decoded, cfg);

    // Engine reconstructed from decoded config preserves everything cleanly.
    let engine = InputPolicyEngine::from_config(&decoded).unwrap();
    assert_eq!(
        engine.keymap().active_layout_for(FocusTargetId::DESKTOP),
        LayoutCode::UK
    );
    assert_eq!(
        engine.keymap().active_layout_for(FocusTargetId(777)),
        LayoutCode::UK
    );
    assert_eq!(engine.keymap().caps_lock_mode, CapsLockMode::Control);
    assert!(engine.keymap().swap_alt_super);
    assert!(engine.auto_disable_touchpad_on_mouse());
    assert_eq!(engine.touchpad().edge_palm_margin_pct, 18);

    // Fail-closed on truncation, bad magic, version mismatch, and bit flips across payload & CRC.
    assert!(InputPolicyConfig::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(InputPolicyConfig::decode(&[]).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(InputPolicyConfig::decode(&bad_magic).is_err());

    let mut bad_ver = bytes.clone();
    bad_ver[8] = 99;
    assert!(InputPolicyConfig::decode(&bad_ver).is_err());

    for pos in [10usize, 13, 19, bytes.len() - 5, bytes.len() - 1] {
        let mut flipped = bytes.clone();
        flipped[pos] ^= 0x01;
        let (fallback, err) = InputPolicyConfig::decode_or_default(&flipped);
        assert!(err.is_some(), "bit flip at {pos} must fail closed");
        assert_eq!(fallback, InputPolicyConfig::default());
    }
}

#[test]
fn hot_path_zero_heap_allocations_over_ten_thousand_events() {
    let mut engine = InputPolicyEngine::new();
    engine
        .keymap_mut()
        .set_layouts(&[LayoutCode::US, LayoutCode::RU, LayoutCode::DE])
        .unwrap();
    engine.keymap_mut().layout_scope = LayoutScope::PerWindow;
    engine.keymap_mut().caps_lock_mode = CapsLockMode::LayoutToggle;

    let kb = DeviceId(1);
    let tp = DeviceId(2);
    let ms = DeviceId(3);
    engine
        .connect_device(make_keyboard(1, InputBus::Ps2, "kbd"))
        .unwrap();
    engine.connect_device(make_touchpad(2)).unwrap();
    engine
        .connect_device(make_mouse(3, InputBus::UsbHid, "mouse", 0x046D, 0xC092))
        .unwrap();

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let usage = 0x04 + ((i % 20) as u8);
            let target = FocusTargetId((i % 4) + 1);
            if i % 50 == 0 {
                let _ = engine.set_focus_into(target, &mut |_| {});
            }
            if i % 25 == 0 {
                let _ = engine.keymap_mut().next_layout(target);
            }
            let _ = engine.process_key_event(RawKeyEvent {
                device_id: kb,
                usage,
                pressed: true,
                timestamp_ms: i * 10,
            });
            let _ = engine.process_pointer_event(RawPointerEvent {
                device_id: ms,
                dx: 3,
                dy: -2,
                scroll_v: 1,
                scroll_h: 0,
                button: Some((pointer_button::PRIMARY, i % 2 == 0)),
                finger_count: 0,
                is_tap: false,
                is_three_finger_swipe: false,
                surface_pos_pct: None,
                timestamp_ms: i * 10 + 2,
            });
            let _ = engine.process_pointer_event(RawPointerEvent {
                device_id: tp,
                dx: 1,
                dy: 1,
                scroll_v: 0,
                scroll_h: 0,
                button: None,
                finger_count: 1,
                is_tap: i % 10 == 0,
                is_three_finger_swipe: false,
                surface_pos_pct: Some((50, 50)),
                timestamp_ms: i * 10 + 5,
            });
            let _ = engine.process_key_event(RawKeyEvent {
                device_id: kb,
                usage,
                pressed: false,
                timestamp_ms: i * 10 + 8,
            });
        }
        let _ = engine.revoke_focus_into(FocusTargetId(1), &mut |_| {});
    });

    assert_eq!(
        allocs, 0,
        "hot-path input processing must make 0 heap allocations"
    );
}

#[test]
fn selftest_and_status_json_report_clean_state() {
    let (ok, selftest_json) = run_selftest();
    assert!(ok, "builtin selftest failed: {selftest_json}");
    assert!(selftest_json.contains("\"passed\":true"));
    assert!(selftest_json.contains("\"crninp01_ok\":true"));

    let mut engine = InputPolicyEngine::new();
    engine
        .connect_device(make_keyboard(1, InputBus::Ps2, "internal-kb"))
        .unwrap();
    let status = engine.status_json();
    assert!(status.contains("\"connected_count\":1"));
    assert!(status.contains("\"active_layout\":\"us\""));
    assert!(status.contains("\"label\":\"internal-kb\""));
}
