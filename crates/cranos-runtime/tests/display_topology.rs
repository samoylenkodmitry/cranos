use cranos_runtime::display_topology::{
    CONFIG_MAGIC, ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayRect,
    DisplayTopology, LayoutArrangement, MonitorConfigPatch, TopologyError, TopologyUpdate,
    select_preferred_mode,
};
use cranos_runtime::gpu_protocol::displays::{Connector, DisplayInventory, Mode};

fn edp_1080p_144hz() -> ConnectedOutput {
    ConnectedOutput {
        connector_id: 101,
        name: String::from("eDP-1"),
        crtc: 41,
        current_mode: Some(ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 144_014,
            preferred: true,
        }),
        modes: vec![
            ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 144_014,
                preferred: true,
            },
            ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 60_000,
                preferred: false,
            },
            ConnectorMode {
                width: 1280,
                height: 720,
                refresh_mhz: 60_000,
                preferred: false,
            },
        ],
    }
}

fn hdmi_4k_20_modes(mark_24hz_preferred: bool) -> ConnectedOutput {
    // Realistic 20-mode 4K HDMI-A-1 table including 60/50/30/25/24 Hz at 3840x2160.
    let modes = vec![
        ConnectorMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 24_000,
            preferred: mark_24hz_preferred,
        },
        ConnectorMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 25_000,
            preferred: false,
        },
        ConnectorMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 30_000,
            preferred: false,
        },
        ConnectorMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 50_000,
            preferred: false,
        },
        ConnectorMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 60_000,
            preferred: !mark_24hz_preferred,
        },
        ConnectorMode {
            width: 2560,
            height: 1440,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 2560,
            height: 1440,
            refresh_mhz: 120_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1200,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 120_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 50_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 30_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 24_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1680,
            height: 1050,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1600,
            height: 900,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1280,
            height: 1024,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1280,
            height: 720,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1280,
            height: 720,
            refresh_mhz: 50_000,
            preferred: false,
        },
        ConnectorMode {
            width: 1024,
            height: 768,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 800,
            height: 600,
            refresh_mhz: 60_000,
            preferred: false,
        },
    ];
    assert_eq!(modes.len(), 20);
    ConnectedOutput {
        connector_id: 102,
        name: String::from("HDMI-A-1"),
        crtc: 42,
        current_mode: Some(modes[0]),
        modes,
    }
}

#[test]
fn real_dual_head_selects_native_highest_hz_extends_to_5760x2160_and_clamps_pointer() {
    let edp = edp_1080p_144hz();
    // Even if 24 Hz carries the DRM preferred flag, 60 Hz at the same native 4K resolution MUST win.
    for mark_24hz_preferred in [false, true] {
        let hdmi = hdmi_4k_20_modes(mark_24hz_preferred);
        let chosen_edp = select_preferred_mode(&edp.modes).expect("eDP mode");
        let chosen_hdmi = select_preferred_mode(&hdmi.modes).expect("HDMI mode");

        assert_eq!(
            (chosen_edp.width, chosen_edp.height, chosen_edp.refresh_mhz),
            (1920, 1080, 144_014)
        );
        assert_eq!(
            (
                chosen_hdmi.width,
                chosen_hdmi.height,
                chosen_hdmi.refresh_mhz
            ),
            (3840, 2160, 60_000)
        );

        let store = DisplayProfileStore::new();
        let topo = DisplayTopology::reconcile(&[edp.clone(), hdmi], &store, Some(8u64 << 30))
            .expect("dual-head reconcile");
        assert_eq!(topo.primary_connector, "eDP-1");
        assert_eq!(topo.virtual_physical_width, 5760);
        assert_eq!(topo.virtual_physical_height, 2160);
        assert_eq!(topo.virtual_logical_width, 5760);
        assert_eq!(topo.virtual_logical_height, 2160);

        let p_edp = topo.placement("eDP-1").unwrap();
        let p_hdmi = topo.placement("HDMI-A-1").unwrap();
        assert_eq!(
            p_edp.physical_rect,
            DisplayRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );
        assert_eq!(
            p_hdmi.physical_rect,
            DisplayRect {
                x: 1920,
                y: 0,
                width: 3840,
                height: 2160,
            }
        );
        assert!(!p_edp.physical_rect.overlaps(&p_hdmi.physical_rect));

        // Heterogeneous dead zone below eDP-1 (500, 1500) clamps onto eDP-1's bottom edge;
        // point near HDMI-A-1's lower-left edge (1910, 1500) snaps cleanly onto HDMI-A-1.
        assert_eq!(topo.monitor_at_logical(500, 1500), None);
        assert_eq!(topo.clamp_logical_pointer(500, 1500), (500, 1079));
        assert_eq!(topo.clamp_logical_pointer(1910, 1500), (1920, 1500));
        assert_eq!(topo.clamp_logical_pointer(9999, 9999), (5759, 2159));
        assert_eq!(
            topo.monitor_at_logical(2500, 1800).map(|m| m.name.as_str()),
            Some("HDMI-A-1")
        );
    }

    // Per-monitor HiDPI scaling: 100% on 1080p eDP-1 + 200% on 4K HDMI-A-1 yields matched 1080p
    // logical height (3840x1080 logical desktop, 5760x2160 physical scanout).
    let outputs = [edp, hdmi_4k_20_modes(false)];
    let mut store = DisplayProfileStore::new();
    let scaled = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendRight),
            primary: Some(String::from("eDP-1")),
            monitors: vec![
                MonitorConfigPatch {
                    name: String::from("eDP-1"),
                    scale_pct: Some(100),
                    ..Default::default()
                },
                MonitorConfigPatch {
                    name: String::from("HDMI-A-1"),
                    scale_pct: Some(200),
                    ..Default::default()
                },
            ],
            reset_auto: false,
        },
        Some(8u64 << 30),
    )
    .expect("scaled dual-head");
    assert_eq!(
        (
            scaled.virtual_physical_width,
            scaled.virtual_physical_height
        ),
        (5760, 2160)
    );
    assert_eq!(
        (scaled.virtual_logical_width, scaled.virtual_logical_height),
        (3840, 1080)
    );
    let (mon, px, py) = scaled.logical_to_monitor_pixel(2920, 540).unwrap();
    assert_eq!(mon.name, "HDMI-A-1");
    assert_eq!((px, py), (2000, 1080));
}

#[test]
fn hotplug_disconnect_promotes_survivor_and_reconnect_restores_persisted_4k60_layout() {
    let edp = edp_1080p_144hz();
    let hdmi = hdmi_4k_20_modes(false);
    let mut store = DisplayProfileStore::new();

    // User makes 4K@60 HDMI-A-1 primary at 150% scale with eDP-1 extended to the right.
    let initial = DisplayTopology::apply_update(
        &[edp.clone(), hdmi.clone()],
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendRight),
            primary: Some(String::from("HDMI-A-1")),
            monitors: vec![MonitorConfigPatch {
                name: String::from("HDMI-A-1"),
                width: Some(3840),
                height: Some(2160),
                refresh_mhz: Some(60_000),
                scale_pct: Some(150),
                ..Default::default()
            }],
            reset_auto: false,
        },
        Some(8u64 << 30),
    )
    .expect("configure primary 4K");
    assert_eq!(initial.primary_connector, "HDMI-A-1");

    // Persist across simulated reboot via CRNDSP01 + CRC32.
    let persisted = store.encode();
    assert!(persisted.starts_with(CONFIG_MAGIC));
    let reloaded = DisplayProfileStore::decode(&persisted).expect("CRNDSP01 decode");
    assert_eq!(reloaded, store);

    // Hotplug disconnect primary HDMI-A-1: eDP-1 MUST become primary at (0, 0) with zero stranded coords.
    let solo = DisplayTopology::reconcile(core::slice::from_ref(&edp), &reloaded, Some(8u64 << 30))
        .expect("hotplug fallback to eDP-1");
    assert_eq!(solo.primary_connector, "eDP-1");
    assert_eq!(solo.active_display_count(), 1);
    assert_eq!(
        (solo.virtual_physical_width, solo.virtual_physical_height),
        (1920, 1080)
    );
    assert_eq!(solo.clamp_logical_pointer(3000, 1500), (1919, 1079));

    // Reconnect HDMI-A-1: saved 4K@60Hz, 150% scale, and primary role MUST restore automatically.
    let restored = DisplayTopology::reconcile(&[edp, hdmi], &reloaded, Some(8u64 << 30))
        .expect("reconnect restores 4K60");
    assert_eq!(restored.primary_connector, "HDMI-A-1");
    let p_hdmi = restored.placement("HDMI-A-1").unwrap();
    assert_eq!(
        (
            p_hdmi.mode.width,
            p_hdmi.mode.height,
            p_hdmi.mode.refresh_mhz
        ),
        (3840, 2160, 60_000)
    );
    assert_eq!(p_hdmi.scale_pct, 150);
    assert!(p_hdmi.primary);
    assert_eq!(p_hdmi.physical_rect.x, 0);
}

#[test]
fn fail_closed_validation_rejects_bad_modes_all_disabled_overlaps_and_corrupt_crc() {
    // Reject zero/tiny/oversized modes fail-closed.
    assert_eq!(
        select_preferred_mode(&[
            ConnectorMode {
                width: 0,
                height: 0,
                refresh_mhz: 60_000,
                preferred: true,
            },
            ConnectorMode {
                width: 160,
                height: 120,
                refresh_mhz: 60_000,
                preferred: true,
            },
            ConnectorMode {
                width: 16384,
                height: 8192,
                refresh_mhz: 60_000,
                preferred: true,
            },
        ]),
        None
    );

    // Fallback when no preferred flag is set picks largest pixel area then highest refresh.
    let no_pref = select_preferred_mode(&[
        ConnectorMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 144_000,
            preferred: false,
        },
        ConnectorMode {
            width: 2560,
            height: 1440,
            refresh_mhz: 60_000,
            preferred: false,
        },
        ConnectorMode {
            width: 2560,
            height: 1440,
            refresh_mhz: 165_000,
            preferred: false,
        },
    ])
    .expect("fallback mode");
    assert_eq!(
        (no_pref.width, no_pref.height, no_pref.refresh_mhz),
        (2560, 1440, 165_000)
    );

    let outputs = [edp_1080p_144hz(), hdmi_4k_20_modes(false)];
    let mut store = DisplayProfileStore::new();
    let before = store.clone();

    // Disabling all connected monitors is rejected transactionally.
    assert_eq!(
        DisplayTopology::apply_update(
            &outputs,
            &mut store,
            &TopologyUpdate {
                monitors: vec![
                    MonitorConfigPatch {
                        name: String::from("eDP-1"),
                        enabled: Some(false),
                        ..Default::default()
                    },
                    MonitorConfigPatch {
                        name: String::from("HDMI-A-1"),
                        enabled: Some(false),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            Some(8u64 << 30),
        ),
        Err(TopologyError::AtLeastOneActiveDisplayRequired)
    );
    assert_eq!(store, before);

    // Unsupported mode and out-of-range scale are rejected cleanly.
    assert_eq!(
        DisplayTopology::apply_update(
            &outputs,
            &mut store,
            &TopologyUpdate {
                monitors: vec![MonitorConfigPatch {
                    name: String::from("HDMI-A-1"),
                    width: Some(3840),
                    height: Some(2160),
                    refresh_mhz: Some(240_000),
                    ..Default::default()
                }],
                ..Default::default()
            },
            Some(8u64 << 30),
        ),
        Err(TopologyError::UnsupportedMode)
    );
    assert_eq!(
        DisplayTopology::apply_update(
            &outputs,
            &mut store,
            &TopologyUpdate {
                monitors: vec![MonitorConfigPatch {
                    name: String::from("eDP-1"),
                    scale_pct: Some(50),
                    ..Default::default()
                }],
                ..Default::default()
            },
            Some(8u64 << 30),
        ),
        Err(TopologyError::InvalidScale)
    );

    // Overlapping custom placement rejected strictly by apply_update.
    assert_eq!(
        DisplayTopology::apply_update(
            &outputs,
            &mut store,
            &TopologyUpdate {
                arrangement: Some(LayoutArrangement::Custom),
                monitors: vec![
                    MonitorConfigPatch {
                        name: String::from("eDP-1"),
                        x: Some(0),
                        y: Some(0),
                        ..Default::default()
                    },
                    MonitorConfigPatch {
                        name: String::from("HDMI-A-1"),
                        x: Some(1000),
                        y: Some(0),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            Some(8u64 << 30),
        ),
        Err(TopologyError::OverlappingCustomPlacement)
    );

    // Insufficient scanout VRAM rejected cleanly.
    assert!(matches!(
        DisplayTopology::reconcile(&outputs, &store, Some(4 << 20)),
        Err(TopologyError::InsufficientScanoutVram { .. })
    ));

    // Corrupt CRNDSP01 CRC fails closed in decode() and falls back cleanly in decode_or_default().
    let mut bytes = store.encode();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x55;
    assert_eq!(
        DisplayProfileStore::decode(&bytes),
        Err(TopologyError::CorruptConfig)
    );
    assert_eq!(
        DisplayProfileStore::decode_or_default(&bytes),
        DisplayProfileStore::default()
    );
}

#[test]
fn arrangements_protocol_conversion_and_single_hotplug_recovery() {
    // Convert directly from gpu_protocol::displays::DisplayInventory (skipping disconnected outputs).
    let inv = DisplayInventory {
        total: 3,
        items: vec![
            Connector {
                id: 101,
                kind: 14, // eDP
                index: 1,
                connected: Some(true),
                crtc: 41,
                current: Some(Mode {
                    width: 1920,
                    height: 1080,
                    millihz: 144_014,
                    flags: 1,
                }),
                mode_count: 1,
                modes: vec![Mode {
                    width: 1920,
                    height: 1080,
                    millihz: 144_014,
                    flags: 1,
                }],
            },
            Connector {
                id: 102,
                kind: 11, // HDMI-A
                index: 1,
                connected: Some(true),
                crtc: 42,
                current: Some(Mode {
                    width: 3840,
                    height: 2160,
                    millihz: 24_000,
                    flags: 0,
                }),
                mode_count: 2,
                modes: vec![
                    Mode {
                        width: 3840,
                        height: 2160,
                        millihz: 24_000,
                        flags: 1,
                    },
                    Mode {
                        width: 3840,
                        height: 2160,
                        millihz: 60_000,
                        flags: 0,
                    },
                ],
            },
            Connector {
                id: 103,
                kind: 10, // DP (disconnected)
                index: 1,
                connected: Some(false),
                crtc: 0,
                current: None,
                mode_count: 0,
                modes: vec![],
            },
        ],
    };
    let outputs = ConnectedOutput::list_from_inventory(&inv);
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].name, "eDP-1");
    assert_eq!(outputs[1].name, "HDMI-A-1");

    let mut store = DisplayProfileStore::new();
    // ExtendLeft places HDMI-A-1 at x=0 and eDP-1 at x=3840 (normalized to origin).
    let left = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendLeft),
            primary: Some(String::from("eDP-1")),
            ..Default::default()
        },
        Some(8u64 << 30),
    )
    .expect("ExtendLeft");
    assert_eq!(left.placement("HDMI-A-1").unwrap().physical_rect.x, 0);
    assert_eq!(left.placement("eDP-1").unwrap().physical_rect.x, 3840);

    // ExtendAbove stacks HDMI-A-1 above eDP-1; ExtendBelow stacks HDMI-A-1 below eDP-1.
    let above = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendAbove),
            ..Default::default()
        },
        Some(8u64 << 30),
    )
    .expect("ExtendAbove");
    assert_eq!(above.placement("HDMI-A-1").unwrap().physical_rect.y, 0);
    assert_eq!(above.placement("eDP-1").unwrap().physical_rect.y, 2160);
    assert_eq!(above.virtual_physical_height, 3240);

    let below = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendBelow),
            ..Default::default()
        },
        Some(8u64 << 30),
    )
    .expect("ExtendBelow");
    assert_eq!(below.placement("eDP-1").unwrap().physical_rect.y, 0);
    assert_eq!(below.placement("HDMI-A-1").unwrap().physical_rect.y, 1080);

    // Mirror places both monitors at (0, 0).
    let mirror = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::Mirror),
            ..Default::default()
        },
        Some(8u64 << 30),
    )
    .expect("Mirror");
    assert_eq!(mirror.placement("eDP-1").unwrap().physical_rect.x, 0);
    assert_eq!(mirror.placement("HDMI-A-1").unwrap().physical_rect.x, 0);
    assert_eq!(mirror.virtual_physical_width, 3840);

    // Single("HDMI-A-1") disables eDP-1; if HDMI-A-1 is then unplugged, reconcile MUST automatically
    // re-enable surviving eDP-1 and promote it to primary so the screen never goes dark!
    let single = DisplayTopology::apply_update(
        &outputs,
        &mut store,
        &TopologyUpdate {
            arrangement: Some(LayoutArrangement::Single(String::from("HDMI-A-1"))),
            ..Default::default()
        },
        Some(8u64 << 30),
    )
    .expect("Single HDMI-A-1");
    assert!(!single.placement("eDP-1").unwrap().enabled);
    assert!(single.placement("HDMI-A-1").unwrap().enabled);

    let recovered = DisplayTopology::reconcile(&[outputs[0].clone()], &store, Some(8u64 << 30))
        .expect("recover");
    assert_eq!(recovered.active_display_count(), 1);
    assert_eq!(recovered.primary_connector, "eDP-1");
    assert!(recovered.placement("eDP-1").unwrap().enabled);
    assert_eq!(recovered.placement("eDP-1").unwrap().physical_rect.x, 0);
}
