use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink};
use cranos_runtime::gpu_protocol::displays::{DisplayInventory, Mode};
use cranos_runtime::health;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    WifiCountersView, append_audio_input_buffer_into, append_audio_peak_level_into,
    append_cpu_triage_into, append_iface_detail_into, append_iface_title_into,
    append_mem_triage_into, append_screen_dims_into, append_u64_suffix_into,
    append_wifi_connected_detail_into, append_wifi_counters_line_into,
    append_wifi_scan_detail_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    format_bullets, format_paren_count, format_pct_space_stack, join_u64, join2,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::append_stream_title_into;
use cranos_runtime::system_config::{DisplayLayout, DisplayOutputPref};
use cranos_runtime::ui_frame_hotpath::{
    ReportMarkKind, report_line_mark, write_display_mode_into, write_drawing_stats_into,
    write_percent_into,
};
use cranos_shell::controls::{
    Badge, ButtonKind, Details, Group, PushButton, SectionTitle, Slider, TextField,
};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget};
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice, edit, type_into};

use super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};

pub(super) fn sound_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::Audio, || {});
    SectionTitle("Output".into());
    let (p_out, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let audio = &p_out.audio;
        let rows = Rows::default();
        let cfg = audio.cfg;
        let route = match (audio.speakers_active, audio.headset_active) {
            (true, true) => "Speakers and headset play now.",
            (true, false) => "The speakers play now.",
            (false, true) => "The headset plays now.",
            (false, false) => "Nothing plays now.",
        };
        let sh2 = Rc::clone(&sh);
        rows.row("Output device", route, move || {
            let sinks = [
                OutputSink::Auto,
                OutputSink::Speakers,
                OutputSink::Headset,
                OutputSink::Both,
            ]
            .map(|sink| {
                let next = AudioConfig {
                    output_sink: sink,
                    muted: false,
                    ..cfg
                };
                choice(
                    sink.label(),
                    cfg.output_sink == sink,
                    act(&sh2, UiAction::SetAudioConfig(next)),
                )
            });
            PopUp(&sh2, "sound:output", "Output device", sinks.into());
        });
        let level_row = |label: &'static str,
                         key: &'static str,
                         width: f32,
                         pct: u8,
                         update: fn(&mut AudioConfig, u8)| {
            let sh = Rc::clone(&sh);
            rows.row(label, "", move || {
                let sh2 = Rc::clone(&sh);
                Box(
                    Modifier::empty().width(width),
                    BoxSpec::default(),
                    move || {
                        let sh3 = Rc::clone(&sh2);
                        Slider(
                            key.into(),
                            label.into(),
                            f32::from(pct) / 100.0,
                            true,
                            move |value| {
                                let mut next = cfg;
                                update(&mut next, libm::roundf(value * 100.0) as u8);
                                act(&sh3, UiAction::SetAudioConfig(next))();
                            },
                        );
                    },
                );
                let mut pct_buf = [0u8; 8];
                hint(format_pct_space_stack(pct, &mut pct_buf));
            });
        };
        level_row(
            "Output volume",
            "sound:volume",
            240.0,
            cfg.volume_pct,
            |next, v| {
                next.volume_pct = v;
                next.muted = false;
            },
        );
        let mute = UiAction::SetAudioConfig(AudioConfig {
            muted: !cfg.muted,
            ..cfg
        });
        rows.switch_static("sound:mute", "Mute", "", cfg.muted, act(&sh, mute));
        level_row(
            "Speakers level",
            "sound:speakers_volume",
            200.0,
            cfg.speakers_volume_pct,
            |next, v| {
                next.speakers_volume_pct = v;
                next.speakers_muted = false;
            },
        );
        let spk_mute = UiAction::SetAudioConfig(AudioConfig {
            speakers_muted: !cfg.speakers_muted,
            ..cfg
        });
        rows.switch_static(
            "sound:speakers_mute",
            "Mute speakers",
            "",
            cfg.speakers_muted,
            act(&sh, spk_mute),
        );
        level_row(
            "Headset level",
            "sound:headset_volume",
            200.0,
            cfg.headset_volume_pct,
            |next, v| {
                next.headset_volume_pct = v;
                next.headset_muted = false;
            },
        );
        let vr_mute = UiAction::SetAudioConfig(AudioConfig {
            headset_muted: !cfg.headset_muted,
            ..cfg
        });
        rows.switch_static(
            "sound:headset_mute",
            "Mute headset",
            "",
            cfg.headset_muted,
            act(&sh, vr_mute),
        );
        let sh2 = Rc::clone(&sh);
        rows.row("Test sound", "", move || {
            button(
                &sh2,
                "sound:test",
                "Play",
                ButtonKind::Normal,
                UiAction::PlayAudioTestChime,
            )
        });
    });

    SectionTitle("Input".into());
    let (cfg, sh) = (props.audio.cfg, Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let microphone = UiAction::SetAudioConfig(AudioConfig {
            mic_enabled: !cfg.mic_enabled,
            ..cfg
        });
        rows.switch_static(
            "sound:microphone",
            "Microphone",
            "",
            cfg.mic_enabled,
            act(&sh, microphone),
        );
        let sh2 = Rc::clone(&sh);
        rows.row("Input device", "", move || {
            let sources = [MicSource::Auto, MicSource::Headset, MicSource::Off].map(|source| {
                let enabled = cfg.mic_enabled || source != MicSource::Off;
                let next = AudioConfig {
                    mic_source: source,
                    mic_enabled: enabled,
                    ..cfg
                };
                choice(
                    source.label(),
                    cfg.mic_source == source,
                    act(&sh2, UiAction::SetAudioConfig(next)),
                )
            });
            PopUp(&sh2, "sound:input", "Input device", sources.into());
        });
    });

    SectionTitle(format_paren_count(
        "Programs with Sound",
        props.audio.active_streams.len(),
        "",
    ));
    let p_streams = Rc::clone(props);
    Group(move || {
        let audio = &p_streams.audio;
        let rows = Rows::default();
        if audio.active_streams.is_empty() {
            rows.note("No program plays sound.");
        }
        for s in &audio.active_streams {
            let state = if s.muted {
                String::from("Muted")
            } else {
                let mut pct = String::with_capacity(8);
                write_percent_into(&mut pct, u64::from(s.gain_pct));
                pct
            };
            let mut title = String::with_capacity(s.kind.len() + 22);
            append_stream_title_into(&mut title, s.kind, s.id);
            let mut wait = String::with_capacity(24);
            append_u64_suffix_into(&mut wait, s.queued_frames as u64, " frames wait");
            rows.row(title, wait, move || hint(&state));
        }
    });

    SectionTitle("Hardware".into());
    let p_hw = Rc::clone(props);
    Group(move || {
        let audio = &p_hw.audio;
        let rows = Rows::default();
        rows.value(
            "Speakers",
            if audio.hda_ready {
                audio.hda_summary.as_str()
            } else {
                "No sound card was found"
            },
        );
        rows.value(
            "CranVR headset",
            if audio.headset_connected {
                "Connected"
            } else {
                "Not connected"
            },
        );
        let mut peaks = String::with_capacity(28);
        append_audio_peak_level_into(&mut peaks, audio.out_peak_pct, audio.mic_peak_pct);
        rows.value("Peak level", peaks);
        let mut buf_line = String::with_capacity(40);
        append_audio_input_buffer_into(&mut buf_line, audio.mic_packets, audio.mic_buffered_bytes);
        rows.value("Input buffer", buf_line);
        rows.value("Gaps in the output", join_u64("", audio.underruns));
    });
}

pub(super) fn network_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Network, move || {
        button(
            &sh,
            "network:dhcp",
            "Renew Address",
            ButtonKind::Normal,
            UiAction::NetworkDhcpRefresh,
        )
    });
    let p_if = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_if.interfaces.is_empty() {
            rows.note("No network adapter was found.");
        }
        for iface in &p_if.interfaces {
            let p = palette();
            let (state, color) = if iface.link_up {
                ("Connected", p.green)
            } else {
                ("Not connected", p.gray)
            };
            let mut detail = String::with_capacity(
                iface.ip.len() + iface.gw.len() + iface.driver.len() + iface.mac.len() + 44,
            );
            append_iface_detail_into(
                &mut detail,
                &iface.ip,
                &iface.gw,
                iface.speed_mbps,
                &iface.driver,
                &iface.mac,
            );
            let mut name = String::with_capacity(iface.kind.len() + iface.name.len() + 3);
            append_iface_title_into(&mut name, iface.kind, &iface.name);
            rows.row(name, detail, move || Badge(state.into(), color));
        }
    });

    SectionTitle("Wi-Fi".into());
    if props.wifi_info.airgap_blocked || !props.wifi_info.available {
        let p_wifi = Rc::clone(props);
        Group(move || {
            let airgap = p_wifi.wifi_info.airgap_blocked;
            let reason = if airgap {
                "The air gap is on, so CranOS does not use the wireless adapter."
            } else {
                p_wifi
                    .wifi_info
                    .last_error
                    .as_deref()
                    .unwrap_or("No supported Intel AX200 adapter was found.")
            };
            let color = if airgap {
                palette().orange
            } else {
                palette().gray
            };
            Rows::default().row("Wi-Fi is not available", reason, move || {
                Badge("Off".into(), color)
            });
        });
        return;
    }
    wifi_state(props, shared);
    wifi_join(props, shared);
    wifi_networks(props, shared);
}

fn wifi_state(props: &Rc<SystemViewProps>, shared: &Shared) {
    let notice = props
        .wifi_ui
        .notice
        .display_text(props.wifi_info.as_live_status());
    let (p_st, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let info = &p_st.wifi_info;
        let rows = Rows::default();
        let (name, detail) = match info.ssid.as_deref() {
            Some(ssid) if info.data_port_open => {
                let sec = info.security.unwrap_or("unknown");
                let mut d = String::with_capacity(38 + sec.len());
                append_wifi_connected_detail_into(
                    &mut d,
                    info.channel,
                    info.freq_mhz,
                    info.rssi_dbm,
                    sec,
                );
                (String::from(ssid), d)
            }
            Some(ssid) => (join2("Joining ", ssid), join2("State: ", info.state)),
            None => ("Not connected".into(), join2("State: ", info.state)),
        };
        let (sh, online, busy) = (Rc::clone(&sh), info.data_port_open, info.state != "idle");
        rows.row(name, detail, move || {
            if online {
                Badge("Connected".into(), palette().green);
            }
            if busy {
                button(
                    &sh,
                    "wifi:disconnect",
                    "Disconnect",
                    ButtonKind::Normal,
                    UiAction::WifiDisconnect,
                );
            }
        });
        if let Some(error) = &info.last_error {
            rows.note(join2("Last message: ", error));
        }
        if let Some(notice) = notice.as_deref() {
            rows.note(notice);
        }
        let mut stats_line = String::with_capacity(108 + info.fw_version.len());
        append_wifi_counters_line_into(
            &mut stats_line,
            &WifiCountersView {
                mac: info.mac,
                fw_version: &info.fw_version,
                tx_packets: info.tx_packets,
                rx_packets: info.rx_packets,
                tx_errors: info.tx_errors,
                rx_ccmp_errors: info.rx_ccmp_errors,
                rx_replays: info.rx_replays,
            },
        );
        rows.note(stats_line);
    });
}

fn wifi_join(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Join a Network".into());
    let (p_form, sh) = (Rc::clone(props), Rc::clone(shared));
    let [name, password] =
        [InputTarget::WifiSsid, InputTarget::WifiPassphrase].map(|field| props.cursor_in(field));
    Group(move || {
        let form = &p_form.wifi_ui;
        let rows = Rows::default();
        let (sh2, p_ssid) = (Rc::clone(&sh), Rc::clone(&p_form));
        rows.row("Network name", "", move || {
            let focus = type_into(&sh2, InputTarget::WifiSsid);
            TextField(
                "wifi:ssid".into(),
                None,
                p_ssid.wifi_ui.ssid_input.clone(),
                "Name".into(),
                name,
                Modifier::empty().width(260.0),
                focus,
            );
        });
        if !form.open_network {
            let (sh2, pass_len) = (Rc::clone(&sh), form.passphrase_len);
            rows.row("Password", "", move || {
                let focus = type_into(&sh2, InputTarget::WifiPassphrase);
                TextField(
                    "wifi:password".into(),
                    None,
                    format_bullets(pass_len),
                    "Password".into(),
                    password,
                    Modifier::empty().width(260.0),
                    focus,
                );
            });
        }
        rows.switch_static(
            "wifi:open",
            "Network without a password",
            "",
            form.open_network,
            edit(&sh, |s| {
                s.wifi.open_network = !s.wifi.open_network;
                s.wifi.clear_passphrase();
                if s.wifi.open_network && s.desktop.active_input == InputTarget::WifiPassphrase {
                    s.desktop.active_input = InputTarget::WifiSsid;
                }
            }),
        );
        rows.switch_static(
            "wifi:save",
            "Remember this network",
            "CranOS keeps the password in its private store.",
            form.save_profile,
            edit(&sh, |s| {
                s.wifi.save_profile = !s.wifi.save_profile;
                if !s.wifi.save_profile {
                    s.wifi.auto_connect = false;
                }
            }),
        );
        if form.save_profile {
            rows.switch_static(
                "wifi:auto",
                "Join this network automatically",
                "",
                form.auto_connect,
                edit(&sh, |s| {
                    s.wifi.auto_connect = !s.wifi.auto_connect;
                }),
            );
        }
        let sh2 = Rc::clone(&sh);
        rows.row("", "", move || {
            button(
                &sh2,
                "wifi:connect",
                "Join",
                ButtonKind::Primary,
                UiAction::WifiConnect,
            )
        });
    });
}

fn wifi_networks(props: &Rc<SystemViewProps>, shared: &Shared) {
    if !props.wifi_saved.is_empty() {
        SectionTitle("Known Networks".into());
        let (p_saved, sh) = (Rc::clone(props), Rc::clone(shared));
        Group(move || {
            let rows = Rows::default();
            for (idx, profile) in p_saved.wifi_saved.iter().enumerate() {
                let detail = if profile.auto_connect {
                    join2(profile.security, ", joins automatically")
                } else {
                    String::from(profile.security)
                };
                let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_saved));
                rows.row(profile.ssid.clone(), detail, move || {
                    let Some(profile) = p_row.wifi_saved.get(idx) else {
                        return;
                    };
                    let p_fg = Rc::clone(&p_row);
                    let forget = edit(&sh, move |s| {
                        if let Some(p) = p_fg.wifi_saved.get(idx) {
                            s.actions.push(UiAction::WifiForget(p.ssid.clone()));
                        }
                    });
                    let p_jn = Rc::clone(&p_row);
                    let join = edit(&sh, move |s| {
                        if let Some(p) = p_jn.wifi_saved.get(idx) {
                            s.actions.push(UiAction::WifiConnectSaved(p.ssid.clone()));
                        }
                    });
                    PushButton(
                        join2("wifi:forget:", &profile.ssid),
                        "Forget".into(),
                        ButtonKind::Destructive,
                        true,
                        forget,
                    );
                    PushButton(
                        join2("wifi:join:", &profile.ssid),
                        "Join".into(),
                        ButtonKind::Normal,
                        true,
                        join,
                    );
                });
            }
        });
    }
    SectionTitle(format_paren_count(
        "Other Networks",
        props.wifi_scans.len(),
        "",
    ));
    let (p_scans, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let sh2 = Rc::clone(&sh);
        rows.row("Search for networks", "", move || {
            button(
                &sh2,
                "wifi:scan",
                "Search",
                ButtonKind::Normal,
                UiAction::WifiScan,
            )
        });
        for (idx, entry) in p_scans.wifi_scans.iter().enumerate() {
            let name = if entry.ssid.is_empty() {
                "Hidden network".into()
            } else {
                entry.ssid.clone()
            };
            let mut detail = String::with_capacity(36 + entry.security.len());
            append_wifi_scan_detail_into(
                &mut detail,
                entry.channel,
                entry.freq_mhz,
                entry.rssi_dbm,
                entry.security,
            );
            let open = entry.security == "open";
            let joinable = entry.joinable && !entry.ssid.is_empty();
            let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_scans));
            rows.row(name, detail, move || {
                let p_pick = Rc::clone(&p_row);
                let pick = edit(&sh, move |s| {
                    if let Some(e) = p_pick.wifi_scans.get(idx) {
                        s.wifi.ssid_input.clone_from(&e.ssid);
                        s.wifi.clear_passphrase();
                        s.wifi.open_network = open;
                        s.desktop.active_input = if open {
                            InputTarget::WifiSsid
                        } else {
                            InputTarget::WifiPassphrase
                        };
                    }
                });
                PushButton(
                    String::new(),
                    "Choose".into(),
                    ButtonKind::Normal,
                    joinable,
                    pick,
                );
            });
        }
    });
}

pub(super) fn displays_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Displays, move || {
        button(
            &sh,
            "displays:vr",
            "Open CranVR",
            ButtonKind::Normal,
            UiAction::WinOpen(AppId::CranVr),
        );
        button(
            &sh,
            "displays:refresh",
            "Detect Displays",
            ButtonKind::Normal,
            UiAction::RefreshDisplays,
        );
    });
    let (width, height) = crate::fb::screen_dims();
    Group(move || {
        let mut main_dims = String::with_capacity(24);
        append_screen_dims_into(&mut main_dims, width, height);
        Rows::default().row("Main display", main_dims, || {
            Badge("In use".into(), palette().green);
        });
    });
    SectionTitle("Outputs of the Graphics Card".into());
    let (p_out, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let Some(outputs) = &p_out.display_outputs else {
            rows.note("The graphics service does not run. Open an app with GPU graphics or CranVR, then detect the displays again.");
            return;
        };
        if outputs.items.is_empty() {
            rows.note("The graphics service found no output.");
        }
        for (out_idx, output) in outputs.items.iter().enumerate() {
            output_rows(
                &rows,
                outputs,
                out_idx,
                p_out.cfg.display_pref(&output.name()),
                &sh,
            );
        }
    });
    SectionTitle("Virtual Displays".into());
    let (displays, connected) = (Rc::clone(&props.virtual_displays), props.vr_connected);
    Group(move || {
        let rows = Rows::default();
        if displays.is_empty() {
            rows.note(if connected {
                "The headset is connected and shows no virtual desktop."
            } else {
                "No virtual display is active. CranVR pairs a headset and opens one."
            });
        }
        for d in displays.iter() {
            let mut mode = String::with_capacity(32);
            write_display_mode_into(&mut mode, d.width, d.height, d.fps, None, false);
            rows.row(d.label.clone(), d.transport.clone(), move || hint(&mode));
        }
    });
}

fn output_rows(
    rows: &Rows,
    outputs: &Rc<DisplayInventory>,
    out_idx: usize,
    saved: Option<&DisplayOutputPref>,
    shared: &Shared,
) {
    let Some(output) = outputs.items.get(out_idx) else {
        return;
    };
    let name: Rc<str> = Rc::from(output.name());
    let p = palette();
    let (state, color) = match output.connected {
        Some(true) => ("Connected", p.green),
        Some(false) => ("Not connected", p.gray),
        None => ("Unknown", p.orange),
    };
    let best = output.current.as_ref().or(output.preferred_mode());
    let detail = match best {
        Some(m) => {
            let mut s = String::with_capacity(40);
            write_display_mode_into(
                &mut s,
                m.width,
                m.height,
                m.hz_rounded(),
                Some(output.mode_count as usize),
                false,
            );
            s
        }
        None => {
            let mut s = String::with_capacity(16);
            append_u64_suffix_into(&mut s, u64::from(output.mode_count), " modes");
            s
        }
    };
    let layout = saved.map_or(DisplayLayout::Mirror, |s| s.layout);
    // The present mode comes first, then the saved mode, then the mode that the display prefers.
    let mode = |m: &Mode| (m.width, m.height, m.millihz);
    let now = output
        .current
        .as_ref()
        .map(mode)
        .or(saved.map(|s| (s.width, s.height, s.millihz)))
        .or(output.preferred_mode().map(mode))
        .unwrap_or((1920, 1080, 60_000));
    let ready = output.connected == Some(true) && !output.modes.is_empty();
    let (sh, inv_row, name_row) = (Rc::clone(shared), Rc::clone(outputs), Rc::clone(&name));
    rows.row(&*name, detail, move || {
        Badge(state.into(), color);
        if !ready {
            return;
        }
        let Some(output) = inv_row.items.get(out_idx) else {
            return;
        };
        let mut choices = Vec::with_capacity(output.modes.len());
        for m in &output.modes {
            let mut label = String::with_capacity(32);
            write_display_mode_into(
                &mut label,
                m.width,
                m.height,
                m.hz_rounded(),
                None,
                m.is_preferred(),
            );
            let on = (m.width, m.height, m.hz_rounded()) == (now.0, now.1, (now.2 + 500) / 1000);
            let (width, height, millihz) = (m.width, m.height, m.millihz);
            let nm = Rc::clone(&name_row);
            choices.push(choice(
                label,
                on,
                edit(&sh, move |s| {
                    s.actions.push(UiAction::ApplyDisplayMode {
                        name: String::from(&*nm),
                        enabled: true,
                        width,
                        height,
                        millihz,
                        layout,
                    });
                }),
            ));
        }
        PopUp(
            &sh,
            &join2("display:mode:", &name_row),
            "Resolution",
            choices,
        );
        if !name_row.starts_with("eDP-") {
            let layouts = [
                DisplayLayout::Mirror,
                DisplayLayout::ExtendRight,
                DisplayLayout::ExtendLeft,
                DisplayLayout::Off,
            ];
            let choices = layouts.map(|l| {
                let nm = Rc::clone(&name_row);
                choice(
                    l.label(),
                    layout == l,
                    edit(&sh, move |s| {
                        s.actions.push(UiAction::ApplyDisplayMode {
                            name: String::from(&*nm),
                            enabled: l != DisplayLayout::Off,
                            width: now.0,
                            height: now.1,
                            millihz: now.2,
                            layout: l,
                        });
                    }),
                )
            });
            PopUp(
                &sh,
                &join2("display:layout:", &name_row),
                "Arrangement",
                choices.into(),
            );
        }
    });
}

pub(super) fn snapshot_store_row(rows: &Rows) {
    use cranos_runtime::snapshot_store_init::StoreInitPhase;
    let phase = crate::vm_snapshot_store::create::phase();
    let detail = phase.detail();
    match phase {
        StoreInitPhase::Idle => rows.value("Saved program memory", detail),
        StoreInitPhase::Creating { paused: true, .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Paused".into(), palette().orange)
            });
        }
        StoreInitPhase::Creating { paused: false, .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Preparing".into(), palette().accent)
            });
        }
        StoreInitPhase::Ready { .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Ready".into(), palette().green)
            });
        }
        StoreInitPhase::Unavailable { .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Not saved".into(), palette().orange)
            });
        }
    }
}

pub(super) fn diagnostics_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (sh, has_model) = (Rc::clone(shared), props.has_model);
    title(SystemTab::Triage, move || {
        if has_model {
            button(
                &sh,
                "diagnostics:ask",
                "Ask the AI Model",
                ButtonKind::Normal,
                UiAction::DiagnoseTriageWithLlm,
            );
        }
        button(
            &sh,
            "diagnostics:refresh",
            "Check Again",
            ButtonKind::Normal,
            UiAction::RefreshTriage,
        );
    });
    let (p_mem, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let (runs, sh) = (p_mem.memory.runs, Rc::clone(&sh));
        rows.row(p_mem.memory.line(), p_mem.memory.detail(), move || {
            if !runs {
                button(
                    &sh,
                    "diagnostics:memory",
                    "Check Memory Again",
                    ButtonKind::Normal,
                    UiAction::CheckMemory,
                );
            }
        });
        snapshot_store_row(&rows);
    });
    let p_rep = Rc::clone(props);
    let checking = crate::triage_look::is_running();
    Group(move || {
        let p = palette();
        let rows = Rows::default();
        if p_rep.report.is_empty() || checking {
            rows.note("The check of the hardware runs.");
        }
        for part in health::parts(&p_rep.report) {
            let (word, color) = match part.state {
                health::State::Good => ("Good", p.green),
                health::State::Warning => ("Warning", p.orange),
                health::State::Problem => ("Problem", p.red),
            };
            rows.row(part.name, part.text, move || Badge(word.into(), color));
        }
    });
    let p_det = Rc::clone(props);
    Details("diagnostics:details".into(), move || {
        computer(&p_det);
        let p_lines = Rc::clone(&p_det);
        Group(move || {
            let base = p_lines.report.as_ptr() as usize;
            for line in p_lines.report.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let start = line.as_ptr() as usize - base;
                let end = start + line.len();
                ReportLine(Rc::clone(&p_lines.report), start, end);
            }
        });
    });
}

fn computer(props: &Rc<SystemViewProps>) {
    let p_sys = Rc::clone(props);
    Group(move || {
        let sys = &p_sys.sys;
        let present = crate::fb::ui_present_stats();
        let mut drawing = String::with_capacity(112);
        write_drawing_stats_into(
            &mut drawing,
            present.mode,
            present.last_us,
            present.avg_us,
            present.gpu_blits,
            present.cpu_blits,
            present.total_bytes,
        );
        let mut proc_line = String::with_capacity(sys.cpu_brand.len() + sys.simd_label.len() + 36);
        append_cpu_triage_into(
            &mut proc_line,
            &sys.cpu_brand,
            sys.logical_cores,
            sys.physical_cores,
            &sys.simd_label,
        );
        let mut handoff = String::with_capacity(24);
        append_u64_suffix_into(&mut handoff, sys.barrier_ns, " ns");
        let mut mem_line = String::with_capacity(56);
        append_mem_triage_into(&mut mem_line, sys.ram_mib, sys.huge_pages_1g, sys.arena_mib);
        let mut boot_line = String::with_capacity(24);
        append_u64_suffix_into(&mut boot_line, sys.boot_ms, " ms");
        let rows = Rows::default();
        rows.row("Processor", proc_line, || {});
        rows.row("Core handoff", handoff, || {});
        rows.row("Memory", mem_line, || {});
        rows.row("Storage", sys.storage_summary.as_str(), || {});
        rows.row("Display", sys.gop_res.as_str(), || {});
        rows.row("Drawing", drawing, || {});
        rows.row("Input", sys.input_summary.as_str(), || {});
        rows.row("Network", sys.net_summary.as_str(), || {});
        rows.row("Sound", sys.audio_summary.as_str(), || {});
        rows.row("Start", boot_line, || {});
    });
}

#[composable]
fn ReportLine(report: Rc<str>, start: usize, end: usize) {
    let p = palette();
    let line_slice = &report[start..end];
    let body = line_slice.trim_start();
    let mark = report_line_mark(line_slice).map(|(kind, name, offset)| {
        let color = match kind {
            ReportMarkKind::Problem => p.red,
            ReportMarkKind::Warning => p.orange,
            ReportMarkKind::Good => p.green,
        };
        (name, color, offset)
    });
    let heading = body.ends_with(':') && !line_slice.starts_with(' ');
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(
            0.0,
            if heading || mark.is_some() {
                space::XS
            } else {
                1.0
            },
        ),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let line = &report[start..end];
            match mark {
                Some((name, color, offset)) => {
                    Badge(String::from(name), color);
                    Text(
                        String::from(&line[offset..]),
                        Modifier::empty().weight(1.0),
                        text(p.label, size::BODY),
                    );
                }
                None => {
                    let style = if heading {
                        strong(p.label, size::BODY)
                    } else {
                        text(p.label_secondary, size::CAPTION)
                    };
                    Text(String::from(line), Modifier::empty(), style);
                }
            }
        },
    );
}
