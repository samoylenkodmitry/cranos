use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_audio_input_buffer_into, append_audio_peak_level_into, append_u64_suffix_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    format_paren_count, format_pct_space_stack, join_u64,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::append_stream_title_into;
use cranos_runtime::ui_frame_hotpath::write_percent_into;
use cranos_shell::controls::{ButtonKind, Group, SectionTitle, Slider};
use cranpose::prelude::*;

use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice};

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};

pub(in crate::system_ui) fn sound_page(props: &Rc<SystemViewProps>, shared: &Shared) {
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
