use alloc::string::String;

use cranos_runtime::audio::mixer::Source;
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    AudioOutputAction, AudioStreamGainKind, parse_audio_http_patch,
};

use crate::hda;

use super::routing::{apply_config, config, play_test_chime};
use super::status::status_json;

pub fn apply_http_json(payload: &str) -> Result<String, String> {
    let patch = parse_audio_http_patch(payload, config()).map_err(String::from)?;

    if patch.cfg_changed {
        apply_config(patch.cfg)?;
    }

    if let Some(sg_res) = patch.stream_gain {
        let sg = sg_res.map_err(String::from)?;
        let updated = match sg.kind {
            AudioStreamGainKind::VrGame => hda::stream::set_source_gain(
                Source::Process(hda::stream::VR_GAME_SOURCE_ID),
                sg.gain_pct,
                sg.muted,
            ),
            AudioStreamGainKind::Native => {
                hda::stream::set_source_gain(Source::Process(sg.id), sg.gain_pct, sg.muted)
            }
            AudioStreamGainKind::Container => {
                hda::stream::set_container_gain(sg.id, sg.gain_pct, sg.muted)
            }
        };
        if !updated {
            return Err(String::from("matching active audio stream not found"));
        }
    }

    if let Some(action) = patch.output_action {
        match action {
            AudioOutputAction::Disconnect => {
                hda::disconnect_output().map_err(String::from)?;
            }
            AudioOutputAction::Restart => {
                hda::restart_output().map_err(String::from)?;
            }
        }
    }

    if patch.test_tone {
        let _ = play_test_chime();
    }

    Ok(status_json())
}

pub fn disconnect_output_http_json() -> Result<String, String> {
    hda::disconnect_output().map_err(String::from)?;
    Ok(status_json())
}

pub fn restart_output_http_json() -> Result<String, String> {
    hda::restart_output().map_err(String::from)?;
    Ok(status_json())
}
