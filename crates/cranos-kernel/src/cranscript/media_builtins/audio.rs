use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::cranscript::Val;
use cranos_runtime::tools_script_mload_hotpath::write_cranscript_audio_played_into;

use crate::hda;

pub(super) fn call(name: &str, args: &[Val]) -> Option<Result<Val, String>> {
    let res = match name {
        "audio_ready" => Ok(Val::Bool(hda::is_ready())),
        "audio_beep" => (|| {
            let freq = args.first().ok_or("audio_beep(freq,ms)")?.as_f64()?;
            let ms = args
                .get(1)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(180)
                .clamp(15, 3000) as u32;
            let dur =
                hda::play_tone_blocking(freq, ms, hda::WaveKind::Sine).map_err(String::from)?;
            Ok(Val::Int(dur as i64))
        })(),
        "audio_wave" => (|| {
            let freq = args.first().ok_or("audio_wave(freq,ms,wave)")?.as_f64()?;
            let ms = args
                .get(1)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(180)
                .clamp(15, 3000) as u32;
            let w = args
                .get(2)
                .map(Val::as_str_cow)
                .unwrap_or(Cow::Borrowed("sine"));
            let dur = hda::play_tone_blocking(freq, ms, hda::WaveKind::parse(&w))
                .map_err(String::from)?;
            Ok(Val::Int(dur as i64))
        })(),
        "audio_sfx" => (|| {
            let freq = args.first().ok_or("audio_sfx(freq,ms,wave)")?.as_f64()?;
            let ms = args
                .get(1)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(80)
                .clamp(15, 2000) as u32;
            let w = args
                .get(2)
                .map(Val::as_str_cow)
                .unwrap_or(Cow::Borrowed("square"));
            Ok(Val::Bool(hda::play_sfx_async(
                freq,
                ms,
                hda::WaveKind::parse(&w),
            )))
        })(),
        "audio_chord" => (|| {
            let spec = args
                .first()
                .ok_or("audio_chord(spec,ms,wave)")?
                .as_str_cow();
            let ms = args
                .get(1)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(180)
                .clamp(15, 2000) as u32;
            let w = args
                .get(2)
                .map(Val::as_str_cow)
                .unwrap_or(Cow::Borrowed("sine"));
            Ok(Val::Bool(hda::play_chord_async(
                &spec,
                ms,
                hda::WaveKind::parse(&w),
            )))
        })(),
        "audio_drum" => (|| {
            let kind = args
                .first()
                .ok_or("audio_drum(kick|snare|hihat|clap|tom)")?
                .as_str_cow();
            Ok(Val::Bool(hda::play_drum_async(&kind)))
        })(),
        "audio_play" => (|| {
            let melody = args.first().ok_or("audio_play(melody)")?.as_str_cow();
            let w = args
                .get(1)
                .map(Val::as_str_cow)
                .unwrap_or(Cow::Borrowed("sine"));
            let (n, dur) =
                hda::play_melody(&melody, hda::WaveKind::parse(&w)).map_err(String::from)?;
            let mut out = String::with_capacity(32);
            write_cranscript_audio_played_into(&mut out, n, dur);
            Ok(Val::Str(out))
        })(),
        "audio_stop" => {
            hda::stop();
            Ok(Val::Null)
        }
        _ => return None,
    };
    Some(res)
}
