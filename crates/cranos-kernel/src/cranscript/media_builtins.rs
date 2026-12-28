use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::cranscript::{SystemsExecCtx, Val};
use cranos_runtime::tools_script_mload_hotpath::write_cranscript_audio_played_into;

use crate::input::{self, InputEvent, KeyCode};
use crate::{cpu, fb, hda, net, power, ps2, xhci};

fn poll_key_string() -> String {
    ps2::poll();
    xhci::poll_transfers_only();
    input::poll_serial();
    while let Some(ev) = input::pop() {
        if let InputEvent::KeyDown { key, .. } = ev {
            return match key {
                KeyCode::Escape => String::from("ESC"),
                KeyCode::Enter => String::from("ENTER"),
                KeyCode::Up => String::from("UP"),
                KeyCode::Down => String::from("DOWN"),
                KeyCode::Left => String::from("LEFT"),
                KeyCode::Right => String::from("RIGHT"),
                KeyCode::Char(' ') => String::from("SPACE"),
                KeyCode::Char(c) => {
                    let mut buf = [0u8; 4];
                    String::from(c.encode_utf8(&mut buf))
                }
                _ => String::new(),
            };
        }
    }
    String::new()
}

pub(super) fn call_media(
    name: &str,
    args: &[Val],
    ctx: &mut SystemsExecCtx,
) -> Option<Result<Val, String>> {
    let res = match name {
        "fb_width" | "width" => Ok(Val::Int(fb::canvas_dims().0 as i64)),
        "fb_height" | "height" => Ok(Val::Int(fb::canvas_dims().1 as i64)),
        "fb_begin" | "begin_frame" => {
            fb::canvas_begin_doublebuf();
            Ok(Val::Null)
        }
        "fb_present" | "present" => {
            fb::canvas_present();
            ctx.record_interactive_frame();
            Ok(Val::Null)
        }
        "fb_cursor" | "cursor" => {
            let show = args.first().map(Val::is_truthy).unwrap_or(true);
            fb::canvas_set_cursor(show);
            Ok(Val::Null)
        }
        "fb_rgb" | "rgb" => (|| {
            let r = args.first().ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
            let g = args.get(1).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
            let b = args.get(2).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
            Ok(Val::Int(((r << 16) | (g << 8) | b) as i64))
        })(),
        "fb_clear" | "clear" => {
            let rgb = args
                .first()
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(0x0A0E17) as u32;
            fb::canvas_clear(rgb);
            Ok(Val::Null)
        }
        "fb_pixel" | "pixel" => (|| {
            let x = args.first().ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
            let y = args.get(1).ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
            let rgb = args.get(2).ok_or("fb_pixel(x,y,rgb)")?.as_i64()? as u32;
            fb::canvas_pixel(x, y, rgb);
            Ok(Val::Null)
        })(),
        "fb_rect" | "rect" => (|| {
            let x = args.first().ok_or("fb_rect(x,y,w,h,rgb)")?.as_i64()?;
            let y = args.get(1).ok_or("fb_rect")?.as_i64()?;
            let w = args.get(2).ok_or("fb_rect")?.as_i64()?;
            let h = args.get(3).ok_or("fb_rect")?.as_i64()?;
            let rgb = args.get(4).ok_or("fb_rect")?.as_i64()? as u32;
            fb::canvas_rect(x, y, w, h, rgb);
            Ok(Val::Null)
        })(),
        "fb_grad_v" | "grad_v" => (|| {
            let x = args.first().ok_or("fb_grad_v(x,y,w,h,c0,c1)")?.as_i64()?;
            let y = args.get(1).ok_or("fb_grad_v")?.as_i64()?;
            let w = args.get(2).ok_or("fb_grad_v")?.as_i64()?;
            let h = args.get(3).ok_or("fb_grad_v")?.as_i64()?;
            let c0 = args.get(4).ok_or("fb_grad_v")?.as_i64()? as u32;
            let c1 = args.get(5).ok_or("fb_grad_v")?.as_i64()? as u32;
            fb::canvas_grad_v(x, y, w, h, c0, c1);
            Ok(Val::Null)
        })(),
        "fb_line" | "line" => (|| {
            let x0 = args.first().ok_or("fb_line(x0,y0,x1,y1,rgb)")?.as_i64()?;
            let y0 = args.get(1).ok_or("fb_line")?.as_i64()?;
            let x1 = args.get(2).ok_or("fb_line")?.as_i64()?;
            let y1 = args.get(3).ok_or("fb_line")?.as_i64()?;
            let rgb = args.get(4).ok_or("fb_line")?.as_i64()? as u32;
            fb::canvas_line(x0, y0, x1, y1, rgb);
            Ok(Val::Null)
        })(),
        "fb_circle" | "circle" => (|| {
            let cx = args.first().ok_or("fb_circle(cx,cy,r,rgb)")?.as_i64()?;
            let cy = args.get(1).ok_or("fb_circle")?.as_i64()?;
            let r = args.get(2).ok_or("fb_circle")?.as_i64()?;
            let rgb = args.get(3).ok_or("fb_circle")?.as_i64()? as u32;
            fb::canvas_circle(cx, cy, r, rgb);
            Ok(Val::Null)
        })(),
        "fb_fill_circle" | "fill_circle" => (|| {
            let cx = args
                .first()
                .ok_or("fb_fill_circle(cx,cy,r,rgb)")?
                .as_i64()?;
            let cy = args.get(1).ok_or("fb_fill_circle")?.as_i64()?;
            let r = args.get(2).ok_or("fb_fill_circle")?.as_i64()?;
            let rgb = args.get(3).ok_or("fb_fill_circle")?.as_i64()? as u32;
            fb::canvas_fill_circle(cx, cy, r, rgb);
            Ok(Val::Null)
        })(),
        "fb_tri" | "tri" => (|| {
            let x0 = args
                .first()
                .ok_or("fb_tri(x0,y0,x1,y1,x2,y2,rgb)")?
                .as_i64()?;
            let y0 = args.get(1).ok_or("fb_tri")?.as_i64()?;
            let x1 = args.get(2).ok_or("fb_tri")?.as_i64()?;
            let y1 = args.get(3).ok_or("fb_tri")?.as_i64()?;
            let x2 = args.get(4).ok_or("fb_tri")?.as_i64()?;
            let y2 = args.get(5).ok_or("fb_tri")?.as_i64()?;
            let rgb = args.get(6).ok_or("fb_tri")?.as_i64()? as u32;
            fb::canvas_tri(x0, y0, x1, y1, x2, y2, rgb);
            Ok(Val::Null)
        })(),
        "fb_fill_tri" | "fill_tri" => (|| {
            let x0 = args
                .first()
                .ok_or("fb_fill_tri(x0,y0,x1,y1,x2,y2,rgb)")?
                .as_i64()?;
            let y0 = args.get(1).ok_or("fb_fill_tri")?.as_i64()?;
            let x1 = args.get(2).ok_or("fb_fill_tri")?.as_i64()?;
            let y1 = args.get(3).ok_or("fb_fill_tri")?.as_i64()?;
            let x2 = args.get(4).ok_or("fb_fill_tri")?.as_i64()?;
            let y2 = args.get(5).ok_or("fb_fill_tri")?.as_i64()?;
            let rgb = args.get(6).ok_or("fb_fill_tri")?.as_i64()? as u32;
            fb::canvas_fill_tri(x0, y0, x1, y1, x2, y2, rgb);
            Ok(Val::Null)
        })(),
        "fb_raycast" | "raycast" => (|| {
            let px = args
                .first()
                .ok_or("fb_raycast(px,py,ang,map,mw,mh,vx,vy,vw,vh)")?
                .as_f64()?;
            let py = args.get(1).ok_or("fb_raycast")?.as_f64()?;
            let ang = args.get(2).ok_or("fb_raycast")?.as_f64()?;
            let map = args.get(3).ok_or("fb_raycast")?.as_str_cow();
            let mw = args.get(4).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
            let mh = args.get(5).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
            let vx = args.get(6).and_then(|v| v.as_i64().ok()).unwrap_or(0);
            let vy = args.get(7).and_then(|v| v.as_i64().ok()).unwrap_or(0);
            let (fw, fh) = fb::canvas_dims();
            let vw = args
                .get(8)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(fw as i64);
            let vh = args
                .get(9)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(fh as i64);
            fb::canvas_raycast(px, py, ang, &map, mw, mh, vx, vy, vw, vh);
            Ok(Val::Null)
        })(),
        "fb_text" | "text" => (|| {
            let x = args
                .first()
                .ok_or("fb_text(x,y,text,rgb,scale)")?
                .as_i64()?;
            let y = args.get(1).ok_or("fb_text")?.as_i64()?;
            let text = args.get(2).ok_or("fb_text")?.as_str_cow();
            let rgb = args
                .get(3)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(0xF8FAFC) as u32;
            let sc = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(2);
            fb::canvas_text(x, y, &text, rgb, sc);
            Ok(Val::Null)
        })(),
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
        "task_value" => (|| {
            let name = args.first().ok_or("task_value(name, field)")?.as_str_cow();
            let field = args.get(1).ok_or("expected peak or latest")?.as_str_cow();
            Ok(crate::tasks::value(&name, &field)?.map_or(Val::Null, |v| Val::Int(v as i64)))
        })(),
        "temp_cpu" => Ok(power::snapshot()
            .temp_c
            .map_or(Val::Null, |v| Val::Int(v as i64))),
        "temp_gpu" => Ok(power::snapshot()
            .gpu_temp_c
            .map_or(Val::Null, |v| Val::Int(v as i64))),
        "cpu_mhz" => {
            let mhz = power::snapshot().pstate_mhz;
            Ok(if mhz == 0 {
                Val::Null
            } else {
                Val::Int(mhz as i64)
            })
        }
        "fan_cpu" => Ok(power::snapshot()
            .fan_duty
            .map_or(Val::Null, |d| Val::Int(((d as u32 * 100) / 255) as i64))),
        "fan_gpu" => Ok(power::snapshot()
            .gpu_fan_duty
            .map_or(Val::Null, |d| Val::Int(((d as u32 * 100) / 255) as i64))),
        "rand" => {
            let max = args
                .first()
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(1000)
                .max(1) as u64;
            Ok(Val::Int((ctx.next_rand() % max) as i64))
        }
        "key_poll" => Ok(Val::Str(poll_key_string())),
        "wait_key" => {
            let ms = args
                .first()
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(3000)
                .clamp(0, 15000) as u64;
            let until = cpu::now_nanos() + ms * 1_000_000;
            loop {
                let k = poll_key_string();
                if !k.is_empty() || cpu::now_nanos() >= until {
                    return Some(Ok(Val::Str(k)));
                }
                fb::pump_live_mid_inference();
                cpu::busy_wait_us(2_000);
            }
        }
        "mouse_x" => Ok(Val::Int(fb::live_cursor_pos().0 as i64)),
        "mouse_y" => Ok(Val::Int(fb::live_cursor_pos().1 as i64)),
        "mouse_btn" => Ok(Val::Int(input::live_mouse_buttons() as i64)),
        "net_ip" => Ok(Val::Str(net::ip_string())),
        "net_info" => Ok(Val::Str(net::info_report())),
        "net_ping" => (|| {
            let target = args.first().ok_or("net_ping(target[,count])")?.as_str_cow();
            let cnt = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(2) as usize;
            Ok(Val::Str(net::ping(&target, cnt).map_err(String::from)?))
        })(),
        "net_arp_scan" => net::arp_scan_lan().map(Val::Str).map_err(String::from),
        "net_sniff" => (|| {
            let ms = args
                .first()
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(800)
                .clamp(100, 3000) as u64;
            Ok(Val::Str(net::sniff_wire(ms).map_err(String::from)?))
        })(),
        "net_http_get" => (|| {
            let url = args.first().ok_or("net_http_get(url)")?.as_str_cow();
            Ok(Val::Str(net::http_get(&url).map_err(String::from)?))
        })(),
        _ => return None,
    };
    Some(res)
}
