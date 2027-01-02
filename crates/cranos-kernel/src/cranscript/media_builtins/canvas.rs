use alloc::string::String;

use cranos_runtime::cranscript::{SystemsExecCtx, Val};

use crate::fb;

pub(super) fn call(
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
        _ => return None,
    };
    Some(res)
}
