use core::sync::atomic::Ordering;

use super::live::LIVE_FB_PTR;
use super::session::{CANVAS_DIRTY, pack_rgb_fmt, with_canvas_target};

/// Native Ring-0 DDA 3D Raycaster rendering textured procedural walls, directional lighting,
/// distance fog, and sky/floor gradients directly into the canvas viewport at 60 FPS.
#[allow(clippy::too_many_arguments)]
pub fn canvas_raycast(
    px: f64,
    py: f64,
    angle: f64,
    map: &str,
    map_w: usize,
    map_h: usize,
    vx: i64,
    vy: i64,
    vw: i64,
    vh: i64,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || map_w == 0 || map_h == 0 || vw <= 4 || vh <= 4 {
        return;
    }
    let bytes = map.as_bytes();
    if bytes.len() < map_w * map_h {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = vx.max(0).min(fb.width as i64) as usize;
    let y0 = vy.max(0).min(fb.height as i64) as usize;
    let x1 = (vx + vw).max(0).min(fb.width as i64) as usize;
    let y1 = (vy + vh).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return;
    }
    let view_w = x1 - x0;
    let view_h = y1 - y0;
    let half_h = view_h / 2;
    let fmt = fb.format;
    with_canvas_target(fb, |dst, stride| {
        // 1. Paint smooth dark-cyber sky and perspective-shaded floor gradients
        for row in 0..view_h {
            let px_col = if row < half_h {
                let t = (row as i32 * 255) / (half_h.max(1) as i32);
                pack_rgb_fmt(
                    fmt,
                    (8 + t / 18) as u8,
                    (14 + t / 12) as u8,
                    (30 + t / 7) as u8,
                )
            } else {
                let t = ((row - half_h) as i32 * 255) / (half_h.max(1) as i32);
                pack_rgb_fmt(
                    fmt,
                    (14 + t / 9) as u8,
                    (18 + t / 8) as u8,
                    (26 + t / 7) as u8,
                )
            };
            let slice = unsafe {
                core::slice::from_raw_parts_mut(dst.add((y0 + row) * stride + x0), view_w)
            };
            slice.fill(px_col);
        }

        // 2. Cast 2-pixel-wide DDA columns across the viewport (~66 deg FOV)
        let dir_x = libm::cos(angle);
        let dir_y = libm::sin(angle);
        let plane_x = -dir_y * 0.66;
        let plane_y = dir_x * 0.66;
        let step_x_px = 2usize;

        let mut col = 0usize;
        while col < view_w {
            let cam_x = 2.0 * (col as f64) / (view_w as f64) - 1.0;
            let ray_dx = dir_x + plane_x * cam_x;
            let ray_dy = dir_y + plane_y * cam_x;

            let mut map_x = libm::floor(px) as i32;
            let mut map_y = libm::floor(py) as i32;
            let delta_x = if libm::fabs(ray_dx) < 1e-9 {
                1e30
            } else {
                libm::fabs(1.0 / ray_dx)
            };
            let delta_y = if libm::fabs(ray_dy) < 1e-9 {
                1e30
            } else {
                libm::fabs(1.0 / ray_dy)
            };

            let (step_x, mut side_dx) = if ray_dx < 0.0 {
                (-1i32, (px - map_x as f64) * delta_x)
            } else {
                (1i32, (map_x as f64 + 1.0 - px) * delta_x)
            };
            let (step_y, mut side_dy) = if ray_dy < 0.0 {
                (-1i32, (py - map_y as f64) * delta_y)
            } else {
                (1i32, (map_y as f64 + 1.0 - py) * delta_y)
            };

            let mut hit = 0u8;
            let mut side = false;
            for _ in 0..48 {
                if side_dx < side_dy {
                    side_dx += delta_x;
                    map_x += step_x;
                    side = false;
                } else {
                    side_dy += delta_y;
                    map_y += step_y;
                    side = true;
                }
                if map_x < 0 || map_y < 0 || (map_x as usize) >= map_w || (map_y as usize) >= map_h
                {
                    hit = b'1';
                    break;
                }
                let cell = bytes[(map_y as usize) * map_w + (map_x as usize)];
                if cell != b'.' && cell != b' ' && cell != b'0' {
                    hit = cell;
                    break;
                }
            }

            if hit != 0 {
                let perp = if side {
                    (side_dy - delta_y).max(0.08)
                } else {
                    (side_dx - delta_x).max(0.08)
                };
                let line_h = ((view_h as f64) / perp) as i64;
                let draw_start = (half_h as i64 - line_h / 2).max(0) as usize;
                let draw_end = (half_h as i64 + line_h / 2).min(view_h as i64 - 1) as usize;

                // Compute fractional wall texture U coordinate [0..1)
                let wall_x_raw = if side {
                    px + perp * ray_dx
                } else {
                    py + perp * ray_dy
                };
                let wall_u = wall_x_raw - libm::floor(wall_x_raw);
                let tex_u = ((wall_u * 16.0) as usize) & 15;

                let (br, bg, bb) = match hit {
                    b'1' | b'#' => (58.0, 128.0, 198.0), // Steel cyber-blue brick
                    b'2' | b'@' => (34.0, 211.0, 238.0), // Neon cyan wall
                    b'3' | b'+' => (245.0, 158.0, 11.0), // Amber gold vault
                    b'4' | b'$' => (34.0, 197.0, 94.0),  // Emerald exit portal
                    b'5' | b'*' => (244.0, 63.0, 94.0),  // Crimson core
                    _ => (167.0, 139.0, 250.0),          // Violet pillar
                };
                let side_mul = if side { 0.72 } else { 1.0 };
                let fog = (1.0 / (1.0 + perp * 0.20)).clamp(0.16, 1.0) * side_mul;

                let wall_top = half_h as i64 - line_h / 2;
                let lh_f = (line_h.max(1)) as f64;
                let col_w = step_x_px.min(view_w - col);
                for y in draw_start..=draw_end {
                    let v = ((y as i64 - wall_top) as f64) / lh_f;
                    let tex_v = ((v * 16.0) as usize) & 15;
                    // Procedural cyber-brick / neon panel pattern
                    let trim = if tex_v == 0 || tex_v == 15 {
                        1.22
                    } else if (tex_v & 3) == 0 || ((tex_u + ((tex_v >> 2) & 1) * 4) & 7) == 0 {
                        0.76
                    } else {
                        1.0
                    };
                    let shade = fog * trim;
                    let r = (br * shade).clamp(0.0, 255.0) as u8;
                    let g = (bg * shade).clamp(0.0, 255.0) as u8;
                    let b = (bb * shade).clamp(0.0, 255.0) as u8;
                    let pxc = pack_rgb_fmt(fmt, r, g, b);
                    unsafe {
                        let p = dst.add((y0 + y) * stride + x0 + col);
                        p.write(pxc);
                        if col_w > 1 {
                            p.add(1).write(pxc);
                        }
                    }
                }
            }
            col += step_x_px;
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}
