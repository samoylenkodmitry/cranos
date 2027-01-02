use alloc::string::String;

use cranos_runtime::cranscript::{SystemsExecCtx, Val};

use crate::input::{self, InputEvent, KeyCode};
use crate::{cpu, fb, power, ps2, xhci};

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

pub(super) fn call(
    name: &str,
    args: &[Val],
    ctx: &mut SystemsExecCtx,
) -> Option<Result<Val, String>> {
    let res = match name {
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
        _ => return None,
    };
    Some(res)
}
