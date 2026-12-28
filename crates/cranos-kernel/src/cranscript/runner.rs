use alloc::string::String;

use cranos_runtime::cranscript::{
    ResourceLimits, SystemsEffectProvider, SystemsExecCtx, Val, exec_program_systems, parse_program,
};

use crate::{cpu, fb, hda};

use super::hw_builtins::call_hw;
use super::media_builtins::call_media;
use super::storage_builtins::call_storage;

struct KernelSystemsProvider;

impl SystemsEffectProvider for KernelSystemsProvider {
    fn on_step(&mut self, step: usize) {
        if (step & 0x1FFF) == 0 {
            fb::pump_live_mid_inference();
        }
    }

    fn call_system(
        &mut self,
        name: &str,
        args: &[Val],
        ctx: &mut SystemsExecCtx,
    ) -> Option<Result<Val, String>> {
        match name {
            "now_us" => return Some(Ok(Val::Int((cpu::now_nanos() / 1_000) as i64))),
            "now_ms" => return Some(Ok(Val::Int((cpu::now_nanos() / 1_000_000) as i64))),
            "sleep_ms" => {
                let ms = match args
                    .first()
                    .ok_or("sleep_ms(ms)")
                    .and_then(|v| v.as_i64().map_err(|_| "sleep_ms(ms)"))
                {
                    Ok(v) => v.clamp(0, 5000) as u64,
                    Err(e) => return Some(Err(String::from(e))),
                };
                let until = cpu::now_nanos() + ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(500);
                }
                return Some(Ok(Val::Null));
            }
            _ => {}
        }
        call_storage(name, args)
            .or_else(|| call_hw(name, args))
            .or_else(|| call_media(name, args, ctx))
    }
}

pub struct ScriptRunResult {
    pub output: String,
    pub return_val: String,
    pub steps: usize,
    pub elapsed_us: u64,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

pub struct ScriptRunError {
    pub message: String,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

// Lexes and parses a CranScript program with zero side effects, returning statement count.
pub(super) fn check_script(code: &str) -> Result<usize, String> {
    parse_program(code).map(|p| p.stmt_count())
}

/// Runs a bare-metal systems CranScript program with `arg`, `PI`, and `TAU` pre-bound.
/// Always reports canvas dirty flags on both Ok and Err so the UI repaints cleanly.
pub fn run_script(code: &str, arg_str: Option<&str>) -> Result<ScriptRunResult, ScriptRunError> {
    let program = parse_program(code).map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let globals = [("arg", Val::Str(String::from(arg_str.unwrap_or(""))))];
    let seed = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
    let mut provider = KernelSystemsProvider;
    fb::canvas_begin_script();
    let t0 = cpu::now_nanos();
    let exec_res = exec_program_systems(
        &program,
        ResourceLimits::systems_kernel(),
        &globals,
        seed,
        &mut provider,
    );
    hda::stop();
    let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let (drew_canvas, interactive_canvas) = fb::canvas_end_script();
    let out = exec_res.map_err(|message| ScriptRunError {
        message,
        drew_canvas,
        interactive_canvas,
    })?;
    Ok(ScriptRunResult {
        output: out.output,
        return_val: out.return_val,
        steps: out.steps,
        elapsed_us,
        drew_canvas,
        interactive_canvas,
    })
}
