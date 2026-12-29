use alloc::borrow::Cow;
use alloc::string::String;

use cranos_llm::LoopCdMode;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_audio_melody_outcome_into, write_audio_tone_outcome_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    SysInfoView, push_os_tune_accent, push_os_tune_fans, push_os_tune_sep, write_sys_info_into,
    write_tool_display_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::cpu;
use crate::ext4;
use crate::fat32;
use crate::hda;
use crate::mem;
use crate::net;
use crate::ntfs;
use crate::nvme;
use crate::power::{self, PowerProfile};
use crate::ring0;
use crate::sandbox;
use crate::smp;
use crate::tools::schema::{
    ToolContext, ToolOutcome, extract_json_usize, outcome_bracket_err, outcome_pair,
    parse_accent_color,
};
use crate::xhci;

pub(super) fn audio_play(resolved: String, json_payload: &str) -> ToolOutcome {
    let wave_s = extract_json_str_cow(json_payload, "wave").unwrap_or(Cow::Borrowed("sine"));
    let wave = hda::WaveKind::parse(&wave_s);
    if let Some(melody) =
        extract_json_str_cow(json_payload, "melody").filter(|m| !m.trim().is_empty())
    {
        match hda::play_melody(&melody, wave) {
            Ok((n, ms)) => {
                let sum = hda::summary_line();
                outcome_pair(resolved, 56, 64 + sum.len(), |display, body| {
                    write_audio_melody_outcome_into(display, body, n, ms, &sum);
                })
            }
            Err(e) => outcome_bracket_err(resolved, "audio_play", e),
        }
    } else {
        let freq = extract_json_str_cow(json_payload, "freq")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(440.0);
        let ms = extract_json_usize(json_payload, "ms").unwrap_or(280) as u32;
        match hda::play_tone_blocking(freq, ms, wave) {
            Ok(dur) => outcome_pair(resolved, 56, 56, |display, body| {
                write_audio_tone_outcome_into(display, body, freq as u32, dur as u32, &wave);
            }),
            Err(e) => outcome_bracket_err(resolved, "audio_play", e),
        }
    }
}

pub(super) fn sys_info(resolved: String, ctx: &ToolContext<'_>) -> ToolOutcome {
    let pwr = power::snapshot();
    let mst = mem::stats();
    let sata = crate::ahci::summary_line();
    let esp = fat32::summary_line();
    let ntfs_sum = ntfs::summary_line();
    let hda_sum = hda::summary_line();
    let net_sum = net::summary_line();
    let sbox_sum = sandbox::summary_line();
    outcome_pair(resolved, 72, 1024, |display, result| {
        write_sys_info_into(
            display,
            result,
            &SysInfoView {
                physical_cores: smp::physical_cores(),
                online_cores: smp::online_cores(),
                prefill_cores: ctx.prefill_cores,
                decode_cores: ctx.decode_cores,
                profile_label: pwr.profile.label(),
                target_temp_c: pwr.target_temp_c,
                cpu_temp_c: pwr.temp_c.map(i16::from),
                gpu_temp_c: pwr.gpu_temp_c.map(i16::from),
                has_pstate: pwr.has_pstate,
                pstate: pwr.pstate,
                pstate_mhz: pwr.pstate_mhz,
                boost_enabled: pwr.boost_enabled,
                fan_duty: pwr.fan_duty,
                gpu_fan_duty: pwr.gpu_fan_duty,
                total_mib: (mst.total_bytes / (1024 * 1024)) as u64,
                allocated_mib: (mst.allocated_bytes / (1024 * 1024)) as u64,
                arena_used_mib: (mst.model_arena_used / (1024 * 1024)) as u64,
                arena_cap_mib: (mst.model_arena_cap / (1024 * 1024)) as u64,
                nvme_disks: nvme::disk_count(),
                ext4_volumes: ext4::volume_count(),
                ntfs_volumes: ntfs::volume_count(),
                sata_summary: &sata,
                zims: crate::zim::archive_count(),
                esp_summary: &esp,
                ntfs_summary: &ntfs_sum,
                usb_hid: xhci::hid_device_count(),
                hda_summary: &hda_sum,
                net_summary: &net_sum,
                sandbox_summary: &sbox_sum,
                ring0_unlocked: ring0::is_write_unlocked(),
                jit_arena_phys: ring0::jit_arena_phys(),
                model_name: ctx.model_name,
                model_size_mib: ctx.model_size_mib,
                loopcd_label: ctx.loopcd_label,
                kv_pos: ctx.kv_pos,
                max_seq_len: ctx.max_seq_len,
                uptime_s: cpu::now_nanos() / 1_000_000_000,
            },
        );
    })
}

pub(super) fn clock_time(resolved: String) -> ToolOutcome {
    let uptime_s = cpu::now_nanos() / 1_000_000_000;
    let ts = crate::local_time::utc_text();
    let mut result = String::with_capacity(28 + ts.len());
    result.push_str("utc=");
    result.push_str(&ts);
    result.push_str("; uptime_seconds=");
    push_u64_dec(&mut result, uptime_s);
    let mut display = String::with_capacity(32 + ts.len());
    display.push_str("[tool get_time -> ");
    display.push_str(&ts);
    display.push_str(" (uptime ");
    push_u64_dec(&mut display, uptime_s);
    display.push_str("s)]");
    ToolOutcome::plain(resolved, display, result)
}

pub(super) fn os_tune(resolved: String, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    const RESULT_PREFIX: &str = "applied live OS changes: ";
    let mut result_text = String::with_capacity(96);
    result_text.push_str(RESULT_PREFIX);
    let mut out = ToolOutcome::plain(resolved, String::new(), result_text);
    let base_len = RESULT_PREFIX.len();
    if let Some(m) = extract_json_str_cow(json_payload, "power_mode")
        && let Some(prof) = PowerProfile::from_str_name(&m)
    {
        power::set_profile(prof);
        out.power_changed = true;
        push_os_tune_sep(&mut out.result_text, base_len);
        out.result_text.push_str("power_mode=");
        out.result_text.push_str(prof.label());
    }
    if let Some(t) = extract_json_usize(json_payload, "temp_target") {
        let applied = power::set_temp_target(t.min(255) as u8);
        out.power_changed = true;
        push_os_tune_sep(&mut out.result_text, base_len);
        out.result_text.push_str("temp_target=");
        push_u64_dec(&mut out.result_text, u64::from(applied));
        out.result_text.push('C');
    }
    let fan_cpu = extract_json_usize(json_payload, "fan_cpu").map(|v| v.min(255) as u8);
    let fan_gpu = extract_json_usize(json_payload, "fan_gpu").map(|v| v.min(255) as u8);
    if fan_cpu.is_some() || fan_gpu.is_some() {
        power::set_manual_fan_override(fan_cpu, fan_gpu);
        out.power_changed = true;
        push_os_tune_sep(&mut out.result_text, base_len);
        push_os_tune_fans(&mut out.result_text, fan_cpu, fan_gpu);
    }
    if let Some(c) = extract_json_usize(json_payload, "prefill_cores") {
        let clamped = c.clamp(1, smp::physical_cores().max(1));
        out.prefill_cores_changed = Some(clamped);
        push_os_tune_sep(&mut out.result_text, base_len);
        out.result_text.push_str("prefill_cores=");
        push_u64_dec(&mut out.result_text, clamped as u64);
    }
    if let Some(c) = extract_json_usize(json_payload, "decode_cores") {
        let clamped = c.clamp(1, smp::physical_cores().max(1));
        out.decode_cores_changed = Some(clamped);
        push_os_tune_sep(&mut out.result_text, base_len);
        out.result_text.push_str("decode_cores=");
        push_u64_dec(&mut out.result_text, clamped as u64);
    }
    if let Some(l) = extract_json_str_cow(json_payload, "loopcd")
        && ctx.is_looped
    {
        let parsed = if l.eq_ignore_ascii_case("off") {
            Some(LoopCdMode::Off)
        } else if l.eq_ignore_ascii_case("hidden") {
            Some(LoopCdMode::hidden_default())
        } else if l.eq_ignore_ascii_case("adaptive") || l.eq_ignore_ascii_case("logits") {
            Some(LoopCdMode::logits_adaptive_default())
        } else {
            None
        };
        if let Some(m) = parsed {
            out.loopcd_changed = Some(m);
            push_os_tune_sep(&mut out.result_text, base_len);
            out.result_text.push_str("loopcd=");
            out.result_text.push_str(m.label());
        }
    }
    if let Some(col) = extract_json_str_cow(json_payload, "accent_color")
        && let Some(rgb) = parse_accent_color(&col)
    {
        out.accent_rgb_changed = Some(rgb);
        push_os_tune_sep(&mut out.result_text, base_len);
        push_os_tune_accent(&mut out.result_text, rgb);
    }
    if let Some(mt) = extract_json_usize(json_payload, "max_tokens") {
        let clamped = mt.clamp(64, 2048);
        out.max_tokens_changed = Some(clamped);
        push_os_tune_sep(&mut out.result_text, base_len);
        out.result_text.push_str("max_tokens=");
        push_u64_dec(&mut out.result_text, clamped as u64);
    }
    if out.power_changed {
        power::tick(true);
    }
    if out.result_text.len() == base_len {
        out.display_line = String::from("[tool os_tune -> no recognized parameters]");
        out.result_text.clear();
        out.result_text
            .push_str("error: no valid os_tune parameters supplied");
    } else {
        write_tool_display_into(
            &mut out.display_line,
            "os_tune",
            &out.result_text[base_len..],
        );
    }
    out
}
