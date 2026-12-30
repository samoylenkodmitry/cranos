use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::{
    LocalTimeStatusSnapshot, write_local_time_status_json_into, write_menu_clock_text_into,
    write_utc_datetime_into, write_zone_label_into,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::append_local_time_source_text_into;
use cranos_runtime::time_zone::{self, DateTime};

use crate::system_config;

use super::clock::{
    BUILT, no_servers, read_hardware_clock, sntp_rejected, unix_now, with_network_clock,
};
use super::zone_discovery::zone;

/// Text of the settings about the source of the time.
pub fn source_text() -> String {
    let answer = with_network_clock(|net| net.sample().map(|sample| sample.unix_secs()));
    let cfg = system_config::time();
    let answer_local = answer.map(|at| DateTime::local(at, zone()));
    let mut out = String::with_capacity(80);
    append_local_time_source_text_into(
        cfg.network,
        !no_servers(),
        answer_local.as_ref(),
        cfg.clock,
        &mut out,
    );
    out
}

/// Date and time in UTC, as in `2026-12-23 14:05:09 UTC`.
pub fn utc_text() -> String {
    match unix_now().map(DateTime::from_unix) {
        Some(t) => {
            let mut out = String::with_capacity(24);
            write_utc_datetime_into(&mut out, t);
            out
        }
        None => String::from("unknown"),
    }
}

/// Read-only JSON snapshot for `GET /time`.
pub fn status_json() -> String {
    let unix = unix_now();
    let rtc_unix = read_hardware_clock();
    let rejected = sntp_rejected();
    let z = zone();
    let clock_style = system_config::time().clock;
    let mut out = String::with_capacity(288);
    with_network_clock(|net| {
        let sample = net.sample();
        let snap = LocalTimeStatusSnapshot {
            unix,
            rtc_unix,
            built: BUILT,
            synced: sample.is_some(),
            syncs: net.sync_count(),
            rejected,
            stratum: sample.map(|s| s.stratum),
            delay_ms: sample.map(|s| s.delay_ns / 1_000_000),
            server: net.server(),
            zone: z,
            clock_style,
        };
        write_local_time_status_json_into(&mut out, &snap);
    });
    out
}

pub fn now() -> Option<DateTime> {
    unix_now().map(|now| DateTime::local(now, zone()))
}

pub fn write_clock_text_into(out: &mut String) {
    write_menu_clock_text_into(out, unix_now(), zone(), system_config::time().clock);
}

/// Date and time of the menu bar, as in `Wed Dec 23   14:05`. The word UTC tells a person that no
/// zone is known.
pub fn clock_text() -> String {
    let mut out = String::with_capacity(32);
    write_clock_text_into(&mut out);
    out
}

/// City and offset, as in `Tokyo, UTC+9`.
pub fn zone_text() -> String {
    let mut out = String::with_capacity(32);
    write_zone_label_into(&mut out, zone(), unix_now().unwrap_or(0));
    out
}

/// Date of a file for a list, as in `Today, 14:05`. The argument is a Unix time.
#[allow(dead_code)] // The Files window uses it next.
pub fn file_date(at: i64) -> String {
    time_zone::file_date(
        at,
        unix_now().unwrap_or(at),
        zone(),
        system_config::time().clock,
    )
}
