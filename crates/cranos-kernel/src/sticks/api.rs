use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_apps_bridge_hotpath::StickStatusEntry;
use cranos_runtime::kernel_boot_s3_search_hotpath::{SticksApiOp, parse_sticks_api_request};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::write_sticks_status_json_stream_into;

use crate::storage_bridge as bridge;

use super::lifecycle::{start_eject, start_open};
use super::state::{WORK, Work, rows};

/// Runs a request of the desktop API: `op` is `open` or `eject`, `vol` is the name of a volume.
pub fn api(payload: &str) -> Result<(), String> {
    let req = parse_sticks_api_request(payload, |vol| {
        let mut work = WORK.lock();
        let Work {
            sticks,
            scratch_rows,
            ..
        } = &mut *work;
        sticks.write_rows_into(scratch_rows);
        scratch_rows.iter().any(|row| row.vol == vol)
    })
    .map_err(String::from)?;
    match req.op {
        SticksApiOp::Open => start_open(req.vol.as_ref()),
        SticksApiOp::Eject => start_eject(req.vol.as_ref()),
    }
    Ok(())
}

/// The sticks for the desktop API.
pub fn status_json() -> String {
    let parts = bridge::partitions();
    let all_rows = rows();
    let mut meta: Vec<(bool, bool, Option<String>)> = Vec::with_capacity(all_rows.len());
    let mut needs_why = false;
    for row in &all_rows {
        let ready = bridge::active_service_vol(&row.vol);
        if ready.is_none() {
            needs_why = true;
        }
        meta.push((ready.is_some(), ready.is_some_and(|(_, rw)| rw), None));
    }
    if needs_why {
        let work = WORK.lock();
        for (idx, row) in all_rows.iter().enumerate() {
            if !meta[idx].0 {
                meta[idx].2 = work.sticks.place(&row.vol).err();
            }
        }
    }
    let mut out = String::with_capacity(16 + all_rows.len() * 192);
    write_sticks_status_json_stream_into(
        &mut out,
        all_rows.iter().enumerate().map(|(idx, row)| {
            let part = parts.iter().find(|part| part.vol == row.vol);
            let (ready, rw, ref why) = meta[idx];
            StickStatusEntry {
                vol: &row.vol,
                title: &row.title,
                fs: part.map(|part| part.fs.as_str()),
                mib: part.map(|part| part.mib),
                open: row.open,
                ends: row.ends,
                ready,
                rw,
                why: why.as_deref(),
            }
        }),
    );
    out
}
