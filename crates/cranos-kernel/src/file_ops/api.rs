use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::file_ops::{Ask, Place};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::write_file_ops_unknown_change_err_into;
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    append_file_ops_access_json_into, append_file_ops_ok_json_into,
    append_file_ops_started_json_into, append_file_ops_status_done_json_into,
    append_file_ops_status_failed_json_into, append_file_ops_status_runs_json_into,
    append_file_ops_status_waits_json_into, scan_file_ops_api_json,
};

use super::policy::{closed, refusal};
use super::queue::{ask_look, date, start, stop, wants_look};
use super::state::{PROGRESS, WORK, has_known_survey};

/// Runs a request of the desktop API with the checks of the window. `op` is a change, `status` with
/// the `id` of a change, `stop`, or `access` with a path. The answer to `access` has `checked: false`
/// until CranOS has looked at the volume. A change always looks first.
pub fn api(payload: &str) -> Result<String, String> {
    let json = scan_file_ops_api_json(payload)?;
    let op = json.op_cow();
    match op.as_ref() {
        "status" => {
            let id = json.id().ok_or("status needs the id of a change")?;
            status(id).ok_or_else(|| {
                let mut msg = String::with_capacity(52);
                write_file_ops_unknown_change_err_into(&mut msg, id);
                msg
            })
        }
        "stop" => {
            stop();
            let mut out = String::with_capacity(16);
            append_file_ops_ok_json_into(&mut out);
            Ok(out)
        }
        "access" => {
            let mut places = Vec::with_capacity(json.paths_capacity_hint());
            let mut parse_err: Option<String> = None;
            let saw_any = json.for_each_path(|path| match Place::parse(path.as_ref()) {
                Ok(place) => {
                    places.push(place);
                    true
                }
                Err(why) => {
                    parse_err = Some(why);
                    false
                }
            });
            if !saw_any {
                return Err("access needs a path".into());
            }
            let (why, checked) = match parse_err {
                None => {
                    let vol = places[0].vol();
                    if wants_look(vol) {
                        ask_look(Place::root(vol), false);
                    }
                    (
                        closed(vol).or_else(|| refusal(&places)),
                        has_known_survey(vol),
                    )
                }
                Some(why) => (Some(why), true),
            };
            let mut out = String::with_capacity(64 + why.as_deref().map_or(0, str::len));
            append_file_ops_access_json_into(
                &mut out,
                why.is_none(),
                why.as_deref(),
                checked || why.is_some(),
            );
            Ok(out)
        }
        _ => {
            let mut paths = Vec::new();
            json.collect_paths_into(&mut paths);
            let ask = Ask {
                op: op.into_owned(),
                paths,
                name: json.name_owned(),
                confirm: json.confirm(),
                to: json.to_owned(),
                clash: json.clash_owned(),
            };
            let change = ask.change(date())?;
            let id = start(change)?;
            let mut out = String::with_capacity(32);
            append_file_ops_started_json_into(&mut out, id);
            Ok(out)
        }
    }
}

fn status(id: u64) -> Option<String> {
    let work = WORK.lock();
    if let Some(report) = work.reports.iter().find(|report| report.id == id) {
        return Some(match &report.result {
            Ok(done) => {
                // With names in `asks` the change did nothing. A new one needs the answer in `clash`.
                let cap = 96
                    + done.message.len()
                    + done
                        .places
                        .iter()
                        .map(|p| p.vol().len() + p.path().len() + 4)
                        .sum::<usize>()
                    + done.asks.iter().map(|a| a.len() + 4).sum::<usize>();
                let mut out = String::with_capacity(cap);
                append_file_ops_status_done_json_into(
                    &mut out,
                    id,
                    &done.message,
                    &done.places,
                    &done.asks,
                );
                out
            }
            Err(why) => {
                let mut out = String::with_capacity(56 + why.len());
                append_file_ops_status_failed_json_into(&mut out, id, why);
                out
            }
        });
    }
    if work
        .running
        .as_ref()
        .is_some_and(|(running, ..)| *running == id)
    {
        let mut out = String::with_capacity(192);
        let progress = PROGRESS.lock();
        append_file_ops_status_runs_json_into(
            &mut out,
            id,
            progress.done,
            &progress.name,
            progress.bytes,
            progress.all,
        );
        return Some(out);
    }
    work.waiting
        .iter()
        .chain(&work.stopped)
        .any(|(waiting, _)| *waiting == id)
        .then(|| {
            let mut out = String::with_capacity(48);
            append_file_ops_status_waits_json_into(&mut out, id);
            out
        })
}
