use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevDocHitView, DevSnapshotHitView, JsonObject, JsonPatchFilesError,
    write_dev_source_patch_json_into, write_dev_source_search_json_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::tools_script_mload_hotpath::{
    write_dev_subject_u64_into, write_source_patch_detail_into, write_source_search_detail_into,
};

use crate::cpu;
use crate::zim;

use super::super::lifecycle::check_policy_or_record_denial;
use super::super::state::DEV_STATE;
use super::super::store::{
    commit_new_receipt, ensure_store_available, opt_str, opt_u64_id, opt_u64_range,
};

pub(in crate::dev_loop) fn handle_source_search(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    ensure_store_available()?;
    let query_cow = opt_str(obj, "query")?;
    let query = query_cow
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                400,
                String::from("source.search requires non-empty 'query'"),
            )
        })?;
    let snapshot_id = opt_u64_id(obj, "snapshot_id")?;
    let limit = opt_u64_range(obj, "limit", 1, 25)?.map_or(10usize, |n| n as usize);

    let snap_hits = DEV_STATE.lock().snapshots.search(query, snapshot_id, limit);
    let zim_hits = if zim::archive_count() > 0 {
        zim::search(query, None, None, limit)
            .map(|(hits, _, _)| hits)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut detail = String::with_capacity(48 + query.len());
    write_source_search_detail_into(&mut detail, query, snap_hits.len(), zim_hits.len());
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourceSearch,
        caller,
        ok: true,
        policy_denied: false,
        subject: query,
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::new();
    write_dev_source_search_json_into(
        &mut out,
        receipt_id,
        query,
        snap_hits.iter().map(|h| DevSnapshotHitView {
            snapshot_id: h.snapshot_id,
            path: &h.path,
            line: h.line,
            excerpt: &h.excerpt,
        }),
        zim_hits.iter().map(|h| DevDocHitView {
            archive: &h.archive,
            title: &h.title,
            path: &h.path,
        }),
    );
    Ok(out)
}

pub(in crate::dev_loop) fn handle_source_patch(
    caller: DevCaller,
    obj: &JsonObject<'_>,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::SourcePatch,
        false,
        "source.patch",
        None,
        None,
    )?;
    let parent_id = opt_u64_id(obj, "parent_id")?;
    let mut patches: Vec<(Cow<'_, str>, Option<Cow<'_, str>>)> = Vec::new();
    obj.visit_patch_files_object("files", |path, text| {
        patches.push((path, text));
    })
    .map_err(|err| match err {
        JsonPatchFilesError::NotAnObject => (
            400,
            String::from(
                "source.patch requires object field 'files' mapping paths to UTF-8 strings or null",
            ),
        ),
        JsonPatchFilesError::InvalidValue { key } => (
            400,
            join3(
                "source.patch file '",
                &key,
                "' value must be a string or null",
            ),
        ),
    })?;
    let mut borrowed = Vec::with_capacity(patches.len());
    for (p, t) in &patches {
        borrowed.push((p.as_ref(), t.as_deref().map(str::as_bytes)));
    }
    // Stage snapshot off-lock on a clone and publish it ONLY after durable receipt commit succeeds.
    let mut staged_snapshots = DEV_STATE.lock().snapshots.clone();
    let (snap_id, _snap_sha) = staged_snapshots
        .create_snapshot_borrowed_id(parent_id, &borrowed)
        .map_err(|e| (422, e))?;
    let snap = staged_snapshots.get(snap_id).expect("created snapshot");
    let mut detail = String::with_capacity(40);
    write_source_patch_detail_into(&mut detail, snap.id, snap.files.len());
    let mut subject = String::with_capacity(24);
    write_dev_subject_u64_into(&mut subject, "snap:", snap.id);
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourcePatch,
        caller,
        ok: true,
        policy_denied: false,
        subject: &subject,
        input_sha256: None,
        artifact_sha256: Some(snap.sha256),
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::with_capacity(192);
    write_dev_source_patch_json_into(
        &mut out,
        receipt_id,
        snap.id,
        snap.parent_id,
        &snap.sha256,
        snap.files.keys().map(String::as_str),
    );
    DEV_STATE.lock().snapshots = staged_snapshots;
    Ok(out)
}
