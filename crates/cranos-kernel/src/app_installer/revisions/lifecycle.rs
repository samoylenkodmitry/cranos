use alloc::string::String;

use cranos_runtime::pkg_shared_homes::{
    BuilderIsolationReceipt, HomeMode, PackageOrigin, PackageProvenance, PkgStoreError,
    PublishStageRequest, SharedGroupId, parse_sha256_hex, write_unavailable_catalog_json_into,
};
use cranos_runtime::vram_layout::push_json_escaped;

use crate::cpu;

use super::json::{write_mode_switch_json_into, write_publish_outcome_json_into};
use super::store::{live_trusted_catalog, with_store};

pub(crate) fn catalog_json() -> (&'static str, String) {
    let mut out = String::with_capacity(1024);
    match with_store(|store, _| {
        store.write_catalog_json_into(&mut out);
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(PkgStoreError::NoStorageVolume) => {
            let trusted = live_trusted_catalog();
            write_unavailable_catalog_json_into(&trusted, &mut out);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn publish_json(body: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(384);
    let app_id = crate::tools::extract_json_str(body, "app_id").unwrap_or_default();
    let label = crate::tools::extract_json_str(body, "label").unwrap_or_default();
    let entry_point = crate::tools::extract_json_str(body, "entry_point").unwrap_or_default();
    let origin_str = crate::tools::extract_json_str(body, "origin").unwrap_or_default();
    let repo_name = crate::tools::extract_json_str(body, "repo_name").unwrap_or_default();
    let package_name = crate::tools::extract_json_str(body, "package_name").unwrap_or_default();
    let upstream_version =
        crate::tools::extract_json_str(body, "upstream_version").unwrap_or_default();
    let upstream_url = crate::tools::extract_json_str(body, "upstream_url").unwrap_or_default();
    let pkgbuild_hex = crate::tools::extract_json_str(body, "pkgbuild_sha256");
    let declared_hex = crate::tools::extract_json_str(body, "declared_sha256").unwrap_or_default();
    let payload = crate::tools::extract_json_str(body, "payload").unwrap_or_default();
    let shared_group = crate::tools::extract_json_str(body, "shared_group");
    let disposable_guest =
        crate::tools::extract_json_bool(body, "disposable_guest").unwrap_or(false);
    let aur_untrusted_sandbox =
        crate::tools::extract_json_bool(body, "aur_untrusted_sandbox").unwrap_or(false);
    let builder_job_id = crate::tools::extract_json_u64(body, "builder_job_id").unwrap_or(0);
    let built_at_secs = crate::tools::extract_json_u64(body, "built_at_secs")
        .unwrap_or_else(|| cpu::now_nanos() / 1_000_000_000);

    let Some(origin) = PackageOrigin::parse(&origin_str) else {
        let err = PkgStoreError::InvalidIdentifier("origin must be 'official' or 'aur'");
        err.write_json_into(&mut out);
        return (err.http_status(), out);
    };
    let Some(declared_sha256) = parse_sha256_hex(&declared_hex) else {
        let err = PkgStoreError::InvalidIdentifier("declared_sha256 must be 64 hex characters");
        err.write_json_into(&mut out);
        return (err.http_status(), out);
    };
    let pkgbuild_sha256 = match pkgbuild_hex.as_deref() {
        Some(hex) if !hex.is_empty() => match parse_sha256_hex(hex) {
            Some(digest) => Some(digest),
            None => {
                let err = PkgStoreError::MissingAurProvenance;
                err.write_json_into(&mut out);
                return (err.http_status(), out);
            }
        },
        _ => None,
    };

    let req = PublishStageRequest {
        app_id: &app_id,
        label: &label,
        entry_point: &entry_point,
        declared_sha256,
        staged_payload: payload.as_bytes(),
        provenance: PackageProvenance {
            origin,
            repo_name,
            package_name,
            upstream_version,
            upstream_url,
            pkgbuild_sha256,
            receipt: BuilderIsolationReceipt {
                disposable_guest,
                aur_untrusted_sandbox,
                builder_job_id,
                built_at_secs,
            },
        },
        initial_group: shared_group.as_deref(),
    };

    match with_store(|store, backend| store.publish_revision(backend, &req)) {
        Ok(outcome) => {
            write_publish_outcome_json_into(&mut out, &outcome);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn rollback_json(app_id: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    match with_store(|store, backend| store.rollback_revision(backend, app_id)) {
        Ok(outcome) => {
            write_publish_outcome_json_into(&mut out, &outcome);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn switch_mode_json(
    app_id: &str,
    mode_str: &str,
    group_name: Option<&str>,
) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    let target_mode = match mode_str.trim() {
        "isolated" => HomeMode::Isolated,
        "shared" => {
            let Some(group) = group_name else {
                let err = PkgStoreError::InvalidIdentifier("shared mode requires 'group'");
                err.write_json_into(&mut out);
                return (err.http_status(), out);
            };
            match SharedGroupId::new(group) {
                Ok(gid) => HomeMode::SharedGroup(gid),
                Err(err) => {
                    err.write_json_into(&mut out);
                    return (err.http_status(), out);
                }
            }
        }
        _ => {
            let err = PkgStoreError::InvalidIdentifier("mode must be 'isolated' or 'shared'");
            err.write_json_into(&mut out);
            return (err.http_status(), out);
        }
    };
    let now_secs = cpu::now_nanos() / 1_000_000_000;
    match with_store(|store, backend| {
        store.switch_home_mode(backend, app_id, target_mode, now_secs)
    }) {
        Ok(outcome) => {
            write_mode_switch_json_into(&mut out, &outcome);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn remove_app_json(app_id: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(128);
    match with_store(|store, backend| store.remove_user_app(backend, app_id)) {
        Ok(()) => {
            out.push_str("{\"ok\":true,\"removed\":\"");
            push_json_escaped(&mut out, app_id);
            out.push_str("\"}");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}
