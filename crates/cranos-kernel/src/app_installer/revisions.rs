//! Bare-metal kernel host for user-installable Linux app immutable revisions,
//! untrusted AUR disposable-builder provenance, and isolated <-> shared saved homes.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::pkg_shared_homes::{
    BuilderIsolationReceipt, HomeMode, MAX_REVISION_PAYLOAD_BYTES, ModeSwitchOutcome,
    PackageOrigin, PackageProvenance, PkgSharedHomesStore, PkgStoreBackend, PkgStoreError,
    PublishOutcome, PublishStageRequest, SharedGroupId, TrustedCatalogEntry, parse_sha256_hex,
    push_sha256_hex, write_unavailable_catalog_json_into,
};
use cranos_runtime::vram_layout::push_json_escaped;

use crate::sync::SpinMutex;
use crate::{cpu, fat32, live_window};

struct Fat32PkgBackend;

impl PkgStoreBackend for Fat32PkgBackend {
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str> {
        fat32::ensure_dir(abs_path)
    }

    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str> {
        fat32::write_blob_file(abs_path, data, MAX_REVISION_PAYLOAD_BYTES)
    }

    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        fat32::read_file(abs_path, max_bytes)
    }

    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str> {
        fat32::remove_file_sync(abs_path)
    }

    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str> {
        fat32::list_dir(abs_path)
    }
}

static PKG_STORE: SpinMutex<Option<PkgSharedHomesStore>> = SpinMutex::new(None);

fn live_trusted_catalog() -> Vec<TrustedCatalogEntry> {
    let entries = live_window::catalog();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries.iter() {
        out.push(TrustedCatalogEntry {
            image: String::from(entry.image()),
            program: String::from(entry.program()),
            label: entry.label.clone(),
            share_group: entry.share_group.clone(),
            home_dir: entry.home_dir.clone(),
        });
    }
    out
}

fn with_store<R>(
    f: impl FnOnce(&mut PkgSharedHomesStore, &mut Fat32PkgBackend) -> Result<R, PkgStoreError>,
) -> Result<R, PkgStoreError> {
    let root = fat32::preferred_data_mount().ok_or(PkgStoreError::NoStorageVolume)?;
    let trusted = live_trusted_catalog();
    let mut backend = Fat32PkgBackend;
    let mut guard = PKG_STORE.lock();
    let needs_init = match guard.as_ref() {
        Some(existing) => existing.volume_root() != root,
        None => true,
    };
    if needs_init {
        let hydrated = PkgSharedHomesStore::hydrate(&mut backend, &root, trusted)?;
        *guard = Some(hydrated);
    } else if let Some(existing) = guard.as_mut() {
        existing.set_trusted_catalog(trusted);
    }
    let store = guard.as_mut().ok_or(PkgStoreError::NoStorageVolume)?;
    f(store, &mut backend)
}

fn push_u64(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0usize;
    while value > 0 {
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i] as char);
    }
}

fn write_publish_outcome_json_into(out: &mut String, outcome: &PublishOutcome) {
    out.push_str("{\"ok\":true,\"app_id\":\"");
    push_json_escaped(out, &outcome.app_id);
    out.push_str("\",\"revision\":");
    push_u64(out, outcome.revision.0);
    out.push_str(",\"replaced_revision\":");
    match outcome.replaced_revision {
        Some(prev) => push_u64(out, prev.0),
        None => out.push_str("null"),
    }
    out.push_str(",\"content_sha256\":\"");
    push_sha256_hex(out, &outcome.content_sha256);
    out.push_str("\",\"isolated_home_id\":\"");
    push_json_escaped(out, outcome.isolated_home_id.as_str());
    out.push_str("\",\"active_home_id\":\"");
    push_json_escaped(out, outcome.active_home_id.as_str());
    out.push_str("\",\"home_mode\":\"");
    out.push_str(outcome.mode.kind_str());
    out.push_str("\",\"shared_group\":");
    match outcome.mode.group_name() {
        Some(g) => {
            out.push('"');
            push_json_escaped(out, g);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

fn write_mode_switch_json_into(out: &mut String, outcome: &ModeSwitchOutcome) {
    out.push_str("{\"ok\":true,\"app_id\":\"");
    push_json_escaped(out, &outcome.app_id);
    out.push_str("\",\"previous_mode\":\"");
    out.push_str(outcome.previous_mode.kind_str());
    out.push_str("\",\"active_mode\":\"");
    out.push_str(outcome.active_mode.kind_str());
    out.push_str("\",\"shared_group\":");
    match outcome.active_mode.group_name() {
        Some(g) => {
            out.push('"');
            push_json_escaped(out, g);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"isolated_home_id\":\"");
    push_json_escaped(out, outcome.isolated_home_id.as_str());
    out.push_str("\",\"active_home_id\":\"");
    push_json_escaped(out, outcome.active_home_id.as_str());
    out.push_str("\",\"preserved_previous_home_id\":\"");
    push_json_escaped(out, outcome.preserved_previous_home_id.as_str());
    out.push_str("\"}");
}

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

pub(crate) fn home_write_json(app_id: &str, rel_path: &str, data: &[u8]) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    match with_store(|store, backend| store.write_active_home_file(backend, app_id, rel_path, data))
    {
        Ok(receipt) => {
            out.push_str("{\"ok\":true,\"app_id\":\"");
            push_json_escaped(&mut out, &receipt.app_id);
            out.push_str("\",\"home_id\":\"");
            push_json_escaped(&mut out, receipt.home_id.as_str());
            out.push_str("\",\"home_mode\":\"");
            out.push_str(receipt.mode.kind_str());
            out.push_str("\",\"path\":\"");
            push_json_escaped(&mut out, &receipt.rel_path);
            out.push_str("\",\"abs_path\":\"");
            push_json_escaped(&mut out, &receipt.abs_path);
            out.push_str("\",\"bytes\":");
            push_u64(&mut out, receipt.bytes as u64);
            out.push_str(",\"sha256\":\"");
            push_sha256_hex(&mut out, &receipt.sha256);
            out.push_str("\"}");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn home_read_bytes(
    app_id: &str,
    rel_path: &str,
) -> Result<Vec<u8>, (&'static str, String)> {
    match with_store(|store, backend| store.read_active_home_file(backend, app_id, rel_path)) {
        Ok((_, bytes)) => Ok(bytes),
        Err(err) => {
            let mut out = String::with_capacity(160);
            err.write_json_into(&mut out);
            Err((err.http_status(), out))
        }
    }
}

pub(crate) fn home_list_json(app_id: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    match with_store(|store, backend| store.list_active_home_files(backend, app_id)) {
        Ok((home_id, entries)) => {
            out.push_str("{\"ok\":true,\"app_id\":\"");
            push_json_escaped(&mut out, app_id);
            out.push_str("\",\"home_id\":\"");
            push_json_escaped(&mut out, home_id.as_str());
            out.push_str("\",\"entries\":[");
            for (i, entry) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":\"");
                push_json_escaped(&mut out, &entry.name);
                out.push_str("\",\"is_dir\":");
                out.push_str(if entry.is_dir { "true" } else { "false" });
                out.push_str(",\"bytes\":");
                push_u64(&mut out, u64::from(entry.bytes));
                out.push('}');
            }
            out.push_str("]}");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}
