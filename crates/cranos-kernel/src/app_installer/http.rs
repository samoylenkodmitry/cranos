use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_config_bridge_hotpath::{
    ActiveInstallView, InstallerHitView, InstallerSnapshotView, write_installer_snapshot_json,
    write_json_err_message_line, write_json_ok_message_line,
};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::parse_installer_request_json;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_installer_found_status_into, write_joined_slice_into,
};

use crate::net::HttpClient;

use super::install::start_install;
use super::probe::snapshot;
use super::state::{
    FEATURED_SPECS, InstallOptions, InstallerSnapshot, PackageSearchHit, PackageSource, STATE,
};

/// Gives a remote client the state after the next look at the images.
pub fn answer_status(client: HttpClient) {
    STATE.lock().status_clients.push((client, None));
}

/// Gives a remote client the packages for its search, together with the state.
pub fn answer_search(
    client: HttpClient,
    query: String,
    hits: Vec<PackageSearchHit>,
    errors: Vec<String>,
) {
    STATE.lock().status_clients.push((
        client,
        Some(Found {
            query,
            hits,
            errors,
        }),
    ));
}

pub(super) fn answer_status_clients() {
    if STATE.lock().status_clients.is_empty() {
        return;
    }
    let state = snapshot();
    let mut clients = {
        let mut st = STATE.lock();
        if !st.wanted.is_empty() {
            return;
        }
        core::mem::take(&mut st.status_clients)
    };
    let mut buf = String::with_capacity(1024 + state.results.len() * 192);
    let mut status_scratch = String::new();
    let mut err_scratch = String::new();
    for (client, found) in clients.drain(..) {
        buf.clear();
        match found {
            Some(found) => write_snapshot_json_with_found_into(
                &mut buf,
                &state,
                &found,
                &mut status_scratch,
                &mut err_scratch,
            ),
            None => write_snapshot_json_into(&mut buf, &state),
        }
        buf.push('\n');
        client.answer(&buf);
    }
}

pub(super) struct Found {
    pub(super) query: String,
    pub(super) hits: Vec<PackageSearchHit>,
    pub(super) errors: Vec<String>,
}

/// Starts the install of a remote client.
pub fn http_install(client: HttpClient, payload: &str) {
    let started = parse_install(payload).and_then(|opts| start_install(opts, Some(client)));
    if let Some(started) = started.transpose() {
        answer(client, started);
    }
}

fn parse_install(payload: &str) -> Result<InstallOptions, String> {
    let spec = parse_installer_request_json(payload)?;
    Ok(InstallOptions {
        package: spec.package.into_owned(),
        source: spec
            .source
            .as_deref()
            .and_then(PackageSource::parse)
            .unwrap_or(PackageSource::Official),
        target_container: spec.target_container.map(alloc::borrow::Cow::into_owned),
        web: spec.web,
        gpu: spec.gpu,
        audio: spec.audio,
        persistent_home: spec.persistent_home,
        auto_clipboard: spec.auto_clipboard,
    })
}

pub(super) fn answer(client: HttpClient, started: Result<String, String>) {
    match started {
        Ok(message) => {
            let mut body = String::with_capacity(28 + message.len());
            write_json_ok_message_line(&mut body, &message);
            client.answer(&body);
        }
        Err(error) => {
            let mut body = String::with_capacity(28 + error.len());
            write_json_err_message_line(&mut body, &error);
            client.answer_status("400 Bad Request", &body);
        }
    }
}

fn write_snapshot_json_with_found_into(
    out: &mut String,
    s: &InstallerSnapshot,
    found: &Found,
    status_scratch: &mut String,
    err_scratch: &mut String,
) {
    let active_install = s.active_install.as_ref().map(|a| ActiveInstallView {
        job_id: a.job_id,
        package: &a.package,
        stage: a.stage,
        item_count: a.item_count,
        elapsed_secs: a.elapsed_secs,
        can_cancel: a.can_cancel,
        description: &a.description,
    });
    if found.query.is_empty() {
        write_installer_snapshot_json(
            out,
            InstallerSnapshotView {
                query: "",
                searching: false,
                status: "Showing featured Arch & AUR packages",
                error: None,
                selected_pkg: s.selected_pkg.as_deref(),
                target_container: s.target_container.as_deref(),
                asks_target: s.asks_target,
                web: s.web,
                gpu: s.gpu,
                audio: s.audio,
                persistent_home: s.persistent_home,
                auto_clipboard: s.auto_clipboard,
                installing: s.installing.as_deref(),
                builder_available: s.builder_available,
                builder_notice: s.builder_notice.as_deref(),
                builder_caps: &s.builder_caps,
                home_notice: s.home_notice.as_deref(),
                install_block_reason: s.install_block_reason.as_deref(),
                active_install,
                results: FEATURED_SPECS.iter().map(|spec| InstallerHitView {
                    name: spec.name,
                    version: spec.version,
                    repo: spec.repo,
                    source: spec.source.as_str(),
                    description: spec.description,
                    votes: spec.votes,
                }),
            },
        );
    } else {
        write_installer_found_status_into(status_scratch, found.hits.len(), &found.query);
        let error = if found.errors.is_empty() {
            None
        } else {
            write_joined_slice_into(err_scratch, &found.errors, "; ");
            Some(err_scratch.as_str())
        };
        write_installer_snapshot_json(
            out,
            InstallerSnapshotView {
                query: &found.query,
                searching: false,
                status: status_scratch,
                error,
                selected_pkg: s.selected_pkg.as_deref(),
                target_container: s.target_container.as_deref(),
                asks_target: s.asks_target,
                web: s.web,
                gpu: s.gpu,
                audio: s.audio,
                persistent_home: s.persistent_home,
                auto_clipboard: s.auto_clipboard,
                installing: s.installing.as_deref(),
                builder_available: s.builder_available,
                builder_notice: s.builder_notice.as_deref(),
                builder_caps: &s.builder_caps,
                home_notice: s.home_notice.as_deref(),
                install_block_reason: s.install_block_reason.as_deref(),
                active_install,
                results: found.hits.iter().map(|h| InstallerHitView {
                    name: &h.name,
                    version: &h.version,
                    repo: &h.repo,
                    source: h.source.as_str(),
                    description: &h.description,
                    votes: h.votes,
                }),
            },
        );
    }
}

fn write_snapshot_json_into(out: &mut String, s: &InstallerSnapshot) {
    let active_install = s.active_install.as_ref().map(|a| ActiveInstallView {
        job_id: a.job_id,
        package: &a.package,
        stage: a.stage,
        item_count: a.item_count,
        elapsed_secs: a.elapsed_secs,
        can_cancel: a.can_cancel,
        description: &a.description,
    });
    write_installer_snapshot_json(
        out,
        InstallerSnapshotView {
            query: &s.query,
            searching: s.searching,
            status: &s.status,
            error: s.error.as_deref(),
            selected_pkg: s.selected_pkg.as_deref(),
            target_container: s.target_container.as_deref(),
            asks_target: s.asks_target,
            web: s.web,
            gpu: s.gpu,
            audio: s.audio,
            persistent_home: s.persistent_home,
            auto_clipboard: s.auto_clipboard,
            installing: s.installing.as_deref(),
            builder_available: s.builder_available,
            builder_notice: s.builder_notice.as_deref(),
            builder_caps: &s.builder_caps,
            home_notice: s.home_notice.as_deref(),
            install_block_reason: s.install_block_reason.as_deref(),
            active_install,
            results: s.results.iter().map(|h| InstallerHitView {
                name: &h.name,
                version: &h.version,
                repo: &h.repo,
                source: h.source.as_str(),
                description: &h.description,
                votes: h.votes,
            }),
        },
    );
}
