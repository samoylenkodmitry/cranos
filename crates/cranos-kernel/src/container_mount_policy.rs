//! Kernel state and HTTP API handlers for app-agnostic container mount visibility and scoped
//! file/directory portals (`GET /containers/mounts`, `POST /containers/mounts/{grant,revoke,check}`).

use alloc::{string::String, vec::Vec};

use cranos_runtime::container_mount_policy::{
    ContainerId, ContainerIsolationSpec, ContainerMountBroker, MountPolicyError,
};
use cranos_runtime::kernel_services_hotpath::{
    write_mount_check_allowed_json, write_mount_check_denied_json, write_mount_error_json,
    write_mount_grant_portal_ok_json, write_mount_grant_spec_ok_json,
    write_mount_revoke_exit_ok_json, write_mount_status_all_json, write_mount_status_single_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    MountRevokeReq, parse_mount_check_json, parse_mount_grant_json, parse_mount_revoke_json,
    write_mount_policy_error_json, write_mount_revoke_grant_ok_json,
};

use crate::{cpu, sync::SpinMutex};

static MOUNT_BROKER: SpinMutex<ContainerMountBroker> = SpinMutex::new(ContainerMountBroker::new());

fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

fn error_json(status: &'static str, msg: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(32 + msg.len());
    write_mount_error_json(msg, &mut out);
    (status, out)
}

fn policy_error_json(status: &'static str, err: &MountPolicyError) -> (&'static str, String) {
    let mut out = String::with_capacity(64);
    write_mount_policy_error_json(err, &mut out);
    (status, out)
}

// Returns read-only JSON visibility for all containers or one `?container=<id>` filter.
pub(crate) fn status_json(container_filter: Option<&str>) -> (&'static str, String) {
    let ts = now_ms();
    if let Some(raw_id) = container_filter {
        let cid = match ContainerId::new(raw_id) {
            Ok(id) => id,
            Err(err) => return policy_error_json("400 Bad Request", &err),
        };
        let broker = MOUNT_BROKER.lock();
        let mut scratch = Vec::with_capacity(16);
        let mut out = String::with_capacity(384);
        return match write_mount_status_single_json(&broker, &cid, ts, &mut scratch, &mut out) {
            Ok(()) => ("200 OK", out),
            Err(err) => policy_error_json("404 Not Found", &err),
        };
    }

    let broker = MOUNT_BROKER.lock();
    let mut scratch = Vec::with_capacity(16);
    let mut out = String::with_capacity(512);
    write_mount_status_all_json(&broker, ts, &mut scratch, &mut out);
    ("200 OK", out)
}

// Registers/updates a container isolation spec and/or issues a scoped portal grant.
pub(crate) fn grant_json(body: &str) -> (&'static str, String) {
    let req = match parse_mount_grant_json(body, now_ms) {
        Ok(r) => r,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    let mut broker = MOUNT_BROKER.lock();
    let finish_portal =
        |broker: &mut ContainerMountBroker, portal_req| match broker.grant_portal(portal_req) {
            Ok(grant) => {
                let mut out = String::with_capacity(
                    192 + grant.container_id.as_str().len()
                        + grant.canonical_host_path.len()
                        + grant.guest_portal_path.len(),
                );
                write_mount_grant_portal_ok_json(&grant, &mut out);
                ("200 OK", out)
            }
            Err(err) => policy_error_json("422 Unprocessable Entity", &err),
        };
    let mut registered_mounts = None;

    if let Some(spec) = req.spec {
        let mount_count = spec.mounts.len();
        if let Err(err) = broker.register_container(spec) {
            return policy_error_json("422 Unprocessable Entity", &err);
        }
        registered_mounts = Some(mount_count);
    } else if req.auto_register_if_missing && broker.container_spec(&req.container).is_none() {
        return match req.portal {
            Some(portal_req) => {
                if let Err(err) =
                    broker.register_container(ContainerIsolationSpec::minimal(req.container))
                {
                    return policy_error_json("422 Unprocessable Entity", &err);
                }
                finish_portal(&mut broker, portal_req)
            }
            None => {
                let mut out = String::with_capacity(64 + req.container.as_str().len());
                write_mount_grant_spec_ok_json(req.container.as_str(), 0, &mut out);
                if let Err(err) =
                    broker.register_container(ContainerIsolationSpec::minimal(req.container))
                {
                    return policy_error_json("422 Unprocessable Entity", &err);
                }
                ("200 OK", out)
            }
        };
    }

    let Some(portal_req) = req.portal else {
        let mut out = String::with_capacity(64 + req.container.as_str().len());
        write_mount_grant_spec_ok_json(
            req.container.as_str(),
            registered_mounts.unwrap_or(0),
            &mut out,
        );
        return ("200 OK", out);
    };

    finish_portal(&mut broker, portal_req)
}

// Revokes one portal grant (`grant_id`) or all session portals on container exit (`container` + `exit:true`).
pub(crate) fn revoke_json(body: &str) -> (&'static str, String) {
    let parsed = match parse_mount_revoke_json(body) {
        Ok(r) => r,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    let mut broker = MOUNT_BROKER.lock();
    match parsed {
        MountRevokeReq::GrantId(gid) => match broker.revoke_portal(gid) {
            Ok(()) => {
                let mut out = String::with_capacity(48);
                write_mount_revoke_grant_ok_json(gid.as_u64(), &mut out);
                ("200 OK", out)
            }
            Err(MountPolicyError::UnknownPortal) => {
                error_json("404 Not Found", "unknown portal grant")
            }
            Err(err) => policy_error_json("400 Bad Request", &err),
        },
        MountRevokeReq::ContainerExit(raw_cid) => {
            let cid = match ContainerId::new(raw_cid.as_str()) {
                Ok(id) => id,
                Err(err) => return policy_error_json("400 Bad Request", &err),
            };
            match broker.on_container_exit(&cid) {
                Ok(count) => {
                    let mut out = String::with_capacity(64 + cid.as_str().len());
                    write_mount_revoke_exit_ok_json(cid.as_str(), count, &mut out);
                    ("200 OK", out)
                }
                Err(MountPolicyError::UnknownContainer) => {
                    error_json("404 Not Found", "unknown container")
                }
                Err(err) => policy_error_json("400 Bad Request", &err),
            }
        }
    }
}

// Authorizes one guest path access probe and records a structured audit entry.
pub(crate) fn check_json(body: &str) -> (&'static str, String) {
    let req = match parse_mount_check_json(body, now_ms) {
        Ok(r) => r,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    let cid = match ContainerId::new(req.container.as_str()) {
        Ok(id) => id,
        Err(err) => return policy_error_json("400 Bad Request", &err),
    };
    let mut broker = MOUNT_BROKER.lock();
    match broker.authorize_guest_path(
        &cid,
        req.guest_path.as_str(),
        req.op,
        req.now_ms,
        req.symlink_target.as_ref().map(|s| s.as_str()),
    ) {
        Ok(target) => {
            let mut out = String::with_capacity(
                144 + target.container_id.as_str().len()
                    + target.volume.as_str().len()
                    + target.host_path.len()
                    + target.guest_path.len(),
            );
            write_mount_check_allowed_json(&target, &mut out);
            ("200 OK", out)
        }
        Err(err) => {
            let mut out = String::with_capacity(96);
            write_mount_check_denied_json(&err, &mut out);
            ("403 Forbidden", out)
        }
    }
}
