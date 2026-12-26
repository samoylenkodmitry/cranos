//! Kernel state and HTTP API handlers for app-agnostic container mount visibility and scoped
//! file/directory portals (`GET /containers/mounts`, `POST /containers/mounts/{grant,revoke,check}`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    MountAccess, MountPolicyError, PortalGrantId, PortalGrantRequest, PortalLifetime, PortalScope,
    VolumeId,
};
use cranos_runtime::kernel_services_hotpath::{
    write_mount_check_allowed_json, write_mount_check_denied_json, write_mount_error_json,
    write_mount_grant_portal_ok_json, write_mount_grant_spec_ok_json,
    write_mount_revoke_exit_ok_json, write_mount_status_all_json, write_mount_status_single_json,
};
use serde_json::Value;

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

fn parse_req_str<'a>(val: &'a Value, key: &str) -> Result<&'a str, String> {
    val.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing or non-string field '{key}'"))
}

fn parse_container_id(val: &Value) -> Result<ContainerId, String> {
    parse_req_str(val, "container").and_then(|s| ContainerId::new(s).map_err(|e| format!("{e}")))
}

fn parse_now_ms(val: &Value) -> Result<u64, String> {
    match val.get("now_ms") {
        None => Ok(now_ms()),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| String::from("now_ms must be unsigned integer")),
    }
}

fn parse_bool(val: &Value, key: &str) -> Result<Option<bool>, String> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        _ => Err(format!("field '{key}' must be boolean")),
    }
}

fn parse_bind_rule(item: &Value) -> Result<BindMountRule, String> {
    let volume = VolumeId::new(parse_req_str(item, "volume")?).map_err(|e| format!("{e}"))?;
    let host_subpath = String::from(parse_req_str(item, "host_subpath")?);
    let guest_mount_path = String::from(parse_req_str(item, "guest_mount_path")?);
    let access = MountAccess::parse(parse_req_str(item, "access")?).map_err(|e| format!("{e}"))?;
    let follow_symlinks_within_root = parse_bool(item, "follow_symlinks")?.unwrap_or(false);
    Ok(BindMountRule {
        volume,
        host_subpath,
        guest_mount_path,
        access,
        follow_symlinks_within_root,
    })
}

// Returns read-only JSON visibility for all containers or one `?container=<id>` filter.
pub(crate) fn status_json(container_filter: Option<&str>) -> (&'static str, String) {
    let ts = now_ms();
    let broker = MOUNT_BROKER.lock();
    let mut scratch = Vec::with_capacity(16);

    if let Some(raw_id) = container_filter {
        let cid = match ContainerId::new(raw_id) {
            Ok(id) => id,
            Err(err) => return error_json("400 Bad Request", &format!("{err}")),
        };
        let mut out = String::with_capacity(384);
        return match write_mount_status_single_json(&broker, &cid, ts, &mut scratch, &mut out) {
            Ok(()) => ("200 OK", out),
            Err(err) => error_json("404 Not Found", &format!("{err}")),
        };
    }

    let mut out = String::with_capacity(512);
    write_mount_status_all_json(&broker, ts, &mut scratch, &mut out);
    ("200 OK", out)
}

// Registers/updates a container isolation spec and/or issues a scoped portal grant.
pub(crate) fn grant_json(body: &str) -> (&'static str, String) {
    let val: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return error_json("400 Bad Request", "invalid JSON"),
    };
    let cid = match parse_container_id(&val) {
        Ok(id) => id,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    let has_spec_fields = val.get("mounts").is_some()
        || val.get("shared_group").is_some()
        || val.get("allow_network").is_some()
        || val.get("allow_gpu").is_some()
        || val.get("allow_audio").is_some()
        || val.get("allow_usb").is_some()
        || val.get("persist_home").is_some()
        || val.get("register").and_then(|v| v.as_bool()) == Some(true);

    let has_portal_fields = val.get("host_path").is_some() || val.get("volume").is_some();
    if !has_spec_fields && !has_portal_fields {
        return error_json(
            "400 Bad Request",
            "expected container mount specification or portal grant fields",
        );
    }

    let ts = match parse_now_ms(&val) {
        Ok(n) => n,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    let mut broker = MOUNT_BROKER.lock();
    let mut registered_mounts = None;

    if has_spec_fields {
        let mut spec = ContainerIsolationSpec::minimal(cid.clone());
        if let Some(group_val) = val.get("shared_group")
            && !group_val.is_null()
        {
            match group_val.as_str() {
                Some(s) => spec.shared_group = Some(String::from(s)),
                None => {
                    return error_json("400 Bad Request", "shared_group must be string or null");
                }
            }
        }
        for (key, dst) in [
            ("allow_network", &mut spec.allow_network),
            ("allow_gpu", &mut spec.allow_gpu),
            ("allow_audio", &mut spec.allow_audio),
            ("allow_usb", &mut spec.allow_usb),
            ("persist_home", &mut spec.persist_home),
        ] {
            match parse_bool(&val, key) {
                Ok(Some(flag)) => *dst = flag,
                Ok(None) => {}
                Err(msg) => return error_json("400 Bad Request", &msg),
            }
        }
        if let Some(mounts_val) = val.get("mounts") {
            let Some(arr) = mounts_val.as_array() else {
                return error_json("400 Bad Request", "mounts must be a JSON array");
            };
            for item in arr {
                match parse_bind_rule(item) {
                    Ok(rule) => spec.mounts.push(rule),
                    Err(msg) => return error_json("400 Bad Request", &msg),
                }
            }
        }
        let mount_count = spec.mounts.len();
        if let Err(err) = broker.register_container(spec) {
            return error_json("422 Unprocessable Entity", &format!("{err}"));
        }
        registered_mounts = Some(mount_count);
    } else if val.get("register").and_then(|v| v.as_bool()) != Some(false)
        && broker.container_spec(&cid).is_none()
        && let Err(err) = broker.register_container(ContainerIsolationSpec::minimal(cid.clone()))
    {
        return error_json("422 Unprocessable Entity", &format!("{err}"));
    }

    if !has_portal_fields {
        let mut out = String::with_capacity(64 + cid.as_str().len());
        write_mount_grant_spec_ok_json(cid.as_str(), registered_mounts.unwrap_or(0), &mut out);
        return ("200 OK", out);
    }

    let portal_req = (|| -> Result<PortalGrantRequest, String> {
        let volume = VolumeId::new(parse_req_str(&val, "volume")?).map_err(|e| format!("{e}"))?;
        let host_path = String::from(parse_req_str(&val, "host_path")?);
        let scope =
            PortalScope::parse(parse_req_str(&val, "scope")?).map_err(|e| format!("{e}"))?;
        let access =
            MountAccess::parse(parse_req_str(&val, "access")?).map_err(|e| format!("{e}"))?;
        let lifetime = if let Some(ttl_val) = val.get("ttl_ms") {
            let ttl = ttl_val
                .as_u64()
                .ok_or_else(|| String::from("ttl_ms must be unsigned integer"))?;
            PortalLifetime::TtlMs(ttl)
        } else {
            match val.get("lifetime").and_then(|v| v.as_str()) {
                None | Some("until_exit") => PortalLifetime::UntilContainerExit,
                Some("persistent") => PortalLifetime::Persistent,
                Some(_) => {
                    return Err(String::from(
                        "expected lifetime 'until_exit' or 'persistent'",
                    ));
                }
            }
        };
        Ok(PortalGrantRequest {
            container_id: cid.clone(),
            volume,
            host_path,
            scope,
            access,
            lifetime,
            now_ms: ts,
        })
    })();

    let req = match portal_req {
        Ok(r) => r,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };

    match broker.grant_portal(req) {
        Ok(grant) => {
            let mut out = String::with_capacity(
                192 + grant.container_id.as_str().len()
                    + grant.canonical_host_path.len()
                    + grant.guest_portal_path.len(),
            );
            write_mount_grant_portal_ok_json(&grant, &mut out);
            ("200 OK", out)
        }
        Err(err) => error_json("422 Unprocessable Entity", &format!("{err}")),
    }
}

// Revokes one portal grant (`grant_id`) or all session portals on container exit (`container` + `exit:true`).
pub(crate) fn revoke_json(body: &str) -> (&'static str, String) {
    let val: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return error_json("400 Bad Request", "invalid JSON"),
    };

    let mut broker = MOUNT_BROKER.lock();
    if let Some(raw_id) = val.get("grant_id").and_then(|v| v.as_u64()) {
        let gid = match PortalGrantId::new(raw_id) {
            Ok(id) => id,
            Err(err) => return error_json("400 Bad Request", &format!("{err}")),
        };
        return match broker.revoke_portal(gid) {
            Ok(()) => (
                "200 OK",
                format!("{{\"ok\":true,\"revoked_grant_id\":{}}}\n", gid.as_u64()),
            ),
            Err(MountPolicyError::UnknownPortal) => {
                error_json("404 Not Found", "unknown portal grant")
            }
            Err(err) => error_json("400 Bad Request", &format!("{err}")),
        };
    }

    if val.get("exit").and_then(|v| v.as_bool()) == Some(true)
        && let Some(raw_container) = val.get("container").and_then(|v| v.as_str())
    {
        let cid = match ContainerId::new(raw_container) {
            Ok(id) => id,
            Err(err) => return error_json("400 Bad Request", &format!("{err}")),
        };
        return match broker.on_container_exit(&cid) {
            Ok(count) => {
                let mut out = String::with_capacity(64 + cid.as_str().len());
                write_mount_revoke_exit_ok_json(cid.as_str(), count, &mut out);
                ("200 OK", out)
            }
            Err(MountPolicyError::UnknownContainer) => {
                error_json("404 Not Found", "unknown container")
            }
            Err(err) => error_json("400 Bad Request", &format!("{err}")),
        };
    }

    error_json(
        "400 Bad Request",
        "expected grant_id or container with exit=true",
    )
}

// Authorizes one guest path access probe and records a structured audit entry.
pub(crate) fn check_json(body: &str) -> (&'static str, String) {
    let val: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return error_json("400 Bad Request", "invalid JSON"),
    };
    let cid = match parse_container_id(&val) {
        Ok(id) => id,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };
    let guest_path = match parse_req_str(&val, "guest_path") {
        Ok(s) => s,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };
    let op = match val.get("op").and_then(|v| v.as_str()) {
        None => AccessOp::Read,
        Some(raw) => match AccessOp::parse(raw) {
            Ok(parsed) => parsed,
            Err(err) => return error_json("400 Bad Request", &format!("{err}")),
        },
    };
    let ts = match parse_now_ms(&val) {
        Ok(n) => n,
        Err(msg) => return error_json("400 Bad Request", &msg),
    };
    let symlink_target = match val.get("symlink_target") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        _ => return error_json("400 Bad Request", "symlink_target must be string or null"),
    };

    let mut broker = MOUNT_BROKER.lock();
    match broker.authorize_guest_path(&cid, guest_path, op, ts, symlink_target) {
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
