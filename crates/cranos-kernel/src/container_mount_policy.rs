//! Kernel state and HTTP API handlers for app-agnostic container mount visibility and scoped
//! file/directory portals (`GET /containers/mounts`, `POST /containers/mounts/{grant,revoke,check}`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    ContainerVisibilityReport, MountAccess, MountPolicyError, PortalGrantId, PortalGrantRequest,
    PortalLifetime, PortalScope, VisibleMountKind, VolumeId,
};
use serde_json::Value;

use crate::{cpu, sync::SpinMutex, tools::json_escape};

static MOUNT_BROKER: SpinMutex<ContainerMountBroker> = SpinMutex::new(ContainerMountBroker::new());

fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

fn error_json(status: &'static str, msg: &str) -> (&'static str, String) {
    (
        status,
        format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(msg)),
    )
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

fn report_json(report: &ContainerVisibilityReport) -> String {
    let group_json = match report.spec.shared_group {
        Some(ref group) => format!("\"{}\"", json_escape(group)),
        None => String::from("null"),
    };
    let hidden_count = report
        .spec
        .mounts
        .iter()
        .filter(|m| m.access == MountAccess::Hidden)
        .count();
    let mounts: Vec<String> = report
        .visible_mounts
        .iter()
        .map(|m| {
            let (kind, portal_id_json) = match m.kind {
                VisibleMountKind::BindMount => ("bind", String::from("null")),
                VisibleMountKind::Portal(id) => ("portal", format!("{}", id.as_u64())),
            };
            let scope_json = match m.scope {
                Some(s) => format!("\"{}\"", s.as_str()),
                None => String::from("null"),
            };
            format!(
                "{{\"guest_path\":\"{}\",\"volume\":\"{}\",\"host_subpath\":\"{}\",\"access\":\"{}\",\"kind\":\"{}\",\"portal_id\":{},\"scope\":{},\"follow_symlinks\":{}}}",
                json_escape(&m.guest_path),
                json_escape(m.volume.as_str()),
                json_escape(&m.host_subpath),
                m.access.as_str(),
                kind,
                portal_id_json,
                scope_json,
                m.follow_symlinks_within_root,
            )
        })
        .collect();
    format!(
        "{{\"container\":\"{}\",\"shared_group\":{},\"allow_network\":{},\"allow_gpu\":{},\"allow_audio\":{},\"allow_usb\":{},\"persist_home\":{},\"hidden_rule_count\":{},\"visible_mounts\":[{}]}}",
        json_escape(report.spec.container_id.as_str()),
        group_json,
        report.spec.allow_network,
        report.spec.allow_gpu,
        report.spec.allow_audio,
        report.spec.allow_usb,
        report.spec.persist_home,
        hidden_count,
        mounts.join(","),
    )
}

// Returns read-only JSON visibility for all containers or one `?container=<id>` filter.
pub(crate) fn status_json(container_filter: Option<&str>) -> (&'static str, String) {
    let ts = now_ms();
    let broker = MOUNT_BROKER.lock();
    let next_portal_id = broker.next_portal_id();
    let audit_entries = broker.audit_log().len();

    if let Some(raw_id) = container_filter {
        let cid = match ContainerId::new(raw_id) {
            Ok(id) => id,
            Err(err) => return error_json("400 Bad Request", &format!("{err}")),
        };
        return match broker.list_visible_mounts(&cid, ts) {
            Ok(report) => (
                "200 OK",
                format!(
                    "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"container\":{}}}\n",
                    next_portal_id,
                    audit_entries,
                    report_json(&report),
                ),
            ),
            Err(err) => error_json("404 Not Found", &format!("{err}")),
        };
    }

    let mut items = Vec::new();
    for spec in broker.containers() {
        if let Ok(report) = broker.list_visible_mounts(&spec.container_id, ts) {
            items.push(report_json(&report));
        }
    }
    (
        "200 OK",
        format!(
            "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"containers\":[{}]}}\n",
            next_portal_id,
            audit_entries,
            items.join(","),
        ),
    )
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
        return (
            "200 OK",
            format!(
                "{{\"ok\":true,\"container\":\"{}\",\"registered_mounts\":{}}}\n",
                json_escape(cid.as_str()),
                registered_mounts.unwrap_or(0),
            ),
        );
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
        Ok(grant) => (
            "200 OK",
            format!(
                "{{\"ok\":true,\"container\":\"{}\",\"grant_id\":{},\"volume\":\"{}\",\"canonical_host_path\":\"{}\",\"guest_portal_path\":\"{}\",\"scope\":\"{}\",\"access\":\"{}\",\"created_ms\":{}}}\n",
                json_escape(grant.container_id.as_str()),
                grant.grant_id.as_u64(),
                json_escape(grant.volume.as_str()),
                json_escape(&grant.canonical_host_path),
                json_escape(&grant.guest_portal_path),
                grant.scope.as_str(),
                grant.access.as_str(),
                grant.created_ms,
            ),
        ),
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
            Ok(count) => (
                "200 OK",
                format!(
                    "{{\"ok\":true,\"container\":\"{}\",\"revoked_count\":{}}}\n",
                    json_escape(cid.as_str()),
                    count,
                ),
            ),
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
            let portal_json = match target.via_portal_id {
                Some(id) => format!("{}", id.as_u64()),
                None => String::from("null"),
            };
            (
                "200 OK",
                format!(
                    "{{\"ok\":true,\"allowed\":true,\"container\":\"{}\",\"volume\":\"{}\",\"host_path\":\"{}\",\"guest_path\":\"{}\",\"access\":\"{}\",\"portal_id\":{}}}\n",
                    json_escape(target.container_id.as_str()),
                    json_escape(target.volume.as_str()),
                    json_escape(&target.host_path),
                    json_escape(&target.guest_path),
                    target.effective_access.as_str(),
                    portal_json,
                ),
            )
        }
        Err(err) => (
            "403 Forbidden",
            format!(
                "{{\"ok\":false,\"allowed\":false,\"error\":\"{}\"}}\n",
                json_escape(&format!("{err}")),
            ),
        ),
    }
}
