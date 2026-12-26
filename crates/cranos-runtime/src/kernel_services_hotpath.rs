//! Zero-allocation streaming JSON, formatting, and x86-64 mini-assembler hot paths
//! shared by the bare-metal kernel services (`driver_service`, `container_mount_policy`,
//! `toolchain_bootstrap`, `tasks`, `interactive`, and `ring0`).
//!
//! All routines are `#![forbid(unsafe_code)]`, `#![no_std]`-compatible, and write into
//! caller-provided buffers so steady-state polling, status reporting, and assembly do
//! zero heap allocations while preserving bit-exact wire and machine-code output.
#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::application::Session;
use crate::container_mount_policy::{
    AuthorizedHostTarget, ContainerId, ContainerIsolationSpec, ContainerMountBroker, MountAccess,
    MountPolicyError, PortalGrant, PortalScope, VisibleMountKind,
};
use crate::driver_service::ServiceReply;
use crate::openai_sse::push_json_escape_loose;
use crate::tasks::{PublishedAction, Sensor, Task};
use crate::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapReceipt, EquivalenceVerdict, ToolchainBootstrapStore,
    ToolchainRecord, ToolchainSlot,
};
use crate::vr_host_hotpath::write_json_str;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn write_loose_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_loose(out, s);
    out.push('"');
}

fn write_loose_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => write_loose_json_str(out, v),
        None => out.push_str("null"),
    }
}

fn write_lossy_utf8_loose_json_str(out: &mut String, bytes: &[u8]) {
    out.push('"');
    for chunk in bytes.utf8_chunks() {
        push_json_escape_loose(out, chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
    out.push('"');
}

fn push_hex_bytes(out: &mut String, bytes: &[u8]) {
    let mut chunk_buf = [0u8; 64];
    for chunk in bytes.chunks(32) {
        for (i, &b) in chunk.iter().enumerate() {
            chunk_buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
            chunk_buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
        }
        if let Ok(hex) = core::str::from_utf8(&chunk_buf[..chunk.len() * 2]) {
            out.push_str(hex);
        }
    }
}

fn write_hex32_quoted(out: &mut String, digest: &[u8; 32]) {
    out.push('"');
    push_hex_bytes(out, digest);
    out.push('"');
}

fn write_opt_hex32_json(out: &mut String, digest: Option<&[u8; 32]>) {
    match digest {
        Some(d) => write_hex32_quoted(out, d),
        None => out.push_str("null"),
    }
}

// ============================================================================
// Driver Service Streaming JSON Helpers
// ============================================================================

/// Borrowed telemetry snapshot for one managed persistent Ring-3 driver service.
#[derive(Clone, Copy, Debug)]
pub struct DriverServiceStatusView<'a> {
    /// Registered driver service name.
    pub name: &'a str,
    /// Installed driver manifest revision.
    pub revision: u32,
    /// Current supervisor state label (`ServiceRunState::as_str`).
    pub state: &'a str,
    /// Whether an active Ring-3 daemon process is running.
    pub running: bool,
    /// Active or most recent daemon instance identifier.
    pub instance_id: u64,
    /// Number of crash-restart attempts performed.
    pub restarts: u32,
    /// Maximum automatic restarts allowed before faulting.
    pub max_restarts: u32,
    /// Cumulative unexpected exit / fault count.
    pub faults: u32,
    /// Total IPC requests handled across instances.
    pub requests_handled: u64,
    /// Currently queued pending IPC requests.
    pub pending_requests: usize,
    /// Active capability grants held by the running process.
    pub active_grants: usize,
    /// Cumulative authorized operations executed.
    pub granted_ops: u64,
    /// Cumulative unauthorized operations denied.
    pub unauthorized_attempts: u64,
    /// Whether a hardware IOMMU domain is currently bound.
    pub iommu_active: bool,
    /// Resident Ring-3 memory bytes currently mapped.
    pub process_bytes: usize,
    /// Cumulative CPU time consumed in nanoseconds.
    pub cpu_ns: u64,
    /// Cumulative cooperative scheduling slices run.
    pub slices: u64,
    /// Exit code from the most recent teardown.
    pub last_exit_code: i32,
    /// Hardware exception vector from the most recent teardown, if faulted.
    pub last_fault_vector: Option<u64>,
    /// Capability grants revoked on the most recent teardown.
    pub last_revoked: u64,
    /// Ring-3 bytes leaked on the most recent teardown (invariant: `0`).
    pub last_leaked_bytes: usize,
    /// Whether hardware IOMMU quarantine was triggered on teardown.
    pub last_iommu_quarantined: bool,
    /// PCIe Function-Level Resets attempted on teardown.
    pub last_flr_attempted: usize,
    /// Whether PCIe FLR succeeded on teardown.
    pub last_flr_ok: bool,
    /// Last human-readable error message, if any.
    pub last_error: Option<&'a str>,
}

/// Appends one driver service status JSON object directly into `out`.
pub fn write_driver_service_status_item_json(view: &DriverServiceStatusView<'_>, out: &mut String) {
    out.push_str("{\"name\":");
    write_loose_json_str(out, view.name);
    let _ = write!(
        out,
        ",\"revision\":{},\"state\":\"{}\",\"running\":{},\"instance_id\":{},\"restarts\":{},\"max_restarts\":{},\"faults\":{},\"requests_handled\":{},\"pending_requests\":{},\"active_grants\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"iommu_active\":{},\"process_bytes\":{},\"cpu_ns\":{},\"slices\":{},\"last_exit_code\":{},\"last_fault_vector\":",
        view.revision,
        view.state,
        view.running,
        view.instance_id,
        view.restarts,
        view.max_restarts,
        view.faults,
        view.requests_handled,
        view.pending_requests,
        view.active_grants,
        view.granted_ops,
        view.unauthorized_attempts,
        view.iommu_active,
        view.process_bytes,
        view.cpu_ns,
        view.slices,
        view.last_exit_code,
    );
    match view.last_fault_vector {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"last_revoked\":{},\"last_leaked_bytes\":{},\"last_iommu_quarantined\":{},\"last_flr_attempted\":{},\"last_flr_ok\":{},\"last_error\":",
        view.last_revoked,
        view.last_leaked_bytes,
        view.last_iommu_quarantined,
        view.last_flr_attempted,
        view.last_flr_ok,
    );
    write_loose_json_opt_str(out, view.last_error);
    out.push('}');
}

/// Appends a completed driver service IPC reply JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_reply_json(name: &str, rep: &ServiceReply, out: &mut String) {
    let _ = write!(out, "{{\"ok\":{},\"pending\":false,\"name\":", rep.ok);
    write_loose_json_str(out, name);
    let _ = write!(
        out,
        ",\"req_id\":{},\"instance_id\":{},\"status\":{},\"payload\":",
        rep.req_id, rep.instance_id, rep.status,
    );
    write_lossy_utf8_loose_json_str(out, &rep.payload);
    out.push_str(",\"payload_hex\":\"");
    push_hex_bytes(out, &rep.payload);
    out.push_str("\",\"error\":");
    write_loose_json_opt_str(out, rep.error.as_deref());
    out.push_str("}\n");
}

/// Appends a pending driver service IPC reply JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_pending_reply_json(
    name: &str,
    req_id: u64,
    instance_id: u64,
    state: &str,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"pending\":true,\"name\":");
    write_loose_json_str(out, name);
    let _ = writeln!(
        out,
        ",\"req_id\":{},\"instance_id\":{},\"state\":\"{}\"}}",
        req_id, instance_id, state
    );
}

/// Appends an unknown-service or unknown-request reply JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_unknown_reply_json(
    name: &str,
    req_id: u64,
    known_service: bool,
    out: &mut String,
) {
    if !known_service {
        out.push_str("{\"ok\":false,\"pending\":false,\"error\":\"unknown driver service '");
        push_json_escape_loose(out, name);
        let _ = writeln!(out, "'\",\"req_id\":{}}}", req_id);
    } else {
        out.push_str("{\"ok\":false,\"pending\":false,\"error\":\"unknown request id\",\"name\":");
        write_loose_json_str(out, name);
        let _ = writeln!(out, ",\"req_id\":{}}}", req_id);
    }
}

/// Appends a `service_call` acknowledgement JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_call_ok_json(
    name: &str,
    req_id: u64,
    instance_id: u64,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"name\":");
    write_loose_json_str(out, name);
    let _ = writeln!(
        out,
        ",\"req_id\":{},\"instance_id\":{}}}",
        req_id, instance_id
    );
}

/// Appends a `service_cancel_call` acknowledgement JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_cancel_ok_json(
    name: &str,
    req_id: u64,
    cancelled: bool,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"name\":");
    write_loose_json_str(out, name);
    let _ = writeln!(out, ",\"req_id\":{},\"cancelled\":{}}}", req_id, cancelled);
}

/// Appends a `service_start` acknowledgement JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_start_ok_json(
    name: &str,
    revision: u32,
    instance_id: u64,
    active_grants: usize,
    allocated_bytes: usize,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"name\":");
    write_loose_json_str(out, name);
    let _ = writeln!(
        out,
        ",\"revision\":{},\"instance_id\":{},\"active_grants\":{},\"allocated_bytes\":{}}}",
        revision, instance_id, active_grants, allocated_bytes
    );
}

/// Borrowed fields for formatting a `service_stop` acknowledgement JSON response.
#[derive(Clone, Copy, Debug)]
pub struct DriverServiceStopView<'a> {
    /// Service name that was stopped.
    pub name: &'a str,
    /// Whether an active Ring-3 process was running prior to stop.
    pub was_running: bool,
    /// Whether a queued boot autostart entry was cancelled.
    pub cancelled_queued: bool,
    /// Last daemon instance identifier.
    pub instance_id: u64,
    /// Final supervisor state label.
    pub state: &'a str,
    /// Final teardown exit code.
    pub exit_code: i32,
    /// Total capability grants revoked during teardown.
    pub total_revoked: u64,
    /// Remaining active capability grants after teardown.
    pub active_grants_after: usize,
    /// Ring-3 memory bytes leaked during teardown.
    pub leaked_bytes: usize,
    /// Whether hardware IOMMU quarantine is active.
    pub iommu_quarantined: bool,
    /// PCIe FLR count attempted during teardown.
    pub flr_attempted: usize,
    /// Whether PCIe FLR succeeded.
    pub flr_ok: bool,
    /// Current global Ring-3 allocated byte count.
    pub allocated_bytes: usize,
}

/// Appends a `service_stop` acknowledgement JSON response (with trailing `\n`) into `out`.
pub fn write_driver_service_stop_ok_json(view: &DriverServiceStopView<'_>, out: &mut String) {
    out.push_str("{\"ok\":true,\"name\":");
    write_loose_json_str(out, view.name);
    let _ = writeln!(
        out,
        ",\"was_running\":{},\"cancelled_queued\":{},\"instance_id\":{},\"state\":\"{}\",\"exit_code\":{},\"total_revoked\":{},\"active_grants_after\":{},\"leaked_bytes\":{},\"iommu_quarantined\":{},\"flr_attempted\":{},\"flr_ok\":{},\"allocated_bytes\":{}}}",
        view.was_running,
        view.cancelled_queued,
        view.instance_id,
        view.state,
        view.exit_code,
        view.total_revoked,
        view.active_grants_after,
        view.leaked_bytes,
        view.iommu_quarantined,
        view.flr_attempted,
        view.flr_ok,
        view.allocated_bytes,
    );
}

// ============================================================================
// Container Mount Policy Zero-Alloc Streaming JSON Helpers
// ============================================================================

/// Borrowed visible mount or active portal entry used for zero-allocation sorting and JSON output.
#[derive(Clone, Copy, Debug)]
pub struct VisibleMountRef<'a> {
    /// Guest mount or portal path.
    pub guest_path: &'a str,
    /// Host volume identifier.
    pub volume: &'a str,
    /// Host subpath or canonical portal target path.
    pub host_subpath: &'a str,
    /// Effective read-only or read-write access level.
    pub access: MountAccess,
    /// Bind mount vs dynamic portal identity.
    pub kind: VisibleMountKind,
    /// Optional single-file or directory-tree portal scope.
    pub scope: Option<PortalScope>,
    /// Whether symlink traversal within root is allowed.
    pub follow_symlinks_within_root: bool,
}

fn stable_sort_visible_mounts(entries: &mut [VisibleMountRef<'_>]) {
    if entries.len() <= 64 {
        // Stable, zero-allocation insertion sort for typical per-container mount counts.
        for i in 1..entries.len() {
            let item = entries[i];
            let mut j = i;
            while j > 0 && entries[j - 1].guest_path > item.guest_path {
                entries[j] = entries[j - 1];
                j -= 1;
            }
            entries[j] = item;
        }
    } else {
        entries.sort_by(|a, b| a.guest_path.cmp(b.guest_path));
    }
}

/// Streams one container's visibility JSON object directly into `out` without cloning specs or paths.
pub fn write_container_visibility_json<'a>(
    spec: &'a ContainerIsolationSpec,
    portals: impl IntoIterator<Item = &'a PortalGrant>,
    now_ms: u64,
    scratch: &mut Vec<VisibleMountRef<'a>>,
    out: &mut String,
) {
    scratch.clear();
    let mut hidden_count = 0usize;
    for rule in &spec.mounts {
        if rule.access == MountAccess::Hidden {
            hidden_count += 1;
            continue;
        }
        scratch.push(VisibleMountRef {
            guest_path: &rule.guest_mount_path,
            volume: rule.volume.as_str(),
            host_subpath: &rule.host_subpath,
            access: rule.access,
            kind: VisibleMountKind::BindMount,
            scope: None,
            follow_symlinks_within_root: rule.follow_symlinks_within_root,
        });
    }
    for grant in portals {
        if grant.container_id != spec.container_id
            || grant.revoked
            || !grant.lifetime.is_active(grant.created_ms, now_ms)
        {
            continue;
        }
        scratch.push(VisibleMountRef {
            guest_path: &grant.guest_portal_path,
            volume: grant.volume.as_str(),
            host_subpath: &grant.canonical_host_path,
            access: grant.access,
            kind: VisibleMountKind::Portal(grant.grant_id),
            scope: Some(grant.scope),
            follow_symlinks_within_root: grant.scope == PortalScope::DirectoryTree,
        });
    }
    stable_sort_visible_mounts(scratch);

    out.push_str("{\"container\":");
    write_loose_json_str(out, spec.container_id.as_str());
    out.push_str(",\"shared_group\":");
    write_loose_json_opt_str(out, spec.shared_group.as_deref());
    let _ = write!(
        out,
        ",\"allow_network\":{},\"allow_gpu\":{},\"allow_audio\":{},\"allow_usb\":{},\"persist_home\":{},\"hidden_rule_count\":{},\"visible_mounts\":[",
        spec.allow_network,
        spec.allow_gpu,
        spec.allow_audio,
        spec.allow_usb,
        spec.persist_home,
        hidden_count,
    );
    for (idx, m) in scratch.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"guest_path\":");
        write_loose_json_str(out, m.guest_path);
        out.push_str(",\"volume\":");
        write_loose_json_str(out, m.volume);
        out.push_str(",\"host_subpath\":");
        write_loose_json_str(out, m.host_subpath);
        let kind = match m.kind {
            VisibleMountKind::BindMount => "bind",
            VisibleMountKind::Portal(_) => "portal",
        };
        let _ = write!(
            out,
            ",\"access\":\"{}\",\"kind\":\"{}\",\"portal_id\":",
            m.access.as_str(),
            kind,
        );
        match m.kind {
            VisibleMountKind::BindMount => out.push_str("null"),
            VisibleMountKind::Portal(id) => {
                let _ = write!(out, "{}", id.as_u64());
            }
        }
        out.push_str(",\"scope\":");
        match m.scope {
            Some(s) => {
                out.push('"');
                out.push_str(s.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"follow_symlinks\":{}}}",
            m.follow_symlinks_within_root
        );
    }
    out.push_str("]}");
}

/// Streams `GET /containers/mounts?container=<id>` JSON (with trailing `\n`) into `out`.
pub fn write_mount_status_single_json<'a>(
    broker: &'a ContainerMountBroker,
    container_id: &ContainerId,
    now_ms: u64,
    scratch: &mut Vec<VisibleMountRef<'a>>,
    out: &mut String,
) -> Result<(), MountPolicyError> {
    let spec = broker
        .container_spec(container_id)
        .ok_or(MountPolicyError::UnknownContainer)?;
    let _ = write!(
        out,
        "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"container\":",
        broker.next_portal_id(),
        broker.audit_log().len(),
    );
    write_container_visibility_json(spec, broker.portals(), now_ms, scratch, out);
    out.push_str("}\n");
    Ok(())
}

/// Streams `GET /containers/mounts` JSON for all containers (with trailing `\n`) into `out`.
pub fn write_mount_status_all_json<'a>(
    broker: &'a ContainerMountBroker,
    now_ms: u64,
    scratch: &mut Vec<VisibleMountRef<'a>>,
    out: &mut String,
) {
    let _ = write!(
        out,
        "{{\"ok\":true,\"default_deny\":true,\"next_portal_id\":{},\"audit_entries\":{},\"containers\":[",
        broker.next_portal_id(),
        broker.audit_log().len(),
    );
    for (idx, spec) in broker.containers().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_container_visibility_json(spec, broker.portals(), now_ms, scratch, out);
    }
    out.push_str("]}\n");
}

/// Appends a container mount policy error JSON payload (with trailing `\n`) into `out`.
pub fn write_mount_error_json(msg: &str, out: &mut String) {
    out.push_str("{\"ok\":false,\"error\":");
    write_loose_json_str(out, msg);
    out.push_str("}\n");
}

/// Appends an allowed `POST /containers/mounts/check` JSON response (with trailing `\n`) into `out`.
pub fn write_mount_check_allowed_json(target: &AuthorizedHostTarget, out: &mut String) {
    out.push_str("{\"ok\":true,\"allowed\":true,\"container\":");
    write_loose_json_str(out, target.container_id.as_str());
    out.push_str(",\"volume\":");
    write_loose_json_str(out, target.volume.as_str());
    out.push_str(",\"host_path\":");
    write_loose_json_str(out, &target.host_path);
    out.push_str(",\"guest_path\":");
    write_loose_json_str(out, &target.guest_path);
    let _ = write!(
        out,
        ",\"access\":\"{}\",\"portal_id\":",
        target.effective_access.as_str(),
    );
    match target.via_portal_id {
        Some(id) => {
            let _ = write!(out, "{}", id.as_u64());
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Appends a denied `POST /containers/mounts/check` JSON response (with trailing `\n`) into `out`.
pub fn write_mount_check_denied_json(err: &MountPolicyError, out: &mut String) {
    out.push_str("{\"ok\":false,\"allowed\":false,\"error\":\"");
    // MountPolicyError Display strings are pure static/ASCII text without quotes or backslashes,
    // streamed cleanly through a zero-alloc loose-escape fmt adapter.
    let _ = write!(LooseJsonFmtWriter(out), "{err}");
    out.push_str("\"}\n");
}

/// Appends a container spec registration acknowledgement JSON response (with trailing `\n`).
pub fn write_mount_grant_spec_ok_json(container: &str, registered_mounts: usize, out: &mut String) {
    out.push_str("{\"ok\":true,\"container\":");
    write_loose_json_str(out, container);
    let _ = writeln!(out, ",\"registered_mounts\":{}}}", registered_mounts);
}

/// Appends a portal grant acknowledgement JSON response (with trailing `\n`) into `out`.
pub fn write_mount_grant_portal_ok_json(grant: &PortalGrant, out: &mut String) {
    out.push_str("{\"ok\":true,\"container\":");
    write_loose_json_str(out, grant.container_id.as_str());
    let _ = write!(out, ",\"grant_id\":{},\"volume\":", grant.grant_id.as_u64());
    write_loose_json_str(out, grant.volume.as_str());
    out.push_str(",\"canonical_host_path\":");
    write_loose_json_str(out, &grant.canonical_host_path);
    out.push_str(",\"guest_portal_path\":");
    write_loose_json_str(out, &grant.guest_portal_path);
    let _ = writeln!(
        out,
        ",\"scope\":\"{}\",\"access\":\"{}\",\"created_ms\":{}}}",
        grant.scope.as_str(),
        grant.access.as_str(),
        grant.created_ms,
    );
}

/// Appends a container-exit portal revocation JSON response (with trailing `\n`) into `out`.
pub fn write_mount_revoke_exit_ok_json(container: &str, revoked_count: usize, out: &mut String) {
    out.push_str("{\"ok\":true,\"container\":");
    write_loose_json_str(out, container);
    let _ = writeln!(out, ",\"revoked_count\":{}}}", revoked_count);
}

struct LooseJsonFmtWriter<'a>(&'a mut String);

impl core::fmt::Write for LooseJsonFmtWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        push_json_escape_loose(self.0, s);
        Ok(())
    }
}

// ============================================================================
// Toolchain Bootstrap Streaming RFC 8259 JSON Helpers (Alphabetical Key Order)
// ============================================================================

/// Appends a `toolchain_bootstrap` error JSON payload (with trailing `\n`) into `out`.
pub fn write_bootstrap_error_json(error_code: &str, message: &str, out: &mut String) {
    out.push_str("{\"error\":");
    write_json_str(out, message);
    out.push_str(",\"error_code\":");
    write_json_str(out, error_code);
    out.push_str(",\"ok\":false}\n");
}

/// Appends a serialized [`ToolchainRecord`] JSON object in alphabetical key order into `out`.
pub fn write_toolchain_record_json(rec: &ToolchainRecord, out: &mut String) {
    out.push_str("{\"built_artifact_sha256\":");
    write_hex32_quoted(out, &rec.built_artifact_sha256);
    out.push_str(",\"built_kernel_sha256\":");
    write_opt_hex32_json(out, rec.built_kernel_sha256.as_ref());
    out.push_str(",\"compiler_sha256\":");
    write_hex32_quoted(out, &rec.compiler_sha256);
    out.push_str(",\"deterministic_flags\":");
    write_json_str(out, &rec.deterministic_flags);
    out.push_str(",\"differential_corpus_sha256\":");
    write_opt_hex32_json(out, rec.differential_corpus_sha256.as_ref());
    let _ = write!(out, ",\"generation\":{},\"linker_sha256\":", rec.generation);
    write_hex32_quoted(out, &rec.linker_sha256);
    out.push_str(",\"provenance_hash\":");
    write_hex32_quoted(out, &rec.provenance_hash);
    out.push_str(",\"source_closure_sha256\":");
    write_hex32_quoted(out, &rec.source_closure_sha256);
    out.push_str(",\"sysroot_manifest_sha256\":");
    write_hex32_quoted(out, &rec.sysroot_manifest_sha256);
    out.push_str(",\"target_triple\":");
    write_json_str(out, &rec.target_triple);
    let _ = write!(
        out,
        ",\"verified_differential\":{},\"verified_equivalence\":{}}}",
        rec.verified_differential, rec.verified_equivalence,
    );
}

fn write_opt_record_json(rec: Option<&ToolchainRecord>, out: &mut String) {
    match rec {
        Some(r) => write_toolchain_record_json(r, out),
        None => out.push_str("null"),
    }
}

/// Appends a serialized [`BootstrapReceipt`] JSON object in alphabetical key order into `out`.
pub fn write_bootstrap_receipt_json(rcpt: &BootstrapReceipt, out: &mut String) {
    out.push_str("{\"action\":");
    write_json_str(out, rcpt.action.as_str());
    out.push_str(",\"compiler_sha256\":");
    write_opt_hex32_json(out, rcpt.compiler_sha256.as_ref());
    out.push_str(",\"detail\":");
    write_json_str(out, &rcpt.detail);
    out.push_str(",\"entry_hash\":");
    write_hex32_quoted(out, &rcpt.entry_hash);
    let _ = write!(out, ",\"id\":{},\"ok\":{},\"prev_hash\":", rcpt.id, rcpt.ok);
    write_hex32_quoted(out, &rcpt.prev_hash);
    out.push_str(",\"provenance_hash\":");
    write_opt_hex32_json(out, rcpt.provenance_hash.as_ref());
    out.push_str(",\"resulting_slot\":");
    write_json_str(out, rcpt.resulting_slot.as_str());
    let _ = write!(out, ",\"timestamp_ns\":{}}}", rcpt.timestamp_ns);
}

/// Appends `GET /build/bootstrap/status` JSON (with trailing `\n`) directly into `out`.
pub fn write_bootstrap_status_json(
    store: &ToolchainBootstrapStore,
    active_bank: Option<usize>,
    store_error: Option<&str>,
    out: &mut String,
) {
    out.push_str("{\"active\":");
    write_opt_record_json(store.active_record(), out);
    out.push_str(",\"active_bank\":");
    match active_bank {
        Some(b) => {
            let _ = write!(out, "{b}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"active_slot\":");
    write_json_str(out, store.active_slot().as_str());
    out.push_str(",\"banks\":[");
    for (idx, bank_path) in BOOTSTRAP_STORE_BANKS.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(out, bank_path);
    }
    out.push_str("],\"candidate\":");
    write_opt_record_json(store.candidate(), out);
    let _ = write!(
        out,
        ",\"ledger_generation\":{},\"ok\":true,\"previous_stable\":",
        store.ledger_generation(),
    );
    write_opt_record_json(store.previous_stable(), out);
    let receipts = store.receipts();
    let _ = write!(out, ",\"receipt_count\":{},\"receipts\":[", receipts.len());
    for (idx, rcpt) in receipts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_bootstrap_receipt_json(rcpt, out);
    }
    out.push_str("],\"recovery\":");
    write_opt_record_json(store.recovery(), out);
    out.push_str(",\"stable\":");
    write_opt_record_json(store.stable(), out);
    let _ = write!(
        out,
        ",\"store_available\":{},\"store_error\":",
        store_error.is_none(),
    );
    match store_error {
        Some(err) => write_json_str(out, err),
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"toolchain_generation\":{}}}",
        store.toolchain_generation(),
    );
}

/// Appends the `initialize_recovery` response JSON (with trailing `\n`) into `out`.
pub fn write_bootstrap_init_recovery_json(
    store: &ToolchainBootstrapStore,
    receipt_id: u64,
    bank: usize,
    ledger_gen: u64,
    out: &mut String,
) {
    out.push_str("{\"action\":\"initialize_recovery\",\"active_slot\":");
    write_json_str(out, store.active_slot().as_str());
    let _ = write!(
        out,
        ",\"bank\":{},\"ledger_generation\":{},\"ok\":true,\"receipt_id\":{},\"recovery\":",
        bank, ledger_gen, receipt_id,
    );
    write_opt_record_json(store.recovery(), out);
    out.push_str("}\n");
}

/// Appends the `POST /build/bootstrap/verify` response JSON (with trailing `\n`) into `out`.
pub fn write_bootstrap_verify_json(
    store: &ToolchainBootstrapStore,
    verdict: &EquivalenceVerdict,
    receipt_id: u64,
    bank: usize,
    ledger_gen: u64,
    out: &mut String,
) {
    out.push_str("{\"active_slot\":");
    write_json_str(out, store.active_slot().as_str());
    let _ = write!(out, ",\"bank\":{},\"built_artifact_sha256\":", bank);
    write_hex32_quoted(out, &verdict.built_artifact_sha256);
    out.push_str(",\"built_kernel_sha256\":");
    write_opt_hex32_json(out, verdict.built_kernel_sha256.as_ref());
    out.push_str(",\"candidate\":");
    write_opt_record_json(store.candidate(), out);
    out.push_str(",\"candidate_provenance_hash\":");
    write_hex32_quoted(out, &verdict.candidate_provenance_hash);
    out.push_str(",\"compiler_sha256\":");
    write_hex32_quoted(out, &verdict.compiler_sha256);
    let _ = write!(
        out,
        ",\"differential_case_count\":{},\"differential_corpus_sha256\":",
        verdict.differential_case_count,
    );
    write_hex32_quoted(out, &verdict.differential_corpus_sha256);
    let _ = write!(
        out,
        ",\"ledger_generation\":{},\"ok\":true,\"receipt_id\":{},\"stage_a_hash\":",
        ledger_gen, receipt_id,
    );
    write_hex32_quoted(out, &verdict.stage_a_hash);
    out.push_str(",\"stage_b_hash\":");
    write_hex32_quoted(out, &verdict.stage_b_hash);
    out.push_str(",\"stage_c_hash\":");
    write_hex32_quoted(out, &verdict.stage_c_hash);
    out.push_str(",\"verified_differential\":true,\"verified_equivalence\":true}\n");
}

/// Appends the `POST /build/bootstrap/promote` response JSON (with trailing `\n`) into `out`.
pub fn write_bootstrap_promote_json(
    store: &ToolchainBootstrapStore,
    promoted: &ToolchainRecord,
    receipt_id: u64,
    bank: usize,
    ledger_gen: u64,
    out: &mut String,
) {
    out.push_str("{\"active_slot\":");
    write_json_str(out, store.active_slot().as_str());
    let _ = write!(
        out,
        ",\"bank\":{},\"ledger_generation\":{},\"ok\":true,\"previous_stable\":",
        bank, ledger_gen,
    );
    write_opt_record_json(store.previous_stable(), out);
    out.push_str(",\"promoted\":");
    write_toolchain_record_json(promoted, out);
    let _ = writeln!(
        out,
        ",\"receipt_id\":{},\"toolchain_generation\":{}}}",
        receipt_id,
        store.toolchain_generation(),
    );
}

/// Appends the `POST /build/bootstrap/rollback` response JSON (with trailing `\n`) into `out`.
pub fn write_bootstrap_rollback_json(
    store: &ToolchainBootstrapStore,
    new_slot: ToolchainSlot,
    receipt_id: u64,
    bank: usize,
    ledger_gen: u64,
    out: &mut String,
) {
    out.push_str("{\"active\":");
    write_opt_record_json(store.active_record(), out);
    out.push_str(",\"active_slot\":");
    write_json_str(out, new_slot.as_str());
    let _ = write!(out, ",\"bank\":{},\"candidate\":", bank);
    write_opt_record_json(store.candidate(), out);
    let _ = write!(
        out,
        ",\"ledger_generation\":{},\"ok\":true,\"receipt_id\":{},\"stable\":",
        ledger_gen, receipt_id,
    );
    write_opt_record_json(store.stable(), out);
    out.push_str("}\n");
}

// ============================================================================
// Tasks & Interactive App Streaming Helpers
// ============================================================================

/// Streams the 6 telemetry sensor source lines (`cpu=...`) directly into `out`.
pub fn write_task_sources_into(readings: [(Sensor, Option<u32>); 6], out: &mut String) {
    for (idx, (sensor, value)) in readings.into_iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(sensor.key());
        out.push('=');
        match value {
            Some(v) => {
                let _ = write!(out, "{} {}", v, sensor.unit());
            }
            None => out.push_str("unavailable"),
        }
    }
}

/// Streams newline-separated task reports (or `"no tasks"`) directly into `out`.
pub fn write_task_list_into(tasks: &[Task], out: &mut String) {
    if tasks.is_empty() {
        out.push_str("no tasks");
        return;
    }
    for (idx, task) in tasks.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        task.write_report_into(out);
    }
}

/// Streams newline-separated published task actions (or `"no published task actions"`) into `out`.
pub fn write_task_actions_into(actions: &[PublishedAction], out: &mut String) {
    if actions.is_empty() {
        out.push_str("no published task actions");
        return;
    }
    for (idx, action) in actions.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let _ = write!(
            out,
            "action_id={} key={} task={} source='",
            action.id.0, action.key, action.task_name,
        );
        action.program.write_source_into(out);
        let _ = write!(out, "' share_sampler={}", action.share_sampler);
    }
}

/// Streams the monitor window headline (`Raw ... Peak ...` or `Sensor unavailable`) into `out`.
pub fn write_task_window_numbers_into(
    latest: Option<u32>,
    peak: Option<u32>,
    unit: &str,
    out: &mut String,
) {
    let Some(v) = latest else {
        out.push_str("Sensor unavailable");
        return;
    };
    let _ = write!(out, "Raw {} {}     Peak ", v, unit);
    match peak {
        Some(p) => {
            let _ = write!(out, "{} {}", p, unit);
        }
        None => out.push('—'),
    }
}

/// Returns `Some(prefix)` of the first 15 UTF-8 characters when `name` exceeds 16 characters,
/// or `None` when `name` fits without truncation, in a single pass.
pub fn truncate_task_label_prefix(name: &str) -> Option<&str> {
    let mut indices = name.char_indices();
    let (cut, _) = indices.nth(15)?;
    // If a 17th character exists (next char after index 15 is index 16, i.e. 17th char -> count > 16),
    // wait: 0..15 is 15 chars, nth(15) is the 16th char, next() is the 17th char (count > 16).
    indices.next()?;
    Some(&name[..cut])
}

/// Borrowed view of an interactive button app for streaming JSON report formatting.
#[derive(Clone, Copy)]
pub struct InteractiveAppReportView<'a> {
    /// Application name.
    pub name: &'a str,
    /// Persistent instance identifier.
    pub instance: u64,
    /// Active build identifier.
    pub build_id: u64,
    /// Surface identifier (or `0` when detached).
    pub surface: u64,
    /// Whether an unsaved draft edit exists.
    pub draft: bool,
    /// Live runtime session state.
    pub session: &'a Session,
    /// Current monotonic timestamp in milliseconds.
    pub now_ms: u64,
    /// Package metadata string.
    pub metadata: &'a str,
    /// Package source text.
    pub source: &'a str,
    /// Whether the most recent action faulted.
    pub fault: bool,
    /// Whether the app is pinned to EFI storage.
    pub saved: bool,
    /// Previous build identifier available for undo (or `0` when none).
    pub undo_build_id: u64,
}

/// Appends one interactive app JSON report object directly into `out` with zero intermediate strings.
pub fn write_interactive_app_report_into(view: &InteractiveAppReportView<'_>, out: &mut String) {
    out.push_str("{\"name\":");
    write_loose_json_str(out, view.name);
    let _ = write!(
        out,
        ",\"instance\":{},\"build_id\":{},\"surface\":{},\"draft\":{},",
        view.instance, view.build_id, view.surface, view.draft,
    );
    view.session.write_fields_into(
        view.now_ms,
        view.metadata,
        |s, dst| push_json_escape_loose(dst, s),
        out,
    );
    out.push_str(",\"source\":");
    write_loose_json_str(out, view.source);
    let _ = write!(
        out,
        ",\"fault\":{},\"saved\":{},\"undo_build_id\":{}}}",
        view.fault, view.saved, view.undo_build_id,
    );
}

// ============================================================================
// Ring-0 Zero-Alloc x86-64 Mini-Assembler & GPU Report Helpers
// ============================================================================

/// Parses a 32-bit or 64-bit x86-64 GPR name (`rax..r15`, `eax..r15d`) without allocating.
/// Returns `(register_number_0_to_15, is_64bit)`.
pub fn parse_x86_reg64(s: &str) -> Option<(u8, bool)> {
    let bytes = s.trim().as_bytes();
    if bytes.len() < 2 || bytes.len() > 4 {
        return None;
    }
    let mut lower = [0u8; 4];
    for (dst, &src) in lower.iter_mut().zip(bytes.iter()) {
        *dst = src.to_ascii_lowercase();
    }
    match &lower[..bytes.len()] {
        b"rax" => Some((0, true)),
        b"rcx" => Some((1, true)),
        b"rdx" => Some((2, true)),
        b"rbx" => Some((3, true)),
        b"rsp" => Some((4, true)),
        b"rbp" => Some((5, true)),
        b"rsi" => Some((6, true)),
        b"rdi" => Some((7, true)),
        b"r8" => Some((8, true)),
        b"r9" => Some((9, true)),
        b"r10" => Some((10, true)),
        b"r11" => Some((11, true)),
        b"r12" => Some((12, true)),
        b"r13" => Some((13, true)),
        b"r14" => Some((14, true)),
        b"r15" => Some((15, true)),
        b"eax" => Some((0, false)),
        b"ecx" => Some((1, false)),
        b"edx" => Some((2, false)),
        b"ebx" => Some((3, false)),
        b"esp" => Some((4, false)),
        b"ebp" => Some((5, false)),
        b"esi" => Some((6, false)),
        b"edi" => Some((7, false)),
        b"r8d" => Some((8, false)),
        b"r9d" => Some((9, false)),
        b"r10d" => Some((10, false)),
        b"r11d" => Some((11, false)),
        b"r12d" => Some((12, false)),
        b"r13d" => Some((13, false)),
        b"r14d" => Some((14, false)),
        b"r15d" => Some((15, false)),
        _ => None,
    }
}

fn parse_unsigned_digits_skip_underscores(raw: &str, radix: u32) -> Option<u64> {
    let mut bytes = raw.as_bytes();
    let mut skip_plus = true;
    let mut seen_digit = false;
    let mut acc: u64 = 0;
    while let Some((&b, rest)) = bytes.split_first() {
        bytes = rest;
        if b == b'_' {
            continue;
        }
        if skip_plus && b == b'+' {
            skip_plus = false;
            continue;
        }
        skip_plus = false;
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return None,
        };
        if digit >= radix {
            return None;
        }
        acc = acc.checked_mul(radix as u64)?.checked_add(digit as u64)?;
        seen_digit = true;
    }
    seen_digit.then_some(acc)
}

/// Parses a decimal, `0x` hex, or `0b` binary immediate (with optional `-` sign and `_` separators)
/// without heap allocation.
pub fn parse_x86_imm_u64(s: &str) -> Option<u64> {
    let mut t = s.trim();
    let mut neg = false;
    while let Some(rest) = t.strip_prefix('-') {
        neg = !neg;
        t = rest.trim();
    }
    let val = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        parse_unsigned_digits_skip_underscores(h, 16)?
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        parse_unsigned_digits_skip_underscores(b, 2)?
    } else {
        parse_unsigned_digits_skip_underscores(t, 10)?
    };
    Some(if neg { val.wrapping_neg() } else { val })
}

fn parse_x86_mem_reg(s: &str) -> Option<u8> {
    let t = s.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?.trim();
    let (r, is64) = parse_x86_reg64(inner)?;
    is64.then_some(r)
}

fn emit_rex(out: &mut Vec<u8>, w: bool, r: u8, b: u8) {
    let byte = 0x40
        | if w { 0x08 } else { 0 }
        | if r >= 8 { 0x04 } else { 0 }
        | if b >= 8 { 0x01 } else { 0 };
    if byte != 0x40 {
        out.push(byte);
    }
}

fn emit_modrm_mem(out: &mut Vec<u8>, reg: u8, base: u8) {
    let r = reg & 7;
    let b = base & 7;
    if b == 5 {
        out.push(0x40 | (r << 3) | b);
        out.push(0);
    } else if b == 4 {
        out.push((r << 3) | 4);
        out.push(0x24);
    } else {
        out.push((r << 3) | b);
    }
}

/// Attempts to parse a pure hex / JSON byte array snippet into `out`, returning `true` on match.
pub fn try_parse_pure_hex_into(src: &str, out: &mut Vec<u8>) -> bool {
    out.clear();
    let trimmed = src.trim();
    let body = trimmed
        .strip_prefix("hex:")
        .or_else(|| trimmed.strip_prefix("HEX:"))
        .unwrap_or(trimmed)
        .trim();
    let is_bracketed = body.starts_with('[') && body.ends_with(']');
    let inner = if is_bracketed {
        &body[1..body.len() - 1]
    } else {
        body
    };
    for tok in inner.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        let t = tok.trim_matches(|c| c == '"' || c == '\'');
        if t.is_empty() {
            continue;
        }
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            if hex.is_empty() || hex.len() > 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                out.clear();
                return false;
            }
            let Ok(v) = u8::from_str_radix(hex, 16) else {
                out.clear();
                return false;
            };
            out.push(v);
        } else if is_bracketed && t.bytes().all(|b| b.is_ascii_digit()) {
            let Ok(v) = t.parse::<u16>() else {
                out.clear();
                return false;
            };
            if v > 255 {
                out.clear();
                return false;
            }
            out.push(v as u8);
        } else if t.len() == 2 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
            let Ok(v) = u8::from_str_radix(t, 16) else {
                out.clear();
                return false;
            };
            out.push(v);
        } else {
            out.clear();
            return false;
        }
    }
    !out.is_empty()
}

/// Reusable, lifetime-free scratch tables for [`assemble_x86_64_into`].
#[derive(Clone, Debug, Default)]
pub struct X86AsmScratch {
    labels: Vec<(usize, usize, usize)>,
    fixups: Vec<(usize, usize, usize)>,
}

impl X86AsmScratch {
    /// Creates empty scratch tables without allocating until labels or jumps are encountered.
    pub const fn new() -> Self {
        Self {
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    /// Creates scratch tables pre-reserved for `capacity` labels and jump fixups.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            labels: Vec::with_capacity(capacity),
            fixups: Vec::with_capacity(capacity),
        }
    }
}

fn trim_byte_range(source: &str, mut start: usize, mut end: usize) -> (usize, usize) {
    let bytes = source.as_bytes();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    (start, end)
}

fn split_up_to_two_arg_ranges(
    source: &str,
    start: usize,
    end: usize,
) -> ([(usize, usize); 2], usize) {
    let (s, e) = trim_byte_range(source, start, end);
    if s == e {
        return ([(0, 0), (0, 0)], 0);
    }
    let slice = &source[s..e];
    let Some(c1) = slice.find(',') else {
        return ([(s, e), (0, 0)], 1);
    };
    let a0 = trim_byte_range(source, s, s + c1);
    let rest_start = s + c1 + 1;
    let rest = &source[rest_start..e];
    let a1 = trim_byte_range(source, rest_start, e);
    if rest.contains(',') {
        ([a0, a1], 3)
    } else {
        ([a0, a1], 2)
    }
}

/// Assembles a Ring-0 x86-64 mini-assembly or hex-byte program directly into caller-owned
/// scratch buffers (`out`, `scratch`) with zero steady-state heap allocations.
pub fn assemble_x86_64_into(
    source: &str,
    out: &mut Vec<u8>,
    scratch: &mut X86AsmScratch,
) -> Result<(), String> {
    out.clear();
    scratch.labels.clear();
    scratch.fixups.clear();

    if try_parse_pure_hex_into(source, out) {
        if out.last().copied() != Some(0xC3) {
            out.push(0xC3);
        }
        return Ok(());
    }

    let bytes = source.as_bytes();
    let mut line_start = 0usize;
    let mut line_no = 0usize;
    while line_start < bytes.len() {
        let nl_rel = bytes[line_start..].iter().position(|&b| b == b'\n');
        let line_end_raw = nl_rel.map_or(bytes.len(), |r| line_start + r);
        let next_line_start = nl_rel.map_or(bytes.len(), |r| line_start + r + 1);
        let line_end = if line_end_raw > line_start && bytes[line_end_raw - 1] == b'\r' {
            line_end_raw - 1
        } else {
            line_end_raw
        };

        let raw_line = &source[line_start..line_end];
        let mut code_end = line_end;
        if let Some(rel) = raw_line.find("//") {
            code_end = code_end.min(line_start + rel);
        }
        if let Some(rel) = source[line_start..code_end].find('#') {
            code_end = line_start + rel;
        }

        let mut stmt_start = line_start;
        while stmt_start <= code_end {
            let semi_rel = source[stmt_start..code_end].find(';');
            let stmt_end = semi_rel.map_or(code_end, |r| stmt_start + r);
            let next_stmt = semi_rel.map_or(code_end + 1, |r| stmt_start + r + 1);

            let (mut s, mut e) = trim_byte_range(source, stmt_start, stmt_end);
            stmt_start = next_stmt;
            if s == e {
                continue;
            }
            if let Some(colon_rel) = source[s..e].find(':') {
                let (ls, le) = trim_byte_range(source, s, s + colon_rel);
                scratch.labels.push((ls, le, out.len()));
                let (rs, re) = trim_byte_range(source, s + colon_rel + 1, e);
                s = rs;
                e = re;
            }
            if s == e {
                continue;
            }

            let line = &source[s..e];
            let (op_raw, args_start, args_end) = match line.find(|c: char| c.is_ascii_whitespace())
            {
                Some(i) => {
                    let (as_, ae) = trim_byte_range(source, s + i, e);
                    (&line[..i], as_, ae)
                }
                None => (line, e, e),
            };
            let op_bytes = op_raw.as_bytes();
            if op_bytes.len() > 16 {
                return Err(format!(
                    "line {}: unsupported instruction '{}'",
                    line_no + 1,
                    line
                ));
            }
            let mut op_buf = [0u8; 16];
            for (dst, &src_b) in op_buf.iter_mut().zip(op_bytes.iter()) {
                *dst = src_b.to_ascii_lowercase();
            }
            let op = &op_buf[..op_bytes.len()];

            if op == b"db" {
                let args_raw = &source[args_start..args_end];
                if !args_raw.is_empty() {
                    for raw_arg in args_raw.split(',') {
                        let a = raw_arg.trim();
                        let v = parse_x86_imm_u64(a)
                            .ok_or_else(|| format!("line {}: bad db byte '{}'", line_no + 1, a))?;
                        out.push(v as u8);
                    }
                }
                continue;
            }

            let (arg_ranges, argc) = split_up_to_two_arg_ranges(source, args_start, args_end);
            let arg0 = &source[arg_ranges[0].0..arg_ranges[0].1];
            let arg1 = &source[arg_ranges[1].0..arg_ranges[1].1];

            match op {
                b"nop" => out.push(0x90),
                b"ret" | b"retn" => out.push(0xC3),
                b"ud2" => out.extend_from_slice(&[0x0F, 0x0B]),
                b"cli" => out.push(0xFA),
                b"sti" => out.push(0xFB),
                b"hlt" => out.push(0xF4),
                b"cqo" => out.extend_from_slice(&[0x48, 0x99]),
                b"cdq" => out.push(0x99),
                b"rdtsc" => out.extend_from_slice(&[0x0F, 0x31]),
                b"rdtscp" => out.extend_from_slice(&[0x0F, 0x01, 0xF9]),
                b"rdmsr" => out.extend_from_slice(&[0x0F, 0x32]),
                b"wrmsr" => out.extend_from_slice(&[0x0F, 0x30]),
                b"cpuid" => out.extend_from_slice(&[0x0F, 0xA2]),
                b"endbr64" => out.extend_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA]),
                b"mfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF0]),
                b"lfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
                b"sfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF8]),
                b"pause" => out.extend_from_slice(&[0xF3, 0x90]),
                b"int" if argc == 1 => {
                    let v = parse_x86_imm_u64(arg0).ok_or_else(|| {
                        format!("line {}: bad int vector '{}'", line_no + 1, arg0)
                    })?;
                    out.push(0xCD);
                    out.push(v as u8);
                }
                b"div" | b"idiv" if argc == 1 => {
                    let op_name = if op == b"div" { "div" } else { "idiv" };
                    let (r, w) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad {} reg", line_no + 1, op_name))?;
                    let ext = if op == b"div" { 6u8 } else { 7u8 };
                    emit_rex(out, w, 0, r);
                    out.push(0xF7);
                    out.push(0xC0 | (ext << 3) | (r & 7));
                }
                b"push" if argc == 1 => {
                    let (r, _) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad push reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x50 + (r & 7));
                }
                b"pop" if argc == 1 => {
                    let (r, _) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad pop reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x58 + (r & 7));
                }
                b"inc" | b"dec" | b"neg" | b"not" if argc == 1 => {
                    let (r, w) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad reg", line_no + 1))?;
                    emit_rex(out, w, 0, r);
                    match op {
                        b"inc" => {
                            out.push(0xFF);
                            out.push(0xC0 | (r & 7));
                        }
                        b"dec" => {
                            out.push(0xFF);
                            out.push(0xC8 | (r & 7));
                        }
                        b"not" => {
                            out.push(0xF7);
                            out.push(0xD0 | (r & 7));
                        }
                        b"neg" => {
                            out.push(0xF7);
                            out.push(0xD8 | (r & 7));
                        }
                        _ => unreachable!(),
                    }
                }
                b"mov" if argc == 2 => {
                    if let (Some((dst, dw)), Some((src, _))) =
                        (parse_x86_reg64(arg0), parse_x86_reg64(arg1))
                    {
                        emit_rex(out, dw, src, dst);
                        out.push(0x89);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let (Some((dst, dw)), Some(imm)) =
                        (parse_x86_reg64(arg0), parse_x86_imm_u64(arg1))
                    {
                        if dw {
                            emit_rex(out, true, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&imm.to_le_bytes());
                        } else {
                            emit_rex(out, false, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&(imm as u32).to_le_bytes());
                        }
                    } else if let (Some((dst, dw)), Some(base)) =
                        (parse_x86_reg64(arg0), parse_x86_mem_reg(arg1))
                    {
                        emit_rex(out, dw, dst, base);
                        out.push(0x8B);
                        emit_modrm_mem(out, dst, base);
                    } else if let (Some(base), Some((src, sw))) =
                        (parse_x86_mem_reg(arg0), parse_x86_reg64(arg1))
                    {
                        emit_rex(out, sw, src, base);
                        out.push(0x89);
                        emit_modrm_mem(out, src, base);
                    } else {
                        return Err(format!("line {}: unsupported mov '{}'", line_no + 1, line));
                    }
                }
                b"add" | b"sub" | b"xor" | b"and" | b"or" | b"cmp" if argc == 2 => {
                    let (dst, dw) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad dst reg", line_no + 1))?;
                    if let Some((src, _)) = parse_x86_reg64(arg1) {
                        let opcode = match op {
                            b"add" => 0x01,
                            b"or" => 0x09,
                            b"and" => 0x21,
                            b"sub" => 0x29,
                            b"xor" => 0x31,
                            b"cmp" => 0x39,
                            _ => unreachable!(),
                        };
                        emit_rex(out, dw, src, dst);
                        out.push(opcode);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let Some(imm) = parse_x86_imm_u64(arg1) {
                        let ext = match op {
                            b"add" => 0u8,
                            b"or" => 1,
                            b"and" => 4,
                            b"sub" => 5,
                            b"xor" => 6,
                            b"cmp" => 7,
                            _ => unreachable!(),
                        };
                        emit_rex(out, dw, 0, dst);
                        out.push(0x81);
                        out.push(0xC0 | (ext << 3) | (dst & 7));
                        out.extend_from_slice(&(imm as i32).to_le_bytes());
                    } else {
                        return Err(format!("line {}: bad operand '{}'", line_no + 1, arg1));
                    }
                }
                b"imul" if argc == 2 => {
                    let (dst, dw) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad imul dst", line_no + 1))?;
                    let (src, _) = parse_x86_reg64(arg1)
                        .ok_or_else(|| format!("line {}: bad imul src", line_no + 1))?;
                    emit_rex(out, dw, dst, src);
                    out.extend_from_slice(&[0x0F, 0xAF]);
                    out.push(0xC0 | ((dst & 7) << 3) | (src & 7));
                }
                b"shl" | b"shr" if argc == 2 => {
                    let (dst, dw) = parse_x86_reg64(arg0)
                        .ok_or_else(|| format!("line {}: bad shift dst", line_no + 1))?;
                    let imm = parse_x86_imm_u64(arg1)
                        .ok_or_else(|| format!("line {}: bad shift imm", line_no + 1))?;
                    let ext = if op == b"shl" { 4u8 } else { 5u8 };
                    emit_rex(out, dw, 0, dst);
                    out.push(0xC1);
                    out.push(0xC0 | (ext << 3) | (dst & 7));
                    out.push(imm as u8);
                }
                b"jmp" | b"je" | b"jz" | b"jne" | b"jnz" | b"jl" | b"jle" | b"jg" | b"jge"
                    if argc == 1 =>
                {
                    match op {
                        b"jmp" => out.push(0xE9),
                        b"je" | b"jz" => out.extend_from_slice(&[0x0F, 0x84]),
                        b"jne" | b"jnz" => out.extend_from_slice(&[0x0F, 0x85]),
                        b"jl" => out.extend_from_slice(&[0x0F, 0x8C]),
                        b"jge" => out.extend_from_slice(&[0x0F, 0x8D]),
                        b"jle" => out.extend_from_slice(&[0x0F, 0x8E]),
                        b"jg" => out.extend_from_slice(&[0x0F, 0x8F]),
                        _ => unreachable!(),
                    }
                    let patch_at = out.len();
                    out.extend_from_slice(&0i32.to_le_bytes());
                    scratch
                        .fixups
                        .push((patch_at, arg_ranges[0].0, arg_ranges[0].1));
                }
                _ => {
                    return Err(format!(
                        "line {}: unsupported instruction '{}'",
                        line_no + 1,
                        line
                    ));
                }
            }
        }

        line_start = next_line_start;
        line_no += 1;
    }

    for &(patch_at, ts, te) in &scratch.fixups {
        let target = &source[ts..te];
        let Some(&(_, _, dest)) = scratch
            .labels
            .iter()
            .find(|&&(ls, le, _)| &source[ls..le] == target)
        else {
            return Err(format!("undefined label '{}'", target));
        };
        let rel = (dest as isize) - ((patch_at + 4) as isize);
        let bytes = (rel as i32).to_le_bytes();
        out[patch_at..patch_at + 4].copy_from_slice(&bytes);
    }

    if out.is_empty() {
        return Err(String::from("empty assembly program"));
    }
    if out.last().copied() != Some(0xC3) {
        out.push(0xC3);
    }
    Ok(())
}

/// Optional NVIDIA BAR0 diagnostic register snapshot for Ring-0 GPU report formatting.
#[derive(Clone, Copy, Debug)]
pub struct Ring0NvidiaRegs {
    /// `NV_PMC_BOOT_0` register reading, if readable.
    pub boot0: Option<u32>,
    /// `NV_PMC_ENABLE` register value.
    pub pmc_en: u32,
    /// `NV_THERM` register reading, if readable.
    pub therm: Option<u32>,
    /// `NV_PFB_CSTATUS` register value.
    pub pfb_cstatus: u32,
    /// `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` register value.
    pub pfb_local: u32,
    /// PMU falcon `CPUCTL` register value.
    pub pmu_ctl: u32,
    /// GSP falcon `CPUCTL` register value.
    pub gsp_ctl: u32,
    /// SEC2 falcon `CPUCTL` register value.
    pub sec2_ctl: u32,
    /// FECS falcon `CPUCTL` register value.
    pub fecs_ctl: u32,
}

/// Borrowed GPU summary entry for streaming `ring0::gpu_report()` output without per-line allocs.
#[derive(Clone, Copy, Debug)]
pub struct Ring0GpuReportEntry<'a> {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// PCI vendor ID.
    pub vendor: u16,
    /// PCI device ID.
    pub device: u16,
    /// Physical BAR0 address.
    pub bar0: u64,
    /// Physical BAR1 address.
    pub bar1: u64,
    /// Physical BAR3 address.
    pub bar3: u64,
    /// Whether BAR0 was mapped uncacheable (PAT-UC).
    pub bar0_mapped_uc: bool,
    /// Optional NVIDIA BAR0 register snapshot.
    pub nvidia: Option<Ring0NvidiaRegs>,
    /// Optional graphics container image name and discovered firmware versions.
    pub firmware: Option<(&'a str, &'a [String])>,
}

/// Streams the multi-line Ring-0 GPU hardware diagnostic report directly into `out`.
pub fn write_ring0_gpu_report_into(gpus: &[Ring0GpuReportEntry<'_>], out: &mut String) {
    if gpus.is_empty() {
        out.push_str("no PCI display/GPU devices detected");
        return;
    }
    let _ = writeln!(out, "GPUs ({}):", gpus.len());
    for g in gpus {
        let vendor_name = match g.vendor {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x1234 => "QEMU Bochs VGA",
            _ => "Unknown",
        };
        let _ = writeln!(
            out,
            "  {:02x}:{:02x}.{} {} {:04x}:{:04x} BAR0={:#x} (uc={}) BAR1={:#x} BAR3={:#x}",
            g.bus,
            g.dev,
            g.func,
            vendor_name,
            g.vendor,
            g.device,
            g.bar0,
            g.bar0_mapped_uc,
            g.bar1,
            g.bar3,
        );
        if let Some(nv) = g.nvidia {
            if let Some(b0) = nv.boot0 {
                let chip_id = (b0 >> 20) & 0x1FF;
                let rev = b0 & 0xFF;
                let chip_name = match chip_id {
                    0x162 => "TU102 (Turing)",
                    0x164 => "TU104 (Turing)",
                    0x166 => "TU106 (Turing)",
                    0x167 => "TU116 (Turing)",
                    0x168 => "TU117 (Turing)",
                    0x172 => "GA102 (Ampere)",
                    0x174 => "GA104 (Ampere)",
                    0x176 => "GA106 (Ampere)",
                    0x192 => "AD102 (Ada)",
                    _ => "NVIDIA GPU",
                };
                let _ = writeln!(
                    out,
                    "    NV_PMC_BOOT_0={:#010x} ({} chip={:#x} rev={:#x}) PMC_ENABLE={:#010x}",
                    b0, chip_name, chip_id, rev, nv.pmc_en,
                );
            }
            if let Some(th) = nv.therm {
                let lo = th & 0xFF;
                let hi = (th >> 8) & 0xFF;
                let temp_c = if (20..=115).contains(&lo) { lo } else { hi };
                let l_scale = nv.pfb_local & 0xF;
                let l_mag = (nv.pfb_local >> 4) & 0x3F;
                let vram_mib = if l_mag > 0 && l_scale <= 16 {
                    (l_mag as u64) << (l_scale as u64)
                } else {
                    (nv.pfb_cstatus >> 20) as u64
                };
                let _ = writeln!(
                    out,
                    "    NV_THERM={:#010x} ({} C) | VRAM~{} MiB (PFB_CSTATUS={:#010x} LOCAL_MEM={:#010x})",
                    th, temp_c, vram_mib, nv.pfb_cstatus, nv.pfb_local,
                );
            }
            let _ = writeln!(
                out,
                "    Falcons CPUCTL: PMU={:#010x} GSP={:#010x} SEC2={:#010x} FECS={:#010x}",
                nv.pmu_ctl, nv.gsp_ctl, nv.sec2_ctl, nv.fecs_ctl,
            );
            if let Some((image, versions)) = g.firmware {
                let _ = write!(out, "    Firmware in {image}: [");
                for (idx, ver) in versions.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(ver);
                }
                out.push_str("]\n");
            }
        }
    }
}
