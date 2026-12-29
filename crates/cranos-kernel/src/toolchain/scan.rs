use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::parse_toolchain_scan_request_fast;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::estimate_toolchain_scan_json_len;
use cranos_runtime::kernel_zim_config_hotpath::{
    ToolchainScanView, VerifiedToolchainCatalog, write_toolchain_scan_status_json,
};
use cranos_runtime::toolchain::{Id, TARGET, digest};
use std::sync::Mutex;

use crate::{build_job::Slot, cpu};

use super::cache::{clear_failed_pin, record_verified_catalog};
use super::disk::{Result, open};

async fn verify(pin: Id, expected: Option<String>) -> Result<VerifiedToolchainCatalog> {
    let res = async {
        let (mut disk, catalog) = open(pin).await?;
        if expected.is_some_and(|revision| revision != catalog.commit) {
            return Err("incompatible rustc commit");
        }
        let mut bytes = 0;
        for entry in &catalog.files {
            entry.verify(&mut disk).await?;
            bytes += entry.size;
        }
        let caps = catalog.backend_capabilities();
        let compiler_present = caps.cranelift_present || caps.llvm_present;
        let linker_present = caps.cranos_ld_present || caps.lld_present;
        record_verified_catalog(
            pin,
            &catalog.commit,
            caps,
            compiler_present && linker_present,
        );
        Ok(VerifiedToolchainCatalog {
            release: catalog.release,
            commit: catalog.commit,
            verified_bytes: bytes,
            files: catalog.files.len(),
            compiler_present,
            linker_present,
        })
    }
    .await;
    if res.is_err() {
        clear_failed_pin(pin);
    }
    res
}

struct Scan {
    last: u64,
    slot: Slot<Result<VerifiedToolchainCatalog>>,
}

static SCAN_ACTIVE: AtomicBool = AtomicBool::new(false);
static SCAN: Mutex<Scan> = Mutex::new(Scan {
    last: 0,
    slot: Slot::new(),
});

pub fn poll() {
    if !SCAN_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    scan.slot.tick(cpu::now_nanos);
    SCAN_ACTIVE.store(scan.slot.busy(), Ordering::Release);
}

pub fn terminal(args: &str) -> Result<String> {
    let mut fields = args.split_ascii_whitespace();
    let (id, state, body) = match (fields.next(), fields.next(), fields.next(), fields.next()) {
        (Some("verify"), Some(pin), commit, None) => {
            start_scan(digest(pin)?, commit.map(String::from))?
        }
        (Some(op @ ("status" | "cancel")), Some(id), None, None) => {
            scan_status(id.parse().map_err(|_| "invalid scan ID")?, op == "cancel")?
        }
        _ => return Err("toolchain verify <sha256> [commit] | toolchain status/cancel <id>"),
    };
    crate::kprintln!("[terminal] toolchain {} {}", id, state);
    Ok(body)
}

pub fn start(body: &str) -> Result<String> {
    let parsed = parse_toolchain_scan_request_fast(body)?;
    let (_, _, reply) = start_scan(parsed.pin, parsed.commit)?;
    Ok(reply)
}

fn start_scan(pin: Id, commit: Option<String>) -> Result<(u64, &'static str, String)> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let id = scan.last.checked_add(1).ok_or("scan IDs exhausted")?;
    scan.slot
        .start(|| (id, verify(pin, commit)))
        .map_err(|_| "toolchain scan busy")?;
    SCAN_ACTIVE.store(true, Ordering::Release);
    scan.last = id;
    let view = ToolchainScanView::Running;
    let mut out = String::with_capacity(36);
    write_toolchain_scan_status_json(&mut out, id, TARGET, view);
    Ok((id, view.state_str(), out))
}

pub fn status(id: u64, cancel: bool) -> Result<String> {
    let (_, _, reply) = scan_status(id, cancel)?;
    Ok(reply)
}

fn scan_status(id: u64, cancel: bool) -> Result<(u64, &'static str, String)> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    if cancel {
        scan.slot.cancel(id, || Err("cancelled"));
        SCAN_ACTIVE.store(scan.slot.busy(), Ordering::Release);
    }
    let ticket = scan.slot.lookup(id).ok_or("unknown toolchain scan")?;
    let view = match ticket.result() {
        None => ToolchainScanView::Running,
        Some(Ok(result)) => ToolchainScanView::Verified(result),
        Some(Err("cancelled")) => ToolchainScanView::Cancelled,
        Some(Err(reason)) => ToolchainScanView::Failed(reason),
    };
    let mut out = String::with_capacity(estimate_toolchain_scan_json_len(view, TARGET));
    write_toolchain_scan_status_json(&mut out, id, TARGET, view);
    Ok((id, view.state_str(), out))
}
