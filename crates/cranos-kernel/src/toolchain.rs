//! Explicit, cancellable scans of a pinned offline build volume. The desktop
//! polls one read at a time. Neither the ESP nor a Linux guest is involved.
use crate::{build_job::Slot, cpu, nvme};
use cranos_runtime::toolchain::{Catalog, Id, Source, TARGET, digest};
use cranos_runtime::worker::Workspace;
use serde_json::json;
use std::sync::Mutex;

type Result<T> = core::result::Result<T, &'static str>;

struct Disk {
    index: usize,
    bytes: usize,
}

impl Source for Disk {
    fn size(&self) -> usize {
        self.bytes
    }
    async fn read(&mut self, at: usize, data: &mut [u8]) -> Result<()> {
        nvme::background::transfer(self.index, at, data, false).await
    }
}

async fn open(pin: Id) -> Result<(Disk, Catalog)> {
    let mut found = None;
    for index in 0..nvme::disk_count() {
        let info = nvme::disk_info(index).ok_or("namespace unavailable")?;
        if !matches!(info.sector_size, 512 | 4096) {
            continue;
        }
        let bytes = (info.total_sectors as usize)
            .checked_mul(info.sector_size)
            .ok_or("namespace too large")?;
        let mut disk = Disk { index, bytes };
        if let Some(catalog) = Catalog::open(&mut disk, pin).await? {
            if found.is_some() {
                return Err("ambiguous build volume");
            }
            found = Some((disk, catalog));
        }
    }
    found.ok_or("pinned build volume not found")
}

pub struct Selection {
    pin: Id,
    commit: String,
    files: Vec<String>,
}

fn manifest_id(body: &serde_json::Value) -> Result<Id> {
    digest(body["sha256"].as_str().ok_or("missing manifest SHA-256")?)
}

impl Selection {
    pub fn parse(body: &serde_json::Value) -> Result<Self> {
        let pin = manifest_id(body)?;
        let commit = body["commit"]
            .as_str()
            .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid rustc commit")?
            .to_owned();
        let files = body["files"]
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= 1024)
            .ok_or("invalid toolchain selection")?
            .iter()
            .map(|name| {
                name.as_str()
                    .map(String::from)
                    .ok_or("invalid toolchain path")
            })
            .collect::<Result<_>>()?;
        Ok(Self { pin, commit, files })
    }

    pub async fn grant(self, workspace: Workspace) -> Result<Workspace> {
        let (mut disk, catalog) = open(self.pin).await?;
        if self.commit != catalog.commit {
            return Err("incompatible rustc commit");
        }
        catalog.grant(&mut disk, workspace, &self.files).await
    }
}

async fn verify(pin: Id, expected: Option<String>) -> Result<serde_json::Value> {
    let (mut disk, catalog) = open(pin).await?;
    if expected.is_some_and(|revision| revision != catalog.commit) {
        return Err("incompatible rustc commit");
    }
    let mut bytes = 0;
    for entry in &catalog.files {
        entry.verify(&mut disk).await?;
        bytes += entry.size;
    }
    Ok(json!({
        "target": TARGET, "rustc": catalog.release, "commit": catalog.commit,
        "verified_bytes": bytes, "files": catalog.files.len(),
        "compiler_present": catalog.find("bin/rustc").is_some(),
        "linker_present": catalog.find("bin/ld").is_some(),
    }))
}

struct Scan {
    last: u64,
    slot: Slot<Result<serde_json::Value>>,
}

static SCAN: Mutex<Scan> = Mutex::new(Scan {
    last: 0,
    slot: Slot::new(),
});

pub fn poll() {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    scan.slot.tick(cpu::now_nanos);
}

pub fn start(body: &str) -> Result<String> {
    let body: serde_json::Value = serde_json::from_str(body).map_err(|_| "invalid scan request")?;
    let pin = manifest_id(&body)?;
    let commit = body
        .get("commit")
        .map(|value| {
            value
                .as_str()
                .map(String::from)
                .ok_or("invalid rustc commit")
        })
        .transpose()?;
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let id = scan.last.checked_add(1).ok_or("scan IDs exhausted")?;
    scan.slot
        .start(|| (id, verify(pin, commit)))
        .map_err(|_| "toolchain scan busy")?;
    scan.last = id;
    Ok(json!({"id": id, "state":"running"}).to_string())
}

pub fn status(id: u64, cancel: bool) -> Result<String> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    if cancel {
        scan.slot.cancel(id, || Err("cancelled"));
    }
    let ticket = scan.slot.lookup(id).ok_or("unknown toolchain scan")?;
    let body = match ticket.result() {
        None => json!({"id":id, "state":"running"}),
        Some(Ok(result)) => json!({"id":id, "state":"verified", "result":result}),
        Some(Err("cancelled")) => json!({"id":id, "state":"cancelled"}),
        Some(Err(reason)) => json!({"id":id, "state":"failed", "error":reason}),
    };
    Ok(body.to_string())
}
