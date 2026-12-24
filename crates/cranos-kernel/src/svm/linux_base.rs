//! One system checkpoint for all application disks with the standard Linux guest layout.
//! An installed app, a home and a workspace first enter the guest after the fork.
use super::{GUEST_TOOLS, MAX_BZIMAGE_BYTES, MAX_INITRD_BYTES, TRIMMED_APP_KERNEL_PATH};
use crate::vm_snapshot_host::{self as snapshots, LiveVmSnapshot};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::linux_base::{self, BootIdentity, KEY};
use cranos_runtime::vm_snapshot::{SnapshotCookie, SnapshotImage};

const INITRD: &str = "/EFI/cranos/CRANOSBL.CPO";
static PREPARING: AtomicBool = AtomicBool::new(false);
static REQUESTED: AtomicBool = AtomicBool::new(true);

/// Clearing saved memory also discards Linux. Rebuild it in the desktop loop.
pub(crate) fn request() {
    REQUESTED.store(true, Ordering::Release);
}

pub(crate) fn poll() {
    if !REQUESTED.load(Ordering::Acquire) || crate::live_window::catalog().is_empty() {
        return;
    }
    if REQUESTED.swap(false, Ordering::AcqRel) && !crate::tools::prepare_linux_base(false) {
        request();
    }
}

/// Dropping a cancelled job must release launches waiting for it.
pub(crate) struct Preparation;

impl Drop for Preparation {
    fn drop(&mut self) {
        PREPARING.store(false, Ordering::Release);
    }
}

impl Preparation {
    pub(crate) fn begin() -> Option<Self> {
        PREPARING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
            .map(|_| Self)
    }

    pub(crate) async fn run(self, mem_mib: usize, vcpus: u8) -> Result<(), String> {
        let (kernel, _) =
            super::read_vm_boot_asset(TRIMMED_APP_KERNEL_PATH, MAX_BZIMAGE_BYTES).await?;
        let (initrd, _) = super::read_vm_boot_asset(INITRD, MAX_INITRD_BYTES).await?;
        let image = identity(&kernel, &initrd).await;
        crate::vm_snapshot_store::opened().await;
        if load(image, mem_mib, vcpus).await.is_some() {
            crate::kprintln!("[linux-base] ready from storage");
            return Ok(());
        }
        crate::kprintln!("[linux-base] preparing Linux before attaching disks");
        let capture = crate::svm_smp::SmpSnapshotCaptureCfg {
            app_key: String::from(KEY),
            image,
            copies: true,
        };
        super::workspace_job_ex(
            TRIMMED_APP_KERNEL_PATH,
            INITRD,
            None,
            mem_mib,
            2,
            6_000_000,
            &[],
            None,
            None,
            None,
            vcpus,
            None,
            Some(capture),
            None,
            None,
        )
        .await?;
        let Some(snap) = snapshots::get_snapshot(KEY) else {
            return Err(String::from("guest ended without a Linux checkpoint"));
        };
        if !snap
            .manifest
            .matches_guest(KEY, image, None, mem_mib, vcpus)
            || !linux_base::ready(&snap.manifest, snap.cookie_version())
        {
            return Err(String::from("invalid Linux checkpoint"));
        }
        crate::kprintln!("[linux-base] ready in RAM, disk save queued");
        Ok(())
    }
}

struct CachedIdentity {
    kernel: Weak<Vec<u8>>,
    initrd: Weak<Vec<u8>>,
    image: SnapshotImage,
}

static IDENTITY: crate::sync::SpinMutex<Option<CachedIdentity>> = crate::sync::SpinMutex::new(None);

/// Only immutable boot assets participate. A different app image must give the same answer.
pub(super) async fn identity(kernel: &Arc<Vec<u8>>, initrd: &Arc<Vec<u8>>) -> SnapshotImage {
    if let Some(hit) = IDENTITY.lock().as_ref()
        && hit.kernel.ptr_eq(&Arc::downgrade(kernel))
        && hit.initrd.ptr_eq(&Arc::downgrade(initrd))
    {
        return hit.image;
    }
    let mut id = BootIdentity::start(kernel.len(), initrd.len(), GUEST_TOOLS.len());
    for bytes in [kernel.as_slice(), initrd.as_slice(), GUEST_TOOLS.bytes()] {
        for chunk in bytes.chunks(256 << 10) {
            id.add(chunk);
            cranos_runtime::checkpoint().await;
        }
    }
    let image = id.finish();
    *IDENTITY.lock() = Some(CachedIdentity {
        kernel: Arc::downgrade(kernel),
        initrd: Arc::downgrade(initrd),
        image,
    });
    image
}

async fn load(image: SnapshotImage, mem_mib: usize, vcpus: u8) -> Option<Arc<LiveVmSnapshot>> {
    snapshots::load_or_get_app_snapshot_checked(KEY, image, None, mem_mib, vcpus, None)
        .await
        .filter(|snap| linux_base::ready(&snap.manifest, snap.cookie_version()))
}

pub(super) async fn restore(
    kernel: &Arc<Vec<u8>>,
    initrd: &Arc<Vec<u8>>,
    mem_mib: usize,
    vcpus: u8,
    allowed: u8,
) -> Result<(Arc<LiveVmSnapshot>, SnapshotCookie), String> {
    // A first click can race the one preparation job or the store probe at power-on.
    while PREPARING.load(Ordering::Acquire) {
        cranos_runtime::checkpoint().await;
    }
    crate::vm_snapshot_store::opened().await;
    let Some(snap) = load(identity(kernel, initrd).await, mem_mib, vcpus).await else {
        request();
        return Err(String::from(
            "Linux is not ready. CranOS will retry preparation.",
        ));
    };
    let generation = snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let mut cookie = snapshots::make_fresh_cookie(generation, "", "");
    cookie.flags = linux_base::affinity(vcpus, allowed).ok_or("invalid Linux CPU count")?;
    for word in &mut cookie.rng64 {
        *word = crate::pal::try_rdrand_u64().ok_or("no fresh entropy for Linux")?;
    }
    Ok((snap, cookie))
}
