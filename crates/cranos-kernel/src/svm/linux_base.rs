//! One system checkpoint for all application disks with the standard Linux guest layout.
//! An installed app, a home and a workspace first enter the guest after the fork.
use super::{
    GUEST_TOOLS, MAX_INITRD_BYTES, OWN_KERNEL_ID, PROGRAM_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE_ONE_CPU,
};
use crate::vm_snapshot_host::{self as snapshots, LiveVmSnapshot};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    compute_linux_base_identity_async, populate_linux_base_cookie, validate_linux_base_checkpoint,
};
use cranos_runtime::linux_base::{self, KEY};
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
        let (initrd, _) = super::read_vm_boot_asset(INITRD, MAX_INITRD_BYTES).await?;
        let image = identity(&initrd).await;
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
            guest_kernel::OWN,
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
        if !validate_linux_base_checkpoint(
            &snap.manifest,
            snap.cookie_version(),
            KEY,
            image,
            mem_mib,
            vcpus,
        ) {
            return Err(String::from("invalid Linux checkpoint"));
        }
        crate::kprintln!("[linux-base] ready in RAM, disk save queued");
        Ok(())
    }
}

struct CachedIdentity {
    initrd: Weak<Vec<u8>>,
    image: SnapshotImage,
}

static IDENTITY: crate::sync::SpinMutex<Option<CachedIdentity>> = crate::sync::SpinMutex::new(None);

/// Only the parts of CranOS and the start disk participate. A different app image must give the same
/// answer. The build knows the checksum of the kernel. A stored Linux keeps its command line, so a new one needs a
/// new start of Linux.
pub(super) async fn identity(initrd: &Arc<Vec<u8>>) -> SnapshotImage {
    if let Some(hit) = IDENTITY.lock().as_ref()
        && hit.initrd.ptr_eq(&Arc::downgrade(initrd))
    {
        return hit.image;
    }
    let kernel = [OWN_KERNEL_ID, PROGRAM_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE_ONE_CPU].join("\n");
    let image =
        compute_linux_base_identity_async(kernel.as_bytes(), initrd, GUEST_TOOLS.bytes()).await;
    *IDENTITY.lock() = Some(CachedIdentity {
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
    initrd: &Arc<Vec<u8>>,
    mem_mib: usize,
    vcpus: u8,
    allowed: u8,
) -> Result<(Arc<LiveVmSnapshot>, SnapshotCookie), String> {
    // A first click can race the one preparation job or the store probe at power-on.
    while PREPARING.load(Ordering::Acquire) {
        cranos_runtime::checkpoint().await;
    }
    let Some(snap) = load(identity(initrd).await, mem_mib, vcpus).await else {
        request();
        return Err(String::from(
            "Linux is not ready. CranOS will retry preparation.",
        ));
    };
    let generation = snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let mut cookie = snapshots::make_fresh_cookie(generation, "", "");
    populate_linux_base_cookie(&mut cookie, vcpus, allowed, crate::pal::try_rdrand_u64)?;
    Ok((snap, cookie))
}
