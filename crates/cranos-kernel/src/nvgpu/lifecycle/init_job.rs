use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::kprintln;
use crate::ring0::{self, GpuDeviceInfo};

use super::super::mmio::find_tu106m_pci;
use super::super::types::*;
use super::super::vbios::read_ext4_file_all;
use super::boot_hw::{finish_gsp_ui_attach, init_gsp_hw_from_blobs};
use super::probe::{is_ready, summary_line};

pub(super) struct GspFirmwareBlobs {
    pub(super) acr_blob: Vec<u8>,
    pub(super) bl_blob: Vec<u8>,
    pub(super) booter_load_blob: Vec<u8>,
    pub(super) booter_unload_blob: Vec<u8>,
    pub(super) gsp_elf: Vec<u8>,
}

static GSP_INITIALIZING: AtomicBool = AtomicBool::new(false);

/// Returns `true` while an asynchronous native GSP bring-up is active on an AP core.
pub fn is_initializing() -> bool {
    GSP_INITIALIZING.load(Ordering::Acquire)
}

async fn read_gsp_firmware_later() -> Result<GspFirmwareBlobs, String> {
    const FW_LIMIT: usize = 128 * 1024 * 1024;
    let load = |path: &'static str| async move {
        crate::read_later::ext4_file(path, FW_LIMIT)
            .await
            .map_err(|e| format!("ext4 read '{path}' failed: {e}"))
    };
    let acr_blob = load(FW_ACR_BL).await?;
    let bl_blob = load(FW_BOOTLOADER).await?;
    let booter_load_blob = load(FW_BOOTER_LOAD).await?;
    let booter_unload_blob = load(FW_BOOTER_UNLOAD).await?;
    let gsp_elf = load(FW_GSP).await?;
    Ok(GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    })
}

pub(super) fn read_gsp_firmware_sync() -> Result<GspFirmwareBlobs, String> {
    Ok(GspFirmwareBlobs {
        acr_blob: read_ext4_file_all(FW_ACR_BL)?,
        bl_blob: read_ext4_file_all(FW_BOOTLOADER)?,
        booter_load_blob: read_ext4_file_all(FW_BOOTER_LOAD)?,
        booter_unload_blob: read_ext4_file_all(FW_BOOTER_UNLOAD)?,
        gsp_elf: read_ext4_file_all(FW_GSP)?,
    })
}

struct GspHwInitPayload {
    pci: GpuDeviceInfo,
    blobs: Option<GspFirmwareBlobs>,
    result: Option<Result<String, String>>,
    finished: AtomicBool,
}

unsafe impl Send for GspHwInitPayload {}
unsafe impl Sync for GspHwInitPayload {}

extern "C" fn gsp_hw_init_ap_entry(ctx: *mut ()) {
    // Reload CR3 so this AP observes any UC MMIO mappings installed after SMP bring-up.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }
    let payload = unsafe { &mut *(ctx as *mut GspHwInitPayload) };
    let res = match payload.blobs.take() {
        Some(blobs) => init_gsp_hw_from_blobs(payload.pci.clone(), blobs),
        None => Err(String::from("missing GSP firmware blobs")),
    };
    payload.result = Some(res);
    payload.finished.store(true, Ordering::Release);
    crate::smp::wake_bsp();
}

/// Non-blocking native GSP initialization job: reads the 5 firmware blobs via `read_later` and
/// executes GSP + Turing compute channel bring-up on a dedicated AP core when one is free.
pub struct GspInitJob {
    phase: GspInitPhase,
}

enum GspInitPhase {
    Done(Option<Result<String, String>>),
    LoadingFirmware {
        pci: GpuDeviceInfo,
        look: crate::read_later::Look<Result<GspFirmwareBlobs, String>>,
    },
    ReclaimingAp {
        pci: GpuDeviceInfo,
        blobs: Option<GspFirmwareBlobs>,
        ap_look: crate::read_later::Look<Option<crate::smp::ApHandle>>,
    },
    RunningOnAp {
        handle: crate::smp::ApHandle,
        payload: Box<GspHwInitPayload>,
    },
}

fn start_reclaim_one_ap() -> crate::read_later::Look<Option<crate::smp::ApHandle>> {
    let mut look = crate::read_later::Look::new();
    look.start(async {
        let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(1).await;
        crate::smp::alloc_dedicated_ap()
    });
    look
}

impl GspInitJob {
    /// Starts non-blocking native GSP initialization on BSP.
    pub fn start() -> Self {
        if is_ready() {
            return Self {
                phase: GspInitPhase::Done(Some(Ok(format!(
                    "already initialized: {}",
                    summary_line()
                )))),
            };
        }
        if is_initializing() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "GPU initialization already in progress",
                )))),
            };
        }
        if crate::iommu::is_quarantined() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "AMD-Vi GPU domain is quarantined after prior DMA failure; reboot required",
                )))),
            };
        }
        if crate::iommu::is_gpu_assigned() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "RTX GPU is currently assigned to the active GPU-service micro-VM",
                )))),
            };
        }
        let pci = match find_tu106m_pci() {
            Ok(p) => p,
            Err(e) => {
                return Self {
                    phase: GspInitPhase::Done(Some(Err(e))),
                };
            }
        };
        // Enable PCI Memory Space + Bus Master on BSP before reading BAR0 or launching an AP.
        ring0::pci_enable_bus_master(pci.bus, pci.dev, pci.func);
        GSP_INITIALIZING.store(true, Ordering::Release);
        let mut look = crate::read_later::Look::new();
        look.start(read_gsp_firmware_later());
        Self {
            phase: GspInitPhase::LoadingFirmware { pci, look },
        }
    }

    fn launch_with_ap(
        &mut self,
        pci: GpuDeviceInfo,
        blobs: GspFirmwareBlobs,
        handle: Option<crate::smp::ApHandle>,
    ) -> Option<Result<String, String>> {
        if let Some(handle) = handle {
            let mut payload = Box::new(GspHwInitPayload {
                pci,
                blobs: Some(blobs),
                result: None,
                finished: AtomicBool::new(false),
            });
            let ptr = (&mut *payload) as *mut GspHwInitPayload as *mut ();
            unsafe { crate::smp::start_dedicated_aps(&[(handle, gsp_hw_init_ap_entry, ptr)]) };
            self.phase = GspInitPhase::RunningOnAp { handle, payload };
            None
        } else {
            kprintln!(
                "[nvgpu] warn: GspInitJob running synchronously on BSP (physical_cores={}, avail_dedicated_aps={})",
                crate::smp::physical_cores(),
                crate::smp::available_dedicated_aps(),
            );
            let res = init_gsp_hw_from_blobs(pci, blobs);
            GSP_INITIALIZING.store(false, Ordering::Release);
            let final_res = finish_gsp_ui_attach(res);
            self.phase = GspInitPhase::Done(None);
            Some(final_res)
        }
    }

    /// Cancels initialization if firmware is still being read or an AP core is still being
    /// reclaimed and GPU hardware has not been touched yet. Returns `true` if cancelled cleanly,
    /// `false` if hardware bring-up is already running on an AP core.
    pub fn cancel_if_not_touching_hw(&mut self) -> bool {
        if matches!(
            self.phase,
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. }
        ) {
            GSP_INITIALIZING.store(false, Ordering::Release);
            self.phase = GspInitPhase::Done(None);
            true
        } else {
            false
        }
    }

    /// Advances initialization by one bounded pass; returns `Some(res)` when complete.
    pub fn poll(&mut self) -> Option<Result<String, String>> {
        match &mut self.phase {
            GspInitPhase::Done(res) => res.take(),
            GspInitPhase::LoadingFirmware { pci, look } => {
                let blobs = match look.poll()? {
                    Ok(b) => b,
                    Err(e) => {
                        GSP_INITIALIZING.store(false, Ordering::Release);
                        self.phase = GspInitPhase::Done(None);
                        return Some(Err(e));
                    }
                };
                let pci = pci.clone();
                if crate::smp::physical_cores() >= 2 && crate::smp::lapic_timer_ready() {
                    let mut ap_look = start_reclaim_one_ap();
                    if let Some(handle) = ap_look.poll() {
                        self.launch_with_ap(pci, blobs, handle)
                    } else {
                        self.phase = GspInitPhase::ReclaimingAp {
                            pci,
                            blobs: Some(blobs),
                            ap_look,
                        };
                        None
                    }
                } else {
                    self.launch_with_ap(pci, blobs, None)
                }
            }
            GspInitPhase::ReclaimingAp {
                pci,
                blobs,
                ap_look,
            } => {
                let handle = ap_look.poll()?;
                let pci = pci.clone();
                let Some(blobs) = blobs.take() else {
                    GSP_INITIALIZING.store(false, Ordering::Release);
                    self.phase = GspInitPhase::Done(None);
                    return Some(Err(String::from("missing GSP firmware blobs")));
                };
                self.launch_with_ap(pci, blobs, handle)
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                if !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle) {
                    return None;
                }
                let h = *handle;
                let res = payload
                    .result
                    .take()
                    .unwrap_or_else(|| Err(String::from("GSP init AP aborted")));
                crate::smp::release_dedicated_ap_handle(h);
                GSP_INITIALIZING.store(false, Ordering::Release);
                let final_res = finish_gsp_ui_attach(res);
                self.phase = GspInitPhase::Done(None);
                Some(final_res)
            }
        }
    }
}

impl Drop for GspInitJob {
    fn drop(&mut self) {
        match &mut self.phase {
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. } => {
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                while !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle)
                {
                    core::hint::spin_loop();
                }
                crate::smp::release_dedicated_ap_handle(*handle);
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::Done(_) => {}
        }
    }
}
