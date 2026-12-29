use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_kernel;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_fs_read_err;

use super::super::hypercalls::MAX_BZIMAGE_BYTES;

pub(crate) const GRAPHICS_KERNEL_PATH: &str = "vol0:/boot/vmlinuz-linux-lts";

pub(crate) const GRAPHICS_IMAGE: &str = "vol0:/cranos/gpu-service.img";

pub(super) const SOFTWARE_GPU_SERVICE: &str = "vol0:/cranos/software-gpu-service.img";

static OWN_KERNEL: &[u8] = include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));

pub(in crate::svm) const OWN_KERNEL_ID: &str = env!("CRANOS_GUEST_KERNEL_ID");

/// The guest tools of this kernel. A program guest takes them over the copies in its image.
pub static GUEST_TOOLS: cranos_runtime::guest_tools::GuestTools =
    cranos_runtime::guest_tools::GuestTools::new(include_bytes!(env!("CRANOS_GUEST_TOOLS_FILE")));

pub(in crate::svm) enum KernelImage {
    Own(&'static [u8]),
    Read(alloc::sync::Arc<Vec<u8>>),
}

impl core::ops::Deref for KernelImage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Own(bytes) => bytes,
            Self::Read(bytes) => bytes,
        }
    }
}

pub(super) struct ParsedBzImage<'a> {
    pub(super) payload: &'a [u8],
    pub(super) hdr_slice: &'a [u8],
    pub(super) initrd_addr_max: u64,
}

pub(super) fn parse_bzimage(bzimage: &[u8]) -> Result<ParsedBzImage<'_>, String> {
    if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
        return Err(String::from("invalid Linux bzImage"));
    }
    let setup_sects = if bzimage[0x1F1] == 0 {
        4
    } else {
        bzimage[0x1F1] as usize
    };
    let initrd_addr_max = u32::from_le_bytes([
        bzimage[0x22C],
        bzimage[0x22D],
        bzimage[0x22E],
        bzimage[0x22F],
    ]) as u64;
    let payload_off = (setup_sects + 1) * 512;
    if payload_off + 0x200 >= bzimage.len() {
        return Err(String::from("truncated Linux bzImage payload"));
    }
    let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
        .clamp(0x268, 0x290)
        .min(bzimage.len());
    Ok(ParsedBzImage {
        payload: &bzimage[payload_off..],
        hdr_slice: &bzimage[0x1F1..hdr_copy_end],
        initrd_addr_max,
    })
}

pub(in crate::svm) fn own_kernel() -> Result<KernelImage, String> {
    if OWN_KERNEL.is_empty() {
        Err(guest_kernel::MISSING.into())
    } else {
        Ok(KernelImage::Own(OWN_KERNEL))
    }
}

pub(in crate::svm) async fn read_guest_kernel(name: &str) -> Result<(KernelImage, bool), String> {
    if name == guest_kernel::OWN {
        return own_kernel().map(|kernel| (kernel, true));
    }
    let (bytes, cached) = read_vm_boot_asset(name, MAX_BZIMAGE_BYTES).await?;
    Ok((KernelImage::Read(bytes), cached))
}

struct CachedBootAsset {
    path: String,
    bytes: alloc::sync::Arc<Vec<u8>>,
}

static BOOT_ASSET_CACHE: crate::sync::SpinMutex<Vec<CachedBootAsset>> =
    crate::sync::SpinMutex::new(Vec::new());

fn is_cacheable_boot_asset(path: &str) -> bool {
    path == GRAPHICS_KERNEL_PATH || path.ends_with("/CRANOSBL.CPO")
}

pub(in crate::svm) async fn read_vm_boot_asset(
    path: &str,
    max: usize,
) -> Result<(alloc::sync::Arc<Vec<u8>>, bool), String> {
    let cacheable = is_cacheable_boot_asset(path);
    if cacheable {
        let guard = BOOT_ASSET_CACHE.lock();
        if let Some(hit) = guard
            .iter()
            .find(|e| e.path == path && e.bytes.len() <= max)
        {
            return Ok((alloc::sync::Arc::clone(&hit.bytes), true));
        }
    }
    let esp_path = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"));
    let bytes = if esp_path.is_some() || !path.contains(':') {
        crate::fat32::read_complete_later(esp_path.unwrap_or(path), max)
            .await
            .map_err(|e| format_fs_read_err("fat32", path, e))?
    } else {
        crate::read_later::ext4_file(path, max)
            .await
            .map_err(|e| format_fs_read_err("ext4", path, e))?
    };
    let arc = alloc::sync::Arc::new(bytes);
    if cacheable {
        let mut guard = BOOT_ASSET_CACHE.lock();
        if !guard.iter().any(|e| e.path == path) {
            if guard.len() >= 4 {
                guard.remove(0);
            }
            guard.push(CachedBootAsset {
                path: String::from(path),
                bytes: alloc::sync::Arc::clone(&arc),
            });
        }
    }
    Ok((arc, false))
}

pub(in crate::svm) async fn await_gsp_init_idle() {
    let deadline = crate::cpu::now_nanos().saturating_add(15_000_000_000);
    while crate::nvgpu::is_initializing() && crate::cpu::now_nanos() < deadline {
        let mut yielded = false;
        core::future::poll_fn(|_| {
            if core::mem::replace(&mut yielded, true) {
                core::task::Poll::Ready(())
            } else {
                core::task::Poll::Pending
            }
        })
        .await;
    }
}
