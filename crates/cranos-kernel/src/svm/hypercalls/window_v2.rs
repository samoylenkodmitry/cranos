use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::bgra_to_rgba_in_place;

use super::guest_io::read_guest_user_bytes;

pub(crate) fn fill_alpha_opaque_swar(pixels: &mut [u8]) {
    const ALPHA_MASK_2PX: u64 = 0xFF00_0000_FF00_0000;
    let (chunks, rem) = pixels.as_chunks_mut::<8>();
    for chunk in chunks {
        let word = u64::from_ne_bytes(*chunk) | ALPHA_MASK_2PX;
        *chunk = word.to_ne_bytes();
    }
    for px in rem.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
}

pub(crate) fn handle_window_meta_v2(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> u64 {
    if len != cranos_runtime::window_protocol_v2::WindowMetaV2::WIRE_BYTES {
        return u64::MAX;
    }
    let mut raw = [0u8; cranos_runtime::window_protocol_v2::WindowMetaV2::WIRE_BYTES];
    if unsafe { read_guest_user_bytes(mem, cr3, gva, &mut raw) }.is_none() {
        return u64::MAX;
    }
    crate::live_window::handle_meta_v2(id, &raw)
}

pub(crate) fn handle_window_present_v2(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
    scratch: &mut Vec<u8>,
) -> u64 {
    use cranos_runtime::window_protocol_v2::{PixelFormatV2, PresentV2};
    if len != PresentV2::WIRE_BYTES {
        return u64::MAX;
    }
    let mut raw = [0u8; PresentV2::WIRE_BYTES];
    if unsafe { read_guest_user_bytes(mem, cr3, gva, &mut raw) }.is_none() {
        return u64::MAX;
    }
    let Some(desc) = PresentV2::from_bytes(&raw) else {
        return u64::MAX;
    };
    let Some(fmt) = PixelFormatV2::from_u32(desc.pixel_format) else {
        return u64::MAX;
    };
    if fmt == PixelFormatV2::VenusResId {
        let mut empty = Vec::new();
        return crate::live_window::present_v2(id, &desc, &mut empty);
    }
    let Some(total_bytes) = desc.tight_pixel_bytes() else {
        return u64::MAX;
    };
    let row_bytes = (desc.raster_w as usize).saturating_mul(4);
    let stride = desc.stride_bytes as usize;
    scratch.resize(total_bytes, 0);
    let layout = guest_user::StridedLayout {
        gva: desc.pixels_gva,
        stride,
        row_bytes,
        rows: desc.raster_h as usize,
    };
    if unsafe { guest_user::read_strided(mem, cr3, layout, scratch, guest_user::Scope::User) }
        .is_err()
    {
        return u64::MAX;
    }
    match fmt {
        PixelFormatV2::Xrgb8888 => cranos_runtime::surface::convert_xrgb(scratch),
        PixelFormatV2::Argb8888Premul => {
            // Convert BGRA premultiplied (Wayland WL_SHM_FORMAT_ARGB8888) -> RGBA premultiplied
            // while preserving alpha for CSD drop shadows.
            bgra_to_rgba_in_place(scratch);
        }
        PixelFormatV2::VenusResId => {}
    }
    crate::live_window::present_v2(id, &desc, scratch)
}
