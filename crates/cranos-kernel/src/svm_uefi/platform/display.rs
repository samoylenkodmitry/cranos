use crate::live_window;
use crate::npt::NptTable;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::{NptDiff, NptMemoryType, NptPageSize, NptSpan, PAGE_2M};
use cranos_runtime::win_platform::{BOCHS_FB_SIZE, BochsFbBuffer, BochsVbe};

use super::super::api::BOCHS_FB_FRAMES;

pub(in crate::svm_uefi) fn remap_bochs_fb(
    npt: &mut NptTable,
    old_gpa: u64,
    new_gpa: u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> Result<(), String> {
    if new_gpa == old_gpa || !new_gpa.is_multiple_of(PAGE_2M) {
        return Ok(());
    }
    let mut diff = NptDiff::default();
    if old_gpa != 0 {
        diff.unmap_guest_ranges
            .push(old_gpa..old_gpa + BOCHS_FB_SIZE);
    }
    diff.map_spans.reserve(BOCHS_FB_FRAMES);
    for (i, &hpa) in fb_frames.iter().enumerate() {
        diff.map_spans.push(NptSpan {
            guest_gpa: new_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            page_size: NptPageSize::Page2M,
            page_count: 1,
            memory_type: NptMemoryType::WriteBack,
            writable: true,
        });
    }
    npt.apply_diff(&diff, || {})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::svm_uefi) enum FbBlitOutcome {
    Disabled,
    Unchanged,
    Rejected,
    Presented,
}

pub(in crate::svm_uefi) fn blit_bochs_fb_to_window(
    id: cranos_runtime::surface::Binding,
    vbe: &BochsVbe,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
    fb_buf: &mut BochsFbBuffer,
    publish_buf: &mut Vec<u8>,
    now_ns: u64,
    force_publish: bool,
) -> FbBlitOutcome {
    let Some((w, h, changed)) = fb_buf.update(vbe, |src_off, dst_row| {
        let mut copied = 0usize;
        while copied < dst_row.len() {
            let cur = src_off + copied;
            let frame_idx = cur >> 21;
            let frame_off = cur & ((PAGE_2M as usize) - 1);
            let take = (dst_row.len() - copied).min((PAGE_2M as usize) - frame_off);
            let src_ptr = (fb_frames[frame_idx] + frame_off as u64) as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst_row[copied..].as_mut_ptr(), take);
            }
            copied += take;
        }
    }) else {
        return FbBlitOutcome::Disabled;
    };
    if !changed && !force_publish {
        return FbBlitOutcome::Unchanged;
    }
    // `publish_cpu_xrgb` swaps `publish_buf` with live_window's recycled slot buffer, so keep
    // `fb_buf`'s exact diff baseline untouched and copy only when a frame actually publishes.
    publish_buf.clear();
    publish_buf.extend_from_slice(fb_buf.rgba());
    if live_window::publish_cpu_xrgb(id, w, h, publish_buf, now_ns) {
        FbBlitOutcome::Presented
    } else {
        fb_buf.invalidate();
        FbBlitOutcome::Rejected
    }
}
