use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::{NptDiff, NptMemoryType, NptPageSize, NptSpan, PAGE_2M};
use cranos_runtime::virtual_nvme::CowBudget;

use crate::npt::NptTable;
use crate::{cpu, mem};

use super::super::super::api::*;
use super::super::super::platform::*;
use super::super::super::stored;

pub(super) struct BootMemory {
    pub(super) vm_id: SparseVmId,
    pub(super) frames_guard: SparseVmFramesGuard,
    pub(super) npt: NptTable,
    pub(super) guest_mem: Arc<GuestMemTable>,
    pub(super) flash_frames: Vec<u64>,
    pub(super) fb_frames: [u64; BOCHS_FB_FRAMES],
    pub(super) bochs_fb_gpa: u64,
    pub(super) start_prebuilt: Option<PrebuiltStats>,
    pub(super) t_flash0: u64,
}

impl Guest<'_> {
    pub(super) fn prepare_boot_memory(
        &mut self,
        copy: Option<&Arc<stored::StoredGuest>>,
        prebuilt: Option<PrebuiltMemory>,
    ) -> Result<BootMemory, String> {
        let (cfg, flash_gpa, fw_start_off) = (self.cfg, self.flash_gpa, self.fw_start_off);

        // 1. Reuse BSP-parallelized CoW NPT + Bochs FB if prebuilt, else build sparse 2 MiB
        //    demand-paged NPT (fresh sparse VM ID per boot generation; guard stays live on error).
        let (vm_id, frames_guard, mut npt, prebuilt_fb, start_prebuilt) = match prebuilt {
            Some(PrebuiltMemory {
                vm_id,
                npt,
                fb_frames,
                stats,
                frames,
            }) => (vm_id, frames, npt, Some(fb_frames), Some(stats)),
            None => {
                let vm_id = mem::next_sparse_vm_id();
                let frames_guard = SparseVmFramesGuard(vm_id);
                let npt = match copy {
                    Some(copy) => copy.memory(vm_id)?,
                    None => NptTable::new_guest_ram_sparse(self.ram_bytes, 16 << 20, || {
                        mem::alloc_sparse_guest_frame(vm_id)
                    })?,
                };
                (vm_id, frames_guard, npt, None, None)
            }
        };
        let guest_mem: Arc<GuestMemTable> = npt.mem_table();
        let t_flash0 = cpu::now_nanos();

        // 2. Allocate 2 MiB-aligned frames for OVMF firmware flash aligned to end at 4 GiB.
        //    Preserves same-session OVMF NVRAM (`0..fw_varstore_len`) across warm resets while
        //    reloading immutable `OVMF_CODE` + reset vector `0xFFFF_FFF0` pristine.
        let mut flash_frames = Vec::with_capacity(self.fw_frame_count);
        for _ in 0..self.fw_frame_count {
            let hpa = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for OVMF firmware"))?;
            flash_frames.push(hpa);
        }
        unsafe {
            // Only zero any leading flash padding before `fw_start_off`; the remaining range
            // is overwritten completely by `fw_varstore` + `fw_bytes`.
            if fw_start_off > 0 {
                let mut left = fw_start_off;
                for &hpa in &flash_frames {
                    let n = left.min(PAGE_2M as usize);
                    if n == 0 {
                        break;
                    }
                    crate::mem::zero_bytes_fast(hpa as *mut u8, n);
                    left -= n;
                }
            }
            if !self.fw_varstore.is_empty() {
                write_flash_slice(&flash_frames, fw_start_off, &self.fw_varstore);
            }
            write_flash_slice(
                &flash_frames,
                fw_start_off + self.fw_varstore.len(),
                &self.fw_bytes[self.fw_varstore.len()..],
            );
        }

        // 3. Allocate 16 MiB (8 x 2 MiB frames) for Bochs VBE linear GOP framebuffer unless
        //    already copied in parallel during `memory_parallel`.
        let fb_frames = match prebuilt_fb {
            Some(frames) => frames,
            None => {
                let mut fb_frames = [0u64; BOCHS_FB_FRAMES];
                for slot in &mut fb_frames {
                    let hpa = mem::alloc_sparse_guest_frame(vm_id).ok_or_else(|| {
                        String::from("out of 2 MiB frames for Bochs VBE framebuffer")
                    })?;
                    if copy.is_none() {
                        unsafe { crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize) };
                    }
                    *slot = hpa;
                }
                if let Some(copy) = copy {
                    unsafe { copy.draw_picture(&fb_frames) };
                }
                fb_frames
            }
        };
        let bochs_fb_gpa = copy.map_or(cranos_runtime::win_platform::BOCHS_FB_GPA, |copy| {
            copy.picture_gpa()
        });

        // Install OVMF flash + the Bochs FB into NPT.
        {
            let mut diff = NptDiff::default();
            for (i, &hpa) in flash_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            for (i, &hpa) in fb_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            npt.apply_diff(&diff, || {})?;
        }

        // Compute the shared VM CoW budget ONCE after initial guest RAM, OVMF flash, and Bochs FB
        // setup so it accounts for post-allocation host heap free space and stays consistent across
        // in-place guest warm resets.
        if !self.cow_budget_configured {
            self.disk
                .configure_budget(CowBudget::for_host_heap(mem::heap_free_bytes()));
            self.cow_budget_configured = true;
            // The disk of a stored container has these settings already.
            if cfg.role != Role::Desktop && copy.is_none() {
                self.disk.write_settings()?;
            }
        }

        Ok(BootMemory {
            vm_id,
            frames_guard,
            npt,
            guest_mem,
            flash_frames,
            fb_frames,
            bochs_fb_gpa,
            start_prebuilt,
            t_flash0,
        })
    }
}
