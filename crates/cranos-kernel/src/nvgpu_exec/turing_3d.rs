use crate::kprintln;
use crate::nvgpu;
use alloc::string::String;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecProbe3dJson, write_nvexec_packet_exceeds_err_into, write_nvexec_probe_3d_json_into,
    write_nvexec_turing_3d_dual_err_into, write_nvexec_turing_3d_retry_err_into,
};

use super::init::gen_h;
use super::mmu::{
    NVC46F_NON_STALL_INTERRUPT, NVC46F_SEM_ADDR_LO, PRIV_ROOT, PUSHBUF_DWORDS, PUSHBUF_SLOTS,
    USER_ROOT, nvm_hdr,
};
use super::state::{ComputeState, with_compute};

impl ComputeState {
    /// Ensures the active 3D graphics class (`0xC597` Turing, `0xC797` Ampere, `0xC997` Ada)
    /// is allocated on the user GR channel and bound on subchannel `0`.
    pub fn ensure_turing_3d(&mut self) -> Result<(u32, bool), String> {
        let (obj, golden_primed, class_3d) = {
            let n = self.native_mut()?;
            let class_3d = n.classes.graphics_3d;
            if let Some(existing) = n.turing_3d_obj {
                return Ok((existing, false));
            }
            let mut golden_primed = false;
            let h_user = gen_h(&mut n.next_rm_handle);
            let obj = match nvgpu::rpc_rm_alloc(USER_ROOT, n.user_gr_ch, h_user, class_3d, &[]) {
                Ok(()) => h_user,
                Err(first_err) => {
                    let h_priv = gen_h(&mut n.next_rm_handle);
                    nvgpu::rpc_rm_alloc(PRIV_ROOT, n.priv_gr_ch, h_priv, class_3d, &[]).map_err(
                        |pe| {
                            let mut msg = String::with_capacity(first_err.len() + pe.len() + 56);
                            write_nvexec_turing_3d_dual_err_into(&first_err, &pe, &mut msg);
                            msg
                        },
                    )?;
                    golden_primed = true;
                    let h_retry = gen_h(&mut n.next_rm_handle);
                    nvgpu::rpc_rm_alloc(USER_ROOT, n.user_gr_ch, h_retry, class_3d, &[]).map_err(
                        |ue| {
                            let mut msg = String::with_capacity(ue.len() + 44);
                            write_nvexec_turing_3d_retry_err_into(&ue, &mut msg);
                            msg
                        },
                    )?;
                    h_retry
                }
            };
            (obj, golden_primed, class_3d)
        };
        let bind_pb = [nvm_hdr(0, 0x0000, 1), class_3d];
        self.submit_gr_sync(&bind_pb, 1000, "turing_3d_bind")?;
        self.native_mut()?.turing_3d_obj = Some(obj);
        Ok((obj, golden_primed))
    }

    pub(super) fn release_gr_sem(&mut self) -> Result<u32, String> {
        let n = self.native_mut()?;
        n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
        let seq = n.compute_ch.sem_seq;
        let c_sem = n.compute_ch.sem_va;
        let tail = [
            nvm_hdr(0, NVC46F_SEM_ADDR_LO, 5),
            c_sem as u32,
            (c_sem >> 32) as u32,
            seq,
            0,
            0x0110_0001, // RELEASE | WFI_EN | 64BIT
            nvm_hdr(0, NVC46F_NON_STALL_INTERRUPT, 1),
            0,
        ];
        n.compute_ch.submit(n.bar0, &tail);
        Ok(seq)
    }

    pub fn submit_gr_sync(
        &mut self,
        methods: &[u32],
        timeout_ms: u64,
        label: &str,
    ) -> Result<u32, String> {
        let mut off = 0usize;
        let mut submitted_slots = 0usize;
        while off < methods.len() {
            let mut end = off;
            while end < methods.len() {
                let hdr = methods[end];
                let step = if (hdr >> 29) == 4 {
                    1usize
                } else {
                    1usize + (((hdr >> 16) & 0x1FFF) as usize)
                };
                let next = (end + step).min(methods.len());
                if next - off > PUSHBUF_DWORDS {
                    if end == off {
                        let mut msg = String::with_capacity(label.len() + 56);
                        write_nvexec_packet_exceeds_err_into(label, step, PUSHBUF_DWORDS, &mut msg);
                        return Err(msg);
                    }
                    break;
                }
                end = next;
            }
            {
                let n = self.native_mut()?;
                n.compute_ch.submit(n.bar0, &methods[off..end]);
            }
            off = end;
            submitted_slots += 1;
            if submitted_slots >= (PUSHBUF_SLOTS / 2) && off < methods.len() {
                let mid = self.release_gr_sem()?;
                let n = self.native_mut()?;
                n.compute_ch.wait_sem(n.bar0, mid, timeout_ms, label)?;
                submitted_slots = 0;
            }
        }
        let seq = self.release_gr_sem()?;
        let n = self.native_mut()?;
        n.compute_ch.wait_sem(n.bar0, seq, timeout_ms, label)?;
        Ok(seq)
    }
}

/// Opt-in Phase 2 probe: allocates `TURING_A` (`0xC597`) 3D graphics engine on the
/// existing golden-promoted GR channel via GSP-RM `570.144`, binds subchannel `0`,
/// and verifies a hardware semaphore release without altering the default boot path.
pub fn probe_turing_3d() -> Result<String, String> {
    if !crate::vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch"));
    }
    with_compute(|st| {
        let (obj, golden_primed) = st.ensure_turing_3d()?;
        let seq = st.submit_gr_sync(&[], 1000, "turing_3d_init")?;
        let gp_get = st.native()?.compute_ch.gp_get(st.bar0());
        kprintln!(
            "[nvgpu] TURING_A (0xC597) 3D engine ready on subch 0 (obj={:#x}, golden_primed={}, sem={})",
            obj,
            golden_primed,
            seq
        );
        let mut body = String::with_capacity(128);
        write_nvexec_probe_3d_json_into(
            NvexecProbe3dJson {
                obj,
                golden_primed,
                sem: seq,
                gp_get,
            },
            &mut body,
        );
        Ok(body)
    })
}
