use alloc::string::String;
use core::task::Poll;

use cranos_runtime::vram_layout::{DenseQmdPatchArgs, DenseTailPatchKind, plan_dense_qmd_patches};

use super::forward::Output;
use super::{ACTIVE_LLM, SLOT_STRIDE};
use crate::cpu;
use crate::nvgpu_exec;
use crate::nvgpu_qwen4::QMD_REL0_PAYLOAD_OFF;

/// Submit a dense token. The session keeps the prompt cursor and KV position
/// unchanged until the desktop observes the fence in a later pass.
pub fn begin_token(token: u32, pos: usize, output: Output) -> Result<(), String> {
    let compute_logits = output != Output::Skip;
    let llm = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() }
        .ok_or_else(|| String::from("GPU LLM not loaded"))?;
    if llm.forward.pending() {
        return Err(String::from("dense GPU token already in flight"));
    }
    if pos >= llm.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }
    let tok = token.min((llm.vocab_size - 1) as u32);
    let pos_u32 = pos as u32;
    let seq_u32 = (pos + 1) as u32;

    // Patch only `tok`, `pos` (xN), `seq_len` (xN), and 4-byte semaphore payload in the sysmem
    // shadow, then batch-DMA only the patched spans (~344 B instead of 425 KiB) into VRAM/L2.
    llm.graph_sys.write_u32(llm.tok_patch_off, tok)?;
    for &off in &llm.rope_pos_offs {
        llm.graph_sys.write_u32(off, pos_u32)?;
    }
    for &off in &llm.attn_seq_offs {
        llm.graph_sys.write_u32(off, seq_u32)?;
    }

    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        let (sem_va, target) = st.peek_next_model_sem();
        let down_off = llm.last_layer_down_slot * SLOT_STRIDE;
        let argmax_off = llm.argmax_slot * SLOT_STRIDE;
        let out_norm_va = llm.graph_vram_va + (llm.output_norm_slot * SLOT_STRIDE) as u64;

        let patch_args = DenseQmdPatchArgs {
            graph_vram_va: llm.graph_vram_va,
            graph_sys_va: llm.graph_sys.gpu_va(),
            tok_patch_off: llm.tok_patch_off,
            rope_pos_offs: &llm.rope_pos_offs,
            attn_seq_offs: &llm.attn_seq_offs,
            down_off,
            argmax_off,
            rel0_payload_off: QMD_REL0_PAYLOAD_OFF,
        };
        let patch_plan = plan_dense_qmd_patches(
            &patch_args,
            compute_logits,
            llm.tail_with_logits,
            llm.down_release_armed,
            &mut llm.patch_copies,
        );
        match patch_plan.kind {
            DenseTailPatchKind::PatchArgmaxSemOnly => {
                llm.graph_sys
                    .write_u32(argmax_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
            DenseTailPatchKind::WireLogitsAndArgmaxSem => {
                llm.graph_sys.patch_qmd(down_off, |q| {
                    q.clear_release0();
                    q.set_dependent(out_norm_va);
                })?;
                llm.graph_sys
                    .write_u32(argmax_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
            DenseTailPatchKind::WireNoLogitsDownSem => {
                llm.graph_sys.patch_qmd(down_off, |q| {
                    q.clear_dependent();
                    q.set_release0(sem_va, target);
                })?;
            }
            DenseTailPatchKind::PatchDownSemOnly => {
                llm.graph_sys
                    .write_u32(down_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
        }

        if st.is_shared_card() {
            llm.graph_sys.flush(0, 4);
        } else {
            let sys_base = llm.graph_sys.gpu_va();
            for &(_, src_va, len) in &llm.patch_copies {
                llm.graph_sys.flush((src_va - sys_base) as usize, len);
            }
        }
        let copy_sem = st.dma_copy_batch_async(&llm.patch_copies)?;
        llm.tail_with_logits = patch_plan.next_tail_with_logits;
        llm.down_release_armed = patch_plan.next_down_release_armed;
        // Brief 250 us fast-path spin launches compute in the same desktop pass when the copy
        // engine is warm; if the card is waking or busy with Venus frames, yield immediately.
        let now_after_dma = cpu::now_nanos();
        let dma_deadline = now_after_dma.saturating_add(4_000_000_000);
        let fast_spin_until = now_after_dma.saturating_add(250_000);
        loop {
            if st.poll_copy_sem_with_deadline(copy_sem, dma_deadline, "llm_patch_dma")? {
                let (_, committed) = st.next_model_sem();
                debug_assert_eq!(committed, target);
                return llm
                    .forward
                    .submit(committed, t0, cpu::now_nanos(), output, |deadline| {
                        st.submit_model_chain(llm.graph_vram_va, committed, deadline, "llm_token")
                    });
            }
            if cpu::now_nanos() >= fast_spin_until {
                llm.forward
                    .submit_dma(copy_sem, target, t0, now_after_dma, output);
                return Ok(());
            }
            core::hint::spin_loop();
        }
    })
}

pub fn token_pending() -> bool {
    unsafe { (*core::ptr::addr_of!(ACTIVE_LLM)).as_deref() }
        .is_some_and(|llm| llm.forward.pending())
}

pub fn cancel_token() {
    if let Some(llm) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() } {
        llm.forward.cancel();
    }
}

/// Poll one fence per pass. Only a completed sampling step reads back full logits.
pub fn poll_token(logits: &mut [f32]) -> Result<Poll<Option<u32>>, String> {
    let llm = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() }
        .filter(|llm| llm.forward.pending())
        .ok_or_else(|| String::from("no dense GPU token in flight"))?;
    let done = llm.forward.poll_with_dma(
        cpu::now_nanos(),
        |copy_sem, deadline| {
            nvgpu_exec::with_compute(|st| {
                st.poll_copy_sem_with_deadline(copy_sem, deadline, "llm_patch_dma")
            })
        },
        |target, deadline| {
            nvgpu_exec::with_compute(|st| {
                let (_, committed) = st.next_model_sem();
                debug_assert_eq!(committed, target);
                st.submit_model_chain(llm.graph_vram_va, committed, deadline, "llm_token")
            })
        },
        |target, deadline| {
            nvgpu_exec::with_compute(|st| st.poll_model_sem(target, deadline, "llm_token"))
        },
        |output| {
            let greedy = llm.argmax_sys.read_u32(0)?;
            if output == Output::Logits {
                let n = logits.len().min(llm.vocab_size);
                // SAFETY: the destination covers exactly n initialized f32 values.
                let dst =
                    unsafe { core::slice::from_raw_parts_mut(logits.as_mut_ptr().cast(), n * 4) };
                nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(llm.logits_va, dst))?;
            }
            Ok::<_, String>(greedy)
        },
    )?;
    let Poll::Ready((start, greedy)) = done else {
        return Ok(Poll::Pending);
    };
    crate::vram_arbiter::record_inference_chunk(1, cpu::now_nanos().saturating_sub(start) / 1_000);
    Ok(Poll::Ready(greedy))
}
