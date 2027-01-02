use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    FaultInfoView, SandboxErrorView, SandboxFaultView, write_sandbox_error_debug_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::{
    write_asm_output_into, write_script_output_into, write_u64_wrapped_into,
};

use crate::desktop_llm::set_str_in_place;
use crate::{cranscript, kprintln, sandbox};

use super::super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in super::super) fn run_ram_script(&mut self, path: &str, pass: &mut PassState) {
        if let Some(src) = cranscript::ram_read(path) {
            match cranscript::run_script(&src, None) {
                Ok(r) => {
                    kprintln!(
                        "[ram-app] {} -> {} ({}us)",
                        path,
                        r.return_val,
                        r.elapsed_us
                    );
                    if r.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = !r.interactive_canvas;
                    }
                }
                Err(e) => {
                    kprintln!("[ram-app] {} error: {}", path, e.message);
                    if e.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = false;
                    }
                }
            }
        }
    }

    pub(in super::super) fn editor_run(&mut self, pass: &mut PassState) {
        let (src, is_asm) = {
            let s = self.shared.borrow();
            (s.editor.source.clone(), s.editor.is_asm)
        };
        if is_asm {
            let joined = sandbox::clean_asm_source(&src);
            match sandbox::exec_x86_ring3(&joined, 0, 0, 0, 0, 250) {
                Ok(ok) => {
                    let mut s = self.shared.borrow_mut();
                    write_asm_output_into(
                        &mut s.editor.output,
                        ok.rax,
                        ok.scratch_nonzero_qwords.first().copied(),
                        ok.code_bytes,
                        ok.elapsed_ns,
                    );
                    s.editor.output_ok = true;
                    s.editor.last_error.clear();
                    write_u64_wrapped_into(
                        &mut s.editor.status,
                        "Finished in ",
                        ok.elapsed_ns,
                        " ns",
                    );
                    s.notify();
                }
                Err(e) => {
                    let mut s = self.shared.borrow_mut();
                    let ed = &mut s.editor;
                    let view = match &e {
                        sandbox::SandboxError::NotReady(msg) => SandboxErrorView::NotReady(msg),
                        sandbox::SandboxError::Assemble(msg) => SandboxErrorView::Assemble(msg),
                        sandbox::SandboxError::Fault(f) => {
                            SandboxErrorView::Fault(SandboxFaultView {
                                fault: FaultInfoView {
                                    vector: f.fault.vector,
                                    error_code: f.fault.error_code,
                                    rip: f.fault.rip,
                                    cr2: f.fault.cr2,
                                    rsp: f.fault.rsp,
                                    rax: f.fault.rax,
                                    rbx: f.fault.rbx,
                                    rcx: f.fault.rcx,
                                    rdx: f.fault.rdx,
                                    rsi: f.fault.rsi,
                                    rdi: f.fault.rdi,
                                },
                                elapsed_ns: f.elapsed_ns,
                                code_bytes: f.code_bytes,
                                code_offset: f.code_offset,
                                faulting_bytes_hex: &f.faulting_bytes_hex,
                                pf_reason: &f.pf_reason,
                                patch_hint: &f.patch_hint,
                            })
                        }
                    };
                    write_sandbox_error_debug_into(&mut ed.output, view);
                    ed.last_error.clear();
                    ed.last_error.push_str(&ed.output);
                    ed.output_ok = false;
                    set_str_in_place(&mut ed.status, "Stopped with an error");
                    s.notify();
                }
            }
        } else {
            match cranscript::run_script(&src, None) {
                Ok(r) => {
                    let mut s = self.shared.borrow_mut();
                    write_script_output_into(
                        &mut s.editor.output,
                        &r.output,
                        &r.return_val,
                        r.elapsed_us,
                    );
                    s.editor.output_ok = true;
                    s.editor.last_error.clear();
                    write_u64_wrapped_into(
                        &mut s.editor.status,
                        "Finished in ",
                        r.elapsed_us,
                        " us",
                    );
                    s.notify();
                    if r.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = !r.interactive_canvas;
                    }
                }
                Err(e) => {
                    let mut s = self.shared.borrow_mut();
                    set_str_in_place(&mut s.editor.output, &e.message);
                    s.editor.last_error = e.message;
                    s.editor.output_ok = false;
                    set_str_in_place(&mut s.editor.status, "Stopped with an error");
                    s.notify();
                }
            }
        }
    }
}
