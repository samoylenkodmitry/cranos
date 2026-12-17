//! Adapter for rustc_codegen_cranelift in the hosted compiler.
use rustc_session::Session;
use rustc_target::spec::{Arch, BinaryFormat};
use std::path::Path;

#[derive(Debug)]
pub(crate) struct GlobalAsmConfig {
    x86_64_elf: bool,
}

impl GlobalAsmConfig {
    pub(crate) fn new(sess: &Session) -> Self {
        Self {
            x86_64_elf: sess.target.arch == Arch::X86_64
                && sess.target.pointer_width == 64
                && sess.target.binary_format == BinaryFormat::Elf,
        }
    }
}

pub(crate) fn compile_global_asm(
    config: &GlobalAsmConfig,
    global_asm: String,
    global_asm_object_file: &Path,
) -> Result<(), String> {
    if !config.x86_64_elf {
        return Err("CranOS assembly requires an x86-64 ELF target".into());
    }
    let bytes = cranos_asm::assemble(&global_asm)
        .map_err(|err| format!("CranOS assembly failed: {err}"))?;
    std::fs::write(global_asm_object_file, bytes)
        .map_err(|err| format!("cannot write assembly object: {err}"))
}
