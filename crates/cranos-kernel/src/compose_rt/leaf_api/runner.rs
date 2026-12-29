use alloc::string::String;

use crate::elf_loader;
use crate::sandbox::SandboxError;
use cranos_runtime::generated_app::{LeafExecError, LeafSandboxRunner, MAX_LEAF_ARGS};

pub(super) struct KernelRing3LeafRunner;

impl LeafSandboxRunner for KernelRing3LeafRunner {
    fn validate_elf(&self, elf: &[u8]) -> Result<(), LeafExecError> {
        elf_loader::parse_and_validate(elf)
            .map(|_| ())
            .map_err(LeafExecError::ElfRejected)
    }

    fn run_leaf(&mut self, elf: &[u8], args: [u64; MAX_LEAF_ARGS]) -> Result<u64, LeafExecError> {
        match elf_loader::exec_elf64(elf, args[0], args[1], args[2], args[3], 250) {
            Ok(run) => Ok(run.rax),
            Err(SandboxError::Fault(fault)) => {
                if fault.fault.vector == 0x40 {
                    Err(LeafExecError::Timeout)
                } else {
                    Err(LeafExecError::Fault {
                        vector: fault.fault.vector as u8,
                        message: String::from(fault.fault.vector_name()),
                    })
                }
            }
            Err(SandboxError::Assemble(msg)) => Err(LeafExecError::ElfRejected(msg)),
            Err(SandboxError::NotReady(msg)) => Err(LeafExecError::InvalidAbi(String::from(msg))),
        }
    }
}
