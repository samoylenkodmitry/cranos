use alloc::string::String;

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::guest_apics::Apic;
use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::write_prefixed_err_into;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, HyperVState, Ps2Controller, VirtualCmos, VirtualHpet,
};
use cranos_runtime::win_snapshot::BinReader;

use super::super::api::UefiExecBox;
use super::super::platform::{LegacyPcState, ShadowMtrrs};
use super::super::processors::Processor;
use super::capture::{host_has_v_spec_ctrl, save_area};
use super::state::StoredGuest;
use crate::svm::{GuestRegs, SAVE_SPEC_CTRL, VMCB_INT_CTL, rd_u32, rd_u64, wr_u32, wr_u64};

impl StoredGuest {
    pub(in crate::svm_uefi) fn load_devices(
        &self,
        exec: &mut UefiExecBox,
        now: Moment,
    ) -> Result<(), String> {
        self.try_load_devices(exec, now).map_err(damaged)
    }

    fn try_load_devices(&self, exec: &mut UefiExecBox, now: Moment) -> Result<(), &'static str> {
        let copy = &self.manifest;
        exec.pci = VirtualPciBus::decode_snapshot(&copy.pci_blob)?;
        exec.vbe = BochsVbe::decode_snapshot(&copy.vbe_blob)?;
        exec.nvme = VirtualNvme::decode_snapshot(&copy.nvme_blob)?;
        exec.xhci = VirtualXhci::decode_snapshot(&copy.xhci_blob)?;
        exec.eth_bridge = GuestEthBridge::decode_snapshot(&copy.eth_bridge_blob)?;
        exec.ioapic = VirtualIoapic::decode_snapshot(&copy.ioapic_blob)?;
        exec.hpet = VirtualHpet::decode_snapshot(&copy.hpet_blob, now.ns)?;
        exec.acpi_pm = AcpiPm::decode_snapshot(&copy.acpi_pm_blob, now.ns)?;
        exec.cmos = VirtualCmos::decode_snapshot(&copy.cmos_blob)?;
        // The guest keeps the rate of its counter, see `guest_clock`.
        exec.hyperv = HyperVState::decode_snapshot(&copy.hyperv_blob, now.ns, copy.clock.tsc_hz)?;
        exec.fw_cfg.apply_snapshot(&copy.fw_cfg_blob)?;
        let mut blob = BinReader::new(&copy.legacy_misc_blob);
        exec.legacy.load(&mut blob)?;
        exec.legacy.ps2 = Ps2Controller::decode_snapshot(&copy.ps2_blob)?;
        // `load_processor` reads this part again.
        ShadowMtrrs::new().load(&mut blob)?;
        let [ier, lcr, mcr, scr] = blob.take_array()?;
        exec.uart.restore_state(ier, lcr, mcr, scr);
        blob.finish()?;
        // The network of the container can be up or down, whatever the stored guest had.
        let link_up = exec.e1000.link_up();
        exec.e1000 = VirtualE1000::decode_snapshot(&copy.e1000_blob)?;
        if exec.e1000.link_up() != link_up {
            exec.e1000.set_link_up(link_up);
        }
        Ok(())
    }

    pub(in crate::svm_uefi) unsafe fn load_processor(
        &self,
        processor: &mut Processor,
        apic: &mut Apic,
        now: Moment,
    ) -> Result<(), String> {
        let vmcb = processor.vmcb;
        let clock = &self.manifest.clock;
        let (cpu, lapic) = match processor.id {
            0 => {
                let mut blob = BinReader::new(&self.manifest.legacy_misc_blob);
                LegacyPcState::new()
                    .load(&mut blob)
                    .and_then(|()| processor.mtrrs.load(&mut blob))
                    .map_err(damaged)?;
                (&self.manifest.vcpu, &self.manifest.lapic)
            }
            id => {
                let other = &self.others[id - 1];
                processor
                    .mtrrs
                    .load(&mut BinReader::new(&other.mtrrs))
                    .map_err(damaged)?;
                processor.assist_page = other.assist_page;
                (apic.start, apic.nmi) = (other.start, other.nmi);
                (&other.registers, &other.lapic)
            }
        };
        apic.lapic.restore_state(lapic, now.tsc);
        processor.regs = GuestRegs {
            rbx: cpu.rbx,
            rcx: cpu.rcx,
            rdx: cpu.rdx,
            rsi: cpu.rsi,
            rdi: cpu.rdi,
            rbp: cpu.rbp,
            r8: cpu.r8,
            r9: cpu.r9,
            r10: cpu.r10,
            r11: cpu.r11,
            r12: cpu.r12,
            r13: cpu.r13,
            r14: cpu.r14,
            r15: cpu.r15,
        };
        processor.guest_xs.load_bytes(&cpu.xsave);
        unsafe {
            save_area(vmcb).copy_from_slice(&cpu.vmcb_save);
            if host_has_v_spec_ctrl() && rd_u64(vmcb, SAVE_SPEC_CTRL) == 0 && cpu.spec_ctrl != 0 {
                wr_u64(vmcb, SAVE_SPEC_CTRL, cpu.spec_ctrl);
            }
            // The loop takes the task priority from the control block before each entry.
            let priority = (lapic.tpr >> 4) & 0xF;
            wr_u32(
                vmcb,
                VMCB_INT_CTL,
                (rd_u32(vmcb, VMCB_INT_CTL) & !0xFF) | priority,
            );
            // One moment and one clock for all processors.
            crate::guest_clock::resume(vmcb, clock.guest_tsc, clock.tsc_hz, now.tsc);
        }
        processor.xcr0 = cpu.xcr0;
        processor.tsc_aux = cpu.tsc_aux;
        processor.spec_ctrl = cpu.spec_ctrl;
        processor.vmcb_clean = 0;
        apic.base = cpu.apic_base_msr;
        apic.irr = cpu.lapic_irr;
        if cpu.halted {
            processor.hlt.on_vmexit_hlt();
        }
        Ok(())
    }
}

fn damaged(why: &'static str) -> String {
    let mut out = String::with_capacity(29 + why.len());
    write_prefixed_err_into(&mut out, "the stored guest is damaged: ", why);
    out
}
