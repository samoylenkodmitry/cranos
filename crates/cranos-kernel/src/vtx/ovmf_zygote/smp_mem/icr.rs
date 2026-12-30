use cranos_runtime::vlapic::{IcrAction, IpiDest, VirtualLapic};

use super::coord::OvmfSmpCoord;

fn targets_ap(sender_apic: u8, dest: IpiDest) -> bool {
    sender_apic == 0
        && matches!(
            dest,
            IpiDest::Physical(1)
                | IpiDest::Physical(0xFF)
                | IpiDest::AllExcludingSelf
                | IpiDest::Logical(_)
        )
}

pub(in crate::vtx::ovmf_zygote) fn route_icr_action_smp(
    sender_apic: u8,
    act: IcrAction,
    coord: &OvmfSmpCoord,
    self_lapic: &VirtualLapic,
    self_irr: &mut [u64; 4],
) {
    match act {
        IcrAction::None => {}
        IcrAction::Init { dest } => {
            if targets_ap(sender_apic, dest) {
                coord.post_ap_init();
            }
        }
        IcrAction::Sipi { dest, vector } => {
            if targets_ap(sender_apic, dest) {
                coord.post_ap_sipi(vector);
            }
        }
        IcrAction::Fixed { dest, vector } => {
            if self_lapic.matches_dest(dest, sender_apic) {
                self_irr[(vector >> 6) as usize] |= 1u64 << (vector & 63);
            }
            let other = if sender_apic == 0 { 1 } else { 0 };
            let other_hit = match dest {
                IpiDest::Physical(id) => id == other || id == 0xFF,
                IpiDest::AllExcludingSelf | IpiDest::AllIncludingSelf => true,
                IpiDest::Logical(mask) => (mask & (1 << other)) != 0,
                IpiDest::LogicalX2(mask) => (mask & (1 << other)) != 0,
                IpiDest::SelfOnly => false,
            };
            if other_hit {
                if other == 1 {
                    coord.post_ap_irq(vector);
                } else {
                    coord.post_bsp_irq(vector);
                }
            }
        }
        IcrAction::Nmi { .. } => {}
    }
}
