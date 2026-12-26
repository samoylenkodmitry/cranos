use super::*;
use crate::vlapic::{APIC_BASE_EXTD, VcpuEntryAction, VcpuHltController};

const HZ: u64 = 1_000_000_000;
const ENABLED: u32 = 0x1FF;

fn wakes(apics: &mut Apics) -> Vec<usize> {
    apics.take_wakes().collect()
}

/// Both processors run and take interrupts, with the logical places of a flat model.
fn running(count: usize) -> Apics {
    let mut apics = Apics::new(count, HZ);
    for id in 0..count {
        apics[id].lapic.write32(0xF0, ENABLED, 0);
        apics[id].lapic.write32(0xD0, 1 << (24 + id), 0);
        apics[id].start = Start::Runs;
    }
    apics
}

/// The processor `from` writes the two registers of a message.
fn message(apics: &mut Apics, from: usize, to: u32, what: u32) {
    apics.set_holder(from);
    apics[from].lapic.write32(0x310, to << 24, 0);
    let action = apics[from].lapic.write32(0x300, what, 0);
    apics.send(action);
}

fn has(apics: &Apics, id: usize, vector: u8) -> bool {
    apics[id].irr[usize::from(vector >> 6)] & 1 << (vector & 63) != 0
}

#[test]
fn a_firmware_starts_the_second_processor() {
    let mut apics = Apics::new(2, HZ);
    assert_eq!((apics[0].start, apics[1].start), (Start::Runs, Start::Waits));
    assert_eq!((apics[0].base, apics[1].base), (0xFEE0_0900, 0xFEE0_0800));
    // OVMF sends INIT and two start messages to all other processors.
    message(&mut apics, 0, 0, 0x000C_4500);
    assert_eq!(apics[1].start, Start::Waits);
    message(&mut apics, 0, 0, 0x000C_4687);
    message(&mut apics, 0, 0, 0x000C_4699);
    assert_eq!(apics[1].start, Start::At(0x87), "the second start message changes nothing");
    assert_eq!(apics[0].start, Start::Runs);
    assert_eq!(wakes(&mut apics), [1]);
    assert_eq!(wakes(&mut apics), []);
}

#[test]
fn a_running_processor_ignores_a_start_message_but_not_init() {
    let mut apics = running(2);
    apics[1].base |= APIC_BASE_EXTD;
    apics[1].lapic.set_x2apic(true);
    apics.raise(1, 0x55);
    message(&mut apics, 0, 1, 0x4608);
    assert_eq!(apics[1].start, Start::Runs);
    message(&mut apics, 0, 1, 0x4500);
    assert_eq!((apics[1].start, apics[1].irr), (Start::Waits, [0; 4]));
    assert!(apics[1].lapic.is_x2apic() && !apics[1].lapic.software_enabled());
    assert_eq!(apics[1].lapic.apic_id(), 1);
    // The end of the INIT signal is no second INIT.
    message(&mut apics, 0, 1, 0x4608);
    message(&mut apics, 0, 1, 0x8500);
    assert_eq!(apics[1].start, Start::At(8));
}

#[test]
fn a_message_reaches_only_the_wanted_processors() {
    let mut apics = running(2);
    message(&mut apics, 0, 1, 0x4051);
    assert_eq!((has(&apics, 0, 0x51), has(&apics, 1, 0x51), wakes(&mut apics)), (false, true, alloc::vec![1]));
    message(&mut apics, 1, 0, 0x000C_4052);
    assert_eq!((has(&apics, 0, 0x52), has(&apics, 1, 0x52), wakes(&mut apics)), (true, false, alloc::vec![0]));
    message(&mut apics, 1, 0, 0x0004_4053);
    assert_eq!((has(&apics, 0, 0x53), has(&apics, 1, 0x53), wakes(&mut apics)), (false, true, alloc::vec![]));
    message(&mut apics, 1, 3, 0x4854);
    assert_eq!((has(&apics, 0, 0x54), has(&apics, 1, 0x54), wakes(&mut apics)), (true, true, alloc::vec![0]));
    // The processor did not take the first one yet, so it is awake.
    message(&mut apics, 0, 1, 0x4051);
    assert_eq!(wakes(&mut apics), []);
    message(&mut apics, 0, 1, 0x4400);
    assert_eq!((apics[0].nmi, apics[1].nmi, wakes(&mut apics)), (false, true, alloc::vec![1]));
}

#[test]
fn a_sleeping_processor_takes_the_interrupt_of_the_other_one() {
    let (mut apics, mut hlt) = (running(2), VcpuHltController::new());
    hlt.on_vmexit_hlt();
    let mut entry = |apics: &mut Apics| {
        let Apic { lapic, irr, .. } = &mut apics[1];
        hlt.prepare_entry(lapic, irr, 1 << 9, 0, false)
    };
    assert_eq!(entry(&mut apics), VcpuEntryAction::StayHalted);
    message(&mut apics, 0, 1, 0x4061);
    assert_eq!(entry(&mut apics), VcpuEntryAction::Run { inject_vector: Some(0x61), arm_vintr: None });
}

fn pin(vector: u8, delivery_mode: u8, dest_logical: bool, dest_id: u8) -> IoapicDelivery {
    IoapicDelivery { vector, delivery_mode, dest_logical, dest_id, level_triggered: false }
}

#[test]
fn an_interrupt_of_a_device_goes_to_its_processor() {
    let mut apics = running(2);
    apics.from_ioapic(pin(0x71, 0, false, 1));
    assert_eq!((has(&apics, 0, 0x71), has(&apics, 1, 0x71), wakes(&mut apics)), (false, true, alloc::vec![1]));
    // Any of them can take the next ones, and the awake one does.
    apics.set_holder(1);
    apics.from_ioapic(pin(0x72, 1, true, 3));
    assert_eq!((has(&apics, 0, 0x72), has(&apics, 1, 0x72), wakes(&mut apics)), (false, true, alloc::vec![]));
    let msi = |vector, dest_apic_id| MsiDelivery { vector, dest_apic_id, dest_logical: true, delivery_mode: 1 };
    assert!(apics.from_msi(msi(0x73, 1)));
    assert_eq!((has(&apics, 0, 0x73), has(&apics, 1, 0x73), wakes(&mut apics)), (true, false, alloc::vec![0]));
    assert!(!apics.from_msi(msi(0x74, 8)));
    // The place of this one names no processor, so the first one takes it.
    apics.from_ioapic(pin(0x75, 0, true, 0));
    assert!(has(&apics, 0, 0x75) && !has(&apics, 1, 0x75));
}

#[test]
fn one_processor_takes_what_it_took_before() {
    let mut apics = running(1);
    for (vector, logical, dest) in [(0x41, false, 0), (0x42, true, 0), (0x43, false, 7), (0x44, true, 0xFF)] {
        apics.from_ioapic(pin(vector, 0, logical, dest));
        assert!(has(&apics, 0, vector));
    }
    message(&mut apics, 0, 0, 0x000C_4500);
    message(&mut apics, 0, 0, 0x4500);
    assert_eq!((apics[0].start, wakes(&mut apics)), (Start::Runs, alloc::vec![]));
}

#[test]
fn the_place_of_one_processor_stays_as_it_was() {
    let host = [0x1C3F_FFFF, 0x0B20_0800, 0xFFFF_FFFF, 0xFFFF_FFFF];
    let one = |leaf, sub| topology(leaf, sub, 0, 1, host);
    assert_eq!(one(1, 0), [host[0], 0x0800, host[2], !(1 << 28)]);
    assert_eq!(one(4, 0)[0], 0x3FFF);
    assert_eq!(one(0xB, 0), [host[0], 1, host[2], 0]);
    assert_eq!(one(0xB, 1), [host[0], 0, host[2], 0]);
    assert_eq!(one(0x8000_0001, 0)[2], !2);
    assert_eq!(one(0x8000_0008, 0)[2], 0);
    assert_eq!(one(0x8000_001E, 0), [0; 4]);
    assert_eq!(one(7, 0), host);
}

#[test]
fn two_processors_are_two_cores_of_one_package() {
    let host = [0; 4];
    for id in 0..2 {
        let answer = |leaf, sub| topology(leaf, sub, id, 2, host);
        assert_eq!(answer(1, 0), [0, (id as u32) << 24 | 2 << 16, 0, 1 << 28]);
        assert_eq!(answer(0xB, 0), [0, 1, 1 << 8, id as u32], "one thread for each core");
        assert_eq!(answer(0xB, 1), [3, 2, 2 << 8 | 1, id as u32]);
        assert_eq!(answer(0x8000_0001, 0)[2], 2);
        assert_eq!(answer(0x8000_0008, 0)[2], 1 | 1 << 12);
    }
}
