//! The local interrupt controllers of all processors of a guest with a PC firmware (#415 point 133).
//!
//! One lock covers all of them together with the devices of the guest. The processor that holds the lock puts
//! an interrupt into the controller of each wanted processor. [`Apics::take_wakes`] then names the other ones,
//! and the caller wakes them after it gave the lock back.

use alloc::vec::Vec;

use crate::ioapic::IoapicDelivery;
use crate::virtual_pci::MsiDelivery;
use crate::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, IpiDest, VirtualLapic, pci_msi_ipi_dest,
};

const APIC_PAGE: u64 = 0xFEE0_0000;
const APIC_BASE_FIRST: u64 = 1 << 8;
const LOWEST_PRIORITY: u8 = 1;

/// The part of a processor that tells if it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// INIT stopped the processor, or it did not run yet. Only the start message ends this.
    Waits,
    /// The start message came. The processor begins in the page with this number.
    At(u8),
    Runs,
}

/// The interrupt controller of one processor.
#[derive(Clone, Debug)]
pub struct Apic {
    pub lapic: VirtualLapic,
    /// The interrupts that wait for the processor.
    pub irr: [u64; 4],
    pub nmi: bool,
    pub base: u64,
    pub start: Start,
}

impl Apic {
    fn raise(&mut self, vector: u8) -> bool {
        let (word, bit) = (usize::from(vector >> 6), 1u64 << (vector & 63));
        let is_new = self.irr[word] & bit == 0;
        self.irr[word] |= bit;
        is_new
    }
}

pub struct Apics {
    all: Vec<Apic>,
    tsc_hz: u64,
    me: usize,
    wakes: u32,
}

impl core::ops::Index<usize> for Apics {
    type Output = Apic;
    fn index(&self, id: usize) -> &Apic {
        &self.all[id]
    }
}

impl core::ops::IndexMut<usize> for Apics {
    fn index_mut(&mut self, id: usize) -> &mut Apic {
        &mut self.all[id]
    }
}

impl Apics {
    /// The state after the power-on: the first processor runs, and the other ones wait for a message.
    pub fn new(count: usize, tsc_hz: u64) -> Self {
        let one = |id: usize| Apic {
            lapic: VirtualLapic::for_pc_firmware(id as u8, tsc_hz),
            irr: [0; 4],
            nmi: false,
            base: APIC_PAGE | APIC_BASE_EN | if id == 0 { APIC_BASE_FIRST } else { 0 },
            start: if id == 0 { Start::Runs } else { Start::Waits },
        };
        let n = count.max(1);
        let mut all = Vec::with_capacity(n);
        for id in 0..n {
            all.push(one(id));
        }
        Self {
            all,
            tsc_hz,
            me: 0,
            wakes: 0,
        }
    }

    pub fn count(&self) -> usize {
        self.all.len()
    }

    /// The processor `id` holds the lock from now on.
    pub fn set_holder(&mut self, id: usize) {
        self.me = id;
    }

    /// A processor must look at its controller or at the state of the guest.
    pub fn wake(&mut self, id: usize) {
        self.wakes |= 1 << id;
    }

    pub fn wake_all(&mut self) {
        self.wakes |= (1 << self.all.len()) - 1;
    }

    /// The other processors that have something new. The caller wakes them after it gave the lock back.
    pub fn take_wakes(&mut self) -> impl Iterator<Item = usize> + Clone + use<> {
        let wakes = core::mem::take(&mut self.wakes) & !(1 << self.me);
        (0..u32::BITS as usize).filter(move |id| wakes & (1 << id) != 0)
    }

    pub fn raise(&mut self, id: usize, vector: u8) {
        if self.all[id].raise(vector) {
            self.wake(id);
        }
    }

    fn raise_all(&mut self, vector: u8, wants: impl Fn(&VirtualLapic) -> bool) -> bool {
        let mut found = false;
        for id in 0..self.all.len() {
            if wants(&self.all[id].lapic) {
                self.raise(id, vector);
                found = true;
            }
        }
        found
    }

    fn raise_one(&mut self, vector: u8, wants: impl Fn(&VirtualLapic) -> bool) -> bool {
        let all = 0..self.all.len();
        let one = core::iter::once(self.me)
            .chain(all)
            .find(|&id| wants(&self.all[id].lapic));
        one.is_some_and(|id| {
            self.raise(id, vector);
            true
        })
    }

    /// The message of a processor to other ones or to itself.
    pub fn send(&mut self, action: IcrAction) {
        let sender = self.me as u8;
        let mut others = |dest: IpiDest, change: &mut dyn FnMut(&mut Apic)| {
            for id in 0..self.all.len() {
                if id != usize::from(sender) && self.all[id].lapic.matches_dest(dest, sender) {
                    change(&mut self.all[id]);
                    self.wakes |= 1 << id;
                }
            }
        };
        match action {
            IcrAction::None => {}
            IcrAction::Fixed { dest, vector } => {
                self.raise_all(vector, |lapic| lapic.matches_dest(dest, sender));
            }
            IcrAction::Nmi { dest } => others(dest, &mut |apic| apic.nmi = true),
            IcrAction::Init { dest } => {
                let tsc_hz = self.tsc_hz;
                // The processor keeps its number and the place of its controller.
                others(dest, &mut |apic| {
                    let mut lapic = VirtualLapic::for_pc_firmware(apic.lapic.apic_id(), tsc_hz);
                    lapic.set_x2apic(apic.base & APIC_BASE_EXTD != 0);
                    *apic = Apic {
                        lapic,
                        irr: [0; 4],
                        nmi: false,
                        base: apic.base,
                        start: Start::Waits,
                    };
                });
            }
            // A second start message finds a processor that runs already.
            IcrAction::Sipi { dest, vector } => others(dest, &mut |apic| {
                if apic.start == Start::Waits {
                    apic.start = Start::At(vector);
                }
            }),
        }
    }

    /// An interrupt of the common controller. The old firmware sets no place for some of them, so the first
    /// processor takes them.
    pub fn from_ioapic(&mut self, from: IoapicDelivery) {
        let x2apic = self.all[0].base & APIC_BASE_EXTD != 0;
        let dest = pci_msi_ipi_dest(from.dest_id, from.dest_logical, x2apic);
        let wants = |lapic: &VirtualLapic| lapic.matches_dest(dest, u8::MAX);
        let found = if from.delivery_mode == LOWEST_PRIORITY {
            self.raise_one(from.vector, wants)
        } else {
            self.raise_all(from.vector, wants)
        };
        if !found {
            self.raise(0, from.vector);
        }
    }

    /// An interrupt that a device sends itself. Returns `false` when no processor has the wanted number.
    pub fn from_msi(&mut self, from: MsiDelivery) -> bool {
        let x2apic = self.all[0].base & APIC_BASE_EXTD != 0;
        let dest = pci_msi_ipi_dest(from.dest_apic_id, from.dest_logical, x2apic);
        let wants = |lapic: &VirtualLapic| lapic.matches_dest(dest, u8::MAX);
        if from.delivery_mode == LOWEST_PRIORITY {
            self.raise_one(from.vector, wants)
        } else {
            self.raise_all(from.vector, wants)
        }
    }
}

/// What a processor of a guest with `count` processors tells about its place, for the leaves of `CPUID` in which
/// the answer of the real processor would be wrong. The guest has one package with `count` cores.
pub fn topology(leaf: u32, sub: u32, id: usize, count: usize, host: [u32; 4]) -> [u32; 4] {
    let (id, count) = (id as u32, count as u32);
    let one = count == 1;
    let [mut a, mut b, mut c, mut d] = host;
    match leaf {
        1 => {
            b = b & 0xFFFF | if one { 0 } else { id << 24 | count << 16 };
            d = d & !(1 << 28) | if one { 0 } else { 1 << 28 };
        }
        // The numbers of processors that share a cache and that lie in the package.
        4 | 0x8000_001D => a &= 0x3FFF,
        0xB | 0x1F if one => (b, d) = ((sub == 0) as u32, 0),
        0xB | 0x1F => {
            (a, b, c, d) = crate::vlapic::cpuid_x2apic_topology_leaf(sub, id as u8, count as u8)
        }
        // Bit 1 tells that the processors of the package are cores and no threads.
        0x8000_0001 if !one => c |= 1 << 1,
        0x8000_0001 => c &= !(1 << 1),
        0x8000_0008 => {
            c = if one {
                0
            } else {
                (count - 1) | count.next_power_of_two().ilog2() << 12
            }
        }
        0x8000_001E => [a, b, c, d] = [0; 4],
        _ => {}
    }
    [a, b, c, d]
}

#[cfg(test)]
#[path = "tests/guest_apics_tests.rs"]
mod tests;
