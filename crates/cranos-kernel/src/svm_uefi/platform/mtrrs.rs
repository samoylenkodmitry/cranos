use cranos_runtime::win_snapshot::{BinReader, BinWriter};

pub(in crate::svm_uefi) struct ShadowMtrrs {
    pub(in crate::svm_uefi) def_type: u64,
    pub(in crate::svm_uefi) var_base: [u64; 8],
    pub(in crate::svm_uefi) var_mask: [u64; 8],
    pub(in crate::svm_uefi) fixed: [u64; 11],
}

impl ShadowMtrrs {
    pub(in crate::svm_uefi) fn new() -> Self {
        Self {
            def_type: 0xC06, // MTRR enabled + fixed enabled + default WB
            var_base: [0; 8],
            var_mask: [0; 8],
            fixed: [0x0606_0606_0606_0606; 11],
        }
    }

    pub(in crate::svm_uefi) fn save(&self, out: &mut BinWriter) {
        let ranges = self
            .var_base
            .iter()
            .chain(&self.var_mask)
            .chain(&self.fixed);
        for &value in core::iter::once(&self.def_type).chain(ranges) {
            out.put_u64(value);
        }
    }

    pub(in crate::svm_uefi) fn load(
        &mut self,
        from: &mut BinReader<'_>,
    ) -> Result<(), &'static str> {
        let ranges = self
            .var_base
            .iter_mut()
            .chain(&mut self.var_mask)
            .chain(&mut self.fixed);
        for value in core::iter::once(&mut self.def_type).chain(ranges) {
            *value = from.take_u64()?;
        }
        Ok(())
    }

    pub(in crate::svm_uefi) fn fixed_idx(msr: u32) -> Option<usize> {
        match msr {
            0x250 => Some(0),
            0x258 => Some(1),
            0x259 => Some(2),
            0x268..=0x26F => Some(3 + (msr - 0x268) as usize),
            _ => None,
        }
    }

    pub(in crate::svm_uefi) fn read(&self, msr: u32) -> Option<u64> {
        match msr {
            0x00FE => Some(0x0508), // 8 variable MTRRs, fixed supported, WC supported
            0x02FF => Some(self.def_type),
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    Some(self.var_base[idx])
                } else {
                    Some(self.var_mask[idx])
                }
            }
            _ => Self::fixed_idx(msr).map(|i| self.fixed[i]),
        }
    }

    pub(in crate::svm_uefi) fn write(&mut self, msr: u32, val: u64) -> bool {
        match msr {
            0x02FF => {
                self.def_type = val;
                true
            }
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    self.var_base[idx] = val;
                } else {
                    self.var_mask[idx] = val;
                }
                true
            }
            _ => {
                if let Some(i) = Self::fixed_idx(msr) {
                    self.fixed[i] = val;
                    true
                } else {
                    false
                }
            }
        }
    }
}
