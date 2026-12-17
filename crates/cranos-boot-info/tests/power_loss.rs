use std::cell::RefCell;

use cranos_boot_info::digest::sha256;
use cranos_boot_info::slots::{
    BootUpdate, Candidate, Image, MIN_IMAGE, Stable, TrialFile, newest_first,
};

struct FailingTrialFile<'a> {
    buf: &'a RefCell<Vec<u8>>,
    pos: usize,
    fail_on: FailMode,
}

#[derive(Clone, Copy)]
enum FailMode {
    TruncateWrite(usize),
    FailFlush,
    FailClose,
    CorruptByte(usize, u8),
}

impl TrialFile for FailingTrialFile<'_> {
    fn seek(&mut self, offset: usize) -> Option<()> {
        self.pos = offset;
        Some(())
    }

    fn write(&mut self, count: &[u8]) -> Option<usize> {
        let mut buf = self.buf.borrow_mut();
        match self.fail_on {
            FailMode::TruncateWrite(n) => {
                let take = n.min(count.len());
                for i in 0..take {
                    if self.pos + i < buf.len() {
                        buf[self.pos + i] = count[i];
                    }
                }
                None
            }
            FailMode::CorruptByte(idx, xor) => {
                for (i, &b) in count.iter().enumerate() {
                    if self.pos + i < buf.len() {
                        buf[self.pos + i] = b;
                    }
                }
                if idx < buf.len() {
                    buf[idx] ^= xor;
                }
                Some(count.len())
            }
            FailMode::FailFlush | FailMode::FailClose => {
                for (i, &b) in count.iter().enumerate() {
                    if self.pos + i < buf.len() {
                        buf[self.pos + i] = b;
                    }
                }
                Some(count.len())
            }
        }
    }

    fn flush(&mut self) -> Option<()> {
        if matches!(self.fail_on, FailMode::FailFlush) {
            None
        } else {
            Some(())
        }
    }

    fn close(self) -> Option<()> {
        if matches!(self.fail_on, FailMode::FailClose) {
            None
        } else {
            Some(())
        }
    }
}

#[test]
fn hundred_simulated_power_loss_interrupted_kernel_slot_writes_preserve_last_known_good_stable() {
    // Track two rotating Stable banks (STABLE0.MET / STABLE1.MET) across 100 power-loss cases.
    let mut bank_bytes: [Option<Vec<u8>>; 2] = [None, None];
    let mut last_good = Stable {
        generation: 1,
        image: Image {
            size: MIN_IMAGE + 4096,
            hash: sha256(b"stable-gen-1"),
        },
    };
    bank_bytes[0] = Some(last_good.encode().to_vec());
    let mut active_bank = 0usize;

    for case in 0..100usize {
        let inactive = 1 - active_bank;
        let next = Stable {
            generation: last_good.generation + 1,
            image: Image {
                size: MIN_IMAGE + 4096 + case * 16,
                hash: sha256(&case.to_le_bytes()),
            },
        };
        let encoded = next.encode();

        // Simulate power cut at every byte boundary (0..Stable::LEN) or single-bit corruption
        // on the inactive bank while active bank remains untouched.
        if case < Stable::LEN {
            bank_bytes[inactive] = Some(encoded[..case].to_vec());
        } else {
            let mut flipped = encoded.to_vec();
            let bit_idx = (case * 7) % Stable::LEN;
            flipped[bit_idx] ^= 1u8 << (case % 8);
            bank_bytes[inactive] = Some(flipped);
        }

        // Bootloader bank selection must ALWAYS recover the intact last-known-good Stable bank.
        let decoded = [
            bank_bytes[0].as_deref().and_then(Stable::decode),
            bank_bytes[1].as_deref().and_then(Stable::decode),
        ];
        let best_idx = newest_first(&decoded)[0];
        assert_eq!(best_idx, active_bank, "case={case}");
        assert_eq!(decoded[best_idx], Some(last_good), "case={case}");

        // Also simulate interrupted mirrored Candidate trial-decrement writes (tries=2/2):
        // every torn write / flush failure / close failure / readback corruption MUST fail closed
        // (`consume` returns `None`) and NEVER grant a promotion or extra tries!
        let cand_hash = sha256(&format!("cand-{case}").into_bytes());
        let mut raw_meta = format!(
            "tries=2/2\npromoted=0\nsize={}\nsha256={}\n",
            MIN_IMAGE + 8192,
            cand_hash.iter().map(|b| format!("{b:02x}")).collect::<String>()
        )
        .into_bytes();
        let cand = Candidate::decode(&raw_meta).unwrap();
        let disk_copy = RefCell::new(raw_meta.clone());
        let fail_mode = match case % 5 {
            0 => FailMode::TruncateWrite(0),
            1 => FailMode::TruncateWrite(1), // torn "1/2" mirrored digits!
            2 => FailMode::FailFlush,
            3 => FailMode::FailClose,
            _ => FailMode::CorruptByte(raw_meta.len() - 4, 0x01),
        };
        let mut work_raw = raw_meta.clone();
        let res = cand.consume(
            &mut work_raw,
            FailingTrialFile {
                buf: &disk_copy,
                pos: 0,
                fail_on: fail_mode,
            },
            |out| {
                let disk = disk_copy.borrow();
                out[..disk.len()].copy_from_slice(&disk);
                Some(disk.len())
            },
        );
        assert!(res.is_none(), "interrupted debit must fail closed (case={case})");
        if matches!(fail_mode, FailMode::TruncateWrite(1)) {
            // Torn mirrored digits ("1/2") must fail Candidate::decode completely!
            assert!(Candidate::decode(&disk_copy.borrow()).is_none());
        }
        // An unbooted or corrupted candidate can never promote.
        let boot_id = BootUpdate::verified(last_good.generation, last_good.image.hash);
        assert!(!boot_id.can_promote(Some(&boot_id), &raw_meta, cand.image));
        raw_meta.clear();

        // Advance cleanly every 10 cases to exercise 10 consecutive alternating-bank promotions.
        if case % 10 == 9 {
            bank_bytes[inactive] = Some(encoded.to_vec());
            let after = [
                bank_bytes[0].as_deref().and_then(Stable::decode),
                bank_bytes[1].as_deref().and_then(Stable::decode),
            ];
            let winner = newest_first(&after)[0];
            assert_eq!(winner, inactive);
            assert_eq!(after[winner], Some(next));
            active_bank = inactive;
            last_good = next;
        }
    }
    assert_eq!(last_good.generation, 11);
}
