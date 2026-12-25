//! The variable of the firmware as a loader sees it.

use cranos_boot_info::board_key::{
    ATTRIBUTES, BUFFER, BoardKey, Found, Id, LEN, Retired, Secret, Variable, mix, obtain, retire,
};

#[derive(Default)]
struct Firmware {
    variable: Option<(Vec<u8>, u32)>,
    writes: u32,
    refuses: bool,
    /// The firmware says yes and keeps other bytes.
    forgets: bool,
    silent: bool,
}

impl Variable for Firmware {
    fn read(&mut self, out: &mut [u8; BUFFER]) -> Found {
        match &self.variable {
            _ if self.silent => Found::Unknown,
            None => Found::Nothing,
            Some((data, _)) if data.len() > BUFFER => Found::Unknown,
            Some((data, attributes)) => {
                out[..data.len()].copy_from_slice(data);
                Found::Variable(data.len(), *attributes)
            }
        }
    }

    fn write(&mut self, data: &[u8; LEN]) -> bool {
        self.writes += 1;
        if self.refuses {
            return false;
        }
        let mut data = data.to_vec();
        data[30] ^= u8::from(self.forgets);
        self.variable = Some((data, ATTRIBUTES));
        true
    }
}

impl Firmware {
    /// One start of the computer. `seed` makes the random bytes.
    fn start(&mut self, retired: &[Retired], seed: u8) -> Option<(Id, Secret)> {
        obtain(self, retired, || Some(([seed; 32], [seed + 100; 32]))).take()
    }
}

#[test]
fn a_computer_makes_its_key_once() {
    let mut firmware = Firmware::default();
    let first = firmware.start(&[], 1).unwrap();
    assert_eq!(first, ([1; 16], [101; 32]));
    for seed in 2..5 {
        assert_eq!(firmware.start(&[], seed), Some(first));
    }
    assert_eq!(firmware.writes, 1);
}

#[test]
fn an_erase_takes_one_new_key_and_not_one_for_each_start() {
    let mut firmware = Firmware::default();
    let (id, key) = firmware.start(&[], 1).unwrap();
    let file = [retire(&[9; 16]), retire(&id)];
    let new = firmware.start(&file, 2).unwrap();
    assert!(new.0 != id && new.1 != key);
    // The file stays on the disk.
    assert_eq!(firmware.start(&file, 3), Some(new));
    assert_eq!(firmware.writes, 2);
    // Another file and the file of another computer change nothing.
    for other in [*b"text of another program!", retire(&[9; 16])] {
        assert_eq!(firmware.start(&[other], 4), Some(new));
    }
    assert_eq!(firmware.writes, 2);
}

#[test]
fn a_firmware_that_does_not_keep_the_key_gives_none() {
    for firmware in [Firmware { refuses: true, ..Default::default() }, Firmware { forgets: true, ..Default::default() }] {
        let mut firmware = firmware;
        assert_eq!(firmware.start(&[], 1), None);
        assert_eq!(firmware.writes, 1);
    }
    let mut firmware = Firmware::default();
    assert!(obtain(&mut firmware, &[], || None).take().is_none());
    firmware.silent = true;
    assert_eq!(firmware.start(&[], 1), None);
    assert_eq!(firmware.writes, 0);
}

#[test]
fn a_variable_that_cranos_did_not_make_stays() {
    let mut firmware = Firmware::default();
    firmware.start(&[], 1).unwrap();
    let (good, _) = firmware.variable.clone().unwrap();
    let mut damaged = good.clone();
    damaged[40] ^= 1;
    let long = [good.clone(), vec![0; 9]].concat();
    let open_for_all = ATTRIBUTES | 4;
    for (data, attributes) in [
        (damaged, ATTRIBUTES),
        (good.clone(), open_for_all),
        (good[..LEN - 1].to_vec(), ATTRIBUTES),
        (Vec::new(), ATTRIBUTES),
        (long, ATTRIBUTES),
        (b"another system".to_vec(), ATTRIBUTES),
    ] {
        let mut firmware = Firmware { variable: Some((data.clone(), attributes)), ..Default::default() };
        // Also the request for another key does not touch it.
        assert_eq!(firmware.start(&[retire(&[1; 16])], 2), None);
        assert_eq!((firmware.writes, firmware.variable), (0, Some((data, attributes))));
    }
}

#[test]
fn the_kernel_takes_the_key_once() {
    let mut place = BoardKey::NONE;
    obtain(&mut Firmware::default(), &[], || Some(([1; 32], [2; 32]))).move_to(&mut place);
    assert_eq!(place.take(), Some(([1; 16], [2; 32])));
    assert_eq!(place.take(), None);
    // SAFETY: the structure has only numbers and no gaps.
    let left = unsafe { core::slice::from_raw_parts((&raw const place).cast::<u8>(), size_of::<BoardKey>()) };
    assert!(!left.windows(4).any(|part| part == [2; 4]));
}

#[test]
fn a_source_that_repeats_itself_makes_no_key() {
    let good: [u64; 8] = core::array::from_fn(|at| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(at as u64 + 1));
    let firmware: [u8; 64] = core::array::from_fn(|at| (at * 37 + 11) as u8);
    let times: [u64; 32] = core::array::from_fn(|at| 1000 * at as u64 + (at as u64 * at as u64) % 7);
    let made = mix(Some(good), Some(&firmware), &times).unwrap();
    assert_ne!(made.0, made.1);
    // Each source changes the result.
    let mut later = times;
    later[31] += 1;
    for other in [mix(Some(good), None, &times), mix(None, Some(&firmware), &times), mix(Some(good), Some(&firmware), &later)] {
        assert_ne!(other.unwrap(), made);
    }
    let even: [u64; 32] = core::array::from_fn(|at| 1000 * at as u64);
    for refused in [
        mix(None, None, &times),
        mix(Some([7; 8]), None, &times),
        mix(Some([u64::MAX; 8]), Some(&firmware), &times),
        mix(Some(good), Some(&[0; 64]), &times),
        // No wait has a length of its own, so the counter does not run.
        mix(Some(good), Some(&firmware), &even),
    ] {
        assert!(refused.is_none());
    }
}
