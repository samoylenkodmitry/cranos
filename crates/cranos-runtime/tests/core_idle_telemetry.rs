use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::core_idle::{
    CoreIdleSample, HwClockState, append_core_idle_array_into,
    append_core_idle_field_to_json_object, pack_hw_clock_state, tsc_ticks_to_us,
    unpack_hw_clock_state,
};

struct CountingAlloc;

thread_local! {
    static COUNT_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ENABLED.with(|en| {
            if en.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<F: FnOnce()>(f: F) -> (usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNT_ENABLED.with(|en| en.set(true));
    f();
    COUNT_ENABLED.with(|en| en.set(false));
    (ALLOC_CALLS.with(Cell::get), ALLOC_BYTES.with(Cell::get))
}

struct JsonValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonValidator<'a> {
    fn validate(s: &'a str) -> Result<(), String> {
        let mut p = Self {
            bytes: s.as_bytes(),
            pos: 0,
        };
        p.ws();
        p.value()?;
        p.ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at {}", p.pos));
        }
        Ok(())
    }

    fn ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn value(&mut self) -> Result<(), String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string(),
            Some(b't') => self.lit(b"true"),
            Some(b'f') => self.lit(b"false"),
            Some(b'n') => self.lit(b"null"),
            Some(b'0'..=b'9' | b'-') => self.number(),
            other => Err(format!("unexpected {:?} at {}", other, self.pos)),
        }
    }

    fn lit(&mut self, kw: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", kw, self.pos))
        }
    }

    fn string(&mut self) -> Result<(), String> {
        self.pos += 1;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'"' => {
                    self.pos += 1;
                    return Ok(());
                }
                b'\\' => self.pos += 2,
                0..=0x1F => return Err(format!("control byte at {}", self.pos)),
                _ => self.pos += 1,
            }
        }
        Err("unterminated string".into())
    }

    fn number(&mut self) -> Result<(), String> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("invalid number at {}", self.pos));
        }
        Ok(())
    }

    fn array(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.value()?;
            self.ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                other => {
                    return Err(format!(
                        "array expected , or ] got {:?} at {}",
                        other, self.pos
                    ));
                }
            }
        }
    }

    fn object(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return Err(format!("object key must be string at {}", self.pos));
            }
            self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected : at {}", self.pos));
            }
            self.pos += 1;
            self.value()?;
            self.ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                other => {
                    return Err(format!(
                        "object expected , or }} got {:?} at {}",
                        other, self.pos
                    ));
                }
            }
        }
    }
}

#[test]
fn hw_clock_state_pack_and_unpack_round_trip() {
    assert_eq!(unpack_hw_clock_state(0), None);
    for ctl in 0u8..=7 {
        for sts in 0u8..=7 {
            for cpb_dis in [false, true] {
                let packed = pack_hw_clock_state(ctl, sts, cpb_dis);
                assert_eq!(
                    unpack_hw_clock_state(packed),
                    Some(HwClockState {
                        pstate_ctl: ctl,
                        pstate_sts: sts,
                        cpb_dis,
                    })
                );
            }
        }
    }
    assert_eq!(
        unpack_hw_clock_state(pack_hw_clock_state(0xFD, 0xFA, true)),
        Some(HwClockState {
            pstate_ctl: 5,
            pstate_sts: 2,
            cpb_dis: true,
        })
    );
}

#[test]
fn tsc_ticks_to_us_handles_zero_and_large_counts_without_overflow() {
    assert_eq!(tsc_ticks_to_us(123_456, 0), 0);
    assert_eq!(tsc_ticks_to_us(3_500_000_000, 3_500_000_000), 1_000_000);
    assert_eq!(
        tsc_ticks_to_us(u64::MAX, 3_500_000_000),
        ((u64::MAX as u128 * 1_000_000) / 3_500_000_000) as u64
    );
    assert_eq!(tsc_ticks_to_us(u64::MAX, 1), u64::MAX);
}

#[test]
fn core_idle_json_injection_preserves_prefix_and_matches_32_thread_layout() {
    let mut samples = Vec::new();
    for i in 0u8..32 {
        let primary = i < 16;
        let asleep_now = i > 0;
        samples.push(CoreIdleSample {
            id: i,
            apic_id: u32::from(i),
            primary,
            asleep_now,
            current_sleep_us: if asleep_now {
                60_000_000 + u64::from(i)
            } else {
                0
            },
            sleep_returns: if primary { 100 + u64::from(i) } else { 0 },
            sleep_us: if primary {
                50_000_000 + u64::from(i)
            } else {
                0
            },
            hw_clock: if i < 31 {
                Some(HwClockState {
                    pstate_ctl: 2,
                    pstate_sts: 2,
                    cpb_dis: true,
                })
            } else {
                None
            },
        });
    }

    let canary = count_allocs(|| {
        let bx = core::hint::black_box(Box::new([0xA5u8; 64]));
        core::hint::black_box(&bx);
        drop(core::hint::black_box(bx));
    });
    assert!(
        canary.0 >= 1 && canary.1 >= 64,
        "counting allocator canary failed"
    );

    let mut json = String::with_capacity(8192);
    json.push_str("{\"vendor\":\"AuthenticAMD\",\"probe_runs\":19}\n");
    let (allocs, bytes) = count_allocs(|| {
        append_core_idle_field_to_json_object(&mut json, &samples);
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "pre-sized injection must allocate 0"
    );
    assert!(json.starts_with("{\"vendor\":\"AuthenticAMD\",\"probe_runs\":19,\"core_idle\":["));
    assert!(json.ends_with("]}\n"));
    assert_eq!(JsonValidator::validate(&json), Ok(()));
    assert!(json.contains(
        "{\"id\":0,\"apic\":0,\"primary\":true,\"asleep_now\":false,\"current_sleep_us\":0,\"sleep_returns\":100,\"sleep_us\":50000000,\"pstate_ctl\":2,\"pstate_sts\":2,\"cpb_dis\":1}"
    ));
    assert!(json.contains(
        "{\"id\":16,\"apic\":16,\"primary\":false,\"asleep_now\":true,\"current_sleep_us\":60000016,\"sleep_returns\":0,\"sleep_us\":0,\"pstate_ctl\":2,\"pstate_sts\":2,\"cpb_dis\":1}"
    ));
    assert!(json.contains(
        "{\"id\":31,\"apic\":31,\"primary\":false,\"asleep_now\":true,\"current_sleep_us\":60000031,\"sleep_returns\":0,\"sleep_us\":0,\"pstate_ctl\":null,\"pstate_sts\":null,\"cpb_dis\":null}"
    ));
    assert_eq!(json.matches("\"asleep_now\":").count(), 32);
    assert_eq!(json.matches("\"sleep_returns\":").count(), 32);

    let mut empty_obj = String::from("{}");
    append_core_idle_field_to_json_object(&mut empty_obj, &samples[..1]);
    assert_eq!(JsonValidator::validate(&empty_obj), Ok(()));
    assert!(empty_obj.starts_with("{\"core_idle\":[{\"id\":0,"));

    let mut not_obj = String::from("[]");
    append_core_idle_field_to_json_object(&mut not_obj, &samples[..1]);
    assert_eq!(not_obj, "[]");

    let mut prefix = String::with_capacity(512);
    prefix.push_str("{\"x\":");
    append_core_idle_array_into(&mut prefix, &samples[..2]);
    prefix.push('}');
    assert!(prefix.starts_with("{\"x\":["));
    assert_eq!(JsonValidator::validate(&prefix), Ok(()));
    assert_eq!(prefix.matches("\"apic\":").count(), 2);
}
