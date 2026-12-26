use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::bar1_console::{
    Bar1ConsoleLifecycle, Bar1ConsoleOverlap, ConsoleBar1Mapping, ConsoleGeometry, PanelSnapshot,
    ScreenInfoPlan, TU106_ZERO_FB_SHIFT_BYTES, classify_bar1_console_overlap, clip_bar1_row_words,
    grantable_bar1_excluding_console,
};
use cranos_runtime::battery_power_policy::{
    AcPowerPreferences, BATTERY_POLICY_ENCODED_LEN, BatteryCriticalMonitor,
    BatteryPowerAdaptationConfig, BatteryPowerPolicyConfig, BatteryPowerSelftestReport,
    ChargeGovernor, ChargeProfile, ChargeThresholds, CriticalBatteryAction,
    CriticalBatteryThresholds, EmergencyShutdownMode, LidClosePolicy, LidCloseStateMachine,
    PowerProfileArbiter, PowerSource,
};
use cranos_runtime::gpu_hal_arch::{
    ConstantBufferDesc, DependentQmdAction, DmaCopy2dDesc, DmaCopyDesc, DmaSemaphoreRelease,
    FixedPushbuf, GpfifoEntryFlags, GpuArch, HalError, Pcas2Action, PushbufDecoder, QmdDependent,
    QmdRelease0, QmdV03_00, QmdV03_00Spec, ReleaseMembar, SUBCH_COMPUTE, SUBCH_DMA_COPY,
    SemaphoreSize, decode_gpfifo_entry, encode_gpfifo_entry, self_check,
};
use cranos_runtime::time_sync_policy::{
    ClockGuardDecision, ClockSample, GuestClockMode, GuestClockState, PeerId, RtcHoldover,
    TIME_SYNC_ENCODED_LEN, TimeSyncArbiter, TimeSyncConfig, TimeSyncPolicy, run_selftest,
    run_selftest_into, status_json, write_status_json_into,
};
use cranos_runtime::usb_device_policy::{
    LockScreenUsbMode, MAX_ACTIVE_LEASES, MAX_TRUSTED_DEVICES, MAX_USB_DEVICES, PersistedUsbPolicy,
    PrivacySwitchState, TrustedUsbDevice, UsbAuthDecision, UsbDeviceClass, UsbDeviceDescriptor,
    UsbDeviceId, UsbDevicePolicy, UsbError, UsbHolder, decode_or_default, decode_policy,
    decode_policy_into,
};
use cranos_runtime::vlapic::{VcpuEntryAction, VcpuHltController, VirtualLapic};

struct CountingAlloc;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());
static TRACK_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_ZEROED_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_alloc(counter: &AtomicUsize) {
    if TRACK_ENABLED.load(Ordering::Relaxed)
        && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
    {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_CALLS);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_ZEROED_CALLS);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(&REALLOC_CALLS);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct TrackDrop;

impl Drop for TrackDrop {
    fn drop(&mut self) {
        TRACK_ENABLED.store(false, Ordering::Release);
        TRACK_THIS_THREAD.with(|c| c.set(false));
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TRACK_THIS_THREAD.with(|c| c.set(false));
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_ZEROED_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|c| c.set(true));
    TRACK_ENABLED.store(true, Ordering::Release);
    let _drop = TrackDrop;
    f();
    drop(_drop);
    (
        ALLOC_CALLS.load(Ordering::SeqCst),
        ALLOC_ZEROED_CALLS.load(Ordering::SeqCst),
        REALLOC_CALLS.load(Ordering::SeqCst),
    )
}

fn bench_gpu_hal_arch_20k() -> u64 {
    let mut cbufs = [None; 8];
    for (i, slot) in cbufs.iter_mut().enumerate() {
        *slot = Some(ConstantBufferDesc {
            gpu_va: 0x0010_2000_0000 + (i as u64) * 0x1000,
            size_bytes: 0x400 + (i as u32) * 0x40,
            invalidate: (i & 1) == 0,
        });
    }
    let spec = QmdV03_00Spec {
        arch: GpuArch::AdaSm89,
        binary_sm: Some(89),
        prog_va: 0x0010_1000_0100,
        code_size_bytes: 4096,
        grid: [16, 8, 2],
        block: [128, 2, 1],
        shared_mem_bytes: 32 * 1024,
        register_count: 64,
        local_mem_high_bytes: 1024,
        barrier_count: 2,
        constant_buffers: cbufs,
        release0: Some(QmdRelease0 {
            address: 0x0010_3000_0100,
            payload: 0xDEAD_BEEF_1234_5678,
            structure_size: SemaphoreSize::OneWord,
            membar: ReleaseMembar::FeSysmembar,
        }),
        dependent_qmd: Some(QmdDependent {
            next_qmd_va: 0x0010_4000_0200,
            action: DependentQmdAction::InvalidateCopySchedule,
            prefetch: true,
        }),
    };
    let mut pb = FixedPushbuf::<64>::new();
    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..20_000u64 {
        let qmd = QmdV03_00::encode(&spec).unwrap();
        let dec = qmd.decode();
        let cb = qmd.constant_buffer((step as usize) & 7).unwrap();
        acc = acc.wrapping_add(dec.prog_va ^ cb.gpu_va ^ u64::from(dec.cbuf_valid_mask));

        let words = pb
            .build(|b| {
                b.set_object(SUBCH_COMPUTE, 0xC9C0)?;
                b.invalidate_shader_caches(SUBCH_COMPUTE, 0x1011, false)?;
                b.send_pcas(SUBCH_COMPUTE, 0x0010_4000_0000, None)?;
                b.send_signaling_pcas2_b(SUBCH_COMPUTE, Pcas2Action::InvalidateCopySchedule)?;
                b.dma_copy_2d(
                    SUBCH_DMA_COPY,
                    &DmaCopy2dDesc {
                        src_va: 0x0010_5000_0000,
                        src_pitch: 8192,
                        dst_va: 0x0010_6000_0000,
                        dst_pitch: 8192,
                        line_length_in: 1920 * 4,
                        line_count: 64,
                        semaphore: Some(DmaSemaphoreRelease {
                            gpu_va: 0x0010_3000_0100,
                            payload: step as u32,
                        }),
                    },
                )
            })
            .unwrap();
        let mut pdec = PushbufDecoder::new(words);
        while let Some(pkt) = pdec.next_packet() {
            acc = acc.wrapping_add(pkt.unwrap().data.len() as u64);
        }
        let gp = encode_gpfifo_entry(
            0x0010_7000_0000,
            words.len() as u32,
            GpfifoEntryFlags::default(),
        )
        .unwrap();
        acc = acc.wrapping_add(decode_gpfifo_entry(gp).unwrap().cmd_va);
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_battery_power_policy_20k() -> u64 {
    let mut gov = ChargeGovernor::new(ChargeProfile::BalancedHealth).unwrap();
    let mut arb = PowerProfileArbiter::new(
        BatteryPowerAdaptationConfig::default(),
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    )
    .unwrap();
    let lid_pol = LidClosePolicy::default();
    let mut lid = LidCloseStateMachine::new();
    let mut crit = BatteryCriticalMonitor::new(
        CriticalBatteryThresholds::default(),
        EmergencyShutdownMode::SuspendS3,
    )
    .unwrap();
    let cfg = BatteryPowerPolicyConfig {
        generation: 42,
        charge_profile: ChargeProfile::StationaryDesk,
        ..BatteryPowerPolicyConfig::default()
    };
    let report = BatteryPowerSelftestReport {
        passed: true,
        charge_hysteresis_verified: true,
        boost_once_revert_verified: true,
        ac_dc_adaptation_verified: true,
        clamshell_unplug_suspend_verified: true,
        critical_flush_ladder_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok"),
    };

    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..20_000u64 {
        let ac = (step & 1) == 0;
        let pct = (step % 101) as u8;
        let c = gov.evaluate(ac, pct);
        let a = arb.evaluate(PowerSource::from_plugged(ac), step * 1_000, false);
        let l = lid.evaluate(
            (step & 3) != 0,
            PowerSource::from_plugged(ac),
            (step & 2) == 0,
            &lid_pol,
        );
        let cr = crit.evaluate(ac, pct);
        acc = acc.wrapping_add(
            u64::from(c.charge_enabled)
                + u64::from(a.display_refresh_hz)
                + u64::from(l.clamshell_active)
                + u64::from(!matches!(cr, CriticalBatteryAction::None)),
        );
        if (step & 3) == 0 {
            let enc = cfg.encode().unwrap();
            let dec = BatteryPowerPolicyConfig::decode(&enc).unwrap();
            let js = report.to_json();
            acc = acc.wrapping_add((enc.len() + js.len() + dec.generation as usize) as u64);
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_usb_device_policy_500() -> u64 {
    let mut pol = UsbDevicePolicy::new();
    pol.set_lock_mode(LockScreenUsbMode::AllowTrustedSerialWhileLocked);
    for i in 1..=16u16 {
        let mut serial = [0u8; 32];
        serial[0] = i as u8;
        serial[31] = (i.wrapping_mul(7)) as u8;
        pol.add_trusted_device(
            TrustedUsbDevice::new(0x2833, 0x1000 + i, serial, UsbDeviceClass::CameraUvc).unwrap(),
        )
        .unwrap();
    }
    let ids: [UsbDeviceId; 8] = core::array::from_fn(|i| UsbDeviceId::new((i + 1) as u32).unwrap());
    let mut descs: [UsbDeviceDescriptor; 8] = core::array::from_fn(|i| {
        let mut serial = [0u8; 32];
        serial[0] = (i + 1) as u8;
        serial[31] = (((i + 1) * 7) & 0xFF) as u8;
        UsbDeviceDescriptor {
            device_id: ids[i],
            vid: 0x2833,
            pid: 0x1000 + (i + 1) as u16,
            class: if i == 0 {
                UsbDeviceClass::CameraUvc
            } else if i == 1 {
                UsbDeviceClass::AudioClass
            } else {
                UsbDeviceClass::MassStorage
            },
            serial_hash: serial,
            has_serial: true,
            has_microphone: i == 1,
        }
    });

    let t0 = Instant::now();
    let mut acc = 0usize;
    for step in 0..500u64 {
        for (i, d) in descs.iter_mut().enumerate() {
            d.device_id = ids[i];
            let dec = pol.attach_device(*d, step * 10 + i as u64).unwrap();
            if dec == UsbAuthDecision::PendingUserApproval {
                pol.approve_device(d.device_id, false).unwrap();
            }
        }
        let mut lease_ids = [0u64; 6];
        for i in 2..8usize {
            let l = pol
                .claim_lease(ids[i], UsbHolder::Container(10 + i as u32), step)
                .unwrap();
            pol.verify_lease(l.lease_id, ids[i], UsbHolder::Container(10 + i as u32))
                .unwrap();
            lease_ids[i - 2] = l.lease_id;
        }
        acc = acc.wrapping_add(pol.attached_device_count() + pol.active_lease_count());
        let s1 = pol.set_lock_screen(true);
        let s2 = pol.set_lock_screen(false);
        let p1 = pol.set_privacy_switches(PrivacySwitchState {
            camera_kill_switch: true,
            mic_kill_switch: true,
        });
        let p2 = pol.set_privacy_switches(PrivacySwitchState::default());
        acc = acc.wrapping_add(
            s1.kept_authorized
                + s2.kept_authorized
                + p1.revoked_camera_leases
                + p2.revoked_mic_leases,
        );
        for &lid in &lease_ids {
            let _ = pol.release_lease(lid);
        }
        for &id in &ids {
            let _ = pol.detach_device(id);
        }
        let enc = pol.encode_policy();
        let dec = decode_policy(&enc).unwrap();
        acc = acc.wrapping_add(enc.len() + dec.trusted.len());
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_time_sync_policy_20k() -> u64 {
    let mut arb = TimeSyncArbiter::new(TimeSyncPolicy::default());
    let mut hold = RtcHoldover::new(25);
    let mut guest = GuestClockState::new(
        GuestClockMode::default(),
        1_767_225_500_000_000_000,
        1_000_000,
    );
    let cfg = TimeSyncConfig::default();
    let base_wall = 1_767_225_600_000i64;

    let t0 = Instant::now();
    let mut acc = 0i64;
    for step in 0..20_000u64 {
        for p in 1..=8u32 {
            arb.submit_sample(ClockSample {
                peer_id: PeerId(p),
                offset_ms: 120 + (p as i64) * 5,
                rtt_ms: 20 + p * 3,
                stratum: 2,
                received_mono_ms: step * 100,
            })
            .unwrap();
        }
        let dec = arb.evaluate(base_wall, step * 100 + 50);
        let comp = hold.compensate_elapsed_ms(16);
        let g = guest.advance(base_wall * 1_000_000, 16_000_000);
        acc = acc
            .wrapping_add(comp as i64)
            .wrapping_add(g.applied_wall_delta_ns)
            .wrapping_add(i64::from(matches!(
                dec,
                cranos_runtime::time_sync_policy::ClockGuardDecision::Slew { .. }
            )));
        if (step & 3) == 0 {
            let enc = cfg.encode();
            let d = TimeSyncConfig::decode(&enc).unwrap();
            let js = status_json(&arb, &hold, GuestClockMode::default());
            acc = acc.wrapping_add(
                (enc.len() + js.len() + d.rtc_drift_ppm.unsigned_abs() as usize) as i64,
            );
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_vlapic_100k() -> u64 {
    let mut lapic = VirtualLapic::new(0, 3_000_000_000);
    let mut hlt = VcpuHltController::new();
    let mut irr = [0u64; 4];
    lapic.set_x2apic(true);
    lapic.write32(0x0F0, 0x1FF, 0); // software enable
    lapic.write32(0x320, 0x0002_00EF, 0); // unmasked periodic timer vec 0xEF
    lapic.write32(0x380, 100_000, 0);

    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..100_000u64 {
        let tsc = step * 1_000;
        irr[3] |= 1u64 << 47; // vec 0xEF
        irr[1] |= 1u64 << 17; // vec 0x51
        let d = hlt.prepare_entry(&mut lapic, &mut irr, 0x202, 0, false);
        acc = acc.wrapping_add(u64::from(matches!(
            d,
            cranos_runtime::vlapic::VcpuEntryAction::Run { .. }
        )));
        // Masked IF fallback path exercising second check in prepare_entry.
        irr[2] |= 1u64 << 3;
        let _ = hlt.prepare_entry(&mut lapic, &mut irr, 0x002, 0, false);
        lapic.write32(0x0B0, 0, tsc); // EOI
        let msr_v = lapic.x2apic_read_msr(0x80A, tsc, &irr).unwrap_or(0);
        let mmio_v = lapic.read32(0x390, tsc, &irr);
        let _ = lapic.poll_timer(tsc.wrapping_mul(100));
        acc = acc.wrapping_add(msr_v ^ u64::from(mmio_v));
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_bar1_console_50k() -> u64 {
    let console = ConsoleGeometry {
        phys_base: 0xD000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let coords = console.sample_coords().unwrap();
    let mut pixels = [0u32; 16];
    let mut pre_m = [None; 16];
    let mut pre_p = [None; 16];
    let mut shifted_m = [None; 16];
    for i in 0..16usize {
        pixels[i] = 0xFF00_0000 + ((i as u32) * 0x0001_0307);
        if i >= 2 {
            pre_m[i] = Some(pixels[i].wrapping_sub(0x1111));
            shifted_m[i] = pre_m[i];
        }
        if i < 14 {
            pre_p[i] = Some(pixels[i].wrapping_add(0x2222));
        }
    }
    let snap = PanelSnapshot {
        coords,
        pixels,
        pre_minus_64k: pre_m,
        pre_plus_64k: pre_p,
    };
    let mut boot_params = [0u8; 64];
    let mut lifecycle = Bar1ConsoleLifecycle::new();

    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..50_000u64 {
        let chk = snap.evaluate(&pixels, &shifted_m);
        let ov = classify_bar1_console_overlap(console, 0xD000_0000, 256 << 20);
        let grant = grantable_bar1_excluding_console(
            Some((0x1_0000_0000..0x1_1000_0000, 0xD000_0000)),
            Some(console),
        )
        .unwrap();
        let plan =
            ScreenInfoPlan::from_console_and_bar1(console, 0x1_0000_0000, 0xD000_0000, 256 << 20)
                .unwrap();
        plan.write_into_boot_params(&mut boot_params).unwrap();
        let clip = clip_bar1_row_words(
            100,
            (step % 1080) as usize,
            1280,
            1920,
            TU106_ZERO_FB_SHIFT_BYTES,
        );
        let _ = lifecycle.begin_probe(step + 1);
        let _ = lifecycle.verify_service(
            step + 1,
            Some(0x1_0000_0000),
            Some((0x1_0000_0000..0x1_1000_0000, 0xD000_0000)),
            console.phys_base,
            plan.reserved_bytes,
            chk,
        );
        let _ = lifecycle.restore_host(true, false, true);
        acc = acc.wrapping_add(
            u64::from(chk.verified())
                + (ov as u64)
                + grant.1
                + clip.map_or(0, |c| c.len_pixels as u64)
                + u64::from(boot_params[0x0F]),
        );
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

#[test]
fn hotpath_benchmark_suite() {
    black_box(bench_bar1_console_50k());
    let hal = bench_gpu_hal_arch_20k();
    let bat = bench_battery_power_policy_20k();
    let usb = bench_usb_device_policy_500();
    let tim = bench_time_sync_policy_20k();
    let lap = bench_vlapic_100k();
    let bar = bench_bar1_console_50k();
    eprintln!(
        "BENCH_RESULT hal_20k_ns={hal} bat_20k_ns={bat} usb_500_ns={usb} tim_20k_ns={tim} lap_100k_ns={lap} bar_50k_ns={bar}"
    );
}

#[test]
fn zero_alloc_apis_benchmark_suite() {
    let mut pol = UsbDevicePolicy::new();
    pol.set_lock_mode(LockScreenUsbMode::AllowTrustedSerialWhileLocked);
    for i in 1..=16u16 {
        let mut serial = [0u8; 32];
        serial[0] = i as u8;
        serial[31] = (i.wrapping_mul(7)) as u8;
        pol.add_trusted_device(
            TrustedUsbDevice::new(0x2833, 0x1000 + i, serial, UsbDeviceClass::CameraUvc).unwrap(),
        )
        .unwrap();
    }
    let mut pol_str = String::with_capacity(2048);
    let mut pol_dec = PersistedUsbPolicy {
        lock_mode: LockScreenUsbMode::BlockAllNewUntilUnlock,
        privacy: PrivacySwitchState::default(),
        trusted: Vec::with_capacity(MAX_TRUSTED_DEVICES),
    };
    let cfg_bat = BatteryPowerPolicyConfig::default();
    let mut bat_bytes = Vec::with_capacity(BATTERY_POLICY_ENCODED_LEN);
    let mut bat_json = String::with_capacity(512);
    let bat_rep = BatteryPowerSelftestReport {
        passed: true,
        charge_hysteresis_verified: true,
        boost_once_revert_verified: true,
        ac_dc_adaptation_verified: true,
        clamshell_unplug_suspend_verified: true,
        critical_flush_ladder_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok"),
    };
    let arb = TimeSyncArbiter::new(TimeSyncPolicy::default());
    let hold = RtcHoldover::new(15);
    let cfg_tim = TimeSyncConfig::default();
    let mut tim_bytes = Vec::with_capacity(TIME_SYNC_ENCODED_LEN);
    let mut tim_json = String::with_capacity(768);

    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..500u32 {
        pol.encode_policy_into(&mut pol_str);
        decode_policy_into(&pol_str, &mut pol_dec).unwrap();
        acc = acc.wrapping_add(pol_str.len() + pol_dec.trusted.len());
    }
    let usb_zero_ns = t0.elapsed().as_nanos() as u64;

    let t1 = Instant::now();
    for _ in 0..5_000u32 {
        cfg_bat.encode_into(&mut bat_bytes).unwrap();
        bat_rep.write_json_into(&mut bat_json);
        cfg_tim.encode_into(&mut tim_bytes);
        write_status_json_into(&arb, &hold, GuestClockMode::default(), &mut tim_json);
        acc = acc.wrapping_add(bat_bytes.len() + bat_json.len() + tim_bytes.len() + tim_json.len());
    }
    let codec_json_zero_ns = t1.elapsed().as_nanos() as u64;
    black_box(acc);
    eprintln!(
        "BENCH_ZERO_ALLOC usb_500_into_ns={usb_zero_ns} codec_json_5k_ns={codec_json_zero_ns}"
    );
}

#[test]
fn gpu_hal_arch_bit_exact_qmd_zero_alloc_and_adversarial() {
    fn ref_set_bits(bytes: &mut [u8; 256], hi: usize, lo: usize, val: u64) {
        let width = hi - lo + 1;
        let mut v = if width >= 64 {
            val
        } else {
            val & ((1u64 << width) - 1)
        };
        let mut bit = lo;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit / 8;
            let bit_off = bit % 8;
            let take = rem.min(8 - bit_off);
            let mask = (((1u16 << take) - 1) << bit_off) as u8;
            bytes[byte_idx] = (bytes[byte_idx] & !mask) | (((v as u8) << bit_off) & mask);
            v >>= take;
            bit += take;
            rem -= take;
        }
    }

    fn ref_encode_qmd(spec: &QmdV03_00Spec) -> [u8; 256] {
        let classes = spec.arch.classes().unwrap();
        let limits = spec.arch.limits().unwrap();
        let mut out = [0u8; 256];
        let shmem_aligned = (spec.shared_mem_bytes + 127) & !127;
        let kib = if shmem_aligned <= 32 * 1024 {
            32
        } else if shmem_aligned <= 64 * 1024 {
            64
        } else {
            100
        };
        let smem_cfg = (kib / 4 + 1) as u64;
        let prefetch_blocks = (((spec.code_size_bytes.max(1) as u64 + 255) & !255) >> 8).min(0x1FF);

        ref_set_bits(&mut out, 133, 128, 0x3F);
        ref_set_bits(&mut out, 134, 134, 1);
        ref_set_bits(&mut out, 189, 189, 1);
        ref_set_bits(&mut out, 190, 190, 1);
        ref_set_bits(&mut out, 191, 191, 1);
        ref_set_bits(&mut out, 287, 256, (spec.prog_va >> 8) & 0xFFFF_FFFF);
        ref_set_bits(
            &mut out,
            369,
            368,
            if spec.release0.is_some() { 1 } else { 3 },
        );
        ref_set_bits(&mut out, 378, 378, 1);
        ref_set_bits(&mut out, 382, 382, 1);

        ref_set_bits(&mut out, 415, 384, spec.grid[0] as u64);
        ref_set_bits(&mut out, 431, 416, spec.grid[1] as u64);
        ref_set_bits(&mut out, 463, 448, spec.grid[2] as u64);
        ref_set_bits(&mut out, 607, 592, spec.block[0] as u64);
        ref_set_bits(&mut out, 623, 608, spec.block[1] as u64);
        ref_set_bits(&mut out, 639, 624, spec.block[2] as u64);

        ref_set_bits(&mut out, 561, 544, shmem_aligned as u64);
        ref_set_bits(&mut out, 567, 562, smem_cfg);
        ref_set_bits(
            &mut out,
            574,
            569,
            limits.max_sm_config_shared_mem_code as u64,
        );
        ref_set_bits(&mut out, 579, 576, classes.qmd_minor as u64);
        ref_set_bits(&mut out, 583, 580, classes.qmd_major as u64);
        ref_set_bits(&mut out, 656, 648, spec.register_count as u64);
        ref_set_bits(&mut out, 662, 657, smem_cfg);
        ref_set_bits(&mut out, 767, 763, (spec.barrier_count as u64).min(31));

        for (bank, slot) in spec.constant_buffers.iter().enumerate() {
            let Some(cb) = slot else { continue };
            ref_set_bits(&mut out, 640 + bank, 640 + bank, 1);
            let base = 1024 + bank * 64;
            ref_set_bits(&mut out, base + 31, base, cb.gpu_va & 0xFFFF_FFFF);
            ref_set_bits(&mut out, base + 48, base + 32, (cb.gpu_va >> 32) & 0x1_FFFF);
            ref_set_bits(&mut out, base + 50, base + 50, u64::from(cb.invalidate));
            ref_set_bits(
                &mut out,
                base + 63,
                base + 51,
                ((cb.size_bytes >> 4) & 0x1FFF) as u64,
            );
        }
        if let Some(rel) = spec.release0 {
            ref_set_bits(&mut out, 799, 768, rel.address & 0xFFFF_FFFF);
            ref_set_bits(&mut out, 807, 800, (rel.address >> 32) & 0xFF);
            ref_set_bits(&mut out, 819, 819, rel.membar as u64);
            ref_set_bits(&mut out, 823, 823, 1);
            ref_set_bits(&mut out, 831, 830, rel.structure_size as u64);
            ref_set_bits(&mut out, 863, 832, rel.payload & 0xFFFF_FFFF);
            ref_set_bits(&mut out, 895, 864, (rel.payload >> 32) & 0xFFFF_FFFF);
        }
        if let Some(dep) = spec.dependent_qmd {
            ref_set_bits(&mut out, 511, 480, (dep.next_qmd_va >> 8) & 0xFFFF_FFFF);
            ref_set_bits(&mut out, 512, 512, 1);
            ref_set_bits(&mut out, 515, 513, dep.action as u64);
            ref_set_bits(&mut out, 516, 516, u64::from(dep.prefetch));
        }
        ref_set_bits(&mut out, 1567, 1536, spec.prog_va & 0xFFFF_FFFF);
        ref_set_bits(&mut out, 1584, 1568, (spec.prog_va >> 32) & 0x1_FFFF);
        ref_set_bits(&mut out, 1623, 1600, spec.local_mem_high_bytes as u64);
        ref_set_bits(&mut out, 1640, 1632, (spec.prog_va >> 40) & 0x1FF);
        ref_set_bits(&mut out, 1649, 1641, prefetch_blocks);
        ref_set_bits(&mut out, 1651, 1650, 0);
        ref_set_bits(&mut out, 1663, 1656, classes.sass_version as u64);
        out
    }

    // Check set_bits/get_bits across unaligned, word-crossing, and full-64-bit fields.
    for lo in [0usize, 1, 7, 13, 32, 60, 63, 64, 65, 191, 500, 1980] {
        for width in [1usize, 5, 13, 32, 57, 64] {
            let hi = lo + width - 1;
            if hi >= 2048 {
                continue;
            }
            let val = 0xA55A_CAFE_DEAD_BEEFu64;
            let mut q = QmdV03_00::zeroed();
            let mut r = [0u8; 256];
            q.set_bits(hi, lo, val);
            ref_set_bits(&mut r, hi, lo, val);
            assert_eq!(q.bytes, r, "set_bits mismatch lo={lo} width={width}");
            let got = q.get_bits(hi, lo);
            let mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            assert_eq!(got, val & mask, "get_bits mismatch lo={lo} width={width}");
        }
    }

    // Verify 256-byte bit-for-bit QMD v03_00 parity across sm_86 + sm_89 and optional configurations.
    for arch in [GpuArch::AmpereSm86, GpuArch::AdaSm89] {
        let mut cbufs = [None; 8];
        for (i, slot) in cbufs.iter_mut().enumerate() {
            if (i & 1) == 0 {
                *slot = Some(ConstantBufferDesc {
                    gpu_va: 0x0001_2345_6789_0100 + ((i as u64) << 12),
                    size_bytes: 0x1_FF00,
                    invalidate: i == 0 || i == 6,
                });
            }
        }
        let spec_full = QmdV03_00Spec {
            arch,
            binary_sm: arch.sm_number(),
            prog_va: 0x0001_FFE0_1234_5600,
            code_size_bytes: 12_345,
            grid: [0x7FFF_FFFF, 65_535, 33],
            block: [64, 4, 4],
            shared_mem_bytes: 99 * 1024,
            register_count: 255,
            local_mem_high_bytes: 0x12_3450,
            barrier_count: 31,
            constant_buffers: cbufs,
            release0: Some(QmdRelease0 {
                address: 0x00FF_ABCD_1230,
                payload: 0x0123_4567_89AB_CDEF,
                structure_size: SemaphoreSize::FourWords,
                membar: ReleaseMembar::FeSysmembar,
            }),
            dependent_qmd: Some(QmdDependent {
                next_qmd_va: 0x00AB_CDEF_0100,
                action: DependentQmdAction::Schedule,
                prefetch: true,
            }),
        };
        let mut spec_min = QmdV03_00Spec::minimal(arch, 0x0010_0000_0100, [1, 1, 1], [32, 1, 1]);
        spec_min.barrier_count = 0;

        for spec in [spec_full, spec_min] {
            let q = QmdV03_00::encode(&spec).unwrap();
            let mut q2 = QmdV03_00::zeroed();
            q2.encode_into(&spec).unwrap();
            assert_eq!(q.bytes, q2.bytes);
            assert_eq!(q.bytes, ref_encode_qmd(&spec));
            let dec = q.decode();
            assert_eq!(dec.qmd_major, 3);
            assert_eq!(dec.prog_va, spec.prog_va);
            for (bank, expected_cb) in spec.constant_buffers.iter().enumerate() {
                assert_eq!(q.constant_buffer(bank), *expected_cb);
            }
        }
    }

    // Zero-alloc proof across HAL QMD + FixedPushbuf + Decoder + GPFIFO + self_check.
    let spec = QmdV03_00Spec::minimal(GpuArch::AdaSm89, 0x0010_0000_0100, [4, 2, 1], [128, 1, 1]);
    let mut qmd = QmdV03_00::zeroed();
    let mut pb = FixedPushbuf::<32>::new();
    let allocs = measure_allocs(|| {
        for _ in 0..500 {
            qmd.encode_into(&spec).unwrap();
            let _ = qmd.decode();
            let words = pb
                .build(|b| {
                    b.launch_qmd(SUBCH_COMPUTE, GpuArch::AdaSm89, 0x0010_4000_0000, true)?;
                    b.dma_copy(
                        SUBCH_DMA_COPY,
                        &DmaCopyDesc {
                            src_va: 0x0010_5000_0000,
                            dst_va: 0x0010_6000_0000,
                            len_bytes: 4096,
                            semaphore: None,
                        },
                    )
                })
                .unwrap();
            let mut pdec = PushbufDecoder::new(words);
            while let Some(pkt) = pdec.next_packet() {
                assert!(pkt.is_ok());
            }
            let gp = encode_gpfifo_entry(0x0010_7000_0000, 4, GpfifoEntryFlags::default()).unwrap();
            assert!(decode_gpfifo_entry(gp).is_ok());
        }
        assert!(self_check().unwrap().ok);
    });
    assert_eq!(allocs, (0, 0, 0), "gpu_hal_arch allocated: {allocs:?}");

    // Adversarial fail-closed HAL probes.
    let sm75 = QmdV03_00Spec::minimal(GpuArch::TuringSm75, 0x1000, [1, 1, 1], [32, 1, 1]);
    assert!(matches!(
        QmdV03_00::encode(&sm75),
        Err(HalError::IncompatibleQmdArch { .. })
    ));
    let mut overlapping_dma = pb.build(|b| {
        b.dma_copy(
            SUBCH_DMA_COPY,
            &DmaCopyDesc {
                src_va: 0x10_0000,
                dst_va: 0x10_0100,
                len_bytes: 512,
                semaphore: None,
            },
        )
    });
    assert!(matches!(
        overlapping_dma,
        Err(HalError::InvalidDmaRange { .. })
    ));
    overlapping_dma = pb.build(|b| {
        b.dma_copy_2d(
            SUBCH_DMA_COPY,
            &DmaCopy2dDesc {
                src_va: 0x10_0000,
                src_pitch: 64,
                dst_va: 0x20_0000,
                dst_pitch: 128,
                line_length_in: 128,
                line_count: 2,
                semaphore: None,
            },
        )
    });
    assert!(overlapping_dma.is_err());
    let mut bad_stream = PushbufDecoder::new(&[0xF001_0000, 1]);
    assert!(matches!(
        bad_stream.next_packet(),
        Some(Err(HalError::MalformedCommand { .. }))
    ));
}

#[test]
fn battery_power_usb_time_vlapic_bar1_parity_zero_alloc_and_adversarial() {
    // 1. Battery power policy codec/JSON parity & zero alloc.
    for cfg in [
        BatteryPowerPolicyConfig::default(),
        BatteryPowerPolicyConfig {
            generation: u64::MAX,
            charge_profile: ChargeProfile::Custom(ChargeThresholds::new(40, 95).unwrap()),
            adaptation: BatteryPowerAdaptationConfig {
                ac_debounce_ms: 0,
                ..BatteryPowerAdaptationConfig::default()
            },
            lid_policy: LidClosePolicy {
                on_battery: cranos_runtime::battery_power_policy::LidAction::PowerOff,
                on_ac_no_external_display: cranos_runtime::battery_power_policy::LidAction::Ignore,
                on_ac_with_external_display:
                    cranos_runtime::battery_power_policy::LidAction::ClamshellKeepAwake,
                external_unplug_fallback:
                    cranos_runtime::battery_power_policy::LidAction::LockAndBlankInternal,
            },
            critical_thresholds: CriticalBatteryThresholds {
                warn_pct: 50,
                flush_snapshots_pct: 20,
                emergency_action_pct: 10,
                recovery_hysteresis_pct: 5,
            },
            emergency_mode: EmergencyShutdownMode::PowerOff,
        },
    ] {
        let arr = cfg.encode_array().unwrap();
        assert_eq!(&arr[..], cfg.encode().unwrap().as_slice());
        assert_eq!(BatteryPowerPolicyConfig::decode(&arr), Ok(cfg));
    }
    let rep_esc = BatteryPowerSelftestReport {
        passed: false,
        charge_hysteresis_verified: true,
        boost_once_revert_verified: false,
        ac_dc_adaptation_verified: true,
        clamshell_unplug_suspend_verified: true,
        critical_flush_ladder_verified: false,
        codec_crc_verified: true,
        detail: String::from("bad \"quote\" \\ path\nnext"),
    };
    let mut rep_into = String::with_capacity(512);
    rep_esc.write_json_into(&mut rep_into);
    assert_eq!(rep_into, rep_esc.to_json());

    let mut cfg_buf = Vec::with_capacity(BATTERY_POLICY_ENCODED_LEN);
    let def_cfg = BatteryPowerPolicyConfig::default();
    let mut gov = ChargeGovernor::new(ChargeProfile::StationaryDesk).unwrap();
    let mut arb = PowerProfileArbiter::new(
        BatteryPowerAdaptationConfig::default(),
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    )
    .unwrap();
    let lid_pol = LidClosePolicy::default();
    let mut lid = LidCloseStateMachine::new();
    let mut crit = BatteryCriticalMonitor::new(
        CriticalBatteryThresholds::default(),
        EmergencyShutdownMode::SuspendS3,
    )
    .unwrap();
    let bat_allocs = measure_allocs(|| {
        for i in 0..500u64 {
            let _ = gov.evaluate((i & 1) == 0, (i % 100) as u8);
            let _ = arb.evaluate(PowerSource::from_plugged((i & 1) == 0), i * 500, false);
            let _ = lid.evaluate(true, PowerSource::AcPlugged, (i & 2) == 0, &lid_pol);
            let _ = crit.evaluate(false, ((i % 20) + 1) as u8);
            def_cfg.encode_into(&mut cfg_buf).unwrap();
            assert!(BatteryPowerPolicyConfig::decode(&cfg_buf).is_ok());
            rep_esc.write_json_into(&mut rep_into);
        }
    });
    assert_eq!(
        bat_allocs,
        (0, 0, 0),
        "battery_power_policy allocated: {bat_allocs:?}"
    );

    // 2. USB device policy bitmask & CRNUSB01 128-trusted boundary + zero-alloc proofs.
    let mut usb = UsbDevicePolicy::new();
    usb.set_lock_mode(LockScreenUsbMode::AllowTrustedSerialWhileLocked);
    for i in 0..MAX_TRUSTED_DEVICES {
        let mut ser = [0u8; 32];
        ser[0] = (i + 1) as u8;
        ser[31] = ((i * 13 + 5) & 0xFF) as u8;
        usb.add_trusted_device(
            TrustedUsbDevice::new(
                0x1000 + (i as u16) % 4,
                0x2000 + i as u16,
                ser,
                UsbDeviceClass::CameraUvc,
            )
            .unwrap(),
        )
        .unwrap();
    }
    assert_eq!(usb.trusted_device_count(), MAX_TRUSTED_DEVICES);
    assert!(
        usb.add_trusted_device(
            TrustedUsbDevice::new(0x9999, 0x9999, [0x77; 32], UsbDeviceClass::AudioClass).unwrap()
        ) == Err(UsbError::TrustedAllowlistFull)
    );
    let mut usb_str = String::with_capacity(MAX_TRUSTED_DEVICES * 96 + 64);
    usb.encode_policy_into(&mut usb_str);
    assert_eq!(usb_str, usb.encode_policy());
    let mut persisted = PersistedUsbPolicy {
        lock_mode: LockScreenUsbMode::BlockAllNewUntilUnlock,
        privacy: PrivacySwitchState::default(),
        trusted: Vec::with_capacity(MAX_TRUSTED_DEVICES),
    };
    decode_policy_into(&usb_str, &mut persisted).unwrap();
    assert_eq!(persisted.trusted.len(), MAX_TRUSTED_DEVICES);
    assert_eq!(persisted, decode_policy(&usb_str).unwrap());

    // Fill all 64 attached device & lease slots across u64 bit boundaries, remove odds, re-fill.
    for i in 1..=MAX_USB_DEVICES {
        let id = UsbDeviceId::new(i as u32).unwrap();
        let dec = usb
            .attach_device(
                UsbDeviceDescriptor {
                    device_id: id,
                    vid: 0x046D,
                    pid: 0x0800 + i as u16,
                    class: UsbDeviceClass::MassStorage,
                    serial_hash: [0; 32],
                    has_serial: false,
                    has_microphone: false,
                },
                i as u64,
            )
            .unwrap();
        assert_eq!(dec, UsbAuthDecision::PendingUserApproval);
        usb.approve_device(id, false).unwrap();
        usb.claim_lease(id, UsbHolder::Container(i as u32), i as u64)
            .unwrap();
    }
    assert_eq!(usb.attached_device_count(), MAX_USB_DEVICES);
    assert_eq!(usb.active_lease_count(), MAX_ACTIVE_LEASES);
    for i in (1..=MAX_USB_DEVICES).step_by(2) {
        let id = UsbDeviceId::new(i as u32).unwrap();
        assert!(usb.detach_device(id).was_attached);
    }
    assert_eq!(usb.attached_device_count(), MAX_USB_DEVICES / 2);

    let odd1 = UsbDeviceId::new(1).unwrap();
    let desc1 = UsbDeviceDescriptor {
        device_id: odd1,
        vid: 0x1000,
        pid: 0x2000,
        class: UsbDeviceClass::CameraUvc,
        serial_hash: {
            let mut s = [0u8; 32];
            s[0] = 1;
            s[31] = 5;
            s
        },
        has_serial: true,
        has_microphone: false,
    };
    let usb_allocs = measure_allocs(|| {
        for step in 0..250u64 {
            assert_eq!(
                usb.attach_device(desc1, step).unwrap(),
                UsbAuthDecision::AuthorizedTrusted
            );
            let l = usb
                .claim_lease(odd1, UsbHolder::Container(77), step)
                .unwrap();
            usb.verify_lease(l.lease_id, odd1, UsbHolder::Container(77))
                .unwrap();
            let _ = usb.set_lock_screen(true);
            let _ = usb.set_lock_screen(false);
            let _ = usb.detach_device(odd1);
            usb.encode_policy_into(&mut usb_str);
            decode_policy_into(&usb_str, &mut persisted).unwrap();
        }
    });
    assert_eq!(
        usb_allocs,
        (0, 0, 0),
        "usb_device_policy allocated: {usb_allocs:?}"
    );

    // 3. Time sync policy parity & zero-alloc proofs.
    let mut ts_arb = TimeSyncArbiter::new(TimeSyncPolicy::default());
    for p in 1..=8u32 {
        ts_arb
            .submit_sample(ClockSample {
                peer_id: PeerId(p),
                offset_ms: 150,
                rtt_ms: 25,
                stratum: 2,
                received_mono_ms: 1_000,
            })
            .unwrap();
    }
    let ts_hold = RtcHoldover::new(-30);
    for guest_mode in [
        GuestClockMode::default(),
        GuestClockMode::ImmediateHostSync,
        GuestClockMode::FrozenDeterministic {
            fixed_unix_sec: 1_767_225_600,
        },
    ] {
        let tcfg = TimeSyncConfig {
            policy: TimeSyncPolicy::default(),
            rtc_drift_ppm: -30,
            default_guest_mode: guest_mode,
        };
        assert_eq!(&tcfg.encode_array()[..], tcfg.encode().as_slice());
        assert_eq!(TimeSyncConfig::decode(&tcfg.encode_array()), Ok(tcfg));
        let mut js = String::with_capacity(512);
        write_status_json_into(&ts_arb, &ts_hold, guest_mode, &mut js);
        assert_eq!(js, status_json(&ts_arb, &ts_hold, guest_mode));
    }
    let (ok_ref, selftest_ref) = run_selftest();
    let mut selftest_buf = String::with_capacity(256);
    assert_eq!(run_selftest_into(&mut selftest_buf), ok_ref);
    assert_eq!(selftest_buf, selftest_ref);

    let tcfg = TimeSyncConfig::default();
    let mut tcfg_buf = Vec::with_capacity(TIME_SYNC_ENCODED_LEN);
    let mut ts_json_buf = String::with_capacity(768);
    let mut ts_hold_mut = ts_hold;
    let mut ts_guest =
        GuestClockState::new(GuestClockMode::default(), 1_767_225_500_000_000_000, 1);
    let tim_allocs = measure_allocs(|| {
        for step in 0..500u64 {
            let dec = ts_arb.evaluate(1_767_225_600_000, 2_000);
            assert!(matches!(dec, ClockGuardDecision::Slew { .. }));
            black_box(ts_hold_mut.compensate_elapsed_ms(16));
            black_box(ts_guest.advance(
                1_767_225_600_000_000_000i64 + (step as i64) * 16_000_000,
                16_000_000,
            ));
            tcfg.encode_into(&mut tcfg_buf);
            assert!(TimeSyncConfig::decode(&tcfg_buf).is_ok());
            write_status_json_into(
                &ts_arb,
                &ts_hold_mut,
                GuestClockMode::default(),
                &mut ts_json_buf,
            );
            assert!(run_selftest_into(&mut selftest_buf));
        }
    });
    assert_eq!(
        tim_allocs,
        (0, 0, 0),
        "time_sync_policy allocated: {tim_allocs:?}"
    );

    // 4. VirtualLapic exhaustive 256-vector bitscan + VcpuHltController state oracle + zero alloc.
    let mut lapic = VirtualLapic::new(3, 3_000_000_000);
    lapic.write32(0x0F0, 0x1FF, 0);
    for v in (0x10u16..=255).rev() {
        let mut irr = [0u64; 4];
        irr[(v >> 6) as usize] |= 1u64 << (v & 63);
        irr[0] |= 1u64 << 17; // always lower priority if v > 0x11
        let expected = v.max(0x11) as u8;
        assert_eq!(lapic.select_deliverable(&irr), Some(expected));
        lapic.mark_in_service(v as u8);
        assert_eq!(lapic.highest_isr(), Some(v as u8));
        lapic.eoi();
        assert_eq!(lapic.highest_isr(), None);
    }
    // Prepare_entry halted / unhalted parity across IF=0/1 & TPR blocking.
    let mut hlt = VcpuHltController::new();
    hlt.on_vmexit_hlt();
    let mut irr_low = [0u64; 4];
    irr_low[0] = 1u64 << 0x20;
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr_low, 0x002, 0, false),
        VcpuEntryAction::StayHalted
    );
    assert_eq!(
        hlt.prepare_entry(&mut lapic, &mut irr_low, 0x202, 0, false),
        VcpuEntryAction::Run {
            inject_vector: Some(0x20),
            arm_vintr: None,
        }
    );
    lapic.eoi();
    assert_eq!(irr_low, [0u64; 4]);

    let lap_allocs = measure_allocs(|| {
        for _ in 0..1_000 {
            let mut irr = [0u64; 4];
            irr[3] = 1u64 << 60;
            let _ = hlt.prepare_entry(&mut lapic, &mut irr, 0x202, 0, false);
            lapic.eoi();
            let _ = lapic.read32(0x0A0, 10_000, &irr);
        }
    });
    assert_eq!(lap_allocs, (0, 0, 0), "vlapic allocated: {lap_allocs:?}");

    // 5. BAR1 console parity & zero alloc.
    let cg = ConsoleGeometry {
        phys_base: 0xD000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    assert_eq!(
        classify_bar1_console_overlap(cg, 0xD000_0000, 256 << 20),
        Bar1ConsoleOverlap::BaseAligned
    );
    assert_eq!(
        grantable_bar1_excluding_console(
            Some((0x1_0000_0000..0x1_1000_0000, 0xE000_0000)),
            Some(cg)
        ),
        Some((0x1_0000_0000..0x1_1000_0000, 0xE000_0000))
    );
    let coords = cg.sample_coords().unwrap();
    let pixels = core::array::from_fn(|i| 0xFF00_0000 + (i as u32) * 0x0001_2233);
    let pre_m: [Option<u32>; 16] = core::array::from_fn(|i| Some(pixels[i] ^ 0x5555));
    let pre_p: [Option<u32>; 16] = core::array::from_fn(|i| Some(pixels[i] ^ 0xAAAA));
    let snap = PanelSnapshot {
        coords,
        pixels,
        pre_minus_64k: pre_m,
        pre_plus_64k: pre_p,
    };
    let bar_allocs = measure_allocs(|| {
        let mut bp = [0u8; 64];
        for step in 0..1_000u64 {
            let chk = snap.evaluate(&pixels, &pre_m);
            assert_eq!(chk.verified_mapping(), Some(ConsoleBar1Mapping::Direct));
            let plan =
                ScreenInfoPlan::from_console_and_bar1(cg, 0x1_0000_0000, 0xD000_0000, 256 << 20)
                    .unwrap();
            plan.write_into_boot_params(&mut bp).unwrap();
            let _ = clip_bar1_row_words(
                0,
                (step % 1080) as usize,
                640,
                1920,
                TU106_ZERO_FB_SHIFT_BYTES,
            );
        }
    });
    assert_eq!(
        bar_allocs,
        (0, 0, 0),
        "bar1_console allocated: {bar_allocs:?}"
    );

    // 6. Adversarial corrupted wire/policy probes across CRNPWR01, CRNUSB01, CRNTIM01 (0 panics).
    for i in 0..600usize {
        let mut bad_pwr = def_cfg.encode_array().unwrap();
        bad_pwr[i % bad_pwr.len()] ^= (i as u8).wrapping_mul(29).max(1);
        let slice = if i % 7 == 0 {
            &bad_pwr[..(i % bad_pwr.len())]
        } else {
            &bad_pwr[..]
        };
        let _ = BatteryPowerPolicyConfig::decode_or_default(slice);

        let mut bad_tim = tcfg.encode_array();
        bad_tim[i % bad_tim.len()] ^= (i as u8).wrapping_mul(43).max(1);
        let _ = TimeSyncConfig::decode_or_default(if i % 5 == 0 {
            &bad_tim[..(i % bad_tim.len())]
        } else {
            &bad_tim[..]
        });
    }
    for extra in [
        "",
        "BADMAGIC\n",
        "CRNUSB01\ncrc32=deadbeef\nLOCK_MODE block_all_new\nPRIVACY 0 0\n",
        "CRNUSB01\ncrc32=00000000\nLOCK_MODE block_all_new\nPRIVACY 0 0 extra\n",
    ] {
        assert!(matches!(
            decode_or_default(extra),
            cranos_runtime::usb_device_policy::UsbPolicyRecoveryOutcome::ResetFailClosed { .. }
        ));
    }
}
