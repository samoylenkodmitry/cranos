use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{PageWaitsSnap, SmpExitStatsSnap};

use super::table::SMP_SVC_STATS_READY;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in super::super) enum ExitStat {
    Intr = 0,
    Vintr = 1,
    Hlt = 2,
    Io = 3,
    Msr = 4,
    X2apicMsr = 5,
    NpfLapic = 6,
    NpfPci = 7,
    NpfMmio = 8,
    Vmmcall = 9,
    Cpuid = 10,
    Xsetbv = 11,
    HaltPollHit = 12,
    IpiSkipped = 13,
    HaltWake = 14,
}

const EXIT_STAT_COUNT: usize = 15;

#[derive(Default)]
pub(in super::super) struct LocalExitCounts([u64; EXIT_STAT_COUNT]);

impl LocalExitCounts {
    #[inline]
    pub(in super::super) fn inc(&mut self, kind: ExitStat) {
        self.0[kind as usize] += 1;
    }
}

pub(in super::super) struct AtomicExitStats([AtomicU64; EXIT_STAT_COUNT]);

impl AtomicExitStats {
    pub(in super::super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; EXIT_STAT_COUNT])
    }

    pub(in super::super) fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub(in super::super) fn flush_from(&self, local: &mut LocalExitCounts) {
        for (dst, src) in self.0.iter().zip(local.0.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    pub(in super::super) fn load(&self, kind: ExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

pub(in super::super) static SMP_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();
pub(in super::super) static SMP_SVC_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();

pub(crate) fn record_ipi_skipped() {
    SMP_EXIT_STATS.0[ExitStat::IpiSkipped as usize].fetch_add(1, Ordering::Relaxed);
}

fn load_exit_stats_snap(stats: &AtomicExitStats, extra_ipi_skipped: u64) -> SmpExitStatsSnap {
    SmpExitStatsSnap {
        intr: stats.load(ExitStat::Intr),
        vintr: stats.load(ExitStat::Vintr),
        hlt: stats.load(ExitStat::Hlt),
        io: stats.load(ExitStat::Io),
        msr: stats.load(ExitStat::Msr),
        x2apic_msr: stats.load(ExitStat::X2apicMsr),
        npf_lapic: stats.load(ExitStat::NpfLapic),
        npf_pci: stats.load(ExitStat::NpfPci),
        npf_mmio: stats.load(ExitStat::NpfMmio),
        vmmcall: stats.load(ExitStat::Vmmcall),
        cpuid: stats.load(ExitStat::Cpuid),
        xsetbv: stats.load(ExitStat::Xsetbv),
        halt_poll_hit: stats.load(ExitStat::HaltPollHit),
        ipi_skipped: stats
            .load(ExitStat::IpiSkipped)
            .saturating_add(extra_ipi_skipped),
        halt_wake: stats.load(ExitStat::HaltWake),
    }
}

pub(in super::super) struct PageWaits {
    count: AtomicU64,
    ticks: AtomicU64,
    most: AtomicU64,
}

pub(in super::super) static PAGE_WAITS: PageWaits = PageWaits {
    count: AtomicU64::new(0),
    ticks: AtomicU64::new(0),
    most: AtomicU64::new(0),
};

impl PageWaits {
    pub(in super::super) fn reset(&self) {
        for number in [&self.count, &self.ticks, &self.most] {
            number.store(0, Ordering::Relaxed);
        }
    }

    pub(in super::super) fn record(&self, ticks: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.ticks.fetch_add(ticks, Ordering::Relaxed);
        self.most.fetch_max(ticks, Ordering::Relaxed);
    }
}

pub(crate) fn page_waits_snap() -> PageWaitsSnap {
    let hz = crate::cpu::tsc_hz().max(1);
    let us = |ticks: &AtomicU64| ticks.load(Ordering::Relaxed).saturating_mul(1_000_000) / hz;
    let PageWaits { count, ticks, most } = &PAGE_WAITS;
    PageWaitsSnap {
        count: count.load(Ordering::Relaxed),
        us: us(ticks),
        most_us: us(most),
    }
}

pub(crate) fn exit_stats_snap() -> SmpExitStatsSnap {
    load_exit_stats_snap(&SMP_EXIT_STATS, 0)
}

pub(crate) fn smp_service_exit_stats_snap() -> Option<SmpExitStatsSnap> {
    SMP_SVC_STATS_READY.load(Ordering::Acquire).then(|| {
        load_exit_stats_snap(
            &SMP_SVC_EXIT_STATS,
            crate::gpu_bridge::service_ipi_skipped(),
        )
    })
}

pub(crate) fn clear_smp_service_stats_flag() {
    SMP_SVC_STATS_READY.store(false, Ordering::Release);
}
