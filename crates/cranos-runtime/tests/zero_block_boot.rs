#![forbid(unsafe_code)]

use cranos_runtime::boot_profile::{
    BootModeKind, LazyDiscoveryPhase, PreferredBackend, ZeroBlockBootInputs, ZeroBlockBootPlan,
    ZeroBlockBootTelemetry, resolve_zero_block_boot_plan, write_zero_block_boot_json_into,
};

#[test]
fn ordinary_manual_boot_guarantees_zero_blocking_scans_and_no_eager_gsp() {
    for has_gpu in [false, true] {
        for is_hv in [false, true] {
            let plan = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
                diagnostics: false,
                has_external_app: false,
                has_preloaded_model: false,
                has_model_cfg: false,
                configured_backend: None,
                airgap_mode: false,
                has_supported_gpu: has_gpu,
                is_hypervisor: is_hv,
                gpu_already_ready: false,
            });
            assert_eq!(plan.mode, BootModeKind::OrdinaryManual);
            assert!(!plan.drain_startup_before_desktop);
            assert!(!plan.scan_models_at_boot);
            assert!(!plan.scan_zims_at_boot);
            assert!(!plan.eager_gsp_init);
        }
    }
}

#[test]
fn configured_boot_model_preserves_discovery_and_skips_eager_gsp_when_cpu_requested() {
    // Configured MODEL.CFG on bare-metal RTX with Auto/Gpu backend -> scans models + eager GSP,
    // still skips ZIM scan at boot!
    for backend in [
        None,
        Some(PreferredBackend::Auto),
        Some(PreferredBackend::Gpu),
    ] {
        let plan = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
            diagnostics: false,
            has_external_app: false,
            has_preloaded_model: false,
            has_model_cfg: true,
            configured_backend: backend,
            airgap_mode: false,
            has_supported_gpu: true,
            is_hypervisor: false,
            gpu_already_ready: false,
        });
        assert_eq!(plan.mode, BootModeKind::ConfiguredModel);
        assert!(plan.drain_startup_before_desktop);
        assert!(plan.scan_models_at_boot);
        assert!(!plan.scan_zims_at_boot);
        assert!(plan.eager_gsp_init);
    }

    // Configured MODEL.CFG explicitly requesting backend=cpu -> skips eager GSP init!
    let cpu_plan = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: false,
        has_external_app: false,
        has_preloaded_model: false,
        has_model_cfg: true,
        configured_backend: Some(PreferredBackend::Cpu),
        airgap_mode: false,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_already_ready: false,
    });
    assert_eq!(cpu_plan.mode, BootModeKind::ConfiguredModel);
    assert!(cpu_plan.drain_startup_before_desktop);
    assert!(cpu_plan.scan_models_at_boot);
    assert!(!cpu_plan.scan_zims_at_boot);
    assert!(!cpu_plan.eager_gsp_init);

    // Preloaded GGUF without MODEL.CFG -> skips GGUF disk scan AND ZIM scan, allows eager GSP on bare metal.
    let preloaded = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: false,
        has_external_app: false,
        has_preloaded_model: true,
        has_model_cfg: false,
        configured_backend: Some(PreferredBackend::Auto),
        airgap_mode: false,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_already_ready: false,
    });
    assert_eq!(preloaded.mode, BootModeKind::ConfiguredModel);
    assert!(preloaded.drain_startup_before_desktop);
    assert!(!preloaded.scan_models_at_boot);
    assert!(!preloaded.scan_zims_at_boot);
    assert!(preloaded.eager_gsp_init);
}

#[test]
fn diagnostic_and_external_app_boots_preserve_expected_discovery_gates() {
    let diag = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: true,
        has_external_app: false,
        has_preloaded_model: false,
        has_model_cfg: false,
        configured_backend: None,
        airgap_mode: false,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_already_ready: false,
    });
    assert_eq!(
        diag,
        ZeroBlockBootPlan {
            mode: BootModeKind::Diagnostic,
            drain_startup_before_desktop: true,
            scan_models_at_boot: true,
            scan_zims_at_boot: true,
            eager_gsp_init: false,
        }
    );

    let ext = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: false,
        has_external_app: true,
        has_preloaded_model: false,
        has_model_cfg: false,
        configured_backend: None,
        airgap_mode: false,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_already_ready: false,
    });
    assert_eq!(ext.mode, BootModeKind::ExternalApp);
    assert!(ext.drain_startup_before_desktop);
    assert!(!ext.scan_models_at_boot);
    assert!(!ext.scan_zims_at_boot);
    assert!(!ext.eager_gsp_init);

    // Air-gap ordinary boot drains startup to enforce air-gap immediately without scanning models/ZIMs.
    let airgap = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: false,
        has_external_app: false,
        has_preloaded_model: false,
        has_model_cfg: false,
        configured_backend: None,
        airgap_mode: true,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_already_ready: false,
    });
    assert_eq!(airgap.mode, BootModeKind::OrdinaryManual);
    assert!(airgap.drain_startup_before_desktop);
    assert!(!airgap.scan_models_at_boot);
    assert!(!airgap.scan_zims_at_boot);
    assert!(!airgap.eager_gsp_init);
}

#[test]
fn lazy_discovery_phase_transitions_and_zero_alloc_telemetry_json_over_5k_cycles() {
    assert_eq!(
        LazyDiscoveryPhase::from_flags(false, false),
        LazyDiscoveryPhase::Idle
    );
    assert_eq!(
        LazyDiscoveryPhase::from_flags(true, false),
        LazyDiscoveryPhase::Scanning
    );
    assert_eq!(
        LazyDiscoveryPhase::from_flags(true, true),
        LazyDiscoveryPhase::Scanning
    );
    assert_eq!(
        LazyDiscoveryPhase::from_flags(false, true),
        LazyDiscoveryPhase::Ready
    );

    for tag in 0..=4u8 {
        let mode = BootModeKind::from_u8(tag);
        if tag <= 3 {
            assert_eq!(mode.to_u8(), tag);
        } else {
            assert_eq!(mode, BootModeKind::OrdinaryManual);
        }
    }

    let mut out = String::with_capacity(512);
    let initial_cap = out.capacity();
    for i in 0..5_000u64 {
        let t = ZeroBlockBootTelemetry {
            mode: BootModeKind::OrdinaryManual,
            drain_startup_before_desktop: false,
            models_scanned_at_boot: false,
            zims_scanned_at_boot: false,
            gsp_eager_init: false,
            boot_gguf_scan_us: 0,
            boot_zim_scan_us: 0,
            boot_gsp_init_us: 0,
            models_scanned: i > 0,
            zim_scanned: (i & 1) == 0,
            models_discovery_phase: LazyDiscoveryPhase::from_flags(false, i > 0),
            zim_discovery_phase: LazyDiscoveryPhase::from_flags((i & 3) == 1, (i & 1) == 0),
            models_off_ui_scans: i,
            zim_off_ui_scans: i / 2,
        };
        write_zero_block_boot_json_into(&mut out, &t);
        assert!(out.starts_with("{\"boot_mode\":\"ordinary_manual\","));
        assert!(
            out.contains("\"boot_gguf_scan_us\":0,\"boot_zim_scan_us\":0,\"boot_gsp_init_us\":0")
        );
    }
    assert_eq!(
        out.capacity(),
        initial_cap,
        "telemetry JSON formatting must perform 0 reallocations in steady state"
    );
}
