use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::gpu_startup_policy::{
    GpuHostCapabilities, GpuModePreference, GpuStartupDecision, GpuStartupInputs, GpuStartupMode,
    MIN_SHARED_GPU_RAM_BYTES, ModelLoadGpuAction, ModelLoadGpuInputs, SharedServiceState,
    evaluate_gpu_startup, evaluate_model_load_gpu, select_gpu_startup_mode,
    should_preserve_gpu_service_for_llm,
};
use cranos_runtime::model_load::GSP_AUTOSTART_DELAY_NS;
use cranos_runtime::system_config::SystemConfig;

fn cap_64g_shared() -> GpuHostCapabilities {
    GpuHostCapabilities {
        total_ram_bytes: 64 * 1024 * 1024 * 1024,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_service_image_available: true,
        iommu_available: true,
        lapic_timer_ready: true,
        preference: GpuModePreference::Auto,
    }
}

fn startup_inputs(capabilities: GpuHostCapabilities) -> GpuStartupInputs {
    GpuStartupInputs {
        capabilities,
        elapsed_since_interactive_ns: GSP_AUTOSTART_DELAY_NS,
        core_volumes_ready: true,
        startup_done: true,
        gsp_ready_or_initializing: false,
        user_unloaded: false,
        iommu_assigned_or_quarantined: false,
        gpu_service_active: false,
        direct_gpu_active: false,
        vr_active: false,
        model_loading: false,
        boot_autostart_gpu_pending: false,
        native_crash_mark_present: false,
        shared_service_failed: false,
    }
}

#[test]
fn capability_selection_respects_ram_image_iommu_and_explicit_override() {
    let shared_16g = GpuHostCapabilities {
        total_ram_bytes: MIN_SHARED_GPU_RAM_BYTES,
        ..cap_64g_shared()
    };
    assert_eq!(
        select_gpu_startup_mode(&shared_16g),
        GpuStartupMode::SharedGpuService
    );
    assert_eq!(
        select_gpu_startup_mode(&cap_64g_shared()),
        GpuStartupMode::SharedGpuService
    );

    // Strictly below 16 GiB keeps bare-metal native GSP intact.
    for low_ram in [
        MIN_SHARED_GPU_RAM_BYTES - 1,
        12 * 1024 * 1024 * 1024,
        8 * 1024 * 1024 * 1024,
        4 * 1024 * 1024 * 1024,
    ] {
        let caps = GpuHostCapabilities {
            total_ram_bytes: low_ram,
            ..cap_64g_shared()
        };
        assert_eq!(select_gpu_startup_mode(&caps), GpuStartupMode::NativeGsp);
    }

    // Missing gpu-service image (Linux-free self-hosting / recovery) uses native GSP.
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            gpu_service_image_available: false,
            ..cap_64g_shared()
        }),
        GpuStartupMode::NativeGsp
    );

    // Explicit native-only mode overrides 64 GiB + available image cleanly.
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            preference: GpuModePreference::NativeOnly,
            ..cap_64g_shared()
        }),
        GpuStartupMode::NativeGsp
    );

    // Missing IOMMU or LAPIC timer keeps native GSP as first-class fallback.
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            iommu_available: false,
            ..cap_64g_shared()
        }),
        GpuStartupMode::NativeGsp
    );
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            lapic_timer_ready: false,
            ..cap_64g_shared()
        }),
        GpuStartupMode::NativeGsp
    );

    // Hypervisor or absent GPU selects None.
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            is_hypervisor: true,
            ..cap_64g_shared()
        }),
        GpuStartupMode::None
    );
    assert_eq!(
        select_gpu_startup_mode(&GpuHostCapabilities {
            has_supported_gpu: false,
            ..cap_64g_shared()
        }),
        GpuStartupMode::None
    );
}

#[test]
fn startup_policy_launches_shared_service_asynchronously_without_blocking_boot() {
    let mut inputs = startup_inputs(cap_64g_shared());

    // Never touch storage or GPU hardware before core volumes finish mounting.
    inputs.core_volumes_ready = false;
    inputs.startup_done = false;
    inputs.elapsed_since_interactive_ns = 0;
    assert_eq!(evaluate_gpu_startup(&inputs), GpuStartupDecision::Wait);

    // As soon as core volumes are ready after desktop interactive, start gpu-service
    // asynchronously without waiting 3s or stalling on pending boot-autostart Venus apps.
    inputs.core_volumes_ready = true;
    inputs.boot_autostart_gpu_pending = true;
    inputs.native_crash_mark_present = true; // Native GSP crash mark must not block shared service.
    assert_eq!(
        evaluate_gpu_startup(&inputs),
        GpuStartupDecision::StartSharedGpuService
    );

    // Skip guards protect active/unloaded/VR/direct-GPU/model-loading states.
    let base = startup_inputs(cap_64g_shared());
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            user_unloaded: true,
            ..base
        }),
        GpuStartupDecision::Skip("user_unloaded")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            gsp_ready_or_initializing: true,
            ..base
        }),
        GpuStartupDecision::Skip("already_active")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            gpu_service_active: true,
            ..base
        }),
        GpuStartupDecision::Skip("shared_gpu_active")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            direct_gpu_active: true,
            ..base
        }),
        GpuStartupDecision::Skip("gpu_in_use")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            vr_active: true,
            ..base
        }),
        GpuStartupDecision::Skip("gpu_in_use")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            iommu_assigned_or_quarantined: true,
            ..base
        }),
        GpuStartupDecision::Skip("gpu_in_use")
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            model_loading: true,
            ..base
        }),
        GpuStartupDecision::Skip("model_loading")
    );
}

#[test]
fn startup_policy_preserves_native_gsp_and_falls_back_after_shared_failure() {
    for caps in [
        GpuHostCapabilities {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            ..cap_64g_shared()
        },
        GpuHostCapabilities {
            gpu_service_image_available: false,
            ..cap_64g_shared()
        },
        GpuHostCapabilities {
            preference: GpuModePreference::NativeOnly,
            ..cap_64g_shared()
        },
    ] {
        let base = startup_inputs(caps);
        assert_eq!(evaluate_gpu_startup(&base), GpuStartupDecision::StartNativeGsp);

        assert_eq!(
            evaluate_gpu_startup(&GpuStartupInputs {
                elapsed_since_interactive_ns: GSP_AUTOSTART_DELAY_NS - 1,
                ..base
            }),
            GpuStartupDecision::Wait
        );
        assert_eq!(
            evaluate_gpu_startup(&GpuStartupInputs {
                startup_done: false,
                ..base
            }),
            GpuStartupDecision::Wait
        );
        assert_eq!(
            evaluate_gpu_startup(&GpuStartupInputs {
                boot_autostart_gpu_pending: true,
                ..base
            }),
            GpuStartupDecision::Wait
        );
        assert_eq!(
            evaluate_gpu_startup(&GpuStartupInputs {
                native_crash_mark_present: true,
                ..base
            }),
            GpuStartupDecision::Skip("previous_crash_mark")
        );
    }

    // If shared service failed on a >= 16 GiB host, fall back cleanly to native GSP guards.
    let failed_shared = GpuStartupInputs {
        shared_service_failed: true,
        ..startup_inputs(cap_64g_shared())
    };
    assert_eq!(
        evaluate_gpu_startup(&failed_shared),
        GpuStartupDecision::StartNativeGsp
    );
    assert_eq!(
        evaluate_gpu_startup(&GpuStartupInputs {
            native_crash_mark_present: true,
            ..failed_shared
        }),
        GpuStartupDecision::Skip("previous_crash_mark")
    );
}

#[test]
fn model_load_never_tears_down_running_or_idle_gpu_service_when_shared_compute_available() {
    // Both >= 16 GiB and < 16 GiB hosts must preserve an already-running (even idle!) gpu-service.
    for ram in [64 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024] {
        let caps = GpuHostCapabilities {
            total_ram_bytes: ram,
            ..cap_64g_shared()
        };
        let ready = ModelLoadGpuInputs {
            capabilities: caps,
            requested_backend: PreferredBackend::Auto,
            compute_already_ready: false,
            native_gsp_ready: false,
            iommu_gpu_assigned: true,
            direct_gpu_active: false,
            shared_service: SharedServiceState::Ready,
            shared_card_unsupported: false,
        };
        assert!(should_preserve_gpu_service_for_llm(
            caps.preference,
            SharedServiceState::Ready,
            false
        ));
        assert_eq!(
            evaluate_model_load_gpu(&ready),
            ModelLoadGpuAction::AttachSharedCard
        );

        let starting = ModelLoadGpuInputs {
            shared_service: SharedServiceState::Starting,
            ..ready
        };
        assert!(should_preserve_gpu_service_for_llm(
            caps.preference,
            SharedServiceState::Starting,
            false
        ));
        assert_eq!(
            evaluate_model_load_gpu(&starting),
            ModelLoadGpuAction::WaitSharedServiceAndAttach
        );
    }

    // Idle 64 GiB host with gpu-service image starts shared service so LLM and future Venus apps coexist.
    let idle_shared = ModelLoadGpuInputs {
        capabilities: cap_64g_shared(),
        requested_backend: PreferredBackend::Gpu,
        compute_already_ready: false,
        native_gsp_ready: false,
        iommu_gpu_assigned: false,
        direct_gpu_active: false,
        shared_service: SharedServiceState::Idle,
        shared_card_unsupported: false,
    };
    assert_eq!(
        evaluate_model_load_gpu(&idle_shared),
        ModelLoadGpuAction::StartSharedServiceAndAttach
    );

    // Idle low-RAM, image-absent, or explicit native-only host uses native GSP directly.
    for native_caps in [
        GpuHostCapabilities {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            ..cap_64g_shared()
        },
        GpuHostCapabilities {
            gpu_service_image_available: false,
            ..cap_64g_shared()
        },
        GpuHostCapabilities {
            preference: GpuModePreference::NativeOnly,
            ..cap_64g_shared()
        },
    ] {
        let idle_native = ModelLoadGpuInputs {
            capabilities: native_caps,
            ..idle_shared
        };
        assert_eq!(
            evaluate_model_load_gpu(&idle_native),
            ModelLoadGpuAction::InitNativeGsp
        );
    }

    // stop_idle_service is permitted ONLY when native-only mode is explicitly forced or the
    // running service does not support hardware shared-card compute.
    let explicit_native_while_service_running = ModelLoadGpuInputs {
        capabilities: GpuHostCapabilities {
            preference: GpuModePreference::NativeOnly,
            ..cap_64g_shared()
        },
        iommu_gpu_assigned: true,
        shared_service: SharedServiceState::Ready,
        ..idle_shared
    };
    assert!(!should_preserve_gpu_service_for_llm(
        GpuModePreference::NativeOnly,
        SharedServiceState::Ready,
        false
    ));
    assert_eq!(
        evaluate_model_load_gpu(&explicit_native_while_service_running),
        ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp
    );

    let unsupported_worker = ModelLoadGpuInputs {
        iommu_gpu_assigned: true,
        shared_service: SharedServiceState::Ready,
        shared_card_unsupported: true,
        ..idle_shared
    };
    assert!(!should_preserve_gpu_service_for_llm(
        GpuModePreference::Auto,
        SharedServiceState::Ready,
        true
    ));
    assert_eq!(
        evaluate_model_load_gpu(&unsupported_worker),
        ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp
    );

    // After a transient compute-worker fault is cleared (shared_card_unsupported stays false),
    // the next model load MUST attach a fresh shared compute worker even while active or kept
    // Venus clients remain registered on the GPU service (never trying to stop_idle_service!).
    let post_fault_with_kept_clients = ModelLoadGpuInputs {
        iommu_gpu_assigned: true,
        shared_service: SharedServiceState::Ready,
        shared_card_unsupported: false,
        ..idle_shared
    };
    assert_eq!(
        evaluate_model_load_gpu(&post_fault_with_kept_clients),
        ModelLoadGpuAction::AttachSharedCard
    );

    // CPU-only request, already-ready compute, direct-GPU lease, hypervisor, and unavailable service fallback.
    assert_eq!(
        evaluate_model_load_gpu(&ModelLoadGpuInputs {
            requested_backend: PreferredBackend::Cpu,
            ..idle_shared
        }),
        ModelLoadGpuAction::CpuOnly
    );
    assert_eq!(
        evaluate_model_load_gpu(&ModelLoadGpuInputs {
            compute_already_ready: true,
            ..idle_shared
        }),
        ModelLoadGpuAction::UseExistingCompute
    );
    assert_eq!(
        evaluate_model_load_gpu(&ModelLoadGpuInputs {
            direct_gpu_active: true,
            ..idle_shared
        }),
        ModelLoadGpuAction::CpuOnly
    );
    assert_eq!(
        evaluate_model_load_gpu(&ModelLoadGpuInputs {
            capabilities: GpuHostCapabilities {
                is_hypervisor: true,
                ..cap_64g_shared()
            },
            ..idle_shared
        }),
        ModelLoadGpuAction::CpuOnly
    );
    assert_eq!(
        evaluate_model_load_gpu(&ModelLoadGpuInputs {
            shared_service: SharedServiceState::Unavailable,
            ..idle_shared
        }),
        ModelLoadGpuAction::InitNativeGsp
    );
}

#[test]
fn mode_tags_and_system_config_gpu_mode_roundtrip() {
    for mode in [
        GpuStartupMode::None,
        GpuStartupMode::NativeGsp,
        GpuStartupMode::SharedGpuService,
    ] {
        assert_eq!(GpuStartupMode::from_u8(mode.to_u8()), mode);
        assert!(!mode.as_str().is_empty());
    }
    assert_eq!(GpuModePreference::parse("auto"), Some(GpuModePreference::Auto));
    assert_eq!(GpuModePreference::parse("native"), Some(GpuModePreference::NativeOnly));
    assert_eq!(GpuModePreference::parse("native_only"), Some(GpuModePreference::NativeOnly));
    assert_eq!(GpuModePreference::parse("linux_free"), Some(GpuModePreference::NativeOnly));
    assert_eq!(GpuModePreference::parse("last_owner"), None);

    // Default Auto omits gpu.mode from CRANCFG.DAT so existing installations stay byte-compatible.
    let default_cfg = SystemConfig::default();
    let default_bytes = default_cfg.encode().unwrap();
    let default_text = core::str::from_utf8(&default_bytes[12..]).unwrap();
    assert!(!default_text.contains("gpu.mode="));
    assert_eq!(SystemConfig::decode(&default_bytes).unwrap(), default_cfg);

    // Explicit NativeOnly persists cleanly as gpu.mode=native and round-trips.
    let mut native_cfg = SystemConfig::default();
    native_cfg.set_gpu_mode(GpuModePreference::NativeOnly);
    let native_bytes = native_cfg.encode().unwrap();
    let native_text = core::str::from_utf8(&native_bytes[12..]).unwrap();
    assert!(native_text.contains("gpu.mode=native\n"));
    let decoded = SystemConfig::decode(&native_bytes).unwrap();
    assert_eq!(decoded.gpu_mode, GpuModePreference::NativeOnly);
    assert_eq!(decoded, native_cfg);
}
