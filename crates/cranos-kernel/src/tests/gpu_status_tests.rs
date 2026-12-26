use super::GpuStatus as Gpu;

#[test]
fn distinguish_handshake_from_registered_guests() {
    assert_eq!(Gpu::service(true, false, false, None), Gpu::Starting);
    for (n, text) in [
        (0, "Venus ready"),
        (1, "Venus 1 guest"),
        (3, "Venus 3 guests"),
    ] {
        assert_eq!(Gpu::service(true, false, false, Some(n)).label(), text);
    }
}

#[test]
fn cancellation_and_exit_override_a_cached_handshake() {
    assert_eq!(Gpu::service(true, false, true, Some(0)), Gpu::Stopping);
    assert_eq!(Gpu::service(false, false, false, Some(2)), Gpu::Failed);
    assert_eq!(Gpu::service(true, true, true, Some(1)), Gpu::Failed);
}
