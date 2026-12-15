use cranos_runtime::video_meter::VideoMeter;

#[test]
fn concurrent_video_sources_report_independent_rates_and_packetization_failures() {
    let mut desktop = VideoMeter::default();
    let mut game = VideoMeter::default();
    desktop.restart(1_000_000_000);
    game.restart(1_500_000_000);
    for _ in 0..60 {
        desktop.record(Some(25_000));
    }
    for _ in 0..17 {
        game.record(Some(125_000));
    }
    game.record(None);
    desktop.sample(2_000_000_000);
    game.sample(2_000_000_000);
    assert_eq!((desktop.fps, desktop.mbps), (60.0, 12.0));
    assert_eq!((game.input_fps, game.fps, game.mbps), (36.0, 34.0, 34.0));
    assert_eq!((game.frames, game.failures), (17, 1));
    game.sample(3_000_000_000);
    assert_eq!((game.input_fps, game.fps, game.mbps), (0.0, 0.0, 0.0));
}

#[test]
fn short_poll_retains_work_and_reattachment_discards_partial_rates_only() {
    let mut video = VideoMeter::default();
    video.restart(1_000_000_000);
    video.record(Some(250_000));
    video.sample(1_010_000_000);
    video.sample(900_000_000);
    video.sample(1_500_000_000);
    assert_eq!((video.fps, video.mbps), (2.0, 4.0));
    video.record(Some(500_000));
    video.restart(1_600_000_000);
    assert_eq!((video.fps, video.mbps), (0.0, 0.0));
    video.record(None);
    video.sample(2_600_000_000);
    assert_eq!((video.input_fps, video.fps, video.mbps), (1.0, 0.0, 0.0));
    assert_eq!((video.frames, video.failures), (2, 1));
}
