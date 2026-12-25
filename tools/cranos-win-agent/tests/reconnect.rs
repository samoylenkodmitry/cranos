use std::time::Duration;

use cranos_win_agent::reconnect::pause_before_connect;

#[test]
fn only_a_connection_that_worked_needs_no_pause() {
    assert_eq!(pause_before_connect(Duration::from_secs(20)), Duration::ZERO);
    assert_eq!(pause_before_connect(Duration::from_millis(5)), Duration::from_millis(250));
}
