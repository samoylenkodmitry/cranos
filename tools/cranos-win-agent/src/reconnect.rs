use std::time::Duration;

const WORKED: Duration = Duration::from_secs(1);

pub fn pause_before_connect(connected: Duration) -> Duration {
    if connected >= WORKED {
        Duration::ZERO
    } else {
        Duration::from_millis(250)
    }
}
