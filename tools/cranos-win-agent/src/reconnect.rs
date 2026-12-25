use std::time::Duration;

/// A connection that lived for a shorter time did not work.
const WORKED: Duration = Duration::from_secs(1);

/// The pause between the end of a connection and the next try. Each copy of a stored Windows loses its connection
/// at its start while a person waits for a program, so a connection that worked needs no pause. A gateway that
/// closes each connection at once gets the long pause.
pub fn pause_before_connect(connected: Duration) -> Duration {
    if connected >= WORKED { Duration::ZERO } else { Duration::from_millis(250) }
}
