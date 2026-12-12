//! Emit a four-button compiler input for the high-address link check.
use cranos_runtime::interactive::Program;

fn main() {
    let program = Program::parse(
        "Timer",
        "Start: running = true;\nPause: running = false;\nReset: running = false; ms = 0; count = 0;\nLap: count += 1;",
        "Laps",
    )
    .unwrap();
    print!("{}", program.rust());
}
