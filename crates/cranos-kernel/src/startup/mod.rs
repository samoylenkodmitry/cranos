//! Secondary devices run on the bootstrap CPU, with a regular desktop pass
//! between probes. A configured boot can drain the same sequence before use.

mod background;
mod state;
mod step;
mod summary;

pub use state::Startup;
