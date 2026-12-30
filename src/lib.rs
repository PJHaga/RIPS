pub mod orchestrator;

use anyhow::Result;

/// Version of the RIPS tool.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Run the RIPS CLI with the given arguments.
pub fn run() -> Result<()> {
    orchestrator::run()
}
