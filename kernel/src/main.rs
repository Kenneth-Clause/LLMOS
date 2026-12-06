mod governor;
mod slot;
mod telemetry;
mod vmm_pool;

use std::sync::Arc;

use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::governor::Governor;
use crate::slot::GovernorConfig;
use crate::telemetry::{spawn_simulated_telemetry, SimHardwareState};
use crate::vmm_pool::{SimulatedVmmPool, VmmPool};

#[derive(Debug, Parser)]
#[command(name = "neuro-kernel", about = "Loader-free GPU VMM & 30W TDP governor")]
struct Cli {
    /// Target TDP cap in watts.
    #[arg(long, default_value_t = 30.0)]
    tdp_cap: f32,

    /// Hard ceiling wattage before immediate slot eviction.
    #[arg(long)]
    hard_ceiling: Option<f32>,

    /// Subtractive salience decay applied per tick.
    #[arg(long, default_value_t = 0.02)]
    decay_rate: f32,

    /// NVML telemetry poll interval in milliseconds.
    #[arg(long, default_value_t = 20)]
    poll_interval_ms: u64,

    /// Physical VRAM chunk size per TensorSlot in MiB.
    #[arg(long, default_value_t = 64)]
    slot_mb: usize,

    /// FMA loop iterations per FP16 burn kernel launch.
    #[arg(long, default_value_t = 512)]
    burn_iters: u32,

    /// CUDA/NVML GPU device index.
    #[arg(long, default_value_t = 0)]
    device: u32,

    /// Optional maximum tick count before exiting cleanly.
    #[arg(long)]
    max_ticks: Option<u64>,

    /// Run closed-loop software simulation instead of CUDA/NVML hardware.
    #[arg(long, default_value_t = false)]
    simulate: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let hard_ceiling = cli.hard_ceiling.unwrap_or((cli.tdp_cap - 1.5).max(1.0));

    let config = GovernorConfig {
        target_tdp_watts: cli.tdp_cap,
        hard_ceiling_watts: hard_ceiling,
        decay_rate: cli.decay_rate,
        poll_interval_ms: cli.poll_interval_ms,
        slot_size_bytes: cli.slot_mb * 1024 * 1024,
        burn_iters: cli.burn_iters,
        ..Default::default()
    };

    info!(
        tdp_cap_w = config.target_tdp_watts,
        hard_ceiling_w = config.hard_ceiling_watts,
        poll_ms = config.poll_interval_ms,
        slot_mb = cli.slot_mb,
        burn_iters = config.burn_iters,
        simulate = cli.simulate,
        "starting neuro-kernel governor"
    );

    let (pool, telemetry_rx) = build_backend(&cli, &config)?;
    let mut gov = Governor::new(config, pool, telemetry_rx);
    gov.run(cli.max_ticks).await?;
    Ok(())
}

fn build_backend(
    cli: &Cli,
    config: &GovernorConfig,
) -> anyhow::Result<(VmmPool, tokio::sync::watch::Receiver<telemetry::TelemetrySample>)> {
    #[cfg(feature = "cuda")]
    if !cli.simulate {
        use crate::telemetry::spawn_nvml_telemetry;
        use crate::vmm_pool::CudaVmmPool;

        let pool = CudaVmmPool::new(cli.device as usize)?;
        let rx = spawn_nvml_telemetry(cli.device, config.poll_interval_ms)?;
        return Ok((VmmPool::Cuda(pool), rx));
    }

    let sim_state = Arc::new(SimHardwareState::default());
    let rx = spawn_simulated_telemetry(
        Arc::clone(&sim_state),
        config.poll_interval_ms,
        16 * 1024 * 1024 * 1024,
    );
    let pool = VmmPool::Simulated(SimulatedVmmPool::new(sim_state));
    Ok((pool, rx))
}
