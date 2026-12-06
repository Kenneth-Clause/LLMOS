use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use tracing::{debug, warn};

/// Snapshot of GPU hardware telemetry polled at `poll_interval_ms`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct TelemetrySample {
    pub timestamp_ms: u64,
    pub power_watts: f32,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub vram_pressure: f32,
    pub pcie_rx_kb_s: u32,
    pub pcie_tx_kb_s: u32,
}

impl Default for TelemetrySample {
    fn default() -> Self {
        Self {
            timestamp_ms: now_epoch_ms(),
            power_watts: 12.0,
            vram_used_bytes: 0,
            vram_total_bytes: 16 * 1024 * 1024 * 1024,
            vram_pressure: 0.0,
            pcie_rx_kb_s: 0,
            pcie_tx_kb_s: 0,
        }
    }
}

/// Shared atomic counters used by `SimulatedVmmPool` to drive closed-loop telemetry.
#[derive(Debug, Default)]
pub struct SimHardwareState {
    pub mapped_slots: AtomicUsize,
    pub mapped_bytes: AtomicUsize,
}

#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Spawns a 20ms NVML polling loop on a dedicated OS thread.
#[cfg(feature = "cuda")]
pub fn spawn_nvml_telemetry(
    device_index: u32,
    poll_interval_ms: u64,
) -> anyhow::Result<watch::Receiver<TelemetrySample>> {
    use nvml_wrapper::enum_wrappers::device::PcieUtilCounter;
    use nvml_wrapper::Nvml;

    let nvml = Nvml::init()?;
    let device = nvml.device_by_index(device_index)?;

    let initial = read_nvml_sample(&device);
    let (tx, rx) = watch::channel(initial);
    let interval = Duration::from_millis(poll_interval_ms.max(5));

    std::thread::Builder::new()
        .name("nvml-telemetry".to_string())
        .spawn(move || {
            // Re-acquire device handle inside the thread for Send safety.
            let Ok(nvml_local) = Nvml::init() else {
                warn!("NVML failed to initialize inside telemetry thread");
                return;
            };
            let Ok(dev) = nvml_local.device_by_index(device_index) else {
                warn!(device_index, "NVML device lookup failed");
                return;
            };
            loop {
                let sample = read_nvml_sample(&dev);
                if tx.send(sample).is_err() {
                    debug!("telemetry receiver dropped; exiting NVML thread");
                    break;
                }
                std::thread::sleep(interval);
            }

            fn read_pcie(dev: &nvml_wrapper::Device<'_>, dir: PcieUtilCounter) -> u32 {
                dev.pcie_throughput(dir).unwrap_or(0)
            }
            let _ = read_pcie;
        })?;

    Ok(rx)
}

#[cfg(feature = "cuda")]
fn read_nvml_sample(device: &nvml_wrapper::Device<'_>) -> TelemetrySample {
    use nvml_wrapper::enum_wrappers::device::PcieUtilCounter;

    let power_watts = device
        .power_usage()
        .map(|mw| mw as f32 / 1000.0)
        .unwrap_or(0.0);
    let (vram_used_bytes, vram_total_bytes, vram_pressure) = match device.memory_info() {
        Ok(mem) => {
            let pressure = if mem.total > 0 {
                mem.used as f32 / mem.total as f32
            } else {
                0.0
            };
            (mem.used, mem.total, pressure)
        }
        Err(_) => (0, 1, 0.0),
    };
    let pcie_rx_kb_s = device.pcie_throughput(PcieUtilCounter::Receive).unwrap_or(0);
    let pcie_tx_kb_s = device.pcie_throughput(PcieUtilCounter::Send).unwrap_or(0);

    TelemetrySample {
        timestamp_ms: now_epoch_ms(),
        power_watts,
        vram_used_bytes,
        vram_total_bytes,
        vram_pressure,
        pcie_rx_kb_s,
        pcie_tx_kb_s,
    }
}

/// Spawns a synthetic telemetry producer for hardware-free closed-loop testing.
pub fn spawn_simulated_telemetry(
    sim_state: Arc<SimHardwareState>,
    poll_interval_ms: u64,
    vram_total_bytes: u64,
) -> watch::Receiver<TelemetrySample> {
    let initial = compute_sim_sample(&sim_state, vram_total_bytes);
    let (tx, rx) = watch::channel(initial);
    let interval = Duration::from_millis(poll_interval_ms.max(5));

    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        loop {
            ticker.tick().await;
            let sample = compute_sim_sample(&sim_state, vram_total_bytes);
            if tx.send(sample).is_err() {
                break;
            }
        }
    });

    rx
}

pub fn compute_sim_sample(sim_state: &SimHardwareState, vram_total_bytes: u64) -> TelemetrySample {
    let slots = sim_state.mapped_slots.load(Ordering::Relaxed) as f32;
    let bytes = sim_state.mapped_bytes.load(Ordering::Relaxed) as u64;
    let total = vram_total_bytes.max(1);
    TelemetrySample {
        timestamp_ms: now_epoch_ms(),
        power_watts: 12.0 + slots * 2.4,
        vram_used_bytes: bytes,
        vram_total_bytes: total,
        vram_pressure: (bytes as f32 / total as f32).clamp(0.0, 1.0),
        pcie_rx_kb_s: 0,
        pcie_tx_kb_s: 0,
    }
}
