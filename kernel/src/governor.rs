use std::time::Duration;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::slot::{GovernorConfig, TensorSlot};
use crate::telemetry::{now_epoch_ms, TelemetrySample};
use crate::vmm_pool::VmmPool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorAction {
    ProbeSpawn,
    ProbeRemap,
    EvictPower,
    EvictVram,
    Hold,
}

#[derive(Debug, Clone)]
pub struct GovernorTickReport {
    pub tick: u64,
    pub action: GovernorAction,
    pub power_watts: f32,
    pub vram_pressure: f32,
    pub active_slots: usize,
    pub reserved_slots: usize,
    pub gemm_dispatch_us: u64,
}

/// Closed-loop 30W TDP + VRAM VMM governor.
pub struct Governor {
    pub config: GovernorConfig,
    pub pool: VmmPool,
    pub slots: Vec<TensorSlot>,
    telemetry_rx: watch::Receiver<TelemetrySample>,
    next_slot_id: u64,
    ema_tick_us: f64,
    tick_count: u64,
}

impl Governor {
    pub fn new(
        config: GovernorConfig,
        pool: VmmPool,
        telemetry_rx: watch::Receiver<TelemetrySample>,
    ) -> Self {
        Self {
            config,
            pool,
            slots: Vec::new(),
            telemetry_rx,
            next_slot_id: 1,
            ema_tick_us: 0.0,
            tick_count: 0,
        }
    }

    pub fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_mapped()).count()
    }

    /// Executes one control tick: Decay & Fire -> Evict -> Probe.
    pub fn tick(&mut self, now_ms: u64) -> anyhow::Result<GovernorTickReport> {
        self.tick_count += 1;
        let sample = *self.telemetry_rx.borrow();
        let mut total_gemm_us: u64 = 0;

        // 1. Decay & Fire: rotate active subset so idle slots experience subtractive decay.
        let mapped_indices: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| s.is_mapped().then_some(idx))
            .collect();

        let fire_stride = 2usize;
        let fire_phase = (self.tick_count as usize) % fire_stride;
        for (pos, &idx) in mapped_indices.iter().enumerate() {
            let should_fire = pos % fire_stride == fire_phase || mapped_indices.len() <= 1;
            if should_fire {
                let dt = self.pool.launch_fp16_gemm(&self.slots[idx], self.config.burn_iters)?;
                total_gemm_us += dt;
                self.slots[idx].boost(0.05, now_ms);
            } else {
                self.slots[idx].decay(self.config.decay_rate);
            }
        }

        // Decay unmapped (paged) slots as well.
        for slot in self.slots.iter_mut().filter(|s| !s.is_mapped()) {
            slot.decay(self.config.decay_rate);
        }

        // Update EMA of GEMM dispatch latency after warmup ticks.
        if total_gemm_us > 0 {
            if self.ema_tick_us == 0.0 {
                self.ema_tick_us = total_gemm_us as f64;
            } else {
                self.ema_tick_us = self.ema_tick_us * 0.85 + (total_gemm_us as f64) * 0.15;
            }
        }

        // 2. Evict coldest slots if power crosses hard ceiling or VRAM pressure >= limit.
        let over_power = sample.power_watts >= self.config.hard_ceiling_watts;
        let over_vram = sample.vram_pressure >= self.config.vram_pressure_limit;

        if over_power || over_vram {
            self.evict_coldest(1)?;
            let action = if over_power {
                GovernorAction::EvictPower
            } else {
                GovernorAction::EvictVram
            };
            return Ok(self.build_report(action, sample, total_gemm_us));
        }

        // Also drop any mapped slot whose salience decayed below floor.
        for idx in 0..self.slots.len() {
            if self.slots[idx].is_mapped()
                && self.slots[idx].salience <= self.config.eviction_salience_floor
            {
                self.pool.unmap_slot(&mut self.slots[idx])?;
            }
        }

        // 3. Probe: expand while safely below ceiling and latency remains flat.
        let latency_flat = self.tick_count < 8
            || self.ema_tick_us <= 0.0
            || (total_gemm_us as f64) <= self.ema_tick_us * 2.5;
        let power_headroom =
            sample.power_watts < (self.config.hard_ceiling_watts - self.config.hysteresis_watts);
        let vram_headroom = sample.vram_pressure < (self.config.vram_pressure_limit - 0.05);

        let action = if power_headroom && vram_headroom && latency_flat {
            if let Some(evicted_idx) = self.slots.iter().position(|s| !s.is_mapped()) {
                match self.pool.map_slot(&mut self.slots[evicted_idx]) {
                    Ok(()) => {
                        let dt = self
                            .pool
                            .launch_fp16_gemm(&self.slots[evicted_idx], self.config.burn_iters)?;
                        total_gemm_us += dt;
                        self.slots[evicted_idx].boost(0.25, now_ms);
                        GovernorAction::ProbeRemap
                    }
                    Err(err) => {
                        warn!(error = %err, "remap hit VRAM limit; evicting coldest slot");
                        self.evict_coldest(1)?;
                        GovernorAction::EvictVram
                    }
                }
            } else if self.slots.len() < self.config.max_slots {
                let id = self.next_slot_id;
                self.next_slot_id += 1;
                let mut slot = self
                    .pool
                    .reserve_slot(id, self.config.slot_size_bytes, now_ms)?;
                match self.pool.map_slot(&mut slot) {
                    Ok(()) => {
                        let dt = self.pool.launch_fp16_gemm(&slot, self.config.burn_iters)?;
                        total_gemm_us += dt;
                        slot.boost(0.10, now_ms);
                        self.slots.push(slot);
                        GovernorAction::ProbeSpawn
                    }
                    Err(err) => {
                        warn!(error = %err, "spawn hit VRAM limit; freeing probe & evicting coldest");
                        let _ = self.pool.free_slot(&mut slot);
                        self.evict_coldest(1)?;
                        GovernorAction::EvictVram
                    }
                }
            } else {
                GovernorAction::Hold
            }
        } else {
            GovernorAction::Hold
        };

        Ok(self.build_report(action, sample, total_gemm_us))
    }

    fn evict_coldest(&mut self, count: usize) -> anyhow::Result<()> {
        let mut mapped: Vec<(usize, f32, u64)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_mapped())
            .map(|(idx, s)| (idx, s.salience, s.last_fired_ms))
            .collect();

        mapped.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.2.cmp(&b.2))
        });

        for (idx, salience, _) in mapped.into_iter().take(count) {
            let slot_id = self.slots[idx].id;
            self.pool.unmap_slot(&mut self.slots[idx])?;
            warn!(slot_id, salience, "evicted cold VMM slot");
        }
        Ok(())
    }

    fn build_report(
        &self,
        action: GovernorAction,
        sample: TelemetrySample,
        gemm_dispatch_us: u64,
    ) -> GovernorTickReport {
        GovernorTickReport {
            tick: self.tick_count,
            action,
            power_watts: sample.power_watts,
            vram_pressure: sample.vram_pressure,
            active_slots: self.active_slot_count(),
            reserved_slots: self.slots.len(),
            gemm_dispatch_us,
        }
    }

    /// Runs the continuous governor event loop until `max_ticks` or Ctrl+C.
    pub async fn run(&mut self, max_ticks: Option<u64>) -> anyhow::Result<()> {
        let mut interval =
            tokio::time::interval(Duration::from_millis(self.config.poll_interval_ms.max(5)));
        let ctrl_c = tokio::signal::ctrl_c();
        tokio::pin!(ctrl_c);

        let mut min_watts = f32::MAX;
        let mut max_watts = 0.0f32;
        let mut sum_watts = 0.0f64;
        let mut ticks_sampled = 0u64;
        let mut peak_active_slots = 0usize;
        let mut peak_mapped_bytes = 0usize;
        let mut total_spawns = 0u64;
        let mut total_evictions = 0u64;

        loop {
            tokio::select! {
                _ = &mut ctrl_c => {
                    info!("shutdown signal received; releasing VMM slots");
                    break;
                }
                _ = interval.tick() => {
                    let report = self.tick(now_epoch_ms())?;
                    min_watts = min_watts.min(report.power_watts);
                    max_watts = max_watts.max(report.power_watts);
                    sum_watts += report.power_watts as f64;
                    ticks_sampled += 1;
                    peak_active_slots = peak_active_slots.max(report.active_slots);
                    peak_mapped_bytes = peak_mapped_bytes.max(self.pool.mapped_bytes());
                    match report.action {
                        GovernorAction::ProbeSpawn | GovernorAction::ProbeRemap => total_spawns += 1,
                        GovernorAction::EvictPower | GovernorAction::EvictVram => total_evictions += 1,
                        GovernorAction::Hold => {}
                    }
                    if report.tick % 10 == 0 || matches!(report.action, GovernorAction::EvictPower | GovernorAction::EvictVram) {
                        info!(
                            tick = report.tick,
                            action = ?report.action,
                            power_w = format_args!("{:.2}", report.power_watts),
                            vram_pct = format_args!("{:.1}", report.vram_pressure * 100.0),
                            active_slots = report.active_slots,
                            reserved_slots = report.reserved_slots,
                            gemm_us = report.gemm_dispatch_us,
                            "governor tick"
                        );
                    }
                    if let Some(limit) = max_ticks {
                        if report.tick >= limit {
                            info!(ticks = report.tick, "reached max_ticks; shutting down");
                            break;
                        }
                    }
                }
            }
        }

        let avg_watts = if ticks_sampled > 0 {
            sum_watts / ticks_sampled as f64
        } else {
            0.0
        };
        info!(
            ticks = ticks_sampled,
            min_w = format_args!("{:.2}", if min_watts == f32::MAX { 0.0 } else { min_watts }),
            avg_w = format_args!("{:.2}", avg_watts),
            max_w = format_args!("{:.2}", max_watts),
            peak_active_slots,
            peak_mapped_mb = peak_mapped_bytes / (1024 * 1024),
            total_spawns,
            total_evictions,
            "governor run summary"
        );

        self.shutdown()?;
        Ok(())
    }

    pub fn shutdown(&mut self) -> anyhow::Result<()> {
        for slot in &mut self.slots {
            self.pool.free_slot(slot)?;
        }
        self.slots.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{compute_sim_sample, SimHardwareState};
    use crate::vmm_pool::SimulatedVmmPool;
    use std::sync::Arc;

    #[test]
    fn test_probe_decay_and_power_eviction() {
        let sim_state = Arc::new(SimHardwareState::default());
        let vram_total = 16 * 1024 * 1024 * 1024u64;
        let (tx, rx) = watch::channel(compute_sim_sample(&sim_state, vram_total));

        let config = GovernorConfig {
            target_tdp_watts: 30.0,
            hard_ceiling_watts: 28.5,
            decay_rate: 0.05,
            poll_interval_ms: 20,
            slot_size_bytes: 64 * 1024 * 1024,
            max_slots: 32,
            ..Default::default()
        };

        let pool = VmmPool::Simulated(SimulatedVmmPool::new(Arc::clone(&sim_state)));
        let mut gov = Governor::new(config, pool, rx);

        // Expand until simulated power approaches hard ceiling (~28.5W).
        let mut saw_eviction = false;
        for step in 0..25u64 {
            let sample = compute_sim_sample(&sim_state, vram_total);
            let _ = tx.send(sample);
            let report = gov.tick(1000 + step * 20).unwrap();
            if report.action == GovernorAction::EvictPower {
                saw_eviction = true;
            }
        }

        assert!(gov.active_slot_count() > 0, "expected active slots mapped");
        assert!(
            saw_eviction || gov.active_slot_count() <= 7,
            "expected power ceiling to cap/evict slots"
        );
        gov.shutdown().unwrap();
        assert_eq!(gov.active_slot_count(), 0);
    }

    #[test]
    fn test_vram_pressure_triggers_eviction() {
        let sim_state = Arc::new(SimHardwareState::default());
        let vram_total = 256 * 1024 * 1024u64; // 256 MiB small pool
        let (tx, rx) = watch::channel(compute_sim_sample(&sim_state, vram_total));

        let config = GovernorConfig {
            hard_ceiling_watts: 200.0, // isolate VRAM pressure
            vram_pressure_limit: 0.75,
            slot_size_bytes: 64 * 1024 * 1024,
            ..Default::default()
        };

        let pool = VmmPool::Simulated(SimulatedVmmPool::new(Arc::clone(&sim_state)));
        let mut gov = Governor::new(config, pool, rx);

        let mut saw_vram_evict = false;
        for step in 0..10u64 {
            let _ = tx.send(compute_sim_sample(&sim_state, vram_total));
            let report = gov.tick(2000 + step * 20).unwrap();
            if report.action == GovernorAction::EvictVram {
                saw_vram_evict = true;
                break;
            }
        }

        assert!(saw_vram_evict, "expected VRAM pressure limit to trigger eviction");
        gov.shutdown().unwrap();
    }
}
