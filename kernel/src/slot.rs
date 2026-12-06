/// Represents a single synthetic "micro-LLM" tensor slice managed via CUDA VMM.
#[derive(Debug, Clone)]
pub struct TensorSlot {
    pub id: u64,
    /// Reserved virtual address (`cuMemAddressReserve`).
    pub vmm_ptr: u64,
    /// Mapped physical VRAM allocation handle (`None` = paged / evicted).
    pub phys_handle: Option<u64>,
    pub size_bytes: usize,
    /// Salience score in `[0.0, 1.0]`: boosted on fire, eroded by subtractive decay.
    pub salience: f32,
    pub last_fired_ms: u64,
}

impl TensorSlot {
    pub fn new(id: u64, vmm_ptr: u64, size_bytes: usize, now_ms: u64) -> Self {
        Self {
            id,
            vmm_ptr,
            phys_handle: None,
            size_bytes,
            salience: 0.75,
            last_fired_ms: now_ms,
        }
    }

    #[inline]
    pub fn is_mapped(&self) -> bool {
        self.phys_handle.is_some()
    }

    #[inline]
    pub fn boost(&mut self, delta: f32, now_ms: u64) {
        self.salience = (self.salience + delta).clamp(0.0, 1.0);
        self.last_fired_ms = now_ms;
    }

    #[inline]
    pub fn decay(&mut self, amount: f32) {
        self.salience = (self.salience - amount).max(0.0);
    }
}

/// Configuration for the 30W TDP / VRAM governor loop.
#[derive(Debug, Clone)]
pub struct GovernorConfig {
    pub target_tdp_watts: f32,
    pub hard_ceiling_watts: f32,
    pub decay_rate: f32,
    pub poll_interval_ms: u64,
    pub vram_pressure_limit: f32,
    pub slot_size_bytes: usize,
    pub max_slots: usize,
    pub eviction_salience_floor: f32,
    pub hysteresis_watts: f32,
    pub burn_iters: u32,
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self {
            target_tdp_watts: 30.0,
            hard_ceiling_watts: 28.5,
            decay_rate: 0.02,
            poll_interval_ms: 20,
            vram_pressure_limit: 0.82,
            slot_size_bytes: 64 * 1024 * 1024, // 64 MiB
            max_slots: 128,
            eviction_salience_floor: 0.05,
            hysteresis_watts: 1.0,
            burn_iters: 512,
        }
    }
}
