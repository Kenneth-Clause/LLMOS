use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::slot::TensorSlot;
use crate::telemetry::SimHardwareState;

/// Embedded PTX kernel for zero-toolkit FP16 workload burn via `nvcuda.dll`.
#[cfg(feature = "cuda")]
const FP16_BURN_PTX: &std::ffi::CStr = c".version 7.0
.target sm_70
.address_size 64

.visible .entry fp16_burn(
    .param .u64 ptr_a,
    .param .u64 ptr_b,
    .param .u64 ptr_c,
    .param .u32 n_pairs,
    .param .u32 iters
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [n_pairs];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;

    mul.wide.u32 %rd1, %r4, 4;
    ld.param.u64 %rd2, [ptr_a];
    ld.param.u64 %rd3, [ptr_b];
    ld.param.u64 %rd4, [ptr_c];
    add.u64 %rd5, %rd2, %rd1;
    add.u64 %rd6, %rd3, %rd1;
    add.u64 %rd7, %rd4, %rd1;

    ld.global.b32 %r6, [%rd5];
    ld.global.b32 %r7, [%rd6];
    ld.global.b32 %r3, [%rd7];

    ld.param.u32 %r2, [iters];
    mov.u32 %r1, 0;
LOOP:
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra STORE;
    fma.rn.f16x2 %r3, %r6, %r7, %r3;
    fma.rn.f16x2 %r3, %r7, %r6, %r3;
    add.u32 %r1, %r1, 1;
    bra LOOP;

STORE:
    st.global.b32 [%rd7], %r3;
DONE:
    ret;
}
";

/// Unified GPU VMM pool supporting real CUDA Driver PTX or closed-loop simulation.
pub enum VmmPool {
    #[cfg(feature = "cuda")]
    Cuda(CudaVmmPool),
    Simulated(SimulatedVmmPool),
}

impl VmmPool {
    pub fn reserve_slot(&mut self, id: u64, requested_bytes: usize, now_ms: u64) -> anyhow::Result<TensorSlot> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.reserve_slot(id, requested_bytes, now_ms),
            Self::Simulated(pool) => pool.reserve_slot(id, requested_bytes, now_ms),
        }
    }

    pub fn map_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.map_slot(slot),
            Self::Simulated(pool) => pool.map_slot(slot),
        }
    }

    pub fn unmap_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.unmap_slot(slot),
            Self::Simulated(pool) => pool.unmap_slot(slot),
        }
    }

    pub fn free_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.free_slot(slot),
            Self::Simulated(pool) => pool.free_slot(slot),
        }
    }

    /// Queues an async FP16 workload on the slot and returns dispatch latency in microseconds.
    pub fn launch_fp16_gemm(&mut self, slot: &TensorSlot, burn_iters: u32) -> anyhow::Result<u64> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.launch_fp16_gemm(slot, burn_iters),
            Self::Simulated(pool) => pool.launch_fp16_gemm(slot, burn_iters),
        }
    }

    pub fn mapped_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pool) => pool.mapped_bytes,
            Self::Simulated(pool) => pool.mapped_bytes,
        }
    }
}

/// Hardware-free VMM pool used for unit tests and `--simulate` runs.
pub struct SimulatedVmmPool {
    sim_state: Arc<SimHardwareState>,
    next_vaddr: u64,
    next_handle: u64,
    mapped_bytes: usize,
    granularity: usize,
}

impl SimulatedVmmPool {
    pub fn new(sim_state: Arc<SimHardwareState>) -> Self {
        Self {
            sim_state,
            next_vaddr: 0x1000_0000_0000,
            next_handle: 1,
            mapped_bytes: 0,
            granularity: 2 * 1024 * 1024, // 2 MiB VMM page granularity
        }
    }

    fn align_up(&self, size: usize) -> usize {
        let g = self.granularity.max(1);
        size.max(g).div_ceil(g) * g
    }

    pub fn reserve_slot(&mut self, id: u64, requested_bytes: usize, now_ms: u64) -> anyhow::Result<TensorSlot> {
        let aligned = self.align_up(requested_bytes);
        let ptr = self.next_vaddr;
        self.next_vaddr = self.next_vaddr.saturating_add(aligned as u64);
        Ok(TensorSlot::new(id, ptr, aligned, now_ms))
    }

    pub fn map_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        if slot.is_mapped() {
            return Ok(());
        }
        let handle = self.next_handle;
        self.next_handle += 1;
        slot.phys_handle = Some(handle);
        self.mapped_bytes += slot.size_bytes;
        self.sim_state.mapped_slots.fetch_add(1, Ordering::Relaxed);
        self.sim_state.mapped_bytes.fetch_add(slot.size_bytes, Ordering::Relaxed);
        Ok(())
    }

    pub fn unmap_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        if slot.phys_handle.take().is_some() {
            self.mapped_bytes = self.mapped_bytes.saturating_sub(slot.size_bytes);
            self.sim_state.mapped_slots.fetch_sub(1, Ordering::Relaxed);
            self.sim_state.mapped_bytes.fetch_sub(slot.size_bytes, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn free_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        self.unmap_slot(slot)?;
        slot.vmm_ptr = 0;
        Ok(())
    }

    pub fn launch_fp16_gemm(&mut self, slot: &TensorSlot, _burn_iters: u32) -> anyhow::Result<u64> {
        anyhow::ensure!(slot.is_mapped(), "cannot launch FP16 burn on unmapped slot {}", slot.id);
        let start = Instant::now();
        std::hint::black_box(slot.vmm_ptr);
        Ok(start.elapsed().as_micros().max(1) as u64)
    }
}

#[cfg(feature = "cuda")]
pub struct CudaVmmPool {
    _ctx: Arc<cudarc::driver::CudaContext>,
    device_ordinal: i32,
    granularity: usize,
    stream: cudarc::driver::sys::CUstream,
    module: cudarc::driver::sys::CUmodule,
    kernel: cudarc::driver::sys::CUfunction,
    mapped_bytes: usize,
    mapped_count: usize,
}

#[cfg(feature = "cuda")]
impl CudaVmmPool {
    pub fn new(device_ordinal: usize) -> anyhow::Result<Self> {
        use cudarc::driver::{sys, CudaContext};
        use std::ffi::c_void;

        let ctx = CudaContext::new(device_ordinal)?;
        ctx.bind_to_thread()?;

        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_ordinal as i32;

        let mut granularity: usize = 0;
        unsafe {
            check_cu(
                sys::cuMemGetAllocationGranularity(
                    &mut granularity,
                    &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                ),
                "cuMemGetAllocationGranularity",
            )?;
        }

        let mut stream: sys::CUstream = std::ptr::null_mut();
        unsafe {
            check_cu(
                sys::cuStreamCreate(&mut stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32),
                "cuStreamCreate",
            )?;
        }

        let mut module: sys::CUmodule = std::ptr::null_mut();
        let mut kernel: sys::CUfunction = std::ptr::null_mut();
        unsafe {
            check_cu(
                sys::cuModuleLoadData(&mut module, FP16_BURN_PTX.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            if let Err(e) = check_cu(
                sys::cuModuleGetFunction(&mut kernel, module, c"fp16_burn".as_ptr()),
                "cuModuleGetFunction",
            ) {
                let _ = sys::cuModuleUnload(module);
                let _ = sys::cuStreamDestroy_v2(stream);
                return Err(e);
            }
        }

        Ok(Self {
            _ctx: ctx,
            device_ordinal: device_ordinal as i32,
            granularity: granularity.max(2 * 1024 * 1024),
            stream,
            module,
            kernel,
            mapped_bytes: 0,
            mapped_count: 0,
        })
    }

    fn align_up(&self, size: usize) -> usize {
        size.max(self.granularity).div_ceil(self.granularity) * self.granularity
    }

    pub fn reserve_slot(&mut self, id: u64, requested_bytes: usize, now_ms: u64) -> anyhow::Result<TensorSlot> {
        use cudarc::driver::sys;
        let aligned = self.align_up(requested_bytes);
        let mut dptr: sys::CUdeviceptr = 0;
        unsafe {
            check_cu(
                sys::cuMemAddressReserve(&mut dptr, aligned, self.granularity, 0, 0),
                "cuMemAddressReserve",
            )?;
        }
        Ok(TensorSlot::new(id, dptr, aligned, now_ms))
    }

    pub fn map_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        if slot.is_mapped() {
            return Ok(());
        }

        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = self.device_ordinal;

        let mut handle: sys::CUmemGenericAllocationHandle = 0;
        unsafe {
            check_cu(
                sys::cuMemCreate(&mut handle, slot.size_bytes, &prop, 0),
                "cuMemCreate",
            )?;

            if let Err(e) = check_cu(
                sys::cuMemMap(slot.vmm_ptr as sys::CUdeviceptr, slot.size_bytes, 0, handle, 0),
                "cuMemMap",
            ) {
                let _ = sys::cuMemRelease(handle);
                return Err(e);
            }

            let mut access: sys::CUmemAccessDesc = std::mem::zeroed();
            access.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = self.device_ordinal;
            access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

            if let Err(e) = check_cu(
                sys::cuMemSetAccess(slot.vmm_ptr as sys::CUdeviceptr, slot.size_bytes, &access, 1),
                "cuMemSetAccess",
            ) {
                let _ = sys::cuMemUnmap(slot.vmm_ptr as sys::CUdeviceptr, slot.size_bytes);
                let _ = sys::cuMemRelease(handle);
                return Err(e);
            }

            // Fill with finite non-zero FP16 pattern (0x3838 ~= 0.527) so FMA performs real work.
            check_cu(
                sys::cuMemsetD8_v2(slot.vmm_ptr as sys::CUdeviceptr, 0x38, slot.size_bytes),
                "cuMemsetD8_v2",
            )?;
        }

        slot.phys_handle = Some(handle);
        self.mapped_bytes += slot.size_bytes;
        self.mapped_count += 1;
        Ok(())
    }

    pub fn unmap_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        let Some(handle) = slot.phys_handle.take() else {
            return Ok(());
        };
        unsafe {
            check_cu(sys::cuStreamSynchronize(self.stream), "cuStreamSynchronize")?;
            check_cu(
                sys::cuMemUnmap(slot.vmm_ptr as sys::CUdeviceptr, slot.size_bytes),
                "cuMemUnmap",
            )?;
            check_cu(sys::cuMemRelease(handle), "cuMemRelease")?;
        }
        self.mapped_bytes = self.mapped_bytes.saturating_sub(slot.size_bytes);
        self.mapped_count = self.mapped_count.saturating_sub(1);
        Ok(())
    }

    pub fn free_slot(&mut self, slot: &mut TensorSlot) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        self.unmap_slot(slot)?;
        if slot.vmm_ptr != 0 {
            unsafe {
                check_cu(
                    sys::cuMemAddressFree(slot.vmm_ptr as sys::CUdeviceptr, slot.size_bytes),
                    "cuMemAddressFree",
                )?;
            }
            slot.vmm_ptr = 0;
        }
        Ok(())
    }

    pub fn launch_fp16_gemm(&mut self, slot: &TensorSlot, burn_iters: u32) -> anyhow::Result<u64> {
        use cudarc::driver::sys;
        use std::ffi::c_void;

        anyhow::ensure!(slot.is_mapped(), "cannot launch FP16 burn on unmapped slot {}", slot.id);

        let bytes_per_slice = slot.size_bytes / 3;
        let n_pairs = ((bytes_per_slice / 4).min(262_144)) as u32;
        anyhow::ensure!(n_pairs >= 256, "slot {} too small for FP16 burn", slot.id);

        let stride_bytes = (bytes_per_slice as u64) & !3u64;
        let mut a_ptr: u64 = slot.vmm_ptr;
        let mut b_ptr: u64 = slot.vmm_ptr + stride_bytes;
        let mut c_ptr: u64 = slot.vmm_ptr + stride_bytes * 2;
        let mut n_pairs_arg: u32 = n_pairs;
        let mut iters_arg: u32 = burn_iters.max(1);

        let block_dim: u32 = 256;
        let grid_dim: u32 = n_pairs.div_ceil(block_dim);

        let mut params: [*mut c_void; 5] = [
            &mut a_ptr as *mut u64 as *mut c_void,
            &mut b_ptr as *mut u64 as *mut c_void,
            &mut c_ptr as *mut u64 as *mut c_void,
            &mut n_pairs_arg as *mut u32 as *mut c_void,
            &mut iters_arg as *mut u32 as *mut c_void,
        ];

        let start = Instant::now();
        unsafe {
            check_cu(
                sys::cuLaunchKernel(
                    self.kernel,
                    grid_dim,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )?;
        }
        Ok(start.elapsed().as_micros().max(1) as u64)
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaVmmPool {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        unsafe {
            if !self.module.is_null() {
                let _ = sys::cuModuleUnload(self.module);
            }
            if !self.stream.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.stream);
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn check_cu(res: cudarc::driver::sys::CUresult, op: &str) -> anyhow::Result<()> {
    if res == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        anyhow::bail!("CUDA Driver API error in {op}: {res:?}")
    }
}
