const DEFAULT_PROBLEM_SIZE: usize = 1_000_000;
const DEFAULT_REPS: u32 = 160;

const IEND: usize = DEFAULT_PROBLEM_SIZE;
pub const COEFFLEN: usize = 16;
const INLEN: usize = IEND + COEFFLEN - 1;

const THREADS_PER_BLOCK: u32 = 256;
const BLOCKS: u32 = (IEND as u32).div_ceil(THREADS_PER_BLOCK);

use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

use crate::common::gpu::{copy_back, module, stream};
use crate::common::data_utils::{
    alloc_and_init_data_const, alloc_and_init_data_rand_value, calc_checksum, free,
};
use crate::common::kernel_base::KernelBase;
use crate::kernel_name;

use crate::common::types::{to_real, Real};

pub struct Fir {
    m_in: *mut Real,
    m_out: *mut Real,
    coeff: *mut Real,

    module: Option<kernels::LoadedModule>,
    p_m_in: Option<DeviceBuffer<Real>>,
    p_m_out: Option<DeviceBuffer<Real>>,
    p_coeff: Option<DeviceBuffer<Real>>,
}

impl Fir {
    pub const INIT: Self = Fir {
        m_in: core::ptr::null_mut(),
        m_out: core::ptr::null_mut(),
        coeff: core::ptr::null_mut(),

        module: None,
        p_m_in: None,
        p_m_out: None,
        p_coeff: None,
    };
}

impl KernelBase for Fir {
    fn name(&self) -> &'static str {
        kernel_name!("FIR")
    }

    fn default_problem_size(&self) -> usize {
        DEFAULT_PROBLEM_SIZE
    }

    fn default_reps(&self) -> u32 {
        DEFAULT_REPS
    }

    fn setup(&mut self) {
        unsafe {
            self.m_in = alloc_and_init_data_rand_value(INLEN);
            self.m_out = alloc_and_init_data_const(IEND, to_real(0.0));

            // Allocate coeff on the heap as well, so the Preload handle does not
            // borrow from inside `self`.
            //
            // This random-inits first, then we overwrite with the hard-coded FIR
            // coefficients below.
            self.coeff = alloc_and_init_data_rand_value(COEFFLEN);

            let coeff: &mut [Real; COEFFLEN] = &mut *(self.coeff as *mut [Real; COEFFLEN]);

            *coeff = [
                to_real(3.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(3.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(3.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(-1.0),
                to_real(3.0),
            ];
        }

        let m_in_ref: &[Real; INLEN] = unsafe { &*(self.m_in as *const [Real; INLEN]) };

        let m_out_ref: &mut [Real; IEND] = unsafe { &mut *(self.m_out as *mut [Real; IEND]) };

        let coeff_ref: &[Real; COEFFLEN] = unsafe { &*(self.coeff as *const [Real; COEFFLEN]) };

        self.module = Some(kernels::from_module(module()).expect("FIR module load failed"));

        self.p_m_in = Some(DeviceBuffer::from_host(stream(), m_in_ref).unwrap());
        self.p_m_out = Some(DeviceBuffer::from_host(stream(), m_out_ref).unwrap());
        self.p_coeff = Some(DeviceBuffer::from_host(stream(), coeff_ref).unwrap());
    }

    fn run_kernel(&mut self) {
        let Some(module) = self.module.as_ref() else {
            return;
        };
        let Some(p_m_in) = self.p_m_in.as_ref() else {
            return;
        };
        let Some(p_m_out) = self.p_m_out.as_mut() else {
            return;
        };
        let Some(p_coeff) = self.p_coeff.as_ref() else {
            return;
        };

        unsafe {
            module.fir(
                stream(),
                LaunchConfig {
                    grid_dim: (BLOCKS, 1, 1),
                    block_dim: (THREADS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
                p_m_out,
                p_m_in,
                p_coeff,
                COEFFLEN,
                IEND,
            )
        }
        .expect("fir launch failed");
    }

    fn update_checksum(&self) -> f64 {
        unsafe { calc_checksum(self.m_out as *const Real, IEND) }
    }

    fn tear_down(&mut self) -> f64 {
        // Drop all offload mappings before freeing the corresponding host memory.
        unsafe { copy_back(self.p_m_out.take(), self.m_out, IEND) };
        drop(self.p_m_in.take());
        drop(self.p_coeff.take());
        drop(self.module.take());
        let ck = self.update_checksum();

        unsafe {
            if !self.m_in.is_null() {
                free(self.m_in);
                self.m_in = core::ptr::null_mut();
            }

            if !self.m_out.is_null() {
                free(self.m_out);
                self.m_out = core::ptr::null_mut();
            }

            if !self.coeff.is_null() {
                free(self.coeff);
                self.coeff = core::ptr::null_mut();
            }
        }
        ck
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn fir(
        mut m_out: DisjointSlice<Real>,
        m_in: &[Real],
        coeff: &[Real],
        coefflen: usize,
        iend: usize,
    ) {
        let idx = thread::index_1d();
        let i = idx.get();

        if i < iend {
            if let Some(v) = m_out.get_mut(idx) {
                let mut sum: Real = Real::from(0.0);
                let mut j = 0;

                while j < coefflen {
                    sum += coeff[j] * m_in[i + j];
                    j += 1;
                }

                *v = sum;
            }
        }
    }
}
