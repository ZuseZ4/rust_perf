pub const NUM_D: usize = 64;
pub const NUM_G: usize = 32;
pub const NUM_M: usize = 25;

const DEFAULT_PROBLEM_SIZE: usize = 1_000_000;
const DEFAULT_REPS: u32 = 50;

const DEFAULT_NUM_Z: usize = (DEFAULT_PROBLEM_SIZE + (NUM_D * NUM_G) / 2) / (NUM_D * NUM_G);

const PHILEN: usize = NUM_M * NUM_G * DEFAULT_NUM_Z;
const ELLLEN: usize = NUM_D * NUM_M;
const PSILEN: usize = NUM_D * NUM_G * DEFAULT_NUM_Z;

use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

use crate::common::gpu::{copy_back, module, stream};
use crate::common::data_utils::{
    alloc_and_init_data, alloc_and_init_data_const, calc_checksum, free,
};

use crate::common::kernel_base::KernelBase;

use crate::kernel_name;

use crate::common::types::{to_real, Real};

pub struct LTimes {
    num_z: usize,

    phidat: *mut Real,
    elldat: *mut Real,
    psidat: *mut Real,

    module: Option<kernels::LoadedModule>,
    p_phidat: Option<DeviceBuffer<Real>>,
    p_elldat: Option<DeviceBuffer<Real>>,
    p_psidat: Option<DeviceBuffer<Real>>,
}

impl LTimes {
    pub const INIT: Self = LTimes {
        num_z: 0,

        phidat: core::ptr::null_mut(),
        elldat: core::ptr::null_mut(),
        psidat: core::ptr::null_mut(),

        module: None,
        p_phidat: None,
        p_elldat: None,
        p_psidat: None,
    };
}

impl KernelBase for LTimes {
    fn name(&self) -> &'static str {
        kernel_name!("LTIMES")
    }

    fn default_problem_size(&self) -> usize {
        let num_z_default = (DEFAULT_PROBLEM_SIZE + (NUM_D * NUM_G) / 2) / (NUM_D * NUM_G);
        num_z_default * NUM_D * NUM_G
    }

    fn default_reps(&self) -> u32 {
        DEFAULT_REPS
    }

    fn setup(&mut self) {
        let prob_size = self.default_problem_size();

        self.num_z = (prob_size + (NUM_D * NUM_G) / 2) / (NUM_D * NUM_G);

        let philen = NUM_M * NUM_G * self.num_z;
        let elllen = NUM_D * NUM_M;
        let psilen = NUM_D * NUM_G * self.num_z;

        assert_eq!(
            self.num_z, DEFAULT_NUM_Z,
            "LTIMES const-array preload version requires num_z = {DEFAULT_NUM_Z}, got {}",
            self.num_z,
        );

        assert_eq!(
            philen, PHILEN,
            "LTIMES const-array preload version requires PHILEN = {PHILEN}, got {philen}",
        );

        assert_eq!(
            elllen, ELLLEN,
            "LTIMES const-array preload version requires ELLLEN = {ELLLEN}, got {elllen}",
        );

        assert_eq!(
            psilen, PSILEN,
            "LTIMES const-array preload version requires PSILEN = {PSILEN}, got {psilen}",
        );

        unsafe {
            self.phidat = alloc_and_init_data_const(philen, to_real(0.0));
            self.elldat = alloc_and_init_data(elllen);
            self.psidat = alloc_and_init_data(psilen);
        }

        let phidat_ref: &mut [Real; PHILEN] =
            unsafe { &mut *(self.phidat as *mut [Real; PHILEN]) };

        let elldat_ref: &[Real; ELLLEN] = unsafe { &*(self.elldat as *const [Real; ELLLEN]) };

        let psidat_ref: &[Real; PSILEN] = unsafe { &*(self.psidat as *const [Real; PSILEN]) };

        self.module = Some(kernels::from_module(module()).expect("LTIMES module load failed"));

        self.p_phidat = Some(DeviceBuffer::from_host(stream(), phidat_ref).unwrap());
        self.p_elldat = Some(DeviceBuffer::from_host(stream(), elldat_ref).unwrap());
        self.p_psidat = Some(DeviceBuffer::from_host(stream(), psidat_ref).unwrap());
    }

    fn run_kernel(&mut self) {
        let num_z = self.num_z;

        let m_block = 32;
        let g_block = 8;
        let z_block = 1;

        let grid_x = NUM_M.div_ceil(m_block);
        let grid_y = NUM_G.div_ceil(g_block);
        let grid_z = num_z.div_ceil(z_block);

        let module = self.module.as_ref().expect("LTIMES module was not loaded");

        let p_phidat = self
            .p_phidat
            .as_mut()
            .expect("LTIMES phidat was not preloaded");

        let p_elldat = self
            .p_elldat
            .as_ref()
            .expect("LTIMES elldat was not preloaded");

        let p_psidat = self
            .p_psidat
            .as_ref()
            .expect("LTIMES psidat was not preloaded");

        unsafe {
            module.ltimes(
                stream(),
                LaunchConfig {
                    grid_dim: (grid_x as u32, grid_y as u32, grid_z as u32),
                    block_dim: (m_block as u32, g_block as u32, z_block as u32),
                    shared_mem_bytes: 0,
                },
                p_phidat,
                p_elldat,
                p_psidat,
                NUM_D,
                NUM_M,
                NUM_G,
                num_z,
            )
        }
        .expect("ltimes launch failed");
    }

    fn update_checksum(&self) -> f64 {
        let philen = NUM_M * NUM_G * self.num_z;
        unsafe { calc_checksum(self.phidat as *const Real, philen) }
    }

    fn tear_down(&mut self) -> f64 {
        // Drop output mapping first, so device writes are copied back.
        unsafe { copy_back(self.p_phidat.take(), self.phidat, NUM_M * NUM_G * self.num_z) };

        let checksum = self.update_checksum();

        // Drop read-only mappings before freeing host allocations.
        drop(self.p_elldat.take());
        drop(self.p_psidat.take());
        drop(self.module.take());

        unsafe {
            if !self.phidat.is_null() {
                free(self.phidat);
                self.phidat = core::ptr::null_mut();
            }

            if !self.elldat.is_null() {
                free(self.elldat);
                self.elldat = core::ptr::null_mut();
            }

            if !self.psidat.is_null() {
                free(self.psidat);
                self.psidat = core::ptr::null_mut();
            }
        }

        self.num_z = 0;

        checksum
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn ltimes(
        mut phi: DisjointSlice<Real>,
        ell: &[Real],
        psi: &[Real],
        num_d: usize,
        num_m: usize,
        num_g: usize,
        num_z: usize,
    ) {
        let m = (thread::blockIdx_x() * 32 + thread::threadIdx_x()) as usize;
        let g = (thread::blockIdx_y() * 8 + thread::threadIdx_y()) as usize;
        let z = (thread::blockIdx_z() * 1 + thread::threadIdx_z()) as usize;

        if m < num_m && g < num_g && z < num_z {
            // Stride3D<32, 8, 1, 25, 32>: one element per (m, g, z)
            let idx = m + 25 * (g + 32 * z);
            if idx < phi.len() {
                let v = unsafe { phi.get_unchecked_mut(idx) };
                //#[rustc_unroll(8)]
                for d in 0..num_d {
                    let ell_idx = d + num_d * m;
                    let psi_idx = d + num_d * (g + num_g * z);

                    unsafe {
                        *v += *ell.get_unchecked(ell_idx) * *psi.get_unchecked(psi_idx);
                    }
                }
            }
        }
    }
}
