pub const N_DEFAULT: usize = 1_000_000;
const DEFAULT_REPS: u32 = 100;

const M_DEFAULT: usize = 100;
const NPNL: usize = 2;
const NPNR: usize = 1;

const DIM_SIZE: usize = M_DEFAULT + 1;
const NN_DIM: usize = DIM_SIZE + NPNL + NPNR;
const NNALLS: usize = NN_DIM * NN_DIM * NN_DIM;

use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

use crate::common::gpu::{copy_back, module, stream};
use crate::common::data_utils::{
    alloc_and_init_data, alloc_and_init_data_const, calc_checksum, free, inc_data_init_count,
};

use crate::common::kernel_base::KernelBase;

use crate::kernel_name;

use crate::common::types::{to_real, Real};

pub struct Matvec3DStencil {
    n: usize,
    x: *mut Real,
    b: *mut Real,
    matrix: [*mut Real; 14],
    real_zones: *mut u64,
    jp: usize,
    kp: usize,
    fpz: usize,
    lpz: usize,

    module: Option<kernels::LoadedModule>,
    p_x: Option<DeviceBuffer<Real>>,
    p_b: Option<DeviceBuffer<Real>>,
    p_matrix: [Option<DeviceBuffer<Real>>; 14],
    p_real_zones: Option<DeviceBuffer<u64>>,
}

impl Matvec3DStencil {
    pub const INIT: Self = Matvec3DStencil {
        n: 0,
        x: core::ptr::null_mut(),
        b: core::ptr::null_mut(),
        matrix: [core::ptr::null_mut(); 14],
        real_zones: core::ptr::null_mut(),
        jp: 0,
        kp: 0,
        fpz: 0,
        lpz: 0,

        module: None,
        p_x: None,
        p_b: None,
        p_matrix: [const { None }; 14],
        p_real_zones: None,
    };
}

impl KernelBase for Matvec3DStencil {
    fn name(&self) -> &'static str {
        kernel_name!("MATVEC_3D_STENCIL")
    }

    fn default_problem_size(&self) -> usize {
        N_DEFAULT
    }

    fn default_reps(&self) -> u32 {
        DEFAULT_REPS
    }

    fn setup(&mut self) {
        self.n = self.default_problem_size();

        assert_eq!(
            self.n, N_DEFAULT,
            "MATVEC_3D_STENCIL const-array preload version requires n = {N_DEFAULT}, got {}",
            self.n
        );

        let m: usize = M_DEFAULT;
        let npnl = NPNL;
        let npnr = NPNR;

        let dim_size = m + 1;
        let nn_dim = dim_size + npnl + npnr;
        let nnalls = nn_dim * nn_dim * nn_dim;

        assert_eq!(
            nnalls, NNALLS,
            "MATVEC_3D_STENCIL const-array preload version requires NNALLS = {NNALLS}, got {nnalls}",
        );

        self.jp = nn_dim;
        self.kp = nn_dim * nn_dim;

        let imin = npnl;
        let imax = npnl + dim_size - 1;
        let jmin = npnl;
        let jmax = npnl + dim_size - 1;
        let kmin = npnl;
        let kmax = npnl + dim_size - 1;

        let npzl = npnl - 1;
        let npzr = npnr + 1 - 1;

        self.fpz = (kmin - npzl) * self.kp + (jmin - npzl) * self.jp + (imin - npzl);
        self.lpz = (kmax - 1 + npzr) * self.kp + (jmax - 1 + npzr) * self.jp + (imax - 1 + npzr);

        unsafe {
            self.b = alloc_and_init_data_const(NNALLS, to_real(0.0));
            self.x = alloc_and_init_data(NNALLS);

            for i in 0..14 {
                self.matrix[i] = alloc_and_init_data(NNALLS);
            }

            self.real_zones = crate::common::data_utils::alloc::<u64>(self.n);

            for i in 0..self.n {
                *self.real_zones.add(i) = u64::MAX;
            }

            inc_data_init_count();

            let j_stride = imax - imin;
            let k_stride = j_stride * (jmax - jmin);

            for k in kmin..kmax {
                for j in jmin..jmax {
                    for i in imin..imax {
                        let iz = i + j * self.jp + k * self.kp;
                        let il = (i - imin) + (j - jmin) * j_stride + (k - kmin) * k_stride;

                        *self.real_zones.add(il) = iz as u64;
                    }
                }
            }
        }

        let x_ref: &[Real; NNALLS] = unsafe { &*(self.x as *const [Real; NNALLS]) };

        let b_ref: &mut [Real; NNALLS] = unsafe { &mut *(self.b as *mut [Real; NNALLS]) };

        let real_zones_ref: &[u64; N_DEFAULT] =
            unsafe { &*(self.real_zones as *const [u64; N_DEFAULT]) };

        self.module = Some(kernels::from_module(module()).expect("MATVEC_3D_STENCIL module load failed"));

        self.p_x = Some(DeviceBuffer::from_host(stream(), x_ref).unwrap());
        self.p_b = Some(DeviceBuffer::from_host(stream(), b_ref).unwrap());
        self.p_real_zones = Some(DeviceBuffer::from_host(stream(), real_zones_ref).unwrap());

        for i in 0..14 {
            let matrix_ref: &[Real; NNALLS] =
                unsafe { &*(self.matrix[i] as *const [Real; NNALLS]) };

            self.p_matrix[i] = Some(DeviceBuffer::from_host(stream(), matrix_ref).unwrap());
        }
    }

    fn run_kernel(&mut self) {
        let n = self.n;
        let jp = self.jp;
        let kp = self.kp;

        let module = self
            .module
            .as_ref()
            .expect("MATVEC_3D_STENCIL module was not loaded");

        let p_x = self
            .p_x
            .as_ref()
            .expect("MATVEC_3D_STENCIL x was not preloaded");

        let p_b = self
            .p_b
            .as_mut()
            .expect("MATVEC_3D_STENCIL b was not preloaded");

        let p_real_zones = self
            .p_real_zones
            .as_ref()
            .expect("MATVEC_3D_STENCIL real_zones was not preloaded");

        let p_matrix = self.p_matrix.each_ref().map(|p| {
            p.as_ref()
                .expect("MATVEC_3D_STENCIL matrix entry was not preloaded")
        });

        unsafe {
            module.matvec3dstencil(
                stream(),
                LaunchConfig {
                    grid_dim: (n.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                p_x,
                p_b,
                p_matrix[0],
                p_matrix[1],
                p_matrix[2],
                p_matrix[3],
                p_matrix[4],
                p_matrix[5],
                p_matrix[6],
                p_matrix[7],
                p_matrix[8],
                p_matrix[9],
                p_matrix[10],
                p_matrix[11],
                p_matrix[12],
                p_matrix[13],
                p_real_zones,
                jp,
                kp,
                n,
            )
        }
        .expect("matvec3dstencil launch failed");
    }

    fn update_checksum(&self) -> f64 {
        unsafe { calc_checksum(self.b as *const Real, NNALLS) }
    }

    fn tear_down(&mut self) -> f64 {
        // Drop preloads first. Dropping p_b copies device output back to host.
        unsafe { copy_back(self.p_b.take(), self.b, NNALLS) };
        drop(self.p_x.take());
        drop(self.p_real_zones.take());
        drop(self.module.take());

        for p in &mut self.p_matrix {
            drop(p.take());
        }

        let checksum = self.update_checksum();

        unsafe {
            if !self.x.is_null() {
                free(self.x);
                self.x = core::ptr::null_mut();
            }

            if !self.b.is_null() {
                free(self.b);
                self.b = core::ptr::null_mut();
            }

            for i in 0..14 {
                if !self.matrix[i].is_null() {
                    free(self.matrix[i]);
                    self.matrix[i] = core::ptr::null_mut();
                }
            }

            if !self.real_zones.is_null() {
                free(self.real_zones);
                self.real_zones = core::ptr::null_mut();
            }
        }

        self.n = 0;
        self.jp = 0;
        self.kp = 0;
        self.fpz = 0;
        self.lpz = 0;

        checksum
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn matvec3dstencil(
        x: &[Real],
        mut b: DisjointSlice<Real>,
        m0: &[Real],
        m1: &[Real],
        m2: &[Real],
        m3: &[Real],
        m4: &[Real],
        m5: &[Real],
        m6: &[Real],
        m7: &[Real],
        m8: &[Real],
        m9: &[Real],
        m10: &[Real],
        m11: &[Real],
        m12: &[Real],
        m13: &[Real],
        real_zones: &[u64],
        jp: usize,
        kp: usize,
        n: usize,
    ) {
        let i = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;

        if i >= n {
            return;
        }

        let iz = real_zones[i] as usize;
        let s_jp = jp as isize;
        let s_kp = kp as isize;

        unsafe {
            let mut b0 = m0[iz] * x[(iz as isize - 1 - s_jp - s_kp) as usize];

            b0 += m1[iz] * x[(iz as isize - s_jp - s_kp) as usize];
            b0 += m2[iz] * x[(iz as isize + 1 - s_jp - s_kp) as usize];
            b0 += m3[iz] * x[(iz as isize - 1 - s_kp) as usize];
            b0 += m4[iz] * x[(iz as isize - s_kp) as usize];
            b0 += m5[iz] * x[(iz as isize + 1 - s_kp) as usize];
            b0 += m6[iz] * x[(iz as isize - 1 + s_jp - s_kp) as usize];
            b0 += m7[iz] * x[(iz as isize + s_jp - s_kp) as usize];
            b0 += m8[iz] * x[(iz as isize + 1 + s_jp - s_kp) as usize];

            b0 += m9[iz] * x[(iz as isize - 1 - s_jp) as usize];
            b0 += m10[iz] * x[(iz as isize - s_jp) as usize];
            b0 += m11[iz] * x[(iz as isize + 1 - s_jp) as usize];
            b0 += m12[iz] * x[(iz as isize - 1) as usize];
            b0 += m13[iz] * x[iz];
            b0 += m12[iz + 1] * x[iz + 1];
            b0 += m11[iz - 1 + jp] * x[iz - 1 + jp];
            b0 += m10[iz + jp] * x[iz + jp];
            b0 += m9[iz + 1 + jp] * x[iz + 1 + jp];

            b0 += m8[iz - 1 - jp + kp] * x[(iz as isize - 1 - s_jp + s_kp) as usize];
            b0 += m7[iz - jp + kp] * x[(iz as isize - s_jp + s_kp) as usize];
            b0 += m6[iz + 1 - jp + kp] * x[(iz as isize + 1 - s_jp + s_kp) as usize];
            b0 += m5[iz - 1 + kp] * x[(iz as isize - 1 + s_kp) as usize];
            b0 += m4[iz + kp] * x[(iz as isize + s_kp) as usize];
            b0 += m3[iz + 1 + kp] * x[(iz as isize + 1 + s_kp) as usize];
            b0 += m2[iz - 1 + jp + kp] * x[(iz as isize - 1 + s_jp + s_kp) as usize];
            b0 += m1[iz + jp + kp] * x[(iz as isize + s_jp + s_kp) as usize];
            b0 += m0[iz + 1 + jp + kp] * x[(iz as isize + 1 + s_jp + s_kp) as usize];

            if iz < b.len() {
                *b.get_unchecked_mut(iz) = b0;
            }
        }
    }
}
