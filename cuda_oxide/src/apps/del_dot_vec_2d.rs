const RZMAX: usize = 1001;
const DEFAULT_REPS: u32 = 100;

const NPNL: usize = 2;
const NPNR: usize = 1;

const IMIN: usize = NPNL;
const IMAX: usize = NPNL + RZMAX - 1;
const JMIN: usize = NPNL;
const JMAX: usize = NPNL + RZMAX - 1;

const NNALLS_1D: usize = IMAX + 1 - IMIN + NPNL + NPNR;
const JP: usize = NNALLS_1D;
const NNALLS: usize = NNALLS_1D * (JMAX + 1 - JMIN + NPNL + NPNR);
const N_REAL_ZONES: usize = (IMAX - IMIN) * (JMAX - JMIN);

const THREADS_PER_BLOCK: u32 = 256;
const BLOCKS: u32 = (N_REAL_ZONES as u32).div_ceil(THREADS_PER_BLOCK);

use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

use crate::common::gpu::{copy_back, module, stream};
use crate::common::data_utils::{
    alloc, alloc_and_init_data, alloc_and_init_data_const, calc_checksum, free, inc_data_init_count,
};

use crate::common::kernel_base::KernelBase;

use crate::kernel_name;

use crate::common::types::{to_real, Real};

pub struct DelDotVec2D {
    x: *mut Real,
    y: *mut Real,
    xdot: *mut Real,
    ydot: *mut Real,
    div: *mut Real,
    real_zones: *mut usize,

    module: Option<kernels::LoadedModule>,
    p_x: Option<DeviceBuffer<Real>>,
    p_y: Option<DeviceBuffer<Real>>,
    p_xdot: Option<DeviceBuffer<Real>>,
    p_ydot: Option<DeviceBuffer<Real>>,
    p_real_zones: Option<DeviceBuffer<usize>>,
    p_div: Option<DeviceBuffer<Real>>,
}

impl DelDotVec2D {
    pub const INIT: Self = DelDotVec2D {
        x: core::ptr::null_mut(),
        y: core::ptr::null_mut(),
        xdot: core::ptr::null_mut(),
        ydot: core::ptr::null_mut(),
        div: core::ptr::null_mut(),
        real_zones: core::ptr::null_mut(),

        module: None,
        p_x: None,
        p_y: None,
        p_xdot: None,
        p_ydot: None,
        p_real_zones: None,
        p_div: None,
    };
}

impl KernelBase for DelDotVec2D {
    fn name(&self) -> &'static str {
        kernel_name!("DEL_DOT_VEC_2D")
    }

    fn default_problem_size(&self) -> usize {
        N_REAL_ZONES
    }

    fn default_reps(&self) -> u32 {
        DEFAULT_REPS
    }

    fn setup(&mut self) {
        unsafe {
            self.x = alloc_and_init_data_const(NNALLS, to_real(0.0));
            self.y = alloc_and_init_data_const(NNALLS, to_real(0.0));
        }

        self.real_zones = unsafe { alloc::<usize>(N_REAL_ZONES) };

        for i in 0..N_REAL_ZONES {
            unsafe {
                *self.real_zones.add(i) = usize::MAX;
            }
        }

        inc_data_init_count();

        let dx: f64 = 0.2;
        let dy: f64 = 0.1;

        let jstart = JMIN as isize - NPNL as isize;
        let jend = JMAX as isize + 1 + NPNR as isize;
        let istart = IMIN as isize - NPNL as isize;
        let iend = IMAX as isize + 1 + NPNR as isize;

        for j in jstart..jend {
            for i in istart..iend {
                let idx = (i + j * JP as isize) as usize;

                unsafe {
                    *self.x.add(idx) = to_real(i as f64 * dx);
                    *self.y.add(idx) = to_real(j as f64 * dy);
                }
            }
        }

        let j_stride = (IMAX - IMIN) as isize;

        for j in JMIN..JMAX {
            for i in IMIN..IMAX {
                let iz = i + j * JP;
                let il = (i - IMIN) + (j - JMIN) * j_stride as usize;

                unsafe {
                    *self.real_zones.add(il) = iz;
                }
            }
        }

        unsafe {
            self.xdot = alloc_and_init_data(NNALLS);
            self.ydot = alloc_and_init_data(NNALLS);
            self.div = alloc_and_init_data_const(NNALLS, to_real(0.0));
        }

        let x_ref: &[Real; NNALLS] = unsafe { &*(self.x as *const [Real; NNALLS]) };

        let y_ref: &[Real; NNALLS] = unsafe { &*(self.y as *const [Real; NNALLS]) };

        let xdot_ref: &[Real; NNALLS] = unsafe { &*(self.xdot as *const [Real; NNALLS]) };

        let ydot_ref: &[Real; NNALLS] = unsafe { &*(self.ydot as *const [Real; NNALLS]) };

        let real_zones_ref: &[usize; N_REAL_ZONES] =
            unsafe { &*(self.real_zones as *const [usize; N_REAL_ZONES]) };

        let div_ref: &mut [Real; NNALLS] = unsafe { &mut *(self.div as *mut [Real; NNALLS]) };

        self.module = Some(kernels::from_module(module()).expect("DEL_DOT_VEC_2D module load failed"));

        self.p_x = Some(DeviceBuffer::from_host(stream(), x_ref).unwrap());
        self.p_y = Some(DeviceBuffer::from_host(stream(), y_ref).unwrap());
        self.p_xdot = Some(DeviceBuffer::from_host(stream(), xdot_ref).unwrap());
        self.p_ydot = Some(DeviceBuffer::from_host(stream(), ydot_ref).unwrap());
        self.p_real_zones = Some(DeviceBuffer::from_host(stream(), real_zones_ref).unwrap());
        self.p_div = Some(DeviceBuffer::from_host(stream(), div_ref).unwrap());
    }

    fn run_kernel(&mut self) {
        let ptiny = to_real(1.0e-20);
        let half = to_real(0.5);

        let module = self
            .module
            .as_ref()
            .expect("DEL_DOT_VEC_2D module was not loaded");

        let p_x = self
            .p_x
            .as_ref()
            .expect("DEL_DOT_VEC_2D x was not preloaded");

        let p_y = self
            .p_y
            .as_ref()
            .expect("DEL_DOT_VEC_2D y was not preloaded");

        let p_xdot = self
            .p_xdot
            .as_ref()
            .expect("DEL_DOT_VEC_2D xdot was not preloaded");

        let p_ydot = self
            .p_ydot
            .as_ref()
            .expect("DEL_DOT_VEC_2D ydot was not preloaded");

        let p_real_zones = self
            .p_real_zones
            .as_ref()
            .expect("DEL_DOT_VEC_2D real_zones was not preloaded");

        let p_div = self
            .p_div
            .as_mut()
            .expect("DEL_DOT_VEC_2D div was not preloaded");

        unsafe {
            module.del_dot_vec_2d(
                stream(),
                LaunchConfig {
                    grid_dim: (BLOCKS, 1, 1),
                    block_dim: (THREADS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
                p_div,
                p_x,
                p_y,
                p_xdot,
                p_ydot,
                p_real_zones,
                half,
                ptiny,
                N_REAL_ZONES,
            )
        }
        .expect("del_dot_vec_2d launch failed");
    }

    fn update_checksum(&self) -> f64 {
        unsafe { calc_checksum(self.div as *const Real, NNALLS) }
    }

    fn tear_down(&mut self) -> f64 {
        // Drop output preload first so device writes are copied back before checksum.
        unsafe { copy_back(self.p_div.take(), self.div, NNALLS) };

        let checksum = self.update_checksum();

        // Drop read-only preloads before freeing their host allocations.
        drop(self.p_x.take());
        drop(self.p_y.take());
        drop(self.p_xdot.take());
        drop(self.p_ydot.take());
        drop(self.p_real_zones.take());
        drop(self.module.take());

        unsafe {
            if !self.x.is_null() {
                free(self.x);
                self.x = core::ptr::null_mut();
            }

            if !self.y.is_null() {
                free(self.y);
                self.y = core::ptr::null_mut();
            }

            if !self.xdot.is_null() {
                free(self.xdot);
                self.xdot = core::ptr::null_mut();
            }

            if !self.ydot.is_null() {
                free(self.ydot);
                self.ydot = core::ptr::null_mut();
            }

            if !self.div.is_null() {
                free(self.div);
                self.div = core::ptr::null_mut();
            }

            if !self.real_zones.is_null() {
                free(self.real_zones);
                self.real_zones = core::ptr::null_mut();
            }
        }

        checksum
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn del_dot_vec_2d(
        mut div: DisjointSlice<Real>,
        x: &[Real],
        y: &[Real],
        xdot: &[Real],
        ydot: &[Real],
        real_zones: &[usize],
        half: Real,
        ptiny: Real,
        iend: usize,
    ) {
        let ii = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;

        if ii < iend {
            unsafe { core::hint::assert_unchecked(ii < N_REAL_ZONES) };
            // The offload kernel drops its bounds checks with `assert_unchecked` against the
            // array length in the type; slices have no static length, hence `get_unchecked`.
            let i = unsafe { *real_zones.get_unchecked(ii) };

            unsafe {
                core::hint::assert_unchecked(i >= 0);
                core::hint::assert_unchecked(i < NNALLS);
                core::hint::assert_unchecked(i + 1 + JP < NNALLS);
                let x1 = *x.get_unchecked(i);
                let x2 = *x.get_unchecked(i + 1);
                let x3 = *x.get_unchecked(i + 1 + JP);
                let x4 = *x.get_unchecked(i + JP);

                let y1 = *y.get_unchecked(i);
                let y2 = *y.get_unchecked(i + 1);
                let y3 = *y.get_unchecked(i + 1 + JP);
                let y4 = *y.get_unchecked(i + JP);

                let fx1 = *xdot.get_unchecked(i);
                let fx2 = *xdot.get_unchecked(i + 1);
                let fx3 = *xdot.get_unchecked(i + 1 + JP);
                let fx4 = *xdot.get_unchecked(i + JP);

                let fy1 = *ydot.get_unchecked(i);
                let fy2 = *ydot.get_unchecked(i + 1);
                let fy3 = *ydot.get_unchecked(i + 1 + JP);
                let fy4 = *ydot.get_unchecked(i + JP);

                let xi = half * (x1 + x2 - x3 - x4);
                let xj = half * (x2 + x3 - x4 - x1);

                let yi = half * (y1 + y2 - y3 - y4);
                let yj = half * (y2 + y3 - y4 - y1);

                let fxi = half * (fx1 + fx2 - fx3 - fx4);
                let fxj = half * (fx2 + fx3 - fx4 - fx1);

                let fyi = half * (fy1 + fy2 - fy3 - fy4);
                let fyj = half * (fy2 + fy3 - fy4 - fy1);

                let rarea = Real::from(1.0) / (xi * yj - xj * yi + ptiny);

                let dfxdx = rarea * (fxi * yj - fxj * yi);
                let dfydy = rarea * (fyj * xi - fyi * xj);

                let affine = (fy1 + fy2 + fy3 + fy4) / (y1 + y2 + y3 + y4);

                core::hint::assert_unchecked(i < NNALLS);
                *div.get_unchecked_mut(i) = dfxdx + dfydy + affine;
            }
        }
    }
}
