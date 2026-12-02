pub const N_DEFAULT: usize = 1_000_000;
const DEFAULT_REPS: u32 = 700;

use cuda_core::{DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

use crate::common::data_utils::{
    alloc_and_init_data, alloc_and_init_data_const, calc_checksum, free, init_data_scalar,
};
use crate::common::gpu::{copy_back, module, stream};
use crate::common::kernel_base::KernelBase;
use crate::common::types::{Real, to_real};
use crate::kernel_name;

pub struct Pressure {
    n: usize,
    compression: *mut Real,
    bvc: *mut Real,
    p_new: *mut Real,
    e_old: *mut Real,
    vnewc: *mut Real,
    cls: Real,
    p_cut: Real,
    pmin: Real,
    eosvmax: Real,

    module: Option<kernels::LoadedModule>,
    p_compression: Option<DeviceBuffer<Real>>,
    p_bvc: Option<DeviceBuffer<Real>>,
    p_p_new: Option<DeviceBuffer<Real>>,
    p_e_old: Option<DeviceBuffer<Real>>,
    p_vnewc: Option<DeviceBuffer<Real>>,
}

impl Pressure {
    pub const INIT: Self = Pressure {
        n: 0,
        compression: core::ptr::null_mut(),
        bvc: core::ptr::null_mut(),
        p_new: core::ptr::null_mut(),
        e_old: core::ptr::null_mut(),
        vnewc: core::ptr::null_mut(),
        cls: to_real(0.33),
        p_cut: to_real(1.0e-7),
        pmin: to_real(1.0e-10),
        eosvmax: to_real(1.0e+10),

        module: None,
        p_compression: None,
        p_bvc: None,
        p_p_new: None,
        p_e_old: None,
        p_vnewc: None,
    };
}

impl KernelBase for Pressure {
    fn name(&self) -> &'static str {
        kernel_name!("PRESSURE")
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
            "PRESSURE const-array preload version requires n = {N_DEFAULT}, got {}",
            self.n
        );

        unsafe {
            self.compression = alloc_and_init_data(self.n);
            self.bvc = alloc_and_init_data(self.n);
            self.p_new = alloc_and_init_data_const(self.n, to_real(0.0));
            self.e_old = alloc_and_init_data(self.n);
            self.vnewc = alloc_and_init_data(self.n);

            self.cls = init_data_scalar();
            self.p_cut = init_data_scalar();
            self.pmin = init_data_scalar();
            self.eosvmax = init_data_scalar();
        }

        let compression_ref: &[Real; N_DEFAULT] =
            unsafe { &*(self.compression as *const [Real; N_DEFAULT]) };

        let bvc_ref: &[Real; N_DEFAULT] = unsafe { &*(self.bvc as *const [Real; N_DEFAULT]) };

        let p_new_ref: &[Real; N_DEFAULT] = unsafe { &*(self.p_new as *const [Real; N_DEFAULT]) };

        let e_old_ref: &[Real; N_DEFAULT] = unsafe { &*(self.e_old as *const [Real; N_DEFAULT]) };

        let vnewc_ref: &[Real; N_DEFAULT] = unsafe { &*(self.vnewc as *const [Real; N_DEFAULT]) };

        self.module = Some(kernels::from_module(module()).expect("PRESSURE module load failed"));

        // preload / preload_mut: copy the host arrays to the device once.
        self.p_compression = Some(DeviceBuffer::from_host(stream(), compression_ref).unwrap());
        self.p_bvc = Some(DeviceBuffer::from_host(stream(), bvc_ref).unwrap());
        self.p_p_new = Some(DeviceBuffer::from_host(stream(), p_new_ref).unwrap());
        self.p_e_old = Some(DeviceBuffer::from_host(stream(), e_old_ref).unwrap());
        self.p_vnewc = Some(DeviceBuffer::from_host(stream(), vnewc_ref).unwrap());
    }

    fn run_kernel(&mut self) {
        let n = self.n;
        let grid = (n.div_ceil(256) as u32, 1, 1);
        let block = (256, 1, 1);
        let config = LaunchConfig { grid_dim: grid, block_dim: block, shared_mem_bytes: 0 };

        let module = self.module.as_ref().expect("PRESSURE module was not loaded");

        let p_compression =
            self.p_compression.as_ref().expect("PRESSURE compression was not preloaded");

        let p_bvc = self.p_bvc.as_mut().expect("PRESSURE bvc was not preloaded");

        let p_p_new = self.p_p_new.as_mut().expect("PRESSURE p_new was not preloaded");

        let p_e_old = self.p_e_old.as_ref().expect("PRESSURE e_old was not preloaded");

        let p_vnewc = self.p_vnewc.as_ref().expect("PRESSURE vnewc was not preloaded");

        unsafe {
            module.pressure_calc1(stream(), config, p_bvc, p_compression, self.cls, n)
        }
        .expect("pressure_calc1 launch failed");

        unsafe {
            module.pressure_calc2(
                stream(),
                config,
                p_p_new,
                p_bvc,
                p_e_old,
                p_vnewc,
                self.p_cut,
                self.eosvmax,
                self.pmin,
                n,
            )
        }
        .expect("pressure_calc2 launch failed");
    }

    fn update_checksum(&self) -> f64 {
        unsafe { calc_checksum(self.p_new as *const Real, self.n) }
    }

    fn tear_down(&mut self) -> f64 {
        // Drop preloads first. Copying p_bvc / p_p_new back makes device writes visible on host,
        // as dropping a PreloadMut does.
        unsafe { copy_back(self.p_bvc.take(), self.bvc, self.n) };
        unsafe { copy_back(self.p_p_new.take(), self.p_new, self.n) };

        drop(self.p_compression.take());
        drop(self.p_e_old.take());
        drop(self.p_vnewc.take());
        drop(self.module.take());

        let checksum = self.update_checksum();

        unsafe {
            if !self.compression.is_null() {
                free(self.compression);
                self.compression = core::ptr::null_mut();
            }

            if !self.bvc.is_null() {
                free(self.bvc);
                self.bvc = core::ptr::null_mut();
            }

            if !self.p_new.is_null() {
                free(self.p_new);
                self.p_new = core::ptr::null_mut();
            }

            if !self.e_old.is_null() {
                free(self.e_old);
                self.e_old = core::ptr::null_mut();
            }

            if !self.vnewc.is_null() {
                free(self.vnewc);
                self.vnewc = core::ptr::null_mut();
            }
        }

        self.n = 0;

        checksum
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn pressure_calc1(mut bvc: DisjointSlice<Real>, compression: &[Real], cls: Real, n: usize) {
        let idx = thread::index_1d();
        let i = idx.get();

        if let Some(v) = bvc.get_mut(idx) {
            *v = cls * (compression[i] + Real::from(1.0));
        }
    }

    #[kernel]
    pub fn pressure_calc2(
        mut p_new: DisjointSlice<Real>,
        bvc: &[Real],
        e_old: &[Real],
        vnewc: &[Real],
        p_cut: Real,
        eosvmax: Real,
        pmin: Real,
        n: usize,
    ) {
        let idx = thread::index_1d();
        let i = idx.get();

        if let Some(v) = p_new.get_mut(idx) {
            let mut p = bvc[i] * e_old[i];

            if p.abs() < p_cut {
                p = Real::from(0.0);
            }

            if vnewc[i] >= eosvmax {
                p = Real::from(0.0);
            }

            if p < pmin {
                p = pmin;
            }

            *v = p;
        }
    }
}
