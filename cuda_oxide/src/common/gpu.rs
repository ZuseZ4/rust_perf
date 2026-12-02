//! Process-wide CUDA context, stream and device module.
//!
//! rustc offload has one implicit device runtime and one device image; this is its cuda-oxide
//! counterpart, so that the kernel structs and the executor keep the same shape as in the
//! offload crate.

use cuda_core::{CudaContext, CudaModule, CudaStream};
use std::sync::{Arc, OnceLock};

struct Gpu {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
}

static GPU: OnceLock<Gpu> = OnceLock::new();

fn gpu() -> &'static Gpu {
    GPU.get_or_init(|| {
        let ctx = CudaContext::new(0).expect("failed to create the CUDA context");
        let stream = ctx.default_stream();
        // All kernels of the crate are one embedded device module. Loading it compiles the
        // device code for the GPU at hand, so it is done once, before any timing.
        let module = cuda_host::embedded::load_embedded_module(&ctx, env!("CARGO_PKG_NAME"))
            .expect("failed to load the embedded device module");
        Gpu { stream, module }
    })
}

/// Creates the context and loads the device module.
pub fn init() {
    gpu();
}

pub fn module() -> Arc<CudaModule> {
    gpu().module.clone()
}

pub fn stream() -> &'static CudaStream {
    &gpu().stream
}

/// Counterpart of `core::offload::offload_sync`.
pub fn offload_sync() {
    stream().synchronize().expect("stream synchronize failed");
}

/// Counterpart of dropping a `PreloadMut`: copy the device data back into the host array it
/// was preloaded from, then release the device buffer.
pub unsafe fn copy_back<T: cuda_core::DeviceCopy>(
    buf: Option<cuda_core::DeviceBuffer<T>>,
    host: *mut T,
    len: usize,
) {
    if let Some(buf) = buf {
        let host = unsafe { core::slice::from_raw_parts_mut(host, len) };
        buf.copy_to_host(stream(), host).expect("copy back to host failed");
    }
}
