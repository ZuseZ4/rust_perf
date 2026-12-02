# rust_perf on cuda-oxide

The same seven RAJAPerf kernels as the rustc offload crate in the repository root (PRESSURE,
ENERGY, FIR, DEL_DOT_VEC_2D, VOL3D, LTIMES, MATVEC_3D_STENCIL), compiled with
[cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide) v0.5.0 instead of
`-Zoffload`. Each `src/apps/*.rs` is the offload file with the offload constructs replaced
one for one; `diff ../src/apps/X.rs src/apps/X.rs` shows exactly what changed.

Host data initialisation, checksum, timer and the `KernelBase` trait are not copies: they are the
offload crate's own files (`#[path]` in `src/common/mod.rs`). The executor differs in one line.

## Build

```
CUDA_HOME=/path/to/cuda-13.x ../scripts/build-oxide.sh            # ARCH=sm_90a by default
CUDA_HOME=/path/to/cuda-13.x ../scripts/build-oxide.sh --features async_launch
```

`CUDA_HOME` must be a CUDA 13 toolkit. The host crates read its headers (`cuda.h`, `curand.h`,
`crt/`), and ENERGY's `sqrt` is lowered through its `nvvm/libdevice/libdevice.10.bc`. No GPU
or driver is needed to compile. Results:

- `target/release/rust_perf_oxide`, with the PTX of all 13 kernels embedded;
- `rust_perf_oxide.ptx` and `rust_perf_oxide.linked.opt.ll`, the same device code for reading.

Device code goes through the `llc` of the pinned Rust toolchain (LLVM 23.1.1). FMA contraction
is on by default, as with nvcc; `--no-fmad` turns it off. Compare the FMA counts of the two
device codes before comparing run times. `--materialize-cubin` additionally compiles
the PTX to an `sm_90a` cubin at build time and embeds that.

If the toolkit has no libdevice at build time, cuda-oxide embeds NVVM IR instead and compiles
it when the module is loaded; the run machine then needs `libnvvm` and `libnvJitLink`.

## Run

```
RUST_PERF_WARMUP=0 target/release/rust_perf_oxide     # same switches and report as the offload binary
```

The device module is loaded once at startup, before the first `setup`, so the driver's PTX
compile is outside the launch and sync timers.

## Mapping

| rustc offload | cuda-oxide |
|---|---|
| `#[offload_kernel] fn k` | `#[kernel] pub fn k` in the file's `#[cuda_module] mod kernels` |
| `Region<Real, S>`, `S::index()`, `get_mut()` | `DisjointSlice<Real>`, `thread::index_1d()`, `get_mut(idx)` |
| `&[Real; N]`, `*const [Real; N]` inputs | `&[Real]` |
| raw `*mut` scatter write (DEL_DOT, MATVEC) | `DisjointSlice` + `get_unchecked_mut` |
| `OffsetStride1D` / `Stride3D` views (VOL3D, LTIMES) | the same index arithmetic and bounds test, written out |
| `preload` / `preload_mut` | `DeviceBuffer::from_host` |
| dropping a `PreloadMut` | `common::gpu::copy_back` |
| `offload! { kernel, grid_dim, block_dim, args }` | `module.k(stream(), LaunchConfig { .. }, args)` with the same dimensions |
| `offload_sync()` | `common::gpu::offload_sync()` (`stream.synchronize()`) |

## Differences that remain

- A slice argument is a pointer plus a runtime length; the offload kernels get one pointer and
  know the length from the type. Bounds checks therefore compare against a kernel parameter.
- `thread::index_1d()` carries an overflow check that `Linear1D::index()` does not have. LLVM
  folds it away in the PTX build.
- FMA contraction, see above.
- `a64` and `ltimes_rawptr` are not ported.
- Launches are enqueued on the default stream; `async_launch` only removes the per-repetition
  synchronize, as in the offload crate.
