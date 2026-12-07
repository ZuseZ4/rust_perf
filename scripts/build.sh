#!/usr/bin/env bash
# Three-pass rustc offload build of rust_perf (HostMetadata -> Device -> Host).
#
#   TC=<rustup toolchain>  (default offload)   GPU=gfx90a | sm_90a | gfx1103 ...
#   scripts/build.sh [extra cargo args, e.g. --no-default-features --features energy,f64]
#
# The toolchain must come from a rustc build with llvm.offload=true (and clang=true); the
# nvptx host link additionally needs `ptxas` from a CUDA toolkit on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."

TC=${TC:-offload}
GPU=${GPU:-gfx90a}
CRATE=rust_perf
HOST=x86_64-unknown-linux-gnu
MANIFEST=$PWD/offload.manifest
EXTRA=("$@")

case "$GPU" in
  gfx*) TARGET=amdgcn-amd-amdhsa; IMG=$CRATE.elf; DEV_FLAGS="-Ctarget-cpu=$GPU" ;;
  sm_*) TARGET=nvptx64-nvidia-cuda; IMG=$CRATE.ptx; DEV_FLAGS="-Ctarget-cpu=$GPU -Ctarget-feature=+ptx80" ;;
  *) echo "unknown GPU $GPU" >&2; exit 1 ;;
esac

# Cargo does not know that the manifest feeds the device pass, so force the crate to rebuild and
# drop stale device images: picking an old one (e.g. from a single-kernel build) links a host
# binary whose kernels are missing from the image (HSA_STATUS_ERROR_INVALID_SYMBOL_NAME).
touch src/lib.rs
mkdir -p target/$TARGET/release/build
find target/$TARGET/release/build -name "$IMG" -delete

# 1) manifest of the kernel instantiations the host code needs. `cargo rustc -- ...` hands the
#    offload flags to the final crate only: the manifest pass emits no artifacts, so std/libc and
#    the build scripts would otherwise come out empty.
cargo +$TC rustc --bin $CRATE -r --target $HOST -Zbuild-std=std,panic_abort "${EXTRA[@]}" -- \
  -Zunstable-options -Zoffload=HostMetadata=$MANIFEST

# 2) device code. The offload flags again go to this crate only: in RUSTFLAGS they reach core,
#    which cannot resolve the manifest's kernels. --emit=llvm-bc keeps value names so
#    handle_offload's dyn_ptr guard works. DEV_RUSTFLAGS adds flags for all device crates,
#    e.g. "-Cpanic=immediate-abort" if a kernel keeps a bounds check.
RUSTFLAGS="-Zunstable-options $DEV_FLAGS ${DEV_RUSTFLAGS:-}" \
cargo +$TC rustc --lib -r --target $TARGET \
  -Zbuild-std=core,compiler_builtins,panic_abort -Zbuild-std-features=compiler-builtins-mem "${EXTRA[@]}" -- \
  -Zunstable-options --emit=llvm-bc -Zoffload=Device=$MANIFEST

# rustc writes the image as <crate>.ptx (nvptx) or <crate>.elf (amdgpu) into the crate's out dir
DEVICE_IMGS=( $(find $PWD/target/$TARGET/release/build -name "$IMG") )
if [ ${#DEVICE_IMGS[@]} -ne 1 ] || [ ! -f "${DEVICE_IMGS[0]}" ]; then
  echo "expected exactly one fresh device image, found: ${DEVICE_IMGS[*]:-none}" >&2; exit 1
fi
DEVICE_IMG=${DEVICE_IMGS[0]}
echo "device image: $DEVICE_IMG"

# 3) host code with the device image (rustc embeds it and links -lomptarget -lomp); the path
#    must be absolute and end in .ptx or .elf
cargo +$TC rustc --bin $CRATE -r --target $HOST -Zbuild-std=std,panic_abort "${EXTRA[@]}" -- \
  -Zunstable-options -Zoffload=Host=$DEVICE_IMG

ls -la target/$HOST/release/$CRATE
