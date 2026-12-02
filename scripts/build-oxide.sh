#!/usr/bin/env bash
# Build of the cuda-oxide port of rust_perf (cuda_oxide/), the counterpart of scripts/build.sh.
#
#   ARCH=sm_90a (default)   CUDA_HOME=<CUDA 13.x toolkit>
#   scripts/build-oxide.sh [extra `cargo oxide build` args, e.g. --features async_launch, --no-fmad]
#
# Needs rustup (the toolchain is pinned in cuda_oxide/rust-toolchain.toml) and libclang for
# bindgen (set LIBCLANG_PATH if it is not found). cargo-oxide and the codegen backend are built
# from a checkout of the cuda-oxide revision that cuda_oxide/Cargo.toml depends on.
set -euo pipefail
cd "$(dirname "$0")/../cuda_oxide"

ARCH=${ARCH:-sm_90a}
REPO=https://github.com/NVIDIA/cuda-rust.git
REV=32b93c104dc6e6445a9884f8e16f4862f2da951f # v0.5.0, keep in sync with Cargo.toml
SRC=${CUDA_OXIDE_SRC:-$PWD/.cuda-oxide}

if [ ! -d "$SRC/.git" ]; then
  git clone --no-checkout "$REPO" "$SRC"
fi
# A fresh `--no-checkout` clone has HEAD set but no files, so test for the files too.
if [ "$(git -C "$SRC" rev-parse HEAD)" != "$REV" ] || [ ! -d "$SRC/cuda-oxide" ]; then
  git -C "$SRC" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$SRC" fetch origin "$REV"
  git -C "$SRC" checkout --detach "$REV"
fi

(cd "$SRC/cuda-oxide" && cargo build -p cargo-oxide)

"$SRC/cuda-oxide/target/debug/cargo-oxide" build --arch "$ARCH" "$@"

ls -la target/release/rust_perf_oxide
