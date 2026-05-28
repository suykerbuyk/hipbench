# hipbench

A small, growing HIP microbenchmark suite for AMD GPUs. Built for clear
methodology, reproducible numbers, and stack-decomposable performance
characterization on ROCm.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE-MIT)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE-APACHE)

## Status

**Milestone 2 — `vectoradd` benchmark working.**

- CMake-based project skeleton with separate `include/`, `src/`, `hip/`,
  `tests/`, `scripts/`, and `doc/` directories
- Shared benchmark / result data types (`bench::BenchmarkRecord` etc.)
- HIP device enumeration via `hipbench list-devices`
- Working `hipbench vectoradd` benchmark with warmup / iteration loops,
  host-side verification against a CPU reference, and per-phase timing
- Text, CSV, and JSON output formats; CSV append-mode supports repeated
  runs into a single sweep file
- `ctest` integration: `hipbench_vectoradd_verify` covers the
  end-to-end happy path
- Project-local Zed tasks for configure / build / run / test
- `.clangd` configured to prefer `build/compile_commands.json`

### Roadmap

- Milestone 3 — `softmax` benchmark (numerically-stable variants,
  bandwidth-bound vs compute-bound characterization)
- Milestone 4 — naive `gemm` benchmark (baseline kernel + rocBLAS
  reference for crosscheck)
- Milestone 5 — tiled `gemm` benchmark (LDS / shared-memory tiling,
  WMMA where the target arch supports it)
- Milestone 6 — plots, methodology docs, and portfolio polish

## Hardware tested

| Device | Architecture | ROCm | Notes |
|---|---|---|---|
| AMD Radeon Pro W5500 | gfx1012 (RDNA1) | 6.x | RDNA1 is outside ROCm's official support matrix; runs with `HSA_OVERRIDE_GFX_VERSION=10.3.0` |

Targets in scope for future test passes:

- MI300X / MI325X (CDNA 3, gfx942)
- MI350X / MI355X (CDNA 4, gfx950)
- RX 7000 / 9000 series (RDNA 3 / 4)

## Prerequisites

- ROCm 6.x with `hipcc` and `clang++` available under `/opt/rocm/`
- CMake 3.24 or newer
- A HIP-capable AMD GPU
- For RDNA1 targets specifically, export
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` before running so the ROCm runtime
  accepts the unsupported architecture

The `CMakeLists.txt` defaults `ROCM_PATH` to `/opt/rocm`; override with
`-DROCM_PATH=/some/other/path` if your install lives elsewhere.

## Build

Configure:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++
```

Build:

```sh
cmake --build build -j
```

## Run

```sh
./build/hipbench --help
./build/hipbench list-devices
./build/hipbench vectoradd --size 1048576 --block-size 256 --warmup 2 --iters 5 --verify
```

Export CSV (append-mode — repeated runs accumulate rows in the same
file):

```sh
./build/hipbench vectoradd --size 1048576 --block-size 256 --warmup 2 --iters 5 --verify --format csv --output vectoradd-results.csv
```

Run the test suite:

```sh
ctest --test-dir build --output-on-failure
```

## Sample output

`hipbench list-devices` on a W5500:

```text
Detected 1 HIP device(s):
[0] AMD Radeon Pro W5500
    arch:             gfx1012:xnack-
    warp_size:        32
    multiprocessors:  11
    total_global_mem: 8.0 GB
```

A recorded `vectoradd` run on the same device lives in
[`doc/sample-vectoradd-results.csv`](doc/sample-vectoradd-results.csv).
Headline numbers from that run, 256 Ki elements, block size 128, 3
measured iterations after 1 warmup:

| Metric | Value |
|---|---|
| Kernel time (avg) | 0.0251 ms |
| Bandwidth | 125.3 GB/s |
| Elements / sec | 1.04 × 10¹⁰ |
| Verification | pass (max abs/rel error 0) |

## Project layout

- `include/bench/` — shared benchmark structs (`BenchmarkRecord`,
  `DeviceInfo`, `TimingStats`, etc.) and the `HIP_CHECK` helper
- `include/kernels/` — per-kernel public headers
- `src/` — host-side CLI, benchmark plumbing, output emitters
- `src/kernels/` — host-side benchmark drivers per kernel
- `hip/` — HIP `__global__` kernel translation units (compiled with
  `hipcc`)
- `tests/` — correctness-focused test binaries (planned)
- `scripts/` — smoke and sweep runners (planned)
- `doc/` — sample results, architecture notes, methodology

## Tooling notes

- Zed uses ROCm's `clangd` at `/opt/rocm/lib/llvm/bin/clangd`
- `.clangd` points `clangd` at `build/compile_commands.json` and adds
  a HIP-aware compile-flag block for sources under `hip/`
- `hipcc` compiles the HIP kernel translation units under `hip/` to
  separate object files; the host-side benchmark CLI is built with
  ROCm's `clang++`
- `CMAKE_EXPORT_COMPILE_COMMANDS=ON` is set so editor tooling sees
  the same compile lines CMake does

## Zed workflow

Project-local tasks live in `.zed/tasks.json`:

- `Configure CMake (Release)`
- `Build hipbench`
- `Configure and build hipbench`
- `Run hipbench help`
- `List HIP devices`
- `Run vectoradd verify`
- `Export vectoradd CSV`
- `Run ctest`

## Contributing

Issues and PRs welcome. The codebase is small enough to read in a
sitting; if you're adding a kernel, mirror the `vector_add` pattern:
public header under `include/kernels/`, host-side driver under
`src/kernels/`, `__global__` kernel TU under `hip/`, and a `ctest`
entry that exercises the verify path.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT) or
  <https://opensource.org/licenses/MIT>)
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)

at your option.

### Contribution license

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the
Apache-2.0 license, shall be dual-licensed as above, without any
additional terms or conditions.
