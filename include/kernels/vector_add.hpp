#pragma once

#include "bench/types.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace bench {

struct VectorAddParams {
    std::size_t size = 1u << 20;
    int block_size = 256;
};

BenchmarkRecord run_vector_add_benchmark(const GlobalOptions& options, const VectorAddParams& params);

void launch_vector_add_kernel(const float* a,
                              const float* b,
                              float* c,
                              std::size_t n,
                              int block_size,
                              hipStream_t stream = nullptr);

}  // namespace bench
