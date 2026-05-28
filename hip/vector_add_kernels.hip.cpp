#include "kernels/vector_add.hpp"

#include <hip/hip_runtime.h>

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* c, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

}  // namespace

namespace bench {

void launch_vector_add_kernel(const float* a,
                              const float* b,
                              float* c,
                              std::size_t n,
                              int block_size,
                              hipStream_t stream) {
    const int grid_size = static_cast<int>((n + static_cast<std::size_t>(block_size) - 1) /
                                           static_cast<std::size_t>(block_size));
    hipLaunchKernelGGL(vector_add_kernel, dim3(grid_size), dim3(block_size), 0, stream, a, b, c, n);
}

}  // namespace bench
