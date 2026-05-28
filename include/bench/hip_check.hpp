#pragma once

#include <hip/hip_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace bench {

inline void hip_check(hipError_t status, const char* expr, const char* file, int line) {
    if (status == hipSuccess) {
        return;
    }

    std::ostringstream oss;
    oss << "HIP call failed: " << expr << " at " << file << ':' << line << " (" << hipGetErrorString(status) << ')';
    throw std::runtime_error(oss.str());
}

}  // namespace bench

#define HIP_CHECK(expr) ::bench::hip_check((expr), #expr, __FILE__, __LINE__)
