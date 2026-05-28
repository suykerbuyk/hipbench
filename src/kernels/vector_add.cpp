#include "kernels/vector_add.hpp"

#include "bench/device.hpp"
#include "bench/hip_check.hpp"
#include "bench/timing.hpp"
#include "bench/verify.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace bench {
namespace {

struct DeviceBuffer {
    float* ptr = nullptr;

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            [[maybe_unused]] const hipError_t status = hipFree(ptr);
        }
    }
};

struct HipEvent {
    hipEvent_t handle = nullptr;

    HipEvent() {
        HIP_CHECK(hipEventCreate(&handle));
    }

    ~HipEvent() {
        if (handle != nullptr) {
            [[maybe_unused]] const hipError_t status = hipEventDestroy(handle);
        }
    }
};

std::string make_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t raw = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&raw, &tm);

    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S");
    return oss.str();
}

void fill_inputs(std::vector<float>& a, std::vector<float>& b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float x = static_cast<float>(i % 2048);
        a[i] = 0.25f * x;
        b[i] = 0.75f * x;
    }
}

std::vector<float> cpu_vector_add(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> out(a.size(), 0.0f);
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + b[i];
    }
    return out;
}

double elapsed_ms(hipEvent_t start, hipEvent_t stop) {
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    return static_cast<double>(ms);
}

}  // namespace

BenchmarkRecord run_vector_add_benchmark(const GlobalOptions& options, const VectorAddParams& params) {
    if (params.size == 0) {
        throw std::invalid_argument("vectoradd requires --size > 0");
    }
    if (params.block_size <= 0) {
        throw std::invalid_argument("vectoradd requires --block-size > 0");
    }
    if (options.warmup_iters < 0 || options.measure_iters <= 0) {
        throw std::invalid_argument("vectoradd requires non-negative warmup and positive measured iteration counts");
    }

    select_device(options.device_id);

    BenchmarkRecord record;
    record.timestamp = make_timestamp();
    record.kernel = KernelKind::VectorAdd;
    record.variant = "baseline";
    record.device = get_device_info(options.device_id);
    record.size = params.size;
    record.block_size = params.block_size;
    record.warmup_iters = options.warmup_iters;
    record.measure_iters = options.measure_iters;

    std::vector<float> h_a(params.size);
    std::vector<float> h_b(params.size);
    std::vector<float> h_c(params.size, 0.0f);
    fill_inputs(h_a, h_b);
    const std::vector<float> h_expected = cpu_vector_add(h_a, h_b);

    DeviceBuffer d_a;
    DeviceBuffer d_b;
    DeviceBuffer d_c;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_a.ptr), params.size * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_b.ptr), params.size * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_c.ptr), params.size * sizeof(float)));

    HipEvent start;
    HipEvent stop;

    const auto wall_start = std::chrono::steady_clock::now();

    HIP_CHECK(hipEventRecord(start.handle));
    HIP_CHECK(hipMemcpy(d_a.ptr, h_a.data(), params.size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b.ptr, h_b.data(), params.size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipEventRecord(stop.handle));
    HIP_CHECK(hipEventSynchronize(stop.handle));
    record.transfer_time.h2d_ms = elapsed_ms(start.handle, stop.handle);

    for (int i = 0; i < options.warmup_iters; ++i) {
        launch_vector_add_kernel(d_a.ptr, d_b.ptr, d_c.ptr, params.size, params.block_size);
        HIP_CHECK(hipDeviceSynchronize());
    }

    std::vector<double> kernel_samples;
    kernel_samples.reserve(static_cast<std::size_t>(options.measure_iters));
    for (int i = 0; i < options.measure_iters; ++i) {
        HIP_CHECK(hipEventRecord(start.handle));
        launch_vector_add_kernel(d_a.ptr, d_b.ptr, d_c.ptr, params.size, params.block_size);
        HIP_CHECK(hipEventRecord(stop.handle));
        HIP_CHECK(hipEventSynchronize(stop.handle));
        kernel_samples.push_back(elapsed_ms(start.handle, stop.handle));
    }
    record.kernel_time = summarize_samples(kernel_samples);

    if (options.verify) {
        HIP_CHECK(hipEventRecord(start.handle));
        HIP_CHECK(hipMemcpy(h_c.data(), d_c.ptr, params.size * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipEventRecord(stop.handle));
        HIP_CHECK(hipEventSynchronize(stop.handle));
        record.transfer_time.d2h_ms = elapsed_ms(start.handle, stop.handle);
        record.verification = verify_allclose(h_expected, h_c, 1.0e-6, 1.0e-6);
    } else {
        record.verification.pass = true;
    }

    const auto wall_stop = std::chrono::steady_clock::now();
    record.transfer_time.end_to_end_ms =
        std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();

    if (record.kernel_time.avg_ms > 0.0) {
        const double bytes_moved = 3.0 * static_cast<double>(params.size) * sizeof(float);
        record.bandwidth_gbps = bytes_moved / (record.kernel_time.avg_ms / 1000.0) / 1.0e9;
        record.elements_per_sec = static_cast<double>(params.size) / (record.kernel_time.avg_ms / 1000.0);
    }

    return record;
}

}  // namespace bench
