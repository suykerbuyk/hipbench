#pragma once

#include <cstddef>
#include <string>

namespace bench {

enum class KernelKind {
    VectorAdd,
    Softmax,
    Gemm,
};

enum class OutputFormat {
    Text,
    Csv,
    Json,
};

struct GlobalOptions {
    int device_id = 0;
    int warmup_iters = 5;
    int measure_iters = 20;
    bool verify = true;
    unsigned seed = 12345;
    std::string output_path;
    OutputFormat output_format = OutputFormat::Text;
};

struct DeviceInfo {
    int id = -1;
    std::string name;
    std::string arch_name;
    int warp_size = 0;
    int multiprocessor_count = 0;
    double total_global_mem_gb = 0.0;
};

struct TimingStats {
    double min_ms = 0.0;
    double avg_ms = 0.0;
    double max_ms = 0.0;
};

struct TransferStats {
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double end_to_end_ms = 0.0;
};

struct VerificationStats {
    bool pass = false;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    std::size_t mismatch_count = 0;
};

struct BenchmarkRecord {
    std::string timestamp;
    KernelKind kernel = KernelKind::VectorAdd;
    std::string variant = "baseline";
    DeviceInfo device;
    std::size_t size = 0;
    int rows = 0;
    int cols = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int block_size = 0;
    int tile_size = 0;
    int warmup_iters = 0;
    int measure_iters = 0;
    TimingStats kernel_time;
    TransferStats transfer_time;
    double bandwidth_gbps = 0.0;
    double gflops = 0.0;
    double elements_per_sec = 0.0;
    VerificationStats verification;
};

std::string to_string(KernelKind kernel);
std::string to_string(OutputFormat format);

}  // namespace bench
