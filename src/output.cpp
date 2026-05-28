#include "bench/output.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace bench {

std::string to_string(KernelKind kernel) {
    switch (kernel) {
        case KernelKind::VectorAdd:
            return "vectoradd";
        case KernelKind::Softmax:
            return "softmax";
        case KernelKind::Gemm:
            return "gemm";
    }
    return "unknown";
}

std::string to_string(OutputFormat format) {
    switch (format) {
        case OutputFormat::Text:
            return "text";
        case OutputFormat::Csv:
            return "csv";
        case OutputFormat::Json:
            return "json";
    }
    return "unknown";
}

void print_record_text(std::ostream& os, const BenchmarkRecord& record) {
    os << "kernel:       " << to_string(record.kernel) << "\n"
       << "variant:      " << record.variant << "\n"
       << "device:       [" << record.device.id << "] " << record.device.name << "\n";

    if (record.size > 0) {
        os << "size:         " << record.size << " elements\n";
    }
    if (record.block_size > 0) {
        os << "block_size:   " << record.block_size << "\n";
    }

    os << "kernel_ms:    min=" << record.kernel_time.min_ms
       << " avg=" << record.kernel_time.avg_ms
       << " max=" << record.kernel_time.max_ms << "\n"
       << "h2d_ms:       " << record.transfer_time.h2d_ms << "\n"
       << "d2h_ms:       " << record.transfer_time.d2h_ms << "\n"
       << "end_to_end:   " << record.transfer_time.end_to_end_ms << " ms\n"
       << "bandwidth:    " << record.bandwidth_gbps << " GB/s\n"
       << "gflops:       " << record.gflops << "\n"
       << "elements/sec: " << record.elements_per_sec << "\n"
       << "verify:       " << (record.verification.pass ? "PASS" : "FAIL")
       << " (max_abs_error=" << record.verification.max_abs_error
       << ", mismatches=" << record.verification.mismatch_count << ")\n";
}

void append_record_csv(const BenchmarkRecord& record, const std::string& path) {
    const bool write_header = !std::filesystem::exists(path) || std::filesystem::is_empty(path);

    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output path: " + path);
    }

    if (write_header) {
        out << "timestamp,kernel,variant,device_id,device_name,device_arch,size,rows,cols,m,n,k,block_size,tile_size,warmup_iters,measure_iters,kernel_min_ms,kernel_avg_ms,kernel_max_ms,h2d_ms,d2h_ms,end_to_end_ms,bandwidth_gbps,gflops,elements_per_sec,verify_pass,max_abs_error,max_rel_error,mismatch_count\n";
    }

    out << record.timestamp << ','
        << to_string(record.kernel) << ','
        << record.variant << ','
        << record.device.id << ','
        << '"' << record.device.name << '"' << ','
        << '"' << record.device.arch_name << '"' << ','
        << record.size << ','
        << record.rows << ','
        << record.cols << ','
        << record.m << ','
        << record.n << ','
        << record.k << ','
        << record.block_size << ','
        << record.tile_size << ','
        << record.warmup_iters << ','
        << record.measure_iters << ','
        << record.kernel_time.min_ms << ','
        << record.kernel_time.avg_ms << ','
        << record.kernel_time.max_ms << ','
        << record.transfer_time.h2d_ms << ','
        << record.transfer_time.d2h_ms << ','
        << record.transfer_time.end_to_end_ms << ','
        << record.bandwidth_gbps << ','
        << record.gflops << ','
        << record.elements_per_sec << ','
        << (record.verification.pass ? 1 : 0) << ','
        << record.verification.max_abs_error << ','
        << record.verification.max_rel_error << ','
        << record.verification.mismatch_count << '\n';
}

void write_record_json(const BenchmarkRecord& record, const std::string& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open JSON output path: " + path);
    }

    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"timestamp\": \"" << record.timestamp << "\",\n"
        << "  \"kernel\": \"" << to_string(record.kernel) << "\",\n"
        << "  \"variant\": \"" << record.variant << "\",\n"
        << "  \"device\": {\n"
        << "    \"id\": " << record.device.id << ",\n"
        << "    \"name\": \"" << record.device.name << "\",\n"
        << "    \"arch_name\": \"" << record.device.arch_name << "\"\n"
        << "  },\n"
        << "  \"kernel_time_ms\": {\n"
        << "    \"min\": " << record.kernel_time.min_ms << ",\n"
        << "    \"avg\": " << record.kernel_time.avg_ms << ",\n"
        << "    \"max\": " << record.kernel_time.max_ms << "\n"
        << "  },\n"
        << "  \"metrics\": {\n"
        << "    \"bandwidth_gbps\": " << record.bandwidth_gbps << ",\n"
        << "    \"gflops\": " << record.gflops << ",\n"
        << "    \"elements_per_sec\": " << record.elements_per_sec << "\n"
        << "  },\n"
        << "  \"verification\": {\n"
        << "    \"pass\": " << (record.verification.pass ? "true" : "false") << ",\n"
        << "    \"max_abs_error\": " << record.verification.max_abs_error << ",\n"
        << "    \"max_rel_error\": " << record.verification.max_rel_error << ",\n"
        << "    \"mismatch_count\": " << record.verification.mismatch_count << "\n"
        << "  }\n"
        << "}\n";
}

}  // namespace bench
