#include "bench/device.hpp"
#include "bench/output.hpp"
#include "bench/types.hpp"
#include "kernels/vector_add.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct VectorAddCommand {
    bench::GlobalOptions global;
    bench::VectorAddParams params;
};

void print_usage(std::ostream& os) {
    os << "hipbench - HIP microbenchmark suite for AMD GPUs\n\n"
       << "Usage:\n"
       << "  hipbench list-devices\n"
       << "  hipbench vectoradd [options]\n"
       << "  hipbench softmax     # planned for milestone 3\n"
       << "  hipbench gemm        # planned for milestones 4-5\n"
       << "  hipbench all         # planned for milestone 6\n\n"
       << "vectoradd options:\n"
       << "  --size <N>           Number of elements (default: 1048576)\n"
       << "  --block-size <N>     Threads per block (default: 256)\n"
       << "  --device <id>        HIP device id (default: 0)\n"
       << "  --warmup <N>         Warmup iterations (default: 5)\n"
       << "  --iters <N>          Measured iterations (default: 20)\n"
       << "  --verify             Verify against CPU reference (default)\n"
       << "  --no-verify          Skip host-side verification copyback\n"
       << "  --format text|csv|json\n"
       << "  --output <path>      Optional CSV/JSON output path\n";
}

std::string require_value(int argc, char** argv, int& index, const std::string& flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + flag);
    }
    ++index;
    return argv[index];
}

int parse_int(const std::string& value, const std::string& flag) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer for " + flag + ": " + value);
    }
}

std::size_t parse_size(const std::string& value, const std::string& flag) {
    try {
        return static_cast<std::size_t>(std::stoull(value));
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid size for " + flag + ": " + value);
    }
}

bench::OutputFormat parse_output_format(const std::string& value) {
    if (value == "text") {
        return bench::OutputFormat::Text;
    }
    if (value == "csv") {
        return bench::OutputFormat::Csv;
    }
    if (value == "json") {
        return bench::OutputFormat::Json;
    }
    throw std::invalid_argument("Invalid output format: " + value);
}

std::string default_output_path(const std::string& command, bench::OutputFormat format) {
    if (format == bench::OutputFormat::Csv) {
        return command + "-results.csv";
    }
    if (format == bench::OutputFormat::Json) {
        return command + "-results.json";
    }
    return {};
}

void emit_record(const std::string& command,
                 const bench::BenchmarkRecord& record,
                 const bench::GlobalOptions& options) {
    bench::print_record_text(std::cout, record);

    if (options.output_format == bench::OutputFormat::Csv) {
        const std::string path = options.output_path.empty() ? default_output_path(command, options.output_format)
                                                             : options.output_path;
        bench::append_record_csv(record, path);
        std::cout << "wrote csv:    " << path << "\n";
    } else if (options.output_format == bench::OutputFormat::Json) {
        const std::string path = options.output_path.empty() ? default_output_path(command, options.output_format)
                                                             : options.output_path;
        bench::write_record_json(record, path);
        std::cout << "wrote json:   " << path << "\n";
    }
}

VectorAddCommand parse_vectoradd_args(int argc, char** argv) {
    VectorAddCommand parsed;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--size") {
            parsed.params.size = parse_size(require_value(argc, argv, i, arg), arg);
        } else if (arg == "--block-size") {
            parsed.params.block_size = parse_int(require_value(argc, argv, i, arg), arg);
        } else if (arg == "--device") {
            parsed.global.device_id = parse_int(require_value(argc, argv, i, arg), arg);
        } else if (arg == "--warmup") {
            parsed.global.warmup_iters = parse_int(require_value(argc, argv, i, arg), arg);
        } else if (arg == "--iters") {
            parsed.global.measure_iters = parse_int(require_value(argc, argv, i, arg), arg);
        } else if (arg == "--output") {
            parsed.global.output_path = require_value(argc, argv, i, arg);
        } else if (arg == "--format") {
            parsed.global.output_format = parse_output_format(require_value(argc, argv, i, arg));
        } else if (arg == "--verify") {
            parsed.global.verify = true;
        } else if (arg == "--no-verify") {
            parsed.global.verify = false;
        } else if (arg == "--help") {
            print_usage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown vectoradd option: " + arg);
        }
    }

    return parsed;
}

int run_command(int argc, char** argv, const std::string& command) {
    if (command == "list-devices") {
        const auto devices = bench::enumerate_devices();
        bench::print_devices(std::cout, devices);
        return devices.empty() ? 1 : 0;
    }

    if (command == "vectoradd") {
        const auto parsed = parse_vectoradd_args(argc, argv);
        const auto record = bench::run_vector_add_benchmark(parsed.global, parsed.params);
        emit_record(command, record, parsed.global);
        return record.verification.pass ? 0 : 1;
    }

    if (command == "softmax" || command == "gemm" || command == "all") {
        std::cerr << "Command '" << command << "' is planned but not implemented yet.\n";
        return 2;
    }

    std::cerr << "Unknown command: " << command << "\n\n";
    print_usage(std::cerr);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc <= 1) {
            print_usage(std::cout);
            return 0;
        }

        const std::string command = argv[1];
        if (command == "--help" || command == "help") {
            print_usage(std::cout);
            return 0;
        }
        if (command == "--version") {
            std::cout << "hipbench milestone-2\n";
            return 0;
        }

        return run_command(argc, argv, command);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
