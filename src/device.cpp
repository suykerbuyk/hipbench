#include "bench/device.hpp"

#include "bench/hip_check.hpp"

#include <hip/hip_runtime.h>

#include <iomanip>
#include <ostream>
#include <vector>

namespace bench {

std::vector<DeviceInfo> enumerate_devices() {
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));

    std::vector<DeviceInfo> devices;
    devices.reserve(static_cast<std::size_t>(device_count));

    for (int device_id = 0; device_id < device_count; ++device_id) {
        devices.push_back(get_device_info(device_id));
    }

    return devices;
}

DeviceInfo get_device_info(int device_id) {
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, device_id));

    DeviceInfo info;
    info.id = device_id;
    info.name = props.name;
    info.arch_name = props.gcnArchName;
    info.warp_size = props.warpSize;
    info.multiprocessor_count = props.multiProcessorCount;
    info.total_global_mem_gb = props.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    return info;
}

void select_device(int device_id) {
    HIP_CHECK(hipSetDevice(device_id));
}

void print_devices(std::ostream& os, const std::vector<DeviceInfo>& devices) {
    if (devices.empty()) {
        os << "No HIP devices detected.\n";
        return;
    }

    os << "Detected " << devices.size() << " HIP device(s):\n";
    for (const auto& device : devices) {
        os << "[" << device.id << "] " << device.name << "\n"
           << "    arch:             " << device.arch_name << "\n"
           << "    warp_size:        " << device.warp_size << "\n"
           << "    multiprocessors:  " << device.multiprocessor_count << "\n"
           << "    total_global_mem: " << std::fixed << std::setprecision(1) << device.total_global_mem_gb << " GB\n";
    }
}

}  // namespace bench
