#pragma once

#include "bench/types.hpp"

#include <iosfwd>
#include <vector>

namespace bench {

std::vector<DeviceInfo> enumerate_devices();
DeviceInfo get_device_info(int device_id);
void select_device(int device_id);
void print_devices(std::ostream& os, const std::vector<DeviceInfo>& devices);

}  // namespace bench
