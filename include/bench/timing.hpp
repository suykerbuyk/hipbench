#pragma once

#include "bench/types.hpp"

#include <vector>

namespace bench {

TimingStats summarize_samples(const std::vector<double>& samples_ms);

}  // namespace bench
