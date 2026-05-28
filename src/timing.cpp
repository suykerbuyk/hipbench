#include "bench/timing.hpp"

#include <algorithm>
#include <numeric>

namespace bench {

TimingStats summarize_samples(const std::vector<double>& samples_ms) {
    TimingStats stats;
    if (samples_ms.empty()) {
        return stats;
    }

    const auto [min_it, max_it] = std::minmax_element(samples_ms.begin(), samples_ms.end());
    const double sum = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);

    stats.min_ms = *min_it;
    stats.max_ms = *max_it;
    stats.avg_ms = sum / static_cast<double>(samples_ms.size());
    return stats;
}

}  // namespace bench
