#include "bench/verify.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bench {

VerificationStats verify_allclose(const std::vector<float>& expected,
                                  const std::vector<float>& actual,
                                  double abs_tol,
                                  double rel_tol) {
    if (expected.size() != actual.size()) {
        throw std::invalid_argument("verify_allclose requires vectors with identical sizes");
    }

    VerificationStats stats;
    stats.pass = true;

    constexpr double kMinDenominator = 1.0e-12;

    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double lhs = static_cast<double>(expected[i]);
        const double rhs = static_cast<double>(actual[i]);
        const double abs_err = std::abs(lhs - rhs);
        const double rel_err = abs_err / std::max(std::abs(lhs), kMinDenominator);

        stats.max_abs_error = std::max(stats.max_abs_error, abs_err);
        stats.max_rel_error = std::max(stats.max_rel_error, rel_err);

        if (abs_err > abs_tol && rel_err > rel_tol) {
            stats.pass = false;
            ++stats.mismatch_count;
        }
    }

    return stats;
}

}  // namespace bench
