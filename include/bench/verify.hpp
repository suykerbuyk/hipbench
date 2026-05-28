#pragma once

#include "bench/types.hpp"

#include <vector>

namespace bench {

VerificationStats verify_allclose(const std::vector<float>& expected,
                                  const std::vector<float>& actual,
                                  double abs_tol,
                                  double rel_tol);

}  // namespace bench
