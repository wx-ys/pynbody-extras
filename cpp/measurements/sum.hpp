#pragma once

#include <cmath>

namespace measurements {

// Compensated sums keep long paths and small weighted residuals accurate.
struct Sum {
    double value = 0, correction = 0;
    void add(double x) {
        const double s = value + x;
        correction += std::abs(value) >= std::abs(x) ? (value - s) + x : (x - s) + value;
        value = s;
    }
    double total() const { return value + correction; }
};

}  // namespace measurements
