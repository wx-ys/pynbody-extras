#pragma once
#include "gravity/field.hpp"
#include <complex>
#include <cstdint>
#include <vector>

namespace gravity {

// One lexicographically ordered tile of integer reciprocal lattice modes.
// Compress consecutive z values into runs. The caller supplies the radial
// Fourier weights, keeping this transform independent of the force law.
class Harmonics {
    struct Run {
        int x, y, start, stop;
    };
    std::vector<Run> runs;
    double frequency;
    int radius = 0;
    size_t count;
public:
    using Complex = std::complex<double>;
    Harmonics(const std::int32_t* indices, size_t n, double box);
    size_t size() const { return count; }

    // c_j = sum_i mass_i exp(-i k_j.x_i)
    void project(Vec3View points, ScalarView mass, Complex* out) const;
    // -Re sum_j c_j exp(i k_j.x), and derivatives of the same polynomial.
    void evaluate(Vec3View points, const Complex* coefficients, FieldOutput out) const;
};

} // namespace gravity
