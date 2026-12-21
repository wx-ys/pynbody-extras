#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Vector = py::array_t<double, 0>;
using Offsets = py::array_t<py::ssize_t, 0>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Sample {
    double value;
    double weight;
};

// NumPy multiplies and adds in separate ufuncs. Round the product to double
// even when the compiler permits FMA contraction (one product per bin).
double interpolate(double a, double b, double t, bool from_upper) {
    const volatile double step = (b - a) * (from_upper ? 1.0 - t : t);
    return from_upper ? b - step : a + step;
}

// Select the two order statistics required by NumPy's default linear method.
double unweighted(std::vector<double>& values, double q) {
    if (values.empty()) return missing;
    const double rank = q * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(rank);
    const double t = rank - static_cast<double>(lower);
    auto it = values.begin() + lower;
    std::nth_element(values.begin(), it, values.end());
    if (t == 0.0) return *it;
    const double a = *it;
    const double b = *std::min_element(it + 1, values.end());
    // Interpolate from the nearer endpoint, including at large velocity offsets.
    return interpolate(a, b, t, t >= 0.5);
}

// Match weighted_percentiles on one bin. Preserve tie order and subtract
// the weight of the smallest value *after* each cumulative sum. Starting
// the next bin from zero prevents cancellation across independent samples.
std::optional<double> weighted(std::vector<Sample>& samples, double q) {
    if (samples.empty()) return missing;
    if (samples.size() == 1) return samples.front().value;
    std::stable_sort(samples.begin(), samples.end(),
                     [](const Sample& a, const Sample& b) { return a.value < b.value; });
    const double first = samples.front().weight;
    double cumulative = 0.0;
    for (auto& sample : samples) {
        cumulative += sample.weight;
        sample.weight = cumulative - first;
    }
    const double total = samples.back().weight;
    if (!std::isfinite(total)) return std::nullopt;
    if (total == 0.0) return missing;
    if (q == 0.0) return samples.front().value;
    double previous = 0.0;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const double current = samples[i].weight / total;
        if (current >= q) {
            const double t = (q - previous) / (current - previous);
            const double below = samples[i - 1].value;
            return interpolate(below, samples[i].value, t, false);
        }
        previous = current;
    }
    return missing;
}

void check_vector(const py::array& array) {
    if (array.ndim() != 1 || !array.attr("flags").attr("aligned").cast<bool>() ||
        !array.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected an aligned, native-endian vector");
}

// A transformed column is already in CSR order. For an untransformed field
// follow the existing CSR row indices directly into the original snapshot.
template<class Values, class Weights>
std::optional<py::array_t<double>> reduce(const Values& v, const Offsets& indptr, double percentile,
                                          const Weights& w, bool weights, const Offsets* indices) {
    if (!(percentile >= 0.0 && percentile <= 100.0))
        throw py::value_error("Percentile must lie in [0, 100]");
    const auto n = indices ? indices->size() : v.shape(0);
    const auto bins = indptr.size() - 1;
    const auto offsets = indptr.unchecked<1>();
    if (bins < 0 || offsets(0) != 0 || offsets(bins) != n)
        throw py::value_error("Bin offsets must span the values");
    if (weights && w.shape(0) != v.shape(0))
        throw py::value_error("Supply one weight per value");

    const auto rows = indices ? indices->unchecked<1>() : offsets;
    const double q = percentile / 100.0;
    py::array_t<double> result(bins);
    auto* out = result.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<double> entries;
        std::vector<Sample> samples;
        for (py::ssize_t b = 0; b < bins; ++b) {
            const auto start = offsets(b);
            const auto end = offsets(b + 1);
            if (start < 0 || end < start || end > n)
                throw std::invalid_argument("Invalid bin offsets");
            entries.clear();
            samples.clear();
            bool has_nan = false;
            for (auto k = start; k < end; ++k) {
                const auto j = indices ? rows(k) : k;
                if (indices && (j < 0 || j >= v.shape(0)))
                    throw std::invalid_argument("Particle index outside the supplied columns");
                const double x = v(j);
                if (weights && (!(w(j) > 0.0) || !std::isfinite(x))) continue;
                if (std::isnan(x)) {
                    has_nan = true;
                    continue;
                }
                // NumPy's partition tie order and interpolation determine the
                // sign of zero. Keep that behavior and its overflow policy.
                if ((x == 0.0 && std::signbit(x)) || !std::isfinite(x) ||
                    std::abs(x) > std::numeric_limits<double>::max() / 2.0 ||
                    (weights && !std::isfinite(w(j))))
                    return std::nullopt;
                if (weights)
                    samples.push_back({x, w(j)});
                else
                    entries.push_back(x);
            }
            if (weights) {
                const auto value = weighted(samples, q);
                if (!value) return std::nullopt;
                out[b] = *value;
            } else {
                out[b] = has_nan ? missing : unweighted(entries, q);
            }
        }
    }
    return result;
}

std::optional<py::array_t<double>> bin_percentile(
    const Vector& values, const Offsets& indptr, double percentile, const std::optional<Vector>& weights) {
    check_vector(values);
    check_vector(indptr);
    if (weights) check_vector(*weights);
    const auto v = values.unchecked<1>();
    return reduce(v, indptr, percentile, weights ? weights->unchecked<1>() : v, weights.has_value(), nullptr);
}

std::optional<py::array_t<double>> bin_percentile_indexed(
    const py::array& values, const Offsets& indptr, double percentile,
    const std::optional<py::array>& weights, const Offsets& indices) {
    check_vector(values);
    check_vector(indptr);
    check_vector(indices);
    if (weights) check_vector(*weights);
    return with_vector(values, [&](const auto& v) {
        if (!weights) return reduce(v, indptr, percentile, v, false, &indices);
        return with_vector(*weights, [&](const auto& w) {
            return reduce(v, indptr, percentile, w, true, &indices);
        });
    });
}

}  // namespace

void register_percentile(py::module_& m) {
    m.def("bin_percentile", &bin_percentile,
          "Reduce CSR-ordered values or return None if the scalar NumPy path is required.",
          py::arg("values").noconvert(), py::arg("indptr").noconvert(), py::arg("percentile"),
          py::arg("weights").noconvert() = py::none());
    m.def("bin_percentile_indexed", &bin_percentile_indexed,
          "Gather one bin at a time from original float32 or float64 particle columns.",
          py::arg("values").noconvert(), py::arg("indptr").noconvert(), py::arg("percentile"),
          py::arg("weights").noconvert(), py::arg("indices").noconvert());
}

}  // namespace measurements
