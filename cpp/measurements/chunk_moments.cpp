#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Arrays = std::vector<py::array>;

// Keep the Python owners alive for the duration of the call. Both component
// views and scalar columns may be reversed, broadcast or non-contiguous.
struct Column {
    const char* data;
    Index row_stride, col_stride, width;
    bool single;

    Column(const py::array& a, Index rows, bool scalar)
        : data(static_cast<const char*>(a.data())), row_stride(0), col_stride(0),
          width(1), single(py::array_t<float, 0>::check_(a)) {
        if ((a.ndim() != 1 && (scalar || a.ndim() != 2)) || a.shape(0) != rows ||
            !a.attr("flags").attr("aligned").cast<bool>() || !a.dtype().attr("isnative").cast<bool>() ||
            !(single || py::array_t<double, 0>::check_(a)))
            throw py::value_error("Expected aligned real columns with matching row counts");
        row_stride = a.strides(0);
        if (a.ndim() == 2) {
            width = a.shape(1);
            col_stride = a.strides(1);
            if (width < 1) throw py::value_error("Empty field component axis");
        }
    }

    double operator()(Index row, Index col = 0) const {
        const char* p = data + row * row_stride + col * col_stride;
        return single ? static_cast<double>(*reinterpret_cast<const float*>(p))
                      : *reinterpret_cast<const double*>(p);
    }
};

template<class T>
T* output(py::array& a, Index cells, const py::array* field = nullptr) {
    const bool vector = field && field->ndim() == 2;
    if (!py::array_t<T, py::array::c_style>::check_(a) ||
        !a.attr("flags").attr("aligned").cast<bool>() || !a.writeable() ||
        a.ndim() != (vector ? 2 : 1) || a.shape(0) != cells ||
        (vector && a.shape(1) != field->shape(1)))
        throw py::value_error("Expected writable contiguous bin accumulators with fixed component counts");
    return static_cast<T*>(a.mutable_data());
}

// Make intermediate rounding independent of the compiler's FMA policy.
// NumPy evaluates multiplication and addition in separate ufuncs.
double product(double a, double b) {
    const volatile double result = a * b;
    return result;
}

struct Field {
    Column x;
    double *origin, *mean, *m2, *total, *weighted;
};

struct Block {
    const std::optional<Column>& weights;
    std::vector<Index> ids, anchor;
    std::vector<double> subtotal;
    const double* old;

    double weight(Index row) const { return weights ? (*weights)(row) : 1.; }

    void reduce(const Field& f, std::vector<double>& mean) const {
        const Index width = f.x.width;
        const Index n = static_cast<Index>(ids.size());
        const Index bins = static_cast<Index>(subtotal.size());
        mean.assign(bins * width, 0.);
        for (Index i = 0; i < n; ++i) {
            const Index b = ids[i];
            if (b < 0) continue;
            const double w = weight(i);
            for (Index j = 0; j < width; ++j) {
                const Index k = b * width + j;
                const double value = f.x(i, j);
                if (!std::isfinite(value))
                    throw std::invalid_argument("Require aligned finite field values with fixed component counts.");
                f.total[k] += value;
                if (w == 0) continue;
                f.weighted[k] += product(value, w);
                mean[k] += product(value - f.x(anchor[b], j), w);
            }
        }
        for (Index b = 0; b < bins; ++b)
            if (subtotal[b] > 0)
                for (Index j = 0; j < width; ++j) mean[b * width + j] /= subtotal[b];

        // Accumulate directly into the running M2 in particle order, as in
        // np.add.at. Summing one partial M2 per block would round differently.
        for (Index i = 0; i < n; ++i) {
            const Index b = ids[i];
            if (b < 0 || weight(i) == 0) continue;
            for (Index j = 0; j < width; ++j) {
                const Index k = b * width + j;
                const double d = (f.x(i, j) - f.x(anchor[b], j)) - mean[k];
                f.m2[k] += product(weight(i), product(d, d));
            }
        }
        for (Index b = 0; b < bins; ++b) {
            const double w = subtotal[b];
            if (w == 0) continue;
            const double fraction = std::min(old[b], w) / (old[b] + w);
            const double scale = std::sqrt(std::max(old[b], w) * fraction);
            for (Index j = 0; j < width; ++j) {
                const Index k = b * width + j;
                const double origin = f.x(anchor[b], j);
                const double delta = (origin - f.origin[k]) + (mean[k] - f.mean[k]);
                const double cross = delta * scale;
                f.m2[k] += product(cross, cross);
                if (w > old[b]) {
                    f.origin[k] = origin;
                    f.mean[k] = mean[k] - product(delta, fraction);
                } else {
                    f.mean[k] += product(delta, fraction);
                }
            }
        }
    }
};

void chunk_moments(const Arrays& coords, const Arrays& edges, bool closed,
                   const std::optional<py::array>& weights, const Arrays& values,
                   py::array count, py::array weight, std::vector<std::array<py::array, 5>> states) {
    if (coords.empty() || coords.size() != edges.size() || values.size() != states.size() ||
        coords.front().ndim() != 1)
        throw py::value_error("Expected fixed scalar axes and one state per field");
    const Index n = coords.front().shape(0);
    const Index bins = count.size();
    struct Axis { Column x; const double* edge; Index size; };
    std::vector<Axis> axes;
    Index cells = 1;
    for (std::size_t j = 0; j < edges.size(); ++j) {
        const auto& e = edges[j];
        if (e.ndim() != 1 || e.size() < 2 || !py::array_t<double, py::array::c_style>::check_(e) ||
            !e.attr("flags").attr("aligned").cast<bool>() || cells > bins / (e.size() - 1))
            throw py::value_error("Invalid fixed bin shape or edges");
        const auto* bounds = static_cast<const double*>(e.data());
        for (Index i = 0; i < e.size(); ++i)
            if (!std::isfinite(bounds[i]) || (i && bounds[i] <= bounds[i - 1]))
                throw py::value_error("Expected finite increasing edges");
        axes.push_back({Column(coords[j], n, true), bounds, e.size() - 1});
        cells *= e.size() - 1;
    }
    if (cells != bins) throw py::value_error("Bin count does not match the axes");
    auto* counts = output<std::int64_t>(count, bins);
    auto* old = output<double>(weight, bins);
    std::optional<Column> w;
    if (weights) w.emplace(*weights, n, true);
    std::vector<Field> fields;
    for (std::size_t j = 0; j < values.size(); ++j) {
        const auto& x = values[j];
        auto& s = states[j];
        fields.push_back({Column(x, n, false), output<double>(s[0], bins, &x), output<double>(s[1], bins, &x),
                          output<double>(s[2], bins, &x), output<double>(s[3], bins, &x),
                          output<double>(s[4], bins, &x)});
    }

    py::gil_scoped_release release;
    Block block{w, std::vector<Index>(n, -1), std::vector<Index>(bins, -1), std::vector<double>(bins), old};
    for (Index i = 0; i < n; ++i) {
        Index b = 0;
        for (const auto& axis : axes) {
            const double x = axis.x(i);
            const auto* last = axis.edge + axis.size;
            if (!(x >= axis.edge[0] && (x < *last || (closed && x == *last)))) {
                b = -1;
                break;
            }
            const auto* upper = std::upper_bound(axis.edge + 1, last, x);
            b = b * axis.size + (upper - axis.edge - 1);
        }
        if (b < 0) continue;
        const double wi = block.weight(i);
        if (!(wi >= 0 && std::isfinite(wi)))
            throw std::invalid_argument("Weights must be finite nonnegative scalars.");
        block.ids[i] = b;
        if (counts[b] == std::numeric_limits<std::int64_t>::max())
            throw std::overflow_error("Bin count overflow");
        ++counts[b];
        block.subtotal[b] += wi;
        // The reference assignment takes the last maximum-weight row.
        Index& a = block.anchor[b];
        if (a < 0 || wi >= block.weight(a)) a = i;
    }
    std::vector<double> scratch;
    for (const auto& f : fields) block.reduce(f, scratch);
    for (Index b = 0; b < bins; ++b) old[b] += block.subtotal[b];
}

}  // namespace

void register_chunk_moments(py::module_& m) {
    m.def("chunk_moments", &chunk_moments,
          "Update private fixed-bin count, weight and centered field states for one aligned block.",
          py::arg("coordinates").noconvert(), py::arg("edges").noconvert(), py::arg("include_rightmost"),
          py::arg("weights").noconvert(), py::arg("fields").noconvert(), py::arg("count").noconvert(),
          py::arg("weight").noconvert(), py::arg("states").noconvert());
}

}  // namespace measurements
