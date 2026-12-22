// Inspect sampled cell labels and scalar point reconstructions without modifying the physical volume.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Indices = py::array_t<Index, py::array::c_style>;
using Values = py::array_t<double, py::array::c_style>;

void check_buffer(const py::array& a, int dims) {
    if (a.ndim() != dims || !a.attr("flags").attr("aligned").cast<bool>() ||
        !a.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected an aligned native array with the requested dimensions.");
}

py::array_t<bool> edges(const Indices& labels, bool wrap) {
    check_buffer(labels, 2);
    const auto ids = labels.unchecked<2>();
    const Index rows = ids.shape(0), cols = ids.shape(1);
    py::array_t<bool> result({rows, cols});
    auto mask = result.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) if(rows * cols >= 65536)
        for (Index y = 0; y < rows; ++y) {
            for (Index x = 0; x < cols; ++x) {
                const Index id = ids(y, x);
                auto changed = [id](Index other) { return other >= 0 && other != id; };
                mask(y, x) = id >= 0 && (
                    (y && changed(ids(y - 1, x))) ||
                    (y + 1 < rows && changed(ids(y + 1, x))) ||
                    ((x || wrap) && changed(ids(y, x ? x - 1 : cols - 1))) ||
                    ((x + 1 < cols || wrap) && changed(ids(y, x + 1 < cols ? x + 1 : 0))));
            }
        }
    }
    return result;
}

py::array_t<double> idw(const Values& distances, const Indices& indices, const Values& field, double power) {
    check_buffer(distances, 2);
    check_buffer(indices, 2);
    check_buffer(field, 1);
    const auto dist = distances.unchecked<2>();
    const auto ids = indices.unchecked<2>();
    const auto col = field.unchecked<1>();
    const Index n = dist.shape(0), k = dist.shape(1), count = col.shape(0);
    if (ids.shape(0) != n || ids.shape(1) != k || !k || !std::isfinite(power) || power <= 0)
        throw py::value_error("Expected matching neighbour matrices and positive finite power.");
    py::array_t<double> result(n);
    auto values = result.mutable_unchecked<1>();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) if(n * k >= 32768) reduction(|:invalid)
        for (Index i = 0; i < n; ++i) {
            double nearest = std::numeric_limits<double>::infinity();
            double scale = 0.;
            Index exact = -1;
            bool bad = false;
            for (Index j = 0; j < k; ++j) {
                const double d = dist(i, j);
                const Index id = ids(i, j);
                if (id < 0 || id >= count || !std::isfinite(d) || d < 0) {
                    bad = true;
                    break;
                }
                if (d == 0) exact = id;
                if (std::isfinite(col(id))) {
                    nearest = std::min(nearest, d);
                    scale = std::max(scale, std::abs(col(id)));
                }
            }
            if (bad) {
                invalid = 1;
                continue;
            }
            if (exact >= 0 || !std::isfinite(nearest)) {
                values(i) = exact >= 0 && std::isfinite(col(exact)) ? col(exact) : nan;
                continue;
            }
            if (!scale) {
                values(i) = 0.;
                continue;
            }
            double total = 0., sum = 0.;
            for (Index j = 0; j < k; ++j) {
                const double x = col(ids(i,j));
                if (!std::isfinite(x)) continue;
                const double ratio = nearest / dist(i,j);
                const double w = power == 2. ? ratio * ratio : std::pow(ratio, power);
                total += w;
                sum += w * (x / scale);
            }
            values(i) = scale * std::clamp(sum / total, -1., 1.);
        }
    }
    if (invalid) throw py::value_error("Invalid neighbour index or distance.");
    return result;
}

}  // namespace

void register_mesh_diagnostics(py::module_& m) {
    m.def("viz_edges", &edges, "Locate adjacent visible cells with different IDs.",
          py::arg("labels").noconvert(), py::arg("wrap").noconvert());
    m.def("viz_idw", &idw, "Interpolate scalar samples for mesh inspection.",
          py::arg("distances").noconvert(), py::arg("indices").noconvert(),
          py::arg("field").noconvert(), py::arg("power").noconvert());
}

}  // namespace measurements
