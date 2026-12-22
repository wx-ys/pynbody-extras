// Locate ordered segment midpoints and composite near-to-far emission per ray.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace py = pybind11;

namespace measurements {
namespace {

using Array = py::array_t<double, 0>;
using Offsets = py::array_t<py::ssize_t, 0>;

std::optional<py::tuple> volume_midpoints(const py::array& start, const py::array& end,
                                          const py::array& lengths, const py::array& offsets,
                                          bool directions) {
    if (start.ndim() != 2 || start.shape(1) != 3 || end.ndim() != 2 || end.shape(1) != 3 ||
        end.shape(0) != start.shape(0) || lengths.ndim() != 1 || offsets.ndim() != 1 ||
        offsets.size() - 1 != start.shape(0))
        throw py::value_error("Expected matching (N,3) endpoints, segment lengths and N+1 offsets.");
    if (!Array::check_(start) || !Array::check_(end) || !Array::check_(lengths) || !Offsets::check_(offsets))
        return std::nullopt;
    for (const auto* input : {&start, &end, &lengths, &offsets})
        if (!input->attr("flags").attr("aligned").cast<bool>() || !input->dtype().attr("isnative").cast<bool>())
            return std::nullopt;

    const auto a = start.unchecked<double, 2>(), b = end.unchecked<double, 2>();
    const auto dl = lengths.unchecked<double, 1>();
    const auto row = offsets.unchecked<py::ssize_t, 1>();
    const auto rays = start.shape(0), n = lengths.size();
    if (row(0) != 0 || row(rays) != n)
        throw py::value_error("Expected offsets from zero through the segment count.");
    for (py::ssize_t r = 0; r < rays; ++r)
        if (row(r) > row(r + 1)) throw py::value_error("Expected nondecreasing offsets.");
    Array mid({n, py::ssize_t{3}}), unit({directions ? n : 0, py::ssize_t{3}});
    auto xyz = mid.mutable_unchecked<2>(), normal = unit.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        int invalid = 0;
        #pragma omp parallel for if(n >= 65536 && rays >= 64) reduction(|:invalid) schedule(static)
        for (py::ssize_t r = 0; r < rays; ++r) {
            std::array<double, 3> d;
            double norm2 = 0;
            for (int k = 0; k < 3; ++k) {
                d[k] = b(r, k) - a(r, k);
                norm2 += d[k] * d[k];
            }
            if (!(norm2 > 0 && std::isfinite(norm2))) {
                invalid = 1;
                continue;
            }
            const double norm = std::sqrt(norm2);
            for (auto& x : d) x /= norm;
            // Match the per-ray cumsum order. Global prefixes lose short paths
            // after much longer rays, especially at periodic boundaries.
            double depth = 0;
            for (auto i = row(r); i < row(r + 1); ++i) {
                const double length = dl(i);
                depth += length;
                if (!(length > 0 && std::isfinite(depth))) {
                    invalid = 1;
                    break;
                }
                const double t = depth - 0.5 * length;
                for (int k = 0; k < 3; ++k) {
                    xyz(i, k) = a(r, k) + t * d[k];
                    if (directions) normal(i, k) = d[k];
                }
            }
        }
        if (invalid) throw std::invalid_argument("Expected finite distinct endpoints and positive finite paths.");
    }
    return py::make_tuple(mid, unit);
}

void require_coefficient(double x) {
    if (!(x >= 0 && std::isfinite(x)))
        throw std::invalid_argument("Emission, opacity and path integrals must be finite and nonnegative.");
}

struct Slab {
    double tau, length;
    std::array<double, 3> rgb;

    // Combine adjacent slabs using only the foreground attenuation. Check even
    // the completely hidden layers, as the NumPy reduction rejects overflow.
    void prepend(const Slab& foreground) {
        const double transmission = std::exp(-foreground.tau);
        tau += foreground.tau;
        length += foreground.length;
        require_coefficient(tau);
        require_coefficient(length);
        for (int k = 0; k < 3; ++k) {
            rgb[k] = foreground.rgb[k] + transmission * rgb[k];
            require_coefficient(rgb[k]);
        }
    }
};

std::optional<py::tuple> volume_composite(
    const Array& emission, const Array& opacity, const Array& lengths, const Offsets& offsets) {
    if (lengths.ndim() != 1 || opacity.ndim() != 1 || opacity.size() != lengths.size() ||
        emission.ndim() != 2 || emission.shape(0) != lengths.size() || emission.shape(1) != 3)
        throw py::value_error("Expected (N,3) emission and matching opacity and length vectors");
    if (offsets.ndim() != 1 || !offsets.size()) throw py::value_error("Expected nonempty offsets");
    for (const py::array& input : std::array<py::array, 4>{emission, opacity, lengths, offsets})
        if (!input.attr("flags").attr("aligned").cast<bool>() || !input.dtype().attr("isnative").cast<bool>())
            return std::nullopt;

    const auto n = offsets.size() - 1, segments = lengths.size();
    const auto row = offsets.unchecked<1>();
    if (row(0) != 0 || row(n) != segments)
        throw py::value_error("Expected offsets from zero through the segment count");
    const auto j = emission.unchecked<2>();
    const auto alpha = opacity.unchecked<1>(), path = lengths.unchecked<1>();
    Array rgb({n, py::ssize_t{3}}), transmission(n), valid(n);
    auto color = rgb.mutable_unchecked<2>();
    auto trans = transmission.mutable_unchecked<1>(), length = valid.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        // Bit k of the segment count marks an occupied slab of 2^k segments.
        // This matches the NumPy adjacent-pair reduction without allocating
        // per-level arrays or subtracting nearly equal cumulative depths.
        std::array<Slab, std::numeric_limits<py::ssize_t>::digits> stack;
        py::ssize_t first = 0;
        for (py::ssize_t r = 0; r < n; ++r) {
            const auto stop = row(r + 1);
            if (stop < first || stop > segments)
                throw std::invalid_argument("Expected nondecreasing offsets inside the segment buffer");
            for (py::ssize_t i = first; i < stop; ++i) {
                const double dx = path(i), a = alpha(i);
                require_coefficient(dx);
                require_coefficient(a);
                const double tau = a * dx;
                require_coefficient(tau);
                const double effective = dx * (tau == 0 ? 1.0 : -std::expm1(-tau) / tau);
                Slab slab{tau, dx, {}};
                for (int k = 0; k < 3; ++k) {
                    const double source = j(i, k);
                    require_coefficient(source);
                    slab.rgb[k] = source * effective;
                    require_coefficient(slab.rgb[k]);
                }
                int level = 0;
                for (auto count = i - first; count & 1; count >>= 1) slab.prepend(stack[level++]);
                stack[level] = slab;
            }
            // The remaining partial groups run from farthest to nearest.
            Slab out{};
            int level = 0;
            for (auto count = stop - first; count; count >>= 1, ++level)
                if (count & 1) out.prepend(stack[level]);
            for (int k = 0; k < 3; ++k) color(r, k) = out.rgb[k];
            trans(r) = std::exp(-out.tau);
            length(r) = out.length;
            first = stop;
        }
    }
    return py::make_tuple(rgb, transmission, valid);
}

}  // namespace

void register_volume(py::module_& m) {
    m.def("volume_midpoints", &volume_midpoints,
          "Locate segment centers per ray and optionally repeat the unit directions.",
          py::arg("start").noconvert(), py::arg("end").noconvert(), py::arg("lengths").noconvert(),
          py::arg("offsets").noconvert(), py::arg("directions") = true);
    m.def("volume_composite", &volume_composite,
          "Composite ordered per-segment visual coefficients, or return None for NumPy fallback.",
          py::arg("emission").noconvert(), py::arg("opacity").noconvert(),
          py::arg("lengths").noconvert(), py::arg("offsets").noconvert());
}

}  // namespace measurements
