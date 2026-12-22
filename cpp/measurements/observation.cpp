// Accumulate independent scalar projections in one pass over shared ray segments.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;

enum class Statistic { Integral, Mean, Coverage };

struct Projection {
    Statistic mode;
    Column sample;
    std::optional<Column> weight;
};

// A tuple of tuples holds all array owners until the parallel loop finishes.
Projection projection(py::handle raw, Index n) {
    if (!py::isinstance<py::tuple>(raw))
        throw py::value_error("Expected a tuple of statistic, samples and optional weights.");
    auto entry = py::reinterpret_borrow<py::tuple>(raw);
    if (entry.size() != 3 || !py::isinstance<py::str>(entry[0]) || !py::isinstance<py::array>(entry[1]))
        throw py::value_error("Expected a statistic and scalar samples.");
    const auto name = entry[0].cast<std::string>();
    Statistic mode;
    if (name == "integral") mode = Statistic::Integral;
    else if (name == "mean") mode = Statistic::Mean;
    else if (name == "coverage") mode = Statistic::Coverage;
    else throw py::value_error("Unknown projection statistic.");
    Projection result{mode, Column(py::reinterpret_borrow<py::array>(entry[1]), n, true), std::nullopt};
    if (!entry[2].is_none()) {
        if (mode != Statistic::Mean || !py::isinstance<py::array>(entry[2]))
            throw py::value_error("Only a mean takes a scalar weight column.");
        result.weight.emplace(py::reinterpret_borrow<py::array>(entry[2]), n, true);
    }
    return result;
}

// Match the Cartesian camera projector's compensated accumulation. Flag
// exceptional sums so NumPy can reproduce its own reduction order in place.
struct Sum {
    double value = 0, correction = 0;

    void add(double x) {
        const double next = value + x;
        correction += std::abs(value) >= std::abs(x) ? (value - next) + x : (x - next) + value;
        value = next;
    }

    double total() const { return value + correction; }
};

struct Moment {
    Sum support, numerator;
    double magnitude = 0;

    void add(const Projection& p, Index i, double length, bool cartesian) {
        const double x = p.sample(i);
        if (!std::isfinite(x)) return;
        if (p.weight) {
            const double w = (*p.weight)(i);
            if (!(w > 0 && std::isfinite(w))) return;
            length *= w;
            // Cartesian maps reject a non-finite product. Voronoi maps
            // filter the original weight before multiplication.
            if (cartesian && !std::isfinite(length)) return;
        }
        support.add(length);
        if (p.mode == Statistic::Coverage) return;
        const double contribution = length * x;
        numerator.add(contribution);
        magnitude += std::abs(contribution);
    }

    double finish(Statistic mode, double distance, bool cartesian, bool& replay) const {
        const double path = support.total();
        const double sum = numerator.total();
        replay = !std::isfinite(path) || !std::isfinite(sum) || std::abs(sum) < 1e-3 * magnitude;
        if (mode == Statistic::Coverage)
            return cartesian ? path / distance : std::min(1.0, path / distance);
        if (!(path > 0)) return std::numeric_limits<double>::quiet_NaN();
        return mode == Statistic::Mean ? sum / path : sum;
    }
};

py::tuple observation_moments(const py::tuple& columns, const py::array& lengths,
                              const py::array& offsets, const py::array& distances, bool cartesian) {
    const Index n = lengths.size(), rays = distances.size();
    const Index count = static_cast<Index>(columns.size());
    if (!count || lengths.ndim() != 1 || distances.ndim() != 1 ||
        offsets.ndim() != 1 || offsets.size() - 1 != rays ||
        !py::array_t<Index, 0>::check_(offsets) || !offsets.attr("flags").attr("aligned").cast<bool>() ||
        !offsets.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Supply projections, lengths, intp offsets and ray distances.");
    const Column dl(lengths, n, true), distance(distances, rays, true);
    const auto row = offsets.unchecked<Index, 1>();
    if (row(0) != 0 || row(rays) != n)
        throw py::value_error("Expected offsets from zero through the segment count.");
    for (Index r = 0; r < rays; ++r)
        if (row(r) > row(r + 1)) throw py::value_error("Expected nondecreasing offsets.");
    std::vector<Projection> projections;
    projections.reserve(count);
    for (const auto item : columns) projections.push_back(projection(item, n));

    py::array_t<double> data({count, rays});
    py::array_t<bool> replay({count, rays});
    auto out = data.mutable_unchecked<2>();
    auto redo = replay.mutable_unchecked<2>();
    int threads = 1;
#ifdef _OPENMP
    if (n >= 32768 && rays >= 32)
        threads = static_cast<int>(std::min<Index>(rays, omp_get_max_threads()));
#endif
    // Allocate before entering OpenMP. A worker needs one accumulator per
    // output regardless of the number of chords or pixels in the batch.
    std::vector<std::vector<Moment>> workspace(threads, std::vector<Moment>(count));
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static) reduction(|:invalid)
        for (Index r = 0; r < rays; ++r) {
            int id = 0;
#ifdef _OPENMP
            id = omp_get_thread_num();
#endif
            auto& sums = workspace[id];
            std::fill(sums.begin(), sums.end(), Moment{});
            const double depth = distance(r);
            if (!(depth > 0 && std::isfinite(depth))) {
                invalid = 1;
                continue;
            }
            for (Index i = row(r); i < row(r + 1); ++i) {
                const double length = dl(i);
                if (!(length > 0 && std::isfinite(length))) {
                    invalid = 1;
                    break;
                }
                for (Index j = 0; j < count; ++j)
                    sums[j].add(projections[j], i, length, cartesian);
            }
            for (Index j = 0; j < count; ++j)
                out(j, r) = sums[j].finish(projections[j].mode, depth, cartesian, redo(j, r));
        }
    }
    if (invalid) throw py::value_error("Expected positive finite segment and ray lengths.");
    return py::make_tuple(data, replay);
}

}  // namespace

void register_observation(py::module_& m) {
    m.def("observation_moments", &observation_moments,
          "Reduce scalar fields across shared ray segments and mark unstable sums for replay.",
          py::arg("columns").noconvert(), py::arg("lengths").noconvert(), py::arg("offsets").noconvert(),
          py::arg("distances").noconvert(), py::arg("cartesian").noconvert());
}

}  // namespace measurements
