// UFLIC on one time interval. Python owns registration, the clock and image feedback.
#include "image/lic.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lic {
namespace {

using Index = py::ssize_t;
using Cohort = std::pair<Array<Point>, Array<double>>;

struct Path {
    Point pos, tangent;
    double value;
    // The midpoint of the current segment and its length after age weighting.
    Index cell;
    double fx, fy, weight;
};

struct Sums {
    double value, weight;
};

struct Interval {
    Grid g;
    const Point* start;
    const Point* delta;
    double h;
    Index steps;

    Point velocity(Point pos, double fraction) const {
        // Interpolate each grid value in time before bilinear interpolation.
        return g.interpolate(pos, [&](Index i) { return start[i] + fraction * delta[i]; });
    }

    void advance(Path& p, double fraction, double end_time, double fade) const {
        if (!valid(p.tangent)) return;
        const Point trial = p.pos + (0.5 * h) * p.tangent;
        const Point d = h * velocity(trial, fraction);
        const Point end = p.pos + d;
        p.tangent = velocity(end, end_time);
        if (!valid(p.tangent)) return;
        const Point mid = p.pos + 0.5 * d;
        const Index i = static_cast<Index>(mid.real()), j = static_cast<Index>(mid.imag());
        p.cell = j * g.nx + i;
        p.fx = mid.real() - i;
        p.fy = mid.imag() - j;
        p.weight = magnitude(d) * fade;
        p.pos = end;
    }
};

// One histogram per bilinear corner. Each owner visits seeds in their original
// order, just like one np.bincount. There are no atomic or unordered additions.
void deposit(const std::vector<Path>& paths, Sums* sums, Index nx, int corner) {
    const bool right = corner & 1, up = corner & 2;
    const Index offset = (up ? nx : 0) + (right ? 1 : 0);
    for (const auto& p : paths) {
        if (!valid(p.tangent)) continue;
        const double w = p.weight * (up ? p.fy : 1 - p.fy) * (right ? p.fx : 1 - p.fx);
        if (w == 0) continue;  // A zero-weight neighbour can be beyond the grid.
        auto& sum = sums[p.cell + offset];
        sum.value += w * p.value;
        sum.weight += w;
    }
}

using Scratch = std::array<std::vector<Sums>, 4>;

void trace(const Interval& interval, std::vector<Path>& paths, Scratch& scratch, double age,
           double lifetime, double* total, double* weight) {
    const Index count = static_cast<Index>(paths.size());
    const Index size = interval.g.ny * interval.g.nx;
    if (!count) return;
    int workers = 1;
#ifdef _OPENMP
    if (count >= 8192) workers = std::min(4, omp_get_max_threads());
#endif
    #pragma omp parallel if(workers > 1) num_threads(workers)
    {
        for (Index k = 0; k < interval.steps; ++k) {
            const double fraction = (k + 0.5) / interval.steps;
            const double end_time = (k + 1.0) / interval.steps;
            const double fade = 1 - (age + fraction) / lifetime;
            #pragma omp for schedule(static)
            for (Index i = 0; i < count; ++i)
                interval.advance(paths[i], fraction, end_time, fade);

            #pragma omp for schedule(static)
            for (int c = 0; c < 4; ++c) {
                std::fill(scratch[c].begin(), scratch[c].end(), Sums{});
                deposit(paths, scratch[c].data(), interval.g.nx, c);
            }
            #pragma omp for schedule(static)
            for (Index i = 0; i < size; ++i) {
                for (const auto& bins : scratch) {
                    total[i] += bins[i].value;
                    weight[i] += bins[i].weight;
                }
            }
        }
    }
}

py::tuple scatter(Array<Point> start, Array<Point> delta, std::vector<Cohort> seeds,
                  double h, Index steps, Index lifetime) {
    align_input(start);
    align_input(delta);
    const auto g = grid(start), b = grid(delta);
    if (g.nx != b.nx || g.ny != b.ny)
        throw std::invalid_argument("Expected two equal UFLIC grids.");
    if (!(h > 0 && std::isfinite(h)) || steps < 1 || lifetime < 1 ||
        seeds.size() > static_cast<std::size_t>(lifetime))
        throw std::invalid_argument("Invalid UFLIC substep or seed lifetime.");
    for (auto& cohort : seeds) {
        auto& pos = cohort.first;
        auto& values = cohort.second;
        align_input(pos);
        align_input(values);
        if (pos.ndim() != 1 || values.ndim() != 1 || values.size() != pos.size() || pos.size() > start.size())
            throw std::invalid_argument("Expected matching UFLIC seed position and value vectors.");
    }

    Array<double> total({g.ny, g.nx}), weight({g.ny, g.nx});
    auto* light = total.mutable_data();
    auto* support = weight.mutable_data();
    std::fill_n(light, start.size(), 0.0);
    std::fill_n(support, start.size(), 0.0);
    const Interval interval{g, start.data(), delta.data(), h, steps};
    Scratch scratch;
    for (auto& bins : scratch) bins.resize(start.size());
    py::list survivors;
    std::vector<Path> paths;
    for (const auto& cohort : seeds) {
        const auto* pos = cohort.first.data();
        const auto* values = cohort.second.data();
        const auto count = cohort.first.size();
        paths.resize(count);
        Index alive = 0;
        const double age = static_cast<double>(survivors.size());
        {
            py::gil_scoped_release release;
            for (Index i = 0; i < count; ++i) {
                const Point p = pos[i];
                if (!(p.real() >= 0 && p.real() <= g.nx - 1 && p.imag() >= 0 && p.imag() <= g.ny - 1)
                    || !std::isfinite(values[i]))
                    throw std::invalid_argument("Invalid UFLIC seed position or value.");
                paths[i] = {p, g.sample(interval.start, p), values[i], 0, 0, 0, 0};
            }
            trace(interval, paths, scratch, age, static_cast<double>(lifetime), light, support);
            for (const auto& path : paths) alive += valid(path.tangent);
        }
        Array<Point> end(alive);
        Array<double> carried(alive);
        auto* dst = end.mutable_data();
        auto* signal = carried.mutable_data();
        for (const auto& path : paths) {
            if (valid(path.tangent)) {
                *dst++ = path.pos;
                *signal++ = path.value;
            }
        }
        survivors.append(py::make_tuple(end, carried));
    }
    return py::make_tuple(total, weight, survivors);
}

}  // namespace

void bind_unsteady(py::module_& m) {
    m.def("lic_unsteady", &scatter, "Advance UFLIC seed cohorts and return ordered deposits and survivors.");
}

}  // namespace lic
