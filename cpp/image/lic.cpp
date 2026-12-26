// Centre-seeded convolution and sparse, forward disk rendering.
#include "image/lic.hpp"

#include <memory>
#include <optional>

namespace lic {
namespace {

template<class T>
Grid validate(Array<Point>& field, Array<T>& texture, double step) {
    const Grid g = grid(field);
    if (texture.ndim() != 2 || texture.shape(0) != g.ny || texture.shape(1) != g.nx)
        throw std::invalid_argument("Texture and vector field must share a 2-D detector.");
    if (!(step > 0 && step <= 1))
        throw std::invalid_argument("Expected a step in (0, 1].");
    align_input(field);
    align_input(texture);
    return g;
}

// NumPy rounds the product before adding it. Keep this rounding identical
// when the compiler inlines the direct walk and cached replay differently.
inline double weighted_sample(const Grid& g, const double* noise, Point p, double weight) {
    const volatile double term = weight * g.sample(noise, p);
    return term;
}

// Both symmetric windows and the zero-extended OLIC ramp use the same RK2
// positions. Each seed owns one pixel, with no cross-worker reductions.
template<bool Ramp>
Array<double> trace(Array<Point> field, Array<double> texture, Array<double> weights, double step) {
    const Grid g = validate(field, texture, step);
    if (weights.ndim() != 1 || weights.size() < 1)
        throw std::invalid_argument("Expected one weight per step.");
    align_input(weights);
    const auto count = field.size();
    const auto steps = weights.size();
    const double centre = Ramp ? steps + 1.0 : 1.0;
    const double full_mass = centre * (2.0 * steps + 1);
    Array<double> result({g.ny, g.nx});
    const auto* f = field.data();
    const auto* noise = texture.data();
    const auto* w = weights.data();
    auto* dst = result.mutable_data();
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(count >= 4096)
#endif
        for (py::ssize_t i = 0; i < count; ++i) {
            const Point initial = direction(f[i]);
            if (!valid(initial)) {
                dst[i] = NAN;
                continue;
            }
            double sum = centre * noise[i], mass = 1.0;
            const Point origin(static_cast<double>(i % g.nx), static_cast<double>(i / g.nx));
            for (int sign : {-1, 1}) {
                Point p = origin, tangent = initial;
                for (py::ssize_t k = 0; k < steps; ++k) {
                    p = g.advance(f, p, tangent, sign * step);
                    if (!valid(p)) break;
                    const double weight = Ramp ? centre - sign * w[k] : w[k];
                    sum += weighted_sample(g, noise, p, weight);
                    if (!Ramp) mass += weight;
                }
            }
            dst[i] = sum / (Ramp ? full_mass : mass);
        }
    }
    return result;
}

void paint(Grid g, double* dst, Point p, double intensity) {
    const auto x = static_cast<py::ssize_t>(std::nearbyint(p.real()));
    const auto y = static_cast<py::ssize_t>(std::nearbyint(p.imag()));
    for (auto j = y - 1; j <= y + 1; ++j) {
        if (j < 0 || j >= g.ny) continue;
        const double dy = j - p.imag();
        for (auto i = x - 1; i <= x + 1; ++i) {
            if (i < 0 || i >= g.nx) continue;
            const double dx = i - p.real();
            const double r2 = dx * dx + dy * dy;
            if (r2 >= 2.25) continue;
            const double value = intensity * (r2 <= 0.25 ? 1.0 : 1.5 - std::sqrt(r2));
            double& pixel = dst[j * g.nx + i];
            if (value > pixel) pixel = value;
        }
    }
}

// Disks overlap. A single sparse traversal avoids shared writes and an
// extra detector-sized scratch buffer for each worker.
Array<double> disks(Array<Point> field, Array<bool> drops, int steps, double step) {
    const Grid g = validate(field, drops, step);
    if (steps < 1) throw std::invalid_argument("Expected a positive number of steps.");
    Array<double> result({g.ny, g.nx});
    const auto* f = field.data();
    const auto* seeds = drops.data();
    auto* dst = result.mutable_data();
    const auto count = field.size();
    const double denom = 2.0 * steps + 1;
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < count; ++i)
            dst[i] = valid(f[i]) ? 0.0 : NAN;
        for (py::ssize_t i = 0; i < count; ++i) {
            if (!seeds[i] || !valid(f[i])) continue;
            const Point origin(static_cast<double>(i % g.nx), static_cast<double>(i / g.nx));
            const Point initial = direction(f[i]);
            paint(g, dst, origin, (steps + 1.0) / denom);
            for (int sign : {-1, 1}) {
                Point p = origin, tangent = initial;
                for (int k = 0; k < steps; ++k) {
                    p = g.advance(f, p, tangent, sign * step);
                    if (!valid(p)) break;
                    paint(g, dst, p, (steps + 1.0 + sign * (k + 1.0)) / denom);
                }
            }
        }
    }
    return result;
}

using Index = py::ssize_t;

// End each short arm with one invalid point. Truncated tails need not be
// initialized, and replay never reads them. Keep both coordinates in double
// precision so interpolation sees exactly the same input as a fresh walk.
struct Position {
    double x, y;
};

class Paths {
    Grid g;
    Index steps, count;
    bool sparse;
    std::unique_ptr<std::uint8_t[]> support;
    std::unique_ptr<Index[]> seeds;
    std::unique_ptr<Position[]> positions;

    template<class Visit>
    void replay(Index n, Visit visit) const {
        const auto* arm = positions.get() + 2 * n * steps;
        for (int sign : {-1, 1}) {
            for (Index k = 0; k < steps; ++k) {
                const Point p(arm[k].x, arm[k].y);
                if (!valid(p)) break;
                visit(p, sign, k);
            }
            arm += steps;
        }
    }

    template<bool Ramp>
    void convolve(const double* noise, const double* w, double* dst) const {
        const double centre = Ramp ? steps + 1.0 : 1.0;
        const double full_mass = centre * (2.0 * steps + 1);
        const Index pixels = count;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(pixels >= 4096)
#endif
        for (Index i = 0; i < pixels; ++i) {
            if (!support[i]) {
                dst[i] = NAN;
                continue;
            }
            double sum = centre * noise[i], mass = 1.0;
            replay(i, [&](Point p, int sign, Index k) {
                const double weight = Ramp ? centre - sign * w[k] : w[k];
                sum += weighted_sample(g, noise, p, weight);
                if (!Ramp) mass += weight;
            });
            dst[i] = sum / (Ramp ? full_mass : mass);
        }
    }

public:
    Paths(Grid grid, Index length, double step, const Point* field, const bool* sites, Index n)
        : g(grid), steps(length), count(n), sparse(sites != nullptr),
          support(new std::uint8_t[g.ny * g.nx]), seeds(sparse ? new Index[n] : nullptr),
          positions(new Position[2 * n * steps]) {
        if (sparse) {
            Index next = 0;
            for (Index i = 0; i < g.ny * g.nx; ++i) {
                support[i] = valid(field[i]);
                if (support[i] && sites[i]) {
                    if (next == n) throw std::invalid_argument("LIC sites changed during preparation.");
                    seeds[next++] = i;
                }
            }
            if (next != n) throw std::invalid_argument("LIC sites changed during preparation.");
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= 4096)
#endif
        for (Index j = 0; j < n; ++j) {
            const Index i = sparse ? seeds[j] : j;
            const Point initial = direction(field[i]);
            if (!sparse) {
                support[i] = valid(initial);
                if (!support[i]) continue;
            }
            const Point origin(static_cast<double>(i % g.nx), static_cast<double>(i / g.nx));
            auto* arm = positions.get() + 2 * j * steps;
            for (int sign : {-1, 1}) {
                Point p = origin, tangent = initial;
                for (Index k = 0; k < steps; ++k) {
                    p = g.advance(field, p, tangent, sign * step);
                    arm[k] = {p.real(), p.imag()};
                    if (!valid(p)) break;
                }
                arm += steps;
            }
        }
    }

    std::size_t nbytes() const {
        return g.ny * g.nx + (sparse ? count * sizeof(Index) : 0) + 2 * count * steps * sizeof(Position);
    }

    Array<double> trace(Array<double> texture, Array<double> weights, bool ramp) const {
        if (sparse) throw std::invalid_argument("Convolution requires dense LIC paths.");
        if (texture.ndim() != 2 || texture.shape(0) != g.ny || texture.shape(1) != g.nx)
            throw std::invalid_argument("Texture must match the LIC detector.");
        if (weights.ndim() != 1 || weights.size() != steps)
            throw std::invalid_argument("Expected one weight per cached step.");
        align_input(texture);
        align_input(weights);
        Array<double> result({g.ny, g.nx});
        const auto* noise = texture.data();
        const auto* w = weights.data();
        auto* dst = result.mutable_data();
        {
            py::gil_scoped_release release;
            if (ramp) convolve<true>(noise, w, dst);
            else convolve<false>(noise, w, dst);
        }
        return result;
    }

    Array<double> disks() const {
        if (!sparse) throw std::invalid_argument("Disk rendering requires sparse LIC paths.");
        Array<double> result({g.ny, g.nx});
        auto* dst = result.mutable_data();
        const double denom = 2.0 * steps + 1;
        {
            py::gil_scoped_release release;
            for (Index i = 0; i < g.ny * g.nx; ++i) dst[i] = support[i] ? 0.0 : NAN;
            // Disks overlap. Replay the same deterministic order as the direct call.
            for (Index j = 0; j < count; ++j) {
                const Index i = seeds[j];
                const Point origin(static_cast<double>(i % g.nx), static_cast<double>(i / g.nx));
                paint(g, dst, origin, (steps + 1.0) / denom);
                replay(j, [&](Point p, int sign, Index k) {
                    paint(g, dst, p, (steps + 1.0 + sign * (k + 1.0)) / denom);
                });
            }
        }
        return result;
    }
};

std::unique_ptr<Paths> paths(Array<Point> field, Index steps, double step, py::object sites, Index max_bytes) {
    const Grid g = grid(field);
    if (steps < 1 || !(step > 0 && step <= 1) || max_bytes < 0)
        throw std::invalid_argument("Expected positive steps, a step in (0, 1] and a nonnegative LIC byte budget.");
    std::optional<Array<bool>> selected;
    if (!sites.is_none()) {
        if (!py::array_t<bool, 0>::check_(sites))
            throw std::invalid_argument("LIC sites must be a Boolean array.");
        selected.emplace(sites);
        if (selected->ndim() != 2 || selected->shape(0) != g.ny || selected->shape(1) != g.nx)
            throw std::invalid_argument("LIC sites must match the 2-D detector.");
    }
    const Index pixels = field.size();
    if (max_bytes < pixels) return nullptr;
    align_input(field);
    const auto* f = field.data();
    const auto* chosen = selected ? selected->data() : nullptr;
    py::gil_scoped_release release;
    Index n = pixels;
    if (chosen) {
        n = 0;
        for (Index i = 0; i < pixels; ++i)
            if (chosen[i] && valid(f[i])) ++n;
    }
    // Divide the remaining budget before multiplying dimensions. No plan
    // buffer is allocated until support, seed IDs and both arms all fit.
    std::size_t budget = static_cast<std::size_t>(max_bytes - pixels);
    if (chosen) {
        if (static_cast<std::size_t>(n) > budget / sizeof(Index)) return nullptr;
        budget -= n * sizeof(Index);
    }
    if (n && static_cast<std::size_t>(steps) > budget / sizeof(Position) / 2 / n) return nullptr;
    return std::make_unique<Paths>(g, steps, step, f, chosen, n);
}
}  // namespace

void bind_steady(py::module_& m) {
    m.def("lic_trace", [](Array<Point> field, Array<double> texture, Array<double> weights,
                          double step, bool ramp) {
        return ramp ? trace<true>(field, texture, weights, step)
                    : trace<false>(field, texture, weights, step);
    });
    m.def("lic_disks", &disks);
    py::class_<Paths>(m, "LICPaths")
        .def_property_readonly("nbytes", &Paths::nbytes)
        .def("trace", &Paths::trace, py::arg("texture"), py::arg("weights"), py::arg("ramp"))
        .def("disks", &Paths::disks);
    m.def("lic_paths", &paths, "Own dense or sparse RK2 paths, returning None if they exceed the byte budget.",
          py::arg("field"), py::arg("steps"), py::arg("step"), py::arg("sites"), py::arg("max_bytes"));
}
}  // namespace lic
