// Fixed-centre odd velocity moments. Krajnović et al. (2006), sections 3 and 4.
#include "image/kinemetry.hpp"
#include "image/ellipse.hpp"

#include <pybind11/stl.h>

#include <exception>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace image {
namespace {
namespace py = pybind11;
using namespace ellipse;
using Coefficients = std::array<double, 7>;
using Label = std::int64_t;
using Labels = py::array_t<Label, py::array::c_style>;
constexpr double tolerance = 1.e-8;

struct Settings {
    double x, y, qmin, qmax, coverage;
    std::optional<double> pa, q;
    int samples;
};

struct Ring {
    double pa = missing, q = missing, rms = missing;
    Coefficients h{missing, missing, missing, missing, missing, missing, missing};
    double k1_err = missing, k5_err = missing, ratio_err = missing;
    int count = 0, total = 0, iterations = 0, code = 1;
};

struct Trial {
    double pa = 0, q = 1, loss = std::numeric_limits<double>::infinity();
    double a1 = 0, a3 = 0, b3 = 0;
    double scale = 0, contrast = 0;
    int count = 0;

    bool improves(const Trial& other) const {
        // Only break numerical ties by support. A linear field gives
        // identical zero loss on many ellipses of different flattening.
        if (count != other.count && std::abs(loss - other.loss) <=
                64 * std::numeric_limits<double>::epsilon() * std::max(scale, other.scale))
            return count > other.count;
        return loss < other.loss;
    }
};

struct Sample {
    int index;
    double value, sigma;
};

struct Fit {
    const Detector& image;
    const double* error;
    const Label* bins;
    const Settings& opt;
    double radius;
    std::vector<Coefficients> basis;
    std::vector<Sample> points;
    std::vector<Detector::Stencil> cells;
    Ring row;
    bool exhausted = false;

    Fit(const Detector& detector, const double* errors, const Label* labels, const Settings& settings, double a)
        : image(detector), error(errors), bins(labels), opt(settings), radius(a) {
        // A multiple of four includes both axes. Form opposite points by
        // negation to keep point-antisymmetric fields paired to roundoff.
        row.total = opt.samples ? opt.samples : 4 * std::clamp(static_cast<int>(std::ceil(pi / 2 * (a / image.pixel))), 8, 1024);
        basis.resize(row.total);
        points.reserve(row.total);
        if (error) cells.reserve(row.total);
        for (int i = 0; i < row.total / 2; ++i) {
            const double psi = 2 * pi * i / row.total;
            const double s = std::sin(psi), c = 4 * i == row.total ? 0. : std::cos(psi);
            const double s3 = std::sin(3 * psi), c3 = std::cos(3 * psi);
            const double s5 = std::sin(5 * psi), c5 = std::cos(5 * psi);
            basis[i] = {1, s, c, s3, c3, s5, c5};
            basis[i + row.total / 2] = {1, -s, -c, -s3, -c3, -s5, -c5};
        }
    }

    py::ssize_t pixel(const Detector::Stencil& cell, int k) const {
        return cell.base + k % 2 + (k / 2) * image.x.n;
    }

    double uncertainty(const Detector::Stencil& cell) const {
        // A single IFU bin can supply multiple corners of this cell. Add
        // their signed influences before taking the variance.
        std::array<double, 4> terms{};
        std::array<Label, 4> groups;
        for (int k = 0; k < 4; ++k) {
            const auto p = pixel(cell, k);
            if (!(error[p] > 0 && std::isfinite(error[p]))) return missing;
            int j = k;
            if (bins) {
                groups[k] = bins[p];
                if (groups[k] < 0) return missing;
                j = 0;
                while (groups[j] != groups[k]) ++j;
            }
            terms[j] += cell.weight[k] * error[p];
        }
        const double variance = std::inner_product(terms.begin(), terms.end(), terms.begin(), 0.);
        if (std::isnormal(variance)) return std::sqrt(variance);
        // Squaring can underflow or overflow with unusual velocity units.
        return std::hypot(std::hypot(terms[0], terms[1]), std::hypot(terms[2], terms[3]));
    }

    bool extract(double pa, double q, bool final) {
        const EllipseFrame frame(opt.x, opt.y, pa);
        points.clear();
        cells.clear();
        double minimum = std::numeric_limits<double>::infinity();
        for (int i = 0; i < row.total; ++i) {
            const auto& b = basis[i];
            Detector::Stencil cell;
            const double value = frame.sample(image, radius, b[2], q * b[1], error ? &cell : nullptr);
            if (!std::isfinite(value)) continue;
            double sigma = 1;
            if (error) {
                sigma = uncertainty(cell);
                if (!(sigma > 0 && std::isfinite(sigma))) continue;
                minimum = std::min(minimum, sigma);
                if (final) cells.push_back(cell);
            }
            points.push_back({i, value, sigma});
        }
        const int count = static_cast<int>(points.size());
        row.count = final ? count : std::max(row.count, count);
        // Coverage is a quality cut, not a geometric constraint. Applying
        // it to trials would favour ellipses that dodge detector holes.
        // Compare the same fraction we report. Multiplication can round
        // the threshold just above the requested sample count.
        if (static_cast<double>(count) / row.total >= opt.coverage) row.code = 3;
        else if (final) {
            row.code = 1;
            return false;
        }
        if (count <= 7) return false;
        // Normalize to the largest inverse variance before forming products.
        if (error) for (auto& p : points) p.sigma = minimum / p.sigma;
        return true;
    }

    template<std::size_t N>
    bool solve(std::array<double, N>& coeff, NormalSystem<N>& system) const {
        const double origin = points.front().value;
        double weight = 0;
        for (const auto& p : points) {
            std::array<double, N> b;
            std::copy_n(basis[p.index].begin(), N, b.begin());
            const double w = p.sigma * p.sigma;
            system.add(b, p.value - origin, w);
            weight += w;
        }
        if (!system.solve(coeff, weight)) return false;
        coeff[0] += origin;
        return std::isfinite(coeff[0]);
    }

    Trial evaluate(double pa, double q) {
        Trial trial{pa, q};
        if (!extract(pa, q, false)) return trial;
        trial.count = static_cast<int>(points.size());
        trial.scale = std::max(std::abs(points.front().value), std::abs(points[points.size() / 2].value));
        if (trial.count == row.total)
            trial.contrast = std::abs(points.front().value - points[row.total / 2].value);
        if (!error && trial.count == row.total) {
            // On a complete, uniform ring these three columns are orthogonal
            // to each other, the intercept and B1. Opposite samples cancel A0.
            for (int i = 0; i < row.total / 2; ++i) {
                const double d = points[i].value - points[i + row.total / 2].value;
                trial.a1 += basis[i][1] * d;
                trial.a3 += basis[i][3] * d;
                trial.b3 += basis[i][4] * d;
            }
            const double scale = 2. / row.total;
            trial.a1 *= scale;
            trial.a3 *= scale;
            trial.b3 *= scale;
        } else {
            std::array<double, 5> h;
            NormalSystem<5> system;
            if (!solve(h, system)) return trial;
            trial.a1 = h[1];
            trial.a3 = h[3];
            trial.b3 = h[4];
        }
        trial.loss = std::hypot(std::hypot(trial.a1, trial.a3), trial.b3);
        return trial;
    }

    // On a fully sampled ring, the three residual coefficients usually vary
    // smoothly. Try Gauss-Newton steps within one coarse cell. Whenever a
    // derivative crosses a mask, becomes singular or fails to decrease the
    // loss, resume the bounded direct search from the best accepted point.
    bool refine(Trial& best, double da, double dq) {
        constexpr double delta = 1.e-5;
        for (int iteration = 0; iteration < 12 && best.count == row.total; ++iteration, ++row.iterations) {
            const double qa = best.q > (opt.qmin + opt.qmax) / 2 ? -dq : dq;
            const auto turn = evaluate(best.pa + da * delta, best.q);
            const auto shape = evaluate(best.pa, best.q + qa * delta);
            if (turn.count != row.total || shape.count != row.total ||
                !std::isfinite(turn.loss) || !std::isfinite(shape.loss))
                return false;
            NormalSystem<2> normal;
            for (auto term : {&Trial::a1, &Trial::a3, &Trial::b3}) {
                const double f = best.*term;
                normal.add({(turn.*term - f) / delta, (shape.*term - f) / delta}, -f);
            }
            std::array<double, 2> step;
            const auto& h = normal.matrix;
            const double scale = std::max(h[0][0], h[1][1]);
            if (!(scale > 0) || !normal.solve(step, scale)) return false;
            // Near solid-body rotation a single angular step can span many
            // grid cells in q. Refit PA at the bounded q using the first
            // (unchanged) row of the normal system.
            const double q = std::clamp(best.q + std::clamp(step[1], -1., 1.) * qa, opt.qmin, opt.qmax);
            const double dpa = da * std::clamp((h[0][2] - h[0][1] * ((q - best.q) / qa)) / h[0][0], -1., 1.);
            if (std::max(std::abs(dpa), std::abs(q - best.q)) <= tolerance) return true;
            Trial candidate;
            for (double fraction = 1.; fraction >= 1. / 16.; fraction *= 0.5) {
                candidate = evaluate(best.pa + fraction * dpa, best.q + fraction * (q - best.q));
                if (candidate.count != row.total) return false;
                if (candidate.loss < best.loss) break;
            }
            if (!(candidate.loss < best.loss)) return false;
            best = candidate;
        }
        return false;
    }

    // Keep the geometry penalty independent of the fifth harmonic. A bounded
    // direct search works across discontinuities in the set of masked pixels.
    Trial search() {
        Trial best;
        constexpr int intervals = 8;
        std::array<Trial, intervals + 1> seeds;
        const int angles = opt.pa ? 1 : 18, steps = opt.q ? 0 : intervals;
        double da = opt.pa ? 0. : pi / angles;
        double dq = opt.q ? 0. : (opt.qmax - opt.qmin) / steps;
        for (int i = 0; i < angles; ++i) {
            const double pa = opt.pa.value_or(i * da);
            for (int j = steps; j >= 0; --j) {
                const double q = opt.q.value_or(j == steps ? opt.qmax : opt.qmin + j * dq);
                const Trial current = evaluate(pa, q);
                if (current.loss < seeds[j].loss) seeds[j] = current;
                if (current.improves(best)) best = current;
            }
        }
        if (!std::isfinite(best.loss)) return best;
        if (da && dq && best.count == row.total) {
            // A trial ellipse can cross a reversal and sample two components.
            // Try the best PA at each coarse q, in order of increasing loss.
            // Stop when the squared residual relative to the diametric
            // velocity contrast is below tolerance. A systemic offset cancels.
            const double initial_q = best.q;
            bool converged = refine(best, da, dq);
            std::sort(seeds.begin(), seeds.end(), [](const Trial& a, const Trial& b) { return a.loss < b.loss; });
            for (auto candidate : seeds) {
                if (best.loss <= std::sqrt(tolerance) * best.contrast) break;
                if (candidate.q == initial_q || candidate.count != row.total || !std::isfinite(candidate.loss)) continue;
                const bool done = refine(candidate, da, dq);
                if (candidate.improves(best)) {
                    best = candidate;
                    converged = done;
                }
            }
            if (converged) return best;
        }
        for (int iteration = 0; iteration < 160 && std::max(da, dq) > tolerance; ++iteration, ++row.iterations) {
            const Trial anchor = best;
            for (int i = da ? -1 : 0; i <= (da ? 1 : 0); ++i) {
                for (int j = dq ? -1 : 0; j <= (dq ? 1 : 0); ++j) {
                    if (!i && !j) continue;
                    const double q = dq ? std::clamp(anchor.q + j * dq, opt.qmin, opt.qmax) : anchor.q;
                    if (!i && q == anchor.q) continue;
                    const Trial current = evaluate(anchor.pa + i * da, q);
                    if (current.improves(best)) best = current;
                }
            }
            if (anchor.loss - best.loss <= 32 * std::numeric_limits<double>::epsilon() * anchor.loss) {
                da *= 0.5;
                dq *= 0.5;
            } else if (da && dq && std::max(da, dq) < 0.01) {
                // Extend a successful direction along a shallow valley.
                // This avoids hundreds of tiny q steps near a linear core.
                const double turn = best.pa - anchor.pa, shape = best.q - anchor.q;
                for (double stride = 1; stride <= 8; stride *= 2) {
                    const double q = best.q + stride * shape;
                    if (q < opt.qmin || q > opt.qmax) break;
                    const auto next = evaluate(best.pa + stride * turn, q);
                    if (!next.improves(best)) break;
                    best = next;
                }
            }
        }
        exhausted = std::max(da, dq) > tolerance;
        return best;
    }

    // For a fixed geometry, h = (X'WX)^-1 X'W B v. Project the derivatives
    // of k1 and k5 back onto independent pixels or IFU bins via B, including
    // reuse across samples. Retain their covariance in the ratio.
    void uncertainties(const NormalSystem<7>& system) {
        const auto& h = row.h;
        const double k1 = std::hypot(h[1], h[2]), k5 = std::hypot(h[5], h[6]);
        auto jacobian = [&](int i, double k) {
            auto a = system.inverse_column(i);
            const auto b = system.inverse_column(i + 1);
            for (int j = 0; j < 7; ++j) a[j] = (h[i] / k) * a[j] + (h[i + 1] / k) * b[j];
            return a;
        };
        const auto d1 = k1 > 0 ? jacobian(1, k1) : Coefficients{};
        const auto d5 = k5 > 0 ? jacobian(5, k5) : Coefficients{};
        std::unordered_map<Label, std::array<double, 2>> influence;
        influence.reserve(3 * cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto& p = points[i];
            const auto& b = basis[p.index];
            const double u = std::inner_product(d1.begin(), d1.end(), b.begin(), 0.);
            const double v = std::inner_product(d5.begin(), d5.end(), b.begin(), 0.);
            for (int j = 0; j < 4; ++j) {
                const auto slot = pixel(cells[i], j);
                const double factor = cells[i].weight[j] * p.sigma * p.sigma * error[slot];
                auto& dv = influence[bins ? bins[slot] : slot];
                dv[0] += factor * u;
                dv[1] += factor * v;
            }
        }
        double e1 = 0, e5 = 0, ratio = 0;
        for (const auto& item : influence) {
            const auto& dv = item.second;
            e1 = std::hypot(e1, dv[0]);
            e5 = std::hypot(e5, dv[1]);
            if (k1 > 0) ratio = std::hypot(ratio, (dv[1] - k5 / k1 * dv[0]) / k1);
        }
        if (k1 > 0) row.k1_err = e1;
        if (k5 > 0) row.k5_err = e5;
        if (k1 > 0 && k5 > 0) row.ratio_err = ratio;
    }

    Ring run() {
        const bool fixed = opt.pa && opt.q;
        Trial best;
        if (fixed) {
            best.pa = *opt.pa;
            best.q = *opt.q;
        } else {
            best = search();
            if (!std::isfinite(best.loss)) return row;
            if (!opt.pa) {
                best.pa = std::fmod(best.pa, pi);
                if (best.pa < 0) best.pa += pi;
                if (best.pa >= pi) best.pa = 0;
            }
        }

        // In a linear velocity field changing q leaves both third-order
        // terms zero. Preserve the observable PA and amplitude, flag q.
        Trial probe;
        if (!opt.q) {
            double q = best.q > (opt.qmin + opt.qmax) / 2 ? opt.qmin : opt.qmax;
            // If the outer trial crosses a mask or the edge of the detector,
            // probe progressively closer ellipses that the image can support.
            for (int i = 0; i < 8; ++i) {
                probe = evaluate(best.pa, q);
                if (std::isfinite(probe.loss)) break;
                q = 0.5 * (q + best.q);
            }
        }
        if (!extract(best.pa, best.q, true)) return row;
        NormalSystem<7> system;
        Coefficients h;
        if (!solve(h, system)) return row;
        row.pa = best.pa;
        row.q = best.q;
        row.h = h;
        row.code = fixed ? 4 : (exhausted ? 2 : 0);
        const double k1 = std::hypot(h[1], h[2]);
        if (!opt.q && std::isfinite(probe.loss) &&
            std::hypot(probe.a3 - best.a3, probe.b3 - best.b3) <= 1.e-10 * k1) {
            row.q = missing;
            row.code = 5;
        }
        double norm = 0;
        for (const auto& p : points) {
            const auto& b = basis[p.index];
            const double residual = (p.value - h[0]) - std::inner_product(h.begin() + 1, h.end(), b.begin() + 1, 0.);
            norm = std::hypot(norm, residual);
        }
        row.rms = norm / std::sqrt(row.count);
        if (error) uncertainties(system);
        return row;
    }
};

py::dict fit(Array pixels, Array x, Array y, Array radii, double pixel, double x0, double y0,
             std::optional<double> pa, std::optional<double> q, double qmin, double qmax,
             double coverage, int samples, std::optional<Array> error, std::optional<Labels> bins) {
    align_arrays({&pixels, &x, &y, &radii});
    const Detector image = detector(pixels, x, y, pixel);
    if (error) {
        align_arrays({&*error});
        if (error->ndim() != 2 || error->shape(0) != image.y.n || error->shape(1) != image.x.n)
            throw py::value_error("Velocity error shape must match image");
    }
    if (bins && (!error || bins->ndim() != 2 || bins->shape(0) != image.y.n ||
                 bins->shape(1) != image.x.n || reinterpret_cast<std::uintptr_t>(bins->data()) % alignof(Label)))
        throw py::value_error("error_bins must be an aligned label map matching the velocity errors");
    if (!(image.x.contains(x0) && image.y.contains(y0) && pixel > 0 && std::isfinite(pixel)
          && (!pa || std::isfinite(*pa)) && (!q || (*q > 0 && *q <= 1))
          && 0 < qmin && qmin < qmax && qmax <= 1))
        throw py::value_error("Invalid centre, pixel scale, PA, q or q_bounds");
    if (!(coverage > 0 && coverage <= 1) || (samples && (samples < 12 || samples > 65536 || samples % 2)))
        throw py::value_error("Invalid min_coverage or n_samples");
    const auto n = radii.size();
    const double* a = radii.data();
    if (radii.ndim() != 1 || n < 1) throw py::value_error("Expected a nonempty sma vector");
    for (py::ssize_t i = 0; i < n; ++i) {
        if (!(a[i] > 0 && std::isfinite(a[i]) && a[i] / pixel <= 1.e6 && (!i || a[i] > a[i - 1])))
            throw py::value_error("sma must increase strictly in (0, 1e6 pixels]");
    }
    const Settings opt{x0, y0, qmin, qmax, coverage, pa, q, samples};
    std::vector<Ring> rows(n);
    const double* errors = error ? error->data() : nullptr;
    const Label* labels = bins ? bins->data() : nullptr;
    {
        py::gil_scoped_release release;
        std::exception_ptr failure;
        int workers = 1;
        #ifdef _OPENMP
        if (n >= 4 && !(pa && q)) workers = static_cast<int>(std::min<py::ssize_t>(n, omp_get_max_threads()));
        #endif
        #pragma omp parallel for schedule(dynamic) if(workers > 1) num_threads(workers)
        for (py::ssize_t i = 0; i < n; ++i) {
            try {
                rows[i] = Fit(image, errors, labels, opt, a[i]).run();
            } catch (...) {
                #pragma omp critical(kinemetry_failure)
                { if (!failure) failure = std::current_exception(); }
            }
        }
        if (failure) std::rethrow_exception(failure);
    }
    py::dict columns;
    auto column = [&](const char* name, auto read) {
        py::array_t<decltype(read(rows.front()))> values(n);
        auto* out = values.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) out[i] = read(rows[i]);
        columns[name] = std::move(values);
    };
    column("pa", [](const Ring& r) { return r.pa; });
    column("q", [](const Ring& r) { return r.q; });
    const char* names[] = {"a0", "a1", "b1", "a3", "b3", "a5", "b5"};
    for (int i = 0; i < 7; ++i) column(names[i], [i](const Ring& r) { return r.h[i]; });
    column("rms", [](const Ring& r) { return r.rms; });
    column("k1_err", [](const Ring& r) { return r.k1_err; });
    column("k5_err", [](const Ring& r) { return r.k5_err; });
    column("k5_over_k1_err", [](const Ring& r) { return r.ratio_err; });
    column("ndata", [](const Ring& r) { return r.count; });
    column("nflag", [](const Ring& r) { return r.total - r.count; });
    column("niter", [](const Ring& r) { return r.iterations; });
    column("stop_code", [](const Ring& r) { return r.code; });
    return columns;
}
}  // namespace

void register_kinemetry(py::module_& module) {
    module.def("kinemetry", &fit, py::arg("pixels"), py::arg("x"), py::arg("y"), py::arg("sma"),
               py::arg("pixel"), py::arg("x0"), py::arg("y0"), py::arg("pa"), py::arg("q"),
               py::arg("qmin"), py::arg("qmax"), py::arg("min_coverage"), py::arg("n_samples"), py::arg("error"),
               py::arg("error_bins") = py::none());
}
}  // namespace image
