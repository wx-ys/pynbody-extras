// Fixed-centre odd velocity moments. Krajnović et al. (2006), sections 3 and 4.
#include "image/kinemetry.hpp"
#include "image/ellipse.hpp"

#include <pybind11/stl.h>

#include <exception>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <vector>

namespace image {
namespace {
namespace py = pybind11;
using namespace ellipse;
using Coefficients = std::array<double, 7>;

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
};

struct Sample {
    int index;
    double value, sigma;
};

struct Fit {
    const Detector& image;
    const double* error;
    const Settings& opt;
    double radius;
    std::vector<Coefficients> basis;
    std::vector<Sample> points;
    std::vector<Detector::Stencil> cells;
    Ring row;

    Fit(const Detector& detector, const double* errors, const Settings& settings, double a)
        : image(detector), error(errors), opt(settings), radius(a) {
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
                sigma = 0;
                for (int k = 0; k < 4; ++k)
                    sigma = std::hypot(sigma, cell.weight[k] * error[pixel(cell, k)]);
                if (!(sigma > 0 && std::isfinite(sigma))) continue;
                minimum = std::min(minimum, sigma);
                if (final) cells.push_back(cell);
            }
            points.push_back({i, value, sigma});
        }
        const int count = static_cast<int>(points.size());
        row.count = final ? count : std::max(row.count, count);
        if (count < row.total * opt.coverage) return false;
        row.code = 3;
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
        if (!error && row.count == row.total && static_cast<int>(points.size()) == row.total) {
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

    // Keep the geometry penalty independent of the fifth harmonic. A bounded
    // direct search works across discontinuities in the set of masked pixels.
    Trial search() {
        Trial best;
        const int angles = opt.pa ? 1 : 18, steps = opt.q ? 0 : 8;
        double da = opt.pa ? 0. : pi / angles;
        double dq = opt.q ? 0. : (opt.qmax - opt.qmin) / steps;
        for (int i = 0; i < angles; ++i) {
            const double pa = opt.pa.value_or(i * da);
            for (int j = steps; j >= 0; --j) {
                const double q = opt.q.value_or(j == steps ? opt.qmax : opt.qmin + j * dq);
                const Trial current = evaluate(pa, q);
                if (current.loss < best.loss) best = current;
            }
        }
        if (!std::isfinite(best.loss)) return best;
        for (; row.iterations < 96 && std::max(da, dq) > 1.e-8; ++row.iterations) {
            const Trial anchor = best;
            for (int i = da ? -1 : 0; i <= (da ? 1 : 0); ++i) {
                for (int j = dq ? -1 : 0; j <= (dq ? 1 : 0); ++j) {
                    if (!i && !j) continue;
                    const double q = dq ? std::clamp(anchor.q + j * dq, opt.qmin, opt.qmax) : anchor.q;
                    if (!i && q == anchor.q) continue;
                    const Trial current = evaluate(anchor.pa + i * da, q);
                    if (current.loss < best.loss) best = current;
                }
            }
            if (best.loss == anchor.loss) {
                da *= 0.5;
                dq *= 0.5;
            }
        }
        return best;
    }

    // For a fixed geometry, h = (X'WX)^-1 X'W B v. Project the derivatives
    // of k1 and k5 back onto independent pixels via B, including reuse of a
    // pixel by more than one sample. Retain their covariance in the ratio.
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
        std::unordered_map<py::ssize_t, std::array<double, 2>> influence;
        influence.reserve(3 * cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto& p = points[i];
            const auto& b = basis[p.index];
            const double u = std::inner_product(d1.begin(), d1.end(), b.begin(), 0.);
            const double v = std::inner_product(d5.begin(), d5.end(), b.begin(), 0.);
            for (int j = 0; j < 4; ++j) {
                const auto slot = pixel(cells[i], j);
                const double factor = cells[i].weight[j] * p.sigma * p.sigma * error[slot];
                auto& dv = influence[slot];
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
            }
        }

        // In a linear velocity field changing q leaves both third-order
        // terms zero. Preserve the observable PA and amplitude, flag q.
        const auto probe = !opt.q ? evaluate(best.pa, best.q > (opt.qmin + opt.qmax) / 2
                                                        ? opt.qmin : opt.qmax) : Trial{};
        if (!extract(best.pa, best.q, true)) return row;
        NormalSystem<7> system;
        Coefficients h;
        if (!solve(h, system)) return row;
        row.pa = best.pa;
        row.q = best.q;
        row.h = h;
        row.code = fixed ? 4 : (row.iterations == 96 ? 2 : 0);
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
             double coverage, int samples, std::optional<Array> error) {
    align_arrays({&pixels, &x, &y, &radii});
    const Detector image = detector(pixels, x, y, pixel);
    if (error) {
        align_arrays({&*error});
        if (error->ndim() != 2 || error->shape(0) != image.y.n || error->shape(1) != image.x.n)
            throw py::value_error("Velocity error shape must match image");
    }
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
    {
        py::gil_scoped_release release;
        std::exception_ptr failure;
        #pragma omp parallel for schedule(dynamic) if(n >= 4 && !(pa && q))
        for (py::ssize_t i = 0; i < n; ++i) {
            try {
                rows[i] = Fit(image, errors, opt, a[i]).run();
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
               py::arg("qmin"), py::arg("qmax"), py::arg("min_coverage"), py::arg("n_samples"), py::arg("error"));
}
}  // namespace image
