// Fit elliptical isophotes using the polar-angle version of Jedrzejewski (1987).
// See https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections
#include "image/isophotes.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace image {
namespace {
namespace py = pybind11;
constexpr double pi = 3.14159265358979323846;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Axis {
    const double* coord;
    py::ssize_t n;
    double inverse = 0;

    explicit Axis(const Array& values) : coord(values.data()), n(values.size()) {
        if (values.ndim() != 1 || n < 2 || !std::isfinite(coord[0]))
            throw py::value_error("Expected at least two finite pixel centres per axis");
        const double spacing = (coord[n - 1] - coord[0]) / (n - 1);
        bool regular = std::isfinite(spacing);
        for (py::ssize_t i = 1; i < n; ++i) {
            const double delta = coord[i] - coord[i - 1];
            if (!(delta > 0 && std::isfinite(delta)))
                throw py::value_error("Pixel centres must increase strictly");
            if (std::abs(delta - spacing) > 1.e-10 * spacing) regular = false;
        }
        if (regular && std::isfinite(1 / spacing)) inverse = 1 / spacing;
    }

    bool contains(double p) const { return p >= coord[0] && p <= coord[n - 1]; }

    py::ssize_t index(double p, double& fraction) const {
        // p is in bounds. Check the bracket even for nominally uniform axes.
        py::ssize_t i = inverse ? std::min(n - 2, static_cast<py::ssize_t>((p - coord[0]) * inverse)) : 0;
        if (!inverse || p < coord[i] || p > coord[i + 1])
            i = std::upper_bound(coord, coord + n - 1, p) - coord - 1;
        fraction = (p - coord[i]) / (coord[i + 1] - coord[i]);
        return i;
    }
};

struct Detector {
    const double* data;
    Axis x, y;
    double pixel;

    double interpolate(double u, double v) const {
        if (!x.contains(u) || !y.contains(v)) return missing;
        double dx, dy;
        const auto i = x.index(u, dx), j = y.index(v, dy);
        const double* p = data + j * x.n + i;
        const double* q = p + x.n;
        // All four neighbours must be usable. Differencing preserves a constant sky.
        const double bottom = p[0] + dx * (p[1] - p[0]);
        const double top = q[0] + dx * (q[1] - q[0]);
        return bottom + dy * (top - bottom);
    }
};

struct Geometry {
    double x, y, eps, pa;
};

struct Options {
    bool fix_center, fix_eps, fix_pa;
    int minit, maxit, nclip;
    double conver, fflag, sclip;
};

struct Point {
    double s, c, value;
};

// Keep the squares in range even for extreme surface brightness units.
double scatter(const std::vector<Point>& points, double mean, std::size_t divisor) {
    double scale = 0, sum = 0;
    for (const auto& p : points) {
        const double d = std::abs(p.value - mean);
        if (d > scale) {
            const double ratio = scale / d;
            sum = 1 + sum * ratio * ratio;
            scale = d;
        } else if (d > 0) {
            const double ratio = d / scale;
            sum += ratio * ratio;
        }
    }
    return scale * std::sqrt(sum / divisor);
}

struct Samples {
    std::vector<Point> points;
    int total;
    double mean, rms;

    void statistics() {
        mean = rms = missing;
        if (points.empty()) return;
        double sum = 0;
        const double base = points.front().value;
        for (const auto& p : points) sum += p.value - base;
        mean = base + sum / points.size();
        if (points.size() < 2) return;
        rms = scatter(points, mean, points.size() - 1);
    }

    void extract(const Detector& image, Geometry g, double a, const Options& options) {
        points.clear();
        total = 0;
        const double cp = std::cos(g.pa), sp = std::sin(g.pa), q = 1 - g.eps;
        const double start = 0.5 * std::clamp(3 * image.pixel / a, 0.05, 0.1);
        // Angular advances approximate one detector pixel, capped for small radii.
        for (double phi = start; phi < start + 2 * pi;) {
            const double s = std::sin(phi), c = std::cos(phi);
            const double r = a * q / std::sqrt(q * q * c * c + s * s);
            const double value = image.interpolate(g.x + r * (cp * c - sp * s), g.y + r * (sp * c + cp * s));
            if (std::isfinite(value)) points.push_back({s, c, value});
            ++total;
            const double next = phi + std::min(0.5, image.pixel / r);
            if (!(next > phi)) throw std::invalid_argument("Angular sampling cannot advance at this radius");
            phi = next;
        }
        statistics();
        for (int round = 0; round < options.nclip && rms > 0; ++round) {
            const auto end = std::remove_if(points.begin(), points.end(), [&](const Point& p) {
                return std::abs(p.value - mean) > options.sclip * rms;
            });
            if (end == points.end()) break;
            points.erase(end, points.end());
            statistics();
        }
    }

    bool covered(double fraction) const { return points.size() >= fraction * total; }
};

// Keep the small triangular factor for uncertainty estimates on the final
// ellipse. These formal errors assume independent samples of equal variance.
template<std::size_t N>
struct NormalSystem {
    double matrix[N][N + 1]{};

    std::array<double, N> errors(const Samples& residual, std::size_t fitted) const {
        std::array<double, N> result;
        result.fill(missing);
        const auto n = residual.points.size();
        if (n <= fitted) return result;
        const double sigma = scatter(residual.points, 0., n - fitted);
        // Elimination of X^T X leaves D*U in the upper triangle, where U
        // has unit diagonal and X^T X = U^T D U. For each harmonic solve
        // U^T z = e_i. Its unscaled variance is z^T D^{-1} z.
        for (std::size_t i = 1; i < N; ++i) {
            double z[N]{}, variance = 0;
            z[i] = 1;
            for (std::size_t j = i; j < N; ++j) {
                const double scaled = z[j] / matrix[j][j];
                variance += z[j] * scaled;
                for (std::size_t k = j + 1; k < N; ++k) z[k] -= scaled * matrix[j][k];
            }
            result[i] = sigma * std::sqrt(variance);
        }
        return result;
    }
};

// A small least-squares system with bounded trigonometric columns. Centre
// intensities first so a bright constant background does not leak into shape.
template<std::size_t N, class Basis>
bool subtract_model(Samples& sample, Basis basis, std::array<double, N>& coeff, NormalSystem<N>& system) {
    if (sample.points.size() <= N) return false;
    auto& matrix = system.matrix;
    for (const auto& p : sample.points) {
        const auto b = basis(p);
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = i; j < N; ++j) matrix[i][j] += b[i] * b[j];
            matrix[i][N] += b[i] * (p.value - sample.mean);
        }
    }
    // Symmetric elimination. Reject singular or poorly constrained arcs.
    for (std::size_t i = 0; i < N; ++i) {
        if (matrix[i][i] < 1.e-10 * sample.points.size()) return false;
        for (std::size_t j = i + 1; j < N; ++j) {
            const double ratio = matrix[i][j] / matrix[i][i];
            for (std::size_t k = j; k <= N; ++k) matrix[j][k] -= ratio * matrix[i][k];
        }
    }
    for (std::size_t i = N; i-- > 0;) {
        double rhs = matrix[i][N];
        for (std::size_t j = i + 1; j < N; ++j) rhs -= matrix[i][j] * coeff[j];
        coeff[i] = rhs / matrix[i][i];
        if (!std::isfinite(coeff[i])) return false;
    }
    for (auto& p : sample.points) {
        const auto b = basis(p);
        p.value -= sample.mean;
        for (std::size_t j = 0; j < N; ++j) p.value -= coeff[j] * b[j];
    }
    sample.mean = 0;
    return true;
}

auto low_orders(const Point& p) {
    return std::array<double, 5>{1, p.s, p.c, 2 * p.s * p.c, p.c * p.c - p.s * p.s};
}

double wrap(double angle) {
    angle = std::fmod(angle, pi);
    if (angle < 0) angle += pi;
    return angle == pi ? 0 : angle;
}

struct Result {
    Geometry geometry;
    double tflux_e = missing, tflux_c = missing;
    py::ssize_t npix_e = 0, npix_c = 0;
    double intens = missing, rms = missing, grad = missing, grad_error = missing;
    double grad_r_error = missing, x0_err = missing, y0_err = missing, ellip_err = missing, pa_err = missing;
    double a3 = missing, b3 = missing, a4 = missing, b4 = missing;
    double a3_err = missing, b3_err = missing, a4_err = missing, b4_err = missing;
    int ndata = 0, nflag = 0, niter = 0, stop_code = 3;

    // Empirical projection of the low harmonic errors (Busko 1996,
    // ASPC 101, 139), as in photutils.isophote.Isophote._compute_errors.
    void geometry_errors(const Samples& residual, const NormalSystem<5>& low, double a, const Options& opt) {
        const auto error = low.errors(residual, 5);
        const double slope = std::abs(grad), q = 1 - geometry.eps;
        if (!opt.fix_center) {
            const double major = error[2] / slope, minor = q * error[1] / slope;
            const double c = std::cos(geometry.pa), s = std::sin(geometry.pa);
            x0_err = std::hypot(major * c, minor * s);
            y0_err = std::hypot(major * s, minor * c);
        }
        if (!opt.fix_eps) ellip_err = 2 * q * (error[4] / slope) / a;
        if (!opt.fix_pa && geometry.eps >= 1.e-8)
            pa_err = 2 * q * (error[3] / slope) / a / (geometry.eps * (1 + q));
    }

    void deviations(Samples& residual, double a) {
        const double norm = a * std::abs(grad);
        if (!(norm > 0 && std::isfinite(norm))) return;
        // Count all earlier harmonics but only one intercept, as in
        // Photutils 3.2. Propagate the gradient error even near zero amplitude.
        const bool estimate = (stop_code == 0 || stop_code == 4) && std::isfinite(grad_r_error);
        NormalSystem<3> third, fourth;
        std::array<double, 3> h;
        if (!subtract_model(residual, [](const Point& p) {
                return std::array<double, 3>{1, p.s * (3 - 4 * p.s * p.s), p.c * (4 * p.c * p.c - 3)};
            }, h, third)) return;
        // A half-turn leaves the ellipse unchanged but reverses odd terms.
        // Express them relative to the returned major axis in [0, pi).
        const double sign = std::cos(geometry.pa - wrap(geometry.pa)) < 0 ? -1 : 1;
        a3 = sign * h[1] / norm;
        b3 = sign * h[2] / norm;
        if (estimate) {
            const auto error = third.errors(residual, 7);
            a3_err = std::hypot(error[1] / norm, a3 * grad_r_error);
            b3_err = std::hypot(error[2] / norm, b3 * grad_r_error);
        }
        if (!subtract_model(residual, [](const Point& p) {
                const double s2 = 2 * p.s * p.c, c2 = p.c * p.c - p.s * p.s;
                return std::array<double, 3>{1, 2 * s2 * c2, c2 * c2 - s2 * s2};
            }, h, fourth)) return;
        a4 = h[1] / norm;
        b4 = h[2] / norm;
        if (estimate) {
            const auto error = fourth.errors(residual, 9);
            a4_err = std::hypot(error[1] / norm, a4 * grad_r_error);
            b4_err = std::hypot(error[2] / norm, b4 * grad_r_error);
        }
    }
};

void gradient(const Detector& image, double a, const Options& options, Samples& outer, Result& row) {
    for (const double fraction : {0.1, 0.2}) {
        outer.extract(image, row.geometry, a * (1 + fraction), options);
        if (!outer.covered(options.fflag) || outer.points.size() < 2) continue;
        const double delta = fraction * a;
        row.grad = (outer.mean - row.intens) / delta;
        row.grad_error = std::hypot(row.rms / std::sqrt(row.ndata), outer.rms / std::sqrt(outer.points.size())) / delta;
        if (row.grad < 0) break;
    }
    if (row.grad != 0 && std::isfinite(row.grad) && std::isfinite(row.grad_error))
        row.grad_r_error = row.grad_error / std::abs(row.grad);
}

// The first harmonic moves the centre along the minor or major axis.
// The second rotates the major axis or changes the axial ratio.
void correct(Geometry& g, int term, double amplitude, double slope, double a, bool fix_pa, double damping) {
    const double q = 1 - g.eps;
    const double d = -amplitude / slope;
    if (term == 1) {
        g.x -= damping * q * d * std::sin(g.pa);
        g.y += damping * q * d * std::cos(g.pa);
    } else if (term == 2) {
        g.x += damping * d * std::cos(g.pa);
        g.y += damping * d * std::sin(g.pa);
    } else if (term == 3) {
        const double turn = 2 * q * d / (a * (1 - q * q));
        // Limit the linearized update before damping. Otherwise successive
        // large turns can bounce indefinitely between the two angular limits.
        // Wrap only on output to keep the sampling phase continuous near zero.
        g.pa += damping * std::clamp(turn, -pi / 8, pi / 8);
    } else {
        g.eps += damping * std::clamp(2 * q * d / a, -0.35, 0.35);
        if (g.eps < 0 && !fix_pa) {
            g.eps = -g.eps;
            g.pa += pi / 2;
        }
        g.eps = std::max(0., g.eps);
    }
}

Result fit_one(const Detector& image, double a, Geometry g, const Options& opt, bool seed) {
    Samples sample, outer, best_residual;
    Result best{g};
    double minimum = std::numeric_limits<double>::infinity();
    int last_term = 0;
    double last_amplitude = 0;
    const int minit = std::min(opt.maxit, seed ? 2 * opt.minit : opt.minit);
    const bool fixed = opt.fix_center && opt.fix_eps && (opt.fix_pa || g.eps == 0);
    for (int iteration = 1; iteration <= opt.maxit; ++iteration) {
        sample.extract(image, g, a, opt);
        Result row{g};
        row.ndata = static_cast<int>(sample.points.size());
        row.nflag = sample.total - row.ndata;
        row.intens = sample.mean;
        row.rms = sample.rms;
        row.niter = fixed ? 0 : iteration;
        if (!sample.covered(opt.fflag)) {
            row.stop_code = 1;
            return row;
        }
        std::array<double, 5> h;
        NormalSystem<5> low;
        if (!subtract_model(sample, low_orders, h, low)) return row;
        gradient(image, a, opt, outer, row);
        if (fixed) {
            row.stop_code = 4;
            row.deviations(sample, a);
            return row;
        }
        if (!(row.grad < 0 && std::isfinite(row.grad))) {
            row.stop_code = 5;
            return row;
        }
        if (opt.fix_center) h[1] = h[2] = 0;
        if (opt.fix_pa || (opt.fix_eps && g.eps == 0)) h[3] = 0;
        if (opt.fix_eps) h[4] = 0;
        // A circle has no preferred major axis. Use both second-order
        // coefficients to choose an initial direction before dividing by e.
        const bool circular = g.eps < 1.e-8 && !opt.fix_pa && !opt.fix_eps;
        const double direction = circular ? 0.5 * std::atan2(h[3], h[4]) : 0.;
        if (circular) {
            h[4] = std::hypot(h[3], h[4]);
            h[3] = 0;
        }
        int term = 1;
        for (int k = 2; k <= 4; ++k)
            if (std::abs(h[k]) > std::abs(h[term])) term = k;
        const double amplitude = std::abs(h[term]);
        const double tolerance = opt.conver * std::sqrt(2.) * scatter(sample.points, 0., sample.points.size());
        if (iteration >= minit && amplitude <= tolerance) {
            row.stop_code = row.grad_error <= -0.5 * row.grad ? 0 : 5;
            if (row.stop_code == 0) row.geometry_errors(sample, low, a, opt);
            row.deviations(sample, a);
            return row;
        }
        if (amplitude < minimum) {
            minimum = amplitude;
            best = row;
            best.stop_code = 2;
            best_residual.points.swap(sample.points);
            best_residual.mean = 0;
        }
        if (iteration == opt.maxit) break;
        if (term == 4 && circular) g.pa += direction;
        const bool reverse = term == last_term && (h[term] < 0) != (last_amplitude < 0);
        correct(g, term, h[term], row.grad, a, opt.fix_pa, reverse ? 0.5 : 1.);
        last_term = term;
        last_amplitude = h[term];
        if (!image.x.contains(g.x) || !image.y.contains(g.y) || !(g.eps <= 0.95) || !std::isfinite(g.pa)) {
            row.stop_code = 5;
            return row;
        }
    }
    best.niter = opt.maxit;
    best.deviations(best_residual, a);
    return best;
}

// Sum finite pixels by centre membership. Clipping applies to the sampled
// line only. A photometric aperture keeps all unmasked enclosed pixels.
void apertures(const Detector& image, double a, Result& row) {
    const auto& g = row.geometry;
    const auto& x = image.x;
    const auto& y = image.y;
    const double c = std::cos(g.pa), s = std::sin(g.pa), q = 1 - g.eps;
    // Include boundary centres despite roundoff in the normalized squared
    // radius. The minor-axis projection amplifies coordinate errors by 1/q.
    constexpr double roundoff = 8 * std::numeric_limits<double>::epsilon();
    constexpr double circle_limit = 1 + roundoff;
    const double ellipse_limit = 1 + roundoff / q;
    const double reach = a * circle_limit;
    const auto left = std::lower_bound(x.coord, x.coord + x.n, g.x - reach) - x.coord;
    const auto right = std::upper_bound(x.coord, x.coord + x.n, g.x + reach) - x.coord;
    const auto bottom = std::lower_bound(y.coord, y.coord + y.n, g.y - reach) - y.coord;
    const auto top = std::upper_bound(y.coord, y.coord + y.n, g.y + reach) - y.coord;
    double ellipse = 0, circle = 0;
    for (auto j = bottom; j < top; ++j) {
        const double dy = (y.coord[j] - g.y) / a;
        for (auto i = left; i < right; ++i) {
            const double value = image.data[j * x.n + i];
            const double dx = (x.coord[i] - g.x) / a;
            if (!std::isfinite(value) || dx * dx + dy * dy > circle_limit) continue;
            ++row.npix_c;
            circle += value;
            const double u = c * dx + s * dy, v = (c * dy - s * dx) / q;
            if (q == 1 || u * u + v * v <= ellipse_limit) {
                ++row.npix_e;
                ellipse += value;
            }
        }
    }
    if (row.npix_e) row.tflux_e = ellipse;
    if (row.npix_c) row.tflux_c = circle;
}

// Replay only the final geometries, preserving the actual angular phase,
// clipping and exclusions. The profile does not retain the source detector.
py::array_t<double> sampled_coordinates(const Detector& image, const double* a,
                                        const std::vector<Result>& rows, const Options& options) {
    py::ssize_t count = 0;
    for (const auto& row : rows) count += row.ndata;
    py::array_t<double> xy({count, py::ssize_t{2}});
    double* out = xy.mutable_data();
    py::gil_scoped_release release;
    Samples sample;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& g = rows[i].geometry;
        sample.extract(image, g, a[i], options);
        if (static_cast<int>(sample.points.size()) != rows[i].ndata)
            throw std::runtime_error("Image samples changed during isophote fitting");
        const double c = std::cos(g.pa), s = std::sin(g.pa), q = 1 - g.eps;
        for (const auto& p : sample.points) {
            const double r = a[i] * q / std::sqrt(q * q * p.c * p.c + p.s * p.s);
            *out++ = g.x + r * (c * p.c - s * p.s);
            *out++ = g.y + r * (s * p.c + c * p.s);
        }
    }
    return xy;
}

py::dict fit(Array pixels, Array x, Array y, Array radii, py::ssize_t seed, double pixel,
             double x0, double y0, double eps, double pa, bool fix_center, bool fix_eps, bool fix_pa,
             int minit, int maxit, double conver, double fflag, int nclip, double sclip) {
    for (auto* array : {&pixels, &x, &y, &radii})
        if (reinterpret_cast<std::uintptr_t>(array->data()) % alignof(double))
            *array = array->attr("copy")().cast<Array>();
    const Detector image{pixels.data(), Axis(x), Axis(y), pixel};
    if (pixels.ndim() != 2 || pixels.shape(0) != image.y.n || pixels.shape(1) != image.x.n)
        throw py::value_error("Image shape must match (y, x) centres");
    if (!(pixel > 0 && std::isfinite(pixel) && image.x.contains(x0) && image.y.contains(y0)
          && eps >= 0 && eps <= 0.95 && std::isfinite(pa)))
        throw py::value_error("Invalid pixel scale, centre, eps or pa");
    if (minit < 1 || maxit < minit || maxit > 100000 || nclip < 0 || !(conver > 0 && std::isfinite(conver)
        && fflag > 0 && fflag <= 1 && sclip > 0 && std::isfinite(sclip)))
        throw py::value_error("Invalid iteration, convergence, coverage or clipping controls");
    if (radii.ndim() != 1 || seed < 0 || seed >= radii.size())
        throw py::value_error("Expected a nonempty sma vector and a valid seed index");
    const auto* a = radii.data();
    for (py::ssize_t i = 0; i < radii.size(); ++i) {
        // Leave headroom for the outer gradient ring.
        if (!(a[i] > 0 && a[i] <= std::numeric_limits<double>::max() / 2
              && a[i] / pixel <= 1.e6 && (!i || a[i] > a[i - 1])))
            throw py::value_error("sma must increase strictly in (0, 1e6 pixels]");
    }
    const Geometry initial{x0, y0, eps, wrap(pa)};
    const Options options{fix_center, fix_eps, fix_pa, minit, maxit, nclip, conver, fflag, sclip};
    const auto n = radii.size();
    std::vector<Result> rows(n);
    {
        py::gil_scoped_release release;
        rows[seed] = fit_one(image, a[seed], initial, options, true);
        for (int direction : {1, -1}) {
            Geometry g = rows[seed].stop_code == 0 ? rows[seed].geometry : initial;
            for (auto i = seed + direction; i >= 0 && i < n; i += direction) {
                rows[i] = fit_one(image, a[i], g, options, false);
                if (rows[i].stop_code == 0) g = rows[i].geometry;
            }
        }
        for (py::ssize_t i = 0; i < n; ++i)
            if (rows[i].stop_code == 0 || rows[i].stop_code == 4) apertures(image, a[i], rows[i]);
    }
    py::dict columns;
    auto column = [&](const char* name, auto read) {
        py::array_t<decltype(read(rows.front()))> values(n);
        auto* out = values.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) out[i] = read(rows[i]);
        columns[name] = std::move(values);
    };
    column("x0", [](const Result& r) { return r.geometry.x; });
    column("y0", [](const Result& r) { return r.geometry.y; });
    column("eps", [](const Result& r) { return r.geometry.eps; });
    column("pa", [](const Result& r) { return wrap(r.geometry.pa); });
    column("intens", [](const Result& r) { return r.intens; });
    column("rms", [](const Result& r) { return r.rms; });
    column("grad", [](const Result& r) { return r.grad; });
    column("grad_error", [](const Result& r) { return r.grad_error; });
    column("grad_r_error", [](const Result& r) { return r.grad_r_error; });
    column("x0_err", [](const Result& r) { return r.x0_err; });
    column("y0_err", [](const Result& r) { return r.y0_err; });
    column("ellip_err", [](const Result& r) { return r.ellip_err; });
    column("pa_err", [](const Result& r) { return r.pa_err; });
    column("a3_err", [](const Result& r) { return r.a3_err; });
    column("b3_err", [](const Result& r) { return r.b3_err; });
    column("a4_err", [](const Result& r) { return r.a4_err; });
    column("b4_err", [](const Result& r) { return r.b4_err; });
    column("a3", [](const Result& r) { return r.a3; });
    column("b3", [](const Result& r) { return r.b3; });
    column("a4", [](const Result& r) { return r.a4; });
    column("b4", [](const Result& r) { return r.b4; });
    column("ndata", [](const Result& r) { return r.ndata; });
    column("nflag", [](const Result& r) { return r.nflag; });
    column("niter", [](const Result& r) { return r.niter; });
    column("stop_code", [](const Result& r) { return r.stop_code; });
    column("tflux_e", [](const Result& r) { return r.tflux_e; });
    column("tflux_c", [](const Result& r) { return r.tflux_c; });
    column("npix_e", [](const Result& r) { return r.npix_e; });
    column("npix_c", [](const Result& r) { return r.npix_c; });
    columns["_samples"] = sampled_coordinates(image, a, rows, options);
    return columns;
}
}  // namespace

void register_isophotes(pybind11::module_& module) {
    module.def("fit_isophotes", &fit, py::arg("pixels"), py::arg("x"), py::arg("y"), py::arg("sma"),
               py::arg("seed"), py::arg("pixel"), py::arg("x0"), py::arg("y0"), py::arg("eps"), py::arg("pa"),
               py::arg("fix_center"), py::arg("fix_eps"), py::arg("fix_pa"), py::arg("minit"), py::arg("maxit"),
               py::arg("conver"), py::arg("fflag"), py::arg("nclip"), py::arg("sclip"));
}
}  // namespace image
