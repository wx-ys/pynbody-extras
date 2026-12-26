// Fit elliptical isophotes with the harmonic corrections of Jedrzejewski (1987).
// See https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections
#include "image/isophotes.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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
    bool detector_phase = false;
    bool eccentric = false;
};

enum class Method { Auto, Classic, Simultaneous };

struct Options {
    bool fix_center, fix_eps, fix_pa;
    int minit, maxit, nclip;
    double conver, fflag, sclip;
    Method method;

    bool angle_fixed(double eps) const { return fix_pa || (fix_eps && eps < 1.e-8); }
    bool fixed(double eps) const { return fix_center && fix_eps && angle_fixed(eps); }
};

// No Python objects or cross-thread reductions are involved. Rethrow
// worker failures after the team joins. A job owns its output and uses
// the worker index only to locate private scratch space.
template<class Job>
void run_jobs(py::ssize_t count, int workers, const Job& job) {
#ifdef _OPENMP
    if (workers > 1 && count > 1) {
        std::exception_ptr failure;
        #pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
        for (py::ssize_t i = 0; i < count; ++i) {
            try {
                job(i, omp_get_thread_num());
            } catch (...) {
                #pragma omp critical(isophote_failure)
                {
                    if (!failure) failure = std::current_exception();
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
        return;
    }
#endif
    for (py::ssize_t i = 0; i < count; ++i) job(i, 0);
}

struct Point {
    double s, c, value;
};

// A sampling grid is independent of the centre. In polar coordinates it
// depends on flattening, in eccentric anomaly only on the radius. Reuse
// the trigonometric terms while correcting the centre or position angle.
struct Ray {
    double s, c, radius;
};

struct Grid {
    std::vector<Ray> rays;
    double radius = 0, flattening = 0, phase = 0;
    bool reused = false;

    void prepare(double a, Geometry g, double pixel) {
        const double shape = g.eccentric ? -1. : g.eps;
        const double offset = g.detector_phase ? g.pa : -1.;
        reused = a == radius && shape == flattening && phase == offset;
        if (reused) return;
        radius = a;
        flattening = shape;
        phase = offset;
        rays.clear();
        const double q = 1 - g.eps;
        // A uniform grid in groups of four has opposite and orthogonal
        // partners. Near circularity its phase stays tied to the detector.
        const bool uniform = g.detector_phase || g.eccentric;
        const int count = 4 * std::max(4, static_cast<int>(std::ceil((pi / 2) * (a / pixel))));
        rays.reserve(count);
        const double start = 0.5 * std::clamp(3 * pixel / a, 0.05, 0.1);
        for (double phi = start; uniform ? static_cast<int>(rays.size()) < count : phi < start + 2 * pi;) {
            if (uniform) phi = (rays.size() + 0.5) * (2 * pi / count) - (g.detector_phase ? g.pa : 0.);
            const double s = std::sin(phi), c = std::cos(phi);
            const double r = g.eccentric ? a : a * q / std::sqrt(q * q * c * c + s * s);
            rays.push_back({s, c, r});
            if (uniform) continue;
            const double next = phi + std::min(0.5, pixel / r);
            if (!(next > phi)) throw std::invalid_argument("Angular sampling cannot advance at this radius");
            phi = next;
        }
    }
};

// Keep the squares in range even for extreme surface brightness units.
template<class T, class Value>
double scaled_norm(const std::vector<T>& points, Value value, double divisor = 1.) {
    double scale = 0, sum = 0;
    for (const auto& p : points) {
        const double d = std::abs(value(p));
        if (!std::isfinite(d)) return missing;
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

double scatter(const std::vector<Point>& points, double mean, double divisor) {
    return scaled_norm(points, [mean](const Point& p) { return p.value - mean; }, divisor);
}

struct Samples {
    std::vector<Point> points;
    Grid grid;
    int total;
    double mean, rms;

    void statistics(bool need_rms = true) {
        mean = rms = missing;
        if (points.empty()) return;
        double sum = 0;
        const double base = points.front().value;
        for (const auto& p : points) sum += p.value - base;
        mean = base + sum / points.size();
        if (!need_rms || points.size() < 2) return;
        rms = scatter(points, mean, static_cast<double>(points.size() - 1));
    }

    void extract(const Detector& image, Geometry g, double a, const Options& options, bool need_rms = true) {
        points.clear();
        grid.prepare(a, g, image.pixel);
        total = static_cast<int>(grid.rays.size());
        points.reserve(total);
        const double cp = std::cos(g.pa), sp = std::sin(g.pa), q = 1 - g.eps;
        for (const auto& [s, c, r] : grid.rays) {
            const double v = g.eccentric ? q * s : s;
            const double value = image.interpolate(g.x + r * (cp * c - sp * v), g.y + r * (sp * c + cp * v));
            if (std::isfinite(value)) points.push_back({s, c, value});
        }
        statistics(need_rms || options.nclip);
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

// Reuse the triangular factor of X^T X for the fitted coefficient weights.
template<std::size_t N>
struct NormalSystem {
    double matrix[N][N + 1]{};

    std::array<double, N> inverse_column(std::size_t i) const {
        // The upper triangle holds D U, where X^T X = U^T D U.
        std::array<double, N> z{};
        z[i] = 1;
        for (std::size_t j = i; j < N; ++j) {
            const double scaled = z[j] / matrix[j][j];
            for (std::size_t k = j + 1; k < N; ++k) z[k] -= scaled * matrix[j][k];
        }
        for (std::size_t j = N; j-- > 0;) {
            for (std::size_t k = j + 1; k < N; ++k) z[j] -= z[k] * matrix[j][k];
            z[j] /= matrix[j][j];
        }
        return z;
    }
};

// A small least-squares system with bounded trigonometric columns. Centre
// intensities first so a bright constant background does not leak into shape.
template<std::size_t N, class Basis>
bool fit_model(Samples& sample, Basis basis, std::array<double, N>& coeff, NormalSystem<N>& system,
               bool subtract = true, bool reuse = false) {
    if (sample.points.size() <= N) return false;
    auto& matrix = system.matrix;
    // The factorization depends only on the retained angles. When just
    // the intensities change, rebuild and eliminate the right hand side.
    if (reuse) {
        for (auto& row : matrix) row[N] = 0;
        for (const auto& p : sample.points) {
            const auto b = basis(p);
            for (std::size_t i = 0; i < N; ++i) matrix[i][N] += b[i] * (p.value - sample.mean);
        }
    } else {
        system = {};
        for (const auto& p : sample.points) {
            const auto b = basis(p);
            for (std::size_t i = 0; i < N; ++i) {
                for (std::size_t j = i; j < N; ++j) matrix[i][j] += b[i] * b[j];
                matrix[i][N] += b[i] * (p.value - sample.mean);
            }
        }
    }
    // Symmetric elimination. Reject singular or poorly constrained arcs.
    for (std::size_t i = 0; i < N; ++i) {
        if (matrix[i][i] < 1.e-10 * sample.points.size()) return false;
        for (std::size_t j = i + 1; j < N; ++j) {
            const double ratio = matrix[i][j] / matrix[i][i];
            for (std::size_t k = reuse ? N : j; k <= N; ++k) matrix[j][k] -= ratio * matrix[i][k];
        }
    }
    for (std::size_t i = N; i-- > 0;) {
        double rhs = matrix[i][N];
        for (std::size_t j = i + 1; j < N; ++j) rhs -= matrix[i][j] * coeff[j];
        coeff[i] = rhs / matrix[i][i];
        if (!std::isfinite(coeff[i])) return false;
    }
    if (!subtract) return true;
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

// Photutils 3.2, isophote._mean_pixel_noise and harmonics._coefficient_covariance.
// With independent, equally noisy pixels, sample covariance is proportional
// to W W^T. Keep only the four bilinear entries per row of W. Both rings use
// the same pixel indices so differencing the means cancels their shared noise.
struct PixelNoise {
    // Even two fully sampled rings at the radius limit have fewer than
    // 56 million neighbours. Only the original detector offsets need ssize_t.
    using Slot = std::uint32_t;
    struct Stencil {
        std::array<Slot, 4> slot;
        std::array<double, 4> weight;
    };
    std::vector<py::ssize_t> pixels;
    std::vector<Slot> slots;
    int shift = 0;
    std::vector<Stencil> rows;
    std::vector<double> projected;
    std::vector<std::vector<double>> fitted;
    double trace = 0, remaining = 0;

    void reset() {
        pixels.clear();
        slots.clear();
        rows.clear();
        fitted.clear();
    }

    // Linear probing avoids allocating a node per pixel. Use the high
    // product bits so detector row strides also affect the initial bucket.
    Slot& lookup(py::ssize_t pixel) {
        const auto hash = static_cast<std::uint64_t>(pixel) * 0x9e3779b97f4a7c15ULL;
        auto i = static_cast<std::size_t>(hash >> shift);
        while (slots[i] && pixels[slots[i] - 1] != pixel)
            i = (i + 1) & (slots.size() - 1);
        return slots[i];
    }

    void reserve_slots(std::size_t n) {
        // At most four new pixels per retained sample. Keep the load below
        // two thirds even if all stencils are disjoint. Rehashing the inner
        // ring preserves first-visit order and the order of all noise sums.
        const auto limit = pixels.size() + 4 * n;
        if (slots.size() >= limit + limit / 2) return;
        shift = 60;
        std::size_t size = 16;
        while (size < limit + limit / 2) {
            size *= 2;
            --shift;
        }
        slots.assign(size, 0);
        pixels.reserve(limit);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            lookup(pixels[i]) = static_cast<Slot>(i + 1);
    }

    std::vector<double> mean_noise(const Detector& image, Geometry g, double a, const Samples& sample,
                                   double* coordinates = nullptr) {
        const auto n = sample.points.size();
        const double c = std::cos(g.pa), s = std::sin(g.pa), q = 1 - g.eps;
        reserve_slots(n);
        if (coordinates) rows.reserve(n);
        std::vector<double> totals(pixels.size());
        totals.reserve(pixels.size() + 3 * n);
        double sum_squares = 0;
        for (const auto& p : sample.points) {
            const double r = g.eccentric ? a : a * q / std::sqrt(q * q * p.c * p.c + p.s * p.s);
            const double v = g.eccentric ? q * p.s : p.s;
            const double x = g.x + r * (c * p.c - s * v), y = g.y + r * (s * p.c + c * v);
            if (!image.x.contains(x) || !image.y.contains(y))
                throw std::runtime_error("Invalid coordinates in isophote uncertainty projection");
            double dx, dy;
            const auto i = image.x.index(x, dx), j = image.y.index(y, dy);
            const auto base = j * image.x.n + i;
            Stencil row{{}, {(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy}};
            for (int k = 0; k < 4; ++k) {
                const auto pixel = base + k % 2 + (k / 2) * image.x.n;
                auto& slot = lookup(pixel);
                if (!slot) {
                    pixels.push_back(pixel);
                    slot = static_cast<Slot>(pixels.size());
                    totals.push_back(0);
                }
                row.slot[k] = slot - 1;
                totals[row.slot[k]] += row.weight[k];
                sum_squares += row.weight[k] * row.weight[k];
            }
            if (coordinates) {
                *coordinates++ = x;
                *coordinates++ = y;
                rows.push_back(row);
            }
        }
        if (coordinates) {
            projected.resize(totals.size());
            trace = remaining = sum_squares;
        }
        if (!n) return totals;
        const double scale = sum_squares - std::inner_product(totals.begin(), totals.end(), totals.begin(), 0.) / n;
        const double factor = scale > 1.e-10 * sum_squares ? sample.rms * (std::sqrt((n - 1) / scale) / n) : missing;
        for (double& v : totals) v *= factor;
        return totals;
    }

    // Squared norm of W^T v, the variance of the linear combination v
    // of the samples when each input pixel has unit variance.
    double variance(const std::vector<double>& v) {
        std::fill(projected.begin(), projected.end(), 0.);
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (int k = 0; k < 4; ++k) projected[rows[i].slot[k]] += rows[i].weight[k] * v[i];
        return std::inner_product(projected.begin(), projected.end(), projected.begin(), 0.);
    }

    template<std::size_t N, class Basis>
    std::array<double, N> errors(const Samples& residual, const NormalSystem<N>& system, Basis basis) {
        std::array<double, N> result;
        result.fill(missing);
        const auto n = rows.size();
        // Accumulate an orthonormal basis Q for all orders fitted so far.
        // The higher orders repeat the intercept. Reorthogonalize on short arcs.
        for (std::size_t j = fitted.empty() ? 0 : 1; j < N; ++j) {
            if (n <= fitted.size() + 1) return result;
            std::vector<double> v(n);
            for (std::size_t i = 0; i < n; ++i) v[i] = basis(residual.points[i])[j];
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& q : fitted) {
                    const double dot = std::inner_product(v.begin(), v.end(), q.begin(), 0.);
                    for (std::size_t i = 0; i < n; ++i) v[i] -= dot * q[i];
                }
            }
            const double norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.));
            if (!(norm > 0)) return result;
            for (double& value : v) value /= norm;
            remaining -= variance(v);
            fitted.push_back(std::move(v));
        }
        // Expected residual sum of squares per unit pixel variance is
        // tr(W W^T) - ||W^T Q||_F^2. It reduces to n-p for W = I.
        if (!(remaining > 1.e-10 * trace)) return result;
        const double sigma = scatter(residual.points, 0., remaining);
        std::vector<double> v(n);
        for (std::size_t j = 1; j < N; ++j) {
            const auto z = system.inverse_column(j);
            for (std::size_t i = 0; i < n; ++i) {
                const auto b = basis(residual.points[i]);
                v[i] = std::inner_product(z.begin(), z.end(), b.begin(), 0.);
            }
            result[j] = sigma * std::sqrt(variance(v));
        }
        return result;
    }
};

double wrap(double angle) {
    angle = std::fmod(angle, pi);
    if (angle < 0) angle += pi;
    return angle == pi ? 0 : angle;
}

// Linearize the fit at fixed semimajor axis and with the accepted samples
// held fixed. L maps sample perturbations to the free low harmonics. D maps
// geometry changes to intensity changes along the ellipse. Refitting keeps
// these harmonics zero, so the mean responds as (1^T/n - mean(D) (LD)^-1 L).
double refit_error(const Samples& residual, const NormalSystem<5>& low, Geometry geometry, const Options& opt,
                   PixelNoise& noise) {
    const auto n = residual.points.size();
    if (noise.fitted.size() != 5 || !(noise.remaining > 1.e-10 * noise.trace)) return missing;
    const bool round = geometry.eps < 1.e-8;
    // At a circle the major axis of a freely varying shape is undefined.
    if (round && !opt.fix_pa && !opt.fix_eps) return missing;
    std::array<int, 4> modes{};
    int count = 0;
    if (!opt.fix_center) {
        modes[count++] = 1;
        modes[count++] = 2;
    }
    if (!opt.fix_pa && !round) modes[count++] = 3;
    if (!opt.fix_eps && !(opt.fix_pa && geometry.eps == 0)) modes[count++] = 4;
    if (!count) return missing;

    // For eccentric anomaly E the derivatives of elliptical radius for
    // minor/major shifts, rotation and flattening are proportional to
    // sin E, cos E, sin 2E and -sin² E. Each column scale (including the
    // radial gradient) cancels, avoiding a division by small ellipticity.
    const double q = 1 - geometry.eps;
    std::array<double, 5> cross[4]{}, inverse[4]{};
    for (const auto& p : residual.points) {
        const auto x = low_orders(p);
        const double norm = geometry.eccentric ? 1. : std::sqrt(q * q * p.c * p.c + p.s * p.s);
        const double s = p.s / norm, c = geometry.eccentric ? p.c : q * p.c / norm;
        const double d[] = {0., s, c, 2 * s * c, -2 * s * s};
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < 5; ++j) cross[i][j] += d[modes[i]] * x[j];
    }

    // Solve (LD)^T z = mean(D)^T by pivoted elimination. A masked arc
    // generally couples all free modes and the system need not be symmetric.
    std::array<double, 5> matrix[4]{};
    for (int i = 0; i < count; ++i) inverse[i] = low.inverse_column(modes[i]);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j)
            matrix[i][j] = std::inner_product(cross[i].begin(), cross[i].end(), inverse[j].begin(), 0.);
        matrix[i][count] = cross[i][0] / n;
    }
    for (int i = 0; i < count; ++i) {
        int pivot = i;
        for (int j = i + 1; j < count; ++j)
            if (std::abs(matrix[j][i]) > std::abs(matrix[pivot][i])) pivot = j;
        std::swap(matrix[i], matrix[pivot]);
        if (!(std::abs(matrix[i][i]) > 1.e-10)) return missing;
        for (int j = i + 1; j < count; ++j) {
            const double ratio = matrix[j][i] / matrix[i][i];
            for (int k = i + 1; k <= count; ++k) matrix[j][k] -= ratio * matrix[i][k];
        }
    }
    std::array<double, 5> weights{1. / n};
    for (int i = count - 1; i >= 0; --i) {
        double& z = matrix[i][count];
        for (int j = i + 1; j < count; ++j) z -= matrix[i][j] * matrix[j][count];
        z /= matrix[i][i];
        for (int j = 0; j < 5; ++j) weights[j] -= z * inverse[i][j];
    }
    std::vector<double> response(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = low_orders(residual.points[i]);
        response[i] = std::inner_product(x.begin(), x.end(), weights.begin(), 0.);
    }
    const double error = scatter(residual.points, 0., noise.remaining) * std::sqrt(noise.variance(response));
    return std::isfinite(error) ? error : missing;
}

struct Result {
    Geometry geometry;
    double tflux_e = missing, tflux_c = missing;
    py::ssize_t npix_e = 0, npix_c = 0;
    double intens = missing, int_err = missing, rms = missing, grad = missing, grad_error = missing;
    double gradient_step = 0, int_err_fit = missing;
    bool measure_harmonics = false;
    double grad_r_error = missing, x0_err = missing, y0_err = missing, ellip_err = missing, pa_err = missing;
    double a3 = missing, b3 = missing, a4 = missing, b4 = missing;
    double a3_err = missing, b3_err = missing, a4_err = missing, b4_err = missing;
    int ndata = 0, nflag = 0, niter = 0, stop_code = 3;

    // Empirical projection of the low harmonic errors (Busko 1996,
    // ASPC 101, 139), as in photutils.isophote.Isophote._compute_errors.
    void geometry_errors(const std::array<double, 5>& error, double a, const Options& opt) {
        const double slope = std::abs(grad), q = 1 - geometry.eps;
        if (!opt.fix_center) {
            const double major = error[2] / slope, minor = q * error[1] / slope;
            const double c = std::cos(geometry.pa), s = std::sin(geometry.pa);
            x0_err = std::hypot(major * c, minor * s);
            y0_err = std::hypot(major * s, minor * c);
        }
        if (!opt.fix_eps && !(opt.fix_pa && geometry.eps == 0))
            ellip_err = 2 * q * (error[4] / slope) / a;
        if (!opt.fix_pa && geometry.eps >= 1.e-8)
            pa_err = 2 * q * (error[3] / slope) / a / (geometry.eps * (1 + q));
    }

    void deviations(Samples& residual, double a, const Options& opt, PixelNoise& noise) {
        const double norm = a * std::abs(grad);
        if (!(norm > 0 && std::isfinite(norm))) return;
        NormalSystem<5> low;
        std::array<double, 5> coeff;
        if (!fit_model(residual, low_orders, coeff, low)) return;
        if (stop_code == 0 || stop_code == 4) {
            const auto error = noise.errors(residual, low, low_orders);
            if (stop_code == 0) {
                geometry_errors(error, a, opt);
                if (!(opt.fix_pa && geometry.eps == 0 && opt.fix_center))
                    int_err_fit = refit_error(residual, low, geometry, opt, noise);
            }
        }
        // Propagate the gradient error even near zero amplitude.
        const bool estimate = (stop_code == 0 || stop_code == 4) && std::isfinite(grad_r_error);
        NormalSystem<3> third, fourth;
        std::array<double, 3> h;
        const auto order3 = [](const Point& p) {
            return std::array<double, 3>{1, p.s * (3 - 4 * p.s * p.s), p.c * (4 * p.c * p.c - 3)};
        };
        if (!fit_model(residual, order3, h, third)) return;
        a3 = h[1] / norm;
        b3 = h[2] / norm;
        if (estimate) {
            const auto error = noise.errors(residual, third, order3);
            a3_err = std::hypot(error[1] / norm, a3 * grad_r_error);
            b3_err = std::hypot(error[2] / norm, b3 * grad_r_error);
        }
        const auto order4 = [](const Point& p) {
            const double s2 = 2 * p.s * p.c, c2 = p.c * p.c - p.s * p.s;
            return std::array<double, 3>{1, 2 * s2 * c2, c2 * c2 - s2 * s2};
        };
        if (!fit_model(residual, order4, h, fourth)) return;
        a4 = h[1] / norm;
        b4 = h[2] / norm;
        if (estimate) {
            const auto error = noise.errors(residual, fourth, order4);
            a4_err = std::hypot(error[1] / norm, a4 * grad_r_error);
            b4_err = std::hypot(error[2] / norm, b4 * grad_r_error);
        }
    }
};

void gradient(const Detector& image, double a, const Options& options, const Samples& sample,
              Samples& outer, Result& row, double previous, bool test) {
    // The caller already sampled the first comparison ellipse.
    for (const double fraction : {0.1, 0.2}) {
        if (fraction == 0.2) outer.extract(image, row.geometry, a * 1.2, options, test);
        if (!outer.covered(options.fflag) || outer.points.size() < 2) continue;
        const double delta = fraction * a;
        row.grad = (outer.mean - row.intens) / delta;
        row.gradient_step = fraction;
        // Before the minimum iteration only a sharp loss of slope needs
        // scatter. The final replay computes all published uncertainties.
        const bool weak = row.grad < 0 && previous < 0 && row.grad >= previous / 3;
        if (test || weak) {
            if (!test && !options.nclip) {
                row.rms = scatter(sample.points, row.intens, row.ndata - 1);
                outer.rms = scatter(outer.points, outer.mean, static_cast<double>(outer.points.size() - 1));
            }
            row.grad_error = std::hypot(row.rms / std::sqrt(row.ndata),
                                        outer.rms / std::sqrt(outer.points.size())) / delta;
        }
        // As in Photutils 3.2, a sudden flattening may reflect pixel noise.
        // Retry if the slope lost two thirds of its magnitude and its
        // relative error is at least 20%. Never synthesize a missing slope.
        if (row.grad < 0 && (!weak || row.grad_error < -0.2 * row.grad))
            break;
    }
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
        const double turn = (2 * q * d / a) / (g.eps * (1 + q));
        g.pa += damping * turn;
    } else {
        g.eps += damping * std::clamp(2 * q * d / a, -0.35, 0.35);
        if (g.eps < 0 && !fix_pa) {
            g.eps = -g.eps;
            g.pa += pi / 2;
        }
        g.eps = std::max(0., g.eps);
    }
}

// Resolve shape in the current major-axis frame rather than dividing the
// angle correction by eps. The components are eps*cos(2*delta_pa) and
// eps*sin(2*delta_pa). The latter increment is 2*eps times the linear PA
// correction, which stays finite all the way to an exact circle.
void correct_round(Geometry& g, const std::array<double, 5>& h, double slope, double a, double damping) {
    const double q = 1 - g.eps;
    const double radial = -2 * q * (h[4] / slope) / a;
    const double tangential = -4 * q / (1 + q) * (h[3] / slope) / a;
    const double step = std::hypot(radial, tangential);
    if (step == 0) return;
    const double scale = damping * std::min(1., 0.35 / step);
    const double u = g.eps + scale * radial, v = scale * tangential;
    g.eps = std::hypot(u, v);
    if (g.eps > 0) g.pa += 0.5 * std::atan2(v, u);
}

struct Buffers {
    Samples sample, outer;
    PixelNoise noise;
};

Result fit_one(const Detector& image, double a, Geometry g, const Options& opt, bool seed,
               Buffers& work, bool parallel_samples) {
    auto& sample = work.sample;
    auto& outer = work.outer;
    Result best{g};
    double minimum = std::numeric_limits<double>::infinity();
    int last_term = 0;
    double last_amplitude = 0;
    const int minit = std::min(opt.maxit, seed ? 2 * opt.minit : opt.minit);
    const bool angle_fixed = opt.angle_fixed(g.eps);
    const bool fixed = opt.fixed(g.eps);
    const bool paired = parallel_samples && a >= 32 * image.pixel;
    g.detector_phase = false;
    int round_steps = 0;
    double previous_gradient = missing;
    NormalSystem<5> low;
    bool full_grid = false;
    for (int iteration = 1; iteration <= opt.maxit; ++iteration) {
        // A transient crossing of eps=0 during a shape correction need
        // not indicate a round source. Wait for three successive poorly
        // resolved shapes, except at the angular singularity itself.
        const bool round = g.eps < 0.01 || (g.eps < 0.05 && a * g.eps <= 0.5 * image.pixel);
        round_steps = round ? round_steps + 1 : 0;
        if (!angle_fixed && (round_steps >= 3 || g.eps < 1.e-8))
            g.detector_phase = true;
        if (g.eps >= 0.05) g.detector_phase = false;
        const bool test = !fixed && iteration >= minit;
        Result row{g};
        row.niter = fixed ? 0 : iteration;
        std::array<double, 5> h;
        // Both sets of positions depend on the same trial geometry.
        // Save the mean before fitting replaces values with residuals.
        bool solved = false;
        run_jobs(2, paired ? 2 : 1, [&](py::ssize_t side, int) {
            if (side) {
                if (paired || solved) outer.extract(image, g, a * 1.1, opt, test);
                return;
            }
            sample.extract(image, g, a, opt, test);
            row.ndata = static_cast<int>(sample.points.size());
            row.nflag = sample.total - row.ndata;
            row.intens = sample.mean;
            row.rms = sample.rms;
            if (!sample.covered(opt.fflag)) {
                row.stop_code = 1;
                return;
            }
            const bool reuse = full_grid && sample.grid.reused && !row.nflag;
            solved = fit_model(sample, low_orders, h, low, test, reuse);
            full_grid = !row.nflag;
        });
        if (!solved) return row;
        gradient(image, a, opt, sample, outer, row, previous_gradient, test);
        previous_gradient = row.grad;
        if (fixed) {
            row.stop_code = 4;
            row.measure_harmonics = true;
            return row;
        }
        if (!(row.grad < 0 && std::isfinite(row.grad))) {
            row.stop_code = 5;
            return row;
        }
        if (opt.fix_center) h[1] = h[2] = 0;
        if (angle_fixed) h[3] = 0;
        // At eps=0 a negative correction requires a 90 degree rotation.
        // When PA is fixed, project that infeasible direction out so the
        // centre can still converge. Positive corrections remain possible.
        if (opt.fix_eps || (opt.fix_pa && g.eps == 0 && h[4] < 0)) h[4] = 0;
        int term = 1;
        for (int k = 2; k <= 4; ++k)
            if (std::abs(h[k]) > std::abs(h[term])) term = k;
        const double amplitude = std::abs(h[term]);
        if (test && amplitude <= opt.conver * std::sqrt(2.) * scatter(sample.points, 0., row.ndata)) {
            row.stop_code = row.grad_error <= -0.5 * row.grad ? 0 : 5;
            row.measure_harmonics = true;
            return row;
        }
        if (amplitude < minimum) {
            minimum = amplitude;
            best = row;
            best.stop_code = 2;
        }
        if (iteration == opt.maxit) break;
        const bool reverse = term == last_term && (h[term] < 0) != (last_amplitude < 0);
        // For a slow fit, couple the free corrections without starting a
        // new iteration budget. All components use the same linearization.
        const bool together = opt.method == Method::Simultaneous ||
            (opt.method == Method::Auto && iteration >= std::max(minit, opt.maxit / 2));
        if (together) {
            const double damping = reverse ? 0.45 : 0.8;
            if (!opt.fix_center) {
                correct(g, 1, h[1], row.grad, a, opt.fix_pa, damping);
                correct(g, 2, h[2], row.grad, a, opt.fix_pa, damping);
            }
            if (!opt.fix_eps && !angle_fixed)
                correct_round(g, h, row.grad, a, damping);
            else if (!opt.fix_eps)
                correct(g, 4, h[4], row.grad, a, true, damping);
            else if (!angle_fixed)
                correct(g, 3, h[3], row.grad, a, false, damping);
        } else if (term >= 3 && !opt.fix_eps && g.detector_phase)
            correct_round(g, h, row.grad, a, reverse ? 0.5 : 1.);
        else
            correct(g, term, h[term], row.grad, a, opt.fix_pa, reverse ? 0.5 : 1.);
        // Sample from the reported major-axis direction after every
        // turn, including 90-degree flips. This also fixes the sign of
        // the odd harmonics relative to the returned position angle.
        g.pa = wrap(g.pa);
        last_term = term;
        last_amplitude = h[term];
        if (!image.x.contains(g.x) || !image.y.contains(g.y) || !(g.eps <= 0.95) || !std::isfinite(g.pa)) {
            row.stop_code = 5;
            return row;
        }
    }
    best.niter = opt.maxit;
    best.measure_harmonics = true;
    return best;
}

// A convex aperture covers one interval on a regular scanline. Use the
// analytic intersections as guesses, then check the actual pixel centres
// with the original radius test, including the neighbours at a tangency.
struct Span {
    const double* begin;
    const double* end;

    template<class Inside>
    Span intersect(double centre, double half, double scale, Inside inside) const {
        if (begin == end) return *this;
        const auto locate = [&](double x) {
            const double pos = std::clamp((x - *begin) * scale, 0., static_cast<double>(end - begin));
            return begin + static_cast<py::ssize_t>(pos);
        };
        auto first = locate(centre - half), last = locate(centre + half);
        if (last < end) ++last;
        while (first > begin && inside(first[-1])) --first;
        while (last < end && inside(*last)) ++last;
        while (first < last && !inside(*first)) ++first;
        while (last > first && !inside(last[-1])) --last;
        return {first, last};
    }
};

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
    if (left == right || bottom == top) return;
    // The normalized detector coordinates are the same across scanlines.
    // Keep the original division and reduction order at aperture boundaries.
    std::vector<double> offsets(right - left);
    for (auto i = left; i < right; ++i) offsets[i - left] = (x.coord[i] - g.x) / a;
    const Span line{offsets.data(), offsets.data() + offsets.size()};
    // Complete the square in dx. The projected vertical radius is sqrt(h).
    const double h = s * s + q * q * c * c;
    const double slope = s * c * (1 - q * q) / h;
    const double scale = x.inverse * a;
    double ellipse = 0, circle = 0;
    for (auto j = bottom; j < top; ++j) {
        const double dy = (y.coord[j] - g.y) / a;
        const auto in_circle = [&](double dx) { return dx * dx + dy * dy <= circle_limit; };
        const auto in_ellipse = [&](double dx) {
            const double u = c * dx + s * dy, v = (c * dy - s * dx) / q;
            return u * u + v * v <= ellipse_limit;
        };
        const auto* scan = image.data + j * x.n + left;
        // Irregular centres can be arbitrarily close together near a
        // tangent. Direct membership is also cheaper on very short rows.
        if (!(scale > 0 && scale <= 1.e6) || offsets.size() < 32) {
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                if (!std::isfinite(scan[i]) || !in_circle(offsets[i])) continue;
                ++row.npix_c;
                circle += scan[i];
                if (q == 1 || in_ellipse(offsets[i])) {
                    ++row.npix_e;
                    ellipse += scan[i];
                }
            }
            continue;
        }
        const auto disk = line.intersect(0., std::sqrt(std::max(0., circle_limit - dy * dy)), scale, in_circle);
        const double half = q / h * std::sqrt(std::max(0., h * ellipse_limit - dy * dy));
        const auto oval = q == 1 ? disk : disk.intersect(slope * dy, half, scale, in_ellipse);
        const auto* p = scan + (disk.begin - line.begin);
        const auto add = [&](const double* until, bool both) {
            auto count = until - p;
            for (; p < until; ++p) {
                if (!std::isfinite(*p)) {
                    --count;
                    continue;
                }
                circle += *p;
                if (both) ellipse += *p;
            }
            row.npix_c += count;
            if (both) row.npix_e += count;
        };
        add(scan + (oval.begin - line.begin), false);
        add(scan + (oval.end - line.begin), true);
        add(scan + (disk.end - line.begin), false);
    }
    if (row.npix_e) row.tflux_e = ellipse;
    if (row.npix_c) row.tflux_c = circle;
}

int worker_limit(int requested, const double* a, py::ssize_t n, double pixel, bool fixed) {
#ifdef _OPENMP
    if (requested == 1 || omp_in_parallel()) return 1;
    // Use the sum of radii in pixels as a proxy for total sample count.
    // Short profiles rarely amortize a team launch. Dense profiles have
    // enough independent aperture and noise work for a larger team.
    const double length = std::accumulate(a, a + n, 0.) / pixel;
    if (!requested && length < 256) return 1;
    // Two workers suffice for the iterative part. Extra workers pay off
    // for large aperture workloads or independent fixed-geometry rings.
    const int automatic = (length >= 4096 ? 4 : 2) * (fixed ? 2 : 1);
    const int limit = std::min(requested ? requested : automatic, omp_get_max_threads());
    // Sparse noise projections need space proportional to circumference.
    // Bound concurrent allocations for exceptionally large detector radii.
    const int memory = static_cast<int>(32768 / std::max(1., a[n - 1] / pixel));
    const int jobs = static_cast<int>(std::clamp<py::ssize_t>(n, 2, 32));
    return std::max(1, std::min({limit, memory, jobs}));
#else
    return 1;
#endif
}

// Replay only the final geometries, preserving the actual angular phase,
// clipping and exclusions. The profile does not retain the source detector.
py::array_t<double> finish_measurements(const Detector& image, const double* a,
                                        std::vector<Result>& rows, const Options& options,
                                        std::vector<Buffers>& buffers) {
    const auto n = static_cast<py::ssize_t>(rows.size());
    std::vector<py::ssize_t> offset(n + 1);
    for (py::ssize_t i = 0; i < n; ++i) offset[i + 1] = offset[i] + rows[i].ndata;
    py::array_t<double> xy({offset.back(), py::ssize_t{2}});
    double* out = xy.mutable_data();
    py::gil_scoped_release release;
    const auto identity = [](double v) { return v; };
    // Largest apertures first. Each job writes its own output slice.
    run_jobs(n, static_cast<int>(buffers.size()), [&](py::ssize_t index, int worker) {
        const auto i = n - 1 - index;
        auto& [sample, outer, noise] = buffers[worker];
        auto& row = rows[i];
        if (row.stop_code == 0 || row.stop_code == 4) apertures(image, a[i], row);
        sample.extract(image, row.geometry, a[i], options);
        if (static_cast<int>(sample.points.size()) != row.ndata)
            throw std::runtime_error("Image samples changed during isophote fitting");
        row.rms = sample.rms;
        if (!row.ndata) return;
        noise.reset();
        const auto inner = noise.mean_noise(image, row.geometry, a[i], sample, out + 2 * offset[i]);
        row.int_err = scaled_norm(inner, identity);
        if (row.stop_code == 4 || (row.stop_code == 0 && options.fix_center &&
                                   options.fix_pa && row.geometry.eps == 0))
            row.int_err_fit = row.int_err;
        if (row.gradient_step > 0) {
            const double radius = a[i] * (1 + row.gradient_step);
            outer.extract(image, row.geometry, radius, options);
            auto difference = noise.mean_noise(image, row.geometry, radius, outer);
            for (std::size_t k = 0; k < inner.size(); ++k) difference[k] -= inner[k];
            row.grad_error = scaled_norm(difference, identity) / (a[i] * row.gradient_step);
            if (row.grad != 0 && std::isfinite(row.grad) && std::isfinite(row.grad_error))
                row.grad_r_error = row.grad_error / std::abs(row.grad);
        }
        if (row.measure_harmonics) row.deviations(sample, a[i], options, noise);
    });
    return xy;
}

py::dict fit(Array pixels, Array x, Array y, Array radii, py::ssize_t seed, double pixel,
             double x0, double y0, double eps, double pa, bool fix_center, bool fix_eps, bool fix_pa,
             int minit, int maxit, double conver, double fflag, int nclip, double sclip,
             const std::string& method, const std::string& sampling, int threads) {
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
    if (method != "auto" && method != "classic" && method != "simultaneous")
        throw py::value_error("method must be auto, classic or simultaneous");
    if (sampling != "polar" && sampling != "eccentric")
        throw py::value_error("sampling must be polar or eccentric");
    if (threads < 0) throw py::value_error("threads must be nonnegative");
    const auto update = method == "auto" ? Method::Auto :
        (method == "classic" ? Method::Classic : Method::Simultaneous);
    const Geometry initial{x0, y0, eps, wrap(pa), false, sampling == "eccentric"};
    const Options options{fix_center, fix_eps, fix_pa, minit, maxit, nclip, conver, fflag, sclip, update};
    const auto n = radii.size();
    const int workers = worker_limit(threads, a, n, pixel, options.fixed(eps));
    std::vector<Buffers> buffers(workers);
    std::vector<Result> rows(n);
    {
        py::gil_scoped_release release;
        if (options.fixed(eps)) {
            run_jobs(n, workers, [&](py::ssize_t index, int worker) {
                const auto i = n - 1 - index;
                rows[i] = fit_one(image, a[i], initial, options, i == seed, buffers[worker], false);
            });
        } else {
            rows[seed] = fit_one(image, a[seed], initial, options, true, buffers[0], workers > 1);
            // Circumference estimates sampling work. Split balanced sweeps.
            // For uneven sweeps, pair the two samples within each iteration
            // instead. Never nest teams or reorder dependent neighbours.
            const double inside = std::accumulate(a, a + seed, 0.);
            const double outside = std::accumulate(a + seed + 1, a + n, 0.);
            const bool split = workers > 1 && std::min(inside, outside) > 0.5 * std::max(inside, outside);
            run_jobs(2, split ? 2 : 1, [&](py::ssize_t side, int worker) {
                const int direction = side ? -1 : 1;
                Geometry g = rows[seed].stop_code == 0 ? rows[seed].geometry : initial;
                for (auto i = seed + direction; i >= 0 && i < n; i += direction) {
                    rows[i] = fit_one(image, a[i], g, options, false, buffers[worker], workers > 1 && !split);
                    if (rows[i].stop_code == 0) g = rows[i].geometry;
                }
            });
        }
    }
    py::dict columns;
    columns["_samples"] = finish_measurements(image, a, rows, options, buffers);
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
    column("int_err", [](const Result& r) { return r.int_err; });
    column("int_err_fit", [](const Result& r) { return r.int_err_fit; });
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
    return columns;
}
}  // namespace

void register_isophotes(pybind11::module_& module) {
    module.def("fit_isophotes", &fit, py::arg("pixels"), py::arg("x"), py::arg("y"), py::arg("sma"),
               py::arg("seed"), py::arg("pixel"), py::arg("x0"), py::arg("y0"), py::arg("eps"), py::arg("pa"),
               py::arg("fix_center"), py::arg("fix_eps"), py::arg("fix_pa"), py::arg("minit"), py::arg("maxit"),
               py::arg("conver"), py::arg("fflag"), py::arg("nclip"), py::arg("sclip"),
               py::arg("method") = "auto", py::arg("sampling") = "polar", py::arg("threads") = 0);
}
}  // namespace image
