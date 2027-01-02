// LOS distributions on stable CSR membership and cumulative elliptical apertures.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace measurements {
namespace {
namespace py = pybind11;
using Index = py::ssize_t;
using Indices = py::array_t<Index, 0>;
using Array = py::array_t<double, 0>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

// Leave extreme dynamic ranges to the exponent-scaled NumPy implementation.
// Within this interval the power-of-two factors cancel exactly from the means.
bool ordinary(double value) {
    const double x = std::abs(value);
    return x == 0 || (x >= 1.e-60 && x <= 1.e60);
}

py::object moments(Indices rows, Indices offsets, py::array weights, py::array speeds, double systemic) {
    check_vector(rows);
    check_vector(offsets);
    const Index n = weights.size(), bins = offsets.size() - 1;
    const Column f(weights, n, true), v(speeds, n, true);
    const auto index = rows.unchecked<1>(), ptr = offsets.unchecked<1>();
    if (bins < 0 || ptr(0) != 0 || ptr(bins) != rows.size() || !std::isfinite(systemic))
        throw py::value_error("Invalid CSR dimensions or systemic velocity");
    for (Index i = 0; i < bins; ++i)
        if (ptr(i + 1) < ptr(i)) throw py::value_error("Bin offsets must be monotone");

    Array weight(bins), velocity(bins), dispersion(bins);
    double* w = weight.mutable_data();
    double* mean = velocity.mutable_data();
    double* sigma = dispersion.mutable_data();
    int unsafe = 0;
    {
        py::gil_scoped_release release;
        for (Index j = 0; j < rows.size(); ++j)
            if (index(j) < 0 || index(j) >= n) throw std::invalid_argument("Particle row out of range");

        // Each output has a unique writer. Iterate in original particle order
        // inside a pixel, including in a threaded build.
        #pragma omp parallel for schedule(static) reduction(|:unsafe) if(bins >= 256 && rows.size() >= 100000)
        for (Index i = 0; i < bins; ++i) {
            const Index first = ptr(i), last = ptr(i + 1);
            double total = 0, numerator = 0, peak = 0, origin = 0;
            for (Index j = first; j < last; ++j) {
                const Index k = index(j);
                const double flux = f(k), speed = v(k) - systemic;
                if (!ordinary(speed) || !ordinary(flux) || flux < 0) unsafe = 1;
                total += flux;
                numerator += rounded_product(flux, speed);
                if (flux > peak || (flux == peak && speed < origin)) {
                    peak = flux;
                    origin = speed;
                }
            }
            w[i] = total;
            mean[i] = sigma[i] = missing;
            if (!(total > 0)) continue;
            // A small difference between absolute pixel means sets the
            // velocity gradient. Accumulate deviations from a measured speed.
            double delta = 0;
            bool close = true;
            for (Index j = first; j < last; ++j) {
                const Index k = index(j);
                const double flux = f(k), speed = v(k) - systemic;
                const double shift = speed - origin;
                delta += rounded_product(flux, shift);
                // Subtraction is exact for like-signed values within a
                // factor of two. Keep the direct sum for opposed streams.
                if (flux > 0 && std::abs(shift) > std::min(std::abs(speed), std::abs(origin)))
                    close = false;
            }
            delta /= total;
            mean[i] = close ? origin + delta : numerator / total;
            double m2 = 0;
            for (Index j = first; j < last; ++j) {
                const Index k = index(j);
                const double residual = ((v(k) - systemic) - origin) - delta;
                m2 += rounded_product(f(k), residual * residual);
            }
            sigma[i] = std::sqrt(m2 / total);
        }
    }
    if (unsafe) return py::none();
    return py::make_tuple(weight, velocity, dispersion);
}

// Merge centred weighted covariances. Keeping an origin for velocity before
// updating the mean makes the gradient insensitive to large systemic offsets.
struct Aperture {
    Index count = 0;
    double area = 0, rotation = 0, norm = 0, v2 = 0, s2 = 0;
    double flux = 0, x = 0, y = 0, origin = 0, v = 0;
    double xx = 0, xy = 0, yy = 0, xv = 0, yv = 0, vv = 0;

    void combine(double f, double u, double t, double reference, double offset = 0) {
        // An outer shell must never set the velocity scale of an inner one.
        if (flux == 0) {
            flux = f;
            x = u;
            y = t;
            origin = reference;
            v = offset;
            return;
        }
        const double df = f / (flux + f), scale = flux * df;
        const double dx = u - x, dy = t - y, dv = (reference - origin) + (offset - v);
        xx += scale * dx * dx;
        xy += scale * dx * dy;
        yy += scale * dy * dy;
        xv += scale * dx * dv;
        yv += scale * dy * dv;
        vv += scale * dv * dv;
        x += df * dx;
        y += df * dy;
        v += df * dv;
        flux += f;
    }

    void merge(const Aperture& a) {
        if (a.count == 0) return;
        count += a.count;
        area += a.area;
        rotation += a.rotation;
        norm += a.norm;
        v2 += a.v2;
        s2 += a.s2;
        combine(a.flux, a.x, a.y, a.origin, a.v);
        xx += a.xx;
        xy += a.xy;
        yy += a.yy;
        xv += a.xv;
        yv += a.yv;
        vv += a.vv;
    }

    static double angle(double x, double y, double factor) {
        double deg = factor * (180. / 3.14159265358979323846) * std::atan2(y, x);
        if (deg < 0) deg += 180;
        return deg == 180 ? 0 : deg;
    }

    void write(double* out) const {
        out[0] = area;
        out[1] = norm > 0 ? rotation / norm : missing;
        out[2] = s2 > 0 ? std::sqrt(v2 / s2) : missing;
        out[3] = out[4] = missing;
        out[5] = 0;
        const double trace = xx + yy, split = std::hypot(xx - yy, 2 * xy);
        // On a populated aperture a missing axis requests exact spatial
        // moments in Python. Also guard loss of precision from a large origin.
        constexpr double eps = std::numeric_limits<double>::epsilon();
        if (split > std::sqrt(eps) * trace && eps * flux * (x * x + y * y) < trace)
            out[3] = angle(xx - yy, 2 * xy, 0.5);
        if (count < 3 || !(vv > 0) || !(trace > 0)) return;
        const double a = xx / trace, b = xy / trace, d = yy / trace;
        const double determinant = a * d - b * b;
        // Do not solve normal equations on almost collinear pixels. Ask the
        // caller for its rank-revealing SVD on just the affected apertures.
        if (!(determinant > 1.e-8)) {
            out[5] = 1;
            return;
        }
        const double gx = (d * xv - b * yv) / (determinant * trace);
        const double gy = (a * yv - b * xv) / (determinant * trace);
        const double power = gx * xv + gy * yv;
        if (power > 1.e-24 * vv) out[4] = angle(gx, gy, 1.);
        if (power > 1.e-26 * vv && power < 1.e-20 * vv) out[5] = 1;
    }
};

py::object apertures(Array x, Array y, Array weight, Array velocity, Array sigma, Array area,
                     Array limits, double q, double c, double s) {
    for (const auto* a : {&x, &y, &limits}) check_vector(*a);
    const Index nx = x.size(), ny = y.size(), n = limits.size();
    for (const auto* a : {&weight, &velocity, &sigma, &area})
        if (a->ndim() != 2 || a->shape(0) != nx || a->shape(1) != ny || !readable(*a))
            throw py::value_error("Kinematic maps must match the (x, y) axes");
    if (n <= 0 || !(limits.flags() & py::array::c_style) || !(q > 0 && q <= 1)
        || !std::isfinite(c) || !std::isfinite(s))
        throw py::value_error("Invalid aperture geometry");
    const double* end = limits.data() + n;
    for (Index i = 0; i < n; ++i)
        if (!(limits.data()[i] >= 0 && std::isfinite(limits.data()[i])) || (i && limits.data()[i] < limits.data()[i - 1]))
            throw py::value_error("Aperture limits must be finite, nonnegative and sorted");

    const auto xs = x.unchecked<1>(), ys = y.unchecked<1>();
    const auto f = weight.unchecked<2>(), v = velocity.unchecked<2>(), d = sigma.unchecked<2>(), a = area.unchecked<2>();
    Array values({n, Index{6}});
    double* out = values.mutable_data();
    bool unsafe = false;
    {
        py::gil_scoped_release release;
        std::vector<Aperture> shells(n);
        for (Index i = 0; i < nx; ++i) {
            for (Index j = 0; j < ny; ++j) {
                const double flux = f(i, j);
                if (!(flux > 0)) continue;
                const double u = xs(i), t = ys(j);
                const double r = std::hypot(u * c + t * s, (t * c - u * s) / q);
                if (r > end[-1]) continue;
                const Index k = std::lower_bound(limits.data(), end, r) - limits.data();
                auto& bin = shells[k];
                const double speed = v(i, j), dispersion = d(i, j);
                if (!ordinary(speed) || !ordinary(dispersion) || !ordinary(flux) ||
                    !ordinary(u) || !ordinary(t) || !std::isfinite(a(i, j))) unsafe = true;
                const double fr = flux * std::hypot(u, t);
                ++bin.count;
                bin.area += a(i, j);
                bin.rotation += fr * std::abs(speed);
                bin.norm += fr * std::hypot(speed, dispersion);
                bin.v2 += flux * (speed * speed);
                bin.s2 += flux * (dispersion * dispersion);
                bin.combine(flux, u, t, speed);
            }
        }
        Aperture cumulative;
        for (Index i = 0; i < n; ++i) {
            cumulative.merge(shells[i]);
            cumulative.write(out + 6 * i);
        }
    }
    if (unsafe) return py::none();
    return values;
}
}  // namespace

void register_kinematics(py::module_& m) {
    m.def("projected_moments", &moments, py::arg("rows").noconvert(), py::arg("offsets").noconvert(),
          py::arg("weight"), py::arg("speed"), py::arg("systemic"));
    m.def("kinematic_apertures", &apertures, py::arg("x"), py::arg("y"), py::arg("weight"), py::arg("velocity"),
          py::arg("dispersion"), py::arg("area"), py::arg("limits"), py::arg("q"), py::arg("cos_pa"), py::arg("sin_pa"));
}
}  // namespace measurements
