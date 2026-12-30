// Batch evaluation of spherical expansion and cylindrical spline fields.
// The caller owns normalization, the physical coordinate system and all fits.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace measurements {
namespace {
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::ssize_t;
using Complex = std::complex<double>;

void align(Array& a) {
    if (!a.attr("flags").attr("aligned").cast<bool>())
        a = a.attr("copy")().cast<Array>();
}

template <class F>
py::tuple evaluate(Array points, const F& field) {
    if (points.ndim() != 2 || points.shape(1) != 3)
        throw py::value_error("Expected Cartesian targets (N, 3)");
    align(points);
    const Index n = points.shape(0);
    Array potential(n), force({n, Index(3)});
    const double* xyz = points.data();
    double* phi = potential.mutable_data();
    double* acc = force.mutable_data();
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) reduction(|:invalid) if(n >= 2048)
        for (Index i = 0; i < n; ++i) {
            const double* q = xyz + 3*i;
            if (!std::isfinite(q[0]) || !std::isfinite(q[1]) || !std::isfinite(q[2]) ||
                !field(q, phi[i], acc + 3*i))
                invalid = 1;
        }
    }
    if (invalid) throw py::value_error("Non-finite position or outside the potential domain");
    return py::make_tuple(potential, force);
}

constexpr int max_degree = 16;
constexpr int max_order = 64;
constexpr int max_harmonic = 128;

template <bool Core>
struct Spherical {
    const double* coefficients;
    int nmax, lmax;
    double scale, gravity;

    bool operator()(const double* p, double& phi, double* acc) const {
        const double radius = std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
        const double t = 1.0 / (Core ? std::hypot(1.0, radius / scale) : 1.0 + radius / scale);
        const double xi = 1.0 - (Core ? 2*t*t : 2*t);
        const double derivative = Core ? 4*t*t : 2*t;
        const double factor = t*t / scale;
        const Complex xy(p[0]*factor, p[1]*factor);
        const double z = p[2]*factor, r2 = std::norm(xy) + z*z;
        // Two extra zero slots cover the absent m=l and m=l+1 terms
        // when forming derivatives from harmonics of degree l-1.
        using Row = std::array<Complex, max_degree+2>;
        Row rows[3]{};
        double radial = 0, gradient[3]{}, value = 0;
        for (int l = 0; l <= lmax; ++l) {
            Row& q = rows[l % 3];
            const Row& prev = rows[(l+2) % 3];
            const Row& older = rows[(l+1) % 3];
            q[l] = l ? -(2.0*l-1)*xy*prev[l-1] : Complex(1, 0);
            for (int m = 0; m < l; ++m)
                q[m] = ((2*l-1)*z*prev[m] - (l+m-1)*r2*older[m]) / double(l-m);

            // Evaluate the entire ultraspherical sequence and its derivative
            // in linear time, sharing it across the real angular modes.
            double c[max_order+1], dc[max_order+1];
            const double alpha = Core ? l + 1.0 : 2*l + 1.5;
            c[0] = 1; dc[0] = 0;
            c[1] = 2*alpha*xi; dc[1] = 2*alpha;
            for (int n = 2; n <= nmax; ++n) {
                const double a = 2*(n+alpha-1)/n, b = (n+2*alpha-2)/n;
                c[n] = a*xi*c[n-1] - b*c[n-2];
                dc[n] = a*(c[n-1]+xi*dc[n-1]) - b*dc[n-2];
            }
            int index = l*l;
            for (int m = 0; m <= l; ++m) {
                const Complex up = prev[m+1];
                const Complex down = m ? -double((l+m)*(l+m-1))*prev[m-1] : std::conj(up);
                const Complex dx = 0.5*(up+down);
                const Complex dy = Complex(0, -0.5)*(up-down);
                const Complex dz = double(l+m)*prev[m];
                for (int part = 0; part <= int(m != 0); ++part, ++index) {
                    const double* a = coefficients + index*(nmax+1);
                    double s = 0, ds = 0;
                    for (int n = 0; n <= nmax; ++n) {
                        s += a[n]*c[n];
                        ds += a[n]*dc[n];
                    }
                    const double mode = part ? q[m].imag() : q[m].real();
                    value += mode*s;
                    radial += mode*(derivative*ds - (2*l+1)*s);
                    gradient[0] += s*(part ? dx.imag() : dx.real());
                    gradient[1] += s*(part ? dy.imag() : dy.real());
                    gradient[2] += s*(part ? dz.imag() : dz.real());
                }
            }
        }
        phi = -gravity / scale * t * value;
        for (int j = 0; j < 3; ++j) {
            const double direction = Core ? p[j]*t/scale : (radius ? p[j] / radius : 0.0);
            acc[j] = gravity / (scale*scale) * t*t * (t*gradient[j] + direction*radial);
        }
        return true;
    }
};

template <bool Core>
py::tuple scf_evaluate(Array points, Array weights, double scale, double gravity) {
    if (weights.ndim() != 2 || weights.shape(0) < 1 || weights.shape(0) > (max_degree+1)*(max_degree+1)
        || weights.shape(1) < 1 || weights.shape(1) > max_order+1 || !std::isfinite(scale) || scale <= 0
        || !std::isfinite(gravity) || gravity <= 0)
        throw py::value_error("Invalid spherical expansion dimensions or units");
    const int size = int(std::sqrt(double(weights.shape(0))));
    if (size * size != weights.shape(0)) throw py::value_error("Incomplete spherical degree");
    align(weights);
    return evaluate(points, Spherical<Core>{weights.data(), int(weights.shape(1))-1, size-1, scale, gravity});
}

struct Cylindrical {
    const double* radii;
    const double* heights;
    const double* coefficients;
    Index nr, nz, modes;

    bool operator()(const double* p, double& phi, double* acc) const {
        const double r = std::hypot(p[0], p[1]);
        if (r > radii[nr-1] || p[2] < heights[0] || p[2] > heights[nz-1]) return false;
        const Index ir = std::upper_bound(radii+1, radii+nr-1, r) - radii - 1;
        const Index iz = std::upper_bound(heights+1, heights+nz-1, p[2]) - heights - 1;
        const double x = r - radii[ir], y = p[2] - heights[iz];
        const double* cell = coefficients + (iz*(nr-1) + ir)*16*modes;
        const double cs = r ? p[0]/r : 1, sn = r ? p[1]/r : 0;
        double co = 1, si = 0, dr = 0, dz = 0, torque = 0, axial_y = 0;
        phi = 0;
        for (Index k = 0; k < modes; ++k) {
            // Simultaneous Horner evaluation in R and z, differentiating
            // the same 4 x 4 coefficient block used for the potential.
            double value = 0, slope = 0, vertical = 0;
            for (int j = 0; j < 4; ++j) {
                const double* c = cell + 4*j*modes + k;
                const double a = c[0]*x + c[modes];
                const double b = a*x + c[2*modes];
                vertical = vertical*y + value;
                value = value*y + b*x + c[3*modes];
                slope = slope*y + (3*c[0]*x + 2*c[modes])*x + c[2*modes];
            }
            if (k % 2) {
                const double next = co*cs - si*sn;
                si = si*cs + co*sn;
                co = next;
            }
            const double weight = k && !(k % 2) ? si : co;
            phi += value*weight;
            dr += slope*weight;
            dz += vertical*weight;
            torque += ((k+1)/2)*value*(k % 2 ? si : -co);
            if (k == 2) axial_y = -slope;
        }
        const double tangential = r ? torque/r : 0;
        acc[0] = -dr*cs - tangential*sn;
        acc[1] = r ? -dr*sn + tangential*cs : axial_y;
        acc[2] = -dz;
        return true;
    }
};

void check_axis(Array& axis) {
    if (axis.ndim() != 1 || axis.size() < 4) throw py::value_error("Expected at least four spline knots");
    align(axis);
    const double* v = axis.data();
    for (Index i = 0; i < axis.size(); ++i)
        if (!std::isfinite(v[i]) || (i && v[i] <= v[i-1]))
            throw py::value_error("Spline knots must increase strictly");
}

py::tuple cylindrical_evaluate(Array points, Array radii, Array heights, Array c) {
    check_axis(radii);
    check_axis(heights);
    if (radii.data()[0] != 0 || c.ndim() != 5 || c.shape(0) != heights.size()-1 ||
        c.shape(1) != radii.size()-1 || c.shape(2) != 4 || c.shape(3) != 4 ||
        c.shape(4) < 1 || c.shape(4) > 2*max_harmonic+1 || c.shape(4)%2 == 0)
        throw py::value_error("Invalid cylindrical spline dimensions");
    align(c);
    return evaluate(points, Cylindrical{radii.data(), heights.data(), c.data(), radii.size(), heights.size(), c.shape(4)});
}

}  // namespace

void register_orbit_fields(pybind11::module_& m) {
    m.def("scf_evaluate", &scf_evaluate<false>, "Evaluate a real spherical expansion with a cusp.");
    m.def("scf_plummer_evaluate", &scf_evaluate<true>, "Evaluate a real spherical expansion with a core.");
    m.def("cylindrical_evaluate", &cylindrical_evaluate, "Evaluate a meridional harmonic spline.");
}
}  // namespace measurements
