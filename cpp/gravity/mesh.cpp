#include "gravity/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace gravity {

void MeshLayout::check(Vec3View points) const {
    if (n < 4 || n > 4096 || order < 1 || order > 4)
        throw std::invalid_argument("Invalid uniform grid size or assignment order");
    for (size_t i = 0; i < points.size(); ++i) {
        const Vec3 p = points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Mesh positions must be finite");
    }
}

namespace {

struct Axis {
    size_t idx[4];
    double w[4];
};

struct CubicAxis : Axis {
    double d[4];
    double dd[4];
};

// Unit-normalized cardinal B-splines centred on integer grid nodes.
template<int P, bool Auto, bool Derivatives = false>
inline auto axis(double x, size_t n, size_t stride) {
    const int size = static_cast<int>(n);
    if (x < 0 || x >= size) {
        x = std::fmod(x, static_cast<double>(size));
        if (x < 0) x += size;
    }
    const double centre = std::floor(x + ((P & 1) ? 0.5 : 0.0));
    const int first = static_cast<int>(centre) - (P-1)/2;
    const double t = x - centre;
    static_assert(!Derivatives || P == 4);
    using Weights = std::conditional_t<Derivatives, CubicAxis, Axis>;
    Weights a{};
    if constexpr (P == 1) {
        a.w[0] = 1;
    } else if constexpr (P == 2) {
        a.w[0] = 1-t;
        a.w[1] = t;
    } else if constexpr (P == 3) {
        a.w[0] = 0.5*(0.5-t)*(0.5-t);
        a.w[1] = 0.75-t*t;
        a.w[2] = 0.5*(0.5+t)*(0.5+t);
    } else {
        const double u = 1-t;
        a.w[0] = u*u*u/6;
        a.w[1] = (4-6*t*t+3*t*t*t)/6;
        a.w[2] = (4-6*u*u+3*u*u*u)/6;
        a.w[3] = t*t*t/6;
        if constexpr (Derivatives) {
            a.d[0] = -0.5*u*u;
            a.d[1] = -2*t + 1.5*t*t;
            a.d[2] = 2*u - 1.5*u*u;
            a.d[3] = 0.5*t*t;
            a.dd[0] = u;
            a.dd[1] = 3*t - 2;
            a.dd[2] = 3*u - 2;
            a.dd[3] = t;
        }
    }
    if constexpr (Auto) {
        Weights b{};
        for (int d = 0; d < P; ++d) {
            b.idx[d] = d*stride;
            for (int i = 0; i + d < P; ++i) b.w[d] += a.w[i]*a.w[i+d];
            if (d) b.w[d] *= 2;
            if constexpr (Derivatives) {
                // Differentiate only the target stencil. An even Green
                // function gives equal weights at offsets +d and -d,
                // but its source and target coefficients are distinct.
                for (int i = 0; i + d < P; ++i) {
                    b.d[d] += a.d[i]*a.w[i+d];
                    b.dd[d] += a.dd[i]*a.w[i+d];
                    if (d) {
                        b.d[d] += a.d[i+d]*a.w[i];
                        b.dd[d] += a.dd[i+d]*a.w[i];
                    }
                }
            }
        }
        return b;
    }
    for (int i = 0; i < P; ++i) {
        int cell = first+i;
        if (cell < 0) cell += size;
        if (cell >= size) cell -= size;
        a.idx[i] = cell * stride;
    }
    return a;
}

template<int P, bool Auto, class Update>
inline void stencil(Vec3 p, size_t n, const Update& update) {
    const auto a = axis<P,Auto>(p.x, n, n*n);
    const auto b = axis<P,Auto>(p.y, n, n);
    const auto c = axis<P,Auto>(p.z, n, 1);
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < P; ++j) {
            const double w = a.w[i]*b.w[j];
            const size_t row = a.idx[i]+b.idx[j];
            for (int k = 0; k < P; ++k)
                update(row+c.idx[k], w*c.w[k]);
        }
    }
}

template<class F>
void dispatch(int p, F f) {
    switch (p) {
        case 1: f(std::integral_constant<int,1>{}); break;
        case 2: f(std::integral_constant<int,2>{}); break;
        case 3: f(std::integral_constant<int,3>{}); break;
        case 4: f(std::integral_constant<int,4>{}); break;
    }
}

template<int P, bool Auto>
void gather(MeshLayout grid, Vec3View points, const double* data, size_t channels, double* values) {
    const size_t volume = grid.volume();
#pragma omp parallel for if(points.size() >= 2048) schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
        double* v = values + i*channels;
        std::fill(v, v+channels, 0.0);
        stencil<P,Auto>(points[i], grid.n, [&](size_t cell, double weight) {
            for (size_t j = 0; j < channels; ++j)
                v[j] += data[j*volume+cell]*weight;
        });
    }
}

// Pull first and second spatial derivatives from a single cubic
// interpolant in cell units. Remove a local gauge before differentiating
// to avoid subtracting large offsets with nearly cancelling weights.
template<bool Auto, bool Tidal>
void differentiate(MeshLayout grid, Vec3View points, const double* data, double* values) {
    constexpr size_t width = Tidal ? 10 : 4;
#pragma omp parallel for if(points.size() >= 2048) schedule(static)
    for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(points.size()); ++row) {
        const Vec3 p = points[row];
        const auto x = axis<4,Auto,true>(p.x,grid.n,grid.n*grid.n);
        const auto y = axis<4,Auto,true>(p.y,grid.n,grid.n);
        const auto z = axis<4,Auto,true>(p.z,grid.n,1);
        const double base = data[x.idx[1]+y.idx[1]+z.idx[1]];
        double v[width]{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const size_t start = x.idx[i]+y.idx[j];
                const double xy = x.w[i]*y.w[j];
                const double dx = x.d[i]*y.w[j], dy = x.w[i]*y.d[j];
                double w = 0, d = 0, dd = 0;
                for (int k = 0; k < 4; ++k) {
                    const double value = data[start+z.idx[k]];
                    v[0] += value*(xy*z.w[k]);
                    const double delta = value-base;
                    w += delta*z.w[k];
                    d += delta*z.d[k];
                    if constexpr (Tidal) dd += delta*z.dd[k];
                }
                v[1] += dx*w;
                v[2] += dy*w;
                v[3] += xy*d;
                if constexpr (Tidal) {
                    v[4] += x.dd[i]*y.w[j]*w;
                    v[5] += x.d[i]*y.d[j]*w;
                    v[6] += dx*d;
                    v[7] += x.w[i]*y.dd[j]*w;
                    v[8] += dy*d;
                    v[9] += xy*dd;
                }
            }
        }
        std::copy(v,v+width,values+row*width);
    }
}

} // namespace

void deposit(MeshLayout grid, Vec3View points, ScalarView mass, double* density) {
    grid.check(points);
    // Serial scatter is deterministic and needs no locks or per-worker mesh.
    dispatch(grid.order, [&](auto order) {
        for (size_t i = 0; i < points.size(); ++i) {
            const double m = mass[i];
            stencil<decltype(order)::value,false>(points[i], grid.n, [&](size_t cell, double weight) {
                density[cell] += m*weight;
            });
        }
    });
}

void sample(MeshLayout grid, Vec3View points, const double* data,
            size_t channels, bool autocorrelation, double* values, int derivatives) {
    grid.check(points);
    if (derivatives) {
        if (grid.order != 4 || channels != 1 || derivatives < 1 || derivatives > 2)
            throw std::invalid_argument("Mesh derivatives require a single PCS potential and degree 1 or 2");
        if (derivatives == 2) {
            if (autocorrelation) differentiate<true,true>(grid,points,data,values);
            else differentiate<false,true>(grid,points,data,values);
        } else {
            if (autocorrelation) differentiate<true,false>(grid,points,data,values);
            else differentiate<false,false>(grid,points,data,values);
        }
        return;
    }
    dispatch(grid.order, [&](auto order) {
        if (autocorrelation) gather<decltype(order)::value,true>(grid, points, data, channels, values);
        else gather<decltype(order)::value,false>(grid, points, data, channels, values);
    });
}

} // namespace gravity
