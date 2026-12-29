#include "gravity/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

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

// Unit-normalized cardinal B-splines centred on integer grid nodes.
template<int P, bool Auto>
inline Axis axis(double x, size_t n, size_t stride) {
    const int size = static_cast<int>(n);
    if (x < 0 || x >= size) {
        x = std::fmod(x, static_cast<double>(size));
        if (x < 0) x += size;
    }
    const double centre = std::floor(x + ((P & 1) ? 0.5 : 0.0));
    const int first = static_cast<int>(centre) - (P-1)/2;
    const double t = x - centre;
    Axis a{};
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
    }
    if constexpr (Auto) {
        Axis b{};
        for (int d = 0; d < P; ++d) {
            b.idx[d] = d*stride;
            for (int i = 0; i + d < P; ++i) b.w[d] += a.w[i]*a.w[i+d];
            if (d) b.w[d] *= 2;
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
            size_t channels, bool autocorrelation, double* values) {
    grid.check(points);
    dispatch(grid.order, [&](auto order) {
        if (autocorrelation) gather<decltype(order)::value,true>(grid, points, data, channels, values);
        else gather<decltype(order)::value,false>(grid, points, data, channels, values);
    });
}

} // namespace gravity
