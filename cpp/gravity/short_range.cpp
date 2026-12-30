#include "gravity/short_range.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gravity {
// A local Taylor polynomial for erfc(t) and both of its derivatives.
// The approximation is confined to the tapered particle-mesh complement.
// Keep the direct Ewald reference and all compact interiors analytic.
namespace {
struct ErfcTable {
    static constexpr int degree = 10;
    static constexpr int scale = 64;
    static constexpr int last = 6*scale;
    double coef[last+1][degree+1];

    ErfcTable() {
        for (int k = 0; k <= last; ++k) {
            const double t = double(k)/scale;
            auto* c = coef[k];
            c[0] = std::erfc(t);
            c[1] = -1.12837916709551257390*std::exp(-t*t);
            // y''(t) = -2 t y'(t). Coefficients include 1/n!.
            for (int n = 0; n <= degree-2; ++n)
                c[n+2] = -2*(t*c[n+1]+double(n)/(n+1)*c[n])/(n+2);
        }
    }
    Radial operator()(double t, double q, bool tidal) const {
        const int k = static_cast<int>(t*scale+0.5);
        const double u = t-double(k)/scale;
        const auto* c = coef[k];
        double y = c[degree], d = degree*y;
        for (int j = degree-1; j > 0; --j) {
            y = y*u + c[j];
            d = d*u + j*c[j];
        }
        y = y*u+c[0];
        const double inv = 1/q, inv2 = inv*inv;
        const double first = (t*d-y)*inv*inv2;
        if (!tidal) return {y*inv,first,0.0};
        double dd = 0;
        for (int j = degree; j > 1; --j) dd = dd*u+j*(j-1)*c[j];
        return {y*inv,first,(t*t*dd*inv*inv2 - 3*first)*inv2};
    }
};

Radial mesh_green(Vec3 x, double h, KernelKind law, double alpha, bool matched, bool tidal) {
    const double r2 = norm2(x);
    const bool compact = law == KernelKind::CubicSplineW2;
    if (matched || (compact && r2 < h*h)) return short_green(x,h,law,alpha,matched,tidal);
    const double q = std::sqrt(compact ? r2 : r2+h*h);
    const double t = alpha*q;
    if (q == 0.0 || !(t <= 6.0)) return short_green(x,h,law,alpha,false,tidal);
    static const ErfcTable table;
    return table(t,q,tidal);
}
} // namespace

Radial ShortRange::pair(Vec3 x, double h, KernelKind law, bool matched, bool tidal) const {
    const auto g = mesh_green(x,h,law,split.alpha,matched,tidal);
    const double r2 = norm2(x);
    if (r2 <= inner()*inner()) return g;
    const double r = std::sqrt(r2);
    const double inv = 1/(split.cutoff-inner());
    const double u = std::min(1., (r-inner())*inv), v = 1-u;
    const double f = v*v*v*v*(1+4*u+10*u*u+20*u*u*u);
    const double df = -140*u*u*u*v*v*v*inv/r;
    const double ddf = (-420*u*u*v*v*(1-2*u)*inv*inv-df)/r2;
    return {f*g.g, f*g.d1+df*g.g, f*g.d2+2*df*g.d1+ddf*g.g};
}

double CellList::wrap(double x) const {
    if (x >= 0 && x < box) return x;
    const double y = std::fmod(x,box);
    return y < 0 ? y+box : y;
}

int CellList::cell(double x) const {
    return std::min(side-1, static_cast<int>((x/box)*side));
}

void CellList::intervals(double x, int reach, Interval* result) const {
    const int centre = cell(x);
    const double dx = box/side;
    for (int k = -reach; k <= reach; ++k) {
        const int i = centre+k;
        // Shift the target once per image cell, never once per source.
        // Even when the same cell occurs twice, at most one image of
        // a particle can be strictly inside a half-box cutoff.
        const int turn = (i >= side) - (i < 0);
        const int wrapped = i - side*turn;
        const double target = x - turn*box;
        const double gap = std::max({0.0,wrapped*dx-target,target-(wrapped+1)*dx});
        result[reach+k] = {wrapped,turn*box,gap*gap};
    }
}

size_t CellList::flat(int x, int y, int z) const {
    return (static_cast<size_t>(x)*side+y)*side+z;
}

CellList::CellList(Sources sources, Split split, const double* refinement)
    : n(sources.positions.size()), box(split.box), range{split}, law(sources.law) {
    split.check();
    const auto points = sources.positions;
    const double cutoff = split.cutoff;
    if (cutoff > box/2)
        throw std::invalid_argument("Cell list requires a cutoff in (0, box_size/2]");
    // Limit the auxiliary index to O(N) even when the split length is tiny.
    // A second layer reduces the excess volume inspected in populated
    // cells. Avoid sparse work lists with dozens of empty cells per pair.
    const double per_axis = 2+std::floor(std::cbrt(static_cast<double>(n)/8));
    side = static_cast<int>(std::min(std::floor(2*(box/cutoff)), per_axis));
    if (side > 2 && cutoff > 2*(box/side)) --side;
    // When the sources fit in one period, index a common chart but
    // keep original coordinates in cell order. Within that chart the
    // image displacement is constant for the entire cell. A guarded
    // patch can use this path even when it straddles the parent seam.
    common_h = n ? sources.length(0) : 0.0;
    bool uniform = true;
    Vec3 lo = n ? points[0] : Vec3{}, hi = lo;
    for (size_t i = 0; i < n; ++i) {
        const Vec3 p = points[i];
        uniform = uniform && sources.length(i) == common_h;
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(p[d])) throw std::invalid_argument("Cell list requires finite coordinates");
            lo[d] = std::min(lo[d],p[d]);
            hi[d] = std::max(hi[d],p[d]);
        }
    }
    for (int d = 0; d < 3; ++d) {
        if (lo[d] >= 0 && hi[d] < box) continue;
        double start = lo[d]-wrap(lo[d]);
        if (hi[d]-start >= box) start = lo[d]-0.5*(box-(hi[d]-lo[d]));
        // A distant chart can span less than one period but translating
        // a probe back into it would erase the probe's phase. In that
        // case index wrapped points and retain the raw coordinates for
        // the final pair test, exactly as for a multi-period cloud.
        if (std::abs(start) > box || !(lo[d] >= start && hi[d]-start < box)) {
            reduced = true;
            origin = {};
            break;
        }
        origin[d] = start;
    }
    offsets.resize(static_cast<size_t>(side)*side*side+1);
    const auto canonical = [&](Vec3 p) {
        return reduced ? Vec3{wrap(p.x),wrap(p.y),wrap(p.z)} : p-origin;
    };
    const auto index = [&](Vec3 p) { return flat(cell(p.x),cell(p.y),cell(p.z)); };
    for (size_t i = 0; i < n; ++i) ++offsets[index(canonical(points[i]))+1];
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cursor = offsets;
    rows.resize(n);
    positions.resize(n);
    masses.resize(n);
    if (!uniform) lengths.resize(n);
    // The reduced index keeps the original coordinates in input order.
    if (reduced) originals.resize(n);
    else slots.resize(n);
    if (refinement) {
        weights.resize(n);
        coarse_end.assign(offsets.begin()+1,offsets.end());
    }
    for (size_t i = 0; i < n; ++i) {
        const Vec3 original = points[i];
        const auto p = canonical(original);
        const double w = refinement ? refinement[i] : 0.0;
        if (!(w >= 0.0 && w <= 1.0)) throw std::invalid_argument("Invalid source refinement weight");
        const auto id = index(p);
        const auto slot = w == 1.0 ? --coarse_end[id] : cursor[id]++;
        if (refinement) weights[slot] = w;
        if (reduced) originals[i] = original;
        else slots[i] = slot;
        masses[slot] = sources.masses[i];
        if (!uniform) lengths[slot] = sources.length(i);
        rows[slot] = i;
        positions[slot] = reduced ? p : original;
    }
}

void CellList::evaluate(Vec3View points, ParticleTargets targets, FieldOutput out,
                        const double* target_weights) const {
    if (bool(target_weights) != !coarse_end.empty())
        throw std::invalid_argument("Supply refinement weights for both sources and targets");
    const double cut2 = range.split.cutoff * range.split.cutoff;
    const bool tidal = out.tidal != nullptr;
    const int reach = range.split.cutoff > box/side ? 2 : 1;
    const int count = 2*reach+1;
    // Each target has one private sum. Traverse neighbouring targets
    // together only for a complete, input-order query of the sources.
    bool self = n == points.size() && targets.source_indices;
    for (size_t i = 0; i < points.size(); ++i) {
        if (self && targets.source_indices[i] != static_cast<std::int64_t>(i)) self = false;
        if (target_weights && !(target_weights[i] >= 0.0 && target_weights[i] <= 1.0))
            throw std::invalid_argument("Invalid target refinement weight");
        const Vec3 p = points[i]-origin;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Cell list requires finite targets");
    }
#ifdef _OPENMP
    const int workers = detail::direct_target_threads(n,points.size(),omp_get_max_threads());
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(dynamic,8)
#endif
    for (std::ptrdiff_t u0 = 0; u0 < static_cast<std::ptrdiff_t>(points.size()); ++u0) {
        const size_t i = self ? rows[u0] : static_cast<size_t>(u0);
        const auto skip = targets.source_indices ? static_cast<size_t>(targets.source_indices[i]) : NO_INDEX;
        const double ht = targets.softenings ? targets.softenings[i] : 0;
        const Vec3 p = points[i];
        const double weight = target_weights ? target_weights[i] : 0.0;
        Vec3 q = p-origin;
        bool shifted = reduced;
        for (int d = 0; d < 3; ++d) {
            if (q[d] >= 0 && q[d] < box) continue;
            // Preserve a fractional chart origin even when the probe
            // has many integer turns. Use the original endpoints.
            q[d] = wrap(origin[d] == 0 ? p[d] : closest_delta(p[d],origin[d],box));
            shifted = true;
        }
        const Vec3 representative = shifted ? q+origin : p;
        Interval axis[3][5];
        for (int d = 0; d < 3; ++d) intervals(q[d],reach,axis[d]);
        Field value;
        for (int a = 0; a < count; ++a) {
            const auto& u = axis[0][a];
            if (u.gap2 >= cut2) continue;
            for (int b = 0; b < count; ++b) {
                const auto& v = axis[1][b];
                const double d2 = u.gap2+v.gap2;
                if (d2 >= cut2) continue;
                for (int c = 0; c < count; ++c) {
                    const auto& w = axis[2][c];
                    if (d2+w.gap2 >= cut2) continue;
                    const auto id = flat(u.index,v.index,w.index);
                    const Vec3 shift{u.shift,v.shift,w.shift};
                    const bool central = u.shift == 0 && v.shift == 0 && w.shift == 0;
                    const size_t end = weight == 1.0 ? coarse_end[id] : offsets[id+1];
                    for (size_t k = offsets[id]; k < end; ++k) {
                        Vec3 x = (representative-positions[k])-shift;
                        if (norm2(x) >= cut2) continue;
                        const size_t j = rows[k];
                        double m = masses[k];
                        if (weight > 0.0) m *= 1.0 - weight*weights[k];
                        if (m == 0.0) continue;
                        // Recover the raw separation after the cell test.
                        // A shift can cancel almost all bits of p - source.
                        if (shifted)
                            x = minimum_image(p,reduced ? originals[j] : positions[k],box);
                        else if (!central)
                            x = image_displacement(p,positions[k],shift);
                        const double h = std::max(ht, lengths.empty() ? common_h : lengths[k]);
                        value.add(x,m,range.pair(x,h,law,j==skip,tidal),tidal);
                    }
                }
            }
        }
        value.store(out,i);
    }
}

} // namespace gravity
