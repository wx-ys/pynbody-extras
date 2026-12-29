#include "gravity/short_range.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace gravity {

Radial ShortRange::pair(Vec3 x, double h, KernelKind law, bool matched, bool tidal) const {
    auto g = short_green(x, h, law, split.alpha, matched, tidal);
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

int CellList::cell(double x) const {
    double t = std::fmod(x,box);
    if (t < 0) t += box;
    return std::min(side-1, static_cast<int>((t/box)*side));
}

size_t CellList::flat(int x, int y, int z) const {
    return (static_cast<size_t>(x)*side+y)*side+z;
}

CellList::CellList(Vec3View points, double box_size, double cutoff) : n(points.size()), box(box_size) {
    if (!std::isfinite(box) || !std::isfinite(cutoff) || cutoff <= 0 || cutoff > box/2)
        throw std::invalid_argument("Cell list requires a cutoff in (0, box_size/2]");
    // Limit the auxiliary index to O(N) even when the split length is tiny.
    side = static_cast<int>(std::min(std::floor(box/cutoff), 2+std::ceil(std::cbrt(static_cast<double>(n)))));
    if (side > 2 && cutoff > box/side) --side;
    offsets.resize(static_cast<size_t>(side)*side*side+1);
    const auto index = [&](Vec3 p) { return flat(cell(p.x),cell(p.y),cell(p.z)); };
    for (size_t i = 0; i < n; ++i) {
        const Vec3 p = points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Cell list requires finite coordinates");
        ++offsets[index(p)+1];
    }
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cursor = offsets;
    rows.resize(n);
    for (size_t i = 0; i < n; ++i) rows[cursor[index(points[i])]++] = i;
}

void CellList::evaluate(Sources sources, Vec3View points, ParticleTargets targets, ShortRange range, FieldOutput out) const {
    range.split.check();
    if (sources.positions.size() != n || range.split.box != box || range.split.cutoff > box/side)
        throw std::invalid_argument("Cell list and source or split configuration disagree");
    const double cut2 = range.split.cutoff * range.split.cutoff;
    const bool tidal = out.tidal != nullptr;
    const int count = std::min(side,3);
    for (size_t i = 0; i < points.size(); ++i) {
        Vec3 p = points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Cell list requires finite targets");
    }
#pragma omp parallel for if(points.size() >= 128) schedule(dynamic,64)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
        const auto skip = targets.source_indices ? static_cast<size_t>(targets.source_indices[i]) : NO_INDEX;
        const double ht = targets.softenings ? targets.softenings[i] : 0;
        const Vec3 p = points[i];
        int neighbours[3][3];
        for (int d = 0; d < 3; ++d) {
            const int mid = cell(p[d]);
            for (int j = 0; j < count; ++j) neighbours[d][j] = (mid+j-1+side)%side;
        }
        Field value;
        for (int a = 0; a < count; ++a)
            for (int b = 0; b < count; ++b)
                for (int c = 0; c < count; ++c) {
                    const auto id = flat(neighbours[0][a],neighbours[1][b],neighbours[2][c]);
                    for (size_t k = offsets[id]; k < offsets[id+1]; ++k) {
                        const size_t j = rows[k];
                        const Vec3 x = minimum_image(p-sources.positions[j], box);
                        if (norm2(x) >= cut2 || sources.masses[j] == 0.0) continue;
                        const double h = std::max(ht, sources.length(j));
                        value.add(x,sources.masses[j],range.pair(x,h,sources.law,j==skip,tidal),tidal);
                    }
                }
        value.store(out,i);
    }
}

} // namespace gravity
