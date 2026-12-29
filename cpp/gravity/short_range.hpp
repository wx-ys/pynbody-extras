#pragma once
#include "gravity/periodic.hpp"
#include <vector>

namespace gravity {

// C³ taper on the last tenth of the cutoff. Multipole nodes crossing
// the taper are opened so values and derivatives always use one branch.
struct ShortRange {
    Split split;
    double inner() const { return split.cutoff * 0.9; }
    Radial pair(Vec3 x, double h, KernelKind law, bool matched, bool tidal) const;
};

// Contiguous cell index ranges for an immutable particle set. The arrays
// themselves are shared with Gravity. Each neighbouring cell is visited once.
class CellList {
    size_t n;
    double box;
    int side;
    std::vector<size_t> offsets, rows;
    int cell(double x) const;
    size_t flat(int x, int y, int z) const;
public:
    CellList(Vec3View points, double box_size, double cutoff);
    void evaluate(Sources sources, Vec3View points, ParticleTargets targets, ShortRange range, FieldOutput out) const;
    int cells_per_axis() const { return side; }
};

} // namespace gravity
