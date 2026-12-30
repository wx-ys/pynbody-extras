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

// Contiguous cell ranges for an immutable particle set. Store one
// cell-ordered copy, with original row identities for the central terms.
class CellList {
    size_t n;
    double box;
    ShortRange range;
    KernelKind law;
    int side;
    Vec3 origin{};
    bool reduced = false;
    std::vector<Vec3> positions, originals;
    std::vector<size_t> offsets, rows, slots;
    std::vector<double> masses, lengths;
    double common_h = 0;
    // Within each cell, put unit refinement weights last. A unit-weight
    // target can skip that whole range before testing particle distances.
    std::vector<size_t> coarse_end;
    std::vector<double> weights;
    double wrap(double x) const;
    int cell(double x) const;
    struct Interval {
        int index;
        double shift, gap2;
    };
    void intervals(double x, int reach, Interval* result) const;
    size_t flat(int x, int y, int z) const;
public:
    CellList(Sources sources, Split split, const double* refinement = nullptr);
    size_t size() const { return n; }
    double box_size() const { return box; }
    Vec3 operator[](size_t i) const { return reduced ? originals[i] : positions[slots[i]]; }
    void evaluate(Vec3View points, ParticleTargets targets, FieldOutput out,
                  const double* target_weights = nullptr) const;
    int cells_per_axis() const { return side; }
};

} // namespace gravity
