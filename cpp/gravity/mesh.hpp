#pragma once
// Uniform 3D assignment and its transpose. Coordinates are in cell units.
// FFT normalization, physical origin and zero padding belong to the caller.
#include "gravity/direct.hpp"

namespace gravity {

struct MeshLayout {
    size_t n;
    int order;
    void check(Vec3View points) const;
    size_t volume() const { return n*n*n; }
};

// All arrays have C storage, with z varying fastest. Deposit in input order.
void deposit(MeshLayout grid, Vec3View points, ScalarView mass, double* density);

// Sample channels from (channels,n,n,n) into (points,channels). For an even
// unit-particle response, autocorrelation samples the diagonal W^T K W.
// With derivatives = 1 or 2, sample one cubic scalar field and output
// (value, x, y, z[, xx, xy, xz, yy, yz, zz]) in cell units. The caller
// supplies four or ten columns, and applies the physical sign and scale.
void sample(MeshLayout grid, Vec3View points, const double* data,
            size_t channels, bool autocorrelation, double* values, int derivatives = 0);

} // namespace gravity
