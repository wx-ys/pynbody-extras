#pragma once
// Cartesian M2L, L2L, L2P and the one-sided M2P limit.
#include "gravity/field.hpp"
#include "gravity/octree.hpp"
#include "gravity/multipole/basis.hpp"

namespace gravity::cartesian {

// Local coefficients are unscaled derivatives of the positive Green
// function. Source moments and coordinate monomials include 1/a!.
using Local = Coefficients;
void interact(Local& sink, const Octree& sources, size_t node, Vec3 displacement,
              double h2, double alpha, int order, bool point, bool tidal);
void descend(Local& child, const Local& parent, Vec3 offset, int order);
void evaluate(Field& value, const Local& local, Vec3 offset, int order, bool tidal);
void add_point(Field& value, const Local& derivatives, bool tidal);

} // namespace gravity::cartesian
