#pragma once
// Cartesian M2L, L2L, L2P and the one-sided M2P limit.
#include "gravity/field.hpp"
#include "gravity/octree.hpp"
#include "gravity/multipole/basis.hpp"

namespace gravity::cartesian {

// Local coefficients are unscaled derivatives of the positive Green
// function. Source moments and coordinate monomials include 1/a!.
using Local = Coefficients;
// A singleton at its exact expansion centre needs only the requested
// rows of M2L. Unlike a tree point it retains the degree-p potential.
enum class Receiver { Cell, Centre, TreePoint };
void interact(Local& sink, const Octree& sources, size_t node, Vec3 displacement,
              double h2, double alpha, int order, Receiver receiver, bool tidal);
void descend(Local& child, const Local& parent, Vec3 offset, int order);
void evaluate(Field& value, const Local& local, Vec3 offset, int order, bool tidal);
void add_point(Field& value, const Local& derivatives, bool tidal);

} // namespace gravity::cartesian
