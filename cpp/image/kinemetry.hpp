// Harmonic analysis of mean LOS velocity images.
#pragma once

#include <pybind11/pybind11.h>

namespace image {
void register_kinemetry(pybind11::module_& module);
}
