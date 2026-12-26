// Native elliptical isophote fitting on a rectilinear detector.
#pragma once

#include <pybind11/pybind11.h>

namespace image {
void register_isophotes(pybind11::module_& module);
}
