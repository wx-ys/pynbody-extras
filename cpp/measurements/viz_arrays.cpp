// Detach a strided scalar field while applying its unit scale and missing samples.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <cmath>
#include <limits>
#include <optional>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;

template<class T>
void copy_field(const py::array& field, const py::array* mask, double scale, double* out) {
    const auto* src = static_cast<const char*>(field.data());
    const auto* missing = mask ? static_cast<const char*>(mask->data()) : nullptr;
    const Index x = field.ndim() - 1, ny = field.shape(x - 1), nx = field.shape(x);
    const Index dz = x == 2 ? field.strides(0) : 0, dy = field.strides(x - 1), dx = field.strides(x);
    const Index mz = mask && x == 2 ? mask->strides(0) : 0;
    const Index my = mask ? mask->strides(x - 1) : 0, mx = mask ? mask->strides(x) : 0;
    const Index rows = field.size() / nx;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    py::gil_scoped_release release;
    #pragma omp parallel for if(rows * nx >= 65536 && rows >= 32) schedule(static)
    for (Index row = 0; row < rows; ++row) {
        const Index z = row / ny, y = row % ny;
        const auto* line = src + z * dz + y * dy;
        const auto* invalid = missing ? missing + z * mz + y * my : nullptr;
        for (Index i = 0; i < nx; ++i) {
            out[row * nx + i] = invalid && invalid[i * mx]
                ? nan : static_cast<double>(*reinterpret_cast<const T*>(line + i * dx)) * scale;
        }
    }
}

py::object viz_array(const py::array& field, const py::object& mask, double scale) {
    if (field.ndim() < 2 || field.ndim() > 3 || field.size() == 0)
        throw py::value_error("Expected a nonempty 2-D or 3-D scalar field.");
    if (!(scale > 0 && std::isfinite(scale)))
        throw py::value_error("Expected a finite positive unit conversion.");

    std::optional<py::array> missing;
    if (!mask.is_none()) {
        if (!py::array_t<bool, 0>::check_(mask))
            throw py::value_error("Expected a Boolean mask.");
        missing = py::reinterpret_borrow<py::array>(mask);
        if (missing->ndim() != field.ndim())
            throw py::value_error("Mask must match the field shape.");
        for (Index axis = 0; axis < field.ndim(); ++axis)
            if (missing->shape(axis) != field.shape(axis))
                throw py::value_error("Mask must match the field shape.");
    }

    const bool is_double = py::array_t<double, 0>::check_(field);
    if ((!is_double && !py::array_t<float, 0>::check_(field)) ||
        !field.attr("flags").attr("aligned").cast<bool>() || !field.dtype().attr("isnative").cast<bool>())
        return py::none();

    py::array_t<double> result(field.request().shape);
    const auto* ptr = missing ? &*missing : nullptr;
    if (is_double) copy_field<double>(field, ptr, scale, result.mutable_data());
    else copy_field<float>(field, ptr, scale, result.mutable_data());
    return result;
}

}  // namespace

void register_viz_arrays(py::module_& m) {
    m.def("viz_array", &viz_array,
          "Detach a floating scalar image or cube while converting units and applying a Boolean mask.",
          py::arg("field").noconvert(), py::arg("mask"), py::arg("scale"));
}

}  // namespace measurements
