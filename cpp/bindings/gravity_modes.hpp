#pragma once
#include "gravity/reciprocal.hpp"
#include <pybind11/complex.h>

static void register_gravity_modes(py::module_& m) {
    using Indices = py::array_t<std::int32_t,py::array::c_style>;
    using Coefficients = py::array_t<Harmonics::Complex,py::array::c_style>;
    py::class_<Harmonics>(m,"GravityModes")
        .def(py::init([](Indices modes, double box) {
            if (modes.ndim() != 2 || modes.shape(1) != 3 || !modes.attr("flags").attr("aligned").cast<bool>())
                throw py::value_error("modes must be an aligned (K, 3) array");
            return Harmonics(modes.data(),static_cast<size_t>(modes.shape(0)),box);
        }),py::arg("modes").noconvert(),py::arg("box"))
        .def("project",[](const Harmonics& tile,PyArr points,OptionalArray masses,size_t threads) {
            const auto x = triples(points,"positions");
            const auto mass = column(masses,"mass",x.size());
            Coefficients values(tile.size());
            auto* out = values.mutable_data();
            {
                py::gil_scoped_release release;
#ifdef _OPENMP
                ThreadOverride limit(threads);
#else
                (void)threads;
#endif
                tile.project(x,mass,out);
            }
            return values;
        })
        .def("evaluate",[](const Harmonics& tile,PyArr points,Coefficients coeff,size_t threads,bool tidal) {
            const auto x = triples(points,"targets");
            if (coeff.ndim() != 1 || static_cast<size_t>(coeff.shape(0)) != tile.size() ||
                !coeff.attr("flags").attr("aligned").cast<bool>())
                throw py::value_error("Expected one aligned complex coefficient per mode");
            const auto* p = coeff.data();
            return evaluate_field(x.size(),threads,tidal,[&](FieldOutput out) {
                tile.evaluate(x,p,out);
            });
        },py::arg("points"),py::arg("coeff").noconvert(),py::arg("threads"),py::arg("tidal"));
}
