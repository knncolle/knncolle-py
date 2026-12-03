#include "knncolle_py.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include <cstdint>

void generic_save_index(std::uintptr_t prebuilt_ptr, std::string prefix) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    prebuilt->save(prefix);
}

void init_generic_save_index(pybind11::module& m) {
    m.def("generic_save_index", &generic_save_index);
}
