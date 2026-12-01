#include "knncolle_py.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "mattress.h"
#include "knncolle_tatami/knncolle_tatami.hpp"

#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <memory>
#include <stdexcept>
#include <vector>

void free_builder(std::uintptr_t builder_ptr) {
    delete knncolle_py::cast_builder(builder_ptr);
}

std::uintptr_t generic_build_numpy(std::uintptr_t builder_ptr, const DataMatrix& data) {
    auto buffer = data.request();

    // All input NumPy matrices are row-major layouts with observations in rows,
    // which is trivially transposed to give us the expected column-major layout with observations in columns.
    const auto nobs = sanisizer::cast<knncolle_py::Index>(buffer.shape[0]);
    const auto ndim = sanisizer::cast<std::size_t>(buffer.shape[1]);

    auto builder = knncolle_py::cast_builder(builder_ptr);
    auto tmp = std::make_unique<knncolle_py::WrappedPrebuilt>();
    tmp->ptr.reset(builder->ptr->build_raw(knncolle::SimpleMatrix(ndim, nobs, static_cast<const knncolle_py::Data*>(buffer.ptr))));

    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(tmp.release()));
}

std::uintptr_t generic_build_mattress(std::uintptr_t builder_ptr, std::uintptr_t data) {
    knncolle_tatami::Matrix<
        knncolle_py::Index,
        knncolle_py::Data,
        mattress::Value,
        mattress::Index,
        const mattress::Matrix*
    > wrapper(
        mattress::cast(data)->ptr.get(),
        true
    );

    auto builder = knncolle_py::cast_builder(builder_ptr);
    auto tmp = std::make_unique<knncolle_py::WrappedPrebuilt>();
    tmp->ptr.reset(builder->ptr->build_raw(wrapper));

    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(tmp.release()));
}

void free_prebuilt(std::uintptr_t prebuilt_ptr) {
    delete knncolle_py::cast_prebuilt(prebuilt_ptr);
}

knncolle_py::Index generic_num_obs(std::uintptr_t prebuilt_ptr) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    return prebuilt->num_observations();
}

knncolle_py::Index generic_num_dims(std::uintptr_t prebuilt_ptr) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    return prebuilt->num_dimensions();
}

void init_generic_build_index(pybind11::module& m) {
    m.def("free_builder", &free_builder);
    m.def("generic_build_numpy", &generic_build_numpy);
    m.def("generic_build_mattress", &generic_build_mattress);
    m.def("free_prebuilt", &free_prebuilt);
    m.def("generic_num_obs", &generic_num_obs);
    m.def("generic_num_dims", &generic_num_dims);
}
