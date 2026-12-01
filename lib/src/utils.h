#ifndef KNNCOLLE_PYTHON_UTILS_H 
#define KNNCOLLE_PYTHON_UTILS_H 

#include "knncolle_py.h"
#include "mattress.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "sanisizer/sanisizer.hpp"

template<typename Input_>
using I = std::remove_cv_t<std::remove_reference_t<Input_> >;

typedef pybind11::array_t<knncolle_py::Data, pybind11::array::c_style | pybind11::array::forcecast> DataMatrix;

template<typename Value_>
using OutputMatrix = pybind11::array_t<Value_, pybind11::array::c_style>;

template<typename Value_>
Value_* prepare_output(OutputMatrix<Value_>& mat, const bool report, knncolle_py::Index k, knncolle_py::Index nobs) {
    if (report) {
        mat = OutputMatrix<Value_>({ nobs, k });
        return static_cast<Value_*>(mat.request().ptr);
    } else {
        return NULL;
    }
}

template<typename Value_>
pybind11::list format_range_output(const std::vector<std::vector<Value_> >& results) {
    const auto num = results.size();
    auto output = sanisizer::create<pybind11::list>(num);
    for (I<decltype(num)> r = 0; r < num; ++r) {
        output[r] = pybind11::array_t<Value_>(results[r].size(), results[r].data());
    }
    return output;
}

typedef pybind11::array_t<knncolle_py::Index, pybind11::array::f_style | pybind11::array::forcecast> NeighborVector;

typedef pybind11::array_t<knncolle_py::Index, pybind11::array::f_style | pybind11::array::forcecast> ChosenVector;

typedef pybind11::array_t<knncolle_py::Data, pybind11::array::f_style | pybind11::array::forcecast> ThresholdVector;

class NumpyQuery {
private:
    const knncolle_py::Data* my_ptr;
    knncolle_py::Index my_nobs;
    std::size_t my_ndim;

public:
    NumpyQuery(const DataMatrix& data) {
        const auto& req = data.request();
        const auto& shape = req.shape;
        if (shape.size() != 2) {
            throw std::runtime_error("expected query data to have two dimensions");
        }
        my_nobs = sanisizer::cast<knncolle_py::Index>(shape[0]);
        my_ndim = sanisizer::cast<std::size_t>(shape[1]);
        my_ptr = static_cast<const knncolle_py::Data*>(req.ptr);
        sanisizer::product<std::size_t>(my_nobs, my_ndim);
    }

    auto ndim() const {
        return my_ndim;
    }

    auto nobs() const {
        return my_nobs;
    }

public:
    struct Workspace {
        knncolle_py::Index counter = 0;
    };

    Workspace create_workspace(knncolle_py::Index start, knncolle_py::Index) const {
        Workspace output;
        output.counter = start;
        return output;
    }

    const knncolle_py::Data* next(Workspace& work) const {
        return my_ptr + sanisizer::product_unsafe<std::size_t>((work.counter++), my_ndim);
    }
};

class MattressQuery {
private:
    const mattress::Matrix& my_mat;
    knncolle_py::Index my_nobs;
    std::size_t my_ndim;

public:
    MattressQuery(const mattress::Matrix& mat) : my_mat(mat) {
        my_nobs = sanisizer::cast<knncolle_py::Index>(my_mat.nrow());
        my_ndim = my_mat.ncol(); // tatami indices are guaranteed to fit in a size_t.
    }

    auto ndim() const {
        return my_ndim;
    }

    auto nobs() const {
        return my_nobs;
    }

public:
    struct Workspace {
        std::vector<mattress::Value> buffer;
        std::unique_ptr<tatami::OracularDenseExtractor<mattress::Value, mattress::Index> > ext;
    };

    Workspace create_workspace(knncolle_py::Index start, knncolle_py::Index length) const {
        Workspace output;
        output.ext = tatami::consecutive_extractor<false, mattress::Value, mattress::Index>(my_mat, true, start, length);
        tatami::resize_container_to_Index_size(output.buffer, my_ndim); 
        return output;
    }

    const knncolle_py::Data* next(Workspace& work) const {
        return work.ext->fetch(work.buffer.data());
    }
};

#endif

