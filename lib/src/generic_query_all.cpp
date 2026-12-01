#include "knncolle_py.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "sanisizer/sanisizer.hpp"

#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <memory>
#include <stdexcept>
#include <vector>

template<class Query_>
pybind11::object generic_query_all_base(
    std::uintptr_t prebuilt_ptr, 
    const Query_& query,
    const ThresholdVector& thresholds,
    const int num_threads,
    const bool report_index,
    const bool report_distance
) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    const auto ndim = prebuilt->num_dimensions();

    // Remember, all input NumPy matrices are row-major layouts with observations in rows.
    const auto nquery = sanisizer::cast<knncolle_py::Index>(query.nobs());
    if (!sanisizer::is_equal(query.ndim(), ndim)) {
        throw std::runtime_error("mismatch in dimensionality between index and 'query'");
    }

    auto out_d = sanisizer::create<std::vector<std::vector<knncolle_py::Data> > >(report_distance ? nquery : 0);
    auto out_i = sanisizer::create<std::vector<std::vector<knncolle_py::Index> > >(report_index ? nquery : 0);

    const bool store_count = !report_distance && !report_index;
    auto counts = sanisizer::create<pybind11::array_t<knncolle_py::Index> >(store_count ? nquery : 0);
    const auto counts_ptr = static_cast<knncolle_py::Index*>(counts.request().ptr);

    const auto nthresholds = thresholds.size();
    const bool multiple_thresholds = (nthresholds != 1);
    if (multiple_thresholds && !sanisizer::is_equal(nthresholds, nquery)) {
        throw std::runtime_error("'threshold' should have length equal to 'subset'");
    }
    const auto threshold_ptr = static_cast<const knncolle_py::Data*>(thresholds.request().ptr);

    bool no_support = false;
    knncolle::parallelize(num_threads, nquery, [&](int tid, knncolle_py::Index start, knncolle_py::Index length) {
        auto searcher = prebuilt->initialize();
        if (!searcher->can_search_all()) {
            if (tid == 0) {
                no_support = true;
            }
            return;
        }

        auto qwork = query.create_workspace(start, length);
        for (knncolle_py::Index o = start, end = start + length; o < end; ++o) {
            auto count = searcher->search_all(
                query.next(qwork),
                threshold_ptr[multiple_thresholds ? o : 0],
                (report_index ? &out_i[o] : NULL),
                (report_distance ? &out_d[o] : NULL)
            ); 
            if (store_count) {
                counts_ptr[o] = count;
            }
        }
    });

    if (no_support) {
        throw std::runtime_error("algorithm does not support search by distance");
    }

    if (store_count) {
        return counts;
    } else {
        pybind11::tuple output(2);
        if (report_index) {
            output[0] = format_range_output(out_i);
        } else {
            output[0] = pybind11::none();
        }
        if (report_distance) {
            output[1] = format_range_output(out_d);
        } else {
            output[1] = pybind11::none();
        }
        return output;
    }
} 

pybind11::object generic_query_all_numpy(
    std::uintptr_t prebuilt_ptr, 
    const DataMatrix& query,
    const ThresholdVector& thresholds,
    const int num_threads,
    const bool report_index,
    const bool report_distance
) {
    return generic_query_all_base(
        prebuilt_ptr,
        NumpyQuery(query),
        thresholds,
        num_threads,
        report_index,
        report_distance
    );
}

pybind11::object generic_query_all_mattress(
    std::uintptr_t prebuilt_ptr, 
    std::uintptr_t query_ptr,
    const ThresholdVector& thresholds,
    const int num_threads,
    const bool report_index,
    const bool report_distance
) {
    return generic_query_all_base(
        prebuilt_ptr,
        MattressQuery(*(mattress::cast(query_ptr)->ptr)),
        thresholds,
        num_threads,
        report_index,
        report_distance
    );
}

void init_generic_query_all(pybind11::module& m) {
    m.def("generic_query_all_numpy", &generic_query_all_numpy);
    m.def("generic_query_all_mattress", &generic_query_all_mattress);
}
