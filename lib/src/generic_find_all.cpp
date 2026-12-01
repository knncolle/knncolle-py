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

pybind11::object generic_find_all(
    std::uintptr_t prebuilt_ptr, 
    std::optional<ChosenVector> chosen,
    const ThresholdVector& thresholds,
    const int num_threads,
    const bool report_index,
    const bool report_distance
) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    const auto nobs = prebuilt->num_observations();

    auto num_output = nobs;
    const knncolle_py::Index* subset_ptr = NULL;
    if (chosen.has_value()) {
        const auto& subset = *chosen;
        num_output = sanisizer::cast<I<decltype(num_output)> >(subset.size());

        for (I<decltype(num_output)> i = 0; i < num_output; ++i) {
            auto s = subset.at(i);
            if (s >= nobs) { // no need to check for negatives, index is unsigned.
                throw std::runtime_error("'subset' contains out-of-range indices");
            } 
        }

        subset_ptr = static_cast<const knncolle_py::Index*>(subset.request().ptr);
    }

    auto out_d = sanisizer::create<std::vector<std::vector<knncolle_py::Data> > >(report_distance ? num_output : 0);
    auto out_i = sanisizer::create<std::vector<std::vector<knncolle_py::Index> > >(report_index ? num_output : 0);

    const bool store_count = !report_distance && !report_index;
    auto counts = sanisizer::create<pybind11::array_t<knncolle_py::Index> >(store_count ? num_output : 0);
    const auto counts_ptr = static_cast<knncolle_py::Index*>(counts.request().ptr);

    const auto nthresholds = thresholds.size();
    const bool multiple_thresholds = (nthresholds != 1);
    if (multiple_thresholds && !sanisizer::is_equal(nthresholds, num_output)) {
        throw std::runtime_error("'threshold' should have length equal to the number of observations or 'subset'");
    }
    const auto threshold_ptr = static_cast<const knncolle_py::Data*>(thresholds.request().ptr);

    bool no_support = false;
    knncolle::parallelize(num_threads, num_output, [&](int tid, knncolle_py::Index start, knncolle_py::Index length) {
        auto searcher = prebuilt->initialize();
        if (!searcher->can_search_all()) {
            if (tid == 0) {
                no_support = true;
            }
            return;
        }

        for (knncolle_py::Index o = start, end = start + length; o < end; ++o) {
            auto count = searcher->search_all(
                (subset_ptr != NULL ? subset_ptr[o] : o),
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

void init_generic_find_all(pybind11::module& m) {
    m.def("generic_find_all", &generic_find_all);
}
